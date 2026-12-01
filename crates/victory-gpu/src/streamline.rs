//! NVIDIA DLSS Super Resolution and DLSS Frame Generation through NVIDIA
//! Streamline, loaded at run time from a folder of the user's. Super
//! Resolution is on by default where the Series S profile runs on an NVIDIA
//! adapter with NVIDIA's files in place and Streamline reports DLSS as
//! supported ([`choose`]); frame generation is on with it on an RTX 40 or
//! later with room in the card's memory (the fluid mode, [`fluid`]) and
//! otherwise off unless asked.
//!
//! - `VICTORY_DLSS`: `0` off, `1` forced on (what is missing is a warning),
//!   unset automatic (what is missing is one line, and the title's own
//!   upscaler runs). With it on, the title's FidelityFX upscaling (its `ffxDispatch`,
//!   served by `victory_hle::modules::fidelityfx`) is done by DLSS instead,
//!   from the same colour, depth, motion vectors, exposure and reactive mask
//!   into the same output, at the same place of the title's command list.
//!   `VICTORY_DLSS_MODE` (dlaa, quality, balanced, performance,
//!   ultraperformance) is the render scale the app patches the title's
//!   renderer to; the DLSS mode follows the sizes the title then passes.
//!   `VICTORY_DLSS_PRESET` (default, j, k, l, m) picks the model.
//! - `VICTORY_FRAMEGEN`: unset, the fluid mode decides ([`fluid`]); `0` off;
//!   `1`: DLSS Frame Generation (2x) on our present. The
//!   device's direct queue and the swap chain are made through Streamline's
//!   proxies; every present tags the depth and motion vectors of the last
//!   upscaling submitted before it, with constants made from it, and sends
//!   the latency markers Frame Generation needs (Reflex on). Needs the line
//!   of submissions (`VICTORY_THIN=1` or `VICTORY_ASYNC_SUBMIT=1`).
//! - `VICTORY_STREAMLINE_DIR`: the folder of `sl.interposer.dll`, its plugins
//!   and NGX's DLLs. Without it, `VICTORY_HOME\nvidia-sdk\Streamline\bin\x64`,
//!   else `victory-home` beside the cache folder, else beside the program
//!   ([`choose::candidates`]): never under `%LOCALAPPDATA%`.
//!
//! Anything missing (the folder, a signature, a feature on this GPU, the
//! device hand-over) leaves the title's own upscaling and our plain present
//! as they were, with a warning in the log.
//!
//! Streamline is used with manual hooking: nothing of D3D12 or DXGI is
//! hooked globally; only the objects handed to `slUpgradeInterface` are
//! proxies (the device that makes the direct queue, the factory that makes
//! the swap chain, and what they make).

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;
mod budget;
pub mod choose;
pub(crate) mod composite;
mod diag;
pub mod fluid;
mod pacer;
pub mod plan;
mod steps;
mod warm;

pub use plan::Mode;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use crate::object::Object;
use steps::step;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"6f0d7b2e-3a41-4c1e-9b57-2d8e4f1a9c30";
const ENGINE_VERSION: &CStr = c"VIctory 0.1";
/// The viewport of the upscaling; frame generation wants 0.
const VIEWPORT_DLSS: u32 = 1;
const VIEWPORT_FG: u32 = 0;

/// What the user asked for, read from the environment once.
#[derive(Clone, Debug)]
pub struct Asked {
    /// DLSS Super Resolution is asked for (`VICTORY_DLSS=1`).
    pub dlss: bool,
    /// `VICTORY_DLSS` is unset: [`init`] decides ([`choose::choose`]).
    pub dlss_auto: bool,
    pub framegen: bool,
    pub mode: Mode,
    pub preset: u32,
    pub dir: PathBuf,
    /// `VICTORY_DLSS_JITTER` and `VICTORY_DLSS_MV`: sign or scale fixes.
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
    /// `VICTORY_DLSS_REACTIVE=0`: the reactive mask is not given to DLSS.
    pub reactive: bool,
    /// `VICTORY_STREAMLINE_LOG=<folder>`: Streamline's own log there, verbose.
    pub log_dir: Option<PathBuf>,
    /// The folder Streamline and NGX keep their own files in when no verbose log is asked for
    /// ([`Asked::keep_files_in`]): on the data drive, never a place of their own choosing.
    pub files_dir: Option<PathBuf>,
    /// `VICTORY_FRAMEGEN_HUDLESS=0`: with frame generation, no colour
    /// without the interface is copied or tagged where the title draws its
    /// interface into the frame (Series X).
    pub hudless: bool,
    /// `VICTORY_STREAMLINE_PRESENT=1`: with DLSS and no frame generation,
    /// our swap chain is Streamline's proxy of it, so that Streamline sees
    /// the presents (its bookkeeping per frame).
    pub present_hook: bool,
    /// `VICTORY_FSR_FRAMEGEN=1`: AMD FSR 3 frame generation where DLSS Frame
    /// Generation does not run ([`fsr`]), from `fidelityfx_dir`
    /// (`VICTORY_FIDELITYFX_DIR`).
    pub fsr_framegen: bool,
    pub fidelityfx_dir: PathBuf,
    /// The Series S profile (the caller sets it; from the environment,
    /// `VICTORY_MENU_CONSOLE=series-s`). Without DLSS the title's own
    /// FidelityFX upscales, made for the Series S sizes only: FSR 3 frame
    /// generation, which needs that upscaling, runs on Series X with DLSS only.
    pub series_s: bool,
    /// `VICTORY_FRAMEGEN_BUDGET` (`auto`, the default: on with frame generation; `0` off; `1` on, also with
    /// DLSS alone): what DLSS and frame generation take of the card's memory is kept out of what our
    /// textures may use, and an out-of-VRAM answer of frame generation is recovered from ([`budget`]).
    pub budget: bool,
    /// `VICTORY_FRAMEGEN_BUDGET` is `auto` (or unset): the budget follows frame generation, also the one
    /// the fluid mode turns on.
    pub budget_auto: bool,
    /// `VICTORY_FRAMEGEN` is unset: the fluid mode may turn frame generation on ([`fluid`]).
    pub framegen_auto: bool,
    /// Frame generation is on because the fluid mode asked for it (set by [`init`]; `framegen` is then set too).
    pub fluid: bool,
    /// `VICTORY_FLUID_MIN_VRAM_MB`: the least memory budget the fluid mode is on for ([`fluid::MIN_BUDGET_MB`]).
    pub fluid_min_mb: u64,
}

impl Asked {
    /// The switches; an unknown mode or preset name is an error.
    pub fn from_env() -> Result<Self, String> {
        let cache = std::env::var_os("VICTORY_CACHE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
        Self::from_env_with(cache.as_deref())
    }

    /// [`from_env`](Self::from_env), where `cache_dir` is the cache folder
    /// the user named (the environment's or the config file's), if they did.
    pub fn from_env_with(cache_dir: Option<&Path>) -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).ok();
        let on = |name: &str| var(name).is_some_and(|v| v.trim() == "1");
        let path = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        // `VICTORY_FRAMEGEN`: `1` frame generation as asked, `0` off and no fluid mode, unset the fluid mode decides.
        let framegen_switch = choose::parse_named("VICTORY_FRAMEGEN", var("VICTORY_FRAMEGEN").as_deref())?;
        let framegen = framegen_switch == choose::Switch::On;
        let fsr_framegen = fsr::asked_from_env();
        let switch = choose::parse_switch(var("VICTORY_DLSS").as_deref())?;
        let mode = match var("VICTORY_DLSS_MODE") {
            Some(name) => Mode::from_name(&name).ok_or_else(|| {
                format!("VICTORY_DLSS_MODE={name}: not one of dlaa, quality, balanced, performance, ultraperformance")
            })?,
            // Frame generation alone keeps the scene at the output's size.
            None if (framegen || fsr_framegen) && switch != choose::Switch::On => Mode::Dlaa,
            None => Mode::Quality,
        };
        let preset = match var("VICTORY_DLSS_PRESET") {
            Some(name) => plan::preset(&name)
                .ok_or_else(|| format!("VICTORY_DLSS_PRESET={name}: not one of default, e, f, j, k, l, m"))?,
            None => 0,
        };
        let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
        let (streamline_dir, home) = (path("VICTORY_STREAMLINE_DIR"), path("VICTORY_HOME"));
        let places = choose::candidates(&choose::Locations {
            streamline_dir: streamline_dir.as_deref(),
            home: home.as_deref(),
            cache_dir,
            exe_dir: exe_dir.as_deref(),
        });
        Ok(Asked {
            dlss: switch == choose::Switch::On,
            dlss_auto: switch == choose::Switch::Auto,
            framegen,
            mode,
            preset,
            dir: choose::pick(&places, |d| d.join(INTERPOSER).is_file()),
            jitter: plan::pair(var("VICTORY_DLSS_JITTER").as_deref()),
            mvec: plan::pair(var("VICTORY_DLSS_MV").as_deref()),
            reactive: var("VICTORY_DLSS_REACTIVE").is_none_or(|v| v.trim() != "0"),
            log_dir: var("VICTORY_STREAMLINE_LOG").filter(|v| !v.trim().is_empty() && v.trim() != "0").map(PathBuf::from),
            files_dir: None,
            hudless: var("VICTORY_FRAMEGEN_HUDLESS").is_none_or(|v| v.trim() != "0"),
            present_hook: on("VICTORY_STREAMLINE_PRESENT"),
            fsr_framegen,
            fidelityfx_dir: fsr::dir_from_env(),
            series_s: var("VICTORY_MENU_CONSOLE").is_some_and(|c| c.trim() == "series-s"),
            budget: budget_asked(var("VICTORY_FRAMEGEN_BUDGET").as_deref(), framegen),
            budget_auto: budget_auto(var("VICTORY_FRAMEGEN_BUDGET").as_deref()),
            framegen_auto: framegen_switch == choose::Switch::Auto,
            fluid: false,
            fluid_min_mb: fluid::min_budget(var("VICTORY_FLUID_MIN_VRAM_MB").as_deref()),
        })
    }

    pub fn any(&self) -> bool {
        self.dlss || self.framegen
    }

    /// Where the files go when the environment named neither `VICTORY_HOME` nor
    /// `VICTORY_STREAMLINE_DIR`: NVIDIA's files are looked for in `<home>/nvidia-sdk/Streamline/bin/x64`
    /// (`home`, if the caller has one), and Streamline's and NGX's own files go to `files`.
    pub fn keep_files_in(&mut self, home: Option<&Path>, files: &Path) {
        let named = |name: &str| std::env::var_os(name).is_some_and(|v| !v.is_empty());
        if let Some(home) = home
            && !named("VICTORY_HOME")
            && !named("VICTORY_STREAMLINE_DIR")
        {
            self.dir = choose::sdk_dir(home);
        }
        self.files_dir = Some(files.to_path_buf());
    }
}

/// `VICTORY_FRAMEGEN_BUDGET`: `0`, `off`, `no` and `false` off; `1`, `on` and `yes` on; anything else
/// (`auto`) or unset: on with frame generation.
fn budget_asked(value: Option<&str>, framegen: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "no" | "false") => false,
        Some("1" | "on" | "yes") => true,
        _ => framegen,
    }
}

/// `VICTORY_FRAMEGEN_BUDGET` is `auto`, or unset, or anything that is not a yes or a no.
fn budget_auto(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "no" | "false" | "1" | "on" | "yes")
    )
}

/// What [`init`] made available: the upscaling (the title's renderer may be
/// patched to the FidelityFX path for it) and frame generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Available {
    pub dlss: bool,
    pub framegen: bool,
    /// AMD's DLLs for FSR 3 frame generation are in (it runs if DLSS Frame
    /// Generation does not).
    pub fsr_framegen: bool,
}

/// One upscaling the title asked for: a FidelityFX `ffxDispatch` of an
/// upscale, in its own terms (`victory_hle::modules::fidelityfx` reads it).
#[derive(Clone, Copy, Debug)]
pub struct Upscale {
    /// The FidelityFX context.
    pub context: usize,
    /// The title's command list.
    pub list: *const Object,
    /// Colour, depth, motion vectors, exposure, reactive mask, transparency
    /// and composition mask, output: the title's resource (null if none) and
    /// the FidelityFX state it is in.
    pub resources: [(*const Object, u32); 7],
    pub camera: plan::Camera,
    pub pre_exposure: f32,
    pub frame_ms: f32,
}

// SAFETY: pointers to title objects that live until the list has run (the
// title's part, as on the console); nothing else is shared.
unsafe impl Send for Upscale {}

pub const COLOUR: usize = 0;
pub const DEPTH: usize = 1;
pub const MOTION: usize = 2;
pub const EXPOSURE: usize = 3;
pub const REACTIVE: usize = 4;
pub const OUTPUT: usize = 6;

/// What became of an upscaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// DLSS does it: the title's own must not run.
    Dlss,
    /// Only noted for frame generation: the title's own runs.
    Noted,
    /// Neither: the title's own runs. Why, for the log.
    No(&'static str),
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

pub(crate) mod fsr;

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

/// The library's exported functions.
struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    evaluate_feature: abi::SlEvaluateFeature,
    free_resources: abi::SlFreeResources,
    /// Optional: the warm start ([`warm`]) uses it for frame generation, and goes without where the library has none.
    allocate_resources: Option<abi::SlAllocateResources>,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
    shutdown: abi::SlShutdown,
}

static SL: OnceLock<Sl> = OnceLock::new();

/// What is on once the library is in: the switches and the features found.
struct Plan {
    asked: Asked,
    dlss: bool,
    framegen: bool,
}

static PLAN: OnceLock<Plan> = OnceLock::new();

/// The per-feature functions, once the device is set.
#[derive(Default)]
struct Functions {
    dlss_optimal: Option<abi::SlDlssGetOptimalSettings>,
    dlss_set_options: Option<abi::SlDlssSetOptions>,
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
    reflex_sleep: Option<abi::SlReflexSleep>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
static DLSS_READY: AtomicBool = AtomicBool::new(false);
static FG_READY: AtomicBool = AtomicBool::new(false);

/// Streamline's proxies kept for frame generation: the device that made the
/// direct queue and the queue the swap chain is made on.
struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();
/// Our present goes through Streamline's swap chain.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy of it ([`present_hooked`]).
static PRESENT_HOOKED: AtomicBool = AtomicBool::new(false);

/// Library calls that are not thread safe, and what the upscaling keeps
/// between frames, one caller at a time.
#[derive(Default)]
struct Calls {
    /// Optimal render sizes by output size and mode.
    optimal: Vec<([u32; 2], u32, Option<[u32; 2]>)>,
    /// The mode, sizes and preset the last options named.
    last: Option<(u32, [u32; 2], [u32; 2])>,
    /// Frame generation: on, the frames for each rendered one last asked of it (0 off), and
    /// the frame whose simulation began.
    framegen_on: bool,
    framegen_times: u32,
    simulating: Option<u32>,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    optimal: Vec::new(),
    last: None,
    framegen_on: false,
    framegen_times: 0,
    simulating: None,
});

fn calls() -> std::sync::MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long a thread of the present's or the title's path waits for [`CALLS`] (HANG41): the thread that holds it stands in a call of
/// Streamline's (an upscaling's record, the present's options and state), and those wait for Streamline's workers.
const CALLS_WAIT: std::time::Duration = std::time::Duration::from_millis(2000);

/// [`calls`], for at most `limit`: `None` when the lock was not free by then (the caller goes on without what it was to do).
fn calls_within(limit: std::time::Duration) -> Option<std::sync::MutexGuard<'static, Calls>> {
    lock_within(&CALLS, limit)
}

/// `mutex`, for at most `limit` (the free lock is taken as it always was; a lock that stands is looked at again every 100 us).
fn lock_within<T>(mutex: &Mutex<T>, limit: std::time::Duration) -> Option<std::sync::MutexGuard<'_, T>> {
    use std::sync::TryLockError;
    let began = std::time::Instant::now();
    loop {
        match mutex.try_lock() {
            Ok(guard) => return Some(guard),
            Err(TryLockError::Poisoned(poisoned)) => return Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => {}
        }
        let waited = began.elapsed();
        if waited >= limit {
            return None;
        }
        // (A lock that frees within a few hundred us, as the healthy runs' do, is taken on the next try as a blocking lock would have:
        // only one that stands is looked at every 100 us.)
        if waited < std::time::Duration::from_micros(300) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
}

// Counters since the last frame-rate line: upscalings done by DLSS, failed,
// left to the title; presents with frame generation on and off, frames it
// reported shown; and in all.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FORWARDED: AtomicU64 = AtomicU64::new(0);
static FG_ON: AtomicU64 = AtomicU64::new(0);
static FG_OFF: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN: AtomicU64 = AtomicU64::new(0);
static EVALUATED_ALL: AtomicU64 = AtomicU64::new(0);

/// The driver's DLSS refused the evaluations Streamline gave it ("NGX
/// evaluate feature failed", reported through [`log_message`]), and how
/// many. Once nearly every one fails ([`dlss_failing`]), DLSS is left alone
/// for the run and the title's own FidelityFX upscales again: a refused
/// evaluation leaves the output as it was, so the screen stayed black with
/// the sound and subtitles running (#449: an RTX 5060 Ti with the NVIDIA
/// App's DLSS override, which loads its own Streamline plugins and asked
/// every DLSS mode for a 2560x1440 render while the title rendered
/// 1280x720; 599 of about 600 evaluations failed with 0xbad00005).
static NGX_FAILED: AtomicU64 = AtomicU64::new(0);
static DLSS_GIVEN_UP: AtomicBool = AtomicBool::new(false);

/// Failed evaluations from which DLSS is given up, if they are nine in
/// ten of the evaluations recorded.
const NGX_FAILED_ENOUGH: u64 = 90;

/// Whether DLSS is given up for the run (see [`NGX_FAILED`]).
fn dlss_failing(failed: u64, evaluated: u64) -> bool {
    failed >= NGX_FAILED_ENOUGH && failed * 10 >= evaluated * 9
}

fn ngx_evaluate_failed(text: &str) {
    let failed = NGX_FAILED.fetch_add(1, Relaxed) + 1;
    if !DLSS_GIVEN_UP.load(Relaxed)
        && dlss_failing(failed, EVALUATED_ALL.load(Relaxed))
        && !DLSS_GIVEN_UP.swap(true, Relaxed)
    {
        tracing::error!(
            failed,
            evaluated = EVALUATED_ALL.load(Relaxed),
            last = text,
            "DLSS: the driver refused nearly every upscaling, which leaves the picture black; DLSS and frame generation are off for this run and the game's own FSR upscales.              If the NVIDIA App has a DLSS override on for this game (Graphics > the program > DLSS Override), turn it off"
        );
        // Frame generation stops too (see `upscale`): with nothing noted it would show stale frames.
        FG_WANTED.store(0, Relaxed);
    }
}
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
/// Presents with frame generation on, and frames it showed, in all.
static FG_ON_ALL: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN_ALL: AtomicU64 = AtomicU64::new(0);
/// Upscalings noted so far (their ids).
static NEXT_ID: AtomicU64 = AtomicU64::new(0);
/// [`check`] presents from its one thread, with nothing else submitting.
static CHECKING: AtomicBool = AtomicBool::new(false);

/// Loads Streamline from `asked.dir` and asks for what `asked` names; call
/// once, before the host device is made (`crate::host::host`) and before the
/// title's imports are bound. Fails soft: what is not there is logged and
/// left off.
pub fn init(asked: &Asked) -> Available {
    let resolved = resolve_default(asked);
    let asked = &resolved;
    let mut files_missing = false;
    let available = if !asked.any() {
        Available::default()
    } else {
        match load_and_init(asked, true) {
            Ok(available) => available,
            Err(why) => {
                if asked.dlss_auto && asked.dlss {
                    set_note(format!("DLSS Super Resolution is off: Streamline did not start ({why}); the title's own upscaler runs"));
                } else {
                    tracing::warn!(
                        folder = %asked.dir.display(),
                        "Streamline: {why}; DLSS and frame generation stay off, the title's own upscaling and our present run"
                    );
                }
                files_missing = true;
                Available::default()
            }
        }
    };
    // (If Streamline did not start, the line about Super Resolution says so; the fluid mode adds none.)
    if asked.dlss_auto && asked.dlss {
        if available.dlss {
            set_note(format!(
                "DLSS Super Resolution is on by default (NVIDIA adapter, NVIDIA's files in {}); VICTORY_DLSS=0 turns it off",
                asked.dir.display()
            ));
        } else if NOTE.get().is_none() {
            let why = NOT_SUPPORTED.get().map_or("Streamline gave no reason", String::as_str);
            set_note(format!("DLSS Super Resolution is off: this GPU does not support it ({why}); the title's own upscaler runs"));
        }
    }
    let no_dlss = if available.dlss {
        None
    } else if !asked.dlss {
        Some(NoDlss::TurnedOff)
    } else if files_missing {
        Some(NoDlss::FilesMissing)
    } else {
        Some(NoDlss::Card)
    };
    // FSR 3 frame generation needs DLSS for the upscaling, on either console. On Series X the
    // title's own FidelityFX takes the Series S sizes only and the title fails without DLSS; on
    // Series S, with its own FidelityFX upscaler running beside our frame generation, the title
    // stopped on a check (0x80000003 at +0x2219650) seconds into the start (2026-11-27: muted
    // runs here, issues #272, #308 and #331; with DLSS on, both consoles ran).
    let fsr_needs_dlss = asked.fsr_framegen && !available.dlss;
    if fsr_needs_dlss {
        tracing::warn!(
            "FSR 3 frame generation stays off: it needs DLSS for the upscaling, which is off, or this card or these files do not give; without it the title stops at the start"
        );
    }
    let fsr_framegen = asked.fsr_framegen && !fsr_needs_dlss && fsr::init(&asked.fidelityfx_dir);
    let _ = FACTS.set(Facts {
        adapter: default_adapter().map(|a| a.0).unwrap_or_default(),
        no_dlss,
        files_missing,
        // (The fluid mode has its own line; the notice is for frame generation that was asked for.)
        dlss_fg_asked: asked.framegen && !asked.fluid,
        dlss_fg_supported: available.framegen,
        fsr_asked: asked.fsr_framegen,
        fsr_loaded: fsr_framegen,
        fsr_needs_dlss,
    });
    Available { fsr_framegen, ..available }
}

/// What [`init`] does with `VICTORY_DLSS` unset: [`choose::choose`] from what
/// is found out here, and the copy of `asked` with `dlss` set if it is tried.
/// The reason it is not, if the user should read one, goes to [`set_note`].
///
/// Then the fluid mode ([`fluid`]) with `VICTORY_FRAMEGEN` unset: the copy has `framegen` and `fluid`
/// set if Streamline is to be asked for frame generation as well (what only it can say, the card,
/// is checked after it is loaded, in `load_and_init`).
fn resolve_default(asked: &Asked) -> Asked {
    let mut a = asked.clone();
    if a.dlss_auto {
        let missing = choose::missing(|f| a.dir.join(f).is_file());
        let facts = choose::Facts {
            switch: choose::Switch::Auto,
            framegen_asked: a.framegen || a.fsr_framegen,
            series_s: a.series_s,
            vendor: default_adapter_full().map(|d| d.2),
            files_present: missing.is_empty(),
        };
        match choose::choose(&facts) {
            choose::Choice::Try | choose::Choice::Forced => a.dlss = true,
            choose::Choice::Off(reason) => {
                if let Some(line) = choose::off_line(reason, &a.dir, &missing) {
                    set_note(line);
                }
            }
        }
    }
    if a.framegen_auto {
        let sr_tried = a.dlss_auto && a.dlss;
        let dlss = match (a.dlss_auto, a.dlss) {
            (true, _) => choose::Switch::Auto,
            (false, true) => choose::Switch::On,
            (false, false) => choose::Switch::Off,
        };
        let fg_missing = choose::missing_of(&fluid::FG_FILES, |f| a.dir.join(f).is_file());
        let facts = fluid::Facts {
            framegen: choose::Switch::Auto,
            fsr_asked: a.fsr_framegen,
            dlss,
            sr_tried,
            files_missing: &fg_missing,
            line: line_asked(),
            // (The card is asked only when everything before it holds: nothing is queried for a run
            // that will not use it.)
            budget_mb: if sr_tried && fg_missing.is_empty() { card_budget_mb() } else { None },
            min_mb: a.fluid_min_mb,
            checked: None,
        };
        match fluid::decide(&facts) {
            fluid::Step::Load => {
                a.framegen = true;
                a.fluid = true;
            }
            fluid::Step::On => {}
            fluid::Step::Off(reason) => fluid_off(&reason, &a.dir),
        }
    }
    a
}

/// The fluid mode is off: the line, in the log and for the start's output (if the player should read one).
fn fluid_off(reason: &fluid::Reason, dir: &Path) {
    if let Some(line) = fluid::off_line(reason, dir) {
        tracing::info!("{line}");
        let _ = FLUID_NOTE.set(line);
    }
}

/// The memory budget the system gives this process on the card the title will run on, in MB (its local
/// segment group), before the device is made; `None` if DXGI does not say.
fn card_budget_mb() -> Option<u64> {
    // SAFETY: plain DXGI queries that fill our structure.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapters1(0).ok()?.cast().ok()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info).ok()?;
        Some(info.Budget >> 20)
    }
}

/// The one line about the fluid mode when it is off for a reason the player should read ([`fluid_note`]).
static FLUID_NOTE: OnceLock<String> = OnceLock::new();
/// The fluid mode is on for this run ([`load_and_init`] decided).
static FLUID_ON: AtomicBool = AtomicBool::new(false);

/// The one line about the default's outcome ([`upscaling_note`]).
static NOTE: OnceLock<String> = OnceLock::new();
/// Why Streamline said DLSS is not supported on the default's try.
static NOT_SUPPORTED: OnceLock<String> = OnceLock::new();

fn set_note(line: String) {
    let _ = NOTE.set(line);
}

/// The line that says whether DLSS Super Resolution was turned on by default
/// (and why not, if it was not), for the start's output; `None` if
/// `VICTORY_DLSS` was set, or nothing was to be said.
pub fn upscaling_note() -> Option<&'static str> {
    NOTE.get().map(String::as_str)
}

/// The line that says whether the fluid mode (DLSS Frame Generation by default, [`fluid`]) is on, or why it is
/// off if the player should read a reason; `None` when `VICTORY_FRAMEGEN` or `VICTORY_DLSS` was set, when
/// Super Resolution is off (its own line says why), or when nothing was to be said. Call after [`init`].
pub fn fluid_note() -> Option<String> {
    if let Some(line) = FLUID_NOTE.get() {
        return Some(line.clone());
    }
    FLUID_ON.load(Acquire).then(|| fluid::on_line(framegen_times().max(2)))
}

/// What the start found out about frame generation on this card ([`notice`]).
struct Facts {
    adapter: String,
    /// Why DLSS upscaling is not running (`None`: it runs).
    no_dlss: Option<NoDlss>,
    /// Streamline's files did not load (nothing is known of the card).
    files_missing: bool,
    dlss_fg_asked: bool,
    dlss_fg_supported: bool,
    fsr_asked: bool,
    fsr_loaded: bool,
    /// FSR 3 frame generation was asked and stays off: DLSS upscaling is not running.
    fsr_needs_dlss: bool,
}

/// Why DLSS upscaling is not running: the notice must not blame a card that
/// has DLSS when it was only turned off or its files were not found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NoDlss {
    /// Not asked (F1 > DLSS > OFF, or VICTORY_DLSS unset).
    TurnedOff,
    /// Asked, but Streamline's files did not load.
    FilesMissing,
    /// Asked and loaded, and the card does not support it.
    Card,
}

static FACTS: OnceLock<Facts> = OnceLock::new();

/// What this card does for frame generation, in a few lines of at most 52
/// characters: printed at the start and shown on the picture for its first
/// seconds. Nothing if no frame generation was asked or made ready.
pub fn notice() -> Vec<String> {
    let Some(f) = FACTS.get() else { return Vec::new() };
    notice_of(f, FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire), fsr::live_swap_chain())
}

/// [`notice`] as it is expected at the start, before the swap chain is made
/// (DLSS Frame Generation where it is supported, else FSR 3 if loaded).
pub fn notice_at_start() -> Vec<String> {
    let Some(f) = FACTS.get() else { return Vec::new() };
    notice_of(f, f.dlss_fg_supported, f.fsr_loaded && !f.dlss_fg_supported)
}

fn notice_of(f: &Facts, dlss_live: bool, fsr_live: bool) -> Vec<String> {
    if !f.dlss_fg_asked && !f.fsr_asked {
        return Vec::new();
    }
    let mut lines = Vec::new();
    if !f.adapter.is_empty() {
        // (Only what the picture's font draws: "Intel(R) Arc(TM)" and the like keep their letters.)
        let name: String = f.adapter.trim().chars().filter(|c| c.is_ascii_alphanumeric() || " .,:()/-+".contains(*c)).collect();
        let mut gpu = format!("GPU: {}", name.to_ascii_uppercase());
        gpu.truncate(52);
        lines.push(gpu);
    }
    // A card DLSS Frame Generation was asked of and did not run on.
    let no_dlss_fg = f.dlss_fg_asked && !f.dlss_fg_supported;
    if no_dlss_fg {
        lines.push(if f.files_missing {
            "DLSS FRAME GEN: NVIDIA DLSS FILES NOT FOUND"
        } else if dlss_framegen_card(&f.adapter) {
            "DLSS FRAME GEN: UNAVAILABLE (CHECK HAGS AND LOG)"
        } else {
            "DLSS FRAME GEN: NOT ON THIS CARD (RTX 40 AND UP)"
        }.into());
    }
    if dlss_live && !f.adapter.is_empty() && !dlss_framegen_card(&f.adapter) {
        // An RTX 20 or 30 with DLSS Frame Generation: a mod beside victory.exe (MFG Unlocker,
        // as winmm.dll) answers for the card; how many frames it gives, Streamline says.
        lines.push("FRAME GEN: DLSS, UNLOCKED BY A MOD (F1 MENU: 2X-6X)".into());
        lines.push("NVIDIA DOES NOT SUPPORT IT: IF IT FAILS, REMOVE IT".into());
    } else if dlss_live {
        lines.push("FRAME GEN: DLSS, SUPPORTED HERE (F1 MENU: 2X-6X)".into());
        lines.push("MORE THAN 2X NEEDS AN RTX 50 CARD".into());
    } else if fsr_live {
        lines.push(if no_dlss_fg {
            "USING AMD FSR 3 FRAME GEN INSTEAD: 2X AT MOST".into()
        } else {
            "FRAME GEN: AMD FSR 3 (CHOSEN IN F1), 2X AT MOST".into()
        });
        lines.push("FSR 3 FRAME GEN NEEDS DLSS UPSCALING (ON)".into());
    } else if f.fsr_needs_dlss {
        lines.push("FRAME GEN OFF: FSR 3 NEEDS DLSS UPSCALING ON".into());
        lines.push(match f.no_dlss {
            Some(NoDlss::FilesMissing) => "NVIDIA DLSS FILES NOT FOUND (VICTORY_STREAMLINE_DIR)",
            Some(NoDlss::Card) => "THIS CARD HAS NO DLSS UPSCALING",
            _ => "DLSS UPSCALING IS OFF: TURN IT ON IN F1 > DLSS",
        }.into());
    } else if f.fsr_asked && !f.fsr_loaded {
        lines.push("FRAME GEN OFF: AMD FSR 3 FILES NOT FOUND".into());
        lines.push("(AMD FIDELITYFX DLLS, VICTORY_FIDELITYFX_DIR)".into());
    } else if no_dlss_fg {
        lines.push("F1 > FRAME GEN TYPE > FSR 3 GIVES 2X ON THIS CARD".into());
    } else if f.dlss_fg_supported {
        lines.push("FRAME GEN: DLSS DID NOT START (SEE THE LOG)".into());
    } else {
        return Vec::new();
    }
    lines
}

fn load_and_init(asked: &Asked, require_line: bool) -> Result<Available, String> {
    let path = std::path::absolute(asked.dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!(
            "no {INTERPOSER} in {} (the folder is VICTORY_STREAMLINE_DIR, else VICTORY_HOME's nvidia-sdk, else beside the cache or the program)",
            asked.dir.display()
        ));
    }
    {
        let _step = step!("verify_signature (sl.interposer.dll)");
        verify_signature(&path)?;
    }
    let sl = {
        let _step = step!("load sl.interposer.dll (LoadLibraryExW, exports)");
        load(&path)?
    };
    let sl = SL.get_or_init(|| sl);
    let dir_wide: Vec<u16> = wide(&asked.dir);
    let paths = [dir_wide.as_ptr()];
    // The verbose log's folder if one was asked for, else the folder of the data drive: with none,
    // Streamline and NGX pick a place themselves.
    let logs_to = asked.log_dir.as_deref().or(asked.files_dir.as_deref());
    if let Some(dir) = logs_to {
        let _ = std::fs::create_dir_all(dir);
    }
    let log_wide = logs_to.map(wide);
    // Frame generation presents from the line's thread, in order with the
    // submissions: without the line it is not loaded at all.
    let framegen_asked = asked.framegen && (!require_line || line_asked());
    if asked.framegen && !framegen_asked {
        tracing::warn!(
            "DLSS Frame Generation needs the line of submissions (VICTORY_THIN=1 or VICTORY_ASYNC_SUBMIT=1): frame generation stays off"
        );
    }
    let mut features = Vec::new();
    if asked.dlss {
        features.push(abi::FEATURE_DLSS);
    }
    if framegen_asked {
        features.extend([abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL]);
    }
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if asked.log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = {
        let _step = step!("slInit (loads the plugins asked for)");
        unsafe { (sl.init)(&preferences, abi::SDK_VERSION) }
    };
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    let supported = |feature: u32| -> Result<(), String> {
        let Some(luid) = luid else { return Err("no adapter".into()) };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        let _step = step!("slIsFeatureSupported");
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        if code == 0 { Ok(()) } else { Err(format!("{} ({code})", abi::result_name(code))) }
    };
    // By default (VICTORY_DLSS unset) a card without DLSS is not a problem: info, not a warning.
    let quiet = asked.dlss_auto;
    let dlss = asked.dlss && report("DLSS Super Resolution", abi::FEATURE_DLSS, supported(abi::FEATURE_DLSS), sl, quiet);
    // The fluid mode asked for frame generation by itself: a card without it is no problem (info, one line).
    let mut framegen = false;
    let mut why_not = None;
    if framegen_asked {
        let (fg, reflex) = (supported(abi::FEATURE_DLSS_G), supported(abi::FEATURE_REFLEX));
        why_not = fg.clone().err().or_else(|| reflex.clone().err());
        framegen = report("DLSS Frame Generation", abi::FEATURE_DLSS_G, fg, sl, asked.fluid)
            && report("Reflex", abi::FEATURE_REFLEX, reflex, sl, asked.fluid);
    }
    if asked.fluid {
        // Streamline has the last word on the card (RTX 40 and later is its answer) and on Super Resolution.
        let facts = fluid::Facts {
            framegen: choose::Switch::Auto,
            fsr_asked: false,
            dlss: choose::Switch::Auto,
            sr_tried: true,
            files_missing: &[],
            line: true,
            budget_mb: Some(u64::MAX),
            min_mb: 0,
            checked: Some(fluid::Checked {
                sr: dlss,
                framegen: if framegen { Ok(()) } else { Err(why_not.unwrap_or_else(|| "Streamline gave no reason".into())) },
            }),
        };
        match fluid::decide(&facts) {
            fluid::Step::On => {
                crate::defaults::set_run_defaults(fluid::COMPANIONS);
                FLUID_ON.store(true, Release);
                tracing::info!(
                    settings = ?fluid::COMPANIONS,
                    "fluid mode on: frame generation by default, and the settings it was validated with as the defaults of this run (each has its own =0)"
                );
            }
            fluid::Step::Off(reason) => {
                framegen = false;
                fluid_off(&reason, &asked.dir);
            }
            fluid::Step::Load => {}
        }
    }
    tracing::info!(
        library = %path.display(),
        sdk = "2.14.16",
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        dlss,
        framegen,
        mode = asked.mode.name(),
        preset = asked.preset,
        "Streamline loaded (manual hooking, no downloads)"
    );
    let _ = PLAN.set(Plan { asked: asked.clone(), dlss, framegen });
    budget::set_on((asked.budget || (FLUID_ON.load(Acquire) && asked.budget_auto)) && (dlss || framegen));
    Ok(Available { dlss, framegen, fsr_framegen: false })
}

/// Logs whether a feature is supported, with its requirements; whether it is.
fn report(name: &str, feature: u32, supported: Result<(), String>, sl: &Sl, quiet: bool) -> bool {
    let mut requirements: abi::FeatureRequirements = unsafe_zeroed_requirements();
    // SAFETY: a structure to fill.
    let asked = unsafe { (sl.get_feature_requirements)(feature, &mut requirements) };
    let needs = (asked == 0).then(|| {
        format!(
            "OS {} (needs {}), driver {} (needs {}){}{}",
            requirements.os_version_detected,
            requirements.os_version_required,
            requirements.driver_version_detected,
            requirements.driver_version_required,
            if requirements.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
            if requirements.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
        )
    });
    match supported {
        Ok(()) => {
            tracing::info!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is supported on this GPU");
            true
        }
        Err(why) => {
            if quiet {
                tracing::info!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is not supported here: {why}");
                let _ = NOT_SUPPORTED.set(why);
            } else {
                tracing::warn!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is not supported here: {why}");
            }
            false
        }
    }
}

fn unsafe_zeroed_requirements() -> abi::FeatureRequirements {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    r
}

/// Whether the switches turn the line of submissions on (frame generation
/// presents from its thread, in order with the submissions).
fn line_asked() -> bool {
    // (`VICTORY_THIN` is on by default, `crate::defaults`: read as the line itself reads it, `list::thin`.)
    crate::defaults::var_os("VICTORY_THIN").is_some_and(|v| v == "1")
        || std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1")
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    let noise = text.contains("since it is was not requested by the host");
    match kind {
        abi::LOG_ERROR => {
            tracing::error!(target: "streamline", "{text}");
            if text.contains("NGX evaluate feature failed") {
                ngx_evaluate_failed(text);
            }
        }
        abi::LOG_WARN if !noise => {
            tracing::warn!(target: "streamline", "{text}");
            // A worker of frame generation that did not answer in time (the present holds frame generation off for a while, `pacer`).
            if pacer::is_trouble(&text) {
                pacer::HOLD.trouble();
            }
        }
        // (The plugin says why it does not generate a frame at the information level: "window not
        // focused", "interpolation state changed". Those lines reach the log, see `diag`.)
        abi::LOG_INFO if diag::forward_info(&text) => {}
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The name of the card the title will run on (the launcher asks whether to
/// fetch AMD's FSR 3 files only where DLSS Frame Generation will not run).
pub fn adapter_name() -> Option<String> {
    default_adapter().map(|a| a.0)
}

/// Whether a card of this name runs DLSS Frame Generation: a GeForce RTX of
/// the 40 or 50 series ("NVIDIA GeForce RTX 4070 SUPER", "... RTX 5090 Laptop GPU"),
/// or a workstation card of those generations ("NVIDIA RTX 2000 Ada Generation",
/// "NVIDIA RTX PRO 4000 Blackwell SFF Edition", #312). Not the older Quadro RTX
/// 4000 to 8000 (Turing) or RTX A2000 to A6000 (Ampere).
pub fn dlss_framegen_card(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    if name.contains("QUADRO") {
        return false;
    }
    if name.contains(" ADA") || name.contains("BLACKWELL") || name.contains("RTX PRO") {
        return true;
    }
    let Some(at) = name.find("RTX") else { return false };
    let model: String = name[at + 3..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    model.len() == 4 && (model.starts_with("40") || model.starts_with("50"))
}

/// The card the host device is made on (the first adapter, where a device
/// made with no adapter named is), its name and LUID.
fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    default_adapter_full().map(|(name, luid, _)| (name, luid))
}

/// [`default_adapter`] with the adapter's PCI vendor id too.
fn default_adapter_full() -> Option<(String, windows::Win32::Foundation::LUID, u32)> {
    // SAFETY: plain DXGI queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((String::from_utf16_lossy(&desc.Description[..len]), desc.AdapterLuid, desc.VendorId))
    }
}

/// The translated shaders' shader model (6.6, `ResourceDescriptorHeap[]`).
pub const SHADER_MODEL_NEEDED: (u32, u32) = (6, 6);

/// The highest shader model `device` runs, as (major, minor). Asked from 6.9
/// down: a runtime that does not know a model refuses the question.
pub fn device_shader_model(device: &ID3D12Device) -> Option<(u32, u32)> {
    (0x60..=0x69).rev().find_map(|v| {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(v) };
        // SAFETY: writes `model` of the given size.
        let ok = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
        }
        .is_ok();
        let m = model.HighestShaderModel.0 as u32;
        ok.then_some((m >> 4, m & 0xF))
    })
    .or(Some((5, 1)))
}

/// The highest shader model of the default adapter (the one the title's device is
/// on), from a device made for the question; `None` without one. Windows 10's own
/// Direct3D 12 stops at 6.5; Microsoft's newer runtime (`D3D12\D3D12Core.dll`
/// beside the program, which victory.exe asks for) runs 6.6. Made in a process of
/// its own (`victory shader-model`), since a process keeps the first runtime it loads.
pub fn highest_shader_model() -> Option<(u32, u32)> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    // SAFETY: plain DXGI and D3D12 calls with owned results.
    let device = unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
        device?
    };
    device_shader_model(&device)
}

/// The file of the Direct3D 12 runtime this process loaded (`D3D12Core.dll`:
/// Windows' own in System32, or Microsoft's newer one from `D3D12\` beside the
/// program); `None` before a device is made.
pub fn d3d12_core_path() -> Option<PathBuf> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    let name = wide(Path::new("D3D12Core.dll"));
    // SAFETY: a module of this process by name, its file name into a buffer of the given size.
    unsafe {
        let module = GetModuleHandleW(name.as_ptr());
        if module.is_null() {
            return None;
        }
        let mut buf = [0u16; 1024];
        let len = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) as usize;
        (len > 0).then(|| PathBuf::from(String::from_utf16_lossy(&buf[..len])))
    }
}

/// Loads a mod's DLL into this process for good, logged as `what` (MFG Unlocker: it wraps
/// NVIDIA's frame generation, so it is loaded before a device is made or Streamline loaded).
/// `Err`: Windows' error code.
pub fn load_mod(what: &str, path: &Path) -> Result<(), u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let name = wide(path);
    // SAFETY: a NUL-terminated path; the module stays loaded for the life of the process.
    let (module, code) = unsafe {
        let module = LoadLibraryW(name.as_ptr());
        (module, if module.is_null() { GetLastError() } else { 0 })
    };
    if module.is_null() {
        tracing::warn!(dll = %path.display(), code, "{what}: did not load");
        Err(code)
    } else {
        tracing::info!(dll = %path.display(), "{what}: loaded");
        Ok(())
    }
}

/// The Authenticode signature of `path` (NVIDIA signs its DLLs), checked
/// without going online.
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        evaluate_feature: get!(c"slEvaluateFeature", abi::SlEvaluateFeature),
        free_resources: get!(c"slFreeResources", abi::SlFreeResources),
        allocate_resources: find(c"slAllocateResources")
            .ok()
            // SAFETY: the export of that name has the header's signature.
            .map(|f| unsafe { std::mem::transmute::<*const c_void, abi::SlAllocateResources>(f) }),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        shutdown: get!(c"slShutdown", abi::SlShutdown),
        _library: library,
    })
}

/// Whether the title's FidelityFX calls are to be served (DLSS or frame
/// generation is on): `victory_hle` then puts its own in front of them.
pub fn serving() -> bool {
    PLAN.get().is_some_and(|p| p.dlss || p.framegen) || fsr::noting()
}

/// Whether DLSS is to take the title's upscale dispatches (`VICTORY_DLSS=1`
/// and Streamline loaded).
pub fn upscaling() -> bool {
    PLAN.get().is_some_and(|p| p.dlss)
}

/// The host device is made: Streamline is given it (`slSetD3DDevice`), the
/// feature functions are fetched, and, for frame generation, the direct
/// queue is made through Streamline's device proxy. The native queue to use
/// for everything, if it was made here.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let plan = PLAN.get()?;
    let sl = SL.get()?;
    let _all = step!("device_made (slSetD3DDevice, feature functions, Reflex options, queue proxy)");
    // SAFETY: the native device.
    let code = {
        let _step = step!("slSetD3DDevice");
        unsafe { (sl.set_d3d_device)(device.as_raw()) }
    };
    if code != 0 {
        tracing::warn!(
            "Streamline: slSetD3DDevice failed: {} ({code}); DLSS and frame generation stay off",
            abi::result_name(code)
        );
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let _step = step!("slGetFeatureFunction");
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!(
                "Streamline: no {} ({}, {code})",
                name.to_string_lossy(),
                abi::result_name(code)
            );
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let mut functions = Functions::default();
    if plan.dlss {
        functions.dlss_optimal = f!(abi::FEATURE_DLSS, c"slDLSSGetOptimalSettings", abi::SlDlssGetOptimalSettings);
        functions.dlss_set_options = f!(abi::FEATURE_DLSS, c"slDLSSSetOptions", abi::SlDlssSetOptions);
        let ready = functions.dlss_optimal.is_some() && functions.dlss_set_options.is_some();
        log_version(sl, abi::FEATURE_DLSS, "DLSS Super Resolution");
        DLSS_READY.store(ready, Release);
    }
    let mut queue = None;
    if plan.framegen {
        functions.dlssg_set_options = f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions);
        functions.dlssg_get_state = f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState);
        functions.reflex_set_options = f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions);
        functions.pcl_set_marker = f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker);
        if reflex_sleep_asked() {
            functions.reflex_sleep = f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep);
        }
        log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
        log_version(sl, abi::FEATURE_REFLEX, "Reflex");
        let have = functions.dlssg_set_options.is_some()
            && functions.dlssg_get_state.is_some()
            && functions.reflex_set_options.is_some()
            && functions.pcl_set_marker.is_some();
        if have {
            if let Some(reflex) = functions.reflex_set_options {
                let options = abi::ReflexOptions {
                    base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
                    mode: abi::REFLEX_LOW_LATENCY,
                    frame_limit_us: 0,
                    // (`VICTORY_REFLEX_SLEEP=1`: Reflex also reads the markers, to time the sleep.)
                    use_markers_to_optimize: reflex_sleep_asked(),
                    virtual_key: 0,
                    id_thread: 0,
                };
                let _step = step!("slReflexSetOptions");
                // SAFETY: filled options.
                let code = unsafe { reflex(&options) };
                tracing::info!(code, result = abi::result_name(code), "Streamline: Reflex low latency on (needed by frame generation)");
            }
            queue = {
                let _step = step!("proxied_queue (slUpgradeInterface of the device, CreateCommandQueue, slGetNativeInterface)");
                proxied_queue(sl, device)
            };
        }
        FG_READY.store(have && queue.is_some(), Release);
        if !(have && queue.is_some()) {
            tracing::warn!("DLSS Frame Generation stays off: the device hand-over to Streamline did not complete");
        }
    }
    let _ = FUNCTIONS.set(functions);
    queue
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    } else {
        tracing::warn!("Streamline: {name} has no version: {} ({code})", abi::result_name(code));
    }
}

/// The direct queue, made through Streamline's proxy of `device` (frame
/// generation hooks queue creation); the native queue is returned for our
/// use and the proxy kept for the swap chain.
fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue });
    Some(native)
}

/// For frame generation: Streamline's proxy of `factory` and the queue
/// proxy to make the swap chain with; `None` to make it as before.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    let _step = step!("slUpgradeInterface (DXGI factory, for the swap chain's proxy)");
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    let proxy = unsafe { IDXGIFactory2::from_raw(raw) };
    Some((proxy, queue))
}

/// The window our swap chain presents to (for `VICTORY_FRAMEGEN_FOCUS`, see `diag`).
pub(crate) fn window_made(window: isize) {
    diag::window_made(window);
}

/// The creation of our swap chain through Streamline's proxy, timed (`host`: its `presenter`).
pub(crate) fn swap_chain_step() -> steps::Step {
    step!("CreateSwapChainForHwnd through Streamline's proxy (DLSS-G's hooks run inside)")
}

/// The swap chain was made through the proxy (or not, after all: then
/// frame generation stays off).
pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    HUDLESS_WANTED.store(proxied && FG_READY.load(Acquire) && PLAN.get().is_some_and(|p| p.asked.hudless), Release);
    if proxied {
        tracing::info!("Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation can run on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

/// `VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame generation: Streamline's
/// proxy of `swap_chain`, whose Present, ResizeBuffers and GetBuffer run
/// Streamline's hooks first (its common plugin frees what it retired and
/// keeps its video memory budget at each present; without it, it logs
/// "presentCommon() was not observed" after 60 upscalings and frees nothing
/// it retired). `swap_chain` itself if the switch is off, frame generation
/// owns the swap chain, or the upgrade fails.
pub(crate) fn present_hooked(swap_chain: IDXGISwapChain3) -> IDXGISwapChain3 {
    let (Some(plan), Some(sl)) = (PLAN.get(), SL.get()) else { return swap_chain };
    if !plan.asked.present_hook || !plan.dlss || !DLSS_READY.load(Acquire) || SWAP_CHAIN_PROXIED.load(Acquire) {
        return swap_chain;
    }
    let mut raw = swap_chain.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the swap chain.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == swap_chain.as_raw() {
        tracing::warn!(
            "Streamline: the swap chain was not upgraded: {} ({code}); presents stay unseen by Streamline",
            abi::result_name(code)
        );
        return swap_chain;
    }
    tracing::info!("Streamline: our swap chain is Streamline's proxy of it (VICTORY_STREAMLINE_PRESENT=1): it sees every present");
    PRESENT_HOOKED.store(true, Release);
    // SAFETY: the proxy's one reference, now ours; it implements the swap
    // chain interfaces up to IDXGISwapChain4 and holds the swap chain.
    unsafe { IDXGISwapChain3::from_raw(raw) }
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// The upscaling `up` asked for on the title's thread: DLSS records it at
/// this place of the title's list instead (or, with frame generation alone,
/// its inputs are noted there for the present); the title's own runs
/// otherwise.
pub fn upscale(up: &Upscale) -> Taken {
    // DLSS given up: the title's own upscaling alone, as in a start without NVIDIA's files.
    // Nothing is noted for frame generation (turned off with it, `ngx_evaluate_failed`): the
    // title's FidelityFX beside our frame generation stops the title on a check (+0x2219650).
    if DLSS_GIVEN_UP.load(Relaxed) {
        return Taken::No("the driver refused DLSS's upscalings (DLSS and frame generation are off for the run)");
    }
    let plan = PLAN.get();
    let dlss = plan.is_some_and(|p| p.dlss) && DLSS_READY.load(Acquire);
    // (FSR 3 frame generation reads the same inputs at the present.)
    let framegen = plan.is_some_and(|p| p.framegen) && FG_READY.load(Acquire) || fsr::noting();
    if !dlss && !framegen {
        return Taken::No(if plan.is_none() {
            "Streamline is not loaded"
        } else {
            "Streamline has no device yet, or its features did not start"
        });
    }
    if [COLOUR, DEPTH, MOTION, OUTPUT].iter().any(|&i| up.resources[i].0.is_null()) {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    }
    if up.camera.render.contains(&0) || up.camera.output.contains(&0) {
        return Taken::No("an empty render or output size");
    }
    if dlss && let Err(why) = validate(up) {
        return Taken::No(why);
    }
    let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
    let up = *up;
    let asked = crate::list::external(
        up.list,
        Box::new(move |host| {
            if framegen {
                note(host, &up, id);
            }
            dlss && evaluate(host, &up, id)
        }),
    );
    if !asked {
        return Taken::No("the title's list records nowhere (no host list)");
    }
    if dlss { Taken::Dlss } else { Taken::Noted }
}

/// The title's own upscaling ran for this reason.
pub fn forwarded() {
    FORWARDED.fetch_add(1, Relaxed);
}

/// What an upscaling's textures must be for DLSS, checked on the title's
/// thread (the title's own runs if not): host textures, in states they can
/// be in.
fn validate(up: &Upscale) -> Result<(), &'static str> {
    for (i, &(resource, state)) in up.resources.iter().enumerate() {
        if resource.is_null() || i == 5 {
            continue;
        }
        if !crate::resource::is_resource(resource) {
            return Err("a texture of the upscaling is no resource of ours");
        }
        let Some(copy) = crate::resource::host_copy(resource) else {
            return Err("a texture of the upscaling has no host copy (a buffer?)");
        };
        let wanted = if i == OUTPUT { plan::output_state(state) } else { plan::input_state(state) };
        if crate::host::legal_state(&copy.texture, wanted) != wanted {
            return Err(if i == OUTPUT {
                "the output cannot be written by a shader (no unordered access)"
            } else {
                "an input cannot be read by a shader"
            });
        }
    }
    Ok(())
}

/// Frame generation: what the present after this list's submission tags,
/// noted on the host list ([`submitted`] then makes it the latest).
fn note(host: &crate::host::HostList, up: &Upscale, id: u64) {
    let (Some(depth), Some(motion)) =
        (crate::resource::host_copy(up.resources[DEPTH].0), crate::resource::host_copy(up.resources[MOTION].0))
    else {
        return;
    };
    let mut pending = pending();
    pending.retain(|n| id.saturating_sub(n.id) < 16);
    pending.push(Noted { id, depth: Source::Host(depth), motion: Source::Host(motion), camera: up.camera, frame_ms: up.frame_ms });
    drop(pending);
    host.mark_upscale(id);
}

/// The inputs of an upscaling for frame generation.
struct Noted {
    id: u64,
    depth: Source,
    motion: Source,
    camera: plan::Camera,
    frame_ms: f32,
}

/// What FSR 3 frame generation reads at a present ([`fresh_inputs`]): depth
/// and motion vectors with the D3D12 states they are in then.
pub(crate) struct Inputs {
    pub(crate) depth: (ID3D12Resource, u32),
    pub(crate) motion: (ID3D12Resource, u32),
    pub(crate) camera: plan::Camera,
    pub(crate) frame_ms: f32,
}

impl Source {
    fn current(&self) -> (ID3D12Resource, u32) {
        match self {
            Source::Host(t) => (t.texture.clone(), t.state.load(Relaxed)),
            Source::Fixed(t, state) => (t.clone(), *state),
        }
    }
}

/// The latest upscaling submitted since the last present that took one, if
/// any (and from now on the last taken).
pub(crate) fn fresh_inputs() -> Option<Inputs> {
    let latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
    let n = latest.as_ref().filter(|n| n.id > PRESENTED_ID.load(Relaxed))?;
    PRESENTED_ID.store(n.id, Relaxed);
    Some(Inputs { depth: n.depth.current(), motion: n.motion.current(), camera: n.camera, frame_ms: n.frame_ms })
}

/// A texture frame generation reads at the present, and the state it is in
/// then: a title texture's host copy (in the state the lists submitted so
/// far left it in), or one of the check's ([`check`]) in a fixed state.
#[derive(Clone)]
enum Source {
    Host(Arc<crate::resource::HostTexture>),
    Fixed(ID3D12Resource, u32),
}

impl Source {
    fn tagged(&self) -> abi::Resource {
        match self {
            Source::Host(t) => abi::Resource::texture(t.texture.as_raw(), t.state.load(Relaxed)),
            Source::Fixed(t, state) => abi::Resource::texture(t.as_raw(), *state),
        }
    }
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Source {}

static PENDING: Mutex<Vec<Noted>> = Mutex::new(Vec::new());
/// The latest upscaling submitted, and the one the last present tagged.
static SUBMITTED: Mutex<Option<Noted>> = Mutex::new(None);
static PRESENTED_ID: AtomicU64 = AtomicU64::new(0);

fn pending() -> std::sync::MutexGuard<'static, Vec<Noted>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

/// A host list that recorded upscaling `id` is submitted (in submission
/// order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    let noted = {
        let mut pending = pending();
        let at = pending.iter().position(|n| n.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(noted) = noted {
        let mut latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        if latest.as_ref().is_none_or(|l| l.id < noted.id) {
            *latest = Some(noted);
        }
    }
}

/// DLSS in place of the title's upscaling, recorded into `host` (where the
/// title's list is now). Whether it recorded anything.
fn evaluate(host: &crate::host::HostList, up: &Upscale, id: u64) -> bool {
    let Some(plan) = PLAN.get() else { return false };
    let _all = step!("evaluate (the recording of DLSS in the title's list, on the thread that translates it)");
    crate::hotkeys::ensure_started();
    let camera = up.camera;
    let fail = |why: &str| {
        FAILED.fetch_add(1, Relaxed);
        tracing::warn!(id, "DLSS: the upscaling was not recorded: {why} (the output keeps what it had)");
        false
    };
    // The inputs as a compute shader's would be (aliased views, uploads of
    // title-written textures, depth twins), then in the states DLSS is told.
    let used = |i: usize| {
        !up.resources[i].0.is_null()
            && (i != REACTIVE || plan.asked.reactive)
            && (i != EXPOSURE || camera.flags & plan::FFX_AUTO_EXPOSURE == 0)
    };
    let mut textures: Textures = Default::default();
    for i in [COLOUR, DEPTH, MOTION, EXPOSURE, REACTIVE, OUTPUT] {
        if !used(i) {
            continue;
        }
        let (resource, state) = up.resources[i];
        if i != OUTPUT && crate::external::prepare_input(host, resource).is_none() {
            return fail("an input could not be prepared");
        }
        let wanted = if i == OUTPUT { plan::output_state(state) } else { plan::input_state(state) };
        let Some((texture, legal)) = crate::external::host_texture(host, resource, wanted) else {
            return fail("a texture has no host copy");
        };
        if legal != wanted {
            return fail("a texture cannot be in the state DLSS needs");
        }
        textures[i] = Some((texture, legal));
    }
    let recorded = match record(host.list.as_raw(), &textures, &camera, up.pre_exposure, id) {
        Ok(recorded) => recorded,
        Err(why) => return fail(&why),
    };
    crate::external::output_written(up.resources[OUTPUT].0);
    EVALUATED.fetch_add(1, Relaxed);
    let all = EVALUATED_ALL.fetch_add(1, Relaxed) + 1;
    if all == 1 {
        warm::first_real(&warm::Shape::of(&camera, recorded.mode));
    }
    budget::sr_seen(all, camera.output);
    crate::lowbudget::output_seen(camera.output);
    if all == 1 || recorded.changed {
        tracing::info!(
            render = ?camera.render,
            output = ?camera.output,
            mode = plan::sl_mode_name(recorded.mode),
            asked = plan.asked.mode.name(),
            preset = dlss_preset(),
            optimal = ?recorded.optimal,
            hdr = camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0,
            depth_inverted = camera.depth_inverted(),
            auto_exposure = textures[EXPOSURE].is_none(),
            reactive = textures[REACTIVE].is_some(),
            display_motion_vectors = camera.display_motion_vectors(),
            jitter = ?recorded.jitter,
            mvec_scale = ?recorded.mvec_scale,
            near = camera.near,
            far = camera.far,
            fov = camera.fov_y,
            formats = ?formats(&textures),
            evaluations = all,
            "DLSS: upscaling recorded in place of the title's FidelityFX"
        );
    }
    true
}

/// Streamline's answer "warning: out of VRAM".
const OUT_OF_VRAM: i32 = 39;

/// Colour, depth, motion vectors, exposure, reactive mask, (transparency),
/// output: the host textures DLSS is given and the states they are in.
type Textures = [Option<(ID3D12Resource, u32)>; 7];

fn formats(textures: &Textures) -> Vec<i32> {
    textures
        .iter()
        .flatten()
        .map(|(t, _)| {
            // SAFETY: a live texture.
            unsafe { t.GetDesc() }.Format.0
        })
        .collect()
}

/// What [`record`] recorded.
struct Recorded {
    mode: u32,
    optimal: Option<[u32; 2]>,
    /// Another mode or size than the last time.
    changed: bool,
    jitter: [f32; 2],
    mvec_scale: [f32; 2],
}

/// The DLSS evaluation of `textures` recorded into the open command list
/// `list`: the mode whose render size holds the title's, the options, the
/// frame's constants (frame `id` of the upscaling's viewport), the textures
/// as local tags. The textures are left in the states given.
fn record(list: *mut c_void, textures: &Textures, camera: &plan::Camera, pre_exposure: f32, id: u64) -> Result<Recorded, String> {
    let (Some(plan), Some(sl), Some(functions)) = (PLAN.get(), SL.get(), FUNCTIONS.get()) else {
        return Err("Streamline is not ready".into());
    };
    let (Some(optimal_of), Some(set_options)) = (functions.dlss_optimal, functions.dlss_set_options) else {
        return Err("no DLSS functions".into());
    };
    // (Timed with frame generation: its present shares this lock and
    // Streamline with the upscaling.)
    let began = plan.framegen.then(std::time::Instant::now);
    let _all = step!("record (lock, optimal sizes, options, constants, tags, slEvaluateFeature)");
    let lock_step = step!("record: waiting for the lock of Streamline's calls");
    let Some(mut calls) = calls_within(CALLS_WAIT) else {
        // (The thread that holds it is in a call of Streamline's that does not come back: the title's frame goes on with the output as
        // it was, and the present's own bound says the same of its side.)
        return Err("the lock the present shares with the upscalings stood held for 2 s".into());
    };
    drop(lock_step);
    if let Some(began) = began {
        spent(T_UPSCALE_LOCK, began);
    }
    let output = camera.output;
    let optimal = |calls: &mut Calls, mode: u32| -> Option<[u32; 2]> {
        if let Some(&(_, _, size)) = calls.optimal.iter().find(|(o, m, _)| *o == output && *m == mode) {
            return size;
        }
        let options = abi::DlssOptions::new(mode, output, dlss_preset());
        let mut settings = abi::DlssOptimalSettings::default();
        let _step = step!("slDLSSGetOptimalSettings (one mode, the first of each; 0 x 0 is a mode this output has none for)");
        // SAFETY: filled options and a structure to fill.
        let code = unsafe { optimal_of(&options, &mut settings) };
        let size = (code == 0 && settings.optimal_render_width > 0)
            .then_some([settings.optimal_render_width, settings.optimal_render_height]);
        calls.optimal.push((output, mode, size));
        size
    };
    let sizes: Vec<(u32, Option<[u32; 2]>)> = plan::MODES.iter().map(|&m| (m, optimal(&mut calls, m))).collect();
    let optimal_of_mode = |m: u32| sizes.iter().find(|s| s.0 == m).and_then(|s| s.1);
    let mode = plan::pick_mode(camera.render, output, optimal_of_mode)
        .ok_or_else(|| format!("no DLSS mode takes a {:?} render for a {output:?} output", camera.render))?;
    let mut options = abi::DlssOptions::new(mode, output, dlss_preset());
    options.pre_exposure = if pre_exposure > 0.0 { pre_exposure } else { 1.0 };
    options.color_buffers_hdr = abi::boolean(camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0);
    options.use_auto_exposure = abi::boolean(textures[EXPOSURE].is_none());
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    let options_step = step!("slDLSSSetOptions");
    // SAFETY: filled options for our viewport.
    let code = unsafe { set_options(&viewport, &options) };
    drop(options_step);
    if code != 0 {
        return Err(format!("slDLSSSetOptions: {} ({code})", abi::result_name(code)));
    }
    let changed = calls.last != Some((mode, camera.render, output));
    calls.last = Some((mode, camera.render, output));
    let token = frame_token(sl, id as u32).ok_or("no frame token")?;
    let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
    let constants_step = step!("slSetConstants (DLSS)");
    // SAFETY: constants for this frame and viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    drop(constants_step);
    if code != 0 {
        return Err(format!("slSetConstants: {} ({code})", abi::result_name(code)));
    }
    let kinds = [
        (COLOUR, abi::BUFFER_SCALING_INPUT_COLOR, camera.render),
        (DEPTH, abi::BUFFER_DEPTH, camera.render),
        (MOTION, abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        (EXPOSURE, abi::BUFFER_EXPOSURE, [1, 1]),
        (REACTIVE, abi::BUFFER_BIAS_CURRENT_COLOR_HINT, camera.render),
        (OUTPUT, abi::BUFFER_SCALING_OUTPUT_COLOR, output),
    ];
    let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = kinds
        .iter()
        .filter_map(|&(i, kind, size)| {
            textures[i].as_ref().map(|(t, state)| (abi::Resource::texture(t.as_raw(), *state), kind, size))
        })
        .collect();
    let mut tags: Vec<abi::ResourceTag> = resources
        .iter_mut()
        .map(|(r, kind, size)| abi::ResourceTag::new(r, *kind, abi::VALID_UNTIL_EVALUATE, abi::Extent::sized(*size)))
        .collect();
    let mut inputs: Vec<*const abi::BaseStructure> = vec![std::ptr::from_ref(&viewport.base)];
    inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));
    let evaluate_step = step!("slEvaluateFeature (DLSS; the first one with these sizes makes the feature, NGX and CUDA included)");
    // SAFETY: an open command list; inputs that live through the call.
    let code = unsafe { (sl.evaluate_feature)(abi::FEATURE_DLSS, token, inputs.as_ptr(), inputs.len() as u32, list) };
    drop(evaluate_step);
    if code != 0 {
        if code == OUT_OF_VRAM {
            // (The system's budget dipped under the card's use: the room is made for the next ones, `crate::lowbudget`.)
            crate::lowbudget::dlss_out_of_vram(
                crate::host::host().and_then(|h| h.video_memory_os()),
            );
        }
        return Err(format!("slEvaluateFeature: {} ({code})", abi::result_name(code)));
    }
    if let Some(began) = began {
        spent(T_UPSCALE, began);
    }
    Ok(Recorded { mode, optimal: optimal_of_mode(mode), changed, jitter: constants.jitter_offset, mvec_scale: constants.mvec_scale })
}

/// The title made its FidelityFX upscaler (`ffxCreateContext`), with `flags` (`FFX_*` of [`plan`]) for renders of up to `max_render`
/// and outputs of up to `max_output`: the sizes and flags it will upscale with, known 100 s before its first upscale dispatch.
/// `VICTORY_DLSS_WARM` ([`warm`]) makes what DLSS and frame generation make at their first use now, while the title loads.
/// Called from the title's thread; nothing is waited for.
pub fn upscaler_created(flags: u32, max_render: [u32; 2], max_output: [u32; 2]) {
    warm::created(flags, max_render, max_output);
}

/// The title's FidelityFX upscaler `context` is destroyed: what DLSS made
/// for it goes once submitted work has run.
pub fn upscaler_destroyed(context: usize) {
    let (Some(sl), true) = (SL.get(), DLSS_READY.load(Acquire)) else { return };
    let _ = context;
    warm::lost();
    crate::external::finish_submitted();
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    let mut calls = calls();
    // SAFETY: our viewport; nothing that names it is in flight.
    let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS, &viewport) };
    calls.last = None;
    tracing::info!(code, result = abi::result_name(code), "DLSS: the title's upscaler was destroyed; DLSS let go of its resources");
}

/// The title's interface composite where the interface is no plane of the
/// present (Series X): one triangle that blends the interface target
/// (3840x2160, premultiplied) over the frame's colour, with these vertex and
/// pixel shaders, the frame's last draw into the texture it presents. Seen
/// in every frame listing of 2026-11-26 (stock 3840x2160 output: once a
/// frame, after the scene's composite into the same texture) and bound from
/// frame 3 on in the 1440p runs with DLSS; `draw::State::native_frontend_viewport`
/// (DexNom's) names the same draw.
///
/// The two hashes (vertex, pixel) are not in the repository: they may come
/// from `VICTORY_INTERFACE_COMPOSITE=<vertex>,<pixel>`. Unset, the draw is
/// found by its shape ([`composite::classify`]); `=0` takes no draw for the
/// composite, so no colour without the interface is copied.
fn interface_composite() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let text = std::env::var("VICTORY_INTERFACE_COMPOSITE").unwrap_or_default();
        let hashes: Vec<String> = text.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect();
        if hashes.len() == 2 { hashes } else { Vec::new() }
    })
}

/// What the variable asks of the search for the composite, read once.
fn composite_search() -> composite::Search {
    static SEARCH: OnceLock<composite::Search> = OnceLock::new();
    *SEARCH.get_or_init(|| composite::search_of(std::env::var("VICTORY_INTERFACE_COMPOSITE").ok().as_deref()))
}

/// Whether `has` holds for every one of `hashes`, none being no match.
fn is_pair(hashes: &[String], has: impl Fn(&str) -> bool) -> bool {
    !hashes.is_empty() && hashes.iter().all(|hash| has(hash))
}

/// For the 1440p frontend's viewport (`draw::State::native_frontend_viewport`),
/// which does not need the hashes: with `VICTORY_INTERFACE_COMPOSITE` set the
/// pipeline must also be that pair (`has`: the pipeline has a stage with the
/// hash), unset it is a match.
pub(crate) fn composite_wanted(has: impl Fn(&str) -> bool) -> bool {
    let hashes = interface_composite();
    hashes.is_empty() || is_pair(hashes, has)
}

/// Whether draws are looked at for the colour without the interface: frame
/// generation runs on our swap chain and `VICTORY_FRAMEGEN_HUDLESS` is not 0.
#[inline]
pub(crate) fn hudless_wanted() -> bool {
    HUDLESS_WANTED.load(Relaxed) && HUDLESS_ASKED.load(Relaxed)
}

/// Whether the run can take the colour without the interface (the plan, the
/// proxied swap chain, the line of submissions).
static HUDLESS_WANTED: AtomicBool = AtomicBool::new(false);
/// Whether it is asked for now: on unless a hotkey or the in-process A/B
/// (`VICTORY_AB=..,VICTORY_FRAMEGEN_HUDLESS=0`) has it off ([`hudless_asked`],
/// at each present). Only copies and tags follow it, nothing the title sees.
static HUDLESS_ASKED: AtomicBool = AtomicBool::new(true);
/// The hotkey's half of what is asked ([`toggle_hudless`]).
static HUDLESS_KEY: AtomicBool = AtomicBool::new(true);

/// At a present: what is asked of the colour without the interface now (the
/// hotkey and the A/B). When it changes the copies not tagged yet are let go
/// (one made before it went off must not be taken for the first frame after
/// it comes back), and the change is said.
fn hudless_asked() {
    let asked = HUDLESS_KEY.load(Relaxed) && crate::ab::live_value!("VICTORY_FRAMEGEN_HUDLESS", bool, crate::ab::unless_zero);
    if HUDLESS_ASKED.swap(asked, Relaxed) != asked {
        lock(&HUD_PENDING).clear();
        lock(&HUD_SUBMITTED).clear();
        tracing::info!(asked, "DLSS Frame Generation: the colour without the interface is {} from here", if asked { "asked for" } else { "left out" });
    }
}

/// A hotkey: the colour without the interface off, or on again from the next
/// present; what is asked now.
pub(crate) fn toggle_hudless() -> bool {
    !HUDLESS_KEY.fetch_xor(true, Relaxed)
}

/// A hotkey: frame generation off, or on again at the amount the start asked
/// (2 if it asked none); what is asked now (0 off).
pub(crate) fn toggle_framegen() -> u32 {
    let times = if framegen_wanted() != 0 { 0 } else { framegen_on_amount() };
    set_framegen(times);
    times
}

/// The frames shown for each one rendered when frame generation is on: what is asked now, else the
/// start's, else 2.
fn framegen_on_amount() -> u32 {
    on_amount(framegen_wanted(), framegen_times())
}

/// [`framegen_on_amount`] from what is asked now and what the start asked.
fn on_amount(now: u32, start: u32) -> u32 {
    match (now, start) {
        (0, 0) => 2,
        (0, start) => start,
        (now, _) => now,
    }
}

/// A hotkey: the next DLSS model preset (default, j, k, l, m); the one asked now.
pub(crate) fn next_dlss_preset() -> u32 {
    let next = crate::hotkeys::next_preset(dlss_preset());
    PRESET_LIVE.store(next, Relaxed);
    next
}

/// The DLSS model preset the options name: the start's, until a hotkey turns it.
fn dlss_preset() -> u32 {
    match PRESET_LIVE.load(Relaxed) {
        u32::MAX => PLAN.get().map_or(0, |p| p.asked.preset),
        preset => preset,
    }
}

static PRESET_LIVE: AtomicU32 = AtomicU32::new(u32::MAX);

/// What the stats panel says of frame generation and the rest, a line of no
/// more than 40 characters; `None` where there is nothing of them in the run.
pub(crate) fn panel_line(fps: f64) -> Option<String> {
    if !DLSS_READY.load(Acquire) && !framegen_live() {
        return None;
    }
    let (per, live) = (shown_per_frame(), framegen_live());
    let hudless = if !HUDLESS_WANTED.load(Relaxed) { "NA" } else if HUDLESS_ASKED.load(Relaxed) { "ON" } else { "OFF" };
    Some(status_line(live, framegen_wanted(), per, fps, hudless, crate::hotkeys::preset_name(dlss_preset())))
}

/// The panel's line: `live` frame generation can change (it was planned), `wanted` what is asked of it, `per` the
/// frames shown for each one rendered.
fn status_line(live: bool, wanted: u32, per: u32, fps: f64, hudless: &str, preset: &str) -> String {
    let fg = match (live, wanted, per) {
        (false, ..) => "FG NA".to_owned(),
        (true, 0, _) => "FG OFF".to_owned(),
        (true, _, 0 | 1) => format!("FG {wanted}X"),
        (true, ..) => format!("FG {per}X SHOWN {:.0}", fps * f64::from(per)),
    };
    let preset = if preset == "default" { "DEF".to_owned() } else { preset.to_ascii_uppercase() };
    format!("{fg}  HUDLESS {hudless}  MODEL {preset}")
}

/// The presents made with frame generation planned, and the frames shown for them (a present with it off is one).
pub(crate) fn displayed_counts() -> (u64, u64) {
    (PRESENTS_ALL.load(Relaxed), DISPLAYED_ALL.load(Relaxed))
}

static PRESENTS_ALL: AtomicU64 = AtomicU64::new(0);
static DISPLAYED_ALL: AtomicU64 = AtomicU64::new(0);

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [std::sync::atomic::AtomicUsize; 4] = [const { std::sync::atomic::AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
struct Copied {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    texture: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Copied {}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The two textures the copies go to in turn (a present reads one while the
/// next frame's lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: [ID3D12Resource; 2],
}

// SAFETY: as above.
unsafe impl Send for HudlessTextures {}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

// Since the last line about it (every ten seconds): copies recorded, presents
// tagged with one, presents with frame generation on that had none, composite
// draws, those after a copy in their list, draws of other pipelines into a
// presented texture.
static HUD_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Over the whole run: copies recorded, presents with frame generation on
/// (and the interface not a plane) that had none.
static HUD_EVER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The presents without a copy, none made yet, after which the search for the
/// composite says it found nothing.
const NO_COPY_AFTER: u64 = 120;

/// Whether the search for the composite has found nothing after `missing`
/// presents that had no copy (`copies` made so far).
fn no_copy_due(missing: u64, copies: u64) -> bool {
    missing == NO_COPY_AFTER && copies == 0
}

/// At a present with no copy: after [`NO_COPY_AFTER`] of them with none ever
/// made, once, what was searched for and that the run goes on without it.
fn no_copy_note(missing: u64, copies: u64) {
    if !no_copy_due(missing, copies) {
        return;
    }
    let how = match composite_search() {
        composite::Search::Shape => "no draw into a presented texture has the shape of the interface composite (one triangle blending an interface-sized 8-bit texture over the frame; the pipelines that draw there are named above with the fact that rules each out)",
        composite::Search::Hashes => "the pipeline VICTORY_INTERFACE_COMPOSITE names did not draw into a presented texture",
        composite::Search::Off => "VICTORY_INTERFACE_COMPOSITE=0 takes no draw for it",
    };
    tracing::info!(
        presents = missing,
        "DLSS Frame Generation: no colour without the interface is copied: {how}; frame generation goes on without it, so the generated frames carry the interface with the scene (VICTORY_FRAMEGEN_HUDLESS=0 hides this)"
    );
}
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`: one
/// triangle, one instance), the target as it is now, the frame without the
/// interface, is copied into a texture of ours, recorded into `list` in
/// front of the draw; the present after the list's submission tags it as
/// the colour without the interface. One copy a list. Other pipelines that
/// draw into a presented texture are named in the log once each: the
/// interface is in the copy if one of them draws it before the composite.
///
/// The composite is the pipeline `VICTORY_INTERFACE_COMPOSITE` names, or,
/// with it unset, the draw whose shape `facts` (what the draw state says of
/// this draw, asked for only for a triangle) gives it ([`composite::classify`]).
pub(crate) fn before_target_draw(
    list: &crate::host::HostList,
    target: crate::object::This,
    pipeline: &crate::pipeline::host::HostPipeline,
    triangle: bool,
    facts: impl FnOnce() -> composite::Facts,
) {
    let search = composite_search();
    if search == composite::Search::Off {
        return;
    }
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Relaxed) == shown) {
        return;
    }
    let mut seen_facts = None;
    let mut found = if search == composite::Search::Hashes {
        let by_hashes = triangle && is_pair(interface_composite(), |hash| pipeline.stages.iter().any(|s| s.shader.hash == hash));
        by_hashes.then_some("the pipeline named by VICTORY_INTERFACE_COMPOSITE")
    } else {
        None
    };
    let mut miss = None;
    if search == composite::Search::Shape && triangle {
        let drawn = facts();
        match composite::classify(&drawn) {
            Ok(how) => found = Some(how.text()),
            Err(why) => miss = Some(why.text()),
        }
        seen_facts = Some(drawn);
    }
    let is_composite = found.is_some();
    if !is_composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                not_the_composite = miss.unwrap_or("not asked for by its shape"),
                facts = ?seen_facts,
                after_the_copy_in_its_list = list.hudless() != 0,
                "DLSS Frame Generation: this pipeline draws into the texture the title presents (the scene's composite does; an interface drawn here before the interface composite would be in the colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Relaxed);
        return;
    }
    let began = std::time::Instant::now();
    let id = HUD_NEXT_ID.fetch_add(1, Relaxed) + 1;
    let Some(copy) = hudless_texture(texture, id) else { return };
    // The target as a copy's source: the composite's own preparation makes
    // it a render target again.
    const COPY_SOURCE: u32 = 0x800;
    crate::list::ensure_state(list, target, COPY_SOURCE);
    // SAFETY: an open list; the source is in the copy source state in it,
    // ours stays a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    list.keep(&copy);
    list.keep(texture);
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown, texture: copy });
    drop(pending);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Relaxed);
    HUD_EVER[0].fetch_add(1, Relaxed);
    spent(T_COPY, began);
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    once!(
        info,
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        pipeline = %pipeline.name,
        state = %pipeline.state,
        found = found.unwrap_or_default(),
        facts = ?seen_facts,
        "DLSS Frame Generation: the colour without the interface is copied in front of the title's interface composite (first time)"
    );
}

/// One of the two textures the colour without the interface is copied to
/// (copy `id`'s), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        once!(
            warn,
            format = desc.Format.0,
            levels = desc.MipLevels,
            samples = desc.SampleDesc.Count,
            "DLSS Frame Generation: the presented texture cannot be copied for the colour without the interface; none is tagged"
        );
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut textures = lock(&HUD_TEXTURES);
    if textures.as_ref().is_none_or(|t| t.size != size || t.format != format.0) {
        let device = &crate::host::host()?.device;
        let make = || texture(device, size, format, D3D12_RESOURCE_FLAG_NONE, COPY_DEST);
        match (make(), make()) {
            (Ok(a), Ok(b)) => *textures = Some(HudlessTextures { size, format: format.0, textures: [a, b] }),
            (Err(e), _) | (_, Err(e)) => {
                once!(warn, error = %e, "DLSS Frame Generation: no texture for the colour without the interface; none is tagged");
                return None;
            }
        }
    }
    textures.as_ref().map(|t| t.textures[(id % 2) as usize].clone())
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn hudless_submitted(id: u64) {
    let copied = {
        let mut pending = lock(&HUD_PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let mut submitted = lock(&HUD_SUBMITTED);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface.
fn hudless_for(shown: &ID3D12Resource) -> Option<ID3D12Resource> {
    let shown = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Relaxed) == shown) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Relaxed) as usize % SHOWN.len()].store(shown, Relaxed);
    }
    let mut submitted = lock(&HUD_SUBMITTED);
    let first = submitted.iter().position(|c| c.target == shown).map(|i| submitted.remove(i));
    submitted.retain(|c| c.target != shown);
    first.map(|c| c.texture)
}

/// The planes a present shows (Series S: the scene and the interface over
/// it), the host states they are in, and the back buffer's size.
pub(crate) struct Planes<'a> {
    pub base: (&'a ID3D12Resource, u32),
    pub overlay: Option<(&'a ID3D12Resource, u32)>,
    pub size: [u32; 2],
}

/// The size of the depth and motion vectors of the last upscaling (the larger of the two, 0: none yet).
static MVEC_DEPTH: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Asks Streamline what frame generation takes of the card's memory for a colour of `planes.size` and
/// `generated` frames for each one rendered, once for each size and amount (`budget::fg_estimated` keeps
/// the answer, or a size-based figure when it gives none). Nothing is allocated by the question.
fn framegen_estimate(get_state: abi::SlDlssgGetState, planes: &Planes<'_>, generated: u32) {
    let key = budget::fg_key(planes.size, generated);
    if !budget::fg_stale(key) {
        return;
    }
    let (width, height) = (MVEC_DEPTH[0].load(Relaxed), MVEC_DEPTH[1].load(Relaxed));
    let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
    options.num_frames_to_generate = generated;
    options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF | abi::DLSSG_REQUEST_VRAM_ESTIMATE;
    options.num_back_buffers = crate::host::BUFFERS;
    options.color_width = planes.size[0];
    options.color_height = planes.size[1];
    options.mvec_depth_width = if width == 0 { planes.size[0] } else { width };
    options.mvec_depth_height = if height == 0 { planes.size[1] } else { height };
    // SAFETY: the description of a live texture.
    options.color_buffer_format = unsafe { planes.base.0.GetDesc() }.Format.0 as u32;
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let mut state = abi::DlssgState::default();
    let _step = step!("slDLSSGGetState (the VRAM estimate for a size and amount)");
    // SAFETY: a structure to fill and options that live through the call.
    let code = unsafe { get_state(&viewport, &mut state, &options) };
    let own = (code == 0 && state.estimated_vram_usage_in_bytes > 0).then_some(state.estimated_vram_usage_in_bytes);
    budget::fg_estimated(key, own, planes.size, generated, code);
}

/// What [`present_begins`] began, for [`present_ends`].
pub(crate) struct Presenting {
    token: *mut abi::FrameToken,
    frame: u32,
    /// The markers of the title's side were sent from the title's thread ([`title_markers`]).
    titled: bool,
}

/// Before our swap chain's Present of title frame `frame`: with frame
/// generation, the frame's latency markers, constants and tags, and whether
/// frame generation runs on it (it does when an upscaling was submitted
/// since the last present).
pub(crate) fn present_begins(frame: u64, planes: Planes<'_>) -> Option<Presenting> {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return None;
    }
    crate::hotkeys::ensure_started();
    // The tagged textures' states are those the submissions before this
    // present left: only the line of submissions orders the two.
    if !crate::queue::line_on() && !CHECKING.load(Relaxed) {
        HUDLESS_WANTED.store(false, Relaxed);
        once!(warn, "DLSS Frame Generation: the line of submissions did not start; frame generation stays off");
        return None;
    }
    // (The hotkey's and the A/B's say on the colour without the interface.)
    hudless_asked();
    // Where the interface is no plane of its own (Series X): the copy of
    // this texture taken in front of the title's interface composite.
    let hudless = if planes.overlay.is_none() && hudless_wanted() { hudless_for(planes.base.0) } else { None };
    let (sl, functions) = (SL.get()?, FUNCTIONS.get()?);
    let (set_options, marker) = (functions.dlssg_set_options?, functions.pcl_set_marker?);
    let _all = step!("present_begins (markers, constants, tags, options of frame generation, on the presenting thread)");
    let began = std::time::Instant::now();
    let frame = frame as u32;
    let token = frame_token(sl, frame)?;
    let mark = |m: u32| {
        let began = std::time::Instant::now();
        // SAFETY: a marker for a token of ours.
        unsafe { marker(m, token) };
        diag::marker();
        spent(T_MARKERS, began);
    };
    // `VICTORY_FRAMEGEN_FOCUS`: Streamline's plugin generates frames only for a window it takes as the foreground
    // one (see `diag`); with the window parked by an unattended run, its modules are told it is.
    static FOCUS: std::sync::Once = std::sync::Once::new();
    FOCUS.call_once(|| {
        if diag::focus_wanted() {
            diag::spoof_foreground();
        }
    });
    let titled = title_markers();
    let lock_began = std::time::Instant::now();
    let Some(mut calls) = calls_within(CALLS_WAIT) else {
        once!(warn, "DLSS Frame Generation: the lock of Streamline's calls stood held for 2 s at a present (a call of Streamline's does not come back): this present goes without frame generation");
        return None;
    };
    crate::stallmark::step(crate::stallmark::SL_LOCK, lock_began);
    if titled {
        // The simulation's markers came from the title's thread ([`title_sim_end`], [`title_sim_start`]); here is
        // the submission: from the end of the last present to this one, what our line sends to the card.
        if calls.simulating != Some(frame) {
            mark(abi::RENDER_SUBMIT_START);
        }
        calls.simulating = None;
        mark(abi::RENDER_SUBMIT_END);
    } else {
        if calls.simulating != Some(frame) {
            mark(abi::SIMULATION_START);
        }
        calls.simulating = None;
        mark(abi::SIMULATION_END);
        mark(abi::RENDER_SUBMIT_START);
        mark(abi::RENDER_SUBMIT_END);
    }
    let fresh = {
        let latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        latest
            .as_ref()
            .filter(|n| n.id > PRESENTED_ID.load(Relaxed))
            .map(|n| (n.id, n.depth.clone(), n.motion.clone(), n.camera))
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // (`VICTORY_DLSS_WARM`: frame generation's memory is made now, while the title loads, with it off.)
    if warm::fg_due() {
        warm::fg_run(sl, set_options, planes.size, framegen_wanted(), calls.framegen_on);
    }
    diag::present(fresh.is_some());
    let on = if let Some((id, depth, motion, camera)) = fresh {
        PRESENTED_ID.store(id, Relaxed);
        let plan = PLAN.get()?;
        let tags_began = std::time::Instant::now();
        // (Frame generation reads the camera's planes and matrices: the
        // nearer plane is the near one, whichever way the title names them.)
        let camera = camera.planes_in_order();
        let (depth_size, motion_size) = (camera.render, camera.motion_size());
        MVEC_DEPTH[0].store(depth_size[0].max(motion_size[0]), Relaxed);
        MVEC_DEPTH[1].store(depth_size[1].max(motion_size[1]), Relaxed);
        let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
        let constants_step = step!("slSetConstants (frame generation)");
        // SAFETY: constants for this frame and viewport.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        drop(constants_step);
        diag::constants(code);
        if code != 0 {
            once!(warn, "frame generation: slSetConstants: {} ({code})", abi::result_name(code));
        }
        let mut resources = vec![
            (depth.tagged(), abi::BUFFER_DEPTH, camera.render),
            (motion.tagged(), abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        ];
        let interface_size = planes.overlay.map(|(over, _)| {
            // SAFETY: a live texture.
            let desc = unsafe { over.GetDesc() };
            [desc.Width, u64::from(desc.Height)]
        });
        // Two planes: the scene is the colour without the interface, the
        // interface plane its colour and alpha (premultiplied, as `compose`
        // blends it).
        if let Some((over, over_state)) = planes.overlay {
            resources.push((abi::Resource::texture(planes.base.0.as_raw(), planes.base.1), abi::BUFFER_HUDLESS_COLOR, planes.size));
            resources.push((abi::Resource::texture(over.as_raw(), over_state), abi::BUFFER_UI_COLOR_AND_ALPHA, planes.size));
            once!(
                info,
                "DLSS Frame Generation: the title's interface is a plane of its present (Series S): the scene plane is tagged as the colour without the interface and the interface plane as the interface, so no copy is taken and none is needed"
            );
        } else if let Some(copy) = &hudless {
            // One plane with the interface drawn into it: the copy taken in
            // front of the interface composite (ours, always a copy's
            // destination; Streamline holds it until the tags of the frame
            // go).
            resources.push((abi::Resource::texture(copy.as_raw(), COPY_DEST), abi::BUFFER_HUDLESS_COLOR, planes.size));
            HUD_COUNTS[HUD_TAGGED].fetch_add(1, Relaxed);
        } else if hudless_wanted() {
            HUD_COUNTS[HUD_MISSING].fetch_add(1, Relaxed);
            no_copy_note(HUD_EVER[1].fetch_add(1, Relaxed) + 1, HUD_EVER[0].load(Relaxed));
        }
        let tags: Vec<abi::ResourceTag> = resources
            .iter_mut()
            .map(|(r, kind, size)| abi::ResourceTag::new(r, *kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(*size)))
            .collect();
        let tags_step = step!("slSetTagForFrame (frame generation: depth, motion vectors, interface planes)");
        // SAFETY: tags of live textures in the states they are in at the
        // present (the line of submissions sends the present after them).
        let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
        drop(tags_step);
        diag::tags(tags.len(), code, false);
        crate::stallmark::step(crate::stallmark::SL_TAGS, tags_began);
        if code != 0 {
            once!(warn, "frame generation: slSetTagForFrame: {} ({code})", abi::result_name(code));
        }
        once!(
            info,
            render = ?camera.render,
            output = ?camera.output,
            back_buffer = ?planes.size,
            interface_plane = planes.overlay.is_some(),
            interface_size = ?interface_size,
            interface_free_copy = hudless.is_some(),
            depth_state = format_args!("{:#x}", resources[0].0.state),
            motion_state = format_args!("{:#x}", resources[1].0.state),
            near = constants.camera_near,
            far = constants.camera_far,
            fov = constants.camera_fov,
            depth_inverted = camera.depth_inverted(),
            jitter = ?constants.jitter_offset,
            mvec_scale = ?constants.mvec_scale,
            "DLSS Frame Generation: first frame with depth and motion vectors tagged"
        );
        code == 0
    } else {
        if calls.framegen_on {
            // No upscaling this frame (a menu, a load): what was tagged may
            // no longer hold what it did.
            let tags = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_HUDLESS_COLOR, abi::BUFFER_UI_COLOR_AND_ALPHA]
                .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::default()));
            // SAFETY: null tags.
            let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            diag::tags(tags.len(), code, true);
        }
        false
    };
    // What is asked right now (the F1 menu changes it while the title runs): off, or the frames
    // shown for each one rendered. The swap chain stays Streamline's proxy either way.
    // `VICTORY_FRAMEGEN_CYCLE=<presents>` (a check with nobody at the keys): the amount is asked
    // anew every that many presents, in turn 2, 4, off and 6, as the settings menu would.
    static CYCLE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let every = *CYCLE.get_or_init(|| std::env::var("VICTORY_FRAMEGEN_CYCLE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if every > 0 {
        static PRESENTS: AtomicU32 = AtomicU32::new(0);
        let n = PRESENTS.fetch_add(1, Relaxed);
        if n.is_multiple_of(every) {
            set_framegen([2, 4, 0, 6][(n / every % 4) as usize]);
        }
    }
    // (`VICTORY_AB=..,VICTORY_FRAMEGEN_LIVE`: off in the A phases, on in the B phases, whatever the hotkey says.)
    let wanted = match crate::ab::pick("VICTORY_FRAMEGEN_LIVE") {
        Some(true) => framegen_on_amount(),
        Some(false) => 0,
        None => framegen_wanted(),
    };
    // (`VICTORY_FRAMEGEN_BUDGET`: what frame generation will take of the card's memory, as Streamline
    // says it for this size and amount; and no switch-on right after an answer 39, see `budget`.)
    if budget::on()
        && let Some(get_state) = functions.dlssg_get_state
    {
        let amount = if wanted != 0 { wanted } else { framegen_on_amount() };
        let state_began = std::time::Instant::now();
        framegen_estimate(get_state, &planes, amount.max(2) - 1);
        crate::stallmark::step(crate::stallmark::SL_STATE, state_began);
    }
    let on = on && wanted != 0 && !budget::held_back(crate::host::now_ms(), || crate::host::host().and_then(|h| h.video_memory_os()));
    // Streamline said that a worker of its own timed out (HANG41, `pacer`): frame generation is off for a while and asked again after.
    let on = on && !pacer_hold(frame);
    let times = if on { wanted } else { 0 };
    if on != calls.framegen_on || times != calls.framegen_times {
        let mut options = abi::DlssgOptions::new(if on { framegen_mode() } else { abi::DLSSG_OFF });
        // `VICTORY_FRAMEGEN_X=2..6`: frames shown for each one rendered (2 unless set), no more
        // than this card and driver generate (the state says how many: 5 on an RTX 50).
        let mut generated = wanted.max(2) - 1;
        if on
            && generated > 1
            && let Some(get_state) = functions.dlssg_get_state
        {
            let mut state = abi::DlssgState::default();
            // SAFETY: a structure to fill, no options.
            let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
            let most = if code == 0 { state.num_frames_to_generate_max.max(1) } else { 1 };
            if generated > most {
                tracing::warn!(asked = generated + 1, given = most + 1, "DLSS Frame Generation: more frames asked than this card generates");
                generated = most;
            }
        }
        options.num_frames_to_generate = generated;
        FG_TIMES.store(generated + 1, Relaxed);
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = crate::host::BUFFERS;
        options.color_width = planes.size[0];
        options.color_height = planes.size[1];
        options.on_error_callback = Some(present_error);
        let used_before = if on && budget::on() { crate::host::host().and_then(|h| h.video_memory_os()) } else { None };
        let options_step = if on { step!("slDLSSGSetOptions (on)") } else { step!("slDLSSGSetOptions (off)") };
        // SAFETY: filled options for viewport 0, on the presenting thread.
        let options_began = std::time::Instant::now();
        let code = unsafe { set_options(&viewport, &options) };
        drop(options_step);
        crate::stallmark::step(crate::stallmark::SL_SET_OPTIONS, options_began);
        crate::stallmark::event(crate::stallmark::FRAMEGEN_SWITCHED);
        diag::options(code);
        tracing::info!(frame, on, times = generated + 1, code, result = abi::result_name(code), "DLSS Frame Generation switched");
        // 39, "warning: out of VRAM": the options are set all the same, with the card's memory
        // past its budget. Taken as set: asked again at every present (1,828 times in one
        // run, after the menu's 3X on a full 12 GB card) it showed no generated frame at all.
        if code == 39 && on && budget::on() {
            // Taken as set, it showed no generated frame at all (above): off again at once, without
            // keeping what it made, the room backed off, and asked again after a wait.
            let mut off = abi::DlssgOptions::new(abi::DLSSG_OFF);
            off.num_back_buffers = crate::host::BUFFERS;
            off.color_width = planes.size[0];
            off.color_height = planes.size[1];
            off.on_error_callback = Some(present_error);
            // SAFETY: filled options for viewport 0, on the presenting thread.
            unsafe { set_options(&viewport, &off) };
            budget::out_of_vram(crate::host::now_ms(), crate::host::host().and_then(|h| h.video_memory_os()), generated + 1);
            calls.framegen_on = false;
            calls.framegen_times = 0;
            FG_PER.store(1, Relaxed);
        } else if code == 39 {
            tracing::warn!(times = generated + 1, "DLSS Frame Generation is on with the card's memory past its budget: frames may come unevenly (the launcher leaves it room when it is on from the start; VICTORY_FRAMEGEN_BUDGET does)");
        }
        if code == 0 && on && budget::on() {
            budget::switched_on(used_before.map_or(0, |m| m[1]));
        }
        if code == 0 || (code == 39 && !(on && budget::on())) {
            calls.framegen_on = on;
            // What was asked (the driver may give fewer): not set again until that changes.
            calls.framegen_times = times;
            if !on {
                FG_PER.store(1, Relaxed);
            }
        }
    }
    if calls.framegen_on {
        FG_ON.fetch_add(1, Relaxed);
        // What it takes of the card's memory: before its first present and
        // some seconds of presents later.
        let presents = FG_ON_ALL.fetch_add(1, Relaxed) + 1;
        if (presents == 1 || presents == 240)
            && !CHECKING.load(Relaxed)
            && let Some(host) = crate::host::host()
        {
            host.log_video_memory(if presents == 1 {
                "right before the first present with frame generation on"
            } else {
                "240 presents with frame generation on later"
            });
            if presents == 240
                && budget::on()
                && let Some([_, used, ..]) = host.video_memory_os()
            {
                budget::measured(used);
            }
        }
    } else {
        FG_OFF.fetch_add(1, Relaxed);
    }
    drop(calls);
    mark(abi::PRESENT_START);
    spent(T_BEFORE, began);
    Some(Presenting { token, frame, titled })
}

/// `VICTORY_FG_MODE=auto`: DLSS Frame Generation's `eAuto` (Streamline paces and decides when to generate) in place
/// of `eOn`; a comparison for the pilot, off unless asked. Read once.
fn framegen_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| {
        let auto = std::env::var("VICTORY_FG_MODE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("auto"));
        if auto {
            tracing::info!("DLSS Frame Generation: mode eAuto (VICTORY_FG_MODE=auto): Streamline's own pacing, and its own choice of when to generate");
        }
        if auto { abi::DLSSG_AUTO } else { abi::DLSSG_ON }
    })
}

/// `VICTORY_REFLEX_SLEEP=1`: the title's thread calls `slReflexSleep` before each frame's simulation begins (the way
/// Streamline's guide paces a title: it blocks until the driver's best time to start from the render and queue times
/// it measured), with Reflex reading the markers. Implies [`title_markers`]. Read once, at the start.
fn reflex_sleep_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFLEX_SLEEP").is_some_and(|v| v == "1"))
}

/// `VICTORY_FG_MARKERS=1` (live in the A/B): the latency markers are sent where each thing happens. Streamline's
/// frame pacing reads them (the frame's simulation, its submission and its present, by the frame's index), and our
/// present job, which runs on the line's thread behind the title, used to send all six in a row: a simulation as long
/// as the whole frame, a submission of no length. With this: the simulation's end from the title's thread when it
/// calls Present, its next start when that call returns, and the submission's start and end from the line's thread
/// around the frame's sends (the last present's end to this present's start).
pub(crate) fn title_markers() -> bool {
    reflex_sleep_asked() || crate::ab::live_flag!("VICTORY_FG_MARKERS")
}

/// The title's thread calls Present for frame `frame`: its simulation is over.
pub(crate) fn title_sim_end(frame: u64) {
    title_mark(frame, abi::SIMULATION_END, false);
}

/// The title's Present for the frame before `frame` returned: `frame`'s simulation begins.
pub(crate) fn title_sim_start(frame: u64) {
    title_mark(frame, abi::SIMULATION_START, true);
}

fn title_mark(frame: u64, which: u32, sleep: bool) {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) || !title_markers() {
        return;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    let Some(marker) = functions.pcl_set_marker else { return };
    let began = std::time::Instant::now();
    let Some(token) = frame_token(sl, frame as u32) else { return };
    if sleep && let Some(sleeps) = functions.reflex_sleep {
        let slept = std::time::Instant::now();
        // SAFETY: a token of ours, before the frame's first marker.
        let code = unsafe { sleeps(token) };
        spent(T_SLEEP, slept);
        if code != 0 {
            once!(warn, "frame generation: slReflexSleep: {} ({code})", abi::result_name(code));
        }
    }
    // SAFETY: a marker for a token of ours.
    unsafe { marker(which, token) };
    diag::marker();
    spent(T_TITLE_MARKS, began);
}

/// The sync interval of our swap chain's Present: 1 with `VICTORY_FG_SYNC=1` (live in the A/B) while frame
/// generation is on, so Streamline's pacer lines its frames up with the display's vertical blanks; 0 otherwise.
pub(crate) fn present_interval() -> u32 {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return 0;
    }
    u32::from(crate::ab::live_flag!("VICTORY_FG_SYNC") && calls_within(CALLS_WAIT).is_some_and(|c| c.framegen_on))
}

// Since the last frame-rate line, microseconds: on the presenting thread
// before the present (of them in the latency markers), in the present call
// (and the longest), after it (of them asking frame generation's state); on
// the threads that record upscalings, recording one (of them waiting for our
// lock); recording the copy of the colour without the interface.
static TIMES: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const T_BEFORE: usize = 0;
const T_MARKERS: usize = 1;
const T_PRESENT: usize = 2;
const T_PRESENT_LONGEST: usize = 3;
const T_AFTER: usize = 4;
const T_STATE: usize = 5;
const T_UPSCALE: usize = 6;
const T_UPSCALE_LOCK: usize = 7;
const T_COPY: usize = 8;
/// The title's thread: in the markers it sends there ([`title_markers`]), and asleep in `slReflexSleep`.
const T_TITLE_MARKS: usize = 9;
const T_SLEEP: usize = 10;

fn spent(slot: usize, since: std::time::Instant) {
    TIMES[slot].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
}

/// When the present call of a frame [`present_begins`] began begins: `None`
/// without frame generation (nothing is timed then).
pub(crate) fn present_called(presenting: &Option<Presenting>) -> Option<std::time::Instant> {
    presenting.is_some().then(std::time::Instant::now)
}

/// The present call that began at `called` returned.
pub(crate) fn present_returned(called: Option<std::time::Instant>) {
    if let Some(called) = called {
        let took = called.elapsed().as_micros() as u64;
        TIMES[T_PRESENT].fetch_add(took, Relaxed);
        TIMES[T_PRESENT_LONGEST].fetch_max(took, Relaxed);
        // (The first presents of each kind and any slow one: the present that first has frame generation on is where it makes what
        // it did not make before.)
        static USES: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
        let on = FG_ON_ALL.load(Relaxed) > 0;
        let nth = USES[usize::from(on)].fetch_add(1, Relaxed) + 1;
        let took_ms = took as f64 / 1000.0;
        if steps::said(nth, took_ms) {
            let ended = crate::host::now_ms();
            steps::say(
                if on { "swap chain Present call (frame generation has been on)" } else { "swap chain Present call (frame generation not on yet)" },
                ended.saturating_sub(took_ms.round() as u64),
                took_ms,
                nth,
            );
        }
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "DLSS Frame Generation: a present failed");
}

/// Frames shown for each one rendered with frame generation on, as asked at the start:
/// `VICTORY_FRAMEGEN_X=2..6` (2 unless set); 0: ready but off until the settings menu asks.
fn framegen_times() -> u32 {
    static TIMES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TIMES.get_or_init(|| {
        std::env::var("VICTORY_FRAMEGEN_X").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(2, |n| if n == 0 { 0 } else { n.clamp(2, 6) })
    })
}

/// Frames shown for each one rendered, as last given to frame generation.
static FG_TIMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);

/// What is asked of frame generation now: 0 off, 2..6 frames shown for each one rendered;
/// `u32::MAX`: not asked yet (then [`framegen_times`], the start's).
static FG_WANTED: AtomicU32 = AtomicU32::new(u32::MAX);
/// Frames frame generation showed for the last frame presented (1 while it is off).
static FG_PER: AtomicU32 = AtomicU32::new(1);

fn framegen_wanted() -> u32 {
    match FG_WANTED.load(Relaxed) {
        u32::MAX => framegen_times(),
        n => n,
    }
}

/// Frame generation is planned for this run: Streamline gave it and the device hand-over made the queue.
/// (The swap chain may still fail to be made through its proxy; [`framegen_live`] says it was.)
pub(crate) fn framegen_planned() -> bool {
    FG_READY.load(Acquire)
}

/// Whether frame generation can be switched and changed while the title runs: it was planned
/// at the start, so our swap chain is Streamline's proxy (the F1 menu asks).
pub(crate) fn framegen_live() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire) || fsr::live_swap_chain()
}

/// Which frame generation the presents have: DLSS's, AMD's FSR 3, or none.
pub(crate) fn framegen_kind() -> Option<&'static str> {
    if FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire) {
        Some("DLSS")
    } else if fsr::live_swap_chain() {
        Some("FSR 3")
    } else {
        None
    }
}

/// Asks frame generation off (0) or for `times` frames shown for each one rendered (2..6;
/// FSR 3 frame generation shows 2 for any of them), from the next present on.
pub(crate) fn set_framegen(times: u32) {
    FG_WANTED.store(if times == 0 { 0 } else { times.clamp(2, 6) }, Relaxed);
    tracing::info!(times, kind = framegen_kind().unwrap_or("none"), "frame generation: asked (hotkey, settings menu or check)");
}

/// For the frame-rate texts: frames shown for each one rendered (1 without frame generation).
pub(crate) fn shown_per_frame() -> u32 {
    fsr::shown_per_frame().unwrap_or_else(|| FG_PER.load(Relaxed).max(1))
}

/// After our swap chain's Present: the frame's last marker, the next
/// frame's first, and what frame generation reports.
pub(crate) fn present_ends(presenting: Option<Presenting>) {
    let Some(Presenting { token, frame, titled }) = presenting else { return };
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    let (Some(marker), Some(get_state)) = (functions.pcl_set_marker, functions.dlssg_get_state) else { return };
    let began = std::time::Instant::now();
    // SAFETY: a marker for this frame's token.
    unsafe { marker(abi::PRESENT_END, token) };
    diag::marker();
    let Some(mut calls) = calls_within(CALLS_WAIT) else {
        once!(warn, "DLSS Frame Generation: the lock of Streamline's calls stood held for 2 s after a present: the frame's state is not read");
        return;
    };
    if let Some(next) = frame_token(sl, frame.wrapping_add(1)) {
        // SAFETY: as above, for the next frame.
        unsafe { marker(if titled { abi::RENDER_SUBMIT_START } else { abi::SIMULATION_START }, next) };
        diag::marker();
        calls.simulating = Some(frame.wrapping_add(1));
    }
    spent(T_MARKERS, began);
    // Frames shown for this present: one, or what frame generation says it presented.
    let mut shown = 1;
    // (Off, the state is read every 16th present for the state line: what it says without frame generation.)
    static READS: AtomicU32 = AtomicU32::new(0);
    let read_off = !calls.framegen_on && READS.fetch_add(1, Relaxed) % 16 == 0;
    if read_off {
        let mut state = abi::DlssgState::default();
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: a structure to fill, no options.
        if unsafe { get_state(&viewport, &mut state, std::ptr::null()) } == 0 {
            diag::state(&state);
        }
    }
    if calls.framegen_on {
        let mut state = abi::DlssgState::default();
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        let asked = std::time::Instant::now();
        // SAFETY: a structure to fill, no options (no estimate asked).
        let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
        spent(T_STATE, asked);
        if code == 0 {
            diag::state(&state);
            shown = u64::from(state.num_frames_actually_presented).max(1);
            FG_PER.store(state.num_frames_actually_presented.max(1), Relaxed);
            FG_SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
            FG_SHOWN_ALL.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
            let before = FG_STATUS.swap(state.status, Relaxed);
            if state.status != before {
                tracing::warn!(
                    status = format_args!("{:#x}", state.status),
                    "DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
                );
            }
        }
    }
    PRESENTS_ALL.fetch_add(1, Relaxed);
    DISPLAYED_ALL.fetch_add(shown, Relaxed);
    spent(T_AFTER, began);
}

/// Our swap chain's buffers are about to be made again: frame generation is
/// off until the next present with an upscaling (Streamline asks so).
pub(crate) fn resizing() {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut calls = calls();
    // (Off without keeping its resources: the buffers are made again at the new size.)
    budget::fg_held(false);
    if calls.framegen_on {
        crate::stallmark::event(crate::stallmark::FRAMEGEN_OFF_FOR_RESIZE);
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: filled options.
        unsafe { set_options(&viewport, &options) };
        calls.framegen_on = false;
        calls.framegen_times = 0;
        FG_PER.store(1, Relaxed);
    }
}

/// Whether frame generation is held off at the present of `frame`, after a timeout of Streamline's workers ([`pacer`]); a hold that
/// begins is said.
fn pacer_hold(frame: u32) -> bool {
    static RULES: OnceLock<Option<pacer::Rules>> = OnceLock::new();
    let rules = RULES.get_or_init(pacer::Rules::from_env);
    match pacer::HOLD.at_present(crate::host::now_ms(), rules.as_ref()) {
        pacer::Verdict::Free => false,
        pacer::Verdict::Held => true,
        pacer::Verdict::Begins { hold_ms, strikes } => {
            tracing::warn!(
                frame,
                hold_ms,
                strikes,
                timeouts = pacer::HOLD.troubles(),
                "DLSS Frame Generation: a worker of Streamline's timed out (the pacer or the thread of frame generation did not answer); frame generation is off for the hold and asked for again after it (VICTORY_FG_PACER_HOLD_MS)"
            );
            true
        }
    }
}

/// Timeouts of Streamline's frame generation workers said so far (what the watch of [`crate::stuck`] looks at).
pub(crate) fn pacer_troubles() -> u64 {
    pacer::HOLD.troubles()
}

/// A `Present` of ours has not come back for `stood_ms`, or the title has stood after a timeout of Streamline's workers (the watch of
/// [`crate::stuck`], HANG41): frame generation is asked off from a thread of its own, which is what a pacer or a worker of
/// Streamline's may be waiting for, and the presents that follow keep it off for a while ([`pacer`]). One at a time; the thread may
/// itself stand in the call, and then nothing more is asked of it.
pub(crate) fn rescue_present(stood_ms: u64) {
    static BUSY: AtomicBool = AtomicBool::new(false);
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) || BUSY.swap(true, AcqRel) {
        return;
    }
    // (The present that does come back finds a timeout said and keeps frame generation off for a hold.)
    pacer::HOLD.trouble();
    tracing::warn!(stood_ms, "DLSS Frame Generation: the present has not come back; frame generation is asked off from another thread (VICTORY_PRESENT_RESCUE_S)");
    let spawned = std::thread::Builder::new().name("victory-rescue".into()).spawn(|| {
        if let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) {
            match calls_within(std::time::Duration::from_millis(1000)) {
                Some(mut calls) if calls.framegen_on => {
                    let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
                    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
                    // SAFETY: filled options; the call is serialised with the others by the lock above.
                    let code = unsafe { set_options(&viewport, &options) };
                    calls.framegen_on = false;
                    calls.framegen_times = 0;
                    FG_PER.store(1, Relaxed);
                    tracing::warn!(code, result = abi::result_name(code), "DLSS Frame Generation: asked off by the rescue");
                }
                Some(_) => tracing::warn!("DLSS Frame Generation: the rescue found it off already"),
                None => tracing::warn!("DLSS Frame Generation: the rescue could not take the lock of Streamline's calls for a second"),
            }
        }
        BUSY.store(false, Release);
    });
    if spawned.is_err() {
        BUSY.store(false, Release);
    }
}

/// `budget` (the system's, for this process) less what DLSS and frame generation will take and do not
/// hold yet, and the back-off after an out-of-VRAM answer ([`budget`]); `budget` itself with the
/// switch off. What the texture room and the rest of the layer count the card's memory against.
pub(crate) fn effective_budget(os_budget: u64) -> u64 {
    if !budget::on() {
        return os_budget;
    }
    // (With DLSS or frame generation in the run the layer counts against the lowest budget the system gave lately, less
    // a margin, not the one of this moment: `crate::lowbudget`.)
    let os_budget = if FG_READY.load(Acquire) || DLSS_READY.load(Acquire) {
        crate::lowbudget::counted(os_budget)
    } else {
        os_budget
    };
    budget::effective(os_budget, reserved())
}

/// What is kept of the budget now ([`budget::reserved`]).
fn reserved() -> u64 {
    // (Frame generation's from the device hand-over on: its swap chain is made at the first present, and
    // a failure of it clears FG_READY.)
    budget::reserved(FG_READY.load(Acquire), DLSS_READY.load(Acquire))
}

/// The line of the memory kept for DLSS and frame generation, beside the vram line (nothing without
/// `VICTORY_FRAMEGEN_BUDGET`).
pub(crate) fn budget_line(os_budget: u64) {
    if budget::on() {
        budget::log(FG_READY.load(Acquire), DLSS_READY.load(Acquire), effective_budget(os_budget), os_budget);
        if FG_READY.load(Acquire) || DLSS_READY.load(Acquire) {
            tracing::info!("{}", crate::lowbudget::line(os_budget));
        }
    }
}

/// `victory upscaler-check`: Streamline, DLSS and DLSS Frame Generation on
/// this PC, without the title. Always: the library loads (signature,
/// `slInit`) and says what this GPU supports. With `device`: the host device
/// is made and handed over (versions, the queue through the device proxy
/// for frame generation), DLSS's render sizes for `output` are listed, and
/// DLSS runs three times on stand-in textures of the sizes `mode` gives.
/// With `present` too: three seconds of presents in a window of ours, with
/// stand-in depth and motion vectors tagged, frame generation on. The lines
/// say what happened.
pub fn check(output: [u32; 2], device: bool, present: bool) -> Vec<String> {
    let mut lines = check_run(output, device, present);
    lines.extend(shut_down());
    lines
}

/// The host device was made for [`check`].
static CHECK_DEVICE: AtomicBool = AtomicBool::new(false);

/// The end of [`check`] with a device: frame generation off, our swap chain
/// let go, Streamline shut down (`slShutdown`), before the process ends.
/// Streamline's guide asks for the shutdown before the devices go. Without
/// it the process failed fast at its exit after `--present` (exit code
/// 0xC0000409, which some shells show as 9), with frame generation on and
/// its swap chain still up; with it the exit code is 0 (2026-11-27, SDK
/// 2.14.16). Nothing of Streamline is called afterwards.
/// `VICTORY_CHECK_TEARDOWN=0`: left out.
fn shut_down() -> Option<String> {
    if !CHECK_DEVICE.load(Relaxed) || std::env::var("VICTORY_CHECK_TEARDOWN").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let (sl, host) = (SL.get()?, crate::host::host()?);
    resizing();
    host.drop_presenter();
    for ready in [&FG_READY, &DLSS_READY, &SWAP_CHAIN_PROXIED, &HUDLESS_WANTED] {
        ready.store(false, Release);
    }
    *lock(&SUBMITTED) = None;
    lock(&HUD_SUBMITTED).clear();
    // SAFETY: initialised; nothing of it is in use or called from here on.
    let code = unsafe { (sl.shutdown)() };
    Some(format!("Streamline shut down: {} ({code})", abi::result_name(code)))
}

fn check_run(output: [u32; 2], device: bool, present: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let mut asked = match Asked::from_env() {
        Ok(asked) => asked,
        Err(why) => return vec![why],
    };
    asked.dlss = true;
    asked.dlss_auto = false;
    // (`VICTORY_STREAMLINE_PRESENT=1` is for DLSS without frame generation.)
    asked.framegen = !asked.present_hook;
    let available = match load_and_init(&asked, false) {
        Ok(available) => available,
        Err(why) => return vec![format!("Streamline did not load from {}: {why}", asked.dir.display())],
    };
    lines.push(format!(
        "Streamline loaded from {}: DLSS {}, frame generation {} on this GPU",
        asked.dir.display(),
        if available.dlss { "supported" } else { "NOT supported" },
        if available.framegen {
            "supported"
        } else if asked.framegen {
            "NOT supported"
        } else {
            "not asked for (VICTORY_STREAMLINE_PRESENT=1)"
        }
    ));
    if !device {
        return lines;
    }
    let Some(host) = crate::host::host() else {
        lines.push("no host D3D12 device".into());
        return lines;
    };
    CHECK_DEVICE.store(true, Relaxed);
    let (dlss, framegen) = (DLSS_READY.load(Acquire), FG_READY.load(Acquire));
    lines.push(format!("device handed over: DLSS ready {dlss}, frame generation ready {framegen} (queue through Streamline's device proxy)"));
    let render = asked.mode.render_size(output);
    let camera = plan::Camera {
        jitter: [0.0, 0.0],
        motion_scale: [render[0] as f32, render[1] as f32],
        render,
        output,
        // (The far plane first, as the title names them.)
        near: 10_000.0,
        far: 0.15,
        fov_y: 1.0,
        reset: true,
        flags: plan::FFX_HIGH_DYNAMIC_RANGE | plan::FFX_DEPTH_INVERTED | plan::FFX_AUTO_EXPOSURE,
    };
    let device = &host.device;
    let made = (|| -> windows::core::Result<_> {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let depth = texture(device, render, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, SHADER_READ)?;
        let motion = texture(device, render, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
        let colour = texture(device, render, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
        let out = texture(device, output, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, UNORDERED)?;
        let base = texture(device, output, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, 0)?;
        Ok((depth, motion, colour, out, base))
    })();
    let (depth, motion, colour, out, base) = match made {
        Ok(made) => made,
        Err(e) => {
            lines.push(format!("stand-in textures not made: {e}"));
            return lines;
        }
    };
    if dlss {
        // (Known once the first evaluation asked for them.)
        let sizes = || -> String {
            let calls = calls();
            let sizes: Vec<String> = calls
                .optimal
                .iter()
                .filter(|(o, _, _)| *o == output)
                .map(|&(_, m, s)| format!("{} {:?}", plan::sl_mode_name(m), s))
                .collect();
            if sizes.is_empty() { "?".into() } else { sizes.join(", ") }
        };
        let mut textures: Textures = Default::default();
        textures[COLOUR] = Some((colour, SHADER_READ));
        textures[DEPTH] = Some((depth.clone(), SHADER_READ));
        textures[MOTION] = Some((motion.clone(), SHADER_READ));
        textures[OUTPUT] = Some((out, UNORDERED));
        // (`VICTORY_STREAMLINE_PRESENT=1`: DLSS alone, with a present through
        // Streamline's proxy of our swap chain after each upscaling, more of
        // them than Streamline waits for a present.)
        let hooked = present && asked.present_hook && !framegen;
        for round in 0..if hooked { 120 } else { 3 } {
            if hooked && round > 0 {
                host.present_planes(&base, 0, None, round);
            }
            let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
            let list = match host.new_list() {
                Ok(list) => list,
                Err(e) => {
                    lines.push(format!("no command list: {e}"));
                    return lines;
                }
            };
            let recorded = record(list.list.as_raw(), &textures, &camera, 1.0, id);
            list.close();
            host.execute_sync_internal(&list);
            // SAFETY: a plain query.
            let removed = unsafe { device.GetDeviceRemovedReason() };
            match (recorded, removed) {
                (Ok(r), Ok(())) if round == 0 => lines.push(format!(
                    "DLSS ran on the GPU: {render:?} -> {output:?} as {} (optimal {:?}); render sizes for {output:?}: {}",
                    plan::sl_mode_name(r.mode),
                    r.optimal,
                    sizes()
                )),
                (Ok(_), Ok(())) => {}
                (Err(why), _) => {
                    lines.push(format!("DLSS did not run: {why}"));
                    return lines;
                }
                (_, Err(e)) => {
                    lines.push(format!("the device was removed after DLSS ran: {e}"));
                    return lines;
                }
            }
        }
        lines.push(if hooked {
            format!(
                "DLSS ran 120 times on stand-in textures with a present after each; our swap chain is {}Streamline's proxy of it (VICTORY_STREAMLINE_PRESENT=1); the device is fine",
                if PRESENT_HOOKED.load(Relaxed) { "" } else { "NOT " }
            )
        } else {
            "DLSS ran three times on stand-in textures; the device is fine".into()
        });
    }
    if present && framegen {
        CHECKING.store(true, Relaxed);
        let (on, shown) = (FG_ON_ALL.load(Relaxed), FG_SHOWN_ALL.load(Relaxed));
        // A stand-in for the colour without the interface, tagged as the
        // copies in front of the title's interface composite are: ours, a
        // copy's destination, of the back buffer's size and format.
        let copy = {
            use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
            texture(device, output, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, COPY_DEST).ok()
        };
        let tagged = HUD_COUNTS[HUD_TAGGED].load(Relaxed);
        for frame in 1..=180u64 {
            let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
            *SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Noted {
                id,
                depth: Source::Fixed(depth.clone(), SHADER_READ),
                motion: Source::Fixed(motion.clone(), SHADER_READ),
                camera,
                frame_ms: 16.7,
            });
            if let Some(copy) = &copy {
                lock(&HUD_SUBMITTED).push(Copied { id: frame, target: base.as_raw() as usize, texture: copy.clone() });
            }
            host.present_planes(&base, 0, None, frame);
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        crate::host::settle_for_fence();
        lines.push(format!(
            "frame generation: 180 presents, {} with it on, {} frames shown by it, {} presents tagged with a colour without the interface, status {:#x} (0 is fine){}",
            FG_ON_ALL.load(Relaxed) - on,
            FG_SHOWN_ALL.load(Relaxed) - shown,
            HUD_COUNTS[HUD_TAGGED].load(Relaxed) - tagged,
            FG_STATUS.load(Relaxed),
            if SWAP_CHAIN_PROXIED.load(Relaxed) { "" } else { "; the swap chain is NOT Streamline's proxy" }
        ));
        // SAFETY: a plain query.
        if let Err(e) = unsafe { device.GetDeviceRemovedReason() } {
            lines.push(format!("the device was removed while presenting: {e}"));
        }
    } else if present {
        lines.push("frame generation is not ready: no presents tried".into());
    }
    lines
}

const SHADER_READ: u32 = 0xc0;
const UNORDERED: u32 = 0x8;
const COPY_DEST: u32 = 0x400;

/// A stand-in texture for [`check`] (its contents are whatever the memory held).
fn texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: u32,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain texture creation.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATES(state as i32), None, &mut made)?
    };
    made.ok_or_else(windows::core::Error::empty)
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if let Some((on, off, failed, hudless)) = fsr::line_counts() {
        tracing::info!(
            "FSR 3 frame generation: {on} presents with it on ({hudless} with the colour without the interface), {off} off, {failed} prepare dispatches failed"
        );
    }
    let Some(plan) = PLAN.get() else { return };
    let [done, failed, forwarded, on, off, shown] =
        [&EVALUATED, &FAILED, &FORWARDED, &FG_ON, &FG_OFF, &FG_SHOWN].map(|c| c.swap(0, Relaxed));
    if plan.dlss || forwarded > 0 {
        tracing::info!(
            "DLSS per frame: {:.2} upscalings by DLSS, {:.2} failed, {:.2} left to the title's FidelityFX ({} by DLSS so far)",
            done as f64 / frames,
            failed as f64 / frames,
            forwarded as f64 / frames,
            EVALUATED_ALL.load(Relaxed)
        );
    }
    if plan.framegen {
        tracing::info!(
            "DLSS Frame Generation: {on} presents with it on, {off} off, {shown} frames shown by it (status {:#x}){}",
            FG_STATUS.load(Relaxed),
            if FG_READY.load(Relaxed) && SWAP_CHAIN_PROXIED.load(Relaxed) { "" } else { "; not running (see above)" }
        );
        diag::line(frames, calls().framegen_on, FG_TIMES.load(Relaxed));
        // Where the time of a frame goes in Streamline's calls.
        let t: Vec<u64> = TIMES.iter().map(|t| t.swap(0, Relaxed)).collect();
        if on + off > 0 {
            let ms = |slot: usize| t[slot] as f64 / 1000.0 / frames;
            tracing::info!(
                "DLSS Frame Generation, time per frame: the presenting thread {:.2} ms before the present call, {:.2} ms in it (the longest {:.1} ms), {:.2} ms after it; of those {:.2} ms in the latency markers and {:.2} ms asking frame generation's state; an upscaling recorded in {:.2} ms ({:.2} ms of it waiting for the lock it shares with the present); the copy of the colour without the interface recorded in {:.3} ms",
                ms(T_BEFORE),
                ms(T_PRESENT),
                t[T_PRESENT_LONGEST] as f64 / 1000.0,
                ms(T_AFTER),
                ms(T_MARKERS),
                ms(T_STATE),
                ms(T_UPSCALE),
                ms(T_UPSCALE_LOCK),
                ms(T_COPY)
            );
        }
        if title_markers() && on + off > 0 {
            let ms = |slot: usize| t[slot] as f64 / 1000.0 / frames;
            tracing::info!(
                "DLSS Frame Generation, markers from the title's thread (VICTORY_FG_MARKERS): {:.3} ms a frame in them, {:.2} ms a frame asleep in slReflexSleep (VICTORY_REFLEX_SLEEP)",
                ms(T_TITLE_MARKS),
                ms(T_SLEEP)
            );
        }
        // Every tenth line (about ten seconds): the colour without the
        // interface, where the title draws the interface into the frame.
        static LINES: AtomicU32 = AtomicU32::new(0);
        if hudless_wanted() && LINES.fetch_add(1, Relaxed) % 10 == 9 {
            let [copies, tagged, missing, composites, again, others] = [0, 1, 2, 3, 4, 5].map(|i| HUD_COUNTS[i].swap(0, Relaxed));
            tracing::info!(
                "DLSS Frame Generation, colour without the interface, last ten lines: {copies} copies in front of the title's interface composite, {tagged} presents tagged with one, {missing} presents with frame generation on had none; {composites} interface composite draws into a presented texture ({again} after a copy in their list), {others} draws of other pipelines into one"
            );
        }
    }
}

#[cfg(test)]
mod budget_switch_tests {
    use super::{budget_asked, budget_auto};

    #[test]
    fn the_fluid_mode_turns_the_budget_on_only_when_it_is_automatic() {
        // `auto`, unset and anything that is no yes or no follow frame generation, the mode's too.
        for auto in [None, Some("auto"), Some(""), Some("maybe")] {
            assert!(budget_auto(auto), "{auto:?}");
        }
        // An explicit answer is the player's: the mode does not override it.
        for set in ["0", "off", "No", "false", "1", "on", " YES "] {
            assert!(!budget_auto(Some(set)), "{set}");
        }
    }

    #[test]
    fn the_budget_is_on_with_frame_generation_unless_it_is_turned_off() {
        assert!(budget_asked(None, true));
        assert!(budget_asked(Some("auto"), true));
        assert!(!budget_asked(None, false));
        assert!(!budget_asked(Some("auto"), false));
        assert!(!budget_asked(Some("0"), true));
        assert!(!budget_asked(Some(" OFF "), true));
        assert!(budget_asked(Some("1"), false), "also with DLSS alone");
    }
}

#[cfg(test)]
mod failing_tests {
    use super::dlss_failing;

    #[test]
    fn dlss_is_given_up_only_when_nearly_every_upscaling_fails() {
        // #449: 599 failed of about 600.
        assert!(dlss_failing(599, 600));
        assert!(dlss_failing(90, 100));
        // Too few to tell yet, or a few refusals among working upscalings.
        assert!(!dlss_failing(89, 89));
        assert!(!dlss_failing(120, 1000));
        assert!(!dlss_failing(500, 600));
    }
}

#[cfg(test)]
mod composite_tests {
    use super::{is_pair, no_copy_due};

    #[test]
    fn the_search_says_it_found_nothing_once_after_a_while_with_no_copy_ever() {
        assert!(!no_copy_due(1, 0));
        assert!(!no_copy_due(119, 0));
        assert!(no_copy_due(120, 0));
        // Once: the count passes the mark.
        assert!(!no_copy_due(121, 0));
        // A copy was made: nothing to say.
        assert!(!no_copy_due(120, 1));
    }

    #[test]
    fn the_composite_is_a_pipeline_with_both_stages_and_none_when_unset() {
        let hashes = ["aa".to_owned(), "bb".to_owned()];
        let pipeline = |stages: &'static [&'static str]| move |hash: &str| stages.contains(&hash);
        assert!(is_pair(&hashes, pipeline(&["aa", "bb"])));
        assert!(is_pair(&hashes, pipeline(&["cc", "bb", "aa"])));
        // One stage of the pair is not the composite.
        assert!(!is_pair(&hashes, pipeline(&["aa"])));
        assert!(!is_pair(&hashes, pipeline(&["bb", "cc"])));
        // No hashes, no match: nothing is copied (the empty `all` is true).
        assert!(!is_pair(&[], pipeline(&["aa", "bb"])));
    }
}

#[cfg(test)]
mod hotkey_tests {
    use super::{on_amount, status_line};

    #[test]
    fn frame_generation_comes_back_at_the_amount_that_was_asked() {
        // Off now: the start's amount, 2 if the start asked none; on now: what is asked.
        assert_eq!([on_amount(0, 0), on_amount(0, 3), on_amount(0, 6)], [2, 3, 6]);
        assert_eq!([on_amount(4, 2), on_amount(2, 0)], [4, 2]);
    }

    #[test]
    fn the_panels_line_fits_its_box_and_uses_letters_it_has() {
        let lines = [
            status_line(false, 0, 1, 28.0, "NA", "default"),
            status_line(true, 0, 1, 28.0, "ON", "default"),
            status_line(true, 2, 1, 28.0, "ON", "j"),
            status_line(true, 2, 2, 28.4, "ON", "default"),
            status_line(true, 6, 6, 120.0, "OFF", "default"),
        ];
        assert_eq!(lines[0], "FG NA  HUDLESS NA  MODEL DEF");
        assert_eq!(lines[1], "FG OFF  HUDLESS ON  MODEL DEF");
        // Asked, and not shown yet: what is asked.
        assert_eq!(lines[2], "FG 2X  HUDLESS ON  MODEL J");
        assert_eq!(lines[3], "FG 2X SHOWN 57  HUDLESS ON  MODEL DEF");
        for line in &lines {
            // The panel's box: 40 characters of capitals, digits, `.`, `/`, `-` and spaces.
            assert!(line.len() <= 40, "{line}");
            assert!(line.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || b"./- ".contains(&c)), "{line}");
        }
    }
}

#[cfg(test)]
mod lock_within_tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn a_free_lock_is_taken_at_once() {
        let m = Mutex::new(5u32);
        let began = Instant::now();
        assert_eq!(*lock_within(&m, Duration::from_secs(5)).expect("a free lock"), 5);
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    /// The thread that holds it stands in a call that does not come back: the caller gives up at the limit and does not wait for good.
    #[test]
    fn a_lock_that_stays_held_is_given_up_at_the_limit() {
        let m = Mutex::new(0u32);
        let _held = m.lock().unwrap();
        let began = Instant::now();
        assert!(lock_within(&m, Duration::from_millis(150)).is_none());
        let waited = began.elapsed();
        assert!(waited >= Duration::from_millis(150), "{waited:?}");
        assert!(waited < Duration::from_secs(5), "{waited:?}");
    }

    #[test]
    fn a_lock_freed_while_it_waits_is_taken() {
        let m = std::sync::Arc::new(Mutex::new(1u32));
        let other = m.clone();
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _held = other.lock().unwrap();
            held_tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(60));
        });
        held_rx.recv().unwrap();
        assert!(lock_within(&m, Duration::from_secs(5)).is_some());
        holder.join().unwrap();
    }

    #[test]
    fn a_poisoned_lock_is_taken_as_the_others_are() {
        let m = std::sync::Arc::new(Mutex::new(3u32));
        let other = m.clone();
        let _ = std::thread::spawn(move || {
            let _held = other.lock().unwrap();
            panic!("a thread that died holding it");
        })
        .join();
        assert_eq!(*lock_within(&m, Duration::from_millis(50)).expect("poisoned is taken"), 3);
    }
}

//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex (with or without a geometry stage) or mesh plus
//! pixel pipelines from streams and compute pipelines get host pipelines;
//! tessellation stages, and the plain graphics description, keep their
//! containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    pub(crate) container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Whether it is the program that moves the title's lux block (`crate::lux`).
    #[cfg(windows)]
    pub(crate) lux: bool,
    /// Whether it is the title's exposure pass (`crate::exposure`).
    #[cfg(windows)]
    pub(crate) exposure: bool,
    /// Which pass of the title's exposure chain it is, if any (`VICTORY_EXPOSURE_TRACE`).
    #[cfg(windows)]
    pub(crate) exposure_pass: Option<crate::exposure::Pass>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// What its code stores to buffers, by descriptor ([`Shader::footprint`]), made when first asked.
    #[cfg(windows)]
    footprint: OnceLock<Option<Arc<victory_shader::footprint::Footprint>>>,
    /// Its analysis was given to a background thread ([`Shader::footprint_ready`]).
    #[cfg(windows)]
    footprint_asked: std::sync::atomic::AtomicBool,
    /// Whether its dispatches may share a run ([`Shader::joins_runs`]), made when first asked.
    #[cfg(windows)]
    joins: OnceLock<bool>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                #[cfg(windows)]
                lux: stage == "compute" && crate::lux::program(bytes),
                #[cfg(windows)]
                exposure: stage == "pixel" && crate::exposure::program(bytes),
                #[cfg(windows)]
                exposure_pass: if stage == "pixel" { crate::exposure::pass(bytes) } else { None },
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                footprint: OnceLock::new(),
                #[cfg(windows)]
                footprint_asked: std::sync::atomic::AtomicBool::new(false),
                #[cfg(windows)]
                joins: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let began = std::time::Instant::now();
                let done = translate(&self.container);
                library::spent(&library::TRANSLATE_US, began);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) if crate::eventlog::each() => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Ok(t) => {
                        // (A count a second, as the first binds: FIRSTBIND1.)
                        static TRANSLATED: crate::eventlog::Tally = crate::eventlog::Tally::new();
                        tracing::debug!(
                            stage = self.stage,
                            hash = %self.hash,
                            user_data = t.host.user_data.len(),
                            samplers = t.host.samplers.len(),
                            "shader translated"
                        );
                        if let Some((n, total)) = TRANSLATED.count() {
                            tracing::info!(n, total, "shaders translated since the last of these lines (VICTORY_LOG_EACH=1: a line each)");
                        }
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// What the shader's code stores to buffers, by descriptor and byte (`crate::host::precise`); `None` if the code
    /// could not be gone through (then every view it stores through counts whole). Made on first use, outside the
    /// translation: it waits for the analysis, so only a background job (and a test) asks it, never a recording thread
    /// ([`Shader::footprint_ready`]).
    pub(crate) fn footprint(&self) -> Option<&Arc<victory_shader::footprint::Footprint>> {
        self.footprint
            .get_or_init(|| {
                let stage = self.translated()?.host.stage;
                let program = self.programs()?.into_iter().find(|p| p.stage == stage)?;
                // (Never a panic on the title's path: a program that cannot be gone through is whole.)
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| victory_shader::footprint::analyze(&program)))
                    .ok()
                    .flatten()
                    .map(Arc::new)
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// [`Shader::footprint`] if it has been made; if not, `None` now (the caller treats the code as not gone through:
    /// every view it stores through counts whole, as it did before the analysis) and the analysis is made by a
    /// background thread, so that the next ask has it. For the paths of recording threads that a switch put the
    /// analysis on: for a few programs it takes more than half a minute (the structure of their control flow is a
    /// search that grows with the program), and a thread that made it on first use held the title's frame for that
    /// long (a hang the title's watchdog ended).
    pub(crate) fn footprint_ready(self: &Arc<Self>) -> Option<&Arc<victory_shader::footprint::Footprint>> {
        if let Some(done) = self.footprint.get() {
            return done.as_ref();
        }
        if !self.footprint_asked.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let shader = self.clone();
            crate::background::run(move || {
                shader.footprint();
            });
        }
        None
    }
}

#[cfg(windows)]
impl Shader {
    /// Whether the dispatches of this program may be made one with others (`draw::fuse`): it is translated for runs
    /// (it reads its user data from a run's table), reads no root view of the title, has no part in the stand-in for
    /// the indirect light, and its code is known to read and write buffers only, through the descriptor tables of the
    /// title. A texture a dispatch of a run needs in another state than the one before it would be moved before the
    /// dispatches in front of it, which are made when the run ends.
    pub(crate) fn joins_runs(self: &Arc<Self>) -> bool {
        if let Some(&joins) = self.joins.get() {
            return joins;
        }
        if !self.joins_by_shape() {
            return *self.joins.get_or_init(|| false);
        }
        // The rest needs the analysis of the code, which is not waited for (a recording thread asks): until it is made
        // the answer is "no" and is not kept, so the dispatches stay alone, as they did before it.
        let Some(f) = self.footprint_ready() else {
            // (Kept only if the analysis was made and found nothing: one that finished between the two looks is not "no".)
            return matches!(self.footprint.get(), Some(None)) && *self.joins.get_or_init(|| false);
        };
        *self.joins.get_or_init(|| {
            use victory_shader::footprint::Target;
            !f.images_unknown
                && f.image_reads.is_empty()
                && f.image_writes.is_empty()
                && !f.by_address
                && !f.by_address_loads
                && f.stores.iter().chain(&f.loads).all(|s| matches!(s.target, Target::Table { .. }))
        })
    }

    /// What [`Shader::joins_runs`] can tell without the analysis of the code: it is translated for runs, reads no root
    /// view of the title and has no part in the stand-in for the indirect light.
    fn joins_by_shape(&self) -> bool {
        let Some(t) = self.translated() else { return false };
        let h = &t.host;
        if h.root_cbvs != [victory_shader::emit::SLOT_FUSE] || !h.root_srvs.is_empty() || !h.root_uavs.is_empty() {
            return false;
        }
        self.ambient.is_none() && t.threads.is_some() && h.root_indexed_views.is_empty()
    }
}

#[cfg(windows)]
impl Shader {
    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    // The program that was translated: the first of its stage.
    let used = programs
        .into_iter()
        .find(|p| p.stage == host.stage)
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views, &host.bindless, &host.user_data)
        .with_sparse(&host.sparse);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Hashes of the compute programs whose dispatches are left out
/// (`VICTORY_SKIP_BVH_SKINNING=1`: the file `skip-bvh-skinning.txt` beside the
/// executable; `=@path`: that file; off by default). One 16-digit hash a
/// line, blank lines and `#` comments allowed. The list is the user's and is
/// not in the repository: it names programs of the title.
#[cfg(any(windows, test))]
fn bvh_skin_hashes() -> &'static std::collections::HashSet<String> {
    static HASHES: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        // The structure builder (`VICTORY_BVH_BUILDER=1`) needs that skinning: nothing is left out then.
        if !crate::switch::on("VICTORY_SKIP_BVH_SKINNING") || std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            return Default::default();
        }
        let value = std::env::var("VICTORY_SKIP_BVH_SKINNING").unwrap_or_default();
        let text = match value.trim().strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path),
            None => std::env::current_exe()
                .and_then(|exe| std::fs::read_to_string(exe.with_file_name("skip-bvh-skinning.txt"))),
        };
        let hashes = match text {
            Ok(text) => parse_hash_lines(&text),
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_SKIP_BVH_SKINNING is on and its list of hashes could not be read: nothing is skipped");
                Vec::new()
            }
        };
        tracing::info!(count = hashes.len(), "dispatches of the skinning for the structure builder are left out (VICTORY_SKIP_BVH_SKINNING)");
        hashes.into_iter().collect()
    })
}

/// 16-digit shader hashes, one a line, with blank lines and `#` comments
/// left out; anything else on a line is not a hash and is ignored.
#[cfg(any(windows, test))]
fn parse_hash_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(|line| line.split('#').next().unwrap_or("").trim())
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Whether `shaders` are one compute program the list names. Only a single
/// compute program: a pipeline with more stages is never skipped.
#[cfg(windows)]
fn skin_listed(shaders: &[Arc<Shader>]) -> bool {
    let hashes = bvh_skin_hashes();
    !hashes.is_empty()
        && matches!(shaders, [shader] if shader.stage == "compute" && hashes.contains(&shader.hash))
}

/// Dispatches left out since the last line, by program.
#[cfg(windows)]
static SKIPPED: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Whether the title's pipeline `this` is a compute program of the skinning
/// for the structure builder that the list names; a dispatch of it is counted
/// and left out.
#[cfg(windows)]
pub(crate) fn is_bvh_skinning_skipped(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let p = pipeline(this);
    if !p.bvh_skin {
        return false;
    }
    if let Some(shader) = p.shaders.first() {
        *SKIPPED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .entry(shader.hash.clone())
            .or_insert(0) += 1;
    }
    true
}

/// The line: the dispatches left out per frame, by program.
#[cfg(windows)]
pub(crate) fn skipped_line(frames: f64) {
    let Some(skipped) = SKIPPED.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    if frames <= 0.0 {
        return;
    }
    let mut all: Vec<_> = skipped.into_iter().collect();
    all.sort_by_key(|(hash, n)| (std::cmp::Reverse(*n), hash.clone()));
    let total: u64 = all.iter().map(|a| a.1).sum();
    let by: Vec<String> = all.iter().take(8).map(|(hash, n)| format!("{hash} {:.1}", *n as f64 / frames)).collect();
    tracing::info!(
        "dispatches of skinning for the structure builder left out per frame (VICTORY_SKIP_BVH_SKINNING): {:.1}; by program: {}",
        total as f64 / frames,
        by.join(", ")
    );
}

/// Whether the title's programs that shade ray-tracing hits are idle:
/// no structure builder and `VICTORY_RT_RESOLVE` not `1` (the default: it follows the builder). Without structures every ray misses,
/// the programs find nothing to shade (each begins by comparing its thread's number with the
/// count of hits of its material, which is 0, and ends), and what they write is only for hits:
/// leaving the dispatch out changes no byte of the picture's inputs. Read at every dispatch, so
/// that `VICTORY_AB` can flip it (a dispatch left out for want of a pipeline,
/// `make::left_out`, is the same thing decided once at the pipeline's making, and saves its
/// compile too: that is what the variable does when it is set before the start).
#[cfg(windows)]
pub(crate) fn resolves_idle() -> bool {
    resolves_are_idle(builder_asked(), crate::ab::live_value!("VICTORY_RT_RESOLVE", bool, make::resolve_runs))
}

/// [`resolves_idle`] from its parts: the builder is asked for, and the hit shading is to run.
#[cfg(any(windows, test))]
fn resolves_are_idle(builder: bool, runs: bool) -> bool {
    !builder && !runs
}

/// Whether the title's pipeline `this` is one of the programs that shade ray-tracing hits and
/// they are idle now ([`resolves_idle`]): no dispatch of it need be recorded.
#[cfg(windows)]
pub(crate) fn is_resolve_pending_idle(this: This) -> bool {
    !this.is_null() && pipeline(this).rt_resolve && resolves_idle()
}

/// Dispatches of hit shading left out while idle, since the last line.
#[cfg(windows)]
static RESOLVES_IDLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`is_resolve_pending_idle`] at a dispatch that is about to run: counted.
#[cfg(windows)]
pub(crate) fn is_resolve_idle(this: This) -> bool {
    let idle = is_resolve_pending_idle(this);
    if idle {
        RESOLVES_IDLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    idle
}

/// Whether the title's pipeline `this` is one of the programs that shade ray-tracing hits and they are to run
/// (the structure builder is on, or `VICTORY_RT_RESOLVE=1`).
#[cfg(windows)]
pub(crate) fn is_resolve_running(this: This) -> bool {
    !this.is_null() && !resolves_idle() && pipeline(this).rt_resolve
}

/// Indirect executions of the hit shading, since the last line: run, dropped.
#[cfg(windows)]
static RESOLVES_RUN: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// One execution of hit shading that was to run: `ran` is whether the host recorded it.
#[cfg(windows)]
pub(crate) fn note_resolve(ran: bool) {
    RESOLVES_RUN[usize::from(!ran)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The line: the executions of the hit shading that were to run, per frame, run and dropped (RTB4: with the builder
/// on, the picture's traced light is only what these write, and a dropped one is light that is not there).
#[cfg(windows)]
pub(crate) fn resolve_line(frames: f64) {
    let [run, dropped] =
        [0, 1].map(|i| RESOLVES_RUN[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if run + dropped > 0 && frames > 0.0 {
        tracing::info!(
            "indirect executions of the ray-tracing hit shading per frame (the structure builder is on or VICTORY_RT_RESOLVE=1): {:.1} run, {:.1} dropped",
            run as f64 / frames,
            dropped as f64 / frames
        );
    }
}

/// The line: the dispatches of hit shading left out per frame (while idle).
#[cfg(windows)]
pub(crate) fn idle_line(frames: f64) {
    let n = RESOLVES_IDLE.swap(0, std::sync::atomic::Ordering::Relaxed);
    if n > 0 && frames > 0.0 {
        tracing::info!(
            "dispatches of the ray-tracing hit shading left out per frame (no structures built, VICTORY_RT_RESOLVE is not 1): {:.1}",
            n as f64 / frames
        );
    }
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// `VICTORY_BVH_BUILDER=1`: the builder is asked for.
#[cfg(windows)]
fn builder_asked() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// Whether the title's rays find structures the builder made, which is when
/// the stand-in for the indirect light (`crate::ambient`) must rest: the
/// builder is asked for and has run, or runs now. It stays so while the
/// builder rests for a frame or two after a stage it could not bind
/// ([`builder_rests`]): the structures of the frames before are still there,
/// and the stand-in added to the title's own light for those frames would flash.
/// Before the builder's first run, or when it cannot run, the rays find nothing
/// and the stand-in is what lights the rooms.
#[cfg(windows)]
pub(crate) fn builder_lights() -> bool {
    rays_find_structures(
        builder_asked(),
        || BUILDER.lock().unwrap_or_else(|e| e.into_inner()).whole,
        builder_runs,
    )
}

/// [`builder_lights`] from its parts: `has_run` and `runs_now` are only
/// asked when the builder is asked for (and the second only when the first
/// says no).
#[cfg(any(windows, test))]
fn rays_find_structures(
    asked: bool,
    has_run: impl FnOnce() -> bool,
    runs_now: impl FnOnce() -> bool,
) -> bool {
    asked && (has_run() || runs_now())
}

/// Whether the builder cannot run in this process (`VICTORY_BVH_BUILDER` is
/// not set to 1): every dispatch of its pipelines is dropped.
#[cfg(windows)]
pub(crate) fn builder_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| !std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !builder_asked() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// A compute program of the title's skinning for the structure builder,
    /// by the list `VICTORY_SKIP_BVH_SKINNING` names: its dispatches are left
    /// out ([`is_bvh_skinning_skipped`]).
    #[cfg(windows)]
    bvh_skin: bool,
    /// One of the title's programs that shade ray-tracing hits: its dispatches
    /// are left out while no structures are built and `VICTORY_RT_RESOLVE` says
    /// so ([`is_resolve_idle`]).
    #[cfg(windows)]
    rt_resolve: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    // One line a shader was ~3,000 a process and ~1,000 a second in the burst at a cutscene's entry, through the stderr lock
    // all the list translators take (FIRSTBIND1): said as a count a second unless `VICTORY_LOG_EACH=1`.
    static BINDS: crate::eventlog::Tally = crate::eventlog::Tally::new();
    for shader in &p.shaders {
        if crate::eventlog::each() {
            tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
            continue;
        }
        tracing::debug!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
        if let Some((n, total)) = BINDS.count() {
            tracing::info!(n, total, frame, "shaders bound for the first time since the last of these lines (VICTORY_LOG_EACH=1: a line each)");
        }
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The title binds `this` (its thread, as the call is made: the list's words
/// are translated later by threads of ours, which wait for each program before
/// reading the next call): its host pipeline is asked for now, so that all that a
/// list binds are made at once and not one when the call before it was
/// (`VICTORY_PIPELINE_AHEAD`, see `make::ahead`).
#[cfg(windows)]
pub(crate) fn ahead(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    // (The structure builder's programs are made when it runs, the skinning left out never.)
    if p.builder || p.bvh_skin {
        return;
    }
    make::ahead(&p.host);
}

#[cfg(not(windows))]
pub(crate) fn ahead(_: This) {}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// While a batch of pipelines is being compiled (a first start, a new driver), a short text for the user:
/// `SHADERS 412/1130 - ABOUT 4 MIN` (the window's caption, the panel's last line); `None` when little is queued.
#[cfg(windows)]
pub(crate) fn compile_progress() -> Option<String> {
    make::progress()
}

/// What share of its budget (parts of a thousand) the wait of a frame for the
/// pipeline of a world draw is given now (`VICTORY_PIPELINE_WAIT_ADAPT`).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn wait_permille() -> u32 {
    make::permille_now()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

/// The shader hashes whose draws and dispatches are left out now: the ones
/// `VICTORY_SKIP_PIPELINES` lists, and, when `VICTORY_LIVE_FILE` names a file,
/// the ones its `skip=<hash>,<hash>,...` lines list (the file is read again
/// once a second, so a driver script can switch passes off and on in one
/// process; an empty or missing file leaves the variable's list). `None`
/// when nothing is listed, which is all one atomic load.
#[cfg(all(windows, feature = "diagnostics"))]
fn skip_set() -> Option<Arc<Vec<String>>> {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;
    struct Live {
        text: String,
        set: Arc<Vec<String>>,
    }
    static ENV: OnceLock<Arc<Vec<String>>> = OnceLock::new();
    static FILE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static ANY: AtomicBool = AtomicBool::new(true);
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<Instant> = OnceLock::new();
    static LIVE: Mutex<Option<Live>> = Mutex::new(None);
    let env = ENV.get_or_init(|| {
        let set = Arc::new(parse_skip_hashes(&std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default()));
        let file = std::env::var_os("VICTORY_LIVE_FILE").filter(|p| !p.is_empty()).map(std::path::PathBuf::from);
        ANY.store(!set.is_empty() || file.is_some(), Ordering::Relaxed);
        let _ = FILE.set(file);
        set
    });
    if !ANY.load(Ordering::Relaxed) {
        return None;
    }
    let Some(Some(file)) = FILE.get() else {
        return Some(env.clone());
    };
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let due = NEXT_MS.load(Ordering::Relaxed);
    if now >= due && NEXT_MS.compare_exchange(due, now + 1000, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let text = std::fs::read_to_string(file).unwrap_or_default();
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        if live.as_ref().is_none_or(|l| l.text != text) {
            let set = Arc::new(live_skip_hashes(&text, env));
            tracing::info!(
                file = %file.display(),
                passes = set.len(),
                from_file = set.len() - env.len().min(set.len()),
                "live skip list changed: the draws and dispatches of these programs are left out (VICTORY_LIVE_FILE, skip=)"
            );
            *live = Some(Live { text, set });
        }
    }
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    Some(live.as_ref().map_or_else(|| env.clone(), |l| l.set.clone())).filter(|set| !set.is_empty())
}

/// The list a live file makes: the variable's hashes, then those of every
/// `skip=` line (other keys, comments and bad hashes are ignored).
#[cfg(all(windows, feature = "diagnostics"))]
fn live_skip_hashes(text: &str, env: &[String]) -> Vec<String> {
    let mut all = env.to_vec();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else { continue };
        if key.trim() == "skip" {
            for hash in parse_skip_hashes(value) {
                if !all.contains(&hash) {
                    all.push(hash);
                }
            }
        }
    }
    all
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    let hashes = skip_set()?;
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    // Skinning for the structure builder, which is off: no host pipeline is
    // made for it (its translation and compile are CPU for nothing).
    #[cfg(windows)]
    let bvh_skin = skin_listed(&shaders);
    #[cfg(windows)]
    if !bvh_skin {
        make::early(&host);
    }
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    let rt_resolve = make::shaders_are_resolve(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        bvh_skin,
        #[cfg(windows)]
        rt_resolve,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Pipelines handed out per creation method: 0x50, 0x58, 0x1f0 and 0x2b0.
static MADE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts the pipeline `hr` says was made by creation method `which` (an index of [`MADE`]).
fn made(which: usize, hr: HRESULT) -> HRESULT {
    if hr >= 0 {
        MADE[which].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    hr
}

/// The pipelines handed out per creation method since the start, `[0x50, 0x58, 0x1f0, 0x2b0]`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn made_counts() -> [u64; 4] {
    std::array::from_fn(|i| MADE[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The line: the pipelines the title made, per creation method, and what it asked of the two
/// console methods that load them from precompiled pieces (refused, so the title makes them
/// from the ordinary description by 0x1f0 and 0x2b0). Said when a number changed.
#[cfg(windows)]
pub(crate) fn created_line() {
    static LAST: Mutex<Option<([u64; 4], [[u64; 2]; 2])>> = Mutex::new(None);
    let now = (made_counts(), crate::precompiled::counts());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    *last = Some(now);
    let ([graphics, compute, compute_x, stream], [[g_asked, g_given], [c_asked, c_given]]) = now;
    tracing::info!(
        "pipelines made per creation method since the start: 0x50 {graphics}, 0x58 {compute},          0x1f0 {compute_x}, 0x2b0 {stream}; the precompiled loads asked for: 0x1c8 {g_asked}          ({g_given} answered), 0x218 {c_asked} ({c_given} answered)"
    );
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    made(
        0,
        hand_out(
            shaders,
            #[cfg(windows)]
            None,
            iid,
            out,
        ),
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    made(1, compute(desc, iid, out))
}

fn compute(desc: *const ComputeHead, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// A compute pipeline made from a container the layer built itself (the
/// precompiled programs of `crate::precompiled`), handed out like the title's.
pub(crate) fn make_compute(container: &[u8], iid: *const Iid, out: *mut This) -> HRESULT {
    hand_out(
        vec![shader("compute", container)],
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// The containers of a pipeline's shaders (tests).
#[cfg(test)]
pub(crate) fn containers_of(this: This) -> Vec<Vec<u8>> {
    pipeline(this).shaders.iter().map(|s| s.container.clone()).collect()
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    _: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    made(2, compute(desc, iid, out))
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8, which the
            // stream does not promise to be aligned.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    made(
        3,
        hand_out(
            shaders,
            #[cfg(windows)]
            Some(Box::new(graphics)),
            iid,
            out,
        ),
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod budget;
#[cfg(windows)]
mod cold;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;

/// Whether `VICTORY_COLD_WORKERS` is on, as read (on unless it or `VICTORY_COLD_START` says `0`): the extra compile
/// workers of a cold start also exist on a machine with 32 GB or less and rest once the title stops stalling on
/// pipelines. The start-up line of defaults (`room::start`) says it.
pub(crate) fn cold_workers_on() -> bool {
    make::cold_workers()
}
#[cfg(windows)]
pub(crate) mod sampler_table;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    /// The list of hashes: one a line, comments and blanks left out, case
    /// folded, what is not a full hash ignored.
    #[test]
    fn the_list_of_skinning_hashes_reads_one_hash_a_line() {
        assert!(super::parse_hash_lines("").is_empty());
        assert!(super::parse_hash_lines("# a comment\n\n   \n").is_empty());
        assert_eq!(
            super::parse_hash_lines("# skinning\n0123456789ABCDEF\n\n0011223344556677 # velocity\ntooshort\n0123456789abcdeg\n"),
            ["0123456789abcdef", "0011223344556677"]
        );
        // Off by default: nothing is listed and nothing is skipped.
        if !crate::switch::on("VICTORY_SKIP_BVH_SKINNING") {
            assert!(super::bvh_skin_hashes().is_empty());
        }
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn a_live_file_adds_its_skip_lines_to_the_variable() {
        let env = vec!["0011223344556677".to_owned()];
        assert_eq!(super::live_skip_hashes("", &env), env);
        assert_eq!(super::live_skip_hashes("# nothing\nambient=0\nno equals sign", &env), env);
        // Several lines and several hashes a line; repeats and bad hashes are dropped; other keys do not matter.
        let text = "ambient_air=0\nskip = 0123456789ABCDEF, 0011223344556677,xyz\nskip=89abcdef01234567\nskipx=aaaaaaaaaaaaaaaa\n";
        assert_eq!(super::live_skip_hashes(text, &env), ["0011223344556677", "0123456789abcdef", "89abcdef01234567"]);
        // A line that names none leaves nothing listed by the file.
        assert_eq!(super::live_skip_hashes("skip=\r\n", &[]), Vec::<String>::new());
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// A program whose analysis is not made yet is not waited for: the first ask says "not gone through" at once and
    /// has a background thread make it, and the analysis is asked of that thread once, however often it is asked for.
    #[cfg(windows)]
    #[test]
    fn the_analysis_of_a_program_is_made_beside_the_ask_and_not_by_it() {
        use std::sync::atomic::Ordering::Relaxed;
        let shader = shader("compute", b"not a container, the analysis finds nothing in it");
        assert!(shader.footprint.get().is_none());
        assert!(shader.footprint_ready().is_none());
        assert!(shader.footprint_asked.load(Relaxed));
        let began = std::time::Instant::now();
        while shader.footprint.get().is_none() {
            assert!(began.elapsed() < std::time::Duration::from_secs(60), "the background thread made nothing");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // Made (nothing in it): the ask now answers from the cell, with what the analysis made.
        assert!(shader.footprint_ready().is_none());
        assert!(shader.footprint().is_none());
    }

    /// The recording threads' paths (`State::access`, the joining of runs) never make the analysis themselves: a few
    /// programs take more than ten seconds, and the title's frame waited for its list that long (a 13 s frame in the
    /// first pass, with a list thread inside the analysis and two more waiting on it).
    #[cfg(windows)]
    #[test]
    fn the_recording_paths_do_not_wait_for_the_analysis_of_a_program() {
        let access = include_str!("draw/access.rs");
        let fuse = include_str!("draw/fuse.rs");
        for (name, text) in [("draw/access.rs", access), ("draw/fuse.rs", fuse)] {
            let code: Vec<&str> = text.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
            let code = code.join(" ");
            assert!(!code.contains(".footprint()"), "{name} asks for the analysis and waits for it");
        }
        assert!(access.contains("footprint_ready()"));
        // A program with no code to go through says "no" at once, whether the analysis is made or not; the answer is kept
        // only once the analysis is there.
        let shader = shader("compute", b"not a container, the analysis finds nothing in it");
        assert!(!shader.joins_runs());
        let began = std::time::Instant::now();
        while shader.footprint.get().is_none() && shader.footprint_asked.load(std::sync::atomic::Ordering::Relaxed) {
            assert!(began.elapsed() < std::time::Duration::from_secs(60), "the background thread made nothing");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!shader.joins_runs());
        assert_eq!(shader.joins.get(), Some(&false));
    }

    #[test]
    fn the_hit_shading_is_idle_only_without_structures_and_when_it_is_not_asked_to_run() {
        assert!(resolves_are_idle(false, false));
        assert!(!resolves_are_idle(false, true));
        // With the builder the hits are real: they always run.
        assert!(!resolves_are_idle(true, false));
        assert!(!resolves_are_idle(true, true));
    }

    #[test]
    fn the_stand_in_rests_once_the_builder_has_run() {
        let unasked = || -> bool { panic!("not to be asked") };
        // The builder is not asked for: the rays find nothing, whatever else.
        assert!(!rays_find_structures(false, unasked, unasked));
        // It has run: it counts, without asking whether it runs this frame (it may be resting).
        assert!(rays_find_structures(true, || true, unasked));
        // It has not run yet: it counts when it runs now, else the stand-in lights the rooms.
        assert!(rays_find_structures(true, || false, || true));
        assert!(!rays_find_structures(true, || false, || false));
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// Each creation method counts the pipelines it hands out, and only those.
    #[test]
    fn pipelines_are_counted_by_the_method_that_made_them() {
        let code = [7u8; 6];
        let desc = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: code.as_ptr(),
                size: code.len(),
            },
        };
        let before = made_counts();
        let (mut p, mut q, mut r) = (std::ptr::null(), std::ptr::null(), std::ptr::null());
        assert_eq!(create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        assert_eq!(
            create_compute_x(std::ptr::null(), &desc, 0, std::ptr::null(), &PIPELINE_IIDS[0], &mut q),
            S_OK
        );
        // A call with no description makes nothing and counts nothing.
        assert_eq!(
            create_compute_x(std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), &PIPELINE_IIDS[0], &mut r),
            E_INVALIDARG
        );
        // (Another test of the process may count too: at least ours.)
        let after = made_counts();
        assert!(after[1] > before[1] && after[2] > before[2], "{before:?} {after:?}");
        for pipe in [p, q] {
            assert_eq!(slot::<extern "system" fn(This) -> u32>(pipe, 0x10)(pipe), 0);
        }
    }
}

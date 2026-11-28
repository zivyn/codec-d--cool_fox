//! Why DLSS Frame Generation can be "on, status OK" and show no generated frame (NV5), and the
//! numbers to see it by.
//!
//! Pilot NV3-A1 (the memory problem fixed: every switch answered 0, 268 MB estimated): the state
//! said status 0 and `numFramesActuallyPresented` 1 for all 1,508 presents with it on, 11.3 fps
//! rendered and displayed alike, and no reason in the log. What the binaries say (nv1-home, SDK
//! 2.14.16, read from the strings and the code of `sl.dlss_g.dll` and `sl.common.dll`):
//!
//! - `shouldInterpolate` of the plugin ends, for mode `eOn`, in a check that the process owns the
//!   foreground window ("DLSS-G disabled: window not focused": `sl.common`'s keyboard helper:
//!   `GetForegroundWindow`, `GetWindowThreadProcessId`, compared with the process id, and with its
//!   parent's). Every pilot run parks the title's window outside the monitors and takes no focus
//!   (`bin\gamectl2.ps1`, `nav-run.ps1 -HoldSec`: "no keys, no focus, the window stays parked"), so the
//!   plugin presents the real frame alone, with status 0: the state has no field for it.
//! - That line is written at the information level (colour 0xf; the warnings are 0xe), and our log
//!   callback sent every information line of Streamline to the debug level: "no reason line in the log".
//!   [`forward_info`] sends the lines of the frame generation plugins to the log now.
//! - What it does NOT do: there is no minimum frame rate. Below 33 ms a frame it warns "game is
//!   running below 30fps - DLSS-G IQ will be affected" (a warning, the log would show it) and above
//!   100 ms it resets its frame timer ("Frame rate over 100.00ms, reseting frame timer"); neither
//!   switches it off. `eAuto` can ("DLSSG mode eAuto disabled interpolation"); we ask `eOn`.
//!
//! `VICTORY_FRAMEGEN_FOCUS` (1 yes, 0 no, unset: yes when `VICTORY_AB` is set, the unattended
//! A/B that parks the window) makes Streamline's modules see our window as the foreground one:
//! the `GetForegroundWindow` import of each of them (`sl.common.dll` and the others in the
//! folder) answers our window while another process' is in front ([`spoof_foreground`]). Nothing
//! else of the process changes (the title's own input, the focus, the other windows).
//!
//! The 1 Hz line [`line`] prints every field the state has and what was sent, so the next run says
//! which of these it is when frames are still missing.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, AtomicU32, AtomicU64, Ordering::*};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowThreadProcessId, IsWindow,
};

/// What was sent to Streamline since the last line (swapped to 0 by [`line`]).
static MARKERS: AtomicU64 = AtomicU64::new(0);
static CONSTANTS: AtomicU64 = AtomicU64::new(0);
static CONSTANTS_FAILED: AtomicU64 = AtomicU64::new(0);
static TAG_CALLS: AtomicU64 = AtomicU64::new(0);
static TAG_RESOURCES: AtomicU64 = AtomicU64::new(0);
static TAGS_FAILED: AtomicU64 = AtomicU64::new(0);
static TAGS_CLEARED: AtomicU64 = AtomicU64::new(0);
static OPTIONS: AtomicU64 = AtomicU64::new(0);
static STATE_CALLS: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PRESENTS_WITH_INPUTS: AtomicU64 = AtomicU64::new(0);
static FOREGROUND_OURS: AtomicU64 = AtomicU64::new(0);
static FOREGROUND_OTHER: AtomicU64 = AtomicU64::new(0);
static ASKED_OF_US: AtomicU64 = AtomicU64::new(0);
static ANSWERED_OURS: AtomicU64 = AtomicU64::new(0);
/// The last answer of `slDLSSGSetOptions` (`i32::MIN`: none yet).
static LAST_OPTIONS_CODE: AtomicI32 = AtomicI32::new(i32::MIN);

/// The last `slDLSSGGetState`, whole (the gauges: not swapped).
struct Seen {
    status: AtomicU32,
    presented: AtomicU32,
    min_width_or_height: AtomicU32,
    frames_max: AtomicU32,
    vsync_support: AtomicU32,
    dynamic_mfg: AtomicU32,
    estimated_vram: AtomicU64,
    fence_value: AtomicU64,
    /// Whether a state was read at all.
    read: AtomicBool,
    /// The most frames it showed for one present since the last line, and the presents it showed more than one for.
    most_shown: AtomicU32,
    generated_presents: AtomicU64,
    presents: AtomicU64,
}

static SEEN: Seen = Seen {
    status: AtomicU32::new(0),
    presented: AtomicU32::new(0),
    min_width_or_height: AtomicU32::new(0),
    frames_max: AtomicU32::new(0),
    vsync_support: AtomicU32::new(0),
    dynamic_mfg: AtomicU32::new(0),
    estimated_vram: AtomicU64::new(0),
    fence_value: AtomicU64::new(0),
    read: AtomicBool::new(false),
    most_shown: AtomicU32::new(0),
    generated_presents: AtomicU64::new(0),
    presents: AtomicU64::new(0),
};

/// A marker went to Streamline.
pub(super) fn marker() {
    MARKERS.fetch_add(1, Relaxed);
}

/// `slSetConstants` answered `code`.
pub(super) fn constants(code: i32) {
    CONSTANTS.fetch_add(1, Relaxed);
    if code != 0 {
        CONSTANTS_FAILED.fetch_add(1, Relaxed);
    }
}

/// `slSetTagForFrame` with `resources` tags answered `code`; `cleared`: the tags were nulls.
pub(super) fn tags(resources: usize, code: i32, cleared: bool) {
    TAG_CALLS.fetch_add(1, Relaxed);
    if cleared {
        TAGS_CLEARED.fetch_add(1, Relaxed);
    } else {
        TAG_RESOURCES.fetch_add(resources as u64, Relaxed);
    }
    if code != 0 {
        TAGS_FAILED.fetch_add(1, Relaxed);
    }
}

/// `slDLSSGSetOptions` answered `code`.
pub(super) fn options(code: i32) {
    OPTIONS.fetch_add(1, Relaxed);
    LAST_OPTIONS_CODE.store(code, Relaxed);
}

/// A present began; `with_inputs`: depth and motion vectors of an upscaling since the last present were tagged.
pub(super) fn present(with_inputs: bool) {
    PRESENTS.fetch_add(1, Relaxed);
    if with_inputs {
        PRESENTS_WITH_INPUTS.fetch_add(1, Relaxed);
    }
    // The foreground window as the system has it (our own call, not the patched import).
    if foreground_is_ours() {
        FOREGROUND_OURS.fetch_add(1, Relaxed);
    } else {
        FOREGROUND_OTHER.fetch_add(1, Relaxed);
    }
}

/// The state `slDLSSGGetState` gave after a present.
pub(super) fn state(state: &super::abi::DlssgState) {
    STATE_CALLS.fetch_add(1, Relaxed);
    SEEN.read.store(true, Relaxed);
    SEEN.status.store(state.status, Relaxed);
    SEEN.presented
        .store(state.num_frames_actually_presented, Relaxed);
    SEEN.min_width_or_height
        .store(state.min_width_or_height, Relaxed);
    SEEN.frames_max
        .store(state.num_frames_to_generate_max, Relaxed);
    SEEN.vsync_support
        .store(u32::from(state.is_vsync_support_available), Relaxed);
    SEEN.dynamic_mfg
        .store(u32::from(state.is_dynamic_mfg_supported), Relaxed);
    SEEN.estimated_vram
        .store(state.estimated_vram_usage_in_bytes, Relaxed);
    SEEN.fence_value.store(
        state.last_present_inputs_processing_completion_fence_value,
        Relaxed,
    );
    SEEN.presents.fetch_add(1, Relaxed);
    if state.num_frames_actually_presented > 1 {
        SEEN.generated_presents.fetch_add(1, Relaxed);
    }
    SEEN.most_shown
        .fetch_max(state.num_frames_actually_presented, Relaxed);
}

/// Whether the foreground window belongs to this process (what Streamline's focus check asks, less its look at
/// the parent process).
pub(super) fn foreground_is_ours() -> bool {
    // SAFETY: plain queries.
    unsafe {
        let window = GetForegroundWindow();
        if window.is_null() {
            return false;
        }
        let mut process = 0u32;
        GetWindowThreadProcessId(window, &mut process);
        process == GetCurrentProcessId()
    }
}

/// How many information lines of Streamline's frame generation plugins reached the log, and the cap.
static FORWARDED: AtomicU32 = AtomicU32::new(0);
const FORWARD_MOST: u32 = 300;
/// The hash of the last line forwarded (the plugin repeats a line every present when it is in a state).
static LAST_FORWARDED: AtomicU64 = AtomicU64::new(0);

/// Whether an information line of Streamline is about frame generation, its pacing, Reflex or the swap chain.
pub(super) fn info_wanted(text: &str) -> bool {
    const WORDS: [&str; 14] = [
        "DLSS-G",
        "DLSSG",
        "dlss_g",
        "interpolat",
        "pacer",
        "Pacer",
        "Reflex",
        "reflex",
        "PCL",
        "swap-chain",
        "VSync",
        "vsync",
        "constants",
        "focus",
    ];
    WORDS.iter().any(|w| text.contains(w))
}

/// Sends an information line of Streamline to the log when it is about frame generation: not the same line twice
/// in a row, at most [`FORWARD_MOST`] a run. Whether it was sent.
pub(super) fn forward_info(text: &str) -> bool {
    if !info_wanted(text) {
        return false;
    }
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    if LAST_FORWARDED.swap(hash, Relaxed) == hash {
        return false;
    }
    if FORWARDED.fetch_add(1, Relaxed) >= FORWARD_MOST {
        return false;
    }
    tracing::info!(target: "streamline", "{text}");
    true
}

/// Which `status` bits the state reports, by their names in the SDK (`DLSSGStatus`).
pub(super) fn status_words(status: u32) -> String {
    if status == 0 {
        return "ok".into();
    }
    let names = [
        (1, "resolution too low"),
        (2, "Reflex not detected at run time"),
        (4, "HDR format not supported"),
        (8, "common constants invalid"),
        (16, "GetCurrentBackBufferIndex not called"),
    ];
    let mut words: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| status & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    if status & !0x1f != 0 {
        words.push("other bits");
    }
    words.join(", ")
}

/// The once-a-line report: every field of the state and what was sent since the last line.
pub(super) fn line(frames: f64, framegen_on: bool, wanted: u32) {
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let per = |n: u64| n as f64 / frames.max(1.0);
    let [
        markers,
        constants,
        constants_failed,
        tag_calls,
        tag_resources,
        tags_failed,
        tags_cleared,
        options,
        state_calls,
        presents,
        inputs,
        ours,
        other,
        asked,
        answered,
    ] = [
        &MARKERS,
        &CONSTANTS,
        &CONSTANTS_FAILED,
        &TAG_CALLS,
        &TAG_RESOURCES,
        &TAGS_FAILED,
        &TAGS_CLEARED,
        &OPTIONS,
        &STATE_CALLS,
        &PRESENTS,
        &PRESENTS_WITH_INPUTS,
        &FOREGROUND_OURS,
        &FOREGROUND_OTHER,
        &ASKED_OF_US,
        &ANSWERED_OURS,
    ]
    .map(take);
    let generated = SEEN.generated_presents.swap(0, Relaxed);
    let read = SEEN.presents.swap(0, Relaxed);
    let most = SEEN.most_shown.swap(0, Relaxed);
    let code = LAST_OPTIONS_CODE.load(Relaxed);
    if !SEEN.read.load(Relaxed) {
        tracing::info!(
            "DLSS-G state: not read yet ({presents} presents; {markers} markers, {constants} constants, {tag_calls} tag calls, {options} option sets sent)"
        );
        return;
    }
    let status = SEEN.status.load(Relaxed);
    tracing::info!(
        "DLSS-G state: on {framegen_on} (asked {wanted}x), status {status:#x} ({}), numFramesActuallyPresented {} (most {most}, {generated} of {read} read presents above 1), minWidthOrHeight {}, numFramesToGenerateMax {}, vsync support {}, dynamic MFG {}, estimatedVRAM {} MB, inputs fence value {}; options last answered {}; window: foreground ours at {ours} presents, another process' at {other}, focus asked of the imports {asked} times, answered ours {answered} times ({}); sent per frame: {:.2} markers, {:.2} constants ({constants_failed} failed), {:.2} tag calls ({:.2} resources, {tags_failed} failed, {tags_cleared} cleared), {:.2} option sets, {:.2} state reads; presents {presents}, with depth and motion vectors {inputs}; plugin lines forwarded {}",
        status_words(status),
        SEEN.presented.load(Relaxed),
        SEEN.min_width_or_height.load(Relaxed),
        SEEN.frames_max.load(Relaxed),
        SEEN.vsync_support.load(Relaxed) != 0,
        SEEN.dynamic_mfg.load(Relaxed) != 0,
        SEEN.estimated_vram.load(Relaxed) >> 20,
        SEEN.fence_value.load(Relaxed),
        if code == i32::MIN {
            "never".to_string()
        } else {
            code.to_string()
        },
        if spoofing() {
            "VICTORY_FRAMEGEN_FOCUS patched"
        } else {
            "not patched"
        },
        per(markers),
        per(constants),
        per(tag_calls),
        per(tag_resources),
        per(options),
        per(state_calls),
        FORWARDED.load(Relaxed).min(FORWARD_MOST),
    );
    // The reason, said plainly, when the numbers say it.
    if framegen_on && read > 0 && generated == 0 && status == 0 {
        if other > 0 && ours == 0 && !spoofing() {
            tracing::warn!(
                "DLSS Frame Generation is on with status 0 and shows no generated frame, and another process' window is in front: Streamline's plugin generates only while this process owns the foreground window (\"DLSS-G disabled: window not focused\"); VICTORY_FRAMEGEN_FOCUS=1 answers it for unattended runs"
            );
        } else if other > 0 && ours == 0 {
            tracing::warn!(
                "DLSS Frame Generation shows no generated frame although the focus check answers ours ({answered} answers of {asked}): the reason is not the focus; read the plugin lines above"
            );
        }
    }
}

/// `VICTORY_FRAMEGEN_FOCUS`: `1` always, `0` never, unset: with `VICTORY_AB` (the unattended A/B parks the window).
pub(super) fn focus_wanted() -> bool {
    focus_wanted_with(
        std::env::var("VICTORY_FRAMEGEN_FOCUS").ok().as_deref(),
        std::env::var_os("VICTORY_AB").is_some(),
    )
}

fn focus_wanted_with(value: Option<&str>, ab: bool) -> bool {
    match value.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => ab,
    }
}

/// Our window, for the patched import (0: none known: the system's answer stands).
static OURS: AtomicIsize = AtomicIsize::new(0);
static SPOOFING: AtomicBool = AtomicBool::new(false);
static SPOOF_LOCK: Mutex<()> = Mutex::new(());

pub(super) fn spoofing() -> bool {
    SPOOFING.load(Relaxed)
}

/// The window the presents go to.
pub(super) fn window_made(window: isize) {
    OURS.store(window, Relaxed);
}

/// The replacement of `GetForegroundWindow` in Streamline's modules: the system's answer when the foreground window
/// is this process' own, else our window.
unsafe extern "system" fn foreground_window() -> HWND {
    ASKED_OF_US.fetch_add(1, Relaxed);
    // SAFETY: plain queries.
    unsafe {
        let real = GetForegroundWindow();
        let ours = OURS.load(Relaxed) as HWND;
        if ours.is_null() || IsWindow(ours) == 0 {
            return real;
        }
        if !real.is_null() {
            let mut process = 0u32;
            GetWindowThreadProcessId(real, &mut process);
            if process == GetCurrentProcessId() {
                return real;
            }
        }
        ANSWERED_OURS.fetch_add(1, Relaxed);
        ours
    }
}

/// The modules of Streamline's folder whose `GetForegroundWindow` import is replaced.
const MODULES: [&str; 6] = [
    "sl.common.dll",
    "sl.dlss_g.dll",
    "sl.pcl.dll",
    "sl.reflex.dll",
    "sl.interposer.dll",
    "sl.dlss.dll",
];

/// Replaces the `GetForegroundWindow` import of Streamline's modules (once). The patched import count and the
/// modules are logged. Needs a window ([`window_made`]); false if there was none or nothing was found.
pub(super) fn spoof_foreground() -> bool {
    let _guard = SPOOF_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if SPOOFING.load(Relaxed) {
        return true;
    }
    if OURS.load(Relaxed) == 0 {
        return false;
    }
    let mut patched = Vec::new();
    for name in MODULES {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; the handle of a module that stays loaded (Streamline is never unloaded).
        let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if module.is_null() {
            continue;
        }
        // SAFETY: the base of a mapped module of this process.
        match unsafe {
            patch_import(
                module.cast::<u8>(),
                "USER32.dll",
                "GetForegroundWindow",
                foreground_window as usize,
            )
        } {
            Ok(true) => patched.push(name),
            Ok(false) => {}
            Err(why) => tracing::warn!("VICTORY_FRAMEGEN_FOCUS: {name}: {why}"),
        }
    }
    if patched.is_empty() {
        tracing::warn!(
            "VICTORY_FRAMEGEN_FOCUS: no module of Streamline imports GetForegroundWindow here; the plugin's focus check, if it asks, is answered by the system"
        );
        return false;
    }
    SPOOFING.store(true, Relaxed);
    tracing::info!(
        modules = %patched.join(", "),
        "VICTORY_FRAMEGEN_FOCUS: Streamline's modules see our window as the foreground one (its plugin generates frames only for a focused window)"
    );
    true
}

/// The IAT slot (an offset from the image base) holding the import `function` of `dll` in a mapped PE image
/// (64-bit), and whether the import is by name at all.
pub(super) fn find_import(
    image: &[u8],
    dll: &str,
    function: &str,
) -> Result<Option<usize>, &'static str> {
    let u16_at = |at: usize| {
        image
            .get(at..at + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |at: usize| {
        image
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    fn c_str(image: &[u8], at: usize) -> Option<&[u8]> {
        let rest = image.get(at..)?;
        let end = rest.iter().position(|&b| b == 0)?;
        Some(&rest[..end])
    }
    if u16_at(0) != Some(0x5a4d) {
        return Err("no DOS header");
    }
    let pe = u32_at(0x3c).ok_or("short image")? as usize;
    if u32_at(pe) != Some(0x0000_4550) {
        return Err("no PE header");
    }
    let optional = pe + 24;
    if u16_at(optional) != Some(0x20b) {
        return Err("not a 64-bit image");
    }
    // DataDirectory[1] (imports) is at 112 + 8 in the 64-bit optional header.
    let table = u32_at(optional + 120).ok_or("short image")? as usize;
    if table == 0 {
        return Ok(None);
    }
    let mut descriptor = table;
    loop {
        let (original, name, first) = (
            u32_at(descriptor).ok_or("short import table")? as usize,
            u32_at(descriptor + 12).ok_or("short import table")? as usize,
            u32_at(descriptor + 16).ok_or("short import table")? as usize,
        );
        if name == 0 && first == 0 {
            return Ok(None);
        }
        if c_str(image, name).is_some_and(|n| n.eq_ignore_ascii_case(dll.as_bytes())) {
            // The names come from the original thunks (the bound ones may already hold addresses).
            let names = if original != 0 { original } else { first };
            let mut index = 0;
            loop {
                let entry = image
                    .get(names + index * 8..names + index * 8 + 8)
                    .ok_or("short thunk table")?;
                let entry = u64::from_le_bytes(entry.try_into().unwrap_or_default());
                if entry == 0 {
                    break;
                }
                if entry >> 63 == 0
                    && let Some(by_name) = c_str(image, entry as usize + 2)
                    && by_name == function.as_bytes()
                {
                    return Ok(Some(first + index * 8));
                }
                index += 1;
            }
        }
        descriptor += 20;
    }
}

/// Points the `function` import of `dll` in the module at `base` to `to`; whether there was one.
///
/// # Safety
/// `base` is the base of a mapped 64-bit module of this process, which stays mapped; `to` is a function of the
/// import's signature.
unsafe fn patch_import(
    base: *const u8,
    dll: &str,
    function: &str,
    to: usize,
) -> Result<bool, &'static str> {
    // SAFETY: the headers say how big the image is; a slice makes no access.
    let size = unsafe {
        let pe = base.add(0x3c).cast::<u32>().read_unaligned() as usize;
        base.add(pe + 24 + 56).cast::<u32>().read_unaligned() as usize
    };
    // SAFETY: the mapped image of the module.
    let image = unsafe { std::slice::from_raw_parts(base, size) };
    let Some(slot) = find_import(image, dll, function)? else {
        return Ok(false);
    };
    // SAFETY: the slot is inside the image's import address table.
    unsafe {
        let at = base.add(slot).cast::<usize>().cast_mut();
        let mut old = 0;
        if VirtualProtect(at.cast(), 8, PAGE_READWRITE, &mut old) == 0 {
            return Err("the import table cannot be written");
        }
        at.write_volatile(to);
        let mut again = 0;
        VirtualProtect(at.cast(), 8, old, &mut again);
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 64-bit image of 0x400 bytes with one import descriptor: `dll` importing `names` (by name), with the
    /// descriptor table at 0x100, thunks at 0x200 (original) and 0x280 (address table), names from 0x300.
    fn image(dll: &str, names: &[&str]) -> Vec<u8> {
        let mut b = vec![0u8; 0x400];
        b[0..2].copy_from_slice(&0x5a4du16.to_le_bytes());
        b[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        b[0x40..0x44].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        b[0x40 + 24..0x40 + 26].copy_from_slice(&0x20bu16.to_le_bytes());
        b[0x40 + 24 + 120..0x40 + 24 + 124].copy_from_slice(&0x100u32.to_le_bytes());
        b[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
        b[0x10c..0x110].copy_from_slice(&0x3c0u32.to_le_bytes());
        b[0x110..0x114].copy_from_slice(&0x280u32.to_le_bytes());
        b[0x3c0..0x3c0 + dll.len()].copy_from_slice(dll.as_bytes());
        let mut at = 0x300;
        for (i, name) in names.iter().enumerate() {
            b[0x200 + i * 8..0x208 + i * 8].copy_from_slice(&(at as u64).to_le_bytes());
            b[0x280 + i * 8..0x288 + i * 8].copy_from_slice(&0xdead_beef_u64.to_le_bytes());
            b[at + 2..at + 2 + name.len()].copy_from_slice(name.as_bytes());
            at += 2 + name.len() + 1;
        }
        b
    }

    #[test]
    fn the_import_slot_is_found_by_dll_and_function_name() {
        let b = image(
            "USER32.dll",
            &["SendInput", "GetForegroundWindow", "IsWindow"],
        );
        assert_eq!(
            find_import(&b, "user32.dll", "GetForegroundWindow"),
            Ok(Some(0x280 + 8))
        );
        assert_eq!(
            find_import(&b, "USER32.dll", "IsWindow"),
            Ok(Some(0x280 + 16))
        );
        assert_eq!(find_import(&b, "USER32.dll", "GetFocus"), Ok(None));
        assert_eq!(
            find_import(&b, "KERNEL32.dll", "GetForegroundWindow"),
            Ok(None)
        );
    }

    #[test]
    fn a_short_or_foreign_image_is_an_error_not_a_panic() {
        assert!(find_import(&[0u8; 8], "USER32.dll", "IsWindow").is_err());
        let mut b = image("USER32.dll", &["IsWindow"]);
        b[0x40 + 24..0x40 + 26].copy_from_slice(&0x10bu16.to_le_bytes());
        assert_eq!(
            find_import(&b, "USER32.dll", "IsWindow"),
            Err("not a 64-bit image")
        );
        let mut b = image("USER32.dll", &["IsWindow"]);
        b[0x10c..0x110].copy_from_slice(&0x3f8u32.to_le_bytes());
        assert!(find_import(&b, "USER32.dll", "IsWindow").is_ok());
    }

    #[test]
    fn the_focus_switch_is_on_for_the_unattended_ab_unless_it_is_set_to_0() {
        assert!(focus_wanted_with(Some("1"), false));
        assert!(!focus_wanted_with(Some("0"), true));
        assert!(focus_wanted_with(None, true));
        assert!(focus_wanted_with(Some("auto"), true));
        assert!(!focus_wanted_with(None, false));
    }

    #[test]
    fn the_plugin_lines_about_frame_generation_are_forwarded_and_the_rest_is_not() {
        assert!(info_wanted("DLSS-G disabled: window not focused"));
        assert!(info_wanted(
            "DLSS-G interpolation state changed from disabled to enabled (mode=eOn)"
        ));
        assert!(info_wanted(
            "Created swap-chain 0x1 (2560,1440) - buffers 2 (requested 2) - vsync 0"
        ));
        assert!(!info_wanted("Plugin sl.dlss loaded"));
    }

    #[test]
    fn the_status_bits_have_the_sdks_names() {
        assert_eq!(status_words(0), "ok");
        assert_eq!(status_words(2), "Reflex not detected at run time");
        assert_eq!(
            status_words(8 | 16),
            "common constants invalid, GetCurrentBackBufferIndex not called"
        );
        assert!(status_words(0x100).contains("other bits"));
    }
}

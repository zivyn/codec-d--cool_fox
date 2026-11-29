//! The display and what the system shell does for a title: HDR mode, screen
//! timeout deferrals, launching URIs, screenshots (the next presented frame
//! is read back into a PNG in the `screenshots` folder beside the title's
//! storage, on the data drive; F12 takes one too, see
//! `victory_gpu::screenshot`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use victory_gpu::screenshot::{self, Failure, Saved};

use super::census;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, S_OK, add_ref, missing, put, text,
};
use crate::runtime;

/// HDR mode; asked for with this interface id since 2020.
pub const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
pub const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
/// Launching URIs and screen timeout deferrals; the interface id is the
/// provider's.
pub const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
/// Screenshots and clips.
pub const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// As the title (2026) asks for it; it calls 0x28 (take a
/// screenshot) with the public API's arguments.
pub const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

pub static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
pub static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
pub static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

/// `XDisplayHdrModeResult` for HDR mode off: we present in SDR, so the title
/// must render SDR.
const HDR_DISABLED: u32 = 2;

/// `XDisplayHdrModeInfo`: the display's tone map luminances, in nits.
#[repr(C)]
struct HdrModeInfo {
    min_tone_map_luminance: f32,
    max_tone_map_luminance: f32,
    max_full_frame_tone_map_luminance: f32,
}

/// What an SDR output has to say: black at 0 and white at the 80 nits that
/// scRGB calls 1.0, over the whole frame as well. With HDR off the title
/// should not read them; if it does, they describe the display it gets.
const SDR_INFO: HdrModeInfo = HdrModeInfo {
    min_tone_map_luminance: 0.0,
    max_tone_map_luminance: 80.0,
    max_full_frame_tone_map_luminance: 80.0,
};

// shortcut: HDR output is not done (see the presentation items in
// `TODO.md`); report enabled, with the host display's luminance, once the
// swap chain can present HDR.
extern "system" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    census::note("display", "hdr mode");
    tracing::info!(preference, "HDR mode: disabled (SDR presentation)");
    if !info.is_null() {
        // SAFETY: the title passes room for an `XDisplayHdrModeInfo`.
        unsafe { info.cast::<HdrModeInfo>().write_unaligned(SDR_INFO) };
    }
    HDR_DISABLED
}

/// Nothing launches URIs for the title: no store, browser or console app
/// exists here, and the console's are online services.
extern "system" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    census::note("display", "launch uri");
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

/// A deferral keeps the host display on, as on the console, through a
/// power request; the handle is that request.
#[cfg(windows)]
extern "system" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Power::{
        PowerCreateRequest, PowerRequestDisplayRequired, PowerSetRequest,
    };
    use windows_sys::Win32::System::Threading::{
        POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
    };
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    let mut reason: Vec<u16> = "Title display deferral\0".encode_utf16().collect();
    let mut context = REASON_CONTEXT {
        Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
        ..Default::default()
    };
    context.Reason.SimpleReasonString = reason.as_mut_ptr();
    // SAFETY: a valid context; the string is copied by the call.
    let request = unsafe { PowerCreateRequest(&context) };
    if request as isize == -1 {
        return last_error();
    }
    // SAFETY: the request we just created.
    if unsafe { PowerSetRequest(request, PowerRequestDisplayRequired) } == 0 {
        let hr = last_error();
        // SAFETY: as above; not handed out.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(request) };
        return hr;
    }
    put(out, request)
}

#[cfg(windows)]
extern "system" fn close_deferral(_: This, handle: *mut c_void) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Power::{PowerClearRequest, PowerRequestDisplayRequired};
    if !handle.is_null() {
        // SAFETY: a request from `acquire_deferral`.
        unsafe {
            PowerClearRequest(handle, PowerRequestDisplayRequired);
            CloseHandle(handle);
        }
    }
}

#[cfg(windows)]
fn last_error() -> HRESULT {
    // SAFETY: no preconditions.
    let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    (0x8007_0000 | (code & 0xffff)) as i32
}

//// Diagnostic screenshots and clips are developer tools of the console's
/// capture service (they land in the title's partition for a test lab);
/// they fail the way the system reports a service the platform does not
/// have, `ERROR_NOT_SUPPORTED`, and leave what the title passed for the
/// result untouched, so a title that checks the status goes on.
extern "system" fn capture_unavailable(_: This) -> HRESULT {
    census::note("capture", "diagnostic capture");
    tracing::info!("diagnostic capture not available: nothing taken");
    NOT_SUPPORTED
}

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
/// How long a screenshot call waits for a frame to be presented (a title
/// presents every few tens of milliseconds; a stalled one is given 5 s).
const SCREENSHOT_WAIT: Duration = Duration::from_secs(5);
static SCREENSHOTS: AtomicU64 = AtomicU64::new(0);

/// The id of a new screenshot: the file it is saved in, without `.png`.
fn local_id() -> String {
    let unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let n = SCREENSHOTS.fetch_add(1, Ordering::Relaxed) + 1;
    format!("shot-{unix}-{n}")
}

/// A screenshot id that names a file of ours and nothing else.
fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

type Taker<'a> = &'a dyn Fn(PathBuf, Duration) -> Result<Saved, Failure>;

/// The core of `XAppCaptureTakeScreenshot`: a picture of the next presented
/// frame in `folder`, its id written through `result` (the struct starts
/// with the id, a NUL-terminated string).
///
/// shortcut: `availableScreenshotFormats`, the field after the id, stays as
/// the title had it (zeroed in the documentation's example, meaning no HDR
/// copy): the id array's length (`APPCAPTURE_MAX_LOCALID_LENGTH`) is not
/// known to us, and a write at a guessed offset could land outside the
/// title's struct. Only an SDR picture exists, so what the title reads
/// there is what it needs.
fn take_with(taker: Taker<'_>, folder: &Path, result: *mut u8, wait: Duration) -> HRESULT {
    if result.is_null() {
        return E_INVALIDARG;
    }
    let id = local_id();
    match taker(folder.join(format!("{id}.png")), wait) {
        Ok(saved) => {
            census::note("capture", "screenshot taken");
            tracing::info!(id, path = %saved.path.display(), "screenshot taken");
            // SAFETY: the title passes its result struct, which holds an id
            // string of a console's length (a GUID's 36 characters at
            // least); ours is shorter.
            unsafe {
                result.copy_from_nonoverlapping(id.as_ptr(), id.len());
                result.add(id.len()).write(0);
            }
            S_OK
        }
        Err(failure) => {
            census::note("capture", "screenshot failed");
            tracing::warn!(?failure, "screenshot not taken");
            match failure {
                Failure::Format(_) => NOT_SUPPORTED,
                _ => E_FAIL,
            }
        }
    }
}

/// `XAppCaptureTakeScreenshot(user, result)`.
extern "system" fn take_screenshot(_: This, _user: *const c_void, result: *mut u8) -> HRESULT {
    let title = runtime::title();
    if title.storage.as_os_str().is_empty() {
        return NOT_SUPPORTED;
    }
    take_with(
        &screenshot::take,
        &title.screenshots(),
        result,
        SCREENSHOT_WAIT,
    )
}

/// Screenshot streams the title has open: a handle and the file's bytes
/// (a screenshot is a few MB).
static STREAMS: Mutex<Vec<(usize, Arc<Vec<u8>>)>> = Mutex::new(Vec::new());
static NEXT_STREAM: AtomicU64 = AtomicU64::new(0x5c00_0001);

fn open_in(folder: &Path, id: &str, format: u32, handle: *mut usize, total: *mut u64) -> HRESULT {
    if handle.is_null() || !valid_id(id) {
        return E_INVALIDARG;
    }
    // Only the SDR picture exists.
    if format & 0xffff != 1 {
        return NOT_SUPPORTED;
    }
    let Ok(bytes) = std::fs::read(folder.join(format!("{id}.png"))) else {
        return E_FAIL;
    };
    let size = bytes.len() as u64;
    let key = NEXT_STREAM.fetch_add(1, Ordering::Relaxed) as usize;
    STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((key, Arc::new(bytes)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { handle.write(key) };
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(size) };
    }
    S_OK
}

/// `XAppCaptureOpenScreenshotStream(localId, format, handle, totalBytes)`.
extern "system" fn open_stream(
    _: This,
    local_id: *const c_char,
    format: u32,
    handle: *mut usize,
    total: *mut u64,
) -> HRESULT {
    let title = runtime::title();
    match text(local_id) {
        Some(id) if !title.storage.as_os_str().is_empty() => {
            open_in(&title.screenshots(), &id, format, handle, total)
        }
        _ => E_INVALIDARG,
    }
}

/// `XAppCaptureReadScreenshotStream(handle, start, bytesToRead, buffer, written)`.
extern "system" fn read_stream(
    _: This,
    handle: usize,
    start: u64,
    wanted: u32,
    buffer: *mut u8,
    written: *mut u32,
) -> HRESULT {
    if buffer.is_null() || written.is_null() {
        return E_INVALIDARG;
    }
    let bytes = {
        let streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
        match streams.iter().find(|(key, _)| *key == handle) {
            Some((_, bytes)) => Arc::clone(bytes),
            None => return E_INVALIDARG,
        }
    };
    let from = usize::try_from(start).map_or(bytes.len(), |s| s.min(bytes.len()));
    let n = (bytes.len() - from).min(wanted as usize);
    // SAFETY: the title passes a buffer of `wanted` bytes; `n` is at most that.
    unsafe {
        buffer.copy_from_nonoverlapping(bytes[from..].as_ptr(), n);
        written.write(n as u32);
    }
    S_OK
}

/// `XAppCaptureCloseScreenshotStream(handle)`.
extern "system" fn close_stream(_: This, handle: usize) -> HRESULT {
    let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let before = streams.len();
    streams.retain(|(key, _)| *key != handle);
    if streams.len() == before {
        E_INVALIDARG
    } else {
        S_OK
    }
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

#[cfg(windows)]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);
#[cfg(not(windows))]
static SHELL_VTABLE: Methods<4> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),
]);

// 0x18 to 0x28 are the title's own; the three after them follow the public
// header's order (take, open, read, close) and are not yet seen called: a
// title that opens a stream shows `capture` lines in the log.
static CAPTURE_VTABLE: Methods<9> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    capture_unavailable as *const (), // 0x18 diagnostic screenshot
    capture_unavailable as *const (), // 0x20 diagnostic clip
    take_screenshot as *const (),     // 0x28 screenshot
    open_stream as *const (),         // 0x30 open the screenshot stream
    read_stream as *const (),         // 0x38 read it
    close_stream as *const (),        // 0x40 close it
]);

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    /// With HDR off the title is told so, with or without room for the
    /// display's luminances, for either preference; the luminances are an
    /// SDR display's, never uninitialised.
    #[test]
    fn hdr_is_off_and_the_display_is_described_as_sdr() {
        type Hdr = extern "system" fn(This, u32, *mut c_void) -> u32;
        let hdr = method::<Hdr>(&HDR_OBJECT, 0x20);
        for preference in [0, 1] {
            assert_eq!(
                hdr(&HDR_OBJECT, preference, std::ptr::null_mut()),
                HDR_DISABLED
            );
            let mut info = [f32::NAN; 3];
            assert_eq!(
                hdr(&HDR_OBJECT, preference, info.as_mut_ptr().cast()),
                HDR_DISABLED
            );
            assert_eq!(info, [0.0, 80.0, 80.0]);
        }
        assert_eq!(size_of::<HdrModeInfo>(), 12);
    }

    /// The diagnostic captures fail as unsupported and leave the title's
    /// result alone.
    #[test]
    fn diagnostic_captures_are_unsupported_and_write_nothing() {
        type Capture = extern "system" fn(This) -> HRESULT;
        for slot in [0x18, 0x20] {
            assert_eq!(
                method::<Capture>(&CAPTURE_OBJECT, slot)(&CAPTURE_OBJECT),
                NOT_SUPPORTED
            );
        }
    }

    /// A taker that writes the file as the present would.
    fn writes(path: PathBuf, _: Duration) -> Result<Saved, Failure> {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"png bytes of a picture").unwrap();
        Ok(Saved {
            path,
            width: 4,
            height: 2,
        })
    }

    #[test]
    fn a_screenshot_gives_its_id_and_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut result = [0x5au8; 128];
        let hr = take_with(&writes, dir.path(), result.as_mut_ptr(), Duration::ZERO);
        assert_eq!(hr, S_OK);
        let end = result.iter().position(|&b| b == 0).unwrap();
        let id = std::str::from_utf8(&result[..end]).unwrap();
        assert!(valid_id(id), "{id}");
        assert!(dir.path().join(format!("{id}.png")).exists());
        // The rest of the title's struct is not touched.
        assert!(result[end + 1..].iter().all(|&b| b == 0x5a));
        // Two pictures, two ids.
        let mut again = [0u8; 128];
        take_with(&writes, dir.path(), again.as_mut_ptr(), Duration::ZERO);
        assert_ne!(&again[..end], &result[..end]);
    }

    #[test]
    fn a_screenshot_that_cannot_be_taken_fails_and_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut result = [0x5au8; 64];
        for (failure, expected) in [
            (Failure::NoFrame, E_FAIL),
            (Failure::Busy, E_FAIL),
            (Failure::Write("disk full".into()), E_FAIL),
            (Failure::Format(40), NOT_SUPPORTED),
        ] {
            let fails =
                move |_: PathBuf, _: Duration| -> Result<Saved, Failure> { Err(failure.clone()) };
            let hr = take_with(&fails, dir.path(), result.as_mut_ptr(), Duration::ZERO);
            assert_eq!(hr, expected);
            assert!(result.iter().all(|&b| b == 0x5a));
        }
        // No room for an id: refused before a frame is asked for.
        let never = |_: PathBuf, _: Duration| -> Result<Saved, Failure> { panic!("asked") };
        assert_eq!(
            take_with(&never, dir.path(), std::ptr::null_mut(), Duration::ZERO),
            E_INVALIDARG
        );
    }

    #[test]
    fn a_screenshot_is_read_back_through_a_stream_in_pieces() {
        let dir = tempfile::tempdir().unwrap();
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * 31) as u8).collect();
        std::fs::write(dir.path().join("shot-1-1.png"), &bytes).unwrap();
        let (mut handle, mut total) = (0usize, 0u64);
        assert_eq!(
            open_in(dir.path(), "shot-1-1", 1, &mut handle, &mut total),
            S_OK
        );
        assert_ne!(handle, 0);
        assert_eq!(total, 1000);
        let mut read = Vec::new();
        let mut buffer = [0u8; 300];
        let mut written = 0u32;
        while read.len() < 1000 {
            let hr = read_stream(
                &CAPTURE_OBJECT,
                handle,
                read.len() as u64,
                buffer.len() as u32,
                buffer.as_mut_ptr(),
                &mut written,
            );
            assert_eq!(hr, S_OK);
            read.extend_from_slice(&buffer[..written as usize]);
        }
        assert_eq!(read, bytes);
        // Past the end: nothing, not an error.
        let hr = read_stream(
            &CAPTURE_OBJECT,
            handle,
            5000,
            10,
            buffer.as_mut_ptr(),
            &mut written,
        );
        assert_eq!((hr, written), (S_OK, 0));
        assert_eq!(close_stream(&CAPTURE_OBJECT, handle), S_OK);
        // Closed: the handle is gone, and closing twice is an error.
        assert_eq!(
            read_stream(
                &CAPTURE_OBJECT,
                handle,
                0,
                10,
                buffer.as_mut_ptr(),
                &mut written
            ),
            E_INVALIDARG
        );
        assert_eq!(close_stream(&CAPTURE_OBJECT, handle), E_INVALIDARG);
    }

    #[test]
    fn a_stream_opens_only_our_sdr_pictures() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("shot-2-1.png"), b"x").unwrap();
        std::fs::write(dir.path().join("secret.txt"), b"x").unwrap();
        let (mut handle, mut total) = (0usize, 0u64);
        let mut open =
            |id: &str, format: u32| open_in(dir.path(), id, format, &mut handle, &mut total);
        // HDR does not exist; the high half of the register is not the format.
        assert_eq!(open("shot-2-1", 2), NOT_SUPPORTED);
        assert_eq!(open("shot-2-1", 0xabcd_0001), S_OK);
        // A name that is not an id: refused, never joined to the folder.
        let long = "x".repeat(65);
        for bad in [
            "",
            "..\\secret",
            "../secret",
            "a/b",
            "secret.txt",
            long.as_str(),
        ] {
            assert_eq!(open(bad, 1), E_INVALIDARG, "{bad}");
        }
        // A picture that is not there.
        assert_eq!(open("shot-9-9", 1), E_FAIL);
        assert_eq!(
            open_in(dir.path(), "shot-2-1", 1, std::ptr::null_mut(), &mut total),
            E_INVALIDARG
        );
    }

    #[test]
    fn sdr_and_display_deferrals() {
        type Acquire = extern "system" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "system" fn(This, *mut c_void);
        let mut handle = std::ptr::null_mut();
        match method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle) {
            S_OK => {
                assert!(!handle.is_null());
                method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
            }
            // Windows can reject display power requests on some hosts.
            NOT_SUPPORTED => assert!(handle.is_null()),
            hr => panic!("unexpected display deferral HRESULT {:#010x}", hr as u32),
        }
    }
}

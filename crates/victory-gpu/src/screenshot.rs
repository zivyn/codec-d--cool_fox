//! Screenshots of the frame the host presents: the console's capture service
//! (`XAppCaptureTakeScreenshot`) and the F12 key.
//!
//! A request ([`take`], or F12 in a window of ours) is picked up by the next
//! present, which copies the frame it shows into a read-back buffer; the rows
//! are turned into 8-bit RGB (an HDR or 10-bit frame is clamped to SDR) and a
//! thread of its own encodes the PNG and writes it, so the present waits for
//! a copy and nothing else. The file goes to the folder the caller names
//! ([`set_folder`]: `screenshots` beside the title's storage, under the data
//! directory, never the system drive). Works in every build, not only the
//! diagnostics one.
//!
//! `VICTORY_SCREENSHOT_KEY=0` turns F12 off.

// Only Windows presents; the rest of the code is built (and tested) everywhere.
#![cfg_attr(not(windows), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;

/// A picture that was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Saved {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
}

/// Why there is no picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// Another request is waiting for its frame.
    Busy,
    /// No frame was presented in time (nothing is on the screen yet, or
    /// the title stopped presenting).
    NoFrame,
    /// The frame's format (a DXGI format number) is not one of the 8-bit,
    /// 10-bit or half-float color formats.
    Format(u32),
    /// The file could not be written.
    Write(String),
}

/// A request a present has taken.
pub(crate) struct Request {
    id: u64,
    path: PathBuf,
}

struct State {
    pending: Option<Request>,
    next: u64,
    done: Option<(u64, Result<Saved, Failure>)>,
    /// Pictures asked for by F12, for their names.
    keys: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    pending: None,
    next: 1,
    done: None,
    keys: 0,
});
static CHANGED: Condvar = Condvar::new();
/// A request is waiting: the present's one-load check.
static PENDING: AtomicBool = AtomicBool::new(false);
static FOLDER: Mutex<Option<PathBuf>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where F12's pictures go (until set, F12 does nothing).
pub fn set_folder(folder: PathBuf) {
    *FOLDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(folder);
}

/// The file name of picture `n` taken at `unix` seconds.
pub fn file_name(unix: u64, n: u64) -> String {
    format!("shot-{unix}-{n}.png")
}

/// Asks the next present for a picture, written to `path`, and waits up to
/// `wait` for it to be written.
pub fn take(path: PathBuf, wait: Duration) -> Result<Saved, Failure> {
    let id = {
        let mut state = lock();
        if state.pending.is_some() {
            return Err(Failure::Busy);
        }
        let id = state.next;
        state.next += 1;
        state.pending = Some(Request { id, path });
        state.done = None;
        PENDING.store(true, Relaxed);
        id
    };
    let deadline = Instant::now() + wait;
    let mut state = lock();
    loop {
        if let Some((done, result)) = &state.done
            && *done == id
        {
            return result.clone();
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            // Not taken: withdrawn, so a late present does not write a file
            // nobody waits for. Taken: it finishes on its own.
            if state.pending.as_ref().is_some_and(|r| r.id == id) {
                state.pending = None;
                PENDING.store(false, Relaxed);
            }
            return Err(Failure::NoFrame);
        }
        state = CHANGED
            .wait_timeout(state, left)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// Queues a request nobody waits for (a key press); false if one is waiting.
fn queue(path: PathBuf) -> bool {
    let mut state = lock();
    if state.pending.is_some() {
        return false;
    }
    let id = state.next;
    state.next += 1;
    state.pending = Some(Request { id, path });
    PENDING.store(true, Relaxed);
    true
}

/// At a present: the request waiting for this frame, if any.
pub(crate) fn take_request() -> Option<Request> {
    #[cfg(windows)]
    key();
    if !PENDING.load(Relaxed) {
        return None;
    }
    let mut state = lock();
    PENDING.store(false, Relaxed);
    state.pending.take()
}

/// F12 went down with a window of ours in front: a picture in the folder.
#[cfg(windows)]
fn key() {
    use std::sync::OnceLock;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F12};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    static DOWN: AtomicBool = AtomicBool::new(false);
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_SCREENSHOT_KEY")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off" | "false" | "no")
        )
    });
    if !enabled {
        return;
    }
    // SAFETY: a plain query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F12)) } < 0;
    if DOWN.swap(down, Relaxed) || !down {
        return;
    }
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    if process != std::process::id() {
        return;
    }
    let Some(folder) = FOLDER.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
        tracing::warn!("screenshot key: no folder to save to is set");
        return;
    };
    let n = {
        let mut state = lock();
        state.keys += 1;
        state.keys
    };
    let unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if !queue(folder.join(file_name(unix, n))) {
        tracing::info!("screenshot key: one is already being taken");
    }
}

/// Ends request `id`.
fn complete(id: u64, result: Result<Saved, Failure>) {
    match &result {
        Ok(saved) => tracing::info!(
            path = %saved.path.display(),
            width = saved.width,
            height = saved.height,
            "screenshot saved"
        ),
        Err(failure) => tracing::warn!(?failure, "screenshot not saved"),
    }
    lock().done = Some((id, result));
    CHANGED.notify_all();
}

/// The request's frame is nothing we can write.
pub(crate) fn fail(request: Request, failure: Failure) {
    complete(request.id, Err(failure));
}

/// Writes the picture on a thread of its own.
pub(crate) fn deliver(request: Request, width: u32, height: u32, rgb: Vec<u8>) {
    let id = request.id;
    let spawned = std::thread::Builder::new()
        .name("victory-screenshot".into())
        .spawn(move || {
            let result = save(&request.path, width, height, &rgb);
            complete(request.id, result);
        });
    if let Err(e) = spawned {
        complete(id, Err(Failure::Write(e.to_string())));
    }
}

/// Writes `rgb` (8-bit, `width * height` pixels) as a PNG at `path`, through
/// a temporary file so a reader never sees half of one.
fn save(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<Saved, Failure> {
    let write = || -> std::io::Result<()> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let temp = path.with_extension("png.tmp");
        std::fs::write(&temp, png(width, height, rgb))?;
        std::fs::rename(&temp, path)
    };
    write().map_err(|e| Failure::Write(e.to_string()))?;
    Ok(Saved {
        path: path.to_owned(),
        width,
        height,
    })
}

/// A PNG of `width * height` pixels of 8-bit RGB.
pub fn png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let row = width as usize * 3;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgb.chunks_exact(row.max(1)) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

// DXGI format numbers.
const R16G16B16A16_FLOAT: u32 = 10;
const R10G10B10A2_UNORM: u32 = 24;
const R8G8B8A8_UNORM: u32 = 28;
const R8G8B8A8_UNORM_SRGB: u32 = 29;
const B8G8R8A8_UNORM: u32 = 87;
const B8G8R8X8_UNORM: u32 = 88;
const B8G8R8A8_UNORM_SRGB: u32 = 91;
const B8G8R8X8_UNORM_SRGB: u32 = 93;

/// 8-bit RGB of a frame of `format` (a DXGI format number), rows `pitch`
/// bytes apart; `None` for a format that is not color or rows that are
/// short. 10-bit values are scaled to 8 bits; half floats are scRGB (1.0 is
/// SDR white) clamped to 0..1 and encoded as sRGB.
pub fn to_rgb(
    format: u32,
    width: usize,
    height: usize,
    pitch: usize,
    rows: &[u8],
) -> Option<Vec<u8>> {
    let bytes = match format {
        R16G16B16A16_FLOAT => 8,
        R10G10B10A2_UNORM | R8G8B8A8_UNORM | R8G8B8A8_UNORM_SRGB | B8G8R8A8_UNORM
        | B8G8R8X8_UNORM | B8G8R8A8_UNORM_SRGB | B8G8R8X8_UNORM_SRGB => 4,
        _ => return None,
    };
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row = rows.get(y * pitch..)?.get(..width * bytes)?;
        for p in row.chunks_exact(bytes) {
            match format {
                R8G8B8A8_UNORM | R8G8B8A8_UNORM_SRGB => out.extend_from_slice(&p[..3]),
                B8G8R8A8_UNORM | B8G8R8X8_UNORM | B8G8R8A8_UNORM_SRGB | B8G8R8X8_UNORM_SRGB => {
                    out.extend([p[2], p[1], p[0]]);
                }
                R10G10B10A2_UNORM => {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    for shift in [0, 10, 20] {
                        let c = (v >> shift) & 1023;
                        out.push(((c * 255 + 511) / 1023) as u8);
                    }
                }
                _ => {
                    for c in p.chunks_exact(2).take(3) {
                        let linear = half(u16::from_le_bytes([c[0], c[1]]));
                        out.push(srgb(linear));
                    }
                }
            }
        }
    }
    Some(out)
}

/// A half float.
fn half(h: u16) -> f32 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 31);
    let mantissa = f32::from(h & 1023);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The sRGB byte of a linear value (clamped; NaN is black).
fn srgb(linear: f32) -> u8 {
    let x = if linear.is_nan() {
        0.0
    } else {
        linear.clamp(0.0, 1.0)
    };
    let encoded = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0 + 0.5) as u8
}

/// Records a copy of `texture` (in the copy-source state) into a read-back
/// buffer, with the footprint its rows have there.
#[cfg(windows)]
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// After the copy ran: turns the read-back frame into the request's file.
#[cfg(windows)]
pub(crate) fn finish(
    request: Request,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (a present that reads back submits and
    // waits); the mapping spans the buffer.
    let rgb = unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            None
        } else {
            let len = buffer.GetDesc().Width as usize;
            let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
            let rgb = to_rgb(
                f.Format.0 as u32,
                f.Width as usize,
                f.Height as usize,
                f.RowPitch as usize,
                rows,
            );
            buffer.Unmap(0, None);
            rgb
        }
    };
    match rgb {
        Some(rgb) => deliver(request, f.Width, f.Height, rgb),
        None => fail(request, Failure::Format(f.Format.0 as u32)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the one request slot.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    fn one_at_a_time() -> MutexGuard<'static, ()> {
        ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn inflate(png: &[u8]) -> (u32, u32, Vec<u8>) {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let (mut at, mut idat, mut size) = (8, Vec::new(), (0, 0));
        while at < png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let kind = &png[at + 4..at + 8];
            let data = &png[at + 8..at + 8 + len];
            let crc = u32::from_be_bytes(png[at + 8 + len..at + 12 + len].try_into().unwrap());
            assert_eq!(crc, crc32(&png[at + 4..at + 8 + len]), "crc of {kind:?}");
            match kind {
                b"IHDR" => {
                    size = (
                        u32::from_be_bytes(data[..4].try_into().unwrap()),
                        u32::from_be_bytes(data[4..8].try_into().unwrap()),
                    );
                }
                b"IDAT" => idat.extend_from_slice(data),
                _ => {}
            }
            at += 12 + len;
        }
        let mut raw = vec![0u8; (size.0 as usize * 3 + 1) * size.1 as usize];
        let (out, rc) =
            zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let produced = out.len();
        assert_eq!(produced, raw.len());
        (size.0, size.1, raw)
    }

    #[test]
    fn a_png_holds_the_pixels_it_was_given() {
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
        let (w, h, raw) = inflate(&png(4, 3, &rgb));
        assert_eq!((w, h), (4, 3));
        for y in 0..3 {
            assert_eq!(raw[y * 13], 0, "filter byte");
            assert_eq!(&raw[y * 13 + 1..y * 13 + 13], &rgb[y * 12..y * 12 + 12]);
        }
    }

    #[test]
    fn colors_become_rgb_whatever_their_layout() {
        // Two pixels, a row pitch of 16 bytes (padding after them).
        let mut rows = vec![0xeeu8; 32];
        rows[..8].copy_from_slice(&[10, 20, 30, 255, 40, 50, 60, 255]);
        rows[16..24].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let rgb = to_rgb(R8G8B8A8_UNORM, 2, 2, 16, &rows).unwrap();
        assert_eq!(rgb, [10, 20, 30, 40, 50, 60, 1, 2, 3, 5, 6, 7]);
        let bgr = to_rgb(B8G8R8A8_UNORM_SRGB, 2, 2, 16, &rows).unwrap();
        assert_eq!(bgr, [30, 20, 10, 60, 50, 40, 3, 2, 1, 7, 6, 5]);
        // Rows too short for the picture.
        assert!(to_rgb(R8G8B8A8_UNORM, 2, 2, 16, &rows[..20]).is_none());
        // A depth format is not color.
        assert!(to_rgb(40, 2, 2, 16, &rows).is_none());
    }

    #[test]
    fn ten_bit_color_is_scaled_to_eight_bits() {
        let v: u32 = 1023 | (512 << 10) | (3 << 30);
        let rows = v.to_le_bytes();
        assert_eq!(
            to_rgb(R10G10B10A2_UNORM, 1, 1, 4, &rows).unwrap(),
            [255, 128, 0]
        );
    }

    #[test]
    fn half_floats_are_clamped_and_encoded_as_srgb() {
        let h = |v: f32| -> u16 {
            // The halves the test needs: 0, 0.5, 1, 2, -1.
            match v {
                x if x == 0.0 => 0x0000,
                x if x == 0.5 => 0x3800,
                x if x == 1.0 => 0x3c00,
                x if x == 2.0 => 0x4000,
                _ => 0xbc00,
            }
        };
        let mut row = Vec::new();
        for v in [0.0, 0.5, 2.0, -1.0] {
            row.extend(h(v).to_le_bytes());
        }
        // R, G, B and the alpha that is dropped.
        let rgb = to_rgb(R16G16B16A16_FLOAT, 1, 1, 8, &row).unwrap();
        assert_eq!(rgb, [0, 188, 255]);
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert!(half(0x7e00).is_nan());
        assert_eq!(srgb(1.0), 255);
        assert_eq!(srgb(0.0), 0);
        assert_eq!(srgb(f32::NAN), 0);
    }

    #[test]
    fn a_request_is_served_by_the_next_present_and_written_to_its_file() {
        let _one = one_at_a_time();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shots").join("a.png");
        let present = {
            let path = path.clone();
            std::thread::spawn(move || {
                // The present loop: look for a request at every frame.
                for _ in 0..2000 {
                    if let Some(request) = take_request() {
                        assert_eq!(request.path, path);
                        deliver(request, 2, 1, vec![9, 8, 7, 6, 5, 4]);
                        return true;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                false
            })
        };
        let saved = take(path.clone(), Duration::from_secs(10)).unwrap();
        assert!(present.join().unwrap());
        assert_eq!(
            saved,
            Saved {
                path: path.clone(),
                width: 2,
                height: 1
            }
        );
        let (w, h, raw) = inflate(&std::fs::read(&path).unwrap());
        assert_eq!((w, h), (2, 1));
        assert_eq!(&raw[1..], &[9, 8, 7, 6, 5, 4]);
        // No temporary file is left.
        assert!(!path.with_extension("png.tmp").exists());
    }

    #[test]
    fn without_a_present_the_request_is_withdrawn() {
        let _one = one_at_a_time();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("b.png");
        assert_eq!(
            take(path.clone(), Duration::from_millis(30)),
            Err(Failure::NoFrame)
        );
        // Withdrawn: a present finds nothing, and a new request is accepted.
        assert!(take_request().is_none());
        assert_eq!(
            take(path.clone(), Duration::from_millis(30)),
            Err(Failure::NoFrame)
        );
        assert!(!path.exists());
    }

    #[test]
    fn a_second_request_waits_for_the_first() {
        let _one = one_at_a_time();
        let dir = tempfile::tempdir().unwrap();
        assert!(queue(dir.path().join("c.png")));
        assert!(!queue(dir.path().join("d.png")));
        assert_eq!(
            take(dir.path().join("e.png"), Duration::from_millis(10)),
            Err(Failure::Busy)
        );
        let request = take_request().unwrap();
        assert_eq!(request.path, dir.path().join("c.png"));
        // A frame nobody can write is reported to whoever waits.
        fail(request, Failure::Format(40));
        assert!(take_request().is_none());
    }

    #[test]
    fn a_failed_write_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        // A file where the folder should be.
        let file = dir.path().join("f");
        std::fs::write(&file, b"x").unwrap();
        let err = save(&file.join("g.png"), 1, 1, &[0, 0, 0]).unwrap_err();
        assert!(matches!(err, Failure::Write(_)));
    }

    #[test]
    fn names_carry_the_time_and_the_count() {
        assert_eq!(file_name(1_700_000_000, 3), "shot-1700000000-3.png");
    }
}

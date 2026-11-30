//! BLOTCH3: the shadow chain's targets of one frame, written to the capture folder at a given second.
//!
//! `VICTORY_SHADOW_DUMP=<seconds>[,<seconds>...]` with `VICTORY_CAPTURE=<folder>` (diagnostics builds): the seconds
//! count from the world's first frame (the first present after which 500 draws or more ran on the host), and at the
//! first present at or after each one the frame is dumped, and the next `VICTORY_SHADOW_DUMP_FRAMES - 1` (default 2
//! frames in all, at most 6) too. The question it answers: in the one process in four that has the dark silhouette on the
//! cell's left wall, which target of the shadow chain differs from a clean process's, inside the box the silhouette
//! lies in?
//!
//! What is dumped is chosen by shape, never by name or hash of a title program:
//! - `depth-map`: a depth texture the title draws into that is not the picture's depth (not 16:9 within 8 %, or an
//!   array): the cascade maps and their atlas. Every draw's viewport (cut by its first scissor) marks the 64x64 tiles
//!   of the slice it covers, since the process began (`ever`) and in the frame being built (`now`), so each tile of a
//!   map is told as never drawn, drawn earlier and not now, or drawn now, and is read back and told as flat (every
//!   texel the same: a clear, or never written) or not;
//! - `uav`: a texture of one or two channels of 8, 16 or 32 bits a compute dispatch wrote through an unordered
//!   access view (the shadow masks, their tile tables, the reveal tiles), in the order they were first seen, 64 at most;
//! - `buffer`: a buffer of up to 4 KiB a dispatch wrote through an unordered access view (the counters and lists of the
//!   tile classification), as the title's memory holds it after the frame (the non-zero dwords and a hash of all).
//!
//! Files in the capture folder, `<f>` the present's frame number:
//! - `shadow-<f>.tsv`: one row per target (and per slice of a map): class, address, size, format, the tile census
//!   (`never_flat` never drawn and still flat, `never_content` never drawn but not flat, `cleared` drawn earlier and
//!   flat now, `stale` drawn earlier, not now, with content, `now_flat`, `now_content`), the draws and dispatches of
//!   this frame and since the first sight, the most common flat values, the word classes of a 32-bit target (zero,
//!   1..15, 16..255, up to 2^24, larger, all ones), and for the box of the blotch (x 5-50, y 40-300 of a 960x540
//!   frame, as fractions of the target) the mean, lowest and highest grey and a hash of the texels in it;
//! - `shadow-<f>-<n>-<class>-<w>x<h>-f<format>.png`: the target as grey, 512 pixels a side at most; with `-box.png`
//!   the box at the target's own resolution (a target of the picture's shape only) and, for a depth map, `-tiles.png`:
//!   a pixel for each tile (red never drawn and flat, magenta never drawn with content, yellow cleared, orange stale,
//!   grey flat now, green content now);
//! - `shadow-<f>-buffers.tsv`: the small buffers.
//!
//! `python -I runs\blotch3\shadowdiff.py <run A> <run B>` reads two such folders side by side.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// Pixels a side of the tiles a map is told by.
const TILE: u32 = 64;
/// The box of the blotch as fractions of the picture: x 5-50, y 40-300 of a 960x540 frame.
const BOX: [f32; 4] = [5.0 / 960.0, 40.0 / 540.0, 50.0 / 960.0, 300.0 / 540.0];
/// Targets of each kind dumped at one frame, at most.
const MOST: usize = 64;

/// The seconds of `VICTORY_SHADOW_DUMP`.
fn seconds() -> &'static [f64] {
    static SECONDS: OnceLock<Vec<f64>> = OnceLock::new();
    SECONDS.get_or_init(|| {
        let mut list: Vec<f64> = std::env::var("VICTORY_SHADOW_DUMP")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| s.trim().parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .collect();
        list.sort_by(f64::total_cmp);
        list
    })
}

/// Frames dumped at each second (`VICTORY_SHADOW_DUMP_FRAMES`).
fn frames_each() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_SHADOW_DUMP_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2)
            .clamp(1, 6)
    })
}

/// Whether the dump is asked for (and has a folder to write to).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = !seconds().is_empty();
        let folder = crate::capture::folder().is_some();
        if asked && !folder {
            tracing::warn!("VICTORY_SHADOW_DUMP needs VICTORY_CAPTURE=<folder>: no dump");
        }
        if asked && folder {
            tracing::info!(seconds = ?seconds(), frames = frames_each(), "shadow dump: asked for");
        }
        asked && folder
    })
}

// ---------------------------------------------------------------------------------------------------------------
// The ledger: what was drawn into each depth map, tile by tile.
// ---------------------------------------------------------------------------------------------------------------

/// The tiles one frame drew into (a bit each), kept for two frames at once (the title records the next while the
/// present of this one runs).
#[derive(Default)]
struct Frame {
    tag: u64,
    bits: Vec<u64>,
    draws: u64,
}

struct Map {
    width: u32,
    height: u32,
    slices: u32,
    tiles_x: u32,
    tiles_y: u32,
    ever: Vec<u64>,
    draws: u64,
    now: [Frame; 2],
}

static MAPS: Mutex<Option<HashMap<usize, Map>>> = Mutex::new(None);

/// The frame being built, as the dump names it.
fn tag() -> u64 {
    crate::queue::presented() + 1
}

fn set(bits: &mut [u64], i: usize) {
    if let Some(word) = bits.get_mut(i / 64) {
        *word |= 1 << (i % 64);
    }
}

fn get(bits: &[u64], i: usize) -> bool {
    bits.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1)
}

/// Marks the tiles of `slice` the rectangle (texels, may stick out) covers; whether any.
fn mark(
    bits: &mut [u64],
    (tiles_x, tiles_y): (u32, u32),
    slice: u32,
    size: (u32, u32),
    rect: [i32; 4],
) -> bool {
    let x0 = rect[0].max(0) as u32;
    let y0 = rect[1].max(0) as u32;
    let x1 = (rect[2].max(0) as u32).min(size.0);
    let y1 = (rect[3].max(0) as u32).min(size.1);
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    for ty in y0 / TILE..=(y1 - 1) / TILE {
        for tx in x0 / TILE..=(x1 - 1) / TILE {
            set(bits, ((slice * tiles_y + ty) * tiles_x + tx) as usize);
        }
    }
    true
}

/// A draw with depth target `depth` (title address), array slice `slice`, under these viewports and scissors
/// ([`crate::draw::State::drew`]).
pub(crate) fn note_draw(depth: usize, slice: u32, viewports: &[D3D12_VIEWPORT], scissors: &[RECT]) {
    if depth == 0 || !on() {
        return;
    }
    let tag = tag();
    let mut book = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    let book = book.get_or_insert_with(HashMap::new);
    if !book.contains_key(&depth) {
        let Some(texture) = crate::resource::host_resource(depth as This) else {
            return;
        };
        // SAFETY: a live texture.
        let d = unsafe { texture.GetDesc() };
        let slices = u32::from(d.DepthOrArraySize).max(1);
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || slices > 64
            || d.Width == 0
            || d.Height == 0
        {
            return;
        }
        let (width, height) = (d.Width as u32, d.Height);
        let (tiles_x, tiles_y) = (width.div_ceil(TILE), height.div_ceil(TILE));
        let words = (slices * tiles_x * tiles_y).div_ceil(64) as usize;
        book.insert(
            depth,
            Map {
                width,
                height,
                slices,
                tiles_x,
                tiles_y,
                ever: vec![0; words],
                draws: 0,
                now: [Frame::default(), Frame::default()],
            },
        );
    }
    let Some(map) = book.get_mut(&depth) else {
        return;
    };
    let rect = match viewports.first() {
        Some(v) => {
            let mut r = [
                v.TopLeftX.floor() as i32,
                v.TopLeftY.floor() as i32,
                (v.TopLeftX + v.Width).ceil() as i32,
                (v.TopLeftY + v.Height).ceil() as i32,
            ];
            if let Some(s) = scissors.first() {
                r = [
                    r[0].max(s.left),
                    r[1].max(s.top),
                    r[2].min(s.right),
                    r[3].min(s.bottom),
                ];
            }
            r
        }
        None => [0, 0, map.width as i32, map.height as i32],
    };
    let slice = slice.min(map.slices - 1);
    let (size, grid) = ((map.width, map.height), (map.tiles_x, map.tiles_y));
    map.draws += 1;
    let words = map.ever.len();
    let now = &mut map.now[(tag & 1) as usize];
    if now.tag != tag {
        now.tag = tag;
        now.draws = 0;
        now.bits.clear();
        now.bits.resize(words, 0);
    }
    now.draws += 1;
    mark(&mut now.bits, grid, slice, size, rect);
    mark(&mut map.ever, grid, slice, size, rect);
}

// ---------------------------------------------------------------------------------------------------------------
// What dispatches wrote through unordered access views.
// ---------------------------------------------------------------------------------------------------------------

struct Uav {
    seq: u64,
    ever: u64,
    now: [(u64, u64); 2],
}

static UAVS: Mutex<Option<HashMap<usize, Uav>>> = Mutex::new(None);
static SEQ: AtomicU64 = AtomicU64::new(0);

/// A title texture a dispatch (or a draw) writes through an unordered access view.
pub(crate) fn note_uav(resource: This) {
    if resource.is_null() || !on() {
        return;
    }
    let tag = tag();
    let mut book = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    let book = book.get_or_insert_with(HashMap::new);
    let e = book.entry(resource as usize).or_insert_with(|| Uav {
        seq: SEQ.fetch_add(1, Ordering::Relaxed),
        ever: 0,
        now: [(0, 0); 2],
    });
    e.ever += 1;
    let now = &mut e.now[(tag & 1) as usize];
    if now.0 != tag {
        *now = (tag, 0);
    }
    now.1 += 1;
}

static BUFFERS: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);

/// A buffer range a dispatch writes through an unordered access view.
pub(crate) fn note_buffer(address: u64, len: u64) {
    if address == 0 || len == 0 || len > 4096 || len % 4 != 0 || !on() {
        return;
    }
    let tag = tag();
    let mut book = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let book = book.get_or_insert_with(HashMap::new);
    if book.len() < 4096 || book.contains_key(&(address, len)) {
        book.insert((address, len), tag);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// When to dump.
// ---------------------------------------------------------------------------------------------------------------

static LAST_DRAWN: AtomicU64 = AtomicU64::new(0);
static WORLD: Mutex<Option<Instant>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(0);
static LEFT: AtomicU64 = AtomicU64::new(0);

/// At the present of `frame` (`drawn`: the draws run on the host so far): whether to dump it.
pub(crate) fn due(frame: u64, drawn: u64) -> bool {
    if !on() {
        return false;
    }
    let before = LAST_DRAWN.swap(drawn, Ordering::Relaxed);
    let started = {
        let mut world = WORLD.lock().unwrap_or_else(|e| e.into_inner());
        if world.is_none() && drawn.saturating_sub(before) >= 500 {
            *world = Some(Instant::now());
            tracing::info!(
                frame,
                "shadow dump: the world's first frame (500 draws or more)"
            );
        }
        *world
    };
    let Some(started) = started else { return false };
    if LEFT.load(Ordering::Relaxed) > 0 {
        LEFT.fetch_sub(1, Ordering::Relaxed);
        return true;
    }
    let next = NEXT.load(Ordering::Relaxed) as usize;
    if let Some(&at) = seconds().get(next)
        && started.elapsed().as_secs_f64() >= at
    {
        NEXT.store(next as u64 + 1, Ordering::Relaxed);
        LEFT.store(frames_each() - 1, Ordering::Relaxed);
        return true;
    }
    false
}

// ---------------------------------------------------------------------------------------------------------------
// Reading and counting.
// ---------------------------------------------------------------------------------------------------------------

/// One subresource read back.
struct Read {
    bytes: Vec<u8>,
    pitch: usize,
    width: u32,
    height: u32,
    format: u32,
}

fn read_sub(
    host: &crate::host::Host,
    texture: &ID3D12Resource,
    state: u32,
    sub: u32,
) -> Option<Read> {
    let list = host.new_list().ok()?;
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, state, copy)]);
        }
        let read = crate::capture::read_back_of(&host.device, &list.list, texture, sub);
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, copy, state)]);
        }
        read
    };
    list.close();
    host.execute(&[&list]);
    let (buffer, footprint) = read?;
    let f = footprint.Footprint;
    let pitch = f.RowPitch as usize;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows (the last without its padding).
    unsafe {
        buffer.Map(0, None, Some(&mut data)).ok()?;
        let held = usize::try_from(buffer.GetDesc().Width).unwrap_or(usize::MAX);
        let len = (pitch * f.Height as usize).min(held);
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), len).to_vec();
        buffer.Unmap(0, None);
        Some(Read {
            bytes,
            pitch,
            width: f.Width,
            height: f.Height,
            format: f.Format.0 as u32,
        })
    }
}

/// What a tile of a target holds.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Tile {
    /// Every texel the same.
    flat: bool,
    /// The first texel (up to 8 bytes, little endian).
    value: u64,
}

/// The first up to 8 bytes of a texel, little endian.
fn word(texel: &[u8]) -> u64 {
    texel
        .iter()
        .take(8)
        .enumerate()
        .fold(0u64, |v, (i, b)| v | u64::from(*b) << (8 * i))
}

/// The tiles of `px` texels a side of rows of `bytes`-byte texels, left to right, top to bottom, and a hash of all.
fn analyse(
    rows: &[u8],
    pitch: usize,
    (w, h): (usize, usize),
    bytes: usize,
    px: usize,
) -> (Vec<Tile>, u64) {
    let (tiles_x, tiles_y) = (w.div_ceil(px), h.div_ceil(px));
    let mut out: Vec<Option<Tile>> = vec![None; tiles_x * tiles_y];
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for y in 0..h {
        let Some(row) = rows.get(y * pitch..) else {
            break;
        };
        for tx in 0..tiles_x {
            let (x0, x1) = (tx * px, ((tx + 1) * px).min(w));
            let Some(span) = row.get(x0 * bytes..x1 * bytes) else {
                continue;
            };
            let slot = &mut out[(y / px) * tiles_x + tx];
            for texel in span.chunks_exact(bytes) {
                let v = word(texel);
                let t = slot.get_or_insert(Tile {
                    flat: true,
                    value: v,
                });
                if t.value != v {
                    t.flat = false;
                }
            }
            for &b in span {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    (
        out.into_iter()
            .map(|t| {
                t.unwrap_or(Tile {
                    flat: true,
                    value: 0,
                })
            })
            .collect(),
        hash,
    )
}

/// The census of a map slice's tiles against the ledger: never drawn and flat, never drawn with content, drawn earlier
/// and flat now, drawn earlier with content and not now, drawn now and flat, drawn now with content.
fn census(
    tiles: &[Tile],
    slice: u32,
    tiles_y: u32,
    tiles_x: u32,
    ever: &[u64],
    now: &[u64],
) -> ([u32; 6], Vec<u8>) {
    let mut counts = [0u32; 6];
    let mut map = vec![0u8; tiles.len()];
    for (t, tile) in tiles.iter().enumerate() {
        let i = (slice * tiles_y * tiles_x) as usize + t;
        let (e, n) = (get(ever, i), get(now, i));
        let class = match (e, n, tile.flat) {
            (false, _, true) => 0,
            (false, _, false) => 1,
            (true, false, true) => 2,
            (true, false, false) => 3,
            (true, true, true) => 4,
            (true, true, false) => 5,
        };
        counts[class] += 1;
        map[t] = class as u8;
    }
    (counts, map)
}

/// The colours of the tile map: never drawn and flat, never drawn with content, cleared, stale, flat now, content now.
const COLOURS: [[u8; 3]; 6] = [
    [220, 40, 40],
    [220, 40, 220],
    [230, 220, 40],
    [240, 140, 30],
    [130, 130, 130],
    [40, 200, 70],
];

/// The word classes of a 32-bit target: zero, 1..15, 16..255, up to 2^24, larger, all ones.
fn word_classes(rows: &[u8], pitch: usize, (w, h): (usize, usize)) -> [u64; 6] {
    let mut classes = [0u64; 6];
    for y in 0..h {
        let Some(row) = rows.get(y * pitch..) else {
            break;
        };
        for texel in row.chunks_exact(4).take(w) {
            let v = u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
            classes[match v {
                0 => 0,
                1..=15 => 1,
                16..=255 => 2,
                256..=0x00ff_ffff => 3,
                u32::MAX => 5,
                _ => 4,
            }] += 1;
        }
    }
    classes
}

/// The box of the blotch in a grey picture: the mean, lowest and highest grey, and a hash of the pixels.
fn box_stats(rgba: &[u8], (w, h): (usize, usize)) -> Option<(f32, u8, u8, u64)> {
    let x0 = (BOX[0] * w as f32).floor() as usize;
    let y0 = (BOX[1] * h as f32).floor() as usize;
    let x1 = ((BOX[2] * w as f32).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((BOX[3] * h as f32).ceil() as usize).clamp(y0 + 1, h);
    if x0 >= w || y0 >= h {
        return None;
    }
    let (mut sum, mut low, mut high, mut hash, mut n) =
        (0u64, 255u8, 0u8, 0xcbf2_9ce4_8422_2325u64, 0u64);
    for y in y0..y1 {
        for x in x0..x1 {
            let g = *rgba.get((y * w + x) * 4)?;
            sum += u64::from(g);
            low = low.min(g);
            high = high.max(g);
            hash = (hash ^ u64::from(g)).wrapping_mul(0x100_0000_01b3);
            n += 1;
        }
    }
    Some((sum as f32 / n.max(1) as f32, low, high, hash))
}

/// `rgba` shrunk by whole blocks of `k` (mean), or, with `k` 1, enlarged (whole times) to at least `min_side`
/// pixels a side; RGB rows.
fn scaled(rgba: &[u8], (w, h): (usize, usize), k: usize, min_side: usize) -> (Vec<u8>, u32, u32) {
    if k > 1 {
        let (w2, h2) = (w.div_ceil(k), h.div_ceil(k));
        let mut out = Vec::with_capacity(w2 * h2 * 3);
        for by in 0..h2 {
            for bx in 0..w2 {
                let mut sum = [0u32; 3];
                let mut n = 0u32;
                for y in by * k..((by + 1) * k).min(h) {
                    for x in bx * k..((bx + 1) * k).min(w) {
                        for c in 0..3 {
                            sum[c] += u32::from(rgba[(y * w + x) * 4 + c]);
                        }
                        n += 1;
                    }
                }
                out.extend(sum.map(|s| (s / n.max(1)) as u8));
            }
        }
        return (out, w2 as u32, h2 as u32);
    }
    let up = min_side.div_ceil(w.max(h).max(1)).max(1);
    let (w2, h2) = (w * up, h * up);
    let mut out = Vec::with_capacity(w2 * h2 * 3);
    for y in 0..h2 {
        for x in 0..w2 {
            let at = ((y / up) * w + x / up) * 4;
            out.extend_from_slice(&rgba[at..at + 3]);
        }
    }
    (out, w2 as u32, h2 as u32)
}

fn save_png(folder: &std::path::Path, name: &str, rgb: &[u8], w: u32, h: u32) {
    if w == 0 || h == 0 {
        return;
    }
    let _ = std::fs::write(
        folder.join(format!("{name}.png")),
        crate::capture::png(w, h, rgb),
    );
}

/// A tile size for a target: 64 texels for a big one, finer for small ones.
fn tile_px(w: u32, h: u32) -> usize {
    match w.max(h) {
        512.. => 64,
        128.. => 16,
        _ => 4,
    }
}

/// Whether a size is the picture's shape (16:9 within 8 %), as a target of the picture or a tile table of it is.
fn screen_shaped(w: u32, h: u32) -> bool {
    let (a, b) = (u64::from(w) * 9, u64::from(h) * 16);
    h > 0 && a.abs_diff(b) * 100 <= b * 8
}

/// The most common flat values of the tiles, as `value:count`.
fn top_flat(tiles: &[Tile]) -> String {
    let mut counts: HashMap<u64, u32> = HashMap::new();
    for t in tiles.iter().filter(|t| t.flat) {
        *counts.entry(t.value).or_default() += 1;
    }
    let mut v: Vec<(u64, u32)> = counts.into_iter().collect();
    v.sort_by_key(|&(value, n)| (std::cmp::Reverse(n), value));
    v.iter()
        .take(3)
        .map(|(value, n)| format!("{value:x}:{n}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// What one target contributes to the table.
struct Target {
    class: &'static str,
    address: usize,
    width: u32,
    height: u32,
    slices: u32,
    /// Draws into it in the frame and since the first sight (maps), or dispatches (the others).
    now: u64,
    ever: u64,
    ledger: Option<(Vec<u64>, Vec<u64>, u32, u32)>,
}

const HEADER: &str = "frame\tn\tclass\taddress\tslice\tsize\tformat\ttile_px\ttiles\tnever_flat\tnever_content\tcleared\tstale\tnow_flat\tnow_content\tdraws_now\tdraws_ever\ttop_flat\twords_zero\twords_1_15\twords_16_255\twords_to_2e24\twords_larger\twords_ones\tbox_mean\tbox_min\tbox_max\tbox_hash\tpixels_hash\tfiles";

/// Dumps the frame presented as `frame`: called at a present, after `crate::queue::before_sync`. A fault in the
/// dump (a format it does not know) is a line in the log, not the title's end.
pub(crate) fn dump(frame: u64) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dump_frame(frame))).is_err() {
        tracing::warn!(frame, "shadow dump: failed (a panic)");
    }
}

fn dump_frame(frame: u64) {
    let (Some(host), Some(folder)) = (crate::host::host(), crate::capture::folder()) else {
        return;
    };
    let started = Instant::now();
    let mut candidates: Vec<Target> = Vec::new();
    // The maps touched in this frame.
    {
        let book = MAPS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(book) = book.as_ref() {
            let mut keys: Vec<&usize> = book.keys().collect();
            keys.sort();
            for &address in keys {
                let m = &book[&address];
                let now = &m.now[(frame & 1) as usize];
                if now.tag != frame {
                    continue;
                }
                let class = if m.slices == 1 && screen_shaped(m.width, m.height) {
                    "scene-depth"
                } else {
                    "depth-map"
                };
                candidates.push(Target {
                    class,
                    address,
                    width: m.width,
                    height: m.height,
                    slices: m.slices,
                    now: now.draws,
                    ever: m.draws,
                    ledger: Some((m.ever.clone(), now.bits.clone(), m.tiles_x, m.tiles_y)),
                });
            }
        }
    }
    let maps = candidates.len();
    // The textures dispatches wrote, in the order they were first seen.
    let mut uavs: Vec<(u64, usize, u64, u64)> = {
        let book = UAVS.lock().unwrap_or_else(|e| e.into_inner());
        book.as_ref()
            .map(|b| {
                b.iter()
                    .filter_map(|(&a, u)| {
                        let (t, n) = u.now[(frame & 1) as usize];
                        (t == frame).then_some((u.seq, a, n, u.ever))
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    uavs.sort();
    let mut dumped_uavs = 0usize;
    for (_, address, now, ever) in uavs {
        if dumped_uavs >= MOST {
            break;
        }
        let Some(copy) = crate::resource::made_copy(address as This) else {
            continue;
        };
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        // One or two channels of 8, 16 or 32 bits: masks, tile tables, reveal tiles.
        let wanted = matches!(d.Format.0, 33..=43 | 48..=65);
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.SampleDesc.Count > 1
            || !wanted
            || d.Width < 4
            || d.Height < 4
            || d.DepthOrArraySize != 1
        {
            continue;
        }
        dumped_uavs += 1;
        candidates.push(Target {
            class: "uav",
            address,
            width: d.Width as u32,
            height: d.Height,
            slices: 1,
            now,
            ever,
            ledger: None,
        });
    }
    let columns = HEADER.split('\t').count();
    let mut rows: Vec<String> = vec![HEADER.to_owned()];
    let mut written = 0usize;
    let mut index = 0usize;
    for target in candidates {
        if target.class == "scene-depth" {
            // Not dumped: its draws say how many the chain's frame holds.
            let mut cells = vec![
                frame.to_string(),
                index.to_string(),
                target.class.to_owned(),
                format!("{:#x}", target.address),
            ];
            cells.extend([
                "-".to_owned(),
                format!("{}x{}", target.width, target.height),
            ]);
            cells.resize(15, "-".to_owned());
            cells.extend([target.now.to_string(), target.ever.to_string()]);
            cells.resize(columns, "-".to_owned());
            rows.push(cells.join("\t"));
            index += 1;
            continue;
        }
        let Some(copy) = crate::resource::made_copy(target.address as This) else {
            continue;
        };
        // The twin holds what shaders wrote when the depth texture lacks it.
        let twin = crate::resource::twin(target.address as This);
        let (texture, state) = match twin.as_ref() {
            Some(t) if t.behind.load(Ordering::Relaxed) & 1 != 0 => {
                (&t.colour.texture, t.colour.state.load(Ordering::Relaxed))
            }
            _ => (&copy.texture, copy.state.load(Ordering::Relaxed)),
        };
        // SAFETY: a live texture.
        let mips = u32::from(unsafe { texture.GetDesc() }.MipLevels.max(1));
        for slice in 0..target.slices.min(6) {
            let Some(read) = read_sub(host, texture, state, mips * slice) else {
                continue;
            };
            let Some(bytes) = crate::capture::texel_bytes(read.format) else {
                continue;
            };
            let (w, h) = (read.width as usize, read.height as usize);
            let px = tile_px(read.width, read.height);
            let (tiles, pixels_hash) = analyse(&read.bytes, read.pitch, (w, h), bytes, px);
            let (tiles_x, tiles_y) = (w.div_ceil(px) as u32, h.div_ceil(px) as u32);
            let mut cells: Vec<String> = vec!["-".to_owned(); 6];
            let mut tile_map: Option<Vec<u8>> = None;
            if let Some((ever, now, tx, ty)) = &target.ledger
                && px == TILE as usize
                && tiles_x == *tx
                && tiles_y == *ty
            {
                let (counts, map) = census(&tiles, slice, *ty, *tx, ever, now);
                cells = counts.iter().map(u32::to_string).collect();
                tile_map = Some(map);
            }
            let words: Vec<String> = if bytes == 4 && !matches!(read.format, 27..=32 | 87..=93) {
                word_classes(&read.bytes, read.pitch, (w, h))
                    .iter()
                    .map(u64::to_string)
                    .collect()
            } else {
                vec!["-".to_owned(); 6]
            };
            let rgba = crate::capture::to_rgba(read.format, w, h, read.pitch, &read.bytes);
            let boxed = rgba
                .as_deref()
                .filter(|_| screen_shaped(read.width, read.height))
                .and_then(|p| box_stats(p, (w, h)));
            let name = format!(
                "shadow-{frame}-{index:02}-{}-{}x{}-f{}",
                target.class, read.width, read.height, read.format
            );
            let name = if target.slices > 1 {
                format!("{name}-s{slice}")
            } else {
                name
            };
            let mut files = Vec::new();
            if let Some(rgba) = rgba.as_deref() {
                let (rgb, pw, ph) = scaled(rgba, (w, h), w.max(h).div_ceil(512).max(1), 64);
                save_png(folder, &name, &rgb, pw, ph);
                files.push(format!("{name}.png"));
                if boxed.is_some() {
                    let x0 = (BOX[0] * w as f32).floor() as usize;
                    let y0 = (BOX[1] * h as f32).floor() as usize;
                    let x1 = ((BOX[2] * w as f32).ceil() as usize).clamp(x0 + 1, w);
                    let y1 = ((BOX[3] * h as f32).ceil() as usize).clamp(y0 + 1, h);
                    let (bw, bh) = (x1 - x0, y1 - y0);
                    let mut crop = Vec::with_capacity(bw * bh * 4);
                    for y in y0..y1 {
                        crop.extend_from_slice(&rgba[(y * w + x0) * 4..(y * w + x1) * 4]);
                    }
                    let (rgb, pw, ph) =
                        scaled(&crop, (bw, bh), bw.max(bh).div_ceil(256).max(1), 16);
                    save_png(folder, &format!("{name}-box"), &rgb, pw, ph);
                    files.push(format!("{name}-box.png"));
                }
            }
            if let Some(map) = &tile_map {
                let flat: Vec<u8> = map
                    .iter()
                    .flat_map(|&c| {
                        let k = COLOURS[usize::from(c)];
                        [k[0], k[1], k[2], 255]
                    })
                    .collect();
                let (rgb, pw, ph) = scaled(&flat, (tiles_x as usize, tiles_y as usize), 1, 160);
                save_png(folder, &format!("{name}-tiles"), &rgb, pw, ph);
                files.push(format!("{name}-tiles.png"));
            }
            let box_cells: Vec<String> = match boxed {
                Some((m, l, hi, x)) => vec![
                    format!("{m:.2}"),
                    l.to_string(),
                    hi.to_string(),
                    format!("{x:x}"),
                ],
                None => vec!["-".to_owned(); 4],
            };
            let mut row = vec![
                frame.to_string(),
                index.to_string(),
                target.class.to_owned(),
                format!("{:#x}", target.address),
                slice.to_string(),
                format!("{}x{}", read.width, read.height),
                format!("f{}", read.format),
                px.to_string(),
                tiles.len().to_string(),
            ];
            row.extend(cells.iter().cloned());
            row.extend([
                target.now.to_string(),
                target.ever.to_string(),
                top_flat(&tiles),
            ]);
            row.extend(words);
            row.extend(box_cells.iter().cloned());
            row.extend([format!("{pixels_hash:x}"), files.join(",")]);
            rows.push(row.join("\t"));
            tracing::info!(
                frame,
                class = target.class,
                width = read.width,
                height = read.height,
                format = read.format,
                slice,
                never_flat = cells[0].as_str(),
                never_content = cells[1].as_str(),
                cleared = cells[2].as_str(),
                stale = cells[3].as_str(),
                now_flat = cells[4].as_str(),
                now_content = cells[5].as_str(),
                draws_now = target.now,
                box_mean = box_cells[0].as_str(),
                "shadow dump: a target"
            );
            written += 1;
            index += 1;
        }
    }
    rows.push(String::new());
    let _ = std::fs::write(folder.join(format!("shadow-{frame}.tsv")), rows.join("\n"));
    let buffers = dump_buffers(frame, folder);
    tracing::info!(
        frame,
        maps,
        uavs = dumped_uavs,
        written,
        buffers,
        ms = started.elapsed().as_millis() as u64,
        "shadow dump: written"
    );
}

/// The small buffers dispatches wrote in the frame, as the title's memory holds them: address, bytes, non-zero
/// dwords, a hash of all the dwords, the first 32 non-zero ones as `index=hex`, what the host's copy is.
fn dump_buffers(frame: u64, folder: &std::path::Path) -> usize {
    let mut list: Vec<(u64, u64)> = {
        let book = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
        book.as_ref()
            .map(|b| {
                b.iter()
                    .filter(|&(_, &t)| t == frame || t == frame + 1)
                    .map(|(&k, _)| k)
                    .collect()
            })
            .unwrap_or_default()
    };
    list.sort();
    let mut text = String::from("address\tbytes\tmapped\tnonzero\thash\tfirst\tcopy\n");
    for &(at, len) in &list {
        let n = len as usize;
        let mapped = crate::texture::mapped_bytes(at as *const u8, n);
        let mut line = format!("{at:#x}\t{len}\t{mapped}");
        if mapped == len && n.is_multiple_of(4) && at.is_multiple_of(4) {
            // (Gone since the question: the line has no words.)
            let Some(words) = crate::rawread::read_array::<u32>(
                crate::rawread::Site::DiagDump,
                at as usize,
                n / 4,
            ) else {
                text += &format!("{line}\tgone while read\t-\t-\n");
                continue;
            };
            let hash = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| {
                (h ^ u64::from(w)).wrapping_mul(0x100_0000_01b3)
            });
            let first: Vec<String> = words
                .iter()
                .enumerate()
                .filter(|&(_, &w)| w != 0)
                .take(32)
                .map(|(i, w)| format!("{i}={w:x}"))
                .collect();
            line += &format!(
                "\t{}\t{hash:x}\t[{}]",
                words.iter().filter(|&&w| w != 0).count(),
                first.join(" ")
            );
        } else {
            line += "\tnot all mapped (or not 4-aligned)\t-\t-";
        }
        line += &format!("\t{}\n", crate::shadow::describe_copy(at, len));
        text += &line;
    }
    let _ = std::fs::write(folder.join(format!("shadow-{frame}-buffers.tsv")), text);
    list.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rectangle_marks_the_tiles_it_touches_in_its_slice_only() {
        let mut bits = vec![0u64; 8];
        // 130x70 texels: 3x2 tiles a slice.
        assert!(mark(&mut bits, (3, 2), 1, (130, 70), [60, 10, 70, 20]));
        let marked: Vec<usize> = (0..12).filter(|&i| get(&bits, i)).collect();
        assert_eq!(marked, vec![6, 7]);
        // A rectangle outside the texture marks nothing.
        assert!(!mark(&mut bits, (3, 2), 0, (130, 70), [200, 0, 300, 10]));
        assert!(!get(&bits, 0));
        // A rectangle sticking out is cut.
        assert!(mark(
            &mut bits,
            (3, 2),
            0,
            (130, 70),
            [-50, -50, 5000, 5000]
        ));
        assert!((0..6).all(|i| get(&bits, i)));
    }

    #[test]
    fn tiles_are_told_flat_or_not_and_the_ledger_classes_them() {
        // 8x4 texels of 2 bytes, tiles of 4: the left tile flat, the right one not.
        let (w, h, bytes, px) = (8usize, 4usize, 2usize, 4usize);
        let mut rows = vec![0u8; w * h * bytes];
        for y in 0..h {
            for x in 0..w {
                let v: u16 = if x < 4 { 0x3c00 } else { (x + y) as u16 };
                rows[(y * w + x) * 2..][..2].copy_from_slice(&v.to_le_bytes());
            }
        }
        let (tiles, hash) = analyse(&rows, w * bytes, (w, h), bytes, px);
        assert_eq!(tiles.len(), 2);
        assert_eq!(
            tiles[0],
            Tile {
                flat: true,
                value: 0x3c00
            }
        );
        assert!(!tiles[1].flat);
        assert_ne!(hash, 0);
        // Tile 0 never drawn, tile 1 drawn earlier and not now: classes 0 and 3.
        let mut ever = vec![0u64; 1];
        set(&mut ever, 1);
        let (counts, map) = census(&tiles, 0, 1, 2, &ever, &[0]);
        assert_eq!(counts, [1, 0, 0, 1, 0, 0]);
        assert_eq!(map, vec![0, 3]);
        // Drawn now and with content: class 5.
        let mut now = vec![0u64; 1];
        set(&mut now, 1);
        let (counts, _) = census(&tiles, 0, 1, 2, &ever, &now);
        assert_eq!(counts, [1, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn words_fall_in_their_classes_and_the_box_is_read_in_grey() {
        let words: [u32; 6] = [0, 7, 200, 70_000, 0x0200_0000, u32::MAX];
        let rows: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(word_classes(&rows, 24, (6, 1)), [1, 1, 1, 1, 1, 1]);
        // A 960x540 picture of grey 100 with the box darker.
        let (w, h) = (960usize, 540usize);
        let mut rgba = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let g = if (5..50).contains(&x) && (40..300).contains(&y) {
                    40
                } else {
                    100
                };
                rgba[(y * w + x) * 4..][..3].copy_from_slice(&[g, g, g]);
            }
        }
        let (mean, low, high, _) = box_stats(&rgba, (w, h)).expect("a box");
        assert!(mean > 39.0 && mean < 60.0, "{mean}");
        assert_eq!((low, high), (40, 100));
        assert!(screen_shaped(1280, 720) && screen_shaped(10, 6) && !screen_shaped(1280, 5120));
    }
}

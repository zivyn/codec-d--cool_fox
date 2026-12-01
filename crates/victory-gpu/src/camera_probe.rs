//! CAM1: the host side of the camera probe (diagnostics builds).
//!
//! `VICTORY_CAMERA_PROBE=1` looks for the title's per-frame camera constants (view, projection,
//! view-projection, their inverses, the previous frame's) by shape, because nothing names them. Every
//! `VICTORY_CAMERA_PROBE_EVERY` frames (default 30) it samples one frame: each draw and dispatch hands
//! the constant buffers its programs read (table views of any size, root views of the first 16 KiB the
//! pages allow) to [`bind`], which keeps the first read of each buffer address with the number of times
//! it was bound. When the next frame begins, the sample is judged: every buffer is run through the
//! matrix-shape detector ([`crate::camera::scan`]) and the three best candidates are logged with their
//! confidence (`camera probe #1: ...`), together with how the best ones moved since the last sample
//! (position, turn, field of view). The best one with a score of 60 or more that holds a whole camera is
//! kept for the passes that want the title's matrices ([`latest`]).
//!
//! Off by default; reads only (title memory through `crate::rawread`, which refuses what is not mapped);
//! nothing is written to the title or to the card.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::camera::{self, Camera, Candidate, Kind};

/// Buffers kept per sampled frame, and the bytes read of each.
const MAX_ENTRIES: usize = 6000;
const READ_BYTES: usize = 16384;
/// Bytes kept of all the buffers of one sample.
const MAX_TOTAL: usize = 48 << 20;
/// The smallest buffer that can hold a matrix.
const MIN_BYTES: usize = 64;
/// How many candidates a sample logs.
const LOGGED: usize = 3;
/// The score from which [`latest`] keeps a camera.
pub(crate) const KEEP_SCORE: u32 = 60;

/// `VICTORY_CAMERA_PROBE=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // (The world-space light cache, VICTORY_LIGHT_CACHE, needs the camera.)
        let on = std::env::var("VICTORY_CAMERA_PROBE").is_ok_and(|v| v.trim() == "1") || crate::lightcache::wanted();
        if on {
            tracing::info!(
                every = every(),
                "VICTORY_CAMERA_PROBE: the constant buffers of one frame in N are scanned for the title's camera matrices"
            );
        }
        on
    })
}

/// Frames between samples (`VICTORY_CAMERA_PROBE_EVERY`, 1 to 100000; default 30).
fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_CAMERA_PROBE_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| (1..=100_000).contains(n))
            .unwrap_or(if crate::lightcache::wanted() { 2 } else { 30 })
    })
}

struct Entry {
    binds: u32,
    /// The first program that read it (its hash, for the log).
    program: String,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Book {
    open: bool,
    frame: u64,
    samples: u64,
    /// Bytes read into `entries` so far.
    kept: usize,
    /// By (address, size of the view; 0 for a root view).
    entries: HashMap<(u64, u32), Entry>,
    tracker: camera::Tracker,
    /// The last value of each place-like float triple logged, by (view size, offset).
    eyes: HashMap<(u32, usize), [f64; 3]>,
}

/// What the passes that want the title's camera read.
#[derive(Clone)]
#[allow(dead_code)]
pub(crate) struct Latest {
    pub(crate) frame: u64,
    pub(crate) score: u32,
    pub(crate) kind: Kind,
    pub(crate) camera: Camera,
}

fn book() -> MutexGuard<'static, Book> {
    static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
    BOOK.get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

static LATEST: Mutex<Option<Latest>> = Mutex::new(None);
static SAMPLING: AtomicBool = AtomicBool::new(false);
static SEEN: AtomicU64 = AtomicU64::new(u64::MAX);

/// The title's camera as the last good sample found it (a score of [`KEEP_SCORE`] or more).
#[allow(dead_code)]
pub(crate) fn latest() -> Option<Latest> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether this draw or dispatch is in a frame being sampled; the first call of a new frame judges the one before.
pub(crate) fn sampling() -> bool {
    if !on() {
        return false;
    }
    let frame = crate::frame::current();
    if SEEN.load(Relaxed) != frame && SEEN.swap(frame, Relaxed) != frame {
        let mut book = book();
        if book.open {
            judge(&mut book);
        }
        book.entries.clear();
        book.kept = 0;
        book.frame = frame;
        book.open = frame % every() == 0;
        SAMPLING.store(book.open, Relaxed);
    }
    SAMPLING.load(Relaxed)
}

/// The bytes at `address`: the view's size if it has one (at most 16 KiB), else as much as is mapped.
fn read(address: u64, size: Option<u32>) -> Vec<u8> {
    use crate::rawread::{committed, read_array, Site};
    let steps: Vec<usize> = match size {
        Some(s) => {
            let n = (s as usize & !3).min(READ_BYTES);
            if n < MIN_BYTES {
                return Vec::new();
            }
            vec![n]
        }
        None => vec![16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64],
    };
    for n in steps {
        if committed(Site::DiagConstants, address as usize, n) {
            return read_array::<u8>(Site::DiagConstants, address as usize, n).unwrap_or_default();
        }
    }
    Vec::new()
}

/// A draw or dispatch of the sampled frame reads the constant buffer at `address` (`size`: the view's size; none
/// for a root view, whose size the title does not give).
pub(crate) fn bind(address: u64, size: Option<u32>, program: &str) {
    let mut book = book();
    if !book.open {
        return;
    }
    let key = (address, size.unwrap_or(0));
    if let Some(e) = book.entries.get_mut(&key) {
        e.binds += 1;
        return;
    }
    if book.entries.len() >= MAX_ENTRIES || book.kept >= MAX_TOTAL {
        return;
    }
    let bytes = read(address, size);
    book.kept += bytes.len();
    book.entries.insert(
        key,
        Entry {
            binds: 1,
            program: program.to_owned(),
            bytes,
        },
    );
}

fn judge(book: &mut Book) {
    let began = Instant::now();
    let frame = book.frame;
    book.samples += 1;
    let sample = book.samples;
    let mut found: Vec<(Candidate, (u64, u32))> = Vec::new();
    let mut scanned = 0usize;
    for (key, e) in &book.entries {
        if e.bytes.len() < MIN_BYTES {
            continue;
        }
        scanned += e.bytes.len();
        // (A buffer holds a few; the best two of it are the ones that count.)
        found.extend(
            camera::scan(&e.bytes, e.binds)
                .into_iter()
                .take(2)
                .map(|c| (c, *key)),
        );
    }
    // Among equal scores, the buffer a pass binds again and again first.
    found.sort_by(|a, b| {
        let binds = |k: &(u64, u32)| book.entries.get(k).map_or(0, |e| e.binds);
        b.0.score
            .cmp(&a.0.score)
            .then(binds(&b.1).cmp(&binds(&a.1)))
            .then(a.1.cmp(&b.1))
    });
    // The same camera in every slot of a ring of buffers is one candidate.
    let mut seen = std::collections::HashSet::new();
    found.retain(|(c, (_, size))| seen.insert((c.kind, c.offset, *size)));
    tracing::info!(
        frame,
        sample,
        buffers = book.entries.len(),
        scanned_bytes = scanned,
        candidates = found.len(),
        scan_us = began.elapsed().as_micros() as u64,
        "camera probe: a sampled frame was judged"
    );
    if found.is_empty() {
        tracing::info!(
            frame,
            "camera probe: no constant buffer holds a camera-shaped matrix"
        );
        return;
    }
    let mut kept = false;
    for (rank, (c, key)) in found.iter_mut().take(LOGGED).enumerate() {
        let delta = c.tracked_camera().and_then(|cam| {
            book.tracker
                .update((c.kind, c.offset, key.1 as usize), frame, &cam)
        });
        if let Some(d) = &delta {
            c.score = (c.score + camera::temporal_bonus(d)).min(100);
        }
        let Some(e) = book.entries.get(&*key) else {
            continue;
        };
        let mut text = camera::describe(c, delta.as_ref());
        if c.camera.as_ref().is_some_and(Camera::relative) || c.kind == Kind::RayBasis {
            // A title that renders relative to the camera, or hands its shaders a ray basis, keeps the eye's
            // position elsewhere: the float triples nearest to the matrix that could be a place, and how far
            // each moved since the sample before.
            let skip: Vec<usize> = [Some(c.offset), c.view_offset]
                .into_iter()
                .flatten()
                .collect();
            let eyes = camera::position_candidates(&e.bytes, &skip, c.offset, 4);
            let mut shown = Vec::new();
            for (off, v) in eyes {
                let moved = book.eyes.insert((key.1, off), v).map(|was| {
                    let d = [v[0] - was[0], v[1] - was[1], v[2] - was[2]];
                    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                });
                shown.push(match moved {
                    Some(d) => format!("+{off}:({:.2},{:.2},{:.2})d={d:.3}", v[0], v[1], v[2]),
                    None => format!("+{off}:({:.2},{:.2},{:.2})", v[0], v[1], v[2]),
                });
            }
            text += &format!(" eye_candidates={shown:?}");
        }
        tracing::info!(
            "camera probe #{}: frame={frame} cbv={:#x} view_size={} binds={} prog={} {text}",
            rank + 1,
            key.0,
            key.1,
            e.binds,
            e.program
        );
        if !kept && c.score >= KEEP_SCORE && matches!(c.kind, Kind::ViewProj | Kind::Composed) {
            if let Some(cam) = &c.camera {
                kept = true;
                *LATEST.lock().unwrap_or_else(|e| e.into_inner()) = Some(Latest {
                    frame,
                    score: c.score,
                    kind: c.kind,
                    camera: cam.clone(),
                });
            }
        }
    }
}

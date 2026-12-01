//! What holds the card's memory, by who asked for it (VRAM2).
//!
//! The vram line names three counters (tile heaps, blocks of textures, card
//! copies of title buffers) and says "not named by any counter of ours" of
//! the rest: 2.1 to 2.6 GB at the window spot. This line names more of it:
//!
//! - the blocks of textures by how full they are (a block holds no piece
//!   while anything lives in it: 1,813 MB of 3,328 were free at the spot of
//!   run ARCH2R-a, in 52 blocks), the free ranges and the longest, and what
//!   the compaction did ([`crate::pool`]);
//! - the host textures made as committed resources, by what they are
//!   (render targets, depth, unordered access with the colour twins of
//!   depth, the rest) and the bytes of the title's filled textures that
//!   lie outside the blocks ([`crate::resource::ALIVE_KINDS`]);
//! - the device-local buffers (`Host::uav_buffer`, `Host::mapped_card_buffer`)
//!   by the line of code that asked for them, alive now and made so far, the
//!   biggest first: card copies of title buffers, the card side of windows,
//!   the scratch of lists, the buffers the stand-ins convert through;
//! - what is left of the system's own count for the process: the driver's
//!   (pipelines, command memory, descriptor heaps), which no call of ours
//!   sizes.
//!
//! Counted from the objects' own lifetimes (an object of ours that a buffer
//! holds says so when the last reference to it goes, as `crate::sites` does
//! for the PC's memory), so that nothing here is kept right by hand.

use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::Location;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12Object, ID3D12Resource};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

use super::MB;

/// A buffer in the card's own memory (`Host::uav_buffer`).
pub(crate) const CARD: u8 = 0;
/// A buffer in the card's memory that the CPU maps (`Host::mapped_card_buffer`).
pub(crate) const MAPPED: u8 = 1;

/// What the system gives a committed buffer: whole 64 KiB.
const GRAIN: u64 = 64 << 10;

/// What one line of code made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Site {
    pub(crate) file: &'static str,
    pub(crate) line: u32,
    pub(crate) kind: u8,
    pub(crate) alive: u64,
    pub(crate) alive_bytes: u64,
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
}

#[derive(Default)]
struct Book {
    index: HashMap<(&'static str, u32, u8), usize>,
    sites: Vec<Site>,
}

static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();

fn book() -> std::sync::MutexGuard<'static, Book> {
    BOOK.get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// What the system takes of the card for a committed buffer of `size` bytes.
pub(crate) fn charged(size: u64) -> u64 {
    size.max(1).next_multiple_of(GRAIN)
}

/// The buffer `resource` of `size` bytes was made for `kind` at `at`.
pub(crate) fn made(resource: &ID3D12Resource, kind: u8, size: u64, at: &'static Location<'static>) {
    let bytes = charged(size);
    let slot = {
        let mut book = book();
        let book = &mut *book;
        let slot = *book
            .index
            .entry((at.file(), at.line(), kind))
            .or_insert_with(|| {
                book.sites.push(Site {
                    file: at.file(),
                    line: at.line(),
                    kind,
                    alive: 0,
                    alive_bytes: 0,
                    made: 0,
                    made_bytes: 0,
                });
                book.sites.len() - 1
            });
        let site = &mut book.sites[slot];
        site.alive += 1;
        site.alive_bytes += bytes;
        site.made += 1;
        site.made_bytes += bytes;
        slot
    };
    watch(resource, slot, bytes);
}

/// Every site with something alive, the biggest first.
pub(crate) fn alive() -> Vec<Site> {
    let mut sites: Vec<Site> = book()
        .sites
        .iter()
        .copied()
        .filter(|s| s.alive > 0)
        .collect();
    sites.sort_by_key(|s| std::cmp::Reverse(s.alive_bytes));
    sites
}

/// What the book says is alive: buffers and their bytes, and made so far.
pub(crate) fn totals() -> [u64; 4] {
    let mut t = [0u64; 4];
    for s in &book().sites {
        t[0] += s.alive;
        t[1] += s.alive_bytes;
        t[2] += s.made;
        t[3] += s.made_bytes;
    }
    t
}

/// What the buffer's last release gives back.
#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    slot: usize,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([
    query as *const (),
    add_ref as *const (),
    release as *const (),
]);

unsafe extern "system" fn query(
    this: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe {
        (*this.cast::<Notice>())
            .references
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>())
            .references
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            if let Some(site) = book().sites.get_mut(gone.slot) {
                site.alive = site.alive.saturating_sub(1);
                site.alive_bytes = site.alive_bytes.saturating_sub(gone.bytes);
            }
        }
        left
    }
}

/// Has the book told when `resource` goes.
fn watch(resource: &ID3D12Resource, slot: usize, bytes: u64) {
    const KEY: GUID = GUID::from_u128(0x3b8d1f42_77a0_4c35_9e6d_a4125c0be9f8);
    let Ok(object) = resource.cast::<ID3D12Object>() else {
        return;
    };
    let notice = Box::into_raw(Box::new(Notice {
        methods: &NOTICE.0,
        references: AtomicU32::new(1),
        slot,
        bytes,
    }));
    // SAFETY: a COM object of ours with one reference, which this drops; the
    // buffer takes its own. (One that is refused is never counted out.)
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        if object.SetPrivateDataInterface(&KEY, &notice).is_err() {
            std::mem::forget(notice);
        }
    }
}

/// The part of the system's count that the counters of ours do not name.
pub(crate) struct Named {
    pub(crate) blocks: u64,
    pub(crate) tile_heaps: u64,
    pub(crate) committed_textures: u64,
    pub(crate) buffers: u64,
}

impl Named {
    pub(crate) fn sum(&self) -> u64 {
        self.blocks + self.tile_heaps + self.committed_textures + self.buffers
    }
}

/// `path` as the file's name alone: the line says where, not in whose tree.
fn short(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// The census line, and the figures it names (for the tests): once for each
/// memory line.
pub(crate) fn log(used: u64) {
    let pool = crate::pool::blocks_report();
    let held = crate::pool::held();
    let blocks = crate::pool::texture_bytes();
    let (heaps, given) = crate::tiles::bytes();
    let kinds = crate::resource::alive_kinds();
    // Filled textures beyond the pieces the blocks hold: the pool turned some away, and a piece in a block
    // takes less (4 KiB alignment) than the host says a texture takes (64 KiB).
    let filled = crate::resource::KINDS[1].load(Ordering::Relaxed);
    let outside = filled.saturating_sub(held);
    let committed = kinds
        .iter()
        .map(|k| k.1)
        .sum::<u64>()
        .saturating_sub(filled);
    let totals = totals();
    let named = Named {
        blocks,
        tile_heaps: heaps,
        committed_textures: committed + outside,
        buffers: totals[1],
    };
    let rest = used.saturating_sub(named.sum());
    let c = crate::pool::COMPACTED
        .each_ref()
        .map(|c| c.load(Ordering::Relaxed));
    let sites = alive();
    let biggest: Vec<String> = sites
        .iter()
        .take(14)
        .map(|s| {
            format!(
                "{}:{} {} {} alive {} MB ({} made, {} MB)",
                short(s.file),
                s.line,
                if s.kind == MAPPED { "mapped" } else { "card" },
                s.alive,
                s.alive_bytes / MB,
                s.made,
                s.made_bytes / MB
            )
        })
        .collect();
    tracing::info!(
        "vram census (VICTORY_POOL_COMPACT={}, VICTORY_POOL_FIT={}): the system counts {} MB; named {} MB: \
         blocks of textures {} MB ({} MB held, of {} MB of filled textures alive, {} MB free: {} blocks wholly free, \
         {} three quarters, {} half, {} a quarter, {} less; {} free ranges, the longest {} MB; {} being emptied); \
         compaction: {} blocks chosen, {} textures made again ({} MB), {} blocks emptied, {} given up; \
         tile heaps {} MB ({} MB given); \
         committed host textures {} MB (render targets {} of {} MB, depth {} of {} MB, unordered access and colour twins {} of {} MB, \
         the rest {} of {} MB, of which {} MB are filled textures beyond what the blocks hold: made outside them, and the small alignment the blocks save); \
         device-local buffers {} MB in {} buffers ({} made so far, {} MB), by the line that made them: [{}]; \
         not named {} MB (the driver's pipelines, command memory and descriptor heaps, and the system's own)",
        u8::from(crate::pool::compact_on()),
        u8::from(crate::pool::fit_best()),
        used / MB,
        named.sum() / MB,
        blocks / MB,
        held / MB,
        filled / MB,
        pool.free / MB,
        pool.by_free[0],
        pool.by_free[1],
        pool.by_free[2],
        pool.by_free[3],
        pool.by_free[4],
        pool.ranges,
        pool.longest / MB,
        pool.draining,
        c[0],
        c[1],
        c[4] / MB,
        c[2],
        c[3],
        heaps / MB,
        given / MB,
        named.committed_textures / MB,
        kinds[0].0,
        kinds[0].1 / MB,
        kinds[1].0,
        kinds[1].1 / MB,
        kinds[2].0,
        kinds[2].1 / MB,
        kinds[3].0,
        kinds[3].1 / MB,
        outside / MB,
        named.buffers / MB,
        totals[0],
        totals[2],
        totals[3] / MB,
        biggest.join("; "),
        rest / MB,
    );
    // VRAM3B: what `VICTORY_VRAM_TRIM` did (always on: the counters are the cuts' own).
    {
        let t = crate::host::trim::STATS.each_ref().map(|c| c.load(Ordering::Relaxed));
        let (pinned, pinned_blocks) = crate::pool::pinned_report();
        let why = crate::pool::PINNED.each_ref().map(|c| c.load(Ordering::Relaxed));
        tracing::info!(
            "vram census, trim (VICTORY_VRAM_TRIM; places packed {}, pin {}, budget words shared {}): {} packed buffers of lists made ({} MB), {} batches put in them, the batches before them held {} jobs in all;              {} textures in blocks cannot be made again and keep {} blocks from being emptied (host wrote into {}, aliased {}, not filled by the title {})",
            u8::from(crate::host::trim::places()),
            u8::from(crate::host::trim::pin()),
            u8::from(crate::host::trim::budget_shared()),
            t[0],
            t[1] / MB,
            t[2],
            t[3],
            pinned,
            pinned_blocks,
            why[0],
            why[1],
            why[2],
        );
    }
    // VRAM5: the heaps of tiles by the class of their tiles (the packed tails and small levels, the large levels) and how free each is.
    {
        let heaps = crate::tiles::heap_classes();
        let [keep, big] = crate::relief::tally_by_class(&heaps, 1024);
        let free_mb = |tiles: u32| u64::from(tiles) * 64 / 1024;
        tracing::info!(
            "vram census, tile heaps by class (VICTORY_VRAM_RELIEF={}, VICTORY_RELIEF_ACROSS_PCT={}): tails and small levels: {} heaps, {} MB free, {} of them three quarters free or more; large levels: {} heaps, {} MB free, {} of them three quarters free or more; the heaps in their order (K tails and small levels, B large levels, the free MB): {}",
            u8::from(crate::relief::on()),
            crate::relief::across_percent(),
            keep[0],
            free_mb(keep[1]),
            keep[2],
            big[0],
            free_mb(big[1]),
            big[2],
            crate::relief::heap_map(&heaps, 64),
        );
    }
    // The textures that show a lower mip than the title holds because the card had no room, now (the counters of
    // the tiles line only grow): the quality price of a line of the texture room that is too low (VRAM3). VRAM4:
    // the textures that show only the packed tail and the tiles they hold (the MB held at tail-only), the share of
    // the textures shown below level 0, and the floors of `crate::lodfeed`.
    let tail = crate::tiles::tail_now();
    let share = |n: u64| if tail[0] == 0 { 0.0 } else { n as f64 * 100.0 / tail[0] as f64 };
    tracing::info!(
        "vram census, textures on the tail: of {} textures made level by level, {} are short (a held level has no tiles,          they lack {} MB of tiles), {} show a mip below level 0 ({:.1} % of them), {} show no level yet; {} show only the packed          tail and hold {:.1} MB of tiles (tail-only); {} have a floor above level 0 (VICTORY_TEXTURE_MINLOD) that keeps off {} MB",
        tail[0],
        tail[1],
        tail[4] / MB,
        tail[2],
        share(tail[2]),
        tail[3],
        tail[5],
        tail[6] as f64 / MB as f64,
        tail[7],
        tail[8] / MB,
    );
    if crate::lodfeed::on() {
        let s: Vec<u64> = crate::lodfeed::STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "vram census, lod feedback: {} windows read ({} us each on its own thread, the most noted {} slots), {} textures noted              a window on average ({} slots in all); floors raised {} times, lowered {} times (levels given back) {} whole host copies ({} MB) made again level by level for a floor",
            s[0],
            s[4].checked_div(s[0]).unwrap_or(0),
            s[5],
            s[6].checked_div(s[0]).unwrap_or(0),
            s[3],
            s[1],
            s[2],
            s[7],
            s[8] / MB,
        );
    }
    if crate::resource::dead_sweep_on() {
        let d: Vec<u64> = crate::resource::DEAD_SWEPT.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "vram census, dead sweep (VICTORY_TEXTURE_DEAD_SWEEP=1): {} host copies of placed textures whose title memory is not mapped let go so far ({} MB);              {} looks found one unmapped but held by a slot, a list or in use",
            d[0],
            d[1] / MB,
            d[2],
        );
    }
    if targets_on() {
        let t = crate::resource::target_overlay_census();
        tracing::info!(
            "vram census, targets (VICTORY_VRAM_TARGETS=1): {} host copies of render targets, depth and unordered access              textures with memory of their own ({} MB); {} of them ({} MB) lie in title memory that another one's does, one              allocation for each such cluster would give back {} MB; not asked for in 10 s: {} ({} MB), 30 s: {} ({} MB), 60 s: {} ({} MB)",
            t.count,
            t.bytes / MB,
            t.overlapping,
            t.overlap_bytes / MB,
            t.shareable_bytes / MB,
            t.idle[0].0,
            t.idle[0].1 / MB,
            t.idle[1].0,
            t.idle[1].1 / MB,
            t.idle[2].0,
            t.idle[2].1 / MB,
        );
        tracing::info!("{}", target_shapes_text(&t));
    }
}

/// A DXGI format number as a short name (the ones render targets, depth and unordered access textures use; any other as `fN`).
fn format_name(f: u32) -> String {
    let name = match f {
        1..=4 => "R32G32B32A32",
        9..=14 => "R16G16B16A16",
        15..=18 => "R32G32",
        19..=22 => "R32G8X24",
        23..=25 => "R10G10B10A2",
        26 => "R11G11B10F",
        27..=32 => "R8G8B8A8",
        33..=38 => "R16G16",
        39..=43 => "R32",
        44..=47 => "R24G8",
        48..=52 => "R8G8",
        53 | 54 | 56 => "R16",
        55 => "D16",
        60..=65 => "R8",
        87 | 88 | 91 | 92 | 93 => "B8G8R8A8",
        _ => return format!("f{f}"),
    };
    name.to_string()
}

/// The line that follows the targets line (VRAMCUT1): the same textures by pixels, the multisampled ones, and the shapes that hold
/// the most bytes (kind T target, D depth, U unordered access; width x height x array, mips, format, samples; copies, MB, of which
/// not asked for in 30 s). It says whether any target is made larger than the render size and whether history is kept unused.
fn target_shapes_text(t: &crate::resource::TargetOverlay) -> String {
    const CLASSES: [&str; 6] = ["2560x1440 and up", "1920x1080", "1706x960", "1280x720", "0.2 M pixels", "smaller"];
    let mut out = String::from("vram census, target shapes (VICTORY_VRAM_TARGETS=1): by pixels of a slice: ");
    for (name, (n, b)) in CLASSES.iter().zip(t.by_pixels) {
        out += &format!("{name} {n} ({} MB), ", b / MB);
    }
    out += &format!("multisampled {} ({} MB); biggest shapes: ", t.msaa.0, t.msaa.1 / MB);
    let rows: Vec<String> = t
        .shapes
        .iter()
        .take(16)
        .map(|s| {
            format!(
                "{} {}x{}x{} m{} {} s{} {} copies {} MB (idle 30 s {} / {} MB)",
                s.kind,
                s.width,
                s.height,
                s.array,
                s.mips,
                format_name(s.format),
                s.samples,
                s.count,
                s.bytes / MB,
                s.idle30.0,
                s.idle30.1 / MB,
            )
        })
        .collect();
    out + &rows.join("; ") + &format!("; {} shapes in all", t.shapes.len())
}

/// `VICTORY_VRAM_TARGETS=1`: the census also walks the targets (a few milliseconds every five seconds).
fn targets_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_TARGETS").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_committed_buffer_takes_whole_grains() {
        assert_eq!(charged(0), GRAIN);
        assert_eq!(charged(1), GRAIN);
        assert_eq!(charged(256), GRAIN);
        assert_eq!(charged(GRAIN), GRAIN);
        assert_eq!(charged(GRAIN + 1), 2 * GRAIN);
        assert_eq!(charged(4 << 20), 4 << 20);
    }

    #[test]
    fn what_is_named_is_the_sum_of_the_parts() {
        let n = Named {
            blocks: 3328 * MB,
            tile_heaps: 1216 * MB,
            committed_textures: 1318 * MB,
            buffers: 900 * MB,
        };
        assert_eq!(n.sum(), 6762 * MB);
    }

    #[test]
    fn the_file_is_named_without_its_tree() {
        assert_eq!(short("crates/victory-gpu/src/shadow.rs"), "shadow.rs");
        assert_eq!(short("C:\\work\\victory\\host.rs"), "host.rs");
        assert_eq!(short("lib.rs"), "lib.rs");
    }

    /// A buffer counts at its site while it lives and is counted out when the last reference goes.
    #[test]
    fn a_buffer_is_alive_at_its_site_until_its_last_reference_goes() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(buffer) = host.uav_buffer(100 << 10) else {
            return;
        };
        // The site of the call above is this file; find it by its kind and bytes.
        let mine = |s: &Site| short(s.file) == "census.rs" && s.alive_bytes >= charged(100 << 10);
        let at = alive().into_iter().find(mine);
        let at = at.expect("the buffer is in the book");
        assert_eq!(at.kind, CARD);
        assert!(at.alive >= 1 && at.made >= 1);
        let other = buffer.clone();
        drop(buffer);
        assert!(alive().into_iter().any(|s| mine(&s)), "a reference is left");
        drop(other);
        assert!(!alive().into_iter().any(|s| mine(&s)), "the last one went");
    }

    #[test]
    fn the_target_shapes_are_written_biggest_first_with_their_pixel_classes() {
        let mut t = crate::resource::TargetOverlay::default();
        let shape = |kind, w, h, bytes| crate::resource::TargetShape {
            kind,
            width: w,
            height: h,
            array: 1,
            mips: 1,
            format: 28,
            samples: 1,
            count: 2,
            bytes,
            idle30: (1, bytes / 2),
        };
        t.shapes = vec![shape('T', 2560, 1440, 30 << 20), shape('D', 1280, 720, 7 << 20)];
        t.by_pixels = [(1, 15 << 20), (0, 0), (0, 0), (1, 3 << 20), (0, 0), (0, 0)];
        let text = target_shapes_text(&t);
        assert!(text.contains("2560x1440 and up 1 (15 MB)"), "{text}");
        assert!(text.contains("1280x720 1 (3 MB)"), "{text}");
        assert!(text.contains("T 2560x1440x1 m1 R8G8B8A8 s1 2 copies 30 MB (idle 30 s 1 / 15 MB); D 1280x720x1"), "{text}");
        assert!(text.ends_with("2 shapes in all"), "{text}");
        assert_eq!(format_name(53), "R16");
        assert_eq!(format_name(118), "f118");
    }
}

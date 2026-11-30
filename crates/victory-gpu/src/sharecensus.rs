//! The census of SHARE stage S0 (`VICTORY_SHARE=census`, a diagnostics switch: it changes nothing the title or the
//! card sees, it counts and logs a few lines with each frame line; design: `memory\tasks\share1.md`).
//!
//! The question: the title shows one physical page of its memory at two to nine addresses, and every host copy is keyed by
//! the address it was made at, so the refreshes take the same physical bytes once for each address that has a copy. How
//! much of a frame's pool pages is spent on copies that lie, whole, inside the PHYSICAL range of another copy at a
//! different address (a "contained alias"), which one home copy per physical range could serve?
//!
//! How: at each frame line the copies of the three tables (title buffers, windows, copies of a view's own bytes) are
//! walked once, each is mapped to `(section, physical offset)` through the title's views (`inplace`), and the alias pairs
//! (physical ranges that overlap, title ranges that do not) are found by a sweep over each section's ranges sorted by
//! start (cost: the copies plus the pairs). Each copy gets a class and, for a contained one, the causes that would still
//! force a separate copy. The refreshes then count their pages by the class of the copy they take
//! ([`taken`], called where `Shadow::copy_stale` counts its pages by cause), so the pool pages of the contained alias
//! copies are measured, not estimated, with the classes of the walk before the interval (a copy made since is counted as
//! "new"). Remaps of title ranges are noted too ([`remap`]) and set against the copies at the line.
//!
//! The kill rule of S0: stop SHARE if the pool pages taken in contained alias copies are under 15 MB a frame, or the
//! contained pairs are under half of the alias pairs.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

/// Whether the census runs (`VICTORY_SHARE=census`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHARE").is_ok_and(|v| v.trim() == "census"))
}

/// A pool page: what the page ledger and `Shadow::copy_stale` count in.
const PAGE: u64 = 64 << 10;
/// The kill rule's bar, in MB of pool pages a frame, and the share of contained pairs among the alias pairs.
const KILL_MB: f64 = 15.0;
const KILL_SHARE: f64 = 0.5;
/// Pairs looked at in one walk, at most (a layout of one window over thousands of copies).
const PAIRS_MOST: u64 = 4_000_000;
/// Remaps kept for the line, and looked at against the copies, at most.
const REMAPS_MOST: usize = 8192;
const REMAPS_LOOKED: usize = 2048;

/// Where a copy's memory is held.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A title buffer's copy.
    Buffer,
    /// A window of memory outside buffers.
    Window,
    /// A copy of a view's own bytes.
    Exact,
}

/// Where the title's views put a copy's title range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Run {
    /// One physical run of a section (views that touch at the same address and offset count as one).
    Inside { section: usize, offset: u64 },
    /// More than one view, with a gap or other physical pages between.
    Crossing,
    /// Not (at its start) in a view: memory that is not shown anywhere else.
    Unmapped,
}

/// One copy, as the walk sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CopyInfo {
    pub id: u64,
    pub start: u64,
    pub len: u64,
    pub kind: Kind,
    /// A buffer in the card's memory too.
    pub card: bool,
    /// Shaders were ever declared to write it.
    pub written: bool,
    /// Bytes in the card's memory, and in the PC's (the CPU side, or the staging buffer of a card copy).
    pub vram: u64,
    pub ram: u64,
    pub run: Run,
}

/// [`Run`] of the title range `[start, start + len)`; `view_at(address)` is the view that holds an address:
/// `(base, bytes, section, offset)`.
pub(crate) fn run_of(
    start: u64,
    len: u64,
    view_at: impl Fn(u64) -> Option<(u64, u64, usize, u64)>,
) -> Run {
    let end = start.saturating_add(len.max(1));
    let Some((base, bytes, section, offset)) = view_at(start) else {
        return Run::Unmapped;
    };
    let first = offset + (start - base);
    let (mut cursor, mut next) = (base + bytes, offset + bytes);
    // (A view that begins where the one before ends, with the next physical pages of the same section, is the same run.)
    for _ in 0..4096 {
        if cursor >= end {
            return Run::Inside {
                section,
                offset: first,
            };
        }
        match view_at(cursor) {
            Some((b, n, s, o)) if b == cursor && s == section && o == next => {
                cursor += n;
                next += n;
            }
            _ => return Run::Crossing,
        }
    }
    Run::Crossing
}

/// What a copy is, for the refreshes that count their pages by it. In the order of the priority a copy is given them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Class {
    /// No other copy over its physical bytes.
    Plain = 0,
    /// Another copy at a different address holds all of it, physically.
    Contained = 1,
    /// Holds all of one or more copies at other addresses and is held by none.
    Home = 2,
    /// Overlaps a copy at another address in part, and is whole in none.
    Partial = 3,
    /// Its range crosses views.
    Crossing = 4,
    /// Its start is not in a view.
    Unmapped = 5,
    /// Only copies at the same title addresses (windows over windows, a buffer's window) overlap its bytes.
    SameAddress = 6,
    /// A copy made since the walk.
    New = 7,
}
const CLASSES: usize = 8;
const CLASS_NAMES: [&str; CLASSES] = [
    "plain",
    "contained alias",
    "home",
    "partial alias",
    "crossing views",
    "unmapped",
    "same-address",
    "new",
];

/// Causes that would still force a separate copy of a contained alias copy.
const OFF16: u8 = 1;
const OFF256: u8 = 2;
const PC_HOME: u8 = 4;
const PARTIAL_WRITTEN: u8 = 8;
/// A cause that no stride can mend: bits of [`OFF16`] and [`PC_HOME`].
const HARD: u8 = OFF16 | PC_HOME;

/// The kind of a copy for the table: card or PC side, written or read-only (0 PC read-only, 1 PC written, 2 card
/// read-only, 3 card written).
fn kind4(c: &CopyInfo) -> usize {
    usize::from(c.card) * 2 + usize::from(c.written)
}
const KIND4: [&str; 4] = [
    "PC read-only",
    "PC written",
    "card read-only",
    "card written",
];

/// What the walk says of one copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Flag {
    pub class: Class,
    pub kind: u8,
    /// Causes of a contained copy (bits above).
    pub causes: u8,
}

/// What a walk found, as numbers.
#[derive(Default, Clone, Debug)]
pub(crate) struct Stock {
    pub copies: u64,
    pub card: u64,
    pub by_kind: [u64; 3],
    /// By class: copies, bytes of title memory, VRAM bytes, RAM bytes.
    pub class: [[u64; 4]; CLASSES],
    /// Of the contained copies, by kind4: copies, bytes of title memory, VRAM, RAM.
    pub contained: [[u64; 4]; 4],
    /// Pairs of copies at different addresses over the same physical bytes: one holds the other whole, or not.
    pub pairs_contained: u64,
    pub pairs_partial: u64,
    /// Pairs whose title ranges overlap (the same address twice).
    pub pairs_same: u64,
    /// Copies in at least one alias pair.
    pub in_alias: u64,
    /// Contained copies with each cause, with no cause, with a hard cause only, and with the same low 16 bits of address.
    pub off16: u64,
    pub off256: u64,
    pub pc_home: u64,
    pub partial_written: u64,
    pub no_cause: u64,
    pub phase_same: u64,
    /// Partial copies that overlap a written copy.
    pub partial_with_written: u64,
    pub truncated: bool,
    pub walk_us: u64,
    pub pairs_looked: u64,
}

/// The classes of a walk.
pub(crate) struct Census {
    pub flags: HashMap<u64, Flag>,
    pub stock: Stock,
    /// Every copy's title range, by start, and whether it is the home of a contained alias.
    pub spans: Vec<(u64, u64, bool)>,
}

/// Classifies `copies`: the alias pairs, the contained copies and their causes.
pub(crate) fn classify(copies: &[CopyInfo]) -> Census {
    let began = Instant::now();
    let mut stock = Stock {
        copies: copies.len() as u64,
        ..Stock::default()
    };
    // (Copies with a physical run, by section and start; the longest first among equal starts; among equal ranges the
    // card copy first, then the first made: that one is the home.)
    let mut ranges: Vec<(usize, u64, u64, usize)> = Vec::new();
    for (i, c) in copies.iter().enumerate() {
        if let Run::Inside { section, offset } = c.run {
            ranges.push((section, offset, offset + c.len.max(1), i));
        }
    }
    ranges.sort_by_key(|&(s, lo, hi, i)| {
        (s, lo, std::cmp::Reverse(hi), !copies[i].card, copies[i].id)
    });
    let n = copies.len();
    let (mut home_of, mut in_alias, mut is_home) =
        (vec![usize::MAX; n], vec![false; n], vec![false; n]);
    let (mut partial, mut partial_w, mut same) = (vec![false; n], vec![false; n], vec![false; n]);
    let mut looked = 0u64;
    'sweep: for a in 0..ranges.len() {
        let (section, _, hi_a, ia) = ranges[a];
        for &(sec_b, lo_b, hi_b, ib) in &ranges[a + 1..] {
            if sec_b != section || lo_b >= hi_a {
                break;
            }
            looked += 1;
            if looked > PAIRS_MOST {
                stock.truncated = true;
                break 'sweep;
            }
            let (ca, cb) = (&copies[ia], &copies[ib]);
            let (end_a, end_b) = (ca.start + ca.len.max(1), cb.start + cb.len.max(1));
            if ca.start < end_b && cb.start < end_a {
                // The same title address twice (a window over a buffer's bytes): not an alias.
                stock.pairs_same += 1;
                same[ia] = true;
                same[ib] = true;
                continue;
            }
            in_alias[ia] = true;
            in_alias[ib] = true;
            if hi_b <= hi_a {
                // `b` is inside `a` (sorted by start, then by end descending, then by rank: `a` is the home).
                stock.pairs_contained += 1;
                is_home[ia] = true;
                let better = match home_of[ib] {
                    usize::MAX => true,
                    h => {
                        (copies[ia].card, std::cmp::Reverse(copies[ia].id))
                            > (copies[h].card, std::cmp::Reverse(copies[h].id))
                    }
                };
                if better {
                    home_of[ib] = ia;
                }
            } else {
                stock.pairs_partial += 1;
                partial[ia] = true;
                partial[ib] = true;
                if ca.written || cb.written {
                    partial_w[ia] = true;
                    partial_w[ib] = true;
                }
            }
        }
    }
    stock.pairs_looked = looked;
    let mut flags = HashMap::with_capacity(n);
    let mut spans = Vec::with_capacity(n);
    let phys = |c: &CopyInfo| match c.run {
        Run::Inside { offset, .. } => offset,
        _ => 0,
    };
    for (i, c) in copies.iter().enumerate() {
        let class = if home_of[i] != usize::MAX {
            Class::Contained
        } else if c.run == Run::Crossing {
            Class::Crossing
        } else if c.run == Run::Unmapped {
            Class::Unmapped
        } else if is_home[i] {
            Class::Home
        } else if partial[i] {
            Class::Partial
        } else if same[i] {
            Class::SameAddress
        } else {
            Class::Plain
        };
        let mut causes = 0u8;
        if class == Class::Contained {
            let h = &copies[home_of[i]];
            let delta = phys(c) - phys(h);
            if delta % 16 != 0 {
                causes |= OFF16;
            } else if delta % 256 != 0 {
                causes |= OFF256;
            }
            if c.written && !h.card {
                causes |= PC_HOME;
            }
            if partial_w[i] {
                causes |= PARTIAL_WRITTEN;
            }
            let k = kind4(c);
            for (slot, v) in stock.contained[k].iter_mut().zip([1, c.len, c.vram, c.ram]) {
                *slot += v;
            }
            stock.off16 += u64::from(causes & OFF16 != 0);
            stock.off256 += u64::from(causes & OFF256 != 0);
            stock.pc_home += u64::from(causes & PC_HOME != 0);
            stock.partial_written += u64::from(causes & PARTIAL_WRITTEN != 0);
            stock.no_cause += u64::from(causes == 0);
            stock.phase_same += u64::from(c.start % PAGE == h.start % PAGE);
        } else if class == Class::Partial && partial_w[i] {
            stock.partial_with_written += 1;
        }
        for (slot, v) in stock.class[class as usize]
            .iter_mut()
            .zip([1, c.len, c.vram, c.ram])
        {
            *slot += v;
        }
        stock.card += u64::from(c.card);
        stock.by_kind[c.kind as usize] += 1;
        stock.in_alias += u64::from(in_alias[i]);
        flags.insert(
            c.id,
            Flag {
                class,
                kind: kind4(c) as u8,
                causes,
            },
        );
        spans.push((c.start, c.start + c.len, is_home[i]));
    }
    spans.sort_unstable();
    stock.walk_us = began.elapsed().as_micros() as u64;
    Census {
        flags,
        stock,
        spans,
    }
}

/// How the verdict reads: pool MB a frame in contained alias copies, and the contained share of the alias pairs.
pub(crate) fn verdict(contained_mb: f64, stock: &Stock) -> (bool, bool) {
    let pairs = stock.pairs_contained + stock.pairs_partial;
    let share = if pairs > 0 {
        stock.pairs_contained as f64 / pairs as f64
    } else {
        0.0
    };
    (contained_mb >= KILL_MB, share >= KILL_SHARE)
}

/// Remaps (a view mapped, or what a range showed gone) that touch a copy, and a home, out of `events`, against `spans`.
pub(crate) fn remaps_touching(
    spans: &[(u64, u64, bool)],
    events: &[(usize, usize)],
) -> (u64, u64, u64) {
    let (mut any, mut home) = (0u64, 0u64);
    for &(at, len) in events {
        let (from, to) = (at as u64, at as u64 + len as u64);
        let (mut touches, mut homes) = (false, false);
        // (By start: those that begin before `to`; the copies are not many.)
        let upto = spans.partition_point(|s| s.0 < to);
        for &(s, e, h) in &spans[..upto] {
            if e > from {
                touches = true;
                homes |= h;
            }
        }
        any += u64::from(touches);
        home += u64::from(homes);
    }
    (events.len() as u64, any, home)
}

/// Pages the refreshes took, by class of the copy and cause (never taken, landed by us, default heap, other).
#[derive(Default)]
pub(crate) struct Pages {
    by_class: [[AtomicU64; 4]; CLASSES],
    /// Of the contained, by kind4.
    by_kind: [[AtomicU64; 4]; 4],
    /// Of the contained, by whether a hard cause, a stride cause only, or none was found.
    by_cause: [[AtomicU64; 4]; 3],
    /// Pages of contained copies with each cause (not exclusive).
    each: [AtomicU64; 4],
    all: [AtomicU64; 4],
}

impl Pages {
    pub(crate) fn add(&self, flag: Option<Flag>, cause: &[u64; 4]) {
        let flag = flag.unwrap_or(Flag {
            class: Class::New,
            kind: 0,
            causes: 0,
        });
        for (i, &n) in cause.iter().enumerate() {
            if n == 0 {
                continue;
            }
            self.all[i].fetch_add(n, Ordering::Relaxed);
            self.by_class[flag.class as usize][i].fetch_add(n, Ordering::Relaxed);
            if flag.class == Class::Contained {
                self.by_kind[flag.kind as usize][i].fetch_add(n, Ordering::Relaxed);
                let bucket = if flag.causes & HARD != 0 {
                    0
                } else if flag.causes != 0 {
                    1
                } else {
                    2
                };
                self.by_cause[bucket][i].fetch_add(n, Ordering::Relaxed);
                for (bit, each) in [OFF16, OFF256, PC_HOME, PARTIAL_WRITTEN]
                    .iter()
                    .zip(&self.each)
                {
                    if flag.causes & bit != 0 {
                        each.fetch_add(n, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    /// The counts since the last, and zero them.
    fn take(&self) -> Taken {
        let t = |a: &[AtomicU64; 4]| a.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        Taken {
            by_class: self.by_class.each_ref().map(t),
            by_kind: self.by_kind.each_ref().map(t),
            by_cause: self.by_cause.each_ref().map(t),
            each: self.each.each_ref().map(|v| v.swap(0, Ordering::Relaxed)),
            all: t(&self.all),
        }
    }
}

struct Taken {
    by_class: [[u64; 4]; CLASSES],
    by_kind: [[u64; 4]; 4],
    by_cause: [[u64; 4]; 3],
    each: [u64; 4],
    all: [u64; 4],
}

static PAGES: Pages = Pages {
    by_class: [const { [const { AtomicU64::new(0) }; 4] }; CLASSES],
    by_kind: [const { [const { AtomicU64::new(0) }; 4] }; 4],
    by_cause: [const { [const { AtomicU64::new(0) }; 4] }; 3],
    each: [const { AtomicU64::new(0) }; 4],
    all: [const { AtomicU64::new(0) }; 4],
};

/// Calls of [`taken`], the nanoseconds of one in 64 of them (times 64: the hook's cost).
static HOOK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The classes of the last walk, and how often they changed.
static FLAGS: RwLock<Option<Arc<HashMap<u64, Flag>>>> = RwLock::new(None);
static FLAGS_GEN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's copy of [`FLAGS`], and the generation it is of.
    static MINE: RefCell<(u64, Option<Arc<HashMap<u64, Flag>>>)> = const { RefCell::new((0, None)) };
}

/// A refresh took `cause` pages (never taken before, landed by us in the last two frames, default heap, other: the
/// counts of `Shadow::copy_stale`) into copy `id`.
pub(crate) fn taken(id: u64, cause: &[u64; 4]) {
    if !on() {
        return;
    }
    let calls = HOOK[0].fetch_add(1, Ordering::Relaxed);
    let timed = calls % 64 == 0;
    let began = timed.then(Instant::now);
    let flag = MINE.with_borrow_mut(|mine| {
        let now = FLAGS_GEN.load(Ordering::Acquire);
        if mine.0 != now {
            mine.1 = FLAGS.read().unwrap_or_else(|e| e.into_inner()).clone();
            mine.0 = now;
        }
        mine.1.as_ref().and_then(|m| m.get(&id).copied())
    });
    PAGES.add(flag, cause);
    if let Some(began) = began {
        HOOK[1].fetch_add(began.elapsed().as_nanos() as u64 * 64, Ordering::Relaxed);
    }
}

/// A view was mapped, or what a range showed was unmapped or moved.
pub(crate) fn remap(at: usize, len: usize) {
    if !on() {
        return;
    }
    REMAPS_N.fetch_add(1, Ordering::Relaxed);
    let mut events = REMAPS.lock().unwrap_or_else(|e| e.into_inner());
    if events.len() < REMAPS_MOST {
        events.push((at, len));
    }
}

static REMAPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static REMAPS_N: AtomicU64 = AtomicU64::new(0);

/// What the last walk left for the next line.
struct Last {
    stock: Stock,
    spans: Vec<(u64, u64, bool)>,
    at: Instant,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// For the frame line, over `frames` frames: the counts of the interval, set against the walk before it, then a new walk.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let frames = frames.max(1.0);
    let counted = PAGES.take();
    let hook = (
        HOOK[0].swap(0, Ordering::Relaxed),
        HOOK[1].swap(0, Ordering::Relaxed),
    );
    let remaps_all = REMAPS_N.swap(0, Ordering::Relaxed);
    let mut events = std::mem::take(&mut *REMAPS.lock().unwrap_or_else(|e| e.into_inner()));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let secs = last.as_ref().map_or(0.0, |l| l.at.elapsed().as_secs_f64());
    if let Some(l) = last.as_ref() {
        events.truncate(REMAPS_LOOKED);
        let (looked, any, home) = remaps_touching(&l.spans, &events);
        // (Scaled from the events looked at to the all there were.)
        let scale = if looked > 0 {
            remaps_all as f64 / looked as f64
        } else {
            0.0
        };
        report(
            &l.stock,
            &counted,
            frames,
            secs,
            hook,
            (remaps_all, any as f64 * scale, home as f64 * scale),
        );
    }
    // The next walk, on the copies as they are now.
    let copies = crate::shadow::census_copies();
    let census = classify(&copies);
    {
        let mut flags = FLAGS.write().unwrap_or_else(|e| e.into_inner());
        *flags = Some(Arc::new(census.flags));
    }
    FLAGS_GEN.fetch_add(1, Ordering::AcqRel);
    if last.is_none() {
        tracing::info!(
            "share census (VICTORY_SHARE=census, S0): first walk of {} copies in {:.2} ms; the numbers come with the next line",
            census.stock.copies,
            census.stock.walk_us as f64 / 1000.0
        );
    }
    *last = Some(Last {
        stock: census.stock,
        spans: census.spans,
        at: Instant::now(),
    });
}

fn report(s: &Stock, t: &Taken, frames: f64, secs: f64, hook: (u64, u64), remaps: (u64, f64, f64)) {
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    // Pages a frame, and MB a frame of them.
    let pages = |a: &[u64; 4]| a.iter().sum::<u64>() as f64 / frames;
    let pmb = |p: f64| p * PAGE as f64 / (1 << 20) as f64;
    let pct = |part: f64, whole: f64| {
        if whole > 0.0 {
            100.0 * part / whole
        } else {
            0.0
        }
    };
    let contained = &s.class[Class::Contained as usize];
    let c_pages = pages(&t.by_class[Class::Contained as usize]);
    let c_mb = pmb(c_pages);
    let all_pages = pages(&t.all);
    let land = t.by_class[Class::Contained as usize][1] as f64 / frames;
    let land_all = t.all[1] as f64 / frames;
    let pairs = s.pairs_contained + s.pairs_partial;
    let (mb_ok, share_ok) = verdict(c_mb, s);
    tracing::info!(
        "share census per frame (VICTORY_SHARE=census, S0, diag only; classes of the walk before this interval): {} copies (card {}; buffers {}, windows {}, exact {}); {} of them in an alias pair (a physical range shown at another title address); alias pairs: {} contained (one copy holds the other whole), {} partial, plus {} pairs at the same title address; contained alias copies {} ({:.0}% of the copies in a pair) = card written {}, card read-only {}, PC written {}, PC read-only {}; partial alias copies {} ({} over a written copy), crossing views {}, unmapped {}, homes {}, same-address only {}{}",
        s.copies,
        s.card,
        s.by_kind[0],
        s.by_kind[1],
        s.by_kind[2],
        s.in_alias,
        s.pairs_contained,
        s.pairs_partial,
        s.pairs_same,
        contained[0],
        pct(contained[0] as f64, s.in_alias as f64),
        s.contained[3][0],
        s.contained[2][0],
        s.contained[1][0],
        s.contained[0][0],
        s.class[Class::Partial as usize][0],
        s.partial_with_written,
        s.class[Class::Crossing as usize][0],
        s.class[Class::Unmapped as usize][0],
        s.class[Class::Home as usize][0],
        s.class[Class::SameAddress as usize][0],
        if s.truncated {
            " (the pair walk was cut: a layout with a very large range)"
        } else {
            ""
        },
    );
    let kinds = (0..4)
        .rev()
        .map(|k| format!("{} {:.1} MB", KIND4[k], pmb(pages(&t.by_kind[k]))))
        .collect::<Vec<_>>()
        .join(", ");
    let classes = (0..CLASSES)
        .filter(|&c| c != Class::Contained as usize)
        .map(|c| format!("{} {:.1}", CLASS_NAMES[c], pmb(pages(&t.by_class[c]))))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "share census pool pages per frame: all copies {:.0} pages, {:.1} MB; in contained alias copies {:.0} pages, {:.1} MB ({:.0}% of all): {}; the landing pages they re-take (pages a landing of ours put into title memory in the last two frames, taken again by a refresh of the alias copy) {:.0} pages, {:.1} MB (of {:.0} pages, {:.1} MB of landing of ours in all copies); never taken before {:.1} MB, default heap {:.1} MB, other {:.1} MB; MB a frame in the other classes: {}",
        all_pages,
        pmb(all_pages),
        c_pages,
        c_mb,
        pct(c_pages, all_pages),
        kinds,
        land,
        pmb(land),
        land_all,
        pmb(land_all),
        pmb(t.by_class[Class::Contained as usize][0] as f64 / frames),
        pmb(t.by_class[Class::Contained as usize][2] as f64 / frames),
        pmb(t.by_class[Class::Contained as usize][3] as f64 / frames),
        classes,
    );
    let held = (0..4)
        .rev()
        .map(|k| {
            let c = &s.contained[k];
            format!(
                "{} {} copies {:.0} MB (VRAM {:.0}, RAM {:.0})",
                KIND4[k],
                c[0],
                mb(c[1]),
                mb(c[2]),
                mb(c[3])
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    tracing::info!(
        "share census held by the contained alias copies: {} copies, {:.0} MB of title memory, VRAM {:.0} MB (card sides), RAM {:.0} MB (CPU sides and staging); by kind: {}; crossing-view copies hold {:.0} MB of title memory, partial alias copies {:.0} MB, homes {:.0} MB",
        contained[0],
        mb(contained[1]),
        mb(contained[2]),
        mb(contained[3]),
        held,
        mb(s.class[Class::Crossing as usize][1]),
        mb(s.class[Class::Partial as usize][1]),
        mb(s.class[Class::Home as usize][1]),
    );
    let each = |i: usize| pmb(t.each[i] as f64 / frames);
    tracing::info!(
        "share census causes that would still force a separate copy, of the contained alias copies (a copy may have several): offset from the home's origin not a multiple of 16 (the stride/offset rule, certain) {} copies, {:.1} MB a frame of pool pages; a multiple of 16 but not of 256 (needs the stride: unknown here) {} copies, {:.1} MB; PC-side home and a writing binding {} copies, {:.1} MB; also partial overlap with a written alias copy {} copies, {:.1} MB; none found {} copies; contained pool pages by cause: a certain cause {:.1} MB, only the stride rule {:.1} MB, none {:.1} MB; low 16 bits of the address as the home's {} of {} copies; other copies that cross views {} ({:.1} MB a frame), partial over a written copy {} ({:.1} MB a frame); remaps a second: {:.1} events, {:.1} touching a copy, {:.1} touching a home (a home remapped retires its aliases' service)",
        s.off16,
        each(0),
        s.off256,
        each(1),
        s.pc_home,
        each(2),
        s.partial_written,
        each(3),
        s.no_cause,
        pmb(pages(&t.by_cause[0])),
        pmb(pages(&t.by_cause[1])),
        pmb(pages(&t.by_cause[2])),
        s.phase_same,
        contained[0],
        s.class[Class::Crossing as usize][0],
        pmb(pages(&t.by_class[Class::Crossing as usize])),
        s.partial_with_written,
        pmb(pages(&t.by_class[Class::Partial as usize])),
        remaps.0 as f64 / secs.max(1.0),
        remaps.1 / secs.max(1.0),
        remaps.2 / secs.max(1.0),
    );
    let calls = hook.0 as f64 / frames;
    tracing::info!(
        "share census verdict (kill rule of S0: stop SHARE under {:.0} MB a frame of pool pages in contained alias copies, or under {:.0}% contained among the alias pairs): contained alias {:.1} MB a frame ({}), contained pairs {:.0}% of {} alias pairs ({}) -> {}; cost of the census: a walk of {:.2} ms ({} pairs looked at) at each frame line, the hook {:.0} calls a frame, about {:.1} us a frame",
        KILL_MB,
        KILL_SHARE * 100.0,
        c_mb,
        if mb_ok { "enough" } else { "under the bar" },
        pct(s.pairs_contained as f64, pairs as f64),
        pairs,
        if share_ok { "enough" } else { "under the bar" },
        if mb_ok && share_ok {
            "go on to S1"
        } else {
            "STOP SHARE"
        },
        s.walk_us as f64 / 1000.0,
        s.pairs_looked,
        calls,
        hook.1 as f64 / hook.0.max(1) as f64 * calls / 1000.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: u64 = 1 << 20;
    const K: u64 = 1 << 10;

    fn copy(
        id: u64,
        start: u64,
        len: u64,
        section: usize,
        offset: u64,
        card: bool,
        written: bool,
    ) -> CopyInfo {
        CopyInfo {
            id,
            start,
            len,
            kind: Kind::Buffer,
            card,
            written,
            vram: if card { len } else { 0 },
            ram: len,
            run: Run::Inside { section, offset },
        }
    }

    fn flag(c: &Census, id: u64) -> Flag {
        c.flags[&id]
    }

    /// A table of views: (base, bytes, section, offset).
    fn views(
        table: &[(u64, u64, usize, u64)],
    ) -> impl Fn(u64) -> Option<(u64, u64, usize, u64)> + '_ {
        move |a| {
            table
                .iter()
                .copied()
                .find(|&(b, n, _, _)| a >= b && a < b + n)
        }
    }

    #[test]
    fn a_range_in_one_view_is_one_run_and_a_range_over_two_views_is_one_only_if_they_continue() {
        let table = [
            (0x1000_0000, M, 1, 0),
            (0x1010_0000, M, 1, M),
            (0x2000_0000, M, 1, 8 * M),
            (0x2010_0000, M, 1, 3 * M),
        ];
        let v = views(&table);
        assert_eq!(
            run_of(0x1000_0000 + 64 * K, 64 * K, &v),
            Run::Inside {
                section: 1,
                offset: 64 * K
            }
        );
        // Two views that touch and continue in the section: one run.
        assert_eq!(
            run_of(0x1000_0000 + 512 * K, M, &v),
            Run::Inside {
                section: 1,
                offset: 512 * K
            }
        );
        // Two views that touch with other physical pages between: crossing.
        assert_eq!(run_of(0x2000_0000 + 512 * K, 2 * M, &v), Run::Crossing);
        // Past the last view, or a gap: crossing; no view at the start: unmapped.
        assert_eq!(run_of(0x2010_0000 + 512 * K, 2 * M, &v), Run::Crossing);
        assert_eq!(run_of(0x3000_0000, 64 * K, &v), Run::Unmapped);
    }

    #[test]
    fn a_copy_inside_another_copys_physical_range_at_another_address_is_a_contained_alias() {
        // Section 1 pages [0, 1 MiB) are shown at 0x1000_0000 and at 0x2000_0000; a card copy of all of it at the first,
        // a read-only PC copy of 64 KiB at the second.
        let copies = [
            copy(1, 0x1000_0000, M, 1, 0, true, true),
            copy(2, 0x2000_0000 + 128 * K, 64 * K, 1, 128 * K, false, false),
            copy(3, 0x5000_0000, 64 * K, 2, 0, true, false),
        ];
        let c = classify(&copies);
        assert_eq!(flag(&c, 2).class, Class::Contained);
        assert_eq!(flag(&c, 2).kind, 0);
        assert_eq!(
            flag(&c, 2).causes,
            0,
            "a multiple of 256 from the home's origin, a card home, nothing written"
        );
        assert_eq!(flag(&c, 1).class, Class::Home);
        assert_eq!(flag(&c, 3).class, Class::Plain);
        assert_eq!(
            (
                c.stock.pairs_contained,
                c.stock.pairs_partial,
                c.stock.in_alias
            ),
            (1, 0, 2)
        );
        assert_eq!(c.stock.contained[0], [1, 64 * K, 0, 64 * K]);
        assert_eq!(c.stock.no_cause, 1);
        assert!(c.spans.iter().any(|&(s, _, home)| s == 0x1000_0000 && home));
    }

    #[test]
    fn copies_of_the_same_title_range_or_nested_windows_are_not_aliases() {
        // A buffer and the window over it at the same address, and a window inside the buffer.
        let copies = [
            copy(1, 0x1000_0000, M, 1, 0, true, false),
            copy(2, 0x1000_0000, 4 * M, 1, 0, false, false),
            copy(3, 0x1000_0000 + 64 * K, 64 * K, 1, 64 * K, false, false),
        ];
        let c = classify(&copies);
        assert_eq!(c.stock.pairs_contained, 0);
        assert_eq!(c.stock.pairs_same, 3);
        assert!(
            copies
                .iter()
                .all(|x| flag(&c, x.id).class == Class::SameAddress)
        );
        assert_eq!(c.stock.in_alias, 0);
    }

    #[test]
    fn of_equal_physical_ranges_one_is_the_home_the_card_copy_then_the_first_made() {
        let copies = [
            copy(5, 0x2000_0000, 256 * K, 1, 0, false, false),
            copy(7, 0x3000_0000, 256 * K, 1, 0, true, false),
            copy(6, 0x4000_0000, 256 * K, 1, 0, true, false),
        ];
        let c = classify(&copies);
        // 6 is a card copy made before 7: the home. 5 and 7 are contained in it.
        assert_eq!(flag(&c, 6).class, Class::Home);
        assert_eq!(flag(&c, 5).class, Class::Contained);
        assert_eq!(flag(&c, 7).class, Class::Contained);
        assert_eq!(c.stock.class[Class::Contained as usize][0], 2);
        // (Three copies: three pairs; the pair of 5 and 7 is one more where 7 holds 5, but the home is chosen by rank.)
        assert_eq!(c.stock.pairs_contained, 3);
    }

    #[test]
    fn the_causes_that_would_force_a_separate_copy_are_told() {
        let copies = [
            // A PC-side home, and three views of it.
            copy(1, 0x1000_0000, M, 1, 0, false, false),
            // Not a multiple of 16 from the home's origin.
            copy(2, 0x2000_0000 + 8, 64 * K, 1, 8, false, false),
            // A multiple of 16, not of 256.
            copy(3, 0x3000_0000 + 48, 64 * K, 1, 48, true, false),
            // Written by shaders over a PC-side home.
            copy(4, 0x4000_0000 + 256 * K, 64 * K, 1, 256 * K, true, true),
        ];
        let c = classify(&copies);
        assert_eq!(flag(&c, 2).causes, OFF16);
        assert_eq!(flag(&c, 3).causes, OFF256);
        assert_eq!(flag(&c, 4).causes, PC_HOME);
        assert_eq!(
            (
                c.stock.off16,
                c.stock.off256,
                c.stock.pc_home,
                c.stock.no_cause
            ),
            (1, 1, 1, 0)
        );
        // The same copies, when the home is a card copy: no PC-home cause.
        let mut copies = copies;
        copies[0].card = true;
        let c = classify(&copies);
        assert_eq!(flag(&c, 4).causes, 0);
        assert_eq!(
            c.stock.phase_same, 1,
            "only the copy that begins at the same low 16 bits as the home"
        );
    }

    #[test]
    fn a_partial_overlap_is_told_and_one_over_a_written_copy_is_a_cause() {
        // [0, 1 MiB) at A (written, card) and [512 KiB, 1.5 MiB) at B: neither holds the other.
        let copies = [
            copy(1, 0x1000_0000, M, 1, 0, true, true),
            copy(2, 0x2000_0000, M, 1, 512 * K, true, false),
            // A copy inside both: contained in the first, and in the second.
            copy(3, 0x3000_0000, 64 * K, 1, 640 * K, false, false),
        ];
        let c = classify(&copies);
        assert_eq!(c.stock.pairs_partial, 1);
        assert_eq!(flag(&c, 1).class, Class::Home);
        assert_eq!(flag(&c, 2).class, Class::Home);
        assert_eq!(flag(&c, 3).class, Class::Contained);
        assert_eq!(c.stock.pairs_contained, 2);
        // Without the third: both are partial, one over a written copy.
        let c = classify(&copies[..2]);
        assert_eq!(flag(&c, 1).class, Class::Partial);
        assert_eq!(flag(&c, 2).class, Class::Partial);
        assert_eq!(c.stock.partial_with_written, 2);
        // A third copy that sticks out of both is partial with both, and held by none.
        let mut copies = copies;
        copies[2].run = Run::Inside {
            section: 1,
            offset: 700 * K,
        };
        copies[2].len = M;
        let c = classify(&copies);
        assert_eq!(flag(&c, 3).class, Class::Partial);
    }

    #[test]
    fn crossing_and_unmapped_copies_are_classes_of_their_own_and_sections_do_not_mix() {
        let mut copies = [
            copy(1, 0x1000_0000, M, 1, 0, true, false),
            copy(2, 0x2000_0000, 64 * K, 2, 0, true, false),
            copy(3, 0x3000_0000, 64 * K, 1, 0, false, false),
            copy(4, 0x4000_0000, 64 * K, 1, 0, false, false),
        ];
        copies[2].run = Run::Crossing;
        copies[3].run = Run::Unmapped;
        let c = classify(&copies);
        assert_eq!(flag(&c, 2).class, Class::Plain, "another section");
        assert_eq!(flag(&c, 3).class, Class::Crossing);
        assert_eq!(flag(&c, 4).class, Class::Unmapped);
        assert_eq!(flag(&c, 1).class, Class::Plain);
        assert_eq!(c.stock.class.iter().map(|k| k[0]).sum::<u64>(), 4);
    }

    #[test]
    fn many_copies_of_a_range_are_found_without_looking_at_every_pair() {
        // 300 copies of 64 KiB, each at its own address, over distinct pages of one section; one window over them all at
        // another address: 300 contained pairs, no more pairs looked at.
        let mut copies: Vec<CopyInfo> = (0..300)
            .map(|i| {
                copy(
                    10 + i,
                    0x1000_0000 + i * 128 * K,
                    64 * K,
                    1,
                    i * 64 * K,
                    false,
                    false,
                )
            })
            .collect();
        copies.push(copy(1, 0x9000_0000, 300 * 64 * K, 1, 0, true, false));
        let c = classify(&copies);
        assert_eq!(c.stock.pairs_contained, 300);
        assert_eq!(c.stock.pairs_looked, 300);
        assert_eq!(c.stock.class[Class::Contained as usize][0], 300);
        assert_eq!(flag(&c, 1).class, Class::Home);
    }

    #[test]
    fn pages_are_counted_by_class_kind_and_cause() {
        let pages = Pages::default();
        let contained = Flag {
            class: Class::Contained,
            kind: 3,
            causes: 0,
        };
        let hard = Flag {
            class: Class::Contained,
            kind: 0,
            causes: OFF16 | OFF256,
        };
        let soft = Flag {
            class: Class::Contained,
            kind: 2,
            causes: OFF256,
        };
        pages.add(Some(contained), &[1, 2, 3, 4]);
        pages.add(Some(hard), &[0, 5, 0, 0]);
        pages.add(Some(soft), &[0, 0, 0, 7]);
        pages.add(
            Some(Flag {
                class: Class::Plain,
                kind: 0,
                causes: 0,
            }),
            &[10, 0, 0, 0],
        );
        pages.add(None, &[0, 0, 9, 0]);
        let t = pages.take();
        assert_eq!(t.by_class[Class::Contained as usize], [1, 7, 3, 11]);
        assert_eq!(t.by_class[Class::Plain as usize], [10, 0, 0, 0]);
        assert_eq!(t.by_class[Class::New as usize], [0, 0, 9, 0]);
        assert_eq!(t.by_kind[3], [1, 2, 3, 4]);
        assert_eq!(t.by_kind[0], [0, 5, 0, 0]);
        // By cause bucket: a hard cause, only the stride rule, none.
        assert_eq!(t.by_cause[0], [0, 5, 0, 0]);
        assert_eq!(t.by_cause[1], [0, 0, 0, 7]);
        assert_eq!(t.by_cause[2], [1, 2, 3, 4]);
        assert_eq!(t.each, [5, 12, 0, 0]);
        assert_eq!(t.all, [11, 7, 12, 11]);
        // Zeroed by the take.
        assert_eq!(pages.take().all, [0; 4]);
    }

    #[test]
    fn the_verdict_follows_the_kill_rule() {
        let stock = Stock {
            pairs_contained: 6,
            pairs_partial: 4,
            ..Stock::default()
        };
        assert_eq!(verdict(20.0, &stock), (true, true));
        assert_eq!(verdict(14.9, &stock), (false, true));
        let stock = Stock {
            pairs_contained: 4,
            pairs_partial: 6,
            ..Stock::default()
        };
        assert_eq!(verdict(40.0, &stock), (true, false));
        assert_eq!(
            verdict(40.0, &Stock::default()),
            (true, false),
            "no alias pair at all"
        );
    }

    #[test]
    fn remaps_are_set_against_the_copies_and_the_homes() {
        let spans = [
            (0x1000, 0x2000, true),
            (0x3000, 0x4000, false),
            (0x10000, 0x20000, false),
        ];
        let events = [
            (0x1800, 0x100),
            (0x3fff, 2),
            (0x5000, 0x1000),
            (0x0, 0x1000),
            (0x1fff, 0x2000),
        ];
        // Touches the first (a home); the second (not a home); none; none (ends where the first begins); the first and
        // the second.
        assert_eq!(remaps_touching(&spans, &events), (5, 3, 2));
        assert_eq!(remaps_touching(&[], &events), (5, 0, 0));
    }

    #[test]
    fn the_census_of_a_walk_with_nothing_in_it_is_empty() {
        let c = classify(&[]);
        assert_eq!((c.stock.copies, c.stock.pairs_looked), (0, 0));
        assert!(c.flags.is_empty());
    }
}

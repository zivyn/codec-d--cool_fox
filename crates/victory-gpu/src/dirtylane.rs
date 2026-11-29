//! LANE9, stage 1: the lane driven by the pages the title wrote, in SHADOW (`VICTORY_DIRTY_LANE=1`, off by default).
//!
//! What a submission's refresh walk spends its time on is deciding, for each of the ~19,000 refresh steps a frame (4,500
//! copies), that a copy holds nothing new. The facts that decide it are all known when the submission's asking ends:
//! the journal ([`crate::watch`]) notes each written page once, in the one place [`crate::pagedrive`] turns into the
//! copies that cover it (the page -> copies index, aliased views of one physical page included) and into a ledger of
//! the pages each copy has to take again. This module keeps, beside the ledgers and with the same producers, one dense
//! record for each copy: a few bits and the two ranges the copy last took whole, in an array of 64-byte records that
//! the lane reads without touching the copy (a copy is ~1 KiB of cold lines; the walk pays one to five cache misses
//! for each of its looks, ~1.9 us a span).
//!
//! The record says "a refresh of `[from, to)` of this copy finds nothing to take" (`Why::Skip`) when
//! - no page is held by the copy's ledger (`DIRTY`: an exact mirror, set and cleared under the ledger's own lock),
//! - no range is declared to shaders of a flight (`FLIGHT`: an exact mirror of `Shadow::pending`, under its lock),
//! - the copy is known write-watched (`UNWATCHED` clear), and
//! - a range that holds `[from, to)` was taken whole (the two `ranged` slots, copied here under a sequence number).
//!
//! The span must also be COVERED (`watch::covered`: every block of it published, clean and known by its guard bit, or an asking
//! that stands holds the range). For private memory the submission's asking notes what the title wrote, so the ledger knows;
//! for a section view the title's write only unpublishes the block, and it is a refresh's own asking that notes it: until
//! then the ledger is empty and only the coverage says the span has a write waiting (`Why::Open`). Stage 1 evaluates the
//! coverage for each span the record would skip (counted and timed apart); stage 2 asks it once for each run of the
//! asking (private memory) and takes the views' from a bit set where the fault happens (the page -> copies index told at
//! `unpublish`).
//!
//! Stage 1 changes no behaviour. With the switch on it keeps the records, and at each flush of a submission's
//! refreshes (`Batch::front_go`) says for each span what the record decides, and at each refresh that really takes
//! pages (`Shadow::copy_stale`) whether the record would have skipped it, which is a would-be miss: the walk found
//! something to take where the index says nothing is. With a record that says `Skip` the journal is also asked
//! (independently of the ledger) whether the copy is stale by its rule. The per-frame line says all of it.
//! Stage 2, acting on the records, comes only after the pilot shows 0 would-be misses (tasks/lane9.md).

use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
    fence,
};
use std::time::Instant;

/// No slot: the copy is not in the index (a copy in place, the switch off, or no slot left): it is always touched.
pub(crate) const NONE: u32 = u32::MAX;

/// The records: 65,536 copies at 64 bytes (4 MiB of address space, committed where a copy lives).
const CAP: usize = 1 << 16;
const WORDS: usize = CAP / 64;

/// The copy's ledger holds a page noted written since the copy took it (the ledger's mark sets it, its settle clears it).
pub(crate) const DIRTY: u32 = 1;
/// Ranges are declared to shaders of a flight not yet copied back (`Shadow::pending`).
pub(crate) const FLIGHT: u32 = 2;
/// The copy is not known to be write-watched (new, `rearm`, or no answer from the write watch).
pub(crate) const UNWATCHED: u32 = 4;

/// Whether the shadow runs (`VICTORY_DIRTY_LANE=1`; always in the library's tests).
pub(crate) fn on() -> bool {
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DIRTY_LANE").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
    })
}

/// One copy's record.
#[repr(align(64))]
struct Rec {
    flags: AtomicU32,
    /// Odd while `ranged` is being written (one writer at a time: the copy's lock).
    seq: AtomicU32,
    /// The two ranges taken whole, `(from, to)` each, `(0, 0)` for none.
    ranged: [AtomicUsize; 4],
    /// The flush a take of this copy was last counted in.
    took: AtomicU64,
}

impl Rec {
    const fn new() -> Rec {
        Rec {
            flags: AtomicU32::new(0),
            seq: AtomicU32::new(0),
            ranged: [const { AtomicUsize::new(0) }; 4],
            took: AtomicU64::new(0),
        }
    }
}

static RECS: [Rec; CAP] = [const { Rec::new() }; CAP];

struct Slots {
    free: Vec<u32>,
    next: u32,
}

static SLOTS: Mutex<Slots> = Mutex::new(Slots {
    free: Vec::new(),
    next: 0,
});

/// A record for a new copy (`Plane::register`): not known watched, nothing taken. `NONE` if the switch is off or the
/// records are all in use (the copy is then always touched).
pub(crate) fn alloc() -> u32 {
    if !on() {
        return NONE;
    }
    let slot = {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.free.pop() {
            slot
        } else if (slots.next as usize) < CAP {
            slots.next += 1;
            slots.next - 1
        } else {
            count(NO_SLOT, 1);
            return NONE;
        }
    };
    publish_ranged(slot, &[(0, 0, 0); 2]);
    let rec = &RECS[slot as usize];
    rec.took.store(0, Relaxed);
    rec.flags.store(UNWATCHED, SeqCst);
    slot
}

/// The copy is gone: its record is free for another.
pub(crate) fn free(slot: u32) {
    if (slot as usize) < CAP {
        RECS[slot as usize].flags.store(0, SeqCst);
        SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free
            .push(slot);
    }
}

/// Sets `bit` in the record of `slot`.
pub(crate) fn set(slot: u32, bit: u32) {
    if let Some(rec) = RECS.get(slot as usize) {
        rec.flags.fetch_or(bit, SeqCst);
    }
}

/// Clears `bit` in the record of `slot`.
pub(crate) fn clear(slot: u32, bit: u32) {
    if let Some(rec) = RECS.get(slot as usize) {
        rec.flags.fetch_and(!bit, SeqCst);
    }
}

/// The bits of the record of `slot` (0 for none).
pub(crate) fn flags(slot: u32) -> u32 {
    RECS.get(slot as usize)
        .map_or(0, |rec| rec.flags.load(SeqCst))
}

/// The two ranges a copy last took whole, as `Shadow::ranged` holds them (`(from, to, asking)`; asking 0: none). The
/// caller holds the copy's lock, which is the one writer.
pub(crate) fn publish_ranged(slot: u32, slots: &[(usize, usize, u64); 2]) {
    let Some(rec) = RECS.get(slot as usize) else {
        return;
    };
    let seq = rec.seq.load(Relaxed);
    rec.seq.store(seq.wrapping_add(1), Relaxed);
    fence(Release);
    for (i, &(from, to, asking)) in slots.iter().enumerate() {
        let (from, to) = if asking != 0 && to > from {
            (from, to)
        } else {
            (0, 0)
        };
        rec.ranged[2 * i].store(from, Relaxed);
        rec.ranged[2 * i + 1].store(to, Relaxed);
    }
    rec.seq.store(seq.wrapping_add(2), Release);
}

/// Whether one of the two ranges holds `[from, to)`; `None` if the record was being written for as long as we looked
/// (the caller takes that as "not covered": it touches the copy).
fn covers(rec: &Rec, from: usize, to: usize) -> Option<bool> {
    for _ in 0..4 {
        let before = rec.seq.load(Acquire);
        if before & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let r = [0usize, 1, 2, 3].map(|i| rec.ranged[i].load(Relaxed));
        fence(Acquire);
        if rec.seq.load(Relaxed) == before {
            let holds = |a: usize, b: usize| b > a && a <= from && to <= b;
            return Some(holds(r[0], r[1]) || holds(r[2], r[3]));
        }
    }
    None
}

/// What the index says of a refresh of one span of a copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    /// Nothing to take: the copy holds the span as of the asking.
    Skip = 0,
    /// The copy's ledger holds a page.
    Dirty = 1,
    /// A flight's declared range is on the copy.
    Flight = 2,
    /// The copy is not known to be write-watched.
    Unwatched = 3,
    /// No range that holds the span was taken whole (first touch, or a span the two slots have not held).
    Uncovered = 4,
    /// The record has nothing to take, but the submission's asking and the guards do not cover the span: a title write
    /// that no asking has found yet (a section view's block the title wrote is unpublished until a refresh's own asking
    /// notes it: for views the journal learns of a write when a REFRESH asks, not when the submission does).
    Open = 5,
    /// The copy has no record.
    NoSlot = 6,
}

/// [`decide`], and for what it says `Skip` to, whether the span is covered (`watch::covered`: every block of it published,
/// clean and known by its guard bit, or an asking that stands holds the range). A write the title made since is not in the
/// ledger until an asking notes it, so without the coverage the record would skip a span that has a write waiting.
pub(crate) fn decide_covered(slot: u32, from: usize, to: usize) -> Why {
    let why = decide(slot, from, to);
    if why != Why::Skip {
        return why;
    }
    let began = Instant::now();
    let covered = crate::watch::covered(from, to);
    count(COVER_CHECKS, 1);
    count(COVER_NS, began.elapsed().as_nanos() as u64);
    if covered { Why::Skip } else { Why::Open }
}

/// What the record of `slot` decides for `[from, to)`.
pub(crate) fn decide(slot: u32, from: usize, to: usize) -> Why {
    let Some(rec) = RECS.get(slot as usize) else {
        return Why::NoSlot;
    };
    let flags = rec.flags.load(SeqCst);
    if flags & UNWATCHED != 0 {
        return Why::Unwatched;
    }
    if flags & FLIGHT != 0 {
        return Why::Flight;
    }
    if flags & DIRTY != 0 {
        return Why::Dirty;
    }
    if !crate::watch::light() {
        return Why::Uncovered;
    }
    match covers(rec, from, to) {
        Some(true) => Why::Skip,
        _ => Why::Uncovered,
    }
}

const FLUSHES: usize = 0;
const SPANS: usize = 1;
const COPIES: usize = 2;
const COPIES_TOUCH: usize = 3;
/// 7 slots: spans by what the record said at the flush's start (the order of [`Why`]).
const SPANS_WHY: usize = 4;
const LEFT: usize = 11;
const LEFT_SKIP: usize = 12;
const FLUSH_NS: usize = 13;
const TAKES: usize = 14;
const TAKE_PAGES: usize = 15;
const TAKE_COPIES: usize = 16;
/// 7 slots: refreshes that took pages, by what the record said when the refresh began.
const TAKE_WHY: usize = 17;
const MISS_STALE: usize = 24;
const MISS_FIRST: usize = 25;
const MISS_JOURNAL: usize = 26;
const TAKE_NS: usize = 27;
const NO_SLOT: usize = 28;
const COVER_CHECKS: usize = 29;
const COVER_NS: usize = 30;
const N: usize = 31;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// The number of the flush the takes are counted in (a copy counts once for each).
static FLUSH_EPOCH: AtomicU64 = AtomicU64::new(1);

fn count(what: usize, n: u64) {
    STATS[what].fetch_add(n, Relaxed);
}

fn take(what: usize) -> u64 {
    STATS[what].swap(0, Relaxed)
}

fn total(what: usize) -> u64 {
    STATS[what].load(Relaxed)
}

/// The ids of the copies a would-be miss was found for (the first 256), for the tests.
static MISSED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn missed(id: u64, what: &str, from: usize, to: usize, why: Why, cause: &[u64; 4]) {
    {
        let mut ids = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        if ids.len() < 256 {
            ids.push(id);
        }
    }
    // (The first few say where; the line's counts say how many.)
    if total(MISS_STALE) + total(MISS_FIRST) + total(MISS_JOURNAL) <= 8 {
        tracing::warn!(
            "dirty lane: copy #{id} {from:#x}..{to:#x}: {what} (the index said {why:?}; pages taken by cause: never {}, landed {}, written {}, written and not in the ledger {})",
            cause[0],
            cause[1],
            cause[2],
            cause[3]
        );
    }
}

/// The ids of the copies a would-be miss was found for.
#[cfg(test)]
pub(crate) fn missed_ids() -> Vec<u64> {
    MISSED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

thread_local! {
    /// Two bits for each record: seen in this flush, and touched.
    static SEEN: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A submission's flush of refreshes begins (`Batch::front_go`, the spans before the walk's prune; the submission's asking is
/// made): what the index says of each span and of each copy. The notes of the asking are put in the ledgers first
/// (`pagedrive::drain`), as the walk's own looks do.
pub(crate) fn flush_begin(spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if !on() || spans.is_empty() {
        return;
    }
    let began = Instant::now();
    crate::pagedrive::drain();
    FLUSH_EPOCH.fetch_add(1, Relaxed);
    let (mut copies, mut touched, mut by) = (0u64, 0u64, [0u64; 7]);
    SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        seen.clear();
        seen.resize(2 * WORDS, 0);
        for (shadow, from, to) in spans {
            let slot = shadow.dirty_slot();
            let why = decide_covered(slot, *from, *to);
            by[why as usize] += 1;
            if (slot as usize) < CAP {
                let (word, bit) = (slot as usize / 64, 1u64 << (slot % 64));
                if seen[word] & bit == 0 {
                    seen[word] |= bit;
                    copies += 1;
                }
                if why != Why::Skip && seen[WORDS + word] & bit == 0 {
                    seen[WORDS + word] |= bit;
                    touched += 1;
                }
            } else {
                // (A copy with no record is touched; counted as a copy for each span, which is the most it can be.)
                copies += 1;
                touched += 1;
            }
        }
    });
    count(FLUSHES, 1);
    count(SPANS, spans.len() as u64);
    count(COPIES, copies);
    count(COPIES_TOUCH, touched);
    for (i, n) in by.into_iter().enumerate() {
        count(SPANS_WHY + i, n);
    }
    count(FLUSH_NS, began.elapsed().as_nanos() as u64);
}

/// The walk's prune is done: of the spans it left to be looked at and refreshed, those the index would have skipped.
pub(crate) fn flush_left(spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if !on() {
        return;
    }
    let began = Instant::now();
    let skipped = spans
        .iter()
        .filter(|(shadow, from, to)| decide_covered(shadow.dirty_slot(), *from, *to) == Why::Skip)
        .count();
    count(LEFT, spans.len() as u64);
    count(LEFT_SKIP, skipped as u64);
    count(FLUSH_NS, began.elapsed().as_nanos() as u64);
}

/// A refresh of `[from, to)` of a copy begins (`Shadow::copy_stale`, the copy's lock held): what the index says. `None` with
/// the switch off.
pub(crate) fn entry(slot: u32, from: usize, to: usize) -> Option<Why> {
    on().then(|| decide_covered(slot, from, to))
}

/// A refresh of `[from, to)` of the copy `id` is done. `why` is what [`entry`] said, `cause` the pages it took by cause
/// (never taken, landed lately, written, written and the ledger did not hold it) and `journal` whether the journal said
/// the copy was stale (by its own rule) when the index said `Skip`.
pub(crate) fn took(
    id: u64,
    slot: u32,
    range: (usize, usize),
    why: Option<Why>,
    cause: &[u64; 4],
    journal: bool,
) {
    let Some(why) = why else {
        return;
    };
    let began = Instant::now();
    if journal {
        count(MISS_JOURNAL, 1);
        missed(
            id,
            "the journal says the copy is stale and the index says nothing to take",
            range.0,
            range.1,
            why,
            cause,
        );
    }
    let pages: u64 = cause.iter().sum();
    if pages > 0 {
        count(TAKES, 1);
        count(TAKE_PAGES, pages);
        count(TAKE_WHY + why as usize, 1);
        if let Some(rec) = RECS.get(slot as usize) {
            let flush = FLUSH_EPOCH.load(Relaxed);
            if rec.took.swap(flush, Relaxed) != flush {
                count(TAKE_COPIES, 1);
            }
        }
        if why == Why::Skip {
            if cause[1] + cause[2] + cause[3] > 0 {
                count(MISS_STALE, 1);
                missed(
                    id,
                    "the walk took pages written since the copy took them where the index says nothing to take",
                    range.0,
                    range.1,
                    why,
                    cause,
                );
            } else {
                count(MISS_FIRST, 1);
                missed(
                    id,
                    "the walk took pages never taken where the index says nothing to take",
                    range.0,
                    range.1,
                    why,
                    cause,
                );
            }
        }
    }
    count(TAKE_NS, began.elapsed().as_nanos() as u64);
}

/// What the shadow has found since the start: (stale, first touch, by the journal). All three must stay 0.
pub(crate) fn missed_total() -> [u64; 3] {
    [MISS_STALE, MISS_FIRST, MISS_JOURNAL].map(total)
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    if !on() || cfg!(test) {
        return;
    }
    let per = |i: usize| take(i) as f64 / frames;
    let flushes = per(FLUSHES);
    let (spans, copies, touched) = (per(SPANS), per(COPIES), per(COPIES_TOUCH));
    let why = [0, 1, 2, 3, 4, 5, 6].map(|i| per(SPANS_WHY + i));
    let takes_why = [0, 1, 2, 3, 4, 5, 6].map(|i| per(TAKE_WHY + i));
    let (cover_checks, cover_ms) = (per(COVER_CHECKS), per(COVER_NS) / 1e6);
    let (left, left_skip) = (per(LEFT), per(LEFT_SKIP));
    let (takes, pages, take_copies) = (per(TAKES), per(TAKE_PAGES), per(TAKE_COPIES));
    let (flush_ms, take_ms) = (per(FLUSH_NS) / 1e6, per(TAKE_NS) / 1e6);
    let [stale, first, journal] = missed_total();
    let (live, free) = {
        let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        (slots.next as usize - slots.free.len(), slots.free.len())
    };
    if flushes == 0.0 && takes == 0.0 {
        return;
    }
    tracing::info!(
        "dirty lane, shadow (VICTORY_DIRTY_LANE=1), per frame: {flushes:.1} flushes of {spans:.0} spans in {copies:.0} copies (summed over flushes): \
         the index would touch {touched:.0} of the copies ({:.0} %); spans by what the index says: skip {:.0}, dirty {:.0}, flight {:.0}, unwatched {:.0}, \
         uncovered {:.0}, open (clean by the record, a write waits in the guards) {:.0}, no record {:.0}; {left:.0} spans left after the walk's prune, {left_skip:.0} of them the index would skip; \
         the walk took pages in {takes:.0} refreshes ({take_copies:.0} copies, {pages:.0} pages): by what the index said at their start skip {:.1}, dirty {:.1}, flight {:.1}, \
         unwatched {:.1}, uncovered {:.1}, open {:.1}, no record {:.1}; WOULD-BE MISSES so far (all must be 0): {stale} stale, {first} first touch, {journal} by the journal; \
         the index's own work {flush_ms:.3} ms in the flush hooks (of it {cover_checks:.0} coverage checks, {cover_ms:.3} ms: stage 2 asks it once for each run of the asking) and {take_ms:.3} ms in the take hooks (all threads); {live} records live, {free} free, {} copies without one",
        if copies > 0.0 {
            touched / copies * 100.0
        } else {
            0.0
        },
        why[0],
        why[1],
        why[2],
        why[3],
        why[4],
        why[5],
        why[6],
        takes_why[0],
        takes_why[1],
        takes_why[2],
        takes_why[3],
        takes_why[4],
        takes_why[5],
        takes_why[6],
        take(NO_SLOT),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pagedrive::{Ledger, Plane};
    use std::sync::Arc;

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// What the record says of a span goes by its bits first and by the ranges taken after, and a record that was
    /// freed and taken again starts new.
    #[test]
    fn a_record_decides_by_its_bits_then_by_the_ranges_taken() {
        let slot = alloc();
        assert_ne!(slot, NONE);
        assert_eq!(
            decide(slot, 100, 200),
            Why::Unwatched,
            "a new copy is not known watched"
        );
        clear(slot, UNWATCHED);
        assert_eq!(
            decide(slot, 100, 200),
            Why::Uncovered,
            "nothing taken whole yet"
        );
        publish_ranged(slot, &[(0, 0, 0), (50, 300, 7)]);
        assert_eq!(decide(slot, 100, 200), Why::Skip);
        assert_eq!(decide(slot, 50, 300), Why::Skip);
        assert_eq!(decide(slot, 49, 200), Why::Uncovered);
        assert_eq!(decide(slot, 100, 301), Why::Uncovered);
        // (A slot whose asking is 0 holds nothing, whatever its range says.)
        publish_ranged(slot, &[(0, 1000, 0), (0, 0, 0)]);
        assert_eq!(decide(slot, 100, 200), Why::Uncovered);
        publish_ranged(slot, &[(0, 1000, 3), (2000, 3000, 4)]);
        assert_eq!(decide(slot, 2500, 2600), Why::Skip);
        set(slot, DIRTY);
        assert_eq!(decide(slot, 2500, 2600), Why::Dirty);
        set(slot, FLIGHT);
        assert_eq!(decide(slot, 2500, 2600), Why::Flight);
        set(slot, UNWATCHED);
        assert_eq!(decide(slot, 2500, 2600), Why::Unwatched);
        assert_eq!(decide(NONE, 0, 1), Why::NoSlot);
        assert_eq!(decide_covered(NONE, 0, 1), Why::NoSlot);
        free(slot);
        let again = alloc();
        assert_eq!(flags(again), UNWATCHED);
        publish_ranged(again, &[(0, 0, 0); 2]);
        clear(again, UNWATCHED);
        assert_eq!(
            decide(again, 100, 200),
            Why::Uncovered,
            "the ranges of the copy before are forgotten"
        );
        free(again);
    }

    /// A reader never sees a pair of numbers that no state held: the writer alternates two states whose ranges are far
    /// apart, so a torn read would hold a span neither does.
    #[test]
    fn a_record_read_while_it_is_written_is_one_state_or_none() {
        let slot = alloc();
        clear(slot, UNWATCHED);
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut i = 0u64;
                while !stop.load(Relaxed) {
                    i += 1;
                    if i % 2 == 0 {
                        publish_ranged(slot, &[(0, 100, i), (500, 600, i)]);
                    } else {
                        publish_ranged(slot, &[(1000, 1100, i), (1500, 1600, i)]);
                    }
                }
            });
            let rec = &RECS[slot as usize];
            let mut seen = [0u64; 2];
            for _ in 0..2_000_000 {
                // A span that only a mix of the two states' halves would hold.
                for (from, to) in [(0, 1100), (0, 1600), (500, 1100), (100, 1000)] {
                    assert_ne!(
                        covers(rec, from, to),
                        Some(true),
                        "a torn read held {from}..{to}"
                    );
                }
                if covers(rec, 0, 100) == Some(true) {
                    seen[0] += 1;
                }
                if covers(rec, 1000, 1100) == Some(true) {
                    seen[1] += 1;
                }
            }
            stop.store(true, Relaxed);
            assert!(seen[0] + seen[1] > 0, "the reader saw a state: {seen:?}");
        });
        free(slot);
    }

    /// The model: copies of random page ranges (some big, which the index holds by range), pages shown at other
    /// addresses, writes noted and drained, refreshes that take a range (settle). At every step each copy's `DIRTY`
    /// bit is exactly "its ledger holds a page", and at the end every page the journal's rule calls stale is held.
    #[test]
    fn the_bit_of_a_copy_mirrors_its_ledger_through_notes_aliases_and_refreshes() {
        for round in 0..30u64 {
            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (round * 0x2545_F491);
            let plane = Plane::new();
            let alias = |p: usize| {
                if p < 8 {
                    vec![p + 8]
                } else if p < 16 {
                    vec![p - 8]
                } else {
                    Vec::new()
                }
            };
            let mut copies: Vec<(Arc<Ledger>, usize, usize, Vec<u64>, bool)> = Vec::new();
            let mut journal = std::collections::BTreeMap::<usize, u64>::new();
            let mut now = 0u64;
            let mut next_id = 1_000_000 + round * 100;
            for step in 0..500 {
                match random(&mut seed) % 8 {
                    0 | 1 => {
                        let first = random(&mut seed) % 20;
                        let big = random(&mut seed) % 6 == 0;
                        let end = first + 1 + random(&mut seed) % if big { 5000 } else { 12 };
                        let ledger = Ledger::new(first, end, next_id);
                        next_id += 1;
                        plane.register(&ledger);
                        assert_ne!(ledger.slot(), NONE, "a registered copy has a record");
                        assert_eq!(flags(ledger.slot()), UNWATCHED);
                        clear(ledger.slot(), UNWATCHED);
                        copies.push((ledger, first, end, vec![0; end - first], true));
                    }
                    2 => {
                        if let Some(c) =
                            copies.iter_mut().filter(|c| c.4).nth(random(&mut seed) % 3)
                        {
                            plane.retire(&c.0);
                            c.4 = false;
                            assert_eq!(c.0.slot(), NONE, "a retired copy lets its record go");
                        }
                    }
                    3..=5 => {
                        now += 1;
                        for _ in 0..1 + random(&mut seed) % 4 {
                            let page = random(&mut seed) % 20;
                            journal.insert(page, now);
                            plane.note(page, now, &alias);
                            for other in alias(page) {
                                journal.insert(other, now);
                            }
                        }
                        if random(&mut seed) % 2 == 0 {
                            plane.drain(&alias);
                        }
                    }
                    _ => {
                        let live: Vec<usize> = (0..copies.len()).filter(|&i| copies[i].4).collect();
                        if live.is_empty() {
                            continue;
                        }
                        let c = &mut copies[live[random(&mut seed) % live.len()]];
                        let from = c.1 + random(&mut seed) % (c.2 - c.1);
                        let to = (from + 1 + random(&mut seed) % 8).min(c.2);
                        now += 1;
                        plane.drain(&alias);
                        let taken: Vec<(usize, u64)> = (from..to).map(|p| (p, now)).collect();
                        for p in from..to {
                            c.3[p - c.1] = now;
                        }
                        c.0.settle(&taken);
                    }
                }
                for c in copies.iter().filter(|c| c.4) {
                    assert!(
                        c.0.flag_consistent(),
                        "round {round} step {step}: the bit and the ledger of copy {} disagree",
                        c.0.id()
                    );
                }
            }
            plane.drain(&alias);
            for c in copies.iter().filter(|c| c.4) {
                assert!(c.0.flag_consistent());
                for page in c.1..c.2 {
                    let stale = c.3[page - c.1] != 0
                        && journal.get(&page).is_some_and(|&w| w > c.3[page - c.1]);
                    if stale {
                        assert_ne!(
                            flags(c.0.slot()) & DIRTY,
                            0,
                            "round {round}: page {page} is stale by the journal and the copy is not marked"
                        );
                    }
                }
            }
            for c in copies.iter().filter(|c| c.4) {
                plane.retire(&c.0);
            }
        }
    }

    /// Writers noting pages, a thread draining and threads settling the same copies at once: after they stop and the
    /// notes are applied, the bit is the ledger's, and at no time does a copy that holds a page for longer than the
    /// notes take to be applied show the bit clear: checked by the ledger's own lock.
    #[test]
    fn the_bit_of_a_copy_mirrors_its_ledger_with_noters_drainers_and_settlers_at_once() {
        let plane = Arc::new(Plane::new());
        let ledgers: Vec<Arc<Ledger>> = (0..6)
            .map(|i| Ledger::new(i * 3, i * 3 + 20 + i, 2_000_000 + i as u64))
            .collect();
        ledgers.iter().for_each(|l| plane.register(l));
        let stop = std::sync::atomic::AtomicBool::new(false);
        let clock = AtomicU64::new(1);
        let alias = |p: usize| {
            if p % 5 == 0 {
                vec![p + 1, p + 2]
            } else {
                Vec::new()
            }
        };
        std::thread::scope(|s| {
            for t in 0..2u64 {
                let (plane, stop, clock) = (&plane, &stop, &clock);
                s.spawn(move || {
                    let mut seed = 0x1234_5678_9abc_def1u64 ^ (t * 0x1111_1111);
                    while !stop.load(Relaxed) {
                        let page = random(&mut seed) % 30;
                        let now = clock.fetch_add(1, Relaxed);
                        plane.note(page, now, &alias);
                    }
                });
            }
            for t in 0..2u64 {
                let (plane, stop) = (&plane, &stop);
                s.spawn(move || {
                    let mut seed = 0xdead_beef_0000_0001u64 ^ (t * 77);
                    while !stop.load(Relaxed) {
                        if random(&mut seed) % 4 == 0 {
                            plane.drain(&alias);
                        }
                        std::hint::spin_loop();
                    }
                });
            }
            for t in 0..2u64 {
                let (ledgers, stop, clock, plane) = (&ledgers, &stop, &clock, &plane);
                s.spawn(move || {
                    let mut seed = 0x0f0f_0f0f_1234_0001u64 ^ (t * 991);
                    while !stop.load(Relaxed) {
                        let l = &ledgers[random(&mut seed) % ledgers.len()];
                        plane.drain(&alias);
                        let from = l.first_page() + random(&mut seed) % 20;
                        let taken: Vec<(usize, u64)> = (from..from + 1 + random(&mut seed) % 5)
                            .map(|p| (p, clock.load(Relaxed)))
                            .collect();
                        l.settle(&taken);
                        assert!(
                            l.flag_consistent(),
                            "the bit and the ledger of copy {} disagree",
                            l.id()
                        );
                    }
                });
            }
            let began = Instant::now();
            while began.elapsed() < std::time::Duration::from_millis(1500) {
                for l in &ledgers {
                    assert!(l.flag_consistent());
                }
                std::thread::yield_now();
            }
            stop.store(true, Relaxed);
        });
        plane.drain(&alias);
        for l in &ledgers {
            assert!(l.flag_consistent());
            assert_eq!(flags(l.slot()) & DIRTY != 0, l.len() > 0);
        }
        for l in &ledgers {
            plane.retire(l);
        }
    }
}

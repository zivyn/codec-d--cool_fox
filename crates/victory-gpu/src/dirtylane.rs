//! LANE9: the lane driven by the pages the title wrote. Stage 1: SHADOW (`VICTORY_DIRTY_LANE=1`, off by default). Stage 2:
//! ACTING (`VICTORY_DIRTY_LANE=2`, or `=1` with `VICTORY_DIRTY_LANE_ACT` turned on in the A/B), see [`Act`]. Stage 3 (LANE10):
//! the decision by copy number before the spans are built (`VICTORY_DIRTY_LANE=3`, or `=1` with `VICTORY_DIRTY_LANE_ACT3`; needs
//! `VICTORY_ONE_PASS`), see [`Lane3`].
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
//!
//! STAGE 2 (`Act`, in `Batch::front_go` and `Batch::refresh_front_pass`): the spans of a submission's front flush whose
//! record says `Skip` and that are covered are left out of the flush (they stay in what is "refreshed ahead", so the steps
//! that name them do not refresh them again: the same as the walk's own prune leaves them). The obligations:
//! - coverage is read from ONE table of the asking runs made at the start of the flush ([`crate::watch::Coverage`]: one
//!   look at the journal, then a bisection for each span), not by a look at the journal for each span;
//! - a span that a title copy of the same submission writes (`Step::Copy`, a copy at its place) is never skipped
//!   ([`Written`]), whatever the record says;
//! - a span whose coverage is open (a section view's block the title wrote, not yet noted: `Why::Open`) is always walked.
//!   The design's push fact (the guard fault marking the copies) is NOT built: it would only save the read of the blocks'
//!   bits for the copies that are dirty anyway, and every span that is not `Open` is safe by `published`;
//! - the safety net: every `VICTORY_DIRTY_LANE_AUDIT`th flush (64; 0: never) does not leave anything out and the walk's own
//!   takes are checked as in the shadow (`took`): a take where the record said `Skip` is a would-be miss, which WARNs and
//!   puts the process back to the shadow (`=1`) for the rest of its life.
//!
//! STAGE 3 (LANE10, `Pass::front_spans` in `host/onepass.rs`, with `VICTORY_ONE_PASS`): stage 2 decides after the spans are built,
//! and the building of ~5,400 spans a frame (the walk over the ~19,000 records, the counting sort by copy, the sorts and joins,
//! the `Arc` clones, the ahead table) is what the `ahead` phase costs. Here the decision is made BY COPY NUMBER while the
//! records of the lists are gone through, from what the dense records say, with no look at the copy (its slot is kept with
//! the list's summary): a copy whose record is clean (no ledger page, no flight, known watched), that no list gives to shaders,
//! and each of whose refreshes lies in a range it took whole, is covered by the asking runs (or the guards, for views) and is
//! not written by a title copy of the submission, is LEFT OUT whole: none of its records is sorted, joined or made a span, and
//! what is ahead for it is one range, the hull of its refreshes (`Pass::skipped`). Every obligation of stage 2 is kept (coverage from
//! the one table of the asking runs, the title copies, `Open` always walked, the audit) and the audit is stronger: in an audited
//! flush the copies that would have been left out are marked ([`WOULD`]) and a take of pages the ledger did not hold by any of
//! them (a page written since the copy took it) is a would-be miss whatever the span it was taken in.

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

/// The mode the variable asks for: 0 off, 1 shadow, 2 acting, 3 acting by copy number (needs `VICTORY_ONE_PASS`).
fn env_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_DIRTY_LANE") {
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "2" => 2,
            "3" => 3,
            _ => 1,
        },
        Err(_) => 0,
    })
}

/// Whether the records are kept (`VICTORY_DIRTY_LANE=1`, `2` or `3`; always in the library's tests).
pub(crate) fn on() -> bool {
    cfg!(test) || env_mode() > 0
}

/// The process is back to the shadow: the audit found a span the index skipped that the walk took.
#[cfg(not(test))]
static FELL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// A test's own: whether the thread acts (`force_acting`), the audit's period, and whether it fell back.
    static TEST: std::cell::Cell<(bool, Option<u64>, bool)> = const { std::cell::Cell::new((false, None, false)) };
}

#[cfg(test)]
thread_local! {
    /// A test's own: whether the acting lane decides by copy number (stage 3, through the pass).
    static TEST3: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A test's acting mode for its thread only: `Some(every)` acts with the audit on every `every`th flush (0: never). Stage 3 is
/// off again ([`force_stage3`] turns it on after).
#[cfg(test)]
pub(crate) fn force_acting(every: Option<u64>) {
    TEST.with(|t| t.set((every.is_some(), every, false)));
    TEST3.with(|t| t.set(false));
}

/// A test's stage 3 for its thread only (the lane must be acting: [`force_acting`] first).
#[cfg(test)]
pub(crate) fn force_stage3() {
    TEST3.with(|t| t.set(true));
}

/// Whether the lane acts on the records (stage 2): `VICTORY_DIRTY_LANE=2`, or `=1` with `VICTORY_DIRTY_LANE_ACT` on (live
/// in the A/B, diagnostics builds), and the audit has not put the process back to the shadow.
pub(crate) fn acting() -> bool {
    #[cfg(test)]
    {
        TEST.with(|t| t.get().0 && !t.get().2)
    }
    #[cfg(not(test))]
    {
        let mode = env_mode();
        mode > 0
            && !FELL.load(Relaxed)
            && (mode >= 2
                || crate::ab::live_flag!("VICTORY_DIRTY_LANE_ACT")
                || crate::ab::live_flag!("VICTORY_DIRTY_LANE_ACT3"))
    }
}

/// Whether the acting lane decides by copy number before the spans are built (stage 3: `VICTORY_DIRTY_LANE=3`, or `=1` with
/// `VICTORY_DIRTY_LANE_ACT3` on in the A/B). It is used where the submission has a pass over its steps (`VICTORY_ONE_PASS`);
/// elsewhere the lane acts as stage 2.
pub(crate) fn stage3() -> bool {
    #[cfg(test)]
    {
        TEST3.with(|t| t.get()) && acting()
    }
    #[cfg(not(test))]
    {
        acting()
            && match env_mode() {
                3 => true,
                1 => crate::ab::live_flag!("VICTORY_DIRTY_LANE_ACT3"),
                _ => false,
            }
    }
}

/// `VICTORY_DIRTY_LANE=3` asked for and the submission has no pass over its steps (`VICTORY_ONE_PASS` off, or
/// `VICTORY_LEAN_STEPS` off): the lane acts as stage 2 there; says so once.
pub(crate) fn no_pass() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if stage3() && !SAID.swap(true, Relaxed) {
        tracing::warn!(
            "dirty lane: VICTORY_DIRTY_LANE=3 needs VICTORY_ONE_PASS=1 (with VICTORY_LEAN_STEPS): a submission without a pass over its steps acts as stage 2"
        );
    }
}

/// Every how many flushes the audit runs (`VICTORY_DIRTY_LANE_AUDIT`, 64; 0: never).
fn audit_every() -> u64 {
    #[cfg(test)]
    {
        TEST.with(|t| t.get().1).unwrap_or(64)
    }
    #[cfg(not(test))]
    {
        static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *EVERY.get_or_init(|| {
            std::env::var("VICTORY_DIRTY_LANE_AUDIT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(64)
        })
    }
}

/// The audit puts the process back to the shadow: says so once.
fn fall_back(what: &str) {
    #[cfg(test)]
    let first = TEST.with(|t| {
        let (acting, every, fell) = t.get();
        t.set((acting, every, true));
        !fell
    });
    #[cfg(not(test))]
    let first = !FELL.swap(true, Relaxed);
    if first {
        count(FALLBACKS, 1);
        tracing::warn!(
            "dirty lane: the audit found {what}: back to the shadow (VICTORY_DIRTY_LANE=1) for the rest of the process; the spans the index left out since the last audited flush may have been stale"
        );
    }
}

/// How many audited flushes are under way (their takes are checked as in the shadow).
static AUDITING: AtomicU32 = AtomicU32::new(0);

/// Whether the walk's takes are checked against the records: the shadow, or an audited flush.
fn watching() -> bool {
    on() && (!acting() || AUDITING.load(Relaxed) > 0)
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
    /// DLANE1: which buckets of the copy's pages its ledger holds a page in (a bit each, see [`geometry`]). Exact: set by
    /// `Ledger::mark` before `DIRTY`, and rewritten by `Ledger::settle`, both under the ledger's lock.
    held: AtomicU64,
    /// DLANE1: where the buckets lie, `first page << 8 | GEOM_SET | shift`; 0: the record has none (the copy is dirty as a whole).
    geom: AtomicU64,
}

impl Rec {
    const fn new() -> Rec {
        Rec {
            flags: AtomicU32::new(0),
            seq: AtomicU32::new(0),
            ranged: [const { AtomicUsize::new(0) }; 4],
            took: AtomicU64::new(0),
            held: AtomicU64::new(0),
            geom: AtomicU64::new(0),
        }
    }
}

/// The geometry word has a geometry.
const GEOM_SET: u64 = 0x80;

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
    rec.held.store(0, SeqCst);
    rec.geom.store(0, SeqCst);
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

/// DLANE1: the bucket of page `page` of a copy that covers `first..` with `shift`: 64 buckets at most, each `1 << shift` pages (a copy of
/// up to 64 pages, 4 MiB, has one bucket for each page: exact).
pub(crate) fn bucket_of(first: usize, shift: u32, page: usize) -> usize {
    (page - first) >> shift
}

/// DLANE1: the shift that fits the pages `first..end` of a copy in 64 buckets.
pub(crate) fn shift_for(first: usize, end: usize) -> u32 {
    let last = end.saturating_sub(first).saturating_sub(1);
    let mut shift = 0;
    while last >> shift >= 64 {
        shift += 1;
    }
    shift
}

/// DLANE1: the copy's record knows where the buckets of its ledger lie (`Plane::register`, before a note can reach the ledger).
pub(crate) fn geometry(slot: u32, first: usize, shift: u32) {
    if let Some(rec) = RECS.get(slot as usize) {
        rec.held.store(0, SeqCst);
        rec.geom
            .store((first as u64) << 8 | GEOM_SET | u64::from(shift), SeqCst);
    }
}

/// DLANE1: the ledger of `slot` holds a page in bucket `b` now (under the ledger's lock, before `DIRTY` is set).
pub(crate) fn held_set(slot: u32, b: usize) {
    if let Some(rec) = RECS.get(slot as usize) {
        rec.held.fetch_or(1 << b, SeqCst);
    }
}

/// DLANE1: the ledger of `slot` holds no page in bucket `b` any more (under the ledger's lock).
pub(crate) fn held_clear(slot: u32, b: usize) {
    if let Some(rec) = RECS.get(slot as usize) {
        rec.held.fetch_and(!(1 << b), SeqCst);
    }
}

/// The buckets of the record of `slot` that hold a page (tests).
#[cfg(test)]
pub(crate) fn held(slot: u32) -> u64 {
    RECS.get(slot as usize)
        .map_or(0, |rec| rec.held.load(SeqCst))
}

/// Whether the record says the ledger holds no page of `[from, to)`: the buckets the span touches (of the pages the refresh of it
/// covers, `from / PAGE .. to.div_ceil(PAGE)`, as the ledger's own listing) are all empty. A bucket holds `1 << shift` pages, so a
/// span can be called busy for a page next to it, never clean with a page in it. `false` for a record with no geometry.
fn clean_in(rec: &Rec, from: usize, to: usize) -> bool {
    let geom = rec.geom.load(SeqCst);
    if geom & GEOM_SET == 0 {
        return false;
    }
    let (first, shift) = ((geom >> 8) as usize, (geom & 0x3f) as u32);
    let page = crate::watch::PAGE;
    let (lo, hi) = (from / page, to.div_ceil(page));
    if hi <= lo || hi <= first {
        return true;
    }
    let lo = lo.max(first);
    let (b0, b1) = (
        bucket_of(first, shift, lo),
        bucket_of(first, shift, hi - 1).min(63),
    );
    if b0 > 63 {
        return true;
    }
    let bits = if b1 - b0 >= 63 {
        u64::MAX
    } else {
        ((1u64 << (b1 - b0 + 1)) - 1) << b0
    };
    rec.held.load(SeqCst) & bits == 0
}

#[cfg(test)]
thread_local! {
    /// A test's own: whether the lane uses the held-pages mask on this thread.
    static MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A test's mask for its thread only (`None`: off again).
#[cfg(test)]
pub(crate) fn force_mask(on: Option<bool>) {
    MASK.with(|m| m.set(on.unwrap_or(false)));
}

/// Whether the lane reads the pages a dirty copy's ledger holds from its record (`VICTORY_DIRTY_MASK`, off by default, live in the A/B):
/// a copy whose ledger holds pages is not dirty as a whole, but in the buckets of pages that it holds, and a span or a copy's
/// refreshes in clean buckets are left out as of a clean copy. The record keeps the mask in both arms (it costs a count a note), so
/// the switch may be flipped at any instant.
pub(crate) fn mask_on() -> bool {
    #[cfg(test)]
    {
        MASK.with(|m| m.get())
    }
    #[cfg(not(test))]
    {
        crate::ab::live_flag!("VICTORY_DIRTY_MASK")
    }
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
    decide_masked(slot, from, to).0
}

/// How the mask of the held pages (DLANE1) took part in a decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Masked {
    /// It did not: the copy is clean, or something else decided.
    No,
    /// The copy is dirty, the mask is on and says the span holds no page of its ledger: it is decided as a clean copy's.
    Cleared,
    /// The same with the mask off: the span is called dirty, and the mask says it would not be.
    Would,
}

/// [`decide`], and whether the mask of the held pages took part.
pub(crate) fn decide_masked(slot: u32, from: usize, to: usize) -> (Why, Masked) {
    let Some(rec) = RECS.get(slot as usize) else {
        return (Why::NoSlot, Masked::No);
    };
    let flags = rec.flags.load(SeqCst);
    if flags & UNWATCHED != 0 {
        return (Why::Unwatched, Masked::No);
    }
    if flags & FLIGHT != 0 {
        return (Why::Flight, Masked::No);
    }
    let mut masked = Masked::No;
    if flags & DIRTY != 0 {
        if clean_in(rec, from, to) {
            if !mask_on() {
                return (Why::Dirty, Masked::Would);
            }
            masked = Masked::Cleared;
        } else {
            return (Why::Dirty, Masked::No);
        }
    }
    if !crate::watch::light() {
        return (Why::Uncovered, Masked::No);
    }
    match covers(rec, from, to) {
        Some(true) => (Why::Skip, masked),
        _ => (Why::Uncovered, Masked::No),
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
// (Stage 2.)
const ACT_FLUSHES: usize = 31;
const ACT_SPANS: usize = 32;
const ACT_SKIPPED: usize = 33;
/// 7 slots: the spans of acting flushes by what the record said (the order of [`Why`]); a span a title copy writes that the
/// record would have skipped is counted in `ACT_WRITTEN` besides.
const ACT_WHY: usize = 34;
const ACT_WRITTEN: usize = 41;
const ACT_NS: usize = 42;
const AUDITS: usize = 43;
const AUDIT_SKIPS: usize = 44;
const FALLBACKS: usize = 45;
const ACT_RUNS: usize = 46;
// (Stage 3.)
/// Copies the refreshes of the lists named, that stage 3 decided on.
const S3_COPIES: usize = 47;
/// Copies left out whole, and the refreshes (records) of them.
const S3_LEFT: usize = 48;
const S3_REFS: usize = 49;
/// 8 slots: the copies kept, by the first reason ([`Rej`]).
const S3_REJ: usize = 50;
/// Copies an audited flush would have left out.
const S3_WOULD: usize = 58;
/// `VICTORY_REFRESH_CHECK`: refs of left out copies looked at, and found written since the copy took them.
const S3_CHECKED: usize = 59;
const S3_STALE: usize = 60;
/// Refreshes of copies left out whose pages were written after the copy took them by an asking made after the decision (the
/// next submission's, not counted stale).
const S3_NEWER: usize = 61;
// (DLANE1.)
/// Spans left out of a dirty copy because the mask of its held pages says the span holds none, and those the mask would have left out
/// with the switch off.
const MASK_SPANS: usize = 62;
const MASK_WOULD: usize = 63;
/// Refreshes of a dirty copy that stage 3 held by the mask.
const MASK_REFS: usize = 64;
const N: usize = 65;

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
        // (A test that asks "my copies are not among them" is vacuous once the list is full: its cap is far out of reach.)
        let cap = if cfg!(test) { 1_000_000 } else { 256 };
        if ids.len() < cap {
            ids.push(id);
        }
    }
    if acting() {
        fall_back(&format!(
            "copy #{id} {from:#x}..{to:#x}: {what} (the index said {why:?})"
        ));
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
/// the switch off, and when the lane acts, outside the audited flushes.
pub(crate) fn entry(slot: u32, from: usize, to: usize) -> Option<Why> {
    watching().then(|| {
        // The notes this refresh's own asking made (a section view: `writes_with` -> `writes` notes the blocks the title wrote,
        // right before this) are queued, not yet in the ledgers, and the record is the ledger's. The driven modes drain before
        // the walk (`pagedrive::written`); the old walk (mode 0, `VICTORY_PAGE_REFRESH=0`, or the A/B arm of it) does not, and
        // the record then said `Skip` for a copy whose page the walk takes at once (LANE11).
        crate::pagedrive::drain();
        decide_covered(slot, from, to)
    })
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
        } else if pages > 0
            && why == Why::Uncovered
            && cause[1] + cause[2] + cause[3] > 0
            && would_has(slot)
        {
            // (Stage 3's audit: a copy it would have left out whole, whose record does not hold the whole span the walk took (the
            // gap between its refreshes), and the walk took pages written since the copy took them: the ledger lost them.
            // Not for `Dirty`/`Flight`/`Unwatched`, which a note made since the decision explains, nor `Open`, a title write of a
            // view since.)
            count(MISS_STALE, 1);
            missed(
                id,
                "the audited flush would have left this copy out whole and the walk took pages written since the copy took them",
                range.0,
                range.1,
                why,
                cause,
            );
        }
    }
    count(TAKE_NS, began.elapsed().as_nanos() as u64);
}

/// The copies an audited flush of stage 3 would have left out whole, by record (a bit each).
static WOULD: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];

fn would_set(slot: u32) {
    if (slot as usize) < CAP {
        WOULD[slot as usize / 64].fetch_or(1 << (slot % 64), Relaxed);
    }
}

fn would_has(slot: u32) -> bool {
    (slot as usize) < CAP && WOULD[slot as usize / 64].load(Relaxed) & (1 << (slot % 64)) != 0
}

fn would_clear() {
    for word in &WOULD {
        word.store(0, Relaxed);
    }
}

/// Why stage 3 kept a copy (index into `S3_REJ`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Rej {
    /// The submission gives the copy to shaders (a `GpuWrite` in a list).
    Given = 0,
    /// The copy has no record.
    NoSlot = 1,
    Unwatched = 2,
    Flight = 3,
    Dirty = 4,
    /// A refresh of the copy lies outside what the record says it took whole.
    NotHeld = 5,
    /// A refresh of the copy shares a page with what a title copy of the submission writes.
    Written = 6,
    /// A refresh of the copy is not covered by the asking runs or the guards.
    Open = 7,
}

/// What the decision by copy number asks of the lane (stage 3, `Pass::front_spans`): for each copy the lists' refreshes name,
/// whether it is a candidate (its record's bits), for each of its refreshes whether the record holds it, covered and not
/// written, and at the end whether the copy is left out whole. The pass knows the copy by its record's slot, kept with the list's
/// summary: no look at the copy itself.
pub(crate) trait Lane3 {
    /// The first refresh of a copy is met. `given`: a list of the submission gives the copy to shaders. `false`: all of the copy's
    /// refreshes are built into spans, as without the lane.
    fn candidate(&mut self, slot: u32, given: bool) -> bool;
    /// A refresh `[from, to)` (not empty) of a candidate: held by what the record says it took whole, not written by a title copy
    /// of the submission, covered. `false`: the copy is a candidate no more.
    fn holds(&mut self, slot: u32, from: usize, to: usize) -> bool;
    /// DLANE1: before [`Lane3::leave_out`]: the hull of the candidate's refreshes `[from, to)` (the gaps between them are what is
    /// ahead for the copy as well) holds nothing the copy lacks. `true` unless the copy is dirty and the mask says a page is held there.
    fn hull_clean(&mut self, _slot: u32, _from: usize, _to: usize) -> bool {
        true
    }
    /// All `refs` refreshes of the candidate hold: is it left out? (`false` in an audited flush, which leaves nothing out.)
    fn leave_out(&mut self, slot: u32, refs: usize) -> bool;
    /// Whether the refreshes of the copies left out are wanted by the caller (`VICTORY_REFRESH_CHECK`).
    fn wants_refs(&self) -> bool {
        false
    }
}

/// The title memory a submission's steps write (`Step::Copy`, a copy at its place), as page ranges, sorted and joined: a span
/// that touches one is never left out by the records, whatever they say (our own write is noted only if an asking stands,
/// `watch::wrote`, and the steps that follow the write forget what was refreshed ahead).
#[derive(Default)]
pub(crate) struct Written(Vec<(usize, usize)>);

impl Written {
    /// `raw`: the ranges `(from, to)` in title addresses, in any order.
    pub(crate) fn new(raw: &[(usize, usize)]) -> Written {
        let page = crate::watch::PAGE;
        let mut ranges: Vec<(usize, usize)> = raw
            .iter()
            .copied()
            .filter(|r| r.0 < r.1)
            .map(|(from, to)| (from / page * page, to.div_ceil(page) * page))
            .collect();
        ranges.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (from, to) in ranges {
            match joined.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => joined.push((from, to)),
            }
        }
        Written(joined)
    }

    /// Whether `[from, to)` shares a page with what is written.
    pub(crate) fn overlaps(&self, from: usize, to: usize) -> bool {
        let at = self.0.partition_point(|r| r.1 <= from);
        self.0.get(at).is_some_and(|r| r.0 < to)
    }
}

/// What one flush of a submission's refreshes does with the records when the lane acts (stage 2). Made at the start of the
/// flush ([`Act::begin`]: the notes of the asking are put in the ledgers, the table of the asking runs is made, the audit is
/// decided); it says span by span whether the flush may leave it out ([`Act::skips`]), and counts what it did when dropped.
pub(crate) struct Act {
    audit: bool,
    written: Written,
    cover: crate::watch::Coverage,
    by: [u64; 7],
    kept_written: u64,
    spans: u64,
    skipped: u64,
    ns: u64,
    /// The caller has left the skipped spans out already (`Batch::refresh_front_pass`, before it held the copies).
    pub(crate) filtered: bool,
    /// Stage 3: the flush decides by copy number ([`Lane3`]).
    stage3: bool,
    /// `VICTORY_REFRESH_CHECK`: the refs of the copies left out are looked at after the flush.
    checking: bool,
    /// The asking whose notes the decisions of this flush had in the ledgers ([`crate::watch::asking_bound`], read before the
    /// drain): what the journal says was written by an asking after it is for the next submission (DIRTY3).
    bound: u64,
    /// Copies decided, copies left out, their refs, the audit's would-be, the kept by [`Rej`].
    s3: [u64; 12],
    /// DLANE1: spans of dirty copies the mask cleared (and those it would have with the switch off), refreshes stage 3 held by it.
    masked: [u64; 3],
}

impl Act {
    /// The flush of a submission begins and the lane acts: `None` otherwise. `written`: the title memory the submission's
    /// steps write (`(from, to)`, any order).
    pub(crate) fn begin(written: &[(usize, usize)]) -> Option<Act> {
        if !acting() {
            return None;
        }
        let began = Instant::now();
        // DIRTY3, in this order: the bound (every note numbered up to it is queued for the ledgers), the table of the asking runs
        // that stand (the notes of every asking it holds are queued: an asking publishes its runs after it noted what it found),
        // then the drain. With the drain first, an asking made between it and the table had its runs in the table and its notes
        // not in the ledgers, and a span only it covered was left out on a ledger that did not know what it found.
        let bound = crate::watch::asking_bound();
        let mut cover = crate::watch::Coverage::default();
        cover.take();
        // (The notes of the asking are in the ledgers when this returns, as the walk's own looks need.)
        crate::pagedrive::drain();
        static FLUSHES_SEEN: AtomicU64 = AtomicU64::new(0);
        let every = audit_every();
        let audit = every > 0 && FLUSHES_SEEN.fetch_add(1, Relaxed) % every == 0;
        if audit {
            AUDITING.fetch_add(1, SeqCst);
        }
        count(ACT_RUNS, cover.len() as u64);
        // (A title copy into a section view writes the pages other views show at their own addresses too.)
        let written = if written.is_empty() {
            Written::default()
        } else {
            let mut all = written.to_vec();
            for &(from, to) in written.iter().filter(|r| r.0 < r.1) {
                all.extend(crate::watch::shown_elsewhere_pages(from, to - from));
            }
            Written::new(&all)
        };
        Some(Act {
            audit,
            written,
            cover,
            by: [0; 7],
            kept_written: 0,
            spans: 0,
            skipped: 0,
            ns: began.elapsed().as_nanos() as u64,
            filtered: false,
            stage3: stage3(),
            checking: false,
            bound,
            s3: [0; 12],
            masked: [0; 3],
        })
    }

    /// The asking the flush's decisions are made as of (see the field).
    pub(crate) fn bound(&self) -> u64 {
        self.bound
    }

    /// Whether this flush decides by copy number (stage 3).
    pub(crate) fn stage3(&self) -> bool {
        self.stage3
    }

    /// The refs of the copies left out are wanted (`VICTORY_REFRESH_CHECK`).
    pub(crate) fn check_refs(&mut self, on: bool) {
        self.checking = on;
    }

    fn keep(&mut self, why: Rej) -> bool {
        self.s3[4 + why as usize] += 1;
        false
    }

    /// Whether the flush leaves out the span `[from, to)` of the copy whose record is `slot`: the record says nothing is to be
    /// taken, no title copy of the submission writes the span, and the asking runs (or the guards, for views) cover it. In an
    /// audited flush nothing is left out (it is counted as the flush that would have).
    pub(crate) fn skips(&mut self, slot: u32, from: usize, to: usize) -> bool {
        self.spans += 1;
        let (mut why, masked) = decide_masked(slot, from, to);
        self.masked[1] += u64::from(masked == Masked::Would);
        if why == Why::Skip {
            if self.written.overlaps(from, to) {
                self.kept_written += 1;
                self.by[Why::Open as usize] += 1;
                return false;
            }
            if !self.cover.covers(from, to) {
                why = Why::Open;
            }
        }
        self.by[why as usize] += 1;
        if why != Why::Skip {
            return false;
        }
        self.skipped += 1;
        self.masked[0] += u64::from(masked == Masked::Cleared);
        !self.audit
    }

    /// Leaves out of `spans` what [`Act::skips`] says.
    pub(crate) fn retain(
        &mut self,
        spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ) {
        let began = Instant::now();
        spans.retain(|(shadow, from, to)| !self.skips(shadow.dirty_slot(), *from, *to));
        self.ns += began.elapsed().as_nanos() as u64;
    }

    /// Adds the time of work done on the flush's behalf outside [`Act::retain`].
    pub(crate) fn timed(&mut self, began: Instant) {
        self.ns += began.elapsed().as_nanos() as u64;
    }

    /// Whether this flush is the audit's (tests).
    #[cfg(test)]
    pub(crate) fn audited(&self) -> bool {
        self.audit
    }
}

impl Lane3 for Act {
    fn candidate(&mut self, slot: u32, given: bool) -> bool {
        self.s3[0] += 1;
        if given {
            return self.keep(Rej::Given);
        }
        let Some(rec) = RECS.get(slot as usize) else {
            return self.keep(Rej::NoSlot);
        };
        let flags = rec.flags.load(SeqCst);
        if flags & UNWATCHED != 0 {
            return self.keep(Rej::Unwatched);
        }
        if flags & FLIGHT != 0 {
            return self.keep(Rej::Flight);
        }
        // (DLANE1: a dirty copy is a candidate when the mask is on and its record knows where the pages of the ledger lie: each
        // of its refreshes, and the hull of them, is then looked at against them.)
        if flags & DIRTY != 0 && !(mask_on() && rec.geom.load(SeqCst) & GEOM_SET != 0) {
            return self.keep(Rej::Dirty);
        }
        if !crate::watch::light() {
            return self.keep(Rej::NotHeld);
        }
        true
    }

    fn holds(&mut self, slot: u32, from: usize, to: usize) -> bool {
        let Some(rec) = RECS.get(slot as usize) else {
            return self.keep(Rej::NoSlot);
        };
        if covers(rec, from, to) != Some(true) {
            return self.keep(Rej::NotHeld);
        }
        // DLANE1: the copy may have become dirty since `candidate`, and a dirty copy is held only where its ledger holds no page.
        if mask_on() && rec.flags.load(SeqCst) & DIRTY != 0 {
            if !clean_in(rec, from, to) {
                return self.keep(Rej::Dirty);
            }
            self.masked[2] += 1;
        }
        if self.written.overlaps(from, to) {
            return self.keep(Rej::Written);
        }
        if !self.cover.covers(from, to) {
            return self.keep(Rej::Open);
        }
        true
    }

    fn hull_clean(&mut self, slot: u32, from: usize, to: usize) -> bool {
        if !mask_on() {
            return true;
        }
        let Some(rec) = RECS.get(slot as usize) else {
            return true;
        };
        if rec.flags.load(SeqCst) & DIRTY != 0 && !clean_in(rec, from, to) {
            self.keep(Rej::Dirty);
            return false;
        }
        true
    }

    fn leave_out(&mut self, slot: u32, refs: usize) -> bool {
        if self.audit {
            self.s3[3] += 1;
            would_set(slot);
            return false;
        }
        self.s3[1] += 1;
        self.s3[2] += refs as u64;
        true
    }

    fn wants_refs(&self) -> bool {
        self.checking
    }
}

impl Drop for Act {
    fn drop(&mut self) {
        if self.stage3 {
            count(S3_COPIES, self.s3[0]);
            count(S3_LEFT, self.s3[1]);
            count(S3_REFS, self.s3[2]);
            count(S3_WOULD, self.s3[3]);
            for (i, n) in self.s3[4..].iter().enumerate() {
                count(S3_REJ + i, *n);
            }
        }
        count(MASK_SPANS, self.masked[0]);
        count(MASK_WOULD, self.masked[1]);
        count(MASK_REFS, self.masked[2]);
        count(ACT_FLUSHES, 1);
        count(ACT_SPANS, self.spans);
        count(ACT_NS, self.ns);
        count(ACT_WRITTEN, self.kept_written);
        for (i, n) in self.by.into_iter().enumerate() {
            count(ACT_WHY + i, n);
        }
        if self.audit {
            count(AUDITS, 1);
            count(AUDIT_SKIPS, self.skipped);
            if AUDITING.fetch_sub(1, SeqCst) == 1 {
                would_clear();
            }
        } else {
            count(ACT_SKIPPED, self.skipped);
        }
    }
}

/// `VICTORY_REFRESH_CHECK` with stage 3: each refresh `(copy number, from, to)` of a copy the lane left out whole is looked at by
/// what the journal says (`Shadow::stale_by`: whole pages of it written since the copy took them, by an asking numbered up to
/// `bound`, the asking the flush's decisions were made as of): it must be none. A copy the journal calls stale where the record
/// said clean is a would-be miss (WARN, back to the shadow). A write found by a LATER asking is not one (DIRTY3: the check used to
/// ask the journal as it stands after the flush, with every asking made meanwhile by any thread, and called a copy stale for a
/// write the title made after the decision, which the next submission takes as the walk does).
pub(crate) fn check_left_out(
    copies: &[std::sync::Arc<crate::shadow::Shadow>],
    refs: &[(u32, usize, usize)],
    bound: u64,
) {
    let (mut looked, mut stale, mut newer) = (0u64, 0u64, 0u64);
    for &(number, from, to) in refs {
        let Some(shadow) = copies.get(number as usize) else {
            continue;
        };
        if let Some(s) = shadow.stale_by(from, to, bound) {
            looked += 1;
            newer += u64::from(s.newer > 0);
            if s.stale() > 0 {
                stale += 1;
                count(MISS_JOURNAL, 1);
                let (page, taken, write) = s.first.unwrap_or_default();
                missed(
                    shadow.ledger().id(),
                    &format!(
                        "REFRESH_CHECK: a refresh of a copy the lane left out holds pages the journal says were written since the copy took them (page {page:#x}: the copy holds it by asking {taken}, the journal says written by asking {write}, the decision was made as of asking {bound}, the copy's ledger exists since asking {}; {} of {} pages looked at: never taken {}, landed {}, written {}, of them not in the ledger {}; written by a later asking {}, before the ledger {})",
                        shadow.ledger().since(),
                        s.stale(),
                        s.looked,
                        s.never,
                        s.landed,
                        s.written,
                        s.unnoted,
                        s.newer,
                        s.before,
                    ),
                    from,
                    to,
                    Why::Skip,
                    &[s.never, s.landed, s.written, s.unnoted],
                );
            }
        }
    }
    count(S3_CHECKED, looked);
    count(S3_STALE, stale);
    count(S3_NEWER, newer);
}

/// What the look at the copies stage 3 left out has found since the start (tests): refreshes looked at, stale, and found written
/// by an asking made after the decision (not counted stale).
#[cfg(test)]
pub(crate) fn left_out_looks() -> (u64, u64, u64) {
    (total(S3_CHECKED), total(S3_STALE), total(S3_NEWER))
}

/// What the acting lane did since the start (tests): spans left out (and copies left out whole by stage 3), audited flushes,
/// spans kept because a title copy writes them.
#[cfg(test)]
pub(crate) fn acted_totals() -> (u64, u64, u64) {
    (
        total(ACT_SKIPPED) + total(S3_LEFT),
        total(AUDITS),
        total(ACT_WRITTEN),
    )
}

/// Copies stage 3 has left out whole since the start, and those an audited flush would have (tests).
#[cfg(test)]
pub(crate) fn stage3_totals() -> (u64, u64) {
    (total(S3_LEFT), total(S3_WOULD))
}

/// What the shadow has found since the start: (stale, first touch, by the journal). All three must stay 0.
pub(crate) fn missed_total() -> [u64; 3] {
    [MISS_STALE, MISS_FIRST, MISS_JOURNAL].map(total)
}

/// The frame line of the lane that acts (stage 2): the flushes it left spans out of, what the records said of their spans, the
/// audit and its findings.
fn act_line(frames: f64) {
    let flushes = take(ACT_FLUSHES);
    if flushes == 0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let spans = take(ACT_SPANS);
    let why = [0, 1, 2, 3, 4, 5, 6].map(|i| per(take(ACT_WHY + i)));
    let (skipped, audits, audit_skips) = (take(ACT_SKIPPED), take(AUDITS), take(AUDIT_SKIPS));
    let (written, runs, ns) = (take(ACT_WRITTEN), take(ACT_RUNS), take(ACT_NS));
    let (masked, would) = (take(MASK_SPANS), take(MASK_WOULD));
    let [stale, first, journal] = missed_total();
    tracing::info!(
        "dirty lane, ACTING (VICTORY_DIRTY_LANE=2, or =1 with VICTORY_DIRTY_LANE_ACT), per frame: {:.1} flushes of {:.0} spans: left out {:.0} ({:.0} %); the others by what the record said: dirty {:.0}, flight {:.0}, unwatched {:.0}, uncovered {:.0}, open (a write waits in the guards, or no asking covers it) {:.0}, no record {:.0}, of them {:.0} that a title copy of the submission writes; the audit ran in {audits} of {flushes} flushes (left nothing out, {audit_skips} spans it would have); of those left out {:.0} are spans of dirty copies where the ledger holds no page, found by the record's held-pages mask (VICTORY_DIRTY_MASK {}; {:.0} more would be with it on); the asking runs read {:.0} a flush; the index's own work {:.3} ms; audit findings so far (all must be 0): {stale} stale, {first} first touch, {journal} by the journal; fell back to the shadow: {}",
        per(flushes),
        per(spans),
        per(skipped),
        if spans > 0 {
            skipped as f64 / spans as f64 * 100.0
        } else {
            0.0
        },
        why[1],
        why[2],
        why[3],
        why[4],
        why[5],
        why[6],
        per(written),
        per(masked),
        if mask_on() { "on" } else { "off" },
        per(would),
        runs as f64 / flushes as f64,
        per(ns) / 1e6,
        if acting() { "no" } else { "YES" },
    );
    stage3_line(frames);
}

/// The frame line of stage 3: what the decision by copy number left out and why it kept the others.
fn stage3_line(frames: f64) {
    let copies = take(S3_COPIES);
    if copies == 0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let (left, refs, would) = (take(S3_LEFT), take(S3_REFS), take(S3_WOULD));
    let rej = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| per(take(S3_REJ + i)));
    let (checked, stale, newer) = (take(S3_CHECKED), take(S3_STALE), take(S3_NEWER));
    let mask_refs = take(MASK_REFS);
    tracing::info!(
        "dirty lane, stage 3 (VICTORY_DIRTY_LANE=3, by copy number before the spans are built), per frame: {:.0} copies decided: left out whole {:.0} ({:.0} %, their {:.0} refreshes never made spans); an audited flush would have left out {:.0}; kept: given to shaders {:.0}, no record {:.0}, unwatched {:.0}, flight {:.0}, dirty {:.0}, a refresh not held {:.0}, written by a title copy {:.0}, open (no asking or guard covers it) {:.0}; {:.0} refreshes of dirty copies held by the held-pages mask; REFRESH_CHECK of the refreshes left out: {checked} looked at, {stale} stale (must be 0), {newer} written by an asking after the decision (for the next submission, not stale)",
        per(copies),
        per(left),
        if copies > 0 {
            left as f64 / copies as f64 * 100.0
        } else {
            0.0
        },
        per(refs),
        per(would),
        rej[0],
        rej[1],
        rej[2],
        rej[3],
        rej[4],
        rej[5],
        rej[6],
        rej[7],
        per(mask_refs),
    );
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    if !on() || cfg!(test) {
        return;
    }
    act_line(frames);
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

    /// The title memory a submission writes, as page ranges: a span that shares a page with it overlaps; a page next to it does
    /// not; ranges that touch or cross are one.
    #[test]
    fn what_a_submission_writes_is_found_by_the_pages_it_shares() {
        let page = crate::watch::PAGE;
        let written = Written::new(&[
            (10 * page + 5, 10 * page + 9),
            (3 * page, 4 * page),
            (4 * page, 4 * page + 1),
            (20 * page + 100, 20 * page + 100),
            (30 * page - 1, 30 * page + 1),
        ]);
        assert_eq!(
            written.0,
            vec![
                (3 * page, 5 * page),
                (10 * page, 11 * page),
                (29 * page, 31 * page)
            ]
        );
        assert!(written.overlaps(10 * page, 10 * page + 1));
        assert!(written.overlaps(11 * page - 1, 12 * page));
        assert!(!written.overlaps(11 * page, 12 * page));
        assert!(!written.overlaps(9 * page, 10 * page));
        assert!(written.overlaps(0, 100 * page));
        assert!(written.overlaps(30 * page + 5, 30 * page + 6));
        assert!(!written.overlaps(31 * page, 32 * page));
        assert!(!Written::default().overlaps(0, usize::MAX));
        assert!(!Written::new(&[]).overlaps(0, 1));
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

    /// DLANE1: the mask a record keeps of the pages its ledger holds: with the mask on a span of a dirty copy that touches no bucket
    /// with a page is decided as a clean copy's (`Skip`, `Masked::Cleared`), with it off it is dirty (`Masked::Would` says so);
    /// a bucket of a copy of more than 64 pages holds several, so a page next to a held one is called dirty (never the reverse);
    /// a bucket empties only with its last page; the span edges are the pages the refresh covers.
    #[test]
    fn a_dirty_copy_is_clean_where_the_ledger_holds_no_page() {
        struct Mask;
        impl Drop for Mask {
            fn drop(&mut self) {
                force_mask(None);
            }
        }
        let _mask = Mask;
        let page = crate::watch::PAGE;
        let plane = Plane::new();
        let none = |_p: usize| Vec::new();
        let span = |a: usize, b: usize| (a * page, b * page);
        // 200 pages: buckets of 4 pages.
        let (first, end) = (1000usize, 1200usize);
        assert_eq!(shift_for(first, end), 2);
        assert_eq!(shift_for(0, 64), 0, "up to 64 pages: a bucket for each");
        assert_eq!(shift_for(0, 65), 1);
        assert_eq!(shift_for(7, 7), 0);
        let ledger = Ledger::new(first, end, 9_100_001);
        plane.register(&ledger);
        let slot = ledger.slot();
        assert_ne!(slot, NONE);
        clear(slot, UNWATCHED);
        let (from, to) = span(first, end);
        publish_ranged(slot, &[(from, to, 5), (0, 0, 0)]);
        force_mask(Some(true));
        assert_eq!(
            decide_masked(slot, from, to),
            (Why::Skip, Masked::No),
            "a clean copy"
        );
        plane.note(1050, 7, &none);
        plane.drain(&none);
        assert_ne!(flags(slot) & DIRTY, 0);
        assert_eq!(
            held(slot),
            1 << 12,
            "page 1050 is in bucket (1050 - 1000) >> 2"
        );
        let (a, b) = span(1000, 1048);
        assert_eq!(decide_masked(slot, a, b), (Why::Skip, Masked::Cleared));
        let (a, b) = span(1052, 1200);
        assert_eq!(decide_masked(slot, a, b), (Why::Skip, Masked::Cleared));
        for (x, y) in [
            (1048, 1052),
            (1050, 1051),
            (1051, 1052),
            (1049, 1050),
            (1000, 1200),
            (1040, 1060),
        ] {
            let (a, b) = span(x, y);
            assert_eq!(
                decide(slot, a, b),
                Why::Dirty,
                "pages {x}..{y} touch the bucket of page 1050"
            );
        }
        // A span cut inside a page covers the whole page, as the ledger's own listing does.
        assert_eq!(decide(slot, 1050 * page + 5, 1050 * page + 9), Why::Dirty);
        assert_eq!(decide(slot, 1047 * page + 5, 1048 * page), Why::Skip);
        assert_eq!(
            decide(slot, 1047 * page + 5, 1048 * page + 1),
            Why::Dirty,
            "the page it ends in is page 1048, in the bucket"
        );
        // The mask off: the same span is dirty, and the record says the mask would have cleared it.
        force_mask(Some(false));
        let (a, b) = span(1000, 1048);
        assert_eq!(decide_masked(slot, a, b), (Why::Dirty, Masked::Would));
        let (a, b) = span(1048, 1052);
        assert_eq!(decide_masked(slot, a, b), (Why::Dirty, Masked::No));
        force_mask(Some(true));
        // Two pages in one bucket: it empties with the last of them.
        plane.note(1048, 8, &none);
        plane.drain(&none);
        assert_eq!(held(slot), 1 << 12);
        ledger.settle(&[(1050, 9)]);
        assert_eq!(held(slot), 1 << 12, "page 1048 is still held in the bucket");
        assert!(ledger.flag_consistent());
        ledger.settle(&[(1048, 7)]);
        assert_eq!(
            held(slot),
            1 << 12,
            "a note numbered 8 is newer than a take under 7: it stays"
        );
        ledger.settle(&[(1048, 8)]);
        assert_eq!(held(slot), 0);
        assert_eq!(flags(slot) & DIRTY, 0);
        assert!(ledger.flag_consistent());
        let (a, b) = span(1000, 1200);
        assert_eq!(
            decide_masked(slot, a, b),
            (Why::Skip, Masked::No),
            "clean again"
        );
        // A copy of 5,000 pages: buckets of 128 pages, 40 of them; the last page is in the last.
        let big = Ledger::new(0, 5000, 9_100_002);
        plane.register(&big);
        let slot = big.slot();
        assert_eq!(shift_for(0, 5000), 7);
        clear(slot, UNWATCHED);
        let (a, b) = span(0, 5000);
        publish_ranged(slot, &[(a, b, 5), (0, 0, 0)]);
        plane.note(4999, 10, &none);
        plane.note(0, 10, &none);
        plane.drain(&none);
        assert_eq!(held(slot), 1 | 1 << 39);
        let (a, b) = span(128, 4992);
        assert_eq!(decide_masked(slot, a, b), (Why::Skip, Masked::Cleared));
        let (a, b) = span(4992, 5000);
        assert_eq!(decide(slot, a, b), Why::Dirty);
        let (a, b) = span(0, 1);
        assert_eq!(decide(slot, a, b), Why::Dirty);
        // A span beyond the copy's pages holds none of them (the last bucket reaches past the end: that one is called busy).
        let (a, b) = span(6000, 6100);
        assert!(clean_in(&RECS[slot as usize], a, b));
        let (a, b) = span(9000, 9100);
        assert!(clean_in(&RECS[slot as usize], a, b));
        let (a, b) = span(5000, 5100);
        assert!(
            !clean_in(&RECS[slot as usize], a, b),
            "the bucket of page 4999 reaches page 5000: conservative"
        );
        let (a, b) = span(0, 100);
        assert!(!clean_in(&RECS[slot as usize], a, b));
        big.settle(&[(0, 10), (4999, 10)]);
        assert_eq!(held(slot), 0);
        // A record with no geometry (a dirty bit set by hand) is dirty as a whole, whatever the mask says.
        let hand = alloc();
        clear(hand, UNWATCHED);
        publish_ranged(hand, &[(0, 1 << 30, 3), (0, 0, 0)]);
        set(hand, DIRTY);
        assert_eq!(decide_masked(hand, 100, 200), (Why::Dirty, Masked::No));
        free(hand);
        plane.retire(&ledger);
        plane.retire(&big);
    }
}

//! The whole-block look of `VICTORY_REFRESH_CHECK` (REVIEW74 S2, REVIEW75): a refreshed block whose guard is up must equal title
//! memory in every byte.
//!
//! - **What it says.** A block with its guard up (the bit of `watch::published`, set only by an asking that noted it and guarded it
//!   again, cleared before any opener lifts the guard) and no journal number above the refresh's asking, read before and after the
//!   bytes are compared, was written by no store the guards know of, so the copy must equal it. The first difference is not said
//!   at once: writers that put their bytes in first and tell the journal or the bits after (a landing beside the guards, which
//!   notes at the end of its job; DirectStorage or the runtime's own view, announced by `title_memory_written` after the bytes;
//!   a `put_beside` preempted before it sets `BESIDE`) look exactly like a stale copy for as long as their window is open. It is
//!   remembered, and a frame later the block is looked at again: said (`CONFIRMED`) only if it is still guard-up, still not
//!   noted above the asking, and the bytes STILL differ; else it is counted as `EXPLAINED`.
//! - **What it costs.** Counted: blocks and nanoseconds. Bounded: at most `VICTORY_REFRESH_CHECK_BLOCKS` (512; 0 = no bound)
//!   whole-block looks a frame, of a rotating quarter of the blocks (the rest keep the sampled look), and a block that was equal and
//!   that nothing has stamped since (`watch::untouched_since`) is not compared again.
//! - **What it does not see, and the other half.** A block whose guard is open is only sampled (counted: `SAMPLED`). The class
//!   of REVIEW74 S1, a lane that skipped a block whose guard was open, is seen without bytes by [`Shadow::retake_check`]: before the
//!   asking the blocks of the range the guards would report written are recorded with the asking the copy held them by; after it,
//!   each must be noted by an asking above that number.
//! - **The spans a lever leaves out** (`skipcheck`) get the same whole-block look on a rotating sixteenth of their blocks.

use super::{PAGE, Shadow};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Blocks compared in every byte and equal; differences found at the first look (waiting to be confirmed); confirmed (said: must be
/// 0); explained by the second look; blocks of a copy only sampled because their guard is open; blocks over the bound of a frame
/// (sampled); blocks skipped for want of a stamp since their last equal compare; nanoseconds of the whole-block looks; differences
/// that were not confirmed because their copy was not refreshed again in time; open blocks looked at by the retake check; open
/// blocks not retaken (said: must be 0); blocks of skipped spans compared whole.
pub(super) static COUNT: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
pub(super) const EQUAL: usize = 0;
pub(super) const DIFFERED: usize = 1;
pub(super) const CONFIRMED: usize = 2;
pub(super) const EXPLAINED: usize = 3;
pub(super) const SAMPLED: usize = 4;
pub(super) const CAPPED: usize = 5;
pub(super) const QUIET: usize = 6;
pub(super) const NS: usize = 7;
pub(super) const UNRESOLVED: usize = 8;
pub(super) const RETAKE_LOOKED: usize = 9;
pub(super) const RETAKE_MISSED: usize = 10;
/// Whether the tests of the whole-block look of left-out spans have it on (the others keep the sampled look).
#[cfg(test)]
thread_local! {
    pub(super) static STRICT_SKIPPED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Blocks of skipped spans compared whole (not part of the array above: kept apart so that the array's meaning stays one frame line).
pub(super) static SKIPPED_WHOLE: AtomicU64 = AtomicU64::new(0);

fn bump(what: usize) {
    COUNT[what].fetch_add(1, Relaxed);
}

/// Whole-block looks a frame at most (`VICTORY_REFRESH_CHECK_BLOCKS`; 0: no bound).
fn cap() -> u64 {
    if cfg!(test) {
        return 0;
    }
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_REFRESH_CHECK_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512))
}

/// How many frames a block waits for its turn (a quarter of the blocks are looked at whole in a frame; in tests all).
const fn rotation() -> u64 {
    if cfg!(test) { 1 } else { 4 }
}

/// Whether `page`'s turn is in `frame`: its phase (a hash of its number) is the frame's, modulo `rotation`.
pub(super) fn its_turn(page: usize, frame: u64, rotation: u64) -> bool {
    rotation <= 1 || (((page as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) ^ frame) % rotation == 0
}

/// The frame the bound counts in, and the looks made in it.
static BUDGET: (AtomicU64, AtomicU64) = (AtomicU64::new(u64::MAX), AtomicU64::new(0));

/// Whether the bound of the frame has room for one more whole-block look (taken if it has).
fn room(frame: u64, cap: u64) -> bool {
    if cap == 0 {
        return true;
    }
    if BUDGET.0.swap(frame, Relaxed) != frame {
        BUDGET.1.store(0, Relaxed);
    }
    BUDGET.1.fetch_add(1, Relaxed) < cap
}

/// A difference found at the first look, to be looked at again a frame later.
struct Pending {
    copy: u64,
    at: usize,
    end: usize,
    now: u64,
    frame: u64,
    differ: usize,
    source: &'static str,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
/// Most differences kept waiting.
const MOST_PENDING: usize = 256;
/// A difference whose copy is not refreshed again within this many frames is dropped, counted `UNRESOLVED`.
const EXPIRES: u64 = 64;

/// The last asking-number tick (`watch::tick`) at which each block of each copy was compared whole and found equal.
static EQUALS: Mutex<Option<std::collections::HashMap<(u64, usize), u64>>> = Mutex::new(None);

thread_local! {
    static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Shadow {
    /// Whether the guard of the 64 KiB block at `at` is up (an asking noted it and guarded it again, `watch::block_published`) and
    /// the journal has no number above `now` for it or any other view of its page: no store of the title's reached the block since
    /// the asking `now`, through any view the guards know. A block in memory the guards do not hold is never quiet by this.
    pub(super) fn guard_up(at: usize, now: u64) -> bool {
        use crate::watch::{block_published, journal_written};
        let page = at / PAGE;
        // (A store through any view of the page opens the guard of all of them before it executes: the block's own bit says it.)
        block_published(page)
            && journal_written(page) <= now
            && crate::inplace::pages_of(page * PAGE).iter().all(|&view| journal_written(view / PAGE) <= now)
    }

    /// The address of the first byte of `[at, end)` (inside one block) where the copy differs from title memory; `None` if they are
    /// equal or the bytes cannot be read. No look at the guard: the caller reads it before and after.
    fn differs_from_title(&self, at: usize, end: usize) -> Option<usize> {
        let n = end - at;
        // SAFETY: `[at, end)` lies inside the buffer (`update`), so these bytes are inside the copy's mapping.
        let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - self.start as usize).cast_const(), n) };
        TITLE.with(|title| {
            let mut title = title.borrow_mut();
            title.resize(n, 0);
            if !crate::host::read_into(at as *const u8, &mut title[..n]) {
                return None;
            }
            (copy != &title[..n]).then(|| at + copy.iter().zip(title.iter()).position(|(a, b)| a != b).unwrap_or(0))
        })
    }

    /// The whole-block look of `[at, end)` (inside one block) under the refresh's asking `now`; true if it took the block (compared
    /// it, or knew it equal), false if the block is left to the sampled look (its guard is open, or its turn or the frame's bound is
    /// not there). A difference is remembered, not said: see [`Shadow::confirm_pending`].
    pub(super) fn strict_block(&self, at: usize, end: usize, now: u64, source: &'static str) -> bool {
        use crate::watch::{tick, untouched_since};
        if !Self::guard_up(at, now) {
            bump(SAMPLED);
            return false;
        }
        let page = at / PAGE;
        let (b0, b1) = (page * PAGE, (page + 1) * PAGE);
        // Nothing stamped it since the last time it was found equal: still equal.
        let key = (self.id, page);
        if let Some(&since) = EQUALS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key))
            && untouched_since(b0, b1, since)
        {
            bump(QUIET);
            return true;
        }
        let frame = crate::frame::current();
        if !its_turn(page, frame, rotation()) || !room(frame, cap()) {
            bump(CAPPED);
            return false;
        }
        let began = std::time::Instant::now();
        // (Read before the bytes are: what is stamped after it is looked at again.)
        let at_tick = tick();
        match self.differs_from_title(at, end) {
            None => {
                bump(EQUAL);
                let mut map = EQUALS.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if map.len() >= 1 << 16 {
                    map.clear();
                }
                map.insert(key, at_tick);
            }
            Some(differ) => {
                // (Read after the bytes: a store the bytes show has opened the guard.)
                if Self::guard_up(at, now) {
                    bump(DIFFERED);
                    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    if pending.len() < MOST_PENDING && !pending.iter().any(|p| p.copy == self.id && p.at == at && p.source == source) {
                        pending.push(Pending { copy: self.id, at, end, now, frame, differ, source });
                    }
                } else {
                    // Opened between the look at the guard and the compare: the next asking's.
                    bump(EXPLAINED);
                }
            }
        }
        COUNT[NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        true
    }

    /// The differences of this copy found a frame ago or more: looked at again (guard still up, journal still at or below the
    /// asking, bytes still different) and said, or counted as explained. Returns how many were said. Called at the head of the
    /// looks of the check.
    pub(super) fn confirm_pending(&self) -> usize {
        let frame = crate::frame::current();
        let due: Vec<Pending> = {
            let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if pending.is_empty() {
                return 0;
            }
            let mut due = Vec::new();
            pending.retain_mut(|p| {
                if p.copy != self.id && frame.saturating_sub(p.frame) <= EXPIRES {
                    return true;
                }
                if frame.saturating_sub(p.frame) > EXPIRES {
                    bump(UNRESOLVED);
                    return false;
                }
                if frame > p.frame {
                    due.push(Pending { copy: p.copy, at: p.at, end: p.end, now: p.now, frame: p.frame, differ: p.differ, source: p.source });
                    return false;
                }
                true
            });
            due
        };
        let mut said = 0;
        static SAID: AtomicU64 = AtomicU64::new(0);
        for p in due {
            let still = Self::guard_up(p.at, p.now) && self.differs_from_title(p.at, p.end).is_some() && Self::guard_up(p.at, p.now);
            if !still {
                bump(EXPLAINED);
                continue;
            }
            bump(CONFIRMED);
            said += 1;
            let n = SAID.fetch_add(1, Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                tracing::warn!(
                    said = n,
                    source = p.source,
                    copy = self.id,
                    copy_start = format_args!("{:#x}", self.start),
                    copy_bytes = self.len,
                    address = format_args!("{:#x}", p.differ),
                    first_seen_in_frame = p.frame,
                    asking = p.now,
                    on_the_card = self.card.is_some(),
                    window = self.window,
                    detail = %self.stale_detail(p.at),
                    "a host copy of title memory is stale after its refresh, at the first byte that differs, confirmed a frame later with the guard of its block still up and no asking noting it since: the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1, whole block)"
                );
            }
        }
        said
    }

    /// The blocks of `[from, to)` the guards would report written now (their bits say neither clean nor absent: a store or an
    /// opener has been at them), each with the asking this copy holds it by (0: never taken), for [`Shadow::retake_check`]. Only
    /// for a copy in view memory the guards hold; none for the rest. At most 4,096 blocks.
    pub(super) fn open_blocks(&self, from: usize, to: usize) -> Vec<(usize, u64)> {
        if !self.asked_on_guards() {
            return Vec::new();
        }
        let blocks = crate::watch::blocks_open(from / PAGE, to.div_ceil(PAGE), 4096);
        if blocks.is_empty() {
            return Vec::new();
        }
        let base = self.start as usize / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        blocks.into_iter().map(|b| (b, copied.get(b.wrapping_sub(base)).copied().unwrap_or(0))).collect()
    }

    /// After the refresh's asking: every block that was open before it, and that the copy held, must have been told written by an
    /// asking above the number the copy held it by (the refresh asks the guards for a block whose bit is clear, and they report it).
    /// A block that was not is an open block the refresh skipped: said at once, with no compare (REVIEW74 S1 was exactly this).
    pub(super) fn retake_check(&self, open: &[(usize, u64)], from: usize, to: usize, now: u64) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        for &(page, held) in open {
            if held == 0 {
                continue;
            }
            bump(RETAKE_LOOKED);
            let told = crate::watch::journal_written(page);
            if told > held {
                continue;
            }
            bump(RETAKE_MISSED);
            let n = SAID.fetch_add(1, Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                tracing::warn!(
                    said = n,
                    copy = self.id,
                    copy_start = format_args!("{:#x}", self.start),
                    block = format_args!("{page:#x}"),
                    held_by_asking = held,
                    journal_says = told,
                    refreshed = format_args!("{from:#x}..{to:#x}"),
                    asking = now,
                    detail = %self.stale_detail(page * PAGE),
                    "an open block was not retaken by the refresh: its guard was down before the asking (a store or an opener had been at it) and the asking did not tell it written above the number the copy holds it by (VICTORY_REFRESH_CHECK=1)"
                );
            }
        }
    }

    /// The whole-block look for a span a lever left out of the front flush (`skipcheck`), under the decision's asking `bound`: a
    /// rotating sixteenth of the blocks whose guard is up. True if it took the block.
    pub(super) fn strict_skipped(&self, at: usize, end: usize, bound: u64, source: &'static str) -> bool {
        // (The tests of what the levers leave out count what the sampled look says of a lever that is broken on purpose: the whole-block
        // look of the spans is asked for by the tests of its own.)
        #[cfg(test)]
        if !STRICT_SKIPPED_IN_TEST.with(|f| f.get()) {
            return false;
        }
        let page = at / PAGE;
        if !its_turn(page, crate::frame::current(), if cfg!(test) { 1 } else { 16 }) || !Self::guard_up(at, bound) {
            return false;
        }
        SKIPPED_WHOLE.fetch_add(1, Relaxed);
        match self.differs_from_title(at, end) {
            None => bump(EQUAL),
            Some(differ) => {
                if Self::guard_up(at, bound) {
                    bump(DIFFERED);
                    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    if pending.len() < MOST_PENDING && !pending.iter().any(|p| p.copy == self.id && p.at == at && p.source == source) {
                        pending.push(Pending { copy: self.id, at, end, now: bound, frame: crate::frame::current(), differ, source });
                    }
                } else {
                    bump(EXPLAINED);
                }
            }
        }
        true
    }
}

/// For the frame-rate line: what the whole-block look and the retake check did (nothing said unless the check is on).
pub(crate) fn line(frames: f64, on: bool) {
    let c: Vec<u64> = COUNT.iter().map(|c| c.swap(0, Relaxed)).collect();
    let skipped = SKIPPED_WHOLE.swap(0, Relaxed);
    if !on && c.iter().all(|&n| n == 0) && skipped == 0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    tracing::info!(
        "the refresh check (VICTORY_REFRESH_CHECK), per frame: whole blocks with the guard up: {:.1} compared and equal in {:.2} ms, {:.2} differed at the first look, {:.2} CONFIRMED STALE a frame later (must be 0), {:.2} explained by the second look, {:.2} dropped unconfirmed; {:.1} skipped for want of a stamp since an equal compare; sampled only: {:.1} with the guard open, {:.1} over the bound or not in their turn (VICTORY_REFRESH_CHECK_BLOCKS={}); {:.2} blocks of left-out spans compared whole; open blocks: {:.2} looked at after the refresh, {:.2} NOT RETAKEN (must be 0)",
        per(c[EQUAL]),
        c[NS] as f64 / 1e6 / frames,
        per(c[DIFFERED]),
        per(c[CONFIRMED]),
        per(c[EXPLAINED]),
        per(c[UNRESOLVED]),
        per(c[QUIET]),
        per(c[SAMPLED]),
        per(c[CAPPED]),
        cap(),
        per(skipped),
        per(c[RETAKE_LOOKED]),
        per(c[RETAKE_MISSED]),
    );
}

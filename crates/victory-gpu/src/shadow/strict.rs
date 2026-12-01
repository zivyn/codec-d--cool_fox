//! The whole-block look of `VICTORY_REFRESH_CHECK` (REVIEW74 S2, REVIEW75, REVIEW76): a refreshed block whose guard is up must equal
//! title memory in every byte, and a copy must hold every note the journal made up to its asking.
//!
//! - **What it says.** A block with its guard up (the bit of `watch::published`, set only by an asking that noted it and guarded it
//!   again, cleared before any opener lifts the guard) and no journal number above the refresh's asking, read before and after the
//!   bytes are compared, was written by no store the guards know of, so the copy must equal it. The first difference is not said
//!   at once: writers that put their bytes in first and tell the journal or the bits after (a landing beside the guards, which
//!   notes at the end of its job; DirectStorage or the runtime's own view, announced by `title_memory_written` after the bytes;
//!   a `put_beside` preempted before it sets `BESIDE`) look exactly like a stale copy for as long as their window is open. It is
//!   remembered, and said (`CONFIRMED`) only when ALL hold at a later look of the same copy: a frame has passed, a later asking has
//!   been made, at least 2 ms of wall time have passed, no landing is in progress on the block (`landed_lately`, `owed_in`; a
//!   block that is is carried, counted `DEFERRED`), the block is still guard-up, still not noted above the asking, and the bytes
//!   STILL differ; else it is counted as `EXPLAINED`.
//! - **QUIET expires (REVIEW76 S1.1).** A block found equal in a WHOLE-block compare (not the part of a boundary block) with nothing
//!   stamped since (`watch::untouched_since`) is not compared again, but only for `VICTORY_REFRESH_CHECK_QUIET_FRAMES` frames
//!   (8; 0: never quiet). The stamp is written by the openers and the askings, which is exactly what a write that nobody announces
//!   (an opener that forgot `unpublish`, a view the runtime does not know, DMA) does not do: after the frames the block is
//!   compared again like any other.
//! - **What it costs, and the rotation (REVIEW76 S2.1).** Counted: blocks and nanoseconds of the whole of each look (the guard
//!   tests, the quiet lookup and the compare). Bounded: at most `VICTORY_REFRESH_CHECK_BLOCKS` (512; 0 = no bound) whole-block
//!   looks a frame. Which blocks: a block's turn comes once every `R` frames (`its_turn`: a hash of its number plus the frame,
//!   modulo `R`), a rotation over the whole space of blocks, with `R` taken each frame from the last frame's demand (the guard-up
//!   blocks that were not quiet: `R = max(4, ceil(5/4 * demand / bound))`), so that the blocks in their turn fit the bound and the
//!   turn alone decides. The bound is the safety net: blocks over it are counted apart (`OVER_BOUND`) from blocks not in their turn
//!   (`NOT_TURN`). The frame line says `R`: the number of frames a full coverage of the guarded blocks takes.
//! - **What it does not see, and the other half.** A block whose guard is open is only sampled (counted: `SAMPLED`). The class
//!   of REVIEW74 S1, a lane that skipped a block whose guard was open, is seen without bytes by [`Shadow::retake_check`]: before the
//!   asking the blocks of the range the guards would report written (not private memory, not memory that is no view) are recorded
//!   with the asking the copy held each by; after it, each must be noted by an asking above that number. The converse, a copy
//!   that is behind a note the journal made (a refresh that skipped a page, a ledger that lost a note, a lever that left out a span
//!   the journal says is stale), is seen without bytes, on hot blocks too, by [`Shadow::behind_the_journal`] after every refresh
//!   and every span a lever left out: for each whole block of the range, `copied >= journal_written` when the note is at or below
//!   the asking (`BEHIND`, must be 0).
//! - **The spans a lever leaves out** (`skipcheck`) get the same whole-block look on a rotating subset of their blocks with a bound
//!   and a rotation of their own (`VICTORY_REFRESH_CHECK_SKIPPED_BLOCKS`, 64 a frame), counted in the same nanoseconds. It runs on
//!   the lane thread after the pool has joined: the bound is what keeps it short.

use super::{PAGE, Shadow};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Blocks compared in every byte and equal; differences found at the first look (waiting to be confirmed); confirmed (said: must be
/// 0); explained by the second look; blocks of a copy only sampled because their guard is open; blocks not in their turn;
/// blocks skipped for want of a stamp since their last equal compare; nanoseconds of the looks; differences that were not
/// confirmed because their copy was not refreshed again in time; open blocks looked at by the retake check; open blocks not
/// retaken (said: must be 0); blocks over the bound of the frame; blocks of ranges that the copy holds behind a note of the journal
/// (said: must be 0); ranges the byte-free check looked at; looks at a confirm that a landing deferred; nanoseconds of the left-out
/// spans; blocks of left-out spans over their bound; the demand of the rotation (blocks that needed a turn) of the refreshes and of the
/// left-out spans; quiet marks that had expired.
pub(super) static COUNT: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
pub(super) const EQUAL: usize = 0;
pub(super) const DIFFERED: usize = 1;
pub(super) const CONFIRMED: usize = 2;
pub(super) const EXPLAINED: usize = 3;
pub(super) const SAMPLED: usize = 4;
pub(super) const NOT_TURN: usize = 5;
pub(super) const QUIET: usize = 6;
pub(super) const NS: usize = 7;
pub(super) const UNRESOLVED: usize = 8;
pub(super) const RETAKE_LOOKED: usize = 9;
pub(super) const RETAKE_MISSED: usize = 10;
pub(super) const OVER_BOUND: usize = 11;
pub(super) const BEHIND: usize = 12;
pub(super) const BEHIND_LOOKED: usize = 13;
pub(super) const DEFERRED: usize = 14;
pub(super) const SKIPPED_NS: usize = 15;
pub(super) const SKIPPED_OVER: usize = 16;
pub(super) const DEMAND: usize = 17;
pub(super) const SKIPPED_DEMAND: usize = 18;
pub(super) const QUIET_EXPIRED: usize = 19;
#[cfg(test)]
thread_local! {
    /// Whether the tests of the whole-block look of left-out spans have it on (the others keep the sampled look).
    pub(super) static STRICT_SKIPPED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A test's own bound of a frame and least rotation (the others: no bound, every block in its turn).
    pub(super) static CONFIG_IN_TEST: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 1)) };
    /// A test's own least wall time between the first look and the confirm (the others: none).
    pub(super) static WALL_IN_TEST: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
    /// A test that runs the check inside the refresh (`update_free`) as `VICTORY_REFRESH_CHECK=1` does.
    pub(super) static CHECK_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A test's page that the take of a refresh leaves out (a refresh that skips a block it should take).
    pub(super) static LEAVE_OUT_IN_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}
/// Blocks of skipped spans compared whole (not part of the array above: kept apart so that the array's meaning stays one frame line).
pub(super) static SKIPPED_WHOLE: AtomicU64 = AtomicU64::new(0);

fn bump(what: usize) {
    COUNT[what].fetch_add(1, Relaxed);
}

/// Whether a test made the take of a refresh leave `page` out (never, in the game).
#[cfg(test)]
pub(super) fn left_out(page: usize) -> bool {
    LEAVE_OUT_IN_TEST.with(|c| c.get() == Some(page))
}
#[cfg(not(test))]
pub(super) const fn left_out(_page: usize) -> bool {
    false
}

/// Whole-block looks a frame at most (`VICTORY_REFRESH_CHECK_BLOCKS`; 0: no bound).
#[cfg(test)]
fn cap() -> u64 {
    CONFIG_IN_TEST.with(|c| c.get().0)
}
#[cfg(not(test))]
fn cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_REFRESH_CHECK_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512))
}

/// The fewest frames a rotation takes (a quarter of the blocks have their turn in a frame at least; in tests every block).
#[cfg(test)]
fn least_rotation() -> u64 {
    CONFIG_IN_TEST.with(|c| c.get().1)
}
#[cfg(not(test))]
fn least_rotation() -> u64 {
    4
}

/// Whole-block looks of the left-out spans a frame at most (`VICTORY_REFRESH_CHECK_SKIPPED_BLOCKS`; 0: no bound).
#[cfg(test)]
fn skipped_cap() -> u64 {
    cap()
}
#[cfg(not(test))]
fn skipped_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_REFRESH_CHECK_SKIPPED_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64))
}

#[cfg(test)]
fn skipped_least_rotation() -> u64 {
    least_rotation()
}
#[cfg(not(test))]
fn skipped_least_rotation() -> u64 {
    16
}

/// How many frames a block found equal in a whole-block compare stays quiet at most (`VICTORY_REFRESH_CHECK_QUIET_FRAMES`; 0: never).
pub(super) fn quiet_frames() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| std::env::var("VICTORY_REFRESH_CHECK_QUIET_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

/// The least wall time between the first look at a difference and the confirm that says it: the windows the confirm exists to close
/// (a landing job notes at its end, DirectStorage after its bytes) last milliseconds, not the time between two refreshes.
#[cfg(test)]
fn min_wall() -> Duration {
    WALL_IN_TEST.with(|c| c.get())
}
#[cfg(not(test))]
fn min_wall() -> Duration {
    Duration::from_millis(2)
}

/// The most frames a rotation takes.
const MOST_ROTATION: u64 = 4096;

/// Whether `page`'s turn is in `frame`: a hash of its number plus the frame is a multiple of `rotation`. Over `rotation` frames in a
/// row every block has its turn exactly once.
pub(super) fn its_turn(page: usize, frame: u64, rotation: u64) -> bool {
    rotation <= 1 || (((page as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40).wrapping_add(frame)) % rotation == 0
}

/// What a block that needs a whole-block look is told.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Admit {
    /// Compare it.
    Turn,
    /// Its turn is not in this frame.
    NotTurn,
    /// Its turn is in this frame, and the bound of the frame is spent.
    OverBound,
}

/// A bound and a rotation: the turn of each block, a frame's budget and the demand that sets the next frame's rotation.
pub(super) struct Turns {
    /// The frame the counts below are of.
    frame: AtomicU64,
    /// Looks admitted in the frame.
    admitted: AtomicU64,
    /// Blocks that asked for a turn in the frame.
    demand: AtomicU64,
    /// The rotation of the frame: the frames a full coverage takes.
    rotation: AtomicU64,
    /// Blocks in their turn that the bound turned away in the frame.
    over: AtomicU64,
    /// The largest rotation since the frame line last said it.
    most: AtomicU64,
}

impl Turns {
    pub(super) const fn new() -> Turns {
        Turns { frame: AtomicU64::new(u64::MAX), admitted: AtomicU64::new(0), demand: AtomicU64::new(0), rotation: AtomicU64::new(1), over: AtomicU64::new(0), most: AtomicU64::new(0) }
    }

    /// Whether the block `page` is to be looked at whole in `frame`, under a bound of `cap` looks (0: none) and a rotation of at least
    /// `least` frames. The first call of a frame sets its rotation from the demand of the frame before (the blocks that asked, with
    /// a quarter more, over the bound), so that the blocks in their turn fit the bound and the turn decides, not the order in which
    /// the threads come (a few more than `cap` may be admitted by a thread of the frame before: harmless). A frame in which the bound
    /// turned blocks away in their turn makes the next rotation one longer than it would be: the blocks of a crowded class are
    /// sorted into other classes, so that the ones that came last do not lose their turn every time.
    pub(super) fn admit(&self, page: usize, frame: u64, cap: u64, least: u64) -> Admit {
        let seen = self.frame.load(Relaxed);
        if seen != frame && self.frame.compare_exchange(seen, frame, Relaxed, Relaxed).is_ok() {
            let demand = self.demand.swap(0, Relaxed);
            self.admitted.store(0, Relaxed);
            let over = self.over.swap(0, Relaxed);
            let mut rotation = if cap == 0 { least } else { demand.saturating_mul(5).div_ceil(cap.saturating_mul(4)) };
            if over > 0 {
                rotation = rotation.max(self.rotation() + 1);
            }
            let rotation = rotation.clamp(least.max(1), MOST_ROTATION);
            self.rotation.store(rotation, Relaxed);
            self.most.fetch_max(rotation, Relaxed);
        }
        self.demand.fetch_add(1, Relaxed);
        if !its_turn(page, frame, self.rotation()) {
            return Admit::NotTurn;
        }
        if cap != 0 && self.admitted.fetch_add(1, Relaxed) >= cap {
            self.over.fetch_add(1, Relaxed);
            return Admit::OverBound;
        }
        Admit::Turn
    }

    /// The frames a full coverage takes now.
    pub(super) fn rotation(&self) -> u64 {
        self.rotation.load(Relaxed).max(1)
    }

    #[cfg(test)]
    pub(super) fn reset(&self) {
        self.frame.store(u64::MAX, Relaxed);
        self.admitted.store(0, Relaxed);
        self.demand.store(0, Relaxed);
        self.rotation.store(1, Relaxed);
        self.over.store(0, Relaxed);
        self.most.store(0, Relaxed);
    }
}

/// The turns of the refreshed blocks and of the blocks of left-out spans.
pub(super) static TURNS: Turns = Turns::new();
pub(super) static SKIPPED_TURNS: Turns = Turns::new();

/// A difference found at the first look, to be looked at again later.
struct Pending {
    copy: u64,
    at: usize,
    end: usize,
    now: u64,
    /// The frame of the first look, and of the last look at it.
    frame: u64,
    checked: u64,
    /// The asking number reached, and the time, at the first look.
    asked: u64,
    began: Instant,
    differ: usize,
    source: &'static str,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
/// Most differences kept waiting.
const MOST_PENDING: usize = 256;
/// A difference whose copy is not refreshed again within this many frames is dropped, counted `UNRESOLVED`.
const EXPIRES: u64 = 64;

/// For each block of each copy, the last time it was compared whole and found equal: the `watch::tick` read before the compare and the
/// frame.
static EQUALS: Mutex<Option<std::collections::HashMap<(u64, usize), (u64, u64)>>> = Mutex::new(None);

/// The frame in which the block `page` of copy `copy` was last found equal in a whole-block compare (a test's look).
#[cfg(test)]
pub(super) fn equal_in(copy: u64, page: usize) -> Option<u64> {
    EQUALS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&(copy, page)).map(|e| e.1))
}

thread_local! {
    static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Which look it is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Refreshed,
    Skipped,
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
        self.look(at, end, now, source, Kind::Refreshed)
    }

    /// The whole-block look for a span a lever left out of the front flush (`skipcheck`), under the decision's asking `bound`: a
    /// rotating subset of the blocks whose guard is up, with a bound of its own. True if it took the block.
    pub(super) fn strict_skipped(&self, at: usize, end: usize, bound: u64, source: &'static str) -> bool {
        // (The tests of what the levers leave out count what the sampled look says of a lever that is broken on purpose: the whole-block
        // look of the spans is asked for by the tests of its own.)
        #[cfg(test)]
        if !STRICT_SKIPPED_IN_TEST.with(|f| f.get()) {
            return false;
        }
        self.look(at, end, bound, source, Kind::Skipped)
    }

    /// [`Shadow::look_whole`], timed whole: the guard tests, the quiet lookup and the compare all count in `NS`.
    fn look(&self, at: usize, end: usize, now: u64, source: &'static str, kind: Kind) -> bool {
        // A block given the bytes on the card by a propagation (`prop`, `VICTORY_LAND_PROPAGATE`) has a CPU side that is not title
        // memory's by design: it is looked at against the copy it was given them from (`Shadow::look_ahead_blocks`), not here.
        if self.ahead_n() != 0 && self.is_ahead(at / PAGE) {
            return true;
        }
        let began = Instant::now();
        let took = self.look_whole(at, end, now, source, kind);
        let ns = began.elapsed().as_nanos() as u64;
        COUNT[NS].fetch_add(ns, Relaxed);
        if kind == Kind::Skipped {
            COUNT[SKIPPED_NS].fetch_add(ns, Relaxed);
        }
        took
    }

    fn look_whole(&self, at: usize, end: usize, now: u64, source: &'static str, kind: Kind) -> bool {
        use crate::watch::{tick, untouched_since};
        let skipped = kind == Kind::Skipped;
        if !Self::guard_up(at, now) {
            if !skipped {
                bump(SAMPLED);
            }
            return false;
        }
        let page = at / PAGE;
        let (b0, b1) = (page * PAGE, (page + 1) * PAGE);
        let frame = crate::frame::current();
        let key = (self.id, page);
        // Equal in a whole-block compare a few frames ago, and nothing stamped it since: still equal. (For a few frames only: what is
        // written with nothing to stamp it must come back to a compare.)
        let quiet = quiet_frames();
        if quiet > 0 {
            let seen = EQUALS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key)).copied();
            if let Some((since, when)) = seen {
                if frame.saturating_sub(when) < quiet {
                    if untouched_since(b0, b1, since) {
                        bump(QUIET);
                        return true;
                    }
                } else {
                    bump(QUIET_EXPIRED);
                }
            }
        }
        let admitted = if skipped {
            bump(SKIPPED_DEMAND);
            SKIPPED_TURNS.admit(page, frame, skipped_cap(), skipped_least_rotation())
        } else {
            bump(DEMAND);
            TURNS.admit(page, frame, cap(), least_rotation())
        };
        match admitted {
            Admit::Turn => {}
            Admit::NotTurn => {
                if !skipped {
                    bump(NOT_TURN);
                }
                return false;
            }
            Admit::OverBound => {
                bump(if skipped { SKIPPED_OVER } else { OVER_BOUND });
                return false;
            }
        }
        if skipped {
            SKIPPED_WHOLE.fetch_add(1, Relaxed);
        }
        // (Read before the bytes are: what is stamped after it is looked at again.)
        let at_tick = tick();
        match self.differs_from_title(at, end) {
            None => {
                bump(EQUAL);
                // (Only a compare of the whole block vouches for the block: a boundary block compared in part is not marked.)
                if at == b0 && end == b1 && quiet > 0 {
                    let mut map = EQUALS.lock().unwrap_or_else(|e| e.into_inner());
                    let map = map.get_or_insert_with(Default::default);
                    if map.len() >= 1 << 16 {
                        map.clear();
                    }
                    map.insert(key, (at_tick, frame));
                }
            }
            Some(differ) => {
                if let Some(map) = EQUALS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    map.remove(&key);
                }
                // (Read after the bytes: a store the bytes show has opened the guard.)
                if Self::guard_up(at, now) {
                    bump(DIFFERED);
                    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    if pending.len() < MOST_PENDING && !pending.iter().any(|p| p.copy == self.id && p.at == at && p.source == source) {
                        pending.push(Pending {
                            copy: self.id,
                            at,
                            end,
                            now,
                            frame,
                            checked: frame,
                            asked: crate::watch::asked_so_far(),
                            began: Instant::now(),
                            differ,
                            source,
                        });
                    }
                } else {
                    // Opened between the look at the guard and the compare: the next asking's.
                    bump(EXPLAINED);
                }
            }
        }
        true
    }

    /// The differences of this copy found a frame ago or more: looked at again (guard still up, journal still at or below the
    /// asking, bytes still different) and said, counted as explained, or carried to a later look when it is too early to say: no
    /// later asking has been made, less than 2 ms of wall time have passed, or a landing is in progress on the block (`DEFERRED`).
    /// Returns how many were said. Called at the head of the looks of the check.
    pub(super) fn confirm_pending(&self) -> usize {
        let frame = crate::frame::current();
        let due: Vec<Pending> = {
            let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if pending.is_empty() {
                return 0;
            }
            let mut due = Vec::new();
            let mut i = 0;
            while i < pending.len() {
                let (age, mine, ready) = {
                    let p = &pending[i];
                    (frame.saturating_sub(p.frame), p.copy == self.id, frame > p.checked)
                };
                if age > EXPIRES {
                    bump(UNRESOLVED);
                    pending.swap_remove(i);
                } else if mine && ready {
                    due.push(pending.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            due
        };
        let mut said = 0;
        static SAID: AtomicU64 = AtomicU64::new(0);
        let mut carried = Vec::new();
        for mut p in due {
            let still = Self::guard_up(p.at, p.now) && self.differs_from_title(p.at, p.end).is_some() && Self::guard_up(p.at, p.now);
            if !still {
                bump(EXPLAINED);
                continue;
            }
            let block = p.at / PAGE * PAGE;
            let landing = crate::watch::landed_lately(block, PAGE, 1) || crate::land::owed::owed_in(block, PAGE);
            if landing || p.began.elapsed() < min_wall() || crate::watch::asked_so_far() <= p.asked {
                if landing {
                    bump(DEFERRED);
                }
                p.checked = frame;
                carried.push(p);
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
        if !carried.is_empty() {
            PENDING.lock().unwrap_or_else(|e| e.into_inner()).extend(carried);
        }
        said
    }

    /// The blocks of `[from, to)` the guards would report written now (their bits say neither clean nor absent: a store or an
    /// opener has been at them; not private memory, not memory that is no view: those the guards do not hold), each with the asking
    /// this copy holds it by (0: never taken), for [`Shadow::retake_check`]. Only for a copy in view memory the guards hold; none for
    /// the rest. At most 4,096 blocks. The numbers the copy holds are read between two looks at the bits, and a block is kept if it
    /// is open at both: a block that another refresh of the copy took in between has a number the bits no longer say (REVIEW76 S3.1).
    pub(super) fn open_blocks(&self, from: usize, to: usize) -> Vec<(usize, u64)> {
        if !self.asked_on_guards() {
            return Vec::new();
        }
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        let blocks = crate::watch::blocks_open(first, last, 4096);
        if blocks.is_empty() {
            return Vec::new();
        }
        let base = self.start as usize / PAGE;
        let held: Vec<(usize, u64)> = {
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            blocks.into_iter().map(|b| (b, copied.get(b.wrapping_sub(base)).copied().unwrap_or(0))).collect()
        };
        let again = crate::watch::blocks_open(first, last, 4096);
        held.into_iter().filter(|(b, _)| again.binary_search(b).is_ok()).collect()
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

    /// REVIEW76 S2.4, without bytes: after a refresh of `[from, to)` under the asking `upto` (or a span a lever left out, decided
    /// under the asking `upto`), the copy must hold every note of the journal made at or below that asking: for each whole block of the
    /// range, the asking the copy holds it by (`copied`, or the range it was taken whole in, `ranged`) is not below the journal's last
    /// write of the block, unless the note is older than the copy's ledger (`since`). It is the contract of the refresh and of the
    /// lane's skip stated directly, so it covers blocks the title rewrites every frame, which no byte compare can. A block that is not
    /// (said, `BEHIND`: must be 0) is a page the refresh did not take, a note the ledger lost, or a lever that left out a span the
    /// journal says is stale. `copied` is the copy's table (`ranged` and `since` as the caller read them before the refresh took
    /// anything). Returns the blocks found behind.
    pub(super) fn behind_the_journal(&self, from: usize, to: usize, upto: u64, copied: &[u64], ranged: u64, since: u64, source: &'static str) -> usize {
        let (first, last) = (from.div_ceil(PAGE), to / PAGE);
        if first >= last {
            return 0;
        }
        let began = Instant::now();
        let base = self.start as usize / PAGE;
        let behind: Vec<(usize, u64, u64)> = crate::watch::journal_stale_pages(first * PAGE, last * PAGE, base, copied, ranged, since, 64)
            .into_iter()
            .filter(|&(_, written, _)| written <= upto)
            .collect();
        bump(BEHIND_LOOKED);
        let ns = began.elapsed().as_nanos() as u64;
        COUNT[NS].fetch_add(ns, Relaxed);
        if source != "the refresh" {
            COUNT[SKIPPED_NS].fetch_add(ns, Relaxed);
        }
        if behind.is_empty() {
            return 0;
        }
        COUNT[BEHIND].fetch_add(behind.len() as u64, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Relaxed) + 1;
        if n <= 64 || n.is_power_of_two() {
            let (page, written, held) = behind[0];
            tracing::warn!(
                said = n,
                source,
                copy = self.id,
                copy_start = format_args!("{:#x}", self.start),
                blocks_behind = behind.len(),
                block = format_args!("{page:#x}"),
                journal_says = written,
                copy_holds_by = held,
                range = format_args!("{from:#x}..{to:#x}"),
                asking = upto,
                // (`copied` is the table the caller HOLDS, often with its guard: the detail reads the stamp from it, never locks it again.)
                detail = %self.stale_detail_held(page * PAGE, &format!("{:?}", copied.get(page.wrapping_sub(base)).copied())),
                "a copy of title memory is behind the journal after its refresh: a block of the range was told written by an asking at or below the refresh's, after the copy took it, and the refresh did not take it again (VICTORY_REFRESH_CHECK=1, no bytes compared)"
            );
        }
        behind.len()
    }

    /// [`Shadow::behind_the_journal`] for a span a lever left out, under the decision's asking `bound`: the copy as it stands.
    pub(super) fn behind_in_skipped(&self, from: usize, to: usize, bound: u64, source: &'static str) -> usize {
        // (As the whole-block look of the spans: the tests of the levers broken on purpose leave copies behind the journal, and the
        // counters are the process's.)
        #[cfg(test)]
        if !STRICT_SKIPPED_IN_TEST.with(|f| f.get()) {
            return 0;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let ranged = self.ranged(from, to);
        let since = self.ledger.since();
        self.behind_the_journal(from, to, bound, &copied, ranged, since, source)
    }
}

/// For the frame-rate line: what the whole-block look and the retake check did (nothing said unless the check is on).
pub(crate) fn line(frames: f64, on: bool) {
    let c: Vec<u64> = COUNT.iter().map(|c| c.swap(0, Relaxed)).collect();
    let skipped = SKIPPED_WHOLE.swap(0, Relaxed);
    let (most, skipped_most) = (TURNS.most.swap(0, Relaxed), SKIPPED_TURNS.most.swap(0, Relaxed));
    if !on && c.iter().all(|&n| n == 0) && skipped == 0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let text = format!(
        "the refresh check (VICTORY_REFRESH_CHECK), per frame: whole blocks with the guard up: {equal:.1} compared and equal, {differed:.2} differed at the first look, {confirmed:.2} CONFIRMED STALE a frame later (must be 0), {explained:.2} explained by the second look, {dropped:.2} dropped unconfirmed, {deferred:.2} looks at a confirm that a landing deferred; {quiet:.1} quiet (equal, nothing stamped since, for at most {quiet_frames} frames; {expired:.2} expired and compared again); sampled only: {sampled:.1} with the guard open; coverage: {not_turn:.1} not in their turn and {over:.2} OVER THE BOUND of {cap} (VICTORY_REFRESH_CHECK_BLOCKS), a whole look of every block with its guard up comes about every {rotation} frames (the most since the last line {most}; demand {demand:.0} blocks a frame); left-out spans: {whole:.2} blocks compared whole, {skipped_over:.2} over their bound of {skipped_cap} (VICTORY_REFRESH_CHECK_SKIPPED_BLOCKS), about every {skipped_rotation} frames (the most {skipped_most}; demand {skipped_demand:.0}); cost: {ms:.2} ms a frame in all ({skipped_ms:.2} ms of it for left-out spans, the byte-free checks included); open blocks: {looked:.2} looked at after the refresh, {missed:.2} NOT RETAKEN (must be 0); copies behind the journal: {ranges:.1} ranges looked at, {behind:.2} blocks BEHIND THE JOURNAL (must be 0)",
        equal = per(c[EQUAL]),
        differed = per(c[DIFFERED]),
        confirmed = per(c[CONFIRMED]),
        explained = per(c[EXPLAINED]),
        dropped = per(c[UNRESOLVED]),
        deferred = per(c[DEFERRED]),
        quiet = per(c[QUIET]),
        quiet_frames = quiet_frames(),
        expired = per(c[QUIET_EXPIRED]),
        sampled = per(c[SAMPLED]),
        not_turn = per(c[NOT_TURN]),
        over = per(c[OVER_BOUND]),
        cap = cap(),
        rotation = TURNS.rotation(),
        most = most,
        demand = per(c[DEMAND]),
        whole = per(skipped),
        skipped_over = per(c[SKIPPED_OVER]),
        skipped_cap = skipped_cap(),
        skipped_rotation = SKIPPED_TURNS.rotation(),
        skipped_most = skipped_most,
        skipped_demand = per(c[SKIPPED_DEMAND]),
        ms = c[NS] as f64 / 1e6 / frames,
        skipped_ms = c[SKIPPED_NS] as f64 / 1e6 / frames,
        looked = per(c[RETAKE_LOOKED]),
        missed = per(c[RETAKE_MISSED]),
        ranges = per(c[BEHIND_LOOKED]),
        behind = per(c[BEHIND]),
    );
    tracing::info!("{}", text);
}

//! What a flight wrote to a copy A is given to its twins B on the card, not taken again from title memory
//! (`VICTORY_LAND_PROPAGATE`, off; live in the A/B). Stage 1: the twin has the span of A, to the byte.
//!
//! A landing puts the bytes of a flight into title memory and tells A it holds them ([`Shadow::landed`]). Every other
//! copy over the same memory (a view of the same buffer, a window over its bytes) finds the block noted written, and its
//! next refresh reads the block from title memory again into its CPU side and sends it up to its card side: DLANE1 and
//! RPOOL1 measured those pages as 47 % of the refresh pool's (33-37 MB a frame), for bytes that are on the card already.
//!
//! Here the landing job that told A it holds a block looks for the twins of A (copies of the same span, in the card's
//! memory, never written by shaders, seen to take landed pages, current for the block before the landing) and, for each:
//!
//! 1. stamps the twin with the note's number, as [`Shadow::patch_landed`] does after it took the pages, and settles its
//!    ledger: its next refresh finds nothing to do for the block;
//! 2. notes the block `ahead` in the twin: its card side is to be given the block's bytes by a copy on the card from A's
//!    card side ([`drain`], recorded by `Host::card_before` first in the list that brings the card's copies up to date,
//!    so before any send that follows it and before any list that reads the twin), and its CPU side is NOT given them:
//!    it holds the bytes of before.
//!
//! What makes it exact:
//!
//! * **Bytes.** A held the block as title memory has it (the condition of `landed`: its stamp was at or above the block's
//!   last write before ours and nothing was written that the journal was not told of) and the landing put the same bytes
//!   into title memory and into A's CPU side. A's card side holds them too, but for what A's CPU side holds and has not
//!   sent up yet: a block with such bytes of A's (or of the twin's, which would go up after the copy and over it, or
//!   went up before and is over-written by it) is not propagated at all (`DIRTY`). The twin was current for the block
//!   before (stamp at or above `before`), so what the card holds of it outside the landed pages is title memory's.
//! * **A write of the title's after the landing** has a number above the stamp: the twin's refresh takes the block from
//!   title memory like any other. **The CPU side is stale, so no compare may trust it**: a copy in the card's memory that
//!   keeps no stores takes a block by copying the whole range and sending it up, never by comparing (an equal block would
//!   be left out, and the title may write back the value the CPU side holds!). `Shadow::copy` drops the `ahead` mark of
//!   every block it covers whole, FIRST, before it reads title memory: after that nothing can copy the card's bytes over
//!   what the refresh sends. Copies that compare (`keeps_stores`, the quiet path of memory that is not watched, a copy
//!   that shaders are declared to write, a twin with a twin of hashes) are never propagated to, and a twin that becomes one
//!   of them is settled first (`ahead_settle_all`: the blocks are copied from title memory and sent).
//! * **Order.** The pending copy is taken out by [`drain`] under the lock of the queue's order, before the sends of the
//!   same submission are taken, and recorded first in its list. A refresh that takes the block before the drain drops the
//!   pending copy (`CANCELLED`); one after it sends its bytes after the copy (`FORCED`). Two landings of the block: the
//!   later pending copy replaces the earlier by its serial number.
//! * **A freed or reused.** The queue holds A (to read its card side) until the copy is recorded, and the list keeps A and
//!   the twin alive through the plan; after that the twin holds A only weakly, for the check.
//!
//! The check (`VICTORY_REFRESH_CHECK=1`, [`crate::shadow::skipcheck::Skip::Prop`]): a refresh of a range with blocks
//! `ahead` compares title memory with A's CPU side (what the card side holds there, as a refresh without the lever would
//! have sent) instead of with the twin's, three askings in a row, and a block that differs with no write noted after the
//! asking is STALE (must be 0).

#[cfg(not(test))]
use super::overlap_index_if;
use super::{GUARDED, OverlapIndex, PAGE, Shadow};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Whether landings give their twins the bytes on the card (`VICTORY_LAND_PROPAGATE=1`). Live in the A/B: the marks and
/// the pending copies are looked at whatever the switch says, only the making of new ones follows it.
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_LAND_PROPAGATE")
}

/// The bit of the mode of `Notes::flush_with` that asks for it.
pub(crate) const MODE_BIT: u8 = 4;

/// What it counts, since the last frame-rate line.
static COUNT: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];
/// Blocks a landing told its copy it holds, which were looked at for twins.
const BLOCKS: usize = 0;
/// ... with no other copy of the same span over them; with one, the twins looked at.
const NO_TWIN: usize = 1;
const TWINS: usize = 2;
/// Twins left out: not seen to take landed pages, not eligible (written, in place, keeps stores, not watched, with a
/// twin of hashes, shaders' ranges pending, a window the CPU maps), lock busy, not current for the block, bytes of the twin's
/// waiting to go up, bytes of A's waiting to go up, the queue full.
const NOT_LEARNED: usize = 3;
const INELIGIBLE: usize = 4;
const BUSY: usize = 5;
const NOT_HELD: usize = 6;
const DIRTY_B: usize = 7;
const DIRTY_A: usize = 8;
const FULL: usize = 9;
/// Blocks given to a twin (stamped, marked ahead, queued), and their bytes.
const DONE: usize = 10;
const DONE_BYTES: usize = 11;
/// A block that was ahead already (an earlier landing's copy replaced).
const REPLACED: usize = 12;
/// Copies recorded on the card (runs), blocks, bytes.
const RECORDED: usize = 13;
const RECORDED_BLOCKS: usize = 14;
const RECORDED_BYTES: usize = 15;
/// Marks dropped before their copy was recorded (a refresh took the block first), and after it.
const CANCELLED: usize = 16;
const FORCED: usize = 17;
/// Blocks settled whole (the twin was declared written, or left the watch), and the bytes copied.
const SETTLED: usize = 18;
const SETTLED_BYTES: usize = 19;
/// Microseconds of the landing jobs spent looking for twins.
const US: usize = 20;
/// Pending copies drained and found dropped.
const DROPPED: usize = 21;

fn add(which: usize, n: u64) {
    if n > 0 {
        COUNT[which].fetch_add(n, Ordering::Relaxed);
    }
}

/// How many blocks are ahead now, in all copies.
static AHEAD_NOW: AtomicU64 = AtomicU64::new(0);

/// The copies waiting for their list are at most this many blocks.
const QUEUE: usize = 16_384;

/// A block of a twin that the card side holds from another copy.
struct Entry {
    /// Which landing's copy this is (a later one replaces it).
    serial: u64,
    /// Where the bytes are from, for the check.
    source: Weak<Shadow>,
    /// Holds the source until the copy is recorded.
    waiting: Option<Arc<Shadow>>,
}

/// The blocks of a copy that its card side holds from another copy's, and its CPU side does not.
#[derive(Default)]
pub(crate) struct Ahead {
    /// How many (read without the lock).
    n: AtomicUsize,
    /// By block number (title address / 64 KiB). A leaf lock, taken inside the copy's stamps.
    blocks: Mutex<BTreeMap<usize, Entry>>,
}

/// (The twin, the block, the serial of the mark) of the copies not recorded yet.
static PENDING: Mutex<Vec<(Arc<Shadow>, usize, u64)>> = Mutex::new(Vec::new());
static SERIAL: AtomicU64 = AtomicU64::new(0);

/// One copy on the card to record: `len` bytes at offset `at` of `src`'s card side to the same offset of `dst`'s.
pub(crate) struct Given {
    pub(crate) src: Arc<Shadow>,
    pub(crate) dst: Arc<Shadow>,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

/// What became of a twin a landing looked at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Propagated {
    Done,
    NotLearned,
    Ineligible,
    Busy,
    NotHeld,
    DirtyTwin,
    DirtySource,
    Full,
}

/// The copies of the title's memory a landing looks for twins among, as of a few ms ago: those shaders write and those
/// seen to take landed pages.
#[cfg(not(test))]
fn index() -> Arc<OverlapIndex> {
    static INDEX: Mutex<Option<(std::time::Instant, Arc<OverlapIndex>)>> = Mutex::new(None);
    let mut held = INDEX.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, index)) = held.as_ref()
        && at.elapsed().as_millis() < 50
    {
        return index.clone();
    }
    let index = Arc::new(overlap_index_if(|c| c.written() || c.learned()));
    *held = Some((std::time::Instant::now(), index.clone()));
    index
}

/// In the tests the copies are the ones they name (`patch::register`).
#[cfg(test)]
fn index() -> Arc<OverlapIndex> {
    super::patch::index()
}

/// A landing job's end: `held` are the blocks (number, the block's last write number before the landing's, the copy
/// landed through, whether the block was clean) the copies landed through were told they hold, `now` the number of the
/// landing's note. Gives each block to the twins of its copy.
pub(crate) fn propagate(held: &[(usize, u64, *const Shadow, bool)], now: u64) {
    if held.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let index = index();
    for &(block, before, copy, clean) in held {
        add(BLOCKS, 1);
        let (lo, hi) = ((block * PAGE) as u64, ((block + 1) * PAGE) as u64);
        let over = index.others_over(0, lo, hi);
        let Some(a) = over.iter().find(|c| Arc::as_ptr(c) == copy) else {
            add(NO_TWIN, 1);
            continue;
        };
        if !a.can_give() {
            add(NO_TWIN, 1);
            continue;
        }
        let span = a.span();
        let mut any = false;
        for b in over
            .iter()
            .filter(|b| !Arc::ptr_eq(b, a) && b.span() == span)
        {
            any = true;
            add(TWINS, 1);
            match b.prop_landed(a, block, before, now, clean) {
                Propagated::Done => {}
                Propagated::NotLearned => add(NOT_LEARNED, 1),
                Propagated::Ineligible => add(INELIGIBLE, 1),
                Propagated::Busy => add(BUSY, 1),
                Propagated::NotHeld => add(NOT_HELD, 1),
                Propagated::DirtyTwin => add(DIRTY_B, 1),
                Propagated::DirtySource => add(DIRTY_A, 1),
                Propagated::Full => add(FULL, 1),
            }
        }
        if !any {
            add(NO_TWIN, 1);
        }
    }
    add(US, began.elapsed().as_micros() as u64);
}

/// The copies on the card the landings asked for since the last call, to be recorded at the start of the list of the
/// submission whose sends are taken next (and before they are): the marks that still stand, as runs of blocks, each
/// copy's own. Marks dropped meanwhile by a refresh that took the block are not among them.
pub(crate) fn drain() -> Vec<Given> {
    drain_with(|_| true)
}

/// [`drain`] of the copies queued for the twins `mine` says yes to; the others stay queued (the tests of one process each have
/// their own copies, and one test's step must not take another's).
fn drain_with(mine: impl Fn(&Arc<Shadow>) -> bool) -> Vec<Given> {
    let waiting = {
        let mut queue = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if queue.is_empty() {
            return Vec::new();
        }
        let all = std::mem::take(&mut *queue);
        let (taken, kept): (Vec<_>, Vec<_>) = all.into_iter().partition(|(dst, _, _)| mine(dst));
        *queue = kept;
        taken
    };
    if waiting.is_empty() {
        return Vec::new();
    }
    // (Block, and the pair it is for.)
    let mut found: Vec<(usize, usize, usize, Arc<Shadow>, Arc<Shadow>)> =
        Vec::with_capacity(waiting.len());
    for (dst, block, serial) in waiting {
        let source = {
            let mut blocks = dst.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
            match blocks.get_mut(&block) {
                Some(entry) if entry.serial == serial => entry.waiting.take(),
                _ => None,
            }
        };
        match source {
            Some(src) => found.push((
                Arc::as_ptr(&dst) as usize,
                Arc::as_ptr(&src) as usize,
                block,
                src,
                dst,
            )),
            None => add(DROPPED, 1),
        }
    }
    found.sort_by_key(|f| (f.0, f.1, f.2));
    let mut out: Vec<Given> = Vec::new();
    let mut last: Option<(usize, usize, usize)> = None;
    for (d, s, block, src, dst) in found {
        let (start, end) = (dst.start as usize, (dst.start + dst.len) as usize);
        let (lo, hi) = ((block * PAGE).max(start), ((block + 1) * PAGE).min(end));
        if lo >= hi {
            continue;
        }
        let (at, len) = ((lo - start) as u64, (hi - lo) as u64);
        add(RECORDED_BLOCKS, 1);
        add(RECORDED_BYTES, len);
        match (out.last_mut(), last) {
            (Some(run), Some((ld, ls, lb)))
                if ld == d && ls == s && lb + 1 == block && run.at + run.len == at =>
            {
                run.len += len
            }
            _ => {
                add(RECORDED, 1);
                out.push(Given { src, dst, at, len });
            }
        }
        last = Some((d, s, block));
    }
    out
}

/// For tests: [`drain`] of the copies queued for `twins` only.
#[cfg(test)]
pub(crate) fn drain_of(twins: &[&Arc<Shadow>]) -> Vec<Given> {
    drain_with(|dst| twins.iter().any(|t| Arc::ptr_eq(t, dst)))
}

impl Shadow {
    /// Whether this copy may be the source of a propagation: in the card's memory, a copy of its own bytes.
    pub(crate) fn can_give(&self) -> bool {
        self.card.is_some() && self.place.is_none() && !self.mapped
    }

    /// How many blocks of this copy are ahead (the card side holds another copy's bytes, the CPU side does not).
    pub(crate) fn ahead_n(&self) -> usize {
        self.ahead.n.load(Ordering::Acquire)
    }

    /// Whether 64 KiB block `block` is ahead.
    pub(crate) fn is_ahead(&self, block: usize) -> bool {
        self.ahead_n() != 0
            && self
                .ahead
                .blocks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&block)
    }

    /// The copy the card side of ahead block `block` was given its bytes from, if it is still there.
    pub(crate) fn ahead_source(&self, block: usize) -> Option<Arc<Shadow>> {
        if self.ahead_n() == 0 {
            return None;
        }
        self.ahead
            .blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&block)
            .and_then(|e| e.source.upgrade())
    }

    /// Whether the bytes at offsets `[lo, hi)` wait to go up to the card side.
    fn dirty_in(&self, lo: usize, hi: usize) -> bool {
        self.card.as_ref().is_some_and(|c| {
            c.dirty
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|&(a, b)| a < hi && b > lo)
        })
    }

    /// Landing of block `block` of copy `a`, which has this copy's span, went into title memory with note `now` (`before`:
    /// the block's last write before it): if this copy was current for the block and is a twin that can be given the
    /// block's bytes on the card, it is stamped as if it had taken them, marked ahead, and the copy on the card is queued
    /// ([`drain`]). See the file.
    pub(crate) fn prop_landed(
        self: &Arc<Self>,
        a: &Arc<Shadow>,
        block: usize,
        before: u64,
        now: u64,
        clean: bool,
    ) -> Propagated {
        if self.card.is_none()
            || self.place.is_some()
            || self.mapped
            || self.promoted
            || self.superseded.load(Ordering::Relaxed)
            || self.written.load(Ordering::Relaxed)
            || self.keeps_stores()
            || !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            || self.pending_n.load(Ordering::Relaxed) != 0
            || self.has_before()
        {
            return Propagated::Ineligible;
        }
        if !self.learned() {
            return Propagated::NotLearned;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let Some(unit) = block.checked_sub(start / PAGE) else {
            return Propagated::NotHeld;
        };
        let (lo, hi) = (
            (block * PAGE).max(start) - start,
            ((block + 1) * PAGE).min(end).saturating_sub(start),
        );
        if lo >= hi {
            return Propagated::NotHeld;
        }
        // The refresh of this copy holds its stamps for the whole of its read and its notes: not waited for.
        let mut copied = match self.copied.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Propagated::Busy,
        };
        let Some(stamp) = copied.get_mut(unit) else {
            return Propagated::NotHeld;
        };
        // The condition [`Shadow::landed`] makes for the copy landed through.
        if *stamp == 0 || *stamp < before || !(clean || crate::watch::block_published(block)) {
            return Propagated::NotHeld;
        }
        // Bytes of either that are not on the card yet, or a copy of this one's under way: left to the refresh.
        if self.dirty_in(lo, hi) {
            return Propagated::DirtyTwin;
        }
        if a.dirty_in(lo, hi) {
            return Propagated::DirtySource;
        }
        if PENDING.lock().unwrap_or_else(|e| e.into_inner()).len() >= QUEUE {
            return Propagated::Full;
        }
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut blocks = self.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
            // (Declared written, or left the watch, since the look above: settled by whoever did that, which looks here
            // after it set the flag. If it has not looked yet it will find the entry.)
            if self.written.load(Ordering::SeqCst)
                || !matches!(self.watched.load(Ordering::SeqCst), 1 | GUARDED)
            {
                return Propagated::Ineligible;
            }
            let entry = Entry {
                serial,
                source: Arc::downgrade(a),
                waiting: Some(a.clone()),
            };
            if blocks.insert(block, entry).is_some() {
                add(REPLACED, 1);
            } else {
                AHEAD_NOW.fetch_add(1, Ordering::Relaxed);
            }
            self.ahead.n.store(blocks.len(), Ordering::Release);
        }
        PENDING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((self.clone(), block, serial));
        *stamp = (*stamp).max(now);
        let stamped = *stamp;
        drop(copied);
        self.ledger.settle(&[(block, stamped)]);
        add(DONE, 1);
        add(DONE_BYTES, (hi - lo) as u64);
        Propagated::Done
    }

    /// The blocks of `[from, to)` (title addresses) that lie in it whole, as far as the copy goes, are taken by the caller
    /// from title memory into the CPU side and sent up: they are not ahead any more. Called by [`Shadow::copy`] BEFORE it
    /// reads title memory.
    pub(super) fn ahead_clear(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut blocks = self.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
        if blocks.is_empty() {
            return;
        }
        let keys: Vec<usize> = blocks
            .range(from / PAGE..=(to - 1) / PAGE)
            .map(|(k, _)| *k)
            .collect();
        let (mut cancelled, mut forced) = (0, 0);
        for key in keys {
            let (lo, hi) = ((key * PAGE).max(start), ((key + 1) * PAGE).min(end));
            if from <= lo
                && hi <= to
                && let Some(entry) = blocks.remove(&key)
            {
                if entry.waiting.is_some() {
                    cancelled += 1;
                } else {
                    forced += 1;
                }
            }
        }
        self.ahead.n.store(blocks.len(), Ordering::Release);
        AHEAD_NOW.fetch_sub(cancelled + forced, Ordering::Relaxed);
        add(CANCELLED, cancelled);
        add(FORCED, forced);
    }

    /// Every ahead block is taken from title memory into the CPU side and sent up (the copy is about to be written by
    /// shaders, or compared with its CPU side, or left to the quiet path: nothing may find its CPU side stale).
    pub(crate) fn ahead_settle_all(&self) {
        if self.ahead_n() == 0 {
            return;
        }
        let blocks: Vec<usize> = self
            .ahead
            .blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .copied()
            .collect();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        for block in blocks {
            let (lo, hi) = ((block * PAGE).max(start), ((block + 1) * PAGE).min(end));
            if lo < hi {
                add(SETTLED, 1);
                add(SETTLED_BYTES, (hi - lo) as u64);
                // (Drops the mark first.)
                self.copy(lo, hi);
            }
        }
    }

    /// For tests: the pending copies of this copy not recorded yet.
    #[cfg(test)]
    pub(crate) fn ahead_waiting(&self) -> usize {
        self.ahead
            .blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|e| e.waiting.is_some())
            .count()
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let c: Vec<f64> = COUNT
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0))
        .collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |bytes: f64| bytes / (1 << 20) as f64;
    tracing::info!(
        "landed blocks given to the twin copies on the card per frame (VICTORY_LAND_PROPAGATE={}): {:.0} blocks looked at, {:.0} with no twin, {:.0} twins; left out: {:.0} not seen to take landed pages, {:.0} not eligible (shaders write them, in place, keep stores, not watched, hashed, ranges pending), {:.0} lock busy, {:.0} not current for the block, {:.0} with bytes of the twin's waiting to go up, {:.0} with bytes of the source's waiting to go up, {:.0} queue full; given {:.0} blocks, {:.2} MB ({:.0} replaced an earlier copy); recorded {:.1} copies, {:.0} blocks, {:.2} MB on the card; marks dropped by a refresh {:.0} before the copy was recorded and {:.0} after, {:.0} pending found dropped; settled whole {:.0} blocks, {:.2} MB; {} blocks ahead now; the landing jobs' time looking for twins {:.2} ms",
        u8::from(on()),
        c[BLOCKS],
        c[NO_TWIN],
        c[TWINS],
        c[NOT_LEARNED],
        c[INELIGIBLE],
        c[BUSY],
        c[NOT_HELD],
        c[DIRTY_B],
        c[DIRTY_A],
        c[FULL],
        c[DONE],
        mb(c[DONE_BYTES]),
        c[REPLACED],
        c[RECORDED],
        c[RECORDED_BLOCKS],
        mb(c[RECORDED_BYTES]),
        c[CANCELLED],
        c[FORCED],
        c[DROPPED],
        c[SETTLED],
        mb(c[SETTLED_BYTES]),
        AHEAD_NOW.load(Ordering::Relaxed),
        c[US] / 1000.0,
    );
}

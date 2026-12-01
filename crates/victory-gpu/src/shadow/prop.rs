//! What a flight wrote to a copy A is given to the copies B over the same bytes on the card, not taken again from title memory
//! (`VICTORY_LAND_PROPAGATE`, and `VICTORY_LAND_PROPAGATE_ALIAS` for the copies at other views of the same pages; both off, live
//! in the A/B). Stage 2 (PROP2): B need not have the span of A, any overlap is given, by the bytes the two share in the block.
//!
//! A landing puts the bytes of a flight into title memory and tells A it holds them ([`Shadow::landed`]). Every other
//! copy over the same memory (a view of the same buffer, a window over its bytes) finds the block noted written, and its
//! next refresh reads the block from title memory again into its CPU side and sends it up to its card side: DLANE1 and
//! RPOOL1 measured those pages as 47 % of the refresh pool's (33-37 MB a frame), for bytes that are on the card already.
//!
//! Here the landing job that told A it holds a block looks for the twins of A (copies over the same bytes, at the title's
//! address or at another view of the same pages, in the card's memory, never written by shaders, seen to take landed pages,
//! current for the block before the landing) and, for each:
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

/// Whether landings also give the copies at the OTHER views of the pages they wrote (`VICTORY_LAND_PROPAGATE_ALIAS=1`): the same
/// physical page shown at two title addresses is two blocks with two copies over them (DLANE1, SHARE1: nearly all the pages a
/// copy takes that another copy landed are such). Live in the A/B like [`on`].
pub(crate) fn alias_on() -> bool {
    crate::ab::live_flag!("VICTORY_LAND_PROPAGATE_ALIAS")
}

/// Whether the source of a pair is booked as only READ by the route (`VICTORY_LAND_PROPAGATE_SRC_READ=1`, off). Off, the source is
/// booked as written like every copy the sync list touches: the list moves it COMMON -> COPY_SOURCE -> COMMON, a state change that
/// another queue's reader of it must not overlap (REVIEW85 S2-1). On, only the flights that WRITE the source are waited for: a
/// reader of it on the other queue may overlap the state change (the risk, and what the switch buys, are for the A/B to say).
pub(crate) fn src_read() -> bool {
    crate::ab::live_flag!("VICTORY_LAND_PROPAGATE_SRC_READ")
}

/// The bits of the mode of `Notes::flush_with` that ask for the twins at the title's address and for those at other views.
pub(crate) const MODE_BIT: u8 = 4;
pub(crate) const ALIAS_BIT: u8 = 8;

/// The bits the switches ask for, read once per job of a landing.
pub(crate) fn mode_bits() -> u8 {
    (if on() { MODE_BIT } else { 0 }) | (if alias_on() { ALIAS_BIT } else { 0 })
}

/// What it counts, since the last frame-rate line.
static COUNT: [AtomicU64; 40] = [const { AtomicU64::new(0) }; 40];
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
/// Twins left out because a mark of the block from another source or for other bytes stands; copies over the block that share
/// no byte with the source in it; the source itself at another view of its own pages.
const CONFLICT: usize = 22;
const NO_COMMON: usize = 23;
const SELF_VIEW: usize = 24;
/// The same as TWINS, DONE, DONE_BYTES, RECORDED_BYTES for the copies at other views of the pages; the other views looked at.
const TWINS_ALIAS: usize = 25;
const DONE_ALIAS: usize = 26;
const DONE_ALIAS_BYTES: usize = 27;
const RECORDED_ALIAS_BYTES: usize = 28;
const VIEWS_LOOKED: usize = 29;
/// Bytes of marks that a refresh took again from title memory (the card's copy was wasted, or the bytes were sent over it).
const RETAKEN_BYTES: usize = 30;
/// Bytes of the twins left out (what their refresh takes from title memory as before).
const FALLBACK_BYTES: usize = 31;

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
    /// The block of the source the bytes are from (its own address: not the block's number if the pages are at another view),
    /// and the bytes of the block, `lo..hi`, the two copies share (the same offsets in both blocks).
    src_block: usize,
    lo: usize,
    hi: usize,
    /// Whether the twin is at another view of the pages.
    alias: bool,
    /// The frame the mark was made in (`ahead_age`: a mark that stands for very long is said).
    frame: u64,
}

/// The blocks of a copy that its card side holds from another copy's, and its CPU side does not.
#[derive(Default)]
pub(crate) struct Ahead {
    /// How many (read without the lock).
    n: AtomicUsize,
    /// How many marks this copy was ever given (the tests' proof that a stress ran the lever).
    given: AtomicU64,
    /// By block number (title address / 64 KiB). A leaf lock, taken inside the copy's stamps.
    blocks: Mutex<BTreeMap<usize, Entry>>,
}

/// (The twin, the block, the serial of the mark) of the copies not recorded yet.
static PENDING: Mutex<Vec<(Arc<Shadow>, usize, u64)>> = Mutex::new(Vec::new());
static SERIAL: AtomicU64 = AtomicU64::new(0);

/// One copy on the card to record: `len` bytes at offset `src_at` of `src`'s card side to offset `at` of `dst`'s.
pub(crate) struct Given {
    pub(crate) src: Arc<Shadow>,
    pub(crate) dst: Arc<Shadow>,
    pub(crate) src_at: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
    pub(crate) alias: bool,
}

/// What a landing gives one twin: the bytes `lo..hi` of block `dst_block` of the twin, which are those of block `src_block` of the
/// source (the same block, or its other view).
#[derive(Clone, Copy)]
pub(crate) struct Move {
    pub(crate) src_block: usize,
    pub(crate) dst_block: usize,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) alias: bool,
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
    Conflict,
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
/// landing's note, `views` the other views of the pages noted with it (the block as written, the block of the other view, the
/// number of that block's last write before the note). Gives each block to the twins of its copy.
pub(crate) fn propagate(
    held: &[(usize, u64, *const Shadow, bool)],
    now: u64,
    views: &[(usize, usize, u64)],
    here: bool,
    there: bool,
) {
    if held.is_empty() || (!here && !there) {
        return;
    }
    let began = std::time::Instant::now();
    let index = index();
    let mut views: Vec<(usize, usize, u64)> = if there { views.to_vec() } else { Vec::new() };
    views.sort_unstable_by_key(|v| (v.0, v.1));
    views.dedup_by_key(|v| (v.0, v.1));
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
        let mut any = false;
        if here {
            for b in over.iter().filter(|b| !Arc::ptr_eq(b, a)) {
                any = true;
                add(TWINS, 1);
                give(a, b, block, block, before, now, clean, false);
            }
        }
        if there {
            let first = views.partition_point(|v| v.0 < block);
            for &(_, other, was) in views[first..].iter().take_while(|v| v.0 == block) {
                add(VIEWS_LOOKED, 1);
                let (lo, hi) = ((other * PAGE) as u64, ((other + 1) * PAGE) as u64);
                for b in index.others_over(0, lo, hi) {
                    if Arc::ptr_eq(&b, a) {
                        // (A copy over both views of its own pages: the card side of the other view is not a copy of one
                        // buffer's bytes into itself; its refresh takes them.)
                        add(SELF_VIEW, 1);
                        continue;
                    }
                    any = true;
                    add(TWINS_ALIAS, 1);
                    // (The block's last write before the note is the other view's own; the kernel's bits of the landing's
                    // reset are the first view's: only what the journal says is published counts.)
                    give(a, &b, block, other, was, now, false, true);
                }
            }
        }
        if !any {
            add(NO_TWIN, 1);
        }
    }
    add(US, began.elapsed().as_micros() as u64);
}

/// The bytes of block `block` that copy `c` has, as offsets in the block: `lo..hi` (empty when `lo >= hi`).
fn in_block(c: &Shadow, block: usize) -> (usize, usize) {
    let (start, end) = (c.start as usize, (c.start + c.len) as usize);
    let at = block * PAGE;
    (start.max(at) - at, end.min(at + PAGE).saturating_sub(at))
}

/// Gives twin `b` the bytes `a` and it share of block `src_block` of `a` (the same bytes as block `dst_block` of `b`).
#[allow(clippy::too_many_arguments)]
fn give(a: &Arc<Shadow>, b: &Arc<Shadow>, src_block: usize, dst_block: usize, before: u64, now: u64, clean: bool, alias: bool) {
    let ((alo, ahi), (blo, bhi)) = (in_block(a, src_block), in_block(b, dst_block));
    let (lo, hi) = (alo.max(blo), ahi.min(bhi));
    if lo >= hi {
        add(NO_COMMON, 1);
        return;
    }
    let mv = Move { src_block, dst_block, lo, hi, alias };
    let out = match b.prop_landed(a, mv, before, now, clean) {
        Propagated::Done => return,
        Propagated::NotLearned => NOT_LEARNED,
        Propagated::Ineligible => INELIGIBLE,
        Propagated::Busy => BUSY,
        Propagated::NotHeld => NOT_HELD,
        Propagated::DirtyTwin => DIRTY_B,
        Propagated::DirtySource => DIRTY_A,
        Propagated::Full => FULL,
        Propagated::Conflict => CONFLICT,
    };
    add(out, 1);
    // (A conflict leaves the earlier mark standing and given: its bytes are not a fall back to the refresh.)
    if out != CONFLICT {
        add(FALLBACK_BYTES, (hi - lo) as u64);
    }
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
    // (The pair it is for, the block, and the bytes of it.)
    struct Found {
        dst: Arc<Shadow>,
        src: Arc<Shadow>,
        block: usize,
        src_block: usize,
        lo: usize,
        hi: usize,
        alias: bool,
    }
    let mut found: Vec<Found> = Vec::with_capacity(waiting.len());
    for (dst, block, serial) in waiting {
        let taken = {
            let mut blocks = dst.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
            match blocks.get_mut(&block) {
                Some(entry) if entry.serial == serial => entry
                    .waiting
                    .take()
                    .map(|src| (src, entry.src_block, entry.lo, entry.hi, entry.alias)),
                _ => None,
            }
        };
        match taken {
            Some((src, src_block, lo, hi, alias)) => found.push(Found { dst, src, block, src_block, lo, hi, alias }),
            None => add(DROPPED, 1),
        }
    }
    found.sort_by_key(|f| (Arc::as_ptr(&f.dst) as usize, Arc::as_ptr(&f.src) as usize, f.block));
    let mut out: Vec<Given> = Vec::new();
    for f in found {
        let at = (f.block * PAGE + f.lo).checked_sub(f.dst.start as usize);
        let src_at = (f.src_block * PAGE + f.lo).checked_sub(f.src.start as usize);
        let (Some(at), Some(src_at)) = (at, src_at) else {
            add(DROPPED, 1);
            continue;
        };
        let len = (f.hi - f.lo) as u64;
        let (at, src_at) = (at as u64, src_at as u64);
        add(RECORDED_BLOCKS, 1);
        add(RECORDED_BYTES, len);
        if f.alias {
            add(RECORDED_ALIAS_BYTES, len);
        }
        match out.last_mut() {
            Some(run)
                if Arc::ptr_eq(&run.dst, &f.dst)
                    && Arc::ptr_eq(&run.src, &f.src)
                    && run.alias == f.alias
                    && run.at + run.len == at
                    && run.src_at + run.len == src_at =>
            {
                run.len += len
            }
            _ => {
                add(RECORDED, 1);
                out.push(Given { src: f.src, dst: f.dst, src_at, at, len, alias: f.alias });
            }
        }
    }
    out
}

/// What the sync list of a call touches for `given`: both copies of each pair are named in `dirty` (with no ranges, unless the
/// call sends to them too), so the route books them and the plan keeps them alive. Returns the ids of the copies that the route
/// is to book as only READ (the source of a pair, not sent to in this call, not the destination of any pair), which is none unless
/// `src_read` (REVIEW85 S2-1: the list changes the source's state, so by default it is booked written, like the destination).
pub(crate) fn book(dirty: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, given: &[Given], src_read: bool) -> Vec<u64> {
    let mut only_read: Vec<u64> = Vec::new();
    for g in given {
        for (shadow, reads) in [(&g.src, true), (&g.dst, false)] {
            if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                dirty.push((shadow.clone(), Vec::new()));
                if reads && src_read {
                    only_read.push(shadow.id());
                }
            }
        }
    }
    // (A copy that is the destination of any pair is written.)
    only_read.retain(|id| !given.iter().any(|g| g.dst.id() == *id));
    only_read
}

impl Shadow {
    /// A copy of `len` bytes of this copy's CPU side at offset `at` (`None` if they are not all inside it): what the card-side
    /// readback of a propagated block is compared with (`crate::host::propcheck`, `VICTORY_PROP_READBACK=1`).
    pub(crate) fn cpu_bytes(&self, at: u64, len: u64) -> Option<Vec<u8>> {
        if at.checked_add(len)? > self.len {
            return None;
        }
        // SAFETY: inside the mapping of this copy (checked above), read only; a refresh may be writing it (the caller treats a
        // difference that a later look does not confirm as no finding).
        Some(unsafe { std::slice::from_raw_parts(self.data.add(at as usize).cast_const(), len as usize) }.to_vec())
    }
}

/// The copies of a drain (as pairs of the identity of the source's buffer and of the destination's) in passes, in order, as lists of
/// the pairs' indices: within a pass no buffer is the source of one pair and the destination of another (one barrier call would
/// name it in two states), and no pair has the same buffer on both sides (it cannot happen: two copies never share a buffer; such
/// a pair is left out and said). Everything is in one pass unless a copy is both a source and a destination in the drain.
pub(crate) fn passes(pairs: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut left: Vec<usize> = Vec::with_capacity(pairs.len());
    for (i, &(src, dst)) in pairs.iter().enumerate() {
        if src == dst {
            tracing::error!("a propagation pair names one buffer as its source and its destination: not recorded");
            debug_assert!(false, "a pair with one buffer on both sides");
        } else {
            left.push(i);
        }
    }
    let mut out = Vec::new();
    while !left.is_empty() {
        let (mut sources, mut dests): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let (mut this, mut later) = (Vec::new(), Vec::new());
        for i in left {
            let (src, dst) = pairs[i];
            if dests.contains(&src) || sources.contains(&dst) {
                later.push(i);
                continue;
            }
            if !sources.contains(&src) {
                sources.push(src);
            }
            if !dests.contains(&dst) {
                dests.push(dst);
            }
            this.push(i);
        }
        // (The first pair of a pass always goes in: it makes progress.)
        out.push(this);
        left = later;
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

    /// For tests: how many marks the copy was ever given.
    #[cfg(test)]
    pub(crate) fn ahead_given(&self) -> u64 {
        self.ahead.given.load(Ordering::Relaxed)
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

    /// The copy the card side of ahead block `block` was given its bytes from, if it is still there, with the block of it they
    /// are from (its own address) and the bytes of the block they are, `lo..hi`.
    pub(crate) fn ahead_source(&self, block: usize) -> Option<(Arc<Shadow>, usize, usize, usize)> {
        if self.ahead_n() == 0 {
            return None;
        }
        self.ahead
            .blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&block)
            .and_then(|e| e.source.upgrade().map(|s| (s, e.src_block, e.lo, e.hi)))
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

    /// Landing of block `mv.src_block` of copy `a` went into title memory with note `now` (`before`: the last write of the
    /// block `mv.dst_block` of this copy before it): if this copy was current for the block and is a twin that can be given the
    /// bytes `mv.lo..mv.hi` of it on the card (they are those of `a`'s block, at the same offsets), it is stamped as if it had
    /// taken them, marked ahead, and the copy on the card is queued ([`drain`]). See the file.
    pub(crate) fn prop_landed(self: &Arc<Self>, a: &Arc<Shadow>, mv: Move, before: u64, now: u64, clean: bool) -> Propagated {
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
        let block = mv.dst_block;
        let start = self.start as usize;
        let Some(unit) = block.checked_sub(start / PAGE) else {
            return Propagated::NotHeld;
        };
        // The bytes, as offsets in this copy and in the source.
        let (Some(lo), Some(hi), Some(a_lo), Some(a_hi)) = (
            (block * PAGE + mv.lo).checked_sub(start),
            (block * PAGE + mv.hi).checked_sub(start),
            (mv.src_block * PAGE + mv.lo).checked_sub(a.start as usize),
            (mv.src_block * PAGE + mv.hi).checked_sub(a.start as usize),
        ) else {
            return Propagated::NotHeld;
        };
        if lo >= hi || hi > self.len as usize || a_hi > a.len as usize || mv.hi > PAGE {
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
        // A stamp at or above this landing's note is a refresh of the twin AFTER the note: it read title memory with the landed
        // bytes in it (and any later write of the title's), and its send may already be on the queue. A copy from the source's
        // card side would go after that send and could carry older bytes over newer ones, with the block stamped current and
        // nothing to retake it (REVIEW79 S1.1). The twin took the block itself: nothing to give.
        if *stamp >= now {
            return Propagated::NotHeld;
        }
        // Bytes of either that are not on the card yet, or a copy of this one's under way: left to the refresh.
        if self.dirty_in(lo, hi) {
            return Propagated::DirtyTwin;
        }
        if a.dirty_in(a_lo, a_hi) {
            return Propagated::DirtySource;
        }
        if PENDING.lock().unwrap_or_else(|e| e.into_inner()).len() >= QUEUE {
            return Propagated::Full;
        }
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
        let mut replaced = false;
        {
            let mut blocks = self.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
            // (Declared written, or left the watch, since the look above: settled by whoever did that, which looks here
            // after it set the flag. If it has not looked yet it will find the entry.)
            if self.written.load(Ordering::SeqCst) || !matches!(self.watched.load(Ordering::SeqCst), 1 | GUARDED) {
                return Propagated::Ineligible;
            }
            // A mark of the block that stands, for another source or other bytes, cannot be told apart from this one in one
            // entry: the block is left to the refresh (this landing's note is above the stamp, so the refresh takes the block
            // whole and drops the mark first).
            if let Some(old) = blocks.get(&block)
                && !(old.source.as_ptr() == Arc::as_ptr(a)
                    && old.src_block == mv.src_block
                    && (old.lo, old.hi, old.alias) == (mv.lo, mv.hi, mv.alias))
            {
                return Propagated::Conflict;
            }
            let entry = Entry {
                serial,
                source: Arc::downgrade(a),
                waiting: Some(a.clone()),
                src_block: mv.src_block,
                lo: mv.lo,
                hi: mv.hi,
                alias: mv.alias,
                frame: crate::frame::current(),
            };
            if blocks.insert(block, entry).is_some() {
                replaced = true;
                add(REPLACED, 1);
            } else {
                AHEAD_NOW.fetch_add(1, Ordering::Relaxed);
            }
            self.ahead.n.store(blocks.len(), Ordering::Release);
        }
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((self.clone(), block, serial));
        *stamp = (*stamp).max(now);
        let stamped = *stamp;
        drop(copied);
        self.ledger.settle(&[(block, stamped)]);
        self.ahead.given.fetch_add(1, Ordering::Relaxed);
        // (A mark that replaced an earlier one for the same bytes is a block given once: its bytes are counted once.)
        let bytes = if replaced { 0 } else { (hi - lo) as u64 };
        add(DONE, 1);
        add(DONE_BYTES, bytes);
        if mv.alias {
            add(DONE_ALIAS, 1);
            add(DONE_ALIAS_BYTES, bytes);
        }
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
        let (mut cancelled, mut forced, mut bytes) = (0, 0, 0u64);
        for key in keys {
            let (lo, hi) = ((key * PAGE).max(start), ((key + 1) * PAGE).min(end));
            if from <= lo
                && hi <= to
                && let Some(entry) = blocks.remove(&key)
            {
                bytes += (entry.hi - entry.lo) as u64;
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
        add(RETAKEN_BYTES, bytes);
    }

    /// The marks are dropped with no read and no send: the copy is superseded (a newer copy of the same memory took its place and
    /// nothing will use this one), so nothing is owed to it. The queued copies find no mark and are dropped; the count of blocks
    /// ahead goes down with them.
    pub(crate) fn ahead_forget(&self) {
        if self.ahead_n() == 0 {
            return;
        }
        let mut blocks = self.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
        let n = blocks.len() as u64;
        blocks.clear();
        self.ahead.n.store(0, Ordering::Release);
        AHEAD_NOW.fetch_sub(n, Ordering::Relaxed);
    }

    /// The frame block `block`'s mark was made in, and whether its copy on the card is still waiting for its list.
    pub(crate) fn ahead_age(&self, block: usize) -> Option<(u64, bool)> {
        if self.ahead_n() == 0 {
            return None;
        }
        self.ahead
            .blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&block)
            .map(|e| (e.frame, e.waiting.is_some()))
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
    // What the lever saved: the bytes marked, less those a refresh took again from title memory anyway.
    let avoided = (c[DONE_BYTES] - c[RETAKEN_BYTES]).max(0.0);
    let left_out = c[NOT_LEARNED] + c[INELIGIBLE] + c[BUSY] + c[NOT_HELD] + c[DIRTY_B] + c[DIRTY_A] + c[FULL] + c[CONFLICT];
    tracing::info!(
        "landed blocks given to the twin copies on the card per frame (VICTORY_LAND_PROPAGATE={} VICTORY_LAND_PROPAGATE_ALIAS={}): {:.0} blocks looked at, {:.0} with no twin, {:.0} twins at the title's address + {:.0} at other views of the pages ({:.0} views looked at, {:.0} of them the source's own); no byte in common {:.0}; fell back to the refresh from title memory {:.0} twins, {:.2} MB: {:.0} not seen to take landed pages, {:.0} not eligible (shaders write them, in place, keep stores, not watched, hashed, ranges pending), {:.0} lock busy, {:.0} not current for the block, {:.0} with bytes of the twin's waiting to go up, {:.0} with bytes of the source's waiting to go up, {:.0} queue full, {:.0} another mark of the block stands; given {:.0} blocks, {:.2} MB ({:.0} at other views, {:.2} MB; {:.0} replaced an earlier copy); recorded {:.1} copies, {:.0} blocks, {:.2} MB on the card ({:.2} MB at other views); marks dropped by a refresh {:.0} before the copy was recorded and {:.0} after, {:.2} MB of them taken from title memory anyway, {:.2} MB of the bytes given not taken again; {:.0} pending found dropped; settled whole {:.0} blocks, {:.2} MB; {} blocks ahead now; the landing jobs' time looking for twins {:.2} ms",
        u8::from(on()),
        u8::from(alias_on()),
        c[BLOCKS],
        c[NO_TWIN],
        c[TWINS],
        c[TWINS_ALIAS],
        c[VIEWS_LOOKED],
        c[SELF_VIEW],
        c[NO_COMMON],
        left_out,
        mb(c[FALLBACK_BYTES]),
        c[NOT_LEARNED],
        c[INELIGIBLE],
        c[BUSY],
        c[NOT_HELD],
        c[DIRTY_B],
        c[DIRTY_A],
        c[FULL],
        c[CONFLICT],
        c[DONE],
        mb(c[DONE_BYTES]),
        c[DONE_ALIAS],
        mb(c[DONE_ALIAS_BYTES]),
        c[REPLACED],
        c[RECORDED],
        c[RECORDED_BLOCKS],
        mb(c[RECORDED_BYTES]),
        mb(c[RECORDED_ALIAS_BYTES]),
        c[CANCELLED],
        c[FORCED],
        mb(c[RETAKEN_BYTES]),
        mb(avoided),
        c[DROPPED],
        c[SETTLED],
        mb(c[SETTLED_BYTES]),
        AHEAD_NOW.load(Ordering::Relaxed),
        c[US] / 1000.0,
    );
}

#[cfg(test)]
impl Shadow {
    /// For tests: block `block` of this copy is noted ahead, given bytes from `source` (the whole block, no copy waiting).
    pub(crate) fn ahead_mark_for_test(&self, block: usize, source: &Arc<Shadow>) {
        let mut blocks = self.ahead.blocks.lock().unwrap_or_else(|e| e.into_inner());
        blocks.insert(
            block,
            Entry { serial: 0, source: Arc::downgrade(source), waiting: None, src_block: block, lo: 0, hi: PAGE, alias: false, frame: 0 },
        );
        AHEAD_NOW.fetch_add(1, Ordering::Relaxed);
        self.ahead.n.store(blocks.len(), Ordering::Release);
    }
}

#[cfg(test)]
mod strict_skip_tests {
    use super::*;

    /// REVIEW85 S2-3, the merge trap: the strict whole-block check (`VICTORY_REFRESH_CHECK=1`, `shadow::strict`) must leave a block
    /// that is ahead to `look_ahead_blocks`. Its CPU side is stale by design, so the strong check would say CONFIRMED STALE for every
    /// ahead block the title does not rewrite. The check takes such a block as looked at (true, nothing compared, nothing counted); a
    /// block that is not ahead, in memory the guards do not hold, is left to the sampled look (false).
    #[test]
    fn the_strict_check_leaves_a_block_that_is_ahead_to_its_own_look() {
        let mem = vec![0u8; 12 * PAGE].leak();
        let base = (mem.as_ptr() as usize).next_multiple_of(PAGE);
        let (twin, source) = (
            Shadow::unbacked(base as u64, base as *mut u8, 4 * PAGE as u64, true),
            Shadow::unbacked((base + 6 * PAGE) as u64, (base + 6 * PAGE) as *mut u8, 4 * PAGE as u64, true),
        );
        let block = base / PAGE + 1;
        twin.ahead_mark_for_test(block, &source);
        assert!(twin.is_ahead(block) && !twin.is_ahead(block - 1));
        // (The counters are shared with the tests that run at the same time: the look is judged by what it answers.)
        assert!(twin.strict_block(block * PAGE, (block + 1) * PAGE, u64::MAX, "test"), "an ahead block is left to its own look");
        assert!(!twin.strict_block((block - 1) * PAGE, block * PAGE, u64::MAX, "test"), "a block that is not ahead goes to the sampled look");
        assert!(!twin.strict_block((block + 1) * PAGE, (block + 2) * PAGE, u64::MAX, "test"));
        // A block that stops being ahead is looked at like any other.
        twin.ahead_clear(block * PAGE, (block + 1) * PAGE);
        assert!(!twin.is_ahead(block));
        assert!(!twin.strict_block(block * PAGE, (block + 1) * PAGE, u64::MAX, "test"));
    }
}

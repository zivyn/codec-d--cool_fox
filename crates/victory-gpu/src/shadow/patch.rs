//! A landing brings the other copies of the memory it wrote up to date, while the bytes are in the cache
//! (`VICTORY_LAND_PATCH`, off; live in the A/B).
//!
//! What shaders wrote to a copy A goes into title memory and into A's CPU side by one merge, and A is told it holds
//! the block ([`Shadow::landed`]) when the landing went in beside the guards. A copy B over the same title memory (a
//! view's window, a buffer inside the heap's, a copy of a buffer view's bytes) is not: the journal notes the block as
//! written, and B's next refresh reads the pages from title memory again, cold, a frame later, on the lane or the
//! kept threads.
//!
//! Here the thread that landed the pages, at the end of its job ([`crate::land::Notes::flush_patching`]), takes them
//! into each B that was current for the block before the landing and is seen to take landed pages each frame
//! ([`Shadow::learned`]), with [`Shadow::take`], the routine the refresh uses, and stamps B as it stamps A. B's next
//! refresh finds the block written at a number that is not above B's stamp and reads nothing.
//!
//! Why no byte is lost (the order is the argument; the tests are in `host/refresh_tests.rs` and `shadow/patch.rs`):
//! * B is current for the block before the landing: its stamp is at or above the number of the block's last write
//!   before ours (`before`) and the block holds no write nobody was told of (`clean`, or `block_published`): the
//!   same condition as for A. What B holds then is title memory as it was.
//! * The bytes the landing put in are in title memory when it is noted (the note is made after them); the patch is
//!   made after the note, so it reads title memory with them. The stamp is the note's number.
//! * A write of the title's to the block after the note has a number above it, so B takes it again, whether the
//!   patch read it or not. A write before the note that nobody was told of is what `before`/`clean` rule out.
//! * Another landing that put bytes into the block and noted them above ours is above B's stamp too: taken again. One
//!   noted below ours is below `before`, so B held it already or was not current.
//! * B's lock of stamps is taken for the patch with `try_lock`: a refresh of B that is under way holds it for its
//!   whole read, and what it stamps is a number from before our note, so the block is taken again. Nothing waits.
//! * Only copies shaders were never declared to write are patched (nothing of theirs is pending or owed to the
//!   card's compare) and only memory the journal drives (`watched`).

#[cfg(not(test))]
use super::overlap_index_if;
use super::{OverlapIndex, PAGE, Shadow};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// What the patch counts, since the last frame-rate line.
pub(crate) static COUNT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Blocks with a note a patch was looked for.
pub(crate) const BLOCKS: usize = 0;
/// Copies over them, after the told lander is left out.
pub(crate) const OVER: usize = 1;
/// ... of those left out: not seen to take landed pages lately; in place, written by shaders or not driven by the
/// journal; its lock busy; not current for the block.
pub(crate) const NOT_LEARNED: usize = 2;
pub(crate) const INELIGIBLE: usize = 3;
pub(crate) const BUSY: usize = 4;
pub(crate) const NOT_HELD: usize = 5;
/// Copies patched, the 4 KiB pages and bytes taken, and microseconds.
pub(crate) const PATCHED: usize = 6;
pub(crate) const PAGES: usize = 7;
pub(crate) const BYTES: usize = 8;
pub(crate) const US: usize = 9;
/// With `VICTORY_LAND_PATCH=2` (count only): the copies, pages and bytes that would have been.
pub(crate) const WOULD: usize = 10;
pub(crate) const WOULD_PAGES: usize = 11;
pub(crate) const WOULD_BYTES: usize = 12;
/// Index of the copies made, and microseconds.
pub(crate) const INDEXED: usize = 13;
pub(crate) const INDEX_US: usize = 14;
/// Refreshes that took pages a landing wrote (what a copy learns from).
pub(crate) const LEARNED: usize = 15;

pub(crate) fn add(which: usize, n: u64) {
    if n > 0 {
        COUNT[which].fetch_add(n, Ordering::Relaxed);
    }
}

/// A copy that took landed pages is patched while it was asked about in this many frames.
const LATELY: u64 = 3;

/// How old the index of copies may be (the copies are made a few a frame; one made after is not patched and takes the
/// pages as before).
#[cfg(not(test))]
const INDEX_MS: u128 = 50;

#[cfg(not(test))]
static INDEX: Mutex<Option<(std::time::Instant, Arc<OverlapIndex>)>> = Mutex::new(None);

/// The copies there are, as of a few ms ago.
#[cfg(not(test))]
pub(crate) fn index() -> Arc<OverlapIndex> {
    let mut held = INDEX.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, index)) = held.as_ref()
        && at.elapsed().as_millis() < INDEX_MS
    {
        return index.clone();
    }
    let began = std::time::Instant::now();
    // Only the copies seen to take landed pages: the index answers by a walk back over every copy that starts before
    // a block, which is long when one copy is a view of the whole heap.
    let index = Arc::new(overlap_index_if(|c| c.learned()));
    add(INDEXED, 1);
    add(INDEX_US, began.elapsed().as_micros() as u64);
    *held = Some((std::time::Instant::now(), index.clone()));
    index
}

/// In the tests the copies are the ones they name ([`register`]): unbacked copies are in none of the maps.
#[cfg(test)]
pub(crate) fn index() -> Arc<OverlapIndex> {
    let copies = EXTRA.lock().unwrap_or_else(|e| e.into_inner());
    Arc::new(OverlapIndex::of_copies(&copies))
}

#[cfg(test)]
static EXTRA: Mutex<Vec<Arc<Shadow>>> = Mutex::new(Vec::new());

/// For tests: `copy` is one of the copies a landing looks for.
#[cfg(test)]
pub(crate) fn register(copy: &Arc<Shadow>) {
    EXTRA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(copy.clone());
}

/// What became of a copy a block was patched into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Patched {
    /// Taken: 4 KiB pages, bytes.
    Done(u64, u64),
    NotLearned,
    Ineligible,
    Busy,
    NotHeld,
}

impl Shadow {
    /// A refresh of this copy took pages a landing wrote: it is to be patched from now on, as long as it is asked
    /// about (a patch takes away what taught it).
    pub(super) fn learn_landed(&self) {
        if self.landed_taken.swap(1, Ordering::Relaxed) == 0 {
            add(LEARNED, 1);
        }
    }

    /// Whether a refresh of this copy took landed pages, and the copy was asked about in the last frames.
    pub(crate) fn learned(&self) -> bool {
        let at = self.looked.load(Ordering::Relaxed);
        self.landed_taken.load(Ordering::Relaxed) != 0
            && at != 0
            && crate::frame::current() < at + LATELY
    }

    /// For tests: as if a refresh had taken landed pages.
    #[cfg(test)]
    pub(crate) fn learn_now(&self) {
        self.landed_taken.store(1, Ordering::Relaxed);
        self.looked
            .store(crate::frame::current() + 1, Ordering::Relaxed);
    }

    /// For tests: the stamp of 64 KiB block `block`.
    #[cfg(test)]
    pub(crate) fn stamp_of(&self, block: usize) -> u64 {
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        block
            .checked_sub(self.start as usize / PAGE)
            .and_then(|p| copied.get(p).copied())
            .unwrap_or(0)
    }

    /// Takes the 4 KiB `pages` (by number, all in 64 KiB block `block`) a landing noted with number `now` (`before`
    /// the number of the block's last write before it; `clean`: see the file) into this copy, and stamps the block
    /// `now`, if the copy was current for it. With `count_only` nothing is taken or stamped.
    pub(crate) fn patch_landed(
        &self,
        block: usize,
        pages: &[usize],
        before: u64,
        now: u64,
        clean: bool,
        count_only: bool,
    ) -> Patched {
        if self.place.is_some()
            || self.written.load(Ordering::Relaxed)
            || !matches!(self.watched.load(Ordering::Relaxed), 1 | super::GUARDED)
        {
            return Patched::Ineligible;
        }
        if !self.learned() {
            return Patched::NotLearned;
        }
        // (Given the block on the card by a propagation: its CPU side is not title memory's, and a patch would take part of
        // the block from title memory over the bytes of that copy.)
        if self.is_ahead(block) {
            return Patched::NotHeld;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let Some(unit) = block.checked_sub(start / PAGE) else {
            return Patched::NotHeld;
        };
        // Held to the end: shaders cannot be declared to write the copy while its bytes are taken (neither lock is
        // waited for).
        let pending = match self.pending.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Patched::Busy,
        };
        if !pending.is_empty() {
            return Patched::Ineligible;
        }
        let mut copied = match self.copied.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Patched::Busy,
        };
        let Some(stamp) = copied.get_mut(unit) else {
            return Patched::NotHeld;
        };
        // The condition [`Shadow::landed`] makes for the copy landed through.
        if *stamp == 0 || *stamp < before || !(clean || crate::watch::block_published(block)) {
            return Patched::NotHeld;
        }
        // The pages' bytes inside the copy, adjacent pages as one run.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &page in pages {
            let (from, to) = ((page * 4096).max(start), ((page + 1) * 4096).min(end));
            if from >= to {
                continue;
            }
            match runs.last_mut() {
                Some(last) if last.1 == from => last.1 = to,
                _ => runs.push((from, to)),
            }
        }
        let bytes: usize = runs.iter().map(|r| r.1 - r.0).sum();
        if count_only {
            return Patched::Done(bytes.div_ceil(4096) as u64, bytes as u64);
        }
        for &(from, to) in &runs {
            self.take(from, to, true);
        }
        *stamp = (*stamp).max(now);
        let stamped = *stamp;
        self.ledger.settle(&[(block, stamped)]);
        Patched::Done(bytes.div_ceil(4096) as u64, bytes as u64)
    }
}

/// The line for the frame-rate line: what the patch did, per frame.
pub(crate) fn line(frames: f64) {
    let c: Vec<f64> = COUNT
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |bytes: f64| bytes / (1 << 20) as f64;
    let text = format!(
        concat!(
            "landed pages taken into the other copies per frame (VICTORY_LAND_PATCH={}): {:.0} blocks noted, ",
            "{:.0} copies over them; left out: {:.0} not seen to take landed pages, {:.0} in place or written by ",
            "shaders or not driven by the journal, {:.0} with their lock busy, {:.0} not current for the block; ",
            "patched {:.0} copies, {:.0} pages, {:.2} MB in {:.2} ms of the landing threads' time; counted only ",
            "(=2) {:.0} copies, {:.0} pages, {:.2} MB; {:.0} copies learned (took landed pages); the index of the ",
            "copies made {:.2} times, {:.2} ms"
        ),
        crate::land::patch_mode(),
        c[BLOCKS],
        c[OVER],
        c[NOT_LEARNED],
        c[INELIGIBLE],
        c[BUSY],
        c[NOT_HELD],
        c[PATCHED],
        c[PAGES],
        mb(c[BYTES]),
        c[US] / 1000.0,
        c[WOULD],
        c[WOULD_PAGES],
        mb(c[WOULD_BYTES]),
        c[LEARNED],
        c[INDEXED],
        c[INDEX_US] / 1000.0,
    );
    tracing::info!("{text}");
}

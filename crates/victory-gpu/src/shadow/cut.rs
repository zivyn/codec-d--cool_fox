//! One span of a copy refreshed in pieces by several threads (`VICTORY_REFRESH_PIECES`, [`crate::host::pieces`]).
//!
//! A refresh of `[from, to)` of a copy is one `update`: the write watch is asked about the range, the pages the title
//! wrote since the copy took them are found, and the copy's lock is held while they are taken. When the range is long
//! and has many pages to take, that one call is the longest piece of work of the flush, and the submitting thread waits
//! for it whole. Cut at page lines into pieces, the calls overlap: what each does before it takes the copy's lock (the
//! asking, the guards, the ledger's list) runs on its own thread, and the pages are taken under the lock in turn, each
//! piece's long runs on several threads as they always are (`take_all`).
//!
//! What a call of `copy_stale` does after it has taken its pages is to note that "the range was taken whole as of the
//! asking `now`" (`ranged`, `whole`): the next look at the same range, which is the whole span again, needs it (the
//! pages a span holds only in part are never noted in `copied`). A piece has it noted on its own note ([`CutNote`]) in
//! its place, and when every piece is done, if they took all of the span, one range for the whole span is put in
//! `ranged`, under the oldest of the askings the pieces were made under ([`Shadow::finish_cut`]). A page written
//! after that asking stays stale to the next look, as it does for one call.

use super::*;
use std::cell::Cell;

/// What the pieces of one span took: the oldest asking any of them took its pages under, the bytes of the span that went
/// through `copy_stale` (it is all of them only when no piece met a range shaders are writing and none was copied whole
/// by another way), and the microseconds the pieces took, summed.
pub(crate) struct CutNote {
    now: AtomicU64,
    bytes: AtomicU64,
    us: AtomicU64,
}

impl Default for CutNote {
    fn default() -> CutNote {
        CutNote {
            now: AtomicU64::new(u64::MAX),
            bytes: AtomicU64::new(0),
            us: AtomicU64::new(0),
        }
    }
}

thread_local! {
    /// The note of the piece this thread is refreshing (null: none, a refresh of a whole span).
    static NOTE: Cell<*const CutNote> = const { Cell::new(std::ptr::null()) };
}

impl CutNote {
    /// Runs `refresh` (an `update` of a piece) with this note standing for the thread: the `copy_stale` it makes puts what it
    /// took here and not in the copy's `ranged`.
    pub(crate) fn wrap<R>(&self, refresh: impl FnOnce() -> R) -> R {
        struct Restore(*const CutNote);
        impl Drop for Restore {
            fn drop(&mut self) {
                NOTE.with(|note| note.set(self.0));
            }
        }
        let _restore = Restore(NOTE.with(|note| note.replace(self)));
        refresh()
    }

    /// The microseconds the pieces took, summed.
    pub(crate) fn add_us(&self, us: u64) {
        self.us.fetch_add(us, Ordering::Relaxed);
    }

    /// A `copy_stale` of `[from, to)` under the asking `now` went through the note.
    fn took(&self, from: usize, to: usize, now: u64) {
        self.bytes.fetch_add((to - from) as u64, Ordering::Relaxed);
        self.now.fetch_min(now, Ordering::Relaxed);
    }
}

/// Whether a piece's note stands for this thread (its refresh is a piece of a longer span: [`CutNote`]).
pub(super) fn standing() -> bool {
    NOTE.with(|note| !note.get().is_null())
}

/// Whether a piece's note is standing for this thread; if so the range `[from, to)` taken under `now` is put there.
pub(super) fn noted(from: usize, to: usize, now: u64) -> bool {
    NOTE.with(|note| {
        let note = note.get();
        // SAFETY: set by `CutNote::wrap` from a note that outlives the call that wraps, and reset when it ends.
        match unsafe { note.as_ref() } {
            Some(note) => {
                note.took(from, to, now);
                true
            }
            None => false,
        }
    })
}

impl Shadow {
    /// Whether a span of this copy may be cut: it is not a copy in place, no range is declared to shaders (a piece that meets
    /// one refreshes only the gaps around it, and the pieces do not add up to the span), and its memory is write-watched (a
    /// range of memory that is not is taken whole, and the memo of the last range taken whole, `quiet`, is of a whole span).
    pub(crate) fn may_be_cut(&self) -> bool {
        self.place.is_none()
            && self.pending_n.load(Ordering::Acquire) == 0
            && self.watched.load(Ordering::Relaxed) != NOT_WATCHED
            && !self.gpu_only.load(Ordering::Acquire)
    }

    /// Every piece of `[from, to)` is done: the copy's refresh time follows what they took in all (one call's time, as
    /// the next flush predicts the span by it), and if they took all of the span the span is noted as taken whole under
    /// the oldest asking they were made under. Returns whether it was noted.
    pub(crate) fn finish_cut(&self, from: usize, to: usize, note: &CutNote) -> bool {
        self.note_refresh_cost(note.us.load(Ordering::Relaxed));
        let (now, bytes) = (
            note.now.load(Ordering::Relaxed),
            note.bytes.load(Ordering::Relaxed),
        );
        if now == u64::MAX || bytes != (to - from) as u64 || !crate::watch::light() {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        // (The copy's lock first, as `copy_stale` holds it where it notes the range.)
        let _copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        ranged[0] = (from, to, now);
        if to - from >= ranged[1].1 - ranged[1].0 {
            ranged[1] = (from, to, now);
        }
        crate::dirtylane::publish_ranged(self.ledger.slot(), &ranged);
        if from <= start && to >= end {
            self.whole.fetch_max(now, Ordering::Release);
        }
        true
    }
}

#[cfg(test)]
impl Shadow {
    /// For the tests: the asking after which a range that holds `[from, to)` was taken whole (0: none is known).
    pub(crate) fn ranged_under(&self, from: usize, to: usize) -> u64 {
        let _copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        self.ranged(from, to)
    }
}

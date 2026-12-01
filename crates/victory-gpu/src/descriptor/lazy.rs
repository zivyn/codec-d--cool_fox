//! The title's descriptor writes that make no host view on the title's thread (`VICTORY_BINDLESS_LAZY=1`; BIND3, stage S5).
//!
//! A title thread that writes a descriptor (`Create*View`, a copy of descriptors) does two things in our code: it writes
//! the 12-byte record (`[VIEW_TAG, entry, generation]`, which names the view in the table of views: the **raw
//! descriptor**), and it mirrors the slot (`HostHeap::mirror`): the slot's lock, the view looked up twice, the notes for
//! the passes (queue of textures, spans of placed textures, strides), a host view created into a staging slot, copied
//! into the shader-visible heap, and the resource the slot holds let go of (TITLE6-D1: 99 thread-ms a frame in 18,144
//! calls, ~20 ms of the title's own frame of 84, most of it waiting for those locks).
//!
//! With the switch on, a write that reaches a slot of the host's title slots does only the first part and marks the
//! slot dirty ([`Dirty`], one bit a slot, no lock). The mirror the title would have made is made later, **by the same
//! `HostHeap::mirror` and so with the same effects**, by whoever comes first:
//! - the heap-sync thread's rounds (`descriptor::sync_round`), the early ones every few milliseconds while the title
//!   records and the one every submission waits for, which is where the records the title copied in as bytes are made
//!   already: every list a submission sends runs after a round that began after the title's call;
//! - a pass that reads what the mirror notes (the pass over buffer views, the pass over textures, the structures'
//!   addresses): [`Heap::flush_lazy`](super::Heap::flush_lazy) first;
//! - a draw that reads the slot through a table (`HostHeap::mirror` for a draw): it reads the record, not the dirty
//!   bit, and makes the slot if it is not made from it.
//!
//! What this keeps:
//! - **A table built after the title's write sees the new descriptor.** A table reads the record in title memory, which
//!   is written at once (the S1 store keys by it; a slot of the title's own heap is made by the draw from it).
//! - **A list already recorded keeps the old one.** The title no longer rewrites a shader-visible slot in place; the
//!   rewrite is a round's, as one for a record copied as bytes has always been, and a table's slots hold their own
//!   copies.
//! - **Null.** A record that names no view (zeros, a released resource) is mirrored to null by the same call.
//! - **Equal state.** The mirror compares the slot with the record as it stands when it runs: a slot written twice
//!   before a round is made once, from the last record; a slot written back to what it was made from is found made.
//! - Slots past the host's title slots (pinned in dynamic slots) and sampler heaps are not left lazily.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

/// The slots of a heap written since a round last took them.
#[derive(Default)]
pub(crate) struct Dirty {
    words: Vec<AtomicU64>,
    /// Something may be set (a round that finds it clear does not look at the words).
    any: AtomicBool,
}

impl Dirty {
    pub(crate) fn new(count: usize) -> Dirty {
        let mut words = Vec::new();
        words.resize_with(count.div_ceil(64), Default::default);
        Dirty { words, any: AtomicBool::new(false) }
    }

    /// `slot` is dirty; whether it was clean.
    pub(crate) fn mark(&self, slot: u32) -> bool {
        let Some(word) = self.words.get(slot as usize / 64) else {
            return true;
        };
        let bit = 1u64 << (slot % 64);
        let was = word.fetch_or(bit, AcqRel);
        // After the bit: a round that takes the flag finds it.
        if !self.any.load(Relaxed) {
            self.any.store(true, Release);
        }
        was & bit == 0
    }

    /// Whether `slot` is dirty now.
    pub(crate) fn test(&self, slot: u32) -> bool {
        self.words.get(slot as usize / 64).is_some_and(|word| word.load(Acquire) & (1u64 << (slot % 64)) != 0)
    }

    /// Whether a round has something to look for.
    #[cfg(test)]
    pub(crate) fn pending(&self) -> bool {
        self.any.load(Acquire)
    }

    /// The dirty slots in order, and none is left (a slot marked meanwhile is the next one's).
    pub(crate) fn take(&self) -> Vec<u32> {
        let mut out = Vec::new();
        // The flag first: a mark after it sets it again.
        if !self.any.swap(false, AcqRel) {
            return out;
        }
        for (n, word) in self.words.iter().enumerate() {
            if word.load(Relaxed) == 0 {
                continue;
            }
            let mut bits = word.swap(0, AcqRel);
            while bits != 0 {
                out.push(n as u32 * 64 + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
        out
    }

    /// Slots a round took and did not make (it was told to leave the rest to a submission's).
    pub(crate) fn put_back(&self, slots: &[u32]) {
        for &slot in slots {
            self.mark(slot);
        }
    }
}

/// The counts of a frame ([`line`]).
pub(crate) const MARKED: usize = 0;
/// Writes found made from that very record already (nothing to leave).
pub(crate) const KNOWN: usize = 1;
/// Writes over a slot that was dirty already (made once for both).
pub(crate) const SAME: usize = 2;
/// Slots made by a round, and the nanoseconds the rounds spent on them.
pub(crate) const ROUND: usize = 3;
pub(crate) const ROUND_NS: usize = 4;
/// Slots made by a pass that came first ([`Heap::flush_lazy`](super::Heap::flush_lazy)).
pub(crate) const PASS: usize = 5;
/// Slots a draw found dirty and made itself before a round did.
pub(crate) const DRAW: usize = 6;
/// The nanoseconds the passes that came first spent making those slots (on their own threads: a list translator's or the lane's).
pub(crate) const PASS_NS: usize = 7;
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// `VICTORY_BINDLESS_LAZY=1`: a title thread's descriptor write leaves the mirroring of the slot to a round (live in an A/B).
pub(crate) fn mode() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_LAZY.with(std::cell::Cell::get) {
        return forced;
    }
    crate::ab::live_flag!("VICTORY_BINDLESS_LAZY")
}

#[cfg(test)]
thread_local! {
    /// What [`mode`] says on this thread (a test's own: tests on other threads run with the real one).
    pub(crate) static TEST_LAZY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// With the frame line: what the title's writes left to the rounds, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let [marked, known, same, round, ns, pass, draw, pass_ns] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    if marked + known + round + pass + draw == 0 {
        return;
    }
    tracing::info!(
        "title descriptor writes left to the rounds (VICTORY_BINDLESS_LAZY=1): per frame {:.0} writes left (the slot made after), \
         {:.0} found made from that record, {:.0} written again before a round (made once); made by rounds {:.0} in {:.2} ms, \
         by a pass that came first {:.1} in {:.2} ms (on the pass's own thread), by a draw that read the slot first {:.1}",
        marked as f64 / frames,
        known as f64 / frames,
        same as f64 / frames,
        round as f64 / frames,
        ns as f64 / 1e6 / frames,
        pass as f64 / frames,
        pass_ns as f64 / 1e6 / frames,
        draw as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_marked_is_taken_once_and_in_order() {
        let dirty = Dirty::new(300);
        assert!(!dirty.pending());
        assert!(dirty.take().is_empty());
        for slot in [200, 3, 64, 63, 299] {
            assert!(dirty.mark(slot), "{slot} was clean");
        }
        assert!(!dirty.mark(63), "63 was dirty already");
        assert!(dirty.pending() && dirty.test(64) && !dirty.test(65));
        assert_eq!(dirty.take(), [3, 63, 64, 200, 299]);
        assert!(!dirty.pending() && !dirty.test(64));
        assert!(dirty.take().is_empty());
        // A slot past the set is not kept (the caller made it as before).
        assert!(dirty.mark(100_000));
        assert!(dirty.take().is_empty());
    }

    #[test]
    fn slots_put_back_come_again_and_a_mark_during_a_take_is_not_lost() {
        let dirty = Dirty::new(4096);
        dirty.mark(10);
        dirty.mark(11);
        let taken = dirty.take();
        dirty.put_back(&taken[1..]);
        assert_eq!(dirty.take(), [11]);
        // Writers and a taker: every mark is taken exactly once or is still set at the end.
        let taken = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for t in 0..4u32 {
                let dirty = &dirty;
                scope.spawn(move || {
                    for n in 0..4000u32 {
                        dirty.mark((n * 7 + t) % 4096);
                    }
                });
            }
            let taker = scope.spawn(|| {
                for _ in 0..200 {
                    taken.lock().unwrap().extend(dirty.take());
                    std::thread::yield_now();
                }
            });
            taker.join().unwrap();
        });
        taken.lock().unwrap().extend(dirty.take());
        let mut taken = taken.into_inner().unwrap();
        taken.sort_unstable();
        taken.dedup();
        let want: std::collections::BTreeSet<u32> = (0..4u32).flat_map(|t| (0..4000u32).map(move |n| (n * 7 + t) % 4096)).collect();
        assert_eq!(taken, want.into_iter().collect::<Vec<_>>(), "every slot written was taken");
    }
}

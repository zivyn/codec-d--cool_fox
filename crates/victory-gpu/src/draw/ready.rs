//! Table entries a list already brought up to date for the same record (`VICTORY_TABLE_READY`).
//!
//! The title's tables of one object differ from the ones of the object before it in a few entries: of the ~14 shader
//! views a table of a mesh dispatch reads, 80 % are the very records the call before it read (PERF profile PROF1-P1:
//! the 4,600 indirect executions of a frame cost ~113 ms of the list threads' CPU, 89 % of it in `State::bind`; of
//! that the entries of the tables are the biggest part). For each entry that is a shader view, `State::tables` asked the
//! heap for the view the record names (`mirror`, or `descriptor::view` for a table the list made before) and went
//! through [`super::readable`] again, though nothing in the list had changed since the last time.
//!
//! A list that did it once for a record does not do it again while it stays true what it was done under: the same
//! record (the key is the view's index and generation), the list's epoch (`HostList::epoch`: no texture state, twin or
//! refresh changed since), the world of the copies of title memory (`shadow::world`), and the depth target the draw
//! only tests. For a slot read in place, also the frame (the heap marks a slot read once a frame) and that the host's
//! slot is still the one made from that record (`HostHeap::mirror_known`: another view of the same memory may have
//! unmade it). A shader view only: what a store through a view declares is for each dispatch, and a constant buffer
//! is copied for each draw. This is the rule the views a list made once already follow (`Listed::ready`), for the
//! entries it did not reach.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::UsedResource;

use super::{HostList, State, TESTED_DEPTH, View, readable};

/// `VICTORY_TABLE_READY=1`: live in the A/B (diagnostics builds). Off by default.
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_TABLE_READY")
}

/// Entries of the memo (a power of two): the slot of an entry is made of its handle, a newer one takes the place of an
/// older at the same slot.
const SLOTS: usize = 256;

/// What a list did for the record at one table entry.
#[derive(Clone, Copy, Default)]
pub(super) struct Ready {
    /// The title's address of the entry (0: the slot holds nothing).
    pub(super) handle: u64,
    /// The record: its view's generation and index.
    pub(super) key: u64,
    pub(super) epoch: u64,
    pub(super) world: u64,
    /// The frame, for what the heap counts once a frame.
    pub(super) frame: u64,
    /// The depth target the draw only tested, and whether the view was of it.
    pub(super) tested: usize,
    pub(super) depth: bool,
    /// The heap's slot of the entry was marked read ([`super::State::table_entry`]).
    pub(super) tabled: bool,
}

/// What a skip is asked under.
#[derive(Clone, Copy)]
pub(super) struct Now {
    pub(super) epoch: u64,
    pub(super) world: u64,
    pub(super) frame: u64,
    pub(super) tested: usize,
}

impl Now {
    pub(super) fn of(list: &HostList) -> Now {
        Now {
            epoch: list.epoch(),
            world: crate::shadow::world(),
            frame: crate::frame::current(),
            tested: TESTED_DEPTH.get().0,
        }
    }
}

/// What a list remembers, by the title's address of the entry.
#[derive(Default)]
pub(super) struct Memo {
    slots: Vec<Ready>,
    /// Asked and skipped, for a slot read in place and for a table the list made before; then the tables a
    /// draw's stages ask for: made now, the slots of those, found made before, of those skipped whole; and the entries
    /// read in place of any kind.
    counts: [u64; 9],
}

/// Asked and skipped, per frame, of all lists: [`Memo::counts`].
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

impl Memo {
    fn slot(handle: u64) -> usize {
        ((handle >> 5) ^ (handle >> 13)) as usize & (SLOTS - 1)
    }

    /// Whether the entry at `handle` was brought up to date for `key` under what is now; and, if so, whether that
    /// read the depth target the draw only tests. `direct`: the entry is read in place, with its slot marked.
    pub(super) fn hit(&mut self, handle: u64, key: u64, now: &Now, direct: bool) -> Option<bool> {
        self.counts[if direct { 0 } else { 2 }] += 1;
        let r = self.slots.get(Self::slot(handle))?;
        let same = r.handle == handle
            && r.key == key
            && r.epoch == now.epoch
            && r.world == now.world
            && r.tested == now.tested
            && (!direct || r.tabled && r.frame == now.frame);
        if same {
            self.counts[if direct { 1 } else { 3 }] += 1;
        }
        same.then_some(r.depth)
    }

    /// `by` more of count `i` ([`Memo::counts`]).
    pub(super) fn count(&mut self, i: usize, by: u64) {
        self.counts[i] += by;
    }

    pub(super) fn note(&mut self, r: Ready) {
        if self.slots.is_empty() {
            self.slots.resize(SLOTS, Ready::default());
        }
        self.slots[Self::slot(r.handle)] = r;
    }

    /// The list ran, or began again: what was brought up to date is not any more.
    pub(super) fn clear(&mut self) {
        self.slots.clear();
    }
}

impl Drop for Memo {
    fn drop(&mut self) {
        for (total, n) in COUNTS.iter().zip(&self.counts) {
            if *n > 0 {
                total.fetch_add(*n, Ordering::Relaxed);
            }
        }
    }
}

/// With the frame line: the entries asked for and skipped per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let [direct, direct_skipped, known, known_skipped, made, slots, found, once, entries] =
        [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64);
    if direct + known + made + found + entries == 0.0 {
        return;
    }
    let share = |asked: f64, skipped: f64| if asked > 0.0 { 100.0 * skipped / asked } else { 0.0 };
    tracing::info!(
        "tables of the draws per frame: {:.0} made afresh ({:.1} slots each), {:.0} found made before ({:.0} of them left out whole), {:.0} entries read in place;          shader views brought up to date again (VICTORY_TABLE_READY): {:.0} read in place, {:.0} skipped ({:.0}%); {:.0} in tables made before, {:.0} skipped ({:.0}%)",
        made / frames,
        if made > 0.0 { slots / made } else { 0.0 },
        found / frames,
        once / frames,
        entries / frames,
        direct / frames,
        direct_skipped / frames,
        share(direct, direct_skipped),
        known / frames,
        known_skipped / frames,
        share(known, known_skipped),
    );
}

impl State {
    /// The key of a record: its view's generation and index.
    pub(super) fn record_key(words: [u32; 3]) -> u64 {
        u64::from(words[2]) << 32 | u64::from(words[1])
    }

    /// [`readable`] for the shader view `view` of the record `key` at `handle`, and a note of it for the next entry
    /// that reads the same record, if nothing was left undone (a texture whose bytes wait for staging is asked
    /// again). `world` is [`crate::shadow::world`] from before the view was asked for.
    pub(super) fn readable_noted(
        &mut self,
        list: &HostList,
        u: &UsedResource,
        view: &View,
        (handle, key, world): (u64, u64, u64),
        tabled: bool,
    ) {
        let tested = TESTED_DEPTH.get();
        // (What a draw before it left deferred is not this one's.)
        let _ = crate::residency::take_staging_deferred();
        TESTED_DEPTH.set((tested.0, false));
        readable(list, u.kind, view, Some(u));
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested.0, tested.1 || depth));
        if !crate::residency::take_staging_deferred() {
            self.ready.note(Ready { handle, key, epoch: list.epoch(), world, frame: crate::frame::current(), tested: tested.0, depth, tabled });
        }
    }

    /// The call that hit sets what the entry's reading would have: that a view of the tested depth target was read.
    pub(super) fn ready_depth(depth: bool) {
        if depth {
            let tested = TESTED_DEPTH.get();
            TESTED_DEPTH.set((tested.0, true));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> Now {
        Now { epoch: 7, world: 3, frame: 11, tested: 0 }
    }

    fn entry(handle: u64, key: u64, tabled: bool) -> Ready {
        Ready { handle, key, epoch: 7, world: 3, frame: 11, tested: 0, depth: false, tabled }
    }

    #[test]
    fn an_entry_is_skipped_only_under_what_it_was_done_under() {
        let mut memo = Memo::default();
        assert_eq!(memo.hit(0x1000, 5, &now(), false), None, "nothing noted");
        memo.note(entry(0x1000, 5, false));
        assert_eq!(memo.hit(0x1000, 5, &now(), false), Some(false));
        assert_eq!(memo.hit(0x1000, 6, &now(), false), None, "another record at the entry");
        assert_eq!(memo.hit(0x1020, 5, &now(), false), None, "another entry");
        for (what, then) in [
            ("epoch", Now { epoch: 8, ..now() }),
            ("world", Now { world: 4, ..now() }),
            ("depth target", Now { tested: 0x77, ..now() }),
        ] {
            assert_eq!(memo.hit(0x1000, 5, &then, false), None, "{what} moved");
        }
        // A slot read in place also needs its mark and the frame; a table made before does not.
        assert_eq!(memo.hit(0x1000, 5, &now(), true), None, "not marked");
        memo.note(entry(0x1000, 5, true));
        assert_eq!(memo.hit(0x1000, 5, &now(), true), Some(false));
        assert_eq!(memo.hit(0x1000, 5, &Now { frame: 12, ..now() }, true), None, "another frame");
        assert_eq!(memo.hit(0x1000, 5, &Now { frame: 12, ..now() }, false), Some(false), "a table made before is not frame bound");
    }

    #[test]
    fn a_newer_entry_takes_the_place_of_an_older_one_at_its_slot() {
        let mut memo = Memo::default();
        let a = 0x4000_0000u64;
        let b = a + (SLOTS as u64) * 32 * 8;
        // Find a handle that falls on a's slot.
        let b = (0..4096u64).map(|i| a + i * 32).find(|&h| h != a && Memo::slot(h) == Memo::slot(a)).unwrap_or(b);
        memo.note(entry(a, 1, false));
        memo.note(entry(b, 2, false));
        assert_eq!(memo.hit(a, 1, &now(), false), None, "replaced");
        assert_eq!(memo.hit(b, 2, &now(), false), Some(false));
        memo.clear();
        assert_eq!(memo.hit(b, 2, &now(), false), None, "cleared");
    }

    #[test]
    fn a_skip_hands_back_whether_the_tested_depth_target_was_read() {
        let mut memo = Memo::default();
        memo.note(Ready { depth: true, ..entry(0x2000, 9, false) });
        assert_eq!(memo.hit(0x2000, 9, &now(), false), Some(true));
        TESTED_DEPTH.set((0, false));
        State::ready_depth(false);
        assert!(!TESTED_DEPTH.get().1);
        State::ready_depth(true);
        assert!(TESTED_DEPTH.get().1);
        TESTED_DEPTH.set((0, false));
    }

    #[test]
    fn records_make_keys_of_their_index_and_generation() {
        assert_eq!(State::record_key([0xBEEF, 3, 9]), 9u64 << 32 | 3);
        assert_ne!(State::record_key([0xBEEF, 3, 9]), State::record_key([0xBEEF, 3, 10]));
    }
}

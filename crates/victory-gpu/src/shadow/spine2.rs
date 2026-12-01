//! SPINE S2 (`VICTORY_SPINE_SKIP=1`, off; `=2` audit): the part of the skip that reads a copy's own bytes. The decision is
//! [`crate::epoch::decide`], taken in `Shadow::copy_stale`; the writers, the safety argument and the pilot plan are in
//! `tasks\spine2.md` of the work notes.

use super::{PAGE, Shadow};
use crate::epoch::{self, C, Sample, Tally};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

impl Shadow {
    /// Audit (`VICTORY_SPINE_SKIP=2`): the decision said the copy holds the 64 KiB block `page` as title memory has it; the bytes
    /// are compared. `word` is the epoch word the decision read. The compare counts only if the word is the same afterwards and
    /// the guard is still up and published: then no writer was in the window, and a difference is a skip that would have left
    /// the copy stale. Called inside `copy_stale`, with the copy's lock held (`held` is the stamp it reads from the table it
    /// holds, for the log: nothing here takes the copy's lock, a tracing field must not either, CRASH56).
    pub(super) fn spine_audit(
        &self,
        page: usize,
        word: Sample,
        held: u64,
        now: u64,
        tally: &mut Tally,
    ) {
        tally.add(C::AuditPages, 1);
        let Some(differ) = self.differs_at(page * PAGE, (page + 1) * PAGE) else {
            tally.add(C::AuditUnread, 1);
            return;
        };
        let Some(at) = differ else {
            // Equal: a skip would have been right. (Unchanged in the window or not: the bytes are the same.)
            return;
        };
        if epoch::sample(page) != word || crate::watch::epoch_untrusted(page).is_some() {
            tally.add(C::AuditRaced, 1);
            return;
        }
        tally.add(C::AuditWrong, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let said = SAID.fetch_add(1, Relaxed) + 1;
        if said > 16 && !said.is_power_of_two() {
            return;
        }
        let held = format!("Some({held})");
        let detail = self.stale_detail_held(page * PAGE, &held);
        tracing::warn!(
            said,
            copy = self.id,
            copy_start = format_args!("{:#x}", self.start),
            copy_bytes = self.len,
            block = format_args!("{page:#x}"),
            first_difference = format_args!("{at:#x}"),
            copy_holds_by = %held,
            asking = now,
            begun = word.begun(),
            closed = word.closed(),
            on_the_card = self.card.is_some(),
            detail = %detail,
            "SPINE S2 audit: a block the skip would have left alone differs from title memory with the epoch word unmoved and the guard up: a writer the epoch does not see (VICTORY_SPINE_SKIP=2; a skip here would leave the copy stale)"
        );
    }

    /// The address of the first byte of `[at, end)` (inside one block) where the copy differs from title memory: `Some(None)` if
    /// they are equal, `None` if title memory cannot be read.
    fn differs_at(&self, at: usize, end: usize) -> Option<Option<usize>> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let n = end - at;
        // SAFETY: `[at, end)` is a whole page inside the copy (`copy_stale` asks for whole pages of its range only), so these
        // bytes are inside the copy's mapping.
        let copy = unsafe {
            std::slice::from_raw_parts(self.data.add(at - self.start as usize).cast_const(), n)
        };
        TITLE.with(|title| {
            let mut title = title.borrow_mut();
            title.resize(n, 0);
            if !crate::host::read_into(at as *const u8, &mut title[..n]) {
                return None;
            }
            Some((copy != &title[..n]).then(|| {
                at + copy
                    .iter()
                    .zip(title.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0)
            }))
        })
    }
}

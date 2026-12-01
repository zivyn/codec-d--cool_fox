//! SPINE S1 (`VICTORY_EPOCHS=1`, shadow): the parts of the epoch shadow that read a copy's own fields. The walk's own
//! comparison is in `Shadow::copy_stale`; the rest of the design is in [`crate::epoch`].

use super::{PAGE, Shadow};
use crate::epoch::{self, C, Sample, Tally, Verdict};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

impl Shadow {
    /// A lead: the epoch says the block of `page` changed since the copy took it (`stamp` is the copy's stamp for the page),
    /// the walk left the page alone, and the journal has no note above `taken` for it even now. Said in a WARN, the first 16
    /// and then the powers of two. Called inside `copy_stale`, with the copy's lock held: nothing here takes it.
    pub(super) fn epoch_lead(
        &self,
        page: usize,
        stamp: u64,
        taken: u64,
        write: u64,
        word: Option<Sample>,
        took_open: bool,
    ) {
        #[cfg(test)]
        epoch::note_lead(format!(
            "block {page:#x} stamp {stamp} taken {taken} write {write} journal {} guard_up {} asked {} (begun, closed) now {:?} the copy took it while open: {took_open}",
            crate::watch::journal_written(page),
            crate::watch::block_published(page),
            crate::watch::asked_so_far(),
            word.map(|w| (w.begun(), w.closed())),
        ));
        static SAID: AtomicU64 = AtomicU64::new(0);
        let said = SAID.fetch_add(1, Relaxed) + 1;
        if said > 16 && !said.is_power_of_two() {
            return;
        }
        let word = word.map(|w| (w.begun(), w.closed()));
        tracing::warn!(
            said,
            copy = self.id,
            copy_start = format_args!("{:#x}", self.start),
            copy_bytes = self.len,
            block = format_args!("{page:#x}"),
            stamp,
            taken,
            write,
            took_open,
            journal = crate::watch::journal_written(page),
            guard_up = crate::watch::block_published(page),
            asked = crate::watch::asked_so_far(),
            begun_closed = ?word,
            on_the_card = self.card.is_some(),
            "SPINE S1: the epoch of a block says it changed since the copy took it, the walk left it alone, and the journal has no note above the copy's stamp: a lead for a copy that is behind (VICTORY_EPOCHS=1; the epoch of a block moves at every opener, every guard back up and every note of the journal)"
        );
    }

    /// `[from, to)` of this copy was left out of a refresh (a lever, a prune, `nothing_new`: nothing is to be taken there as of
    /// the asking): what the epoch says of each whole page of it. The copy's locks are tried, never waited for (a busy copy is
    /// counted, not looked at).
    pub(crate) fn epoch_span(&self, from: usize, to: usize) {
        if !epoch::on() || !epoch::stats_on() {
            return;
        }
        let began = std::time::Instant::now();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to || self.place.is_some() {
            return;
        }
        let (Ok(copied), Ok(mut seen)) = (self.copied.try_lock(), self.epochs.try_lock()) else {
            epoch::count(C::SpanBusy);
            return;
        };
        let base = start / PAGE;
        seen.fit(copied.len());
        let ranged = self.ranged(from, to);
        let mut tally = Tally::default();
        tally.add(C::Spans, 1);
        for page in from / PAGE..=(to - 1) / PAGE {
            // Whole pages only: a page the span holds in part is not the span's to vouch for.
            if (page * PAGE).max(start) < from || ((page + 1) * PAGE).min(end) > to {
                continue;
            }
            let Some(&stamp) = copied.get(page - base) else {
                continue;
            };
            let taken = stamp.max(ranged);
            let word = epoch::sample(page);
            let verdict = seen.judge(page - base, stamp, word);
            let class =
                epoch::classify_span(verdict, || crate::watch::journal_written(page) > taken);
            tally.span_page(class);
            if class == C::SpanLead {
                self.epoch_lead(
                    page,
                    stamp,
                    taken,
                    0,
                    Some(word),
                    seen.took_open(page - base),
                );
            }
        }
        tally.add(C::SpanNs, began.elapsed().as_nanos() as u64);
        tally.flush();
    }

    /// `VICTORY_REFRESH_CHECK` found the block at `at` stale (its bytes differ from title memory's under three askings, with
    /// no write noted after them): what the epoch says of it. A block the epoch says is unchanged and closed is a write the
    /// registry did not see, or a copy that is not meant to equal title memory there (the check shares that doubt): the
    /// kill line of SPINE counts it. Not called with the copy's lock held.
    pub(super) fn epoch_unseen(&self, at: usize) {
        if !epoch::on() {
            return;
        }
        let page = at / PAGE;
        let base = self.start as usize / PAGE;
        // (Tried, never waited for: `look_for_stale` calls this with the static DIFFERING held, and a copy that is being refreshed
        // holds both locks for the whole refresh. A busy copy is counted with the spans' busy.)
        let (Ok(copied), Ok(mut seen)) = (self.copied.try_lock(), self.epochs.try_lock()) else {
            epoch::count(C::SpanBusy);
            return;
        };
        seen.fit(copied.len());
        let Some(index) = page.checked_sub(base) else {
            return;
        };
        let stamp = copied.get(index).copied().unwrap_or(0);
        match seen.judge(index, stamp, epoch::sample(page)) {
            Verdict::Unchanged => {
                epoch::count(C::Unseen);
                tracing::warn!(
                    copy = self.id,
                    block = format_args!("{page:#x}"),
                    stamp,
                    "SPINE S1: a block that VICTORY_REFRESH_CHECK calls stale is quiet in the epoch table and as the copy saw it: a writer the registry did not see (or a copy that is not title memory there)"
                );
            }
            Verdict::Changed | Verdict::Open => epoch::count(C::Seen),
            Verdict::Unknown => {}
        }
    }

    /// For the tests: what the copy's entry says of `page`'s block now.
    #[cfg(test)]
    pub(crate) fn epoch_verdict(&self, page: usize) -> Verdict {
        let base = self.start as usize / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = self.epochs.lock().unwrap_or_else(|e| e.into_inner());
        seen.fit(copied.len());
        let index = page - base;
        seen.judge(
            index,
            copied.get(index).copied().unwrap_or(0),
            epoch::sample(page),
        )
    }
}

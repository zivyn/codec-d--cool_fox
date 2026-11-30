//! A refresh takes the whole pages it touches (`VICTORY_REFRESH_WHOLE`, [`crate::refresh4`]).

use super::{BUFFER_WHOLE, GUARDED, PAGE, Shadow, buffer_listed};
use std::sync::atomic::Ordering;

impl Shadow {
    /// `[from, to)` (inside the buffer) grown to the 64 KiB pages it touches, cut to the buffer, when the switch is on and
    /// the copy is one whose partial pages are lost to its refreshes: a page the range holds in part is copied in part and is
    /// not noted as taken ([`Shadow::copy_stale`]), so the next range that cuts it and that no `ranged` record holds copies
    /// the same page's other bytes again. Taken whole, a page is copied again only once the title writes it.
    ///
    /// What the widening leaves out, so that no byte the copy holds and title memory does not is overwritten:
    /// - a range shaders of a flight are writing (`pending`): [`Shadow::update`] splits the widened range around them, as it
    ///   does the range asked for;
    /// - a side of the range where a landing is owed (the units that the card's or a flight's bytes are put into title
    ///   memory by, `crate::land::owed`): that side stays as asked, and the landing of the range itself is done as before
    ///   by [`Shadow::copy_stale`];
    /// - a piece of a span cut for the threads (`VICTORY_REFRESH_PIECES`: the pieces' bytes must add up to the span's);
    /// - a copy not known to be write-watched (it would be taken whole, and a longer range is more to copy), one the title
    ///   lists to be taken whole, one in place, and one of a buffer in a heap the title's CPU cannot write (what lands
    ///   there is not put into title memory when the landings are left out: [`crate::land::quiet`]).
    pub(super) fn widened(&self, from: usize, to: usize) -> (usize, usize) {
        if !crate::refresh4::whole_on(self.start as usize) {
            return (from, to);
        }
        // (A piece of a span cut for the threads, `VICTORY_REFRESH_PIECES`, is the span's to widen, not its own: the pieces' bytes
        // add up to the span's length when they took all of it, and the span is noted whole then, `Shadow::finish_cut`.)
        if self.place.is_some()
            || super::cut::standing()
            || self.gpu_only.load(Ordering::Relaxed)
            || !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            || buffer_listed(&BUFFER_WHOLE, self.start, self.len)
        {
            return (from, to);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut low = (from / PAGE * PAGE).max(start);
        let mut high = to.div_ceil(PAGE).saturating_mul(PAGE).min(end);
        let mut owed = 0;
        if low < from && crate::land::owed::owed_in(low, from - low) {
            low = from;
            owed += 1;
        }
        if high > to && crate::land::owed::owed_in(to, high - to) {
            high = to;
            owed += 1;
        }
        if crate::refresh4::stats_on() {
            crate::refresh4::widened((from - low) + (high - to), owed);
        }
        (low, high)
    }
}

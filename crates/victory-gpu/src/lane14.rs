//! The lane's own CPU, the small things (branch perf/lane14): work the profile of the lane (PLAN2-L12-PROF, 38 ms of CPU a
//! frame, no function above 4 % of it) shows that none of the other switches covers, done again with fewer allocations,
//! lock round-trips and repeated lookups, and the same result.
//!
//! `VICTORY_LANE_LEAN=1` (live in the A/B: `VICTORY_AB=10,VICTORY_LANE_LEAN`) turns on, together:
//!
//! - the application of the journal's notes to the copies' ledgers ([`crate::pagedrive::Plane::drain_lean`]): the views are
//!   read once for the whole batch and the other views of a page are found into one buffer (the old way took the views'
//!   lock and made two vectors for each of the ~2,400 notes a frame), and the notes' buffer is kept from one drain to the
//!   next (the old way left an empty one that grew again from nothing);
//! - the asking of a private run that [`crate::watch::private`] has just cut out of a range is not cut out again;
//! - the join test of a submission ([`crate::host::join_refusal`]) collects the declared ranges of the lists ahead as a flat
//!   list (it needs only the ranges: no copy is held, no table of places made) and reads the lists of the submission once;
//! - what grows a vector a step at a time in the lane's loops has its room from the start.
//!
//! No step, byte or order changes: each piece has a test that the new way gives what the old way gives.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static LEAN: AtomicBool = AtomicBool::new(false);

/// Once a loop of the lane ([`crate::lane7::lane_sync`]): follows `VICTORY_LANE_LEAN`, live in the A/B.
pub(crate) fn sync() {
    let on = crate::ab::live_flag!("VICTORY_LANE_LEAN");
    if LEAN.swap(on, Relaxed) != on {
        tracing::info!(on, "the lane's lean paths (VICTORY_LANE_LEAN, perf/lane14: notes drained with the views read once, private runs asked once, joins by flat ranges)");
    }
}

/// Whether the lean paths are on now (one relaxed load).
#[inline]
pub(crate) fn lean() -> bool {
    LEAN.load(Relaxed)
}

/// Turns the lean paths on or off for a test of this process (the tests of one crate share it: callers set it back).
#[cfg(test)]
pub(crate) fn force(on: bool) {
    LEAN.store(on, Relaxed);
}

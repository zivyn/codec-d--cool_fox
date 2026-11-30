//! The landing a change of title memory waits for, named, and landed before the readers' lock (`VICTORY_LAND_URGENT=1`,
//! off by default; live in the A/B).
//!
//! The title's calls that map or unmap memory tell the GPU side twice (`watch::title_memory_unmapping` before the host
//! changes the pages, `watch::title_memory_remapped` after), and each begins with [`owed::land_range`]: what shaders
//! wrote over those pages and is still owed (a unit of the lazy landing, `VICTORY_LAND_LAZY`, or a piece kept on the
//! card, `VICTORY_LAND_OWN`) is landed while it is the same memory. With neither switch nothing is ever owed and the
//! call returns on one atomic load; with one of them it lands the unit on the calling thread: nobody queues it, the
//! relay's tick and the lane's lists are not waited for, and the bytes of an owed unit are already fetched (the card
//! is not waited for either). The only wait there is for a unit that another thread is landing, which `ensure` bounds
//! at 250 ms.
//!
//! What the switch changes is WHERE: those calls hold the readers' lock of title memory (`Remapping`), exclusive, from
//! before the host's unmapping to after the telling. Landing under it makes every thread that reads title memory in
//! place (the relay's landing, the refreshes of the kept threads, the texture read-back) wait or be turned away for
//! the landing of memory that is not even theirs. With the switch the runtime asks [`before_the_change`] with the
//! ranges it is about to change, before it takes the lock: what is owed over them lands then, with the readers going
//! on, and the calls inside the lock find nothing (a unit armed in between is landed there as before: the guard on its
//! pages sees to that, so nothing is ever missed). Nothing is dropped and nothing lands later than it did.
//!
//! Counted either way ([`line`]): the calls that found something owed, the units, how many this thread landed (and
//! the microseconds), how many it waited for another thread's landing (and the microseconds), the longest call, and
//! with the switch on the calls and units landed ahead of the lock.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::owed;

/// Whether what is owed over the pages a call changes is landed before the call takes the readers' lock
/// (`VICTORY_LAND_URGENT=1`; live in the A/B).
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_LAND_URGENT")
}

/// What one look at the owed units over a range found.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Found {
    /// Units over the pages that were not done.
    pub(crate) units: u32,
    /// Landed by the calling thread.
    pub(crate) here: u32,
    /// Waited for: another thread was landing them.
    pub(crate) waited: u32,
    pub(crate) here_us: u64,
    pub(crate) waited_us: u64,
}

impl Found {
    fn add(&mut self, other: Found) {
        self.units += other.units;
        self.here += other.here;
        self.waited += other.waited;
        self.here_us += other.here_us;
        self.waited_us += other.waited_us;
    }
}

static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const CALLS: usize = 0;
const UNITS: usize = 1;
const HERE: usize = 2;
const HERE_US: usize = 3;
const WAITED: usize = 4;
const WAITED_US: usize = 5;
const LONGEST_US: usize = 6;
const EARLY_CALLS: usize = 7;
const EARLY_UNITS: usize = 8;
const EARLY_US: usize = 9;

/// One call of [`owed::land_range`] that found something: `us` is its whole time.
pub(crate) fn record(found: &Found, us: u64) {
    STATS[CALLS].fetch_add(1, Relaxed);
    STATS[UNITS].fetch_add(u64::from(found.units), Relaxed);
    STATS[HERE].fetch_add(u64::from(found.here), Relaxed);
    STATS[HERE_US].fetch_add(found.here_us, Relaxed);
    STATS[WAITED].fetch_add(u64::from(found.waited), Relaxed);
    STATS[WAITED_US].fetch_add(found.waited_us, Relaxed);
    STATS[LONGEST_US].fetch_max(us, Relaxed);
    crate::watch::told::found(found);
}

/// Whether [`before_the_change`] has anything to do: the switch is on and something is owed (what the caller asks before
/// it builds the ranges).
pub(crate) fn wanted() -> bool {
    // The switch first: with it off, nothing else is read.
    on() && owed::owed_now() != 0
}

/// Lands what is owed over `ranges` (address, length), on this thread, now: the caller is about to take the readers'
/// lock to change the mapping of those pages. What it landed.
pub(crate) fn before_the_change(ranges: &[(usize, usize)]) -> Found {
    let mut all = Found::default();
    if owed::owed_now() == 0 {
        return all;
    }
    let began = std::time::Instant::now();
    for &(at, len) in ranges {
        all.add(owed::land_range_counted(at, len));
    }
    if all.units != 0 {
        STATS[EARLY_CALLS].fetch_add(1, Relaxed);
        STATS[EARLY_UNITS].fetch_add(u64::from(all.units), Relaxed);
        STATS[EARLY_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
    all
}

/// The line of the last window, said with the landing's (`land::line`): nothing when nothing was owed over a changed
/// range.
pub(crate) fn line() {
    let s: Vec<u64> = STATS.iter().map(|s| s.swap(0, Relaxed)).collect();
    if s[CALLS] == 0 {
        return;
    }
    tracing::info!(
        "owed landings the title's calls that change memory waited for, since the last line: {} calls found {} units owed over the pages they change; this thread landed {} ({:.2} ms), waited for another thread's landing of {} ({:.2} ms); the longest call {:.2} ms; landed ahead of the readers' lock (VICTORY_LAND_URGENT={}): {} calls, {} units, {:.2} ms",
        s[CALLS],
        s[UNITS],
        s[HERE],
        s[HERE_US] as f64 / 1000.0,
        s[WAITED],
        s[WAITED_US] as f64 / 1000.0,
        s[LONGEST_US] as f64 / 1000.0,
        u8::from(on()),
        s[EARLY_CALLS],
        s[EARLY_UNITS],
        s[EARLY_US] as f64 / 1000.0,
    );
}

#[cfg(test)]
pub(crate) fn totals() -> [u64; 10] {
    std::array::from_fn(|i| STATS[i].load(Relaxed))
}

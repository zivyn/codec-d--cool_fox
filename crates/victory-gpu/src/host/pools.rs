//! PRELUDE1: the driver memory behind the host's command lists and state preludes, held to what is in use.
//!
//! A host list is a command allocator and a list; the driver keeps the pages of command memory an allocator was
//! recorded into after every `Reset` (an allocator never gives back its peak). MEMOWN1 counted them: about 0.61 MB
//! (0.42 MB private, 0.2 MB write-combined) for each of the ~2,200 lists and ~1,700 preludes the host makes in a run of
//! the title, and none is ever let go: the lists the title holds idle, the pool of lists that ran, and above all the
//! prelude pair each list made for itself at its first state move and kept for life, though the pair is in use only from
//! a submission to the end of that submission.
//!
//! Three switches, all off, all live in the A/B:
//! - `VICTORY_PRELUDE_POOL=1`: a prelude pair is **leased** for one submission from a pool of the whole host and handed
//!   back when the list's submission has run (the list's reset: [`Lent`]), not made for each list and kept. A frame
//!   needs ~59; the pool holds about what is in flight (a few hundred) instead of 1,700.
//! - `VICTORY_LIST_TRIM=1`: the host lists that have run and wait for a title list to take ([`crate::list`]) are let go
//!   when they were not taken for `VICTORY_POOL_TRIM_S` seconds (30), down to a floor.
//! - `VICTORY_LAZY_LIST=1`: a title list whose host side was taken by a submission does not get a closed one in its
//!   place; it gets one when the title resets it ([`crate::list`]). The title keeps ~2,000 lists; a frame uses ~200.
//!
//! What recycles by fence: [`Recycler`] takes a thing back with the number of the newest submission begun (and queued)
//! at that moment, and hands it out again only when every submission up to that number has finished
//! ([`super::submissions`]): a thing handed back by a list that was dropped, whose submission may still run, is not
//! reused early. A list's reset happens after its submission landed, so it hands back with no number to wait for.
//! The pool is bounded (`PRELUDE_CAP` kept, the rest destroyed) and trimmed: what was not taken for the trim time,
//! oldest first (the pool hands out the newest first, so the oldest are the ones the last seconds did not need), down to
//! a floor.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Prelude;

/// The most prelude pairs the pool keeps for each type (the ones in use are not limited: a submission needs its own).
const PRELUDE_CAP: usize = 1024;

/// The fewest pairs and lists the trim leaves, so that a quiet second does not empty a pool the next frame needs.
const KEEP_PAIRS: usize = 16;
pub(crate) const KEEP_LISTS: usize = 32;

/// How many of the oldest of `len` pooled things to let go: those put away `idle` milliseconds ago or more (`stamp(i)` is
/// when the `i`th was, oldest first), as long as `keep` stay.
pub(crate) fn stale_prefix(
    len: usize,
    stamp: impl Fn(usize) -> u64,
    now: u64,
    idle: u64,
    keep: usize,
) -> usize {
    let mut n = 0;
    while len - n > keep && now.saturating_sub(stamp(n)) >= idle {
        n += 1;
    }
    n
}

/// Things recycled by the number of the submission that used them.
pub(super) struct Recycler<T> {
    /// Free to take, with the time they became free (milliseconds), oldest first.
    free: Vec<(T, u64)>,
    /// Handed back with the number of the newest submission begun then: free when that one and all before it finished.
    flying: Vec<(u64, T)>,
    /// Lent and not handed back, the most at once since the start, and the most since the last trim.
    out: usize,
    peak: usize,
    recent: usize,
}

impl<T> Recycler<T> {
    pub(super) const fn new() -> Recycler<T> {
        Recycler {
            free: Vec::new(),
            flying: Vec::new(),
            out: 0,
            peak: 0,
            recent: 0,
        }
    }

    /// What was handed back with a number that `finished` has passed is free now.
    fn settle(&mut self, finished: u64, now: u64) {
        let mut i = 0;
        while i < self.flying.len() {
            if self.flying[i].0 <= finished {
                let (_, thing) = self.flying.remove(i);
                self.free.push((thing, now));
            } else {
                i += 1;
            }
        }
    }

    fn lend(&mut self) {
        self.out += 1;
        self.peak = self.peak.max(self.out);
        self.recent = self.recent.max(self.out);
    }

    /// A free thing, the newest first; `finished` is the number of the newest submission of which all before it ran.
    pub(super) fn take(&mut self, finished: u64, now: u64) -> Option<T> {
        self.settle(finished, now);
        let (thing, _) = self.free.pop()?;
        self.lend();
        Some(thing)
    }

    /// The caller made a thing because none was free: it is lent too.
    pub(super) fn made(&mut self) {
        self.lend();
    }

    /// A lent thing comes back, free when `horizon` has finished (0: at once). If the pool keeps `cap` already the thing
    /// comes back to be destroyed.
    pub(super) fn give(
        &mut self,
        thing: T,
        horizon: u64,
        finished: u64,
        now: u64,
        cap: usize,
    ) -> Option<T> {
        self.out = self.out.saturating_sub(1);
        self.settle(finished, now);
        if self.free.len() + self.flying.len() >= cap {
            return Some(thing);
        }
        if horizon <= finished {
            self.free.push((thing, now));
        } else {
            self.flying.push((horizon, thing));
        }
        None
    }

    /// The free things nobody took for `idle` milliseconds, oldest first, keeping at least `keep` free ones; they come
    /// back to be destroyed.
    pub(super) fn trim(&mut self, finished: u64, now: u64, idle: u64, keep: usize) -> Vec<T> {
        self.settle(finished, now);
        self.recent = self.out;
        let n = stale_prefix(self.free.len(), |i| self.free[i].1, now, idle, keep);
        self.free.drain(..n).map(|(thing, _)| thing).collect()
    }

    /// Free, flying, lent, the most lent at once.
    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn counts(&self) -> [usize; 4] {
        [self.free.len(), self.flying.len(), self.out, self.peak]
    }
}

/// The prelude pairs: direct, compute.
static PRELUDES: Mutex<[Recycler<Prelude>; 2]> = Mutex::new([const { Recycler::new() }; 2]);

/// Pairs made for the pool, taken from it again, destroyed over the cap, trimmed; lists let go from the pool of host lists.
static MADE: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static OVER_CAP: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicU64 = AtomicU64::new(0);
pub(crate) static LISTS_TRIMMED: AtomicU64 = AtomicU64::new(0);
/// Title lists whose host side a submission took and nothing replaced yet, and how many were parked in all.
pub(crate) static PARKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn pool() -> std::sync::MutexGuard<'static, [Recycler<Prelude>; 2]> {
    PRELUDES.lock().unwrap_or_else(|e| e.into_inner())
}

/// `VICTORY_PRELUDE_POOL=1`: a prelude pair is leased for each submission and handed back with the list's reset.
pub(super) fn prelude_on() -> bool {
    crate::ab::live_flag!("VICTORY_PRELUDE_POOL") || crate::ram::small() >= 1
}

/// `VICTORY_LIST_TRIM=1`: the pool of host lists that ran lets go of the ones nobody took.
pub(crate) fn list_trim_on() -> bool {
    crate::ab::live_flag!("VICTORY_LIST_TRIM") || crate::ram::small() >= 1
}

/// `VICTORY_LAZY_LIST=1`: a title list gets its next host list when the title resets it.
pub(crate) fn lazy_list_on() -> bool {
    crate::ab::live_flag!("VICTORY_LAZY_LIST") || crate::ram::small() >= 2
}

/// Whether anything of this wants the periodic trim (the thread of [`crate::ram`] calls [`tick`]).
pub(crate) fn wants_tick() -> bool {
    prelude_on() || list_trim_on()
}

/// Milliseconds a pooled thing may sit unused before the trim lets it go (`VICTORY_POOL_TRIM_S`, 30; 0: never).
fn trim_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_POOL_TRIM_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(30_000, |s| s.saturating_mul(1000))
    })
}

/// How long a pooled thing may sit unused before the trim lets go of it while the PC is at memory `level` (0 plenty, 1
/// soft, 2 tight, 3 critical; the governor sets it, `VICTORY_RAM_GOVERN` or `VICTORY_RAM_SMALL=2`): the more short the PC is,
/// the sooner (RAM4: on a PC of 32 GiB the title's freezes were single calls that waited seconds for pages while the process
/// held 30 GB). `normal` 0 stays "never".
pub(crate) fn idle_for(normal: u64, level: u8) -> u64 {
    if normal == 0 {
        return 0;
    }
    match level {
        0 => normal,
        1 => normal.min(10_000),
        2 => normal.min(3_000),
        _ => normal.min(1_000),
    }
}

/// The number the submissions begun so far and queued are at: what a thing handed back by a list that may still be
/// running waits for.
pub(super) fn horizon() -> u64 {
    super::submissions().0 + crate::queue::queued()
}

/// A prelude pair for one submission: one that came back, or a new one.
pub(super) fn lease(compute: bool) -> Option<Prelude> {
    let finished = super::submissions().1;
    let taken = pool()[usize::from(compute)].take(finished, super::now_ms());
    if let Some(pair) = taken {
        REUSED.fetch_add(1, Relaxed);
        return Some(pair);
    }
    // (Made outside the lock: a driver call.)
    let pair = super::host()?.make_prelude_of(compute)?;
    pool()[usize::from(compute)].made();
    MADE.fetch_add(1, Relaxed);
    Some(pair)
}

/// A leased pair comes back, to be used again once `horizon` has finished.
fn give_back(compute: bool, pair: Prelude, horizon: u64) {
    let finished = super::submissions().1;
    let over =
        pool()[usize::from(compute)].give(pair, horizon, finished, super::now_ms(), PRELUDE_CAP);
    if over.is_some() {
        OVER_CAP.fetch_add(1, Relaxed);
    }
    drop(over);
}

/// The pairs a list leased for its submissions since its last reset.
#[derive(Default)]
pub(super) struct Lent(Mutex<Vec<(bool, Prelude)>>);

impl Lent {
    /// The list leased `pair`.
    pub(super) fn add(&self, compute: bool, pair: Prelude) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((compute, pair));
    }

    /// Hands the pairs back: at the list's reset, which is after its submissions ran (`horizon` 0), or when the list
    /// is let go with no word that they did.
    pub(super) fn give_back(&self, horizon: u64) {
        let all = std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()));
        for (compute, pair) in all {
            give_back(compute, pair, horizon);
        }
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        let all = std::mem::take(self.0.get_mut().unwrap_or_else(|e| e.into_inner()));
        if all.is_empty() {
            return;
        }
        let horizon = horizon();
        for (compute, pair) in all {
            give_back(compute, pair, horizon);
        }
    }
}

/// Once a second at most: lets go of what the pools kept and nobody took for the trim time.
pub(crate) fn tick(now: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.load(Relaxed);
    if now < last + 1000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let idle = idle_for(trim_ms(), crate::ram::pressure());
    if idle == 0 {
        return;
    }
    let finished = super::submissions().1;
    let gone: Vec<Prelude> = {
        let mut pool = pool();
        let mut gone = pool[0].trim(finished, now, idle, KEEP_PAIRS);
        gone.extend(pool[1].trim(finished, now, idle, KEEP_PAIRS));
        gone
    };
    TRIMMED.fetch_add(gone.len() as u64, Relaxed);
    drop(gone);
    if list_trim_on() {
        let n = crate::list::trim_idle(now, idle, KEEP_LISTS);
        LISTS_TRIMMED.fetch_add(n as u64, Relaxed);
    }
}

/// The commit rescue's second tier ([`crate::rescue`]): lets go of the prelude pairs and the host lists that ran that nobody
/// leased, whatever the pool's trim time and with a lock taken only if it is free, keeping `KEEP_PAIRS` and `KEEP_LISTS`
/// (the floor the pools run on). The bytes are not known (the driver frees the command memory): the number of things times
/// what a pair or a list is counted at.
pub(crate) fn let_go_lists() -> u64 {
    const PAIR_BYTES: u64 = 640 << 10;
    const LIST_BYTES: u64 = 256 << 10;
    let now = super::now_ms();
    let finished = super::submissions().1;
    let gone: Vec<Prelude> = {
        let Some(mut pool) = crate::rescue::try_lock(&PRELUDES) else {
            return crate::list::trim_idle_with(now, 0, KEEP_LISTS, false) as u64 * LIST_BYTES;
        };
        let mut gone = pool[0].trim(finished, now, 0, KEEP_PAIRS);
        gone.extend(pool[1].trim(finished, now, 0, KEEP_PAIRS));
        gone
    };
    TRIMMED.fetch_add(gone.len() as u64, Relaxed);
    let pairs = gone.len() as u64;
    drop(gone);
    let lists = crate::list::trim_idle_with(now, 0, KEEP_LISTS, false);
    LISTS_TRIMMED.fetch_add(lists as u64, Relaxed);
    pairs * PAIR_BYTES + lists as u64 * LIST_BYTES
}

/// The memory line: what the pools hold.
#[cfg(feature = "diagnostics")]
pub(crate) fn line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [direct, compute] = {
        let pool = pool();
        [pool[0].counts(), pool[1].counts()]
    };
    let lists = crate::list::idle_now();
    format!(
        "memory, pools of the host's command lists (VICTORY_RAM_SMALL={}, VICTORY_PRELUDE_POOL={}, VICTORY_LIST_TRIM={}, VICTORY_LAZY_LIST={}, trim after {} s, level {}): prelude pairs \
         (direct / compute): free {} / {}, handed back and waiting for their submissions {} / {}, leased now {} / {}, most leased at once {} / {}; \
         made for the pool {}, taken again {}, destroyed over the cap {}, trimmed {}; host lists alive {}, in the pool of lists that ran {} \
         ({} MB of their scratch), let go by the trim {}; title lists without a host side now {}, taken from them so far {}",
        crate::ram::small(),
        u8::from(prelude_on()),
        u8::from(list_trim_on()),
        u8::from(lazy_list_on()),
        trim_ms() / 1000,
        crate::ram::pressure(),
        direct[0],
        compute[0],
        direct[1],
        compute[1],
        direct[2],
        compute[2],
        direct[3],
        compute[3],
        MADE.load(Relaxed),
        REUSED.load(Relaxed),
        OVER_CAP.load(Relaxed),
        TRIMMED.load(Relaxed),
        super::ALIVE[0].load(Relaxed),
        lists.0,
        lists.1 >> 20,
        LISTS_TRIMMED.load(Relaxed),
        PARKED[0].load(Relaxed),
        PARKED[1].load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trim comes sooner the shorter the PC is of memory, never later than the setting, and "never" stays never.
    #[test]
    fn the_trim_time_falls_with_the_pressure() {
        assert_eq!(idle_for(30_000, 0), 30_000);
        assert_eq!(idle_for(30_000, 1), 10_000);
        assert_eq!(idle_for(30_000, 2), 3_000);
        assert_eq!(idle_for(30_000, 3), 1_000);
        // A setting shorter than the level's keeps its own.
        assert_eq!(idle_for(2_000, 1), 2_000);
        assert_eq!(idle_for(500, 3), 500);
        // 0 is "never trim", at any level.
        assert_eq!(idle_for(0, 3), 0);
    }

    /// A thing handed back with a number is not taken before that submission has finished, and is after.
    #[test]
    fn nothing_is_taken_again_before_its_submission_finished() {
        let mut pool: Recycler<u32> = Recycler::new();
        pool.made();
        assert_eq!(pool.counts(), [0, 0, 1, 1]);
        // Handed back with submission 10 the newest begun: it may still run.
        assert!(pool.give(7, 10, 4, 100, 8).is_none());
        assert_eq!(pool.counts(), [0, 1, 0, 1]);
        assert_eq!(pool.take(9, 101), None, "submission 10 has not finished");
        assert_eq!(pool.take(10, 102), Some(7), "it has, with all before it");
        assert_eq!(pool.counts(), [0, 0, 1, 1]);
        // Handed back after its submission ran (the list's reset): free at once.
        assert!(pool.give(7, 0, 10, 103, 8).is_none());
        assert_eq!(pool.take(10, 104), Some(7));
    }

    /// Of several in flight, each waits for its own number; the pool does not hand out one whose number is ahead.
    #[test]
    fn each_waits_for_its_own_number() {
        let mut pool: Recycler<u32> = Recycler::new();
        for _ in 0..3 {
            pool.made();
        }
        assert!(pool.give(1, 5, 0, 0, 8).is_none());
        assert!(pool.give(2, 6, 0, 0, 8).is_none());
        assert!(pool.give(3, 7, 0, 0, 8).is_none());
        assert_eq!(pool.take(4, 1), None);
        assert_eq!(pool.take(6, 2).map(|t| t <= 2), Some(true));
        assert_eq!(pool.take(6, 2).map(|t| t <= 2), Some(true));
        assert_eq!(pool.take(6, 2), None, "the third is behind submission 7");
        assert_eq!(pool.take(7, 3), Some(3));
        assert_eq!(pool.counts()[3], 3, "three were lent at once");
    }

    /// The pool keeps at most the cap; what is over it comes back to be destroyed.
    #[test]
    fn the_pool_keeps_at_most_its_cap() {
        let mut pool: Recycler<u32> = Recycler::new();
        for _ in 0..5 {
            pool.made();
        }
        let mut over = Vec::new();
        for i in 0..5 {
            over.extend(pool.give(i, 0, 0, 0, 3));
        }
        assert_eq!(over, vec![3, 4]);
        assert_eq!(pool.counts(), [3, 0, 0, 5]);
        // A thing waiting for its submission counts against the cap too.
        let mut flying: Recycler<u32> = Recycler::new();
        for _ in 0..3 {
            flying.made();
        }
        assert!(flying.give(1, 9, 0, 0, 2).is_none());
        assert!(flying.give(2, 0, 0, 0, 2).is_none());
        assert_eq!(flying.give(3, 0, 0, 0, 2), Some(3));
    }

    /// The trim lets go of what nobody took for the idle time, oldest first, and leaves the floor; what the last frames
    /// used is the newest, so it stays.
    #[test]
    fn the_trim_lets_go_of_the_old_ones_above_the_floor() {
        let mut pool: Recycler<u32> = Recycler::new();
        for _ in 0..6 {
            pool.made();
        }
        // Six come back at times 0, 1000, ..., 5000.
        for i in 0..6u32 {
            assert!(pool.give(i, 0, 0, u64::from(i) * 1000, 16).is_none());
        }
        // At 5500 with an idle time of 3000 the first three are old (0, 1000, 2000 are over 3000 ago: 5500-2000 = 3500).
        assert_eq!(pool.trim(0, 5500, 3000, 0), vec![0, 1, 2]);
        assert_eq!(pool.counts()[0], 3);
        // The newest is taken first: it is the one that stays warm.
        assert_eq!(pool.take(0, 5600), Some(5));
        assert!(pool.give(5, 0, 0, 5700, 16).is_none());
        // Nothing is old enough now but the floor keeps two in any case.
        assert_eq!(pool.trim(0, 100_000, 3000, 2), vec![3]);
        assert_eq!(pool.counts()[0], 2);
        assert!(pool.trim(0, 200_000, 3000, 2).is_empty(), "the floor stays");
        // Things waiting for a submission are not trimmed, and they are settled when it finished.
        let mut p: Recycler<u32> = Recycler::new();
        p.made();
        assert!(p.give(1, 50, 0, 0, 8).is_none());
        assert!(p.trim(10, 100_000, 0, 0).is_empty());
        assert_eq!(p.trim(50, 100_000, 0, 0), vec![1]);
    }

    /// What the trim counts as old: put away `idle` ago or more, oldest first, above the floor.
    #[test]
    fn stale_ones_are_the_oldest_above_the_floor() {
        let stamps = [0u64, 10, 20, 30, 40];
        let at = |i: usize| stamps[i];
        assert_eq!(
            stale_prefix(5, at, 100, 75, 0),
            3,
            "0, 10 and 20 are 75 or more ago at 100"
        );
        assert_eq!(stale_prefix(5, at, 100, 75, 4), 1, "the floor keeps four");
        assert_eq!(stale_prefix(5, at, 100, 1000, 0), 0, "nothing is that old");
        assert_eq!(stale_prefix(0, at, 100, 0, 0), 0);
        assert_eq!(
            stale_prefix(5, at, 5, 10, 0),
            0,
            "a stamp ahead of the clock is not old"
        );
    }

    /// The most lent since the last trim follows the use, the most ever does not fall.
    #[test]
    fn the_peak_is_kept_and_the_recent_peak_follows_the_use() {
        let mut pool: Recycler<u32> = Recycler::new();
        for _ in 0..4 {
            pool.made();
        }
        assert_eq!((pool.peak, pool.recent), (4, 4));
        for i in 0..4 {
            assert!(pool.give(i, 0, 0, 0, 8).is_none());
        }
        pool.trim(0, 1, 1_000_000, 0);
        assert_eq!((pool.peak, pool.recent, pool.out), (4, 0, 0));
    }

    /// A pair leased from the pool records and closes, a second lease while it is out is another pair, and after its
    /// list's reset it comes back and is recorded again; a pair handed back with a submission that has not finished is
    /// not given out again.
    #[test]
    fn a_leased_pair_records_comes_back_and_is_not_reused_early() {
        use windows::core::Interface;
        let Some(host) = super::super::host() else {
            return;
        };
        let record = |pair: &Prelude| unsafe {
            pair.0.Reset().unwrap();
            pair.1.Reset(&pair.0, None).unwrap();
            pair.1.Close().unwrap();
        };
        let mut recycler: Recycler<Prelude> = Recycler::new();
        let Some(first) = host.make_prelude_of(false) else {
            return;
        };
        let Some(second) = host.make_prelude_of(false) else {
            return;
        };
        recycler.made();
        recycler.made();
        record(&first);
        record(&second);
        let (a, b) = (first.1.as_raw(), second.1.as_raw());
        assert_ne!(a, b);
        // Handed back while submission 3 may run: not given out until 3 has finished.
        assert!(recycler.give(first, 3, 2, 0, 8).is_none());
        assert!(recycler.give(second, 0, 2, 0, 8).is_none());
        let got = recycler.take(2, 1).unwrap();
        assert_eq!(got.1.as_raw(), b, "only the one that was free");
        record(&got);
        assert!(recycler.take(2, 1).is_none());
        let again = recycler.take(3, 2).unwrap();
        assert_eq!(again.1.as_raw(), a);
        record(&again);
    }
}

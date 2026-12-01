//! The joins of the kept pools (perf/lane15): small fan-outs done where they are called, a cheaper completion, and the
//! kernel's asking split over the pool.
//!
//! The lane gives work to the threads kept by `shadow::wide_each` / `wide_run` (about 95 calls a frame, 870 jobs, 4.7 ms of
//! the lane's wall a frame waiting at their joins; tasks\park1.md) and, beside its planning, asks the write watch on the
//! thread `victory-ask-aside` and waits for it (2.8-3.8 ms a frame that no stamp covered). Four switches, all live in the
//! A/B and all off:
//!
//! - `VICTORY_JOIN_INLINE_US=<us>` (`1`: 60): a call of `wide_each` / `wide_run` whose items are expected to take at most that
//!   long altogether is done by the calling thread, with no job queued and no thread woken. The expectation is the call
//!   site's own: a per-item cost learned from the earlier calls from that site (the threads' busy time over the items, whether
//!   the call was pooled or inline), going up at once and down slowly, so the first call from a site is always pooled.
//! - `VICTORY_JOIN_FAST=<bits>` (`1`/`all`: both; `complete`, `wake`): bit 1, the end of a call is an atomic counter, the last
//!   job takes a lock only if somebody is parked on it, and the thread that joins looks at the counter for
//!   `VICTORY_JOIN_SPIN_US` (40) before it parks; bit 2, a call wakes as many kept threads as it has jobs for (less one when the
//!   caller runs jobs of its own at the join), not all of them.
//! - `VICTORY_ASK_SPLIT=<runs>` (`1`: 4): the write watch's asking about a submission (`watch::ask_into`) is made in runs
//!   (pieces of pages that lie within the gap of each other, one `GetWriteWatch` each); with that many runs or more, they are
//!   asked on the kept threads and the asking thread together, the answers put together in the order of the runs, so the
//!   journal gets what it got before.
//!
//! The counters (one frame line, diagnostics builds and any build with `VICTORY_JOIN_STATS=1`): calls pooled and inline, jobs,
//! the ms the threads stood at joins (the lane's own apart), joins ended by the spin, asks split.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Bit 1 of `VICTORY_JOIN_FAST`: the atomic end of a call and the spin before the park.
pub(crate) const COMPLETE: u64 = 1;
/// Bit 2: a call wakes as many threads as it has jobs for.
pub(crate) const WAKE: u64 = 2;
const ALL: u64 = COMPLETE | WAKE;

fn fast_of(text: Option<&str>) -> u64 {
    match text.map(str::trim) {
        Some("1") | Some("all") => ALL,
        Some("complete") => COMPLETE,
        Some("wake") => WAKE,
        Some(other) => other.parse::<u64>().map_or(0, |n| n & ALL),
        None => 0,
    }
}

#[cfg(test)]
const NONE: u64 = u64::MAX;
#[cfg(test)]
static FORCED_FAST: AtomicU64 = AtomicU64::new(NONE);
#[cfg(test)]
static FORCED_INLINE: AtomicU64 = AtomicU64::new(NONE);
#[cfg(test)]
static FORCED_SPLIT: AtomicU64 = AtomicU64::new(NONE);

/// A test's value of each switch, for every thread (`None`: the environment's again).
#[cfg(test)]
pub(crate) fn force_fast(fast: Option<u64>) {
    FORCED_FAST.store(fast.map_or(NONE, |m| m & ALL), Relaxed);
}

#[cfg(test)]
pub(crate) fn force_inline(inline_us: Option<u64>) {
    FORCED_INLINE.store(inline_us.unwrap_or(NONE), Relaxed);
}

#[cfg(test)]
pub(crate) fn force_split(split: Option<u64>) {
    FORCED_SPLIT.store(split.unwrap_or(NONE), Relaxed);
}

/// A test's forcing of the switches, undone when this is dropped, a failing assert too.
#[cfg(test)]
pub(crate) struct Forcing(pub u8);

#[cfg(test)]
impl Forcing {
    pub(crate) const FAST: u8 = 1;
    pub(crate) const INLINE: u8 = 2;
    pub(crate) const SPLIT: u8 = 4;
}

#[cfg(test)]
impl Drop for Forcing {
    fn drop(&mut self) {
        if self.0 & Forcing::FAST != 0 {
            force_fast(None);
        }
        if self.0 & Forcing::INLINE != 0 {
            force_inline(None);
        }
        if self.0 & Forcing::SPLIT != 0 {
            force_split(None);
        }
    }
}

/// Which of the cheaper completion's bits are on. May change while the title runs (`VICTORY_AB`); a call reads it once.
pub(crate) fn fast() -> u64 {
    #[cfg(test)]
    {
        let forced = FORCED_FAST.load(Relaxed);
        if forced != NONE {
            return forced;
        }
    }
    crate::ab::live_value!("VICTORY_JOIN_FAST", u64, fast_of)
}

fn count_of(text: Option<&str>, one: u64) -> u64 {
    match text.map(str::trim) {
        Some("1") => one,
        Some(other) => other.parse::<u64>().unwrap_or(0),
        None => 0,
    }
}

/// The most microseconds of work a call may be expected to hold to be done by its caller (0: never). `=1` is 60.
pub(crate) fn inline_us() -> u64 {
    #[cfg(test)]
    {
        let forced = FORCED_INLINE.load(Relaxed);
        if forced != NONE {
            return forced;
        }
    }
    crate::ab::live_value!("VICTORY_JOIN_INLINE_US", u64, |t| count_of(t, 60))
}

/// How many runs an asking has to have to be asked on the pool (0: never). `=1` is 4.
pub(crate) fn ask_split() -> u64 {
    #[cfg(test)]
    {
        let forced = FORCED_SPLIT.load(Relaxed);
        if forced != NONE {
            return forced;
        }
    }
    crate::ab::live_value!("VICTORY_ASK_SPLIT", u64, |t| count_of(t, 4))
}

/// Microseconds a thread at a join looks at the counter before it parks (with bit 1 of `VICTORY_JOIN_FAST`).
pub(crate) fn spin_us() -> u64 {
    crate::ab::live_value!("VICTORY_JOIN_SPIN_US", u64, |t| t
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(40))
}

/// Call sites, by the size of the call: `site << 3 | bucket` (the address of the `Location` of the caller; the bucket of the number
/// of items, [`bucket`]), the nanoseconds an item of such calls took (0: not known yet), and the longest item lately.
const SITES: usize = 512;
static SITE_KEY: [AtomicUsize; SITES] = [const { AtomicUsize::new(0) }; SITES];
static SITE_NS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static SITE_MAX: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];

/// A call of 1 item, 2-3, 4-7, 8-15, 16-31 or 32 and more: a call is judged by the calls of its own size.
fn bucket(items: usize) -> usize {
    (usize::BITS - items.max(1).leading_zeros()).min(6) as usize - 1
}

fn slot_of(site: usize, items: usize) -> Option<usize> {
    let key = site << 3 | bucket(items);
    let start = (key >> 1) % SITES;
    for step in 0..SITES {
        let i = (start + step) % SITES;
        match SITE_KEY[i].load(Relaxed) {
            k if k == key => return Some(i),
            0 => match SITE_KEY[i].compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => return Some(i),
                Err(k) if k == key => return Some(i),
                Err(_) => {}
            },
            _ => {}
        }
    }
    None
}

/// What a call of `items` items from `site` is expected to take, and the longest item lately, if calls of its size from the site
/// are known.
pub(crate) fn expected_ns(site: usize, items: usize) -> Option<(u64, u64)> {
    let i = slot_of(site, items)?;
    let per = SITE_NS[i].load(Relaxed);
    (per > 0).then(|| (per.saturating_mul(items as u64), SITE_MAX[i].load(Relaxed)))
}

/// A call of `items` items from `site` took `busy_ns` of thread time in all, its longest item `longest_ns`: what an item costs
/// goes up at once and down slowly; the longest item is kept as a maximum that decays by a quarter a call.
pub(crate) fn learn(site: usize, items: usize, busy_ns: u64, longest_ns: u64) {
    if items == 0 {
        return;
    }
    let Some(i) = slot_of(site, items) else {
        return;
    };
    let sample = (busy_ns / items as u64).max(1);
    let old = SITE_NS[i].load(Relaxed);
    let new = match old {
        0 => sample,
        old if sample > old => (old + 3 * sample) / 4,
        old => (3 * old + sample) / 4,
    };
    SITE_NS[i].store(new.max(1), Relaxed);
    let was = SITE_MAX[i].load(Relaxed);
    SITE_MAX[i].store(longest_ns.max(was - was / 4), Relaxed);
}

/// Whether a call of `items` from `site` is done by its caller: calls of its size from the site are known, all of it is expected to
/// take `limit_us` or less, and no item lately took more than half of that (a mean over items says little where a few are long).
pub(crate) fn inline_wanted(site: usize, items: usize, limit_us: u64) -> bool {
    expected_ns(site, items)
        .is_some_and(|(sum, longest)| sum <= limit_us * 1000 && longest <= limit_us * 500)
}

const CALLS: usize = 0;
const JOBS: usize = 1;
const INLINED: usize = 2;
const INLINED_ITEMS: usize = 3;
const INLINED_NS: usize = 4;
const WAITS: usize = 5;
const WAIT_NS: usize = 6;
const LANE_WAITS: usize = 7;
const LANE_WAIT_NS: usize = 8;
const SPUN: usize = 9;
const SPUN_NS: usize = 10;
const WOKEN: usize = 11;
const SPLITS: usize = 12;
const SPLIT_RUNS: usize = 13;
const ASKED_NS: usize = 14;
const SPUN_PARKED_NS: usize = 15;
const N: usize = 16;
static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// A call queued `jobs` jobs for the kept threads and woke `woken` of them.
pub(crate) fn pooled(jobs: usize, woken: usize) {
    STATS[CALLS].fetch_add(1, Relaxed);
    STATS[JOBS].fetch_add(jobs as u64, Relaxed);
    STATS[WOKEN].fetch_add(woken as u64, Relaxed);
}

/// A call of `items` items was done by its caller, in `ns`.
pub(crate) fn inlined(site: usize, items: usize, ns: u64, longest_ns: u64) {
    learn(site, items, ns, longest_ns);
    STATS[INLINED].fetch_add(1, Relaxed);
    STATS[INLINED_ITEMS].fetch_add(items as u64, Relaxed);
    STATS[INLINED_NS].fetch_add(ns, Relaxed);
}

/// A thread stood `ns` at a join and parked, `spun_ns` of it looking at the counter first; `lane`: it was the lane.
pub(crate) fn waited(ns: u64, spun_ns: u64, lane: bool) {
    STATS[SPUN_PARKED_NS].fetch_add(spun_ns, Relaxed);
    STATS[WAITS].fetch_add(1, Relaxed);
    STATS[WAIT_NS].fetch_add(ns, Relaxed);
    if lane {
        STATS[LANE_WAITS].fetch_add(1, Relaxed);
        STATS[LANE_WAIT_NS].fetch_add(ns, Relaxed);
    }
}

/// A join was over before the thread parked, after `ns` of looking.
pub(crate) fn spun(ns: u64) {
    STATS[SPUN].fetch_add(1, Relaxed);
    STATS[SPUN_NS].fetch_add(ns, Relaxed);
}

/// An asking of `runs` runs was made on the pool, in `ns` of the asking thread's time.
pub(crate) fn split(runs: usize, ns: u64) {
    STATS[SPLITS].fetch_add(1, Relaxed);
    STATS[SPLIT_RUNS].fetch_add(runs as u64, Relaxed);
    STATS[ASKED_NS].fetch_add(ns, Relaxed);
}

/// Whether the counters are kept (they cost a few atomic adds a call).
pub(crate) fn counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(any(test, feature = "diagnostics"))
            || std::env::var_os("VICTORY_JOIN_STATS").is_some_and(|v| v != "0")
    })
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let (fast, inline, split) = (fast(), inline_us(), ask_split());
    if s[CALLS] + s[INLINED] + s[SPLITS] == 0.0 {
        return;
    }
    let per = |i: usize| s[i] / frames;
    tracing::info!(
        "the joins of the kept pools per frame (VICTORY_JOIN_FAST={fast}, VICTORY_JOIN_INLINE_US={inline}, VICTORY_ASK_SPLIT={split}): {:.1} calls pooled with {:.0} jobs ({:.1} threads woken a call), \
         {:.1} calls done by the caller ({:.0} items, {:.2} ms); joins that parked: {:.1} for {:.2} ms (the lane's {:.1} for {:.2} ms), {:.1} ended by the spin before the park ({:.2} ms of looking, and {:.2} ms looking before a park); \
         {:.2} askings split over the pool ({:.1} runs each, {:.2} ms)",
        per(CALLS),
        per(JOBS),
        if s[CALLS] > 0.0 {
            s[WOKEN] / s[CALLS]
        } else {
            0.0
        },
        per(INLINED),
        per(INLINED_ITEMS),
        per(INLINED_NS) / 1e6,
        per(WAITS),
        per(WAIT_NS) / 1e6,
        per(LANE_WAITS),
        per(LANE_WAIT_NS) / 1e6,
        per(SPUN),
        per(SPUN_NS) / 1e6,
        per(SPUN_PARKED_NS) / 1e6,
        per(SPLITS),
        if s[SPLITS] > 0.0 {
            s[SPLIT_RUNS] / s[SPLITS]
        } else {
            0.0
        },
        per(ASKED_NS) / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_read_their_text() {
        assert_eq!(
            [
                None,
                Some("0"),
                Some("1"),
                Some("all"),
                Some("complete"),
                Some("wake"),
                Some("2"),
                Some("9"),
                Some("x")
            ]
            .map(fast_of),
            [0, 0, 3, 3, 1, 2, 2, 1, 0]
        );
        assert_eq!(
            [None, Some("0"), Some("1"), Some(" 150 "), Some("x")].map(|t| count_of(t, 60)),
            [0, 0, 60, 150, 0]
        );
    }

    /// A site's cost goes up at once and down slowly, a site that was never timed is not inline, a call is judged by calls of its
    /// own size, and a site with one long item is not inline until the long item is forgotten.
    #[test]
    fn a_site_is_known_only_after_a_call_and_its_cost_follows_the_calls() {
        let site = 0x1234_5670usize;
        assert!(!inline_wanted(site, 1, 1_000_000), "never timed");
        learn(site, 10, 10_000, 1_000);
        assert_eq!(expected_ns(site, 10), Some((10_000, 1_000)));
        assert!(inline_wanted(site, 10, 10));
        assert!(!inline_wanted(site, 11, 10), "11 items: 11 us against 10");
        assert!(
            !inline_wanted(site, 1, 1_000_000),
            "calls of one item were never timed"
        );
        learn(site, 10, 90_000, 9_000);
        // (1000 + 3 * 9000) / 4 an item.
        assert_eq!(expected_ns(site, 1), None);
        assert_eq!(expected_ns(site, 10).map(|e| e.0), Some(70_000));
        learn(site, 10, 10_000, 1_000);
        assert_eq!(expected_ns(site, 10).map(|e| e.0), Some(55_000));
        learn(site, 0, 5, 5);
        assert_eq!(expected_ns(site, 10).map(|e| e.0), Some(55_000));
    }

    /// Ten items of 2 us, then a call whose first item took 5 ms: the next call is pooled, and stays so until the long item has
    /// decayed to under half the limit.
    #[test]
    fn a_long_item_keeps_a_site_out_of_inlining_for_a_while() {
        let site = 0x2345_6780usize;
        for _ in 0..3 {
            learn(site, 10, 20_000, 2_000);
        }
        assert!(inline_wanted(site, 10, 60), "ten items of 2 us");
        learn(site, 10, 5_018_000, 5_000_000);
        assert!(!inline_wanted(site, 10, 60), "an item took 5 ms");
        let mut calls = 0;
        while !inline_wanted(site, 10, 60) && calls < 200 {
            learn(site, 10, 20_000, 2_000);
            calls += 1;
        }
        assert!((10..200).contains(&calls), "forgotten after {calls} calls");
    }

    /// Sites keep slots of their own.
    #[test]
    fn sites_have_slots_of_their_own() {
        let sites = [0x4000_0010usize, 0x4000_0020, 0x4000_0030];
        for (k, site) in sites.iter().enumerate() {
            learn(*site, 1, 1000 * (k as u64 + 1), 1);
        }
        let got: Vec<_> = sites
            .iter()
            .map(|s| expected_ns(*s, 1).map(|e| e.0))
            .collect();
        assert_eq!(got, [Some(1000), Some(2000), Some(3000)]);
    }
}

//! The lane's waits on the kept threads, by the place that gave them the work (KEPT1).
//!
//! The lane's "kept" waits (`Wait::JoinRefresh`, `JoinUnder`, `JoinSnapshots`, `JoinOther`) are the ends of fork-joins in
//! which the lane takes jobs too: what it waits for is the tail, a worker still inside its item. Which of the lane's call
//! sites stands at which tail, with what jobs, and, for a flush at a title copy, whether the copy the title writes lies
//! over any of the refreshes the flush waits for, is what this says: per site, in the lines of the frame meter (the lane
//! wait lines' neighbours) and, as lane phases (`crate::crit::p::KEPT_*`), per frame in the trace.
//!
//! A site is entered with [`super::at`]; the joins under it (`super::joined`) are counted for it; the jobs it gave
//! ([`units`]) and, at a flush, what was pending and what of it lay over the copy ([`classify`]) are told by the caller. Only
//! the lane counts anything (any other thread pays one thread-local read).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{BUCKETS, Wait};

/// The places of the lane that give work to the kept threads and wait for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Site {
    /// Any join not named below.
    Other,
    /// `Batch::front_go`: the refreshes in front of the steps (the copies' spans, the textures due).
    Front,
    /// `Batch::refresh_ahead`: the copies shaders are given, brought up to date together ahead of the steps.
    Ahead,
    /// `Batch::flush_all` at a title copy (`Step::Copy`): the range the title writes is known.
    FlushCopy,
    /// `Batch::flush_all` at a step of ours that writes title memory where is not known (`Step::Run`, `Step::Placed`).
    FlushRun,
    /// `Batch::flush_all` at any other flush (the end of a submission's steps, a retired batch).
    FlushEnd,
    /// `send::take`: the pairs and the moves out of the copies' CPU sides into the submission's memory.
    Send,
    /// `Chosen::commit`: the slots of the steps done on the card.
    CardSteps,
    /// `Shadow::merge_under_writes`: the title's bytes put in under flights' writes.
    Stale,
    /// `take_snapshots`, `snapshots_wait`.
    Snapshots,
    /// `Batch::fill`: the fills given to the threads.
    Fill,
    /// `Batch::refresh_textures`: the textures due.
    Textures,
}

pub(crate) const SITES: usize = 12;

const NAMES: [&str; SITES] = [
    "other joins",
    "refreshes in front of the steps",
    "refreshes ahead of shader writes",
    "flush at a title copy (range known)",
    "flush at a step that writes title memory (range not known)",
    "flush at the end of the steps or another flush",
    "the send's pairs and moves",
    "the slots of the steps on the card",
    "title bytes under flights' writes",
    "snapshots",
    "fills",
    "textures",
];

/// What the two counts of jobs of a site are.
const UNITS: [(&str, &str); SITES] = [
    ("jobs", ""),
    ("copies", "textures"),
    ("copies", ""),
    ("copies", "left pending"),
    ("copies", ""),
    ("copies", ""),
    ("pair pieces", "move pieces"),
    ("parts", ""),
    ("pages", ""),
    ("jobs", ""),
    ("pieces", ""),
    ("textures", ""),
];

impl Site {
    /// The kind a join of this site is counted as by `host::waits`.
    pub(crate) fn kind(self) -> Wait {
        match self {
            Site::Other | Site::Fill | Site::Textures => Wait::JoinOther,
            Site::Front | Site::Ahead | Site::FlushCopy | Site::FlushRun | Site::FlushEnd => Wait::JoinRefresh,
            Site::Send | Site::CardSteps | Site::Stale => Wait::JoinUnder,
            Site::Snapshots => Wait::JoinSnapshots,
        }
    }

    /// The lane phase the time at this site is stamped as, if it has one.
    pub(crate) fn phase(self) -> Option<usize> {
        use crate::crit::p;
        Some(match self {
            Site::Other | Site::Fill | Site::Textures => return None,
            Site::Front => p::KEPT_FRONT,
            Site::Ahead => p::KEPT_AHEAD,
            Site::FlushCopy => p::KEPT_FLUSH_COPY,
            Site::FlushRun => p::KEPT_FLUSH_RUN,
            Site::FlushEnd => p::KEPT_FLUSH_END,
            Site::Send => p::KEPT_SEND,
            Site::CardSteps => p::KEPT_CARD,
            Site::Stale => p::KEPT_STALE,
            Site::Snapshots => p::KEPT_SNAP,
        })
    }
}

/// What the lane's thread is at: the site it gave work from and, at a flush, whether the copy it is for lies over what
/// the flush waits for (0 not said, 1 some pending refresh lies over it, 2 none does: a defensive flush).
#[derive(Clone, Copy)]
pub(super) struct Ctx {
    site: Site,
    class: u8,
}

thread_local! {
    static CTX: Cell<Ctx> = const { Cell::new(Ctx { site: Site::Other, class: 0 }) };
}

/// Since the last line, by site: joins entered, joins that waited, their time, the longest, how long each was (log2
/// bins), the jobs given (two kinds) and their bytes.
static JOINS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static WAITS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static NS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static LONGEST: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static HIST: [AtomicU64; SITES * BUCKETS] = [const { AtomicU64::new(0) }; SITES * BUCKETS];
static JOBS_A: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static JOBS_B: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static BYTES: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
/// By site and class (0 not said, 1 over a pending refresh, 2 defensive): flushes classified, the waits that were at them
/// and their time.
static CLASSED: [AtomicU64; SITES * 3] = [const { AtomicU64::new(0) }; SITES * 3];
static CLASS_WAITS: [AtomicU64; SITES * 3] = [const { AtomicU64::new(0) }; SITES * 3];
static CLASS_NS: [AtomicU64; SITES * 3] = [const { AtomicU64::new(0) }; SITES * 3];
/// By site: the refreshes pending at the flushes classified, and those that lay over the copy.
static PENDING: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static OVER: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];

/// The lane enters `site`: what it is at is set, and the entry counted. Returns what it was at.
pub(super) fn enter(site: Site) -> Ctx {
    let was = CTX.replace(Ctx { site, class: 0 });
    if super::lane() {
        JOINS[site as usize].fetch_add(1, Ordering::Relaxed);
    }
    was
}

/// The lane is back at what it was at.
pub(super) fn leave(was: Ctx) {
    CTX.set(was);
}

/// The lane gave `a` and `b` jobs (of the kinds of [`UNITS`]) over `bytes` bytes from the site it is at.
pub(crate) fn units(a: usize, b: usize, bytes: u64) {
    units_for(CTX.get().site, a, b, bytes);
}

/// [`units`] for `site`, which the lane need not be at.
pub(crate) fn units_for(site: Site, a: usize, b: usize, bytes: u64) {
    if !super::lane() {
        return;
    }
    let s = site as usize;
    JOBS_A[s].fetch_add(a as u64, Ordering::Relaxed);
    JOBS_B[s].fetch_add(b as u64, Ordering::Relaxed);
    BYTES[s].fetch_add(bytes, Ordering::Relaxed);
}

/// A flush at the site the lane is at, with `pending` refreshes to do, of which `over` lie over the pages the copy the
/// title writes lies on: the waits at it are told apart from here on.
pub(crate) fn classify(pending: usize, over: usize) {
    if !super::lane() || pending == 0 {
        return;
    }
    let mut ctx = CTX.get();
    ctx.class = if over > 0 { 1 } else { 2 };
    CTX.set(ctx);
    let s = ctx.site as usize;
    CLASSED[s * 3 + usize::from(ctx.class)].fetch_add(1, Ordering::Relaxed);
    PENDING[s].fetch_add(pending as u64, Ordering::Relaxed);
    OVER[s].fetch_add(over as u64, Ordering::Relaxed);
}

/// The lane waited `ns` at a join, at the site it is at.
pub(super) fn waited(ns: u64) {
    let ctx = CTX.get();
    let s = ctx.site as usize;
    WAITS[s].fetch_add(1, Ordering::Relaxed);
    NS[s].fetch_add(ns, Ordering::Relaxed);
    LONGEST[s].fetch_max(ns, Ordering::Relaxed);
    HIST[s * BUCKETS + super::bucket(ns)].fetch_add(1, Ordering::Relaxed);
    let at = s * 3 + usize::from(ctx.class);
    CLASS_WAITS[at].fetch_add(1, Ordering::Relaxed);
    CLASS_NS[at].fetch_add(ns, Ordering::Relaxed);
}

/// Whether `[a, b)` and `[c, d)` have a 4 KiB page in common: what a flush at a title copy of `[c, d)` takes as a pending
/// refresh of `[a, b)` that it must wait for (the refresh reads the pages the copy writes). Empty ranges lie over nothing.
pub(crate) fn pages_overlap(a: usize, b: usize, c: usize, d: usize) -> bool {
    const PAGE: usize = 4096;
    if a >= b || c >= d {
        return false;
    }
    let (a, b) = (a / PAGE, b.div_ceil(PAGE));
    let (c, d) = (c / PAGE, d.div_ceil(PAGE));
    a < d && c < b
}

/// The lines of the window, one for each site that entered a join or waited, and the counters back to zero.
pub(super) fn report(frames: f64) {
    if !super::on() {
        return;
    }
    let take = |a: &[AtomicU64], i: usize| a[i].swap(0, Ordering::Relaxed);
    for s in 0..SITES {
        let (joins, waits, ns, longest) = (take(&JOINS, s), take(&WAITS, s), take(&NS, s), take(&LONGEST, s));
        let bins: Vec<u64> = (0..BUCKETS).map(|b| HIST[s * BUCKETS + b].swap(0, Ordering::Relaxed)).collect();
        let (a, b, bytes) = (take(&JOBS_A, s), take(&JOBS_B, s), take(&BYTES, s));
        let classed: Vec<(u64, u64, u64)> = (0..3)
            .map(|c| {
                let at = s * 3 + c;
                (take(&CLASSED, at), take(&CLASS_WAITS, at), take(&CLASS_NS, at))
            })
            .collect();
        let (pending, over) = (take(&PENDING, s), take(&OVER, s));
        if joins == 0 && waits == 0 {
            continue;
        }
        let ms = |ns: u64| ns as f64 / 1e6 / frames;
        let (aname, bname) = UNITS[s];
        let mut jobs = format!("{:.1} {aname}", a as f64 / frames);
        if !bname.is_empty() {
            jobs.push_str(&format!(", {:.1} {bname}", b as f64 / frames));
        }
        if bytes > 0 {
            jobs.push_str(&format!(", {:.2} MB", bytes as f64 / 1e6 / frames));
        }
        let mut flushes = String::new();
        if classed[1].0 + classed[2].0 > 0 {
            flushes = format!(
                "; flushes with refreshes pending {:.2} ({:.1} refreshes, {:.1} of them over the copy's pages): over a pending refresh {:.2} (waits {:.2}, {:.2} ms), none over it (defensive) {:.2} (waits {:.2}, {:.2} ms)",
                (classed[1].0 + classed[2].0) as f64 / frames,
                pending as f64 / (classed[1].0 + classed[2].0) as f64,
                over as f64 / (classed[1].0 + classed[2].0) as f64,
                classed[1].0 as f64 / frames,
                classed[1].1 as f64 / frames,
                ms(classed[1].2),
                classed[2].0 as f64 / frames,
                classed[2].1 as f64 / frames,
                ms(classed[2].2),
            );
        }
        tracing::info!(
            "kept waits per frame at {}: {:.2} joins, {:.2} waited {:.2} ms; per wait p50 {:.2} p95 {:.2} max {:.2} ms; jobs given {}{}",
            NAMES[s],
            joins as f64 / frames,
            waits as f64 / frames,
            ms(ns),
            super::percentile_wait(&bins, 0.5, longest),
            super::percentile_wait(&bins, 0.95, longest),
            longest as f64 / 1e6,
            jobs,
            flushes,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_of_the_sites_agree() {
        assert_eq!(NAMES.len(), SITES);
        assert_eq!(UNITS.len(), SITES);
        assert_eq!(Site::Textures as usize, SITES - 1);
        assert!(NAMES.iter().all(|n| !n.is_empty()));
        // A phase for each site that has one, none twice, each named for the site in the trace.
        let sites = [
            Site::Other,
            Site::Front,
            Site::Ahead,
            Site::FlushCopy,
            Site::FlushRun,
            Site::FlushEnd,
            Site::Send,
            Site::CardSteps,
            Site::Stale,
            Site::Snapshots,
            Site::Fill,
            Site::Textures,
        ];
        assert_eq!(sites.len(), SITES);
        for (i, site) in sites.iter().enumerate() {
            assert_eq!(*site as usize, i);
        }
        let mut phases: Vec<usize> = sites.iter().filter_map(|s| s.phase()).collect();
        let n = phases.len();
        phases.sort_unstable();
        phases.dedup();
        assert_eq!(phases.len(), n);
        assert_eq!(n, 9);
        assert_eq!(Site::Send.kind(), Wait::JoinUnder);
        assert_eq!(Site::FlushCopy.kind(), Wait::JoinRefresh);
        assert_eq!(Site::Snapshots.kind(), Wait::JoinSnapshots);
    }

    #[test]
    fn a_range_lies_over_another_when_they_share_a_page() {
        assert!(pages_overlap(0, 10, 5, 6));
        assert!(pages_overlap(4095, 4097, 0, 1), "the first page of the one is the page of the other's end");
        assert!(!pages_overlap(0, 4096, 4096, 8192));
        assert!(pages_overlap(0, 4097, 4096, 8192), "a byte of the second page");
        assert!(!pages_overlap(10, 10, 0, 100), "an empty range lies over nothing");
        assert!(!pages_overlap(0, 100, 50, 50));
        // The two-page rule against a byte by byte look, over random ranges.
        let mut seed = 77u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        for _ in 0..20_000 {
            let (a, c) = (next(40_000), next(40_000));
            let (b, d) = (a + next(9_000), c + next(9_000));
            // The pages each touches, one by one (no byte in a range of nothing).
            let pages_of = |from: usize, to: usize| -> std::collections::HashSet<usize> {
                if from >= to { std::collections::HashSet::new() } else { (from / 4096..=(to - 1) / 4096).collect() }
            };
            let pages = pages_of(a, b).intersection(&pages_of(c, d)).next().is_some();
            let bytes = a < b && c < d && a < d && c < b;
            assert_eq!(pages_overlap(a, b, c, d), pages);
            // Never a miss: bytes in common are pages in common.
            assert!(!bytes || pages_overlap(a, b, c, d));
        }
    }

    fn count(a: &[AtomicU64], s: Site) -> u64 {
        a[s as usize].load(Ordering::Relaxed)
    }

    #[test]
    fn the_lane_counts_a_join_at_its_site_and_a_flush_by_class_and_another_thread_counts_nothing() {
        std::thread::spawn(|| {
            let (joins, waits) = (count(&JOINS, Site::Stale), count(&WAITS, Site::Stale));
            let _ = enter(Site::Stale);
            assert_eq!(count(&JOINS, Site::Stale), joins, "not the lane: nothing is counted");
            leave(Ctx { site: Site::Other, class: 0 });
            assert_eq!(count(&WAITS, Site::Stale), waits);
        })
        .join()
        .unwrap();
        std::thread::spawn(|| {
            super::super::this_is_the_lane();
            let (joins, waits, ns) = (count(&JOINS, Site::FlushCopy), count(&WAITS, Site::FlushCopy), count(&NS, Site::FlushCopy));
            let classed = |c: usize| CLASSED[Site::FlushCopy as usize * 3 + c].load(Ordering::Relaxed);
            let (over, defensive) = (classed(1), classed(2));
            {
                let _at = super::super::at(Site::FlushCopy);
                units(3, 1, 1000);
                classify(4, 0);
                super::super::joined(5_000);
                {
                    let _nested = super::super::at(Site::Send);
                    super::super::joined(7_000);
                }
                // Back at the flush: its own site and class again.
                super::super::joined(2_000);
                classify(2, 1);
                super::super::joined(1_000);
                classify(0, 0);
            }
            assert_eq!(count(&JOINS, Site::FlushCopy), joins + 1);
            assert!(count(&WAITS, Site::FlushCopy) >= waits + 3);
            assert!(count(&NS, Site::FlushCopy) >= ns + 8_000);
            assert!(classed(2) > defensive && classed(1) > over);
            assert!(CLASS_NS[Site::FlushCopy as usize * 3 + 2].load(Ordering::Relaxed) >= 7_000);
            // After it the lane is at no site: a join is another's.
            let other = count(&WAITS, Site::Other);
            super::super::joined(10);
            assert!(count(&WAITS, Site::Other) > other);
        })
        .join()
        .unwrap();
    }
}

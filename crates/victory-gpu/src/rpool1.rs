//! The refresh pool's fixed cost per job, and its work lists (perf/rpool1, `VICTORY_RPOOL`).
//!
//! A submission's refreshes in front of its steps (`Batch::front_go`) are given to the kept threads as jobs of one copy
//! each (about 840-975 a frame). A profile of the pool threads (PLAN2-L12-PROF, `tasks\rpool1.md`) says what a job costs
//! in CPU: about half is the copy itself (`rep movsb` of the pages taken), the rest is fixed per job: the heap (a handful of
//! `Vec`s built and freed by every refresh: the pages the ledger lists, the runs, the parts written, the notes of pages
//! taken), the ledger and the journal's locks, the asking of the kernel's write watch, the clocks and the counters
//! of the phase. Two cuts, each its own bit, both live in the A/B and both leave the work the same:
//!
//! - [`SCRATCH`]: the `Vec`s of a refresh are the thread's own, kept from one refresh to the next (`Scratch`), and what
//!   the journal is asked for only when there is something to ask it (a refresh that took no page of a copy taken before
//!   has no parts to ask for: `by_parts` of an empty list is the list it was given, and no lock is taken to know it).
//! - [`CHUNK`]: the jobs are given to the threads in chunks, the costliest first: a job that is expected to take
//!   [`CHUNK_US`] or more (what the copy's refreshes took lately, or its range at 8 KiB a microsecond) is a chunk of its
//!   own, the small ones are packed, in that order, until a chunk is expected to take that long (or holds [`MOST_JOBS`]).
//!   A thread takes a chunk at a time: one claim, one clock read pair and one add to each of the phase's counters for all
//!   of the chunk's jobs, and the end of the phase is a chunk of small jobs, not the one long job taken last.
//!
//! The jobs, the spans of each, and what a refresh does to a copy are as they were: only the thread that does each, the
//! order between copies (which are independent) and what is counted per job change.

// (The parts the diagnostics builds time are not called by the others.)
#![allow(dead_code)]

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Scratch `Vec`s of the job path, and the journal asked only when there are parts to ask for.
pub(crate) const SCRATCH: u64 = 1;
/// Jobs in chunks, the costliest first.
pub(crate) const CHUNK: u64 = 2;
const ALL: u64 = SCRATCH | CHUNK;

/// A chunk is closed when its jobs are expected to take this long (microseconds), and a job expected to take that long
/// is a chunk of its own.
pub(crate) const CHUNK_US: u64 = 60;
/// Most jobs in one chunk.
pub(crate) const MOST_JOBS: usize = 24;

fn of_text(text: Option<&str>) -> u64 {
    match text.map(str::trim) {
        Some("1") | Some("all") => ALL,
        Some("scratch") => SCRATCH,
        Some("chunk") => CHUNK,
        Some(other) => other.parse::<u64>().map_or(0, |n| n & ALL),
        None => 0,
    }
}

/// Which cuts are on (`VICTORY_RPOOL=1` or `all`: both; `scratch`, `chunk`: one; a number: its bits). May change while
/// the title runs (`VICTORY_AB`); a flush reads it once and a refresh reads it once.
pub(crate) fn mask() -> u64 {
    #[cfg(test)]
    {
        let forced = FORCED.load(Relaxed);
        if forced != NONE {
            return forced;
        }
    }
    crate::ab::live_value!("VICTORY_RPOOL", u64, of_text)
}

#[cfg(test)]
const NONE: u64 = u64::MAX;

/// What a test makes of the switch for every thread (the refreshes run on kept threads): the tests that force it hold
/// `watch::ASKING_TESTS`, and what either cut does is the same work, so a test that does not force it meets it harmlessly.
#[cfg(test)]
static FORCED: AtomicU64 = AtomicU64::new(NONE);

#[cfg(test)]
pub(crate) fn force(mask: Option<u64>) {
    FORCED.store(mask.map_or(NONE, |m| m & ALL), Relaxed);
}

/// What one refresh builds, kept by its thread.
#[derive(Default)]
pub(crate) struct Scratch {
    /// The pages the ledger lists in the range.
    pub(crate) written: Vec<(usize, u64)>,
    /// The pages taken before and written since.
    pub(crate) again_at: Vec<(usize, u64)>,
    /// The entries a page taken removes from the ledger.
    pub(crate) settles: Vec<(usize, u64)>,
    /// The runs to take (from, to, whether the copy held it before).
    pub(crate) runs: Vec<(usize, usize, bool)>,
}

/// More entries than this in a `Vec` and it is not kept (a ring copy's thousands of pages are not carried by every thread).
const KEEP: usize = 1 << 12;

thread_local! {
    static KEPT: RefCell<Option<Box<Scratch>>> = const { RefCell::new(None) };
}

static REUSED: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

/// The thread's scratch, if the cut is on: the one kept (empty) or a new one. A refresh that runs inside another on the same
/// thread (a take that waits for its parts and is given another copy's job meanwhile) finds none kept and makes its own.
pub(crate) fn take(on: bool) -> Option<Box<Scratch>> {
    if !on {
        return None;
    }
    Some(match KEPT.with_borrow_mut(Option::take) {
        Some(kept) => {
            REUSED.fetch_add(1, Relaxed);
            kept
        }
        None => {
            MADE.fetch_add(1, Relaxed);
            Box::default()
        }
    })
}

/// Gives the scratch back to the thread (emptied; a big one is dropped).
pub(crate) fn give(scratch: Option<Box<Scratch>>) {
    let Some(mut scratch) = scratch else { return };
    scratch.written.clear();
    scratch.again_at.clear();
    scratch.settles.clear();
    scratch.runs.clear();
    if [
        scratch.written.capacity(),
        scratch.again_at.capacity(),
        scratch.settles.capacity(),
        scratch.runs.capacity(),
    ]
    .iter()
    .any(|&c| c > KEEP)
    {
        return;
    }
    KEPT.with_borrow_mut(|kept| {
        if kept.is_none() {
            *kept = Some(scratch);
        }
    });
}

/// How the jobs of a flush are cut into chunks: the order they are taken in (job numbers, the costliest first, the ties in
/// the order they came) and where each chunk ends in it.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Chunks {
    pub(crate) order: Vec<u32>,
    /// The end (exclusive) of each chunk in `order`.
    pub(crate) ends: Vec<u32>,
}

impl Chunks {
    pub(crate) fn len(&self) -> usize {
        self.ends.len()
    }

    /// The jobs of chunk `k`.
    pub(crate) fn jobs(&self, k: usize) -> &[u32] {
        let from = if k == 0 { 0 } else { self.ends[k - 1] as usize };
        &self.order[from..self.ends[k] as usize]
    }
}

/// `cost` (the microseconds each job is expected to take, by its number) cut into chunks: the costliest first; a job of
/// `chunk_us` or more alone, the others packed until the chunk is expected to take `chunk_us` or holds `most` jobs.
pub(crate) fn plan(cost: &[u64], chunk_us: u64, most: usize) -> Chunks {
    let mut order: Vec<u32> = (0..cost.len() as u32).collect();
    // (Stable: the ties stay in the order they came.)
    order.sort_by_key(|&j| std::cmp::Reverse(cost[j as usize]));
    let mut ends = Vec::with_capacity(order.len() / 4 + 2);
    let (mut sum, mut held) = (0u64, 0usize);
    for (i, &j) in order.iter().enumerate() {
        let c = cost[j as usize];
        if c >= chunk_us {
            // (Alone: whatever was being packed is closed first; it cannot be, the costliest come first.)
            if held > 0 {
                ends.push(i as u32);
                sum = 0;
                held = 0;
            }
            ends.push(i as u32 + 1);
            continue;
        }
        sum += c;
        held += 1;
        if sum >= chunk_us || held >= most {
            ends.push(i as u32 + 1);
            sum = 0;
            held = 0;
        }
    }
    if held > 0 {
        ends.push(order.len() as u32);
    }
    Chunks { order, ends }
}

// What the jobs' time was spent on, nanoseconds and counts, since the last frame line (diagnostics builds time the parts).
const ASK_NS: usize = 0;
const TAKE_NS: usize = 1;
const JOBS_RUN: usize = 2;
const BYTES: usize = 3;
const CHUNKS_RUN: usize = 4;
const CHUNKED_JOBS: usize = 5;
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The nanoseconds a refresh spent asking the write watch (`Shadow::update_free`).
pub(crate) fn asking(ns: u64) {
    STATS[ASK_NS].fetch_add(ns, Relaxed);
    crate::frontcensus::note_ask(ns);
}

/// The nanoseconds a refresh spent taking pages into the copy (`Shadow::copy_stale`'s `take_all`).
pub(crate) fn taking(ns: u64) {
    STATS[TAKE_NS].fetch_add(ns, Relaxed);
    crate::frontcensus::note_take(ns);
}

/// A chunk of `jobs` jobs done, with `spans` refreshes of which `bytes` bytes were copied.
pub(crate) fn chunked(jobs: usize, spans: u64, bytes: u64) {
    STATS[CHUNKS_RUN].fetch_add(1, Relaxed);
    STATS[CHUNKED_JOBS].fetch_add(jobs as u64, Relaxed);
    STATS[JOBS_RUN].fetch_add(spans, Relaxed);
    STATS[BYTES].fetch_add(bytes, Relaxed);
}

/// A refresh done outside a chunk: its bytes.
pub(crate) fn single(bytes: u64) {
    STATS[JOBS_RUN].fetch_add(1, Relaxed);
    STATS[BYTES].fetch_add(bytes, Relaxed);
}

/// The frame line, after the refresh walk's (`refresh1::line`): what the jobs' own time was spent on.
pub(crate) fn line(frames: f64) {
    let per = |i: usize| STATS[i].swap(0, Relaxed) as f64 / frames;
    let (ask, take, spans, bytes, chunks, chunked) = (
        per(ASK_NS) / 1e6,
        per(TAKE_NS) / 1e6,
        per(JOBS_RUN),
        per(BYTES),
        per(CHUNKS_RUN),
        per(CHUNKED_JOBS),
    );
    let (reused, made) = (
        REUSED.swap(0, Relaxed) as f64 / frames,
        MADE.swap(0, Relaxed) as f64 / frames,
    );
    if spans == 0.0 {
        return;
    }
    tracing::info!(
        "the refresh jobs' own parts per frame (VICTORY_RPOOL={}): {spans:.0} refreshes took {:.1} MB in all, {ask:.2} ms asking the write watch and {take:.2} ms taking the pages (summed over all threads, diagnostics builds only; \
         the rest of a job's time is the ledger, the locks, the clocks and the counters); {chunks:.1} chunks of {chunked:.0} jobs; scratch of a refresh: {reused:.0} kept ones used, {made:.1} made",
        mask(),
        bytes / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every job is in exactly one chunk, the chunks are in the order of cost, a job of `chunk_us` or more is alone, and
    /// the others are packed no further than `chunk_us` (or `most`).
    #[test]
    fn the_plan_holds_every_job_once_costliest_first_and_packs_the_small_ones() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for round in 0..400 {
            let n = next(200) as usize;
            let cost: Vec<u64> = (0..n)
                .map(|_| if next(10) == 0 { next(500) } else { next(30) })
                .collect();
            let (chunk_us, most) = (1 + next(100), 1 + next(30) as usize);
            let plan = plan(&cost, chunk_us, most);
            let mut seen = vec![false; n];
            let mut last_cost = u64::MAX;
            let mut previous_end = 0;
            for k in 0..plan.len() {
                let jobs = plan.jobs(k);
                assert!(!jobs.is_empty(), "round {round}: an empty chunk");
                assert!(plan.ends[k] as usize > previous_end);
                previous_end = plan.ends[k] as usize;
                assert!(
                    jobs.len() <= most.max(1),
                    "round {round}: {} jobs in a chunk of at most {most}",
                    jobs.len()
                );
                let sum: u64 = jobs.iter().map(|&j| cost[j as usize]).sum();
                if jobs.iter().any(|&j| cost[j as usize] >= chunk_us) {
                    assert_eq!(jobs.len(), 1, "round {round}: a long job shares its chunk");
                } else {
                    // Closed as soon as it holds enough: all but the last job are under the line.
                    let before = sum - cost[*jobs.last().unwrap() as usize];
                    assert!(
                        before < chunk_us || jobs.len() == 1,
                        "round {round}: a chunk held past its time"
                    );
                }
                for &j in jobs {
                    assert!(
                        !std::mem::replace(&mut seen[j as usize], true),
                        "round {round}: job {j} twice"
                    );
                    assert!(
                        cost[j as usize] <= last_cost,
                        "round {round}: not costliest first"
                    );
                    last_cost = cost[j as usize];
                }
            }
            assert!(seen.iter().all(|&s| s), "round {round}: a job left out");
            assert_eq!(previous_end, n);
        }
    }

    #[test]
    fn ties_stay_in_the_order_they_came() {
        let plan = plan(&[5, 5, 5, 5, 5, 5], 1000, 4);
        assert_eq!(plan.order, [0, 1, 2, 3, 4, 5]);
        assert_eq!(plan.ends, [4, 6]);
        assert_eq!(super::plan(&[], 60, 24), Chunks::default());
    }

    #[test]
    fn the_scratch_comes_back_empty_and_a_big_one_is_dropped() {
        let first = take(true).expect("on");
        assert!(take(false).is_none());
        let mut first = first;
        first.written.push((1, 2));
        first.runs.push((1, 2, true));
        let capacity = first.written.capacity();
        give(Some(first));
        let again = take(true).expect("on");
        assert!(again.written.is_empty() && again.runs.is_empty());
        assert_eq!(
            again.written.capacity(),
            capacity,
            "the kept one is the one given"
        );
        // Nested: while one is out the next call makes its own, and only one is kept.
        let nested = take(true).expect("on");
        give(Some(nested));
        give(Some(again));
        let mut big = take(true).expect("on");
        big.settles.reserve(KEEP * 2);
        give(Some(big));
        let next = take(true).expect("on");
        assert!(next.settles.capacity() <= KEEP, "a big scratch is not kept");
        give(Some(next));
    }

    #[test]
    fn the_text_of_the_switch() {
        assert_eq!(of_text(None), 0);
        assert_eq!(of_text(Some("1")), ALL);
        assert_eq!(of_text(Some("scratch")), SCRATCH);
        assert_eq!(of_text(Some("chunk")), CHUNK);
        assert_eq!(of_text(Some("2")), CHUNK);
        assert_eq!(of_text(Some("0")), 0);
        assert_eq!(of_text(Some("x")), 0);
    }
}

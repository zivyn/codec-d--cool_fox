//! The refresh walk's own numbers and its small cuts (perf/refresh1).
//!
//! A submission's refreshes in front of its steps ([`crate::host::Batch::front_go`]) are the largest class of the lane's
//! CPU. What it does, per flush: the spans the lists refer to are pruned (a copy that noted nothing new in the range, or
//! whose ledger holds nothing there, is left out), the kernel is asked about the rest, and a job for each copy is given
//! to the kept threads, the submitting thread helping, which waits for all of them. This module counts what each part
//! costs, per frame, and holds the switch of the cut that needs no new structure:
//!
//! - `VICTORY_REFRESH_INLINE=<us>`: a flush whose spans, as the copies' last refreshes took, are expected to take at
//!   most that many microseconds in all (and with no texture due) is done by the submitting thread itself, with no
//!   job given to the kept threads: nothing is woken, nothing is waited for. The wake-up of a kept thread is 50
//!   microseconds and more and a flush of 30 spans that copy a few pages each is shorter than that; the machine is 70 %
//!   busy and a thread woken for nothing takes a processor from someone. `=1` is the default of 150.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How many microseconds of expected work a flush may have to be done by the submitting thread alone (0: never).
/// May change while the title runs (`VICTORY_AB`): each flush reads it once.
pub(crate) fn inline_us() -> u64 {
    #[cfg(test)]
    {
        if let Some(forced) = FORCED.with(|f| f.get()) {
            return forced;
        }
    }
    fn of_text(text: Option<&str>) -> u64 {
        match text.map(str::trim).and_then(|t| t.parse::<u64>().ok()) {
            Some(1) => 150,
            Some(n) => n,
            None => 0,
        }
    }
    crate::ab::live_value!("VICTORY_REFRESH_INLINE", u64, of_text)
}

/// Whether the gate of the driven mode (`VICTORY_PAGE_REFRESH=2`) is first asked of the copy's own atomics
/// ([`crate::shadow::Shadow::fast_gate`]). May change while the title runs (`VICTORY_AB`).
pub(crate) fn fast_gate_on() -> bool {
    #[cfg(test)]
    {
        if let Some(forced) = FAST.with(|f| f.get()) {
            return forced;
        }
    }
    crate::ab::live_flag!("VICTORY_REFRESH_FASTGATE")
}

const FLUSHES: usize = 0;
const INLINED: usize = 1;
const SPANS: usize = 2;
const LEFT: usize = 3;
const JOBS: usize = 4;
const PRUNE_NS: usize = 5;
const POOL_NS: usize = 6;
const JOB_NS: usize = 7;
const TEXTURES: usize = 8;
const PREDICTED_US: usize = 9;

/// Since the last frame-rate line.
static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn count(what: usize, n: u64) {
    STATS[what].fetch_add(n, Relaxed);
}

/// What one flush of a submission's refreshes was: the spans it began with and those left after the prune, the jobs
/// (a copy's spans each) and the textures due, whether the submitting thread did it alone, the expected work in
/// microseconds (0 if not asked), and the nanoseconds of the prune and of the jobs' phase, in wall time.
pub(crate) struct Flush {
    pub(crate) spans: usize,
    pub(crate) left: usize,
    pub(crate) jobs: usize,
    pub(crate) textures: usize,
    pub(crate) inlined: bool,
    pub(crate) predicted_us: u64,
    pub(crate) prune_ns: u64,
    pub(crate) pool_ns: u64,
}

pub(crate) fn flushed(flush: &Flush) {
    count(FLUSHES, 1);
    count(INLINED, u64::from(flush.inlined));
    count(SPANS, flush.spans as u64);
    count(LEFT, flush.left as u64);
    count(JOBS, flush.jobs as u64);
    count(TEXTURES, flush.textures as u64);
    count(PREDICTED_US, flush.predicted_us);
    count(PRUNE_NS, flush.prune_ns);
    count(POOL_NS, flush.pool_ns);
}

/// The time a job of one copy's spans took, on whichever thread ran it (summed: the CPU of the jobs' phase).
pub(crate) fn job(ns: u64) {
    count(JOB_NS, ns);
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    let per = |i: usize| STATS[i].swap(0, Relaxed) as f64 / frames;
    let (flushes, inlined, spans, left, jobs, textures, predicted) = (
        per(FLUSHES),
        per(INLINED),
        per(SPANS),
        per(LEFT),
        per(JOBS),
        per(TEXTURES),
        per(PREDICTED_US),
    );
    let (prune, pool, job) = (per(PRUNE_NS) / 1e6, per(POOL_NS) / 1e6, per(JOB_NS) / 1e6);
    if flushes == 0.0 {
        return;
    }
    tracing::info!(
        "the refresh walk per frame (VICTORY_REFRESH_INLINE={}): {flushes:.1} flushes ({inlined:.1} done by the submitting thread alone) of \
         {spans:.0} spans, {left:.0} left after the prune, in {jobs:.0} jobs of one copy each, {textures:.1} textures due; the submitting thread's wall: \
         {prune:.2} ms pruning, {pool:.2} ms in the jobs' phase; the jobs' own time summed over all threads {job:.2} ms; the expected work of the flushes \
         asked about {predicted:.0} us",
        inline_us(),
    );
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// A test's value of `VICTORY_REFRESH_INLINE`, for its thread (the one that decides where a flush's jobs go).
#[cfg(test)]
pub(crate) fn force_inline(us: Option<u64>) {
    FORCED.with(|f| f.set(us));
}

/// How many flushes were done by the submitting thread alone since the start (tests only).
#[cfg(test)]
pub(crate) fn inlined_total() -> u64 {
    STATS[INLINED].load(Relaxed)
}

#[cfg(test)]
thread_local! {
    static FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A test's value of `VICTORY_REFRESH_FASTGATE`, for its thread.
#[cfg(test)]
pub(crate) fn force_fast_gate(on: Option<bool>) {
    FAST.with(|f| f.set(on));
}

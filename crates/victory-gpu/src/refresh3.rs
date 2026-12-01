//! The refresh walk's prune across threads, and the processor's lines brought in ahead of it (perf/refresh3).
//!
//! A submission's refreshes in front of its steps ([`crate::host::Batch::front_go`]) begin with a prune: the spans the
//! lists refer to are looked at one by one and those that a copy knows to hold nothing new (the memo of what it noted, the
//! ledger's gate, or a full look) are left out. In the dayroom (LEV43-SCR, `tasks\refresh3.md`) that is 5,600 spans a
//! frame in 14.7 flushes, 4,750 of them left out, and the prune is 2.83 ms of the submitting thread's wall a frame, since
//! it is done by that thread alone for every flush of fewer than 512 spans (and a look, for fewer than 256, is the dear
//! one: the copy's `copied` lock, the coverage, the ledger). Each span is a handful of lines of a copy that the thread
//! last touched a frame ago: the time is the wait for them, not the work.
//!
//! Two cuts, both off, both live in the A/B, neither changing what is refreshed or in which order:
//!
//! - `VICTORY_REFRESH_PRUNE=<n>` (`=1`: 96): a flush of at least `n` spans is pruned by the kept threads and this one
//!   together, in parts of 32 spans (before: the same only from 512, in parts of 256, and only the cheap look of the
//!   ones above 256; the look of the rest was always on the submitting thread alone). The spans left are the same
//!   ones in the same order: each is told `known` or not by whichever thread has its part, and the list is made after.
//! - `VICTORY_REFRESH_PREFETCH`: while the lists' steps are walked and while the spans are looked at, the processor is
//!   asked for the lines of the copy of the span a few places ahead (the ones the gate and the look read: [`Shadow::prefetch_gate`],
//!   [`Shadow::prefetch_ledger`]), so that the misses of several spans are waited for together instead of one after the
//!   other; and a look no longer writes into a copy a value it already holds ([`Shadow::note_looked`]: a line written
//!   by one thread is fetched from its processor by the next).
//!
//! What it counts, per frame: the flushes pruned across threads and by the submitting thread alone (with these
//! switches), the spans of each and the wall time the submitting thread spent in the prune of each.

use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// A span of a flush: the copy, from, to.
pub(crate) type Span = (Arc<Shadow>, usize, usize);

/// How many spans ahead the lines of a copy are asked for: the gate's lines, then (the copy's own line of the ledger being
/// read by then) the ledger's.
const AHEAD: usize = 6;
/// How many steps ahead of the walk over the lists' steps the lines of the copy of a refresh are asked for.
pub(crate) const STEPS_AHEAD: usize = 8;
/// What a prune that was not asked to look otherwise does (the code before this one): from how many spans and in parts of
/// how many.
const OLD_MIN: usize = 512;
const OLD_PART: usize = 256;
/// The parts of the prune across threads: a span is 0.5 to 1.5 microseconds, a part some 16 to 48.
const PART: usize = 32;
/// `VICTORY_REFRESH_PRUNE=1`: from how many spans.
const DEFAULT_MIN: usize = 96;
/// What `VICTORY_REFRESH_PRUNE` is when nothing sets it: [`DEFAULT_MIN`] since integ55 (SCR-A/B: worked -2.1 +-2.0 ms), as before
/// (0, the old code) in this crate's own tests. `=0` turns it off.
const UNSET: usize = if cfg!(test) { 0 } else { DEFAULT_MIN };

/// From how many spans a flush is pruned across threads (0: as before, `=0`; `VICTORY_REFRESH_PRUNE=<n>`, `=1` and unset are
/// [`DEFAULT_MIN`] since integ55). May change while the title runs (`VICTORY_AB`): each flush reads it once.
pub(crate) fn prune_min() -> usize {
    #[cfg(test)]
    {
        if let Some(forced) = FORCED.with(|f| f.get()) {
            return forced.min;
        }
    }
    fn of_text(text: Option<&str>) -> usize {
        match text.map(str::trim).and_then(|t| t.parse::<usize>().ok()) {
            Some(1) => DEFAULT_MIN,
            Some(n) => n,
            None => UNSET,
        }
    }
    crate::ab::live_value!("VICTORY_REFRESH_PRUNE", usize, of_text)
}

/// Whether the lines of the copies are asked for ahead (`VICTORY_REFRESH_PREFETCH=1`). May change while the title runs
/// (`VICTORY_AB`).
pub(crate) fn prefetch_on() -> bool {
    #[cfg(test)]
    {
        if let Some(forced) = FORCED.with(|f| f.get()) {
            return forced.prefetch;
        }
    }
    crate::ab::live_flag!("VICTORY_REFRESH_PREFETCH")
}

/// What one flush does, read once: the two switches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prune {
    /// From how many spans the prune is across threads.
    min: usize,
    /// Parts of how many spans.
    part: usize,
    /// Whether the lines of the spans ahead are asked for.
    prefetch: bool,
    /// Whether either switch is on (else the old code runs, untouched).
    on: bool,
}

impl Prune {
    pub(crate) fn read() -> Prune {
        let (n, prefetch) = (prune_min(), prefetch_on());
        Prune {
            min: if n > 0 { n } else { OLD_MIN },
            part: if n > 0 { PART } else { OLD_PART },
            prefetch,
            on: n > 0 || prefetch,
        }
    }

    /// Whether the prune is this module's (a switch is on).
    pub(crate) fn on(&self) -> bool {
        self.on
    }

    /// A prune of a test's own: across threads from `min` spans, in parts of `part`.
    #[cfg(test)]
    pub(crate) fn of_test(min: usize, part: usize, prefetch: bool) -> Prune {
        Prune {
            min,
            part,
            prefetch,
            on: true,
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct Forced {
    min: usize,
    prefetch: bool,
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<Forced>> = const { std::cell::Cell::new(None) };
}

/// A test's values of the two switches, for its thread (the one that reads them for a flush).
#[cfg(test)]
pub(crate) fn force(min: Option<usize>, prefetch: bool) {
    FORCED.with(|f| f.set(min.map(|min| Forced { min, prefetch })));
}

const S_ACROSS: usize = 0;
const S_ACROSS_SPANS: usize = 1;
const S_ACROSS_NS: usize = 2;
const S_ALONE: usize = 3;
const S_ALONE_SPANS: usize = 4;
const S_ALONE_NS: usize = 5;
const S_GONE: usize = 6;

/// Since the last frame-rate line.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn count(what: usize, n: u64) {
    STATS[what].fetch_add(n, Relaxed);
}

/// A pointer that the threads of a prune may read: what it points to is held by the caller until they are done.
struct Held<T>(*const T);

impl<T> Held<T> {
    // (A method, so that a closure takes the whole of it, which is `Send`, and not its pointer.)
    fn get(&self) -> *const T {
        self.0
    }
}

// SAFETY: only read, while the caller, which waits for the threads, holds what it points to.
unsafe impl<T> Send for Held<T> {}
unsafe impl<T> Sync for Held<T> {}

/// Asks for the lines of the copies of the spans `[i + AHEAD, i + 2 * AHEAD]`: the copy's own lines for the one furthest
/// ahead, the ledger's (which the copy's lines name) for the one nearest.
#[inline]
fn ahead_of(spans: &[Span], i: usize) {
    if let Some(far) = spans.get(i + 2 * AHEAD) {
        far.0.prefetch_gate();
    }
    if let Some(near) = spans.get(i + AHEAD) {
        near.0.prefetch_ledger();
    }
}

/// The first spans of a part, asked for before any is looked at.
#[inline]
fn prime(spans: &[Span], first: usize) {
    for span in spans.iter().skip(first).take(2 * AHEAD) {
        span.0.prefetch_gate();
    }
}

/// `spans` without those `known` says of, in the order they stand in: by the kept threads and this one in parts when
/// there are `prune.min` of them (and `wide`), else by this one alone, the lines of the spans ahead asked for with
/// `prune.prefetch`. `known` is the same as the old code's (`Shadow::nothing_new_noted`, or `Shadow::nothing_new`): which
/// thread asks it of which span changes nothing it answers.
pub(crate) fn retain_spans(
    spans: &mut Vec<Span>,
    wide: bool,
    prune: Prune,
    known: fn(&Shadow, usize, usize) -> bool,
) {
    let n = spans.len();
    if n == 0 {
        return;
    }
    let began = std::time::Instant::now();
    if !wide || n < prune.min {
        // (In place, the ones that stay moved to the front in their order, as the others are let go of.)
        if prune.prefetch {
            prime(spans, 0);
        }
        let mut kept = 0;
        for i in 0..n {
            if prune.prefetch {
                ahead_of(spans, i);
            }
            let (shadow, from, to) = &spans[i];
            if !known(shadow, *from, *to) {
                spans.swap(kept, i);
                kept += 1;
            }
        }
        spans.truncate(kept);
        count(S_ALONE, 1);
        count(S_ALONE_SPANS, n as u64);
        count(S_ALONE_NS, began.elapsed().as_nanos() as u64);
        count(S_GONE, (n - kept) as u64);
        return;
    }
    let said: Arc<Vec<AtomicBool>> = Arc::new((0..n).map(|_| AtomicBool::new(false)).collect());
    {
        let (held, said) = (Held(spans.as_ptr()), said.clone());
        let (part, prefetch) = (prune.part, prune.prefetch);
        crate::shadow::wide_each(n.div_ceil(part), move |p| {
            // SAFETY: the caller holds `spans` (and does not touch it) until `wide_each` has returned.
            let spans = unsafe { std::slice::from_raw_parts(held.get(), n) };
            let (first, end) = (p * part, ((p + 1) * part).min(n));
            if prefetch {
                prime(spans, first);
            }
            for i in first..end {
                if prefetch {
                    ahead_of(spans, i);
                }
                let (shadow, from, to) = &spans[i];
                if known(shadow, *from, *to) {
                    said[i].store(true, Relaxed);
                }
            }
        });
    }
    let mut kept = 0;
    for i in 0..n {
        if !said[i].load(Relaxed) {
            spans.swap(kept, i);
            kept += 1;
        }
    }
    spans.truncate(kept);
    count(S_ACROSS, 1);
    count(S_ACROSS_SPANS, n as u64);
    count(S_ACROSS_NS, began.elapsed().as_nanos() as u64);
    count(S_GONE, (n - kept) as u64);
}

/// The places among `spans` (copy by number, from, to) of those that no copy has noted as holding nothing new there, in
/// order: [`crate::host::batches`]'s `unnoted_spans` with this module's parts and lines ahead.
pub(crate) fn unnoted(
    copies: &[Arc<Shadow>],
    spans: &[(u32, usize, usize)],
    wide: bool,
    prune: Prune,
) -> Vec<usize> {
    let n = spans.len();
    let noted = |&(number, from, to): &(u32, usize, usize)| {
        copies[number as usize].nothing_new_noted(from, to - from)
    };
    let began = std::time::Instant::now();
    if !wide || n < prune.min {
        if prune.prefetch {
            for s in spans.iter().take(2 * AHEAD) {
                copies[s.0 as usize].prefetch_gate();
            }
        }
        let out: Vec<usize> = (0..n)
            .filter(|&i| {
                if prune.prefetch {
                    if let Some(far) = spans.get(i + 2 * AHEAD) {
                        copies[far.0 as usize].prefetch_gate();
                    }
                    if let Some(near) = spans.get(i + AHEAD) {
                        copies[near.0 as usize].prefetch_ledger();
                    }
                }
                !noted(&spans[i])
            })
            .collect();
        count(S_ALONE, 1);
        count(S_ALONE_SPANS, n as u64);
        count(S_ALONE_NS, began.elapsed().as_nanos() as u64);
        count(S_GONE, (n - out.len()) as u64);
        return out;
    }
    let said: Arc<Vec<AtomicBool>> = Arc::new((0..n).map(|_| AtomicBool::new(false)).collect());
    {
        let (held_copies, held_spans, said) =
            (Held(copies.as_ptr()), Held(spans.as_ptr()), said.clone());
        let copies_len = copies.len();
        let (part, prefetch) = (prune.part, prune.prefetch);
        crate::shadow::wide_each(n.div_ceil(part), move |p| {
            // SAFETY: the caller holds both slices until `wide_each` has returned.
            let (copies, spans) = unsafe {
                (
                    std::slice::from_raw_parts(held_copies.get(), copies_len),
                    std::slice::from_raw_parts(held_spans.get(), n),
                )
            };
            let (first, end) = (p * part, ((p + 1) * part).min(n));
            if prefetch {
                for s in spans.iter().skip(first).take(2 * AHEAD) {
                    copies[s.0 as usize].prefetch_gate();
                }
            }
            for i in first..end {
                if prefetch {
                    if let Some(far) = spans.get(i + 2 * AHEAD) {
                        copies[far.0 as usize].prefetch_gate();
                    }
                    if let Some(near) = spans.get(i + AHEAD) {
                        copies[near.0 as usize].prefetch_ledger();
                    }
                }
                let (number, from, to) = spans[i];
                if copies[number as usize].nothing_new_noted(from, to - from) {
                    said[i].store(true, Relaxed);
                }
            }
        });
    }
    let out: Vec<usize> = (0..n).filter(|&i| !said[i].load(Relaxed)).collect();
    count(S_ACROSS, 1);
    count(S_ACROSS_SPANS, n as u64);
    count(S_ACROSS_NS, began.elapsed().as_nanos() as u64);
    count(S_GONE, (n - out.len()) as u64);
    out
}

/// How many flushes were pruned across threads since the start (tests only).
#[cfg(test)]
pub(crate) fn across_total() -> u64 {
    STATS[S_ACROSS].load(Relaxed)
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    let per = |i: usize| STATS[i].swap(0, Relaxed) as f64 / frames;
    let (across, across_spans, across_ns, alone, alone_spans, alone_ns, gone) = (
        per(S_ACROSS),
        per(S_ACROSS_SPANS),
        per(S_ACROSS_NS) / 1e6,
        per(S_ALONE),
        per(S_ALONE_SPANS),
        per(S_ALONE_NS) / 1e6,
        per(S_GONE),
    );
    if across == 0.0 && alone == 0.0 {
        return;
    }
    tracing::info!(
        "the prune of the front refreshes per frame (VICTORY_REFRESH_PRUNE={}, VICTORY_REFRESH_PREFETCH={}): {across:.1} flushes across the threads \
         ({across_spans:.0} spans, {across_ns:.2} ms of the submitting thread's wall), {alone:.1} by the submitting thread alone ({alone_spans:.0} spans, \
         {alone_ns:.2} ms), {gone:.0} spans left out in all",
        prune_min(),
        u8::from(prefetch_on()),
    );
}

//! One line for each first use of DLSS and frame generation, with when it began and ended and on which thread.
//!
//! The first 3D frame of the title is its worst one (2.2 to 8 s, 38 of 38 cutscene runs of 2026-12-01), and the first upscaling
//! and the first frame generation switch-on are in it. What each lazy step costs there (Streamline's feature load, the optimal
//! sizes, the DLSS feature's creation inside the first `slEvaluateFeature`, the options and tags of frame generation, the first
//! present with it on, the swap chain's proxy) was seen only in dumps. A [`Step`] says it at INFO, one line each:
//!
//! `DLSS step: <name>: began <ms> ms, ended <ms> ms (took <ms> ms) on <thread>, use #<n>`
//!
//! `<ms>` is the clock of [`crate::host::now_ms`] (the log's own time stamps are on each line too). Only the first
//! [`LOGGED`] uses of a step are said, and any later one that takes [`SLOW_MS`] or more: the steady state is not a stream of lines.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Instant;

/// How many uses of each step are said (the first is the lazy one, the next are the steady state to compare it with; the six
/// modes of the first optimal sizes are six uses of one call).
pub(super) const LOGGED: u32 = 8;
/// A later use that takes this long is said too, in ms.
pub(super) const SLOW_MS: f64 = 50.0;

/// Whether use number `nth` (1-based) that took `took_ms` is said.
pub(super) fn said(nth: u32, took_ms: f64) -> bool {
    nth <= LOGGED || took_ms >= SLOW_MS
}

/// A step in progress: says itself when dropped.
pub(crate) struct Step {
    name: &'static str,
    began: Instant,
    began_ms: u64,
    nth: u32,
}

impl Step {
    /// `uses` is the counter of this call site.
    pub(super) fn begin(name: &'static str, uses: &AtomicU32) -> Step {
        Step { name, began: Instant::now(), began_ms: crate::host::now_ms(), nth: uses.fetch_add(1, Relaxed) + 1 }
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        let took_ms = self.began.elapsed().as_secs_f64() * 1000.0;
        if said(self.nth, took_ms) {
            say(self.name, self.began_ms, took_ms, self.nth);
        }
    }
}

/// The line of a step (also for a step timed by hand).
pub(super) fn say(name: &str, began_ms: u64, took_ms: f64, nth: u32) {
    let thread = std::thread::current();
    tracing::info!(
        "DLSS step: {name}: began {began_ms} ms, ended {} ms (took {took_ms:.2} ms) on {}, use #{nth}",
        began_ms + took_ms.round() as u64,
        thread.name().unwrap_or("an unnamed thread")
    );
}

/// `let _step = step!("what");`: times the rest of the block.
macro_rules! step {
    ($name:expr) => {{
        static USES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        $crate::streamline::steps::Step::begin($name, &USES)
    }};
}
pub(super) use step;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_uses_are_said_and_later_ones_only_when_slow() {
        assert!(said(1, 0.1));
        assert!(said(LOGGED, 0.1));
        assert!(!said(LOGGED + 1, SLOW_MS - 0.1));
        assert!(said(LOGGED + 1, SLOW_MS));
        assert!(said(10_000, 900.0));
    }

    #[test]
    fn a_step_counts_its_uses_by_call_site() {
        let uses = AtomicU32::new(0);
        let a = Step::begin("a", &uses);
        let b = Step::begin("a", &uses);
        assert_eq!((a.nth, b.nth), (1, 2));
        std::mem::forget(a);
        std::mem::forget(b);
        assert_eq!(uses.load(Relaxed), 2);
    }
}

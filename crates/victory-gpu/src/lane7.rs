//! Taking the lane's own CPU off its critical path (branch perf/lane7).
//!
//! The lane (`victory-submit`) prepares and sends every frame's work to the card, one submission after the other, and
//! in the dayroom at a steady state it sets the period in nine frames of ten: its own CPU is 62 % of the critical path
//! and no function of it is above 6 % (the profile is flat). What moves the frame is whole phases leaving the lane
//! thread, and the work that stays going faster. This module holds the second kind, whose work the title's order
//! cannot touch because it changes no step and no byte, only what the heap does for it:
//!
//! - [`alloc`]: a thread cache in front of the process heap for the lane and the helpers it works with
//!   (`VICTORY_LANE_ALLOC=1`, live in the A/B). The heap was 10 % of the lane's CPU.
//!
//! The first kind is stage A (`host::front`, `front2`, `prefetch`), whose invariants are in those modules.

pub(crate) mod alloc;

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The process heap: the system's (in diagnostics builds with its counters, `copystat`), with the thread cache in
/// front of it. Off until [`lane_sync`] turns it on, so every thread's blocks are the system's own, in the size of
/// their class, as ever.
///
/// OOM1: behind all of it, [`crate::rescue::Rescuing`] answers a refusal of the system (no commit left) by letting go of
/// what the host keeps for reuse and asking again, for a bounded time, before Rust aborts the process on it
/// (`VICTORY_COMMIT_RESCUE`, on).
#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: crate::rescue::Rescuing<alloc::Cached<crate::copystat::Counting>> =
    crate::rescue::Rescuing::new(alloc::Cached::new(crate::copystat::Counting));

#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: crate::rescue::Rescuing<alloc::Cached<std::alloc::System>> =
    crate::rescue::Rescuing::new(alloc::Cached::new(std::alloc::System));

/// The calling thread keeps blocks in a list of its own while `VICTORY_LANE_ALLOC` is on. For the lane and for the
/// threads it hands work to and takes work from (pools, stage A, the relay).
pub(crate) fn adopt_this_thread() {
    alloc::adopt_this_thread();
}

/// Once a loop of the lane: follows `VICTORY_LANE_ALLOC` (live in the A/B: `VICTORY_AB=10,VICTORY_LANE_ALLOC`), lets the
/// lane's lists go when it turns off, and says what the lists did every ten seconds while it is on.
pub(crate) fn lane_sync() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!("{}", build_line()));
    let on = crate::ab::live_flag!("VICTORY_LANE_ALLOC");
    if on != HEAP.is_on() {
        HEAP.set_on(on);
        if !on {
            // (What the other threads keep stays in their lists and is theirs when it is turned on again.)
            HEAP.flush_this_thread();
            HEAP.flush_depot();
        }
        tracing::info!(on, "the lane's allocation cache (VICTORY_LANE_ALLOC)");
    }
    if on {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let ms = BASE
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64;
        if ms >= NEXT.load(Relaxed) {
            NEXT.store(ms + 10_000, Relaxed);
            let s = alloc::stats_this_thread();
            let asked = s.hits + s.pulled + s.misses;
            tracing::info!(
                hits = s.hits,
                from_depot = s.pulled,
                misses = s.misses,
                kept = s.kept,
                batches_to_depot = s.pushed,
                given_back = s.freed,
                held = alloc::held_this_thread(),
                "the lane's allocation cache: {:.1} % of {} blocks asked for were in a list",
                if asked == 0 {
                    0.0
                } else {
                    100.0 * (s.hits + s.pulled) as f64 / asked as f64
                },
                asked
            );
        }
    }
}

/// What the compiler was told for this build, said once: the instruction sets it may use everywhere, not only in the
/// kernels that ask for them (`#[target_feature]`). A build made with `RUSTFLAGS=-C target-cpu=x86-64-v3` (branch
/// perf/lane13, profile `diag-lto`) says `avx2=true`; the plain one `avx2=false`.
pub(crate) fn build_line() -> String {
    format!(
        "this build's code generation (perf/lane13): avx2={} bmi2={} fma={} lzcnt={}, debug assertions {}",
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "bmi2"),
        cfg!(target_feature = "fma"),
        cfg!(target_feature = "lzcnt"),
        cfg!(debug_assertions)
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_build_line_says_what_the_compiler_was_told() {
        let line = super::build_line();
        for (name, on) in [
            ("avx2", cfg!(target_feature = "avx2")),
            ("bmi2", cfg!(target_feature = "bmi2")),
            ("fma", cfg!(target_feature = "fma")),
            ("lzcnt", cfg!(target_feature = "lzcnt")),
        ] {
            assert!(line.contains(&format!("{name}={on}")), "{line}");
        }
    }
}

//! Lines that an event of the title can write by the thousand (FIRSTBIND1).
//!
//! A pipeline's first bind, a shader translated, a host pipeline made and a buffer's copy put in the card's memory each wrote
//! an info line, ~9,000 of them in a process (3,084 for the first binds alone, ~1,000 a second in the burst at a cutscene's
//! entry). The line goes through `tracing` to the stderr lock, which every thread that logs takes, and the write under it is a
//! blocking `WriteFile`: 7 of 24 samples of the 8 list translators (STUCK dumps 2 s into the entry stall, premake1.md section
//! 7) were in it, so the threads that record the lists took turns at a log.
//!
//! By default these events are counted and said once a second ([`Tally`]: one line a second from whichever thread finds it
//! due, no lock for the others) and each one is a debug line (diagnostics builds, `VICTORY_LOG=debug`). `VICTORY_LOG_EACH=1`
//! brings back the line each, at info, in any build (the tools that read the first binds of a log, `bin/gi-census.py`, need it).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The time between two summary lines of a [`Tally`], in milliseconds.
const PERIOD_MS: u64 = 1000;

/// Whether each event writes its own line at info (`VICTORY_LOG_EACH=1`), as it did before the summaries.
pub(crate) fn each() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOG_EACH").is_some_and(|v| v != "0"))
}

/// Milliseconds since the first call, which is the clock of the tallies.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// A count of events with a summary line due at most once a second.
pub(crate) struct Tally {
    /// Events counted so far.
    total: AtomicU64,
    /// The count the last summary said.
    said: AtomicU64,
    /// The time (milliseconds) from which the next summary is due.
    due: AtomicU64,
}

impl Tally {
    pub(crate) const fn new() -> Self {
        Self {
            total: AtomicU64::new(0),
            said: AtomicU64::new(0),
            due: AtomicU64::new(0),
        }
    }

    /// Counts one event. `Some((events since the last summary, events in all))` for the one caller that is to say it:
    /// the first event, and then the first one at least a second after the last summary; `None` for every other.
    pub(crate) fn count(&self) -> Option<(u64, u64)> {
        self.count_at(now_ms())
    }

    fn count_at(&self, now: u64) -> Option<(u64, u64)> {
        let total = self.total.fetch_add(1, Relaxed) + 1;
        let due = self.due.load(Relaxed);
        if now < due
            || self
                .due
                .compare_exchange(due, now + PERIOD_MS, Relaxed, Relaxed)
                .is_err()
        {
            return None;
        }
        let said = self.said.swap(total, Relaxed);
        Some((total.saturating_sub(said), total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One summary a second, however many events there are, and what the summaries say adds up to the events.
    #[test]
    fn a_summary_is_due_once_a_second_and_they_add_up() {
        let t = Tally::new();
        assert_eq!(t.count_at(0), Some((1, 1)), "the first event says itself");
        let mut said = 1;
        for ms in 1..PERIOD_MS {
            assert_eq!(t.count_at(ms), None, "not due at {ms} ms");
        }
        let (n, total) = t.count_at(PERIOD_MS).expect("due a second after the first");
        said += n;
        assert_eq!((n, total), (PERIOD_MS, PERIOD_MS + 1));
        assert_eq!(t.count_at(PERIOD_MS + 1), None);
        let (n, total) = t.count_at(5_000).expect("due long after");
        said += n;
        assert_eq!(said, total);
    }

    /// Threads counting together: no event is lost, and the summaries never say more than the events.
    #[test]
    fn threads_counting_together_lose_no_event() {
        static T: Tally = Tally::new();
        let said = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for k in 0..8u64 {
                let said = &said;
                scope.spawn(move || {
                    for i in 0..20_000u64 {
                        // A clock that moves with the events, so that summaries fall due while the threads run.
                        if let Some((n, _)) = T.count_at((k * 20_000 + i) / 50) {
                            said.fetch_add(n, Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(T.total.load(Relaxed), 160_000);
        assert!(said.load(Relaxed) <= 160_000);
        assert!(said.load(Relaxed) > 0);
    }
}

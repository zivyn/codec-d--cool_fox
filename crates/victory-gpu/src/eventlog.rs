//! Lines that an event of the title can write by the thousand (FIRSTBIND1).
//!
//! A pipeline's first bind, a shader translated, a host pipeline made and a buffer's copy put in the card's memory each wrote
//! an info line, ~9,000 of them in a process (3,084 for the first binds alone, ~1,000 a second in the burst at a cutscene's
//! entry). The line goes through `tracing` to the stderr lock, which every thread that logs takes, and the write under it is a
//! blocking `WriteFile`: 7 of 24 samples of the 8 list translators (STUCK dumps 2 s into the entry stall, premake1.md section
//! 7) were in it, so the threads that record the lists took turns at a log.
//!
//! By default these events are counted ([`Tally`]: one `fetch_add` on the event's path, no lock, no clock) and the counts are
//! said by [`flush`], which the once-a-second line of the frame statistics (`host/meter.rs`) calls: one summary line per kind
//! that had events, `n` = the events since the last flush (so `n` of a row is the events of that second, and the last partial
//! second of a burst is in the next flush), `total` = all so far. Each event is also a debug line (diagnostics builds,
//! `VICTORY_LOG=debug`). `VICTORY_LOG_EACH=1` brings back the line each, at info, in any build (the tools that read the first
//! binds of a log, `bin/gi-census.py`, need it).

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether each event writes its own line at info (`VICTORY_LOG_EACH=1`; as for `VICTORY_DRIVER_AHEAD`, only `1` turns it
/// on), as it did before the summaries.
pub(crate) fn each() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOG_EACH").is_some_and(|v| v == "1"))
}

/// The tallies that have counted an event (each puts itself here once, at its first event).
static COUNTING: Mutex<Vec<&'static Tally>> = Mutex::new(Vec::new());

/// A count of one kind of event, said by [`flush`].
pub(crate) struct Tally {
    /// What the summary line says the events were (its message, up to the count).
    what: &'static str,
    /// Events counted so far.
    total: AtomicU64,
    /// The count the last flush said.
    said: AtomicU64,
    /// Whether it is in [`COUNTING`].
    listed: AtomicBool,
}

impl Tally {
    pub(crate) const fn new(what: &'static str) -> Self {
        Self {
            what,
            total: AtomicU64::new(0),
            said: AtomicU64::new(0),
            listed: AtomicBool::new(false),
        }
    }

    /// Counts one event: an atomic add, and the first time of all a visit to the list of tallies.
    pub(crate) fn count(&'static self) {
        self.total.fetch_add(1, Relaxed);
        if !self.listed.load(Relaxed) && !self.listed.swap(true, Relaxed) {
            COUNTING
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(self);
        }
    }

    /// `(events since the last call, events in all)`, when there are any since.
    fn take(&self) -> Option<(u64, u64)> {
        let total = self.total.load(Relaxed);
        let said = self.said.swap(total, Relaxed);
        (total > said).then_some((total - said, total))
    }
}

/// Says the counts of the second that ended: a line for each kind with events since the last call. One thread calls it
/// (the lines of the frame statistics, once a second), so `n` is exact.
pub(crate) fn flush() {
    flush_with(|what, n, total| {
        tracing::info!(n, total, "{what} (VICTORY_LOG_EACH=1: a line each)");
    });
}

fn flush_with(mut say: impl FnMut(&str, u64, u64)) {
    let counting = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
    for tally in counting.iter() {
        if let Some((n, total)) = tally.take() {
            say(tally.what, n, total);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a flush said of the tally `what`: (sum of the `n`, the last `total`, lines).
    fn said(what: &str) -> (u64, u64, usize) {
        let mut out = (0, 0, 0);
        flush_with(|w, n, total| {
            if w == what {
                out = (out.0 + n, total, out.2 + 1);
            }
        });
        out
    }

    /// A flush says each kind once with the events since the last flush, says nothing when there are none, and the
    /// `n` of all the flushes add up to the events (the tail of a burst is in the flush after it).
    #[test]
    fn a_flush_says_the_events_since_the_last_one() {
        static T: Tally = Tally::new("test: a flush says");
        assert_eq!(
            said(T.what),
            (0, 0, 0),
            "never counted: not listed, not said"
        );
        T.count();
        T.count();
        T.count();
        assert_eq!(said(T.what), (3, 3, 1));
        assert_eq!(said(T.what), (0, 0, 0), "nothing since");
        T.count();
        assert_eq!(said(T.what), (1, 4, 1));
        assert_eq!(
            COUNTING
                .lock()
                .unwrap()
                .iter()
                .filter(|t| t.what == T.what)
                .count(),
            1,
            "listed once"
        );
    }

    /// Threads counting while another flushes: no event is lost, the `n` of the flushes add up to the events.
    #[test]
    fn threads_counting_while_one_flushes_lose_no_event() {
        static T: Tally = Tally::new("test: threads counting");
        let done = AtomicBool::new(false);
        let mut sum = 0;
        std::thread::scope(|scope| {
            let counters: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        for _ in 0..20_000 {
                            T.count();
                        }
                    })
                })
                .collect();
            scope.spawn(|| {
                while !done.load(Relaxed) {
                    sum += said(T.what).0;
                    std::thread::yield_now();
                }
            });
            for c in counters {
                c.join().unwrap();
            }
            done.store(true, Relaxed);
        });
        let (rest, _, _) = said(T.what);
        assert_eq!(sum + rest, 160_000);
        assert_eq!(T.total.load(Relaxed), 160_000);
    }
}

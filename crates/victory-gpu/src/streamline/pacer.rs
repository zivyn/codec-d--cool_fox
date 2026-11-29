//! Streamline's own timeouts as the sign that frame generation is stuck, and what the present does about them (HANG41).
//!
//! Streamline's frame generation has worker threads (`nv.sl.dlss_g.thread.dlssg` and `.pacer`) and bounds its waits for them: a
//! flush that the pacer does not answer in time says `Worker thread 'nv.sl.dlss_g.thread.pacer' timed out` and
//! `Pacer flush has timed out on frame N` (both WARN, `thread.h` and `dlfg.cpp`), and a present that its worker does not answer
//! says `DLSS-G worker thread timed out during present`. The line is all it does about it: the worker that did not answer is
//! still where it was, and in three hangs of the title (G35-2, S8-0, LEV41d-CHK-R) it stayed there for good, with the title's
//! own watchdog ending the run 30 s later. (The pacer's other warning, `Wait on gpu fence timed out after 500ms` with `CPU
//! pacer is skipping the frame`, is a slow frame of the card's, comes about once in five minutes in healthy runs and is not
//! counted here.)
//!
//! [`HOLD`] counts those lines (the log callback of [`super`] says each one). At the next present, [`Hold::at_present`] says
//! that frame generation goes off for a while: 3 s the first time, twice as long each time it happens again within a minute of
//! the hold's end, 60 s the most. The present then asks Streamline for frame generation off (what the code already does for a
//! frame without an upscaling or an answer 39), which flushes and idles its workers, and asks for it on again when the hold is
//! over. `VICTORY_FG_PACER_HOLD_MS` (3000): the first hold; `0`: none (the lines are still counted, for the watch of
//! [`crate::stuck`]).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Whether `text`, a warning of Streamline's, is one of the timeouts of its frame generation workers.
pub(super) fn is_trouble(text: &str) -> bool {
    text.contains("Pacer flush has timed out")
        || text.contains("DLSS-G worker thread timed out")
        || text.contains("Worker thread flush timed out")
        || (text.contains("Worker thread '") && text.contains("' timed out"))
}

/// How long the holds are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rules {
    /// The first hold, ms.
    pub(super) first: u64,
    /// The longest hold, ms.
    pub(super) most: u64,
    /// A hold that begins this long after the end of the last one is a first again, ms.
    pub(super) forget: u64,
}

impl Rules {
    /// What the variable says: `None` when the holds are off.
    pub(super) fn from_env() -> Option<Rules> {
        let first = std::env::var("VICTORY_FG_PACER_HOLD_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(3000);
        (first != 0).then_some(Rules {
            first,
            most: 60_000,
            forget: 60_000,
        })
    }
}

/// What the present is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Nothing is held.
    Free,
    /// A hold is going on.
    Held,
    /// A hold begins now, for this long: the `strikes`th within a minute of each other.
    Begins { hold_ms: u64, strikes: u32 },
}

/// The count of the timeouts and the hold they make. Atomics: the log callback of Streamline's threads says, the presenting thread reads.
pub(super) struct Hold {
    /// Timeouts said since the start.
    troubles: AtomicU64,
    /// Timeouts a hold was made for.
    taken: AtomicU64,
    /// The hold lasts until this moment (`host::now_ms`); 0: none was ever made.
    until: AtomicU64,
    strikes: AtomicU32,
}

impl Hold {
    pub(super) const fn new() -> Self {
        Hold {
            troubles: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            until: AtomicU64::new(0),
            strikes: AtomicU32::new(0),
        }
    }

    /// A timeout was said.
    pub(super) fn trouble(&self) {
        self.troubles.fetch_add(1, Relaxed);
    }

    /// Timeouts said since the start.
    pub(super) fn troubles(&self) -> u64 {
        self.troubles.load(Relaxed)
    }

    /// Before a present, at `now` (ms): what is held. Called by the presenting thread only.
    pub(super) fn at_present(&self, now: u64, rules: Option<&Rules>) -> Verdict {
        let Some(rules) = rules else {
            return Verdict::Free;
        };
        let said = self.troubles.load(Relaxed);
        if said > self.taken.swap(said, Relaxed) {
            let ended = self.until.load(Relaxed);
            let strikes = if ended != 0 && now < ended.saturating_add(rules.forget) {
                self.strikes.load(Relaxed) + 1
            } else {
                1
            };
            self.strikes.store(strikes, Relaxed);
            let hold_ms = rules
                .first
                .saturating_mul(1u64 << (strikes - 1).min(16))
                .min(rules.most.max(rules.first));
            self.until.store(now + hold_ms, Relaxed);
            return Verdict::Begins { hold_ms, strikes };
        }
        if now < self.until.load(Relaxed) {
            Verdict::Held
        } else {
            Verdict::Free
        }
    }
}

/// The host's.
pub(super) static HOLD: Hold = Hold::new();

#[cfg(test)]
mod tests {
    use super::*;

    const RULES: Rules = Rules {
        first: 3000,
        most: 60_000,
        forget: 60_000,
    };

    #[test]
    fn the_timeouts_of_the_workers_are_known_and_the_slow_frame_of_the_card_is_not() {
        assert!(is_trouble(
            "[12-49-49][streamline][warn][tid:8812][183s:595ms:154us]thread.h:221[flush] Worker thread 'nv.sl.dlss_g.thread.pacer' timed out"
        ));
        assert!(is_trouble(
            "[12-49-49][streamline][warn][tid:8812][183s:595ms:449us]dlfg.cpp:787[processFrame] Pacer flush has timed out on frame 2958."
        ));
        assert!(is_trouble("DLSS-G worker thread timed out during present"));
        assert!(is_trouble("Worker thread flush timed out"));
        assert!(!is_trouble(
            "d3d12.cpp:1427[waitCPUFence] Wait on gpu fence timed out after 500ms value 41359"
        ));
        assert!(!is_trouble(
            "dlfg.cpp:437[operator ()] CPU pacer is skipping the frame (6893, 0) because of timeout."
        ));
        assert!(!is_trouble(
            "dlfgPresent.cpp:1323[presentCommon] Frame rate over 100.00ms, reseting frame timer"
        ));
    }

    #[test]
    fn nothing_is_held_until_a_timeout_is_said() {
        let hold = Hold::new();
        for now in [0, 10, 5000, 1_000_000] {
            assert_eq!(hold.at_present(now, Some(&RULES)), Verdict::Free);
        }
    }

    #[test]
    fn a_timeout_holds_for_the_first_bound_then_lets_go() {
        let hold = Hold::new();
        hold.trouble();
        assert_eq!(
            hold.at_present(1000, Some(&RULES)),
            Verdict::Begins {
                hold_ms: 3000,
                strikes: 1
            }
        );
        assert_eq!(hold.at_present(1100, Some(&RULES)), Verdict::Held);
        assert_eq!(hold.at_present(3999, Some(&RULES)), Verdict::Held);
        assert_eq!(hold.at_present(4000, Some(&RULES)), Verdict::Free);
        assert_eq!(hold.at_present(4100, Some(&RULES)), Verdict::Free);
    }

    #[test]
    fn many_lines_of_one_stall_are_one_hold() {
        let hold = Hold::new();
        for _ in 0..5 {
            hold.trouble();
        }
        assert_eq!(
            hold.at_present(1000, Some(&RULES)),
            Verdict::Begins {
                hold_ms: 3000,
                strikes: 1
            }
        );
        assert_eq!(hold.at_present(1001, Some(&RULES)), Verdict::Held);
        assert_eq!(hold.troubles(), 5);
    }

    #[test]
    fn a_timeout_soon_after_a_hold_doubles_it_up_to_the_most_and_a_quiet_minute_forgets() {
        let hold = Hold::new();
        let mut now = 1000;
        let mut holds = Vec::new();
        for _ in 0..8 {
            hold.trouble();
            let Verdict::Begins { hold_ms, strikes } = hold.at_present(now, Some(&RULES)) else {
                panic!("a hold begins")
            };
            holds.push((hold_ms, strikes));
            // The hold is over and the next timeout comes 5 s after.
            now += hold_ms + 5000;
            assert_eq!(hold.at_present(now - 5000, Some(&RULES)), Verdict::Free);
        }
        assert_eq!(
            holds.iter().map(|h| h.0).collect::<Vec<_>>(),
            [3000, 6000, 12_000, 24_000, 48_000, 60_000, 60_000, 60_000]
        );
        assert_eq!(holds[7].1, 8);
        // A minute without a timeout after the end of the last hold: a first one again.
        hold.trouble();
        assert_eq!(
            hold.at_present(now + 70_000, Some(&RULES)),
            Verdict::Begins {
                hold_ms: 3000,
                strikes: 1
            }
        );
    }

    #[test]
    fn with_the_holds_off_nothing_is_held_but_the_timeouts_are_counted() {
        let hold = Hold::new();
        hold.trouble();
        hold.trouble();
        assert_eq!(hold.at_present(1000, None), Verdict::Free);
        assert_eq!(hold.troubles(), 2);
    }
}

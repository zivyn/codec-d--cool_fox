//! The most a title frame may spend waiting for host pipelines, all threads and all kinds of pipeline together
//! (`VICTORY_FRAME_BUDGET`, on by default; `VICTORY_FRAME_BUDGET_MS`, 5000).
//!
//! The title ends itself when its main loop stores no heartbeat for 30 s (a watchdog of its own, found by
//! `victory_game::watchdog`), and its frame is waiting for the lists our threads translate. Each wait in `make` had
//! a limit of its own: half a second a frame for the draws, ten seconds for the passes over the screen, and a
//! dispatch waited for its pipeline up to two minutes each, one after the other, so a frame with many new compute
//! programs (a cold cache, a new area) stood as long as all their compiles took. Holding the title's watchdog
//! meanwhile kept it alive, and a frame of minutes is no better to play.
//!
//! This is the one limit above them: a window that opens with the first wait of a title frame (`frame::current`)
//! and lasts `limit`. Waits that end inside it count once however many threads wait together, as wall time does;
//! after it, every draw or dispatch whose pipeline is not made is dropped at once and the frame goes on without it
//! (the pipeline stays queued with the frame's priority, and the next frame finds it made). The window opens again
//! for the next frame, and, if the title does not begin a frame at all (loading), after as long as it was open, so
//! that a title that stands still for minutes does not lose every pipeline for those minutes.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// What the window lasts when `VICTORY_FRAME_BUDGET_MS` does not say.
pub(super) const DEFAULT_MS: u64 = 5000;

/// The parse of `VICTORY_FRAME_BUDGET_MS`: a number of milliseconds; anything else is the default, `0` is no limit
/// (the switch off).
pub(super) fn parse_limit(text: Option<&str>) -> Option<Duration> {
    let ms = text
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MS);
    (ms != 0).then(|| Duration::from_millis(ms))
}

/// The window's limit this run, or `None` when the budget is off (`VICTORY_FRAME_BUDGET=0`, or a limit of `0`).
/// May change while the title runs (`VICTORY_AB=..,VICTORY_FRAME_BUDGET=0`, diagnostics build).
pub(super) fn limit() -> Option<Duration> {
    if !crate::ab::live_value!("VICTORY_FRAME_BUDGET", bool, crate::ab::unless_zero) {
        return None;
    }
    static LIMIT: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| parse_limit(std::env::var("VICTORY_FRAME_BUDGET_MS").ok().as_deref()))
}

/// The window of the frame being recorded: the frame it belongs to and when it opened.
pub(super) struct Window {
    slot: Mutex<Option<(u64, Instant)>>,
}

impl Window {
    pub(super) const fn new() -> Window {
        Window {
            slot: Mutex::new(None),
        }
    }

    /// What a wait that begins at `now`, in `frame`, may last at most: what is left of the window (zero when it is
    /// over). The first wait of a frame opens it; one that comes `limit` after it closed, in a frame that did not
    /// end, opens another.
    pub(super) fn rest(&self, frame: u64, now: Instant, limit: Duration) -> Duration {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let opened = match *slot {
            Some((f, at)) if f == frame && now.saturating_duration_since(at) < limit * 2 => at,
            _ => {
                *slot = Some((frame, now));
                now
            }
        };
        limit.saturating_sub(now.saturating_duration_since(opened))
    }
}

/// The wait `own` (what the kind of pipeline would wait) cut to what is left of the frame's window, if there is one.
pub(super) fn capped(own: Duration, rest: Option<Duration>) -> Duration {
    rest.map_or(own, |rest| own.min(rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Duration = Duration::from_millis(5000);

    #[test]
    fn the_limit_is_five_seconds_unless_a_number_says_otherwise_and_zero_is_none() {
        assert_eq!(parse_limit(None), Some(LIMIT));
        assert_eq!(parse_limit(Some("2500")), Some(Duration::from_millis(2500)));
        assert_eq!(
            parse_limit(Some(" 3000 ")),
            Some(Duration::from_millis(3000))
        );
        assert_eq!(parse_limit(Some("not a number")), Some(LIMIT));
        assert_eq!(parse_limit(Some("0")), None);
    }

    #[test]
    fn the_first_wait_of_a_frame_opens_the_window_and_later_ones_share_what_is_left() {
        let w = Window::new();
        let t0 = Instant::now();
        assert_eq!(w.rest(7, t0, LIMIT), LIMIT);
        // Threads waiting together do not each get the whole of it: the window is wall time.
        assert_eq!(
            w.rest(7, t0 + Duration::from_millis(1200), LIMIT),
            Duration::from_millis(3800)
        );
        assert_eq!(
            w.rest(7, t0 + Duration::from_millis(4999), LIMIT),
            Duration::from_millis(1)
        );
        // Over: the frame goes on without the pipelines that are not made.
        assert_eq!(w.rest(7, t0 + LIMIT, LIMIT), Duration::ZERO);
        assert_eq!(
            w.rest(7, t0 + Duration::from_secs(9), LIMIT),
            Duration::ZERO
        );
    }

    #[test]
    fn the_next_frame_has_a_window_of_its_own() {
        let w = Window::new();
        let t0 = Instant::now();
        assert_eq!(w.rest(7, t0, LIMIT), LIMIT);
        assert_eq!(w.rest(7, t0 + LIMIT, LIMIT), Duration::ZERO);
        assert_eq!(w.rest(8, t0 + LIMIT, LIMIT), LIMIT);
    }

    #[test]
    fn a_frame_that_does_not_end_gets_a_new_window_after_the_time_it_was_closed() {
        let w = Window::new();
        let t0 = Instant::now();
        assert_eq!(w.rest(7, t0, LIMIT), LIMIT);
        // Closed for as long as it was open.
        assert_eq!(
            w.rest(7, t0 + Duration::from_millis(9999), LIMIT),
            Duration::ZERO
        );
        assert_eq!(w.rest(7, t0 + LIMIT * 2, LIMIT), LIMIT);
        assert_eq!(
            w.rest(7, t0 + LIMIT * 2 + Duration::from_secs(1), LIMIT),
            Duration::from_secs(4)
        );
    }

    #[test]
    fn a_kinds_own_limit_is_cut_to_the_window_when_there_is_one() {
        let two_minutes = Duration::from_secs(120);
        assert_eq!(capped(two_minutes, None), two_minutes);
        assert_eq!(
            capped(two_minutes, Some(Duration::from_secs(3))),
            Duration::from_secs(3)
        );
        assert_eq!(
            capped(Duration::from_millis(500), Some(Duration::from_secs(3))),
            Duration::from_millis(500)
        );
        assert_eq!(capped(two_minutes, Some(Duration::ZERO)), Duration::ZERO);
    }
}

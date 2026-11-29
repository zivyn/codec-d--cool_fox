//! `VICTORY_AUTOSTART=1`: Enter pressed when the title waits for it, not at
//! a fixed second (BOOT1).
//!
//! The title's start is two prompts that wait for a press and do nothing else
//! (the sign-in screen's "press A", then the start screen), with its loads in
//! between. A scripted `VICTORY_KEYS=50:Enter,75:Enter` has to be late enough
//! for the slowest machine, so on a fast one the title idles for most of it
//! (0.2 cores for 40 s before the first press on the test PC). This presses
//! when the title is waiting: the data streaming (DirectStorage reads) has
//! been quiet for a while, a minimum time after the start or after the last
//! press, and until the title draws its first 3D frame. A press that comes too
//! early is lost like a user's, and the next comes `gap` later.
//!
//! The decision is pure (the clock and the bytes read are arguments), so it is
//! tested here; `scripted()` in the parent feeds it.

use std::collections::VecDeque;
use std::time::Duration;

/// When to press.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    /// The earliest first press, counted from the first poll of input (the
    /// sign-in screen is up well before: ~6 s on the test PC).
    pub first_after: Duration,
    /// Streaming must have moved at most `quiet_bytes` in this long.
    pub quiet_for: Duration,
    pub quiet_bytes: u64,
    /// From one press to the next (the load that follows a press is ~17 s on
    /// the test PC: a press before it is done is lost).
    pub gap: Duration,
    /// Presses in all.
    pub max_presses: u32,
    /// How long a press is held (the title reads a key a few times a frame).
    pub hold: Duration,
}

impl Plan {
    pub(super) const DEFAULT: Plan = Plan {
        first_after: Duration::from_secs(10),
        quiet_for: Duration::from_secs(3),
        quiet_bytes: 24 << 20,
        gap: Duration::from_secs(18),
        max_presses: 4,
        hold: Duration::from_millis(300),
    };

    /// `VICTORY_AUTOSTART_GAP_S` and `VICTORY_AUTOSTART_MAX` over the default.
    pub(super) fn from_env() -> Plan {
        let value = |name: &str| std::env::var(name).ok();
        Plan::with(
            value("VICTORY_AUTOSTART_GAP_S").as_deref(),
            value("VICTORY_AUTOSTART_MAX").as_deref(),
        )
    }

    /// The default with the gap (seconds) and the most presses, as text; text
    /// that is not a number leaves the default.
    pub(super) fn with(gap_s: Option<&str>, max: Option<&str>) -> Plan {
        let number = |v: Option<&str>| v.and_then(|v| v.trim().parse::<u32>().ok());
        let mut plan = Plan::DEFAULT;
        if let Some(s) = number(gap_s) {
            plan.gap = Duration::from_secs(u64::from(s));
        }
        if let Some(n) = number(max) {
            plan.max_presses = n;
        }
        plan
    }
}

/// `VICTORY_AUTOSTART` is on (`1`).
pub(super) fn wanted() -> bool {
    std::env::var("VICTORY_AUTOSTART").is_ok_and(|v| v.trim() == "1")
}

/// What was seen and pressed so far.
pub(super) struct Ready {
    plan: Plan,
    /// (time, bytes read so far), oldest first: the newest one at least
    /// `quiet_for` old is the base of the quiet test.
    marks: VecDeque<(Duration, u64)>,
    last_press: Option<Duration>,
    held_until: Duration,
    presses: u32,
}

/// What a poll found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Press {
    /// A press began now: the number of it.
    Began(u32),
    Held,
    Up,
}

impl Ready {
    pub(super) fn new(plan: Plan) -> Ready {
        Ready {
            plan,
            marks: VecDeque::new(),
            last_press: None,
            held_until: Duration::ZERO,
            presses: 0,
        }
    }

    /// Is the key down at `now` (time since the first poll)? `read` is the
    /// bytes the streaming has read since the start, `drawing` that the title
    /// has drawn its first 3D frame (no more presses then).
    pub(super) fn poll(&mut self, now: Duration, read: u64, drawing: bool) -> Press {
        if now < self.held_until {
            return Press::Held;
        }
        // One mark every 100 ms is all the quiet test needs; the poll runs
        // far more often.
        if self
            .marks
            .back()
            .is_none_or(|&(t, _)| now.saturating_sub(t) >= Duration::from_millis(100))
        {
            self.marks.push_back((now, read));
        }
        // The base: the newest mark that is old enough; older ones go.
        while self.marks.len() > 1 && now.saturating_sub(self.marks[1].0) >= self.plan.quiet_for {
            self.marks.pop_front();
        }
        if drawing || self.presses >= self.plan.max_presses {
            return Press::Up;
        }
        let due = match self.last_press {
            None => now >= self.plan.first_after,
            Some(at) => now >= at + self.plan.gap,
        };
        let quiet = self.marks.front().is_some_and(|&(t, bytes)| {
            now.saturating_sub(t) >= self.plan.quiet_for
                && read.saturating_sub(bytes) <= self.plan.quiet_bytes
        });
        if !(due && quiet) {
            return Press::Up;
        }
        self.presses += 1;
        self.last_press = Some(now);
        self.held_until = now + self.plan.hold;
        Press::Began(self.presses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: f64 = (1 << 20) as f64;

    /// Polls every 50 ms up to `to` seconds; `rate(t, presses so far)` is the
    /// bytes a second the streaming reads at `t`. Returns when each press
    /// began and the last poll it was held at.
    fn run(
        ready: &mut Ready,
        to: f64,
        drawing_at: f64,
        rate: impl Fn(f64, &[f64]) -> f64,
    ) -> Vec<(f64, f64)> {
        let mut presses: Vec<(f64, f64)> = Vec::new();
        let mut bytes = 0.0;
        for ms in (0..=(to * 1000.0) as u64).step_by(50) {
            let t = ms as f64 / 1000.0;
            let began: Vec<f64> = presses.iter().map(|p| p.0).collect();
            bytes += rate(t, &began) * 0.05;
            match ready.poll(Duration::from_millis(ms), bytes as u64, t >= drawing_at) {
                Press::Began(_) => presses.push((t, t)),
                Press::Held => {
                    if let Some(last) = presses.last_mut() {
                        last.1 = t;
                    }
                }
                Press::Up => {}
            }
        }
        presses
    }

    /// The test PC's start, as the log of a run says: the title reads 40 MB/s
    /// until it shows the sign-in screen (6 s after the first poll), nothing
    /// there, a 17 s load after the first press (50 MB/s), a start screen that
    /// reads 3.5 MB/s, a heavy load after the second press.
    fn title(t: f64, presses: &[f64]) -> f64 {
        if t < 6.0 {
            return 40.0 * MB;
        }
        match presses {
            [] => 0.0,
            [a] if t < a + 17.5 => 50.0 * MB,
            [_] => 3.5 * MB,
            [a, _, ..] if t < a + 17.5 => 50.0 * MB,
            [_, b, ..] if t < b + 0.5 => 3.5 * MB,
            [_, b, ..] if t < b + 17.5 => 150.0 * MB,
            _ => 0.0,
        }
    }

    #[test]
    fn no_press_before_the_first_time_even_when_quiet() {
        let mut ready = Ready::new(Plan::DEFAULT);
        let presses = run(&mut ready, 9.9, f64::MAX, |_, _| 0.0);
        assert!(presses.is_empty());
    }

    #[test]
    fn the_first_press_comes_when_the_start_is_quiet_and_is_held() {
        let mut ready = Ready::new(Plan::DEFAULT);
        let presses = run(&mut ready, 12.0, f64::MAX, |t, _| {
            if t < 6.0 { 40.0 * MB } else { 0.0 }
        });
        // Streaming stopped at 6 s: quiet for 3 s at 9 s, but not before 10 s.
        assert_eq!(presses.len(), 1, "{presses:?}");
        let (began, last_held) = presses[0];
        assert!((10.0..10.1).contains(&began), "{began}");
        assert!(
            (0.2..0.4).contains(&(last_held - began)),
            "{}",
            last_held - began
        );
    }

    #[test]
    fn a_busy_stream_waits_for_quiet() {
        let mut ready = Ready::new(Plan::DEFAULT);
        // 20 MB a second until 14 s, then nothing: under 24 MB in 3 s from
        // 15.8 s on.
        let presses = run(&mut ready, 20.0, f64::MAX, |t, _| {
            if t < 14.0 { 20.0 * MB } else { 0.0 }
        });
        assert!((15.7..16.2).contains(&presses[0].0), "{presses:?}");
    }

    #[test]
    fn a_little_reading_is_quiet() {
        let mut ready = Ready::new(Plan::DEFAULT);
        // 3.5 MB a second: 10.5 MB in the window, under the 24 MB.
        let presses = run(&mut ready, 12.0, f64::MAX, |_, _| 3.5 * MB);
        assert!((10.0..10.1).contains(&presses[0].0), "{presses:?}");
    }

    #[test]
    fn the_second_press_waits_for_the_gap_and_for_the_load_to_end() {
        let mut ready = Ready::new(Plan::DEFAULT);
        let presses = run(&mut ready, 40.0, f64::MAX, title);
        // First at 10 s; its load runs to 27.5 s (not quiet, and the gap ends
        // at 28 s); the start screen's 3.5 MB/s is quiet 3 s after the load.
        assert_eq!(presses.len(), 2, "{presses:?}");
        assert!((10.0..10.1).contains(&presses[0].0), "{presses:?}");
        assert!((30.1..30.8).contains(&presses[1].0), "{presses:?}");
    }

    #[test]
    fn a_press_waits_while_the_stream_runs() {
        let mut ready = Ready::new(Plan::DEFAULT);
        let presses = run(&mut ready, 120.0, f64::MAX, |_, _| 100.0 * MB);
        assert!(presses.is_empty(), "{presses:?}");
    }

    #[test]
    fn presses_stop_at_the_first_3d_frame() {
        let mut ready = Ready::new(Plan::DEFAULT);
        let presses = run(&mut ready, 200.0, 40.0, |_, _| 0.0);
        assert_eq!(presses.len(), 2, "{presses:?}");
        assert!(presses.iter().all(|&(t, _)| t < 40.0), "{presses:?}");
    }

    #[test]
    fn presses_stop_at_the_most() {
        let mut ready = Ready::new(Plan {
            max_presses: 3,
            ..Plan::DEFAULT
        });
        let presses = run(&mut ready, 400.0, f64::MAX, |_, _| 0.0);
        assert_eq!(presses.len(), 3, "{presses:?}");
        // The first time, then a gap apart.
        assert!(
            (presses[1].0 - presses[0].0 - 18.0).abs() < 0.2,
            "{presses:?}"
        );
        assert!(
            (presses[2].0 - presses[1].0 - 18.0).abs() < 0.2,
            "{presses:?}"
        );
    }

    #[test]
    fn a_clock_that_stands_still_presses_once() {
        let mut ready = Ready::new(Plan::DEFAULT);
        let at = Duration::from_secs(30);
        assert_eq!(ready.poll(Duration::ZERO, 0, false), Press::Up);
        assert_eq!(ready.poll(at, 0, false), Press::Began(1));
        for _ in 0..1000 {
            assert_eq!(ready.poll(at, 0, false), Press::Held);
        }
        assert_eq!(
            ready.poll(at + Duration::from_millis(300), 0, false),
            Press::Up
        );
    }

    #[test]
    fn the_marks_stay_few() {
        let mut ready = Ready::new(Plan::DEFAULT);
        for i in 0..100_000u64 {
            ready.poll(Duration::from_micros(i * 100), i * 1000, true);
        }
        // 3 s of 100 ms marks and the base.
        assert!(ready.marks.len() <= 40, "{}", ready.marks.len());
    }

    #[test]
    fn the_numbers_come_from_the_text_over_the_default() {
        assert_eq!(Plan::with(None, None), Plan::DEFAULT);
        let plan = Plan::with(Some(" 25 "), Some("2"));
        assert_eq!(plan.gap, Duration::from_secs(25));
        assert_eq!(plan.max_presses, 2);
        assert_eq!(Plan::with(Some("soon"), Some("-1")), Plan::DEFAULT);
        assert_eq!(Plan::with(None, Some("0")).max_presses, 0);
    }

    #[test]
    fn no_presses_at_all_when_the_most_is_zero() {
        let mut ready = Ready::new(Plan::with(None, Some("0")));
        assert!(run(&mut ready, 100.0, f64::MAX, |_, _| 0.0).is_empty());
    }
}

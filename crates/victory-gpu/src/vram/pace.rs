//! The pace of the system's budget change events (ROOM3).
//!
//! The system fires the budget event at every change of the card's budget, and when the card is nearly full the
//! budget flaps by a few dozen MB at 40 events a second or more (19,418 in 8 minutes in one run, the budget
//! between 6,872 and 6,946 MB with the use steady). Each one used to wake the thread, ask the system twice, and
//! decide if room had come back by comparing with the event before, so a flap of 66 to 74 MB counted as room
//! that came back (329 times in that run) and every ninth event wrote a line. Here the thread is paced and the
//! decisions need a change that is real:
//!
//! - [`Pacer`]: the event is auto-reset, so the thread reads the newest state once per [`GAP_MS`] at most, at the
//!   first event after a quiet gap at once, the ones that come inside the gap together in one read at the end of
//!   it (a real drop is read within the gap, 100 ms, not at the next five-second line).
//! - [`LogGate`]: a line for a change of the budget that is real (128 MB or 2 %) and not more than one a second,
//!   unless the change is large; what was not said is counted and said with the next line.
//! - `room::came_back_step`: the low-water mark of the room and a rise of 64 MB or 2 % (the larger) of the budget over it.
//!
//! `VICTORY_BUDGET_PACE=0` is the old behaviour (every event read at once, each compared with the one before).

use std::sync::OnceLock;

const MB: u64 = 1 << 20;

/// The least time between two reads of the system's state because of events (ms).
pub(crate) const GAP_MS: u64 = 100;

/// Whether the events are paced (`VICTORY_BUDGET_PACE=0`: not, the way integ45 did it).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUDGET_PACE").is_none_or(|v| v != "0"))
}

/// Decides how long the thread waits before it reads, so that reads are [`GAP_MS`] apart at least.
#[derive(Debug, Default)]
pub(crate) struct Pacer {
    last_read: Option<u64>,
}

impl Pacer {
    pub(crate) const fn new() -> Self {
        Self { last_read: None }
    }

    /// The thread woke at `now` (ms) for an event: how long it sleeps before it reads (0: at once). The events
    /// that come while it sleeps set the event again, and the next wake reads them in one.
    pub(crate) fn delay(&self, now: u64) -> u64 {
        match self.last_read {
            Some(at) => (at + GAP_MS).saturating_sub(now),
            None => 0,
        }
    }

    /// The thread read at `now`.
    pub(crate) fn read(&mut self, now: u64) {
        self.last_read = Some(now);
    }
}

/// The least change of the budget that a line says (bytes) at this budget: 128 MB or 2 %.
pub(crate) fn said_change(budget: u64) -> u64 {
    (128 * MB).max(budget / 50)
}

/// Decides which events say a line.
#[derive(Debug, Default)]
pub(crate) struct LogGate {
    /// The budget the last line said and when (ms).
    said: Option<(u64, u64)>,
    /// Events since the last line.
    pub(crate) skipped: u64,
}

impl LogGate {
    pub(crate) const fn new() -> Self {
        Self {
            said: None,
            skipped: 0,
        }
    }

    /// An event left the budget at `budget` at `now` (ms): `Some(events not said since the last line)` if a line
    /// is due. The first event always says; then a change of [`said_change`] says if the last line is a second
    /// old, a change of 512 MB or more says at once.
    pub(crate) fn due(&mut self, budget: u64, now: u64) -> Option<u64> {
        let say = match self.said {
            None => true,
            Some((was, at)) => {
                let change = was.abs_diff(budget);
                change >= 512 * MB || (change >= said_change(budget) && now >= at + 1000)
            }
        };
        if say {
            self.said = Some((budget, now));
            Some(std::mem::take(&mut self.skipped))
        } else {
            self.skipped += 1;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One simulated event source: `(time ms, budget after it, use after it)`.
    struct Source {
        events: Vec<(u64, u64, u64)>,
    }

    impl Source {
        /// The state the system reports at `now` (the last event at or before it).
        fn state(&self, now: u64) -> (u64, u64) {
            self.events
                .iter()
                .rev()
                .find(|e| e.0 <= now)
                .map_or((0, 0), |e| (e.1, e.2))
        }
    }

    /// What the thread saw in a run of the paced loop over `source` up to `end` ms.
    #[derive(Default)]
    struct Run {
        reads: u64,
        fires: Vec<u64>,
        lines: Vec<u64>,
        /// When each read happened and the budget it published.
        published: Vec<(u64, u64)>,
    }

    /// The thread's loop on a virtual clock: wait for the (auto-reset) event, sleep the pacer's delay, read the
    /// newest state, decide as `os::start` does. `paced = false` is the old loop: read at once, compare with the
    /// event before.
    fn run(source: &Source, end: u64, paced: bool) -> Run {
        let mut out = Run::default();
        let mut pacer = Pacer::new();
        let mut gate = LogGate::new();
        let mut low = crate::room::UNSEEN_FREE;
        let mut before_free = crate::room::UNSEEN_FREE;
        let mut before_budget = 0u64;
        let mut next = 0usize; // The first event not yet consumed by a wake.
        let mut now = 0u64;
        while next < source.events.len() {
            // Wait: the event is set by the first event after the last wake.
            now = now.max(source.events[next].0);
            if now > end {
                break;
            }
            // The wake clears the event: the events up to now are in it.
            while next < source.events.len() && source.events[next].0 <= now {
                next += 1;
            }
            // Events that come while the thread sleeps set the event again: the next wake is at once.
            if paced {
                now += pacer.delay(now);
            }
            let (budget, used) = source.state(now);
            out.reads += 1;
            out.published.push((now, budget));
            pacer.read(now);
            let free = budget.saturating_sub(used);
            let came_back = if paced {
                crate::room::came_back_step(&mut low, free, budget)
            } else {
                let c = crate::room::room_came_back(before_free, free);
                before_free = free;
                c
            };
            if came_back {
                out.fires.push(now);
            }
            let line = if paced {
                gate.due(budget, now)
            } else {
                // The old rule: a change of 32 MB or more from the event before.
                let said = before_budget == 0 || before_budget.abs_diff(budget) >= 32 * MB;
                before_budget = budget;
                said.then_some(0)
            };
            if let Some(n) = line {
                out.lines.push(n);
            }
        }
        out
    }

    /// The card's budget flapping between 6,872 and 6,946 MB with 6,567 MB in use, an event every 25 ms for
    /// `secs` seconds, from `from` (ms).
    fn flap(events: &mut Vec<(u64, u64, u64)>, from: u64, secs: u64, used: u64) {
        let mut t = from;
        let mut high = false;
        while t < from + secs * 1000 {
            events.push((t, if high { 6946 * MB } else { 6872 * MB }, used));
            high = !high;
            t += 25;
        }
    }

    #[test]
    fn a_flapping_budget_is_read_ten_times_a_second_and_is_not_room_that_came_back() {
        let mut events = Vec::new();
        flap(&mut events, 0, 60, 6567 * MB);
        let source = Source { events };
        let paced = run(&source, 60_000, true);
        let old = run(&source, 60_000, false);
        // 2,400 events: the old loop read every one; the paced one at most ten a second.
        assert_eq!(old.reads, 2400);
        assert!(paced.reads <= 603, "{} reads", paced.reads);
        assert!(paced.reads >= 590, "{} reads", paced.reads);
        // The 66 to 74 MB flap was room that came back for the old rule at every other event, for the new one never.
        assert!(old.fires.len() > 1000, "{}", old.fires.len());
        assert_eq!(paced.fires.len(), 0);
        // Lines: the first one, and none more for a flap under 1 % of the budget.
        assert_eq!(paced.lines.len(), 1);
        assert!(old.lines.len() > 1000, "{}", old.lines.len());
    }

    #[test]
    fn a_real_drop_of_the_budget_is_read_within_the_gap_in_the_middle_of_a_flap() {
        let mut events = Vec::new();
        flap(&mut events, 0, 30, 6567 * MB);
        // At 30,010 ms another application takes 700 MB of the budget and the flap goes on around the new value.
        let mut t = 30_010;
        let mut high = false;
        while t < 60_000 {
            events.push((t, if high { 6246 * MB } else { 6172 * MB }, 6567 * MB));
            high = !high;
            t += 25;
        }
        let source = Source { events };
        let run = run(&source, 60_000, true);
        let seen = run
            .published
            .iter()
            .find(|&&(at, budget)| at >= 30_010 && budget < 6300 * MB)
            .expect("the drop is read");
        assert!(
            seen.0 - 30_010 <= GAP_MS,
            "read {} ms after",
            seen.0 - 30_010
        );
        // It was said (a change of 512 MB or more says at once), once.
        assert_eq!(run.lines.len(), 2);
    }

    #[test]
    fn room_that_really_comes_back_is_seen_once_within_the_gap() {
        let mut events = Vec::new();
        flap(&mut events, 0, 10, 6567 * MB);
        // At 10,000 ms 600 MB of the card's use goes (another application closed), the flap goes on.
        let mut t = 10_000;
        let mut high = false;
        while t < 20_000 {
            events.push((t, if high { 6946 * MB } else { 6872 * MB }, 5967 * MB));
            high = !high;
            t += 25;
        }
        let source = Source { events };
        let run = run(&source, 20_000, true);
        assert_eq!(run.fires.len(), 1, "{:?}", run.fires);
        assert!(
            run.fires[0] - 10_000 <= GAP_MS,
            "fired {} ms after",
            run.fires[0] - 10_000
        );
    }

    #[test]
    fn a_slow_climb_of_the_room_is_room_that_came_back_which_the_old_rule_never_saw() {
        // The room goes up by 20 MB at every event for 20 events (400 MB in all), 100 ms apart.
        let events: Vec<(u64, u64, u64)> = (0..20u64)
            .map(|i| (i * 100, 7000 * MB, (6600 - 20 * i) * MB))
            .collect();
        let source = Source { events };
        let new = run(&source, 5000, true);
        let old = run(&source, 5000, false);
        assert_eq!(old.fires.len(), 0);
        assert!((2..=3).contains(&new.fires.len()), "{:?}", new.fires);
    }

    #[test]
    fn the_first_read_is_at_once_and_one_after_a_quiet_gap_is_too() {
        let mut p = Pacer::new();
        assert_eq!(p.delay(5), 0);
        p.read(5);
        assert_eq!(p.delay(6), GAP_MS - 1);
        assert_eq!(p.delay(5 + GAP_MS), 0);
        assert_eq!(p.delay(5 + GAP_MS + 700), 0);
    }

    #[test]
    fn the_lines_are_for_real_changes_and_not_more_than_one_a_second() {
        let mut g = LogGate::new();
        assert_eq!(g.due(7189 * MB, 0), Some(0));
        // 200 MB is a change, but the last line is not a second old: not said.
        assert_eq!(g.due(6989 * MB, 100), None);
        assert_eq!(g.due(6989 * MB, 1100), Some(1));
        // 40 MB is not a change at any time.
        assert_eq!(g.due(6950 * MB, 5000), None);
        // 790 MB is said at once.
        assert_eq!(g.due(6200 * MB, 5001), Some(1));
        assert_eq!(said_change(7189 * MB), 7189 * MB / 50);
        assert_eq!(said_change(1000 * MB), 128 * MB);
    }
}

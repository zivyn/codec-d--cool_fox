//! Our threads ranked by processor time a frame, each with what kind of time it is (CPU3B): the line that answers
//! "which of our threads burn a processor without work to do".
//!
//! The census (`census.rs`) says how much each group ran and how often its threads were switched in. A thread that
//! waits when it has nothing to do and runs when it has work shows as processor time that follows its wakes: so much
//! time to each wake is work. A thread that is polling is the other shape: many wakes, each a few microseconds
//! (a timer that finds nothing), and one that spins is a thread that runs and almost never waits (processor time with
//! no wakes to go with it). Neither shape needs a profiler: both are in the two numbers the census already has, and
//! this module only reads them side by side, per group, with the same words for every run so that rows compare.
//!
//! The classes are hints with fixed limits (below), not measurements of the loop: a thread that is `poll` or `spin` is
//! worth a look at its code, and one that is `work` is not a place to look for waste by this line.

use super::census::{Group, Kind, Switched};

/// Fewest wakes a frame for a group to be called a poll (a rare wake is not a pattern).
const POLL_WAKES: f64 = 20.0;
/// A wake that costs less than this many microseconds of processor time is a poll that found nothing to do.
const POLL_US: f64 = 25.0;
/// A busiest thread at least this many cores, almost all of it user time, with few wakes a frame: a spin.
const SPIN_CORES: f64 = 0.3;
const SPIN_USER: f64 = 0.97;
/// Wakes a frame per thread of the group under which a busy group is not waiting for anything.
const SPIN_WAKES_PER_THREAD: f64 = 3.0;
/// Groups under this many ms a frame are left out of the line.
const LEAST_MS: f64 = 0.2;

/// What a group's time looks like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// Time follows the wakes: it waits when there is nothing to do.
    Work,
    /// Many short wakes that find little to do.
    Poll,
    /// Runs and does not wait: processor time without wakes.
    Spin,
}

impl Shape {
    pub(crate) fn word(self) -> &'static str {
        match self {
            Shape::Work => "work",
            Shape::Poll => "poll",
            Shape::Spin => "spin",
        }
    }
}

/// The shape of a group from its numbers a frame: processor time in ms (`cpu_ms`), the share of it in user mode, the
/// switches in (`wakes`), its threads that ran, and the busiest of them in cores.
pub(crate) fn shape(cpu_ms: f64, user_share: f64, wakes: f64, threads: usize, busiest: f64) -> Shape {
    let threads = threads.max(1) as f64;
    if busiest >= SPIN_CORES && user_share >= SPIN_USER && wakes < SPIN_WAKES_PER_THREAD * threads {
        return Shape::Spin;
    }
    if wakes >= POLL_WAKES && cpu_ms * 1000.0 / wakes < POLL_US {
        return Shape::Poll;
    }
    Shape::Work
}

/// The line: every group of ours and of the driver that ran at least [`LEAST_MS`] a frame, biggest first, each as
/// `name (threads): ms a frame (user share), wakes a frame, microseconds a wake, shape`, then the total of ours and
/// how much of it is `poll` or `spin`. The title's own threads are one group ("title") and are not classed (the game's
/// code decides what they do): they are listed for the size only.
pub(crate) fn text(groups: &[Group], switched: Option<&Switched>, frames: u64, wall_ms: f64) -> String {
    let per = |v: f64| v / frames.max(1) as f64;
    let wakes_of = |g: &Group| -> Option<f64> {
        let s = switched?;
        let found = s.groups.iter().find(|w| w.name == g.name && w.kind == g.kind)?;
        Some(per(found.switches as f64))
    };
    let (mut ours, mut wasted) = (0.0, 0.0);
    let mut rows: Vec<(f64, String)> = Vec::new();
    for g in groups.iter().filter(|g| g.kind != Kind::Title) {
        let cpu = per(g.total());
        if cpu < LEAST_MS {
            continue;
        }
        let user = if g.total() > 0.0 { g.user_ms / g.total() } else { 0.0 };
        let wakes = wakes_of(g);
        // (No switch table, no shape: only the size.)
        let word = wakes.map(|w| shape(cpu, user, w, g.threads, g.busiest));
        if g.kind == Kind::Ours {
            ours += cpu;
            if matches!(word, Some(Shape::Poll | Shape::Spin)) {
                wasted += cpu;
            }
        }
        let tail = match (wakes, word) {
            (Some(w), Some(s)) => format!(", {w:.0} wakes, {:.0} us a wake, {}", if w > 0.0 { cpu * 1000.0 / w } else { 0.0 }, s.word()),
            _ => String::new(),
        };
        rows.push((cpu, format!("{} {} ({} thr, {:.0}% user, max {:.2} core{tail})", if g.kind == Kind::Ours { "ours" } else { "driver" }, g.name, g.threads, 100.0 * user, g.busiest)));
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let title = groups.iter().filter(|g| g.kind == Kind::Title).fold(0.0, |a, g| a + per(g.total()));
    format!(
        "CPU census, our threads ranked, ms a frame over {frames} frames in {wall_ms:.0} ms: ours {ours:.1} (poll or spin: {wasted:.1}), title {title:.1}; {}",
        rows.iter().map(|r| r.1.as_str()).collect::<Vec<_>>().join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::super::census::Switching;
    use super::*;

    fn group(name: &str, kind: Kind, threads: usize, user_ms: f64, kernel_ms: f64, busiest: f64) -> Group {
        Group { name: name.into(), kind, threads, user_ms, kernel_ms, busiest }
    }

    #[test]
    fn a_thread_that_runs_without_waiting_is_a_spin() {
        // 0.5 core, all of it user, one thread, 2 wakes in the interval.
        assert_eq!(shape(50.0, 0.99, 2.0, 1, 0.5), Shape::Spin);
        // The same with kernel time in it (a Sleep(0) loop is a call into the kernel): the lane's 91 % is work.
        assert_eq!(shape(57.0, 0.91, 195.0, 1, 0.55), Shape::Work);
        // Eight list threads, each 0.28 core, wakes in the hundreds: work.
        assert_eq!(shape(198.0, 0.93, 620.0, 8, 0.28), Shape::Work);
        // Busy but not a core: no spin.
        assert_eq!(shape(10.0, 0.99, 1.0, 1, 0.1), Shape::Work);
    }

    #[test]
    fn many_short_wakes_that_find_nothing_are_a_poll() {
        // 500 wakes of 4 us.
        assert_eq!(shape(2.0, 0.5, 500.0, 1, 0.02), Shape::Poll);
        // The same wakes with 100 us of work each are work.
        assert_eq!(shape(50.0, 0.9, 500.0, 1, 0.3), Shape::Work);
        // A few wakes are not a pattern, however short.
        assert_eq!(shape(0.01, 0.5, 5.0, 1, 0.0), Shape::Work);
    }

    #[test]
    fn the_line_ranks_ours_by_time_and_adds_up_the_polls_and_spins() {
        let groups = vec![
            group("title", Kind::Title, 30, 300.0, 40.0, 0.8),
            group("victory-list", Kind::Ours, 8, 1900.0, 100.0, 0.28),
            group("victory-spin", Kind::Ours, 1, 400.0, 0.0, 0.45),
            group("victory-tick", Kind::Ours, 1, 8.0, 12.0, 0.01),
            group("nvwgf2umx", Kind::Other, 3, 3.0, 1.0, 0.01),
            group("victory-idle", Kind::Ours, 1, 0.1, 0.0, 0.0),
        ];
        let switched = Switched {
            groups: vec![
                Switching { name: "victory-list".into(), kind: Kind::Ours, threads: 8, switches: 6000 },
                Switching { name: "victory-spin".into(), kind: Kind::Ours, threads: 1, switches: 5 },
                Switching { name: "victory-tick".into(), kind: Kind::Ours, threads: 1, switches: 5000 },
            ],
            ..Default::default()
        };
        let t = text(&groups, Some(&switched), 10, 1000.0);
        // 10 frames: list 200 ms a frame, spin 40, tick 2 (500 wakes, 4 us each), the driver 0.4, idle left out.
        assert!(t.contains("ours 242.0 (poll or spin: 42.0), title 34.0"), "{t}");
        let (list, spin, tick) = (t.find("ours victory-list").unwrap(), t.find("ours victory-spin").unwrap(), t.find("ours victory-tick").unwrap());
        assert!(list < spin && spin < tick, "{t}");
        assert!(t.contains("600 wakes, 333 us a wake, work"), "{t}");
        assert!(t.contains("spin)") || t.contains(", spin"), "{t}");
        assert!(t.contains("500 wakes, 4 us a wake, poll"), "{t}");
        assert!(t.contains("driver nvwgf2umx"), "{t}");
        assert!(!t.contains("victory-idle"), "{t}");
    }

    #[test]
    fn without_the_switch_table_only_the_size_is_said() {
        let groups = vec![group("victory-list", Kind::Ours, 8, 1900.0, 100.0, 0.28)];
        let t = text(&groups, None, 10, 1000.0);
        assert!(t.contains("ours victory-list (8 thr, 95% user, max 0.28 core)"), "{t}");
        assert!(t.contains("(poll or spin: 0.0)"), "{t}");
    }
}

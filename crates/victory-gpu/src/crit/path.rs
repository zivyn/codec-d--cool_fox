//! The walk of a frame's chain from the events: every instant of the frame's period is given to the one the frame was
//! waiting for then. Pure arithmetic on intervals of ticks, tested on synthetic traces (the Python reader
//! `crit-read.py` does the same on the files).
//!
//! If the title stood at the present, the lane set the period: its time between the title's previous return and the end
//! of its Present is split by its waits (each instant to the innermost wait that covers it) and the rest is its own work;
//! its waits for the card are split into the part while the card ran something and the part while it had nothing
//! queued (the landing's and the wake's latency). If the title did not stand at the present, its own frame is split into
//! what it was blocked on in our code and the rest.

#![allow(dead_code)]

use super::math::{self, Bound, GROUPS, f::*};
use super::ring::Event;

/// A lane wait: from, to (ticks), and its group ([`math::group`]).
pub(super) type LaneWait = (u64, u64, usize);

/// The segments a period is split into.
pub(super) const SEGMENTS: [&str; 22] = [
    "lane_cpu",
    "card_busy",
    "card_idle",
    "landing",
    "heaps",
    "kept",
    "stage_a",
    "title_locks",
    "display",
    "other",
    "idle_title",
    "idle_translate",
    "idle_gate",
    "wake",
    "room",
    "drain",
    "pace",
    "title_own",
    "title_cpu",
    "title_wait",
    "title_other",
    "title_blocked",
];

pub(super) const S_LANE_CPU: usize = 0;
pub(super) const S_CARD_BUSY: usize = 1;
pub(super) const S_CARD_IDLE: usize = 2;
pub(super) const S_WAKE: usize = 13;
pub(super) const S_ROOM: usize = 14;
pub(super) const S_DRAIN: usize = 15;
pub(super) const S_PACE: usize = 16;
pub(super) const S_TITLE_OWN: usize = 17;
pub(super) const S_TITLE_CPU: usize = 18;
pub(super) const S_TITLE_WAIT: usize = 19;
pub(super) const S_TITLE_OTHER: usize = 20;
pub(super) const S_TITLE_BLOCKED: usize = 21;

/// The segment a lane wait group is given to, other than the card's (which is split by what the card did).
fn segment_of_group(g: usize) -> usize {
    match g {
        math::G_LANDING => 3,
        math::G_HEAPS => 4,
        math::G_KEPT => 5,
        math::G_STAGE_A => 6,
        math::G_TITLE_LOCKS => 7,
        math::G_DISPLAY => 8,
        math::G_OTHER => 9,
        math::G_IDLE_TITLE => 10,
        math::G_IDLE_TRANSLATE => 11,
        math::G_IDLE_GATE => 12,
        _ => 9,
    }
}

/// Merged, sorted copy of `v`.
pub(super) fn merge(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in v {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The length of the merged, sorted `v` inside `[a, b]`.
pub(super) fn overlap(v: &[(u64, u64)], a: u64, b: u64) -> u64 {
    let mut total = 0;
    for &(x, y) in v {
        if y <= a {
            continue;
        }
        if x >= b {
            break;
        }
        total += y.min(b) - x.max(a);
    }
    total
}

/// The card's busy intervals from the sends and their completions (a queue runs its submissions in order: a send was
/// busy from the later of its own moment and the end of the one before to its completion). Merged.
pub(super) fn busy_intervals(events: &[Event]) -> Vec<(u64, u64)> {
    use std::collections::HashMap;
    let mut sent: HashMap<u64, u64> = HashMap::new();
    let mut done: Vec<(u64, u64, u64)> = Vec::new();
    for e in events {
        match e.kind {
            math::EV_SEND => {
                sent.insert(e.abc[0], e.t);
            }
            math::EV_DONE => done.push((e.abc[0], e.t, e.abc[1])),
            _ => {}
        }
    }
    done.sort_unstable();
    let mut out = Vec::new();
    let mut prev_done = 0u64;
    for (value, t_done, t_sent) in done {
        let t_sent = sent.get(&value).copied().unwrap_or(t_sent);
        let begin = t_sent.max(prev_done);
        if t_done > begin {
            out.push((begin, t_done));
        }
        prev_done = prev_done.max(t_done);
    }
    merge(out)
}

/// The lane's waits among `events`, by start.
pub(super) fn lane_waits(events: &[Event]) -> Vec<LaneWait> {
    let mut out: Vec<LaneWait> = events
        .iter()
        .filter(|e| e.kind == math::EV_LANE_WAIT && e.abc[0] > 0)
        .map(|e| {
            (
                e.t.saturating_sub(e.abc[0]),
                e.t,
                math::group(e.abc[1] as usize, e.abc[2] as usize),
            )
        })
        .collect();
    out.sort_unstable();
    out
}

/// The title's waits other than the present's: from, to, and what (1 room, 2 drain, 3 pace).
pub(super) fn title_waits(events: &[Event]) -> Vec<(u64, u64, u64)> {
    let mut out: Vec<(u64, u64, u64)> = events
        .iter()
        .filter(|e| e.kind == math::EV_TITLE_WAIT && e.abc[0] > 0 && e.abc[1] != 0)
        .map(|e| (e.t.saturating_sub(e.abc[0]), e.t, e.abc[1]))
        .collect();
    out.sort_unstable();
    out
}

/// Gives every instant of `[a, b]` to the innermost (shortest) wait that covers it: ticks by group, and the ticks no
/// wait covers (the last place).
pub(super) fn sweep(waits: &[LaneWait], a: u64, b: u64) -> [u64; GROUPS + 1] {
    let inside: Vec<&LaneWait> = waits.iter().filter(|w| w.1 > a && w.0 < b).collect();
    let mut cuts = vec![a, b];
    for w in &inside {
        cuts.push(w.0.max(a));
        cuts.push(w.1.min(b));
    }
    cuts.sort_unstable();
    cuts.dedup();
    let mut out = [0u64; GROUPS + 1];
    for pair in cuts.windows(2) {
        let (x, y) = (pair[0], pair[1]);
        let best = inside
            .iter()
            .filter(|w| w.0 <= x && y <= w.1)
            .min_by_key(|w| w.1 - w.0);
        out[best.map_or(GROUPS, |w| w.2)] += y - x;
    }
    out
}

/// The lane's waits for the card inside `[a, b]`, as (ticks while the card ran something, ticks while it had nothing).
pub(super) fn split_card(waits: &[LaneWait], busy: &[(u64, u64)], a: u64, b: u64) -> (u64, u64) {
    let clipped = merge(
        waits
            .iter()
            .filter(|w| w.2 == math::G_CARD && w.1 > a && w.0 < b)
            .map(|w| (w.0.max(a), w.1.min(b)))
            .collect(),
    );
    let total: u64 = clipped.iter().map(|&(x, y)| y - x).sum();
    let busy_part: u64 = clipped.iter().map(|&(x, y)| overlap(busy, x, y)).sum();
    (busy_part, total - busy_part)
}

/// One frame's critical path.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Path {
    pub(super) n: u64,
    pub(super) bound: Bound,
    pub(super) period: f64,
    /// Milliseconds a segment of [`SEGMENTS`] has on the path; they add up to `period`.
    pub(super) split: [f64; SEGMENTS.len()],
    /// The title's, the lane's and the card's slack (ms).
    pub(super) slack: [f64; 3],
    pub(super) card_busy: f64,
}

/// The walk of frame N, from its record `cur` and the one before it `prev`, and the events around it. `None` if the frame
/// has no period.
pub(super) fn analyse(
    n: u64,
    prev: &[u64; NF],
    cur: &[u64; NF],
    window: &Window,
    freq: u64,
    cycles_per_us: f64,
) -> Option<Path> {
    let (start, end) = (prev[T_RET], cur[T_RET]);
    if start == 0 || end <= start {
        return None;
    }
    let period = end - start;
    let ms = |t: u64| t as f64 * 1000.0 / freq.max(1) as f64;
    let gate = cur[W_PRESENT];
    let bound = if ms(gate) >= math::GATE_LEAST.max(0.05 * ms(period)) {
        Bound::Lane
    } else {
        Bound::Title
    };
    let mut split = [0.0f64; SEGMENTS.len()];
    match bound {
        Bound::Lane => {
            // The end of the lane's Present that let the title go: the latest of the two that falls inside the period
            // (by the time, not by the number: the lane's frames may be numbered a frame off).
            let lane_end = [prev[L_PRES_END], cur[L_PRES_END]]
                .into_iter()
                .filter(|&c| c > start && c <= end)
                .max()
                .unwrap_or(end);
            let swept = sweep(&window.lane, start, lane_end);
            for (g, &t) in swept.iter().enumerate().take(GROUPS) {
                if g == math::G_CARD {
                    continue;
                }
                split[segment_of_group(g)] += ms(t);
            }
            split[S_LANE_CPU] += ms(swept[GROUPS]);
            let (busy_part, idle_part) = split_card(&window.lane, &window.busy, start, lane_end);
            let card_total = swept[math::G_CARD];
            if card_total > 0 && busy_part + idle_part > 0 {
                let scale = card_total as f64 / (busy_part + idle_part) as f64;
                split[S_CARD_BUSY] += ms(busy_part) * scale;
                split[S_CARD_IDLE] += ms(idle_part) * scale;
            } else if card_total > 0 {
                split[S_CARD_IDLE] += ms(card_total);
            }
            split[S_WAKE] += ms(end - lane_end);
        }
        Bound::Title => {
            let call = cur[T_CALL].clamp(start, end);
            let mut blocked = [0u64; 4];
            for &(x, y, what) in &window.title {
                let (lo, hi) = (x.max(start), y.min(call));
                if hi > lo {
                    blocked[(what as usize).min(3)] += hi - lo;
                }
            }
            let blocked_all: u64 = blocked.iter().sum();
            split[S_ROOM] = ms(blocked[1]);
            split[S_DRAIN] = ms(blocked[2]);
            split[S_PACE] = ms(blocked[3]);
            split[S_TITLE_BLOCKED] = ms(blocked[0]);
            let own = (call - start).saturating_sub(blocked_all);
            let pt_wait =
                cur[PT_WAIT_OBJ] + cur[PT_WAIT_ADDR] + cur[PT_WAIT_COND] + cur[PT_WAIT_SLEEP];
            let pt_cpu = if cycles_per_us > 0.0 && prev[PT_CYC] > 0 && cur[PT_CYC] > prev[PT_CYC] {
                (cur[PT_CYC] - prev[PT_CYC]) as f64 / cycles_per_us / 1000.0
            } else {
                0.0
            };
            if own > 0 {
                if pt_cpu > 0.0 || pt_wait > 0 {
                    let own_ms = ms(own);
                    let cpu = own_ms.min(pt_cpu);
                    let wait = (own_ms - cpu).min(ms(pt_wait));
                    split[S_TITLE_CPU] = cpu;
                    split[S_TITLE_WAIT] = wait;
                    split[S_TITLE_OTHER] = (own_ms - cpu - wait).max(0.0);
                } else {
                    split[S_TITLE_OWN] = ms(own);
                }
            }
            split[S_WAKE] += ms(end - call);
        }
    }
    let idle: Vec<LaneWait> = window
        .lane
        .iter()
        .copied()
        .filter(|w| w.2 >= math::G_IDLE_TITLE)
        .collect();
    let idle_swept = sweep(&idle, start, end);
    let lane_idle: u64 = idle_swept[..GROUPS].iter().sum();
    let card_busy = overlap(&window.busy, start, end);
    Some(Path {
        n,
        bound,
        period: ms(period),
        split,
        slack: [
            ms(gate),
            ms(lane_idle),
            ms(period.saturating_sub(card_busy)),
        ],
        card_busy: ms(card_busy),
    })
}

/// The events the walk needs, taken apart once for a window of frames.
#[derive(Default)]
pub(super) struct Window {
    pub(super) lane: Vec<LaneWait>,
    pub(super) title: Vec<(u64, u64, u64)>,
    pub(super) busy: Vec<(u64, u64)>,
}

impl Window {
    pub(super) fn new(events: &[Event]) -> Window {
        Window {
            lane: lane_waits(events),
            title: title_waits(events),
            busy: busy_intervals(events),
        }
    }
}

/// What a run of paths comes to: the period's percentiles, the share of frames the lane bound, each segment's mean ms on
/// the path over all frames (ranked), the mean slack and the card's mean busy time.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Ranking {
    pub(super) frames: usize,
    pub(super) p50: f64,
    pub(super) p95: f64,
    pub(super) mean: f64,
    pub(super) lane_share: f64,
    pub(super) ranked: Vec<(&'static str, f64)>,
    pub(super) slack: [f64; 3],
    pub(super) card_busy: f64,
}

pub(super) fn rank(paths: &[Path]) -> Ranking {
    let mut r = Ranking {
        frames: paths.len(),
        ..Ranking::default()
    };
    if paths.is_empty() {
        return r;
    }
    let n = paths.len() as f64;
    let mut periods: Vec<f64> = paths.iter().map(|p| p.period).collect();
    periods.sort_by(|a, b| a.total_cmp(b));
    r.p50 = math::percentile(&periods, 0.5);
    r.p95 = math::percentile(&periods, 0.95);
    let mut sums = [0.0f64; SEGMENTS.len()];
    for p in paths {
        r.mean += p.period / n;
        r.card_busy += p.card_busy / n;
        for (acc, x) in r.slack.iter_mut().zip(p.slack) {
            *acc += x / n;
        }
        for (acc, x) in sums.iter_mut().zip(p.split) {
            *acc += x / n;
        }
    }
    r.lane_share = paths.iter().filter(|p| p.bound == Bound::Lane).count() as f64 / n;
    let mut ranked: Vec<(&'static str, f64)> = SEGMENTS
        .iter()
        .copied()
        .zip(sums)
        .filter(|&(_, ms)| ms >= 0.05)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    r.ranked = ranked;
    r
}

impl Ranking {
    /// The log line.
    pub(super) fn line(&self) -> Option<String> {
        use std::fmt::Write as _;
        if self.frames == 0 {
            return None;
        }
        let mut text = format!(
            "critical path walk (VICTORY_CRIT): {} frames, period {:.1} ms (p50 {:.1} p95 {:.1}), the lane bound {:.0} % of them; \
             the period is",
            self.frames,
            self.mean,
            self.p50,
            self.p95,
            100.0 * self.lane_share
        );
        for (name, ms) in &self.ranked {
            let _ = write!(text, " {name} {ms:.1}");
        }
        let _ = write!(
            text,
            "; slack title {:.1} lane {:.1} card {:.1}; the card was busy {:.1}",
            self.slack[0], self.slack[1], self.slack[2], self.card_busy
        );
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREQ: u64 = 10_000_000;

    fn t(ms: f64) -> u64 {
        (ms * FREQ as f64 / 1000.0) as u64
    }

    fn lane_wait(end_ms: f64, len_ms: f64, kind: u64, who: u64) -> Event {
        Event {
            kind: math::EV_LANE_WAIT,
            t: t(end_ms),
            frame: 0,
            abc: [t(len_ms), kind, who],
        }
    }

    fn send(at_ms: f64, value: u64) -> Event {
        Event {
            kind: math::EV_SEND,
            t: t(at_ms),
            frame: 0,
            abc: [value, 0, 0],
        }
    }

    fn done(at_ms: f64, value: u64) -> Event {
        Event {
            kind: math::EV_DONE,
            t: t(at_ms),
            frame: 0,
            abc: [value, 0, 0],
        }
    }

    #[test]
    fn merging_and_overlap() {
        let m = merge(vec![(5, 9), (1, 3), (2, 4), (9, 10), (20, 25)]);
        assert_eq!(m, vec![(1, 4), (5, 10), (20, 25)]);
        assert_eq!(overlap(&m, 0, 100), 3 + 5 + 5);
        assert_eq!(overlap(&m, 2, 7), 2 + 2);
        assert_eq!(overlap(&m, 11, 19), 0);
        assert_eq!(overlap(&m, 22, 30), 3);
        assert_eq!(overlap(&[], 0, 10), 0);
    }

    #[test]
    fn the_card_is_busy_from_the_send_or_the_end_of_the_one_before_and_the_busy_time_is_merged() {
        let events = vec![
            send(0.0, 1),
            send(1.0, 2),
            send(30.0, 3),
            done(10.0, 1),
            done(14.0, 2),
            done(36.0, 3),
        ];
        let busy = busy_intervals(&events);
        // 1: 0..10, 2: 10..14 (it waited behind 1), 3: 30..36 (the card stood empty 14..30).
        assert_eq!(busy, vec![(t(0.0), t(14.0)), (t(30.0), t(36.0))]);
        // A completion with no send seen falls back on the moment it carries (0: from the one before).
        let lone = vec![Event {
            kind: math::EV_DONE,
            t: t(8.0),
            frame: 0,
            abc: [9, t(5.0), 0],
        }];
        assert_eq!(busy_intervals(&lone), vec![(t(5.0), t(8.0))]);
    }

    #[test]
    fn the_innermost_wait_gets_each_instant_and_the_rest_is_the_lanes_own() {
        // Waits: a long one for the card (10..40) with a shorter one inside (20..25) for the heap-sync thread.
        let waits: Vec<LaneWait> = vec![
            (t(10.0), t(40.0), math::G_CARD),
            (t(20.0), t(25.0), math::G_HEAPS),
        ];
        let s = sweep(&waits, t(0.0), t(50.0));
        assert_eq!(s[math::G_CARD], t(25.0));
        assert_eq!(s[math::G_HEAPS], t(5.0));
        assert_eq!(s[GROUPS], t(20.0));
        assert_eq!(s.iter().sum::<u64>(), t(50.0));
        // Clipped to the window.
        let s = sweep(&waits, t(30.0), t(45.0));
        assert_eq!(s[math::G_CARD], t(10.0));
        assert_eq!(s[GROUPS], t(5.0));
    }

    #[test]
    fn the_lanes_wait_for_the_card_is_split_by_whether_the_card_ran_something() {
        let waits: Vec<LaneWait> = vec![
            (t(10.0), t(40.0), math::G_CARD),
            (t(60.0), t(70.0), math::G_HEAPS),
        ];
        // The card ran 0..25 and 38..50.
        let busy = vec![(t(0.0), t(25.0)), (t(38.0), t(50.0))];
        let (b, i) = split_card(&waits, &busy, t(0.0), t(100.0));
        assert_eq!((b, i), (t(15.0) + t(2.0), t(13.0)));
    }

    fn rec(ret: f64, call: f64, lane_end: f64, wait: f64) -> [u64; NF] {
        let mut v = [0u64; NF];
        v[T_RET] = t(ret);
        v[T_CALL] = t(call);
        v[L_PRES_END] = t(lane_end);
        v[W_PRESENT] = t(wait);
        v
    }

    fn walk(prev: &[u64; NF], cur: &[u64; NF], events: &[Event]) -> Path {
        analyse(2, prev, cur, &Window::new(events), FREQ, 0.0).unwrap()
    }

    #[test]
    fn a_lane_bound_frame_is_split_by_the_lanes_waits_and_adds_up_to_the_period() {
        // Frame 2 runs 100..200 ms; the title called Present at 130 and waited (70 ms) for the lane's Present of frame 1,
        // which ended at 199.
        let prev = rec(100.0, 70.0, 199.0, 0.0);
        let cur = rec(200.0, 130.0, 299.0, 70.0);
        let events = vec![
            // The lane waited for the card 100..130 (30 ms), for the heap-sync thread 150..156, idle for the title 170..171.
            lane_wait(130.0, 30.0, 12, 0),
            lane_wait(156.0, 6.0, 9, 3),
            lane_wait(171.0, 1.0, 20, 2),
            // The card ran 90..118 and 125..135: 18 + 5 = 23 ms of the 30 ms wait.
            send(90.0, 1),
            done(118.0, 1),
            send(125.0, 2),
            done(135.0, 2),
        ];
        let p = walk(&prev, &cur, &events);
        assert_eq!(p.bound, Bound::Lane);
        assert!((p.period - 100.0).abs() < 1e-6);
        assert!(
            (p.split.iter().sum::<f64>() - 100.0).abs() < 1e-3,
            "{:?}",
            p.split
        );
        assert!((p.split[S_CARD_BUSY] - 23.0).abs() < 1e-3, "{:?}", p.split);
        assert!((p.split[S_CARD_IDLE] - 7.0).abs() < 1e-3);
        assert!((p.split[4] - 6.0).abs() < 1e-3);
        assert!((p.split[10] - 1.0).abs() < 1e-3);
        // 99 - 30 - 6 - 1 = 62 ms of the lane's own work, and 1 ms from the lane's end to the title's return.
        assert!((p.split[S_LANE_CPU] - 62.0).abs() < 1e-3);
        assert!((p.split[S_WAKE] - 1.0).abs() < 1e-3);
        assert!((p.slack[0] - 70.0).abs() < 1e-6);
        assert!((p.slack[1] - 1.0).abs() < 1e-3);
        // The card was busy 100..118 and 125..135 inside the frame: 28 ms.
        assert!((p.card_busy - 28.0).abs() < 1e-3);
        assert!((p.slack[2] - 72.0).abs() < 1e-3);
    }

    #[test]
    fn a_title_bound_frame_is_split_into_what_the_title_was_blocked_on_and_its_own_time() {
        let prev = rec(100.0, 70.0, 99.0, 0.0);
        let cur = rec(190.0, 188.0, 150.0, 0.0);
        let events = vec![
            Event {
                kind: math::EV_TITLE_WAIT,
                t: t(120.0),
                frame: 2,
                abc: [t(6.0), 1, 0],
            },
            Event {
                kind: math::EV_TITLE_WAIT,
                t: t(160.0),
                frame: 2,
                abc: [t(4.0), 2, 0],
            },
            // The present's own wait is not a block of the title's frame.
            Event {
                kind: math::EV_TITLE_WAIT,
                t: t(190.0),
                frame: 2,
                abc: [t(1.0), 0, 0],
            },
        ];
        let p = walk(&prev, &cur, &events);
        assert_eq!(p.bound, Bound::Title);
        assert!((p.split[S_ROOM] - 6.0).abs() < 1e-3);
        assert!((p.split[S_DRAIN] - 4.0).abs() < 1e-3);
        assert!((p.split[S_TITLE_OWN] - 78.0).abs() < 1e-3, "{:?}", p.split);
        assert!((p.split[S_WAKE] - 2.0).abs() < 1e-3);
        assert!((p.split.iter().sum::<f64>() - 90.0).abs() < 1e-3);
        assert_eq!(p.slack[0], 0.0);
    }

    #[test]
    fn with_the_present_threads_cycles_and_waits_the_titles_own_time_is_told_apart() {
        let mut prev = rec(100.0, 70.0, 99.0, 0.0);
        let mut cur = rec(190.0, 188.0, 150.0, 0.0);
        prev[PT_CYC] = 1_000_000;
        // 3600 cycles a microsecond: 40 ms of processor time.
        cur[PT_CYC] = 1_000_000 + 3600 * 40_000;
        cur[PT_WAIT_ADDR] = t(30.0);
        let p = analyse(2, &prev, &cur, &Window::new(&[]), FREQ, 3600.0).unwrap();
        assert!((p.split[S_TITLE_CPU] - 40.0).abs() < 1e-3);
        assert!((p.split[S_TITLE_WAIT] - 30.0).abs() < 1e-3);
        assert!(
            (p.split[S_TITLE_OTHER] - 18.0).abs() < 1e-3,
            "{:?}",
            p.split
        );
        assert!((p.split.iter().sum::<f64>() - 90.0).abs() < 1e-3);
    }

    #[test]
    fn a_frame_with_no_period_or_no_frame_before_it_has_no_path() {
        let a = rec(100.0, 70.0, 99.0, 0.0);
        let none = [0u64; NF];
        assert!(analyse(1, &none, &a, &Window::new(&[]), FREQ, 0.0).is_none());
        assert!(analyse(1, &a, &a, &Window::new(&[]), FREQ, 0.0).is_none());
    }

    #[test]
    fn without_a_lane_end_the_lane_is_taken_to_run_to_the_title_return() {
        let prev = rec(100.0, 70.0, 0.0, 0.0);
        let cur = rec(200.0, 130.0, 299.0, 70.0);
        let p = walk(&prev, &cur, &[]);
        assert_eq!(p.bound, Bound::Lane);
        assert!((p.split[S_LANE_CPU] - 100.0).abs() < 1e-3);
        assert_eq!(p.split[S_WAKE], 0.0);
    }

    #[test]
    fn the_lane_end_that_let_the_title_go_is_found_by_its_time_not_its_number() {
        // The lane's frames numbered a frame off: its end that falls in the period is the later row's.
        let prev = rec(100.0, 70.0, 99.0, 0.0);
        let cur = rec(200.0, 130.0, 199.0, 70.0);
        let p = walk(&prev, &cur, &[lane_wait(130.0, 30.0, 12, 0)]);
        assert_eq!(p.bound, Bound::Lane);
        assert!((p.split[S_WAKE] - 1.0).abs() < 1e-3, "{:?}", p.split);
        assert!((p.split[S_LANE_CPU] - 69.0).abs() < 1e-3, "{:?}", p.split);
        assert!((p.split.iter().sum::<f64>() - 100.0).abs() < 1e-3);
    }

    #[test]
    fn a_ranking_orders_the_segments_by_their_mean_time_on_the_path() {
        let prev = rec(100.0, 70.0, 199.0, 0.0);
        let cur = rec(200.0, 130.0, 299.0, 70.0);
        let events = vec![lane_wait(130.0, 30.0, 12, 0), lane_wait(156.0, 6.0, 9, 3)];
        let lane = walk(&prev, &cur, &events);
        let title = walk(&prev, &rec(190.0, 188.0, 150.0, 0.0), &[]);
        let r = rank(&[lane, title]);
        assert_eq!(r.frames, 2);
        assert!((r.mean - 95.0).abs() < 1e-6);
        assert_eq!(r.lane_share, 0.5);
        assert_eq!(r.ranked[0].0, "title_own");
        let names: Vec<&str> = r.ranked.iter().map(|x| x.0).collect();
        assert!(
            names.contains(&"card_idle") && names.contains(&"heaps") && names.contains(&"lane_cpu")
        );
        let line = r.line().unwrap();
        assert!(
            line.contains("2 frames") && line.contains("the lane bound 50 %"),
            "{line}"
        );
        assert!(rank(&[]).line().is_none());
    }
}

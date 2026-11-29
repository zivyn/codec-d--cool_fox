//! Frame generation off while the rendered frames are too slow for it (`VICTORY_FG_ADAPTIVE`, FGADAPT1).
//!
//! Streamline's DLSS-G pacer has a fixed 100 ms constant (`sl.dlss_g.dll` 2.14.16, tasks/fgth1.md): every rendered
//! gap over it resets the pacer's frame timer and empties its history, so the next generated frame is placed without
//! an estimate; and it warns below 30 fps. Our rendered frames sit at a median of ~95 ms, the prologue cutscene at
//! 250 to 310 ms and a load is seconds long: there frame generation runs all the time in its broken-pacing regime
//! and still costs GPU time and ~265 MB of video memory.
//!
//! The controller below turns it off while the rolling mean of the rendered frame time (default over 2 s) is over a
//! high threshold (105 ms) and back on when the mean has stayed under a low one (92 ms) for a few seconds (4). The
//! two thresholds are the hysteresis, and a minimum time between two switches (5 s) is the dwell: no flapping.
//!
//! - **One outlier is not a trend.** Each gap enters the mean clamped to twice the high threshold (210 ms), and the
//!   window is the last 2 s but never fewer than 12 frames (a stall of 1.5 s would otherwise fill the window by
//!   itself): one 1.5 s stall among 90 ms frames moves the mean to ~100 ms and does not switch (two close together
//!   do); a cutscene's 280 ms frames or a load of seconds are over the high threshold whatever the clamp. Nothing
//!   is decided before 4 frames.
//! - **The gap is the rendered one**: the time between two presents of our host (`streamline::present_begins`), the
//!   number the pacer's 100 ms rule sees.
//! - The decision is a pure function of the series of (time, gap) it is given: [`Controller::observe`]. The rest is
//!   the wiring in `streamline.rs` (the switch itself is the F1 menu's `wanted == 0` path) and the memory
//!   sub-option [`release`]: with `VICTORY_FG_ADAPTIVE_RELEASE=1` the off is made without
//!   `eRetainResourcesWhenOff`, so Streamline frees what frame generation holds (the room goes back to the textures)
//!   and the switch back on allocates it again, only where the card's use leaves room for it (no spike, no
//!   answer 39). Default: resources retained, so a switch costs no allocation.

use std::collections::VecDeque;
use std::sync::OnceLock;

/// The window holds at least this many frames, whatever 2 s hold.
const MIN_FRAMES: usize = 12;
/// No decision before this many frames.
const MIN_DECIDE: usize = 4;

/// The controller's thresholds and times, all in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Config {
    /// Off while the rolling mean is over this.
    pub high_ms: f64,
    /// On again once the rolling mean has stayed under this for `hold_ms`.
    pub low_ms: f64,
    /// The span of the rolling mean.
    pub window_ms: u64,
    /// How long the mean must stay under `low_ms` before it is switched back on.
    pub hold_ms: u64,
    /// The least time between two switches.
    pub dwell_ms: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            high_ms: 105.0,
            low_ms: 92.0,
            window_ms: 2000,
            hold_ms: 4000,
            dwell_ms: 5000,
        }
    }
}

impl Config {
    /// What the variables say (`VICTORY_FG_ADAPTIVE_HIGH_MS`, `_LOW_MS`, `_WINDOW_MS`, `_HOLD_S`, `_DWELL_S`); a bad
    /// value is the default's, and a low threshold over the high one is brought down to it (no hysteresis then,
    /// but still the dwell).
    pub(crate) fn from_env() -> Config {
        let number = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
        };
        let d = Config::default();
        let high_ms = number("VICTORY_FG_ADAPTIVE_HIGH_MS").unwrap_or(d.high_ms);
        Config {
            high_ms,
            low_ms: number("VICTORY_FG_ADAPTIVE_LOW_MS")
                .unwrap_or(d.low_ms)
                .min(high_ms),
            window_ms: number("VICTORY_FG_ADAPTIVE_WINDOW_MS")
                .map_or(d.window_ms, |v| v as u64)
                .max(100),
            hold_ms: number("VICTORY_FG_ADAPTIVE_HOLD_S")
                .map_or(d.hold_ms, |v| (v * 1000.0) as u64),
            dwell_ms: number("VICTORY_FG_ADAPTIVE_DWELL_S")
                .map_or(d.dwell_ms, |v| (v * 1000.0) as u64),
        }
    }
}

/// A switch the controller decided.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Switch {
    /// The state it is in now: frame generation wanted on (true) or off.
    pub on: bool,
    /// The rolling mean (clamped gaps) that decided it, milliseconds.
    pub mean_ms: f64,
    /// Frames in the window.
    pub frames: usize,
    /// Milliseconds spent in the state it left.
    pub after_ms: u64,
}

/// The rolling mean of the rendered gaps and the on/off state it drives. Starts on.
#[derive(Debug)]
pub(crate) struct Controller {
    cfg: Config,
    /// (time the frame arrived, its gap clamped), oldest first.
    window: VecDeque<(u64, f64)>,
    sum: f64,
    on: bool,
    /// When the state last changed (`None`: it is the initial one, no dwell holds the first switch).
    since: Option<u64>,
    /// First time of the current run of means under `low_ms` (only while off).
    calm_since: Option<u64>,
    /// The time of the first observation, for `after_ms` of the first switch.
    first: Option<u64>,
}

impl Controller {
    pub(crate) fn new(cfg: Config) -> Controller {
        Controller {
            cfg,
            window: VecDeque::new(),
            sum: 0.0,
            on: true,
            since: None,
            calm_since: None,
            first: None,
        }
    }

    /// Whether frame generation is wanted on now.
    pub(crate) fn on(&self) -> bool {
        self.on
    }

    /// The rolling mean now (0 with no frame).
    pub(crate) fn mean_ms(&self) -> f64 {
        if self.window.is_empty() {
            0.0
        } else {
            self.sum / self.window.len() as f64
        }
    }

    /// A rendered frame arrived at `now_ms` (milliseconds on any steady clock, not going back) `gap_ms` after the
    /// one before. Returns the switch it caused, if any.
    pub(crate) fn observe(&mut self, now_ms: u64, gap_ms: f64) -> Option<Switch> {
        if self.first.is_none() {
            self.first = Some(now_ms);
        }
        let gap = if gap_ms.is_finite() {
            gap_ms.clamp(0.0, self.cfg.high_ms * 2.0)
        } else {
            self.cfg.high_ms * 2.0
        };
        self.window.push_back((now_ms, gap));
        self.sum += gap;
        // (The last MIN_FRAMES stay whatever their age: one long stall does not fill the window by itself.)
        while self.window.len() > MIN_FRAMES
            && self
                .window
                .front()
                .is_some_and(|&(t, _)| now_ms.saturating_sub(t) >= self.cfg.window_ms)
        {
            if let Some((_, g)) = self.window.pop_front() {
                self.sum -= g;
            }
        }
        // (A sum kept by adding and taking away drifts by a rounding each time: made again once in a while.)
        if self.window.len().is_multiple_of(64) {
            self.sum = self.window.iter().map(|&(_, g)| g).sum();
        }
        if self.window.len() < MIN_DECIDE {
            return None;
        }
        let mean = self.mean_ms();
        let dwelled = self
            .since
            .is_none_or(|at| now_ms.saturating_sub(at) >= self.cfg.dwell_ms);
        if self.on {
            if mean > self.cfg.high_ms && dwelled {
                return Some(self.flip(now_ms, false, mean));
            }
        } else if mean < self.cfg.low_ms {
            let from = *self.calm_since.get_or_insert(now_ms);
            if dwelled && now_ms.saturating_sub(from) >= self.cfg.hold_ms {
                return Some(self.flip(now_ms, true, mean));
            }
        } else {
            self.calm_since = None;
        }
        None
    }

    fn flip(&mut self, now_ms: u64, on: bool, mean_ms: f64) -> Switch {
        let after_ms = now_ms.saturating_sub(self.since.or(self.first).unwrap_or(now_ms));
        self.on = on;
        self.since = Some(now_ms);
        self.calm_since = None;
        Switch {
            on,
            mean_ms,
            frames: self.window.len(),
            after_ms,
        }
    }
}

/// `VICTORY_FG_ADAPTIVE=1`: read once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FG_ADAPTIVE").is_some_and(|v| v == "1");
        if on {
            let c = Config::from_env();
            tracing::info!(
                high_ms = c.high_ms,
                low_ms = c.low_ms,
                window_ms = c.window_ms,
                hold_ms = c.hold_ms,
                dwell_ms = c.dwell_ms,
                release = release(),
                "DLSS Frame Generation: adaptive (VICTORY_FG_ADAPTIVE): off while the rendered frames' rolling mean is over {} ms, on again after {} s under {} ms{}",
                c.high_ms,
                c.hold_ms / 1000,
                c.low_ms,
                if release() { "; its resources are released while it is off (VICTORY_FG_ADAPTIVE_RELEASE)" } else { "; its resources are retained while it is off" }
            );
        }
        on
    })
}

/// `VICTORY_FG_ADAPTIVE_RELEASE=1`: the off the controller asks is made without `eRetainResourcesWhenOff`. Read once.
pub(crate) fn release() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FG_ADAPTIVE_RELEASE").is_some_and(|v| v == "1"))
}

/// The controller and what it needs between presents: the time of the last one.
pub(crate) struct Adaptive {
    controller: Controller,
    last: Option<std::time::Instant>,
    epoch: std::time::Instant,
    /// Milliseconds in each state, since the start: [off, on].
    spent: [u64; 2],
    switches: u32,
}

impl Adaptive {
    pub(crate) fn new() -> Adaptive {
        Adaptive {
            controller: Controller::new(Config::from_env()),
            last: None,
            epoch: std::time::Instant::now(),
            spent: [0; 2],
            switches: 0,
        }
    }

    /// A present of ours: its gap from the last is the rendered frame time. Returns whether frame generation is
    /// wanted on, and logs each switch.
    pub(crate) fn present(&mut self) -> bool {
        let now = std::time::Instant::now();
        let Some(last) = self.last.replace(now) else {
            return true;
        };
        let gap_ms = now.duration_since(last).as_secs_f64() * 1000.0;
        let now_ms = now.duration_since(self.epoch).as_millis() as u64;
        if let Some(switch) = self.controller.observe(now_ms, gap_ms) {
            self.switches += 1;
            // What it was in until now.
            self.spent[usize::from(!switch.on)] += switch.after_ms;
            tracing::info!(
                on = switch.on,
                mean_ms = format_args!("{:.1}", switch.mean_ms),
                frames = switch.frames,
                after_ms = switch.after_ms,
                switches = self.switches,
                "DLSS Frame Generation: adaptive switch to {} (rendered frames' mean {:.1} ms over {} frames; {} ms in the state it left; {} switches, off for {} ms and on for {} ms before this one)",
                if switch.on { "on" } else { "off" },
                switch.mean_ms,
                switch.frames,
                switch.after_ms,
                self.switches,
                self.spent[0],
                self.spent[1]
            );
        }
        self.controller.on()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `gaps` (milliseconds) one after the other, the clock being their sum from `start`; the state after each
    /// frame and the switches (frame index, state it went to).
    fn run(cfg: Config, start: u64, gaps: &[f64]) -> (Vec<bool>, Vec<(usize, bool)>) {
        let mut c = Controller::new(cfg);
        let (mut now, mut states, mut switches) = (start as f64, Vec::new(), Vec::new());
        for (i, &g) in gaps.iter().enumerate() {
            now += g;
            if let Some(s) = c.observe(now as u64, g) {
                switches.push((i, s.on));
            }
            states.push(c.on());
        }
        (states, switches)
    }

    fn steady(ms: f64, seconds: f64) -> Vec<f64> {
        vec![ms; (seconds * 1000.0 / ms).ceil() as usize]
    }

    #[test]
    fn fast_frames_never_switch() {
        let (states, switches) = run(Config::default(), 0, &steady(33.0, 60.0));
        assert!(switches.is_empty());
        assert!(states.iter().all(|&on| on));
    }

    #[test]
    fn the_steady_state_of_the_title_stays_on() {
        // A median of 95 ms with the lane's jitter (a repeating pattern around 97 ms, 27 % of the gaps over 100 ms)
        // is under the high threshold: frame generation stays on.
        let pattern = [
            80.0, 95.0, 112.0, 90.0, 120.0, 88.0, 101.0, 94.0, 108.0, 92.0,
        ];
        let gaps: Vec<f64> = pattern.iter().cycle().take(600).copied().collect();
        let (_, switches) = run(Config::default(), 0, &gaps);
        assert!(switches.is_empty(), "{switches:?}");
    }

    #[test]
    fn a_cutscene_turns_it_off_and_a_return_turns_it_on_after_the_hold() {
        // 20 s of 33 ms, 20 s of 280 ms (a cutscene), 20 s of 60 ms.
        let mut gaps = steady(33.0, 20.0);
        let cut = gaps.len();
        gaps.extend(steady(280.0, 20.0));
        let back = gaps.len();
        gaps.extend(steady(60.0, 20.0));
        let (states, switches) = run(Config::default(), 0, &gaps);
        assert_eq!(switches.len(), 2, "{switches:?}");
        assert!(!switches[0].1);
        // Off within the first seconds of the cutscene (nothing held it: the first switch has no dwell).
        assert!(
            switches[0].0 >= cut && switches[0].0 <= cut + 10,
            "{switches:?}"
        );
        assert!(!states[cut + 12]);
        // Back on only once the window is made of the fast frames and has stayed under the low threshold for the
        // hold: not at the first fast frame, and not before 4 s after the cutscene.
        assert!(switches[1].1);
        assert!(switches[1].0 > back + 10, "{switches:?}");
        let on_at: f64 = gaps[..=switches[1].0].iter().sum();
        let back_at: f64 = gaps[..back].iter().sum();
        assert!(
            on_at - back_at >= 4500.0,
            "on {} ms after the cutscene ended",
            on_at - back_at
        );
        assert!(*states.last().unwrap());
    }

    #[test]
    fn a_mean_between_the_thresholds_changes_nothing() {
        // 98 ms is over the low threshold (92) and under the high one (105): the state it is in stays, on or off.
        let on = run(Config::default(), 0, &steady(98.0, 60.0));
        assert!(on.1.is_empty());
        let mut gaps = steady(280.0, 10.0);
        let off_until = gaps.len();
        gaps.extend(steady(98.0, 60.0));
        let (states, switches) = run(Config::default(), 0, &gaps);
        assert_eq!(switches.len(), 1, "{switches:?}");
        assert!(switches[0].0 < off_until);
        assert!(!states.last().unwrap(), "98 ms does not bring it back on");
    }

    #[test]
    fn the_thresholds_are_strict_and_the_hold_must_be_unbroken() {
        let cfg = Config {
            window_ms: 1000,
            hold_ms: 3000,
            dwell_ms: 0,
            ..Config::default()
        };
        // Exactly the high threshold: not over, stays on.
        assert!(run(cfg, 0, &steady(105.0, 30.0)).1.is_empty());
        // Just over: off.
        let (_, s) = run(cfg, 0, &steady(105.5, 30.0));
        assert_eq!(s.len(), 1);
        // Off, then 2 s of 50 ms, slow frames, 2.5 s again: the hold restarts, never reaches 3 s.
        let mut gaps = steady(300.0, 5.0);
        gaps.extend(steady(50.0, 2.0));
        gaps.extend(steady(200.0, 1.0));
        gaps.extend(steady(50.0, 2.5));
        let (states, switches) = run(cfg, 0, &gaps);
        assert_eq!(switches.len(), 1, "{switches:?}");
        assert!(!states.last().unwrap());
        // The same with the slow part left out: back on.
        let mut gaps = steady(300.0, 5.0);
        gaps.extend(steady(50.0, 6.0));
        let (states, switches) = run(cfg, 0, &gaps);
        assert_eq!(switches.len(), 2, "{switches:?}");
        assert!(*states.last().unwrap());
    }

    #[test]
    fn one_stall_is_not_a_trend_and_two_are() {
        let one = |stalls: usize| {
            let mut gaps = steady(90.0, 10.0);
            for _ in 0..stalls {
                gaps.push(1500.0);
                gaps.extend(steady(90.0, 0.2));
            }
            gaps.extend(steady(90.0, 10.0));
            run(Config::default(), 0, &gaps).1
        };
        assert!(
            one(1).is_empty(),
            "one 1.5 s stall in the window of 20 frames"
        );
        assert!(
            !one(2).is_empty(),
            "two stalls close together move the mean over the threshold"
        );
        assert!(
            run(Config::default(), 0, &[3000.0; 3]).1.is_empty(),
            "nothing is decided before 4 frames"
        );
        assert!(
            !run(Config::default(), 0, &[3000.0; 4]).1.is_empty(),
            "four 3 s frames are a load"
        );
    }

    #[test]
    fn no_flapping_a_switch_waits_for_the_dwell() {
        // A series that goes over 105 and under 92 every 2 s and back: with a dwell of 5 s there are never two
        // switches closer than 5 s; with the hold off and no dwell the same series would flip every few frames.
        let mut gaps = Vec::new();
        for _ in 0..20 {
            gaps.extend(steady(150.0, 2.0));
            gaps.extend(steady(60.0, 2.0));
        }
        let cfg = Config {
            hold_ms: 0,
            ..Config::default()
        };
        let mut c = Controller::new(cfg);
        let (mut now, mut at) = (0u64, Vec::new());
        for &g in &gaps {
            now += g as u64;
            if c.observe(now, g).is_some() {
                at.push(now);
            }
        }
        assert!(at.len() >= 2);
        for w in at.windows(2) {
            assert!(w[1] - w[0] >= 5000, "switches {} ms apart", w[1] - w[0]);
        }
        let loose = Config {
            hold_ms: 0,
            dwell_ms: 0,
            ..Config::default()
        };
        let many = run(loose, 0, &gaps).1.len();
        assert!(
            many > at.len(),
            "{many} without the dwell, {} with it",
            at.len()
        );
    }

    #[test]
    fn the_rolling_mean_is_over_the_window_and_at_least_twelve_frames() {
        let cfg = Config {
            window_ms: 1000,
            ..Config::default()
        };
        let mut c = Controller::new(cfg);
        // 200 frames 20 ms apart: the mean is 20.
        for i in 1..=200u64 {
            c.observe(i * 20, 20.0);
        }
        assert!((c.mean_ms() - 20.0).abs() < 1e-9);
        // A 600 ms frame: the frames of the last second stay (20 of them, from 3620 on) and it comes in clamped.
        c.observe(4600, 600.0);
        assert!(
            (c.mean_ms() - (20.0 * 20.0 + 210.0) / 21.0).abs() < 1e-9,
            "{}",
            c.mean_ms()
        );
        // Frames a second apart: each is out of the window at the next, but the last 12 stay.
        let mut c = Controller::new(cfg);
        for i in 1..=30u64 {
            c.observe(i * 1000, 1000.0);
        }
        assert_eq!(c.window.len(), MIN_FRAMES);
        assert_eq!(c.mean_ms(), 210.0);
        assert_eq!(Controller::new(cfg).mean_ms(), 0.0);
    }

    #[test]
    fn a_bad_gap_is_taken_as_the_largest() {
        let mut c = Controller::new(Config::default());
        for i in 1..=4u64 {
            c.observe(i * 100, f64::NAN);
        }
        assert_eq!(c.mean_ms(), 210.0);
        assert!(!c.on());
    }

    #[test]
    fn the_sum_does_not_drift() {
        let mut c = Controller::new(Config::default());
        let mut now = 0u64;
        for i in 0..100_000u64 {
            now += 33;
            c.observe(now, 33.0 + (i % 7) as f64 * 0.1);
        }
        let exact = c.window.iter().map(|&(_, g)| g).sum::<f64>() / c.window.len() as f64;
        assert!(
            (c.mean_ms() - exact).abs() < 1e-6,
            "{} against {exact}",
            c.mean_ms()
        );
    }
}

//! `VICTORY_COMPACT_QUIET` (COMPACT1): the pool's compaction waits out the burst of a scene's entry.
//!
//! The compaction (`VICTORY_POOL_COMPACT=1`, on in the fluid mode) empties the blocks of textures that hold the least:
//! the textures that lie in them are made again in the other blocks, read from title memory and sent up again
//! (`resource::compact_pool`, 48 MB a second). It starts 10 s after the pool stopped growing, which in a gate process is
//! at about +128 s: in the middle of the cutscene's leadout and the world's entry, where frames take 120 to 140 ms, a
//! backlog of a thousand textures waits for the queue and every thread of the lane is busy. In five G53 / CUT53 rows it made
//! 1.8k to 14.9k textures again (150 to 1,200 MB) before +170 s, and 17.9k to 24.5k by the end (tasks/compact1.md): work
//! nothing needs at that moment, since the card stands at 86 to 94 % of its budget and the blocks it gives back (7 to 13
//! of 64 MB in the first 200 s) are not what keeps it there.
//!
//! With `VICTORY_COMPACT_QUIET=1` the compaction does not begin, and does not move a texture, while the gate is closed:
//! - frames are slow: the frames begun in the last look took `VICTORY_COMPACT_QUIET_MS` (100) or more each, on average;
//! - or the texture queue has a backlog (`resource::entry_backlog`: 1,024 slots or more due);
//! and it stays closed until three looks in a row are calm. It is never closed for the card's sake:
//! - the card is pressed (its use is `VICTORY_COMPACT_QUIET_PERCENT`, 93, of the system's budget or more, or the layer's
//!   budget is lowered by the room governor): the compaction runs, as before;
//! - the gate has been closed `VICTORY_COMPACT_QUIET_MAX_S` (90) seconds: the compaction runs for the rest of that burst.
//! The blocks being emptied when the gate closes keep their clocks ([`crate::pool::hold_drains`]): none is given up, or
//! counts a failure, for the wait. What is deferred is not dropped: the compaction goes on when the gate opens, with the
//! blocks as the textures that came and went in between left them.
//!
//! Off by default. The gate is worked out and counted with the switch off too (the line of the vram census), and says there
//! how many textures the compaction made again in the looks the gate would have closed: the A/B in one process.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Looks in a row that must be calm before a closed gate opens.
const CALM_LOOKS: u32 = 3;
/// Looks closer together than this (ms) are one look: the verdict stands.
const SPACING_MS: u64 = 250;

/// The verdict of a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Calm: the compaction runs.
    Run,
    /// Closed: it waits (if the switch is on).
    Defer,
    /// Would be closed, but the card is pressed: it runs.
    Pressed,
    /// Would be closed, but has been for the longest it may: it runs.
    Limit,
}

/// What a look reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    pub(crate) now_ms: u64,
    /// Frames begun so far.
    pub(crate) frames: u64,
    /// The texture queue has a backlog.
    pub(crate) backlog: bool,
    /// The card's use, the system's budget for it (0: not read), and the layer's budget is lowered.
    pub(crate) used: u64,
    pub(crate) budget: u64,
    pub(crate) distressed: bool,
}

/// The settings.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// A frame this long or longer (ms, on average over the look) is slow.
    pub(crate) slow_ms: u64,
    /// The longest the gate defers (ms).
    pub(crate) limit_ms: u64,
    /// The card's use, of the budget (percent), from which the gate does not defer.
    pub(crate) percent: u64,
}

impl Limits {
    pub(crate) const DEFAULT: Limits = Limits { slow_ms: 100, limit_ms: 90_000, percent: 93 };
}

/// What a look found, for the counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub(crate) verdict: Verdict,
    pub(crate) slow: bool,
    pub(crate) backlog: bool,
    /// The gate closed at this look.
    pub(crate) closing: bool,
}

/// The gate: what the looks before it said.
#[derive(Debug)]
pub(crate) struct Gate {
    seen: bool,
    at_ms: u64,
    frames: u64,
    calm: u32,
    closed_at: Option<u64>,
    last: Step,
}

impl Gate {
    pub(crate) const fn new() -> Gate {
        Gate {
            seen: false,
            at_ms: 0,
            frames: 0,
            calm: 0,
            closed_at: None,
            last: Step { verdict: Verdict::Run, slow: false, backlog: false, closing: false },
        }
    }

    /// One look.
    pub(crate) fn step(&mut self, look: &Look, lim: &Limits) -> Step {
        let first = !self.seen;
        let elapsed = look.now_ms.saturating_sub(self.at_ms);
        if !first && elapsed < SPACING_MS {
            return Step { closing: false, ..self.last };
        }
        let frames = look.frames.saturating_sub(self.frames);
        self.seen = true;
        self.at_ms = look.now_ms;
        self.frames = look.frames;
        // (The first look has no rate yet. A look without a frame in it is a frame that took longer than the look.)
        let slow = !first && (frames == 0 || elapsed / frames >= lim.slow_ms);
        let busy = slow || look.backlog;
        self.calm = if busy { 0 } else { self.calm.saturating_add(1) };
        let hot = busy || (self.closed_at.is_some() && self.calm < CALM_LOOKS);
        let step = if !hot {
            self.closed_at = None;
            Step { verdict: Verdict::Run, slow, backlog: look.backlog, closing: false }
        } else {
            let closing = self.closed_at.is_none();
            let since = *self.closed_at.get_or_insert(look.now_ms);
            let pressed = look.distressed
                || (look.budget != 0
                    && u128::from(look.used) * 100 >= u128::from(look.budget) * u128::from(lim.percent));
            let verdict = if pressed {
                Verdict::Pressed
            } else if look.now_ms.saturating_sub(since) >= lim.limit_ms {
                Verdict::Limit
            } else {
                Verdict::Defer
            };
            Step { verdict, slow, backlog: look.backlog, closing }
        };
        self.last = step;
        step
    }
}

fn number(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

/// Whether the compaction waits while the gate is closed (`VICTORY_COMPACT_QUIET=1`; read once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPACT_QUIET").is_some_and(|v| v == "1"))
}

/// The settings (read once): `VICTORY_COMPACT_QUIET_MS` (20 to 5000), `_MAX_S` (5 to 3600), `_PERCENT` (50 to 100).
pub(crate) fn limits() -> Limits {
    static LIMITS: std::sync::OnceLock<Limits> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let d = Limits::DEFAULT;
        Limits {
            slow_ms: number("VICTORY_COMPACT_QUIET_MS").map_or(d.slow_ms, |v| v.clamp(20, 5000)),
            limit_ms: number("VICTORY_COMPACT_QUIET_MAX_S").map_or(d.limit_ms, |v| v.clamp(5, 3600) * 1000),
            percent: number("VICTORY_COMPACT_QUIET_PERCENT").map_or(d.percent, |v| v.clamp(50, 100)),
        }
    })
}

// Counters, for the line of the vram census (both arms).
/// Looks, with slow frames, with a backlog.
pub(crate) const LOOKS: usize = 0;
pub(crate) const SLOW: usize = 1;
pub(crate) const BACKLOG: usize = 2;
/// Closings of the gate, looks with it closed (deferring, with the switch on), looks let through for the card, looks let
/// through for the limit.
pub(crate) const CLOSINGS: usize = 3;
pub(crate) const CLOSED: usize = 4;
pub(crate) const PRESSED: usize = 5;
pub(crate) const LIMIT: usize = 6;
/// Textures the compaction made again, and their bytes, in looks with the gate closed (the switch off: what it would have
/// held back) and in looks it was let through for the card or the limit.
pub(crate) const MOVED_CLOSED: usize = 7;
pub(crate) const BYTES_CLOSED: usize = 8;
pub(crate) const MOVED_LET: usize = 9;
pub(crate) const BYTES_LET: usize = 10;
pub(crate) static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// The look of the compaction's turn (once a second), for the state of the host as it is now.
#[cfg(windows)]
pub(crate) fn look() -> Verdict {
    static GATE: Mutex<Gate> = Mutex::new(Gate::new());
    let now = Look {
        now_ms: crate::host::now_ms(),
        frames: crate::frame::current(),
        backlog: crate::resource::entry_backlog(),
        used: crate::room::used_now(),
        budget: crate::room::os_budget(),
        distressed: crate::room::distressed(),
    };
    let step = GATE.lock().unwrap_or_else(|e| e.into_inner()).step(&now, &limits());
    count(step);
    step.verdict
}

fn count(step: Step) {
    STATS[LOOKS].fetch_add(1, Relaxed);
    if step.slow {
        STATS[SLOW].fetch_add(1, Relaxed);
    }
    if step.backlog {
        STATS[BACKLOG].fetch_add(1, Relaxed);
    }
    if step.closing {
        STATS[CLOSINGS].fetch_add(1, Relaxed);
    }
    match step.verdict {
        Verdict::Run => {}
        Verdict::Defer => {
            STATS[CLOSED].fetch_add(1, Relaxed);
        }
        Verdict::Pressed => {
            STATS[PRESSED].fetch_add(1, Relaxed);
        }
        Verdict::Limit => {
            STATS[LIMIT].fetch_add(1, Relaxed);
        }
    }
}

/// The compaction made `moved` textures again (`bytes`) in a look that said `verdict`.
pub(crate) fn moved(verdict: Verdict, moved: u64, bytes: u64) {
    match verdict {
        Verdict::Run => {}
        Verdict::Defer => {
            STATS[MOVED_CLOSED].fetch_add(moved, Relaxed);
            STATS[BYTES_CLOSED].fetch_add(bytes, Relaxed);
        }
        Verdict::Pressed | Verdict::Limit => {
            STATS[MOVED_LET].fetch_add(moved, Relaxed);
            STATS[BYTES_LET].fetch_add(bytes, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIM: Limits = Limits::DEFAULT;

    fn look(now_ms: u64, frames: u64, backlog: bool, used: u64) -> Look {
        Look { now_ms, frames, backlog, used, budget: 1000, distressed: false }
    }

    /// Second after second at `fps` frames a second (8: 125 ms a frame, 30: 33 ms), from where the gate is.
    fn run(gate: &mut Gate, seconds: u64, fps: u64, backlog: bool, used: u64) -> Vec<Verdict> {
        let base = gate.at_ms;
        let frames0 = gate.frames;
        (1..=seconds)
            .map(|s| gate.step(&look(base + s * 1000, frames0 + s * fps, backlog, used), &LIM).verdict)
            .collect()
    }

    #[test]
    fn the_first_look_has_no_rate_and_calm_frames_run() {
        let mut gate = Gate::new();
        assert_eq!(gate.step(&look(5_000, 0, false, 0), &LIM).verdict, Verdict::Run);
        assert!(run(&mut gate, 10, 30, false, 0).iter().all(|v| *v == Verdict::Run));
    }

    #[test]
    fn slow_frames_or_a_backlog_close_it_and_it_opens_after_three_calm_looks() {
        let mut gate = Gate::new();
        gate.step(&look(5_000, 0, false, 0), &LIM);
        // 125 ms a frame: closed (the cutscene's p50 is 120 to 140 ms).
        let slow = run(&mut gate, 5, 8, false, 0);
        assert!(slow.iter().all(|v| *v == Verdict::Defer), "{slow:?}");
        // 90 ms a frame is calm (11 a second); 100 ms is not (10 a second).
        let mut calm = Gate::new();
        calm.step(&look(5_000, 0, false, 0), &LIM);
        assert!(run(&mut calm, 5, 11, false, 0).iter().all(|v| *v == Verdict::Run));
        let mut edge = Gate::new();
        edge.step(&look(5_000, 0, false, 0), &LIM);
        assert!(run(&mut edge, 2, 10, false, 0).iter().all(|v| *v == Verdict::Defer));
        // A backlog closes it though frames are quick.
        let mut backlog = Gate::new();
        backlog.step(&look(5_000, 0, false, 0), &LIM);
        assert!(run(&mut backlog, 3, 30, true, 0).iter().all(|v| *v == Verdict::Defer));
        // Calm again: two calm looks still closed, the third opens it.
        let after = run(&mut backlog, 4, 30, false, 0);
        assert_eq!(after, [Verdict::Defer, Verdict::Defer, Verdict::Run, Verdict::Run]);
    }

    #[test]
    fn a_look_without_a_frame_is_a_slow_one() {
        let mut gate = Gate::new();
        gate.step(&look(5_000, 10, false, 0), &LIM);
        let step = gate.step(&look(6_000, 10, false, 0), &LIM);
        assert!(step.slow);
        assert_eq!(step.verdict, Verdict::Defer);
    }

    #[test]
    fn a_pressed_card_is_never_deferred() {
        let mut gate = Gate::new();
        gate.step(&look(5_000, 0, false, 0), &LIM);
        // 92.9 % of 1000: deferred; 93 %: let through.
        assert_eq!(run(&mut gate, 1, 8, false, 929), [Verdict::Defer]);
        assert_eq!(run(&mut gate, 1, 8, false, 930), [Verdict::Pressed]);
        // The layer's budget lowered by the room governor is the same.
        let mut lowered = Gate::new();
        lowered.step(&look(5_000, 0, false, 0), &LIM);
        let mut l = look(6_000, 8, false, 0);
        l.distressed = true;
        assert_eq!(lowered.step(&l, &LIM).verdict, Verdict::Pressed);
        // A budget that was not read cannot press.
        let mut unknown = Gate::new();
        unknown.step(&look(5_000, 0, false, 0), &LIM);
        let mut u = look(6_000, 8, false, 999);
        u.budget = 0;
        assert_eq!(unknown.step(&u, &LIM).verdict, Verdict::Defer);
    }

    #[test]
    fn it_defers_for_the_limit_and_then_lets_the_burst_through() {
        let mut gate = Gate::new();
        gate.step(&look(5_000, 0, false, 0), &LIM);
        let v = run(&mut gate, 100, 8, false, 0);
        // Closed at the first slow look (6 s); 90 s later it is let through, to the end of the burst.
        assert!(v[..90].iter().all(|v| *v == Verdict::Defer), "{:?}", &v[..92]);
        assert!(v[90..].iter().all(|v| *v == Verdict::Limit));
        // The burst ends: three calm looks open it, and the next burst has its 90 s again.
        let calm = run(&mut gate, 3, 30, false, 0);
        assert_eq!(calm, [Verdict::Limit, Verdict::Limit, Verdict::Run]);
        let again = run(&mut gate, 2, 8, false, 0);
        assert_eq!(again, [Verdict::Defer, Verdict::Defer]);
    }

    #[test]
    fn a_calm_look_in_the_middle_of_a_burst_does_not_reopen_it() {
        let mut gate = Gate::new();
        gate.step(&look(5_000, 0, false, 0), &LIM);
        run(&mut gate, 5, 8, false, 0);
        // One quick second between slow ones: the calm count starts over, the gate stays closed and its clock goes on.
        assert_eq!(run(&mut gate, 1, 30, false, 0), [Verdict::Defer]);
        assert_eq!(run(&mut gate, 1, 8, false, 0), [Verdict::Defer]);
        assert_eq!(run(&mut gate, 2, 30, false, 0), [Verdict::Defer, Verdict::Defer]);
        assert_eq!(run(&mut gate, 1, 30, false, 0), [Verdict::Run]);
    }

    #[test]
    fn looks_close_together_are_one() {
        let mut gate = Gate::new();
        gate.step(&look(5_000, 0, false, 0), &LIM);
        assert_eq!(run(&mut gate, 1, 8, false, 0), [Verdict::Defer]);
        let at = gate.at_ms;
        // 100 ms later, whatever it reads: the verdict stands, nothing counts, nothing moves.
        let step = gate.step(&look(at + 100, 100_000, false, 0), &LIM);
        assert_eq!(step.verdict, Verdict::Defer);
        assert!(!step.closing);
        assert_eq!(gate.at_ms, at);
    }

    #[test]
    fn the_counters_say_what_was_held_and_what_was_let_through() {
        let before = STATS.each_ref().map(|c| c.load(Relaxed));
        count(Step { verdict: Verdict::Defer, slow: true, backlog: true, closing: true });
        count(Step { verdict: Verdict::Pressed, slow: false, backlog: false, closing: false });
        count(Step { verdict: Verdict::Limit, slow: false, backlog: false, closing: false });
        moved(Verdict::Defer, 10, 100);
        moved(Verdict::Pressed, 2, 20);
        moved(Verdict::Limit, 3, 30);
        moved(Verdict::Run, 99, 999);
        let after = STATS.each_ref().map(|c| c.load(Relaxed));
        let d = |i: usize| after[i] - before[i];
        assert_eq!((d(LOOKS), d(SLOW), d(BACKLOG), d(CLOSINGS)), (3, 1, 1, 1));
        assert_eq!((d(CLOSED), d(PRESSED), d(LIMIT)), (1, 1, 1));
        assert_eq!((d(MOVED_CLOSED), d(BYTES_CLOSED), d(MOVED_LET), d(BYTES_LET)), (10, 100, 5, 50));
    }
}

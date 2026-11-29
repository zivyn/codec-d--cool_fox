//! Room for DLSS under the budget that flaps (VRAM2B, `VICTORY_DLSS_ROOM`).
//!
//! Runs with DLSS (and frame generation) on, at 96 to 98 % of the card's budget, lose upscalings: `slEvaluateFeature`
//! answers 39 ("Exceeded VRAM budget", Streamline's common plugin looks at the process's use against the system's
//! budget at every evaluation) and the output keeps the frame before: a repeat. What the pilot logs show
//! (LEV46-CHK-1, 145 in 403 s; LEV43-SCR; PRESS1-P1; CUT-P arms with the levers on):
//! - the answers come in the seconds the system's budget for the process is at its LOW level: it flaps between
//!   about 6,976 MB and a floor of about 6,790 MB (186 MB lower, a second or two at a time, every one or two seconds),
//!   while the layer counts against the HIGH level; the use stood at 6,707 to 6,830 MB, between the two;
//! - in 283 intervals of five seconds with the room (budget less use, as sampled) at 340 MB or more: no answer;
//!   with it under 200 MB: 3.7 an interval; the runs without the levers stood at 6,2xx MB (room 460 or more): none;
//! - the governor saw nothing (no wait ran out, the card was not slow), `streamline::budget` kept nothing once
//!   DLSS and frame generation held their memory (their 268 + 94 MB are in the use), and ROOM_PRIO's ceiling (95 % of
//!   the budget plus up to 512 MB held past the line) sits above the floor.
//!
//! So the layer counts against the low level, not the high one. This module keeps the lowest budget the system
//! gave over the last [`window_ms`] (a ring of slots of [`SLOT_MS`] each, noted at every read of the card's memory
//! and at every budget notification) and `counted` answers the budget less a margin under it: what the texture room,
//! ROOM_PRIO's ceiling and everything else that decides by `Host::video_memory` count against. Streamline's own
//! estimate is not used (the log has "estimatedVRAM 0 MB"): the margin is a figure, 128 MB for a 1080p output and
//! more for larger ones (`VICTORY_DLSS_ROOM_MB` sets another).
//!
//! The feedback: an answer 39 of an evaluation ([`dlss_out_of_vram`]) widens the margin by 64 MB (256 MB at most)
//! for [`LEARNED_HOLD_MS`] after the last one, says so, and tells the room governor (`crate::room`, its own cause,
//! at most [`crate::room`]'s DLSS share of the budget), which sweeps what nothing needs at once.
//!
//! Only with DLSS or frame generation in the run (`streamline::effective_budget` asks); `VICTORY_DLSS_ROOM=0` is
//! the loop as it was.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const MB: u64 = 1 << 20;

/// A slot of the ring, in milliseconds.
pub(crate) const SLOT_MS: u64 = 2000;
const SLOTS: usize = 64;
/// The most the low level takes off the budget, in percent of it.
const MOST_PCT: u64 = 15;
/// The margin under the low level for a 1080p output, and its range.
const MARGIN_1080: u64 = 128 * MB;
const MARGIN_MOST: u64 = 384 * MB;
/// What an answer 39 adds to the margin, the most it adds up to, and how long after the last one it is kept.
const LEARN_STEP: u64 = 64 * MB;
const LEARN_MOST: u64 = 256 * MB;
pub(crate) const LEARNED_HOLD_MS: u64 = 120_000;

/// Milliseconds since the first call.
fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Whether the layer counts against the low level of the budget when DLSS is in the run (`VICTORY_DLSS_ROOM=0`: not).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::ab::on_unless_zero(std::env::var_os("VICTORY_DLSS_ROOM").as_deref()))
}

/// How far back the low level looks, in milliseconds (`VICTORY_DLSS_ROOM_WINDOW_S`, 90; 10 to 120).
pub(crate) fn window_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_DLSS_ROOM_WINDOW_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |s| s.clamp(10, 120))
            * 1000
    })
}

/// `VICTORY_DLSS_ROOM_MB`: the margin, in bytes, whatever the output (None: by the output's size).
fn margin_forced() -> Option<u64> {
    static MB_: OnceLock<Option<u64>> = OnceLock::new();
    *MB_.get_or_init(|| {
        std::env::var("VICTORY_DLSS_ROOM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb * MB)
    })
}

/// The margin under the low level for an output of `pixels`: 128 MB at 1080p, in proportion above, 384 MB at most.
pub(crate) fn margin_for(pixels: u64, forced: Option<u64>) -> u64 {
    forced.unwrap_or_else(|| {
        (MARGIN_1080 * pixels.max(1) / (1920 * 1080)).clamp(MARGIN_1080, MARGIN_MOST)
    })
}

/// The lowest budget seen in each slot of a ring.
#[derive(Debug)]
pub(crate) struct LowWater {
    low: [u64; SLOTS],
    /// The number of the slot's period (`ms / SLOT_MS`) it holds; `u64::MAX`: nothing yet.
    period: [u64; SLOTS],
}

impl LowWater {
    pub(crate) const fn new() -> LowWater {
        LowWater {
            low: [0; SLOTS],
            period: [u64::MAX; SLOTS],
        }
    }

    /// The system's budget was `budget` at `now_ms`.
    pub(crate) fn note(&mut self, now_ms: u64, budget: u64) {
        let period = now_ms / SLOT_MS;
        let i = (period % SLOTS as u64) as usize;
        if self.period[i] == period {
            self.low[i] = self.low[i].min(budget);
        } else {
            self.period[i] = period;
            self.low[i] = budget;
        }
    }

    /// The lowest budget noted in the last `window_ms` (at most the ring's span); `None` if none was.
    pub(crate) fn low(&self, now_ms: u64, window_ms: u64) -> Option<u64> {
        let now = now_ms / SLOT_MS;
        let slots = window_ms.div_ceil(SLOT_MS).min(SLOTS as u64);
        (0..SLOTS)
            .filter(|&i| {
                self.period[i] != u64::MAX && self.period[i] <= now && now - self.period[i] < slots
            })
            .map(|i| self.low[i])
            .min()
    }
}

/// The margin an answer 39 adds, and when it ends.
#[derive(Debug, Default)]
pub(crate) struct Learned {
    extra: u64,
    last: Option<u64>,
}

impl Learned {
    pub(crate) const fn new() -> Learned {
        Learned {
            extra: 0,
            last: None,
        }
    }

    /// An answer 39 at `now_ms`: the margin grows (the one already learned counts only while it is held).
    pub(crate) fn oov(&mut self, now_ms: u64) -> u64 {
        let held = self.extra_at(now_ms);
        self.extra = (held + LEARN_STEP).min(LEARN_MOST);
        self.last = Some(now_ms);
        self.extra
    }

    /// The margin learned, in bytes, at `now_ms`: none [`LEARNED_HOLD_MS`] after the last answer.
    pub(crate) fn extra_at(&self, now_ms: u64) -> u64 {
        match self.last {
            Some(at) if now_ms < at + LEARNED_HOLD_MS => self.extra,
            _ => 0,
        }
    }
}

/// The budget the layer counts for the system's `budget`, its low level `low` over the window and a margin of
/// `margin`: the low level less the margin, never above `budget` and never lower than [`MOST_PCT`] % under it.
pub(crate) fn counted_with(budget: u64, low: Option<u64>, margin: u64) -> u64 {
    let target = low.unwrap_or(budget).min(budget).saturating_sub(margin);
    target.max(budget - budget / 100 * MOST_PCT)
}

struct State {
    ring: LowWater,
    learned: Learned,
}

static STATE: Mutex<State> = Mutex::new(State {
    ring: LowWater::new(),
    learned: Learned::new(),
});
/// The low level over the window (0: none noted), and the margin learned, for the readers that take no lock.
static LOW: AtomicU64 = AtomicU64::new(0);
static EXTRA: AtomicU64 = AtomicU64::new(0);
/// Pixels of the output of the last upscaling.
static PIXELS: AtomicU64 = AtomicU64::new(0);
static LAST_NOTE_MS: AtomicU64 = AtomicU64::new(0);
/// Answers 39 of evaluations; the time of the last said line.
static ANSWERS: AtomicU64 = AtomicU64::new(0);
static LAST_SAID_MS: AtomicU64 = AtomicU64::new(0);

/// The system's budget was `budget` just now (called at every read of the card's memory: at most every 50 ms takes
/// the lock, and never waits for it).
pub(crate) fn note(budget: u64) {
    if !on() || budget == 0 {
        return;
    }
    let now = now_ms();
    if now.saturating_sub(LAST_NOTE_MS.load(Relaxed)) < 50 && now >= LAST_NOTE_MS.load(Relaxed) {
        return;
    }
    let Ok(mut st) = STATE.try_lock() else { return };
    LAST_NOTE_MS.store(now, Relaxed);
    st.ring.note(now, budget);
    LOW.store(st.ring.low(now, window_ms()).unwrap_or(0), Relaxed);
    EXTRA.store(st.learned.extra_at(now), Relaxed);
}

/// The output of the upscaling is `output` (for the margin).
pub(crate) fn output_seen(output: [u32; 2]) {
    PIXELS.store(u64::from(output[0]) * u64::from(output[1]), Relaxed);
}

/// The margin under the low level now, in bytes.
fn margin() -> u64 {
    margin_for(PIXELS.load(Relaxed), margin_forced()) + EXTRA.load(Relaxed)
}

/// The budget the layer counts for the system's `budget` while DLSS is in the run.
pub(crate) fn counted(budget: u64) -> u64 {
    if !on() {
        return budget;
    }
    let low = LOW.load(Relaxed);
    counted_with(budget, (low != 0).then_some(low), margin())
}

/// An evaluation of DLSS was answered 39 ("out of VRAM") with the system's `memory` (budget, use) as last read.
pub(crate) fn dlss_out_of_vram(memory: Option<[u64; 4]>) {
    let now = now_ms();
    let times = ANSWERS.fetch_add(1, Relaxed) + 1;
    if !on() {
        if times == 1 {
            tracing::warn!(
                "DLSS: an upscaling was answered out of VRAM (39); the layer does not keep room for it (VICTORY_DLSS_ROOM=0)"
            );
        }
        return;
    }
    let extra = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let extra = st.learned.oov(now);
        EXTRA.store(extra, Relaxed);
        extra
    };
    // (The room governor lowers the budget a step, at most its DLSS share: it sweeps what nothing needs now.)
    crate::room::distress(crate::room::Cause::DlssNoRoom);
    let [budget, used] = memory.map_or([0, 0], |m| [m[0], m[1]]);
    let said = LAST_SAID_MS.load(Relaxed);
    if times == 1 || now.saturating_sub(said) >= 10_000 {
        LAST_SAID_MS.store(now, Relaxed);
        let line = format!(
            "DLSS: an upscaling was answered out of VRAM (39), {times} so far: the system's budget {} MB, the card's use {} MB, the lowest budget in the last {} s {} MB, counted {} MB, margin {} MB (of it {} MB learned from answers, kept {} s after the last)",
            budget / MB,
            used / MB,
            window_ms() / 1000,
            LOW.load(Relaxed) / MB,
            counted(budget) / MB,
            margin() / MB,
            extra / MB,
            LEARNED_HOLD_MS / 1000,
        );
        if times == 1 {
            tracing::warn!("{line}");
        } else {
            tracing::info!("{line}");
        }
    }
}

/// The line beside the vram line (every five seconds): the low level and what is counted, for the system's `os_budget`.
pub(crate) fn line(os_budget: u64) -> String {
    format!(
        "dlss room (VICTORY_DLSS_ROOM={}): the system's budget {} MB, its lowest in the last {} s {} MB, margin {} MB ({} MB learned), counted {} MB; upscalings answered out of VRAM {}",
        u8::from(on()),
        os_budget / MB,
        window_ms() / 1000,
        LOW.load(Relaxed) / MB,
        margin() / MB,
        EXTRA.load(Relaxed) / MB,
        counted(os_budget) / MB,
        ANSWERS.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_DLSS_ROOM` is on unless its variable is `0` (integ47: on by default).
    #[test]
    fn the_dlss_room_is_on_by_default_and_off_with_zero() {
        use std::ffi::OsStr;
        assert!(crate::ab::on_unless_zero(None));
        assert!(crate::ab::on_unless_zero(Some(OsStr::new("1"))));
        assert!(!crate::ab::on_unless_zero(Some(OsStr::new("0"))));
        if std::env::var_os("VICTORY_DLSS_ROOM").is_none() {
            assert!(on());
        }
    }

    const HIGH: u64 = 6976 * MB;
    const LOW_LEVEL: u64 = 6791 * MB;

    #[test]
    fn the_ring_keeps_the_lowest_budget_of_the_window_and_lets_old_dips_go() {
        let mut r = LowWater::new();
        assert_eq!(r.low(0, 90_000), None);
        r.note(1_000, HIGH);
        r.note(1_500, LOW_LEVEL);
        r.note(2_100, HIGH);
        assert_eq!(r.low(3_000, 90_000), Some(LOW_LEVEL));
        // 88 s later the dip is still in the window (by slots), 90 s later it is out, 94 s later all is.
        assert_eq!(r.low(88_000, 90_000), Some(LOW_LEVEL));
        assert_eq!(r.low(90_000, 90_000), Some(HIGH));
        assert_eq!(r.low(94_000, 90_000), None);
        assert_eq!(r.low(200_000, 90_000), None);
        // A slot of a later round of the ring replaces the old one.
        let mut r = LowWater::new();
        r.note(0, LOW_LEVEL);
        r.note(SLOT_MS * SLOTS as u64, HIGH);
        assert_eq!(r.low(SLOT_MS * SLOTS as u64, 120_000), Some(HIGH));
    }

    #[test]
    fn the_margin_grows_with_the_output() {
        assert_eq!(margin_for(1920 * 1080, None), 128 * MB);
        assert_eq!(margin_for(0, None), 128 * MB);
        assert_eq!(margin_for(2560 * 1440, None), 128 * MB * 16 / 9);
        assert_eq!(margin_for(3840 * 2160, None), 384 * MB);
        assert_eq!(margin_for(3840 * 2160, Some(100 * MB)), 100 * MB);
    }

    #[test]
    fn the_counted_budget_is_the_low_level_less_the_margin_and_never_more_than_a_sixth_off() {
        assert_eq!(counted_with(HIGH, Some(LOW_LEVEL), 128 * MB), 6663 * MB);
        // No dip seen: the budget less the margin.
        assert_eq!(counted_with(HIGH, None, 128 * MB), 6848 * MB);
        // A low level above the budget (the budget fell since) does not raise it.
        assert_eq!(counted_with(LOW_LEVEL, Some(HIGH), 128 * MB), 6663 * MB);
        // A very low dip (another application took the card): 15 % at most.
        assert_eq!(
            counted_with(HIGH, Some(3000 * MB), 128 * MB),
            HIGH - HIGH / 100 * 15
        );
        assert_eq!(counted_with(0, None, 128 * MB), 0);
    }

    #[test]
    fn an_answer_widens_the_margin_by_steps_and_it_ends_after_the_hold() {
        let mut l = Learned::new();
        assert_eq!(l.extra_at(0), 0);
        assert_eq!(l.oov(1_000), 64 * MB);
        assert_eq!(l.oov(2_000), 128 * MB);
        assert_eq!(l.oov(3_000), 192 * MB);
        assert_eq!(l.oov(4_000), 256 * MB);
        assert_eq!(l.oov(5_000), 256 * MB, "256 MB at most");
        assert_eq!(l.extra_at(5_000 + LEARNED_HOLD_MS - 1), 256 * MB);
        assert_eq!(l.extra_at(5_000 + LEARNED_HOLD_MS), 0);
        // After the hold it starts over from one step.
        assert_eq!(l.oov(5_000 + LEARNED_HOLD_MS + 10), 64 * MB);
    }

    /// The model: the system's budget flaps between a high and a low level every `half` ms; the layer fills the card
    /// up to `fill` of what it counts against, plus `other` that no rule bounds; Streamline refuses an evaluation when
    /// the use is within `refuse_room` of the budget of that moment. Returns the evaluations refused, how many there
    /// were (one every 33 ms for `secs` seconds) and the use at the end, in MB.
    fn run(
        secs: u64,
        half: u64,
        low_level: u64,
        fill_pct: u64,
        other: u64,
        refuse_room: u64,
        keeps_low: bool,
    ) -> (u64, u64, u64) {
        let mut ring = LowWater::new();
        let mut refused = 0;
        let mut evals = 0;
        let mut used = 0;
        let margin = 128 * MB;
        let mut t = 0;
        while t < secs * 1000 {
            let budget = if (t / half) % 2 == 0 { HIGH } else { low_level };
            ring.note(t, budget);
            let counted = if keeps_low {
                counted_with(HIGH, ring.low(t, 90_000), margin)
            } else {
                HIGH
            };
            used = counted / 100 * fill_pct + other;
            evals += 1;
            if budget.saturating_sub(used) < refuse_room {
                refused += 1;
            }
            t += 33;
        }
        (refused, evals, used / MB)
    }

    /// The pilot's case (LEV46-CHK-1): the layer fills to 97 % of the high level and the title's own targets and
    /// buffers add 60 MB; the budget dips 185 MB for a second of every two; Streamline refuses within 90 MB.
    /// Counting against the low level less the margin ends the refusals, and keeps the use a safe distance under the dip.
    #[test]
    fn counting_against_the_low_level_ends_the_refusals_of_a_flapping_budget() {
        let (old_refused, evals, old_use) = run(400, 1000, LOW_LEVEL, 97, 60 * MB, 90 * MB, false);
        assert!(
            old_refused * 4 > evals,
            "the old loop loses a good share: {old_refused} of {evals}"
        );
        assert!(old_use * MB > LOW_LEVEL - 100 * MB, "{old_use}");
        let (refused, evals, use_mb) = run(400, 1000, LOW_LEVEL, 97, 60 * MB, 90 * MB, true);
        // (Only the first second, before the first dip was seen: 31 evaluations of 12,000.)
        assert!(refused <= 31, "{refused} of {evals}");
        // Room to the dip stays over 150 MB (the old loop's was negative).
        assert!(use_mb * MB + 150 * MB <= LOW_LEVEL, "use {use_mb} MB");
    }

    /// The cost: with no flap (the budget steady at the high level) the layer gives up the margin only: 128 MB.
    #[test]
    fn with_a_steady_budget_the_cost_is_the_margin() {
        let (_, _, use_old) = run(60, 1000, HIGH, 97, 60 * MB, 90 * MB, false);
        let (refused, _, use_new) = run(60, 1000, HIGH, 97, 60 * MB, 90 * MB, true);
        assert_eq!(refused, 0);
        let given_up = use_old - use_new;
        assert!(
            given_up <= 128 * 97 / 100 + 1 && given_up >= 120,
            "{given_up} MB"
        );
    }

    /// A dip that ends is forgotten after the window: the textures get the room back (no sawtooth inside a window).
    #[test]
    fn the_room_comes_back_after_the_window_without_a_dip() {
        let mut r = LowWater::new();
        r.note(0, LOW_LEVEL);
        for t in (2_000..10_000).step_by(1_000) {
            r.note(t, HIGH);
        }
        assert_eq!(
            counted_with(HIGH, r.low(10_000, 90_000), 128 * MB),
            6663 * MB
        );
        for t in (10_000..100_000).step_by(1_000) {
            r.note(t, HIGH);
        }
        assert_eq!(
            counted_with(HIGH, r.low(100_000, 90_000), 128 * MB),
            6848 * MB
        );
    }
}

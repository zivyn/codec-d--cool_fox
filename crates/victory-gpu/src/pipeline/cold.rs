//! The cold start: what the pipeline workers do differently while a start compiles more than it loads
//! (an empty cache, a new driver: the library is keyed by driver), and what the user is told meanwhile
//! (`VICTORY_COLD_START`, on; `=0` turns all of this off).
//!
//! A start on a library that has the pipelines loads them in milliseconds, and the queue never has
//! more than a few dozen waiting: none of this applies to it. A start that must compile has ~700
//! compute programs and ~1,700 graphics and mesh pipelines to make (the ray-tracing resolves are left
//! out while there is no structure builder, `make::resolve_choice`), each 0.5 s to a few seconds of the
//! driver. What it costs is the work divided by the workers, and everything that keeps a worker idle
//! is lost time: the title's recording thread asks for a pipeline only when it reaches the draw and
//! waits for it before it reads the next call (a chain of one worker), and the processors the title
//! leaves idle while it stands still. So, while the process is compiling more than loading:
//!
//! - a bind asks for its pipeline at once (`VICTORY_PIPELINE_AHEAD`, automatic here: `=1` always,
//!   `=0` never), so all a list binds are in the queue before the first of them is waited for;
//! - the extra workers (`VICTORY_PIPELINE_WIDE`, automatic here: `=0` none) make pipelines whenever
//!   more are queued than the general workers can take, not only while a thread waits for a compute
//!   pipeline: a title that is stopped on its compiles has no frame to keep a core for;
//! - the user is told that it is working: a line in the log every 15 s (done of known, a rate, the
//!   time left), the same in the window's caption and, with the panel, a line there.
//!
//! The frame's wait budget (`budget`) is untouched: a frame never waits more than its window for
//! pipelines, and a draw or dispatch whose pipeline is not made when the window is over is dropped
//! while the pipeline stays queued (it is asked for before it is dropped, so every pipeline a frame
//! meets is queued by the end of that frame whatever it waited).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use super::library::{LOADED, MADE};

/// Whether the cold-start behaviour is on (`VICTORY_COLD_START=0` turns it off).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COLD_START").is_none_or(|v| v != "0"))
}

/// What a switch of three states says: `Some(true)` when it is named and not off, `Some(false)` for `0` or
/// `false`, `None` when it is unset or empty (the automatic behaviour).
pub(super) fn forced(text: Option<&str>) -> Option<bool> {
    let text = text?.trim();
    if text.is_empty() {
        return None;
    }
    Some(!(text == "0" || text.eq_ignore_ascii_case("false")))
}

/// A switch of three states, read once from the environment.
pub(super) fn forced_by(name: &str) -> Option<bool> {
    forced(std::env::var(name).ok().as_deref())
}

/// Whether a process that made (compiled) `made` pipelines and loaded `loaded` from the library is
/// compiling more than it loads: a start on a library that has what the title asks for loads eight or
/// more for each one it compiles. Nothing has been made or loaded at the start: it counts as cold
/// until eight loads say otherwise.
pub(super) fn compiling_more_than_loading(made: u64, loaded: u64) -> bool {
    made.saturating_mul(8).saturating_add(8) > loaded
}

/// [`compiling_more_than_loading`] for this process, with the switch on.
pub(super) fn cold() -> bool {
    enabled()
        && compiling_more_than_loading(MADE.load(Ordering::Relaxed), LOADED.load(Ordering::Relaxed))
}

/// Whether a bind asks for its pipeline: when the switch says so, else while the start is cold.
pub(super) fn asks_at_the_bind(forced: Option<bool>, cold: bool) -> bool {
    forced.unwrap_or(cold)
}

/// Whether the extra workers exist at all: unless `VICTORY_PIPELINE_WIDE=0` (or the cold-start behaviour is off,
/// where `=1` still asks for them as before).
pub(super) fn extra_workers_wanted(forced: Option<bool>) -> bool {
    forced.unwrap_or_else(enabled)
}

/// Whether an extra worker takes the next pipeline: a thread waits for a compute pipeline (as before), or the
/// start is cold and more pipelines are queued than the `general` workers can take.
pub(super) fn extra_may_take(waiters: u64, cold: bool, queued: u64, general: u64) -> bool {
    waiters > 0 || (cold && queued > general)
}

/// Whether a machine with 32 GB of memory or less also gets extra workers while the start is cold, and every machine's
/// extras rest once the title no longer stalls on pipelines (`VICTORY_COLD_WORKERS`, automatic: on unless
/// `VICTORY_COLD_START=0`; `=0` is the behaviour before: extras only where memory is plentiful, and no resting).
///
/// Why: the general workers are two thirds (three quarters, with little memory) of the logical processors so that the
/// title's frames keep theirs. A start that compiles has no frames to keep them for: the title stands in its waits
/// (the first launch on an 8-processor box: 6 workers for 290 s with 2 processors idle, 408 s of waits inside the
/// burst). The extras exist for that, but a PC with 32 GB (the common one) had none at all.
pub(super) fn cold_workers_wanted(forced: Option<bool>) -> bool {
    forced.unwrap_or_else(enabled)
}

/// How long after a draw or dispatch asked for a pipeline that was not made the title counts as stalled on
/// pipelines: the extra workers keep taking for that long, then rest so the title's frames keep the processors.
pub(super) const STALL_HOLD_MS: u64 = 8_000;

/// Whether the title is stalled on pipelines: a thread waits for a compute pipeline now, or a draw or dispatch asked
/// for one that was not made within the last [`STALL_HOLD_MS`], or none has yet (`last_unmade_ms` 0: the title is
/// still loading and nothing draws; the cold queue is the early list's then).
pub(super) fn title_stalled(waiters: u64, last_unmade_ms: u64, now_ms: u64) -> bool {
    waiters > 0 || last_unmade_ms == 0 || now_ms.saturating_sub(last_unmade_ms) < STALL_HOLD_MS
}

/// [`extra_may_take`] with `VICTORY_COLD_WORKERS` on: the cold part (a deeper queue than the general workers) only
/// while the title is `stalled`, and on a machine with little memory (`limited`, where the extras are new) only that
/// part: a warm start's single waits keep the processors for the title as they did.
pub(super) fn extra_may_take_scaled(
    waiters: u64,
    cold: bool,
    queued: u64,
    general: u64,
    stalled: bool,
    limited: bool,
) -> bool {
    let deep = cold && queued > general && stalled;
    if limited { deep } else { waiters > 0 || deep }
}

/// The cold prelude (`VICTORY_COLD_PRELUDE=1`, off): on the first start of a cache (no early list: nothing says what
/// the title will draw with) the compute programs the title creates while it boots are made at the lowest priority
/// in the processors it leaves idle, so that the world's first frames find some of them made.
///
/// A compute pipeline is its program alone, so it can be made before any draw asks for it, and the title creates
/// all of them at its very start (the first 14 s) while the pool stands idle until the first frame that draws the
/// world: ~10 s on a PC to the sign-in screen, ~40 s more to a press of a key, and on the 4-core L4 of the pilot 450 s.
/// About 40 % of the programs below ~24 KB are drawn with by a first world (the rest are for other places); size
/// does not tell which, so the lane is the order the title creates them in, and they are paced by what the
/// processors and the memory leave: the lane yields to everything a draw asks for, runs on at most three quarters of
/// the workers, stops below 4 GB of free memory, and is dropped for good when the title has asked for
/// [`PRELUDE_WINDOW`] pipelines (the world's burst: a start's menus ask for 30 to 50 in all).
///
/// Whether the prelude is on: named (`forced`), at a first launch only.
pub(super) fn prelude_wanted(forced: Option<bool>, first_launch: bool) -> bool {
    forced == Some(true) && first_launch
}

/// The largest container (bytes) a program may have to be made by the prelude: the driver's compile time follows the
/// size (60 KB, seconds each; 2 to 10 KB, 0.1 to 0.5 s) and a program started when the burst begins holds a worker.
/// `VICTORY_COLD_PRELUDE_KB`, 24 by default; 0 takes none.
pub(super) fn prelude_cap(text: Option<&str>) -> usize {
    text.and_then(|t| t.trim().parse::<usize>().ok())
        .unwrap_or(24)
        .saturating_mul(1024)
}

/// Whether a pipeline of `stages` compute programs and `others` of other stages, its (first) container `bytes` long,
/// is the prelude's: one compute program alone, not empty, within `cap`.
pub(super) fn prelude_takes(compute: usize, others: usize, bytes: usize, cap: usize) -> bool {
    compute == 1 && others == 0 && bytes > 0 && bytes <= cap
}

/// How many pipelines the title has asked for (a draw or a bind, each once) when the prelude's window is over: the
/// world's first frames ask for hundreds at once, the menus before it for a few dozen.
pub(super) const PRELUDE_WINDOW: u64 = 96;

/// Whether the prelude's window is over after `asked` pipelines asked for.
pub(super) fn prelude_window_over(asked: u64) -> bool {
    asked >= PRELUDE_WINDOW
}

/// How many of `workers` may make prelude pipelines at once: three quarters, so the title's threads keep their
/// processors and a burst finds workers free within the time of one small compile.
pub(super) fn prelude_limit(workers: usize) -> usize {
    (workers - workers / 4).max(1)
}

/// The free memory below which no prelude pipeline starts (the title is loading and comes first).
pub(super) const PRELUDE_FREE_FLOOR: u64 = 4 << 30;

/// Fewer pipelines queued than this are not a batch worth saying anything about.
const BATCH: u64 = 8;
/// How long a batch has run before the first line, and between lines.
const FIRST_SAY: Duration = Duration::from_secs(10);
const EVERY: Duration = Duration::from_secs(15);
/// The span the rate is taken over.
const RATE_SPAN: Duration = Duration::from_secs(60);

/// How the work of a batch stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Progress {
    /// Pipelines ready (made here or loaded from the library) since the start.
    pub(super) done: u64,
    /// Pipelines queued and not made.
    pub(super) queued: u64,
    /// Pipelines made a minute lately (`None` before there is a span to tell it from).
    pub(super) per_minute: Option<u64>,
}

impl Progress {
    /// What is known of the work: what is ready and what is queued (the title keeps asking, so the total grows).
    pub(super) fn known(&self) -> u64 {
        self.done + self.queued
    }

    /// How long the queued pipelines take at the rate there is.
    pub(super) fn left(&self) -> Option<Duration> {
        let rate = self.per_minute.filter(|&r| r > 0)?;
        Some(Duration::from_secs_f64(
            self.queued as f64 * 60.0 / rate as f64,
        ))
    }
}

/// A time left as the user reads it.
pub(super) fn minutes_text(left: Duration) -> String {
    let secs = left.as_secs();
    match secs {
        0..=44 => "under a minute".to_owned(),
        45..=5399 => {
            let m = secs.div_ceil(60);
            format!("about {m} min")
        }
        _ => format!("about {:.1} h", secs as f64 / 3600.0),
    }
}

/// The log line.
pub(super) fn log_text(p: &Progress) -> String {
    let rate = p
        .per_minute
        .map_or(String::new(), |r| format!(", {r} a minute"));
    let left = p.left().map_or(String::new(), |l| {
        format!(", {} left for what is queued so far", minutes_text(l))
    });
    format!(
        "compiling the game's shaders: {} of {} pipelines ready{rate}{left} (the first start with a new driver or an empty cache takes minutes; the game runs on meanwhile and the picture fills in)",
        p.done,
        p.known()
    )
}

/// The panel's line and, after "COMPILING", the window's caption: what the user needs, short, in the panel's
/// alphabet (capitals, digits, space, `.` `/` `-`).
pub(super) fn short_text(p: &Progress) -> String {
    let left = p.left().map_or(String::new(), |l| match l.as_secs() {
        0..=44 => " - UNDER 1 MIN".to_owned(),
        s => format!(" - ABOUT {} MIN", s.div_ceil(60)),
    });
    format!("SHADERS {}/{}{left}", p.done, p.known())
}

/// The meter of a batch: marks of (ms, ready) over [`RATE_SPAN`], and when it began and last spoke.
pub(super) struct Meter {
    marks: VecDeque<(u64, u64)>,
    began_ms: Option<u64>,
    said_ms: Option<u64>,
}

impl Meter {
    pub(super) const fn new() -> Meter {
        Meter {
            marks: VecDeque::new(),
            began_ms: None,
            said_ms: None,
        }
    }

    /// At `now_ms`, `done` pipelines are ready and `queued` wait. Returns the progress, and whether to say it.
    pub(super) fn tick(&mut self, now_ms: u64, done: u64, queued: u64) -> (Option<Progress>, bool) {
        if queued == 0 {
            *self = Meter::new();
            return (None, false);
        }
        let began = *self.began_ms.get_or_insert(now_ms);
        self.marks.push_back((now_ms, done));
        let span = RATE_SPAN.as_millis() as u64;
        while self
            .marks
            .front()
            .is_some_and(|&(at, _)| now_ms.saturating_sub(at) > span)
        {
            self.marks.pop_front();
        }
        let per_minute = self.marks.front().and_then(|&(at, ready)| {
            let ms = now_ms.saturating_sub(at);
            // At least 5 s apart, and something made in them.
            (ms >= 5_000 && done > ready).then(|| (done - ready) * 60_000 / ms)
        });
        let progress = Progress {
            done,
            queued,
            per_minute,
        };
        if queued < BATCH {
            return (Some(progress), false);
        }
        let ran = now_ms.saturating_sub(began);
        let due = ran >= FIRST_SAY.as_millis() as u64
            && self
                .said_ms
                .is_none_or(|at| now_ms.saturating_sub(at) >= EVERY.as_millis() as u64);
        if due {
            self.said_ms = Some(now_ms);
        }
        (Some(progress), due)
    }
}

static METER: Mutex<Meter> = Mutex::new(Meter::new());
/// What the last tick found, for the caption and the panel: `[done, queued, per minute + 1 (0: none)]`.
static LATEST: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// When the meter last ticked (ms since the pipelines' epoch, plus one).
static TICKED_MS: AtomicU64 = AtomicU64::new(0);

/// A worker finished a pipeline: ticks the meter at most once a second and says its line when it is due.
pub(super) fn note_progress(now_ms: u64, queued: u64) {
    let last = TICKED_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < 1000
        || TICKED_MS
            .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let done = MADE.load(Ordering::Relaxed) + LOADED.load(Ordering::Relaxed);
    let (progress, say) = METER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .tick(now_ms, done, queued);
    match progress {
        Some(p) => {
            LATEST[0].store(p.done, Ordering::Relaxed);
            LATEST[1].store(p.queued, Ordering::Relaxed);
            LATEST[2].store(p.per_minute.map_or(0, |r| r + 1), Ordering::Relaxed);
            if say {
                tracing::info!("{}", log_text(&p));
            }
        }
        None => LATEST[1].store(0, Ordering::Relaxed),
    }
}

/// What the user is shown while a batch is being made (`None` when little is queued).
pub(crate) fn shown(queued: u64) -> Option<String> {
    if queued < BATCH {
        return None;
    }
    let done = MADE.load(Ordering::Relaxed) + LOADED.load(Ordering::Relaxed);
    let per_minute = LATEST[2].load(Ordering::Relaxed).checked_sub(1);
    Some(short_text(&Progress {
        done,
        queued,
        per_minute,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_of_three_states_is_automatic_when_not_named() {
        assert_eq!(forced(None), None);
        assert_eq!(forced(Some("")), None);
        assert_eq!(forced(Some(" ")), None);
        assert_eq!(forced(Some("1")), Some(true));
        assert_eq!(forced(Some("on")), Some(true));
        assert_eq!(forced(Some("0")), Some(false));
        assert_eq!(forced(Some("False")), Some(false));
    }

    #[test]
    fn a_start_is_cold_until_the_library_serves_it() {
        // Nothing yet: cold, until eight loads without a compile say otherwise.
        assert!(compiling_more_than_loading(0, 0));
        assert!(compiling_more_than_loading(0, 7));
        assert!(!compiling_more_than_loading(0, 8));
        // A warm start that compiles a few: 84 made, 2,018 loaded.
        assert!(!compiling_more_than_loading(84, 2018));
        assert!(!compiling_more_than_loading(10, 2018));
        // A cold one: 1,000 made, nothing loaded; half and half.
        assert!(compiling_more_than_loading(1000, 0));
        assert!(compiling_more_than_loading(500, 500));
        assert!(compiling_more_than_loading(u64::MAX, 0));
    }

    #[test]
    fn the_binds_ask_when_cold_unless_the_switch_says_otherwise() {
        assert!(asks_at_the_bind(None, true));
        assert!(!asks_at_the_bind(None, false));
        assert!(asks_at_the_bind(Some(true), false));
        assert!(!asks_at_the_bind(Some(false), true));
    }

    #[test]
    fn the_extra_workers_exist_unless_refused_and_work_when_the_queue_is_deeper_than_the_general_ones()
     {
        assert!(extra_workers_wanted(Some(true)));
        assert!(!extra_workers_wanted(Some(false)));
        // A thread waits for a compute pipeline: as before.
        assert!(extra_may_take(1, false, 0, 8));
        // Cold, 9 queued for 8 general workers: one is left for an extra one; 8 are not.
        assert!(extra_may_take(0, true, 9, 8));
        assert!(!extra_may_take(0, true, 8, 8));
        // Not cold, nobody waits: they sleep.
        assert!(!extra_may_take(0, false, 1000, 8));
    }

    #[test]
    fn the_cold_workers_follow_the_cold_start_group_unless_named() {
        assert!(cold_workers_wanted(Some(true)));
        assert!(!cold_workers_wanted(Some(false)));
        // (Unnamed: the group's own switch, on in a test.)
        assert!(cold_workers_wanted(None));
    }

    #[test]
    fn the_title_is_stalled_while_it_waits_or_asked_lately_or_has_not_drawn() {
        // Nothing has asked for an unmade pipeline yet: still loading.
        assert!(title_stalled(0, 0, 500_000));
        // A thread waits for a compute pipeline now.
        assert!(title_stalled(1, 1, 500_000));
        // Asked 2 s ago: stalled; asked 8 s ago or more: the frames matter again.
        assert!(title_stalled(0, 498_000, 500_000));
        assert!(title_stalled(0, 492_001, 500_000));
        assert!(!title_stalled(0, 492_000, 500_000));
        assert!(!title_stalled(0, 100, 500_000));
        // A clock that went back is not a reason to rest.
        assert!(title_stalled(0, 600_000, 500_000));
    }

    #[test]
    fn the_prelude_is_named_and_only_for_a_cache_nothing_has_drawn_with() {
        assert!(prelude_wanted(Some(true), true));
        // Off unless named, and never on a cache with an early list (a warm start, a new driver).
        assert!(!prelude_wanted(None, true));
        assert!(!prelude_wanted(Some(false), true));
        assert!(!prelude_wanted(Some(true), false));
        // Its size cap: 24 KB, named in KB, 0 takes nothing.
        assert_eq!(prelude_cap(None), 24 * 1024);
        assert_eq!(prelude_cap(Some(" 8 ")), 8 * 1024);
        assert_eq!(prelude_cap(Some("0")), 0);
        assert_eq!(prelude_cap(Some("many")), 24 * 1024);
    }

    #[test]
    fn the_prelude_takes_one_small_compute_program_alone() {
        let cap = prelude_cap(None);
        assert!(prelude_takes(1, 0, 600, cap));
        assert!(prelude_takes(1, 0, cap, cap));
        assert!(!prelude_takes(1, 0, cap + 1, cap));
        // A ray-tracing resolve is 60 KB: past any cap.
        assert!(!prelude_takes(1, 0, 60 * 1024, cap));
        assert!(!prelude_takes(0, 2, 600, cap));
        assert!(!prelude_takes(1, 1, 600, cap));
        assert!(!prelude_takes(1, 0, 0, cap));
        assert!(!prelude_takes(1, 0, 600, 0));
    }

    #[test]
    fn the_prelude_ends_when_the_world_bursts_and_leaves_a_quarter_of_the_workers() {
        // The menus of a start ask for 30 to 50 (the L4's boot: 49 in 520 s); the world's first frames, hundreds.
        assert!(!prelude_window_over(0));
        assert!(!prelude_window_over(49));
        assert!(!prelude_window_over(PRELUDE_WINDOW - 1));
        assert!(prelude_window_over(PRELUDE_WINDOW));
        assert!(prelude_window_over(1_500));
        assert_eq!(prelude_limit(8), 6);
        assert_eq!(prelude_limit(6), 5);
        assert_eq!(prelude_limit(2), 2);
        assert_eq!(prelude_limit(1), 1);
        assert_eq!(prelude_limit(16), 12);
    }

    #[test]
    fn the_extras_of_a_cold_start_work_only_while_the_title_stalls() {
        // Cold, deep queue, stalled: all machines.
        assert!(extra_may_take_scaled(0, true, 9, 8, true, false));
        assert!(extra_may_take_scaled(0, true, 9, 8, true, true));
        // The title draws without waiting: they rest, a thread that waits for a compute pipeline excepted (a PC with
        // memory to spare, as before).
        assert!(!extra_may_take_scaled(0, true, 1000, 8, false, false));
        assert!(extra_may_take_scaled(1, false, 0, 8, false, false));
        // Not deeper than the general workers, or not cold: nothing to add.
        assert!(!extra_may_take_scaled(0, true, 8, 8, true, false));
        assert!(!extra_may_take_scaled(0, false, 1000, 8, true, false));
        // A machine with little memory: a waiting thread alone does not wake them (a warm start as it was).
        assert!(!extra_may_take_scaled(5, false, 1000, 6, true, true));
        assert!(!extra_may_take_scaled(5, true, 6, 6, true, true));
        assert!(extra_may_take_scaled(5, true, 7, 6, true, true));
    }

    #[test]
    fn the_time_left_is_said_the_way_a_person_reads_it() {
        assert_eq!(minutes_text(Duration::from_secs(10)), "under a minute");
        assert_eq!(minutes_text(Duration::from_secs(60)), "about 1 min");
        assert_eq!(minutes_text(Duration::from_secs(61)), "about 2 min");
        assert_eq!(minutes_text(Duration::from_secs(600)), "about 10 min");
        assert_eq!(minutes_text(Duration::from_secs(7200)), "about 2.0 h");
    }

    #[test]
    fn the_progress_has_n_of_m_and_a_time_left_from_the_rate() {
        let p = Progress {
            done: 412,
            queued: 718,
            per_minute: Some(180),
        };
        assert_eq!(p.known(), 1130);
        // 718 queued at 180 a minute: four minutes.
        assert_eq!(p.left().map(|l| l.as_secs()), Some(239));
        let text = log_text(&p);
        assert!(text.contains("412 of 1130 pipelines ready"), "{text}");
        assert!(text.contains("180 a minute"), "{text}");
        assert!(text.contains("about 4 min left"), "{text}");
        // The caption and the panel's line use the panel's alphabet.
        let short = short_text(&p);
        assert_eq!(short, "SHADERS 412/1130 - ABOUT 4 MIN");
        assert!(
            short
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b" ./-".contains(&b))
        );
        assert!(short.len() <= 40, "the panel has 40 columns");
        let big = Progress {
            done: 12345,
            queued: 12345,
            per_minute: Some(1),
        };
        assert!(short_text(&big).len() <= 40, "{}", short_text(&big));
        // Without a rate there is no time to say.
        let none = Progress {
            done: 0,
            queued: 20,
            per_minute: None,
        };
        assert_eq!(none.left(), None);
        assert_eq!(short_text(&none), "SHADERS 0/20");
        assert_eq!(
            Progress {
                done: 5,
                queued: 5,
                per_minute: Some(0)
            }
            .left(),
            None
        );
    }

    #[test]
    fn the_meter_says_nothing_for_a_small_batch_and_speaks_every_fifteen_seconds_after_ten() {
        let mut m = Meter::new();
        // Seven queued: shown, never said.
        let (p, say) = m.tick(1_000, 0, 7);
        assert!(p.is_some() && !say);
        let (_, say) = m.tick(60_000, 100, 7);
        assert!(!say);
        // A real batch: the first line after ten seconds, then every fifteen.
        let mut m = Meter::new();
        let mut said = Vec::new();
        for s in 0..=60u64 {
            let (_, say) = m.tick(s * 1000, s * 3, 500 - s * 3);
            if say {
                said.push(s);
            }
        }
        assert_eq!(said, vec![10, 25, 40, 55]);
        // The queue ran dry: the next batch begins again.
        let (p, say) = m.tick(61_000, 190, 0);
        assert!(p.is_none() && !say);
        let (_, say) = m.tick(62_000, 190, 50);
        assert!(!say, "ten seconds have not passed in the new batch");
    }

    #[test]
    fn the_rate_is_what_was_made_over_the_last_minute() {
        let mut m = Meter::new();
        // 2 a second for 30 s.
        let mut last = None;
        for s in 0..=30u64 {
            last = m.tick(s * 1000, s * 2, 1000).0;
        }
        assert_eq!(last.unwrap().per_minute, Some(120));
        // Too short a span says no rate: one second in.
        let mut m = Meter::new();
        assert_eq!(m.tick(0, 0, 100).0.unwrap().per_minute, None);
        assert_eq!(m.tick(1000, 3, 100).0.unwrap().per_minute, None);
        // Nothing made in the span: no rate, so no time left (a compile that takes minutes).
        let mut m = Meter::new();
        m.tick(0, 5, 100);
        assert_eq!(m.tick(20_000, 5, 100).0.unwrap().per_minute, None);
        // The window forgets: 100 made in the first seconds and nothing for two minutes is no rate.
        let mut m = Meter::new();
        m.tick(0, 0, 500);
        m.tick(5_000, 100, 400);
        let late = m.tick(130_000, 100, 400).0.unwrap();
        assert_eq!(late.per_minute, None);
    }
}

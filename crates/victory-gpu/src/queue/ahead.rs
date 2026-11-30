//! One more frame in the line while the lane has stood idle for the title (`VICTORY_SUBMIT_AHEAD=<us>`; PRESENT2).
//!
//! The title's `Present` returns when the line holds at most [`super::behind`]'s `frames_most` presents
//! (`VICTORY_SUBMIT_FRAMES`, 1): the lane has sent the frame before. In the steady dayroom the lane is the wall (it works
//! 104 of 110 ms a frame and stands idle for the title 3), so the title waits 27 ms at that gate: a symptom of the lane's
//! cycle, and a fixed bound of 2 would only buy latency. What a deeper line can buy is the lane's idle time: a frame in which
//! the lane found nothing to do for the title (the line empty, a translation or a fence of the title's not there) is the
//! frame in which the title was late by more than it had in hand.
//!
//! The rule: when a frame of the lane ends having stood idle for the title for `<us>` microseconds or more, the title's
//! next `hold` presents (`VICTORY_SUBMIT_AHEAD_FRAMES`, 2) may return with one present more in the line (the title goes a frame
//! further ahead, once, and the gate takes the extra frame back as the lane works it off); a frame without such an idle
//! counts one down. Off (`0`, unset): the bound is `VICTORY_SUBMIT_FRAMES` alone. Nothing is needed for correctness: the
//! title's fences are signalled behind the submissions in the line, so a deeper line cannot let it reuse memory a
//! submission has not read (docs/ab-switches.md, `VICTORY_SUBMIT_FRAMES`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Nanoseconds the lane stood idle for the title since its last present went.
static IDLE_NS: AtomicU64 = AtomicU64::new(0);
/// Presents that may still return with the extra frame.
static LEFT: AtomicU32 = AtomicU32::new(0);

/// Since the last frame-rate line: idle ns, lane frames, frames that ended with the idle at the threshold, presents that
/// returned with the extra frame, presents.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const IDLE: usize = 0;
const FRAMES: usize = 1;
const STARVED: usize = 2;
const EXTRA: usize = 3;
const PRESENTS: usize = 4;

/// The idle threshold in microseconds, as the variable says it (none, `0` or text that is not a number: off).
fn threshold_of(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// `VICTORY_SUBMIT_AHEAD`, live in the A/B (`=1000` as the B arm).
fn threshold_us() -> usize {
    crate::ab::live_value!("VICTORY_SUBMIT_AHEAD", usize, threshold_of)
}

/// How many presents go with the extra frame after a starved frame (`VICTORY_SUBMIT_AHEAD_FRAMES`; 2; read once).
fn hold() -> u32 {
    static HOLD: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *HOLD.get_or_init(|| {
        std::env::var("VICTORY_SUBMIT_AHEAD_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2)
    })
}

/// The rule: presents left with the extra frame after a frame of the lane that stood idle `idle_ns` for the title, with `left`
/// before it, a threshold of `threshold_ns` (0: off) and `hold` presents a grant.
pub(super) fn next_left(left: u32, idle_ns: u64, threshold_ns: u64, hold: u32) -> u32 {
    if threshold_ns == 0 {
        0
    } else if idle_ns >= threshold_ns {
        hold
    } else {
        left.saturating_sub(1)
    }
}

/// The lane stood idle for the title for `ns` (the line empty, a translation or a fence of the title's not there).
pub(super) fn idle(ns: u64) {
    IDLE_NS.fetch_add(ns, Relaxed);
}

/// A frame of the lane is over (its present was sent).
pub(super) fn frame_over() {
    let idle_ns = IDLE_NS.swap(0, Relaxed);
    STATS[IDLE].fetch_add(idle_ns, Relaxed);
    STATS[FRAMES].fetch_add(1, Relaxed);
    let threshold_ns = threshold_us() as u64 * 1000;
    if threshold_ns != 0 && idle_ns >= threshold_ns {
        STATS[STARVED].fetch_add(1, Relaxed);
    }
    let left = LEFT.load(Relaxed);
    let next = next_left(left, idle_ns, threshold_ns, hold());
    if next != left {
        LEFT.store(next, Relaxed);
    }
}

/// The presents the title may have in the line beyond `VICTORY_SUBMIT_FRAMES` for the present that comes now: 1 while a grant
/// lasts, and the grant is used up.
pub(super) fn extra() -> usize {
    STATS[PRESENTS].fetch_add(1, Relaxed);
    if threshold_us() == 0 {
        return 0;
    }
    if LEFT.load(Relaxed) == 0 {
        return 0;
    }
    STATS[EXTRA].fetch_add(1, Relaxed);
    1
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<u64> = STATS.iter().map(|s| s.swap(0, Relaxed)).collect();
    if s[FRAMES] == 0 {
        return;
    }
    let on = threshold_us();
    tracing::info!(
        "the gate at the title's present (VICTORY_SUBMIT_AHEAD, {}): the lane stood idle for the title {:.2} ms a frame; {} of {} lane frames ended with {} us of it or more; {} of {} presents went with the extra frame ({} presents a grant)",
        if on == 0 {
            "off".to_string()
        } else {
            format!("{on} us")
        },
        s[IDLE] as f64 / 1e6 / frames.max(1.0),
        s[STARVED],
        s[FRAMES],
        on,
        s[EXTRA],
        s[PRESENTS],
        hold()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threshold_is_a_number_of_microseconds_and_anything_else_is_off() {
        assert_eq!(
            [None, Some("0"), Some(" 1500 "), Some("x"), Some("")].map(threshold_of),
            [0, 0, 1500, 0, 0]
        );
    }

    /// A frame with idle at the threshold grants `hold` presents; a frame without counts one down; off grants nothing.
    #[test]
    fn a_starved_frame_grants_the_extra_frame_and_quiet_ones_take_it_back() {
        let t = 1_000_000;
        assert_eq!(next_left(0, 999_999, t, 2), 0);
        assert_eq!(next_left(0, t, t, 2), 2);
        assert_eq!(next_left(2, 0, t, 2), 1);
        assert_eq!(next_left(1, 0, t, 2), 0);
        assert_eq!(next_left(0, 0, t, 2), 0);
        // A second starved frame during a grant gives the whole grant again.
        assert_eq!(next_left(1, 5 * t, t, 2), 2);
        // Off: never, whatever the idle and whatever was left.
        assert_eq!(next_left(2, 9 * t, 0, 2), 0);
        // A hold of 0 never lets one through.
        assert_eq!(next_left(0, t, t, 0), 0);
    }

    /// The sequence of a lane: quiet, starved, then the grant is spent by the presents that follow and a quiet frame ends it.
    #[test]
    fn a_grant_lasts_the_presents_it_was_given_for() {
        let t = 1_000_000;
        let mut left = 0;
        let mut went = Vec::new();
        for idle_ns in [0, 2 * t, 0, 0, 0, 3 * t, 0, 0] {
            left = next_left(left, idle_ns, t, 2);
            went.push(left > 0);
        }
        assert_eq!(went, [false, true, true, false, false, true, true, false]);
    }
}

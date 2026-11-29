//! The texture catch-up paced by the frame time (`VICTORY_TEXTURE_PACE_MS=<target ms>`; off by default).
//!
//! While a scene's textures stream in, the pass that makes and uploads the textures shaders pick by index
//! (`State::heap_textures`) has a backlog and takes three times the bytes and the time of an ordinary frame
//! (`VICTORY_TEXTURE_CATCHUP`): up to 576 MB and 750 ms a pass on the card this was measured on. The opening cutscene is
//! that backlog: 55 to 65 GB of textures in some 75 s, 190 to 310 MB a frame, and across 57 runs the cutscene's frame
//! time was 132 ms plus 0.92 ms for each MB of textures uploaded per frame (r 0.77): 3 to 5 frames a second, by design.
//!
//! With a target, the catch-up budget is scaled by a share that follows the frame time: a frame slower than the target
//! takes the share down (at most 30 % a frame), a faster one gives it back (at most 15 %), between 1/16 and 1. The
//! pass then leaves more of the backlog for later frames while frames are slow, and takes it back at the cell's pace.
//! What it costs is time to the final textures; what it buys is the frame time. Which of the two the player wants more is
//! his to say, which is why it is a switch and why it can be flipped inside a run (`VICTORY_AB`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The smallest share of the catch-up budget the pace leaves.
const FLOOR: f64 = 1.0 / 16.0;
/// The most one frame takes the share down to (a ratio), and the most it gives back.
const SHRINK: f64 = 0.7;
const GROW: f64 = 1.15;

/// The share after a frame that took `frame_ms` against a target of `target_ms`; no target is the whole budget.
pub(crate) fn step(share: f64, frame_ms: f64, target_ms: f64) -> f64 {
    if target_ms <= 0.0 || frame_ms <= 0.0 || share.is_nan() {
        return 1.0;
    }
    (share * (target_ms / frame_ms).clamp(SHRINK, GROW)).clamp(FLOOR, 1.0)
}

/// The target in milliseconds (0: no pace). May change while the title runs (`VICTORY_AB=..,VICTORY_TEXTURE_PACE_MS=200`):
/// read once by each pass; the share only moves at a frame's first pass, from the frame times, so a flip is a change of
/// the target for the next frame and nothing else.
fn target_ms() -> u64 {
    crate::ab::live_value!("VICTORY_TEXTURE_PACE_MS", u64, parse_ms)
}

fn parse_ms(text: Option<&str>) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| (20..=5000).contains(&ms))
        .unwrap_or(0)
}

/// The share now, kept as the bits of an `f64` (1.0 to begin with).
static SHARE: AtomicU64 = AtomicU64::new(0x3FF0_0000_0000_0000);
/// The frame of the last pass, and the millisecond (`host::now_ms`) it began.
static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// The share of the catch-up budget for a pass in `frame` begun at millisecond `now`; moves it at the first pass of a
/// frame by the time the frames since the last first pass took each (the passes of one frame, and the frames of other
/// threads, agree on what they read).
pub(crate) fn share(frame: u64, now: u64) -> f64 {
    let target = target_ms();
    if target == 0 {
        return 1.0;
    }
    let before = FRAME.swap(frame, Relaxed);
    if before != frame {
        let then = AT.swap(now, Relaxed);
        if before != u64::MAX && then != u64::MAX && frame > before {
            let per_frame = now.saturating_sub(then) as f64 / (frame - before) as f64;
            let moved = step(
                f64::from_bits(SHARE.load(Relaxed)),
                per_frame,
                target as f64,
            );
            SHARE.store(moved.to_bits(), Relaxed);
        }
    }
    f64::from_bits(SHARE.load(Relaxed))
}

/// The bytes and the time of a pass at `share` of what it would have: not under 16 MiB and 15 ms (nor over what it had).
pub(crate) fn scaled(
    bytes: u64,
    span: std::time::Duration,
    share: f64,
) -> (u64, std::time::Duration) {
    if share >= 1.0 {
        return (bytes, span);
    }
    let kept = ((bytes as f64 * share) as u64).max(16 << 20).min(bytes);
    let least = std::time::Duration::from_millis(15).min(span);
    (kept, span.mul_f64(share).max(least))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cutscene's measured model: a frame takes 132 ms and 0.92 ms for each MB a share of 576 MB uploads.
    fn frame_at(share: f64) -> f64 {
        132.0 + 0.92 * 576.0 * share
    }

    #[test]
    fn no_target_is_the_whole_budget() {
        assert_eq!(step(0.3, 400.0, 0.0), 1.0);
        assert_eq!(step(0.3, 0.0, 200.0), 1.0);
        assert_eq!(step(f64::NAN, 400.0, 200.0), 1.0);
    }

    #[test]
    fn a_slow_frame_takes_the_share_down_by_at_most_a_third_and_a_fast_one_gives_back_by_at_most_a_seventh()
     {
        assert!((step(1.0, 4000.0, 200.0) - 0.7).abs() < 1e-12);
        assert!((step(0.5, 4000.0, 200.0) - 0.35).abs() < 1e-12);
        assert!((step(0.5, 10.0, 200.0) - 0.575).abs() < 1e-12);
        // Near the target the ratio is the change.
        assert!((step(0.5, 250.0, 200.0) - 0.4).abs() < 1e-12);
    }

    #[test]
    fn the_share_stays_between_the_floor_and_the_whole() {
        let mut share = 1.0;
        for _ in 0..100 {
            share = step(share, 5000.0, 200.0);
        }
        assert_eq!(share, FLOOR);
        for _ in 0..100 {
            share = step(share, 50.0, 200.0);
        }
        assert_eq!(share, 1.0);
    }

    #[test]
    fn the_cutscenes_frames_settle_near_the_target_and_the_cells_get_the_whole_budget() {
        // Frames of 132 + 530 * share ms against a target of 220: the share settles where the frame is the target.
        let mut share = 1.0;
        for _ in 0..60 {
            share = step(share, frame_at(share), 220.0);
        }
        let settled = (220.0 - 132.0) / (0.92 * 576.0);
        assert!((share - settled).abs() < 0.02, "{share} against {settled}");
        assert!(
            (frame_at(share) - 220.0).abs() < 12.0,
            "{}",
            frame_at(share)
        );
        // The cell's frames (90 ms whatever the share) give it all back within 25 frames.
        for _ in 0..25 {
            share = step(share, 90.0, 220.0);
        }
        assert_eq!(share, 1.0);
    }

    #[test]
    fn a_target_out_of_range_or_not_a_number_is_none() {
        assert_eq!(parse_ms(None), 0);
        assert_eq!(parse_ms(Some("")), 0);
        assert_eq!(parse_ms(Some("soon")), 0);
        assert_eq!(parse_ms(Some("19")), 0);
        assert_eq!(parse_ms(Some("5001")), 0);
        assert_eq!(parse_ms(Some("20")), 20);
        assert_eq!(parse_ms(Some(" 200 ")), 200);
    }

    #[test]
    fn a_pass_is_cut_by_the_share_and_never_under_its_floor() {
        use std::time::Duration;
        let whole = (576u64 << 20, Duration::from_millis(750));
        assert_eq!(scaled(whole.0, whole.1, 1.0), whole);
        assert_eq!(
            scaled(whole.0, whole.1, 0.5),
            (288 << 20, Duration::from_millis(375))
        );
        assert_eq!(
            scaled(whole.0, whole.1, FLOOR),
            (36 << 20, Duration::from_micros(46_875))
        );
        // A budget that is small to begin with is not made bigger, nor a span longer.
        assert_eq!(
            scaled(8 << 20, Duration::from_millis(10), 0.1),
            (8 << 20, Duration::from_millis(10))
        );
        assert_eq!(
            scaled(100 << 20, Duration::from_millis(40), 0.1),
            (16 << 20, Duration::from_millis(15))
        );
    }

    #[test]
    fn the_share_follows_the_frame_times_from_the_first_pass_of_each_frame() {
        // (The target is not set in the tests' environment: the shared state is moved by `step` alone above, and
        // here only that a pass with no target leaves it be.)
        assert_eq!(share(10, 1_000), 1.0);
        assert_eq!(share(11, 1_300), 1.0);
        assert_eq!(f64::from_bits(SHARE.load(Relaxed)), 1.0);
    }
}

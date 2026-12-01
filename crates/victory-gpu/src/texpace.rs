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
//!
//! `VICTORY_TEX_PACE=<MB>` (CUT10; off; `1` is 96 MB) is the other half, the one aimed at the long frames of the opening
//! cutscene (a scene entry brings 190 to 1,100 MB of textures in one or two frames): the feedback above only reacts after
//! a slow frame, a cap does not. With it a frame's texture work (the passes of the frame together) is held to that many
//! MB and to 5/6 of a millisecond for each of them (96 MB: 80 ms), whatever the catch-up would have taken; the slots it
//! does not reach stay due, in the order the pass serves them (on screen first: `VICTORY_TEX_ONSCREEN`,
//! `VICTORY_ROOM_PRIO`), and the next frame goes on. The first-picture rule ([`tail_rule`]): while a backlog is due or
//! half of the frame's budget is spent, a texture the card holds nothing of yet is given its smallest levels first (up to
//! `VICTORY_TEX_PACE_TAIL` MiB, 8 unless set, 0 turns the rule off) and its finer levels in the next frame. Counters:
//! [`line`]. It trades the time to the final textures for the length of the longest frames.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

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

// ---------------------------------------------------------------------------------------------------------------------
// VICTORY_TEX_PACE (CUT10): a cap on a frame's texture work, the first picture first, and the counters.
// ---------------------------------------------------------------------------------------------------------------------

/// The cap `VICTORY_TEX_PACE=1` means, in MB a frame.
const DEFAULT_CAP_MB: u64 = 96;
/// The MiB of smallest levels a texture the card holds nothing of is given first (`VICTORY_TEX_PACE_TAIL`).
const DEFAULT_TAIL_MB: u64 = 8;
/// Slots due at which the texture pass is in its catch-up (`draw.rs`: three times the bytes and the time).
const BACKLOG_DUE: usize = 1024;
/// The most slots whose age the left-over bookkeeping follows.
const MAX_TRACKED: usize = 8192;

/// The cap in MB a frame (0: none): `1` is [`DEFAULT_CAP_MB`], anything else 16 to 2048.
fn parse_cap(text: Option<&str>) -> u64 {
    match text.and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(1) => DEFAULT_CAP_MB,
        Some(mb) => mb.clamp(16, 2048),
    }
}

/// The MiB of the first picture (0: the rule is off); unset or `1` is [`DEFAULT_TAIL_MB`].
fn parse_tail(text: Option<&str>) -> u64 {
    match text.and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(1) => DEFAULT_TAIL_MB,
        Some(mb) => mb.min(1024),
    }
}

/// The cap in MB a frame (`VICTORY_TEX_PACE`; live in the A/B: read at each pass).
pub(crate) fn cap_mb() -> u64 {
    crate::ab::live_value!("VICTORY_TEX_PACE", u64, parse_cap)
}

/// Whether the cap is on.
pub(crate) fn on() -> bool {
    cap_mb() != 0
}

fn tail_mb() -> u64 {
    crate::ab::live_value!("VICTORY_TEX_PACE_TAIL", u64, parse_tail)
}

/// The milliseconds a frame's passes may take together under a cap of `mb`: 5/6 of a millisecond for each MB, 20 to 400.
pub(crate) fn span_ms_for(mb: u64) -> u64 {
    (mb * 5 / 6).clamp(20, 400)
}

/// A pass's bytes and span under the cap of `mb`, when the passes before it in the frame took `spent` of the time. The bytes
/// are what the frame may have in all (the pass compares them with what the frame has spent), the span what is left of the
/// frame's time, never under 5 ms (a pass that begins late in the frame still moves what is first in the line).
pub(crate) fn capped_by(mb: u64, bytes: u64, span: Duration, spent: Duration) -> (u64, Duration) {
    let limit = Duration::from_millis(span_ms_for(mb));
    let left = limit.saturating_sub(spent).max(Duration::from_millis(5));
    (bytes.min(mb << 20), span.min(left))
}

/// [`capped_by`] with the cap of the switch (nothing changes with none).
pub(crate) fn capped(bytes: u64, span: Duration, frame: u64) -> (u64, Duration) {
    match cap_mb() {
        0 => (bytes, span),
        mb => capped_by(mb, bytes, span, frame_spent(frame)),
    }
}

/// The first-picture rule: how many bytes of smallest levels a texture the card holds nothing of is given first, or `None`
/// (the rule does not act). It acts while a backlog is due (`due`: the slots that need an upload, not the ones that only
/// wait to be looked at: those are thousands in steady play) or half of what the frame may spend is spent: a texture that
/// would fit whole in a quiet frame is uploaded whole.
pub(crate) fn tail_rule(due: usize, spent: u64, at_most: u64, tail: u64) -> Option<u64> {
    if tail == 0 {
        return None;
    }
    (due >= BACKLOG_DUE || spent.saturating_mul(2) >= at_most).then_some(tail)
}

/// [`tail_rule`] with the switches (`None` while the cap is off).
pub(crate) fn tail_wanted(due: usize, spent: u64, at_most: u64) -> Option<u64> {
    if !on() {
        return None;
    }
    tail_rule(due, spent, at_most, tail_mb() << 20)
}

/// Frames and milliseconds after which a slot the passes keep leaving due is put ahead of the others and given its whole
/// upload (no first-picture cut).
const AGED_FRAMES: u64 = 60;
const AGED_MS: u64 = 2_000;

/// Whether a slot left since `(frame, ms)` has waited long enough at `now` to be promoted.
pub(crate) fn is_aged(since: (u64, u64), frame: u64, now_ms: u64) -> bool {
    frame.saturating_sub(since.0) >= AGED_FRAMES || now_ms.saturating_sub(since.1) >= AGED_MS
}

/// Stable order of `due` for a pass under the cap: what is on screen first (as `texprio::order` left it), then the slots
/// that have been left due for long, then the rest. Returns the slots promoted for their age.
pub(crate) fn promote(
    due: &mut [(u32, u64)],
    onscreen: &std::collections::HashSet<u32>,
    aged: impl Fn(u32) -> bool,
) -> std::collections::HashSet<u32> {
    let old: std::collections::HashSet<u32> =
        due.iter().map(|&(slot, _)| slot).filter(|&slot| !onscreen.contains(&slot) && aged(slot)).collect();
    if !old.is_empty() {
        due.sort_by_key(|&(slot, _)| if onscreen.contains(&slot) { 0u8 } else if old.contains(&slot) { 1 } else { 2 });
    }
    old
}

/// Whether slot `slot` has been left due for [`AGED_FRAMES`] frames or [`AGED_MS`] ms (by the tracker of the passes that
/// left it).
pub(crate) fn aged_now(slot: u32, frame: u64, now_ms: u64) -> bool {
    let guard = LEFT.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().and_then(|l| l.since.get(&slot).copied()).is_some_and(|since| is_aged(since, frame, now_ms))
}

/// Counters, never reset (the lines take the difference from the last they gave).
const PASS_US: usize = 0;
const PASSES: usize = 1;
const BYTES: usize = 2;
const SLOTS: usize = 3;
const CUT: usize = 4;
const TAIL_FIRST: usize = 5;
const TAIL_LEFT: usize = 6;
const LEFT_SLOTS: usize = 7;
const LEFT_BYTES: usize = 8;
const COUNTERS: usize = 9;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
/// The slots the last pass that did not reach them left due, how long the oldest has waited (frames, ms), and the oldest
/// frames of the window.
static LEFT_NOW: AtomicU64 = AtomicU64::new(0);
static OLDEST_FRAMES: AtomicU64 = AtomicU64::new(0);
static OLDEST_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static OLDEST_WINDOW: AtomicU64 = AtomicU64::new(0);

/// The frame whose passes the ledger holds, and the microseconds they took.
static LEDGER_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static LEDGER_US: AtomicU64 = AtomicU64::new(0);

/// What the passes of `frame` took until now.
pub(crate) fn frame_spent(frame: u64) -> Duration {
    if LEDGER_FRAME.load(Relaxed) == frame {
        Duration::from_micros(LEDGER_US.load(Relaxed))
    } else {
        Duration::ZERO
    }
}

/// A pass of `frame` is over: it took `took`, uploaded `bytes` in `slots` slots, and did not reach all it was given if
/// `served` is false.
pub(crate) fn note_pass(frame: u64, took: Duration, bytes: u64, slots: u64, served: bool) {
    let us = took.as_micros() as u64;
    if LEDGER_FRAME.swap(frame, Relaxed) == frame {
        LEDGER_US.fetch_add(us, Relaxed);
    } else {
        LEDGER_US.store(us, Relaxed);
    }
    COUNT[PASS_US].fetch_add(us, Relaxed);
    COUNT[PASSES].fetch_add(1, Relaxed);
    COUNT[BYTES].fetch_add(bytes, Relaxed);
    COUNT[SLOTS].fetch_add(slots, Relaxed);
    if !served {
        COUNT[CUT].fetch_add(1, Relaxed);
    }
}

/// A texture was given its smallest levels first, leaving `left` bytes of finer ones for later frames.
pub(crate) fn note_tail(left: u64) {
    COUNT[TAIL_FIRST].fetch_add(1, Relaxed);
    COUNT[TAIL_LEFT].fetch_add(left, Relaxed);
}

/// The totals since the start: (microseconds in passes, bytes uploaded, slots uploaded).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn totals() -> (u64, u64, u64) {
    (
        COUNT[PASS_US].load(Relaxed),
        COUNT[BYTES].load(Relaxed),
        COUNT[SLOTS].load(Relaxed),
    )
}

/// What a pass left due: when each slot was first left, so that how long the oldest has waited can be said.
#[derive(Default)]
pub(crate) struct Left {
    since: HashMap<u32, (u64, u64)>,
}

impl Left {
    /// The pass at `frame` / `now_ms` left `slots` (the first [`MAX_TRACKED`] of them are followed): a slot that was left
    /// before keeps the frame and the time it was first left at; one not left now is forgotten. Returns how many frames
    /// and how many milliseconds the oldest left slot has waited.
    pub(crate) fn update(
        &mut self,
        frame: u64,
        now_ms: u64,
        slots: impl Iterator<Item = u32>,
    ) -> (u64, u64) {
        let mut next = HashMap::with_capacity(self.since.len().clamp(64, MAX_TRACKED));
        for slot in slots.take(MAX_TRACKED) {
            let at = self.since.get(&slot).copied().unwrap_or((frame, now_ms));
            next.insert(slot, at);
        }
        self.since = next;
        let (mut frames, mut ms) = (0u64, 0u64);
        for &(f, m) in self.since.values() {
            frames = frames.max(frame.saturating_sub(f));
            ms = ms.max(now_ms.saturating_sub(m));
        }
        (frames, ms)
    }
}

static LEFT: Mutex<Option<Left>> = Mutex::new(None);

/// A pass at `frame` ended with `left` still due (empty: it reached all of them); `mean` is the mean bytes of the slots it
/// uploaded, which is what the left ones are taken to need (an estimate). Only with the cap on.
pub(crate) fn note_left(frame: u64, now_ms: u64, left: &[(u32, u64)], mean: u64) {
    // (Nothing left now and nothing before: no map to rebuild.)
    if left.is_empty() && LEFT_NOW.load(Relaxed) == 0 {
        return;
    }
    let mut guard = LEFT.lock().unwrap_or_else(|e| e.into_inner());
    let tracker = guard.get_or_insert_with(Left::default);
    let (frames, ms) = tracker.update(frame, now_ms, left.iter().map(|&(slot, _)| slot));
    drop(guard);
    LEFT_NOW.store(left.len() as u64, Relaxed);
    OLDEST_FRAMES.store(frames, Relaxed);
    OLDEST_MS.store(ms, Relaxed);
    #[cfg(feature = "diagnostics")]
    OLDEST_WINDOW.fetch_max(frames, Relaxed);
    COUNT[LEFT_SLOTS].fetch_add(left.len() as u64, Relaxed);
    COUNT[LEFT_BYTES].fetch_add(left.len() as u64 * mean, Relaxed);
}

/// Slots left due by the last pass, and how long the oldest has waited (frames, ms).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn left_now() -> (u64, u64, u64) {
    (
        LEFT_NOW.load(Relaxed),
        OLDEST_FRAMES.load(Relaxed),
        OLDEST_MS.load(Relaxed),
    )
}

/// The line of the frame-rate meter (diagnostics): what the texture pass did per frame, with or without the cap, and what it
/// left for later.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static PREV: Mutex<[u64; COUNTERS]> = Mutex::new([0; COUNTERS]);
    let now: [u64; COUNTERS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let d: [f64; COUNTERS] = std::array::from_fn(|i| now[i].saturating_sub(prev[i]) as f64);
    *prev = now;
    drop(prev);
    if d[PASSES] == 0.0 {
        return;
    }
    let mb = |bytes: f64| bytes / (1u64 << 20) as f64;
    let cap = cap_mb();
    let (left, age_frames, age_ms) = left_now();
    tracing::info!(
        "texture pass per frame (VICTORY_TEX_PACE {}; first picture {} MiB; VICTORY_TEXTURE_PACE_MS {}): {:.1} ms and {:.1} MB uploaded in {:.2} passes \
         ({:.1} slots); {:.2} passes ended before the due slots did; at the last of them {left} slots stood left due, the oldest for \
         {age_frames} frames / {age_ms} ms (the oldest of the window {} frames); left due per frame {:.0} slots, about {:.1} MB (estimate: \
         slots x the mean upload); first-picture cuts {:.2} a frame, leaving {:.1} MB of finer levels for the next frames",
        if cap == 0 {
            "off".to_string()
        } else {
            format!("{cap} MB, {} ms", span_ms_for(cap))
        },
        tail_mb(),
        target_ms(),
        d[PASS_US] / 1e3 / frames,
        mb(d[BYTES]) / frames,
        d[PASSES] / frames,
        d[SLOTS] / frames,
        d[CUT] / frames,
        OLDEST_WINDOW.swap(0, Relaxed),
        d[LEFT_SLOTS] / frames,
        mb(d[LEFT_BYTES]) / frames,
        d[TAIL_FIRST] / frames,
        mb(d[TAIL_LEFT]) / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_and_the_tail_parse_as_documented() {
        assert_eq!(parse_cap(None), 0);
        assert_eq!(parse_cap(Some("0")), 0);
        assert_eq!(parse_cap(Some("soon")), 0);
        assert_eq!(parse_cap(Some("1")), 96);
        assert_eq!(parse_cap(Some(" 64 ")), 64);
        assert_eq!(parse_cap(Some("3")), 16);
        assert_eq!(parse_cap(Some("99999")), 2048);
        assert_eq!(parse_tail(None), 8);
        assert_eq!(parse_tail(Some("1")), 8);
        assert_eq!(parse_tail(Some("0")), 0);
        assert_eq!(parse_tail(Some("4")), 4);
        assert_eq!(parse_tail(Some("x")), 8);
    }

    #[test]
    fn a_pass_under_the_cap_has_the_caps_bytes_and_what_is_left_of_the_frames_time() {
        let catchup = (576u64 << 20, Duration::from_millis(750));
        // 96 MB: 80 ms for the frame.
        assert_eq!(span_ms_for(96), 80);
        assert_eq!(span_ms_for(16), 20);
        assert_eq!(span_ms_for(2048), 400);
        let (b, s) = capped_by(96, catchup.0, catchup.1, Duration::ZERO);
        assert_eq!((b, s), (96 << 20, Duration::from_millis(80)));
        // A second pass in the frame has what the first left, and never under 5 ms.
        let (_, s) = capped_by(96, catchup.0, catchup.1, Duration::from_millis(60));
        assert_eq!(s, Duration::from_millis(20));
        let (_, s) = capped_by(96, catchup.0, catchup.1, Duration::from_millis(500));
        assert_eq!(s, Duration::from_millis(5));
        // A budget under the cap is not made bigger, nor a span longer.
        let (b, s) = capped_by(96, 8 << 20, Duration::from_millis(10), Duration::ZERO);
        assert_eq!((b, s), (8 << 20, Duration::from_millis(10)));
    }

    #[test]
    fn the_ledger_holds_the_passes_of_one_frame() {
        // (Frames far from the other tests' own.)
        note_pass(9_000_001, Duration::from_millis(30), 10 << 20, 12, true);
        note_pass(9_000_001, Duration::from_millis(25), 5 << 20, 3, false);
        assert_eq!(frame_spent(9_000_001), Duration::from_millis(55));
        assert_eq!(frame_spent(9_000_002), Duration::ZERO);
        note_pass(9_000_002, Duration::from_millis(7), 0, 0, true);
        assert_eq!(frame_spent(9_000_001), Duration::ZERO);
        assert_eq!(frame_spent(9_000_002), Duration::from_millis(7));
    }

    #[test]
    fn the_first_picture_acts_in_a_backlog_or_when_half_the_budget_is_gone() {
        let tail = 8 << 20;
        assert_eq!(tail_rule(5000, 0, 96 << 20, tail), Some(tail));
        assert_eq!(tail_rule(1024, 0, 96 << 20, tail), Some(tail));
        assert_eq!(tail_rule(1023, 0, 96 << 20, tail), None);
        assert_eq!(tail_rule(10, 47 << 20, 96 << 20, tail), None);
        assert_eq!(tail_rule(10, 48 << 20, 96 << 20, tail), Some(tail));
        assert_eq!(tail_rule(5000, 0, 96 << 20, 0), None);
    }

    #[test]
    fn a_slot_left_for_long_goes_ahead_of_the_rest_but_behind_what_is_on_screen() {
        assert!(!is_aged((100, 10_000), 159, 11_999));
        assert!(is_aged((100, 10_000), 160, 10_001));
        assert!(is_aged((100, 10_000), 101, 12_000));
        let mut due = vec![(1u32, 10u64), (2, 20), (3, 30), (4, 40), (5, 50)];
        let onscreen: std::collections::HashSet<u32> = [3u32].into_iter().collect();
        let old = promote(&mut due, &onscreen, |slot| slot == 5 || slot == 2 || slot == 3);
        // 3 is on screen (first, not counted as aged), then the aged 2 and 5 in their order, then 1 and 4.
        let order: Vec<u32> = due.iter().map(|d| d.0).collect();
        assert_eq!(order, [3, 2, 5, 1, 4]);
        assert_eq!(old, [2u32, 5].into_iter().collect());
        // Nothing aged: the order is not touched.
        let mut same = vec![(1u32, 1u64), (2, 2)];
        assert!(promote(&mut same, &onscreen, |_| false).is_empty());
        assert_eq!(same, [(1, 1), (2, 2)]);
    }

    #[test]
    fn the_oldest_left_slot_keeps_the_frame_it_was_first_left_at() {
        let mut left = Left::default();
        assert_eq!(left.update(100, 10_000, [1u32, 2, 3].into_iter()), (0, 0));
        // 2 and 3 stay, 1 is served, 4 is new.
        assert_eq!(left.update(103, 10_450, [2u32, 3, 4].into_iter()), (3, 450));
        // 2 is served: the oldest is 3.
        assert_eq!(left.update(104, 10_600, [3u32, 4].into_iter()), (4, 600));
        // Only the new one is left.
        assert_eq!(left.update(105, 10_700, [4u32].into_iter()), (2, 250));
        // Nothing left: nothing waits.
        assert_eq!(left.update(106, 10_800, std::iter::empty()), (0, 0));
        // A slot that went and came back is a new one.
        assert_eq!(left.update(200, 20_000, [3u32].into_iter()), (0, 0));
    }

    #[test]
    fn the_follow_of_left_slots_is_bounded() {
        let mut left = Left::default();
        left.update(1, 1, 0..(MAX_TRACKED as u32 * 2));
        assert_eq!(left.since.len(), MAX_TRACKED);
    }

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

//! A calibration lever for the title's own exposure (EXPO4).
//!
//! The title's exposure pass (`PS_CalculateExposure`, one pixel) works out the exposure value `EV` of the frame
//! from the scene's average luminance and keeps it between two limits it reads from its constants: dword 264 is the
//! lowest, dword 265 the highest. In every frame ever captured in the cell (EXPO1, EXPO2-X1) both read -5.5, so the
//! picture's exposure is the constant 2^-5.5 whatever the scene. The console's picture is brighter than ours in the
//! surfaces the sun lights, which the ambient gain (`VICTORY_AMBIENT_GAIN`) cannot reach (the title's own light wins
//! there), and an exposure that is a constant is the one lever that lifts them.
//!
//! `VICTORY_EXPOSURE_BIAS=<EV>` (from -4 to 4; unset or 0: the title's own) adds that many stops to both limits in the
//! title's constants right before the pass draws, so a pinned exposure moves by exactly that and an exposure that is
//! not pinned (outdoors, if the limits there differ) keeps its range and moves with it. It is live in the A/B
//! (`VICTORY_AB=12,VICTORY_EXPOSURE_BIAS=0.35`: A is the title's, B the bias). It changes nothing else.
//!
//! The constants are title memory the title may or may not write again before the next frame, so the lever keeps what
//! it wrote and where, and never adds to its own result: a limit that still holds what was written is taken back to
//! the title's value first, one the title wrote since is the title's.

use std::sync::Mutex;

/// The program's name, as its container has it.
pub(crate) fn program(container: &[u8]) -> bool {
    const NAME: &[u8] = b"PS_CalculateExposure";
    container.windows(NAME.len()).any(|w| w == NAME)
}

/// `VICTORY_EXPOSURE_BIAS`: a number of stops from -4 to 4; anything else (or unset) is none.
pub(crate) fn parse(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok())
        .filter(|v: &f32| v.is_finite() && (-4.0..=4.0).contains(v))
        .unwrap_or(0.0)
}

/// The bias now, or `None` for the title's own (live in the A/B: read at each draw of the program).
pub(crate) fn bias() -> Option<f32> {
    let value = crate::ab::live_value!("VICTORY_EXPOSURE_BIAS", f32, parse);
    (value != 0.0).then_some(value)
}

/// Dwords of the program's constants that hold the key (the middle grey the exposure aims at, 0.18 in every capture) and
/// the lowest and the highest exposure value.
const KEY_DWORD: usize = 256;
const MIN_DWORD: usize = 264;
const MAX_DWORD: usize = 265;
/// Bytes the constants must have for both.
pub(crate) const NEEDS: u32 = 4 * (MAX_DWORD as u32 + 1);
/// The keys the lever believes are this pass's (a buffer of the same size with other numbers is not).
const KEYS: std::ops::RangeInclusive<f32> = 0.001..=16.0;
/// The exposure values the title's limits may hold for the lever to touch them (any other layout is not this pass's).
const SANE: std::ops::RangeInclusive<f32> = -12.0..=12.0;

/// What the lever wrote at an address: the title's two limits (as bits), and the two it put there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Written {
    address: u64,
    title: [u32; 2],
    ours: [u32; 2],
}

/// The places the lever has written, most recent last; the title's constants move between a few buffers at most.
const REMEMBERED: usize = 64;

/// The two limits the lever is to write for the limits `now` at `address`, given what it wrote before; `None` if the
/// pair is not what this pass's limits look like (not finite, outside the sane range, lowest above highest).
fn limits(memory: &mut Vec<Written>, address: u64, now: [u32; 2], bias: f32) -> Option<[u32; 2]> {
    let at = memory.iter().position(|w| w.address == address);
    // What the title has there: our own result is taken back to the title's value.
    let title = match at.map(|i| memory[i]) {
        Some(w) if w.ours == now => w.title,
        _ => now,
    };
    let [low, high] = title.map(f32::from_bits);
    if !(low.is_finite()
        && high.is_finite()
        && SANE.contains(&low)
        && SANE.contains(&high)
        && low <= high)
    {
        return None;
    }
    let ours = [(low + bias).to_bits(), (high + bias).to_bits()];
    let written = Written {
        address,
        title,
        ours,
    };
    match at {
        Some(i) => memory[i] = written,
        None => {
            if memory.len() == REMEMBERED {
                memory.remove(0);
            }
            memory.push(written);
        }
    }
    Some(ours)
}

static MEMORY: Mutex<Vec<Written>> = Mutex::new(Vec::new());

/// Moves both limits of the constants at `address` by `bias` stops from the title's own values; whether it did. The
/// constants are title memory at least [`NEEDS`] bytes long that the title may unmap at any moment: a page that is
/// gone is a lever that does nothing (`crate::rawread`).
pub(crate) fn apply(address: u64, bias: f32) -> bool {
    use crate::rawread::{self, Site};
    const _: () = assert!(MAX_DWORD == MIN_DWORD + 1 && MIN_DWORD > KEY_DWORD);
    // The key to the highest limit, in one read.
    let Some(words) = rawread::read_array::<u32>(
        Site::Exposure,
        address as usize + 4 * KEY_DWORD,
        MAX_DWORD - KEY_DWORD + 1,
    ) else {
        return false;
    };
    let key = f32::from_bits(words[0]);
    let now = [words[MIN_DWORD - KEY_DWORD], words[MAX_DWORD - KEY_DWORD]];
    if !KEYS.contains(&key) {
        return false;
    }
    let mut memory = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ours) = limits(&mut memory, address, now, bias) else {
        return false;
    };
    drop(memory);
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&ours[0].to_le_bytes());
    bytes[4..].copy_from_slice(&ours[1].to_le_bytes());
    rawread::write(Site::Exposure, address as usize + 4 * MIN_DWORD, &bytes)
}

/// `VICTORY_EXPOSURE_RATE=<factor>|auto` (EXPO5): a number from 0.25 to 16 that multiplies the step of the title's
/// exposure adaptation, or `auto`; anything else (or unset, or 1) is the title's own.
///
/// The pass moves its history a fraction of the way to the target each frame, the fraction is the step the title writes
/// in dword 233 (its frame time, at most 1/15 s) times its gain (dword 236): 4.3 % a frame at the cap. The title's
/// own frames are 33 ms on the console, 100 to 1,500 ms in the opening cutscene, so a cut from a dark room to daylight
/// that the console adapts in about 4 s of its own time takes 60 or more of our frames: 6 to 90 s of the screen.
/// With the factor the same adaptation takes that many times fewer frames. `auto` is the factor that makes the
/// adaptation take the console's time on the screen whatever the frame rate: the real time since the pass last drew
/// over the title's step, from 1 to 16, and only while the title's step is at its cap (below the cap the title's own
/// step already is the frame time and the adaptation is the console's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Rate {
    Fixed(f32),
    Auto,
}

pub(crate) fn parse_rate(text: Option<&str>) -> Option<Rate> {
    let text = text?.trim();
    if text.eq_ignore_ascii_case("auto") {
        return Some(Rate::Auto);
    }
    text.parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && (0.25..=16.0).contains(v) && *v != 1.0)
        .map(Rate::Fixed)
}

/// The rate now, or `None` for the title's own.
pub(crate) fn rate() -> Option<Rate> {
    static RATE: std::sync::OnceLock<Option<Rate>> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| parse_rate(std::env::var("VICTORY_EXPOSURE_RATE").ok().as_deref()))
}

/// The title's time step at its ceiling (fps1.md: the step is the measured frame between 1/30 and 1/15 s).
const STEP_CAP: f32 = 1.0 / 15.0;
/// Most the automatic factor goes to (the adaptation's fraction a frame is then 16 x 4.3 % = 69 %).
const AUTO_MAX: f32 = 16.0;

/// The automatic factor for a title's step and the real seconds since the pass last drew: 1 below the cap (and for no
/// real time), else the real time over the step from 1 to [`AUTO_MAX`].
pub(crate) fn auto_factor(step: f32, wall_s: f32) -> f32 {
    if !(step >= STEP_CAP * 0.98) || !wall_s.is_finite() {
        return 1.0;
    }
    (wall_s / step).clamp(1.0, AUTO_MAX)
}

/// The real time since the pass last drew, in seconds: 0 for the first draw and after a pause of 5 s or more (a
/// load, a menu: no frame time to speak of).
fn wall_since_last() -> f32 {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let wall = last.map_or(0.0, |t| now.duration_since(t).as_secs_f32());
    *last = Some(now);
    if wall >= 5.0 { 0.0 } else { wall }
}

/// The dword of the step.
const RATE_DWORD: usize = 233;
/// The steps the lever believes are an adaptation's (a frame time in seconds).
const STEPS: std::ops::RangeInclusive<f32> = 0.001..=0.5;
/// Bytes the constants must have for the rate.
pub(crate) const RATE_NEEDS: u32 = NEEDS;

/// What the lever wrote at an address: the title's step (as bits) and the one it put there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stepped {
    address: u64,
    title: u32,
    ours: u32,
}

/// The step to write for the step `now` at `address` and the rate (`wall_s` is the real time since the last draw, for
/// `auto`), given what was written before (the title's
/// constants may not be written again before the next draw, and the lever never multiplies its own result); `None` if
/// `now` is not a step of an adaptation.
fn stepped(
    memory: &mut Vec<Stepped>,
    address: u64,
    now: u32,
    rate: Rate,
    wall_s: f32,
) -> Option<u32> {
    let at = memory.iter().position(|w| w.address == address);
    let title = match at.map(|i| memory[i]) {
        Some(w) if w.ours == now => w.title,
        _ => now,
    };
    let step = f32::from_bits(title);
    if !STEPS.contains(&step) {
        return None;
    }
    let factor = match rate {
        Rate::Fixed(factor) => factor,
        Rate::Auto => auto_factor(step, wall_s),
    };
    let ours = (step * factor).to_bits();
    let written = Stepped {
        address,
        title,
        ours,
    };
    match at {
        Some(i) => memory[i] = written,
        None => {
            if memory.len() == REMEMBERED {
                memory.remove(0);
            }
            memory.push(written);
        }
    }
    Some(ours)
}

static STEPPED: Mutex<Vec<Stepped>> = Mutex::new(Vec::new());

/// Multiplies the step of the adaptation in the constants at `address` by the rate's factor; whether it did (the constants are
/// this pass's when their key is one). Title memory of at least [`RATE_NEEDS`] bytes that the title may unmap at any
/// moment: a page that is gone is a lever that does nothing (`crate::rawread`).
pub(crate) fn scale_rate(address: u64, rate: Rate) -> bool {
    use crate::rawread::{self, Site};
    let at = |dword: usize| address as usize + 4 * dword;
    let (Some(key), Some(now)) = (
        rawread::read_u32(Site::ExposureRate, at(KEY_DWORD)),
        rawread::read_u32(Site::ExposureRate, at(RATE_DWORD)),
    ) else {
        return false;
    };
    if !KEYS.contains(&f32::from_bits(key)) {
        return false;
    }
    let wall_s = if rate == Rate::Auto {
        wall_since_last()
    } else {
        0.0
    };
    let mut memory = STEPPED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ours) = stepped(&mut memory, address, now, rate, wall_s) else {
        return false;
    };
    drop(memory);
    rawread::write(Site::ExposureRate, at(RATE_DWORD), &ours.to_le_bytes())
}

/// The passes of the title's exposure chain that write its 1x1 exposure history, by the names their containers carry
/// (`PS_CalculateExposure` adapts the history towards the target; `PS_SetExposurePrevious` and `PS_ResetExposure` write
/// it at once, the first from the current luminance, the second the constant -1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    Calculate,
    SetPrevious,
    Reset,
}

/// Which pass of the chain the container is, if any.
pub(crate) fn pass(container: &[u8]) -> Option<Pass> {
    const NAMES: [(&[u8], Pass); 3] = [
        (b"PS_CalculateExposure", Pass::Calculate),
        (b"PS_SetExposurePrevious", Pass::SetPrevious),
        (b"PS_ResetExposure", Pass::Reset),
    ];
    NAMES
        .iter()
        .find(|(name, _)| container.windows(name.len()).any(|w| w == *name))
        .map(|&(_, pass)| pass)
}

/// `VICTORY_EXPOSURE_TRACE=1` (EXPO5): a line in the log for each draw of the passes above, with the constants that
/// decide the exposure (the adaptation rates, the key, the mode, the limits, the flags), so a cutscene's exposure series
/// can be read from the log next to the 1x1 and 5x1 targets the title reads back (`VICTORY_WALLS_TRACE=1`).
pub(crate) fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXPOSURE_TRACE").is_some_and(|v| v == "1"))
}

/// The dwords the trace reads: the adaptation (233 the step, 234 and 235 the least and most a step moves, 236 the
/// gain, 237 the distance within which the history jumps to the target), 256 the key, 260 the mode, 264 and 265 the
/// limits, 266 and 267 the bias and the gain of the limits' reach, 322 and 325 flags and 336 to 339 counters (the
/// last four are not understood: they are read to see whether they move at a cut).
const TRACED: [usize; 17] = [
    233, 234, 235, 236, 237, 256, 260, 264, 265, 266, 267, 322, 325, 336, 337, 338, 339,
];
/// Bytes the constants must have for the trace.
pub(crate) const TRACE_NEEDS: u32 = 4 * (339 + 1);

/// The traced dwords of the constants at `address` (title memory of at least [`TRACE_NEEDS`] bytes); `None` if a
/// page of them is gone.
pub(crate) fn traced(address: u64) -> Option<[u32; TRACED.len()]> {
    use crate::rawread::{self, Site};
    let mut words = [0u32; TRACED.len()];
    for (word, &i) in words.iter_mut().zip(&TRACED) {
        *word = rawread::read_u32(Site::ExposureTrace, address as usize + 4 * i)?;
    }
    Some(words)
}

/// The dwords as `index=value`, a number as a float and a pattern no float of an exposure's constants would be
/// (a counter, a flag) as `#hex`.
pub(crate) fn describe(words: &[u32; TRACED.len()]) -> String {
    let mut out = String::new();
    for (&index, &bits) in TRACED.iter().zip(words) {
        let value = f32::from_bits(bits);
        if !out.is_empty() {
            out.push(' ');
        }
        if bits == 0 || (value.is_finite() && value.abs() >= 1e-6 && value.abs() < 1e7) {
            out.push_str(&format!("{index}={value}"));
        } else {
            out.push_str(&format!("{index}=#{bits:x}"));
        }
    }
    out
}

/// What the trace last wrote for a pass: its dwords, and the draws since.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Last {
    words: Option<[u32; TRACED.len()]>,
    quiet: u32,
}

/// Draws of an adapting pass the trace stays quiet for when its constants have not moved.
const QUIET_DRAWS: u32 = 15;

/// Whether the trace writes a line for `now`: the first draw, a change of any dword, and every sixteenth draw of the
/// same numbers (the passes that write the history at once are rare and always written, see [`always`]).
pub(crate) fn due(last: &mut Last, now: &[u32; TRACED.len()]) -> bool {
    if last.words == Some(*now) && last.quiet < QUIET_DRAWS {
        last.quiet += 1;
        return false;
    }
    last.words = Some(*now);
    last.quiet = 0;
    true
}

/// A pass whose every draw is written: the ones that set the history at once.
pub(crate) fn always(pass: Pass) -> bool {
    pass != Pass::Calculate
}

/// The trace state of `pass`.
pub(crate) fn last(pass: Pass) -> &'static Mutex<Last> {
    static LAST: [Mutex<Last>; 3] = [
        Mutex::new(Last {
            words: None,
            quiet: 0,
        }),
        Mutex::new(Last {
            words: None,
            quiet: 0,
        }),
        Mutex::new(Last {
            words: None,
            quiet: 0,
        }),
    ];
    &LAST[pass as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rate_is_a_factor_from_a_quarter_to_16_auto_or_the_titles_own() {
        assert_eq!(parse_rate(None), None);
        assert_eq!(parse_rate(Some("4")), Some(Rate::Fixed(4.0)));
        assert_eq!(parse_rate(Some(" 0.25 ")), Some(Rate::Fixed(0.25)));
        assert_eq!(parse_rate(Some("16")), Some(Rate::Fixed(16.0)));
        assert_eq!(parse_rate(Some("auto")), Some(Rate::Auto));
        assert_eq!(parse_rate(Some(" AUTO ")), Some(Rate::Auto));
        for bad in [
            "1", "0", "0.2", "17", "-2", "inf", "NaN", "fast", "", "auto2",
        ] {
            assert_eq!(parse_rate(Some(bad)), None, "{bad}");
        }
    }

    #[test]
    fn the_step_is_scaled_from_the_titles_value_and_never_twice() {
        let mut memory = Vec::new();
        let step = 0.066_666_69f32;
        let fixed = Rate::Fixed;
        let first = stepped(&mut memory, 0x1000, step.to_bits(), fixed(4.0), 0.0).unwrap();
        assert_eq!(f32::from_bits(first), step * 4.0);
        // The title did not write again: what is there is the lever's own result, taken back to the title's value.
        let again = stepped(&mut memory, 0x1000, first, fixed(4.0), 0.0).unwrap();
        assert_eq!(again, first);
        // The title wrote a new step there since: it is the title's.
        let new = 0.033_333f32;
        let next = stepped(&mut memory, 0x1000, new.to_bits(), fixed(2.0), 0.0).unwrap();
        assert_eq!(f32::from_bits(next), new * 2.0);
        // Another address, and the factor changing.
        let other = stepped(&mut memory, 0x2000, step.to_bits(), fixed(0.5), 0.0).unwrap();
        assert_eq!(f32::from_bits(other), step * 0.5);
        assert_eq!(memory.len(), 2);
        // Numbers that are not an adaptation's step are left alone.
        for odd in [0.0f32, -0.05, 0.0001, 3.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                stepped(&mut memory, 0x3000, odd.to_bits(), fixed(4.0), 0.0),
                None,
                "{odd}"
            );
        }
        assert_eq!(
            stepped(&mut memory, 0x3000, 0xdead_beef, fixed(4.0), 0.0),
            None
        );
        assert_eq!(memory.len(), 2);
        // Automatic: the real time over the step at the cap, from the title's value each time.
        let auto = stepped(&mut memory, 0x4000, step.to_bits(), Rate::Auto, 0.5).unwrap();
        assert!((f32::from_bits(auto) - step * 7.5).abs() < 1e-6);
        let auto_again = stepped(&mut memory, 0x4000, auto, Rate::Auto, 0.25).unwrap();
        assert!((f32::from_bits(auto_again) - step * 3.75).abs() < 1e-6);
    }

    #[test]
    fn the_automatic_factor_acts_only_at_the_cap_and_from_1_to_16() {
        let cap = 1.0 / 15.0;
        // Below the cap the title's step is the frame time already.
        for (step, wall) in [
            (1.0 / 30.0, 1.0 / 30.0),
            (0.05, 0.05),
            (0.06, 0.5),
            (0.0, 1.0),
        ] {
            assert_eq!(auto_factor(step, wall), 1.0, "{step} {wall}");
        }
        // At the cap: the real time over the step, from 1 to 16.
        assert_eq!(auto_factor(cap, cap), 1.0);
        assert_eq!(auto_factor(cap, 0.01), 1.0);
        assert!((auto_factor(cap, 0.3) - 4.5).abs() < 1e-4);
        assert_eq!(auto_factor(cap, 1.5), 16.0);
        assert_eq!(auto_factor(cap, 100.0), 16.0);
        assert_eq!(auto_factor(cap, f32::NAN), 1.0);
        assert_eq!(auto_factor(cap, f32::INFINITY), 1.0);
    }

    /// Real seconds for the title's adaptation to come within half a stop of its target, from `start` stops away, when
    /// the frames take `frame_s` seconds: the title's step is the frame time clamped to 1/30..1/15 s, a frame moves
    /// the history `min(step x factor x 0.65, 1)` of the way (the pass's own formula with the captured gain).
    fn settle_seconds(frame_s: f32, auto: bool, start: f32) -> f32 {
        let (mut distance, mut wall) = (start, 0.0f32);
        while distance > 0.5 {
            let step = frame_s.clamp(1.0 / 30.0, STEP_CAP);
            let factor = if auto {
                auto_factor(step, frame_s)
            } else {
                1.0
            };
            distance *= 1.0 - (step * factor * 0.65).min(1.0);
            wall += frame_s;
            assert!(wall < 1000.0);
        }
        wall
    }

    #[test]
    fn the_automatic_rate_settles_in_the_consoles_wall_time_at_any_frame_rate() {
        // The console: 33 ms frames, the title's own step.
        let console = settle_seconds(1.0 / 30.0, false, 5.5);
        assert!((3.0..4.2).contains(&console), "{console}");
        // Ours today: frames of 100 to 1,500 ms, the step at its cap: 5 to 80 s.
        let slow = [0.1f32, 0.3, 0.5, 1.0, 1.5];
        let alone: Vec<f32> = slow
            .iter()
            .map(|&f| settle_seconds(f, false, 5.5))
            .collect();
        assert!(
            alone[0] > 4.5 && alone[1] > 13.0 && alone[4] > 70.0,
            "{alone:?}"
        );
        // Automatic: within a second of the console's, whatever the frame (the last frame can end late by itself).
        for &frame in &slow {
            let auto = settle_seconds(frame, true, 5.5);
            assert!(
                (console - 1.0..console + 0.6 + frame).contains(&auto),
                "frame {frame}: {auto} against the console's {console}"
            );
        }
        // Another start, 3 stops, the same.
        let console3 = settle_seconds(1.0 / 30.0, false, 3.0);
        for &frame in &slow {
            let auto = settle_seconds(frame, true, 3.0);
            assert!(
                (auto - console3).abs() < 1.0 + frame,
                "{frame}: {auto} against {console3}"
            );
        }
        // Below the cap nothing changes: faster frames than 15 fps adapt as the title does.
        for frame in [1.0 / 60.0, 1.0 / 30.0, 0.05, 0.065] {
            assert_eq!(
                settle_seconds(frame, true, 5.5),
                settle_seconds(frame, false, 5.5),
                "{frame}"
            );
        }
    }

    #[test]
    fn only_the_step_is_written_and_only_in_this_pass_constants() {
        let mut words = vec![7u32; 300];
        words[KEY_DWORD] = 0.18f32.to_bits();
        words[RATE_DWORD] = 0.066_666_69f32.to_bits();
        assert!(scale_rate(words.as_mut_ptr() as u64, Rate::Fixed(3.0)));
        for (i, w) in words.iter().enumerate() {
            let want = match i {
                RATE_DWORD => (0.066_666_69f32 * 3.0).to_bits(),
                KEY_DWORD => 0.18f32.to_bits(),
                _ => 7,
            };
            assert_eq!(*w, want, "dword {i}");
        }
        // No key: not the exposure's constants.
        let mut other = vec![7u32; 300];
        other[RATE_DWORD] = 0.05f32.to_bits();
        let before = other.clone();
        assert!(!scale_rate(other.as_mut_ptr() as u64, Rate::Fixed(3.0)));
        assert_eq!(other, before);
    }

    #[test]
    fn the_passes_of_the_chain_are_known_by_name() {
        assert_eq!(pass(b"xx PS_CalculateExposure xx"), Some(Pass::Calculate));
        assert_eq!(pass(b"PS_SetExposurePrevious"), Some(Pass::SetPrevious));
        assert_eq!(pass(b"..PS_ResetExposure.."), Some(Pass::Reset));
        assert_eq!(pass(b"PS_Exposure"), None);
        assert_eq!(pass(b""), None);
        // The lever's program is the one that adapts, and only it.
        assert!(program(b"PS_CalculateExposure"));
        assert!(!program(b"PS_SetExposurePrevious"));
        assert!(!program(b"PS_ResetExposure"));
    }

    #[test]
    fn the_trace_reads_only_its_dwords_and_describes_them() {
        let mut words = vec![0u32; 340];
        words[233] = 0.066_666_69f32.to_bits();
        words[256] = 0.18f32.to_bits();
        words[260] = 1;
        words[264] = (-5.5f32).to_bits();
        words[322] = 0x8000_0000;
        words[339] = 32;
        let read = traced(words.as_ptr() as u64).unwrap();
        assert_eq!(read.len(), 17);
        let text = describe(&read);
        assert!(text.starts_with("233=0.06666669 234=0 "), "{text}");
        assert!(text.contains(" 256=0.18 "), "{text}");
        assert!(text.contains(" 260=#1 "), "{text}");
        assert!(text.contains(" 264=-5.5 "), "{text}");
        assert!(text.contains(" 322=#80000000 "), "{text}");
        assert!(text.ends_with(" 339=#20"), "{text}");
    }

    #[test]
    fn an_adapting_pass_is_written_when_it_changes_and_now_and_then() {
        let mut last = Last::default();
        let a = [1u32; 17];
        let mut b = a;
        b[3] = 2;
        assert!(due(&mut last, &a), "the first draw");
        for _ in 0..QUIET_DRAWS {
            assert!(!due(&mut last, &a), "the same numbers");
        }
        assert!(due(&mut last, &a), "every sixteenth draw");
        assert!(!due(&mut last, &a));
        assert!(due(&mut last, &b), "any dword moved");
        assert!(due(&mut last, &a), "and back");
        assert!(always(Pass::SetPrevious) && always(Pass::Reset) && !always(Pass::Calculate));
        assert_eq!(last_slots(), 3);
    }

    /// `last` has a state for each pass (the index is the discriminant).
    fn last_slots() -> usize {
        [Pass::Calculate, Pass::SetPrevious, Pass::Reset]
            .iter()
            .map(|&p| last(p) as *const _)
            .collect::<std::collections::HashSet<_>>()
            .len()
    }

    fn bits(low: f32, high: f32) -> [u32; 2] {
        [low.to_bits(), high.to_bits()]
    }

    #[test]
    fn the_bias_is_from_minus_4_to_4_stops_or_the_titles_own() {
        assert_eq!(parse(None), 0.0);
        assert_eq!(parse(Some("0.35")), 0.35);
        assert_eq!(parse(Some(" -1 ")), -1.0);
        assert_eq!(parse(Some("4")), 4.0);
        assert_eq!(parse(Some("-4")), -4.0);
        for odd in ["", "4.5", "-5", "nan", "inf", "more", "0.5ev"] {
            assert_eq!(parse(Some(odd)), 0.0, "{odd:?}");
        }
    }

    #[test]
    fn the_program_is_found_by_its_name() {
        assert!(program(b"xx exposure:PS_CalculateExposure_00fae014 yy"));
        assert!(!program(b"PS_Composite"));
        assert!(!program(b""));
    }

    #[test]
    fn a_pinned_exposure_moves_by_the_bias() {
        let mut memory = Vec::new();
        let ours = limits(&mut memory, 0x1000, bits(-5.5, -5.5), 0.5).unwrap();
        assert_eq!(ours, bits(-5.0, -5.0));
    }

    #[test]
    fn a_range_keeps_its_width() {
        let mut memory = Vec::new();
        let ours = limits(&mut memory, 0x1000, bits(-6.0, -2.0), -0.5).unwrap();
        assert_eq!(ours, bits(-6.5, -2.5));
    }

    #[test]
    fn it_never_adds_to_its_own_result() {
        // The title does not write the constants again: every draw finds what the last one wrote.
        let mut memory = Vec::new();
        let mut now = bits(-5.5, -5.5);
        for _ in 0..5 {
            now = limits(&mut memory, 0x1000, now, 0.25).unwrap();
            assert_eq!(now, bits(-5.25, -5.25));
        }
        // The bias changes (the A/B's other arm), the title still does not write: from the title's value, not ours.
        now = limits(&mut memory, 0x1000, now, 0.0).unwrap();
        assert_eq!(now, bits(-5.5, -5.5));
        now = limits(&mut memory, 0x1000, now, -0.5).unwrap();
        assert_eq!(now, bits(-6.0, -6.0));
    }

    #[test]
    fn a_value_the_title_wrote_since_is_the_titles() {
        let mut memory = Vec::new();
        let first = limits(&mut memory, 0x1000, bits(-5.5, -5.5), 0.5).unwrap();
        assert_eq!(first, bits(-5.0, -5.0));
        // The title writes -4 and -4 (not what we left): that is the title's value now.
        let next = limits(&mut memory, 0x1000, bits(-4.0, -4.0), 0.5).unwrap();
        assert_eq!(next, bits(-3.5, -3.5));
    }

    #[test]
    fn places_are_remembered_apart_and_the_memory_is_bounded() {
        let mut memory = Vec::new();
        for i in 0..(REMEMBERED as u64 + 10) {
            limits(&mut memory, 0x1000 + i * 0x100, bits(-5.5, -5.5), 0.5).unwrap();
        }
        assert_eq!(memory.len(), REMEMBERED);
        // The oldest places were forgotten: their value reads as the title's own, never added to twice.
        let again = limits(&mut memory, 0x1000, bits(-5.0, -5.0), 0.5).unwrap();
        assert_eq!(again, bits(-4.5, -4.5));
    }

    #[test]
    fn constants_that_are_not_the_exposure_limits_are_left_alone() {
        let mut memory = Vec::new();
        for odd in [
            bits(f32::NAN, -5.0),
            bits(-5.0, f32::INFINITY),
            bits(-20.0, -5.0),
            bits(-5.0, 30.0),
            // lowest above highest
            bits(-2.0, -5.0),
            // not numbers of a pass's limits
            [0xdead_beef, 0xdead_beef],
        ] {
            assert_eq!(limits(&mut memory, 0x2000, odd, 1.0), None, "{odd:x?}");
        }
        assert!(memory.is_empty());
    }

    #[test]
    fn both_limits_are_written_and_nothing_else() {
        let mut words = vec![7u32; 300];
        words[KEY_DWORD] = 0.18f32.to_bits();
        words[MIN_DWORD] = (-5.5f32).to_bits();
        words[MAX_DWORD] = (-5.5f32).to_bits();
        let did = apply(words.as_mut_ptr() as u64, 1.0);
        assert!(did);
        for (i, w) in words.iter().enumerate() {
            let want = match i {
                MIN_DWORD | MAX_DWORD => (-4.5f32).to_bits(),
                KEY_DWORD => 0.18f32.to_bits(),
                _ => 7,
            };
            assert_eq!(*w, want, "dword {i}");
        }
        // A buffer with other numbers is not touched: no key, or a key and limits that are not an exposure's.
        let mut other = vec![7u32; 300];
        assert!(!apply(other.as_mut_ptr() as u64, 1.0));
        assert!(other.iter().all(|&w| w == 7));
        let mut keyed = other.clone();
        keyed[KEY_DWORD] = 0.18f32.to_bits();
        keyed[MIN_DWORD] = (-2.0f32).to_bits();
        keyed[MAX_DWORD] = (-5.0f32).to_bits();
        let before = keyed.clone();
        assert!(!apply(keyed.as_mut_ptr() as u64, 1.0));
        assert_eq!(keyed, before);
    }

    /// Title memory the title has let go of (a reserved placeholder; one page committed, the next gone): the levers do
    /// nothing, the trace has nothing, and none of them faults.
    #[test]
    fn the_levers_leave_a_placeholder_alone() {
        use crate::rawread::placeholder::{PAGE, Region};
        let placeholder = Region::reserved(2);
        assert!(!apply(placeholder.0 as u64, 1.0));
        assert!(!scale_rate(placeholder.0 as u64, Rate::Fixed(3.0)));
        assert!(traced(placeholder.0 as u64).is_none());
        // The constants lie across two pages: the key's is there, the limits' went since the check.
        let memory = Region::committed(2, 0);
        let address = memory.0 + PAGE - 4 * KEY_DWORD - 4;
        for (dword, value) in [(KEY_DWORD, 0.18f32), (MIN_DWORD, -5.5), (MAX_DWORD, -5.5)] {
            assert!(crate::rawread::write(
                crate::rawread::Site::Exposure,
                address + 4 * dword,
                &value.to_le_bytes()
            ));
        }
        assert!(apply(address as u64, 1.0), "all there: the lever acts");
        memory.decommit(1);
        let before = crate::rawread::counts(crate::rawread::Site::Exposure);
        assert!(
            !apply(address as u64, 1.0),
            "the limits' page is gone: nothing"
        );
        assert!(
            crate::rawread::counts(crate::rawread::Site::Exposure)[2] > before[2],
            "counted as a fault avoided"
        );
    }
}

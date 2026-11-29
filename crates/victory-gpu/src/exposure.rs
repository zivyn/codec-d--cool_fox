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

/// Moves both limits of the constants at `address` by `bias` stops from the title's own values; whether it did.
///
/// # Safety
/// `address` must be committed, writable title memory of at least [`NEEDS`] bytes.
pub(crate) unsafe fn apply(address: u64, bias: f32) -> bool {
    let words = address as *mut u32;
    // SAFETY: by the caller.
    let (key, now) = unsafe {
        (
            f32::from_bits(words.add(KEY_DWORD).read_unaligned()),
            [
                words.add(MIN_DWORD).read_unaligned(),
                words.add(MAX_DWORD).read_unaligned(),
            ],
        )
    };
    if !KEYS.contains(&key) {
        return false;
    }
    let mut memory = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ours) = limits(&mut memory, address, now, bias) else {
        return false;
    };
    drop(memory);
    // SAFETY: by the caller.
    unsafe {
        words.add(MIN_DWORD).write_unaligned(ours[0]);
        words.add(MAX_DWORD).write_unaligned(ours[1]);
    }
    true
}

/// `VICTORY_EXPOSURE_RATE=<factor>` (EXPO5): a number from 0.25 to 16 that multiplies the step of the title's
/// exposure adaptation; anything else (or unset, or 1) is the title's own.
///
/// The pass moves its history a fraction of the way to the target each frame, the fraction is the step the title writes
/// in dword 233 (its frame time, at most 1/15 s) times its gain (dword 236): 4.3 % a frame at the cap. The title's
/// own frames are 33 ms on the console, 100 to 1,500 ms in the opening cutscene, so a cut from a dark room to daylight
/// that the console adapts in about 4 s of its own time takes 60 or more of our frames: 6 to 90 s of the screen.
/// With the factor the same adaptation takes that many times fewer frames.
pub(crate) fn parse_rate(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok())
        .filter(|v: &f32| v.is_finite() && (0.25..=16.0).contains(v))
        .unwrap_or(1.0)
}

/// The factor now, or `None` for the title's own.
pub(crate) fn rate() -> Option<f32> {
    static FACTOR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let factor =
        *FACTOR.get_or_init(|| parse_rate(std::env::var("VICTORY_EXPOSURE_RATE").ok().as_deref()));
    (factor != 1.0).then_some(factor)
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

/// The step to write for the step `now` at `address` and the factor, given what was written before (the title's
/// constants may not be written again before the next draw, and the lever never multiplies its own result); `None` if
/// `now` is not a step of an adaptation.
fn stepped(memory: &mut Vec<Stepped>, address: u64, now: u32, factor: f32) -> Option<u32> {
    let at = memory.iter().position(|w| w.address == address);
    let title = match at.map(|i| memory[i]) {
        Some(w) if w.ours == now => w.title,
        _ => now,
    };
    let step = f32::from_bits(title);
    if !STEPS.contains(&step) {
        return None;
    }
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

/// Multiplies the step of the adaptation in the constants at `address` by `factor`; whether it did (the constants are
/// this pass's when their key is one).
///
/// # Safety
/// `address` must be committed, writable title memory of at least [`RATE_NEEDS`] bytes.
pub(crate) unsafe fn scale_rate(address: u64, factor: f32) -> bool {
    let words = address as *mut u32;
    // SAFETY: by the caller.
    let (key, now) = unsafe {
        (
            f32::from_bits(words.add(KEY_DWORD).read_unaligned()),
            words.add(RATE_DWORD).read_unaligned(),
        )
    };
    if !KEYS.contains(&key) {
        return false;
    }
    let mut memory = STEPPED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ours) = stepped(&mut memory, address, now, factor) else {
        return false;
    };
    drop(memory);
    // SAFETY: by the caller.
    unsafe { words.add(RATE_DWORD).write_unaligned(ours) };
    true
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

/// The traced dwords of the constants at `address`.
///
/// # Safety
/// `address` must be committed title memory of at least [`TRACE_NEEDS`] bytes.
pub(crate) unsafe fn traced(address: u64) -> [u32; TRACED.len()] {
    let words = address as *const u32;
    // SAFETY: by the caller.
    TRACED.map(|i| unsafe { words.add(i).read_unaligned() })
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
    fn the_rate_is_a_factor_from_a_quarter_to_16_or_the_titles_own() {
        assert_eq!(parse_rate(None), 1.0);
        assert_eq!(parse_rate(Some("4")), 4.0);
        assert_eq!(parse_rate(Some(" 0.25 ")), 0.25);
        assert_eq!(parse_rate(Some("16")), 16.0);
        for bad in ["0", "0.2", "17", "-2", "inf", "NaN", "fast", ""] {
            assert_eq!(parse_rate(Some(bad)), 1.0, "{bad}");
        }
    }

    #[test]
    fn the_step_is_scaled_from_the_titles_value_and_never_twice() {
        let mut memory = Vec::new();
        let step = 0.066_666_69f32;
        let first = stepped(&mut memory, 0x1000, step.to_bits(), 4.0).unwrap();
        assert_eq!(f32::from_bits(first), step * 4.0);
        // The title did not write again: what is there is the lever's own result, taken back to the title's value.
        let again = stepped(&mut memory, 0x1000, first, 4.0).unwrap();
        assert_eq!(again, first);
        // The title wrote a new step there since: it is the title's.
        let new = 0.033_333f32;
        let next = stepped(&mut memory, 0x1000, new.to_bits(), 2.0).unwrap();
        assert_eq!(f32::from_bits(next), new * 2.0);
        // Another address, and the factor changing.
        let other = stepped(&mut memory, 0x2000, step.to_bits(), 0.5).unwrap();
        assert_eq!(f32::from_bits(other), step * 0.5);
        assert_eq!(memory.len(), 2);
        // Numbers that are not an adaptation's step are left alone.
        for odd in [0.0f32, -0.05, 0.0001, 3.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                stepped(&mut memory, 0x3000, odd.to_bits(), 4.0),
                None,
                "{odd}"
            );
        }
        assert_eq!(stepped(&mut memory, 0x3000, 0xdead_beef, 4.0), None);
        assert_eq!(memory.len(), 2);
    }

    #[test]
    fn only_the_step_is_written_and_only_in_this_pass_constants() {
        let mut words = vec![7u32; 300];
        words[KEY_DWORD] = 0.18f32.to_bits();
        words[RATE_DWORD] = 0.066_666_69f32.to_bits();
        // SAFETY: a buffer of 1200 bytes.
        assert!(unsafe { scale_rate(words.as_mut_ptr() as u64, 3.0) });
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
        // SAFETY: a buffer of 1200 bytes.
        assert!(!unsafe { scale_rate(other.as_mut_ptr() as u64, 3.0) });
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
        // SAFETY: a buffer of 1360 bytes.
        let read = unsafe { traced(words.as_ptr() as u64) };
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
        // SAFETY: a buffer of 1200 bytes.
        let did = unsafe { apply(words.as_mut_ptr() as u64, 1.0) };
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
        // SAFETY: a buffer of 1200 bytes.
        assert!(!unsafe { apply(other.as_mut_ptr() as u64, 1.0) });
        assert!(other.iter().all(|&w| w == 7));
        let mut keyed = other.clone();
        keyed[KEY_DWORD] = 0.18f32.to_bits();
        keyed[MIN_DWORD] = (-2.0f32).to_bits();
        keyed[MAX_DWORD] = (-5.0f32).to_bits();
        let before = keyed.clone();
        // SAFETY: a buffer of 1200 bytes.
        assert!(!unsafe { apply(keyed.as_mut_ptr() as u64, 1.0) });
        assert_eq!(keyed, before);
    }
}

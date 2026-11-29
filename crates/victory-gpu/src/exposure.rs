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

#[cfg(test)]
mod tests {
    use super::*;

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

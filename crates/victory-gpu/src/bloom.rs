//! A test lever for the bloom term of the title's composite (BLOOM2).
//!
//! The title's last pass before the swap chain adds the glow to the picture in display-linear light, after the
//! exposure: `colour = exposure * scene + k * lux * bloom`, where `k` is one float of its constants (dword 16, about
//! 0.001), `lux` the number of its lux block (`crate::lux`) and `bloom` the 960x540 image at the end of its up-blend.
//! BLOOM1 ranked that term, with the floor's specular and the stand-in's soft light, as one of the additive terms that
//! read too strong on a dark room; `VICTORY_LUX` is no clean "bloom off" arm, since the luminance passes read the lux
//! block too.
//!
//! `VICTORY_BLOOM_SCALE=<f>` (from 0 to 4; unset or 1: the title's own) multiplies that one float in the title's
//! constants right before the composite draws, so the bloom term is `f` times what the title wants and nothing else
//! moves: not the downsample, not the up-blend, not the exposure chain's input, not the lux block. 0 is the clean
//! "bloom off" arm. It is live in the A/B (`VICTORY_AB=12,VICTORY_BLOOM_SCALE=0.5`: A is the title's, B the scale).
//!
//! The program is found by its name in its container and the constants by their shape (a buffer of at least
//! [`NEEDS`] bytes whose dword 16 holds a number of the bloom's size), as `crate::exposure` finds its own. The
//! constants are title memory the title may or may not write again before the next draw, so the lever keeps what it
//! wrote and where, never multiplies its own result and puts the title's value back when the scale returns to 1.
//!
//! What it did is counted (`report`): draws of the composite that reached the lever, draws it scaled, the distinct
//! frames of those and the draws that scaled a second time in a frame (the pass is one draw a frame: 0 expected).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// The program's name, as its container has it.
pub(crate) fn program(container: &[u8]) -> bool {
    const NAME: &[u8] = b"PS_CompositeNMB";
    container.windows(NAME.len()).any(|w| w == NAME)
}

/// `VICTORY_BLOOM_SCALE`: a number from 0 to 4; anything else (or unset) is 1, the title's own.
pub(crate) fn parse(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse().ok())
        .filter(|v: &f32| v.is_finite() && (0.0..=4.0).contains(v))
        .unwrap_or(1.0)
}

/// The scale now (live in the A/B: read at each draw of the program).
pub(crate) fn scale() -> f32 {
    crate::ab::live_value!("VICTORY_BLOOM_SCALE", f32, parse)
}

/// Whether a draw of the composite is to reach the lever: a scale is asked for, or the lever's own value may still
/// sit in the title's constants (the A/B went back to the title's own).
pub(crate) fn wanted() -> bool {
    scale() != 1.0 || REMEMBERING.load(Relaxed)
}

/// The dword of the program's constants that holds the bloom's factor.
const DWORD: usize = 16;
/// Bytes the constants must have (the title's buffer for this pass is 0x5f4 bytes; its last dword read is 0x5f0).
pub(crate) const NEEDS: u32 = 0x5f4;
/// The factors the lever believes are the bloom's (the title's is 0.001: another buffer with other numbers is not).
const FACTORS: std::ops::RangeInclusive<f32> = 0.0002..=0.01;

/// What the lever wrote at an address: the title's factor (as bits) and the one it put there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Written {
    address: u64,
    title: u32,
    ours: u32,
}

/// The places the lever has written, most recent last; the title's constants move between a few buffers at most.
const REMEMBERED: usize = 64;

/// The factor to write at `address`, which holds `now`, for `scale`: the title's factor times it; `None` if there is
/// nothing to write (`now` is not a bloom factor, or it is the title's own and the scale 1). The lever's own result is
/// taken back to the title's value first, a factor the title wrote since is the title's.
fn plan(memory: &mut Vec<Written>, address: u64, now: u32, scale: f32) -> Option<u32> {
    let at = memory.iter().position(|w| w.address == address);
    let title = match at.map(|i| memory[i]) {
        Some(w) if w.ours == now => w.title,
        _ => now,
    };
    if !FACTORS.contains(&f32::from_bits(title)) {
        return None;
    }
    if scale == 1.0 {
        // Back to the title's: nothing to remember any more.
        if let Some(i) = at {
            memory.remove(i);
        }
        return (title != now).then_some(title);
    }
    let ours = (f32::from_bits(title) * scale).to_bits();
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
/// Whether [`MEMORY`] holds anything (read for each draw of the pass without its lock).
static REMEMBERING: AtomicBool = AtomicBool::new(false);

/// Scales the factor of the constants at `address` (title memory of at least [`NEEDS`] bytes, which the title may
/// unmap at any moment: then nothing is read or written, `crate::rawread`). `Some(the factor the draw now reads)` if
/// the constants are this pass's and hold the factor the scale asks for; `None` if they are not (or nothing was to
/// be done for a scale of 1).
pub(crate) fn apply(address: u64, scale: f32) -> Option<f32> {
    use crate::rawread::{self, Site};
    let at = address as usize + 4 * DWORD;
    let now = rawread::read_u32(Site::Bloom, at)?;
    let mut memory = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let planned = plan(&mut memory, address, now, scale);
    REMEMBERING.store(!memory.is_empty(), Relaxed);
    drop(memory);
    let ours = planned?;
    if ours != now && !rawread::write(Site::Bloom, at, &ours.to_le_bytes()) {
        return None;
    }
    Some(f32::from_bits(ours))
}

/// What the lever did, since the start.
static MATCHED: AtomicU64 = AtomicU64::new(0);
static MISSED: AtomicU64 = AtomicU64::new(0);
static APPLIED: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static REPEATS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// A draw of the composite reached the lever, and none of its constants had the shape.
pub(crate) fn missed() {
    MATCHED.fetch_add(1, Relaxed);
    MISSED.fetch_add(1, Relaxed);
}

/// A draw of the composite reached the lever in `frame` and the factor it reads is the scale's. Whether it is the
/// first in that frame.
pub(crate) fn applied(frame: u64) -> bool {
    MATCHED.fetch_add(1, Relaxed);
    APPLIED.fetch_add(1, Relaxed);
    if LAST_FRAME.swap(frame, Relaxed) == frame {
        REPEATS.fetch_add(1, Relaxed);
        false
    } else {
        FRAMES.fetch_add(1, Relaxed);
        true
    }
}

/// `[draws that reached the lever, draws with no constants of the shape, draws that applied, frames of those, second
/// applications in a frame]`.
fn counts() -> [u64; 5] {
    [&MATCHED, &MISSED, &APPLIED, &FRAMES, &REPEATS].map(|c| c.load(Relaxed))
}

/// The line of the counts, for a scale; `None` while the lever has not seen the pass.
fn line(counts: [u64; 5], scale: f32) -> Option<String> {
    let [matched, missed, applied, frames, repeats] = counts;
    (matched > 0).then(|| {
        format!(
            "composite matched in {matched} draws, bloom factor scaled by {scale} in {applied} ({frames} frames, \
             {repeats} twice in a frame), {missed} draws with no constants of the shape"
        )
    })
}

/// At the present of `frame` (every 256th): the counts, if the lever has seen the pass.
pub(crate) fn report(frame: u64) {
    if let Some(text) = line(counts(), scale()) {
        tracing::info!(frame, "VICTORY_BLOOM_SCALE: {text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: f32) -> u32 {
        v.to_bits()
    }

    #[test]
    fn the_scale_is_a_number_from_0_to_4_or_the_titles_own() {
        assert_eq!(parse(None), 1.0);
        assert_eq!(parse(Some("0.5")), 0.5);
        assert_eq!(parse(Some(" 0 ")), 0.0);
        assert_eq!(parse(Some("4")), 4.0);
        assert_eq!(parse(Some("1")), 1.0);
        for odd in ["", "-0.1", "4.01", "nan", "inf", "-inf", "more", "1,5"] {
            assert_eq!(parse(Some(odd)), 1.0, "{odd:?}");
        }
    }

    #[test]
    fn the_program_is_found_by_its_name() {
        assert!(program(b"xx PS_CompositeNMB_8a1f00c2 yy"));
        assert!(program(b"PS_CompositeNMB"));
        assert!(!program(b"PS_CompositeNM_8a1f00c2"));
        assert!(!program(b"PS_Composite"));
        assert!(!program(b""));
    }

    #[test]
    fn only_a_factor_of_the_blooms_size_is_one() {
        let mut memory = Vec::new();
        for odd in [
            0.0,
            0.0001,
            0.011,
            1.0,
            200.0,
            f32::NAN,
            f32::INFINITY,
            -0.001,
        ] {
            assert_eq!(plan(&mut memory, 0x1000, bits(odd), 0.5), None, "{odd}");
        }
        assert!(memory.is_empty());
        for fine in [0.0002, 0.001, 0.01] {
            assert_eq!(
                plan(&mut memory, 0x1000, bits(fine), 0.5),
                Some(bits(fine * 0.5))
            );
        }
    }

    #[test]
    fn the_scale_multiplies_the_titles_factor_and_never_its_own_result() {
        let mut memory = Vec::new();
        let half = plan(&mut memory, 0x40, bits(0.001), 0.5).unwrap();
        assert_eq!(f32::from_bits(half), 0.0005);
        // The title wrote nothing since: the constants still hold ours, and the same scale gives the same.
        assert_eq!(plan(&mut memory, 0x40, half, 0.5), Some(half));
        // Another scale is taken from the title's factor, not from ours.
        assert_eq!(plan(&mut memory, 0x40, half, 0.25), Some(bits(0.00025)));
        // Zero is the clean arm, and a zero we wrote is not taken for the title's.
        let off = plan(&mut memory, 0x40, bits(0.00025), 0.0).unwrap();
        assert_eq!(f32::from_bits(off), 0.0);
        assert_eq!(plan(&mut memory, 0x40, off, 0.0), Some(off));
        assert_eq!(plan(&mut memory, 0x40, off, 2.0), Some(bits(0.002)));
        assert_eq!(memory.len(), 1);
    }

    #[test]
    fn a_factor_the_title_wrote_since_is_the_titles() {
        let mut memory = Vec::new();
        let _ = plan(&mut memory, 0x40, bits(0.001), 0.5);
        // The title wrote 0.002 over ours: that is its factor now.
        assert_eq!(plan(&mut memory, 0x40, bits(0.002), 0.5), Some(bits(0.001)));
        assert_eq!(memory[0].title, bits(0.002));
    }

    #[test]
    fn a_scale_of_1_puts_the_titles_factor_back_once_and_forgets_it() {
        let mut memory = Vec::new();
        let half = plan(&mut memory, 0x40, bits(0.001), 0.5).unwrap();
        assert_eq!(plan(&mut memory, 0x40, half, 1.0), Some(bits(0.001)));
        assert!(memory.is_empty());
        // Nothing of ours there: nothing to write, for the title's factor or any other.
        assert_eq!(plan(&mut memory, 0x40, bits(0.001), 1.0), None);
        assert_eq!(plan(&mut memory, 0x40, bits(5.0), 1.0), None);
    }

    #[test]
    fn the_places_are_kept_apart_and_few() {
        let mut memory = Vec::new();
        for a in 0..(REMEMBERED as u64 + 10) {
            plan(&mut memory, a * 0x10, bits(0.001), 0.5).unwrap();
        }
        assert_eq!(memory.len(), REMEMBERED);
        assert_eq!(memory[0].address, 10 * 0x10);
        // The place that was let go is the title's again.
        assert_eq!(plan(&mut memory, 0, bits(0.0005), 0.5), Some(bits(0.00025)));
    }

    /// Constants as the title keeps them: the factor at dword 16, other numbers around it.
    fn constants(factor: f32) -> Vec<u32> {
        let mut words = vec![bits(7.0); NEEDS as usize / 4];
        words[DWORD] = bits(factor);
        words
    }

    #[test]
    fn the_factor_is_written_in_the_constants_and_nothing_else() {
        let mut words = constants(0.001);
        let address = words.as_mut_ptr() as u64;
        assert_eq!(apply(address, 0.5), Some(0.0005));
        for (i, w) in words.iter().enumerate() {
            let want = if i == DWORD { bits(0.0005) } else { bits(7.0) };
            assert_eq!(*w, want, "dword {i}");
        }
        // Twice is the same, and 1 puts the title's back.
        assert_eq!(apply(address, 0.5), Some(0.0005));
        assert_eq!(words[DWORD], bits(0.0005));
        assert_eq!(apply(address, 1.0), Some(0.001));
        assert_eq!(words[DWORD], bits(0.001));
        assert_eq!(apply(address, 1.0), None);
        // Other constants (a number that is no bloom factor) are left alone.
        let mut other = constants(30.0);
        assert_eq!(apply(other.as_mut_ptr() as u64, 0.5), None);
        assert_eq!(other[DWORD], bits(30.0));
    }

    #[test]
    fn a_placeholder_is_left_alone() {
        use crate::rawread::placeholder::{PAGE, Region};
        assert_eq!(apply(Region::reserved(1).0 as u64, 0.5), None);
        // The dword lies in a page that went since the check.
        let memory = Region::committed(2, 5);
        memory.decommit(1);
        assert_eq!(apply((memory.0 + PAGE - 4 * DWORD) as u64, 0.5), None);
    }

    #[test]
    fn the_counts_say_once_a_frame() {
        // The counters are the process's and only this test moves them: it reads deltas.
        let before = counts();
        assert!(applied(1_000_000));
        assert!(applied(1_000_001));
        assert!(!applied(1_000_001));
        missed();
        let delta: Vec<u64> = counts().iter().zip(before).map(|(n, b)| n - b).collect();
        assert_eq!(delta, [4, 1, 3, 2, 1]);
        let text = line([4, 1, 3, 2, 1], 0.5).unwrap();
        assert!(text.contains("matched in 4 draws"), "{text}");
        assert!(
            text.contains("scaled by 0.5 in 3 (2 frames, 1 twice in a frame)"),
            "{text}"
        );
        assert_eq!(line([0; 5], 0.5), None);
    }
}

//! MOSAIC1: a texture that shows random coloured pixels for a while (`VICTORY_MOSAIC`, off by default).
//!
//! The report: in the opening cutscene a face (the waitress's) or an object turns into a mosaic of random coloured
//! pixels, a green and white sparkle, or a patch of another texture's pattern, and stays so for ten seconds or more
//! (two shots sixteen seconds apart show the same face as noise). Some runs have none, most have one or two; the
//! texture levers of the pilot's B arm do not remove it.
//!
//! What is known from the code and the logs: the card's copy of a texture picked by index is made from title memory at
//! the moment its view appears, and the title may fill that memory later with nothing to tell of it (TEXIDX1: about
//! 25,000 such findings a run, 70 % of them 40 to 400 frames after the upload; in the cutscene a frame takes 240 ms, so
//! the looks at 4, 12, 40, 120 and 400 frames are at 1, 3, 10, 30 and 100 seconds). Until a look finds the memory
//! changed the card samples what the memory held when it was first read: the bytes of the memory's last occupant (a
//! texture of another size and format: noise) or the title's own payload before it is unpacked (noise as well). Every
//! other way to show garbage (tiles of the pool given to a second texture while the first is bound, a placed texture
//! shown before its upload ran, a level given tiles and never written) is guarded in the code by an ordering that this
//! module's counters can check, and none of them was seen to fail.
//!
//! What this builds, by `VICTORY_MOSAIC`:
//! - `1`: counts and logs. Every upload from title memory (`texture::Staging::detile_with`) is scored for noise
//!   ([`noise`]): the bytes of the compressed blocks that say their colours are compared between neighbouring blocks (the
//!   console's layout puts blocks two by two along the address: neighbours in the picture), and a smooth image keeps
//!   most of those bits while random bytes keep half. A source that scores like random bytes is logged once with its
//!   address, size, format and score, and again when a later upload of the same memory scores like a picture: the two
//!   times are the window the card showed the noise in (`mosaic: source cleaned`). The tiles of the pool are logged
//!   when they are taken again soon after they were let go while submissions begun before are still in the air
//!   ([`crate::tilerest`]). One line of counters with the memory line.
//! - `2`: also, a source that scores like random bytes is looked at again every frame (the 48 KiB fingerprint of the
//!   pass, `draw.rs`) until the memory changes or [`GIVE_UP_MS`] pass, instead of at the schedule's 12, 40, 120, 400
//!   frames. What the card shows is the title's data a frame or two after the title wrote it.
//! - `VICTORY_TILE_REST_MS=<ms>` (`crate::tilerest`): tiles given back to the pool wait that long, and for the
//!   submissions begun before they were let go, before another texture may take them.
//! Nothing here changes a byte that is uploaded. What it costs: reading 256 pairs of blocks (a few kilobytes) of the
//! title's memory per upload, in the thread that detiles.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// What `VICTORY_MOSAIC` is when nothing sets it: 1 since integ55 (MOSAIC6: the noise score is what `VICTORY_RECHECK_MS=2`
/// picks the suspicious sources by, and that mode is on by default), as before (0) in this crate's own tests.
const UNSET: u8 = if cfg!(test) { 0 } else { 1 };

/// What `VICTORY_MOSAIC` says: 0 off (`=0`), 1 count and log (the default since integ55), 2 and look again at a noisy source
/// every frame. Read once.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| parse_level(std::env::var("VICTORY_MOSAIC").ok().as_deref()))
}

fn parse_level(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => UNSET,
    }
}

/// A source with this much of its key bits different between neighbouring blocks is noise: random bytes give 0.5 (a
/// standard deviation of 0.004 over 256 pairs), a picture 0.15 to 0.40.
pub(crate) const SUSPECT_SCORE: f32 = 0.46;
/// The fewest pairs of blocks a score is made of (pairs of two empty blocks are left out).
pub(crate) const MIN_PAIRS: u32 = 96;
/// The most pairs looked at in one source.
const SAMPLE_PAIRS: usize = 256;
/// How long a noisy source is looked at again every frame before it is left to the schedule.
pub(crate) const GIVE_UP_MS: u64 = 20_000;
/// The most noisy sources followed at once.
const MOST_SUSPECTS: usize = 512;

/// The block-compressed formats and where the bytes that say a block's colours lie in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6,
    Bc7,
}

/// The family of a DXGI format number, if it is a block-compressed one.
pub(crate) fn family(format: u32) -> Option<Family> {
    Some(match format {
        70..=72 => Family::Bc1,
        73..=75 => Family::Bc2,
        76..=78 => Family::Bc3,
        79..=81 => Family::Bc4,
        82..=84 => Family::Bc5,
        94..=96 => Family::Bc6,
        97..=99 => Family::Bc7,
        _ => return None,
    })
}

impl Family {
    /// The bytes of a block.
    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Family::Bc1 | Family::Bc4 => 8,
            _ => 16,
        }
    }

    /// The bits of a block that say its colours, as a number, and how many of them there are: the endpoints of BC1,
    /// of BC2 and BC3's colour half, of BC4 and BC5, and the mode and the first endpoint bits of BC6H and BC7.
    fn key(self, block: &[u8]) -> (u64, u32) {
        let word = |at: usize| {
            u64::from(u32::from_le_bytes([
                block[at],
                block[at + 1],
                block[at + 2],
                block[at + 3],
            ]))
        };
        let half = |at: usize| u64::from(u16::from_le_bytes([block[at], block[at + 1]]));
        match self {
            Family::Bc1 | Family::Bc6 | Family::Bc7 => (word(0), 32),
            Family::Bc2 | Family::Bc3 => (word(8), 32),
            Family::Bc4 => (half(0), 16),
            Family::Bc5 => (half(0) | half(8) << 16, 32),
        }
    }
}

/// A source's score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Noise {
    /// The share of the key bits that differ between neighbouring blocks (0.5: random bytes).
    pub(crate) score: f32,
    /// The pairs of blocks it is made of.
    pub(crate) pairs: u32,
}

impl Noise {
    /// Whether it is as noisy as random bytes.
    pub(crate) fn suspect(self) -> bool {
        self.pairs >= MIN_PAIRS && self.score >= SUSPECT_SCORE
    }
}

/// The score of the blocks of `family` in `ranges` of `bytes` (the title's memory in its console layout, or the part
/// of it a read took): up to [`SAMPLE_PAIRS`] pairs of blocks two by two along the address (block `2n` and `2n + 1`
/// counted from the start of the memory: neighbours in the picture in every layout the console has), spread over the
/// ranges. `None`: too few pairs (a source that is all zeros has none).
pub(crate) fn noise(family: Family, bytes: &[u8], ranges: &[(usize, usize)]) -> Option<Noise> {
    let size = family.block_bytes();
    let pair = 2 * size;
    // The pairs the ranges hold, whole: a pair begins at a multiple of its size.
    let mut holds: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let mut total = 0usize;
    for &(from, to) in ranges {
        let (from, to) = (from.next_multiple_of(pair), to.min(bytes.len()));
        if from + pair <= to {
            let n = (to - from) / pair;
            holds.push((from, n));
            total += n;
        }
    }
    if total == 0 {
        return None;
    }
    let step = (total / SAMPLE_PAIRS).max(1);
    let (mut bits, mut key_bits, mut pairs) = (0u64, 0u64, 0u32);
    let mut at = step / 2;
    let mut range = 0;
    let mut before = 0usize;
    while at < total && range < holds.len() {
        while at >= before + holds[range].1 {
            before += holds[range].1;
            range += 1;
            if range == holds.len() {
                break;
            }
        }
        if range == holds.len() {
            break;
        }
        let offset = holds[range].0 + (at - before) * pair;
        let (a, b) = (
            &bytes[offset..offset + size],
            &bytes[offset + size..offset + pair],
        );
        if a.iter().any(|&x| x != 0) || b.iter().any(|&x| x != 0) {
            let ((ka, n), (kb, _)) = (family.key(a), family.key(b));
            bits += u64::from((ka ^ kb).count_ones());
            key_bits += u64::from(n);
            pairs += 1;
        }
        at += step;
    }
    (pairs > 0).then(|| Noise {
        score: bits as f32 / key_bits as f32,
        pairs,
    })
}

/// A noisy source being followed.
#[derive(Clone, Debug)]
struct Suspect {
    /// When it was first found noisy ([`crate::host::now_ms`]).
    since: u64,
    score: f32,
    /// Looks the pass made again because of it.
    looks: u32,
}

static SUSPECTS: Mutex<Option<HashMap<u64, Suspect>>> = Mutex::new(None);
/// How many are followed, for the looks that have nothing to ask (most of them: no lock).
static FOLLOWED: AtomicUsize = AtomicUsize::new(0);

/// Counters since the start: uploads scored, found noisy, found as a picture after having been noisy, looked at again,
/// left to the schedule after [`GIVE_UP_MS`], noisy ones not followed (too many), tiles taken again within the rest
/// ([`crate::tilerest`]) while submissions begun before their release were in the air (let go with the texture,
/// taken out of a live one), tiles reused in all, tiles held back by the rest, sum of the ms noise lasted.
pub(crate) static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) const CHECKED: usize = 0;
pub(crate) const NOISY: usize = 1;
pub(crate) const CLEANED: usize = 2;
pub(crate) const LOOKS: usize = 3;
pub(crate) const GAVE_UP: usize = 4;
pub(crate) const UNFOLLOWED: usize = 5;
pub(crate) const REUSE_DROP: usize = 6;
pub(crate) const REUSE_UNMAP: usize = 7;
pub(crate) const REUSED: usize = 8;
pub(crate) const HELD_BACK: usize = 9;
pub(crate) const NOISE_MS: usize = 10;
pub(crate) const REUSE_YOUNG: usize = 11;

/// An upload of the memory at `at` was scored (`score`, `None`: too few blocks to say), at millisecond `now`. Returns
/// what to log: the upload is noise (first time), or the noise of before is gone and for how long it lasted.
pub(crate) fn judge(at: u64, now: u64, score: Option<Noise>) -> Verdict {
    crate::bakewake::scored(at, score);
    let Some(score) = score else {
        return Verdict::Quiet;
    };
    COUNTS[CHECKED].fetch_add(1, Relaxed);
    let mut guard = SUSPECTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if score.suspect() {
        if let Some(known) = map.get_mut(&at) {
            known.score = score.score;
            return Verdict::Quiet;
        }
        let nth = COUNTS[NOISY].fetch_add(1, Relaxed) + 1;
        if map.len() >= MOST_SUSPECTS {
            COUNTS[UNFOLLOWED].fetch_add(1, Relaxed);
        } else {
            map.insert(
                at,
                Suspect {
                    since: now,
                    score: score.score,
                    looks: 0,
                },
            );
            FOLLOWED.store(map.len(), Relaxed);
        }
        Verdict::Noisy(nth)
    } else if let Some(known) = map.remove(&at) {
        FOLLOWED.store(map.len(), Relaxed);
        let lasted = now.saturating_sub(known.since);
        COUNTS[CLEANED].fetch_add(1, Relaxed);
        COUNTS[NOISE_MS].fetch_add(lasted, Relaxed);
        Verdict::Cleaned {
            lasted_ms: lasted,
            was: known.score,
            looks: known.looks,
        }
    } else {
        Verdict::Quiet
    }
}

/// What [`judge`] found worth saying.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Verdict {
    Quiet,
    /// Noise, the nth time since the start.
    Noisy(u64),
    Cleaned {
        lasted_ms: u64,
        was: f32,
        looks: u32,
    },
}

/// Whether the last upload from the memory at `at` was noise and is not known to be a picture yet (MOSAIC4: a suspicious
/// source for the clock's looks). Cheap when nothing is followed; with `VICTORY_MOSAIC` 1 or 2 only.
pub(crate) fn is_suspect(at: u64) -> bool {
    if FOLLOWED.load(Relaxed) == 0 {
        return false;
    }
    SUSPECTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|map| map.contains_key(&at))
}

/// Whether the look of the pass at the memory at `at`, which found it as it was, is made again next frame: with
/// `VICTORY_MOSAIC=2`, if the last upload of it was noise and that was less than [`GIVE_UP_MS`] ago.
pub(crate) fn look_again(at: u64, now: u64) -> bool {
    follow(level(), at, now)
}

fn follow(level: u8, at: u64, now: u64) -> bool {
    if level < 2 || FOLLOWED.load(Relaxed) == 0 {
        return false;
    }
    let mut guard = SUSPECTS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else {
        return false;
    };
    let Some(known) = map.get_mut(&at) else {
        return false;
    };
    if now.saturating_sub(known.since) > GIVE_UP_MS {
        map.remove(&at);
        FOLLOWED.store(map.len(), Relaxed);
        COUNTS[GAVE_UP].fetch_add(1, Relaxed);
        return false;
    }
    known.looks += 1;
    COUNTS[LOOKS].fetch_add(1, Relaxed);
    true
}

/// How long the memory at `at` has been followed as noise, in ms at `now`, if it is (BAKEREDO: a source noisy for long is
/// static, not one the title has yet to fill).
pub(crate) fn noisy_for(at: u64, now: u64) -> Option<u64> {
    if FOLLOWED.load(Relaxed) == 0 {
        return None;
    }
    SUSPECTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&at)
        .map(|known| now.saturating_sub(known.since))
}

/// Noisy sources being followed now.
pub(crate) fn following() -> usize {
    SUSPECTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, HashMap::len)
}

/// Whether the log line of the `n`th event of a kind is written: the first hundred, then one in fifty.
pub(crate) fn loud(n: u64) -> bool {
    n <= 100 || n.is_multiple_of(50)
}

/// The line of the memory report.
pub(crate) fn line() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let mean = if c[CLEANED] == 0 {
        0.0
    } else {
        c[NOISE_MS] as f64 / c[CLEANED] as f64 / 1e3
    };
    format!(
        "VICTORY_MOSAIC={} (MOSAIC1), since the start: {} uploads from title memory scored for noise, {} found as noisy as random \
         bytes ({} not followed: too many at once), {} of them since found as a picture (the noise lasted {:.1} s on average, \
         {} followed now), {} looks made again because of one ({} noisy sources left to the schedule after {} s); tiles of the \
         pool taken again: {} in all, {} within {} ms of their release, with submissions begun before the release still in \
         the air: {} of tiles let go with their texture, {} of tiles taken out of a live one; {} tiles held back by \
         VICTORY_TILE_REST_MS={} in all, {} held now",
        level(),
        c[CHECKED],
        c[NOISY],
        c[UNFOLLOWED],
        c[CLEANED],
        mean,
        following(),
        c[LOOKS],
        c[GAVE_UP],
        GIVE_UP_MS / 1000,
        c[REUSED],
        c[REUSE_YOUNG],
        crate::tilerest::YOUNG_MS,
        c[REUSE_DROP],
        c[REUSE_UNMAP],
        c[HELD_BACK],
        crate::tilerest::rest_ms(),
        crate::tilerest::with(|_, quarantine| quarantine.tiles()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A generator of bytes that are not a pattern (xorshift).
    fn random(n: usize, mut state: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect()
    }

    /// BC1 blocks of a smooth picture: the two endpoints (RGB565) drift along the row a little each block, the
    /// indices are anything.
    fn smooth_bc1(blocks: usize) -> Vec<u8> {
        let mut noise = random(blocks * 4, 7).into_iter();
        let mut out = Vec::with_capacity(blocks * 8);
        for i in 0..blocks {
            let r = (20 + (i / 8) % 4) as u16;
            let g = (40 + (i / 5) % 6) as u16;
            let b = (10 + (i / 11) % 3) as u16;
            let c0 = r << 11 | g << 5 | b;
            let c1 = (r - 4) << 11 | (g - 6) << 5 | (b + 2);
            // A little noise in the lowest bits, as an encoder's endpoints have.
            let n =
                u16::from(noise.next().unwrap() & 1) | u16::from(noise.next().unwrap() & 1) << 5;
            out.extend((c0 ^ n).to_le_bytes());
            out.extend((c1 ^ n).to_le_bytes());
            out.extend(random(4, i as u64 + 99));
        }
        out
    }

    #[test]
    fn random_bytes_score_one_half_in_every_family() {
        for family in [
            Family::Bc1,
            Family::Bc2,
            Family::Bc3,
            Family::Bc4,
            Family::Bc5,
            Family::Bc6,
            Family::Bc7,
        ] {
            let bytes = random(1 << 16, 0x9e37_79b9);
            let n = noise(family, &bytes, &[(0, bytes.len())]).unwrap();
            assert!(n.pairs >= MIN_PAIRS, "{family:?}: {} pairs", n.pairs);
            assert!(
                (n.score - 0.5).abs() < 0.04,
                "{family:?} scored {}",
                n.score
            );
            assert!(n.suspect(), "{family:?}");
        }
    }

    #[test]
    fn a_smooth_picture_scores_well_under_the_line() {
        let bytes = smooth_bc1(8192);
        let n = noise(Family::Bc1, &bytes, &[(0, bytes.len())]).unwrap();
        assert!(n.score < 0.35, "scored {}", n.score);
        assert!(!n.suspect());
    }

    #[test]
    fn zeros_and_short_sources_have_no_score() {
        let zeros = vec![0u8; 1 << 16];
        assert_eq!(noise(Family::Bc7, &zeros, &[(0, zeros.len())]), None);
        assert_eq!(noise(Family::Bc7, &zeros, &[]), None);
        let few = random(64, 3);
        assert_eq!(
            noise(Family::Bc1, &few, &[(0, few.len())]).map(Noise::suspect),
            Some(false)
        );
    }

    #[test]
    fn a_half_zero_source_scores_by_what_is_there() {
        let mut bytes = vec![0u8; 1 << 16];
        let tail = random(1 << 15, 5);
        bytes[1 << 15..].copy_from_slice(&tail);
        let n = noise(Family::Bc3, &bytes, &[(0, bytes.len())]).unwrap();
        assert!(n.suspect(), "scored {}", n.score);
    }

    #[test]
    fn only_the_ranges_are_looked_at() {
        // Noise in the first half, a picture in the second: the ranges say which counts.
        let mut bytes = random(1 << 15, 11);
        bytes.extend(smooth_bc1(4096));
        let first = noise(Family::Bc1, &bytes, &[(0, 1 << 15)]).unwrap();
        let second = noise(Family::Bc1, &bytes, &[(1 << 15, bytes.len())]).unwrap();
        assert!(first.suspect() && !second.suspect(), "{first:?} {second:?}");
        // Both ranges at once: the pairs of both, neither range skipped.
        let both = noise(Family::Bc1, &bytes, &[(0, 1 << 15), (1 << 15, bytes.len())]).unwrap();
        assert!(
            both.score > second.score && both.score < first.score,
            "{both:?}"
        );
    }

    #[test]
    fn a_range_that_runs_past_the_bytes_is_cut() {
        let bytes = random(4096, 21);
        let n = noise(Family::Bc1, &bytes, &[(0, 1 << 20)]).unwrap();
        assert!(n.pairs <= 4096 / 16);
    }

    #[test]
    fn families_come_from_the_dxgi_numbers() {
        assert_eq!(family(71), Some(Family::Bc1));
        assert_eq!(family(77), Some(Family::Bc3));
        assert_eq!(family(83), Some(Family::Bc5));
        assert_eq!(family(98), Some(Family::Bc7));
        assert_eq!(family(28), None);
        assert_eq!(Family::Bc4.block_bytes(), 8);
        assert_eq!(Family::Bc7.block_bytes(), 16);
    }

    #[test]
    fn the_level_is_read_from_the_variable() {
        // `=0` is off whatever nothing-set is (1 in the executable since integ55, 0 in this crate's tests).
        assert_eq!(parse_level(None), UNSET);
        assert_eq!(parse_level(Some("0")), 0);
        assert_eq!(parse_level(Some(" 1 ")), 1);
        assert_eq!(parse_level(Some("2")), 2);
        assert_eq!(parse_level(Some("yes")), UNSET);
    }

    #[test]
    fn a_noisy_source_is_told_once_and_its_end_with_the_time_it_lasted() {
        let noisy = Some(Noise {
            score: 0.5,
            pairs: 200,
        });
        let clean = Some(Noise {
            score: 0.2,
            pairs: 200,
        });
        let at = 0x7000_0000_0001;
        assert!(matches!(judge(at, 1_000, noisy), Verdict::Noisy(_)));
        assert_eq!(judge(at, 1_500, noisy), Verdict::Quiet);
        assert_eq!(
            judge(at, 12_000, clean),
            Verdict::Cleaned {
                lasted_ms: 11_000,
                was: 0.5,
                looks: 0
            }
        );
        assert_eq!(judge(at, 12_100, clean), Verdict::Quiet);
        // Too few blocks to say: nothing.
        assert_eq!(judge(at, 12_200, None), Verdict::Quiet);
        assert_eq!(
            judge(
                at,
                12_200,
                Some(Noise {
                    score: 0.5,
                    pairs: 3
                })
            ),
            Verdict::Quiet
        );
    }

    #[test]
    fn a_noisy_source_is_looked_at_again_until_it_changes_or_the_time_is_up() {
        let noisy = Some(Noise {
            score: 0.5,
            pairs: 200,
        });
        let clean = Some(Noise {
            score: 0.2,
            pairs: 200,
        });
        let (a, b, c) = (0x7000_0000_1001, 0x7000_0000_1002, 0x7000_0000_1003);
        // Not noisy: no look; level 1 only counts.
        assert!(!follow(2, a, 0));
        judge(a, 100, noisy);
        assert!(!follow(1, a, 200));
        assert!(follow(2, a, 200));
        assert!(follow(2, a, 5_000));
        // The upload that follows is a picture: no more looks.
        judge(a, 5_100, clean);
        assert!(!follow(2, a, 5_200));
        // Noisy for good: looked at until the time is up, then left to the schedule, once.
        judge(b, 1_000, noisy);
        assert!(follow(2, b, 1_000 + GIVE_UP_MS));
        assert!(!follow(2, b, 1_001 + GIVE_UP_MS));
        assert!(!follow(2, b, 1_002 + GIVE_UP_MS));
        // A new upload of the same memory that is noisy starts again.
        judge(b, 30_000, noisy);
        assert!(follow(2, b, 30_100));
        // Another source is not affected.
        assert!(!follow(2, c, 30_100));
    }
}

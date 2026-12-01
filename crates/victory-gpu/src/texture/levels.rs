//! `VICTORY_UPLOAD_LEVELS` (TEXUP2): a texture picked by index that is found due again is uploaded only in the
//! levels whose bytes changed, and not at all when none did.
//!
//! Before, what the title rewrote (or what a notice of mapped, unmapped or written pages only suspected) made the
//! texture pass read, detile and copy every level the title holds again, and for a texture with levels on demand (the
//! game's configuration) it could not even tell that the bytes were the same: the "host copy holds these bytes" skip
//! (`texture::unchanged`) looks at `HostTexture::holds`, which is only noted for host copies that have memory of
//! their own, never for those made level by level. In the opening cutscene 106,000 uploads of 480 KB went through in
//! 82 s for 16,000 host copies made.
//!
//! With the switch (off by default; implies `VICTORY_UPLOAD_RANGES`) a host copy made level by level remembers, for
//! every level the card was written, the digest of the title memory the copy was made from ([`Table`]). The texture
//! pass reads the held levels of a slot that is due, digests them by unit ([`units`]: one level each, the smallest
//! levels the console puts in one block together), and compares ([`look`]):
//! - no held level changed and every one of them has tiles: nothing is uploaded (the pass's "same" path);
//! - some changed: the recording copies only those levels (and the levels that share their tiles with them, and any
//!   held level that has no tiles, which a list gives tiles only for the levels it writes whole), the refresh reads,
//!   hashes and detiles only those, and the step that gives tiles gives them only to those ([`crate::tiles`]).
//! The digests that are noted when the upload has run ([`commit`]) are those of the bytes the refresh detiled, for
//! the levels that have tiles after the step. A level without tiles has no digest: it is written again whenever it is
//! held, as before.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_formats::texture::Layout;

use super::{Digest, ranges};

/// Whether textures made level by level are uploaded by the levels that changed (`VICTORY_UPLOAD_LEVELS`; on by default
/// since integ46f, `=0` turns it off; read once: not live, since a host copy's digests are noted only while it is on).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::ab::on_unless_zero(std::env::var_os("VICTORY_UPLOAD_LEVELS").as_deref()))
}

/// Since the start: looks at a due slot (the pass asked what changed), looks that found nothing changed (the upload
/// was left out), looks that found some levels changed and others not, looks that found all held levels changed or
/// had no digest to compare with, levels not uploaded for being unchanged, the bytes of title memory those levels
/// take, held levels forced into an upload for having no tiles, digests noted, digests dropped (a level written
/// that has no tiles after the step, or whose bytes the refresh did not take).
pub(crate) static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Uploads of the texture pass by what made the slot be uploaded, since the start: (uploads, bytes). 0: the slot's
/// first upload of a view; 1: found changed by a look at its fingerprint; 2: a texture not all mapped, uploaded
/// again as more of it arrived; 3: a slot already uploaded from this view, due again by a notice (mapped, unmapped or
/// written pages, a newer view, a level that waited for tiles).
pub(crate) static CAUSE: [[AtomicU64; 2]; 4] =
    [const { [const { AtomicU64::new(0) }, const { AtomicU64::new(0) }] }; 4];

pub(crate) const CAUSES: [&str; 4] = [
    "first upload of the view",
    "found changed by a look",
    "more of it mapped",
    "due again by a notice",
];

/// Counts one upload of the pass.
pub(crate) fn count_cause(cause: usize, bytes: u64) {
    CAUSE[cause.min(3)][0].fetch_add(1, Relaxed);
    CAUSE[cause.min(3)][1].fetch_add(bytes, Relaxed);
}

/// What the card holds of a host copy, level by level: the digest of the title memory the level was written from.
///
/// Made empty (no allocation) and grown to the highest level noted (RAM4: a table of 32 digests of 32 bytes was 1 KB
/// for each of the 17,000 host copies alive and the 72,000 made in a run, most of them never noted at all: textures
/// the title does not hold by levels, or that never had a verdict).
#[derive(Default)]
pub(crate) struct Table {
    digests: Vec<Option<Digest>>,
}

impl Table {
    /// Forgets everything: the host copy was written by something that did not note its levels. The memory goes too.
    pub(crate) fn clear(&mut self) {
        if !self.digests.is_empty() {
            self.digests = Vec::new();
        }
    }

    /// Makes room for the levels below `levels` (at most 32) in one step, so that a texture's first commit does not grow
    /// the table a level at a time (a reallocation each). Nothing is allocated for none.
    pub(crate) fn reserve_levels(&mut self, levels: usize) {
        let levels = levels.min(32);
        if levels > self.digests.len() {
            self.digests.reserve_exact(levels - self.digests.len());
        }
    }

    /// The digest noted for `level`, if one is.
    pub(crate) fn get(&self, level: usize) -> Option<Digest> {
        self.digests.get(level).copied().flatten()
    }

    /// Notes `digest` for `level` (`None` forgets it); a level past the 32 a texture can have is not noted.
    pub(crate) fn set(&mut self, level: usize, digest: Option<Digest>) {
        if level >= 32 {
            return;
        }
        if level >= self.digests.len() {
            if digest.is_none() {
                return;
            }
            self.digests.reserve_exact(level + 1 - self.digests.len());
            self.digests.resize(level + 1, None);
        }
        self.digests[level] = digest;
    }

    /// The bytes the table holds (for the memory line and the test).
    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.digests.capacity() * size_of::<Option<Digest>>()
    }
}

/// A host copy's [`Table`], shared with its staging buffers.
pub(crate) type Holds = Mutex<Table>;

/// Forgets what the card holds of a host copy (an upload that does not note it).
pub(crate) fn clear(holds: &Holds) {
    holds.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Reads the bytes of the held levels' units into `read` (as `memory` lies at offset 0), each range through `from`
/// (which returns how many bytes it found there). `false` when a range of a held unit came back with none: that level
/// is unreadable now, `read` holds nothing of it, and a digest of it would be of the buffer's old bytes, so there is
/// no verdict (the pass uploads as it did).
pub(crate) fn read_held(
    units: &[Unit],
    held: u32,
    read: &mut [u8],
    mut from: impl FnMut(usize, &mut [u8]) -> usize,
) -> bool {
    for unit in units {
        if held & unit.mask == 0 {
            continue;
        }
        for &(a, b) in &unit.ranges {
            if b > a && from(a, &mut read[a..b]) == 0 {
                return false;
            }
        }
    }
    true
}

/// The bytes of title memory that go together: one level's, or the block of the smallest levels the console puts first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Unit {
    /// The levels it holds (a bit each).
    pub(crate) mask: u32,
    /// Where its bytes lie in the texture's memory.
    pub(crate) ranges: Vec<(usize, usize)>,
}

impl Unit {
    fn levels(&self) -> impl Iterator<Item = usize> + '_ {
        (0..32).filter(|&l| self.mask >> l & 1 == 1)
    }
}

/// The units of a texture laid out as `layout`, `size` bytes of whose memory are read. A layout the levels of which
/// cannot be told apart (several slices, a linear one, more than 32 levels) is one unit of everything.
pub(crate) fn units(layout: &Layout, size: usize) -> Vec<Unit> {
    let mips = &layout.mips;
    if layout.slices != 1
        || mips.is_empty()
        || mips.len() > 32
        || layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
    {
        return vec![Unit {
            mask: u32::MAX,
            ranges: vec![(0, size)],
        }];
    }
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let mut out = Vec::with_capacity(tail + 1);
    for level in 0..tail {
        let mask = 1u32 << level;
        out.push(Unit {
            mask,
            ranges: ranges::ranges_of(layout, mask, size),
        });
    }
    if tail < mips.len() {
        let mask = (tail..mips.len()).fold(0u32, |m, level| m | 1 << level);
        out.push(Unit {
            mask,
            ranges: ranges::ranges_of(layout, mask, size),
        });
    }
    out
}

/// The digest of a unit's bytes of `read` (the same function of the bytes whoever asks).
pub(crate) fn unit_digest(read: &[u8], unit: &Unit) -> Digest {
    ranges::digest_ranges(read, &unit.ranges, unit.mask)
}

/// What a look at a due slot found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Verdict {
    /// The levels the title holds now (mapped, within the next texture's start).
    pub(crate) held: u32,
    /// The held levels the upload must write: those whose bytes changed or that were never noted, those without
    /// tiles, and the levels that get their tiles together with one of them. 0: nothing to upload.
    pub(crate) mask: u32,
}

/// Compares the held levels' bytes (`read`: valid in the units' ranges of the held units) with what `table` says the
/// card holds. `lacking`: held levels with no tiles. `group`: the levels that get their tiles with a level.
pub(crate) fn look(
    units: &[Unit],
    read: &[u8],
    held: u32,
    lacking: u32,
    table: &Table,
    group: impl Fn(u32) -> u32,
) -> Verdict {
    let mut changed = 0u32;
    for unit in units {
        if held & unit.mask == 0 {
            continue;
        }
        let now = unit_digest(read, unit);
        let same = lacking & unit.mask == 0
            && unit.levels().all(|level| table.get(level) == Some(now));
        if !same {
            changed |= unit.mask;
        }
    }
    let mut mask = 0u32;
    for level in 0..32 {
        if changed >> level & 1 == 1 {
            mask |= group(level);
        }
    }
    // (A level that is not the title's is not written: the zeros of a level that is not there are no upload.)
    Verdict {
        held,
        mask: mask & held,
    }
}

/// Notes what the card holds after an upload that wrote the levels `copied`, from `digests` (the units the refresh
/// detiled, with the digest of the bytes it detiled): a level that has tiles after the step (`with_tiles`) holds
/// them; one that has none, or whose bytes were not taken, holds nothing known.
pub(crate) fn commit(
    table: &mut Table,
    units: &[Unit],
    digests: &[(u32, Digest)],
    copied: u32,
    with_tiles: u32,
) {
    // (The room for the levels the first digest of the commit reaches is made once, before the sets that grow the table
    // one level after the other. Forgetting alone allocates nothing.)
    let mut sized = false;
    for unit in units {
        if copied & unit.mask == 0 {
            continue;
        }
        let taken = digests
            .iter()
            .find(|(mask, _)| *mask == unit.mask)
            .map(|&(_, d)| d);
        let backed = with_tiles & unit.mask == unit.mask;
        if !sized && taken.is_some() && backed {
            let top = units.iter().filter(|u| copied & u.mask != 0).map(|u| 32 - u.mask.leading_zeros() as usize).max();
            table.reserve_levels(top.unwrap_or(0));
            sized = true;
        }
        for level in unit.levels() {
            table.set(
                level,
                match taken {
                    Some(d) if backed => Some(d),
                    _ => None,
                },
            );
        }
        STATS[if taken.is_some() && backed { 8 } else { 9 }].fetch_add(1, Relaxed);
    }
}

/// The first picture (`VICTORY_TEX_PACE`): of the levels `verdict` has the upload write, the smallest ones whose bytes fit in
/// `tail` bytes together (the units are in the order of the levels, the block of the smallest last, so they are taken from the
/// end), with the levels that get their tiles with them (`group`). `None` when that is no cut: no unit fits, or what fits is
/// all of what the upload writes. The levels left are written by the next look at the slot (they have no digest noted).
pub(crate) fn tail_of(units: &[Unit], verdict: &Verdict, tail: u64, group: impl Fn(u32) -> u32) -> Option<Verdict> {
    let (mut take, mut used) = (0u32, 0u64);
    for unit in units.iter().rev() {
        if verdict.mask & unit.mask == 0 {
            continue;
        }
        let bytes: u64 = unit.ranges.iter().map(|&(a, b)| b.saturating_sub(a) as u64).sum();
        if used + bytes > tail {
            break;
        }
        used += bytes;
        take |= unit.mask;
    }
    if take == 0 {
        return None;
    }
    let mut mask = 0u32;
    for level in 0..32 {
        if take >> level & 1 == 1 {
            mask |= group(level);
        }
    }
    let mask = mask & verdict.mask;
    (mask != 0 && mask != verdict.mask).then_some(Verdict { held: verdict.held, mask })
}

/// The verdict of the look the pass made at a slot's texture, for the recording of the upload it is about to make
/// (a thread-local like `PICKING`: the recording happens inside the call that follows).
#[derive(Clone, Debug)]
pub(crate) struct Pending {
    /// The title resource it is for.
    pub(crate) resource: usize,
    pub(crate) verdict: Verdict,
}

thread_local! {
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
}

/// Sets (or, with `None`, clears) the verdict the next recording of an upload on this thread takes.
pub(crate) fn set_pending(pending: Option<Pending>) {
    PENDING.with(|p| *p.borrow_mut() = pending);
}

/// Puts `pending` in place of the verdict this thread has and returns that one (for a guard that gives it back).
pub(crate) fn replace_pending(pending: Option<Pending>) -> Option<Pending> {
    PENDING.with(|p| std::mem::replace(&mut *p.borrow_mut(), pending))
}

/// Takes the verdict if it is for `resource`.
pub(crate) fn take_pending(resource: usize) -> Option<Verdict> {
    PENDING.with(|p| {
        let mut p = p.borrow_mut();
        match p.as_ref() {
            Some(pending) if pending.resource == resource => {
                p.take().map(|pending| pending.verdict)
            }
            _ => None,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Swizzle};

    /// `VICTORY_UPLOAD_LEVELS` is on unless its variable is `0` (integ46f).
    #[test]
    fn the_uploads_by_levels_are_on_by_default_and_off_with_zero() {
        use std::ffi::OsStr;
        assert!(crate::ab::on_unless_zero(None));
        assert!(crate::ab::on_unless_zero(Some(OsStr::new("1"))));
        assert!(!crate::ab::on_unless_zero(Some(OsStr::new("0"))));
        if std::env::var_os("VICTORY_UPLOAD_LEVELS").is_none() {
            assert!(on());
        }
    }

    fn layout(width: u32, height: u32, mips: u32) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .expect("a layout")
    }

    /// Bytes that do not repeat.
    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 8) as u8
            })
            .collect()
    }

    /// A tiled layout in the console's order: a block of the smallest levels first, then the others from the
    /// smallest up, level 0 last (the 64 KiB mode, 4-byte texels).
    fn console(width: u32, height: u32, mips: u32) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle(9),
        })
        .expect("a layout")
    }

    /// Units of one level each, level 0 first, of `sizes` bytes, as `units` makes them for a texture whose levels the card
    /// does not pack.
    fn sized(sizes: &[usize]) -> Vec<Unit> {
        let mut at = 0;
        sizes
            .iter()
            .enumerate()
            .map(|(level, &bytes)| {
                let unit = Unit { mask: 1 << level, ranges: vec![(at, at + bytes)] };
                at += bytes;
                unit
            })
            .collect()
    }

    #[test]
    fn the_first_picture_takes_the_smallest_levels_that_fit_and_leaves_the_rest() {
        // A 4096 x 4096 texture of 1-byte texels: 16 MiB, 4 MiB, 1 MiB, 256 KiB, 64 KiB, 16 KiB.
        let sizes = [16 << 20, 4 << 20, 1 << 20, 256 << 10, 64 << 10, 16 << 10];
        let units = sized(&sizes);
        let all = Verdict { held: 0b11_1111, mask: 0b11_1111 };
        let alone = |level: u32| 1u32 << level;
        // 8 MiB: levels 1 to 5 (5.3 MiB) go first, level 0 (16 MiB) waits.
        let cut = tail_of(&units, &all, 8 << 20, alone).expect("a cut");
        assert_eq!(cut, Verdict { held: 0b11_1111, mask: 0b11_1110 });
        // 1.5 MiB: levels 2 to 5.
        assert_eq!(tail_of(&units, &all, 3 << 19, alone).unwrap().mask, 0b11_1100);
        // 100 KiB: levels 4 and 5 only.
        assert_eq!(tail_of(&units, &all, 100 << 10, alone).unwrap().mask, 0b11_0000);
        // Not even the smallest fits, or all of it fits: no cut.
        assert_eq!(tail_of(&units, &all, 10 << 10, alone), None);
        assert_eq!(tail_of(&units, &all, 64 << 20, alone), None);
        assert_eq!(tail_of(&units, &all, 0, alone), None);
    }

    #[test]
    fn the_first_picture_only_cuts_what_the_upload_writes_and_keeps_levels_that_share_tiles_together() {
        let units = sized(&[4 << 20, 1 << 20, 256 << 10, 64 << 10]);
        // The upload writes levels 1 and 3 only: level 3 fits, level 1 (1 MiB) does not fit with it in 512 KiB.
        let some = Verdict { held: 0b1111, mask: 0b1010 };
        assert_eq!(tail_of(&units, &some, 512 << 10, |l| 1 << l).unwrap().mask, 0b1000);
        // Levels 2 and 3 share their tiles: taking one takes both, even when only one is in the upload's mask.
        let pair = |level: u32| if level >= 2 { 0b1100 } else { 1 << level };
        let all = Verdict { held: 0b1111, mask: 0b1111 };
        assert_eq!(tail_of(&units, &all, 64 << 10, pair).unwrap().mask, 0b1100);
        // A group that reaches the whole upload is no cut.
        assert_eq!(tail_of(&units, &all, 64 << 10, |_| 0b1111), None);
        // One unit of everything (a layout whose levels are not told apart) cannot be cut.
        let one = vec![Unit { mask: u32::MAX, ranges: vec![(0, 1 << 20)] }];
        assert_eq!(tail_of(&one, &Verdict { held: 0b111, mask: 0b111 }, 8 << 20, |l| 1 << l), None);
    }

    #[test]
    fn an_unreadable_held_level_fails_the_read_of_the_units() {
        let layout = console(512, 512, 10);
        let size = layout.size as usize;
        let units = units(&layout, size);
        assert!(units.len() > 1);
        let held = u32::MAX;
        // Every range is there: read, and `true`.
        let mut read = vec![0xAAu8; size];
        let mut calls = 0;
        assert!(read_held(&units, held, &mut read, |_, dst| {
            calls += 1;
            dst.fill(7);
            dst.len()
        }));
        assert!(calls > 0);
        // One range of one held unit comes back with nothing: no verdict.
        let (dead_a, _) = units[1].ranges[0];
        let mut read = vec![0xAAu8; size];
        assert!(!read_held(&units, held, &mut read, |at, dst| {
            if at == dead_a {
                0
            } else {
                dst.fill(7);
                dst.len()
            }
        }));
        // The same unit not held: it is not asked, so it cannot fail the read.
        let mut read = vec![0xAAu8; size];
        let held = held & !units[1].mask;
        assert!(read_held(&units, held, &mut read, |at, dst| {
            if at == dead_a {
                return 0;
            }
            dst.fill(7);
            dst.len()
        }));
    }

    #[test]
    fn the_units_of_a_texture_cover_its_levels_once_and_do_not_overlap() {
        for (w, h, mips) in [
            (1024, 1024, 11),
            (2048, 512, 12),
            (512, 512, 10),
            (64, 64, 7),
        ] {
            let layout = console(w, h, mips);
            let size = layout.size as usize;
            let units = units(&layout, size);
            // Every level is in exactly one unit.
            let mut seen = 0u32;
            for unit in &units {
                assert_eq!(seen & unit.mask, 0, "{w}x{h}: a level in two units");
                seen |= unit.mask;
            }
            let all = if layout.mips.len() >= 32 {
                u32::MAX
            } else {
                (1u32 << layout.mips.len()) - 1
            };
            if units.len() > 1 {
                assert_eq!(seen, all, "{w}x{h}: every level is in a unit");
            }
            // The ranges of different units do not overlap.
            let mut all_ranges: Vec<(usize, usize)> = units
                .iter()
                .flat_map(|u| u.ranges.iter().copied())
                .collect();
            all_ranges.sort_unstable();
            for pair in all_ranges.windows(2) {
                assert!(pair[0].1 <= pair[1].0, "{w}x{h}: ranges overlap: {pair:?}");
            }
        }
    }

    /// A model of a title's texture memory and of the card's copy of it, level by level.
    struct Model {
        layout: Layout,
        units: Vec<Unit>,
        memory: Vec<u8>,
        /// What the card holds per unit (the bytes of the unit's ranges, concatenated), None: nothing yet.
        card: Vec<Option<Vec<u8>>>,
        table: Table,
        /// Levels with tiles.
        tiles: u32,
        uploaded_bytes: u64,
    }

    impl Model {
        fn new(width: u32, height: u32, mips: u32) -> Model {
            let layout = console(width, height, mips);
            let size = layout.size as usize;
            let units = units(&layout, size);
            Model {
                layout,
                memory: vec![0; size],
                card: vec![None; units.len()],
                units,
                table: Table::default(),
                tiles: 0,
                uploaded_bytes: 0,
            }
        }

        fn bytes_of(&self, unit: &Unit) -> Vec<u8> {
            unit.ranges
                .iter()
                .flat_map(|&(a, b)| self.memory[a..b].iter().copied())
                .collect()
        }

        /// The title writes (or rewrites) a unit's bytes.
        fn write(&mut self, unit: usize, seed: u32) {
            let unit = self.units[unit].clone();
            for &(a, b) in &unit.ranges {
                let bytes = noise(b - a, seed.wrapping_add(a as u32));
                self.memory[a..b].copy_from_slice(&bytes);
            }
        }

        /// One pass over the slot: a look, and an upload of the levels it says. `held`: the title's levels now.
        /// Returns the bytes uploaded.
        fn pass(&mut self, held: u32) -> u64 {
            let group = |level: u32| 1u32 << level;
            let lacking = held & !self.tiles;
            let verdict = look(&self.units, &self.memory, held, lacking, &self.table, group);
            if verdict.mask == 0 {
                return 0;
            }
            // The upload: copies of the levels in the mask, and the step that gives tiles to them.
            let mut digests = Vec::new();
            let mut bytes = 0u64;
            for (n, unit) in self.units.clone().iter().enumerate() {
                if unit.mask & verdict.mask == 0 {
                    continue;
                }
                self.card[n] = Some(self.bytes_of(unit));
                digests.push((unit.mask, unit_digest(&self.memory, unit)));
                bytes += unit
                    .ranges
                    .iter()
                    .map(|&(a, b)| (b - a) as u64)
                    .sum::<u64>();
            }
            self.tiles |= verdict.mask;
            let units = self.units.clone();
            commit(&mut self.table, &units, &digests, verdict.mask, self.tiles);
            self.uploaded_bytes += bytes;
            bytes
        }

        /// What the card shows of every held unit is what the title's memory holds: nothing is stale.
        fn assert_not_stale(&self, held: u32, when: &str) {
            for (n, unit) in self.units.iter().enumerate() {
                if held & unit.mask == 0 {
                    continue;
                }
                assert_eq!(
                    self.card[n].as_deref(),
                    Some(&self.bytes_of(unit)[..]),
                    "{when}: unit {n} (levels {:#b}) is stale",
                    unit.mask
                );
            }
        }
    }

    /// The levels from `first` on, the title's when it streams a texture in from level `first` down to 0.
    fn from_level(layout: &Layout, first: usize) -> u32 {
        let n = layout.mips.len();
        (first..n).fold(0u32, |m, l| m | 1 << l)
    }

    #[test]
    fn a_texture_streamed_from_level_3_to_0_uploads_each_level_once_and_is_never_stale() {
        let mut model = Model::new(1024, 1024, 11);
        let n = model.layout.mips.len();
        assert!(n >= 6, "a chain with levels to stream");
        // Level 3 and the smaller ones arrive first.
        let mut held = from_level(&model.layout, 3);
        for unit in 0..model.units.len() {
            if model.units[unit].mask & held != 0 {
                model.write(unit, 100 + unit as u32);
            }
        }
        let first = model.pass(held);
        assert!(first > 0, "the first upload writes what is held");
        model.assert_not_stale(held, "after the first upload");
        // A pass with nothing changed uploads nothing, however many times the title notices it.
        for frame in 0..50 {
            assert_eq!(model.pass(held), 0, "frame {frame}: no change, no upload");
        }
        // The title streams finer levels in, one at a time: each is uploaded once, the others are not.
        let mut volume = first;
        for finer in (0..3).rev() {
            held = from_level(&model.layout, finer);
            let unit = model
                .units
                .iter()
                .position(|u| u.mask == 1 << finer)
                .expect("a unit for the level");
            model.write(unit, 500 + finer as u32);
            let bytes = model.pass(held);
            let size: u64 = model.units[unit]
                .ranges
                .iter()
                .map(|&(a, b)| (b - a) as u64)
                .sum();
            assert_eq!(bytes, size, "level {finer}: only that level is uploaded");
            volume += bytes;
            model.assert_not_stale(held, &format!("after level {finer}"));
            for frame in 0..10 {
                assert_eq!(
                    model.pass(held),
                    0,
                    "level {finer}, frame {frame}: no change, no upload"
                );
            }
        }
        // The whole chain uploaded once is what was sent, against the held levels sent at every pass of the old way.
        let whole: u64 = model
            .units
            .iter()
            .flat_map(|u| u.ranges.iter())
            .map(|&(a, b)| (b - a) as u64)
            .sum();
        assert_eq!(volume, whole, "every byte of the chain went once");
        assert_eq!(model.uploaded_bytes, whole);
    }

    #[test]
    fn a_level_the_title_rewrites_is_uploaded_alone_and_one_it_rewrites_with_the_same_bytes_not_at_all()
     {
        let mut model = Model::new(1024, 1024, 11);
        let held = from_level(&model.layout, 0);
        for unit in 0..model.units.len() {
            model.write(unit, 7 + unit as u32);
        }
        model.pass(held);
        model.assert_not_stale(held, "first");
        // The same bytes written again (the title rewriting memory in place): nothing.
        let unit = model
            .units
            .iter()
            .position(|u| u.mask == 1 << 2)
            .expect("a unit for level 2");
        model.write(unit, 7 + unit as u32);
        assert_eq!(model.pass(held), 0);
        // Different bytes in level 2: that level alone.
        model.write(unit, 9999);
        let bytes = model.pass(held);
        let size: u64 = model.units[unit]
            .ranges
            .iter()
            .map(|&(a, b)| (b - a) as u64)
            .sum();
        assert_eq!(bytes, size);
        model.assert_not_stale(held, "after level 2 was rewritten");
        // The smallest levels (the block shared in the console layout) rewritten: that block alone.
        if let Some(tail) = model.units.iter().position(|u| u.mask.count_ones() > 1) {
            model.write(tail, 4242);
            let bytes = model.pass(held);
            let size: u64 = model.units[tail]
                .ranges
                .iter()
                .map(|&(a, b)| (b - a) as u64)
                .sum();
            assert_eq!(bytes, size);
            model.assert_not_stale(held, "after the tail was rewritten");
        }
    }

    #[test]
    fn a_held_level_without_tiles_is_written_whatever_its_digest_says() {
        let mut model = Model::new(1024, 1024, 11);
        let held = from_level(&model.layout, 1);
        for unit in 0..model.units.len() {
            model.write(unit, 31 + unit as u32);
        }
        model.pass(held);
        // The card took the tiles of level 1 back (a reclaim): it is written again though its bytes are as they were.
        model.tiles &= !(1 << 1);
        let unit = model
            .units
            .iter()
            .position(|u| u.mask == 1 << 1)
            .expect("a unit for level 1");
        model.card[unit] = None;
        let size: u64 = model.units[unit]
            .ranges
            .iter()
            .map(|&(a, b)| (b - a) as u64)
            .sum();
        assert_eq!(model.pass(held), size);
        model.assert_not_stale(held, "after the tiles came back");
        assert_eq!(model.pass(held), 0);
    }

    #[test]
    fn a_level_written_into_no_tiles_is_not_noted_as_held() {
        let layout = console(1024, 1024, 11);
        let units = units(&layout, layout.size as usize);
        let memory = noise(layout.size as usize, 5);
        let mut table = Table::default();
        let unit = units
            .iter()
            .find(|u| u.mask == 1 << 1)
            .expect("a unit for level 1");
        let digests = vec![(unit.mask, unit_digest(&memory, unit))];
        // Written, but the step found no tiles for it: nothing is known of the card's copy.
        commit(&mut table, &units, &digests, 1 << 1, 0);
        assert_eq!(table.get(1), None);
        // Written and backed: known.
        commit(&mut table, &units, &digests, 1 << 1, 1 << 1);
        assert_eq!(table.get(1), Some(digests[0].1));
        // Written again, the refresh took no bytes of it: forgotten.
        commit(&mut table, &units, &[], 1 << 1, 1 << 1);
        assert_eq!(table.get(1), None);
        // A level the upload did not write keeps what it held.
        commit(&mut table, &units, &digests, 1 << 1, 1 << 1);
        commit(&mut table, &units, &[], 1 << 2, 1 << 2);
        assert_eq!(table.get(1), Some(digests[0].1));
    }

    #[test]
    fn a_table_takes_memory_only_for_the_levels_noted() {
        let mut table = Table::default();
        // A new table, or one asked about, holds nothing: no allocation for the host copies that never note a level.
        assert_eq!(table.bytes(), 0);
        assert_eq!(table.get(0), None);
        assert_eq!(table.get(31), None);
        // Forgetting what was never noted allocates nothing.
        table.set(5, None);
        assert_eq!(table.bytes(), 0);
        // Level 3 noted: room for levels 0 to 3 only, the others read as none.
        let d = Digest(7);
        table.set(3, Some(d));
        assert_eq!(table.get(3), Some(d));
        assert_eq!(table.get(2), None);
        assert_eq!(table.get(4), None);
        assert!(table.bytes() <= 4 * size_of::<Option<Digest>>());
        // The highest level a texture has is held; a level past 32 is ignored.
        table.set(31, Some(d));
        assert_eq!(table.get(31), Some(d));
        table.set(32, Some(d));
        assert_eq!(table.get(32), None);
        // Cleared: the memory goes with the digests.
        table.clear();
        assert_eq!(table.get(3), None);
        assert_eq!(table.bytes(), 0);
    }

    /// The first commit of a texture with many levels makes the room once: the table does not grow level by level.
    #[test]
    fn the_first_commit_makes_room_for_the_levels_once() {
        let layout = console(1024, 1024, 11);
        let units = units(&layout, layout.size as usize);
        let memory = noise(layout.size as usize, 9);
        let digests: Vec<(u32, Digest)> = units.iter().map(|u| (u.mask, unit_digest(&memory, u))).collect();
        let all = units.iter().fold(0u32, |m, u| m | u.mask);
        let top = 32 - all.leading_zeros() as usize;
        let mut table = Table::default();
        // Forgetting what was never noted allocates nothing.
        commit(&mut table, &units, &[], all, all);
        assert_eq!(table.bytes(), 0);
        commit(&mut table, &units, &digests, all, all);
        let room = table.bytes();
        // Room for the levels of the texture and no more (no doubling), made by one reservation.
        let one = size_of::<Option<Digest>>();
        assert!(room >= top * one && room < 2 * top * one, "{room} bytes for {top} levels");
        for level in 0..top {
            assert!(table.get(level).is_some(), "level {level}");
        }
        // A later commit grows nothing.
        commit(&mut table, &units, &digests, all, all);
        assert_eq!(table.bytes(), room);
        // The reservation is capped at the 32 levels a texture can have.
        let mut big = Table::default();
        big.reserve_levels(100);
        assert!(big.bytes() >= 32 * one && big.bytes() < 64 * one);
    }

    #[test]
    fn levels_that_share_tiles_are_written_together() {
        let mut model = Model::new(1024, 1024, 11);
        let held = from_level(&model.layout, 0);
        for unit in 0..model.units.len() {
            model.write(unit, 77 + unit as u32);
        }
        model.pass(held);
        // Levels 1 and 2 share tiles in this model: one changing writes both.
        let group = |level: u32| {
            if level == 1 || level == 2 {
                (1 << 1) | (1 << 2)
            } else {
                1 << level
            }
        };
        let unit = model
            .units
            .iter()
            .position(|u| u.mask == 1 << 1)
            .expect("a unit for level 1");
        model.write(unit, 123_456);
        let lacking = held & !model.tiles;
        let verdict = look(
            &model.units,
            &model.memory,
            held,
            lacking,
            &model.table,
            group,
        );
        assert_eq!(verdict.mask, (1 << 1) | (1 << 2));
    }

    #[test]
    fn a_layout_without_levels_to_tell_apart_is_one_unit_and_always_all_or_nothing() {
        let layout = layout(64, 64, 1);
        let units = units(&layout, layout.size as usize);
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].mask, u32::MAX);
        let memory = noise(layout.size as usize, 3);
        let mut table = Table::default();
        let verdict = look(&units, &memory, u32::MAX, 0, &table, |l| 1 << l);
        assert_ne!(verdict.mask, 0);
        let digests = vec![(units[0].mask, unit_digest(&memory, &units[0]))];
        commit(&mut table, &units, &digests, u32::MAX, u32::MAX);
        let verdict = look(&units, &memory, u32::MAX, 0, &table, |l| 1 << l);
        assert_eq!(verdict.mask, 0);
    }

    #[test]
    fn the_verdict_is_handed_to_the_recording_of_its_own_texture_once() {
        set_pending(Some(Pending {
            resource: 7,
            verdict: Verdict {
                held: 0b110,
                mask: 0b100,
            },
        }));
        assert_eq!(take_pending(8), None, "not another texture's");
        assert_eq!(
            take_pending(7),
            Some(Verdict {
                held: 0b110,
                mask: 0b100
            })
        );
        assert_eq!(take_pending(7), None, "once");
        set_pending(None);
    }
}

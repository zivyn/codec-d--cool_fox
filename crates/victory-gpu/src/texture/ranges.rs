//! `VICTORY_UPLOAD_RANGES` (TEXUP1): a texture whose host copy takes the card's memory level by level
//! (levels on demand, the default) reads, hashes, detiles and uploads only the levels the title holds.
//!
//! Before, every refresh of such a texture read the whole span the layout says (all levels, the console's
//! level 0 last), asked the kernel for it through a failed bulk read and a `VirtualQuery` walk where pages were
//! not there, hashed the zeros (or a neighbour texture's bytes) and wrote zeros into the staging buffer for
//! every level the title does not hold, and the list copied those zeros over the bus for the card to drop:
//! of the 7,618 MB the levels of 56,000 such textures would take, the title held 545 MB (CRIT-D1), and the
//! uploads of the opening cutscene read 190 to 375 MB of title memory a frame.
//!
//! With the switch the levels the title holds (`Staging::held_levels`, the levels the recording of the upload
//! copies, by what is mapped now) are the only bytes of the texture's memory that are read and hashed, and
//! the levels the recording left out are not zero-filled in the staging buffer either (their pages are never
//! touched). The copy commands of the levels the title does not hold are left out too (the switch implies
//! `VICTORY_UPLOAD_HELD_ONLY`). A texture is uploaded again when the bytes of the levels it holds change, or
//! when the set of levels it holds changes, and not when a neighbour's bytes in the span of its large
//! levels do.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_formats::texture::Layout;

use super::{Digest, Staging, digest};

/// Whether the uploads of textures with levels on demand go by the levels the title holds
/// (`VICTORY_UPLOAD_RANGES=1`; off by default; live in the A/B).
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_UPLOAD_RANGES") || super::levels::on()
}

/// Since the last frame-rate line: refreshes that read by ranges, the bytes they read, the bytes of the
/// spans a whole read would have taken, the bytes of staging buffer that were not zero-filled, and the
/// copy commands' bytes that the recordings left out (the last, from `UPLOAD_COPIES`).
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, in microseconds of all threads: reading title memory, hashing it, and
/// detiling it into staging buffers (every refresh, ranged or not).
pub(crate) static TIME: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`TIME`]'s place `slot`.
pub(super) fn timed<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    TIME[slot].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    out
}

/// What a refresh of one texture reads: the levels held (a bit each) and where their bytes lie in the
/// texture's memory, from the start of it, sorted and joined.
pub(super) struct Plan {
    /// What [`Staging::judgement`] said.
    pub(super) judged: [u64; 2],
    pub(super) held: u32,
    pub(super) ranges: Vec<(usize, usize)>,
    /// The bytes in `ranges`.
    pub(super) bytes: usize,
}

/// The byte ranges of the memory of a texture laid out as `layout` that hold the levels `held` (a bit each,
/// `u32::MAX`: all, which is also what a layout this cannot tell the levels of gives): the console layout
/// puts the block of the smallest levels (from `first_tail_mip` on) first, then the others from the smallest
/// up, level 0 last (the geometry of `levels_in`). Clamped to the `size` bytes that are read, sorted, joined.
pub(super) fn ranges_of(layout: &Layout, held: u32, size: usize) -> Vec<(usize, usize)> {
    let mips = &layout.mips;
    // (A linear layout has no console order of levels to go by: all of it.)
    if held == u32::MAX
        || layout.slices != 1
        || mips.is_empty()
        || mips.len() > 32
        || layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
    {
        return vec![(0, size)];
    }
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let mut ranges = Vec::new();
    for level in 0..tail {
        if held >> level & 1 == 1 {
            let end = if level == 0 {
                layout.slice_size
            } else {
                mips[level - 1].offset
            };
            ranges.push((mips[level].offset as usize, end as usize));
        }
    }
    if tail < mips.len() && (tail..mips.len()).any(|level| held >> level & 1 == 1) {
        ranges.push((0, layout.alignment.min(layout.slice_size) as usize));
    }
    join(ranges, size)
}

/// `ranges` cut at `size`, sorted, with those that touch or overlap joined; empty ones dropped.
fn join(mut ranges: Vec<(usize, usize)>, size: usize) -> Vec<(usize, usize)> {
    ranges.retain_mut(|(a, b)| {
        *b = (*b).min(size);
        *a < *b
    });
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// A digest of the bytes of `tiled` in `ranges` and of which levels they are (`held`): one texture's
/// ranges are the same bytes in the same places whenever it says the same.
pub(super) fn digest_ranges(tiled: &[u8], ranges: &[(usize, usize)], held: u32) -> Digest {
    const MIX: u128 = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835;
    let mut acc = u128::from(held) << 64 | ranges.len() as u128;
    for &(a, b) in ranges {
        let part = digest(&tiled[a..b]).0;
        acc = (acc.rotate_left(29) ^ part ^ (a as u128) << 71 ^ b as u128).wrapping_mul(MIX | 1);
    }
    Digest(acc)
}

/// Reads `ranges` of the title memory at `memory` into the same places of `dst` through the kernel's copy
/// (pages that are not there read as zeros; the rest of `dst` is left as it was).
pub(super) fn read_through(memory: *const u8, dst: &mut [u8], ranges: &[(usize, usize)]) {
    for &(a, b) in ranges {
        crate::host::copy_mapped(dst[a..b].as_mut_ptr(), memory.wrapping_add(a), b - a, false);
    }
}

/// Reads `ranges` of the title memory at `memory` into the same places of `dst`, in one go each; false if a
/// page of one is not readable.
pub(super) fn read_exact(memory: *const u8, dst: &mut [u8], ranges: &[(usize, usize)]) -> bool {
    ranges
        .iter()
        .all(|&(a, b)| crate::host::read_into(memory.wrapping_add(a), &mut dst[a..b]))
}

/// Whether every byte of `tiled` in `ranges` is zero.
pub(super) fn all_zero(tiled: &[u8], ranges: &[(usize, usize)]) -> bool {
    ranges
        .iter()
        .all(|&(a, b)| tiled[a..b].iter().all(|&byte| byte == 0))
}

/// The levels of the texture at `memory` (laid out as `layout`) that are the title's now, by `judged`: a bit
/// each. A level is held if no view starts above it, its bytes end before the next texture starts, and all of
/// them are mapped; the smallest levels share the first block and are held together
/// ([`Staging::held_levels`]).
pub(super) fn held_of(memory: *const u8, layout: &Layout, judged: [u64; 2]) -> u32 {
    let limit = judged[1];
    levels_of(layout, judged, |from, to| {
        to > from
            && to <= limit
            && super::committed(memory.wrapping_add(from as usize), (to - from) as usize)
    })
}

/// [`held_of`] with `there` saying whether the bytes `[from, to)` of the texture's memory are the title's.
pub(super) fn levels_of(
    layout: &Layout,
    [first, _limit]: [u64; 2],
    there: impl Fn(u64, u64) -> bool,
) -> u32 {
    let mips = &layout.mips;
    if layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
        return u32::MAX;
    }
    let offsets: Vec<u64> = mips.iter().map(|m| m.offset).collect();
    super::levels_in(
        &offsets,
        layout.slice_size,
        layout.first_tail_mip as usize,
        layout.alignment,
        first,
        there,
    )
}

/// What the views say of the texture at `memory`: the lowest level a view shows, and where the next texture
/// placed in its span starts (`u64::MAX`: none does).
pub(super) fn judgement_of(memory: *const u8, layout: &Layout) -> [u64; 2] {
    let start = memory as u64;
    let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
    let limit = crate::descriptor::host::next_start(start, start.saturating_add(layout.size))
        .map_or(u64::MAX, |at| at - start);
    [first, limit]
}

/// The bytes a recording of an upload of levels `mask` copies, in the memory of the texture: what the
/// texture pass counts against its budget.
pub(super) fn bytes_of(layout: &Layout, mask: u32, size: usize) -> u64 {
    ranges_of(layout, mask, size)
        .iter()
        .map(|&(a, b)| (b - a) as u64)
        .sum()
}

impl Staging {
    /// Whether [`Staging::ranged_plan`] answers (without making the plan).
    pub(super) fn by_plan(&self) -> bool {
        on() && self.on_demand && self.rec_on.load(Relaxed)
    }

    /// What this staging buffer's refresh reads, if it goes by ranges: only for a texture with levels on
    /// demand whose upload was recorded with the levels it copies ([`Staging::rec_on`]), and with the switch
    /// on. The levels held are those of the recording's judgement that are mapped now, within what it copies.
    pub(super) fn ranged_plan(&self) -> Option<Plan> {
        if !on() || !self.on_demand || !self.rec_on.load(Relaxed) {
            return None;
        }
        let judged = [
            self.rec_judged[0].load(Relaxed),
            self.rec_judged[1].load(Relaxed),
        ];
        let below = if self.first == 0 {
            u32::MAX
        } else {
            u32::MAX << self.first.min(31)
        };
        let held =
            (held_of(self.memory, &self.layout, judged) & self.rec_mask.load(Relaxed)) & below;
        let ranges = ranges_of(&self.layout, held, self.read);
        let bytes = ranges.iter().map(|&(a, b)| b - a).sum();
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(bytes as u64, Relaxed);
        STATS[2].fetch_add(self.read as u64, Relaxed);
        Some(Plan {
            judged,
            held,
            ranges,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Swizzle};

    fn layout(
        swizzle: Swizzle,
        width: u32,
        height: u32,
        mips: u32,
        element: u32,
        block: u32,
    ) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips,
            element_bytes: element,
            block,
            samples: 1,
            swizzle,
        })
        .expect("a layout")
    }

    /// Bytes that do not repeat, so that a level read from the wrong place differs.
    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 11) as u8
            })
            .collect()
    }

    /// The modes the uploads of title textures can be in.
    fn modes() -> Vec<Swizzle> {
        [0u32, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27]
            .map(Swizzle)
            .to_vec()
    }

    /// Detiling a level from memory that holds only the bytes of `ranges` (the rest poisoned) gives the
    /// same rows as from the whole memory, for every level `held` names: the ranges cover every byte the
    /// detiling reads, in every mode, with and without block compression, mips and tails included.
    #[test]
    fn the_ranges_of_the_held_levels_cover_everything_their_detiling_reads() {
        for swizzle in modes() {
            for (width, height, mips, element, block) in [
                (256u32, 256u32, 9u32, 4u32, 1u32),
                (300, 200, 8, 4, 1),
                (512, 512, 10, 16, 4),
                (1024, 256, 11, 8, 4),
                (70, 45, 7, 2, 1),
                (64, 64, 1, 1, 1),
            ] {
                let Ok(layout) = Layout::new(&Desc {
                    dimension: Dimension::Tex2d,
                    width,
                    height,
                    depth: 1,
                    mips,
                    element_bytes: element,
                    block,
                    samples: 1,
                    swizzle,
                }) else {
                    continue;
                };
                if !layout.addressable() {
                    continue;
                }
                let size = layout.size as usize;
                let whole = noise(size, width ^ height << 7 ^ swizzle.0 << 14);
                let levels = layout.mips.len() as u32;
                // Every level alone, the large ones, the small ones, every other one, all.
                let sets: Vec<u32> = (0..levels)
                    .map(|l| 1u32 << l)
                    .chain([
                        (1u32 << levels) - 1,
                        (0..levels)
                            .filter(|l| l % 2 == 0)
                            .fold(0u32, |m, l| m | 1 << l),
                        (0..levels)
                            .filter(|&l| l >= 2)
                            .fold(0u32, |m, l| m | 1 << l),
                        (0..levels)
                            .filter(|&l| l >= levels / 2)
                            .fold(0u32, |m, l| m | 1 << l),
                    ])
                    .collect();
                for held in sets {
                    let ranges = ranges_of(&layout, held, size);
                    assert!(
                        ranges.windows(2).all(|w| w[0].1 < w[1].0),
                        "sorted and joined: {ranges:?}"
                    );
                    let mut partial = vec![0xa5u8; size];
                    for &(a, b) in &ranges {
                        partial[a..b].copy_from_slice(&whole[a..b]);
                    }
                    for level in (0..levels).filter(|l| held >> l & 1 == 1) {
                        let m = layout.mips[level as usize];
                        let pitch = (m.pitch as usize * element as usize).next_multiple_of(256);
                        let rows = m.rows as usize;
                        let mut a = vec![0u8; pitch * rows];
                        let mut b = vec![1u8; pitch * rows];
                        layout
                            .detile(&whole, level, 0, &mut a, pitch, pitch * rows)
                            .expect("detiled whole");
                        layout
                            .detile(&partial, level, 0, &mut b, pitch, pitch * rows)
                            .expect("detiled ranges");
                        // (What is compared is the texels: the padding of a row is not written.)
                        let row = m.width as usize * element as usize;
                        for y in 0..m.height as usize {
                            assert!(
                                a[y * pitch..][..row] == b[y * pitch..][..row],
                                "mode {} {width}x{height} {mips} mips element {element} block {block}: level {level} row {y} of held {held:#b} differs (ranges {ranges:?})",
                                swizzle.0
                            );
                        }
                    }
                }
            }
        }
    }

    /// The ranges of a texture that holds only its large levels do not take the smallest ones' block, and
    /// the other way round; a layout that cannot be told apart is all of its bytes.
    #[test]
    fn the_ranges_follow_the_levels_held() {
        let layout = layout(Swizzle(9), 1024, 1024, 11, 4, 1);
        let size = layout.size as usize;
        let all = ranges_of(&layout, (1 << 11) - 1, size);
        assert_eq!(all.first().map(|r| r.0), Some(0));
        assert_eq!(all.last().map(|r| r.1), Some(layout.slice_size as usize));
        let tail_only = ranges_of(&layout, 1 << 10, size);
        assert_eq!(
            tail_only,
            vec![(0, layout.alignment.min(layout.slice_size) as usize)]
        );
        let level0 = ranges_of(&layout, 1, size);
        assert_eq!(
            level0,
            vec![(layout.mips[0].offset as usize, layout.slice_size as usize)]
        );
        assert!(level0[0].0 > 0 && level0[0].1 - level0[0].0 > size / 2);
        assert_eq!(ranges_of(&layout, 0, size), Vec::new());
        assert_eq!(ranges_of(&layout, u32::MAX, size), vec![(0, size)]);
        // Cut at what is read.
        assert_eq!(ranges_of(&layout, 1, 100), Vec::new());
        assert_eq!(
            bytes_of(&layout, 1, size),
            (layout.slice_size - layout.mips[0].offset)
        );
    }

    /// Joined ranges are what is read: touching and overlapping ones become one, empty ones go.
    #[test]
    fn ranges_are_joined_sorted_and_cut() {
        assert_eq!(
            join(vec![(10, 20), (0, 5), (5, 8), (18, 30), (40, 40)], 100),
            vec![(0, 8), (10, 30)]
        );
        assert_eq!(join(vec![(10, 20), (50, 60)], 55), vec![(10, 20), (50, 55)]);
        assert_eq!(join(vec![(60, 70)], 55), Vec::new());
    }

    /// The digest of the ranges tells the bytes of the ranges and the levels apart, and nothing else.
    #[test]
    fn the_digest_of_ranges_sees_the_ranges_alone() {
        let mut bytes = noise(4096, 7);
        let ranges = [(0usize, 100usize), (1000, 1500)];
        let first = digest_ranges(&bytes, &ranges, 0b101);
        assert_eq!(first, digest_ranges(&bytes, &ranges, 0b101));
        assert_ne!(
            first,
            digest_ranges(&bytes, &ranges, 0b100),
            "the levels held"
        );
        assert_ne!(
            first,
            digest_ranges(&bytes, &[(0, 100), (1000, 1501)], 0b101),
            "the ranges"
        );
        assert_ne!(
            first,
            digest_ranges(&bytes, &[(1000, 1500), (0, 100)], 0b101),
            "their order"
        );
        bytes[600] ^= 0xff;
        assert_eq!(
            first,
            digest_ranges(&bytes, &ranges, 0b101),
            "a byte between the ranges"
        );
        bytes[1200] ^= 1;
        assert_ne!(
            first,
            digest_ranges(&bytes, &ranges, 0b101),
            "a byte in a range"
        );
        bytes[1200] ^= 1;
        bytes[99] ^= 0x80;
        assert_ne!(
            first,
            digest_ranges(&bytes, &ranges, 0b101),
            "the last byte of a range"
        );
    }

    /// What is read through the kernel and in one go lands in the same places, and what is not in a range
    /// is left as it was.
    #[test]
    fn reading_by_ranges_fills_only_the_ranges() {
        let title = noise(8192, 3);
        let ranges = [(100usize, 600usize), (4096, 5000)];
        for through in [true, false] {
            let mut dst = vec![0x33u8; 8192];
            if through {
                read_through(title.as_ptr(), &mut dst, &ranges);
            } else {
                assert!(read_exact(title.as_ptr(), &mut dst, &ranges));
            }
            for (i, &byte) in dst.iter().enumerate() {
                let inside = ranges.iter().any(|&(a, b)| (a..b).contains(&i));
                assert_eq!(
                    byte,
                    if inside { title[i] } else { 0x33 },
                    "byte {i}, through the copy: {through}"
                );
            }
        }
        assert!(all_zero(&[0u8; 64], &[(0, 64)]));
        assert!(all_zero(&[1u8, 0, 0, 1], &[(1, 3)]));
        assert!(!all_zero(&[1u8, 0, 0, 1], &[(0, 3)]));
    }
}

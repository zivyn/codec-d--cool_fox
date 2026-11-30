//! The pages the title's structure builder reads through its geometry descriptions
//! (`VICTORY_BVH_GEOMETRY_READY`, on with `VICTORY_BVH_BUILDER=1`, `=0` turns it off).
//!
//! The builder's leaf stage reads a bottom-level structure's index, vertex and transform buffers through
//! addresses it takes out of the structure's geometry descriptions. No root argument of any of its dispatches
//! names them, so `crate::memory::ready` never made their pages ready; a structure is unpacked once, so one
//! unpacked while its triangles' pages were missing keeps zero triangles for good. The wrappers of the library's
//! unpack and batched-build exports (`crate::bvhcalls`) read the descriptions and name the buffers here; the next
//! dispatch of a builder stage that comes to `crate::memory::ready` makes those pages ready.
//!
//! This module is the host's side of that: the ranges named, merged into pages, the per-frame limits, and what
//! was named lately, against which the pages shaders found empty are counted as late. It does nothing unless the
//! builder is on. The idea (and the sizes: transform 48 bytes, index and vertex runs with 64 KiB to spare, each
//! at most 16 MiB) is VIctory-NVIDIA's (trustno1-coder/VIctory-NVIDIA, GPL-3.0-or-later, `memory::name_geometry`
//! with the `dxr.rs` wrappers); this is written again here on the ready hook of our own memory layer.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A transform's bytes (3 x 4 floats).
pub(crate) const TRANSFORM: u64 = 48;
/// Taken beyond an index or vertex run, for what the description does not say.
pub(crate) const SLACK: u64 = 64 << 10;
/// The most bytes named for one buffer.
pub(crate) const CAP: u64 = 16 << 20;
/// A page of title memory.
const PAGE: u64 = 1 << 16;
/// The most ranges kept between two dispatches of the builder; more are counted and dropped.
const PENDING: usize = 1 << 16;
/// Frames a named page is remembered for, to tell that a shader found it late.
const REMEMBER: u64 = 2;

/// Whether the ranges are named: only with the builder on, and not with `VICTORY_BVH_GEOMETRY_READY=0`.
pub(crate) fn from_parts(builder: bool, text: Option<&str>) -> bool {
    builder && text.map(str::trim) != Some("0")
}

/// [`from_parts`] for this run (read once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        from_parts(
            !crate::pipeline::builder_disabled(),
            std::env::var("VICTORY_BVH_GEOMETRY_READY").ok().as_deref(),
        )
    })
}

/// The bytes named for a run of `count` elements of `size` bytes: the run and the slack, at most [`CAP`].
pub(crate) fn run(count: u64, size: u64) -> u64 {
    count.saturating_mul(size).saturating_add(SLACK).min(CAP)
}

/// Ranges (address, length) that came from descriptions and have not been made ready yet.
#[derive(Default)]
pub(crate) struct Named {
    pending: Vec<(u64, u64)>,
}

impl Named {
    /// Keeps `ranges` for the next dispatch when `on`; the number kept and the number dropped (not title
    /// memory, or past the limit).
    pub(crate) fn name(&mut self, on: bool, ranges: &[(u64, u64)]) -> (u64, u64) {
        if !on {
            return (0, 0);
        }
        let room = PENDING.saturating_sub(self.pending.len());
        let kept = ranges
            .iter()
            .filter(|&&(at, len)| at != 0 && at < 1 << 40 && len != 0)
            .take(room)
            .copied();
        let before = self.pending.len();
        self.pending.extend(kept);
        let kept = (self.pending.len() - before) as u64;
        (kept, ranges.len() as u64 - kept)
    }

    /// What is pending, as sorted, disjoint intervals of pages `[first, end)`; nothing is pending afterwards.
    pub(crate) fn take(&mut self) -> Vec<(u64, u64)> {
        let mut pages: Vec<(u64, u64)> = self
            .pending
            .drain(..)
            .map(|(at, len)| (at / PAGE, (at + len).div_ceil(PAGE)))
            .collect();
        merge(&mut pages);
        pages
    }
}

/// Sorts intervals and joins those that overlap or touch.
pub(crate) fn merge(pages: &mut Vec<(u64, u64)>) {
    pages.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(pages.len());
    for &(first, end) in pages.iter() {
        match out.last_mut() {
            Some(last) if first <= last.1 => last.1 = last.1.max(end),
            _ => out.push((first, end)),
        }
    }
    *pages = out;
}

static NAMED: Mutex<Named> = Mutex::new(Named {
    pending: Vec::new(),
});

/// Counts since the last line: ranges named, ranges dropped, bytes handed to `ready`, pages that came, pages
/// shaders found empty that were named lately.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const RANGES: usize = 0;
const DROPPED: usize = 1;
const BYTES: usize = 2;
const PAGES: usize = 3;
const LATE: usize = 4;

/// Names `ranges` (address, length) for the next dispatch of the builder; nothing without the builder.
pub(crate) fn name(ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    let (kept, dropped) = NAMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .name(on(), ranges);
    COUNTS[RANGES].fetch_add(kept, Relaxed);
    COUNTS[DROPPED].fetch_add(dropped, Relaxed);
}

/// The pages to make ready now, as intervals `[first, end)`; empty without the builder.
pub(crate) fn take() -> Vec<(u64, u64)> {
    if !on() {
        return Vec::new();
    }
    NAMED.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// `bytes` were handed to `ready`, and `pages` came for them.
pub(crate) fn made(bytes: u64, pages: u64) {
    COUNTS[BYTES].fetch_add(bytes, Relaxed);
    COUNTS[PAGES].fetch_add(pages, Relaxed);
}

/// What was named lately, to tell which empty pages were named and still late.
#[derive(Default)]
pub(crate) struct Recent {
    /// Intervals of pages and the frame they were made ready in.
    seen: Vec<(u64, u64, u64)>,
}

impl Recent {
    pub(crate) fn add(&mut self, frame: u64, pages: &[(u64, u64)]) {
        self.seen
            .extend(pages.iter().map(|&(first, end)| (first, end, frame)));
    }

    /// Of `pages` (found empty by shaders), those that lie in intervals made ready in the last frames.
    pub(crate) fn late(&mut self, frame: u64, pages: &[u64]) -> u64 {
        self.seen.retain(|&(_, _, then)| then + REMEMBER >= frame);
        if self.seen.is_empty() {
            return 0;
        }
        let mut all: Vec<(u64, u64)> = self
            .seen
            .iter()
            .map(|&(first, end, _)| (first, end))
            .collect();
        merge(&mut all);
        let late = pages
            .iter()
            .filter(|&&page| {
                let at = all.partition_point(|&(first, _)| first <= page);
                at > 0 && page < all[at - 1].1
            })
            .count() as u64;
        COUNTS[LATE].fetch_add(late, Relaxed);
        late
    }
}

/// The line of the window just over, `frames` frames long (nothing when nothing was named).
pub(crate) fn report(frames: f64) {
    let [ranges, dropped, bytes, pages, late] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    if ranges == 0 && dropped == 0 && bytes == 0 && late == 0 {
        return;
    }
    tracing::info!(
        "structure builder geometry (VICTORY_BVH_GEOMETRY_READY): {} ranges named ({} dropped), {} MB made ready, {} pages came for them, \
         {} pages found empty by shaders had been named in the last {} frames; per frame {:.1} ranges, {:.1} KB, {:.1} late",
        ranges,
        dropped,
        bytes >> 20,
        pages,
        late,
        REMEMBER,
        ranges as f64 / frames,
        bytes as f64 / 1024.0 / frames,
        late as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_on_only_with_the_builder_and_off_with_a_zero() {
        assert!(!from_parts(false, None));
        assert!(!from_parts(false, Some("1")));
        assert!(!from_parts(false, Some("")));
        assert!(from_parts(true, None));
        assert!(from_parts(true, Some("1")));
        assert!(from_parts(true, Some("")));
        assert!(!from_parts(true, Some("0")));
        assert!(!from_parts(true, Some(" 0 ")));
    }

    #[test]
    fn the_hook_of_the_memory_layer_has_nothing_to_make_ready_without_the_builder() {
        // The test process has no VICTORY_BVH_BUILDER: naming does nothing and `take` is empty.
        assert!(!on());
        name(&[(0x10_0000_0000, 1 << 20)]);
        assert!(take().is_empty());
        assert_eq!(COUNTS[RANGES].load(Relaxed), 0);
    }

    #[test]
    fn ranges_are_kept_only_when_on() {
        let mut named = Named::default();
        assert_eq!(named.name(false, &[(0x10_0000_0000, 100)]), (0, 0));
        assert!(named.take().is_empty());
        assert_eq!(named.name(true, &[(0x10_0000_0000, 100)]), (1, 0));
        assert_eq!(
            named.take(),
            [(0x10_0000_0000 / PAGE, 0x10_0000_0000 / PAGE + 1)]
        );
        assert!(named.take().is_empty());
    }

    #[test]
    fn what_cannot_be_title_memory_is_not_kept() {
        let mut named = Named::default();
        let all = [
            (0, 100),
            (0x10_0000_0000, 0),
            (1 << 40, 100),
            (0x10_0000_0000, 100),
        ];
        assert_eq!(named.name(true, &all), (1, 3));
        assert_eq!(named.take().len(), 1);
    }

    #[test]
    fn a_run_is_its_bytes_and_the_slack_at_most_the_cap() {
        assert_eq!(run(0, 4), SLACK);
        assert_eq!(run(1000, 4), 4000 + SLACK);
        assert_eq!(run(5_000_000, 4), CAP);
        assert_eq!(run(3_000_000, 4), 12_000_000 + SLACK);
        assert_eq!(run(u64::MAX, u64::MAX), CAP);
        assert_eq!(run(1 << 22, 4), CAP);
    }

    #[test]
    fn the_pending_ranges_have_a_limit() {
        let mut named = Named::default();
        let many: Vec<(u64, u64)> = (0..PENDING as u64 + 10)
            .map(|i| (0x10_0000_0000 + i * PAGE, 16))
            .collect();
        assert_eq!(named.name(true, &many), (PENDING as u64, 10));
        assert_eq!(named.name(true, &many[..3]), (0, 3));
        assert_eq!(
            named.take().len(),
            1,
            "the pages are next to each other and join"
        );
    }

    #[test]
    fn overlapping_and_touching_ranges_join_in_pages() {
        let base = 0x10_0000_0000u64;
        let mut named = Named::default();
        named.name(
            true,
            &[
                // Pages 5 and 6.
                (base + 5 * PAGE + 7, PAGE),
                // Page 0.
                (base, 10),
                // Pages 6 to 8.
                (base + 6 * PAGE, 3 * PAGE),
                // Page 10, and page 9 which touches 8 and 10.
                (base + 10 * PAGE, PAGE),
                (base + 9 * PAGE + PAGE - 1, 1),
            ],
        );
        let p = base / PAGE;
        assert_eq!(named.take(), [(p, p + 1), (p + 5, p + 11)]);
    }

    #[test]
    fn a_page_found_empty_after_it_was_named_is_late() {
        let mut recent = Recent::default();
        recent.add(10, &[(100, 110), (200, 201)]);
        assert_eq!(recent.late(11, &[99, 100, 109, 110, 200, 201]), 3);
        // Remembered for two frames, then forgotten.
        assert_eq!(recent.late(12, &[100]), 1);
        assert_eq!(recent.late(13, &[100]), 0);
        assert!(recent.seen.is_empty());
        assert_eq!(recent.late(13, &[100]), 0);
    }
}

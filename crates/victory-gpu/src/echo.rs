//! A whole copy of a buffer nobody's CPU writes takes only what differs
//! (`VICTORY_QUIET_COMPARE`).
//!
//! A copy in the card's memory of a buffer in a default heap (the title's CPU
//! cannot write it: `Shadow::mark_gpu_only`) skips its whole refreshes while
//! nothing is told written there (`Shadow::quiet_skip`). The note that says so
//! is void when anything is announced in one of the copy's 64 KiB blocks,
//! and in some processes it is void all the time (a frame line shows the
//! 21 MB working buffer of the upscaler "copied whole" 1.0x a frame and sent
//! up 21 MB a frame, in 8 of 25 windowed runs, where the others copy it
//! 0.0x): the refresh takes the buffer whole from title memory and the card
//! is sent all of it, 3 ms of the bus on the drawing queue and 4 to 6 ms of
//! threads, for bytes that are what the card wrote and its landing put in
//! title memory and in the copy's CPU side.
//!
//! Here the refresh reads title memory in windows and compares each 4 KiB
//! block with what the copy's CPU side holds; only the blocks that differ are
//! stored and noted for the card (`Shadow::card_changed`). A block that is the
//! same is a block the card holds already: the CPU side is what was last sent
//! or landed, outside the ranges shaders may be writing (a refresh never
//! looks there). Where title memory cannot be read (pages the runtime is
//! remapping) the window is taken whole, as before.

use std::cell::RefCell;

/// Since the last frame-rate line: bytes of whole copies taken by comparing, and those of them that differed
/// (and were stored and noted for the card).
static BYTES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `looked` bytes were compared, `taken` of them differed.
pub(crate) fn note(looked: usize, taken: usize) {
    BYTES[0].fetch_add(looked as u64, std::sync::atomic::Ordering::Relaxed);
    BYTES[1].fetch_add(taken as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Since the last frame-rate line, of the long ranges `Shadow::quiet_skip` was asked about: refused for want of a note,
/// for a note that does not hold the range, for a write announced in its blocks since, for a window that differed,
/// and those left out.
static SKIPS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What came of a look at a long range for the skip: `why` is the place in [`SKIPS`] (4: left out).
pub(crate) fn skip_refused(why: usize) {
    SKIPS[why.min(4)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Since the last frame-rate line: pieces the compare passes were given, and those of them that no other pass of the same
/// submission over the same copy was given too.
static PIECES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A submission's compare passes: (copy, first piece, pieces, bytes of the copy) of each. A piece two passes of one
/// copy hold is read twice.
///
/// Only with `VICTORY_PRECISE_LOOK=1`: with it off, nothing here runs (the spans are not even walked, nothing is
/// locked or allocated).
pub(crate) fn pieces(spans: impl Iterator<Item = (u64, u32, u32, u64)>) {
    pieces_into(crate::host::precise::look(), &TRACK, spans);
}

/// [`pieces`] with the switch and the tracker given: `on` false does nothing at all.
fn pieces_into(on: bool, track: &std::sync::Mutex<Track>, spans: impl Iterator<Item = (u64, u32, u32, u64)>) {
    if !on {
        return;
    }
    let all: Vec<(u64, u32, u32, u64)> = spans.collect();
    if all.is_empty() {
        return;
    }
    track.lock().unwrap_or_else(|e| e.into_inner()).submission(&all);
    let (given, unique) = given_and_unique(all.iter().map(|&(copy, first, n, _)| (copy, first, n)).collect());
    PIECES[0].fetch_add(given, std::sync::atomic::Ordering::Relaxed);
    PIECES[1].fetch_add(unique, std::sync::atomic::Ordering::Relaxed);
}

/// How many submissions back a compare of the same piece still counts as a repeat: a frame has some 15 of them.
const NEAR: u32 = 16;
/// The same, over about four frames.
const FAR: u32 = 64;

/// What the compares of the submissions of a window were given, across submissions. The declared ranges of the title's
/// heap come back in most of a frame's submissions; a compare of a piece that was compared in the submissions just
/// before is what a dedupe across submissions would leave out. Whether one may be left out is the landing's order (a
/// compare is what makes a submission's shader writes visible at its landing), so this only counts: it makes no
/// decision.
#[derive(Default)]
struct Track {
    /// Submissions seen.
    seq: u32,
    /// Copies by their number.
    copies: std::collections::HashMap<u64, Seen>,
    /// Since the last line: pieces given, of them compared within [`NEAR`] submissions before, within [`FAR`].
    totals: [u64; 3],
}

#[derive(Default)]
struct Seen {
    /// For each piece, the submission that last compared it (0: none).
    last: Vec<u32>,
    /// The copy's bytes.
    bytes: u64,
    /// Since the last line: pieces given, repeats within [`NEAR`], passes.
    window: [u64; 3],
    /// The submission that last gave the copy a piece (a copy not seen for [`FAR`] submissions holds nothing a repeat
    /// could count, and is dropped by [`Track::take`]).
    seen_at: u32,
}

static TRACK: std::sync::LazyLock<std::sync::Mutex<Track>> = std::sync::LazyLock::new(Default::default);

impl Track {
    /// A submission whose compare passes are `spans` (copy, first piece, pieces, bytes of the copy).
    fn submission(&mut self, spans: &[(u64, u32, u32, u64)]) {
        self.seq += 1;
        let seq = self.seq;
        for &(copy, first, n, bytes) in spans {
            let seen = self.copies.entry(copy).or_default();
            seen.bytes = bytes;
            seen.seen_at = seq;
            let end = first as usize + n as usize;
            if seen.last.len() < end {
                seen.last.resize(end, 0);
            }
            seen.window[2] += 1;
            for last in &mut seen.last[first as usize..end] {
                seen.window[0] += 1;
                self.totals[0] += 1;
                // (A piece two passes of this submission hold has `last == seq` after the first: not a repeat.)
                if *last != 0 && *last != seq {
                    let age = seq - *last;
                    if age <= NEAR {
                        seen.window[1] += 1;
                        self.totals[1] += 1;
                    }
                    if age <= FAR {
                        self.totals[2] += 1;
                    }
                }
                *last = seq;
            }
        }
    }

    /// The window's totals, and the `most` copies given the most pieces; the window starts again.
    fn take(&mut self, most: usize) -> ([u64; 3], Vec<(u64, u64, [u64; 3])>) {
        let totals = std::mem::take(&mut self.totals);
        let mut rows: Vec<(u64, u64, [u64; 3])> = self
            .copies
            .iter_mut()
            .filter(|(_, s)| s.window[0] > 0)
            .map(|(&copy, s)| (copy, s.bytes, std::mem::take(&mut s.window)))
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.2[0]));
        rows.truncate(most);
        // Every age of a piece of a copy not seen for FAR submissions is past FAR: the copy counts for nothing more.
        let seq = self.seq;
        self.copies.retain(|_, s| seq - s.seen_at <= FAR);
        (totals, rows)
    }
}

/// Pieces `all` (copy, first piece, pieces) hold, counted with their repeats and without.
fn given_and_unique(mut all: Vec<(u64, u32, u32)>) -> (u64, u64) {
    all.sort_unstable();
    let (mut given, mut unique) = (0u64, 0u64);
    let mut reach = (u64::MAX, 0u32);
    for (copy, first, n) in all {
        given += u64::from(n);
        let end = first + n;
        if reach.0 != copy || first >= reach.1 {
            unique += u64::from(n);
            reach = (copy, end);
        } else if end > reach.1 {
            unique += u64::from(end - reach.1);
            reach.1 = end;
        }
    }
    (given, unique)
}

/// For the frame-rate line, over `frames` frames.
pub(crate) fn line(frames: f64) {
    let [none, short, stamped, differed, left] =
        [0, 1, 2, 3, 4].map(|i| SKIPS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if none + short + stamped + differed + left > 0 {
        tracing::info!(
            "whole refreshes of long ranges of buffers no CPU writes, per frame: {:.2} left out, {:.2} taken for want of a note, {:.2} for a note that does not hold the range, {:.2} for a write announced in its blocks since the note, {:.2} for a window that differed",
            left as f64 / frames,
            none as f64 / frames,
            short as f64 / frames,
            stamped as f64 / frames,
            differed as f64 / frames
        );
    }
    let [given, unique] = [0, 1].map(|i| PIECES[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if given > 0 {
        tracing::info!(
            "pieces the compare passes were given per frame: {:.0}, of them {:.0} in no other pass of the same submission over the same copy ({:.0} read twice or more)",
            given as f64 / frames,
            unique as f64 / frames,
            (given - unique) as f64 / frames
        );
    }
    let (totals, rows) = if crate::host::precise::look() {
        TRACK.lock().unwrap_or_else(|e| e.into_inner()).take(5)
    } else {
        Default::default()
    };
    if totals[0] > 0 {
        let by_copy: Vec<String> = rows
            .iter()
            .map(|&(_, bytes, w)| {
                format!(
                    "{:.0} MB: {:.0} pieces in {:.1} passes, {:.0} again",
                    bytes as f64 / 1e6,
                    w[0] as f64 / frames,
                    w[2] as f64 / frames,
                    w[1] as f64 / frames
                )
            })
            .collect();
        tracing::info!(
            "compare across submissions per frame: {:.0} pieces given in all, {:.0} of them compared already in the {NEAR} submissions before (about a frame), {:.0} in the {FAR} before; the copies given the most: {}",
            totals[0] as f64 / frames,
            totals[1] as f64 / frames,
            totals[2] as f64 / frames,
            by_copy.join("; ")
        );
    }
    let [looked, taken] = [0, 1].map(|i| BYTES[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if looked > 0 {
        tracing::info!(
            "whole copies of buffers no CPU writes, by comparing (VICTORY_QUIET_COMPARE) per frame: {:.2} MB looked at, {:.2} MB of them differed and went up",
            looked as f64 / 1e6 / frames,
            taken as f64 / 1e6 / frames
        );
    }
}

/// The unit that is compared and noted.
const BLOCK: usize = 4096;

/// The unit of work of a thread.
pub(crate) const PART: usize = 2 << 20;

/// Title memory is read this much at a time (it stays in the cache of the
/// thread that compares it).
const WINDOW: usize = 256 << 10;

/// Whether whole copies of such buffers take only what differs. May change
/// while the title runs (`VICTORY_AB=10,VICTORY_QUIET_COMPARE`): each whole
/// copy decides alone, and both ways leave the copy's CPU side holding title
/// memory.
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_QUIET_COMPARE")
}

/// The runs of whole blocks of `held` that differ from `title` (the same
/// length), as offsets, in order, joined where they touch. The last block
/// may be short.
pub(crate) fn differing_blocks(held: &[u8], title: &[u8], out: &mut Vec<(usize, usize)>) {
    debug_assert_eq!(held.len(), title.len());
    let mut at = 0;
    while at < held.len() {
        let end = (at + BLOCK).min(held.len());
        if held[at..end] != title[at..end] {
            push_run(out, at, end);
        }
        at = end;
    }
}

/// `[from, to)` after the runs in `out`, joined with the last if it touches.
fn push_run(out: &mut Vec<(usize, usize)>, from: usize, to: usize) {
    match out.last_mut() {
        Some(last) if last.1 == from => last.1 = to,
        _ => out.push((from, to)),
    }
}

/// Takes title memory `[from, to)` into the copy's CPU side, `held` being the
/// copy's memory at `from`: only the blocks that differ are stored. Adds
/// their runs to `runs`, as offsets in the copy (`offset` is that of `from`),
/// in order and joined.
///
/// `read(address, buffer)` reads title memory, and says if all of it was
/// there; a window it could not read is taken whole by `take_whole`.
///
/// # Safety
/// `held` points to `to - from` bytes that nothing else reads or writes now.
pub(crate) unsafe fn take_differing(
    read: &dyn Fn(usize, &mut [u8]) -> bool,
    take_whole: &dyn Fn(usize, *mut u8, usize),
    held: *mut u8,
    from: usize,
    to: usize,
    offset: usize,
    runs: &mut Vec<(usize, usize)>,
) {
    thread_local! {
        static TITLE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    TITLE.with_borrow_mut(|title| {
        let mut at = from;
        let mut found = Vec::new();
        while at < to {
            let n = WINDOW.min(to - at);
            title.resize(n, 0);
            // SAFETY: the caller's.
            let mine = unsafe { std::slice::from_raw_parts_mut(held.add(at - from), n) };
            if read(at, &mut title[..n]) {
                found.clear();
                differing_blocks(mine, &title[..n], &mut found);
                for &(a, b) in &found {
                    mine[a..b].copy_from_slice(&title[a..b]);
                    push_run(runs, offset + at - from + a, offset + at - from + b);
                }
            } else {
                take_whole(at, mine.as_mut_ptr(), n);
                push_run(runs, offset + at - from, offset + at - from + n);
            }
            at += n;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// Reads from real memory, which is what the test's title memory is.
    fn read(address: usize, buffer: &mut [u8]) -> bool {
        // SAFETY: the tests give addresses of live vectors.
        unsafe {
            std::ptr::copy_nonoverlapping(address as *const u8, buffer.as_mut_ptr(), buffer.len())
        };
        true
    }

    fn whole(address: usize, to: *mut u8, n: usize) {
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(address as *const u8, to, n) };
    }

    #[test]
    fn only_the_blocks_that_differ_are_found_and_joined() {
        let held = pattern(5 * BLOCK + 100, 7);
        let mut title = held.clone();
        let mut out = Vec::new();
        differing_blocks(&held, &title, &mut out);
        assert!(out.is_empty());
        title[BLOCK + 5] ^= 1;
        title[2 * BLOCK] ^= 1;
        title[4 * BLOCK + 99] ^= 1;
        title[5 * BLOCK + 99] ^= 1;
        differing_blocks(&held, &title, &mut out);
        // Blocks 1 and 2 touch; 4 and the short last one touch; 3 is the same.
        assert_eq!(out, vec![(BLOCK, 3 * BLOCK), (4 * BLOCK, 5 * BLOCK + 100)]);
    }

    #[test]
    fn what_differs_is_taken_and_the_rest_is_left_alone_over_windows_and_parts() {
        // Longer than two windows, the end not on a block.
        let len = 2 * WINDOW + 3 * BLOCK + 17;
        for seed in 1..40u64 {
            let title = pattern(len, seed);
            let mut held = title.clone();
            let rolls = pattern(12, seed + 100);
            // Change some blocks of the copy, some across the window's end.
            let mut changed = Vec::new();
            for r in rolls {
                let block = (r as usize * 131 + seed as usize * 7) % len.div_ceil(BLOCK);
                held[block * BLOCK] = title[block * BLOCK] ^ 0x5a;
                changed.push(block);
            }
            let before = held.clone();
            let mut runs = Vec::new();
            // SAFETY: the vector's own memory.
            unsafe {
                take_differing(
                    &read,
                    &whole,
                    held.as_mut_ptr(),
                    title.as_ptr() as usize,
                    title.as_ptr() as usize + len,
                    1000,
                    &mut runs,
                )
            };
            assert_eq!(held, title, "the copy holds title memory");
            // The runs are the blocks changed, as offsets in the copy (1000 on), in order, joined.
            let mut want = Vec::new();
            let mut blocks = changed.clone();
            blocks.sort_unstable();
            blocks.dedup();
            for b in blocks {
                push_run(
                    &mut want,
                    1000 + b * BLOCK,
                    1000 + ((b + 1) * BLOCK).min(len),
                );
            }
            assert_eq!(runs, want, "seed {seed}");
            // Nothing outside the runs was written.
            for (i, (&a, &b)) in before.iter().zip(&held).enumerate() {
                if a != b {
                    assert!(
                        runs.iter().any(|r| (r.0..r.1).contains(&(1000 + i))),
                        "byte {i} changed outside the runs"
                    );
                }
            }
        }
    }

    #[test]
    fn a_window_that_cannot_be_read_is_taken_whole() {
        let len = 3 * BLOCK;
        let title = pattern(len, 3);
        let mut held = title.clone();
        let mut runs = Vec::new();
        let none = |_: usize, _: &mut [u8]| false;
        // SAFETY: the vector's own memory.
        unsafe {
            take_differing(
                &none,
                &whole,
                held.as_mut_ptr(),
                title.as_ptr() as usize,
                title.as_ptr() as usize + len,
                0,
                &mut runs,
            )
        };
        assert_eq!(runs, vec![(0, len)]);
        assert_eq!(held, title);
    }

    #[test]
    fn pieces_two_passes_hold_are_counted_once() {
        // Copy 1: passes over pieces 0..4, 2..6 and 10..11; copy 2: 0..4 (not the same copy as copy 1's).
        // Given 4 + 4 + 4 + 1 = 13; unique: copy 1 holds 0..6 and 10..11 = 7, copy 2 holds 4.
        assert_eq!(
            given_and_unique(vec![(1, 0, 4), (2, 0, 4), (1, 2, 4), (1, 10, 1)]),
            (13, 11)
        );
        // One pass inside another, and the same pass twice.
        assert_eq!(
            given_and_unique(vec![(7, 0, 10), (7, 3, 2), (7, 0, 10)]),
            (22, 10)
        );
    }

    /// The tracker against a model that keeps, for every (copy, piece), the list of the submissions that compared it.
    #[test]
    fn the_tracker_counts_repeats_across_submissions_as_a_model_does() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) % n
        };
        for _ in 0..40 {
            let mut track = Track::default();
            let mut model: std::collections::HashMap<(u64, u32), Vec<u32>> = Default::default();
            let (mut want, mut got_given) = ([0u64; 3], 0u64);
            for submission in 1..=150u32 {
                let spans: Vec<(u64, u32, u32, u64)> = (0..random(5))
                    .map(|_| (random(3), random(40) as u32, 1 + random(12) as u32, 64 << 20))
                    .collect();
                track.submission(&spans);
                for &(copy, first, n, _) in &spans {
                    for piece in first..first + n {
                        let seen = model.entry((copy, piece)).or_default();
                        got_given += 1;
                        // The model: the last submission before this one that compared the piece (a second pass of
                        // this submission over it is no repeat).
                        if seen.last() != Some(&submission) {
                            if let Some(&last) = seen.last() {
                                let age = submission - last;
                                want[1] += u64::from(age <= NEAR);
                                want[2] += u64::from(age <= FAR);
                            }
                            seen.push(submission);
                        }
                    }
                }
            }
            want[0] = got_given;
            let (totals, rows) = track.take(10);
            assert_eq!(totals, want);
            // The rows hold the same pieces, the most given first, and the window starts again.
            assert_eq!(rows.iter().map(|r| r.2[0]).sum::<u64>(), got_given);
            assert!(rows.windows(2).all(|w| w[0].2[0] >= w[1].2[0]));
            assert_eq!(track.take(10).0, [0; 3]);
        }
    }

    #[test]
    fn the_off_path_records_nothing_and_walks_nothing() {
        let track = std::sync::Mutex::new(Track::default());
        let walked = std::cell::Cell::new(0u32);
        let spans = || {
            std::iter::repeat_with(|| {
                walked.set(walked.get() + 1);
                (1u64, 0u32, 8u32, 1u64 << 20)
            })
            .take(5)
        };
        pieces_into(false, &track, spans());
        assert_eq!(walked.get(), 0);
        let held = track.lock().unwrap();
        assert_eq!(held.seq, 0);
        assert!(held.copies.is_empty());
        assert_eq!(held.totals, [0; 3]);
        drop(held);
        // On, the same call records.
        pieces_into(true, &track, spans());
        assert_eq!(walked.get(), 5);
        let mut held = track.lock().unwrap();
        assert_eq!(held.seq, 1);
        assert_eq!(held.take(3).0[0], 40);
    }

    #[test]
    fn a_copy_not_seen_for_far_submissions_is_dropped() {
        let mut track = Track::default();
        track.submission(&[(1, 0, 4, 1 << 20), (2, 0, 4, 1 << 20)]);
        track.take(3);
        assert_eq!(track.copies.len(), 2);
        for _ in 0..FAR {
            track.submission(&[(2, 0, 1, 1 << 20)]);
        }
        track.take(3);
        // Copy 1 was last seen FAR submissions ago: still counts. One more and it is gone, copy 2 stays.
        assert_eq!(track.copies.len(), 2);
        track.submission(&[(2, 0, 1, 1 << 20)]);
        track.take(3);
        assert_eq!(track.copies.keys().copied().collect::<Vec<_>>(), vec![2]);
        // The copy comes back with nothing to repeat.
        track.submission(&[(1, 0, 4, 1 << 20)]);
        assert_eq!(track.take(3).0[1], 0);
    }

    #[test]
    fn a_piece_two_passes_of_one_submission_hold_is_not_a_repeat() {
        let mut track = Track::default();
        track.submission(&[(1, 0, 4, 1 << 20), (1, 2, 4, 1 << 20)]);
        assert_eq!(track.take(3).0, [8, 0, 0]);
        // The next submission repeats pieces 2..4 (and every other).
        track.submission(&[(1, 0, 6, 1 << 20)]);
        assert_eq!(track.take(3).0, [6, 6, 6]);
        // A piece last compared more than NEAR submissions before is far, not near.
        for _ in 0..NEAR + 1 {
            track.submission(&[(2, 0, 1, 1 << 20)]);
        }
        track.take(3);
        track.submission(&[(1, 0, 1, 1 << 20)]);
        assert_eq!(track.take(3).0, [1, 0, 1]);
    }

    #[test]
    fn a_title_memory_that_is_the_copy_gives_no_run() {
        let title = pattern(WINDOW + 10, 9);
        let mut held = title.clone();
        let mut runs = Vec::new();
        // SAFETY: the vector's own memory.
        unsafe {
            take_differing(
                &read,
                &whole,
                held.as_mut_ptr(),
                title.as_ptr() as usize,
                title.as_ptr() as usize + title.len(),
                0,
                &mut runs,
            )
        };
        assert!(runs.is_empty());
    }
}

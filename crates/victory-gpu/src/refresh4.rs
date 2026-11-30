//! A refresh takes the whole pages it touches, and the counters that say whether that is worth it (perf/refresh4).
//!
//! Upstream PR #3289 ("a refresh takes the whole pages it touches") found that a page cut by a refreshed range was copied in
//! part and stayed "changed", so every later refresh that reached it copied it again: in their intro cutscene 290-395 ms of
//! copies a frame fell to 69-108 ms by widening each refresh to the 64 KiB pages it touches (cut to the copy). This is the
//! idea re-implemented for our copies (`tasks\refresh4.md`), with the credit to that PR; nothing of its code is used.
//!
//! In this runtime a page a range holds in part is copied in part, is not stamped in the copy's `copied` notes
//! ([`crate::shadow::Shadow::copy_stale`]) and so is "never taken" for the next range that cuts it, unless one of the copy's
//! two `ranged` records holds that range (the same range again). A page taken whole before and written since is cut to the
//! 4 KiB parts written (`by_parts`), which is already cheap. What is left to lose is the partial pages that no `ranged`
//! record holds. Whether that is a lot is what the counters say:
//!
//! - `VICTORY_REFRESH_STATS=1`: per frame, the bytes the refreshes copied from whole pages and from partial pages (and, of
//!   those, from partial pages the copy had never taken), the pages copied more than once in one frame, and (with the switch
//!   below) how much the widening added. A counter that reads 0 proves nothing: the line is only printed when the switch is
//!   on.
//! - `VICTORY_REFRESH_WHOLE=1` (off; live in the A/B): [`crate::shadow::Shadow::widened`] grows a refresh to the 64 KiB pages
//!   it touches, cut to the copy, never over a range shaders of a flight are writing (the refresh's own split around
//!   `pending` takes care of that, as the widened range goes through it) and never over a unit a landing owes (the side
//!   of the range where one is owed is left as asked), and not for a copy that is not known to be write-watched, one
//!   that is listed whole, one in place, or one of a buffer the title's CPU cannot write (`gpu_only`: nothing there is ever
//!   a partial page of the title's own write).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PAGE: usize = 64 << 10;

/// Whether the counters run (`VICTORY_REFRESH_STATS=1`, read once).
pub(crate) fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_STATS"))
}

/// Whether the refreshes of the copy that holds title address `start` take whole pages (`VICTORY_REFRESH_WHOLE=1`). May
/// change while the title runs (`VICTORY_AB`): each refresh reads it once.
pub(crate) fn whole_on(start: usize) -> bool {
    #[cfg(test)]
    {
        if forced(start) {
            return true;
        }
    }
    #[cfg(not(test))]
    let _ = start;
    crate::ab::live_flag!("VICTORY_REFRESH_WHOLE")
}

/// Title ranges whose copies a test has the refreshes of take whole pages (a test cannot turn the switch on for itself alone:
/// the suite runs on several threads, and the refreshes on the kept ones).
#[cfg(test)]
static FORCED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn force_range(start: usize, len: usize) {
    FORCED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((start, start + len));
}

#[cfg(test)]
fn forced(start: usize) -> bool {
    FORCED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(a, b)| a <= start && start < b)
}

/// The totals since the last frame line.
const S_WHOLE_PAGES: usize = 0;
const S_WHOLE_BYTES: usize = 1;
const S_PART_PAGES: usize = 2;
const S_PART_BYTES: usize = 3;
/// Of the partial pages' bytes, those of pages the copy had never taken (not "taken before and written since").
const S_PART_NEW_BYTES: usize = 4;
/// Page copies beyond the first of the same page in one frame, their bytes, and of those the bytes of partial pages.
const S_REPEAT_COPIES: usize = 5;
const S_REPEAT_BYTES: usize = 6;
const S_REPEAT_PART_BYTES: usize = 7;
/// Distinct pages copied more than once in their frame.
const S_REPEAT_PAGES: usize = 8;
/// Refreshes widened, the bytes they gained, the sides left as asked because a landing was owed there.
const S_WIDENED: usize = 9;
const S_WIDENED_BYTES: usize = 10;
const S_OWED: usize = 11;
const COUNTS: usize = 12;

type Totals = [u64; COUNTS];

static STATS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Each page's last frame and how many times it was copied in it.
static SEEN: Mutex<Option<HashMap<usize, (u64, u32)>>> = Mutex::new(None);

/// What a refresh of `range` of the copy holding `buffer` (both title addresses) copied, as `runs` (from, to, whether the
/// copy took it before): the bytes by whole and partial page and the pages copied again in this `frame`, into `totals` and
/// `seen`.
fn classify(
    buffer: (usize, usize),
    range: (usize, usize),
    runs: &[(usize, usize, bool)],
    frame: u64,
    seen: &mut HashMap<usize, (u64, u32)>,
    totals: &mut Totals,
) {
    for &(from, to, known) in runs {
        let mut page = from / PAGE;
        while page * PAGE < to {
            let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
            let bytes = (b - a) as u64;
            // (Whole as `copy_stale` says it: the part of the page that the copy holds lies inside the range.)
            let whole = (page * PAGE).max(buffer.0) >= range.0
                && ((page + 1) * PAGE).min(buffer.1) <= range.1;
            if whole {
                totals[S_WHOLE_PAGES] += 1;
                totals[S_WHOLE_BYTES] += bytes;
            } else {
                totals[S_PART_PAGES] += 1;
                totals[S_PART_BYTES] += bytes;
                if !known {
                    totals[S_PART_NEW_BYTES] += bytes;
                }
            }
            let entry = seen.entry(page).or_insert((frame, 0));
            if entry.0 != frame {
                *entry = (frame, 0);
            }
            entry.1 += 1;
            if entry.1 > 1 {
                totals[S_REPEAT_COPIES] += 1;
                totals[S_REPEAT_BYTES] += bytes;
                if !whole {
                    totals[S_REPEAT_PART_BYTES] += bytes;
                }
                if entry.1 == 2 {
                    totals[S_REPEAT_PAGES] += 1;
                }
            }
            page += 1;
        }
    }
}

/// A refresh of `range` of the copy of `buffer` took `runs` (call it only with [`stats_on`]).
pub(crate) fn taken(buffer: (usize, usize), range: (usize, usize), runs: &[(usize, usize, bool)]) {
    if runs.is_empty() {
        return;
    }
    let mut totals = [0; COUNTS];
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashMap::new);
        // (The pages of a whole run of the heap are some thousands: the table is let go of when it has grown past what a
        // frame needs.)
        if seen.len() > 1 << 20 {
            seen.clear();
        }
        classify(
            buffer,
            range,
            runs,
            crate::frame::current(),
            seen,
            &mut totals,
        );
    }
    add(&totals);
}

fn add(totals: &Totals) {
    for (stat, n) in STATS.iter().zip(totals) {
        if *n != 0 {
            stat.fetch_add(*n, Relaxed);
        }
    }
}

/// A refresh was widened by `bytes`, and `owed` of its two sides were left because a landing is owed there.
pub(crate) fn widened(bytes: usize, owed: u64) {
    if !stats_on() {
        return;
    }
    let mut totals = [0; COUNTS];
    if bytes > 0 {
        totals[S_WIDENED] = 1;
        totals[S_WIDENED_BYTES] = bytes as u64;
    }
    totals[S_OWED] = owed;
    add(&totals);
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    if !stats_on() {
        return;
    }
    let mut got = [0u64; COUNTS];
    for (n, stat) in got.iter_mut().zip(&STATS) {
        *n = stat.swap(0, Relaxed);
    }
    let per = |i: usize| got[i] as f64 / frames;
    let mb = |i: usize| got[i] as f64 / frames / 1e6;
    let (whole, part) = (got[S_WHOLE_BYTES] as f64, got[S_PART_BYTES] as f64);
    if whole + part == 0.0 && got[S_WIDENED] == 0 {
        return;
    }
    tracing::info!(
        "the pages the refreshes took per frame (VICTORY_REFRESH_STATS=1, VICTORY_REFRESH_WHOLE={}): {:.1} MB from {:.0} whole pages, {:.1} MB from {:.0} partial pages ({:.0} % of the bytes; {:.1} MB of it of pages the copy had never taken); {:.0} pages copied more than once in a frame ({:.0} copies, {:.1} MB, {:.1} MB of it from partial pages); widened: {:.0} refreshes by {:.1} MB, {:.0} sides left as asked for a landing owed",
        u8::from(whole_now()),
        mb(S_WHOLE_BYTES),
        per(S_WHOLE_PAGES),
        mb(S_PART_BYTES),
        per(S_PART_PAGES),
        if whole + part > 0.0 {
            100.0 * part / (whole + part)
        } else {
            0.0
        },
        mb(S_PART_NEW_BYTES),
        per(S_REPEAT_PAGES),
        per(S_REPEAT_COPIES),
        mb(S_REPEAT_BYTES),
        mb(S_REPEAT_PART_BYTES),
        per(S_WIDENED),
        per(S_WIDENED_BYTES) / 1e6,
        per(S_OWED),
    );
}

/// What the switch says now (for the line).
fn whole_now() -> bool {
    crate::ab::live_flag!("VICTORY_REFRESH_WHOLE")
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: usize = 1 << 33;

    /// Whole pages, partial pages (the two ends of a range cut in the middle of pages, a first take or a take again) and the
    /// pages taken twice in a frame are told apart; a new frame starts the count again.
    #[test]
    fn the_counters_tell_whole_pages_from_partial_ones_and_count_repeats_by_frame() {
        let mut seen = HashMap::new();
        let mut t = [0; COUNTS];
        let buffer = (START, START + 8 * PAGE);
        // [page 1 + 100, page 4 + 200): pages 1 and 4 are cut, 2 and 3 whole. Taken before: the cut pages were not.
        let range = (START + PAGE + 100, START + 4 * PAGE + 200);
        let runs = [(range.0, range.1, false)];
        classify(buffer, range, &runs, 7, &mut seen, &mut t);
        assert_eq!((t[S_WHOLE_PAGES], t[S_WHOLE_BYTES]), (2, 2 * PAGE as u64));
        assert_eq!(
            (t[S_PART_PAGES], t[S_PART_BYTES]),
            (2, (PAGE - 100 + 200) as u64)
        );
        assert_eq!(
            t[S_PART_NEW_BYTES], t[S_PART_BYTES],
            "none of it was taken before"
        );
        assert_eq!(t[S_REPEAT_COPIES], 0);
        // The same range again in the same frame: every page is a second copy.
        classify(buffer, range, &runs, 7, &mut seen, &mut t);
        assert_eq!((t[S_REPEAT_COPIES], t[S_REPEAT_PAGES]), (4, 4));
        assert_eq!(
            t[S_REPEAT_BYTES],
            2 * PAGE as u64 + (PAGE - 100 + 200) as u64
        );
        assert_eq!(t[S_REPEAT_PART_BYTES], (PAGE - 100 + 200) as u64);
        // A third time: three copies of each, the pages counted once.
        classify(buffer, range, &runs, 7, &mut seen, &mut t);
        assert_eq!((t[S_REPEAT_COPIES], t[S_REPEAT_PAGES]), (8, 4));
        // The next frame: nothing is a repeat.
        let before = t[S_REPEAT_COPIES];
        classify(buffer, range, &runs, 8, &mut seen, &mut t);
        assert_eq!(t[S_REPEAT_COPIES], before);
        // A page the copy took before and the title wrote since is a partial page too, not a new one.
        let mut t = [0; COUNTS];
        classify(
            buffer,
            (START + 10, START + 20),
            &[(START + 10, START + 20, true)],
            9,
            &mut seen,
            &mut t,
        );
        assert_eq!(
            (t[S_PART_PAGES], t[S_PART_BYTES], t[S_PART_NEW_BYTES]),
            (1, 10, 0)
        );
        // A range that is the whole of the copy's part of its pages (the copy is not on the page lines) is whole.
        let small = (START + 100, START + PAGE - 50);
        let mut t = [0; COUNTS];
        classify(
            (small.0, small.1),
            small,
            &[(small.0, small.1, false)],
            10,
            &mut seen,
            &mut t,
        );
        assert_eq!((t[S_WHOLE_PAGES], t[S_PART_PAGES]), (1, 0));
    }
}

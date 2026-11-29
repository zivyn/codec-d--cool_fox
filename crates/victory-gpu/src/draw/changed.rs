//! What the texture pass found of a texture picked by index whose title memory changed after its upload with nothing
//! to tell of it (the looks of `RECHECK_FRAMES`): which look found it, how long it may have shown the old bytes, which
//! of the fingerprint's three windows changed, and what is worth a warning.
//!
//! A look that finds the bytes changed uploads the texture again, so the picture is only behind by the frames between
//! the write and the look. How far behind decides whether a finding is the title filling a texture it just wrote the
//! view of (early looks: expected, about four frames) or rewriting one in place long after (late looks: the title does
//! it without a notice, the look is the only thing that finds it, and the texture is wrong for up to the look's gap).
//! Only the late ones are a warning; all of them are counted (`VICTORY_RECHECK_REPORT=all` keeps the old log of every
//! finding at `warn`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Looks the schedule has (`RECHECK_FRAMES`).
pub(super) const LOOKS: usize = 5;

/// The first look that is late: the memory changed 16 frames or more after the upload (looks 0 and 1 find the fill that
/// follows a view written; the title streams by the clock, not by frames).
pub(super) const LATE: usize = 2;

/// Findings by the look that made them.
pub(crate) static FOUND: [AtomicU64; LOOKS] = [const { AtomicU64::new(0) }; LOOKS];
/// Frames each finding may have been behind, summed by look: the look's gap (the frames from the look before, or from
/// the upload for the first look) is the most.
pub(crate) static BEHIND: [AtomicU64; LOOKS] = [const { AtomicU64::new(0) }; LOOKS];
/// The longest such gap met so far.
pub(crate) static BEHIND_MOST: AtomicU64 = AtomicU64::new(0);
/// Findings by the windows that differ, as a mask (1 start, 2 middle, 4 end; 0: no baseline for the slot).
pub(crate) static WINDOWS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Slots found changed by a late look (`LATE` on): the title rewrites their memory in place long after the upload.
static LATE_SLOTS: Mutex<Option<std::collections::HashSet<u32>>> = Mutex::new(None);

/// Slot `index` was found changed by a late look.
pub(super) fn note_late(index: u32) {
    LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(index);
}

/// Whether slot `index` was ever found changed by a late look.
pub(crate) fn was_late(index: u32) -> bool {
    LATE_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|slots| slots.contains(&index))
}

/// `VICTORY_TEX_RECHECK_LATE=<frames>` (on by default since integ46f: 120; `=0` turns it off; `=1`: 120): a slot found
/// changed late keeps being looked at that often while it is resident, after the schedule's last look, instead of never again
/// (a write after the fifth look was never found).
///
/// Live in the A/B, but its unset value is the default now, so a phase is off only with `=0`: `VICTORY_AB=10,VICTORY_TEX_RECHECK_LATE=0`
/// has its A phases on and its B phases off.
pub(super) fn late_every() -> Option<u64> {
    crate::ab::live_value!("VICTORY_TEX_RECHECK_LATE", Option<u64>, late_every_of)
}

/// The looks' period in frames for the text of the variable (`None`: not set, the default 120); 0 is off, a text that is not a
/// number is off as it was.
pub(crate) fn late_every_of(text: Option<&str>) -> Option<u64> {
    let Some(text) = text else { return Some(LATE_DEFAULT) };
    text.trim().parse::<u64>().ok().filter(|&n| n > 0).map(|n| if n == 1 { LATE_DEFAULT } else { n })
}

/// The period of [`late_every`] when the variable is not set.
const LATE_DEFAULT: u64 = 120;

/// What [`late_every`] says for the state of the process, for the line of defaults: the frames, 0 when off.
pub(crate) fn late_every_frames() -> u64 {
    late_every().unwrap_or(0)
}

/// Whether the bookkeeping of the texture pass that only feeds counters is done (TEXIDX1/TEXUP2): the windows' baseline of each
/// slot (which windows of the fingerprint changed), and the cause of each upload. Off by default: a lock of the map on every upload
/// with memory and every look, and two locks of the texture queue per due slot, were paid by every run for numbers nobody read.
/// On only with `VICTORY_RECHECK_REPORT=all` (NOT with the levels, which are on by default since integ46f and do not read
/// them); the counts of findings by look stay on.
pub(super) fn tracked() -> bool {
    report_all()
}

/// The fingerprint's windows when the slot was last uploaded or found changed.
static BASELINE: Mutex<Option<HashMap<u32, [u64; 3]>>> = Mutex::new(None);

/// Slot `index`'s windows now are `parts`, as of its upload (or of the finding that uploaded it again).
pub(super) fn baseline(index: u32, parts: [u64; 3]) {
    if tracked() {
        set_baseline(index, parts);
    }
}

fn set_baseline(index: u32, parts: [u64; 3]) {
    BASELINE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(index, parts);
}

/// The windows of slot `index` as they were taken last, and that is replaced by `now`.
pub(super) fn swap_baseline(index: u32, now: [u64; 3]) -> Option<[u64; 3]> {
    if !tracked() {
        return None;
    }
    swap_at(index, now)
}

fn swap_at(index: u32, now: [u64; 3]) -> Option<[u64; 3]> {
    BASELINE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(index, now)
}

/// The mask of the windows that differ (1 start, 2 middle, 4 end); 0 if there is no `before`.
pub(super) fn windows_differing(before: Option<[u64; 3]>, now: [u64; 3]) -> u8 {
    before.map_or(0, |old| (0..3).filter(|&k| old[k] != now[k]).fold(0, |mask, k| mask | 1 << k))
}

/// The most frames a texture found by look `looks` can have shown old bytes: the look's own gap, which is the frames
/// since the upload for the first look and the schedule's wait for the others.
pub(super) fn gap(looks: usize, since_upload: u64, schedule: &[u64]) -> u64 {
    if looks == 0 { since_upload } else { schedule.get(looks).copied().unwrap_or(0) }
}

/// What a finding gets in the log: its level and whether it is logged at all. `n` is the findings of its class so far
/// (this one not counted). Late findings are a warning, the first few and then one in a thousand; early ones are
/// information, the first few and then one in five thousand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Report {
    Quiet,
    Info,
    Warn,
}

pub(super) fn report(looks: usize, n: u64, all: bool) -> Report {
    if all {
        return Report::Warn;
    }
    if looks >= LATE {
        if n < 16 || n.is_multiple_of(1000) { Report::Warn } else { Report::Quiet }
    } else if n < 8 || n.is_multiple_of(5000) {
        Report::Info
    } else {
        Report::Quiet
    }
}

/// `VICTORY_RECHECK_REPORT=all`: every finding up to the old limits is a warning, as before.
pub(super) fn report_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RECHECK_REPORT").is_ok_and(|v| v.trim() == "all"))
}

/// Counts a finding by look `looks` that was `gap` frames behind at most, with the windows `mask` that differ. Returns
/// the findings of its class before this one (late and early ones are counted apart).
pub(super) fn count(looks: usize, gap: u64, mask: u8) -> u64 {
    let look = looks.min(LOOKS - 1);
    FOUND[look].fetch_add(1, Ordering::Relaxed);
    BEHIND[look].fetch_add(gap, Ordering::Relaxed);
    BEHIND_MOST.fetch_max(gap, Ordering::Relaxed);
    WINDOWS[usize::from(mask & 7)].fetch_add(1, Ordering::Relaxed);
    let class = if look >= LATE { LATE..LOOKS } else { 0..LATE };
    class.map(|k| FOUND[k].load(Ordering::Relaxed)).sum::<u64>() - 1
}

/// The line of the memory report: findings by look, how far behind, and which windows changed.
pub(crate) fn line() -> String {
    let found: Vec<u64> = FOUND.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let behind: Vec<String> = FOUND
        .iter()
        .zip(&BEHIND)
        .map(|(n, b)| match n.load(Ordering::Relaxed) {
            0 => "-".to_string(),
            n => format!("{:.0}", b.load(Ordering::Relaxed) as f64 / n as f64),
        })
        .collect();
    let windows: Vec<u64> = WINDOWS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "textures picked by index found changed after their upload with nothing to tell of it, since the start, by the \
         look that found them (4, 16, 56, 176, 576 frames after the upload): {found:?}, at most {behind:?} frames behind \
         on average, the longest {}; by the windows of the fingerprint that differ (none known, start, middle, \
         start+middle, end, start+end, middle+end, all): {windows:?}",
        BEHIND_MOST.load(Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_TEX_RECHECK_LATE` is 120 frames unless its variable says otherwise, and off with `0` (integ46f).
    #[test]
    fn the_late_looks_are_on_by_default_and_off_with_zero() {
        assert_eq!(late_every_of(None), Some(120));
        assert_eq!(late_every_of(Some("1")), Some(120));
        assert_eq!(late_every_of(Some("60")), Some(60));
        assert_eq!(late_every_of(Some("0")), None);
        assert_eq!(late_every_of(Some("many")), None);
        if std::env::var_os("VICTORY_TEX_RECHECK_LATE").is_none() && std::env::var_os("VICTORY_AB").is_none() {
            assert_eq!(late_every(), Some(120));
            assert_eq!(late_every_frames(), 120);
        }
    }

    #[test]
    fn the_windows_that_differ_are_a_mask() {
        let a = [1, 2, 3];
        assert_eq!(windows_differing(None, a), 0);
        assert_eq!(windows_differing(Some(a), a), 0);
        assert_eq!(windows_differing(Some(a), [9, 2, 3]), 1);
        assert_eq!(windows_differing(Some(a), [1, 9, 3]), 2);
        assert_eq!(windows_differing(Some(a), [1, 2, 9]), 4);
        assert_eq!(windows_differing(Some(a), [9, 9, 9]), 7);
    }

    #[test]
    fn the_baseline_of_a_slot_is_what_was_taken_last() {
        assert_eq!(swap_at(0xdead_0001, [1, 2, 3]), None);
        assert_eq!(swap_at(0xdead_0001, [4, 5, 6]), Some([1, 2, 3]));
        set_baseline(0xdead_0001, [7, 8, 9]);
        assert_eq!(swap_at(0xdead_0001, [0, 0, 0]), Some([7, 8, 9]));
    }

    #[test]
    fn nothing_is_kept_while_the_counters_of_the_windows_are_off() {
        // (The test process does not set `VICTORY_RECHECK_REPORT`.)
        assert!(!tracked());
        baseline(0xdead_0002, [1, 2, 3]);
        assert_eq!(swap_baseline(0xdead_0002, [4, 5, 6]), None);
        assert_eq!(swap_at(0xdead_0002, [4, 5, 6]), None);
    }

    #[test]
    fn a_finding_is_behind_by_its_looks_gap() {
        let schedule = [4, 12, 40, 120, 400];
        assert_eq!(gap(0, 7, &schedule), 7, "the first look: since the upload");
        assert_eq!(gap(1, 99, &schedule), 12);
        assert_eq!(gap(4, 99, &schedule), 400);
        assert_eq!(gap(9, 99, &schedule), 0, "no such look");
    }

    #[test]
    fn only_the_late_findings_are_a_warning_and_few_of_them_are_logged() {
        assert_eq!(report(0, 0, false), Report::Info);
        assert_eq!(report(1, 7, false), Report::Info);
        assert_eq!(report(1, 8, false), Report::Quiet);
        assert_eq!(report(1, 5000, false), Report::Info);
        assert_eq!(report(2, 0, false), Report::Warn);
        assert_eq!(report(4, 15, false), Report::Warn);
        assert_eq!(report(3, 16, false), Report::Quiet);
        assert_eq!(report(3, 1000, false), Report::Warn);
        assert_eq!(report(0, 12345, true), Report::Warn, "the old log");
    }

    #[test]
    fn a_slot_found_changed_late_is_remembered() {
        assert!(!was_late(0xdead_0002));
        note_late(0xdead_0002);
        assert!(was_late(0xdead_0002));
        assert!(!was_late(0xdead_0003));
    }

    #[test]
    fn findings_are_counted_by_class() {
        // Early and late classes are counted apart; the number returned is the class's findings before this one.
        let early = FOUND[0].load(Ordering::Relaxed) + FOUND[1].load(Ordering::Relaxed);
        let late: u64 = (LATE..LOOKS).map(|k| FOUND[k].load(Ordering::Relaxed)).sum();
        let a = count(1, 12, 4);
        let b = count(3, 120, 2);
        let c = count(7, 400, 0);
        // Other tests may count too: only what this one added is exact.
        assert!(a >= early);
        assert!(b >= late);
        assert!(c >= late + 1);
        assert!(BEHIND_MOST.load(Ordering::Relaxed) >= 400);
        assert!(line().contains("found changed after their upload"));
    }
}

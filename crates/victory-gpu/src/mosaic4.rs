//! MOSAIC4: two ways for a texture picked by index to learn sooner that the title filled its memory after the upload
//! (`VICTORY_RECHECK_MS`, `VICTORY_ALIAS_NOTICES`; both off by default, both live in the A/B).
//!
//! The report is the face that shows random colours or one wrong colour for seconds in the opening cutscene. MOSAIC3
//! found the two places where the code is slow to notice a fill (`tasks/mosaic3.md`):
//! - The looks at an uploaded texture (a 48 KiB fingerprint of its memory) come 4, 12, 40, 120 and 400 FRAMES after the
//!   one before. In the cutscene a frame takes 240 ms, so the gaps are 1, 2.9, 9.6, 29 and 96 seconds, and a fill the
//!   title finishes 14 s after the upload is found 28 s late. [`gap_ms`] is a schedule in milliseconds: a look is due when
//!   its frames have passed OR its time has, whichever is first, so at 10 ms a frame nothing changes before the first
//!   five looks, and at 240 ms the gaps stay under ten seconds. The late looks (`VICTORY_TEX_RECHECK_LATE`, every 120
//!   frames after a slot was found changed late) have a time of their own, [`late_ms`].
//! - A write the runtime notes by address (a file read, a landing of what shaders wrote) makes due the slots whose texture
//!   lies at that address, and not those that show the same pages at another address. [`ALIAS`] counts what
//!   `HostHeap::texture_slots_remapped` does about it when `VICTORY_ALIAS_NOTICES=1`.
//!
//! The looks that are due only by their time are taken in a pass by a budget ([`budget`], on-screen slots first, then the
//! longest overdue), so a slow frame that has many of them does not pay for all at once.

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// `VICTORY_RECHECK_MS=1`: the looks are also due by time ([`gap_ms`]). Live in the A/B.
pub(crate) fn clock_on() -> bool {
    #[cfg(test)]
    if TEST_FORCE[0].load(Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_RECHECK_MS")
}

/// `VICTORY_ALIAS_NOTICES=1`: a write noted at one address makes due the slots at the other addresses of the same pages.
/// Live in the A/B.
pub(crate) fn alias_on() -> bool {
    #[cfg(test)]
    if TEST_FORCE[1].load(Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_ALIAS_NOTICES")
}

/// A test turns a switch on for the process (the variables are read once).
#[cfg(test)]
pub(crate) static TEST_FORCE: [std::sync::atomic::AtomicBool; 2] =
    [const { std::sync::atomic::AtomicBool::new(false) }; 2];

/// Milliseconds since each upload for the looks, by default: 0.25, 0.75, 2, 4, 8, 14, 22, 32 and 60 s. The first five are
/// where the frame schedule has looks too (4, 16, 56, 176, 576 frames: at 80 ms a frame 0.3, 1.3, 4.5, 14, 46 s); the rest
/// is what the frame schedule does not have, for a title that fills a face later than that.
pub(crate) const DEFAULT_TABLE_MS: [u64; 9] = [
    250, 750, 2_000, 4_000, 8_000, 14_000, 22_000, 32_000, 60_000,
];

/// The table of the text of `VICTORY_RECHECK_TABLE_MS` (`None`: not set): whole milliseconds since the upload, comma
/// separated, strictly rising, 1 to 16 of them; anything else is the default.
pub(crate) fn parse_table(text: Option<&str>) -> Vec<u64> {
    let parsed = text.and_then(|t| {
        t.split(',')
            .map(|p| p.trim().parse::<u64>().ok())
            .collect::<Option<Vec<_>>>()
    });
    match parsed {
        Some(v) if (1..=16).contains(&v.len()) && v[0] > 0 && v.windows(2).all(|w| w[0] < w[1]) => {
            v
        }
        _ => DEFAULT_TABLE_MS.to_vec(),
    }
}

/// The gaps between looks (the first from the upload) of a table of times since the upload.
pub(crate) fn gaps_of(table: &[u64]) -> Vec<u64> {
    table
        .iter()
        .enumerate()
        .map(|(k, &t)| t - if k == 0 { 0 } else { table[k - 1] })
        .collect()
}

/// The gap in ms before look `n` (0: the first, from the upload; `n`: from the look before it), `None` past the table.
pub(crate) fn gap_ms(n: usize) -> Option<u64> {
    static GAPS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    GAPS.get_or_init(|| {
        gaps_of(&parse_table(
            std::env::var("VICTORY_RECHECK_TABLE_MS").ok().as_deref(),
        ))
    })
    .get(n)
    .copied()
}

/// Ms between the late looks at a slot that was found changed late (`VICTORY_RECHECK_LATE_MS`, 8000; `0` none). The
/// frame schedule's is 120 frames, 8 s at 66 ms a frame. Only with the clock on.
pub(crate) fn late_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| late_ms_of(std::env::var("VICTORY_RECHECK_LATE_MS").ok().as_deref()))
}

pub(crate) fn late_ms_of(text: Option<&str>) -> Option<u64> {
    match text.map(|t| t.trim().parse::<u64>()) {
        None => Some(8_000),
        Some(Ok(0)) | Some(Err(_)) => None,
        Some(Ok(ms)) => Some(ms),
    }
}

/// The most looks due only by their time that one pass takes (`VICTORY_RECHECK_BUDGET`, 512): a look reads 48 KiB.
pub(crate) fn budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_RECHECK_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(512)
    })
}

/// A clock for the looks: milliseconds since the first call, plus one, so that no moment is 0 (0 is "no time").
pub(crate) fn clock() -> u64 {
    crate::host::now_ms() + 1
}

/// When a look is due: in `frames` more frames (`None`: not by frames) and `ms` more milliseconds (`None`: not by
/// time), as the (frame, moment) the queue keeps; a look with neither is the end of the schedule.
pub(crate) fn due(frames: Option<u64>, ms: Option<u64>, frame: u64, clock: u64) -> (u64, u64) {
    (
        frames.map_or(u64::MAX, |w| frame + w),
        ms.map_or(0, |g| clock + g),
    )
}

/// Looks taken by their time alone (due before their frames), and looks left for a later pass by the budget.
pub(crate) static LOOKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Since the start, for `VICTORY_ALIAS_NOTICES`: written ranges of a pass that had pages shown at other addresses; ranges
/// at those other addresses given to the slot search; slots made due only by them (not due by the address written);
/// microseconds the expansion took.
pub(crate) static ALIAS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Of the slots made due only by an alias, those the pass served, and those it uploaded bytes for (the rest found the
/// memory as the host copy held it).
pub(crate) static SERVED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Late findings the instrument looked at ([`late_log_gate`]), and those whose pages are shown at other addresses.
pub(crate) static LATE_SEEN: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Slots made due only by an alias that no pass has served yet.
static PENDING: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
static PENDING_N: AtomicUsize = AtomicUsize::new(0);

/// `slots` were made due only by an alias.
pub(crate) fn alias_made_due(slots: &[u32]) {
    let mut set = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(HashSet::new);
    if set.len() > 1 << 16 {
        set.clear();
    }
    set.extend(slots.iter().copied());
    PENDING_N.store(set.len(), Relaxed);
}

/// Whether some slot made due by an alias waits for its pass (a load: asked for every slot the pass serves).
pub(crate) fn alias_pending() -> bool {
    PENDING_N.load(Relaxed) != 0
}

/// The pass served slot `index`: `uploaded` bytes went to the card, or none did.
pub(crate) fn alias_served(index: u32, uploaded: bool) {
    let mut set = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(set) = set.as_mut() else { return };
    if set.remove(&index) {
        SERVED[0].fetch_add(1, Relaxed);
        SERVED[1].fetch_add(u64::from(uploaded), Relaxed);
        PENDING_N.store(set.len(), Relaxed);
    }
}

/// Which late findings the instrument describes: the first 24, then one in 256.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn late_log_gate() -> bool {
    let n = LATE_SEEN[0].fetch_add(1, Relaxed);
    n < 24 || n.is_multiple_of(256)
}

/// The addresses of the pages a late finding's texture shows at other addresses too, as the log says them: up to four
/// pages with up to four other addresses each.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn describe(shown: &[(usize, Vec<usize>)]) -> String {
    let mut text = String::new();
    for (page, others) in shown.iter().take(4) {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&format!("{page:#x}->["));
        for (k, other) in others.iter().take(4).enumerate() {
            if k > 0 {
                text.push(',');
            }
            text.push_str(&format!("{other:#x}"));
        }
        if others.len() > 4 {
            text.push_str(&format!(",+{}", others.len() - 4));
        }
        text.push(']');
    }
    if shown.len() > 4 {
        text.push_str(&format!(" +{} pages", shown.len() - 4));
    }
    text
}

/// Whether the memory line has something to say of this module.
pub(crate) fn used() -> bool {
    clock_on()
        || alias_on()
        || LATE_SEEN[0].load(Relaxed) != 0
        || LOOKS
            .iter()
            .chain(ALIAS.iter())
            .any(|c| c.load(Relaxed) != 0)
}

/// The memory line's text.
pub(crate) fn line() -> String {
    let [timed, deferred] = [0, 1].map(|i| LOOKS[i].load(Relaxed));
    let [ranges, expanded, slots, us] = [0, 1, 2, 3].map(|i| ALIAS[i].load(Relaxed));
    let [served, uploaded] = [0, 1].map(|i| SERVED[i].load(Relaxed));
    let [seen, aliased] = [0, 1].map(|i| LATE_SEEN[i].load(Relaxed));
    format!(
        "mosaic4: looks by the clock (VICTORY_RECHECK_MS={}): {timed} looks taken by their time alone, {deferred} left for a \
         later pass by the budget of {}; alias notices (VICTORY_ALIAS_NOTICES={}): {ranges} written ranges had pages shown \
         elsewhere, {expanded} ranges at those addresses, {slots} slots made due only by them ({served} served, {uploaded} \
         of them uploaded), {:.1} ms; late findings described: {seen} seen, {aliased} with pages shown elsewhere",
        u8::from(clock_on()),
        budget(),
        u8::from(alias_on()),
        us as f64 / 1e3,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_the_default_unless_the_text_is_a_rising_list_of_milliseconds() {
        assert_eq!(parse_table(None), DEFAULT_TABLE_MS);
        assert_eq!(parse_table(Some("100, 300,1000")), [100, 300, 1000]);
        for odd in ["", "0,5", "5,5", "9,3", "a,b", "1,,2"] {
            assert_eq!(parse_table(Some(odd)), DEFAULT_TABLE_MS, "{odd:?}");
        }
        assert_eq!(gaps_of(&[250, 750, 2000]), [250, 500, 1250]);
        assert_eq!(late_ms_of(None), Some(8000));
        assert_eq!(late_ms_of(Some("3000")), Some(3000));
        assert_eq!(late_ms_of(Some("0")), None);
    }

    #[test]
    fn a_look_is_due_by_frames_and_by_time_and_the_end_has_neither() {
        assert_eq!(due(Some(4), Some(250), 10, 1000), (14, 1250));
        assert_eq!(due(Some(4), None, 10, 1000), (14, 0));
        assert_eq!(due(None, Some(250), 10, 1000), (u64::MAX, 1250));
        assert_eq!(gap_ms(0), Some(250));
        assert_eq!(gap_ms(DEFAULT_TABLE_MS.len()), None);
    }

    #[test]
    fn the_description_of_aliases_is_short() {
        assert_eq!(
            describe(&[(0x10000, vec![0x20000, 0x30000])]),
            "0x10000->[0x20000,0x30000]"
        );
        let many: Vec<(usize, Vec<usize>)> = (1..=6)
            .map(|k| (k << 16, (1..=6).map(|j| j << 20).collect()))
            .collect();
        let text = describe(&many);
        assert!(
            text.contains(",+2]") && text.ends_with(" +2 pages"),
            "{text}"
        );
    }

    #[test]
    fn the_late_instrument_logs_the_first_few_and_then_one_in_256() {
        let before = LATE_SEEN[0].load(Relaxed);
        let logged = (0..1000).filter(|_| late_log_gate()).count();
        assert!(logged < 1000 && logged >= 3, "{logged}");
        assert!(LATE_SEEN[0].load(Relaxed) >= before + 1000);
    }

    #[test]
    fn slots_made_due_by_an_alias_are_counted_when_served() {
        alias_made_due(&[900_001, 900_002]);
        assert!(alias_pending());
        let served = SERVED[0].load(Relaxed);
        alias_served(900_001, true);
        alias_served(900_003, true);
        assert!(SERVED[0].load(Relaxed) > served);
        alias_served(900_002, false);
    }
}

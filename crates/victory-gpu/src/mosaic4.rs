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
//! The looks that are due only by their time are taken in a pass by a budget ([`budget_now`]: more of them in a slow
//! frame), the young chains first (the first looks after an upload are where a late fill is caught), then the longest
//! overdue; a look is not stopped by the pass's byte budget of uploads (only an upload is). The expansion of a written
//! range to the other addresses of its pages is bounded per pass ([`ALIAS_PAGES`]) and filtered to the memory the placed
//! textures lie in ([`expand`]).

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// `VICTORY_RECHECK_MS`: 0 off; 1 the looks of every uploaded texture are also due by time ([`gap_ms`]); 2 only those of
/// the SUSPICIOUS ones are (a source that was blank at its upload, or noisy by the MOSAIC score, and a slot on screen or
/// found changed late), by the dense table ([`blank_gap_ms`]); the others keep the frame schedule. Live in the A/B.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    match TEST_FORCE[0].load(Relaxed) {
        1 => return 1,
        2 => return 0,
        3 => return 2,
        _ => {}
    }
    crate::ab::live_value!("VICTORY_RECHECK_MS", u8, mode_of)
}

pub(crate) fn mode_of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => UNSET,
    }
}

/// What `VICTORY_RECHECK_MS` is when nothing sets it: 2 since integ55 (MOSAIC6: 0 of 6 face defects with the switches of this
/// file on, against 3 of 6 without, no cost in the day), as before (0) in this crate's own tests. `=0` turns it off.
const UNSET: u8 = if cfg!(test) { 0 } else { 2 };

/// Whether the looks have a clock at all ([`mode`] 1 or 2).
pub(crate) fn clock_on() -> bool {
    mode() != 0
}

/// `VICTORY_TEX_WATCH_UPLOAD=1`: a suspicious source is armed on the write watch (`crate::texwatch`, as `VICTORY_TEX_WATCH`
/// arms a slot) at its upload, so that a CPU fill of its memory is told at once. Live in the A/B.
pub(crate) fn watch_upload_on() -> bool {
    #[cfg(test)]
    match TEST_FORCE[2].load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag_bundle!("VICTORY_TEX_WATCH_UPLOAD")
}

/// `VICTORY_BLANK_DEFER=1`: a texture whose source is blank at its first upload is not uploaded yet; it is looked at again
/// every [`DEFER_GAP_MS`] and uploaded as it is after [`DEFER_MS`]. Live in the A/B.
pub(crate) fn defer_on() -> bool {
    #[cfg(test)]
    match TEST_FORCE[3].load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag_bundle!("VICTORY_BLANK_DEFER")
}

/// `VICTORY_UPLOAD_STABLE=1`: a texture that was uploaded is uploaded again only when its memory reads the same at two
/// looks a short interval apart ([`STABLE_GAP_MS`]), not at the first change seen (a copy made while the title is still
/// filling the memory is a mosaic of its own), or after [`STABLE_MS`] of change. Live in the A/B.
pub(crate) fn stable_on() -> bool {
    #[cfg(test)]
    match TEST_FORCE[4].load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag_bundle!("VICTORY_UPLOAD_STABLE")
}

/// `VICTORY_SEEN_DENSE=1` (MOSAIC9, off by default, live in the A/B): a texture of at least [`dense_min_bytes`] whose source
/// was neither blank nor noisy at its upload gets the same follow-up a blank or noisy one gets (the dense table
/// [`blank_gap_ms`] and the write watch armed at the upload), within caps of its own ([`PASS`], and `texwatch`'s share of
/// the arms of a pass), and its dense looks also compare the WHOLE memory against what it read at the upload ([`full_on`]),
/// which the three 16 KiB windows of a look cannot do. Needs the clock ([`clock_on`]).
pub(crate) fn seen_dense_on() -> bool {
    #[cfg(test)]
    match TEST_FORCE[5].load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag!("VICTORY_SEEN_DENSE")
}

/// The least bytes of a texture [`seen_dense_on`] follows (`VICTORY_SEEN_DENSE_MIN_KB`, 512: a 1024x1024 BC1 with its mips is
/// 700,416 bytes), and the most whose whole memory a dense look compares (8 MiB: a bigger one keeps the windows).
pub(crate) fn dense_min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_SEEN_DENSE_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(512)
            << 10
    })
}
pub(crate) const DENSE_FULL_MAX_BYTES: u64 = 8 << 20;

/// The looks (0-based index in the dense table: 0.25, 0.75, 2, 4, 6, 8, 10 ... s) at which a marked slot compares its whole memory
/// (`VICTORY_SEEN_DENSE_FULL_AT`, a comma list, or `all`; default 1,2,3,6,12: 0.75, 2, 4, 10 and 22 s). MOS9: the compare found
/// what the windows missed in about 2 % of its runs and cost 8-9 s of the pass thread a process at every look; the finds are
/// counted by look ([`FULL_FOUND_AT`]) to say where to put them.
pub(crate) fn full_look(look: u8) -> bool {
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let mask = *MASK
        .get_or_init(|| full_mask(std::env::var("VICTORY_SEEN_DENSE_FULL_AT").ok().as_deref()));
    look < 32 && mask >> look & 1 == 1
}

pub(crate) fn full_mask(text: Option<&str>) -> u32 {
    const DEFAULT: u32 = 1 << 1 | 1 << 2 | 1 << 3 | 1 << 6 | 1 << 12;
    match text.map(str::trim) {
        None | Some("") => DEFAULT,
        Some("all") => u32::MAX,
        Some(list) => {
            let parsed: Option<Vec<u32>> = list
                .split(',')
                .map(|p| p.trim().parse::<u32>().ok().filter(|&k| k < 32))
                .collect();
            match parsed {
                Some(v) if !v.is_empty() => v.iter().fold(0, |m, &k| m | 1 << k),
                _ => DEFAULT,
            }
        }
    }
}

/// Changes only the whole compare saw, by the look (the table's index) it was made at.
pub(crate) static FULL_FOUND_AT: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

/// Whether the dense looks of a followed texture compare its whole memory (`VICTORY_SEEN_DENSE_FULL=0` keeps the windows
/// only; read once).
pub(crate) fn full_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEEN_DENSE_FULL").is_none_or(|v| v != "0"))
}

/// The caps of one pass for [`seen_dense_on`]: slots given the dense table (`VICTORY_SEEN_DENSE_SLOTS`, 32: the 20 looks of
/// each are budgeted with the blank ones'), the bytes the whole-memory compares of the looks of the pass read
/// (`VICTORY_SEEN_DENSE_MB`, 8 MiB: about a millisecond), and, apart from those, the bytes of the baselines digested before
/// the uploads of the pass (`VICTORY_SEEN_DENSE_UP_MB`, 16 MiB). The arms on the write watch have their own share in `texwatch`.
pub(crate) fn dense_caps() -> (usize, u64, u64) {
    static CAPS: std::sync::OnceLock<(usize, u64, u64)> = std::sync::OnceLock::new();
    *CAPS.get_or_init(|| {
        let get = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(default)
        };
        (
            get("VICTORY_SEEN_DENSE_SLOTS", 32) as usize,
            get("VICTORY_SEEN_DENSE_MB", 8) << 20,
            get("VICTORY_SEEN_DENSE_UP_MB", 16) << 20,
        )
    })
}

/// What one pass has spent of the caps of [`dense_caps`] (the frame it counts for resets it).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct PassCaps {
    frame: u64,
    slots: usize,
    bytes: u64,
    up_bytes: u64,
}

impl PassCaps {
    fn at(&mut self, frame: u64) {
        if self.frame != frame {
            *self = PassCaps {
                frame,
                ..PassCaps::default()
            };
        }
    }

    /// One more slot given the dense table in the pass of `frame`, if fewer than `most` were.
    pub(crate) fn take_slot(&mut self, frame: u64, most: usize) -> bool {
        self.at(frame);
        if self.slots >= most {
            return false;
        }
        self.slots += 1;
        true
    }

    /// `bytes` more read by the compares of the looks of the pass of `frame`, if they fit in `most` (the first of a pass
    /// always does: a texture bigger than the cap would never be compared otherwise).
    pub(crate) fn take_bytes(&mut self, frame: u64, bytes: u64, most: u64) -> bool {
        self.at(frame);
        if self.bytes != 0 && self.bytes + bytes > most {
            return false;
        }
        self.bytes += bytes;
        true
    }

    /// The same for the baselines digested before the uploads of the pass: a budget apart from the looks' (a loading burst of
    /// uploads must not leave the looks without theirs, nor the other way round).
    pub(crate) fn take_upload_bytes(&mut self, frame: u64, bytes: u64, most: u64) -> bool {
        self.at(frame);
        if self.up_bytes != 0 && self.up_bytes + bytes > most {
            return false;
        }
        self.up_bytes += bytes;
        true
    }
}

pub(crate) static PASS: Mutex<PassCaps> = Mutex::new(PassCaps {
    frame: 0,
    slots: 0,
    bytes: 0,
    up_bytes: 0,
});

/// Whether a source of `len` bytes is one [`seen_dense_on`] follows or marks for the whole-memory compare: the switch is on,
/// the clock is on, and the texture is big enough.
pub(crate) fn big(len: u64) -> bool {
    seen_dense_on() && clock_on() && len >= dense_min_bytes()
}

/// A big source that is not suspicious, uploaded in the pass of `frame`, is given the dense table (and counted) if the pass
/// has slots left of its cap.
pub(crate) fn promote(frame: u64) -> bool {
    let ok = PASS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_slot(frame, dense_caps().0);
    SEEN[if ok { 0 } else { 1 }].fetch_add(1, Relaxed);
    ok
}

/// What an upload of a source does to the dense follow of its slot: `(promoted, marked)`. `promoted`: the slot has the dense
/// table although its source was not suspicious; `marked`: the slot keeps the digest of its whole memory for the looks to
/// compare (a big blank or noisy source is marked, not promoted). `baseline_ok`: the digest was taken (or is not asked
/// for). `slot` asks for a slot of the cap of the pass: not asked for a slot that is marked already (a chain is never dropped
/// by the cap at its re-upload), and not at all when there is no baseline (a chain that cannot compare is not worth a slot).
pub(crate) fn follow(
    big: bool,
    suspicious: bool,
    marked: bool,
    baseline_ok: bool,
    slot: impl FnOnce() -> bool,
) -> (bool, bool) {
    if !big || !baseline_ok {
        return (false, false);
    }
    if suspicious {
        return (false, true);
    }
    if marked {
        SEEN[18].fetch_add(1, Relaxed);
        return (true, true);
    }
    let ok = slot();
    (ok, ok)
}

/// The print the stability hold of a re-upload is given at a look: the fingerprint of the three windows, or, when only the
/// whole-memory compare saw the change, the digest of the whole memory (the windows' print is the same at every sight of a
/// fill they cannot see, so a hold given it would take the memory for one that stopped moving).
pub(crate) fn hold_print(windows: u64, whole: Option<u64>) -> u64 {
    whole.unwrap_or(windows)
}

/// Whether the dense look of the pass of `frame` may read `len` bytes for a whole-memory compare ([`SEEN`] counts it).
pub(crate) fn full_take(len: u64, frame: u64) -> bool {
    if !full_on() || len == 0 || len > DENSE_FULL_MAX_BYTES {
        return false;
    }
    let ok = PASS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_bytes(frame, len, dense_caps().1);
    if !ok {
        SEEN[12].fetch_add(1, Relaxed);
    }
    ok
}

/// Whether the pass of `frame` may digest `len` bytes as the baseline of an upload (the budget of the uploads, [`SEEN`]
/// counts it).
pub(crate) fn baseline_take(len: u64, frame: u64) -> bool {
    if len == 0 || len > DENSE_FULL_MAX_BYTES {
        return false;
    }
    let ok = PASS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_upload_bytes(frame, len, dense_caps().2);
    SEEN[if ok { 16 } else { 17 }].fetch_add(1, Relaxed);
    ok
}

/// MOSAIC9's counters (`VICTORY_SEEN_DENSE`; 14 and 15 count whatever the switch says, to compare arms): 0 slots given the
/// dense table at an upload, 1 not given it for the cap of the pass; 2 arms on the write watch (made at the first clean look
/// of a followed slot), 3 left for the caps of the pass (retried at the next look), 4 not watchable, 5 arms released (the
/// chain ended, the slot left the dense set, or the total cap); 6, 7, 8, 9 changes found by the 1st, 2nd, 3rd and later look
/// of a marked slot (a followed one, or a big blank or noisy one); 10 whole-memory compares made, 11 changes the compare
/// found that the three windows had not (the upload that followed it); 12 compares not made for the byte cap of the looks of
/// the pass; 13 ns the compares and the baselines took; 14 findings by a look of a texture of 512 KiB or more at least
/// [`LATE_FRAMES`] frames after its upload, 15 the same found by the write watch's notice; 16 baselines digested before an
/// upload, 17 refused by the budget of the uploads' baselines; 18 re-uploads of a marked slot that kept its chain without
/// asking the slot cap; 19 looks of the dense chains handed to the passes, 20 left for a later pass by THEIR budget
/// ([`dense_looks_budget`]), 21 the oldest of those left, in ms overdue at its worst.
pub(crate) static SEEN: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];

/// Frames after its upload from which a finding is LATE for [`note_late_big`]: the third look of the frame schedule (4 + 12 +
/// 40), the same age in both arms.
pub(crate) const LATE_FRAMES: u64 = 56;

/// Whether a finding of a texture of `len` bytes `age` frames after its upload is a late finding of a big texture.
pub(crate) fn is_late_big(len: u64, age: u64) -> bool {
    len >= 512 << 10 && age >= LATE_FRAMES
}

/// A finding of a texture of `len` bytes, `age` frames after its upload, by a look (`watch`: false) or by the watch's notice.
pub(crate) fn note_late_big(len: u64, age: u64, watch: bool) {
    if is_late_big(len, age) {
        SEEN[14 + usize::from(watch)].fetch_add(1, Relaxed);
    }
}

/// The interval between the two looks of [`stable_on`], the least between them, and how long a memory may keep changing
/// before it is uploaded as it is.
pub(crate) const STABLE_GAP_MS: u64 = 100;
pub(crate) const STABLE_LEAST_MS: u64 = 50;
pub(crate) const STABLE_MS: u64 = 2_000;

/// Re-uploads held for stability: first sights of a change (waited); looks that found the memory still changing; confirmed
/// by two equal looks (uploaded); uploaded for the limit.
pub(crate) static STABLE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A texture that reached the limit of [`STABLE_MS`] once is STREAMING: for [`STREAM_MS`] it is uploaded without waiting for
/// a second sight, but at most once every [`STREAM_GAP_MS`] (a texture the title rewrites every frame, a video or a
/// progressive fill, would otherwise never be uploaded while notices keep coming, or only every 2 s).
pub(crate) const STREAM_MS: u64 = 10_000;
pub(crate) const STREAM_GAP_MS: u64 = 250;

/// How long a blank source waits for the title to fill it before it is uploaded as it is (black textures exist), and the
/// gap between the looks meanwhile.
pub(crate) const DEFER_MS: u64 = 2_000;
pub(crate) const DEFER_GAP_MS: u64 = 250;
/// Only a source of all zeros (not one repeated word: a flat colour is a picture) and of at least this many bytes is put
/// off, and at most this many slots at a time (a load has thousands of blank textures).
pub(crate) const DEFER_MIN_BYTES: u64 = 64 << 10;
pub(crate) const DEFER_MOST: usize = 256;

/// `VICTORY_ALIAS_NOTICES=1`: a write noted at one address makes due the slots at the other addresses of the same pages.
/// Live in the A/B.
pub(crate) fn alias_on() -> bool {
    #[cfg(test)]
    match TEST_FORCE[1].load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag!("VICTORY_ALIAS_NOTICES")
}

/// A test sets a switch for the process (the variables are read once): 0 as the environment says, 1 on, 2 off (3: the
/// mode 2 of the first). In the order of [`mode`], [`alias_on`], [`watch_upload_on`], [`defer_on`], [`stable_on`],
/// [`seen_dense_on`], [`dense_arms_on`].
#[cfg(test)]
pub(crate) static TEST_FORCE: [std::sync::atomic::AtomicU8; 7] =
    [const { std::sync::atomic::AtomicU8::new(0) }; 7];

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

/// The looks at a texture uploaded from blank memory (zeros: not filled by the title yet), as times since the upload: 0.25,
/// 0.75 and 2 s, then every 2 s to 30 s, then every 10 s to 60 s. Such a texture is the common case of the mosaic ("uploaded
/// before the title filled it"), followed as MOSAIC=2 follows a noisy source, but by time and for a minute.
pub(crate) const BLANK_TABLE_MS: [u64; 20] = [
    250, 750, 2_000, 4_000, 6_000, 8_000, 10_000, 12_000, 14_000, 16_000, 18_000, 20_000, 22_000,
    24_000, 26_000, 28_000, 30_000, 40_000, 50_000, 60_000,
];

/// The gap in ms before look `n` of a texture uploaded from blank memory.
pub(crate) fn blank_gap_ms(n: usize) -> Option<u64> {
    static GAPS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    GAPS.get_or_init(|| gaps_of(&BLANK_TABLE_MS))
        .get(n)
        .copied()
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

/// The budget of a pass whose frame took `frame_ms` since the pass before: [`budget`], and up to four times that in a
/// slow frame (a look costs microseconds; the slow frame is the one that has the looks to make).
pub(crate) fn budget_for(frame_ms: u64) -> usize {
    budget() * (frame_ms / 32).clamp(1, 4) as usize
}

/// The most looks of the chains only `VICTORY_SEEN_DENSE` follows that one pass takes (`VICTORY_SEEN_DENSE_LOOKS`, 128), a
/// budget of their own on top of [`budget`]'s, so that a burst of young dense chains cannot make the blank and noisy chains
/// wait (MOS9: the oldest overdue look was 1.5-3.8 s with the dense chains in the one budget, 0.4-0.7 s without).
pub(crate) fn dense_looks_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_SEEN_DENSE_LOOKS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(128)
    })
}

/// [`dense_looks_budget`] for a pass whose frame took `frame_ms`: x1 to x4 as [`budget_for`].
pub(crate) fn dense_budget_for(frame_ms: u64) -> usize {
    dense_looks_budget() * (frame_ms / 32).clamp(1, 4) as usize
}

/// The budgets (the blank and noisy chains', the dense ones') for the time since the pass before, which this call notes
/// (`clock` is [`clock`]).
pub(crate) fn budgets_now(clock: u64) -> (usize, usize) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let before = LAST.swap(clock, Relaxed);
    let ms = if before == 0 {
        0
    } else {
        clock.saturating_sub(before)
    };
    (budget_for(ms), dense_budget_for(ms))
}

/// `VICTORY_SEEN_DENSE_ARMS=1`: the followed textures are also armed on the write watch (a fault on a title thread per write to a
/// watched block: 4x the faults of a run without it in MOS9). Off by default: the dense looks and the whole compare alone.
/// Read once.
pub(crate) fn dense_arms_on() -> bool {
    #[cfg(test)]
    match TEST_FORCE[6].load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEEN_DENSE_ARMS").is_some_and(|v| v == "1"))
}

/// Of the dense chains' looks, the sort key within their class: the number of looks so far, and 8 more for a texture over
/// 1.5 MiB (the face-sized ones, 1024x1024 BC1 or BC7 with their mips, are 0.7 to 1.4 MiB: they go first; the only size
/// signal there is without `VICTORY_LOD_FEEDBACK`).
pub(crate) fn dense_key(looks: u8, len: u64) -> u8 {
    looks.saturating_add(if len > 3 << 19 { 8 } else { 0 })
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

/// What the pass does after a look (`next`): the (frame, moment) of the next look and the number of clean looks so far, or
/// `None` at the end of the schedule. `mode` is [`mode`] and `suspicious` whether the slot is one that mode 2 follows by
/// the clock (its looks use the dense table [`blank_gap_ms`] in either mode). `looks` is the number of clean looks so far
/// (the look just made is the `looks`-th),
/// `late` says (asked only at the end of the table) whether the slot was ever found changed late, `every` is
/// `VICTORY_HEAP_RECHECK_EVERY`, `late_every` `VICTORY_TEX_RECHECK_LATE`, both in frames; `frames` the frame schedule.
/// The one function the pass and the tests use.
#[allow(clippy::too_many_arguments)]
pub(crate) fn next_look(
    looks: u8,
    suspicious: bool,
    late: impl FnOnce() -> bool,
    every: Option<u64>,
    late_every: Option<u64>,
    mode: u8,
    frames: &[u64],
    frame: u64,
    clock: u64,
) -> Option<((u64, u64), u8)> {
    let next = usize::from(looks) + 1;
    let gap = if suspicious {
        blank_gap_ms(next)
    } else {
        gap_ms(next)
    };
    let by_clock = mode == 1 || (mode == 2 && suspicious);
    let (by_frames, by_time) = (frames.get(next).copied(), if by_clock { gap } else { None });
    if by_frames.is_some() || by_time.is_some() {
        return Some((due(by_frames, by_time, frame, clock), looks + 1));
    }
    // The end of the schedule: the late looks of a slot that was found changed late (`VICTORY_RECHECK_MS`: by frames or
    // by `late_ms`, whichever is first), and the diagnostic every-N-frames one.
    let late = late();
    let by_frames = every.or_else(|| late_every.filter(|_| late));
    let by_time = if mode != 0 && late { late_ms() } else { None };
    (by_frames.is_some() || by_time.is_some())
        .then(|| (due(by_frames, by_time, frame, clock), looks))
}

/// Uploads from blank memory (zeros, or one repeated word); of them, found filled by a look; the ms the card showed the
/// blank ones, summed (the line says the mean).
pub(crate) static ZERO: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// More of the suspicious sources: 0 uploads whose source was noisy by the MOSAIC score; 1 found filled by the write watch
/// (a notice, `VICTORY_TEX_WATCH_UPLOAD`); 2 the ms those had shown the old bytes, summed; 3 armed at the upload; 4 not
/// armed for the cap of the pass (their looks go on); 5 not watchable; 6 first uploads put off (`VICTORY_BLANK_DEFER`);
/// 7 looks at a source that was put off; 8 of them filled before the end of the wait; 9 uploaded as they were at its end.
pub(crate) static SUSPECT: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Whether a source that is not blank is suspicious all the same for the clock: noisy by the MOSAIC score at its upload.
pub(crate) fn noisy_source(at: u64) -> bool {
    crate::mosaic::is_suspect(at)
}

/// Looks handed to the pass because they were due by their time alone; looks of that kind left for a later pass by the
/// budget; the oldest one left, in ms overdue, at its worst; the budget granted in the passes that had such looks (the line
/// says them).
pub(crate) static LOOKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Since the start, for `VICTORY_ALIAS_NOTICES`: 0, written ranges of a pass that had pages shown at other addresses; 1,
/// ranges at those addresses given to the slot search (joined); 2, slots made due only by them (not due by the address
/// written); 3, microseconds the expansion took; 4, passes that left part of the written ranges for the next one (the cap
/// [`ALIAS_PAGES`]); 5, written ranges dropped because the list was full (the oldest half goes).
pub(crate) static ALIAS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The most 64 KiB pages of written ranges one pass expands to aliases (512 MiB); the rest of a range waits for the next
/// pass. A saturated length (`fread`'s size times count) is a range to the end of the address space.
pub(crate) const ALIAS_PAGES: u64 = 8192;

/// What [`expand`] made of the written ranges.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Expanded {
    /// The ranges at the other addresses of the pages that were written, inside the placed textures' memory, joined.
    pub aliased: Vec<(u64, u64)>,
    /// The part of the written ranges not looked at (the cap): for the next pass.
    pub rest: Vec<(u64, u64)>,
    /// Written ranges that had a page shown at another address.
    pub with_aliases: u64,
}

/// The written `ranges` (address, end), expanded to the same offsets in every other view of each 64 KiB page they touch
/// (`shown`: what `inplace::shown_elsewhere` says of `[start, end)`). Only what can matter is walked: a range is clipped to
/// `views` (below and above no page is shown anywhere), at most `pages` pages are looked at (the rest of a range, and the
/// ranges after, are `rest`), and an alias outside `spanned` (the memory the placed textures lie in) is dropped. The result
/// is joined, so the slot search is one lookup a run of pages.
pub(crate) fn expand(
    ranges: &[(u64, u64)],
    views: (u64, u64),
    spanned: (u64, u64),
    mut pages: u64,
    mut shown: impl FnMut(usize, usize) -> Vec<(usize, Vec<usize>)>,
) -> Expanded {
    const PAGE: u64 = 1 << 16;
    let mut out = Expanded::default();
    for &(start, end) in ranges {
        let (start, end) = (start.max(views.0), end.min(views.1));
        if start >= end {
            continue;
        }
        let first = start & !(PAGE - 1);
        let wanted = (end - first).div_ceil(PAGE);
        if pages == 0 {
            out.rest.push((start, end));
            continue;
        }
        let take = wanted.min(pages);
        pages -= take;
        let stop = if take < wanted {
            first + take * PAGE
        } else {
            end
        };
        if stop < end {
            out.rest.push((stop, end));
        }
        let mut any = false;
        for (page, others) in shown(first as usize, stop as usize) {
            let page = page as u64;
            let (lo, hi) = (start.max(page), stop.min(page + PAGE));
            if lo >= hi {
                continue;
            }
            any = true;
            for other in others {
                let (a, b) = (other as u64 + (lo - page), other as u64 + (hi - page));
                if b > spanned.0 && a < spanned.1 {
                    out.aliased.push((a, b));
                }
            }
        }
        out.with_aliases += u64::from(any);
    }
    out.aliased.sort_unstable();
    out.aliased.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
    out
}

/// Of the slots made due only by an alias, those the pass served, and those it uploaded bytes for (the rest found the
/// memory as the host copy held it).
pub(crate) static SERVED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Late findings the instrument looked at ([`late_log_gate`]), and those whose pages are shown at other addresses.
pub(crate) static LATE_SEEN: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Slots made due only by an alias that no pass has served yet.
static PENDING: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
static PENDING_N: AtomicUsize = AtomicUsize::new(0);

/// `slots` were made due only by an alias (instrumentation of the diagnostics build: nothing otherwise).
pub(crate) fn alias_made_due(slots: &[u32]) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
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
        || ZERO[0].load(Relaxed) != 0
        || SUSPECT.iter().any(|c| c.load(Relaxed) != 0)
        || watch_upload_on()
        || defer_on()
        || stable_on()
        || seen_dense_on()
        || SEEN.iter().any(|c| c.load(Relaxed) != 0)
        || STABLE.iter().any(|c| c.load(Relaxed) != 0)
        || LOOKS
            .iter()
            .chain(ALIAS.iter())
            .any(|c| c.load(Relaxed) != 0)
}

/// The memory line's text.
pub(crate) fn line() -> String {
    let [timed, deferred, oldest, reserved] = [0, 1, 2, 3].map(|i| LOOKS[i].load(Relaxed));
    let [
        noisy,
        by_watch,
        watch_ms,
        armed,
        arm_later,
        arm_not,
        put_off,
        off_looks,
        off_filled,
        off_as_is,
    ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| SUSPECT[i].load(Relaxed));
    let retried = SUSPECT[10].load(Relaxed);
    let (faults, watch_ns) = crate::texwatch::cost();
    let [st_wait, st_moving, st_steady, st_limit, st_stream] =
        [0, 1, 2, 3, 4].map(|i| STABLE[i].load(Relaxed));
    let [ranges, expanded, slots, us, capped, dropped] =
        [0, 1, 2, 3, 4, 5].map(|i| ALIAS[i].load(Relaxed));
    let [blank, filled, blank_ms] = [0, 1, 2].map(|i| ZERO[i].load(Relaxed));
    let [served, uploaded] = [0, 1].map(|i| SERVED[i].load(Relaxed));
    let [seen, aliased] = [0, 1].map(|i| LATE_SEEN[i].load(Relaxed));
    let d = SEEN.each_ref().map(|c| c.load(Relaxed));
    let dense = format!(
        "; dense follow of the others (VICTORY_SEEN_DENSE={}, >= {} KiB): {} slots given the dense table ({} not, cap of {} a \
         pass; {} re-uploads kept their chain past the cap), baselines before the uploads {} ({} refused by the {} MiB a pass), \
         write watch {} armed at the first clean look ({} left for the caps, {} not watchable, {} released), changes found by \
         look 1 / 2 / 3 / later {} / {} / {} / {}, whole-memory compares {} ({} uploads for what the windows missed, {} not made \
         for the {} MiB a pass, {:.1} ms with the baselines), findings of >= 512 KiB at least {LATE_FRAMES} frames after the \
         upload: {} by a look, {} by the watch; dense chains' own budget of looks ({} a pass, VICTORY_SEEN_DENSE_ARMS={}): \
         {} looks handed, {} left for a later pass, the oldest left {} ms overdue; whole compares at looks {:?}          (VICTORY_SEEN_DENSE_FULL_AT), what only they found, by look: {:?}",
        u8::from(seen_dense_on()),
        dense_min_bytes() >> 10,
        d[0],
        d[1],
        dense_caps().0,
        d[18],
        d[16],
        d[17],
        dense_caps().2 >> 20,
        d[2],
        d[3],
        d[4],
        d[5],
        d[6],
        d[7],
        d[8],
        d[9],
        d[10],
        d[11],
        d[12],
        dense_caps().1 >> 20,
        d[13] as f64 / 1e6,
        d[14],
        d[15],
        dense_looks_budget(),
        u8::from(dense_arms_on()),
        d[19],
        d[20],
        d[21],
        (0..20u8).filter(|&k| full_look(k)).collect::<Vec<_>>(),
        FULL_FOUND_AT.each_ref().map(|c| c.load(Relaxed)),
    );
    format!(
        "mosaic4: looks by the clock (VICTORY_RECHECK_MS={}): {timed} looks handed to the passes because they were due by \
         their time alone, {deferred} left for a later pass by the budget of {} (x1 to x4 by the frame time), the oldest one \
         left was {oldest} ms overdue at its worst; alias notices (VICTORY_ALIAS_NOTICES={}): {ranges} written ranges had pages \
         shown elsewhere, {expanded} joined ranges at those addresses, {slots} slots made due only by them ({served} served, \
         {uploaded} of them uploaded, counted in the diagnostics build), {:.1} ms, {capped} passes left part of the written \
         ranges for the next (cap of {ALIAS_PAGES} pages), {dropped} written ranges dropped (list full); late findings \
         described: {seen} seen, {aliased} with pages shown elsewhere; zero sources: {blank} uploads from blank memory, \
         {filled} found filled by a look, mean lasted {:.1} s; suspicious sources (mode {}): {} tracked ({blank} blank, \
         {noisy} noisy), found filled {filled} by a look and {by_watch} by the write watch (mean lasted {:.1} s and {:.1} s); \
         the budget of the clock's looks: {reserved} granted, {timed} used, {deferred} left; the write watch armed at the upload: \
         {armed} armed ({retried} by a retry at a look), {arm_later} refused for the caps of the pass (blocks, time, arms; retried), {arm_not} not watchable, {faults} faults of \
         the title's threads on watched blocks, {:.1} ms asking and arming; re-uploads held for stability (VICTORY_UPLOAD_STABLE={}): {st_wait} first sights of a change, {st_moving} looks that found it \
         still changing, {st_steady} uploaded after two equal looks, {st_limit} uploaded for the limit of {STABLE_MS} ms (then streaming), {st_stream} uploaded as streaming; \
         blank sources put off: {put_off} slots, \
         {off_looks} looks at them, {off_filled} filled before the end of the wait, {off_as_is} uploaded as they were",
        u8::from(clock_on()),
        budget(),
        u8::from(alias_on()),
        us as f64 / 1e3,
        blank_ms as f64 / 1e3 / filled.max(1) as f64,
        mode(),
        blank + noisy,
        blank_ms as f64 / 1e3 / filled.max(1) as f64,
        watch_ms as f64 / 1e3 / by_watch.max(1) as f64,
        watch_ns as f64 / 1e6,
        u8::from(stable_on()),
    ) + &dense
}

/// The tests that set the switches or read the lists that all of them share go one at a time.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_of_the_clock_is_off_one_or_two() {
        assert_eq!(
            [None, Some("0"), Some("1"), Some(" 2 "), Some("3"), Some("")].map(mode_of),
            [UNSET, 0, 1, 2, UNSET, UNSET]
        );
        let _one = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (forced, mode_now) in [(1, 1), (2, 0), (3, 2)] {
            TEST_FORCE[0].store(forced, Relaxed);
            assert_eq!((mode(), clock_on()), (mode_now, mode_now != 0));
        }
        TEST_FORCE[0].store(0, Relaxed);
    }

    #[test]
    fn a_switch_can_be_forced_on_and_off_whatever_the_environment_says() {
        let _one = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for which in 0..2 {
            let on = |w: usize| if w == 0 { clock_on() } else { alias_on() };
            TEST_FORCE[which].store(1, Relaxed);
            assert!(on(which));
            TEST_FORCE[which].store(2, Relaxed);
            assert!(!on(which));
            TEST_FORCE[which].store(0, Relaxed);
        }
    }

    /// The decision after a clean look: the frames' five looks, the table's past them, the late looks of a slot found late, and
    /// the end.
    #[test]
    fn the_next_look_follows_the_frames_the_table_and_the_late_rule() {
        let frames = [4u64, 12, 40, 120, 400];
        let next = |looks, late, mode| {
            next_look(
                looks,
                false,
                || late,
                None,
                Some(120),
                mode,
                &frames,
                100,
                5_000,
            )
        };
        // Without the clock: frames only, then the late looks if late, else the end.
        assert_eq!(next(0, false, 0), Some(((112, 0), 1)));
        assert_eq!(next(3, false, 0), Some(((500, 0), 4)));
        assert_eq!(next(4, false, 0), None);
        assert_eq!(next(4, true, 0), Some(((220, 0), 4)));
        // Mode 1: both, then the table alone, then the late rule with its own time, then the end.
        assert_eq!(next(0, false, 1), Some(((112, 5_500), 1)));
        assert_eq!(next(4, false, 1), Some(((u64::MAX, 5_000 + 6_000), 5)));
        let last = (DEFAULT_TABLE_MS.len() - 1) as u8;
        assert_eq!(next(last, false, 1), None);
        assert_eq!(next(last, true, 1), Some(((220, 5_000 + 8_000), last)));
        // Mode 2: an ordinary texture keeps the frame schedule, and its late looks have the clock.
        assert_eq!(next(0, false, 2), Some(((112, 0), 1)));
        assert_eq!(next(4, false, 2), None);
        assert_eq!(next(4, true, 2), Some(((220, 5_000 + 8_000), 4)));
        // A suspicious source (blank at its upload, noisy, on screen) is followed closely for a minute: every 2 s to 30 s,
        // where the default table has gaps up to 10 s, in either mode.
        let blank = |looks, mode| {
            next_look(
                looks,
                true,
                || false,
                None,
                Some(120),
                mode,
                &frames,
                100,
                5_000,
            )
        };
        for mode in [1, 2] {
            assert_eq!(blank(0, mode), Some(((112, 5_500), 1)));
            assert_eq!(blank(5, mode), Some(((u64::MAX, 7_000), 6)));
            assert_eq!(blank(19, mode), None);
        }
        assert_eq!(
            blank(5, 0),
            None,
            "no clock: the frames' five looks, then nothing"
        );
        // The diagnostic every-N-frames look applies to every slot.
        assert_eq!(
            next_look(4, false, || false, Some(7), None, 0, &frames, 100, 5_000),
            Some(((107, 0), 4))
        );
    }

    /// A written range of the whole address space (a saturated length) is clipped to the views, cut at the cap of pages with the
    /// rest left for the next pass, and asks for one window of pages; the aliases outside the placed textures are dropped and
    /// those that touch are joined.
    #[test]
    fn a_huge_written_range_is_clipped_capped_filtered_and_joined() {
        const P: u64 = 1 << 16;
        let views = (0x10_0000u64, 0x10_0000 + 100_000 * P);
        let calls = std::cell::RefCell::new(Vec::new());
        let shown = |from: usize, to: usize| {
            calls.borrow_mut().push((from, to));
            // Every page of the window is shown again at 0x4000_0000 + its offset from the first view's start.
            (from..to)
                .step_by(P as usize)
                .map(|page| (page, vec![0x4000_0000 + (page - 0x10_0000)]))
                .collect::<Vec<_>>()
        };
        let spanned = (0x4000_0000u64, 0x4000_0000 + 20 * P);
        let made = expand(&[(0x1000, u64::MAX)], views, spanned, 50, shown);
        let calls = calls.into_inner();
        assert_eq!(calls.len(), 1, "one window, not the address space");
        assert_eq!(calls[0], (0x10_0000usize, 0x10_0000 + 50 * P as usize));
        assert_eq!(made.rest.len(), 1);
        assert_eq!(made.rest[0].1, views.1);
        // The aliases of the 50 pages are 0x4000_0000 + k * 64 KiB: the first 20 lie in the textures' memory, one run.
        assert_eq!(made.aliased, vec![(0x4000_0000, 0x4000_0000 + 20 * P)]);
        assert_eq!(made.with_aliases, 1);
        // With no pages left, ranges are all left.
        let none = expand(&[(0x20_0000, 0x30_0000)], views, spanned, 0, |_, _| {
            panic!("no walk")
        });
        assert_eq!(
            (none.aliased.len(), none.rest),
            (0, vec![(0x20_0000, 0x30_0000)])
        );
        // No views at all: nothing is asked.
        let nothing = expand(&[(0, u64::MAX)], (0, 0), spanned, 8192, |_, _| {
            panic!("no walk")
        });
        assert_eq!(nothing, Expanded::default());
    }

    /// A range that straddles two pages with different alias sets gets the same offsets of each.
    #[test]
    fn a_range_that_straddles_two_pages_is_moved_to_each_pages_aliases() {
        const P: u64 = 1 << 16;
        let a = 0x20_0000u64;
        let shown = |_: usize, _: usize| {
            vec![
                (a as usize, vec![0x900_0000usize]),
                ((a + P) as usize, vec![0xa00_0000usize, 0xb00_0000]),
            ]
        };
        let made = expand(
            &[(a + P - 0x100, a + P + 0x80)],
            (0, u64::MAX),
            (0, u64::MAX),
            10,
            shown,
        );
        assert_eq!(
            made.aliased,
            vec![
                (0x900_0000 + P - 0x100, 0x900_0000 + P),
                (0xa00_0000, 0xa00_0080),
                (0xb00_0000, 0xb00_0080)
            ]
        );
    }

    #[test]
    fn the_budget_grows_with_the_frame_time_up_to_four_times() {
        assert_eq!(budget_for(0), budget());
        assert_eq!(budget_for(31), budget());
        assert_eq!(budget_for(64), 2 * budget());
        assert_eq!(budget_for(240), 4 * budget());
        assert_eq!(budget_for(5_000), 4 * budget());
    }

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

    /// MOSAIC9: the caps of a pass hold, and a new pass starts from nothing.
    #[test]
    fn the_caps_of_a_pass_hold_and_a_new_pass_starts_again() {
        let mut caps = PassCaps::default();
        assert_eq!((0..5).filter(|_| caps.take_slot(10, 3)).count(), 3, "slots");
        assert!(caps.take_slot(11, 3), "a new pass");
        // The bytes: the first compare of a pass always goes (a texture over the cap would never be compared), then the cap.
        let mut caps = PassCaps::default();
        assert!(caps.take_bytes(20, 9 << 20, 8 << 20));
        assert!(!caps.take_bytes(20, 1, 8 << 20));
        assert!(caps.take_bytes(21, 6 << 20, 8 << 20));
        assert!(caps.take_bytes(21, 2 << 20, 8 << 20), "exactly the cap");
        assert!(!caps.take_bytes(21, 1, 8 << 20));
        // The baselines of the uploads have a budget apart from the looks' compares.
        let mut caps = PassCaps::default();
        assert!(caps.take_bytes(30, 8 << 20, 8 << 20));
        assert!(
            !caps.take_bytes(30, 1, 8 << 20),
            "the looks' budget is spent"
        );
        assert!(
            caps.take_upload_bytes(30, 3 << 20, 16 << 20),
            "the uploads' is not"
        );
        assert!(caps.take_upload_bytes(30, 13 << 20, 16 << 20));
        assert!(!caps.take_upload_bytes(30, 1, 16 << 20));
        assert!(caps.take_upload_bytes(31, 1, 16 << 20), "a new pass");
    }

    /// MOSAIC9: the switch, the clock and the size say which sources are followed, and the cap of slots a pass says how many.
    #[test]
    fn only_big_sources_are_followed_and_a_pass_follows_a_few() {
        let _one = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_FORCE[5].store(2, Relaxed);
        TEST_FORCE[0].store(1, Relaxed);
        assert!(!big(700_416), "off");
        TEST_FORCE[5].store(1, Relaxed);
        assert!(big(700_416) && big(512 << 10));
        assert!(!big((512 << 10) - 1), "small ones keep the frame schedule");
        TEST_FORCE[0].store(2, Relaxed);
        assert!(!big(700_416), "no clock, no dense looks");
        TEST_FORCE[0].store(1, Relaxed);
        let before = SEEN[0].load(Relaxed);
        let given = (0..100).filter(|_| promote(7_000_001)).count();
        assert_eq!(given, 32, "the cap of the pass");
        assert_eq!(SEEN[0].load(Relaxed), before + 32);
        assert!(promote(7_000_002), "the next pass");
        TEST_FORCE[5].store(0, Relaxed);
        TEST_FORCE[0].store(0, Relaxed);
    }

    /// MOSAIC9, end to end without the card: a texture whose source was a picture with a hole that the title fills later, in a
    /// region the three 16 KiB windows do not read. The fingerprint never sees it (the blind spot): the frame schedule's
    /// looks (a cutscene's 250 ms frames) find nothing at any look; the dense schedule with the whole-memory digest finds it
    /// at the first look after the fill, which is at most a table gap (2 s) and a frame away.
    #[test]
    fn a_fill_outside_the_windows_is_found_within_the_dense_schedule() {
        const LEN: usize = 1 << 20;
        const HOLE: std::ops::Range<usize> = (200 << 10)..(400 << 10);
        let picture: Vec<u8> = (0..LEN)
            .map(|k| ((k as u32).wrapping_mul(2654435761) >> 24) as u8 | 1)
            .collect();
        let frames = [4u64, 12, 40, 120, 400];
        // The moment (ms after the upload) of the look that finds the fill, if any look does; `dense`: the looks follow the
        // dense table and compare the whole memory, else the frame schedule and the windows.
        let found_at = |dense: bool, fill_ms: u64| -> Option<u64> {
            let mut memory = picture.clone();
            memory[HOLE].fill(0);
            let at = memory.as_ptr() as u64;
            let (print, _) = crate::texture::fingerprint_parts(at, LEN as u64);
            let baseline = crate::texture::full_print(at, LEN as u64).unwrap();
            let start = 1_000u64;
            let (mut frame, mut clock, mut looks) = (0u64, start, 0u8);
            let first = if dense { blank_gap_ms(0) } else { None };
            let mut next = due(Some(frames[0]), first, frame, clock);
            let mut filled = false;
            while clock - start < 400_000 {
                frame += 1;
                clock += 250;
                if !filled && clock - start >= fill_ms {
                    let (a, b) = (HOLE.start, HOLE.end);
                    memory[a..b].copy_from_slice(&picture[a..b]);
                    filled = true;
                }
                if frame < next.0 && (next.1 == 0 || clock < next.1) {
                    continue;
                }
                let at = memory.as_ptr() as u64;
                assert_eq!(
                    crate::texture::fingerprint_parts(at, LEN as u64).0,
                    print,
                    "the windows never see it"
                );
                if dense && crate::texture::full_print(at, LEN as u64) != Some(baseline) {
                    return Some(clock - start);
                }
                match next_look(looks, dense, || false, None, None, 2, &frames, frame, clock) {
                    Some((later, n)) => (next, looks) = (later, n),
                    None => return None,
                }
            }
            None
        };
        assert_eq!(
            found_at(false, 14_000),
            None,
            "the windows alone never find it"
        );
        for fill in [300, 1_000, 5_000, 14_000, 27_000] {
            let at = found_at(true, fill)
                .unwrap_or_else(|| panic!("a fill at {fill} ms is never found"));
            assert!(
                (fill..=fill + 2_750).contains(&at),
                "filled at {fill} ms, found at {at} ms"
            );
        }
    }

    /// MOSAIC9 (REVIEW80 S1-1 tail): what an upload does to the dense follow of its slot. A slot that is marked keeps its
    /// chain through a re-upload without asking the cap (a cap that says no must not drop it); one that is not asks; one with no
    /// baseline is not followed and does not ask; a big blank source is marked and does not ask; a small one is nothing.
    #[test]
    fn a_marked_slot_keeps_its_chain_past_the_cap_and_one_without_a_baseline_is_not_followed() {
        let no = || -> bool { panic!("the cap is not asked") };
        let refuses = || false;
        let grants = || true;
        assert_eq!(
            follow(false, false, false, true, no),
            (false, false),
            "small"
        );
        assert_eq!(
            follow(true, false, true, false, no),
            (false, false),
            "no baseline: not followed, whatever it was"
        );
        assert_eq!(
            follow(true, true, false, true, no),
            (false, true),
            "big blank: marked, no slot"
        );
        let kept = SEEN[18].load(Relaxed);
        assert_eq!(
            follow(true, false, true, true, no),
            (true, true),
            "marked: kept without the cap"
        );
        assert!(SEEN[18].load(Relaxed) > kept);
        assert_eq!(
            follow(true, false, false, true, refuses),
            (false, false),
            "new, the cap says no"
        );
        assert_eq!(
            follow(true, false, false, true, grants),
            (true, true),
            "new, the cap says yes"
        );
    }

    /// MOSAIC9 (REVIEW80 S1-2): a finding is a late one of a big texture by the AGE of the upload, the same in both arms.
    #[test]
    fn a_late_big_finding_is_counted_by_the_age_of_the_upload_in_both_arms() {
        assert!(!is_late_big(700_416, LATE_FRAMES - 1));
        assert!(is_late_big(700_416, LATE_FRAMES));
        assert!(!is_late_big((512 << 10) - 1, 10_000), "small");
        let (look, watch) = (SEEN[14].load(Relaxed), SEEN[15].load(Relaxed));
        note_late_big(1 << 20, 100, false);
        note_late_big(1 << 20, 100, true);
        note_late_big(1 << 20, 3, true);
        assert_eq!(
            (SEEN[14].load(Relaxed), SEEN[15].load(Relaxed)),
            (look + 1, watch + 1)
        );
    }

    /// MOSAIC9C: which looks compare the whole memory, the dense budget's scale, the size order of the dense chains and the
    /// switch of the arms.
    #[test]
    fn the_whole_compares_the_dense_budget_the_size_order_and_the_arms_switch() {
        let default = full_mask(None);
        assert_eq!(
            (0..20u8)
                .filter(|&k| default >> k & 1 == 1)
                .collect::<Vec<_>>(),
            [1, 2, 3, 6, 12]
        );
        assert_eq!(full_mask(Some("2, 3")), 1 << 2 | 1 << 3);
        assert_eq!(full_mask(Some("all")), u32::MAX);
        for odd in ["", "x", "1,,2", "40", "-1"] {
            assert_eq!(full_mask(Some(odd)), default, "{odd:?}");
        }
        assert!(!full_look(0) && full_look(2) && !full_look(40));
        assert_eq!(dense_budget_for(0), dense_looks_budget());
        assert_eq!(dense_budget_for(240), 4 * dense_looks_budget());
        assert_eq!(dense_looks_budget(), 128, "the default");
        assert!(
            dense_key(3, 700_416) < dense_key(0, 2 << 20),
            "a face-sized texture goes first"
        );
        assert_eq!(dense_key(255, 2 << 20), 255);
        let _one = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!dense_arms_on(), "off unless the variable says 1");
        TEST_FORCE[6].store(1, Relaxed);
        assert!(dense_arms_on());
        TEST_FORCE[6].store(0, Relaxed);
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

    #[cfg(feature = "diagnostics")]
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

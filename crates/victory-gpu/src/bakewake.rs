//! BAKEWAKE: the wake-up of the textures a title's fill notice names, ahead of a decoration bake, and a diagnostic of the
//! bake's inputs.
//!
//! `VICTORY_BAKE_WAKE=1` (off): the dedicated wake-up of the pass ahead of a bake
//! ([`crate::descriptor::host::HostHeap::texture_slots_bake_written`]) was fed only by `VICTORY_STREAM_NOTICE=0` (the
//! path `crate::watch::title_memory_written` takes); with the default notice (`kernel_will_write`) its list stayed empty
//! and a slot a fill made due waited for the pass's own `frame + 1` and for its place in the walk, behind every slot that
//! was due already. With the switch the notice that says the bytes are there (`crate::watch::writing`) also keeps its
//! range for the wake-up, the wake-up runs first in the pass (before the notices' own look, which would reset the state
//! of a slot the wake-up wants to find), and a slot made due for the next frame by a notice is made due now and walked
//! at the front. The same wake-up runs in the ordinary passes, so a bake draw `is_bake_draw` does not recognise (which has
//! no pass of its own, and takes the slots due at its frame only) finds the slots of a notice already up to date.
//!
//! `VICTORY_BAKE_INPUT_DIAG=1` (off): at each bake pass, for each slot the pass looks at, whether the card's copy equals
//! title memory at that moment, and whether either side reads as noise (`crate::mosaic`'s score, kept per address by
//! [`scored`], nothing is read twice): a per-bake line and a running total. It separates a stale copy (the memory is a
//! picture, the copy is not what it holds) from noisy memory (the memory itself reads as random bytes when the bake
//! samples it). It changes no upload.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::mosaic::Noise;

/// `VICTORY_BAKE_INPUT_DIAG=1`: on only for `1`.
fn flag(text: Option<&str>) -> bool {
    text.map(str::trim) == Some("1")
}

/// What `VICTORY_BAKE_WAKE` says: 0 off, 1 the wake-up runs in every pass, 2 in the passes ahead of a bake only.
fn mode_of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

#[cfg(test)]
thread_local! {
    /// A test forces the mode for ITS thread alone (the other tests of the process run beside it): [`ForceWake`].
    static FORCED: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Forces `VICTORY_BAKE_WAKE`'s mode on the thread of a test until it is dropped.
#[cfg(test)]
pub(crate) struct ForceWake(Option<u8>);

#[cfg(test)]
impl ForceWake {
    pub(crate) fn new(mode: u8) -> ForceWake {
        ForceWake(FORCED.with(|f| f.replace(Some(mode))))
    }
}

#[cfg(test)]
impl Drop for ForceWake {
    fn drop(&mut self) {
        FORCED.with(|f| f.set(self.0));
    }
}

/// `VICTORY_BAKE_WAKE`: 0 off (the default), 1 the wake-up of the notices' slots runs in every pass, 2 in the passes ahead
/// of a bake only. Read once.
pub(crate) fn wake_mode() -> u8 {
    #[cfg(test)]
    {
        if let Some(mode) = FORCED.with(|f| f.get()) {
            return mode;
        }
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_BAKE_WAKE").ok().as_deref()))
}

/// Whether the notices' ranges are kept for the wake-up under every notice mode (`VICTORY_BAKE_WAKE` 1 or 2).
pub(crate) fn wake_on() -> bool {
    wake_mode() != 0
}

/// Whether the pass runs the wake-up: every pass with mode 1, a pass ahead of a bake with mode 2.
pub(crate) fn wake_in(bake: bool) -> bool {
    match wake_mode() {
        0 => false,
        1 => true,
        _ => bake,
    }
}

/// Whether the bake inputs are looked at and counted (`VICTORY_BAKE_INPUT_DIAG=1`).
pub(crate) fn diag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag(std::env::var("VICTORY_BAKE_INPUT_DIAG").ok().as_deref()))
}

/// Whether the memory report has a line of this module's.
pub(crate) fn used() -> bool {
    wake_on() || diag_on()
}

// ---------------------------------------------------------------------------------------------------------------------
// The wake-up.

/// Wakes in a bake's pass and in another pass; the ranges taken; slots that held bytes of them; slots made due now
/// (they were not due yet); slots that were due already (walked at the front all the same); slots skipped because a draw
/// read them through a table lately (its own look brings them up to date); slots found changed (the card's copy was not
/// what memory held) and found the same when the pass compared them; slots the pass never compared (past its budget, its
/// memory not mapped, ...).
pub(crate) static WAKE: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) const WAKES_BAKE: usize = 0;
pub(crate) const WAKES_OTHER: usize = 1;
pub(crate) const RANGES: usize = 2;
pub(crate) const HELD: usize = 3;
pub(crate) const REFRESHED: usize = 4;
pub(crate) const ALREADY: usize = 5;
pub(crate) const TABLED: usize = 6;
pub(crate) const CHANGED: usize = 7;
pub(crate) const SAME: usize = 8;
pub(crate) const NOT_COMPARED: usize = 9;
/// Woken slots whose first upload the pass made (no copy to compare).
pub(crate) const FIRST: usize = 10;
/// Ranges the list dropped at its cap.
pub(crate) const DROPPED: usize = 11;

/// The slots the last wake-up named and no look has judged yet.
static WOKEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);

/// A wake-up named `slots`: those of the one before that no look has judged since are counted as not compared.
pub(crate) fn woken_begin(slots: &[u32]) {
    let mut guard = WOKEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = guard.get_or_insert_with(HashSet::new);
    WAKE[NOT_COMPARED].fetch_add(set.len() as u64, Relaxed);
    set.clear();
    set.extend(slots.iter().copied());
}

/// The pass compared slot `index` with its memory: `differs` when the card's copy was not what memory held; `had_upload`
/// (asked only for a slot the wake-up named) whether there was a copy of an earlier upload to compare with: without one
/// the slot is a first upload, counted apart (it is "changed" by definition and says nothing of the notices). Only a slot
/// the last wake-up made due now counts, once. Returns `None` for a slot it did not name, else whether it had a copy.
pub(crate) fn woken_result(
    index: u32,
    differs: bool,
    had_upload: impl FnOnce() -> bool,
) -> Option<bool> {
    let named = WOKEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .is_some_and(|set| set.remove(&index));
    if !named {
        return None;
    }
    let had = had_upload();
    let counter = if !had {
        FIRST
    } else if differs {
        CHANGED
    } else {
        SAME
    };
    WAKE[counter].fetch_add(1, Relaxed);
    Some(had)
}

/// Whether `index` is a slot of the last wake-up that no look has judged yet.
#[cfg(test)]
fn is_woken(index: u32) -> bool {
    WOKEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&index))
}

/// Appends `[start, end)` to the ranges kept for the wake-up: joined with the last one when they touch; a list that holds
/// `most` loses its oldest half first (one move of the rest per `most / 2` notices, not one per notice, as the sibling
/// lists do). Returns how many it dropped.
pub(crate) fn keep(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64, most: usize) -> usize {
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return 0;
    }
    let mut dropped = 0;
    if ranges.len() >= most {
        dropped = (most / 2).max(1).min(ranges.len());
        ranges.drain(..dropped);
    }
    ranges.push((start, end));
    dropped
}

// ---------------------------------------------------------------------------------------------------------------------
// The diagnostic of a bake's inputs.

/// What a pass found of one input slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// A look (48 KiB of the memory) found it as it was uploaded.
    SameLook,
    /// The whole memory was compared with what the copy holds: the same.
    Same,
    /// Not the same: the pass uploads it again.
    Differs,
    /// Read through a table: not compared (its draw does), the pass uploads it.
    Tabled,
}

/// The score of an upload's source kept for an address, with the number of the upload.
#[derive(Clone, Copy, Debug)]
struct Seen {
    noise: Option<Noise>,
    seq: u64,
}

/// One input the pass looked at.
#[derive(Clone, Copy, Debug)]
struct Input {
    at: u64,
    class: Class,
    /// What the copy's source scored when it was uploaded, and the number of the newest upload scored then.
    copy: Option<Noise>,
    seq: u64,
    woken: bool,
}

/// The counts of the inputs of one bake, or of all of them (`ALL` fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) inputs: u64,
    pub(crate) same_look: u64,
    pub(crate) same: u64,
    pub(crate) tabled: u64,
    pub(crate) differs: u64,
    /// Of the inputs the copy was not the memory of: the memory reads as a picture (the copy was stale), the copy's
    /// source had read as noise / had not.
    pub(crate) stale_copy_noisy: u64,
    pub(crate) stale_copy_clean: u64,
    /// The memory itself reads as noise when the pass reads it (the copy's source had read as noise / had not).
    pub(crate) noisy_memory_copy_noisy: u64,
    pub(crate) noisy_memory_copy_clean: u64,
    /// Not told: the upload was not scored (not made, too few blocks, a format that is not block-compressed).
    pub(crate) unscored: u64,
    /// The same inputs (the copy is the memory) whose source reads as noise: the noise is in memory, not in a copy.
    pub(crate) same_noisy: u64,
    /// Inputs a notice woke, and of them those that differed.
    pub(crate) woken: u64,
    pub(crate) woken_differs: u64,
}

impl Tally {
    fn fields(&self) -> [u64; 13] {
        [
            self.inputs,
            self.same_look,
            self.same,
            self.tabled,
            self.differs,
            self.stale_copy_noisy,
            self.stale_copy_clean,
            self.noisy_memory_copy_noisy,
            self.noisy_memory_copy_clean,
            self.unscored,
            self.same_noisy,
            self.woken,
            self.woken_differs,
        ]
    }

    fn add(&mut self, other: &Tally) {
        let (a, b) = (&mut *self, other);
        macro_rules! sum {
            ($($f:ident),*) => { $(a.$f += b.$f;)* };
        }
        sum!(
            inputs,
            same_look,
            same,
            tabled,
            differs,
            stale_copy_noisy,
            stale_copy_clean,
            noisy_memory_copy_noisy,
            noisy_memory_copy_clean,
            unscored,
            same_noisy,
            woken,
            woken_differs
        );
    }

    /// Whether the bake found something worth its own line.
    fn news(&self) -> bool {
        self.differs + self.tabled + self.same_noisy + self.woken > 0
    }

    fn text(&self) -> String {
        let [
            inputs,
            same_look,
            same,
            tabled,
            differs,
            stale_n,
            stale_c,
            noisy_n,
            noisy_c,
            unscored,
            same_noisy,
            woken,
            woken_d,
        ] = self.fields();
        format!(
            "{inputs} inputs: {same_look} same by a look, {same} same, {tabled} through a table, {differs} copy differs from memory \
             (memory reads as a picture, so the copy was stale: {stale_n} copy had read as noise, {stale_c} copy had read as a picture; \
             memory reads as noise: {noisy_n} copy had read as noise, {noisy_c} copy had read as a picture; {unscored} not scored), \
             {same_noisy} same and noisy (the noise is in memory); {woken} woken by a notice, {woken_d} of them differed"
        )
    }
}

/// The scores by address, the inputs of the bake being walked, and the totals.
#[derive(Default)]
struct Book {
    scores: HashMap<u64, Seen>,
    seq: u64,
    inputs: Vec<Input>,
    total: Tally,
    bakes: u64,
    logged: u64,
    /// Times the scores were forgotten because the book was full.
    full: u64,
}

/// The scores kept at most (past it the book starts over, counted).
const MOST_SCORES: usize = 1 << 18;

impl Book {
    fn scored(&mut self, at: u64, noise: Option<Noise>) {
        if self.scores.len() >= MOST_SCORES && !self.scores.contains_key(&at) {
            self.scores.clear();
            self.full += 1;
        }
        self.seq += 1;
        self.scores.insert(
            at,
            Seen {
                noise,
                seq: self.seq,
            },
        );
    }

    fn input(&mut self, at: u64, class: Class, woken: bool) {
        let copy = self.scores.get(&at).and_then(|seen| seen.noise);
        self.inputs.push(Input {
            at,
            class,
            copy,
            seq: self.seq,
            woken,
        });
    }

    /// Resolves the inputs of the bake that ended: what each memory scored when the pass uploaded it again.
    fn resolve(&mut self) -> (Tally, Vec<u64>) {
        let mut t = Tally::default();
        let mut noisy_at = Vec::new();
        let noisy = |n: Option<Noise>| n.is_some_and(Noise::suspect);
        for input in std::mem::take(&mut self.inputs) {
            t.inputs += 1;
            t.woken += u64::from(input.woken);
            match input.class {
                Class::SameLook | Class::Same => {
                    if input.class == Class::SameLook {
                        t.same_look += 1;
                    } else {
                        t.same += 1;
                    }
                    if noisy(input.copy) {
                        t.same_noisy += 1;
                        noisy_at.push(input.at);
                    }
                }
                Class::Differs | Class::Tabled => {
                    if input.class == Class::Tabled {
                        t.tabled += 1;
                    } else {
                        t.differs += 1;
                        t.woken_differs += u64::from(input.woken);
                    }
                    // The pass's upload scored the memory it read: newer than the input's note.
                    let now = self
                        .scores
                        .get(&input.at)
                        .filter(|seen| seen.seq > input.seq)
                        .map(|seen| seen.noise);
                    match now {
                        Some(Some(memory)) if memory.suspect() => {
                            if noisy(input.copy) {
                                t.noisy_memory_copy_noisy += 1;
                            } else {
                                t.noisy_memory_copy_clean += 1;
                            }
                            noisy_at.push(input.at);
                        }
                        Some(Some(_)) => {
                            if noisy(input.copy) {
                                t.stale_copy_noisy += 1;
                            } else {
                                t.stale_copy_clean += 1;
                            }
                        }
                        _ => t.unscored += 1,
                    }
                }
            }
        }
        self.total.add(&t);
        self.bakes += 1;
        (t, noisy_at)
    }
}

static BOOK: Mutex<Option<Book>> = Mutex::new(None);

fn with_book<R>(f: impl FnOnce(&mut Book) -> R) -> R {
    f(BOOK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Book::default))
}

/// An upload of the memory at `at` was scored (`crate::mosaic::judge`): kept for the inputs (a source that is not block
/// compressed is never scored and its input says "not scored").
pub(crate) fn scored(at: u64, noise: Option<Noise>) {
    if diag_on() {
        with_book(|book| book.scored(at, noise));
    }
}

/// The pass of a bake looked at the slot whose texture's memory starts at `at`.
pub(crate) fn input(at: u64, class: Class, woken: bool) {
    with_book(|book| book.input(at, class, woken));
}

/// Slots a pass was to walk, and how many it walked: the rest were left for a later pass.
pub(crate) static PASS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A bake's pass is to walk `due` slots.
pub(crate) fn pass_begin(due: usize) {
    PASS[0].store(due as u64, Relaxed);
    PASS[1].store(0, Relaxed);
}

/// The pass looked at one slot.
pub(crate) fn walked() {
    PASS[1].fetch_add(1, Relaxed);
}

/// Slots notices made due that were skipped because a draw reads them through a table (each pass).
pub(crate) static TABLED_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The bake ended (its uploads have run and been scored): the line of it, and the running total.
pub(crate) fn bake_end(frame: u64) {
    if !diag_on() {
        return;
    }
    let [due, walked_n] = [PASS[0].load(Relaxed), PASS[1].load(Relaxed)];
    PASS[0].store(0, Relaxed);
    PASS[1].store(0, Relaxed);
    let (t, total, bakes, noisy_at, say) = with_book(|book| {
        let (t, noisy_at) = book.resolve();
        let say = t.news() && {
            book.logged += 1;
            book.logged <= 300 || book.logged.is_multiple_of(20)
        };
        (t, book.total, book.bakes, noisy_at, say)
    });
    if !say {
        return;
    }
    let names: Vec<String> = noisy_at
        .iter()
        .take(3)
        .map(|at| format!("{at:#x}"))
        .collect();
    tracing::info!(
        frame,
        bake = bakes,
        due_in_the_pass = due,
        walked = walked_n,
        first_noisy_sources = %names.join(" "),
        "bake inputs (VICTORY_BAKE_INPUT_DIAG): this bake {}; in all, {} bakes: {}",
        t.text(),
        bakes,
        total.text()
    );
}

/// Uploads and megabytes a second between two readings of the uploads' counters (count, bytes) taken `ms` apart; zeros for
/// no time between them.
fn rates(before: (u64, u64), now: (u64, u64), ms: u64) -> (f64, f64) {
    if ms == 0 {
        return (0.0, 0.0);
    }
    let seconds = ms as f64 / 1000.0;
    (
        now.0.saturating_sub(before.0) as f64 / seconds,
        now.1.saturating_sub(before.1) as f64 / seconds / (1 << 20) as f64,
    )
}

/// The uploads' counters and the moment of the last line, for the rates.
static LAST: Mutex<Option<((u64, u64), std::time::Instant)>> = Mutex::new(None);

/// The text of the rates since the last line: textures uploaded and bytes in all (`HEAP_TEXTURES`,
/// `HEAP_TEXTURE_BYTES`: the title's textures, every pass), so that two arms compare what the wake costs.
fn upload_rates() -> String {
    let now = (
        crate::draw::HEAP_TEXTURES.load(Relaxed),
        crate::draw::HEAP_TEXTURE_BYTES.load(Relaxed),
    );
    let at = std::time::Instant::now();
    let last = LAST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace((now, at));
    match last {
        Some((before, then)) => {
            let ms = at.duration_since(then).as_millis() as u64;
            let (uploads, megabytes) = rates(before, now, ms);
            format!(
                "uploads {} ({} MiB) in all, {uploads:.1}/s and {megabytes:.1} MiB/s over the last {ms} ms",
                now.0,
                now.1 >> 20
            )
        }
        None => format!(
            "uploads {} ({} MiB) in all, rates from the next line",
            now.0,
            now.1 >> 20
        ),
    }
}

/// The line of the memory report: the wake-up's counters and the inputs' total.
pub(crate) fn line() -> String {
    let w: Vec<u64> = WAKE.iter().map(|c| c.load(Relaxed)).collect();
    let left = WOKEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |set| set.len()) as u64;
    let (total, bakes, full) = with_book(|book| (book.total, book.bakes, book.full));
    format!(
        "bake wake (VICTORY_BAKE_WAKE={}): {} wakes in a bake's pass, {} in another pass; {} ranges taken, {} slots held bytes of them, \
         {} made due now, {} due already, {} skipped as read through a table lately; of the slots made due now, {} had an upload and were found changed (the copy was not \
         what memory held), {} had one and were found the same, {} were first uploads, {} never compared ({} still waiting); \
         {} ranges dropped at the cap; notices' slots skipped as tabled in all {}; {}. \
         Bake inputs (VICTORY_BAKE_INPUT_DIAG={}, scores forgotten {} times): {} bakes: {}",
        wake_mode(),
        w[WAKES_BAKE],
        w[WAKES_OTHER],
        w[RANGES],
        w[HELD],
        w[REFRESHED],
        w[ALREADY],
        w[TABLED],
        w[CHANGED],
        w[SAME],
        w[FIRST],
        w[NOT_COMPARED] + left,
        left,
        w[DROPPED],
        TABLED_SKIPPED.load(Relaxed),
        upload_rates(),
        u8::from(diag_on()),
        full,
        bakes,
        total.text()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;

    /// The wake-up's counters and its set of woken slots are the process's, as the notes of memory are: the tests that use
    /// them go one at a time, with those of the notes.
    fn one() -> MutexGuard<'static, ()> {
        crate::mosaic4::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn noise(score: f32) -> Option<Noise> {
        Some(Noise { score, pairs: 256 })
    }

    const PICTURE: f32 = 0.25;
    const NOISE: f32 = 0.49;

    #[test]
    fn the_switches_are_on_for_one_alone() {
        assert!(flag(Some("1")));
        assert!(flag(Some(" 1 ")));
        assert!(!flag(Some("0")));
        assert!(!flag(Some("true")));
        assert!(!flag(None));
    }

    #[test]
    fn the_wake_mode_is_one_two_or_off() {
        assert_eq!(mode_of(Some("1")), 1);
        assert_eq!(mode_of(Some(" 2 ")), 2);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some("3")), 0);
        assert_eq!(mode_of(None), 0);
    }

    #[test]
    fn a_forced_mode_is_the_thread_of_the_test_alone_and_ends_with_it() {
        let base = wake_mode();
        {
            let _one = ForceWake::new(1);
            assert!(wake_on() && wake_in(false) && wake_in(true));
            // Another thread (another test) does not see it.
            assert_eq!(std::thread::spawn(wake_mode).join().unwrap(), base);
            {
                let _two = ForceWake::new(2);
                assert!(wake_on() && !wake_in(false) && wake_in(true));
            }
            assert!(wake_in(false), "the outer one is back");
            let _off = ForceWake::new(0);
            assert!(!wake_on() && !wake_in(true));
        }
        assert_eq!(wake_mode(), base);
    }

    #[test]
    fn ranges_kept_for_the_wake_join_when_they_touch_and_are_cut_to_the_newest() {
        let mut ranges = Vec::new();
        assert_eq!(keep(&mut ranges, 0x1000, 0x2000, 4), 0);
        assert_eq!(keep(&mut ranges, 0x2000, 0x3000, 4), 0);
        assert_eq!(ranges, [(0x1000, 0x3000)]);
        // Three more fill it (4); the next drops the oldest half (2) and adds itself: one move per half, not per notice.
        for n in 1..=3u64 {
            assert_eq!(
                keep(&mut ranges, 0x10_0000 * n, 0x10_0000 * n + 0x1000, 4),
                0
            );
        }
        assert_eq!(ranges.len(), 4);
        assert_eq!(keep(&mut ranges, 0x40_0000, 0x40_1000, 4), 2);
        assert_eq!(
            ranges,
            [
                (0x20_0000, 0x20_1000),
                (0x30_0000, 0x30_1000),
                (0x40_0000, 0x40_1000)
            ]
        );
        // The drops add up: a long run of separate notices holds between half and all of the cap, and says what it dropped.
        let mut many = Vec::new();
        let dropped: usize = (0..1000u64)
            .map(|n| keep(&mut many, n * 0x10_0000, n * 0x10_0000 + 1, 16))
            .sum();
        assert!((8..=16).contains(&many.len()));
        assert_eq!(many.len() + dropped, 1000);
        assert_eq!(many.last().map(|r| r.0), Some(999 * 0x10_0000));
        // Never more than the cap.
        assert!(many.len() <= 16);
        let mut one = Vec::new();
        keep(&mut one, 0, 1, 1);
        assert_eq!(keep(&mut one, 0x10, 0x11, 1), 1);
        assert_eq!(one, [(0x10, 0x11)]);
    }

    #[test]
    fn a_woken_slot_is_judged_once_and_the_rest_are_not_compared() {
        let _one = one();
        woken_begin(&[]);
        let base: Vec<u64> = WAKE.iter().map(|c| c.load(Relaxed)).collect();
        woken_begin(&[3, 4, 5]);
        assert!(is_woken(3));
        assert_eq!(woken_result(3, true, || true), Some(true));
        assert_eq!(woken_result(3, true, || true), None, "once");
        assert_eq!(woken_result(4, false, || true), Some(true));
        assert_eq!(
            woken_result(9, true, || true),
            None,
            "a slot nobody woke is not counted"
        );
        // A first upload (no copy to compare with) is not "changed": counted apart, whatever the compare said.
        woken_begin(&[11, 12]);
        assert_eq!(woken_result(11, true, || false), Some(false));
        assert_eq!(WAKE[CHANGED].load(Relaxed) - base[CHANGED], 1);
        assert_eq!(WAKE[SAME].load(Relaxed) - base[SAME], 1);
        assert_eq!(WAKE[FIRST].load(Relaxed) - base[FIRST], 1);
        // The next wake-ups count the ones that were never compared (5, then 12).
        woken_begin(&[7]);
        assert_eq!(WAKE[NOT_COMPARED].load(Relaxed) - base[NOT_COMPARED], 2);
        assert!(!is_woken(5));
        woken_begin(&[]);
    }

    #[test]
    fn a_bake_separates_a_stale_copy_from_noisy_memory() {
        let mut book = Book::default();
        // Four sources were uploaded: 0x1000 a picture, 0x2000 noise, 0x3000 noise, 0x4000 a picture.
        for (at, score) in [
            (0x1000, PICTURE),
            (0x2000, NOISE),
            (0x3000, NOISE),
            (0x4000, PICTURE),
        ] {
            book.scored(at, noise(score));
        }
        // The bake's pass: 0x1000 same by a look; 0x2000 same (the copy is noise and so is the memory); 0x3000 differs
        // (its copy was noise, memory is a picture now: a stale copy); 0x4000 differs (the copy was a picture, memory
        // is noise now); 0x5000 differs and was never scored; 0x6000 is read through a table.
        book.input(0x1000, Class::SameLook, false);
        book.input(0x2000, Class::Same, false);
        book.input(0x3000, Class::Differs, true);
        book.input(0x4000, Class::Differs, false);
        book.input(0x5000, Class::Differs, true);
        book.input(0x6000, Class::Tabled, false);
        // The pass uploaded them again: the new bytes were scored.
        book.scored(0x3000, noise(PICTURE));
        book.scored(0x4000, noise(NOISE));
        book.scored(0x6000, noise(PICTURE));
        let (t, noisy_at) = book.resolve();
        assert_eq!(
            t,
            Tally {
                inputs: 6,
                same_look: 1,
                same: 1,
                tabled: 1,
                differs: 3,
                stale_copy_noisy: 1,
                stale_copy_clean: 1,
                noisy_memory_copy_noisy: 0,
                noisy_memory_copy_clean: 1,
                unscored: 1,
                same_noisy: 1,
                woken: 2,
                woken_differs: 2,
            }
        );
        assert_eq!(noisy_at, [0x2000, 0x4000]);
        // The running total adds the next bake.
        book.input(0x2000, Class::Same, false);
        let (second, _) = book.resolve();
        assert_eq!(second.same_noisy, 1);
        assert_eq!(book.total.inputs, 7);
        assert_eq!(book.total.same_noisy, 2);
        assert_eq!(book.bakes, 2);
    }

    #[test]
    fn a_score_older_than_the_input_is_not_the_memory_the_pass_read() {
        let mut book = Book::default();
        book.scored(0x1000, noise(NOISE));
        book.input(0x1000, Class::Differs, false);
        // No upload since: the old score says nothing of the memory now.
        let (t, _) = book.resolve();
        assert_eq!(
            (
                t.differs,
                t.unscored,
                t.noisy_memory_copy_noisy + t.stale_copy_noisy
            ),
            (1, 1, 0)
        );
        // A source with too few blocks scores nothing.
        book.input(0x1000, Class::Differs, false);
        book.scored(0x1000, None);
        let (t, _) = book.resolve();
        assert_eq!(t.unscored, 1);
    }

    #[test]
    fn the_book_of_scores_starts_over_when_full() {
        let mut book = Book::default();
        for at in 0..MOST_SCORES as u64 {
            book.scored(at * 0x1000, noise(PICTURE));
        }
        assert_eq!((book.scores.len(), book.full), (MOST_SCORES, 0));
        book.scored(0xdead_0000, noise(PICTURE));
        assert_eq!((book.scores.len(), book.full), (1, 1));
        // A known address is replaced, not a reason to start over.
        book.scored(0xdead_0000, noise(NOISE));
        assert_eq!((book.scores.len(), book.full), (1, 1));
    }

    #[test]
    fn the_rates_are_per_second_between_two_readings() {
        assert_eq!(rates((0, 0), (10, 10 << 20), 2000), (5.0, 5.0));
        assert_eq!(rates((10, 4 << 20), (10, 4 << 20), 500), (0.0, 0.0));
        assert_eq!(rates((5, 0), (10, 0), 0), (0.0, 0.0), "no time, no rate");
        // A counter that went back (it cannot) is not a negative rate.
        assert_eq!(rates((9, 9), (3, 3), 1000), (0.0, 0.0));
    }

    #[test]
    fn the_line_names_both_halves() {
        let text = line();
        assert!(text.contains("bake wake (VICTORY_BAKE_WAKE="), "{text}");
        assert!(
            text.contains("Bake inputs (VICTORY_BAKE_INPUT_DIAG="),
            "{text}"
        );
    }
}

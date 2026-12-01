//! ENTRY3: what the fluid mode's memory settings (`VICTORY_POOL_COMPACT`, `VICTORY_BETWEEN_FIT`,
//! `VICTORY_TEXTURE_ROOM_PERCENT`, the frame generation budget) cost inside the first heap pass, and how to keep
//! them out of its way.
//!
//! The first pass of the process (`draw::heap_buffer_pass`, the cutscene's first draw that picks buffers by index) makes
//! some 4,000 copies of title buffers, 700 of them in the card's memory, from four threads that queue on the driver's
//! allocation lock. The fluid mode's settings are suspected of adding work to that lock in those seconds: the compaction
//! makes and frees 48 MB blocks once a second (`pool::compact_step`), `BETWEEN_FIT` makes a buffer for a list of the
//! card-steps pool that is too small for a submission (`own_list_for`), the room line of 80 % turns textures down and
//! asks again. This module
//!
//! * always notes the window of the first pass and counts, per setting, what it did inside it (so that an A arm without
//!   the switch says what the settings cost there, and a FLUIDBIS arm names the guilty one);
//! * with `VICTORY_ENTRY_SETTLE=1` (off by default) acts: the compaction waits until the pass and a tail after it are over
//!   (unless the card is tight: then it goes on, the VRAM effect is the point of the setting), a buffer between made in
//!   the window has a floor so that the lists are not regrown one submission after the other, and a title buffer's copy
//!   that the card's cap has turned down is turned down without asking the system for the card's memory twice.
//!
//! Nothing here changes what is on the card after the window (the compaction runs once it is over; the lists' buffers
//! keep what they were made with).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// `VICTORY_ENTRY_SETTLE=1`: act (the counters run either way).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ENTRY_SETTLE").is_some_and(|v| v == "1"))
}

/// How long after the first pass the window stays open for the deferrals, `VICTORY_ENTRY_SETTLE_MS` (1,500: the entry frame's
/// submissions and the frames that follow it).
fn tail_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_ENTRY_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1500)
    })
}

/// The floor, in KiB, of a buffer between made inside the window, `VICTORY_ENTRY_SETTLE_BETWEEN_KB` (1,024; 0: none).
fn between_floor_kb() -> u64 {
    static KB: OnceLock<u64> = OnceLock::new();
    *KB.get_or_init(|| {
        std::env::var("VICTORY_ENTRY_SETTLE_BETWEEN_KB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024)
    })
}

/// The fewest slots a pass looks at to be the cutscene's first (its first pass looks at 58,000 to 85,000).
const MIN_SLOTS: usize = 4_096;

/// No window stays open longer than this from its beginning, whatever happens to the pass (a safety valve).
const MOST_MS: u64 = 8_000;

/// Where the window of the first pass stands: when it began (milliseconds from the first look at the clock, plus one;
/// 0: never), whether the pass is running, and when the tail ends.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Window {
    began: u64,
    in_pass: bool,
    until: u64,
}

impl Window {
    pub(crate) const fn new() -> Window {
        Window {
            began: 0,
            in_pass: false,
            until: 0,
        }
    }

    /// The first pass begins at `now`: true for the first call only (later passes are not the window).
    pub(crate) fn begin(&mut self, now: u64) -> bool {
        if self.began != 0 {
            return false;
        }
        self.began = now + 1;
        self.in_pass = true;
        true
    }

    /// The pass ended at `now`: the tail of `tail` milliseconds follows.
    pub(crate) fn end(&mut self, now: u64, tail: u64) {
        self.in_pass = false;
        self.until = now.saturating_add(tail);
    }

    /// Whether the pass runs at `now` (within [`MOST_MS`]).
    pub(crate) fn in_pass(&self, now: u64) -> bool {
        self.in_pass && now < (self.began - 1).saturating_add(MOST_MS)
    }

    /// Whether the window (the pass or its tail) is open at `now`.
    pub(crate) fn open(&self, now: u64) -> bool {
        self.began != 0
            && (self.in_pass(now)
                || (!self.in_pass
                    && now < self.until
                    && now < (self.began - 1).saturating_add(MOST_MS)))
    }
}

/// Whether the compaction of the texture blocks waits at this moment: the switch is on, the window is open, and the card is
/// not tight (`tight`: its use is within a tenth of the budget the layer counts: then the setting's whole point is to go on).
pub(crate) fn compaction_waits(switch: bool, window_open: bool, tight: bool) -> bool {
    switch && window_open && !tight
}

/// The bytes of a buffer between that `fit` asks for (`bytes`) once the floor of the window (`floor`, 0: none) is counted.
/// Not above the cap `most` (the 4 MiB of the pool), never below what was asked.
pub(crate) fn between_with_floor(bytes: u64, floor: u64, most: u64) -> u64 {
    bytes.max(floor.min(most))
}

/// Whether a copy of a title buffer of `size` bytes is left in the PC's memory by the card's cap alone, so that the system's
/// answer about the card's memory (two queries) cannot change what is done: no small buffers' own budget (`small_most` 0), a
/// buffer that is not a big one (those are counted by the room's rule too), and the bytes held already at or past what the
/// cap allows (`allowed`, the cap for such a buffer).
pub(crate) fn cap_turns_down(
    small_most: u64,
    size: u64,
    big: u64,
    held: u64,
    allowed: u64,
) -> bool {
    small_most == 0 && size < big && held.saturating_add(size) > allowed
}

static STATE: std::sync::Mutex<Window> = std::sync::Mutex::new(Window::new());
/// The pass runs (for the counters, which take no lock).
static IN_PASS: AtomicBool = AtomicBool::new(false);
/// The window is open (the pass or its tail; for the deferrals).
static OPEN_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Counters of the window: what each setting did inside the first pass.
static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
const N: usize = 15;
// The compaction: runs with work, microseconds of them, calls that waited, calls that went on because the card was tight.
const COMPACT_RAN: usize = 0;
const COMPACT_US: usize = 1;
const COMPACT_WAITED: usize = 2;
const COMPACT_TIGHT: usize = 3;
// The buffers between: made, microseconds in making them, made with the floor, KiB the floor added.
const BETWEEN_MADE: usize = 4;
const BETWEEN_US: usize = 5;
const BETWEEN_FLOORED: usize = 6;
const BETWEEN_EXTRA_KB: usize = 7;
// The texture room: asked, and answered no.
const ROOM_ASKED: usize = 8;
const ROOM_NO: usize = 9;
// The card side of a copy: asks of the card's memory (calls, microseconds), buffers made (calls, microseconds), turned down
// by the cap without the asks.
const ASKS: usize = 10;
const ASK_US: usize = 11;
const CARD_MADE: usize = 12;
const CARD_US: usize = 13;
const CAP_SKIPPED: usize = 14;

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn now() -> u64 {
    epoch().elapsed().as_millis() as u64
}

fn add(i: usize, n: u64) {
    if IN_PASS.load(Relaxed) {
        C[i].fetch_add(n, Relaxed);
    }
}

/// Whether the window is open now (the pass or its tail).
pub(crate) fn open() -> bool {
    let until = OPEN_UNTIL.load(Relaxed);
    until != 0 && now() < until
}

/// The pass over `slots` slots begins: if it is the first of the process that looks at a heap's worth of them (a pass over a
/// few slots is not the cutscene's), the window opens (a guard that closes it). `None` for every other pass.
pub(crate) fn first_pass(slots: usize) -> Option<Pass> {
    if slots < MIN_SLOTS {
        return None;
    }
    let t = now();
    {
        let mut w = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !w.begin(t) {
            return None;
        }
    }
    for c in &C {
        c.store(0, Relaxed);
    }
    IN_PASS.store(true, Relaxed);
    OPEN_UNTIL.store(t + MOST_MS, Relaxed);
    Some(Pass { began: t })
}

/// The window of the first pass; dropped when the pass returns, which says the counters in one line.
pub(crate) struct Pass {
    began: u64,
}

impl Drop for Pass {
    fn drop(&mut self) {
        let t = now();
        IN_PASS.store(false, Relaxed);
        let tail = if on() { tail_ms() } else { 0 };
        STATE.lock().unwrap_or_else(|e| e.into_inner()).end(t, tail);
        OPEN_UNTIL.store(t + tail, Relaxed);
        tracing::info!(
            "{}",
            line(&format!("the first heap pass ran {} ms", t - self.began))
        );
    }
}

/// The compaction of the texture blocks is about to look at its victims: whether it waits (`tight`: the card's use, read only
/// when the window is open). Counts either way.
pub(crate) fn compaction_wait(tight: impl FnOnce() -> bool) -> bool {
    if !on() {
        return false;
    }
    if !open() {
        // (The first look after the tail: the counts of the tail, once.)
        static TAIL_SAID: AtomicBool = AtomicBool::new(false);
        if OPEN_UNTIL.load(Relaxed) != 0 && !IN_PASS.load(Relaxed) && !TAIL_SAID.swap(true, Relaxed)
        {
            tracing::info!("{}", line("the tail after the first heap pass is over"));
        }
        return false;
    }
    let tight = tight();
    let waits = compaction_waits(true, true, tight);
    C[if waits { COMPACT_WAITED } else { COMPACT_TIGHT }].fetch_add(1, Relaxed);
    waits
}

/// The compaction made `moved` host copies again in `us` microseconds.
pub(crate) fn compaction_ran(us: u64) {
    add(COMPACT_RAN, 1);
    add(COMPACT_US, us);
}

/// The bytes a buffer between is made with: `bytes` as `VICTORY_BETWEEN_FIT` asks, with the window's floor while it is open and
/// the switch on.
pub(crate) fn between_bytes(bytes: u64, most: u64) -> u64 {
    if !on() || !open() {
        return bytes;
    }
    let made = between_with_floor(bytes, between_floor_kb() << 10, most);
    if made > bytes {
        add(BETWEEN_FLOORED, 1);
        add(BETWEEN_EXTRA_KB, (made - bytes) >> 10);
    }
    made
}

/// A buffer between was made in `us` microseconds.
pub(crate) fn between_made(us: u64) {
    add(BETWEEN_MADE, 1);
    add(BETWEEN_US, us);
}

/// The texture room was asked and said `no` (or yes).
pub(crate) fn room_asked(no: bool) {
    add(ROOM_ASKED, 1);
    if no {
        add(ROOM_NO, 1);
    }
}

/// A copy asked the system for the card's memory (two queries) and it took `us` microseconds.
pub(crate) fn card_asked(us: u64) {
    add(ASKS, 1);
    add(ASK_US, us);
}

/// A buffer in the card's memory was made for a copy in `us` microseconds.
pub(crate) fn card_made(us: u64) {
    add(CARD_MADE, 1);
    add(CARD_US, us);
}

/// A copy was turned down by the cap with no ask of the system.
pub(crate) fn cap_skipped() {
    add(CAP_SKIPPED, 1);
}

/// The line of the window: one for the pass, with what each setting did in it.
pub(crate) fn line(head: &str) -> String {
    let c = |i: usize| C[i].load(Relaxed);
    format!(
        "entry settle (VICTORY_ENTRY_SETTLE={}, tail {} ms): {}; \
         POOL_COMPACT: {} compactions with work in it ({} ms), {} asks waited, {} went on with the card tight; \
         BETWEEN_FIT: {} buffers between made ({} ms), {} of them with the floor (+{} KiB); \
         TEXTURE_ROOM_PERCENT: the room asked {} times, no {} times; \
         the card's memory asked {} times ({} ms), {} card buffers made ({} ms), {} copies turned down by the cap with no ask",
        u8::from(on()),
        tail_ms(),
        head,
        c(COMPACT_RAN),
        c(COMPACT_US) / 1000,
        c(COMPACT_WAITED),
        c(COMPACT_TIGHT),
        c(BETWEEN_MADE),
        c(BETWEEN_US) / 1000,
        c(BETWEEN_FLOORED),
        c(BETWEEN_EXTRA_KB),
        c(ROOM_ASKED),
        c(ROOM_NO),
        c(ASKS),
        c(ASK_US) / 1000,
        c(CARD_MADE),
        c(CARD_US) / 1000,
        c(CAP_SKIPPED),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_pass_is_the_window() {
        let mut w = Window::new();
        assert!(!w.open(0));
        assert!(w.begin(100));
        assert!(!w.begin(500), "a second pass is not the window");
        assert!(w.in_pass(900));
        assert!(w.open(900));
        w.end(1_300, 1_500);
        assert!(!w.in_pass(1_400));
        assert!(w.open(1_400), "the tail is open");
        assert!(w.open(2_799));
        assert!(!w.open(2_800), "the tail ends");
        assert!(!w.begin(9_000), "never again");
    }

    #[test]
    fn a_pass_that_never_returns_does_not_hold_the_window() {
        let mut w = Window::new();
        assert!(w.begin(0));
        assert!(w.in_pass(MOST_MS - 1));
        assert!(!w.in_pass(MOST_MS));
        assert!(!w.open(MOST_MS));
    }

    #[test]
    fn the_tail_never_outlives_the_valve() {
        let mut w = Window::new();
        assert!(w.begin(0));
        w.end(7_900, 5_000);
        assert!(w.open(7_999));
        assert!(!w.open(MOST_MS));
    }

    #[test]
    fn a_tail_of_zero_closes_with_the_pass() {
        let mut w = Window::new();
        assert!(w.begin(10));
        w.end(50, 0);
        assert!(!w.open(50));
        assert!(!w.open(51));
    }

    #[test]
    fn the_compaction_waits_only_in_the_window_and_only_with_room() {
        assert!(compaction_waits(true, true, false));
        assert!(!compaction_waits(false, true, false), "switch off");
        assert!(!compaction_waits(true, false, false), "window closed");
        assert!(
            !compaction_waits(true, true, true),
            "a tight card keeps compacting: the setting's point"
        );
    }

    #[test]
    fn the_floor_lifts_a_small_buffer_and_never_passes_the_cap() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        assert_eq!(between_with_floor(256 * KIB, MIB, 4 * MIB), MIB);
        assert_eq!(
            between_with_floor(2 * MIB, MIB, 4 * MIB),
            2 * MIB,
            "never below what was asked"
        );
        assert_eq!(
            between_with_floor(256 * KIB, 8 * MIB, 4 * MIB),
            4 * MIB,
            "not above the cap of the pool"
        );
        assert_eq!(
            between_with_floor(256 * KIB, 0, 4 * MIB),
            256 * KIB,
            "floor 0: none"
        );
        assert_eq!(between_with_floor(4 * MIB, 8 * MIB, 4 * MIB), 4 * MIB);
    }

    #[test]
    fn the_cap_turns_down_without_the_system_only_when_nothing_else_could_matter() {
        const MIB: u64 = 1 << 20;
        let (size, big, allowed) = (64 << 10, 4 * MIB, 512 * MIB);
        assert!(
            cap_turns_down(0, size, big, 512 * MIB, allowed),
            "at the cap"
        );
        assert!(cap_turns_down(0, size, big, 600 * MIB, allowed), "past it");
        assert!(
            !cap_turns_down(0, size, big, 400 * MIB, allowed),
            "room under the cap"
        );
        assert!(
            !cap_turns_down(0, size, big, allowed - size, allowed),
            "the copy still fits exactly"
        );
        assert!(cap_turns_down(0, size, big, allowed - size + 1, allowed));
        assert!(
            !cap_turns_down(256 * MIB, size, big, 600 * MIB, allowed),
            "the small buffers' own budget decides"
        );
        assert!(
            !cap_turns_down(0, 8 * MIB, big, 600 * MIB, allowed),
            "a big copy is asked about the room as before"
        );
        assert!(
            !cap_turns_down(0, size, big, u64::MAX, u64::MAX),
            "no overflow"
        );
    }
}

//! `VICTORY_VRAM_RELIEF` (VGROW2): pressure on the card is relieved, not only counted.
//!
//! Runs of 800 s and more at the dayroom (CHK-FLIP2, BUNDLE-DAY of integ51) step by +350 to +560 MB of textures at about
//! +14 minutes, and DLSS answers out of VRAM (39) from then to the end: the card stands at 7,234 to 7,277 MB of a budget of
//! 7,189 MB. The room governor (`crate::room`) stepped down twice, 431 MB, and could not bring the use under: what it can
//! lower is the number the layer counts against, and the card held 630 MB of free space inside blocks of textures and 560 MB
//! of free tiles inside heaps, which nothing gave back:
//!
//! * the pool kept two spare empty blocks and waited a minute for each block it could not empty (four at a time: 106 chosen,
//!   27 emptied, 75 given up in 8 minutes, the same sparse blocks again and again);
//! * nothing could empty a heap of tiles: 560 MB of free tiles lay in 19 heaps, none wholly free, because the packed tail of
//!   every texture (64 KiB, kept as long as the texture lives) lay among the large levels that can be taken back.
//!
//! What this does, each part on the switch (`VICTORY_VRAM_RELIEF`, on unless `=0`; this crate's own tests read it as on
//! only for `=1`):
//!
//! * [`spare_limit`], [`boosted`]: while the card is pressed ([`pressed_for`]: the layer's budget is lowered, or its use is
//!   within [`PRESS_MARGIN`] of the system's budget) the pool keeps one empty block, not two, and the compaction makes three
//!   times the bytes again each second;
//! * [`stalled`], [`cool_for`]: a block the compaction is emptying whose bytes in use have not fallen for [`STALL_MS`] is given
//!   up (not after a minute), and each time in a row it is given up it stays out of the choice longer; the blocks are
//!   chosen by failures, then by the bytes in them (`pool::Pool::plan_drain`);
//! * [`choose_heap`]: tiles are taken by class: the packed tail and the small levels in some heaps ([`Class::Keep`]), the large
//!   levels in others ([`Class::Big`]), and never from the heap being emptied;
//! * [`Evac`]: while the card is pressed, one heap of tiles at a time that holds nothing that cannot move is emptied by taking
//!   back the large levels of the textures that were looked at once and have been silent for a while (the machinery of
//!   `VICTORY_ROOM_PRIO`'s reclaim, `tiles::begin_retire`), and the heap goes back to the card by the trim.
//!
//! What is not changed: the count of the texture room (`resource::card_use` subtracts the free space of blocks and heaps from
//! the use, and the tail floor is a distance from the line that was set with that count: counting only what goes back at once
//! would push every new texture through the floor, black, in a card that stands at the line for the whole run). The line
//! this module logs says how much of that free space goes back at once and how much does not. The ROOM2 semantics
//! (`VICTORY_DLSS_ROOM`, `VICTORY_ROOM_PRIO`: the counted budget, the cap of a texture on screen, the ceiling and the ledger)
//! are not touched: a texture on screen, or one nothing ever said anything about, is never taken back by the evacuation.
//!
//! Everything here is a decision on numbers; the places that act on them are in `pool.rs`, `tiles.rs` and `resource.rs`.

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MB: u64 = 1 << 20;

/// What [`on`] says for the text of `VICTORY_VRAM_RELIEF` (`None`: not set) in an executable (`tests` false: on unless `=0`)
/// or in this crate's own tests (on only for `=1`: the tests of the pool and the texture queue do not depend on it).
pub(crate) fn on_for(value: Option<&OsStr>, tests: bool) -> bool {
    let text = value.map(|v| v.to_string_lossy());
    let text = text.as_deref().map(str::trim);
    if tests {
        text == Some("1")
    } else {
        text != Some("0")
    }
}

/// Whether the relief is on (`VICTORY_VRAM_RELIEF`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on_for(
            std::env::var_os("VICTORY_VRAM_RELIEF").as_deref(),
            cfg!(test),
        )
    })
}

/// The card is pressed when its use is within this of the system's budget (or the layer's budget is lowered).
const PRESS_MARGIN: u64 = 128 * MB;

/// TILE1 (`VICTORY_RELIEF_EARLY_PCT`, 0: off, the default): the card is pressed from this many percent of the system's budget below it
/// (at most 20), where that is more than [`PRESS_MARGIN`]: 5 presses the relief at 95 % of the budget, before the mappings of tiles
/// meet a video memory manager that pages (CRASH53). Off until a pilot says it a win: it moves the pool's spares, the compaction and the
/// evacuation of heaps earlier, for every row.
fn early_pct() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_RELIEF_EARLY_PCT").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |n| n.min(20))
    })
}

/// VRAM5 (`VICTORY_RELIEF_ACROSS_PCT`, 0: off, the default; 50 to 99): from this share of the system's budget a take of tiles may go to a
/// heap of the other class that has room before a new heap is made (the same choice the pressed card makes), without the card being
/// pressed: the free tiles of the heaps of one class are used before the pool adds a heap of 64 MB. Nothing is moved or taken back
/// (no level is let go, no mapping is undone: only where a new level's tiles come from); a level of a texture that is later let go
/// frees its tiles in whichever heap holds them, so a mixed heap is emptied by the evacuation less often than one of a class.
fn across_pct() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_RELIEF_ACROSS_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(0, |n| if n < 50 { 0 } else { n.min(99) })
    })
}

/// Whether a take may cross to a heap of the other class: the card is pressed, or its `used` is `pct` percent of `os_budget`
/// (`pct` 0: only when pressed).
pub(crate) fn across_for(pressed: bool, used: u64, os_budget: u64, pct: u64) -> bool {
    pressed
        || (pct != 0
            && os_budget != 0
            && u128::from(used) * 100 >= u128::from(os_budget) * u128::from(pct))
}

/// [`across_for`] for the card as last read and the switch.
pub(crate) fn across_now() -> bool {
    on() && across_for(
        pressed_now(),
        crate::room::used_now(),
        crate::room::os_budget(),
        across_pct(),
    )
}

/// The switch's value, for the line.
pub(crate) fn across_percent() -> u64 {
    across_pct()
}

/// How far below the system's budget (`os_budget`) the card is pressed, given `early_pct` ([`early_pct`]).
pub(crate) fn press_margin(os_budget: u64, early_pct: u64) -> u64 {
    PRESS_MARGIN.max(os_budget / 100 * early_pct)
}
/// The empty blocks of textures kept while the card is pressed: one (the ripeness of new blocks needs one to stand).
pub(crate) const PRESSED_SPARES: usize = 1;
/// The compaction makes this many times the bytes again each second while the card is pressed.
const BOOST: u64 = 3;
/// A block being emptied whose bytes in use have not fallen for this long (ms) is given up.
pub(crate) const STALL_MS: u64 = 15_000;
/// How long a block that failed once is left alone (ms), times the failures in a row, four at most.
const COOL_STEP_MS: u64 = 120_000;
/// The longest a heap of tiles is emptied for (ms), and how long it is left alone after it was given up.
const EVAC_MS: u64 = 60_000;
const EVAC_COOL_MS: u64 = 120_000;
/// A texture is taken back from for a heap only when something said it was looked at once ([`crate::tiles`]'s `quiet_ms`),
/// has been silent this long (ms), and was given its tiles this long ago (ms).
pub(crate) const SETTLED_IDLE_MS: u64 = 20_000;
pub(crate) const SETTLED_GIVEN_MS: u64 = 10_000;
/// A heap whose movable tiles are more than this is left alone (48 MB of 64).
const EVAC_MOST_TILES: u32 = 768;

// Counters, for the line.
pub(crate) const LOOKS: usize = 0;
pub(crate) const PRESSED: usize = 1;
pub(crate) const SPARE_FREED: usize = 2;
pub(crate) const GAVE_UP: usize = 3;
pub(crate) const STALLED: usize = 4;
pub(crate) const LEFT_BYTES: usize = 5;
pub(crate) const EVAC_BEGUN: usize = 6;
pub(crate) const EVAC_EMPTIED: usize = 7;
pub(crate) const EVAC_GAVE_UP: usize = 8;
pub(crate) const EVAC_LEVELS: usize = 9;
pub(crate) const EVAC_TILES: usize = 10;
pub(crate) const TAKES: usize = 11;
pub(crate) const CROSSED: usize = 12;
/// Takes that crossed to a heap of the other class while the card was not pressed (`VICTORY_RELIEF_ACROSS_PCT`), and the MB of tiles they took.
pub(crate) const CROSSED_EARLY: usize = 13;
pub(crate) const CROSSED_EARLY_TILES: usize = 14;
pub(crate) static STATS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

/// Whether the card is pressed: the layer's budget is lowered, or its use is within [`PRESS_MARGIN`] of the system's budget
/// (`os_budget`, 0: unknown) or past it.
pub(crate) fn pressed_for(distressed: bool, used: u64, os_budget: u64) -> bool {
    distressed || (os_budget != 0 && used.saturating_add(press_margin(os_budget, early_pct())) >= os_budget)
}

/// [`pressed_for`] for the card as last read.
pub(crate) fn pressed_now() -> bool {
    on() && pressed_for(
        crate::room::distressed(),
        crate::room::used_now(),
        crate::room::os_budget(),
    )
}

/// [`pressed_now`] for the card `memory` says, counted once a second by the pool's sweep.
pub(crate) fn look(memory: Option<[u64; 4]>) -> bool {
    if !on() {
        return false;
    }
    let pressed = match memory {
        Some([_, used, ..]) => {
            pressed_for(crate::room::distressed(), used, crate::room::os_budget())
        }
        None => false,
    };
    STATS[LOOKS].fetch_add(1, Relaxed);
    if pressed {
        STATS[PRESSED].fetch_add(1, Relaxed);
    }
    pressed
}

/// The empty blocks of textures kept: `limit` (what the pool would keep), at most [`PRESSED_SPARES`] while `pressed`.
pub(crate) fn spare_limit(pressed: bool, limit: usize) -> usize {
    if pressed {
        limit.min(PRESSED_SPARES)
    } else {
        limit
    }
}

/// The bytes of textures the compaction makes again each second: `base` (`VICTORY_POOL_COMPACT_MB`), more while pressed.
pub(crate) fn boosted(base: u64) -> u64 {
    if pressed_now() {
        base.saturating_mul(BOOST)
    } else {
        base
    }
}

/// How long (ms) a block that failed `fails` times in a row stays out of the compaction.
pub(crate) fn cool_for(fails: u32) -> u64 {
    COOL_STEP_MS * u64::from(fails.clamp(1, 4))
}

/// Whether a block being emptied whose bytes in use last fell at `moved_at` (ms) has stood still for [`STALL_MS`] at `now`.
pub(crate) fn stalled(now: u64, moved_at: u64) -> bool {
    now.saturating_sub(moved_at) >= STALL_MS
}

/// The kind of tiles a level takes: the packed tail of a texture and its small levels stay as long as the texture does
/// ([`Class::Keep`]); the large levels are the ones that can be taken back ([`Class::Big`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Keep,
    Big,
}

/// The class of a level of `level_tiles` tiles (`packed`: the packed tail); levels of `keep_tiles` tiles or fewer are kept.
pub(crate) fn class_for(level_tiles: u32, packed: bool, keep_tiles: u32) -> Class {
    if packed || level_tiles <= keep_tiles {
        Class::Keep
    } else {
        Class::Big
    }
}

/// What a heap of tiles is, for a new take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapView {
    pub(crate) free: u32,
    pub(crate) class: Class,
    /// Being emptied ([`Evac`]): nothing new is given from it.
    pub(crate) draining: bool,
}

/// The place of the heap a take of `count` tiles of `class` goes to, for the pool's heaps in order (`None`: no heap there)
/// of `total` tiles each: the fullest heap of the same class with room, else a heap with nothing in it, else the fullest of
/// the other class, but only when `across` (the caller could not make a heap: a heap of the other class that has room is
/// better than no tiles; made at first, each class has its heaps, and the heaps of large levels hold no tail) (a heap being
/// emptied never). `None`: a new heap, if the card has room for one.
pub(crate) fn choose_heap(
    heaps: impl Iterator<Item = Option<HeapView>>,
    count: u32,
    class: Class,
    total: u32,
    across: bool,
) -> Option<usize> {
    let (mut same, mut other): (Option<(u32, usize)>, Option<(u32, usize)>) = (None, None);
    let mut empty: Option<usize> = None;
    for (i, heap) in heaps.enumerate() {
        let Some(heap) = heap else { continue };
        if heap.draining || heap.free < count {
            continue;
        }
        if heap.free >= total {
            empty = empty.or(Some(i));
        } else if heap.class == class {
            if same.is_none_or(|s| (heap.free, i) < s) {
                same = Some((heap.free, i));
            }
        } else {
            if other.is_none_or(|o| (heap.free, i) < o) {
                other = Some((heap.free, i));
            }
        }
    }
    same.map(|s| s.1)
        .or(empty)
        .or(if across { other.map(|o| o.1) } else { None })
}

/// What one texture's levels in a heap are to the evacuation of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// A large level of a texture that was silent: can be taken back.
    Movable,
    /// Stays: the packed tail, a small level, a level the card wrote, a texture that may be on screen.
    Pinned,
    /// Already on its way back.
    Leaving,
}

/// The kind of the tiles of subresource `sub` (`level_tiles` tiles; the packed tail is `sub >= first_packed`), given the
/// levels the card wrote (`card`) and the ones on their way back (`retiring`), a bit each, and whether the texture is
/// `settled` (looked at once and silent since, not given tiles a moment ago).
pub(crate) fn classify(
    sub: u32,
    first_packed: u32,
    level_tiles: u32,
    keep_tiles: u32,
    card: u32,
    retiring: u32,
    settled: bool,
) -> Held {
    let bit = if sub < 32 { 1u32 << sub } else { 0 };
    if retiring & bit != 0 {
        return Held::Leaving;
    }
    if sub >= first_packed || level_tiles <= keep_tiles || card & bit != 0 || !settled {
        return Held::Pinned;
    }
    Held::Movable
}

/// The tiles in one heap by what they are, and its free tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapTally {
    pub(crate) free: u32,
    pub(crate) movable: u32,
    pub(crate) pinned: u32,
    pub(crate) leaving: u32,
}

/// The heap with the fewest movable tiles of those with nothing pinned in them and at most [`EVAC_MOST_TILES`] to move
/// (`cooling`: a heap left alone for a while).
pub(crate) fn pick_heap(heaps: &[Option<HeapTally>], cooling: Option<usize>) -> Option<usize> {
    heaps
        .iter()
        .enumerate()
        .filter_map(|(i, t)| {
            let t = (*t)?;
            (Some(i) != cooling && t.pinned == 0 && t.movable > 0 && t.movable <= EVAC_MOST_TILES)
                .then_some((t.movable, i))
        })
        .min()
        .map(|(_, i)| i)
}

/// What the evacuation does at a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Idle,
    /// A heap was chosen: nothing new is given from it, its movable levels are taken back.
    Begin(usize),
    /// The same heap: more of its movable levels are taken back.
    Continue(usize),
    /// The heap went back to the card.
    Done(usize),
    /// Something that cannot move is in it now, or it took too long: it is left alone for a while.
    GiveUp(usize),
    /// The card is no longer pressed: the heap is open to takes again.
    StandDown(usize),
}

/// The heap of tiles being emptied, one at a time.
#[derive(Debug)]
pub(crate) struct Evac {
    heap: Option<usize>,
    since: u64,
    cooling: Option<(usize, u64)>,
}

impl Evac {
    pub(crate) const fn new() -> Evac {
        Evac {
            heap: None,
            since: 0,
            cooling: None,
        }
    }

    pub(crate) fn heap(&self) -> Option<usize> {
        self.heap
    }

    /// One look, once a second, at `now` (ms), with the card `pressed` or not and the tally of each place of the pool.
    pub(crate) fn step(&mut self, now: u64, pressed: bool, heaps: &[Option<HeapTally>]) -> Step {
        if let Some(h) = self.heap {
            // (Done when the heap is gone: with nothing in it it waits for the trim to give it back, and nothing is taken from it.)
            let Some(t) = heaps.get(h).copied().flatten() else {
                self.heap = None;
                return Step::Done(h);
            };
            if !pressed {
                self.heap = None;
                return Step::StandDown(h);
            }
            if t.pinned > 0 || now.saturating_sub(self.since) >= EVAC_MS {
                self.heap = None;
                self.cooling = Some((h, now.saturating_add(EVAC_COOL_MS)));
                return Step::GiveUp(h);
            }
            return Step::Continue(h);
        }
        if !pressed {
            return Step::Idle;
        }
        let cooling = self.cooling.filter(|&(_, until)| now < until).map(|c| c.0);
        match pick_heap(heaps, cooling) {
            Some(h) => {
                self.heap = Some(h);
                self.since = now;
                Step::Begin(h)
            }
            None => Step::Idle,
        }
    }
}

/// How the free space of the card's own blocks and heaps stands, in bytes: the free bytes in blocks of textures that hold
/// nothing, and in blocks that hold textures; the free tiles in heaps that hold nothing, and in heaps that hold tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Slack {
    pub(crate) blocks_whole: u64,
    pub(crate) blocks_partial: u64,
    pub(crate) heaps_whole: u64,
    pub(crate) heaps_partial: u64,
}

impl Slack {
    /// What goes back to the card at once (the blocks and heaps with nothing in them).
    pub(crate) fn at_once(&self) -> u64 {
        self.blocks_whole + self.heaps_whole
    }

    /// What does not: free space inside live blocks and heaps.
    pub(crate) fn stuck(&self) -> u64 {
        self.blocks_partial + self.heaps_partial
    }
}

/// The heaps of tiles by class (VRAM5): for the tails and small levels ([`Class::Keep`]) and then the large levels ([`Class::Big`]), the
/// heaps, their free tiles, and the heaps with three quarters of their `total` tiles free or more.
pub(crate) fn tally_by_class(heaps: &[(Class, u32)], total: u32) -> [[u32; 3]; 2] {
    let mut out = [[0u32; 3]; 2];
    for &(class, free) in heaps {
        let i = usize::from(class == Class::Big);
        out[i][0] += 1;
        out[i][1] += free;
        out[i][2] += u32::from(u64::from(free) * 4 >= u64::from(total) * 3);
    }
    out
}

/// The heaps in their order as one word each: `K` or `B` (the class) and the free MB (`tile_kib` is the size of a tile in KiB).
pub(crate) fn heap_map(heaps: &[(Class, u32)], tile_kib: u32) -> String {
    heaps
        .iter()
        .map(|&(class, free)| {
            format!(
                "{}{}",
                if class == Class::Big { 'B' } else { 'K' },
                u64::from(free) * u64::from(tile_kib) / 1024
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The line beside the room line (every five seconds): `used` is the card's use as the system counts it.
pub(crate) fn line(used: u64, slack: Slack) -> String {
    let s = STATS.each_ref().map(|c| c.load(Relaxed));
    format!(
        "vram relief (VICTORY_VRAM_RELIEF={}): the card was pressed (the layer's budget lowered, or its use within {} MB of the system's budget of {} MB) in {} of {} looks of the pool; free space the card holds: {} MB in blocks and heaps with nothing in them (back at once; {} empty blocks let go past the one kept while pressed), {} MB inside blocks of textures that hold textures and {} MB of free tiles inside heaps that hold tiles (not given back until they empty: the use is {} MB less the first, {} MB less both); blocks being emptied given up: {} ({} for no progress in {} s), {} MB of textures still in them at the time; heaps of tiles emptied by taking back silent textures' levels: {} begun, {} emptied, {} given up, {} levels ({} MB) taken back for them; tiles taken by class (the packed tail and small levels, the large levels): {} takes, {} from a heap of the other class ({} of them with the card not pressed, VICTORY_RELIEF_ACROSS_PCT={}, {} MB of tiles)",
        u8::from(on()),
        PRESS_MARGIN / MB,
        crate::room::os_budget() / MB,
        s[PRESSED],
        s[LOOKS],
        slack.at_once() / MB,
        s[SPARE_FREED],
        slack.blocks_partial / MB,
        slack.heaps_partial / MB,
        used.saturating_sub(slack.at_once()) / MB,
        used.saturating_sub(slack.at_once() + slack.stuck()) / MB,
        s[GAVE_UP],
        s[STALLED],
        STALL_MS / 1000,
        s[LEFT_BYTES] / MB,
        s[EVAC_BEGUN],
        s[EVAC_EMPTIED],
        s[EVAC_GAVE_UP],
        s[EVAC_LEVELS],
        s[EVAC_TILES] * 64 / 1024,
        s[TAKES],
        s[CROSSED],
        s[CROSSED_EARLY],
        across_pct(),
        s[CROSSED_EARLY_TILES] * 64 / 1024,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run of CHK-FLIP2 after its step (integ51): the system's budget 7,189 MB, the use 7,250.
    const OS: u64 = 7189 * MB;
    const USED: u64 = 7250 * MB;

    #[test]
    fn the_heaps_are_tallied_by_class_and_written_in_their_order() {
        let heaps = [
            (Class::Keep, 1024),
            (Class::Keep, 100),
            (Class::Big, 768),
            (Class::Big, 767),
            (Class::Big, 0),
        ];
        // Keep: 2 heaps, 1,124 free tiles, 1 three quarters free or more; Big: 3 heaps, 1,535 free, 1.
        assert_eq!(tally_by_class(&heaps, 1024), [[2, 1124, 1], [3, 1535, 1]]);
        assert_eq!(heap_map(&heaps, 64), "K64 K6 B48 B47 B0");
        assert_eq!(tally_by_class(&[], 1024), [[0; 3]; 2]);
        assert_eq!(heap_map(&[], 64), "");
    }

    #[test]
    fn a_take_crosses_to_the_other_class_when_pressed_or_past_the_share_the_switch_names() {
        // Off (0): only when pressed.
        assert!(!across_for(false, 7000 * MB, OS, 0));
        assert!(across_for(true, MB, OS, 0));
        // 90 %: from 6,471 MB of 7,189 (6,470.1).
        assert!(!across_for(false, 6470 * MB, OS, 90));
        assert!(across_for(false, 6471 * MB, OS, 90));
        assert!(across_for(false, 7000 * MB, OS, 90));
        // No budget read yet: not early.
        assert!(!across_for(false, 7000 * MB, 0, 90));
    }

    #[test]
    fn the_switch_is_on_unless_zero_in_the_executable_and_only_for_one_in_the_tests() {
        use std::ffi::OsStr;
        assert!(on_for(None, false));
        assert!(on_for(Some(OsStr::new("1")), false));
        assert!(!on_for(Some(OsStr::new("0")), false));
        assert!(!on_for(None, true));
        assert!(on_for(Some(OsStr::new("1")), true));
        assert!(!on_for(Some(OsStr::new("0")), true));
    }

    #[test]
    fn the_early_press_widens_the_margin_and_never_narrows_it() {
        // Off (0): the margin it was. 5 % of 7,189 MB is 359 MB; 1 % is less than the margin and does not narrow it.
        assert_eq!(press_margin(OS, 0), PRESS_MARGIN);
        assert_eq!(press_margin(OS, 1), PRESS_MARGIN.max(OS / 100));
        assert_eq!(press_margin(OS, 5), OS / 100 * 5);
        assert!(press_margin(OS, 5) > PRESS_MARGIN);
        // The use at 95.5 % presses at 5 and not at 0.
        let used = OS / 1000 * 955;
        assert!(used + press_margin(OS, 5) >= OS);
        assert!(used + press_margin(OS, 0) < OS);
    }

    #[test]
    fn the_card_is_pressed_when_the_budget_is_lowered_or_the_use_is_near_the_systems() {
        assert!(!pressed_for(false, 6500 * MB, OS));
        assert!(!pressed_for(false, OS - PRESS_MARGIN - 1, OS));
        assert!(pressed_for(false, OS - PRESS_MARGIN, OS));
        assert!(pressed_for(false, USED, OS));
        assert!(pressed_for(true, 100 * MB, OS));
        // Nothing read yet: not pressed.
        assert!(!pressed_for(false, USED, 0));
        assert_eq!(spare_limit(true, 64), PRESSED_SPARES);
        assert_eq!(spare_limit(true, 2), PRESSED_SPARES);
        assert_eq!(spare_limit(true, 0), 0);
        assert_eq!(spare_limit(false, 2), 2);
    }

    #[test]
    fn a_block_that_fails_stays_out_longer_each_time_up_to_four_times() {
        assert_eq!(cool_for(1), COOL_STEP_MS);
        assert_eq!(cool_for(2), 2 * COOL_STEP_MS);
        assert_eq!(cool_for(4), 4 * COOL_STEP_MS);
        assert_eq!(cool_for(40), 4 * COOL_STEP_MS);
        assert_eq!(cool_for(0), COOL_STEP_MS);
        assert!(!stalled(1000 + STALL_MS - 1, 1000));
        assert!(stalled(1000 + STALL_MS, 1000));
    }

    fn view(free: u32, class: Class) -> Option<HeapView> {
        Some(HeapView {
            free,
            class,
            draining: false,
        })
    }

    #[test]
    fn a_take_goes_to_the_fullest_heap_of_its_class_then_an_empty_heap_then_the_other_class() {
        use Class::{Big, Keep};
        let heaps = [
            view(300, Keep),
            view(100, Big),
            view(1024, Keep),
            view(200, Big),
            None,
        ];
        let pick = |count: u32, class: Class, heaps: &[Option<HeapView>]| {
            choose_heap(heaps.iter().copied(), count, class, 1024, true)
        };
        let pick_here = |count: u32, class: Class, heaps: &[Option<HeapView>]| {
            choose_heap(heaps.iter().copied(), count, class, 1024, false)
        };
        assert_eq!(
            pick(16, Big, &heaps),
            Some(1),
            "the fullest of the same class that has room"
        );
        assert_eq!(
            pick(150, Big, &heaps),
            Some(3),
            "the next one when the fullest has no room"
        );
        assert_eq!(
            pick(250, Big, &heaps),
            Some(2),
            "an empty heap before a heap of the other class"
        );
        assert_eq!(pick(1, Keep, &heaps), Some(0));
        let no_empty = [view(300, Keep), view(100, Big), view(200, Big)];
        assert_eq!(
            pick(250, Big, &no_empty),
            Some(0),
            "the other class when nothing else has room and no heap can be made"
        );
        assert_eq!(
            pick_here(250, Big, &no_empty),
            None,
            "a new heap is made first, so that each class has its heaps"
        );
        assert_eq!(pick(400, Big, &no_empty), None, "a new heap");
        // A heap being emptied is never taken from.
        let draining = [
            Some(HeapView {
                free: 900,
                class: Class::Big,
                draining: true,
            }),
            view(50, Keep),
        ];
        assert_eq!(pick(8, Big, &draining), Some(1));
        assert_eq!(pick(100, Big, &draining), None);
    }

    /// A model of the pool of heaps: the takes of a world's textures (a tail tile each, small levels, and large levels), then the
    /// large levels of the silent half go back. With the class the large levels lie in heaps of their own, which empty; mixed
    /// by the fullest-first rule alone, the tails keep every heap.
    fn model(by_class: bool) -> (usize, usize, u32) {
        const TOTAL: u32 = 1024;
        #[derive(Clone, Copy)]
        struct H {
            free: u32,
            class: Class,
            keep: u32,
            big: u32,
        }
        let mut heaps: Vec<H> = Vec::new();
        let mut levels: Vec<(usize, u32)> = Vec::new();
        let mut seed = 12345u64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for n in 0..3000 {
            // A texture: its packed tail (one tile), a small level and, one in two, a large level of 16 to 64 tiles.
            let mut takes: Vec<(u32, Class)> =
                vec![(1, Class::Keep), (2 + rand() % 3, Class::Keep)];
            if n % 2 == 0 {
                takes.push((16 + 16 * (rand() % 4), Class::Big));
            }
            for (count, class) in takes {
                let found = if by_class {
                    choose_heap(
                        heaps.iter().map(|h| {
                            Some(HeapView {
                                free: h.free,
                                class: h.class,
                                draining: false,
                            })
                        }),
                        count,
                        class,
                        TOTAL,
                        false,
                    )
                } else {
                    // The fullest heap with room (as `fullest_with`).
                    heaps
                        .iter()
                        .enumerate()
                        .filter(|(_, h)| h.free >= count)
                        .map(|(i, h)| (h.free, i))
                        .min()
                        .map(|m| m.1)
                };
                let i = found.unwrap_or_else(|| {
                    heaps.push(H {
                        free: TOTAL,
                        class,
                        keep: 0,
                        big: 0,
                    });
                    heaps.len() - 1
                });
                let h = &mut heaps[i];
                if h.free == TOTAL {
                    h.class = class;
                }
                h.free -= count;
                match class {
                    Class::Keep => h.keep += count,
                    Class::Big => h.big += count,
                }
                if class == Class::Big {
                    levels.push((i, count));
                }
            }
        }
        let before = heaps.len();
        // The silent half of the large levels goes back (every other one).
        for (k, &(i, count)) in levels.iter().enumerate() {
            if k % 2 == 0 {
                heaps[i].free += count;
                heaps[i].big -= count;
            }
        }
        let empty = heaps.iter().filter(|h| h.free == TOTAL).count();
        // Heaps that hold nothing that cannot move: they can be emptied by taking the large levels back.
        let evacuable = heaps.iter().filter(|h| h.keep == 0).count();
        (before, empty, evacuable as u32)
    }

    #[test]
    fn the_heaps_kept_by_class_have_heaps_that_can_be_emptied_and_the_mixed_ones_have_none() {
        let (heaps, empty_mixed, evacuable_mixed) = model(false);
        let (heaps_class, empty_class, evacuable_class) = model(true);
        // The same takes need about the same number of heaps.
        assert!(
            heaps_class <= heaps + heaps / 10,
            "{heaps_class} against {heaps}"
        );
        // Mixed: the tails are in every heap; nothing can be emptied.
        assert_eq!(evacuable_mixed, 0, "{evacuable_mixed} of {heaps}");
        assert_eq!(empty_mixed, 0);
        // By class: the heaps of large levels hold no tail: all but the few that hold tails can be emptied.
        assert!(evacuable_class >= 40, "{evacuable_class} of {heaps_class}");
        assert!(empty_class <= heaps_class);
    }

    fn tally(free: u32, movable: u32, pinned: u32, leaving: u32) -> Option<HeapTally> {
        Some(HeapTally {
            free,
            movable,
            pinned,
            leaving,
        })
    }

    #[test]
    fn a_level_is_movable_only_when_it_is_large_and_its_texture_silent_and_the_card_did_not_write_it()
     {
        // Level 0 to 3 standard (16, 8, 4 and 1 tiles), the packed tail is subresource 4. Keep: 4 tiles.
        let c = |sub: u32, tiles: u32, card: u32, retiring: u32, settled: bool| {
            classify(sub, 4, tiles, 4, card, retiring, settled)
        };
        assert_eq!(c(0, 16, 0, 0, true), Held::Movable);
        assert_eq!(c(1, 8, 0, 0, true), Held::Movable);
        assert_eq!(c(2, 4, 0, 0, true), Held::Pinned, "256 KiB and under stay");
        assert_eq!(c(4, 1, 0, 0, true), Held::Pinned, "the packed tail stays");
        assert_eq!(c(0, 16, 1, 0, true), Held::Pinned, "the card wrote it");
        assert_eq!(
            c(0, 16, 0, 0, false),
            Held::Pinned,
            "a texture that may be on screen, or never seen"
        );
        assert_eq!(c(0, 16, 0, 1, true), Held::Leaving);
        assert_eq!(c(0, 16, 1, 1, false), Held::Leaving);
    }

    #[test]
    fn a_heap_with_nothing_pinned_and_the_fewest_levels_to_move_is_chosen() {
        let heaps = [
            tally(0, 400, 0, 0),
            tally(300, 100, 2, 0),
            tally(500, 90, 0, 0),
            None,
            tally(900, 20, 0, 0),
            tally(10, 900, 0, 0),
        ];
        assert_eq!(pick_heap(&heaps, None), Some(4));
        assert_eq!(
            pick_heap(&heaps, Some(4)),
            Some(2),
            "the one left alone is passed over"
        );
        // Too many to move (900 of 1,024), nothing pinned in it: not worth it.
        assert_eq!(pick_heap(&[tally(10, 900, 0, 0)], None), None);
        // Nothing to move: a heap with nothing in it goes by the trim.
        assert_eq!(
            pick_heap(&[tally(1024, 0, 0, 0), tally(10, 0, 5, 0)], None),
            None
        );
    }

    #[test]
    fn the_evacuation_takes_one_heap_at_a_time_and_ends_with_the_heap_empty_or_given_up() {
        let mut e = Evac::new();
        let mut heaps = vec![
            tally(300, 100, 3, 0),
            tally(800, 60, 0, 0),
            tally(900, 40, 0, 0),
        ];
        // Not pressed: nothing.
        assert_eq!(e.step(1000, false, &heaps), Step::Idle);
        // Pressed: the heap with the fewest levels to move and nothing pinned.
        assert_eq!(e.step(2000, true, &heaps), Step::Begin(2));
        assert_eq!(e.heap(), Some(2));
        assert_eq!(e.step(3000, true, &heaps), Step::Continue(2));
        // Its levels leave, and it has nothing in it: it stays the one being emptied (nothing is taken from it) until the trim
        // gives it back to the card; then the next look takes the next one.
        heaps[2] = tally(950, 0, 0, 40);
        assert_eq!(e.step(4000, true, &heaps), Step::Continue(2));
        heaps[2] = tally(1024, 0, 0, 0);
        assert_eq!(e.step(4500, true, &heaps), Step::Continue(2));
        heaps[2] = None;
        assert_eq!(e.step(5000, true, &heaps), Step::Done(2));
        assert_eq!(e.heap(), None);
        assert_eq!(e.step(6000, true, &heaps), Step::Begin(1));
        // Something that cannot move comes into it (a level the card wrote): given up, and left alone for a while.
        heaps[1] = tally(800, 50, 10, 0);
        assert_eq!(e.step(7000, true, &heaps), Step::GiveUp(1));
        heaps[1] = tally(800, 60, 0, 0);
        assert_eq!(
            e.step(8000, true, &heaps),
            Step::Idle,
            "heap 1 is cooling, heap 2 is empty, heap 0 has a pin"
        );
        assert_eq!(e.step(7000 + EVAC_COOL_MS, true, &heaps), Step::Begin(1));
        // Too long at it: given up.
        assert_eq!(
            e.step(7000 + EVAC_COOL_MS + EVAC_MS, true, &heaps),
            Step::GiveUp(1)
        );
        // The pressure ends while a heap is being emptied: it is open again, with no cool-off.
        let mut calm = Evac::new();
        assert_eq!(calm.step(0, true, &heaps), Step::Begin(1));
        assert_eq!(calm.step(1000, false, &heaps), Step::StandDown(1));
        assert_eq!(calm.step(2000, true, &heaps), Step::Begin(1));
        // The heap went back to the card.
        heaps[1] = None;
        assert_eq!(calm.step(3000, true, &heaps), Step::Done(1));
    }

    #[test]
    fn the_line_says_what_goes_back_at_once_and_what_does_not() {
        let slack = Slack {
            blocks_whole: 128 * MB,
            blocks_partial: 502 * MB,
            heaps_whole: 0,
            heaps_partial: 560 * MB,
        };
        assert_eq!((slack.at_once(), slack.stuck()), (128 * MB, 1062 * MB));
        let text = line(USED, slack);
        assert!(text.starts_with("vram relief (VICTORY_VRAM_RELIEF="));
        assert!(text.contains("128 MB in blocks and heaps with nothing in them"));
        assert!(text.contains(
            "502 MB inside blocks of textures that hold textures and 560 MB of free tiles"
        ));
        // 7,250 less 128, and less 1,190.
        assert!(
            text.contains("the use is 7122 MB less the first, 6060 MB less both"),
            "{text}"
        );
        assert!(text.contains("heaps of tiles emptied"));
    }
}

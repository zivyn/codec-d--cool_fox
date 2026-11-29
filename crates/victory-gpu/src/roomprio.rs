//! `VICTORY_ROOM_PRIO=1` (ROOM2): room for the textures on screen, taken from the ones that are not.
//!
//! TEXUP2 found the face of the opening cutscene held at a coarse level because the card's room denies it the tiles of
//! the finer ones: the cutscene stands 0.3 to 0.7 GB past the line of the texture room, where the cap on the size of a
//! level is one tile ([`crate::resource::level_cap_for`]), a texture picked by index is never "hot"
//! ([`crate::priority`]: hot is read through a table), and nothing is taken back from textures nobody looks at
//! (only the ones read through a table and then silent are "cold"). This module is the policy that fixes that, in
//! pure functions (the glue is in `tiles.rs`, `resource.rs`, `texture.rs`, `descriptor/host.rs`, `draw.rs`) so that a
//! simulated card tests the very decisions the game makes. Everything is off unless `VICTORY_ROOM_PRIO=1`.
//!
//! - On screen: the title streamed finer levels in lately (a view's first level dropped, `crate::texprio`), the shaders
//!   were seen to sample it lately (`VICTORY_LOD_FEEDBACK=1`, [`crate::lodfeed::seen_within`]) or a draw read it
//!   through a table ([`crate::tiles::Tiled::note_sampled`]), within [`onscreen_ms`].
//! - Grant ([`floor`], [`cap`], [`choose`]): an on-screen texture is given the levels a card with [`BONUS`] more room
//!   would give, past the line, but only while the card stands under [`ceiling_percent`] of its budget (95: under the
//!   97 of the tail rule, `resource::tail_floor`), never more than the room left to that ceiling in one call, and never
//!   more than [`max_bytes`] of tiles held this way at once ([`HELD`], the ledger: a bound that does not depend on how
//!   fresh the system's number for the card's use is). The coarsest of the levels go first, so that what is given is a
//!   chain the view can start at. While the governor of the budget has the budget lowered (`crate::room`) nothing is
//!   given this way: its trouble is the card at its limit.
//! - Reclaim ([`reclaim_plan`]): when on-screen textures wait for levels and the card has no room
//!   ([`crate::priority::reclaim_need`]), the large levels of textures that were not on screen for [`idle_ms`] go back
//!   to the pool, the longest silent first, through the retire path of `tiles.rs` (not shown from now on, tiles taken
//!   only once every submission begun or queued by then has finished: [`retire_after`], [`retire_due`]). A texture is
//!   reclaimed by its silence only if something said it was looked at before (an arrival, a sample, a feedback note):
//!   `VICTORY_ROOM_PRIO_BLIND=1` also takes the ones nothing ever said anything of (silence is no proof: with no
//!   feedback a still image is silent as well; the feedback is what makes this exact).
//! - Waiting levels of on-screen textures are asked for again first ([`crate::priority::Waiting::onscreen`]), when the
//!   ceiling and the ledger have room for the smallest of them ([`may_grant`]).

use std::sync::atomic::{AtomicU64, Ordering};

/// How much more room an on-screen texture is given as if the card had (as a hot one: [`crate::priority::BONUS`]).
pub(crate) const BONUS: i64 = crate::priority::BONUS;
/// Tiles given less than this long ago are not reclaimed.
pub(crate) const HOLD_MS: u64 = 10_000;

fn number(name: &str, default: u64, least: u64, most: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(default, |n| n.clamp(least, most))
}

/// Whether textures on screen get room first (`VICTORY_ROOM_PRIO`; on by default since integ46f, `=0` turns it off; read
/// once). It implies
/// `VICTORY_TEX_ONSCREEN` (the signals of what is on screen) and needs levels on demand and the texture priority
/// (`crate::priority::enabled`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::ab::on_unless_zero(std::env::var_os("VICTORY_ROOM_PRIO").as_deref()))
}

/// Whether the policy acts now: the switch, and levels on demand with the texture priority.
pub(crate) fn acting() -> bool {
    on() && crate::priority::enabled()
}

/// A texture noted as seen or sampled this long ago or less is on screen (`VICTORY_ROOM_PRIO_ONSCREEN_S`, 12 s).
pub(crate) fn onscreen_ms() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_ROOM_PRIO_ONSCREEN_S", 12, 3, 300) * 1000)
}

/// A texture not on screen for this long may be reclaimed (`VICTORY_ROOM_PRIO_IDLE_S`, 20 s, and at least 5 s more
/// than [`onscreen_ms`]: a texture is never both).
pub(crate) fn idle_ms() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        (number("VICTORY_ROOM_PRIO_IDLE_S", 20, 5, 3600) * 1000).max(onscreen_ms() + 5000)
    })
}

/// The most bytes of tiles held past the cap of everyone at once (`VICTORY_ROOM_PRIO_MB`, 512).
pub(crate) fn max_bytes() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_ROOM_PRIO_MB", 512, 0, 4096) << 20)
}

/// The share of the budget the card may stand at while an on-screen texture is given levels past the cap of
/// everyone (`VICTORY_ROOM_PRIO_PERCENT`, 95; 50 to 97).
pub(crate) fn ceiling_percent() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| number("VICTORY_ROOM_PRIO_PERCENT", 95, 50, 97))
}

/// `VICTORY_ROOM_PRIO_BLIND=1`: textures no signal ever named may be reclaimed by silence too.
pub(crate) fn blind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOM_PRIO_BLIND").is_some_and(|v| v == "1"))
}

/// Since the start: tiles and levels given past the cap of everyone, levels asked for and not given (the ceiling, the
/// ledger or no heap), tiles and levels taken back from silent textures, textures they were taken from, textures
/// named by the lod feedback, waiting textures asked again by priority.
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) const GRANTED_TILES: usize = 0;
pub(crate) const GRANTED_LEVELS: usize = 1;
pub(crate) const REFUSED: usize = 2;
pub(crate) const RECLAIMED_TILES: usize = 3;
pub(crate) const RECLAIMED_LEVELS: usize = 4;
pub(crate) const RECLAIMED_TEXTURES: usize = 5;
pub(crate) const SEEN: usize = 6;
pub(crate) const ASKED_AGAIN: usize = 7;

/// The bytes of tiles held by priority, against a bound: a reservation is made before the tiles are asked for and
/// given back for the ones that were not given.
pub(crate) struct Ledger(AtomicU64);

impl Ledger {
    pub(crate) const fn new() -> Ledger {
        Ledger(AtomicU64::new(0))
    }

    pub(crate) fn held(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    /// What may still be reserved under `max`.
    pub(crate) fn free(&self, max: u64) -> u64 {
        max.saturating_sub(self.held())
    }

    /// Reserves `bytes` if that stays within `max`.
    pub(crate) fn reserve(&self, bytes: u64, max: u64) -> bool {
        self.0
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                held.checked_add(bytes).filter(|&sum| sum <= max)
            })
            .is_ok()
    }

    pub(crate) fn release(&self, bytes: u64) {
        let _ = self
            .0
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                Some(held.saturating_sub(bytes))
            });
    }
}

/// The tiles all textures hold by priority.
pub(crate) static HELD: Ledger = Ledger::new();

/// The headroom (bytes under the line of the texture room, [`crate::resource`]'s) at or below which nothing is given
/// past the cap of everyone: the card `ceiling_percent` of its `budget` less the line (`room_percent`), at most
/// `over_max` bytes past the line; with the budget lowered by the governor (`backoff`: its trouble is the card at its
/// limit) it is the highest number there is, so that nothing is given.
pub(crate) fn floor(
    budget: Option<u64>,
    room_percent: u64,
    backoff: u64,
    ceiling_percent: u64,
    over_max: u64,
) -> i64 {
    if backoff > 0 {
        return i64::MAX;
    }
    let share = budget.map_or(u64::MAX, |budget| {
        budget / 100 * ceiling_percent.saturating_sub(room_percent)
    });
    -i64::try_from(share.min(over_max)).unwrap_or(i64::MAX)
}

/// The cap on the size of a level for an on-screen texture when the card has `headroom` under its line: the cap of
/// everyone (`global`), or that of a card with [`BONUS`] more room while `headroom` is above `floor`.
pub(crate) fn cap(global: u64, headroom: i64, floor: i64) -> u64 {
    if headroom <= floor {
        return global;
    }
    global.max(crate::resource::level_cap_for(
        headroom.saturating_add(BONUS),
    ))
}

/// The bytes of tiles that may be given past the cap of everyone now: what the ceiling leaves (`headroom` less
/// `floor`) and the ledger leaves, whichever is less.
pub(crate) fn room_for(headroom: i64, floor: i64, ledger_free: u64) -> u64 {
    u64::try_from(headroom.saturating_sub(floor))
        .unwrap_or(0)
        .min(ledger_free)
}

/// Of `candidates` (level, bytes of tiles; levels without tiles that the cap of everyone leaves out and the cap of
/// the on-screen texture takes), the ones to give in `room` bytes: the coarsest first (the highest level number), as a
/// chain the view can start at, and no level after the first that does not fit.
pub(crate) fn choose(candidates: &mut [(u32, u64)], room: u64) -> u32 {
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut mask = 0u32;
    let mut sum = 0u64;
    for &(level, bytes) in candidates.iter() {
        if level >= 32 || sum.saturating_add(bytes) > room {
            break;
        }
        sum += bytes;
        mask |= 1 << level;
    }
    mask
}

/// Whether an on-screen texture whose smallest missing level takes `bytes` may be asked for again now: the cap of an
/// on-screen texture (`cap_now`) takes the level and the ceiling and the ledger have room for it.
pub(crate) fn may_grant(bytes: u64, cap_now: u64, room: u64) -> bool {
    bytes <= cap_now && bytes <= room
}

/// A texture that holds tiles, for the reclaim: what it is, whether it is on screen, whether anything ever said it
/// was looked at, how long ago it was last (ms; since an upload if never), how long ago tiles were last given to it,
/// and the bytes of its large levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Victim {
    pub(crate) id: u64,
    pub(crate) onscreen: bool,
    pub(crate) known: bool,
    pub(crate) idle: u64,
    pub(crate) given_ago: u64,
    pub(crate) big: u64,
}

/// The ids of the textures to take large levels from so that `need` bytes come back, no more than `per_pass` (and one
/// texture whatever it holds): never one on screen, only ones silent for `idle_min`, whose tiles were not given within
/// [`HOLD_MS`], and, unless `blind`, only ones something once said were looked at; the longest silent first. Returns
/// the ids and the bytes they hold.
pub(crate) fn reclaim_plan(
    victims: &mut [Victim],
    need: u64,
    per_pass: u64,
    idle_min: u64,
    blind: bool,
) -> (Vec<u64>, u64) {
    let goal = need.min(per_pass);
    let mut chosen = Vec::new();
    let mut bytes = 0u64;
    if goal == 0 {
        return (chosen, bytes);
    }
    victims.sort_unstable_by(|a, b| {
        b.idle
            .cmp(&a.idle)
            .then(b.big.cmp(&a.big))
            .then(a.id.cmp(&b.id))
    });
    for v in victims.iter() {
        if bytes >= goal {
            break;
        }
        if v.onscreen
            || v.idle < idle_min
            || v.given_ago < HOLD_MS
            || v.big == 0
            || !(v.known || blind)
        {
            continue;
        }
        chosen.push(v.id);
        bytes += v.big;
    }
    (chosen, bytes)
}

/// The number a retire waits for: the submissions begun and the ones the title made that the host has not begun yet
/// (`started + queued`): a list recorded before the views were made again may be among them.
pub(crate) fn retire_after(started: u64, queued: u64) -> u64 {
    started.saturating_add(queued)
}

/// Whether the tiles of levels begun to be taken back at submission `after`, not before time `from`, may go now:
/// every submission up to `after` has finished (`finished`) and the views have had their time.
pub(crate) fn retire_due(after: u64, from: u64, finished: u64, now: u64) -> bool {
    after <= finished && now >= from
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_ROOM_PRIO` is on unless its variable is `0` (integ46f).
    #[test]
    fn the_room_priority_is_on_by_default_and_off_with_zero() {
        use std::ffi::OsStr;
        assert!(crate::ab::on_unless_zero(None));
        assert!(crate::ab::on_unless_zero(Some(OsStr::new("1"))));
        assert!(!crate::ab::on_unless_zero(Some(OsStr::new("0"))));
        if std::env::var_os("VICTORY_ROOM_PRIO").is_none() {
            assert!(on());
        }
    }

    const MB: u64 = 1 << 20;
    const IMB: i64 = 1 << 20;

    #[test]
    fn nothing_is_given_past_the_ceiling_or_while_the_governor_has_the_budget_lowered() {
        let budget = Some(7000 * MB);
        // Line 90: the ceiling at 95 is 5 % of 7000 MB = 350 MB past it, under the 512 MB bound.
        assert_eq!(floor(budget, 90, 0, 95, 512 * MB), -350 * IMB);
        // Line 80: 15 % is 1050 MB, the bound of 512 MB is the nearer.
        assert_eq!(floor(budget, 80, 0, 95, 512 * MB), -512 * IMB);
        // A line at or past the ceiling: nothing past the line.
        assert_eq!(floor(budget, 95, 0, 95, 512 * MB), 0);
        assert_eq!(floor(budget, 97, 0, 95, 512 * MB), 0);
        // No budget known: the bound alone.
        assert_eq!(floor(None, 90, 0, 95, 512 * MB), -512 * IMB);
        // The governor's trouble: never.
        assert_eq!(floor(budget, 90, 1, 95, 512 * MB), i64::MAX);
        assert_eq!(cap(64 << 10, -100 * IMB, i64::MAX), 64 << 10);
    }

    #[test]
    fn an_on_screen_texture_gets_the_cap_of_a_roomier_card_only_above_the_floor() {
        let global = crate::resource::level_cap_for(-300 * IMB);
        assert_eq!(global, 64 << 10);
        let floor = -350 * IMB;
        assert_eq!(cap(global, -300 * IMB, floor), 16 << 20);
        assert_eq!(cap(global, -349 * IMB, floor), 16 << 20);
        assert_eq!(
            cap(global, -350 * IMB, floor),
            global,
            "at the floor nothing more"
        );
        assert_eq!(cap(global, -700 * IMB, floor), global);
        // Never less than everyone's.
        assert_eq!(cap(u64::MAX, -300 * IMB, floor), u64::MAX);
    }

    #[test]
    fn levels_are_chosen_coarsest_first_as_a_chain_within_the_room() {
        // Levels 0..=3 of 16, 4, 1 MB and 256 KiB.
        let mut all = vec![(1, 4 * MB), (3, 256 << 10), (0, 16 * MB), (2, MB)];
        assert_eq!(choose(&mut all, 100 * MB), 0b1111);
        assert_eq!(
            choose(&mut all, 6 * MB),
            0b1110,
            "16 MB does not fit: the three coarser ones do"
        );
        assert_eq!(
            choose(&mut all, MB),
            0b1000,
            "1 MB is the 256 KiB level and no more"
        );
        assert_eq!(choose(&mut all, 200 << 10), 0);
        assert_eq!(choose(&mut [], MB), 0);
        // A level that does not fit ends the chain: no finer one is given in its place.
        let mut gap = vec![(3, 64 << 10), (2, 8 * MB), (1, MB)];
        assert_eq!(choose(&mut gap, 4 * MB), 0b1000);
    }

    #[test]
    fn the_room_is_what_the_ceiling_and_the_ledger_both_leave() {
        assert_eq!(room_for(-100 * IMB, -350 * IMB, 512 * MB), 250 * MB);
        assert_eq!(room_for(-100 * IMB, -350 * IMB, 100 * MB), 100 * MB);
        assert_eq!(room_for(-350 * IMB, -350 * IMB, 100 * MB), 0);
        assert_eq!(room_for(-400 * IMB, -350 * IMB, 100 * MB), 0);
        assert_eq!(room_for(-1, i64::MAX, 100 * MB), 0);
        assert!(may_grant(MB, 16 * MB, 2 * MB));
        assert!(!may_grant(4 * MB, 16 * MB, 2 * MB));
        assert!(!may_grant(32 * MB, 16 * MB, 64 * MB));
    }

    #[test]
    fn the_ledger_never_holds_more_than_its_bound_and_gives_back_what_was_not_given() {
        let ledger = Ledger::new();
        let max = 10 * MB;
        assert!(ledger.reserve(6 * MB, max));
        assert!(!ledger.reserve(5 * MB, max));
        assert!(ledger.reserve(4 * MB, max));
        assert_eq!(ledger.free(max), 0);
        ledger.release(4 * MB);
        assert_eq!(ledger.held(), 6 * MB);
        assert_eq!(ledger.free(max), 4 * MB);
        ledger.release(100 * MB);
        assert_eq!(ledger.held(), 0, "never below zero");
        assert!(!ledger.reserve(u64::MAX, max));
    }

    #[test]
    fn the_silent_are_reclaimed_longest_first_and_never_the_ones_on_screen_or_just_given() {
        let v = |id, onscreen, known, idle_s: u64, given_s: u64, big_mb| Victim {
            id,
            onscreen,
            known,
            idle: idle_s * 1000,
            given_ago: given_s * 1000,
            big: big_mb * MB,
        };
        let mut victims = vec![
            v(1, false, true, 25, 100, 8),
            v(2, false, true, 300, 100, 8),
            v(3, true, true, 400, 100, 50),
            v(4, false, true, 19, 100, 50),
            v(5, false, false, 90, 100, 8),
            v(6, false, true, 900, 5, 8),
            v(7, false, true, 80, 100, 0),
            v(8, false, true, 60, 100, 8),
        ];
        let (ids, bytes) = reclaim_plan(&mut victims, 20 * MB, 48 * MB, 20_000, false);
        // 2 (300 s), 8 (60 s) and 1 (25 s) cover 20 MB of 8 MB each: 3 is on screen, 4 not silent long enough,
        // 5 unknown, 6 given 5 s ago, 7 has no large level.
        assert_eq!(ids, [2, 8, 1]);
        assert_eq!(bytes, 24 * MB);
        // Blind: the unknown one too (90 s: before 8 and 1).
        let (ids, _) = reclaim_plan(&mut victims, 20 * MB, 48 * MB, 20_000, true);
        assert_eq!(ids, [2, 5, 8]);
        // A pass takes no more than its bytes allow, but the texture that crosses them.
        let (ids, bytes) = reclaim_plan(&mut victims, 100 * MB, 10 * MB, 20_000, false);
        assert_eq!((ids, bytes), (vec![2, 8], 16 * MB));
        assert_eq!(
            reclaim_plan(&mut victims, 0, 48 * MB, 20_000, false),
            (vec![], 0)
        );
    }

    #[test]
    fn tiles_go_only_once_every_submission_that_may_read_them_has_finished() {
        // Submissions begun 40, queued 3: the retire waits for 43.
        let after = retire_after(40, 3);
        assert_eq!(after, 43);
        assert!(
            !retire_due(after, 1000, 40, 5000),
            "the 3 queued ones may still read it"
        );
        assert!(!retire_due(after, 1000, 42, 5000));
        assert!(retire_due(after, 1000, 43, 5000));
        assert!(
            !retire_due(after, 6000, 50, 5000),
            "and the views need their second"
        );
        assert!(retire_due(after, 6000, 50, 6000));
    }

    /// One texture of the simulated card: its levels (bytes of tiles, level 0 first: 16, 4, 1 MB and 256 KiB, then
    /// the packed tile), which of them have tiles, and when it was last on screen.
    struct Tex {
        id: u64,
        sizes: [u64; 4],
        have: [bool; 4],
        prio: [bool; 4],
        last_onscreen: Option<u64>,
        given_at: u64,
        /// Levels being taken back: (level, submission to wait for).
        retiring: Vec<(usize, u64)>,
        hidden: [bool; 4],
    }

    impl Tex {
        fn new(id: u64, have: [bool; 4]) -> Tex {
            Tex {
                id,
                sizes: [16 * MB, 4 * MB, MB, 256 << 10],
                have,
                prio: [false; 4],
                last_onscreen: None,
                given_at: 0,
                retiring: Vec::new(),
                hidden: [false; 4],
            }
        }

        fn held_bytes(&self) -> u64 {
            (0..4)
                .filter(|&l| self.have[l])
                .map(|l| self.sizes[l])
                .sum()
        }

        fn big(&self) -> u64 {
            (0..4)
                .filter(|&l| {
                    self.have[l] && !self.hidden[l] && self.sizes[l] > crate::priority::KEEP_BYTES
                })
                .map(|l| self.sizes[l])
                .sum()
        }
    }

    /// A card with a budget and a line of the texture room, the other uses of its memory, two submissions counters,
    /// and the textures made level by level. The decisions are the module's own, the loop around them is the game's
    /// (an upload step per second for the textures that wait, a reclaim pass, the retire step).
    struct Card {
        budget: u64,
        room_percent: u64,
        others: u64,
        textures: Vec<Tex>,
        ledger: Ledger,
        started: u64,
        queued: u64,
        finished: u64,
        now: u64,
        peak: u64,
        reclaimed_levels: u64,
        granted_levels: u64,
    }

    impl Card {
        fn used(&self) -> u64 {
            self.others + self.textures.iter().map(Tex::held_bytes).sum::<u64>()
        }

        fn headroom(&self) -> i64 {
            (self.budget / 100 * self.room_percent) as i64 - self.used() as i64
        }

        fn note_peak(&mut self) {
            self.peak = self.peak.max(self.used());
        }

        /// The upload of texture `at`, all four levels held: the cap of everyone, then the priority's when it is on
        /// screen, as `OnDemand::uploaded_levels` does.
        fn upload(&mut self, at: usize) {
            let headroom = self.headroom();
            let global = crate::resource::level_cap_within(headroom, -(1024 * IMB));
            let onscreen = self.textures[at]
                .last_onscreen
                .is_some_and(|t| self.now.saturating_sub(t) <= onscreen_ms());
            let lowest = floor(Some(self.budget), self.room_percent, 0, 95, 512 * MB);
            let extra = if onscreen {
                cap(global, headroom, lowest)
            } else {
                global
            };
            let room = room_for(headroom, lowest, self.ledger.free(512 * MB));
            let now = self.now;
            let tex = &mut self.textures[at];
            let by_global: Vec<usize> = (0..4)
                .filter(|&l| {
                    !tex.have[l] && (tex.sizes[l] <= global || (l == 3 && global >= (64 << 10)))
                })
                .collect();
            let mut candidates: Vec<(u32, u64)> = (0..4)
                .filter(|&l| !tex.have[l] && !by_global.contains(&l) && tex.sizes[l] <= extra)
                .map(|l| (l as u32, tex.sizes[l]))
                .collect();
            let chosen = choose(&mut candidates, room);
            for &l in &by_global {
                tex.have[l] = true;
                tex.given_at = now;
            }
            for l in 0..4usize {
                if chosen & (1u32 << l) != 0 && self.ledger.reserve(tex.sizes[l], 512 * MB) {
                    tex.have[l] = true;
                    tex.prio[l] = true;
                    tex.given_at = now;
                    self.granted_levels += 1;
                }
            }
            self.note_peak();
        }

        fn deficit(&self, at: usize) -> u64 {
            let tex = &self.textures[at];
            (0..4).filter(|&l| !tex.have[l]).map(|l| tex.sizes[l]).sum()
        }

        /// One reclaim pass as `tiles::pass` makes it: the plan, then `begin_retire` (hidden at once, the tiles at
        /// the retire step).
        fn reclaim(&mut self) {
            let want: u64 = (0..self.textures.len())
                .filter(|&i| {
                    self.textures[i]
                        .last_onscreen
                        .is_some_and(|t| self.now.saturating_sub(t) <= onscreen_ms())
                })
                .map(|i| self.deficit(i))
                .sum();
            let need = crate::priority::reclaim_need(self.headroom(), want);
            let mut victims: Vec<Victim> = self
                .textures
                .iter()
                .map(|t| Victim {
                    id: t.id,
                    onscreen: t
                        .last_onscreen
                        .is_some_and(|s| self.now.saturating_sub(s) <= onscreen_ms()),
                    known: t.last_onscreen.is_some(),
                    idle: t
                        .last_onscreen
                        .map_or(self.now, |s| self.now.saturating_sub(s)),
                    given_ago: self.now.saturating_sub(t.given_at),
                    big: t.big(),
                })
                .collect();
            let (ids, _) = reclaim_plan(
                &mut victims,
                need,
                crate::priority::RECLAIM_PASS_BYTES,
                idle_ms(),
                false,
            );
            let after = retire_after(self.started, self.queued);
            for id in ids {
                let tex = self.textures.iter_mut().find(|t| t.id == id).unwrap();
                for l in 0..4 {
                    if tex.have[l] && !tex.hidden[l] && tex.sizes[l] > crate::priority::KEEP_BYTES {
                        tex.hidden[l] = true;
                        tex.retiring.push((l, after));
                    }
                }
            }
        }

        fn retire_step(&mut self) {
            let (finished, now) = (self.finished, self.now);
            for tex in &mut self.textures {
                let mut keep = Vec::new();
                for &(l, after) in &tex.retiring {
                    if retire_due(after, 0, finished, now) {
                        tex.have[l] = false;
                        tex.hidden[l] = false;
                        if tex.prio[l] {
                            tex.prio[l] = false;
                            self.ledger.release(tex.sizes[l]);
                        }
                        self.reclaimed_levels += 1;
                    } else {
                        keep.push((l, after));
                    }
                }
                tex.retiring = keep;
            }
        }
    }

    /// Two textures compete for a card 340 MB past its line (the ceiling of the priority is 350 MB past it): the face
    /// holds only its tail, the other (a big texture of a place the camera left at second 0) holds all its levels.
    fn competing() -> Card {
        let mut card = Card {
            budget: 7000 * MB,
            room_percent: 90,
            others: 0,
            textures: vec![
                Tex::new(1, [false, false, false, true]),
                Tex::new(2, [true, true, true, true]),
            ],
            ledger: Ledger::new(),
            started: 100,
            queued: 0,
            finished: 99,
            now: 0,
            peak: 0,
            reclaimed_levels: 0,
            granted_levels: 0,
        };
        let held: u64 = card.textures.iter().map(Tex::held_bytes).sum();
        card.others = 6300 * MB + 340 * MB - held;
        card.textures[1].last_onscreen = Some(0);
        card
    }

    #[test]
    fn the_on_screen_texture_gets_its_fine_levels_and_the_off_screen_one_is_reclaimed_after_n_seconds()
     {
        let mut card = competing();
        let budget_limit = card.budget / 100 * 97;
        assert!(
            card.headroom() < -300 * IMB,
            "past the line: {}",
            card.headroom() / IMB
        );
        let mut face_full_at = None;
        let mut other_reduced_at = None;
        for second in 1..=60u64 {
            card.now = second * 1000;
            // The face is on screen every second; the other never again.
            card.textures[0].last_onscreen = Some(card.now);
            card.upload(0);
            card.reclaim();
            // A submission is begun each second and the one of the second before finishes.
            card.started += 1;
            card.retire_step();
            card.finished = card.started - 1;
            card.upload(0);
            assert!(
                card.used() <= budget_limit,
                "the budget is respected at second {second}"
            );
            if face_full_at.is_none() && card.textures[0].have == [true; 4] {
                face_full_at = Some(second);
            }
            if other_reduced_at.is_none() && !card.textures[1].have[0] {
                other_reduced_at = Some(second);
            }
        }
        let face_full_at = face_full_at.expect("the face got all its levels");
        let other_reduced_at = other_reduced_at.expect("the other texture was reclaimed");
        // The ceiling (350 MB past the line) lets the face have its three coarser levels at once and not the 16 MB
        // one: that waits for the room the other texture gives back, a second after it is chosen (the fence).
        assert!(
            face_full_at <= other_reduced_at + 1,
            "{face_full_at} {other_reduced_at}"
        );
        // The other texture went only after it was silent for the idle time.
        assert!(
            other_reduced_at * 1000 >= idle_ms(),
            "not before {} ms: {other_reduced_at}",
            idle_ms()
        );
        // It kept its tail (small levels), the face holds its fine ones, the ledger is what the face holds by
        // priority and is within its bound.
        assert!(card.textures[1].have[3]);
        assert!(card.textures[0].have[0] && card.textures[0].have[1]);
        assert!(card.ledger.held() <= 512 * MB);
        assert!(
            card.peak <= budget_limit,
            "peak {} MB of {}",
            card.peak / MB,
            budget_limit / MB
        );
        assert!(card.reclaimed_levels > 0 && card.granted_levels > 0);
    }

    #[test]
    fn nothing_is_reclaimed_while_a_submission_that_may_read_it_is_in_flight() {
        let mut card = competing();
        // The face asks, the other one has been silent for a long time; a submission is begun and stays in flight.
        card.now = 100_000;
        card.textures[0].last_onscreen = Some(card.now);
        card.textures[0].given_at = 0;
        card.textures[1].given_at = 0;
        card.queued = 2;
        card.reclaim();
        let hidden: usize = card.textures[1].hidden.iter().filter(|h| **h).count();
        assert!(hidden > 0, "the plan chose it");
        let held_before = card.textures[1].held_bytes();
        for _ in 0..50 {
            // The GPU is behind: nothing finishes.
            card.now += 1000;
            card.retire_step();
            assert_eq!(
                card.textures[1].held_bytes(),
                held_before,
                "a level was taken under a fence in flight"
            );
        }
        // Everything begun and queued finishes: now the tiles go.
        card.finished = retire_after(card.started, card.queued);
        card.retire_step();
        assert!(card.textures[1].held_bytes() < held_before);
        assert_eq!(card.textures[1].retiring.len(), 0);
    }

    #[test]
    fn the_budget_is_respected_whatever_the_demand() {
        // Many on-screen textures ask for their fine levels at once on a card with little room: the ledger and the
        // ceiling bound what is given, a card past its ceiling gives nothing past the cap of everyone.
        let budget = 7000 * MB;
        let mut card = Card {
            budget,
            room_percent: 90,
            others: 0,
            textures: (0..200)
                .map(|i| Tex::new(i, [false, false, false, true]))
                .collect(),
            ledger: Ledger::new(),
            started: 1,
            queued: 0,
            finished: 1,
            now: 1000,
            peak: 0,
            reclaimed_levels: 0,
            granted_levels: 0,
        };
        // The card stands 100 MB past its line before any grant.
        card.others = 6300 * MB + 100 * MB - card.textures.iter().map(Tex::held_bytes).sum::<u64>();
        let ceiling = card.budget / 100 * 95;
        for round in 0..4 {
            for at in 0..card.textures.len() {
                card.textures[at].last_onscreen = Some(card.now);
                card.upload(at);
                assert!(
                    card.used() <= ceiling + (card.textures.len() as u64) * (256 << 10),
                    "round {round}, texture {at}: {} MB",
                    card.used() / MB
                );
            }
        }
        assert!(card.ledger.held() <= 512 * MB);
        assert!(card.granted_levels > 0, "some were given");
        assert!(
            card.textures.iter().any(|t| !t.have[0]),
            "the demand was more than the room"
        );
        // A card past the ceiling (the other uses grew): nothing more is given by priority.
        card.others += 1000 * MB;
        let before = card.granted_levels;
        for at in 0..card.textures.len() {
            card.textures[at].last_onscreen = Some(card.now);
            card.upload(at);
        }
        assert_eq!(card.granted_levels, before);
    }
}

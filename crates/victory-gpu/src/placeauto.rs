//! `VICTORY_PLACE_AUTO=1` (PLACE3; off by default): which of the title's memory lives in the card's memory, decided by what it
//! saves per frame and by the room the card has, not by a fixed number in the environment.
//!
//! CARD1-T1/T2 (2026-11-29): the same title commands cost 61.0 ms of card time with the default placement and 54.8 with
//! `VICTORY_CARD_BUFFERS_MB=1024`, `VICTORY_CARD_SMALL_MB=256`, `VICTORY_CARD_WINDOWS_MB=1024`, `VICTORY_CARD_WINDOWS_LINE=100`
//! and `VICTORY_TEXTURE_ROOM_PERCENT=60`. The bytes the lists bound off the card fell from 5.4 GB a frame (windows 5.38 GB, buffers
//! 32 MB, 40 MB of shaders' writes into the buffers left in the PC's memory) to 2.0 GB, at the price of 1.26 GB of card memory
//! that the textures gave up (their tile heaps 1,664 to 192 MB: starved) and a card 468 MB over its budget made one under it. A
//! fixed list of numbers cannot say which of those bytes were worth it, and on an 8 GB card with DLSS it cannot be left on:
//! use past the system's budget minus the margin is what makes DLSS answer "out of VRAM" (vram2b).
//!
//! What this does, from the pieces that exist (all of it is off without the switch, and the explicit numbers of the
//! environment keep their say):
//!
//! 1. **Hottest first, by class.** At creation, where nothing is known of a copy yet, the classes are funded in the order of
//!    what a byte of each costs the bus per frame ([`Class`]): the small buffers shaders write (what ~2,700 tiny dispatches read
//!    through dependent loads, and the writes that cross the bus twice), then windows (read by every draw), then the rest. The
//!    small copies take a budget of their own ([`budgets`], `small.rs`), the windows a pool whose room the texture queue keeps
//!    ([`reserve`], counted in `shadow::card_room_kept`). Both are shares of the **budget the layer counts**
//!    (`Host::video_memory`: the system's less the DLSS margin of `lowbudget` and the governor's back-off of `room`), so a card
//!    that gives less room gives smaller budgets, and a distressed one none for windows.
//! 2. **Measured heat after.** `VICTORY_HEAT`'s thread (`shadow/promote.rs`) runs with numbers from here ([`heat_params`]):
//!    it ranks every copy by what the lists bind of it per frame and per MiB of card memory, puts the hottest into the room
//!    the pool leaves, and swaps cold first-come copies for hotter ones (a copy shaders write cannot move: `heat.rs`).
//! 3. **Gives back.** [`pressure`] is the bytes to free: the card over its line (the budget got lower: a flap seen by
//!    `lowbudget`, a step of the governor, DLSS answered 39), the textures with less than half their margin over the floor
//!    under which they get no level, and the on-screen textures that wait for tiles the card has no room for
//!    (`priority::reclaim_need`, what `VICTORY_ROOM_PRIO` reclaims from other textures). The copies on the card that can move
//!    go back to the PC's memory, **coldest first** (`heat::plan` with `give_first_come`), and nothing is promoted while any
//!    pressure lasts. The textures on screen keep priority: this gives way to them, never the other way.
//!
//! Never over the line: every grant is under the line the governor of `heat.rs` draws (96 % of the counted budget less 128 MB
//! and less what was granted and the system's number does not show yet), and the texture queue counts what is kept for
//! placement as used, so it does not fill the room first.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::heat::{Inputs, Params};

const MB: u64 = 1 << 20;

/// The share of the counted budget, in percent, the small buffers' budget may be.
const SMALL_PCT: u64 = 4;
/// The share, in percent, windows' pool (first-come windows and every promotion) may be.
const WINDOWS_PCT: u64 = 8;
/// The line, in hundredths of the counted budget, placement may take the card's use to (the heat governor's).
const LINE_PCT: u64 = 96;

/// Whether the switch is on (`VICTORY_PLACE_AUTO=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACE_AUTO").is_some_and(|v| v == "1"))
}

/// Whether the heat thread runs for it (`VICTORY_PLACE_AUTO_HEAT=0`: only the budgets at creation, no promotions and no
/// give-back at run time; for the A/B of the two halves).
pub(crate) fn heat_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_PLACE_AUTO_HEAT").is_none_or(|v| v != "0"))
}

/// The numbers, from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// The most the small buffers' budget is, in MiB (`VICTORY_PLACE_AUTO_SMALL_MB`, 256).
    pub small_mb: u64,
    /// The most the windows' pool is, in MiB (`VICTORY_PLACE_AUTO_WINDOWS_MB`, 512).
    pub windows_mb: u64,
    /// Bytes kept under the line (`VICTORY_PLACE_AUTO_MARGIN_MB`, 128).
    pub margin: u64,
    /// Bytes the textures keep over the floor under which they get no level (`VICTORY_PLACE_AUTO_TEX_KEEP_MB`, 384): nothing
    /// is promoted with less, and the copies go back when they have less than half.
    pub tex_keep: u64,
}

impl Config {
    /// The numbers `get` says.
    pub(crate) fn from(get: &dyn Fn(&str) -> Option<String>) -> Config {
        let num = |name: &str, default: u64, most: u64| {
            get(name)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
                .min(most)
        };
        Config {
            small_mb: num("VICTORY_PLACE_AUTO_SMALL_MB", 256, 2048),
            windows_mb: num("VICTORY_PLACE_AUTO_WINDOWS_MB", 512, 4096),
            margin: num("VICTORY_PLACE_AUTO_MARGIN_MB", 128, 2048) * MB,
            tex_keep: num("VICTORY_PLACE_AUTO_TEX_KEEP_MB", 384, 4096) * MB,
        }
    }
}

/// The numbers of this process (read once).
pub(crate) fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| Config::from(&|name| std::env::var(name).ok()))
}

/// What is put on the card, hottest per byte first. The order of the variants is the order of the funding: it is what a byte
/// of each is worth in microseconds a frame of bus before anything is measured (the numbers of CARD1: a small buffer is read
/// by dependent loads, 1 to 2 us each, and written by shaders; a window is read by whole draws; the big buffers are the ones
/// that already come first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    /// Title buffers of up to `VICTORY_CARD_SMALL_KB`, which shaders write.
    SmallWritten,
    /// Windows of title memory outside buffers.
    Window,
}

/// `room` bytes shared among the classes in `wants`, the hottest class first: each takes what it asked for or what is left.
pub(crate) fn fund(room: u64, wants: &[(Class, u64)]) -> Vec<(Class, u64)> {
    let mut order: Vec<(Class, u64)> = wants.to_vec();
    order.sort_by_key(|&(class, _)| class);
    let mut left = room;
    order
        .into_iter()
        .map(|(class, want)| {
            let got = want.min(left);
            left -= got;
            (class, got)
        })
        .collect()
}

/// What each class may hold of the card, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Budgets {
    /// The small buffers' budget (`VICTORY_CARD_SMALL_MB`'s place).
    pub small: u64,
    /// The windows' pool: first-come windows and everything the heat thread promotes.
    pub windows: u64,
}

/// The budgets for a card whose counted budget is `budget` bytes (0: not known yet, the small budget is its cap and windows
/// none). While the governor has lowered the budget (`distressed`) the windows get nothing: what they hold is given back and
/// no more is made. Both are shares of the counted budget, funded in the order of [`Class`].
pub(crate) fn budgets(budget: u64, distressed: bool, c: &Config) -> Budgets {
    if budget == 0 {
        return Budgets {
            small: c.small_mb * MB,
            windows: 0,
        };
    }
    let small = (budget / 100 * SMALL_PCT).min(c.small_mb * MB);
    let windows = if distressed {
        0
    } else {
        (budget / 100 * WINDOWS_PCT).min(c.windows_mb * MB)
    };
    let funded = fund(
        budget / 100 * (SMALL_PCT + WINDOWS_PCT),
        &[(Class::SmallWritten, small), (Class::Window, windows)],
    );
    let of = |class: Class| funded.iter().find(|f| f.0 == class).map_or(0, |f| f.1);
    Budgets {
        small: of(Class::SmallWritten),
        windows: of(Class::Window),
    }
}

/// The line the card's use may not be taken past by a copy made now: the heat governor's.
pub(crate) fn ceiling(budget: u64, c: &Config) -> u64 {
    (budget / 100 * LINE_PCT).saturating_sub(c.margin)
}

/// Whether a window of `size` bytes may be made on the card, the card using `used` of a counted `budget`, the pool holding
/// `held` bytes (first-come windows and promotions).
pub(crate) fn window_admits(
    budget: u64,
    used: u64,
    size: u64,
    held: u64,
    distressed: bool,
    c: &Config,
) -> bool {
    held.saturating_add(size) <= budgets(budget, distressed, c).windows
        && used.saturating_add(size) <= ceiling(budget, c)
}

/// The bytes the texture queue leaves free for windows not made yet (counted as used by it, as the room kept for the buffers'
/// copies is): the pool less what it holds. 0 with the budget unknown or lowered.
pub(crate) fn reserve(budget: u64, distressed: bool, held: u64, c: &Config) -> u64 {
    budgets(budget, distressed, c).windows.saturating_sub(held)
}

/// The numbers of the heat thread's passes with the switch on: the pool as the cap (less the first-come windows, which are
/// counted apart), the line, margin and textures' margin of this module, and the give-back that reaches first-come copies.
/// Everything else (what is cold, how many a pass, the least worth moving) stays as `base` has it.
pub(crate) fn heat_params(
    base: &Params,
    budget: u64,
    distressed: bool,
    windows_held: u64,
    c: &Config,
) -> Params {
    let pool = budgets(budget, distressed, c).windows;
    Params {
        cap: pool.saturating_sub(windows_held),
        line_pct: LINE_PCT,
        margin: c.margin,
        tex_keep: i64::try_from(c.tex_keep).unwrap_or(i64::MAX),
        swap: true,
        give_first_come: true,
        ..base.clone()
    }
}

/// The parts of the pressure on the card, bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pressure {
    /// The card's use over the line (the counted budget is lower than the card's use needs: a flap, the governor, DLSS).
    pub over: u64,
    /// What the textures lack of half their margin over the floor.
    pub textures_short: u64,
    /// What the textures on screen wait for (`priority::reclaim_need`), given as the bytes it says.
    pub on_screen: u64,
}

impl Pressure {
    /// The bytes to free.
    pub(crate) fn total(&self) -> u64 {
        self.over
            .saturating_add(self.textures_short)
            .saturating_add(self.on_screen)
    }
}

/// The pressure on the card: `i` is what the pass read, `p` the numbers it runs with ([`heat_params`]), `on_screen` the bytes
/// `priority::reclaim_need` asked for.
pub(crate) fn pressure(i: &Inputs, p: &Params, on_screen: u64) -> Pressure {
    let over = i.used.saturating_sub(crate::heat::ceiling(p, i));
    let half = p.tex_keep / 2;
    let textures_short = if i.tex_room == i64::MAX {
        0
    } else {
        u64::try_from(half.saturating_sub(i.tex_room)).unwrap_or(0)
    };
    Pressure {
        over,
        textures_short,
        on_screen,
    }
}

/// What a pass frees: the pressure, but never more than the copies that can move hold (the rest is not ours to give), and
/// never less than the card's own `over` the line (nothing is promoted while it lasts).
pub(crate) fn to_free(pr: &Pressure, movable_held: u64) -> u64 {
    pr.total().min(movable_held).max(pr.over)
}

/// The counted budget as the places that decide last read it, for the readers that do not read the card (the texture queue's
/// room): 0 until something read it.
static BUDGET: AtomicU64 = AtomicU64::new(0);
/// Windows turned down at creation (the pool full, or no room), and their bytes.
static REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Bytes given back for pressure, and the last pressure a pass found (over, textures short, on screen), in MiB.
static GAVE: AtomicU64 = AtomicU64::new(0);
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The counted budget was `budget` just now.
pub(crate) fn note_budget(budget: u64) {
    BUDGET.store(budget, Relaxed);
}

/// The counted budget as last noted.
pub(crate) fn budget() -> u64 {
    BUDGET.load(Relaxed)
}

/// A window of `size` bytes was turned down for want of room.
pub(crate) fn refused(size: u64) {
    REFUSED[0].fetch_add(1, Relaxed);
    REFUSED[1].fetch_add(size, Relaxed);
}

/// A pass found `pr` and gave back `bytes`.
pub(crate) fn pass_done(pr: &Pressure, bytes: u64) {
    LAST[0].store(pr.over / MB, Relaxed);
    LAST[1].store(pr.textures_short / MB, Relaxed);
    LAST[2].store(pr.on_screen / MB, Relaxed);
    GAVE.fetch_add(bytes, Relaxed);
}

/// The line for the frame line, with what the pool holds: `windows` first-come windows' bytes and `promoted` the heat
/// thread's.
pub(crate) fn line(
    small_held: u64,
    small_most: u64,
    windows: u64,
    promoted: u64,
) -> Option<String> {
    if !on() {
        return None;
    }
    let c = config();
    let budget = budget();
    let b = budgets(budget, crate::room::distressed(), c);
    Some(format!(
        "place auto (VICTORY_PLACE_AUTO=1, heat {}): counted budget {} MB; small buffers {} MB of {} MB (budget {} MB); windows pool {} MB of {} MB \
         ({} MB first come, {} MB promoted), kept for the windows not made {} MB; windows turned down {} ({} MB); pressure at the last pass: \
         {} MB over the line, {} MB short of half the textures' margin, {} MB for textures on screen; given back for it {} MB since the start",
        u8::from(heat_on()),
        budget / MB,
        small_held / MB,
        small_most / MB,
        b.small / MB,
        (windows + promoted) / MB,
        b.windows / MB,
        windows / MB,
        promoted / MB,
        reserve(budget, crate::room::distressed(), windows + promoted, c) / MB,
        REFUSED[0].load(Relaxed),
        REFUSED[1].load(Relaxed) / MB,
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed),
        LAST[2].load(Relaxed),
        GAVE.load(Relaxed) / MB,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heat::{Cand, Governor, plan};
    use crate::lowbudget::{LowWater, counted_with};
    use crate::room::govern_with;

    fn c() -> Config {
        Config::from(&|_| None)
    }

    fn base() -> Params {
        Params::from(&|_| None)
    }

    #[test]
    fn the_numbers_have_their_defaults_and_the_environment_changes_them() {
        let d = c();
        assert_eq!(
            (d.small_mb, d.windows_mb, d.margin, d.tex_keep),
            (256, 512, 128 * MB, 384 * MB)
        );
        let table = |name: &str| match name {
            "VICTORY_PLACE_AUTO_SMALL_MB" => Some("64".to_string()),
            "VICTORY_PLACE_AUTO_WINDOWS_MB" => Some("nope".to_string()),
            "VICTORY_PLACE_AUTO_TEX_KEEP_MB" => Some("999999".to_string()),
            _ => None,
        };
        let e = Config::from(&table);
        assert_eq!(e.small_mb, 64);
        assert_eq!(e.windows_mb, 512, "a number that is not one is the default");
        assert_eq!(e.tex_keep, 4096 * MB, "and one too big is the most");
    }

    #[test]
    fn the_hottest_class_is_funded_first_and_the_rest_gets_what_is_left() {
        let wants = [(Class::Window, 500), (Class::SmallWritten, 300)];
        // Whatever the order they are asked in, the small written buffers come first.
        assert_eq!(
            fund(1000, &wants),
            vec![(Class::SmallWritten, 300), (Class::Window, 500)]
        );
        assert_eq!(
            fund(400, &wants),
            vec![(Class::SmallWritten, 300), (Class::Window, 100)]
        );
        assert_eq!(
            fund(200, &wants),
            vec![(Class::SmallWritten, 200), (Class::Window, 0)]
        );
        assert_eq!(
            fund(0, &wants),
            vec![(Class::SmallWritten, 0), (Class::Window, 0)]
        );
    }

    #[test]
    fn the_budgets_are_shares_of_the_counted_budget_and_windows_go_when_it_is_lowered() {
        let c = c();
        // The 8 GB card of the pilot: a counted budget of 7,100 MB.
        let b = budgets(7100 * MB, false, &c);
        assert_eq!(b.small, 256 * MB);
        assert_eq!(b.windows, 512 * MB);
        // A card that gives less room gives smaller budgets: 4 and 8 percent of 2,000 MB.
        let small = budgets(2000 * MB, false, &c);
        assert_eq!(small.small, 2000 / 100 * 4 * MB);
        assert_eq!(small.windows, 2000 / 100 * 8 * MB);
        // The governor has lowered the budget: no windows, the small budget stays (what is there cannot move).
        let lowered = budgets(6600 * MB, true, &c);
        assert_eq!(lowered.windows, 0);
        assert_eq!(lowered.small, 256 * MB);
        // The budget is not known yet: the small cap, no windows.
        assert_eq!(
            budgets(0, false, &c),
            Budgets {
                small: 256 * MB,
                windows: 0
            }
        );
        // The two together never pass the 12 percent whatever the numbers.
        let big = Config::from(&|n: &str| {
            matches!(
                n,
                "VICTORY_PLACE_AUTO_SMALL_MB" | "VICTORY_PLACE_AUTO_WINDOWS_MB"
            )
            .then(|| "4000".to_string())
        });
        let b = budgets(7000 * MB, false, &big);
        assert!(b.small + b.windows <= 7000 / 100 * 12 * MB);
    }

    #[test]
    fn a_window_is_made_only_under_the_line_and_inside_its_pool() {
        let c = c();
        let budget = 7100 * MB;
        let line = ceiling(budget, &c);
        assert_eq!(line, 7100 / 100 * 96 * MB - 128 * MB);
        assert!(window_admits(budget, 5000 * MB, 64 * MB, 0, false, &c));
        // The pool: 512 MB held, 64 MB more does not fit; 448 held does.
        assert!(!window_admits(
            budget,
            5000 * MB,
            64 * MB,
            512 * MB,
            false,
            &c
        ));
        assert!(window_admits(
            budget,
            5000 * MB,
            64 * MB,
            448 * MB,
            false,
            &c
        ));
        // The line: the card at the line less 63 MB takes no 64 MB.
        assert!(!window_admits(
            budget,
            line - 63 * MB,
            64 * MB,
            0,
            false,
            &c
        ));
        assert!(window_admits(budget, line - 64 * MB, 64 * MB, 0, false, &c));
        // Distressed: none.
        assert!(!window_admits(budget, 1000 * MB, MB, 0, true, &c));
        // What the texture queue keeps is the pool's free part and nothing when lowered or unknown.
        assert_eq!(reserve(budget, false, 100 * MB, &c), 412 * MB);
        assert_eq!(reserve(budget, false, 900 * MB, &c), 0);
        assert_eq!(reserve(budget, true, 0, &c), 0);
        assert_eq!(reserve(0, false, 0, &c), 0);
    }

    #[test]
    fn the_heat_numbers_are_the_pool_and_the_gift_of_first_come_copies() {
        let c = c();
        let b = base();
        let p = heat_params(&b, 7100 * MB, false, 100 * MB, &c);
        assert_eq!(p.cap, 412 * MB);
        assert_eq!((p.line_pct, p.margin), (96, 128 * MB));
        assert_eq!(p.tex_keep, (384 * MB) as i64);
        assert!(p.swap && p.give_first_come);
        // What the base decides is kept.
        assert_eq!(
            (p.every_ms, p.min_us, p.per_tick),
            (b.every_ms, b.min_us, b.per_tick)
        );
        // A pool full of first-come windows leaves nothing to promote; a lowered budget none either.
        assert_eq!(heat_params(&b, 7100 * MB, false, 600 * MB, &c).cap, 0);
        assert_eq!(heat_params(&b, 6000 * MB, true, 0, &c).cap, 0);
        // And off the switch the base has no give-back of first-come copies.
        assert!(!b.give_first_come);
    }

    fn inputs(budget_mb: u64, used_mb: u64, tex_mb: i64) -> Inputs {
        Inputs {
            budget: budget_mb * MB,
            used: used_mb * MB,
            tex_room: if tex_mb == i64::MAX {
                i64::MAX
            } else {
                tex_mb * MB as i64
            },
        }
    }

    #[test]
    fn the_pressure_is_the_card_over_its_line_and_the_textures_short_of_their_margin() {
        let c = c();
        let p = heat_params(&base(), 7000 * MB, false, 0, &c);
        // The line: 96 % of 7,000 less 128 = 6,592 MB.
        let calm = pressure(&inputs(7000, 6000, 1000), &p, 0);
        assert_eq!(calm, Pressure::default());
        assert_eq!(calm.total(), 0);
        let over = pressure(&inputs(7000, 6700, 1000), &p, 0);
        assert_eq!((over.over, over.textures_short), (108 * MB, 0));
        // Textures 100 MB over the floor with 384 kept: half is 192, 92 short.
        let short = pressure(&inputs(7000, 6000, 100), &p, 0);
        assert_eq!(short.textures_short, 92 * MB);
        // Past the floor (they lost it): the half and the way past it.
        let lost = pressure(&inputs(7000, 6000, -50), &p, 0);
        assert_eq!(lost.textures_short, 242 * MB);
        // Textures on screen waiting add what they wait for.
        let screen = pressure(&inputs(7000, 6000, 1000), &p, 64 * MB);
        assert_eq!(screen.total(), 64 * MB);
        // Unlimited textures: no pressure from them.
        assert_eq!(
            pressure(&inputs(7000, 6000, i64::MAX), &p, 0).textures_short,
            0
        );
    }

    #[test]
    fn a_pass_frees_what_can_move_but_the_line_is_the_lines() {
        let pr = Pressure {
            over: 50 * MB,
            textures_short: 100 * MB,
            on_screen: 0,
        };
        assert_eq!(to_free(&pr, 1000 * MB), 150 * MB);
        // Only 80 MB can move: that much, which is more than the line asks.
        assert_eq!(to_free(&pr, 80 * MB), 80 * MB);
        // Nothing can move: the line still blocks promotions (the over is kept).
        assert_eq!(to_free(&pr, 0), 50 * MB);
        // No pressure, nothing.
        assert_eq!(to_free(&Pressure::default(), 1000 * MB), 0);
    }

    // The model of the card: the system's budget flaps, DLSS and the governor lower what the layer counts, the textures move,
    // and the pass of the heat thread runs as `shadow/promote.rs` runs it (the same functions, the card's answers made up).

    #[derive(Clone)]
    struct Item {
        id: u64,
        bytes: u64,
        us: f64,
        on_card: bool,
        promoted: bool,
        /// Shaders write it: it cannot move.
        written: bool,
        idle: u32,
    }

    impl Item {
        fn cand(&self) -> Cand {
            Cand {
                id: self.id,
                bytes: self.bytes,
                us: self.us,
                idle: self.idle,
                on_card: self.on_card,
                promoted: self.promoted,
                movable: !self.written,
            }
        }

        /// What a MiB of card memory saves a frame (`Cand::score`).
        fn score(&self) -> f64 {
            self.us / (self.bytes as f64 / MB as f64)
        }
    }

    struct Random(u64);
    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) % n
        }
    }

    struct Model {
        items: Vec<Item>,
        /// Everything else the card holds: the textures, targets, DLSS.
        others: u64,
        ring: LowWater,
        gov: crate::room::Governor,
        backoff: u64,
        heat: Governor,
        now: u64,
    }

    impl Model {
        fn on_card(&self) -> u64 {
            self.items
                .iter()
                .filter(|i| i.on_card)
                .map(|i| i.bytes)
                .sum()
        }

        /// What the system says the card's use is.
        fn used(&self) -> u64 {
            self.others + self.on_card()
        }

        /// The bytes of the copies that can move and are on the card.
        fn movable_held(&self) -> u64 {
            self.items
                .iter()
                .filter(|i| i.on_card && !i.written)
                .map(|i| i.bytes)
                .sum()
        }

        /// The counted budget for the system's `os`: against its lowest level of the window less the margin (DLSS room),
        /// less the governor's back-off.
        fn counted(&mut self, os: u64) -> u64 {
            self.ring.note(self.now, os);
            let low = self.ring.low(self.now, 90_000);
            govern_with(counted_with(os, low, 128 * MB), self.backoff)
        }
    }

    /// What one pass did: the ids put back, the ids put on the card, and the bytes it was to free.
    struct Done {
        back: Vec<u64>,
        put: Vec<u64>,
        freed_for: u64,
    }

    /// One pass of the heat thread as `heat_pass` runs it with the switch on.
    fn pass(m: &mut Model, budget: u64, tex_room: i64, on_screen: u64) -> Done {
        let cfg = c();
        let windows_held: u64 = m
            .items
            .iter()
            .filter(|i| i.on_card && !i.promoted && !i.written)
            .map(|i| i.bytes)
            .sum();
        let p = heat_params(&base(), budget, m.backoff > 0, windows_held, &cfg);
        let inputs = Inputs {
            budget,
            used: m.used(),
            tex_room,
        };
        let promoted: u64 = m.items.iter().filter(|i| i.promoted).map(|i| i.bytes).sum();
        let pr = pressure(&inputs, &p, on_screen);
        let freed_for = to_free(&pr, m.movable_held());
        let room = m.heat.room(m.now, &inputs, &p, promoted);
        let cands: Vec<Cand> = m.items.iter().map(Item::cand).collect();
        let decided = plan(&cands, room, freed_for, &p);
        let mut back = Vec::new();
        for id in &decided.demote {
            let it = m.items.iter_mut().find(|i| i.id == *id).unwrap();
            it.on_card = false;
            it.promoted = false;
            back.push(*id);
        }
        let mut put = Vec::new();
        for id in &decided.promote {
            let bytes = m.items.iter().find(|i| i.id == *id).unwrap().bytes;
            let now_inputs = Inputs {
                used: m.used(),
                ..inputs
            };
            let promoted: u64 = m.items.iter().filter(|i| i.promoted).map(|i| i.bytes).sum();
            if m.heat
                .grant(m.now, &now_inputs, &p, promoted, bytes)
                .is_err()
            {
                break;
            }
            // Never past the line with the grant in it, and the textures keep their margin.
            assert!(
                m.used() + bytes <= crate::heat::ceiling(&p, &now_inputs),
                "a grant of {} MB over the line: used {} MB, line {} MB",
                bytes / MB,
                m.used() / MB,
                crate::heat::ceiling(&p, &now_inputs) / MB
            );
            assert!(tex_room == i64::MAX || tex_room - p.tex_keep >= bytes as i64);
            let it = m.items.iter_mut().find(|i| i.id == *id).unwrap();
            it.on_card = true;
            it.promoted = true;
            it.idle = 0;
            put.push(*id);
        }
        Done {
            back,
            put,
            freed_for,
        }
    }

    /// The pilot's card: a counted budget near 7,000 MB, a title with 207 MB of small buffers that shaders write (on the
    /// card, they cannot move), 384 MB of first-come windows (two of them cold) and 12 windows that were left in the PC's
    /// memory, of 16 to 48 MB, with rising heat.
    fn pilot_model() -> Model {
        let mut items = Vec::new();
        let mut id = 1;
        for _ in 0..3 {
            items.push(Item {
                id,
                bytes: 69 * MB,
                us: 600.0,
                on_card: true,
                promoted: false,
                written: true,
                idle: 0,
            });
            id += 1;
        }
        for k in 0..6u64 {
            items.push(Item {
                id,
                bytes: 64 * MB,
                us: if k < 2 { 5.0 } else { 900.0 },
                on_card: true,
                promoted: false,
                written: false,
                idle: if k < 2 { 100 } else { 0 },
            });
            id += 1;
        }
        for k in 0..12u64 {
            items.push(Item {
                id,
                bytes: (16 + 8 * (k % 5)) * MB,
                us: 300.0 + 150.0 * k as f64,
                on_card: false,
                promoted: false,
                written: false,
                idle: 0,
            });
            id += 1;
        }
        Model {
            items,
            others: 5400 * MB,
            ring: LowWater::new(),
            gov: crate::room::Governor::new(),
            backoff: 0,
            heat: Governor::new(),
            now: 10_000,
        }
    }

    /// Runs `passes` half-second passes with the card calm (no pressure), as the pilot's card is after the world's load.
    fn settle(m: &mut Model, budget: u64, passes: u32) -> Vec<u64> {
        let mut put_all = Vec::new();
        for _ in 0..passes {
            m.now += 500;
            let done = pass(m, budget, 2000 * MB as i64, 0);
            // Cold ones go before warm ones: scores never fall along the list put back.
            let scores: Vec<f64> = done
                .back
                .iter()
                .map(|id| m.items.iter().find(|i| i.id == *id).unwrap().score())
                .collect();
            assert!(scores.windows(2).all(|w| w[0] <= w[1] + 1e-9), "{scores:?}");
            put_all.extend(done.put);
        }
        put_all
    }

    #[test]
    fn hot_first_the_hottest_per_mib_goes_on_the_card_first_and_the_cold_first_come_windows_make_room()
     {
        let mut m = pilot_model();
        let budget = m.counted(7100 * MB);
        let put = settle(&mut m, budget, 60);
        assert!(!put.is_empty(), "something was put on the card");
        // The order of the promotions in a pass is the hottest per MiB first: the first pass puts the hottest of all first.
        let mut first = pilot_model();
        let budget_first = first.counted(7100 * MB);
        let best = first
            .items
            .iter()
            .filter(|i| !i.written && !i.on_card)
            .map(Item::score)
            .fold(0.0, f64::max);
        first.now += 500;
        let done = pass(&mut first, budget_first, 2000 * MB as i64, 0);
        let scores: Vec<f64> = done
            .put
            .iter()
            .map(|id| first.items.iter().find(|i| i.id == *id).unwrap().score())
            .collect();
        assert!(!scores.is_empty());
        assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
        assert!(
            (scores[0] - best).abs() < 1e-9,
            "the hottest is first: {scores:?} of {best}"
        );
        // The cold first-come windows were swapped out for hotter ones.
        assert!(m.items.iter().filter(|i| i.us == 5.0).all(|i| !i.on_card));
        // What was put on the card scores more than what was left off it among the copies that are worth moving at all.
        let coldest_on = m
            .items
            .iter()
            .filter(|i| i.promoted)
            .map(Item::score)
            .fold(f64::MAX, f64::min);
        let hottest_off = m
            .items
            .iter()
            .filter(|i| !i.on_card && !i.written && i.score() >= 20.0)
            .map(Item::score)
            .fold(0.0, f64::max);
        assert!(
            hottest_off <= coldest_on,
            "off {hottest_off}, on {coldest_on}"
        );
        // The pool held: first-come windows plus promotions inside it.
        let held = m.movable_held();
        assert!(
            held <= budgets(budget, false, &c()).windows,
            "{} MB",
            held / MB
        );
        // The small buffers that shaders write were never touched.
        assert!(m.items.iter().filter(|i| i.written).all(|i| i.on_card));
    }

    #[test]
    fn under_pressure_the_copies_go_back_coldest_first_and_nothing_is_promoted_while_it_lasts() {
        let mut m = pilot_model();
        let budget = m.counted(7100 * MB);
        settle(&mut m, budget, 30);
        let held_before = m.movable_held();
        assert!(held_before > 256 * MB);
        // The textures grow and have 100 MB over their floor: short of half of 384 MB by 92 MB. Cold ones go; no promotion.
        let done = pass(&mut m, budget, 100 * MB as i64, 0);
        assert_eq!(done.freed_for, 92 * MB);
        assert!(
            done.put.is_empty(),
            "no promotion under pressure: {:?}",
            done.put
        );
        let freed: u64 = done
            .back
            .iter()
            .map(|id| m.items.iter().find(|i| i.id == *id).unwrap().bytes)
            .sum();
        assert!(freed >= 92 * MB, "{} MB", freed / MB);
        // The hottest copy on the card stays while colder ones could go.
        let hottest = m
            .items
            .iter()
            .filter(|i| !i.written)
            .map(Item::score)
            .fold(0.0, f64::max);
        let hottest_on = m
            .items
            .iter()
            .filter(|i| i.on_card && !i.written)
            .map(Item::score)
            .fold(0.0, f64::max);
        assert!(
            (hottest - hottest_on).abs() < 1e-9,
            "{hottest_on} against {hottest}"
        );
        // Textures on screen waiting for tiles with no room ask for more: the next pass gives more back.
        let held_mid = m.movable_held();
        let done = pass(&mut m, budget, 1000 * MB as i64, 128 * MB);
        assert_eq!(done.freed_for, 128 * MB);
        assert!(done.put.is_empty());
        assert!(
            !done.back.is_empty(),
            "textures on screen wait: room is given back"
        );
        assert!(m.movable_held() < held_mid);
        // Calm again, with the textures' margin back: nothing is asked of the copies.
        m.now += 2000;
        let done = pass(&mut m, budget, 2000 * MB as i64, 0);
        assert_eq!(done.freed_for, 0);
    }

    /// Whatever the system's budget does (a flap of 185 MB every second or two, as the pilot saw), whatever the governor does
    /// in answer, whatever the textures ask for: no grant ever takes the card past the line, the textures keep their margin
    /// whenever something is promoted, nothing is promoted while the card is over its line, and when the line falls under the
    /// card's use the copies that can move bring it back in the pass that finds it, as far as they go.
    #[test]
    fn under_a_flapping_budget_and_the_governor_the_card_is_never_taken_over_the_line_and_room_is_given_back()
     {
        let (mut total_put, mut total_back, mut over_passes) = (0usize, 0usize, 0u32);
        for seed in 1..=40u64 {
            let mut random =
                Random(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
            let mut m = pilot_model();
            m.others = (4800 + random.below(1000)) * MB;
            let high = 7189 * MB;
            for step in 0..400u64 {
                m.now += 500;
                // The system's budget: high, with a dip of 185 MB for a second of every two or three.
                let os = if (step / 2) % (2 + seed % 2) == 0 {
                    high
                } else {
                    high - 185 * MB
                };
                // The others move a few hundred MB either way, as the textures stream.
                let moved = random.below(300) * MB;
                m.others = if random.below(2) == 0 {
                    (m.others + moved).min(6400 * MB)
                } else {
                    m.others.saturating_sub(moved).max(3500 * MB)
                };
                // The governor: trouble when the card is tight against what is counted (a wait ran out).
                let counted = m.counted(os);
                if m.used() >= counted / 100 * 99 && random.below(4) == 0 {
                    if let Some(change) = m.gov.distress(m.now, os) {
                        m.backoff = change.to;
                    }
                } else if let Some(change) = m.gov.tick(m.now) {
                    m.backoff = change.to;
                }
                let budget = m.counted(os);
                // Textures' room over their floor follows what is left under their line (80 %) and a tail zone of 17 %.
                let tex_room =
                    (budget / 100 * 80) as i64 - m.used() as i64 + (budget / 100 * 17) as i64;
                let on_screen = if random.below(6) == 0 { 96 * MB } else { 0 };
                let used_before = m.used();
                let done = pass(&mut m, budget, tex_room, on_screen);
                total_put += done.put.len();
                total_back += done.back.len();
                let p = heat_params(&base(), budget, m.backoff > 0, 0, &c());
                let line = crate::heat::ceiling(
                    &p,
                    &Inputs {
                        budget,
                        used: used_before,
                        tex_room,
                    },
                );
                if used_before > line {
                    over_passes += 1;
                    // What can move is put back until the card is under the line, or none is left to move.
                    assert!(
                        m.used() <= line || m.movable_held() == 0,
                        "seed {seed} step {step}: over the line by {} MB with {} MB that can move",
                        (m.used() - line) / MB,
                        m.movable_held() / MB
                    );
                    assert!(done.put.is_empty(), "nothing is promoted over the line");
                }
                // Past the counted budget itself: no promotion either.
                if m.used() > budget {
                    assert!(done.put.is_empty());
                }
            }
        }
        assert!(
            total_put > 0 && total_back > 0 && over_passes > 0,
            "{total_put} {total_back} {over_passes}"
        );
    }

    #[test]
    fn when_the_budget_falls_what_can_move_goes_and_the_small_written_buffers_are_never_touched() {
        let mut m = pilot_model();
        let high = 7189 * MB;
        let budget = m.counted(high);
        settle(&mut m, budget, 40);
        let used_high = m.used();
        assert!(m.movable_held() > 0);
        // The governor takes its most (25 %) and the system's budget dips by 185 MB beside it: the line falls under the use.
        m.backoff = high / 100 * 25;
        m.now += 500;
        let budget = m.counted(high - 185 * MB);
        let p = heat_params(&base(), budget, true, 0, &c());
        let line = crate::heat::ceiling(
            &p,
            &Inputs {
                budget,
                used: used_high,
                tex_room: i64::MAX,
            },
        );
        assert!(
            used_high > line,
            "the test wants the card over the new line"
        );
        let done = pass(&mut m, budget, 2000 * MB as i64, 0);
        assert!(done.put.is_empty());
        assert!(!done.back.is_empty());
        // Everything that could move went (more than the line asked: the card is still over, and nothing is left to give).
        assert_eq!(m.movable_held(), 0);
        assert!(m.used() <= used_high - 200 * MB);
        // The small buffers that shaders write are where they were.
        assert!(m.items.iter().filter(|i| i.written).all(|i| i.on_card));
    }
}

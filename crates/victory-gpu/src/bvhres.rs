//! Residency of the structure builder's arenas (`VICTORY_BVH_LEAN`, RT3): which of the pages of
//! title memory by address ([`crate::memory`]) are on the card, and which are in the PC's memory
//! where the card reads them over the bus.
//!
//! The title's structures (the world's, unpacked in place by the builder, and the skinned
//! meshes' refitted every frame) lie in arenas of 64 MiB with a copy on the card. In the one run
//! that ever had the builder on the 8 GB card there were 1,230 MB of them and the card had room
//! for 592: the rest was made in the PC's memory, and a node test that walks it over a bus of
//! 8 lanes waits for every step (a skinning list read the same way took 50 ms against 4.5 on the
//! card). Nothing says which pages the rays use, and the card cannot hold all of them, so what is
//! kept here is a **working set**: a page that is used is on the card, one that has not been
//! for a while is in the PC's memory, with a hard limit ([`Config::card_pages`]) on how many are
//! on the card.
//!
//! The pieces, none of which needs the title or the card to be tested:
//!
//! - **placement** ([`Planner::place`]): a new page goes to the card while the budget has room,
//!   and a share of it is kept for pages the builder writes (a skinned mesh's structure is read
//!   and written every frame: over the bus it costs most), which come after the static ones;
//! - **a reference bit that loses no access** (`VICTORY_BVH_PROBE`, `MEMORY_PROBE` in a
//!   directory entry): the host puts the flag on some pages at a time ([`Step::flag`]); the
//!   shaders read them as always and note their numbers in the faults list, which the host reads
//!   once a frame ([`Planner::touched`]). A page flagged for [`Config::grace`] frames and not
//!   touched is a page nobody used in that time. Nothing is read as zeros, nothing is turned
//!   off: the flag is the only difference;
//! - **demand paging** ([`Step::moves`]): a page of the PC's memory that was touched and waits
//!   for a place on the card takes the place of a page of the card that has not been touched in
//!   [`Config::cold`] flagged periods in a row. A move is two steps with the card in between
//!   ([`Planner::copied`], [`Planner::finished`]): the page's bytes are copied on the card in
//!   the list that is recorded, and the directory is changed at the submission of a later one,
//!   so that no list ever reads a place that has not been filled.
//!
//! shortcut: the reference bit sees whether a page was touched in a period, not how often.
//! shortcut: a page that is written by the builder is never moved while it is written
//! ([`Config::young`] frames after the last write it was named for).

use std::collections::HashMap;

/// A 64 KiB page of title memory by address.
pub(crate) const PAGE: u64 = 1 << 16;

/// Where a page's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Tier {
    /// In the card's own memory.
    Card,
    /// In the PC's memory, read by the card over the bus.
    Host,
}

impl Tier {
    pub(crate) fn other(self) -> Tier {
        match self {
            Tier::Card => Tier::Host,
            Tier::Host => Tier::Card,
        }
    }
}

/// What a page holds, as far as it is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Written by the builder in a frame (a refit or a build); named for it again and again.
    Dynamic,
    /// Everything else: structures unpacked once, pages taken from faults.
    Static,
}

/// What the planner is told to keep to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// The most pages on the card (a move to the card counts from its start).
    pub(crate) card_pages: usize,
    /// Of the card's pages, the share (percent) static pages may take at placement.
    pub(crate) static_share: usize,
    /// Frames a page that came, or was last written, is left alone.
    pub(crate) young: u64,
    /// Pages flagged for the reference bit per frame, at most (0: none, and so no moves).
    pub(crate) rate: usize,
    /// Frames a page keeps its flag.
    pub(crate) grace: u64,
    /// Flagged periods in a row without a touch before a page of the card is cold.
    pub(crate) cold: u32,
    /// Moves that begin in a frame, at most.
    pub(crate) moves: usize,
    /// Moves in the air, at most (a move is in the air from its start to its end).
    pub(crate) in_air: usize,
}

impl Config {
    /// The card's share is `mb` megabytes.
    pub(crate) fn with_card_mb(mb: u64) -> Config {
        Config {
            card_pages: (mb * (1 << 20) / PAGE) as usize,
            static_share: 70,
            young: 120,
            rate: 192,
            grace: 2,
            cold: 3,
            moves: 8,
            in_air: 16,
        }
    }
}

/// What a move does to a page's tier, and how far it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Begun: the card is to copy the page's bytes (in a list not yet submitted).
    Copying,
    /// The copy is in a submitted list: the directory may be changed at the next submission.
    Copied,
}

#[derive(Clone, Copy, Debug)]
struct Move {
    to: Tier,
    since: u64,
    phase: Phase,
}

#[derive(Clone, Debug)]
struct Page {
    tier: Tier,
    class: Class,
    born: u64,
    /// The last frame the builder was named to write it.
    written: u64,
    /// The last frame it was seen touched (0: never).
    touched: u64,
    /// The frame its flag was put on (0: it has none).
    flagged: u64,
    /// Whether it was touched while the flag was on.
    hit: bool,
    /// Flagged periods in a row that ended without a touch.
    clean: u32,
    mv: Option<Move>,
}

/// What [`Planner::step`] asks for.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Step {
    /// Pages to put the flag on.
    pub(crate) flag: Vec<u64>,
    /// Pages whose flag is to come off (the period has ended).
    pub(crate) unflag: Vec<u64>,
    /// Moves to begin: the page and the tier it goes to.
    pub(crate) moves: Vec<(u64, Tier)>,
}

/// Counts since the last line.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub(crate) periods: u64,
    pub(crate) hit: [u64; 2],
    pub(crate) ended: [u64; 2],
    pub(crate) promoted: u64,
    pub(crate) demoted: u64,
    pub(crate) aborted: u64,
    pub(crate) waiting: u64,
}

pub(crate) struct Planner {
    cfg: Config,
    pages: HashMap<u64, Page>,
    /// Page numbers in the order the flags go round.
    order: Vec<u64>,
    cursor: usize,
    /// Pages on the card, counting the moves to it.
    card: usize,
    /// Of them, static (by class now).
    card_static: usize,
    /// Host pages touched and waiting for the card, oldest first.
    waiting: Vec<u64>,
    in_air: usize,
    /// Moves given up since the caller last looked: the page and the tier it was to go to.
    cancelled: Vec<(u64, Tier)>,
    stats: Stats,
}

fn index(tier: Tier) -> usize {
    match tier {
        Tier::Card => 0,
        Tier::Host => 1,
    }
}

impl Planner {
    pub(crate) fn new(cfg: Config) -> Planner {
        Planner {
            cfg,
            pages: HashMap::new(),
            order: Vec::new(),
            cursor: 0,
            card: 0,
            card_static: 0,
            waiting: Vec::new(),
            in_air: 0,
            cancelled: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// The moves that were given up (the page was written, or used again, or taken away) since the
    /// last call: the caller gives back the place it had taken for each.
    pub(crate) fn take_cancelled(&mut self) -> Vec<(u64, Tier)> {
        std::mem::take(&mut self.cancelled)
    }

    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Pages the card holds (and is to hold: moves to it count).
    pub(crate) fn card_used(&self) -> usize {
        self.card
    }

    pub(crate) fn pages(&self) -> usize {
        self.pages.len()
    }

    pub(crate) fn in_air(&self) -> usize {
        self.in_air
    }

    pub(crate) fn tier_of(&self, page: u64) -> Option<Tier> {
        self.pages.get(&page).map(|p| p.tier)
    }

    pub(crate) fn is_moving(&self, page: u64) -> bool {
        self.pages.get(&page).is_some_and(|p| p.mv.is_some())
    }

    /// Whether a flag is on `page` now.
    pub(crate) fn is_flagged(&self, page: u64) -> bool {
        self.pages.get(&page).is_some_and(|p| p.flagged != 0)
    }

    pub(crate) fn take_stats(&mut self) -> Stats {
        let mut s = std::mem::take(&mut self.stats);
        s.waiting = self.waiting.len() as u64;
        s
    }

    /// The tier a new page of this class is to go to: the card while the budget has room (static
    /// pages only up to their share of it).
    pub(crate) fn place(&self, class: Class) -> Tier {
        let room = self.card < self.cfg.card_pages;
        let share = self.cfg.card_pages * self.cfg.static_share / 100;
        match class {
            Class::Dynamic if room => Tier::Card,
            Class::Static if room && self.card_static < share => Tier::Card,
            _ => Tier::Host,
        }
    }

    /// `page` is held, in `tier`.
    pub(crate) fn add(&mut self, page: u64, tier: Tier, class: Class, frame: u64) {
        if self.pages.contains_key(&page) {
            return;
        }
        self.pages.insert(
            page,
            Page {
                tier,
                class,
                born: frame,
                written: 0,
                touched: 0,
                flagged: 0,
                hit: false,
                clean: 0,
                mv: None,
            },
        );
        self.order.push(page);
        if tier == Tier::Card {
            self.card += 1;
            if class == Class::Static {
                self.card_static += 1;
            }
        }
    }

    /// `page` is not held any more (whatever it was doing).
    pub(crate) fn remove(&mut self, page: u64) {
        let Some(p) = self.pages.remove(&page) else {
            return;
        };
        if let Some(m) = p.mv {
            self.in_air -= 1;
            // (A move to the card had reserved a place there; the page's own tier is where it still is.)
            if m.to == Tier::Card {
                self.card -= 1;
            }
            self.cancelled.push((page, m.to));
        }
        if p.tier == Tier::Card {
            self.card -= 1;
            if p.class == Class::Static {
                self.card_static -= 1;
            }
        }
        self.waiting.retain(|&w| w != page);
    }

    /// The builder was named to write `page` in `frame`: it is a dynamic page from now on.
    pub(crate) fn written(&mut self, page: u64, frame: u64) {
        let Some(p) = self.pages.get_mut(&page) else {
            return;
        };
        p.written = frame;
        p.hit = true;
        p.clean = 0;
        if p.class == Class::Static {
            p.class = Class::Dynamic;
            if p.tier == Tier::Card {
                self.card_static -= 1;
            }
        }
        self.cancel(page, frame);
    }

    /// `page` was seen used in `frame`: noted by the shaders while flagged, found empty and
    /// taken, or named by a root view.
    pub(crate) fn touched(&mut self, page: u64, frame: u64) {
        let Some(p) = self.pages.get_mut(&page) else {
            return;
        };
        p.touched = frame;
        if p.flagged != 0 {
            p.hit = true;
        }
        p.clean = 0;
        if p.tier == Tier::Host && p.mv.is_none() && !self.waiting.contains(&page) {
            self.waiting.push(page);
        }
        // A page used again is not cold: a move of it from the card is given up.
        if p.mv.is_some_and(|m| m.to == Tier::Host) {
            self.cancel(page, frame);
        }
    }

    /// A move of `page` that has not changed anything yet (its first phase, or a page that is
    /// written) is given up.
    fn cancel(&mut self, page: u64, _frame: u64) {
        let Some(p) = self.pages.get_mut(&page) else {
            return;
        };
        let Some(m) = p.mv else { return };
        // (Whatever the phase: the directory is changed only by `finished`, so the page is where it was
        // and the place the move had taken is the caller's to give back, `take_cancelled`.)
        p.mv = None;
        self.in_air -= 1;
        if m.to == Tier::Card {
            self.card -= 1;
        }
        self.cancelled.push((page, m.to));
        self.stats.aborted += 1;
    }

    /// Frames since the page last mattered.
    fn idle(p: &Page, frame: u64) -> u64 {
        frame.saturating_sub(p.touched.max(p.written).max(p.born))
    }

    /// Whether `page` may be flagged or moved now.
    fn settled(&self, p: &Page, frame: u64) -> bool {
        p.mv.is_none() && frame.saturating_sub(p.born.max(p.written)) >= self.cfg.young
    }

    /// What is done in `frame`: flags that come off, flags that go on, moves that begin.
    pub(crate) fn step(&mut self, frame: u64) -> Step {
        let mut step = Step::default();
        // The periods that have ended.
        let grace = self.cfg.grace;
        for (&number, p) in self.pages.iter_mut() {
            if p.flagged != 0 && frame >= p.flagged + grace {
                step.unflag.push(number);
                self.stats.periods += 1;
                self.stats.ended[index(p.tier)] += 1;
                if p.hit {
                    self.stats.hit[index(p.tier)] += 1;
                    p.clean = 0;
                } else {
                    p.clean = p.clean.saturating_add(1);
                }
                p.flagged = 0;
                p.hit = false;
            }
        }
        step.unflag.sort_unstable();
        // The next pages for the flag, in the order they came round.
        if self.cfg.rate > 0 && !self.order.is_empty() {
            let mut left = self.cfg.rate;
            let mut visited = 0;
            while left > 0 && visited < self.order.len() {
                visited += 1;
                self.cursor = (self.cursor + 1) % self.order.len();
                let number = self.order[self.cursor];
                let Some(p) = self.pages.get(&number) else {
                    // (A page that went: its place is the last one's.)
                    self.order.swap_remove(self.cursor);
                    if self.order.is_empty() {
                        break;
                    }
                    self.cursor %= self.order.len();
                    continue;
                };
                if p.flagged != 0 || !self.settled(p, frame) {
                    continue;
                }
                let number = number;
                if let Some(p) = self.pages.get_mut(&number) {
                    p.flagged = frame;
                    p.hit = false;
                }
                step.flag.push(number);
                left -= 1;
            }
        }
        step.flag.sort_unstable();
        self.plan_moves(frame, &mut step);
        step
    }

    fn plan_moves(&mut self, frame: u64, step: &mut Step) {
        if self.cfg.rate == 0 || self.cfg.moves == 0 {
            return;
        }
        let mut begin = self
            .cfg
            .moves
            .min(self.cfg.in_air.saturating_sub(self.in_air));
        if begin == 0 || self.waiting.is_empty() {
            return;
        }
        // The queue is of pages that were touched: a page touched long ago is dropped from it.
        let horizon = self.cfg.grace * 8 + 64;
        let pages = &self.pages;
        self.waiting.retain(|n| {
            pages.get(n).is_some_and(|p| {
                p.tier == Tier::Host && p.mv.is_none() && frame.saturating_sub(p.touched) <= horizon
            })
        });
        let mut room = self.cfg.card_pages.saturating_sub(self.card);
        // Places that are on their way: pages of the card that are leaving it.
        let mut coming = self
            .pages
            .values()
            .filter(|p| p.mv.is_some_and(|m| m.to == Tier::Host))
            .count();
        let mut cold: Option<std::vec::IntoIter<u64>> = None;
        let mut promote: Vec<u64> = Vec::new();
        let mut leave: Vec<u64> = Vec::new();
        for &number in &self.waiting {
            if begin == 0 {
                break;
            }
            if room > 0 {
                room -= 1;
                promote.push(number);
                begin -= 1;
            } else if coming > 0 {
                // A place is on its way for this one.
                coming -= 1;
            } else if let Some(victim) = cold.get_or_insert_with(|| self.cold_pages(frame)).next() {
                // The card is full: a cold page leaves first; the hot one comes in a later step, when
                // the place is free.
                leave.push(victim);
                begin -= 1;
            } else {
                break;
            }
        }
        for victim in leave {
            self.start(victim, Tier::Host, frame, step);
        }
        for number in promote {
            self.start(number, Tier::Card, frame, step);
        }
    }

    /// Pages of the card that were flagged `cold` times in a row and not touched, the longest
    /// idle first.
    fn cold_pages(&self, frame: u64) -> std::vec::IntoIter<u64> {
        let mut cold: Vec<(u64, u64)> = self
            .pages
            .iter()
            .filter(|(_, p)| {
                p.tier == Tier::Card
                    && p.mv.is_none()
                    && p.clean >= self.cfg.cold
                    && self.settled(p, frame)
            })
            .map(|(&n, p)| (Self::idle(p, frame), n))
            .collect();
        cold.sort_unstable_by(|a, b| b.cmp(a));
        cold.into_iter()
            .map(|c| c.1)
            .collect::<Vec<_>>()
            .into_iter()
    }

    fn start(&mut self, page: u64, to: Tier, frame: u64, step: &mut Step) {
        let Some(p) = self.pages.get_mut(&page) else {
            return;
        };
        if p.mv.is_some() || p.tier == to {
            return;
        }
        p.mv = Some(Move {
            to,
            since: frame,
            phase: Phase::Copying,
        });
        self.in_air += 1;
        if to == Tier::Card {
            self.card += 1;
            self.waiting.retain(|&w| w != page);
        }
        step.moves.push((page, to));
    }

    /// The card is to copy `page`'s bytes in a list that was recorded: the planner is told when
    /// that list has been submitted.
    pub(crate) fn copied(&mut self, page: u64) -> bool {
        let Some(p) = self.pages.get_mut(&page) else {
            return false;
        };
        match &mut p.mv {
            Some(m) if m.phase == Phase::Copying => {
                m.phase = Phase::Copied;
                true
            }
            _ => false,
        }
    }

    /// Whether the directory may be changed for `page` now: its bytes are copied.
    pub(crate) fn may_finish(&self, page: u64) -> Option<Tier> {
        let p = self.pages.get(&page)?;
        p.mv.filter(|m| m.phase == Phase::Copied).map(|m| m.to)
    }

    /// The directory was changed: `page` is in its new tier. The tier it left.
    pub(crate) fn finished(&mut self, page: u64, frame: u64) -> Option<Tier> {
        let to = self.may_finish(page)?;
        let p = self.pages.get_mut(&page)?;
        let from = p.tier;
        p.tier = to;
        p.mv = None;
        p.clean = 0;
        self.in_air -= 1;
        match (from, to) {
            (Tier::Host, Tier::Card) => {
                // (The card's place was counted at the start.)
                if p.class == Class::Static {
                    self.card_static += 1;
                }
                // (It was wanted when the move began: it is not cold for a while.)
                p.touched = p.touched.max(frame);
                self.stats.promoted += 1;
            }
            (Tier::Card, Tier::Host) => {
                self.card -= 1;
                if p.class == Class::Static {
                    self.card_static -= 1;
                }
                self.stats.demoted += 1;
            }
            _ => {}
        }
        Some(from)
    }

    /// `page`'s move is given up by the caller (no place, an error).
    pub(crate) fn abort(&mut self, page: u64, frame: u64) {
        self.cancel(page, frame);
    }

    /// Every page and the tier it is in, for the tests' checks of accounting.
    #[cfg(test)]
    pub(crate) fn audit(&self) -> (usize, usize, usize) {
        let card = self.pages.values().filter(|p| p.tier == Tier::Card).count();
        let reserved = self
            .pages
            .values()
            .filter(|p| p.mv.is_some_and(|m| m.to == Tier::Card))
            .count();
        let in_air = self.pages.values().filter(|p| p.mv.is_some()).count();
        let card_static = self
            .pages
            .values()
            .filter(|p| p.tier == Tier::Card && p.class == Class::Static)
            .count();
        assert_eq!(self.card, card + reserved, "the card's count");
        assert_eq!(self.in_air, in_air, "the moves in the air");
        assert_eq!(self.card_static, card_static, "the card's static pages");
        (card, reserved, in_air)
    }
}

/// `VICTORY_BVH_LEAN=1`: the arenas have tiers and a budget on the card.
pub(crate) fn lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_LEAN").is_some_and(|v| v == "1"))
}

/// The card's share for the arenas in megabytes (`VICTORY_BVH_CARD_MB`, 128 to 4096; 640).
pub(crate) fn card_mb() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| card_mb_from(std::env::var("VICTORY_BVH_CARD_MB").ok().as_deref()))
}

pub(crate) fn card_mb_from(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(640, |mb| mb.clamp(128, 4096))
}

/// `VICTORY_BVH_PAGING=1` with `VICTORY_BVH_PROBE=1` (the reference bit is a translation switch: both are
/// named when the process starts), and the builder's switch: pages move between the tiers by use.
pub(crate) fn paging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
        lean() && on("VICTORY_BVH_PAGING") && on("VICTORY_BVH_PROBE")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(card: usize) -> Config {
        Config {
            card_pages: card,
            static_share: 70,
            young: 4,
            rate: 16,
            grace: 2,
            cold: 2,
            moves: 4,
            in_air: 8,
        }
    }

    /// A small deterministic generator.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn the_card_is_filled_to_its_budget_and_static_pages_leave_room_for_dynamic_ones() {
        let mut p = Planner::new(cfg(10));
        let mut tiers = Vec::new();
        for i in 0..14 {
            let t = p.place(Class::Static);
            p.add(i, t, Class::Static, 1);
            tiers.push(t);
        }
        // Static pages take 7 of the 10 and no more.
        assert_eq!(tiers.iter().filter(|&&t| t == Tier::Card).count(), 7);
        // Dynamic pages take the rest, then none.
        for i in 100..106 {
            let t = p.place(Class::Dynamic);
            p.add(i, t, Class::Dynamic, 1);
        }
        assert_eq!(p.card_used(), 10);
        assert_eq!(p.place(Class::Dynamic), Tier::Host);
        p.audit();
    }

    #[test]
    fn config_follows_the_megabytes_and_parses_the_variable() {
        assert_eq!(Config::with_card_mb(640).card_pages, 10240);
        assert_eq!(card_mb_from(None), 640);
        assert_eq!(card_mb_from(Some("700")), 700);
        assert_eq!(card_mb_from(Some(" 64 ")), 128);
        assert_eq!(card_mb_from(Some("999999")), 4096);
        assert_eq!(card_mb_from(Some("x")), 640);
    }

    #[test]
    fn a_page_the_builder_writes_is_dynamic_and_not_moved_or_flagged_while_young() {
        let mut p = Planner::new(cfg(4));
        for i in 0..4 {
            p.add(i, Tier::Card, Class::Static, 0);
        }
        p.written(2, 10);
        p.audit();
        for frame in 10..13 {
            let s = p.step(frame);
            assert!(!s.flag.contains(&2), "written 1-3 frames ago: left alone");
        }
        // After `young` frames it may be flagged again.
        let mut flagged = false;
        for frame in 14..40 {
            flagged |= p.step(frame).flag.contains(&2);
        }
        assert!(flagged);
    }

    #[test]
    fn flags_come_off_after_the_grace_and_a_period_without_a_touch_counts_clean() {
        let mut p = Planner::new(Config {
            rate: 100,
            ..cfg(8)
        });
        for i in 0..3 {
            p.add(i, Tier::Card, Class::Static, 0);
        }
        let s = p.step(10);
        assert_eq!(s.flag, vec![0, 1, 2]);
        assert!(s.unflag.is_empty());
        p.touched(1, 10);
        assert!(p.step(11).unflag.is_empty());
        let s = p.step(12);
        assert_eq!(s.unflag, vec![0, 1, 2]);
        // 1 was hit, the others were not: only they are clean.
        assert_eq!(p.pages[&1].clean, 0);
        assert_eq!(p.pages[&0].clean, 1);
        let st = p.take_stats();
        assert_eq!(st.periods, 3);
        assert_eq!(st.hit, [1, 0]);
        assert_eq!(st.ended, [3, 0]);
    }

    #[test]
    fn a_host_page_that_is_touched_takes_a_free_place_on_the_card() {
        let mut p = Planner::new(cfg(4));
        for i in 0..2 {
            p.add(i, Tier::Card, Class::Static, 0);
        }
        p.add(50, Tier::Host, Class::Static, 0);
        p.touched(50, 20);
        let s = p.step(21);
        assert_eq!(s.moves, vec![(50, Tier::Card)]);
        assert_eq!(p.card_used(), 3, "the place is counted from the start");
        p.audit();
        // Not before it is copied.
        assert!(p.may_finish(50).is_none());
        assert!(p.finished(50, 22).is_none());
        assert!(p.copied(50));
        assert!(!p.copied(50), "once");
        assert_eq!(p.may_finish(50), Some(Tier::Card));
        assert_eq!(p.finished(50, 23), Some(Tier::Host));
        assert_eq!(p.tier_of(50), Some(Tier::Card));
        assert_eq!(p.card_used(), 3);
        assert_eq!(p.take_stats().promoted, 1);
        p.audit();
    }

    #[test]
    fn a_full_card_gives_a_cold_page_its_place_to_a_hot_one_in_two_moves() {
        let mut p = Planner::new(Config {
            rate: 100,
            ..cfg(3)
        });
        for i in 0..3 {
            p.add(i, Tier::Card, Class::Static, 0);
        }
        p.add(50, Tier::Host, Class::Static, 0);
        // Flagged rounds with 0 and 1 used: 2 goes cold.
        let mut frame = 10;
        let mut moves = Vec::new();
        while moves.is_empty() && frame < 100 {
            p.touched(0, frame);
            p.touched(1, frame);
            p.touched(50, frame);
            moves = p.step(frame).moves;
            frame += 1;
        }
        assert_eq!(moves, vec![(2, Tier::Host)], "the cold page leaves first");
        assert_eq!(p.card_used(), 3, "its place is held until it is gone");
        assert!(p.copied(2));
        assert_eq!(p.finished(2, frame), Some(Tier::Card));
        assert_eq!(p.card_used(), 2);
        let s = p.step(frame + 1);
        assert_eq!(s.moves, vec![(50, Tier::Card)]);
        p.audit();
    }

    #[test]
    fn a_page_touched_again_stays_where_it_is() {
        let mut p = Planner::new(Config {
            rate: 100,
            ..cfg(1)
        });
        p.add(0, Tier::Card, Class::Static, 0);
        p.add(50, Tier::Host, Class::Static, 0);
        let mut frame = 10;
        let mut moves = Vec::new();
        while moves.is_empty() && frame < 100 {
            p.touched(50, frame);
            moves = p.step(frame).moves;
            frame += 1;
        }
        assert_eq!(moves, vec![(0, Tier::Host)]);
        // The page is used after all: the move is given up and the page is not cold.
        p.touched(0, frame);
        assert!(!p.is_moving(0));
        assert!(!p.copied(0));
        assert_eq!(p.card_used(), 1);
        assert_eq!(p.take_stats().aborted, 1);
        p.audit();
    }

    #[test]
    fn a_page_the_builder_is_named_to_write_cancels_its_move() {
        let mut p = Planner::new(Config {
            rate: 100,
            ..cfg(2)
        });
        p.add(1, Tier::Host, Class::Static, 0);
        p.add(2, Tier::Card, Class::Static, 0);
        p.touched(1, 10);
        let s = p.step(11);
        assert_eq!(s.moves, vec![(1, Tier::Card)]);
        p.written(1, 12);
        assert!(!p.is_moving(1));
        assert_eq!(p.card_used(), 1, "the reserved place is given back");
        p.audit();
    }

    #[test]
    fn removing_a_page_gives_back_everything_it_held() {
        let mut p = Planner::new(cfg(4));
        p.add(1, Tier::Card, Class::Static, 0);
        p.add(2, Tier::Host, Class::Static, 0);
        p.touched(2, 5);
        p.step(6);
        assert!(p.is_moving(2));
        p.remove(2);
        p.remove(1);
        p.remove(1);
        assert_eq!((p.card_used(), p.in_air(), p.pages()), (0, 0, 0));
        p.audit();
    }

    #[test]
    fn moves_in_a_frame_and_in_the_air_are_limited() {
        let mut p = Planner::new(Config {
            moves: 3,
            in_air: 4,
            rate: 1000,
            ..cfg(100)
        });
        for i in 0..20 {
            p.add(i, Tier::Host, Class::Static, 0);
            p.touched(i, 10);
        }
        assert_eq!(p.step(11).moves.len(), 3);
        assert_eq!(p.step(12).moves.len(), 1, "four in the air at most");
        assert_eq!(p.step(13).moves.len(), 0);
        p.audit();
        // One lands: another may begin.
        let first = (0..20).find(|&i| p.is_moving(i)).unwrap();
        assert!(p.copied(first));
        p.finished(first, 14).unwrap();
        assert_eq!(p.step(14).moves.len(), 1);
    }

    #[test]
    fn no_flags_and_no_moves_without_a_rate() {
        let mut p = Planner::new(Config { rate: 0, ..cfg(1) });
        p.add(0, Tier::Card, Class::Static, 0);
        p.add(1, Tier::Host, Class::Static, 0);
        for frame in 10..60 {
            p.touched(1, frame);
            assert_eq!(p.step(frame), Step::default());
        }
    }

    /// The budget is never over, the accounts always add up, and a working set that fits the card
    /// ends on it, whatever tier its pages began in, with no moves once it is there.
    #[test]
    fn a_working_set_that_fits_the_card_ends_on_it_and_stays() {
        let card = 40;
        let mut p = Planner::new(Config {
            rate: 32,
            ..cfg(card)
        });
        let mut rng = Rng(0x2545F4914F6CDD1D);
        let total = 200u64;
        // The hot pages are the 30 that the generator picks, mostly placed on the host: a bad start.
        let mut hot: Vec<u64> = Vec::new();
        while hot.len() < 30 {
            let n = rng.below(total);
            if !hot.contains(&n) {
                hot.push(n);
            }
        }
        for n in 0..total {
            let tier = if !hot.contains(&n) && n < 40 {
                Tier::Card
            } else {
                Tier::Host
            };
            p.add(n, tier, Class::Static, 0);
        }
        assert!(p.card_used() <= card);
        let mut pending: Vec<u64> = Vec::new();
        let mut last_move = 0;
        for frame in 1..4000u64 {
            let s = p.step(frame);
            for (page, to) in &s.moves {
                let _ = to;
                pending.push(*page);
                last_move = frame;
            }
            // The card copies in the frame; the directory changes in the next one.
            let done: Vec<u64> = pending.drain(..).collect();
            for page in &done {
                p.copied(*page);
            }
            for page in done {
                p.finished(page, frame + 1);
            }
            // The flagged hot pages are touched by the rays of the frame.
            for &h in &hot {
                if p.is_flagged(h) || rng.below(4) == 0 {
                    p.touched(h, frame);
                }
            }
            assert!(p.card_used() <= card, "the budget at frame {frame}");
            p.audit();
        }
        let on_card = hot
            .iter()
            .filter(|&&h| p.tier_of(h) == Some(Tier::Card))
            .count();
        assert_eq!(on_card, 30, "the working set is on the card");
        assert!(last_move < 3000, "and the moves stop (last at {last_move})");
    }

    /// A working set bigger than the card cannot end on it, and the planner does not move pages
    /// without end for it: the moves per frame stay under the cap and the card stays full.
    #[test]
    fn a_working_set_bigger_than_the_card_does_not_run_away() {
        let card = 20;
        let mut p = Planner::new(Config {
            rate: 64,
            moves: 2,
            in_air: 4,
            ..cfg(card)
        });
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for n in 0..100u64 {
            let t = p.place(Class::Static);
            p.add(n, t, Class::Static, 0);
        }
        let mut pending: Vec<u64> = Vec::new();
        let mut moves = 0u64;
        for frame in 1..2000u64 {
            let s = p.step(frame);
            assert!(s.moves.len() <= 2);
            moves += s.moves.len() as u64;
            for (page, _) in &s.moves {
                pending.push(*page);
            }
            let done: Vec<u64> = pending.drain(..).collect();
            for page in &done {
                p.copied(*page);
            }
            for page in done {
                p.finished(page, frame + 1);
            }
            // Fifty pages are used at random in every frame (all of them touched when flagged).
            for n in 0..100u64 {
                if p.is_flagged(n) && n < 50 || n < 50 && rng.below(3) == 0 {
                    p.touched(n, frame);
                }
            }
            assert!(p.card_used() <= card);
        }
        assert!(moves <= 2 * 2000);
        p.audit();
    }

    /// The directory protocol, with a model of the card: a page's bytes are in its place of its tier,
    /// a read goes through the directory, a move copies in one frame and changes the directory in a
    /// later one. A read always sees the page's bytes; nothing reads a place that was not filled; a
    /// place is reused only after the lists that may read it are over.
    #[test]
    fn a_read_through_the_directory_always_sees_the_pages_bytes_while_pages_move() {
        const FRAMES: u64 = 3000;
        let mut p = Planner::new(Config {
            rate: 24,
            moves: 3,
            in_air: 6,
            ..cfg(12)
        });
        let mut rng = Rng(0xD1B54A32D192ED03);
        let total = 60u64;
        // Places: card 0..12 and host 0..60+; the bytes of page n are n as a number, once filled.
        let mut card: Vec<Option<u64>> = vec![None; 14];
        let mut host: Vec<Option<u64>> = vec![None; 80];
        // Directory: page -> (tier, place).
        let mut dir: HashMap<u64, (Tier, usize)> = HashMap::new();
        let free = |v: &Vec<Option<u64>>| v.iter().position(|s| s.is_none());
        for n in 0..total {
            let t = p.place(Class::Static);
            let (v, tier) = if t == Tier::Card && free(&card).is_some() {
                (&mut card, Tier::Card)
            } else {
                (&mut host, Tier::Host)
            };
            let at = free(v).unwrap();
            v[at] = Some(n);
            dir.insert(n, (tier, at));
            p.add(n, tier, Class::Static, 0);
        }
        // Moves: page -> (the place copied to, the frame the copy was recorded).
        let mut copying: HashMap<u64, (Tier, usize, u64)> = HashMap::new();
        // Places to give back, with the frame they may be reused after.
        let mut retired: Vec<(Tier, usize, u64)> = Vec::new();
        let hot: Vec<u64> = (0..25).map(|i| (i * 7) % total).collect();
        for frame in 1..FRAMES {
            // Places retired long enough ago are free.
            retired.retain(|&(tier, at, after)| {
                if frame > after {
                    match tier {
                        Tier::Card => card[at] = None,
                        Tier::Host => host[at] = None,
                    }
                    false
                } else {
                    true
                }
            });
            // The directory changes of the moves whose copy was recorded in an earlier frame.
            let landing: Vec<u64> = copying
                .iter()
                .filter(|(_, v)| v.2 < frame)
                .map(|(&n, _)| n)
                .collect();
            for n in landing {
                let (tier, at, _) = copying.remove(&n).unwrap();
                if p.may_finish(n).is_some() {
                    let from = dir[&n];
                    dir.insert(n, (tier, at));
                    p.finished(n, frame).unwrap();
                    retired.push((from.0, from.1, frame + 2));
                } else {
                    // Given up in between: the place that was filled for it goes back.
                    retired.push((tier, at, frame + 2));
                }
            }
            // Moves that were given up: the place taken for them goes back.
            for (n, to) in p.take_cancelled() {
                if let Some((tier, at, _)) = copying.remove(&n) {
                    assert_eq!(tier, to);
                    retired.push((tier, at, frame + 2));
                }
            }
            let s = p.step(frame);
            for (n, to) in s.moves {
                // A place for it in the other tier: none, the move is given up.
                let v = match to {
                    Tier::Card => &mut card,
                    Tier::Host => &mut host,
                };
                let Some(at) = free(v) else {
                    p.abort(n, frame);
                    p.take_cancelled();
                    continue;
                };
                // The card copies the bytes of the page where the directory has them now.
                let (ft, fa) = dir[&n];
                let bytes = match ft {
                    Tier::Card => card[fa],
                    Tier::Host => host[fa],
                };
                assert_eq!(bytes, Some(n), "the copy's source holds the page");
                let v = match to {
                    Tier::Card => &mut card,
                    Tier::Host => &mut host,
                };
                v[at] = bytes;
                assert!(p.copied(n));
                copying.insert(n, (to, at, frame));
            }
            // The rays of the frame read through the directory and note flagged pages.
            for &h in &hot {
                let (tier, at) = dir[&h];
                let bytes = match tier {
                    Tier::Card => card[at],
                    Tier::Host => host[at],
                };
                assert_eq!(
                    bytes,
                    Some(h),
                    "the read at frame {frame} sees the page's bytes"
                );
                if p.is_flagged(h) || rng.below(5) == 0 {
                    p.touched(h, frame);
                }
            }
            assert!(p.card_used() <= 12);
            p.audit();
        }
        let on_card = hot
            .iter()
            .filter(|&&h| p.tier_of(h) == Some(Tier::Card))
            .count();
        assert!(
            on_card >= 11,
            "most of the 25 hot pages are on the 12 places of the card ({on_card})"
        );
    }
}

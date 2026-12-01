//! Heat-driven residency of title memory (`VICTORY_HEAT=1`; GPU6).
//!
//! A copy of title memory that has no side in the card's memory (the cap of copies was full when it was made, or it is a
//! window outside buffers, none of which has one by default) is read, and written, by shaders across the PCIe link, at
//! ~6 GB/s and with a latency to each dependent load. Which copies are left out is decided once, first come first served,
//! when the world loads, and never again, so the card's working time is a state of the process (57 to 96 ms between
//! processes of the same exe, GPU5).
//!
//! This module is the decision, free of the card: what each copy costs the card per frame by what the lists bind of it
//! ([`Cell`]), which copies to put on the card and which to take off it ([`plan`]), and the line of the card's memory
//! those moves may not cross ([`Governor`]). `shadow/promote.rs` makes the copies and swaps them into the tables.
//!
//! The governor is the part that must never be wrong: going over the card's budget made DLSS answer "out of VRAM", broke
//! frame generation and hung the title (integ35). A promotion spends only what is left under a line (the budget less what
//! DLSS and frame generation keep, a share of it, and a margin), only what leaves the textures their tail floor and a
//! margin over it, and only what is left of the bytes the switch may hold; the bytes it granted and the card's use does
//! not show yet are counted too. It refuses past any of them, and counts the refusals.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Whether copies are moved by heat (`VICTORY_HEAT=1`). May change while the title runs (`VICTORY_AB`): off, the next
/// pass puts back what was promoted and moves nothing.
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_HEAT") || crate::placeauto::heat_on()
}

const MIB: f64 = 1_048_576.0;

/// The bus's rate as a scale, bytes a microsecond (PCIe 3.0 x8 at 6 GB/s, as `host::bus`).
const BUS_BYTES_PER_US: f64 = 6_000.0;

/// What the switch's numbers are, from the environment ([`params`]).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Params {
    /// The most bytes of promoted copies alive (`VICTORY_HEAT_MB`, 256).
    pub cap: u64,
    /// The share of the budget, in hundredths, the card's use may reach with a promotion in it (`VICTORY_HEAT_LINE`, 96;
    /// 50 to 100). The budget is the layer's: the system's less what DLSS and frame generation keep.
    pub line_pct: u64,
    /// Bytes kept under that line (`VICTORY_HEAT_MARGIN_MB`, 128).
    pub margin: u64,
    /// Bytes the textures keep above the floor under which they get no level (`VICTORY_HEAT_TEX_KEEP_MB`, 256).
    pub tex_keep: i64,
    /// Milliseconds between passes (`VICTORY_HEAT_EVERY_MS`, 500).
    pub every_ms: u64,
    /// The least a copy costs the card per frame, in microseconds at the bus's rate, to be moved (`VICTORY_HEAT_MIN_US`, 8).
    pub min_us: f64,
    /// The least microseconds per MiB of card memory it takes (`VICTORY_HEAT_MIN_SCORE`, 20).
    pub min_score: f64,
    /// The most copies moved to the card in a pass (`VICTORY_HEAT_PER_TICK`, 8).
    pub per_tick: usize,
    /// The most bytes moved to the card in a pass (`VICTORY_HEAT_TICK_MB`, 48).
    pub tick_bytes: u64,
    /// Seconds a copy on the card must go unbound to be given back for a hotter one (`VICTORY_HEAT_COLD_S`, 10).
    pub cold_s: u64,
    /// Whether cold copies the first-come rule put on the card may be given back too (`VICTORY_HEAT_SWAP`, on; `=0` only
    /// what this switch promoted).
    pub swap: bool,
    /// What a bind of a range costs besides its bytes, microseconds (`VICTORY_HEAT_BIND_US`, 1): the latency of the
    /// first loads of a pass.
    pub bind_us: f64,
    /// Whether the copies on the card that went there first come, first served may be given back when the card is over its
    /// line or short of room for the textures, coldest first, as the promoted ones are (`VICTORY_PLACE_AUTO`; off here).
    pub give_first_come: bool,
    /// Whether a copy's cost is net of what the title's CPU writes into it (`VICTORY_HEAT_NET=1`, off): a card side has to
    /// be sent every byte the title changes, a copy in the PC's memory is only read, so a window the title rewrites every
    /// frame gains less from a card side than the bytes its lists bind say (cardres1).
    pub net: bool,
    /// How many bytes read over the bus one byte the title writes into a copy costs, once the copy has a card side
    /// (`VICTORY_HEAT_TOOK_X`, 2: the send up is a copy over the same bus, and the scatter, the compare and the lane's
    /// `card_before` come on top; EST, SEND_COPYQ lowers it).
    pub took_weight: f64,
}

impl Params {
    /// The numbers `get` says (the environment, or a test's table).
    pub(crate) fn from(get: &dyn Fn(&str) -> Option<String>) -> Params {
        let num = |name: &str, default: u64| {
            get(name)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let float = |name: &str, default: f64| {
            get(name)
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        Params {
            cap: num("VICTORY_HEAT_MB", 256) << 20,
            line_pct: num("VICTORY_HEAT_LINE", 96).clamp(50, 100),
            margin: num("VICTORY_HEAT_MARGIN_MB", 128) << 20,
            tex_keep: (num("VICTORY_HEAT_TEX_KEEP_MB", 256).min(8192) as i64) << 20,
            every_ms: num("VICTORY_HEAT_EVERY_MS", 500).clamp(50, 60_000),
            min_us: float("VICTORY_HEAT_MIN_US", 8.0),
            min_score: float("VICTORY_HEAT_MIN_SCORE", 20.0),
            per_tick: num("VICTORY_HEAT_PER_TICK", 8).clamp(1, 256) as usize,
            tick_bytes: num("VICTORY_HEAT_TICK_MB", 48).max(1) << 20,
            cold_s: num("VICTORY_HEAT_COLD_S", 10),
            swap: get("VICTORY_HEAT_SWAP").is_none_or(|v| v != "0"),
            bind_us: float("VICTORY_HEAT_BIND_US", 1.0),
            give_first_come: false,
            net: get("VICTORY_HEAT_NET").is_some_and(|v| v.trim() == "1"),
            took_weight: float("VICTORY_HEAT_TOOK_X", 2.0),
        }
    }

    /// Passes a copy must go unbound to be cold.
    pub(crate) fn cold_ticks(&self) -> u32 {
        (self.cold_s * 1000 / self.every_ms).clamp(1, u64::from(u32::MAX)) as u32
    }
}

/// The numbers, read once.
pub(crate) fn params() -> &'static Params {
    static PARAMS: OnceLock<Params> = OnceLock::new();
    PARAMS.get_or_init(|| Params::from(&|name| std::env::var(name).ok()))
}

/// What a copy costs the card per frame, in microseconds, if the bytes its lists bind (`bytes`) are read once over the
/// bus, those shaders are declared to write (`writes`) cost twice (a read and a write), and each bind (`binds`) costs
/// `bind_us` besides. A scale for ranking, as `host::bus` prices its line: a bound range is the most the shaders read.
pub(crate) fn benefit_us(bytes: f64, writes: f64, binds: f64, bind_us: f64) -> f64 {
    (bytes + 2.0 * writes) / BUS_BYTES_PER_US + binds * bind_us
}

/// The cost of a copy per frame, microseconds, net of what a card side would add (`Params::net`): `us` (what its lists bind,
/// priced at the bus's rate) less `weight` times the bytes the title writes into it a frame (`took`), at the bus's rate too.
/// Never below 0: a copy the title rewrites as fast as the lists read it gains nothing from a card side.
pub(crate) fn net_us(us: f64, took: f64, weight: f64) -> f64 {
    (us - weight * took / BUS_BYTES_PER_US).max(0.0)
}

/// How many ranges of a copy's recent binds are kept for filling it ahead.
const SLOTS: usize = 8;

/// The heat of one copy: what the lists bound of it since the last pass, a moving mean of what that costs a frame, and
/// where the binds were. Atomics only: it is added to by every recording thread on every bind.
pub(crate) struct Cell {
    bytes: AtomicU64,
    writes: AtomicU64,
    binds: AtomicU64,
    /// The moving mean of the cost per frame, microseconds, as the bits of an `f32`.
    us: AtomicU32,
    /// Passes since anything bound it.
    idle: AtomicU32,
    /// Bytes the refreshes took into the copy since the last pass (what the title's CPU changed in it, as pages), and the
    /// moving mean a frame as the bits of an `f32`.
    took: AtomicU64,
    took_mean: AtomicU32,
    /// Ranges bound, as 4 KiB pages: the first page in the high half, the pages in the low half; 0 is empty. The slot is
    /// the first page's remainder, so the same range lands in the same slot.
    runs: [AtomicU64; SLOTS],
}

/// What a pass found of a copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rolled {
    /// The cost per frame now, microseconds (the moving mean).
    pub us: f64,
    /// Passes since anything bound it.
    pub idle: u32,
    /// The bytes a frame the title's CPU wrote into the copy, as the refreshes took them (the moving mean).
    pub took: f64,
}

impl Cell {
    pub(crate) fn new() -> Cell {
        Cell {
            bytes: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            binds: AtomicU64::new(0),
            us: AtomicU32::new(0),
            idle: AtomicU32::new(0),
            took: AtomicU64::new(0),
            took_mean: AtomicU32::new(0),
            runs: [const { AtomicU64::new(0) }; SLOTS],
        }
    }

    /// A list binds `len` bytes at `offset` of the copy; `fresh` when it is the first bind of that range in the list.
    pub(crate) fn bind(&self, offset: u64, len: u64, fresh: bool) {
        self.binds.fetch_add(1, Ordering::Relaxed);
        if !fresh || len == 0 {
            return;
        }
        self.bytes.fetch_add(len, Ordering::Relaxed);
        let first = offset >> 12;
        let end = (offset.saturating_add(len)).div_ceil(4096);
        let pages = end.saturating_sub(first).min(u64::from(u32::MAX));
        if pages > 0 && first <= u64::from(u32::MAX) {
            self.runs[first as usize % SLOTS].store((first << 32) | pages, Ordering::Relaxed);
        }
    }

    /// A refresh took `bytes` of what the title's CPU wrote into the copy.
    pub(crate) fn took(&self, bytes: u64) {
        if bytes > 0 {
            self.took.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Shaders of a list are declared to write `len` bytes of the copy.
    pub(crate) fn write(&self, len: u64) {
        self.writes.fetch_add(len, Ordering::Relaxed);
    }

    /// Takes what was bound since the last pass over `frames` frames (more than 0) into the moving mean.
    pub(crate) fn roll(&self, frames: f64, bind_us: f64) -> Rolled {
        let bytes = self.bytes.swap(0, Ordering::Relaxed);
        let writes = self.writes.swap(0, Ordering::Relaxed);
        let binds = self.binds.swap(0, Ordering::Relaxed);
        let frames = frames.max(1.0);
        let now = benefit_us(
            bytes as f64 / frames,
            writes as f64 / frames,
            binds as f64 / frames,
            bind_us,
        );
        let was = f64::from(f32::from_bits(self.us.load(Ordering::Relaxed)));
        let us = if was <= 0.0 {
            now
        } else {
            0.5 * was + 0.5 * now
        };
        // (Tiny means are zero: a copy nothing binds goes cold in a few passes, not asymptotically.)
        let us = if us < 0.01 { 0.0 } else { us };
        self.us.store((us as f32).to_bits(), Ordering::Relaxed);
        let took_now = self.took.swap(0, Ordering::Relaxed) as f64 / frames;
        let took_was = f64::from(f32::from_bits(self.took_mean.load(Ordering::Relaxed)));
        let took = if took_was <= 0.0 {
            took_now
        } else {
            0.5 * took_was + 0.5 * took_now
        };
        let took = if took < 1.0 { 0.0 } else { took };
        self.took_mean
            .store((took as f32).to_bits(), Ordering::Relaxed);
        let idle = if bytes == 0 && binds == 0 {
            self.idle.fetch_add(1, Ordering::Relaxed).saturating_add(1)
        } else {
            self.idle.store(0, Ordering::Relaxed);
            0
        };
        Rolled { us, idle, took }
    }

    /// The moving mean of the cost per frame, microseconds, as the last pass left it.
    #[cfg(test)]
    pub(crate) fn us(&self) -> f64 {
        f64::from(f32::from_bits(self.us.load(Ordering::Relaxed)))
    }

    /// The ranges bound lately, as offsets `(from, to)` in the copy, in order, joined where they touch or overlap and cut to
    /// `limit` bytes.
    pub(crate) fn runs(&self, limit: u64) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = self
            .runs
            .iter()
            .map(|r| r.load(Ordering::Relaxed))
            .filter(|&r| r != 0)
            .map(|r| {
                (
                    (r >> 32) << 12,
                    (((r >> 32) + (r & 0xffff_ffff)) << 12).min(limit),
                )
            })
            .filter(|&(a, b)| a < b)
            .collect();
        out.sort_unstable();
        let mut joined: Vec<(u64, u64)> = Vec::with_capacity(out.len());
        for (a, b) in out {
            match joined.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => joined.push((a, b)),
            }
        }
        joined
    }
}

/// A copy of title memory a pass looked at.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cand {
    /// The copy's own number.
    pub id: u64,
    /// The bytes it takes of the card's memory when it is there (the card side: the rounded size).
    pub bytes: u64,
    /// What it costs the card per frame where it lies now, microseconds ([`Cell::us`]).
    pub us: f64,
    /// Passes since anything bound it.
    pub idle: u32,
    /// Whether it has a side in the card's memory.
    pub on_card: bool,
    /// Whether this switch put it there.
    pub promoted: bool,
    /// Whether it may be moved at all: no shader is declared to write it (a copy shaders write cannot change places while
    /// lists that hold it are in flight; see `shadow/promote.rs`).
    pub movable: bool,
}

impl Cand {
    /// Microseconds per frame it costs for each MiB it takes of the card's memory: what the card gains by it.
    pub(crate) fn score(&self) -> f64 {
        self.us / (self.bytes.max(1) as f64 / MIB)
    }
}

/// What a pass does, by [`Cand::id`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Plan {
    /// To the card, the hottest first.
    pub promote: Vec<u64>,
    /// Off the card, to be put back in the PC's memory, the coldest first: those that have to go (the card is over the
    /// line), then those that make room for hotter ones.
    pub demote: Vec<u64>,
    /// Bytes of hot copies a pass wanted to promote and had no room for.
    pub unfunded: u64,
}

/// What to move, given `room` bytes the governor would grant now (negative: none) and `over` bytes the card's use stands
/// above its line. Copies are ranked by [`Cand::score`] (cost per frame per byte of card memory), those under the least
/// ([`Params::min_us`], [`Params::min_score`]) are left where they are.
///
/// - Over the line: promoted copies are given back, coldest first, until `over` bytes are off.
/// - Promotion: the hottest copies off the card, while `room` and the pass's limits ([`Params::per_tick`],
///   [`Params::tick_bytes`]) allow. A hot copy that does not fit is unfunded.
/// - Swap: for the bytes left unfunded, copies on the card that went unbound for [`Params::cold_ticks`] passes (promoted or,
///   with [`Params::swap`], first come) and score under half of the best unfunded copy's are given back, coldest first,
///   so that a later pass has the room.
pub(crate) fn plan(cands: &[Cand], room: i64, over: u64, p: &Params) -> Plan {
    let mut plan = Plan::default();
    let mut demoted: Vec<u64> = Vec::new();
    let order = |a: &&Cand, b: &&Cand| a.score().total_cmp(&b.score()).then(a.id.cmp(&b.id));
    // Over the line: what this switch put on the card goes first (and, with `give_first_come`, the first-come copies that can
    // move too: all of them, the coldest first).
    if over > 0 {
        let mut ours: Vec<&Cand> = cands
            .iter()
            .filter(|c| c.on_card && (c.promoted || p.give_first_come) && c.movable)
            .collect();
        ours.sort_by(order);
        let mut freed = 0u64;
        for c in ours {
            if freed >= over {
                break;
            }
            freed += c.bytes;
            demoted.push(c.id);
        }
    }
    // Promotion.
    let mut hot: Vec<&Cand> = cands
        .iter()
        .filter(|c| !c.on_card && c.movable && c.us >= p.min_us && c.score() >= p.min_score)
        .collect();
    hot.sort_by(|a, b| order(b, a));
    let (mut left, mut count, mut bytes) = (room.max(0) as u64, 0usize, 0u64);
    let mut best_unfunded: Option<f64> = None;
    for c in hot {
        // Not while the card is over its line: nothing is added to what has to go.
        if over > 0 {
            plan.unfunded += c.bytes;
            continue;
        }
        if count < p.per_tick && c.bytes <= left && bytes + c.bytes <= p.tick_bytes {
            plan.promote.push(c.id);
            left -= c.bytes;
            bytes += c.bytes;
            count += 1;
        } else {
            plan.unfunded += c.bytes;
            if best_unfunded.is_none() {
                best_unfunded = Some(c.score());
            }
        }
    }
    // Swap: cold copies on the card make room for the hot ones that did not fit.
    if let (Some(best), true) = (best_unfunded, plan.unfunded > 0) {
        let mut cold: Vec<&Cand> = cands
            .iter()
            .filter(|c| {
                c.on_card
                    && c.movable
                    && (c.promoted || p.swap)
                    && c.idle >= p.cold_ticks()
                    && c.score() < best / 2.0
                    && !demoted.contains(&c.id)
            })
            .collect();
        cold.sort_by(order);
        let mut freed = 0u64;
        for c in cold {
            if freed >= plan.unfunded || demoted.len() >= p.per_tick * 2 {
                break;
            }
            freed += c.bytes;
            demoted.push(c.id);
        }
    }
    plan.demote = demoted;
    plan
}

/// What the card's memory is, as the governor reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Inputs {
    /// The layer's budget: the system's less what DLSS and frame generation keep and do not hold yet
    /// (`streamline::effective_budget`).
    pub budget: u64,
    /// What the system says this process uses of the card's memory.
    pub used: u64,
    /// Bytes the card could take before the textures lose their tail floor (`resource::headroom_over_tail`);
    /// `i64::MAX` while nothing limits them.
    pub tex_room: i64,
}

/// Why a grant was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The bytes the switch may hold are all held.
    Cap,
    /// The textures would be left less than their margin over the floor.
    Textures,
    /// The card's use would stand over the line.
    Line,
}

/// The line the card's use may not cross with a promotion in it.
pub(crate) fn ceiling(p: &Params, i: &Inputs) -> u64 {
    (i.budget / 100 * p.line_pct).saturating_sub(p.margin)
}

/// How long a grant is counted besides the card's use: the system's number follows an allocation by a moment.
const PENDING_MS: u64 = 750;

/// Grants bytes of the card's memory, under all the limits at once, and remembers what it granted until the card's use
/// shows it.
#[derive(Debug, Default)]
pub(crate) struct Governor {
    /// (when, bytes) of the grants not yet shown by the card's use.
    pending: VecDeque<(u64, u64)>,
}

impl Governor {
    pub(crate) const fn new() -> Governor {
        Governor {
            pending: VecDeque::new(),
        }
    }

    /// Bytes granted lately and not yet in the card's use.
    pub(crate) fn pending(&mut self, now: u64) -> u64 {
        while self
            .pending
            .front()
            .is_some_and(|&(t, _)| now.saturating_sub(t) >= PENDING_MS)
        {
            self.pending.pop_front();
        }
        self.pending.iter().map(|&(_, b)| b).sum()
    }

    /// The bytes that may be granted now, whichever limit is the nearest (negative: the card stands over it). `promoted` is
    /// what the switch holds already.
    pub(crate) fn room(&mut self, now: u64, i: &Inputs, p: &Params, promoted: u64) -> i64 {
        let pending = i64::try_from(self.pending(now)).unwrap_or(i64::MAX);
        let by_line = i64::try_from(ceiling(p, i))
            .unwrap_or(i64::MAX)
            .saturating_sub(i64::try_from(i.used).unwrap_or(i64::MAX))
            .saturating_sub(pending);
        let by_textures = if i.tex_room == i64::MAX {
            i64::MAX
        } else {
            i.tex_room
                .saturating_sub(p.tex_keep)
                .saturating_sub(pending)
        };
        let by_cap = i64::try_from(p.cap.saturating_sub(promoted)).unwrap_or(i64::MAX);
        by_line.min(by_textures).min(by_cap)
    }

    /// Grants `bytes`, or says which limit is in the way. The caller makes the allocation after a grant and calls
    /// [`Governor::undo`] if it fails.
    pub(crate) fn grant(
        &mut self,
        now: u64,
        i: &Inputs,
        p: &Params,
        promoted: u64,
        bytes: u64,
    ) -> Result<(), Refusal> {
        let wanted = i64::try_from(bytes).unwrap_or(i64::MAX);
        if i64::try_from(p.cap.saturating_sub(promoted)).unwrap_or(i64::MAX) < wanted {
            return Err(Refusal::Cap);
        }
        let pending = i64::try_from(self.pending(now)).unwrap_or(i64::MAX);
        if i.tex_room != i64::MAX
            && i.tex_room
                .saturating_sub(p.tex_keep)
                .saturating_sub(pending)
                < wanted
        {
            return Err(Refusal::Textures);
        }
        let used = i64::try_from(i.used).unwrap_or(i64::MAX);
        if i64::try_from(ceiling(p, i))
            .unwrap_or(i64::MAX)
            .saturating_sub(used)
            .saturating_sub(pending)
            < wanted
        {
            return Err(Refusal::Line);
        }
        self.pending.push_back((now, bytes));
        Ok(())
    }

    /// The allocation after a grant of `bytes` failed: it is not counted any more.
    pub(crate) fn undo(&mut self, bytes: u64) {
        if let Some(at) = self.pending.iter().rposition(|&(_, b)| b == bytes) {
            self.pending.remove(at);
        }
    }
}

/// Bytes of card memory the promoted copies hold now (their card sides; raised when one is made, lowered when it is
/// dropped).
static PROMOTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn promoted_bytes() -> u64 {
    PROMOTED.load(Ordering::Relaxed)
}

pub(crate) fn promoted_add(bytes: u64) {
    PROMOTED.fetch_add(bytes, Ordering::Relaxed);
}

pub(crate) fn promoted_sub(bytes: u64) {
    PROMOTED.fetch_sub(bytes, Ordering::Relaxed);
}

/// The counts of the passes, by name, for the frame line.
pub(crate) mod stat {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(crate) const PASSES: usize = 0;
    pub(crate) const PASS_US: usize = 1;
    pub(crate) const PROMOTED: usize = 2;
    pub(crate) const PROMOTED_BYTES: usize = 3;
    pub(crate) const DEMOTED: usize = 4;
    pub(crate) const DEMOTED_BYTES: usize = 5;
    pub(crate) const FILLED_BYTES: usize = 6;
    pub(crate) const REFUSED_CAP: usize = 7;
    pub(crate) const REFUSED_TEXTURES: usize = 8;
    pub(crate) const REFUSED_LINE: usize = 9;
    pub(crate) const REFUSED_CAP_BYTES: usize = 10;
    pub(crate) const REFUSED_TEXTURES_BYTES: usize = 11;
    pub(crate) const REFUSED_LINE_BYTES: usize = 12;
    pub(crate) const FAILED: usize = 13;
    pub(crate) const LOST_RACE: usize = 14;
    pub(crate) const SKIPPED_WRITTEN: usize = 15;
    pub(crate) const SKIPPED_WRITTEN_US: usize = 16;
    pub(crate) const OVER_LINE: usize = 17;
    pub(crate) const INCIDENTS: usize = 18;
    pub(crate) const UNFUNDED_BYTES: usize = 19;
    const N: usize = 20;

    static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

    pub(crate) fn add(which: usize, n: u64) {
        COUNTS[which].fetch_add(n, Ordering::Relaxed);
    }

    /// The counts since the last call.
    pub(crate) fn take() -> [u64; N] {
        std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
    }
}

/// What the last pass saw, for the frame line: copies on the card that are ours (count, bytes), what they cost a frame
/// there (microseconds, as the bus's scale says), the card's use and line and the textures' room over their floor (MB,
/// -1 for no limit), and the copies off the card that were hot (count, microseconds a frame, bytes).
pub(crate) static LAST: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

pub(crate) const LAST_OURS: usize = 0;
pub(crate) const LAST_OURS_BYTES: usize = 1;
pub(crate) const LAST_OURS_US: usize = 2;
pub(crate) const LAST_USED_MB: usize = 3;
pub(crate) const LAST_LINE_MB: usize = 4;
pub(crate) const LAST_TEX_MB: usize = 5;
pub(crate) const LAST_HOT: usize = 6;
pub(crate) const LAST_HOT_US: usize = 7;
pub(crate) const LAST_HOT_BYTES: usize = 8;
pub(crate) const LAST_TRACKED: usize = 9;
pub(crate) const LAST_PEAK_USED_MB: usize = 10;
/// What the copies on the card that are ours cost a frame by what the lists bind of them before the title's writes are taken
/// off (microseconds x 1000), the bytes a frame the title writes into them, and the same bytes for the hot copies off the
/// card (cardres1).
pub(crate) const LAST_OURS_GROSS_US: usize = 11;
pub(crate) const LAST_OURS_TOOK: usize = 12;
pub(crate) const LAST_HOT_TOOK: usize = 13;

/// Hot copies the net rule held back, and their card bytes, summed over the passes since the last line (cardres1).
pub(crate) static NET_HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A write was declared to a copy that a promotion had replaced: the card side that took its place may be older than
/// what those shaders write. Counted (it must stay 0), and everything promoted is put back by the next pass.
pub(crate) fn incident() {
    stat::add(stat::INCIDENTS, 1);
    RELEASE.store(true, Ordering::Relaxed);
}

/// The next pass puts back everything it promoted ([`incident`]).
pub(crate) static RELEASE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The line of the passes for the frame line, every ~5 s.
pub(crate) fn line_text(frames: f64) -> Option<String> {
    let s = stat::take();
    let last = |i: usize| LAST[i].load(Ordering::Relaxed);
    if s[stat::PASSES] == 0 && last(LAST_TRACKED) == 0 {
        return None;
    }
    let peak = LAST[LAST_PEAK_USED_MB].swap(0, Ordering::Relaxed);
    let mb = |b: u64| b as f64 / 1e6;
    let tex = last(LAST_TEX_MB);
    Some(format!(
        "heat (VICTORY_HEAT=1): {} copies tracked; {} passes ({:.2} ms each); promoted to the card {} copies, {:.1} MB ({:.1} MB of it filled ahead), put back {} copies, {:.1} MB; held now {} copies, {:.1} MB, costing a frame {:.2} ms of bus at 6 GB/s where they lie before; still off the card and hot: {} copies, {:.1} MB, {:.2} ms a frame; refused: cap {} ({:.1} MB), textures {} ({:.1} MB), line {} ({:.1} MB); {} hot copies skipped for being written ({:.2} ms a frame); {:.1} MB unfunded; allocations failed {}, lost a race {}; the card's use {} MB (peak {} MB) against a line of {} MB, {} passes over it; the textures' room over their floor {}; writes declared to a replaced copy {} (must be 0); {:.1} frames a pass",
        last(LAST_TRACKED),
        s[stat::PASSES],
        if s[stat::PASSES] == 0 {
            0.0
        } else {
            s[stat::PASS_US] as f64 / s[stat::PASSES] as f64 / 1e3
        },
        s[stat::PROMOTED],
        mb(s[stat::PROMOTED_BYTES]),
        mb(s[stat::FILLED_BYTES]),
        s[stat::DEMOTED],
        mb(s[stat::DEMOTED_BYTES]),
        last(LAST_OURS),
        mb(last(LAST_OURS_BYTES)),
        last(LAST_OURS_US) as f64 / 1e3,
        last(LAST_HOT),
        mb(last(LAST_HOT_BYTES)),
        last(LAST_HOT_US) as f64 / 1e3,
        s[stat::REFUSED_CAP],
        mb(s[stat::REFUSED_CAP_BYTES]),
        s[stat::REFUSED_TEXTURES],
        mb(s[stat::REFUSED_TEXTURES_BYTES]),
        s[stat::REFUSED_LINE],
        mb(s[stat::REFUSED_LINE_BYTES]),
        s[stat::SKIPPED_WRITTEN],
        s[stat::SKIPPED_WRITTEN_US] as f64 / 1e3 / s[stat::PASSES].max(1) as f64,
        mb(s[stat::UNFUNDED_BYTES]) / s[stat::PASSES].max(1) as f64,
        s[stat::FAILED],
        s[stat::LOST_RACE],
        last(LAST_USED_MB),
        peak,
        last(LAST_LINE_MB),
        s[stat::OVER_LINE],
        if tex == u64::MAX {
            "unlimited".to_string()
        } else {
            format!("{tex} MB")
        },
        s[stat::INCIDENTS],
        frames / s[stat::PASSES].max(1) as f64,
    ))
}

/// For the frame line.
pub(crate) fn line(frames: f64) {
    if !on() && crate::ab::bit("VICTORY_HEAT").is_none() {
        return;
    }
    if let Some(text) = line_text(frames) {
        tracing::info!("{text}");
        tracing::info!("{}", net_line_text());
    }
}

/// The refresh side of the promotions, for the frame line (cardres1): what a card side asks of the bus besides the reads it
/// saves. Bytes a frame, as the last pass saw them.
pub(crate) fn net_line_text() -> String {
    let last = |i: usize| LAST[i].load(Ordering::Relaxed) as f64;
    let held = NET_HELD[0].swap(0, Ordering::Relaxed);
    let held_bytes = NET_HELD[1].swap(0, Ordering::Relaxed);
    net_text(
        params().net,
        params().took_weight,
        last(LAST_OURS_GROSS_US) / 1e3,
        last(LAST_OURS_US) / 1e3,
        last(LAST_OURS_TOOK),
        last(LAST_HOT_TOOK),
        held,
        held_bytes,
    )
}

/// The text of [`net_line_text`]: `gross_us` and `net_cost_us` are the cost a frame of the promoted copies where they lay before,
/// without and with the title's writes taken off (microseconds), `took` and `hot_took` the bytes a frame the title writes into
/// the promoted copies and into the hot copies still off the card, `held` the hot copies the net rule held back since the
/// last line (and `held_bytes` their card bytes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn net_text(
    net: bool,
    weight: f64,
    gross_us: f64,
    net_cost_us: f64,
    took: f64,
    hot_took: f64,
    held: u64,
    held_bytes: u64,
) -> String {
    let bus_mb = |us: f64| us * BUS_BYTES_PER_US / 1e6;
    format!(
        "heat, refresh side (VICTORY_HEAT_NET={}, a byte the title writes counts {:.1}x a byte read): the promoted copies save at most {:.1} MB a frame of reads over the bus (an upper bound: bound, not read; {:.2} ms at 6 GB/s) and are sent {:.2} MB a frame of the title's writes (+{:.2} MB equivalent at {:.1}x), net {:.1} MB ({:.2} ms); the hot copies still off the card are written {:.2} MB a frame by the title; {} hot copies ({:.1} MB of card) held back for being rewritten since the last line",
        u8::from(net),
        weight,
        bus_mb(gross_us),
        gross_us / 1e3,
        took / 1e6,
        took * (weight - 1.0).max(0.0) / 1e6,
        weight,
        bus_mb(net_cost_us),
        net_cost_us / 1e3,
        hot_took / 1e6,
        held,
        held_bytes as f64 / 1e6,
    )
}

/// Starts the thread of the passes, once, if the switch is on or the A/B names it. Called from the host's sweep.
pub(crate) fn poke() {
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if STARTED.load(Ordering::Relaxed) || !(on() || crate::ab::bit("VICTORY_HEAT").is_some()) {
        return;
    }
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let made = std::thread::Builder::new()
        .name("victory-heat".into())
        .spawn(|| {
            let every = std::time::Duration::from_millis(params().every_ms);
            loop {
                std::thread::sleep(every);
                let began = std::time::Instant::now();
                let ran = std::panic::catch_unwind(|| crate::shadow::heat_pass());
                if ran.is_err() {
                    tracing::warn!("a pass of the heat thread panicked; it goes on");
                }
                stat::add(stat::PASS_US, began.elapsed().as_micros() as u64);
            }
        });
    if let Err(e) = made {
        tracing::warn!("no thread for VICTORY_HEAT: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params::from(&|_| None)
    }

    fn cand(id: u64, bytes: u64, us: f64) -> Cand {
        Cand {
            id,
            bytes,
            us,
            idle: 0,
            on_card: false,
            promoted: false,
            movable: true,
        }
    }

    #[test]
    fn the_numbers_have_the_defaults_and_the_environment_overrides_them() {
        let p = params();
        assert_eq!((p.cap, p.line_pct, p.margin), (256 << 20, 96, 128 << 20));
        assert_eq!(p.tex_keep, 256 << 20);
        assert_eq!(p.cold_ticks(), 20);
        let table = |name: &str| match name {
            "VICTORY_HEAT_MB" => Some("64".to_string()),
            "VICTORY_HEAT_LINE" => Some("400".to_string()),
            "VICTORY_HEAT_SWAP" => Some("0".to_string()),
            "VICTORY_HEAT_MIN_US" => Some("nan".to_string()),
            _ => None,
        };
        let p = Params::from(&table);
        assert_eq!(p.cap, 64 << 20);
        // Past 100 is 100; a number that is not one is the default.
        assert_eq!(p.line_pct, 100);
        assert!(!p.swap);
        assert_eq!(p.min_us, 8.0);
    }

    #[test]
    fn a_cell_adds_what_lists_bind_and_goes_cold_when_nothing_does() {
        let cell = Cell::new();
        // 3 frames: 6 MB bound in 30 binds, 12 KB written.
        for _ in 0..30 {
            cell.bind(0, 200_000, true);
        }
        cell.write(12_000);
        let r = cell.roll(3.0, 1.0);
        // (6e6 / 3 + 2 * 12e3 / 3) / 6000 + 30 / 3 = 334.667 + 10
        assert!((r.us - 344.667).abs() < 0.01, "{r:?}");
        assert_eq!(r.idle, 0);
        // A bind that is not the first in its list costs its latency, not its bytes.
        cell.bind(0, 1_000_000, false);
        let first = r.us;
        let r = cell.roll(1.0, 1.0);
        assert!((r.us - (0.5 * first + 0.5)).abs() < 0.01, "{r:?}");
        // Nothing binds: the mean halves each pass, reaches zero, and the idle count rises.
        let mut last = r;
        for _ in 0..40 {
            last = cell.roll(1.0, 1.0);
        }
        assert_eq!(last.us, 0.0);
        assert_eq!(last.idle, 40);
        assert_eq!(cell.us(), 0.0);
    }

    #[test]
    fn a_cell_remembers_where_it_was_bound_in_runs_that_touch_joined() {
        let cell = Cell::new();
        cell.bind(4096 * 10, 4096 * 2, true);
        cell.bind(4096 * 12, 100, true);
        cell.bind(4096 * 40 + 5, 4096, true);
        let runs = cell.runs(u64::MAX);
        // Pages 10-11 and 12 are one run; the bind at 40 + 5 bytes reaches into page 41.
        assert_eq!(runs, vec![(4096 * 10, 4096 * 13), (4096 * 40, 4096 * 42)]);
        // Cut to the copy's length.
        assert_eq!(cell.runs(4096 * 11), vec![(4096 * 10, 4096 * 11)]);
        // A bind of nothing leaves nothing.
        let empty = Cell::new();
        empty.bind(77, 0, true);
        assert!(empty.runs(u64::MAX).is_empty());
    }

    #[test]
    fn the_hottest_per_byte_of_card_memory_go_first() {
        let p = params();
        // 1 MiB at 100 us (score 100), 4 MiB at 300 us (75), 64 KiB at 10 us (160), 2 MiB at 30 us (15: under the least).
        let cands = vec![
            cand(1, 1 << 20, 100.0),
            cand(2, 4 << 20, 300.0),
            cand(3, 64 << 10, 10.0),
            cand(4, 2 << 20, 30.0),
        ];
        let plan = plan(&cands, i64::MAX, 0, &p);
        assert_eq!(plan.promote, vec![3, 1, 2]);
        assert!(plan.demote.is_empty());
        assert_eq!(plan.unfunded, 0);
    }

    #[test]
    fn room_limits_what_is_promoted_and_the_rest_is_unfunded() {
        let p = params();
        let cands = vec![
            cand(1, 1 << 20, 100.0),
            cand(2, 4 << 20, 300.0),
            cand(3, 2 << 20, 150.0),
        ];
        // Scores 100, 75, 75 (id 3 before 2 on a tie: the larger id goes first when sorted descending): room for 3 MiB.
        let plan = plan(&cands, 3 << 20, 0, &p);
        assert_eq!(plan.promote, vec![1, 3]);
        assert_eq!(plan.unfunded, 4 << 20);
        // No room at all, or negative: nothing.
        for room in [0, -5] {
            let plan = super::plan(&cands, room, 0, &p);
            assert!(plan.promote.is_empty(), "{room}");
        }
    }

    #[test]
    fn a_pass_moves_at_most_its_count_and_its_bytes() {
        let mut p = params();
        p.per_tick = 3;
        let cands: Vec<Cand> = (1..=10)
            .map(|i| cand(i, 1 << 20, 100.0 + i as f64))
            .collect();
        assert_eq!(plan(&cands, i64::MAX, 0, &p).promote.len(), 3);
        p.per_tick = 100;
        p.tick_bytes = 4 << 20;
        assert_eq!(plan(&cands, i64::MAX, 0, &p).promote.len(), 4);
    }

    #[test]
    fn a_copy_that_may_not_move_stays_and_a_cold_one_on_the_card_gives_its_room_to_a_hotter() {
        let p = params();
        let mut cold = cand(10, 8 << 20, 1.0);
        cold.on_card = true;
        cold.idle = p.cold_ticks();
        let mut warm = cand(11, 8 << 20, 1.0);
        warm.on_card = true;
        warm.idle = 1;
        let mut written = cand(12, 1 << 20, 900.0);
        written.movable = false;
        let hot = cand(1, 6 << 20, 600.0);
        // No room: the hot copy is unfunded; the cold one that has been idle long enough goes, not the warm one.
        let plan = plan(&[cold.clone(), warm, written, hot], 0, 0, &p);
        assert!(plan.promote.is_empty());
        assert_eq!(plan.unfunded, 6 << 20);
        assert_eq!(plan.demote, vec![10]);
        // With the first-come swap off, a cold copy this switch did not put there stays.
        let mut off = p.clone();
        off.swap = false;
        let hot = cand(1, 6 << 20, 600.0);
        assert!(
            super::plan(&[cold.clone(), hot.clone()], 0, 0, &off)
                .demote
                .is_empty()
        );
        cold.promoted = true;
        assert_eq!(super::plan(&[cold, hot], 0, 0, &off).demote, vec![10]);
    }

    #[test]
    fn over_the_line_the_coldest_of_ours_go_and_nothing_is_promoted() {
        let p = params();
        let mut a = cand(1, 4 << 20, 400.0);
        let mut b = cand(2, 4 << 20, 40.0);
        let mut c = cand(3, 4 << 20, 4.0);
        for x in [&mut a, &mut b, &mut c] {
            x.on_card = true;
            x.promoted = true;
        }
        // A first-come copy on the card is not ours to give back for the line.
        let mut theirs = cand(4, 4 << 20, 0.5);
        theirs.on_card = true;
        let hot = cand(5, 1 << 20, 500.0);
        let plan = plan(&[a, b, c, theirs, hot], i64::MAX, 6 << 20, &p);
        assert_eq!(plan.demote, vec![3, 2]);
        assert!(plan.promote.is_empty());
        assert_eq!(plan.unfunded, 1 << 20);
    }

    /// `tex_mb` of `i64::MAX` is no limit.
    fn inputs(budget_mb: u64, used_mb: u64, tex_mb: i64) -> Inputs {
        let tex_room = if tex_mb == i64::MAX {
            i64::MAX
        } else {
            tex_mb << 20
        };
        Inputs {
            budget: budget_mb << 20,
            used: used_mb << 20,
            tex_room,
        }
    }

    #[test]
    fn the_governor_refuses_past_each_limit_and_says_which() {
        let p = params();
        let mut g = Governor::new();
        // Budget 7,000 MB: the line is 96 % less 128 MB = 6,592 MB. Used 6,000: room 592 less the 256 MB of the textures.
        let i = inputs(7000, 6000, i64::MAX);
        assert_eq!(ceiling(&p, &i) >> 20, 6592);
        assert_eq!(g.room(0, &i, &p, 0) >> 20, 256);
        assert_eq!(g.grant(0, &i, &p, 0, 100 << 20), Ok(()));
        // The 100 MB just granted count until the card's use shows them, and the cap has 156 MB left of its 256.
        assert_eq!(g.room(10, &i, &p, 100 << 20) >> 20, 156);
        assert_eq!(g.grant(10, &i, &p, 100 << 20, 200 << 20), Err(Refusal::Cap));
        // Textures: 300 MB over their floor leave 44 under the margin of 256, so nothing of 50 MB.
        let i2 = inputs(7000, 5000, 300);
        assert_eq!(
            Governor::new().grant(0, &i2, &p, 0, 50 << 20),
            Err(Refusal::Textures)
        );
        assert_eq!(Governor::new().grant(0, &i2, &p, 0, 44 << 20), Ok(()));
        // The line: used 6,500, 92 MB left.
        let i3 = inputs(7000, 6500, i64::MAX);
        assert_eq!(
            Governor::new().grant(0, &i3, &p, 0, 93 << 20),
            Err(Refusal::Line)
        );
        assert_eq!(Governor::new().grant(0, &i3, &p, 0, 92 << 20), Ok(()));
        // Over the line, nothing can be granted and the room is negative.
        let over = inputs(7000, 6800, i64::MAX);
        assert!(Governor::new().room(0, &over, &p, 0) < 0);
        assert_eq!(
            Governor::new().grant(0, &over, &p, 0, 1),
            Err(Refusal::Line)
        );
    }

    #[test]
    fn a_grant_is_counted_until_the_card_shows_it_and_given_back_if_it_fails() {
        let p = params();
        let mut g = Governor::new();
        let i = inputs(7000, 6400, i64::MAX);
        // 192 MB under the line.
        assert_eq!(g.grant(0, &i, &p, 0, 128 << 20), Ok(()));
        assert_eq!(
            g.grant(100, &i, &p, 128 << 20, 128 << 20),
            Err(Refusal::Line)
        );
        g.undo(128 << 20);
        assert_eq!(g.grant(200, &i, &p, 0, 128 << 20), Ok(()));
        // Long after, the card's own number is what counts (it shows the grant, or the copy was let go).
        assert_eq!(g.pending(200 + PENDING_MS), 0);
    }

    /// Whatever the card's use does, whatever is asked, the line is never crossed by a grant, the bytes the switch holds
    /// never pass its cap, and the textures keep their margin: random demand against a card whose use lags the grants.
    #[test]
    fn under_random_demand_a_grant_never_crosses_the_line() {
        struct Random(u64);
        impl Random {
            fn below(&mut self, n: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) % n
            }
        }
        let p = params();
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        for round in 0..50 {
            let mut g = Governor::new();
            let budget = (4000 + random.below(5000)) << 20;
            // What the others use, and what we hold (granted, in the card's use after the lag).
            let mut others = random.below(budget >> 20) << 20;
            let mut held: Vec<(u64, u64)> = Vec::new();
            let mut now = 0u64;
            for _ in 0..400 {
                now += random.below(300);
                // The others move: up to a few hundred MB either way.
                let step = random.below(600) << 20;
                let moved = if random.below(2) == 0 {
                    others.saturating_add(step)
                } else {
                    others.saturating_sub(step)
                };
                others = moved.min(budget + (500 << 20));
                // What the system shows: the others and the grants old enough to show.
                let shown: u64 = held
                    .iter()
                    .filter(|&&(t, _)| now - t >= PENDING_MS)
                    .map(|&(_, b)| b)
                    .sum();
                let all: u64 = held.iter().map(|&(_, b)| b).sum();
                let tex_room = if random.below(3) == 0 {
                    i64::MAX
                } else {
                    (random.below(1500) as i64 - 300) << 20
                };
                let i = Inputs {
                    budget,
                    used: others + shown,
                    tex_room,
                };
                let asked = (1 + random.below(96)) << 20;
                let promoted = all;
                let decided = g.grant(now, &i, &p, promoted, asked);
                if decided.is_ok() {
                    // Everything alive, shown or not, plus the new bytes, is under the line the others left room for.
                    assert!(
                        others + all + asked <= ceiling(&p, &i),
                        "round {round}: others {} MB, held {} MB, asked {} MB, line {} MB",
                        others >> 20,
                        all >> 20,
                        asked >> 20,
                        ceiling(&p, &i) >> 20
                    );
                    assert!(promoted + asked <= p.cap, "round {round}: cap");
                    if tex_room != i64::MAX {
                        // (What was pending when it was asked, besides the new grant.)
                        let before = g.pending(now) - asked;
                        assert!(
                            tex_room - p.tex_keep - before as i64 >= asked as i64,
                            "round {round}: textures"
                        );
                    }
                    held.push((now, asked));
                }
                // Some are let go.
                if random.below(5) == 0 && !held.is_empty() {
                    let at = random.below(held.len() as u64) as usize;
                    held.remove(at);
                }
            }
        }
    }

    #[test]
    fn a_copy_the_title_rewrites_as_fast_as_it_is_read_gains_nothing_from_a_card_side() {
        // 1 MB bound a frame costs 1e6 / 6000 = 166.7 us at the bus's rate.
        let us = benefit_us(1e6, 0.0, 0.0, 1.0);
        assert!((us - 166.666).abs() < 0.01);
        // Nothing written: unchanged. Weight 0: unchanged.
        assert_eq!(net_us(us, 0.0, 2.0), us);
        assert_eq!(net_us(us, 5e5, 0.0), us);
        // 100 KB a frame written at 2x takes 33.3 us off.
        assert!((net_us(us, 1e5, 2.0) - (us - 33.333)).abs() < 0.01);
        // Written as fast as it is read, at 2x: nothing, and never below 0.
        assert_eq!(net_us(us, 1e6, 2.0), 0.0);
        assert_eq!(net_us(0.0, 1e6, 2.0), 0.0);
    }

    #[test]
    fn the_net_switch_and_its_weight_come_from_the_environment_and_default_off() {
        let p = params();
        assert!(!p.net);
        assert_eq!(p.took_weight, 2.0);
        let table = |name: &str| match name {
            "VICTORY_HEAT_NET" => Some("1".to_string()),
            "VICTORY_HEAT_TOOK_X" => Some("3.5".to_string()),
            _ => None,
        };
        let p = Params::from(&table);
        assert!(p.net);
        assert_eq!(p.took_weight, 3.5);
        let bad = |name: &str| match name {
            "VICTORY_HEAT_NET" => Some("yes".to_string()),
            "VICTORY_HEAT_TOOK_X" => Some("-1".to_string()),
            _ => None,
        };
        let p = Params::from(&bad);
        assert!(!p.net);
        assert_eq!(p.took_weight, 2.0);
    }

    #[test]
    fn the_bytes_the_title_writes_are_a_moving_mean_a_frame_and_go_cold_with_it() {
        let cell = Cell::new();
        // 10 frames, 1 MB written in all: 100 KB a frame.
        cell.took(600_000);
        cell.took(400_000);
        cell.took(0);
        let first = cell.roll(10.0, 1.0);
        assert_eq!(first.took, 100_000.0);
        // Another pass with 300 KB a frame: the mean of the two.
        cell.took(3_000_000);
        let second = cell.roll(10.0, 1.0);
        assert_eq!(second.took, 200_000.0);
        // Passes with nothing written fall away and are zero in a few.
        let mut last = second.took;
        for _ in 0..40 {
            let r = cell.roll(10.0, 1.0);
            assert!(r.took <= last);
            last = r.took;
        }
        assert_eq!(last, 0.0);
        // Frames below 1 count as 1.
        cell.took(4096);
        assert_eq!(cell.roll(0.0, 1.0).took, 4096.0);
    }

    #[test]
    fn the_refresh_line_says_the_bytes_the_card_side_saves_and_the_ones_it_asks() {
        // 100 us a frame of reads (600 KB at 6 GB/s), the title writes 100 KB a frame into them: net 100 - 33.3 us.
        let text = net_text(true, 2.0, 100.0, 66.7, 1e5, 2e5, 3, 12_000_000);
        assert!(text.contains("VICTORY_HEAT_NET=1"), "{text}");
        assert!(
            text.contains("save at most 0.6 MB a frame of reads"),
            "{text}"
        );
        assert!(
            text.contains("sent 0.10 MB a frame of the title's writes"),
            "{text}"
        );
        assert!(text.contains("net 0.4 MB"), "{text}");
        assert!(
            text.contains("written 0.20 MB a frame by the title"),
            "{text}"
        );
        assert!(
            text.contains("3 hot copies (12.0 MB of card) held back"),
            "{text}"
        );
        let off = net_text(false, 2.0, 0.0, 0.0, 0.0, 0.0, 0, 0);
        assert!(off.contains("VICTORY_HEAT_NET=0"), "{off}");
    }
}

//! `VICTORY_PLACE_SCORE=1` (PLACE2; off by default): which title buffers get the card's copy cap, by what a byte of each
//! saves the lane per frame, and swaps at run time that cannot thrash.
//!
//! **Why.** The card's copies of title buffers are made under one cap (`shadow::card_limits`: 512 MB on an 8 GB card, the
//! big ones up to half as much again), first come, first served. HP rows (heappass1b, 2026-12-01) were a natural
//! experiment: the early walk asked in the order the title wrote its records and spent the cap on 2,956 small copies
//! (847 MB) instead of ~690 mostly big ones (786 MB). The log line "shader writes looked for on the CPU" says what moved:
//! 0 MB of the looked-at writes were in copies of 1 MiB or more with the big ones on the card, 52 MB a frame without them
//! (all of them 72 MB a frame against 18). The lane's waits for flights of title memory went from 20 to 55-65 ms a frame, its
//! steps from 22-29 to 44-49 ms: **about 1.5 ms of lane time for each MB of shader writes the CPU has to look at, whatever
//! the size of the buffer.** A buffer's own bytes cost the lane little; the writes of its shaders that land in title memory
//! through the CPU's compare (and the flights the lane waits for to take them) cost a lot.
//!
//! **The model** (per frame, lane milliseconds; `docs/..`: tasks/place2.md has the numbers and where they come from):
//!
//! - a copy in the PC's memory costs `look * W` (W: MB of shader writes declared in it that the CPU compares and the lane
//!   waits flights for) and, for the bytes the shaders read, `share * read * R` (R: MB the lists bind; `read` the card
//!   milliseconds a MB costs over the bus, `share` the part of a card millisecond that reaches the period: the lane binds
//!   the dayroom, so 0.2 to 0.5);
//! - the same copy on the card costs `send * U` (U: MB the title's CPU changes that go up), `fetch * F` (F: MB of the
//!   writes that really differ and come back) and `compare * W`;
//! - the saving per MiB of card is the difference, divided by the size in MiB.
//!
//! At creation nothing is measured of a copy. What is known is the size and how the title made the buffer: with unordered
//! access shaders may write it (W is a share of its size, 0.10 from the HP rows), without it none can (only reads). A
//! prior built from those puts the writable buffers first, then the small read tables, then the big read buffers.
//! The order is the model's, never the order the asks come in: [`Book`] knows every registered buffer, and [`Book::plan`]
//! is the set that the cap holds when they are taken best first. A copy outside the plan is made only into what the plan
//! leaves free ([`reserve_bytes`]).
//!
//! At run time only copies no shader is declared to write may change places (`shadow/promote.rs`: a list recorded before
//! a swap may still write the old copy). [`Machine`] decides those swaps from what the lists bind (`heat::Cell`) and keeps
//! them from thrashing: a candidate has to be better than the worst copy it would replace by a margin for several passes
//! in a row, a copy that moved rests a long time, a copy that has not been seen for long enough is not a victim, at most
//! a few swaps a pass, and the bytes it puts on the card are never more than the bytes it takes off plus what the cap
//! left free (the card's use does not grow), nothing at all while the card is under pressure.
//!
//! Everything here is pure (no GPU), so that the scoring and the state machine are tested on their own.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MIB: f64 = 1_048_576.0;

/// Whether the switch is on. Live in the A/B (`VICTORY_AB=VICTORY_PLACE_SCORE`): the swaps at run time follow it at each
/// pass; the choice at creation follows it for the copies made after.
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_PLACE_SCORE")
}

/// The constants of the model, with the defaults the HP / CARD1 / CARD5 rows give.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Model {
    /// Lane ms a frame for each MB a frame of shader writes the CPU looks at (`VICTORY_PLACE_SCORE_LOOK_MS`, 1.5).
    pub look_ms: f64,
    /// The share of a buffer's bytes that shaders declare written a frame, for a buffer made with unordered access
    /// (`VICTORY_PLACE_SCORE_WRITE_FRAC`, 0.10).
    pub write_frac: f64,
    /// Card ms a MB bound a frame costs read over the bus rather than from the card's memory (`..._READ_MS`, 0.178: 5.6 GB/s
    /// against ~250 GB/s).
    pub read_ms: f64,
    /// The part of a card ms that reaches the period (`..._LANE_SHARE`, 0.4).
    pub share: f64,
    /// The share of a small buffer's bytes the lists bind a frame (`..._READ_SMALL`, 0.10: CARD1, 17 us of card per MB).
    pub read_small: f64,
    /// The same for a big buffer (`..._READ_BIG`, 0.025: the windows' 4.3 us per MB).
    pub read_big: f64,
    /// The largest size that counts as small (`..._SMALL_KB`, 256).
    pub small_bytes: u64,
    /// Lane + card ms a MB the title's CPU changes costs to send up (`..._SEND_MS`, 0.2).
    pub send_ms: f64,
    /// Lane ms a MB fetched back from the card costs (`..._FETCH_MS`, 0.35).
    pub fetch_ms: f64,
    /// The share of the declared writes that really differ and come back (`..._FETCH_FRAC`, 0.10: 50 of 786 MB).
    pub fetch_frac: f64,
    /// Card ms a MB declared costs to compare (`..._COMPARE_MS`, 0.005).
    pub compare_ms: f64,
}

impl Default for Model {
    fn default() -> Model {
        Model {
            look_ms: 1.5,
            write_frac: 0.10,
            read_ms: 0.178,
            share: 0.4,
            read_small: 0.10,
            read_big: 0.025,
            small_bytes: 256 << 10,
            send_ms: 0.2,
            fetch_ms: 0.35,
            fetch_frac: 0.10,
            compare_ms: 0.005,
        }
    }
}

impl Model {
    /// The model with what `get` says of the switches (a number that does not parse, or is not finite and at least 0, is
    /// the default).
    pub(crate) fn from(get: &dyn Fn(&str) -> Option<String>) -> Model {
        let d = Model::default();
        let float = |name: &str, default: f64| {
            get(name)
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        Model {
            look_ms: float("VICTORY_PLACE_SCORE_LOOK_MS", d.look_ms),
            write_frac: float("VICTORY_PLACE_SCORE_WRITE_FRAC", d.write_frac).min(1.0),
            read_ms: float("VICTORY_PLACE_SCORE_READ_MS", d.read_ms),
            share: float("VICTORY_PLACE_SCORE_LANE_SHARE", d.share).min(1.0),
            read_small: float("VICTORY_PLACE_SCORE_READ_SMALL", d.read_small).min(1.0),
            read_big: float("VICTORY_PLACE_SCORE_READ_BIG", d.read_big).min(1.0),
            small_bytes: (float("VICTORY_PLACE_SCORE_SMALL_KB", (d.small_bytes >> 10) as f64)
                as u64)
                .max(64)
                << 10,
            send_ms: float("VICTORY_PLACE_SCORE_SEND_MS", d.send_ms),
            fetch_ms: float("VICTORY_PLACE_SCORE_FETCH_MS", d.fetch_ms),
            fetch_frac: float("VICTORY_PLACE_SCORE_FETCH_FRAC", d.fetch_frac).min(1.0),
            compare_ms: float("VICTORY_PLACE_SCORE_COMPARE_MS", d.compare_ms),
        }
    }
}

/// The model of this process (read once).
pub(crate) fn model() -> &'static Model {
    static MODEL: std::sync::OnceLock<Model> = std::sync::OnceLock::new();
    MODEL.get_or_init(|| Model::from(&|name| std::env::var(name).ok()))
}

/// What is measured of a copy over some frames (per frame means), MB. Missing numbers are 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Rates {
    /// MB the lists bind.
    pub bound: f64,
    /// MB of shader writes declared in it.
    pub declared: f64,
    /// MB the title's CPU changes in it (they go up when it is on the card).
    pub uploaded: f64,
}

/// What is known of a buffer when its copy is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Feat {
    /// The size of the copy (the card's bytes).
    pub size: u64,
    /// The title made the buffer with unordered access: shaders may write it.
    pub uav: bool,
}

/// The classes the counters and the prior speak of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    /// Shaders may write it, 1 MiB or more.
    WriteBig,
    /// Shaders may write it, under 1 MiB.
    WriteSmall,
    /// Read only, small ([`Model::small_bytes`] or less).
    ReadSmall,
    /// Read only, bigger.
    ReadBig,
}

/// The number of classes.
pub(crate) const CLASSES: usize = 4;

impl Class {
    pub(crate) fn of(f: Feat, m: &Model) -> Class {
        match (f.uav, f.size >= 1 << 20, f.size <= m.small_bytes) {
            (true, true, _) => Class::WriteBig,
            (true, false, _) => Class::WriteSmall,
            (false, _, true) => Class::ReadSmall,
            (false, _, false) => Class::ReadBig,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Class::WriteBig => "writable big",
            Class::WriteSmall => "writable small",
            Class::ReadSmall => "read small",
            Class::ReadBig => "read big",
        }
    }
}

/// Lane ms a frame a copy saves by lying on the card instead of in the PC's memory, given what is measured of it (`rates`) and
/// the share of its bytes the prior takes for the lists' binds when `rates.bound` is not measured (`bound_frac`).
///
/// Negative when the card side costs more than the PC side (a copy the CPU rewrites all the time and nothing reads).
pub(crate) fn saving_ms(r: &Rates, m: &Model) -> f64 {
    let host = m.look_ms * r.declared + m.share * m.read_ms * r.bound;
    let card =
        m.send_ms * r.uploaded + m.fetch_ms * m.fetch_frac * r.declared + m.compare_ms * r.declared;
    host - card
}

/// The rates the prior takes for a copy of which nothing is measured.
pub(crate) fn prior_rates(f: Feat, m: &Model) -> Rates {
    let mib = f.size as f64 / MIB;
    let bound_frac = if f.size <= m.small_bytes {
        m.read_small
    } else {
        m.read_big
    };
    Rates {
        bound: bound_frac * mib,
        declared: if f.uav { m.write_frac * mib } else { 0.0 },
        uploaded: 0.0,
    }
}

/// The prior score: lane ms a frame saved for each MiB of card memory the copy takes.
pub(crate) fn prior_score(f: Feat, m: &Model) -> f64 {
    saving_ms(&prior_rates(f, m), m) / (f.size.max(1) as f64 / MIB)
}

/// The score of a measured copy: lane ms a frame saved for each MiB of card memory.
pub(crate) fn measured_score(r: &Rates, bytes: u64, m: &Model) -> f64 {
    saving_ms(r, m) / (bytes.max(1) as f64 / MIB)
}

/// A total order of candidates: the score first (a finite float, ordered by its bits), then the bigger size (the cap's big
/// copies come first), then the lower address (a buffer made first). Larger is better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Rank {
    score: u64,
    size: u64,
    inv_start: u64,
}

fn score_bits(score: f64) -> u64 {
    // (Order-preserving for finite floats: flip all bits of a negative, the sign bit of a positive.)
    let b = if score.is_finite() { score } else { 0.0 }.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

impl Rank {
    pub(crate) fn new(score: f64, size: u64, start: u64) -> Rank {
        Rank {
            score: score_bits(score),
            size,
            inv_start: !start,
        }
    }

    /// A rank no candidate is below: everything is admitted by it.
    pub(crate) const FLOOR: Rank = Rank {
        score: 0,
        size: 0,
        inv_start: 0,
    };
}

/// A registered title buffer in the book.
#[derive(Clone, Copy, Debug)]
struct Entry {
    feat: Feat,
    /// A copy of it has a card side already.
    carded: bool,
}

/// Every registered title buffer of at least the least size a card copy has, by (start, resource): what a plan is made of.
#[derive(Debug, Default)]
pub(crate) struct Book {
    map: BTreeMap<(u64, usize), Entry>,
    /// Counts the changes, so that a plan is made again only when the book moved.
    version: u64,
}

/// A plan: the set of buffers the cap holds when they are taken best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The lowest rank in the plan (nothing below it is in); [`Rank::FLOOR`] when the plan holds everything.
    pub edge: Rank,
    /// Bytes of the plan's members that have no card copy yet.
    pub waiting: u64,
    /// Bytes of the plan's members in all.
    pub bytes: u64,
    /// Members in all.
    pub members: u64,
}

impl Book {
    pub(crate) const fn new() -> Book {
        Book {
            map: BTreeMap::new(),
            version: 0,
        }
    }

    pub(crate) fn add(&mut self, key: (u64, usize), feat: Feat) {
        self.map.insert(
            key,
            Entry {
                feat,
                carded: false,
            },
        );
        self.version += 1;
    }

    pub(crate) fn remove(&mut self, key: (u64, usize)) {
        if self.map.remove(&key).is_some() {
            self.version += 1;
        }
    }

    pub(crate) fn carded(&mut self, key: (u64, usize)) {
        if let Some(e) = self.map.get_mut(&key)
            && !e.carded
        {
            e.carded = true;
            self.version += 1;
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// The plan for a cap of `most` bytes (the cap's rule: a copy of `big` bytes or more may take up to half as much again
    /// as `most`, held bytes counted as `within_cap_at` counts them), the entries in the order of [`prior_score`].
    pub(crate) fn plan(&self, most: u64, big: u64, least: u64, m: &Model) -> Plan {
        let mut order: Vec<(Rank, u64, bool)> = self
            .map
            .iter()
            .filter(|(_, e)| e.feat.size >= least)
            .map(|(k, e)| {
                (
                    Rank::new(prior_score(e.feat, m), e.feat.size, k.0),
                    e.feat.size,
                    e.carded,
                )
            })
            .collect();
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut held = 0u64;
        let mut plan = Plan {
            edge: Rank::FLOOR,
            waiting: 0,
            bytes: 0,
            members: 0,
        };
        let mut full = false;
        for (rank, size, carded) in order {
            let allowed = if size >= big {
                most.saturating_add(most / 2)
            } else {
                most
            };
            if held.saturating_add(size) > allowed {
                // (The next that fits may still come: smaller ones go on being tried.)
                full = true;
                continue;
            }
            held += size;
            plan.members += 1;
            plan.bytes += size;
            if !carded {
                plan.waiting += size;
            }
            plan.edge = rank;
        }
        if !full {
            plan.edge = Rank::FLOOR;
        }
        plan
    }
}

/// The book of this process.
static BOOK: Mutex<Book> = Mutex::new(Book::new());

/// The plan made last, and the book's version it was made at (version 0 and `u64::MAX` in the first word: none yet).
static PLAN: Mutex<(u64, Option<Plan>, u64)> = Mutex::new((u64::MAX, None, 0));

/// Most often a plan is made again, milliseconds.
const REPLAN_MS: u64 = 250;

fn book() -> std::sync::MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The time of the last registration or card copy noted (ms plus one: 0 is none yet): the reserve for the plan's members that
/// have not asked ends when nothing has been noted for [`reserve_secs`].
static LAST_NOTE: AtomicU64 = AtomicU64::new(0);

fn touch(now_ms: u64) {
    LAST_NOTE.store(now_ms + 1, Relaxed);
}

/// A title buffer was registered (`uav`: made with unordered access). Only buffers a card copy may be made for are kept.
pub(crate) fn note_registered(start: u64, resource: usize, len: u64, uav: bool, now_ms: u64) {
    if !on() {
        return;
    }
    let size = len.next_multiple_of(1 << 16);
    book().add((start, resource), Feat { size, uav });
    touch(now_ms);
}

pub(crate) fn note_unregistered(start: u64, resource: usize) {
    if on() {
        book().remove((start, resource));
    }
}

/// A copy of the buffer was made with a card side.
pub(crate) fn note_carded(start: u64, resource: usize, now_ms: u64) {
    if on() {
        book().carded((start, resource));
        touch(now_ms);
    }
}

/// Whether each of the buffers `keys` was made with unordered access (false for one the book does not know), under one lock.
pub(crate) fn uav_flags(keys: &[(u64, usize)]) -> Vec<bool> {
    let b = book();
    keys.iter()
        .map(|k| b.map.get(k).is_some_and(|e| e.feat.uav))
        .collect()
}

/// The plan now (made again if the book moved and the last is old enough).
fn plan_now(most: u64, big: u64, least: u64, now_ms: u64) -> Option<Plan> {
    let mut last = PLAN.lock().unwrap_or_else(|e| e.into_inner());
    let (version, len) = {
        let b = book();
        (b.version, b.len())
    };
    if len == 0 {
        return None;
    }
    if last.0 != version && (last.1.is_none() || now_ms.saturating_sub(last.2) >= REPLAN_MS) {
        let plan = book().plan(most, big, least, model());
        *last = (version, Some(plan), now_ms);
    }
    last.1
}

/// What [`admit`] says, and what it was decided by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// In the plan, or room is left over what the plan waits for.
    Admit,
    /// Not in the plan, and the room left is for the plan's members that have not asked.
    Reserved,
}

/// The share, in percent, of what the plan's waiting members need that is kept free for them (`VICTORY_PLACE_SCORE_RESERVE_PCT`,
/// 100).
fn reserve_pct() -> u64 {
    static PCT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var("VICTORY_PLACE_SCORE_RESERVE_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(100, |v| v.min(100))
    })
}

/// Seconds of quiet (no buffer registered, no card copy made) after which the plan's members that have not asked stop keeping
/// their room from the copies outside the plan (`VICTORY_PLACE_SCORE_RESERVE_S`, 60): the world's burst is over, and a member
/// that never asks (a buffer no list binds, one that stays in place) must not keep the cap unused for ever.
fn reserve_secs() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_PLACE_SCORE_RESERVE_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(60)
    })
}

/// Pure: whether the reserve still applies at `now_ms`, with the last note at `last_ms`.
pub(crate) fn reserve_active(last_ms: u64, now_ms: u64, secs: u64) -> bool {
    now_ms.saturating_sub(last_ms) < secs.saturating_mul(1000)
}

/// The bytes of the plan's waiting members when the reserve ended (`u64::MAX`: it has not).
static ENDED_WAITING: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether the reserve applies now.
fn reserve_now(now_ms: u64) -> bool {
    match LAST_NOTE.load(Relaxed) {
        0 => true,
        at => reserve_active(at - 1, now_ms, reserve_secs()),
    }
}

/// The bytes the reserve keeps free of the cap now: what the plan's waiting members need (the share the switch says), while it
/// applies; 0 when no plan was made. Read by the swaps, so that a promotion into free room does not take what the plan keeps.
pub(crate) fn reserved(now_ms: u64) -> u64 {
    if !on() || !reserve_now(now_ms) {
        return 0;
    }
    let last = PLAN.lock().unwrap_or_else(|e| e.into_inner());
    last.1.map_or(0, |p| p.waiting / 100 * reserve_pct())
}

/// The cap's bytes held, counted one way at creation and in the swaps: the first-come copies and the promoted ones.
pub(crate) fn held_of(card_bytes: u64, promoted: u64) -> u64 {
    card_bytes.saturating_add(promoted)
}

/// What the cap leaves free for a promotion that no copy pays for: the cap less the bytes held and less what the reserve keeps.
pub(crate) fn slack_of(most: u64, card_bytes: u64, promoted: u64, reserved: u64) -> u64 {
    most.saturating_sub(held_of(card_bytes, promoted))
        .saturating_sub(reserved)
}

/// Pure: a copy of `feat` with the rank `rank`, when the cap's `held` bytes are made and the plan is `plan`.
pub(crate) fn verdict(
    rank: Rank,
    size: u64,
    held: u64,
    most: u64,
    plan: &Plan,
    reserve_pct: u64,
) -> Verdict {
    if rank >= plan.edge {
        return Verdict::Admit;
    }
    // Outside the plan: only into what the plan's waiting members will not need.
    let kept = plan.waiting / 100 * reserve_pct;
    if held.saturating_add(size).saturating_add(kept) <= most {
        Verdict::Admit
    } else {
        Verdict::Reserved
    }
}

/// Counters of the choice at creation, by class: copies and bytes admitted; copies and bytes the reserve turned away.
static MADE: [[AtomicU64; 2]; CLASSES] = [const { [const { AtomicU64::new(0) }; 2] }; CLASSES];
static AWAY: [[AtomicU64; 2]; CLASSES] = [const { [const { AtomicU64::new(0) }; 2] }; CLASSES];

/// Whether a copy of `size` bytes for the buffer `key` (start, resource) may be made with a card side now, with `held` bytes
/// of copies made under the cap `most` (`big`, `least`: the cap's rule and the least size). Counts the answer. `true` with the
/// switch off, or for a buffer the book does not know (registered before the switch went on).
pub(crate) fn admit(
    key: (u64, usize),
    size: u64,
    held: u64,
    most: u64,
    big: u64,
    least: u64,
    now_ms: u64,
) -> bool {
    if !on() {
        return true;
    }
    let m = model();
    let Some(feat) = book().map.get(&key).map(|e| e.feat) else {
        return true;
    };
    let Some(plan) = plan_now(most, big, least, now_ms) else {
        return true;
    };
    let rank = Rank::new(prior_score(feat, m), feat.size, key.0);
    let class = Class::of(feat, m) as usize;
    let pct = if reserve_now(now_ms) {
        reserve_pct()
    } else {
        let _ = ENDED_WAITING.compare_exchange(u64::MAX, plan.waiting, Relaxed, Relaxed);
        0
    };
    let v = verdict(rank, size, held, most, &plan, pct);
    let table = if v == Verdict::Admit { &MADE } else { &AWAY };
    table[class][0].fetch_add(1, Relaxed);
    table[class][1].fetch_add(size, Relaxed);
    v == Verdict::Admit
}

/// A buffer as the book and the tables key it: (start address, resource). It stays when a swap gives the buffer a new copy
/// (and a new copy id), which is what the machine's memory of a buffer must follow.
pub(crate) type BufKey = (u64, usize);

/// One copy at run time as the machine sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Item {
    /// The copy's own number (the executor's name for it: a swap changes it).
    pub id: u64,
    /// The buffer the copy is of (what rest, dwell and streaks are kept by).
    pub key: BufKey,
    /// The bytes it takes of the card's memory when it is there.
    pub bytes: u64,
    /// What the lists bind of it a frame, as [`crate::heat`]'s cell says it (microseconds at the bus's rate).
    pub us: f64,
    pub on_card: bool,
    /// No shader is declared to write it yet.
    pub movable: bool,
    /// The title made the buffer with unordered access: a shader may write it any time. Such a copy is never a victim (when a
    /// shader writes it in the PC's memory the lane pays 1.6 ms a MB looked at, and a written copy cannot go back).
    pub uav: bool,
}

impl Item {
    /// Lane ms a frame saved per MiB of card memory.
    pub(crate) fn score(&self, m: &Model) -> f64 {
        m.share * (self.us / 1000.0) / (self.bytes.max(1) as f64 / MIB)
    }
}

/// The numbers of the machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cfg {
    /// A candidate's score must be this many times the dearest victim's (`VICTORY_PLACE_SCORE_MARGIN`, 1.5).
    pub margin: f64,
    /// Passes in a row a candidate must have been better (`..._CONFIRM`, 6: 3 s at the heat thread's pace).
    pub confirm: u32,
    /// Passes a buffer must have been seen before its copy may be a victim or a candidate (`..._DWELL`, 40).
    pub dwell: u32,
    /// Passes a buffer whose copy moved rests (`..._REST`, 240: 2 min).
    pub rest: u32,
    /// Swaps (a copy replaces others) in one pass at most (`..._PAIRS`, 2). 0: no swaps at all, and the run time does not count
    /// binds or scan (the arm that carries the choice at creation only).
    pub pairs: usize,
    /// The least lane ms a frame a swap must gain (`..._MIN_GAIN_MS`, 0.01).
    pub min_gain_ms: f64,
    /// The least score of a candidate, lane ms a frame per MiB (`..._MIN_SCORE`, 0.0005).
    pub min_score: f64,
    /// Swaps in a minute at most, whatever the passes say (`..._PER_MIN`, 12; 0 as `pairs` 0). Fills into free room are not
    /// swaps and are bounded by `fill_bytes`.
    pub per_minute: u32,
    /// Bytes a pass may put on the card into room the cap leaves free (`..._FILL_MB`, 16).
    pub fill_bytes: u64,
    /// Whether a copy of a buffer made with unordered access may be put on the card by a pass (`..._UAV_CAND=1`; off: such a
    /// copy that the plan turned down stays where it is).
    pub uav_candidates: bool,
    /// Passes in a minute (the window of `per_minute`).
    pub minute: u32,
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg {
            margin: 1.5,
            confirm: 6,
            dwell: 40,
            rest: 240,
            pairs: 2,
            min_gain_ms: 0.01,
            min_score: 0.0005,
            per_minute: 12,
            fill_bytes: 16 << 20,
            uav_candidates: false,
            minute: 120,
        }
    }
}

impl Cfg {
    pub(crate) fn from(get: &dyn Fn(&str) -> Option<String>) -> Cfg {
        let d = Cfg::default();
        let float = |name: &str, default: f64| {
            get(name)
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        let num = |name: &str, default: u32, least: u32| {
            get(name)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(default)
                .max(least)
        };
        Cfg {
            margin: float("VICTORY_PLACE_SCORE_MARGIN", d.margin).max(1.0),
            confirm: num("VICTORY_PLACE_SCORE_CONFIRM", d.confirm, 1),
            dwell: num("VICTORY_PLACE_SCORE_DWELL", d.dwell, 0),
            rest: num("VICTORY_PLACE_SCORE_REST", d.rest, 0),
            pairs: num("VICTORY_PLACE_SCORE_PAIRS", d.pairs as u32, 0) as usize,
            min_gain_ms: float("VICTORY_PLACE_SCORE_MIN_GAIN_MS", d.min_gain_ms),
            min_score: float("VICTORY_PLACE_SCORE_MIN_SCORE", d.min_score),
            per_minute: num("VICTORY_PLACE_SCORE_PER_MIN", d.per_minute, 0),
            fill_bytes: u64::from(num(
                "VICTORY_PLACE_SCORE_FILL_MB",
                (d.fill_bytes >> 20) as u32,
                0,
            )) << 20,
            uav_candidates: get("VICTORY_PLACE_SCORE_UAV_CAND").is_some_and(|v| v == "1"),
            minute: d.minute,
        }
    }

    /// Whether the passes may move anything.
    pub(crate) fn swaps(&self) -> bool {
        self.pairs > 0 && self.per_minute > 0
    }
}

pub(crate) fn cfg() -> &'static Cfg {
    static CFG: std::sync::OnceLock<Cfg> = std::sync::OnceLock::new();
    CFG.get_or_init(|| Cfg::from(&|name| std::env::var(name).ok()))
}

/// Whether the run-time half is on: the switch, and a configuration that may move something (`..._PAIRS=0` is the arm with the
/// choice at creation only: no bind is counted for it and no thread scans).
pub(crate) fn swaps() -> bool {
    on() && cfg().swaps()
}

/// What the machine asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Move {
    /// Put `promote` on the card and take `demote` off it (the bytes taken off are at least the bytes put on, less the
    /// room the cap leaves).
    Swap { promote: u64, demote: Vec<u64> },
    /// Put `promote` on the card into the room the cap leaves.
    Fill { promote: u64 },
}

/// Why a candidate that looked better was not moved, counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held {
    /// Not better by the margin, or not worth the least gain.
    pub margin: u64,
    /// Not confirmed for enough passes yet.
    pub confirm: u64,
    /// Passes under pressure that had a candidate: nothing is put on the card.
    pub pressure: u64,
    /// Too many swaps this minute.
    pub minute: u64,
    /// No victims to pay for it (all too new, resting, written or made with unordered access).
    pub victims: u64,
}

/// The state machine of the swaps. `step` is called once a pass with every copy that can be told apart.
#[derive(Debug, Default)]
pub(crate) struct Machine {
    pass: u32,
    /// Pass a buffer was first seen.
    seen: BTreeMap<BufKey, u32>,
    /// Pass a buffer's copy last moved.
    moved: BTreeMap<BufKey, u32>,
    /// Consecutive passes a candidate was better than the victims it would replace.
    streak: BTreeMap<BufKey, u32>,
    /// Passes of the swaps made in the last minute.
    recent: Vec<u32>,
    pub held: Held,
}

impl Machine {
    pub(crate) const fn new() -> Machine {
        Machine {
            pass: 0,
            seen: BTreeMap::new(),
            moved: BTreeMap::new(),
            streak: BTreeMap::new(),
            recent: Vec::new(),
            held: Held {
                margin: 0,
                confirm: 0,
                pressure: 0,
                minute: 0,
                victims: 0,
            },
        }
    }

    fn rested(&self, key: BufKey, c: &Cfg) -> bool {
        self.moved
            .get(&key)
            .is_none_or(|&at| self.pass.saturating_sub(at) >= c.rest)
    }

    fn settled(&self, key: BufKey, c: &Cfg) -> bool {
        self.seen
            .get(&key)
            .is_some_and(|&at| self.pass.saturating_sub(at) >= c.dwell)
    }

    /// One pass. `slack` is what the cap leaves free of the card's bytes (bytes a promotion may take without a copy leaving;
    /// see [`slack_of`]), `pressure` that the card is under pressure (over its line, the textures short of room): nothing is put
    /// on the card.
    pub(crate) fn step(
        &mut self,
        items: &[Item],
        slack: u64,
        pressure: bool,
        m: &Model,
        c: &Cfg,
    ) -> Vec<Move> {
        self.pass += 1;
        let pass = self.pass;
        for it in items {
            self.seen.entry(it.key).or_insert(pass);
        }
        // Forget what is gone.
        if pass.is_multiple_of(64) {
            let alive: std::collections::BTreeSet<BufKey> = items.iter().map(|i| i.key).collect();
            self.seen.retain(|k, _| alive.contains(k));
            self.moved.retain(|k, at| {
                alive.contains(k) && pass.saturating_sub(*at) < c.rest.saturating_add(c.minute)
            });
            self.streak.retain(|k, _| alive.contains(k));
        }
        self.recent.retain(|&at| pass.saturating_sub(at) < c.minute);
        if !c.swaps() {
            return Vec::new();
        }

        let mut candidates: Vec<(&Item, f64)> = items
            .iter()
            .filter(|i| !i.on_card && i.movable && (c.uav_candidates || !i.uav))
            .map(|i| (i, i.score(m)))
            .filter(|(_, s)| *s >= c.min_score)
            .collect();
        if candidates.is_empty() {
            self.streak.clear();
            return Vec::new();
        }
        if pressure {
            // (Once a pass: the line says how many passes were held, not how many candidates.)
            self.held.pressure += 1;
            self.streak.clear();
            return Vec::new();
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.key.cmp(&b.0.key)));
        // Victims, the cheapest to lose first (a copy with no binds is first). A copy of a buffer made with unordered access is
        // never one: nothing says no shader will write it.
        let mut victims: Vec<(&Item, f64)> = items
            .iter()
            .filter(|i| {
                i.on_card && i.movable && !i.uav && self.rested(i.key, c) && self.settled(i.key, c)
            })
            .map(|i| (i, i.score(m)))
            .collect();
        victims.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.key.cmp(&b.0.key)));
        let mut taken: std::collections::BTreeSet<BufKey> = std::collections::BTreeSet::new();
        let mut slack = slack;
        let mut fill_left = c.fill_bytes;
        let mut swaps = 0usize;
        // The least bytes a swap failed to find victims for in this pass: a candidate that needs as many cannot find them either.
        let mut failed_need: Option<u64> = None;
        let mut out: Vec<Move> = Vec::new();
        let mut kept_streak: BTreeMap<BufKey, u32> = BTreeMap::new();
        for (cand, cscore) in candidates {
            let is_fill = cand.bytes <= slack;
            let blocked = if is_fill {
                cand.bytes > fill_left
            } else {
                swaps >= c.pairs
            };
            if blocked {
                // (Those not looked at keep their streak: they were better, and are not worse for waiting.)
                if let Some(&s) = self.streak.get(&cand.key) {
                    kept_streak.insert(cand.key, s);
                }
                continue;
            }
            if !self.settled(cand.key, c) || !self.rested(cand.key, c) {
                continue;
            }
            // The victims that pay for it: the cheapest not taken yet, until the bytes are there (what the cap leaves free
            // counts), and none of them dearer than the candidate by the margin.
            let mut need = cand.bytes.saturating_sub(slack);
            let mut pay: Vec<(&Item, f64)> = Vec::new();
            let mut worst = 0.0f64;
            if need > 0 {
                if failed_need.is_some_and(|f| need >= f) {
                    self.held.victims += 1;
                    self.streak.remove(&cand.key);
                    continue;
                }
                let asked = need;
                for &(v, vs) in victims.iter().filter(|(v, _)| !taken.contains(&v.key)) {
                    if need == 0 {
                        break;
                    }
                    pay.push((v, vs));
                    worst = worst.max(vs);
                    need = need.saturating_sub(v.bytes);
                }
                if need > 0 {
                    self.held.victims += 1;
                    self.streak.remove(&cand.key);
                    failed_need = Some(failed_need.map_or(asked, |f| f.min(asked)));
                    continue;
                }
            }
            let lost: f64 = pay.iter().map(|(v, vs)| vs * (v.bytes as f64 / MIB)).sum();
            let gain_ms = cscore * (cand.bytes as f64 / MIB) - lost;
            let better = cscore >= worst * c.margin && gain_ms >= c.min_gain_ms;
            if !better {
                self.held.margin += 1;
                self.streak.remove(&cand.key);
                continue;
            }
            let streak = self.streak.get(&cand.key).copied().unwrap_or(0) + 1;
            if streak < c.confirm {
                self.held.confirm += 1;
                kept_streak.insert(cand.key, streak);
                continue;
            }
            if !is_fill && self.recent.len() as u32 >= c.per_minute {
                self.held.minute += 1;
                kept_streak.insert(cand.key, streak);
                continue;
            }
            // Go. (The cap's free room is spent first, then the victims'.)
            for (v, _) in &pay {
                taken.insert(v.key);
                self.moved.insert(v.key, pass);
            }
            let promote = cand.id;
            self.moved.insert(cand.key, pass);
            if is_fill {
                slack -= cand.bytes;
                fill_left -= cand.bytes;
                out.push(Move::Fill { promote });
            } else {
                slack = slack.saturating_sub(cand.bytes.min(slack));
                swaps += 1;
                self.recent.push(pass);
                out.push(Move::Swap {
                    promote,
                    demote: pay.iter().map(|(v, _)| v.id).collect(),
                });
            }
        }
        self.streak = kept_streak;
        out
    }
}

/// Counters of the swaps at run time: promoted (copies, bytes), demoted (copies, bytes), failed or lost a race.
pub(crate) static MOVES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) const PROMOTED: usize = 0;
pub(crate) const PROMOTED_BYTES: usize = 1;
pub(crate) const DEMOTED: usize = 2;
pub(crate) const DEMOTED_BYTES: usize = 3;
pub(crate) const LOST: usize = 4;
pub(crate) const FAILED: usize = 5;

pub(crate) fn count(which: usize, n: u64) {
    MOVES[which].fetch_add(n, Relaxed);
}

/// What the card holds, by class and where (on the card / in the PC's memory): copies and bytes, as the pass counted them.
pub(crate) type Table = [[[u64; 2]; CLASSES]; 2];

/// The text of the line every ~5 s: the copies and MB on and off the card by class, the choices at creation, the swaps a
/// second since the last line.
pub(crate) struct Lines {
    last_ms: u64,
    last_moves: [u64; 6],
}

pub(crate) static LINES: Mutex<Lines> = Mutex::new(Lines {
    last_ms: 0,
    last_moves: [0; 6],
});

fn class_row(t: &Table, side: usize) -> String {
    [
        Class::WriteBig,
        Class::WriteSmall,
        Class::ReadSmall,
        Class::ReadBig,
    ]
    .iter()
    .map(|c| {
        format!(
            "{} {} ({} MB)",
            c.name(),
            t[side][*c as usize][0],
            t[side][*c as usize][1] >> 20
        )
    })
    .collect::<Vec<_>>()
    .join(", ")
}

/// The line, from the table the caller counted (`None` with the switch off).
pub(crate) fn line(t: &Table, held: &Held, now_ms: u64) -> Option<String> {
    let mut lines = LINES.lock().unwrap_or_else(|e| e.into_inner());
    let moves: [u64; 6] = std::array::from_fn(|i| MOVES[i].load(Relaxed));
    let secs = (now_ms.saturating_sub(lines.last_ms) as f64 / 1000.0).max(0.001);
    let rate = |i: usize| moves[i].saturating_sub(lines.last_moves[i]) as f64 / secs;
    let (pro, dem) = (rate(PROMOTED), rate(DEMOTED));
    lines.last_ms = now_ms;
    lines.last_moves = moves;
    let made = |t: &[[AtomicU64; 2]; CLASSES]| {
        [
            Class::WriteBig,
            Class::WriteSmall,
            Class::ReadSmall,
            Class::ReadBig,
        ]
        .iter()
        .map(|c| {
            format!(
                "{} {} ({} MB)",
                c.name(),
                t[*c as usize][0].load(Relaxed),
                t[*c as usize][1].load(Relaxed) >> 20
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
    };
    Some(format!(
        "place score (VICTORY_PLACE_SCORE=1): on the card: {}; in the PC's memory: {}; at creation admitted {}; kept for better ones {}; \
         swaps since the start: {} promoted ({} MB), {} demoted ({} MB), {} lost a race, {} failed; a second: {:.2} promotions, {:.2} demotions; \
         held back: margin {}, confirm {}, pressure {}, minute {}, no victims {}; reserve for the plan's members {}",
        class_row(t, 0),
        class_row(t, 1),
        made(&MADE),
        made(&AWAY),
        moves[PROMOTED],
        moves[PROMOTED_BYTES] >> 20,
        moves[DEMOTED],
        moves[DEMOTED_BYTES] >> 20,
        moves[LOST],
        moves[FAILED],
        pro,
        dem,
        held.margin,
        held.confirm,
        held.pressure,
        held.minute,
        held.victims,
        match ENDED_WAITING.load(Relaxed) {
            u64::MAX => "still kept".to_string(),
            waiting => format!("ended with {} MB of them still waiting", waiting >> 20),
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: u64 = 1 << 10;
    const M: u64 = 1 << 20;

    fn f(size: u64, uav: bool) -> Feat {
        Feat { size, uav }
    }

    #[test]
    fn the_defaults_put_writable_first_then_small_reads_then_big_reads() {
        let m = Model::default();
        let wbig = prior_score(f(8 * M, true), &m);
        let wsmall = prior_score(f(64 * K, true), &m);
        let rsmall = prior_score(f(64 * K, false), &m);
        let rbig = prior_score(f(8 * M, false), &m);
        // A MB of writable buffer saves the lane ~20 times what a MB of small read table does (1.5 ms a MB of looked-at
        // writes at a tenth of the bytes against 0.4 of 0.178 ms a MB bound at a tenth).
        assert!(wbig > 10.0 * rsmall, "{wbig} {rsmall}");
        assert!(wsmall > 10.0 * rsmall);
        assert!(rsmall > rbig * 3.0, "{rsmall} {rbig}");
        // Size hardly matters within a class (what the prior counts scales with the bytes; only the share of them read differs).
        assert!((wbig - wsmall).abs() < wbig * 0.1);
        // The numbers are what the HP rows say: 52 MB a frame looked at cost about 80 ms of lane.
        let r = Rates {
            declared: 52.0,
            ..Rates::default()
        };
        let host_cost = m.look_ms * r.declared;
        assert!((70.0..90.0).contains(&host_cost), "{host_cost}");
    }

    #[test]
    fn a_copy_the_cpu_rewrites_and_nothing_reads_is_worth_less_on_the_host() {
        let m = Model::default();
        let busy = Rates {
            bound: 0.0,
            declared: 0.0,
            uploaded: 1.0,
        };
        assert!(saving_ms(&busy, &m) < 0.0);
        let read = Rates {
            bound: 1.0,
            declared: 0.0,
            uploaded: 0.0,
        };
        assert!(saving_ms(&read, &m) > 0.0);
        // Fetching back what shaders wrote is far under what looking at it costs.
        let written = Rates {
            bound: 0.0,
            declared: 1.0,
            uploaded: 0.0,
        };
        assert!(saving_ms(&written, &m) > 1.0);
    }

    #[test]
    fn the_model_reads_the_environment_and_a_bad_number_is_the_default() {
        let table = |name: &str| match name {
            "VICTORY_PLACE_SCORE_LOOK_MS" => Some("2.5".to_string()),
            "VICTORY_PLACE_SCORE_WRITE_FRAC" => Some("7".to_string()),
            "VICTORY_PLACE_SCORE_READ_MS" => Some("nan".to_string()),
            "VICTORY_PLACE_SCORE_SMALL_KB" => Some("1".to_string()),
            "VICTORY_PLACE_SCORE_SEND_MS" => Some("-3".to_string()),
            _ => None,
        };
        let m = Model::from(&table);
        assert_eq!(m.look_ms, 2.5);
        // Past 1 is 1; not a number is the default; a negative is the default; the small size is 64 KiB at the least.
        assert_eq!(m.write_frac, 1.0);
        assert_eq!(m.read_ms, Model::default().read_ms);
        assert_eq!(m.send_ms, Model::default().send_ms);
        assert_eq!(m.small_bytes, 64 * K);
        assert_eq!(Model::from(&|_| None), Model::default());
    }

    #[test]
    fn the_rank_orders_by_score_then_size_then_address() {
        let a = Rank::new(0.5, 4 * M, 100);
        assert!(Rank::new(0.6, 64 * K, 900) > a);
        assert!(Rank::new(0.5, 8 * M, 900) > a);
        assert!(Rank::new(0.5, 4 * M, 50) > a);
        assert!(Rank::new(0.5, 4 * M, 200) < a);
        // Negative scores and zero sort under positive ones, and in order.
        assert!(Rank::new(-1.0, 4 * M, 1) < Rank::new(-0.5, 4 * M, 1));
        assert!(Rank::new(-0.5, 4 * M, 1) < Rank::new(0.0, 4 * M, 1));
        assert!(Rank::new(0.0, 4 * M, 1) < Rank::new(0.001, 4 * M, 1));
        // Not a number is 0.
        assert_eq!(Rank::new(f64::NAN, M, 1), Rank::new(0.0, M, 1));
        assert!(Rank::FLOOR <= Rank::new(-5.0, 0, u64::MAX));
    }

    fn book_of(list: &[(u64, u64, bool)]) -> Book {
        let mut b = Book::new();
        for (i, &(start, size, uav)) in list.iter().enumerate() {
            b.add((start, i), f(size, uav));
        }
        b
    }

    #[test]
    fn the_plan_does_not_depend_on_the_order_the_buffers_were_registered_in() {
        // The HP rows' two orders: many small read tables first (the order the title wrote them), or the big ones first.
        let mut list: Vec<(u64, u64, bool)> = Vec::new();
        for i in 0..4000u64 {
            list.push((0x1000_0000 + i * 0x10000, 64 * K, false));
        }
        for i in 0..40u64 {
            list.push((0x9000_0000 + i * 0x1000000, 8 * M, true));
        }
        let m = Model::default();
        let a = book_of(&list).plan(512 * M, 1 * M, 64 * K, &m);
        let mut rev = list.clone();
        rev.reverse();
        // (The resource number of an entry is its place in the list: the keys differ, the plan must not.)
        let b = book_of(&rev).plan(512 * M, 1 * M, 64 * K, &m);
        assert_eq!(a.edge, b.edge);
        assert_eq!((a.members, a.bytes), (b.members, b.bytes));
        // All 40 writable ones (320 MB) are in; the rest of the cap goes to small tables.
        assert!(a.bytes <= 768 * M);
        assert!(a.members >= 40 + (192 * M / (64 * K)) - 4, "{}", a.members);
    }

    #[test]
    fn a_small_read_table_asked_first_does_not_take_what_a_writable_buffer_will_need() {
        let mut list: Vec<(u64, u64, bool)> = Vec::new();
        for i in 0..4000u64 {
            list.push((0x1000_0000 + i * 0x10000, 64 * K, false));
        }
        for i in 0..40u64 {
            list.push((0x9000_0000 + i * 0x1000000, 8 * M, true));
        }
        let m = Model::default();
        let plan = book_of(&list).plan(512 * M, 1 * M, 64 * K, &m);
        // The tables are asked for first; the cap is 512 MB and the writable buffers (320 MB, none carded yet) are waiting.
        let table = Rank::new(prior_score(f(64 * K, false), &m), 64 * K, 0x1000_0000);
        let writable = Rank::new(prior_score(f(8 * M, true), &m), 8 * M, 0x9000_0000);
        assert!(writable > table);
        assert_eq!(plan.waiting, plan.bytes);
        // With nothing held a table is in the plan, and admitted: the plan holds 192 MB of them.
        assert_eq!(
            verdict(table, 64 * K, 0, 512 * M, &plan, 100),
            Verdict::Admit
        );
        // A table registered after the plan's last member ranks under its edge: it is not in the plan, and while members wait
        // for their copies it is reserved their room.
        let beyond = Rank::new(
            prior_score(f(64 * K, false), &m),
            64 * K,
            0x1000_0000 + 4000 * 0x10000,
        );
        assert!(beyond < plan.edge);
        assert_eq!(
            verdict(beyond, 64 * K, 192 * M, 512 * M, &plan, 100),
            Verdict::Reserved
        );
        // The writable ones are always admitted by rank.
        assert_eq!(
            verdict(writable, 8 * M, 500 * M, 512 * M, &plan, 100),
            Verdict::Admit
        );
        // With a reserve of 0 % the plan's members keep nothing: first come, first served as before.
        assert_eq!(
            verdict(Rank::new(-1.0, 1, 1), 64 * K, 192 * M, 512 * M, &plan, 0),
            Verdict::Admit
        );
    }

    #[test]
    fn a_plan_that_holds_everything_has_the_floor_as_its_edge() {
        let m = Model::default();
        let plan = book_of(&[(0x1000, 128 * K, false), (0x2000_0000, 2 * M, true)]).plan(
            512 * M,
            M,
            64 * K,
            &m,
        );
        assert_eq!(plan.edge, Rank::FLOOR);
        assert_eq!(plan.members, 2);
        assert_eq!(
            verdict(Rank::new(-9.0, 1, 1), 64 * K, 511 * M, 512 * M, &plan, 100),
            Verdict::Admit
        );
    }

    #[test]
    fn the_plan_counts_what_has_no_copy_yet_and_the_least_size() {
        let m = Model::default();
        let mut b = book_of(&[
            (0x1000, 128 * K, true),
            (0x2000_0000, 2 * M, true),
            (0x3000_0000, 32 * K, true),
        ]);
        // 32 KiB is under the least size: not a candidate.
        let p = b.plan(512 * M, M, 64 * K, &m);
        assert_eq!((p.members, p.waiting), (2, 128 * K + 2 * M));
        b.carded((0x2000_0000, 1));
        let p = b.plan(512 * M, M, 64 * K, &m);
        assert_eq!(p.waiting, 128 * K);
        b.remove((0x1000, 0));
        assert_eq!(b.plan(512 * M, M, 64 * K, &m).members, 1);
    }

    fn item(id: u64, mib: u64, us: f64, on_card: bool) -> Item {
        Item {
            id,
            key: (id, 0),
            bytes: mib * M,
            us,
            on_card,
            movable: true,
            uav: false,
        }
    }

    /// What the shadow code does with a swap: the copies change places, and both get a number no copy had (the buffers keep
    /// their keys).
    fn apply(items: &mut [Item], promote: u64, demote: &[u64]) {
        for it in items.iter_mut() {
            if it.id == promote {
                it.on_card = true;
                it.id += 10_000;
            } else if demote.contains(&it.id) {
                it.on_card = false;
                it.id += 10_000;
            }
        }
    }

    fn quick() -> Cfg {
        Cfg {
            confirm: 3,
            dwell: 2,
            rest: 10,
            minute: 20,
            per_minute: 100,
            ..Cfg::default()
        }
    }

    /// A world: 10 copies of 4 MiB on the card (score 5 us a frame each, little), and 3 off it, two of them hot.
    fn world(hot: f64) -> Vec<Item> {
        let mut v: Vec<Item> = (0..10).map(|i| item(i, 4, 50.0, true)).collect();
        v.push(item(100, 4, hot, false));
        v.push(item(101, 4, hot * 2.0, false));
        v.push(item(102, 4, 10.0, false));
        v
    }

    #[test]
    fn a_hotter_copy_replaces_the_coldest_after_the_dwell_and_the_confirmation_not_before() {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        let items = world(8000.0);
        // Passes 1 and 2: the copies are new (dwell 2): nothing moves.
        assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        // Then three passes of confirmation (the first moves nothing).
        let mut got = Vec::new();
        for _ in 0..4 {
            got.extend(mach.step(&items, 0, false, &m, &c));
        }
        assert!(!got.is_empty());
        // The hottest candidate (101) goes first, paid for by one 4 MiB victim.
        match &got[0] {
            Move::Swap { promote, demote } => {
                assert_eq!(*promote, 101);
                assert_eq!(demote.len(), 1);
                assert!(*demote.first().unwrap() < 10);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_candidate_that_is_not_better_by_the_margin_never_moves() {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        // 50 us on the card against 60 us off it: the margin is 1.5.
        let mut items: Vec<Item> = (0..4).map(|i| item(i, 4, 50.0, true)).collect();
        items.push(item(9, 4, 60.0, false));
        for _ in 0..50 {
            assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        }
        assert!(mach.held.margin > 0);
    }

    #[test]
    fn there_is_no_thrash_a_pair_rests_and_two_equal_copies_do_not_swap_back_and_forth() {
        let (m, c) = (
            Model::default(),
            Cfg {
                rest: 60,
                ..quick()
            },
        );
        let mut mach = Machine::new();
        // Two copies, one on the card (50 us) and one off it (9000 us): the swap is made once.
        let mut items = vec![item(1, 4, 50.0, true), item(2, 4, 9000.0, false)];
        let mut swaps = 0;
        for _ in 0..40 {
            for mv in mach.step(&items, 0, false, &m, &c) {
                swaps += 1;
                if let Move::Swap { promote, demote } = mv {
                    apply(&mut items, promote, &demote);
                }
            }
        }
        assert_eq!(swaps, 1);
        // Now the heat flips: the demoted copy is hot, the promoted one cold. They rest for `rest` passes: no swap back until then.
        items[0].us = 9000.0;
        items[1].us = 50.0;
        let mut back_at = None;
        for pass in 0..200 {
            if !mach.step(&items, 0, false, &m, &c).is_empty() {
                back_at = Some(pass);
                break;
            }
        }
        // (It was resting for 60 passes from its move, less the 40 that went.)
        assert!(back_at.is_some_and(|p| p >= 19), "{back_at:?}");
    }

    #[test]
    fn the_bytes_put_on_the_card_are_never_more_than_the_bytes_taken_off_plus_the_slack() {
        let (m, c) = (
            Model::default(),
            Cfg {
                pairs: 8,
                rest: 1000,
                ..quick()
            },
        );
        for slack0 in [0, 3 * M, 4 * M, 9 * M] {
            let mut mach = Machine::new();
            let mut items: Vec<Item> = (0..6).map(|i| item(i, 2, 40.0, true)).collect();
            for i in 0..5 {
                items.push(item(10 + i, 3, 8000.0 + i as f64, false));
            }
            let card_bytes = |items: &[Item]| {
                items
                    .iter()
                    .filter(|i| i.on_card)
                    .map(|i| i.bytes)
                    .sum::<u64>()
            };
            let before = card_bytes(&items);
            let mut slack = slack0;
            let mut moved = 0;
            for _ in 0..40 {
                for mv in mach.step(&items, slack, false, &m, &c) {
                    moved += 1;
                    let by =
                        |items: &[Item], id: u64| items.iter().find(|i| i.id == id).unwrap().bytes;
                    match mv {
                        Move::Swap { promote, demote } => {
                            let off: u64 = demote.iter().map(|d| by(&items, *d)).sum();
                            let on = by(&items, promote);
                            assert!(on <= off + slack, "slack {slack}: on {on} off {off}");
                            slack = (slack + off).saturating_sub(on);
                            apply(&mut items, promote, &demote);
                        }
                        Move::Fill { promote } => {
                            let on = by(&items, promote);
                            assert!(on <= slack, "slack {slack}: on {on}");
                            slack -= on;
                            apply(&mut items, promote, &[]);
                        }
                    }
                }
            }
            assert!(moved > 0);
            // The card's bytes did not grow by more than the slack the cap left.
            assert!(card_bytes(&items) <= before + slack0, "slack {slack0}");
        }
    }

    #[test]
    fn under_pressure_nothing_is_put_on_the_card() {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        let items = world(9000.0);
        for _ in 0..30 {
            assert!(mach.step(&items, 100 * M, true, &m, &c).is_empty());
        }
        assert!(mach.held.pressure > 0);
    }

    #[test]
    fn a_copy_shaders_write_is_never_a_victim_nor_a_candidate() {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        let mut items = world(9000.0);
        // Every copy on the card is written (pinned): no victims to pay for the hot ones.
        for it in items.iter_mut().filter(|i| i.on_card) {
            it.movable = false;
        }
        for _ in 0..30 {
            assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        }
        assert!(mach.held.victims > 0);
        // A written candidate is not one either.
        let mut items = world(9000.0);
        for it in items.iter_mut().filter(|i| !i.on_card) {
            it.movable = false;
        }
        for _ in 0..30 {
            assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        }
    }

    #[test]
    fn room_the_cap_leaves_free_is_filled_without_a_victim_and_only_up_to_that_room() {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        let items = world(9000.0);
        let mut fills = Vec::new();
        let mut slack = 4 * M;
        for _ in 0..30 {
            for mv in mach.step(&items, slack, false, &m, &c) {
                if let Move::Fill { promote } = mv {
                    fills.push(promote);
                    slack = 0;
                }
            }
        }
        // Exactly one 4 MiB copy fits the 4 MiB of room, the hottest.
        assert_eq!(fills, vec![101]);
    }

    #[test]
    fn a_candidate_must_stay_better_for_the_whole_confirmation() {
        let (m, c) = (
            Model::default(),
            Cfg {
                confirm: 5,
                ..quick()
            },
        );
        let mut mach = Machine::new();
        let hot = world(9000.0);
        let cold = world(20.0);
        let mut seq = vec![];
        // Four passes hot, one cold (the streak starts again), then hot for good.
        for _ in 0..6 {
            seq.push(&cold);
        }
        for _ in 0..4 {
            seq.push(&hot);
        }
        seq.push(&cold);
        let mut moved_at = None;
        for (i, w) in seq.iter().enumerate() {
            if !mach.step(w, 0, false, &m, &c).is_empty() {
                moved_at = Some(i);
            }
        }
        assert_eq!(
            moved_at, None,
            "a streak broken by a cold pass must not count"
        );
        let mut n = 0;
        while mach.step(&hot, 0, false, &m, &c).is_empty() {
            n += 1;
            assert!(n < 20);
        }
        assert!(n >= 4, "five passes in a row are needed, got {}", n + 1);
    }

    #[test]
    fn at_most_the_pairs_and_the_minute_allow() {
        let (m, c) = (
            Model::default(),
            Cfg {
                pairs: 1,
                per_minute: 2,
                ..quick()
            },
        );
        let mut mach = Machine::new();
        let mut items: Vec<Item> = (0..30).map(|i| item(i, 1, 10.0, true)).collect();
        for i in 0..30 {
            items.push(item(100 + i, 1, 9000.0, false));
        }
        let mut total = 0;
        for _ in 0..12 {
            let moves = mach.step(&items, 0, false, &m, &c);
            assert!(moves.len() <= 1);
            total += moves.len();
        }
        assert_eq!(total, 2, "the minute's allowance is 2");
        assert!(mach.held.minute > 0);
    }

    #[test]
    fn the_reserve_lasts_while_things_are_still_being_noted_and_ends_after_the_quiet() {
        assert!(reserve_active(5_000, 5_000, 120));
        assert!(reserve_active(5_000, 124_999, 120));
        assert!(!reserve_active(5_000, 125_000, 120));
        // A clock that went back is the start of it.
        assert!(reserve_active(9_000, 1_000, 120));
        assert!(!reserve_active(0, 0, 0));
    }

    #[test]
    fn a_copy_made_with_unordered_access_is_never_a_victim_and_not_a_candidate_unless_asked() {
        let (m, c) = (Model::default(), quick());
        // Every copy on the card is idle and writable-class; a hot read table waits off the card.
        let mut items = world(9000.0);
        for it in items.iter_mut().filter(|i| i.on_card) {
            it.uav = true;
        }
        let mut mach = Machine::new();
        for _ in 0..40 {
            assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        }
        assert!(mach.held.victims > 0);
        // A writable-class copy off the card is not put on it by a pass, unless the switch says so.
        let mut items = world(9000.0);
        for it in items.iter_mut().filter(|i| !i.on_card) {
            it.uav = true;
        }
        let mut mach = Machine::new();
        for _ in 0..40 {
            assert!(mach.step(&items, 0, false, &m, &c).is_empty());
        }
        let allowed = Cfg {
            uav_candidates: true,
            ..quick()
        };
        let mut mach = Machine::new();
        let got: Vec<Move> = (0..40)
            .flat_map(|_| mach.step(&items, 0, false, &m, &allowed))
            .collect();
        assert!(!got.is_empty());
    }

    #[test]
    fn pairs_or_per_minute_at_zero_move_nothing_and_say_so() {
        let table = |name: &str| match name {
            "VICTORY_PLACE_SCORE_PAIRS" => Some("0".to_string()),
            _ => None,
        };
        let c = Cfg::from(&table);
        assert_eq!(c.pairs, 0);
        assert!(!c.swaps());
        let table = |name: &str| match name {
            "VICTORY_PLACE_SCORE_PER_MIN" => Some("0".to_string()),
            _ => None,
        };
        assert!(!Cfg::from(&table).swaps());
        assert!(Cfg::default().swaps());
        let (m, c) = (
            Model::default(),
            Cfg {
                pairs: 0,
                ..quick()
            },
        );
        let mut mach = Machine::new();
        let items = world(9000.0);
        for _ in 0..40 {
            assert!(mach.step(&items, 100 * M, false, &m, &c).is_empty());
        }
    }

    #[test]
    fn fills_into_free_room_do_not_use_the_minutes_swaps_and_are_bounded_by_bytes() {
        let (m, c) = (
            Model::default(),
            Cfg {
                per_minute: 1,
                pairs: 1,
                fill_bytes: 8 * M,
                ..quick()
            },
        );
        let mut mach = Machine::new();
        let mut items: Vec<Item> = (0..20).map(|i| item(100 + i, 1, 9000.0, false)).collect();
        let mut slack = 100 * M;
        let mut per_pass = Vec::new();
        for _ in 0..30 {
            let mut bytes = 0;
            for mv in mach.step(&items, slack, false, &m, &c) {
                match mv {
                    Move::Fill { promote } => {
                        bytes += M;
                        slack -= M;
                        apply(&mut items, promote, &[]);
                    }
                    Move::Swap { .. } => panic!("a swap with free room"),
                }
            }
            per_pass.push(bytes);
        }
        // Never over the pass's bytes, and all 20 copies (20 MiB) come, many more than the one swap a minute.
        assert!(per_pass.iter().all(|&b| b <= 8 * M), "{per_pass:?}");
        assert_eq!(per_pass.iter().sum::<u64>(), 20 * M);
    }

    #[test]
    fn the_cap_is_counted_one_way_and_the_reserve_comes_off_the_free_room() {
        // 512 MB cap, 400 MB first come, 60 MB promoted: 52 MB are free, less what the reserve keeps.
        assert_eq!(held_of(400 * M, 60 * M), 460 * M);
        assert_eq!(slack_of(512 * M, 400 * M, 60 * M, 0), 52 * M);
        assert_eq!(slack_of(512 * M, 400 * M, 60 * M, 40 * M), 12 * M);
        assert_eq!(slack_of(512 * M, 400 * M, 60 * M, 80 * M), 0);
        assert_eq!(slack_of(512 * M, 600 * M, 0, 0), 0);
        // Creation sees the same bytes as the swaps: a promotion does not leave the creation check a room the swaps took.
        let (card, promoted) = (300 * M, 100 * M);
        let m = Model::default();
        let plan = Plan {
            edge: Rank::new(prior_score(f(8 * M, true), &m), 8 * M, 0),
            waiting: 0,
            bytes: 0,
            members: 0,
        };
        let outside = Rank::new(-1.0, 1, 1);
        assert_eq!(
            verdict(
                outside,
                64 * K,
                held_of(card, promoted),
                512 * M,
                &plan,
                100
            ),
            Verdict::Admit
        );
        assert_eq!(
            verdict(
                outside,
                120 * M,
                held_of(card, promoted),
                512 * M,
                &plan,
                100
            ),
            Verdict::Reserved
        );
        assert_eq!(
            verdict(outside, 120 * M, held_of(card, 0), 512 * M, &plan, 100),
            Verdict::Admit
        );
    }

    #[test]
    fn a_pass_under_pressure_with_candidates_counts_once() {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        let items = world(9000.0);
        for _ in 0..10 {
            assert!(mach.step(&items, 100 * M, true, &m, &c).is_empty());
        }
        assert_eq!(mach.held.pressure, 10);
    }

    #[test]
    fn a_candidate_that_needs_more_than_the_victims_left_stops_the_search_for_the_rest_of_the_pass()
    {
        let (m, c) = (Model::default(), quick());
        let mut mach = Machine::new();
        // One 2 MiB victim; candidates of 4 MiB (cannot be paid for) and a 2 MiB one (can).
        let items = vec![
            item(1, 2, 10.0, true),
            item(10, 4, 9000.0, false),
            item(11, 4, 8000.0, false),
            item(12, 2, 7000.0, false),
        ];
        let mut got = Vec::new();
        for _ in 0..10 {
            got.extend(mach.step(&items, 0, false, &m, &c));
        }
        assert!(
            matches!(got.first(), Some(Move::Swap { promote: 12, .. })),
            "{got:?}"
        );
        assert!(mach.held.victims >= 2);
    }

    #[test]
    fn the_cfg_reads_the_environment() {
        let table = |name: &str| match name {
            "VICTORY_PLACE_SCORE_MARGIN" => Some("0.2".to_string()),
            "VICTORY_PLACE_SCORE_CONFIRM" => Some("0".to_string()),
            "VICTORY_PLACE_SCORE_PAIRS" => Some("5".to_string()),
            "VICTORY_PLACE_SCORE_REST" => Some("x".to_string()),
            _ => None,
        };
        let c = Cfg::from(&table);
        assert_eq!(c.margin, 1.0);
        assert_eq!(c.confirm, 1);
        assert_eq!(c.pairs, 5);
        assert_eq!(c.rest, Cfg::default().rest);
        assert_eq!(Cfg::from(&|_| None), Cfg::default());
    }

    #[test]
    fn the_classes_split_by_unordered_access_and_size() {
        let m = Model::default();
        assert_eq!(Class::of(f(8 * M, true), &m), Class::WriteBig);
        assert_eq!(Class::of(f(64 * K, true), &m), Class::WriteSmall);
        assert_eq!(Class::of(f(64 * K, false), &m), Class::ReadSmall);
        assert_eq!(Class::of(f(256 * K, false), &m), Class::ReadSmall);
        assert_eq!(Class::of(f(512 * K, false), &m), Class::ReadBig);
        assert_eq!(Class::of(f(8 * M, false), &m), Class::ReadBig);
    }

    #[test]
    fn the_line_says_the_counts_and_the_rates() {
        let mut t: Table = [[[0; 2]; CLASSES]; 2];
        t[0][Class::WriteBig as usize] = [41, 595 * M];
        t[1][Class::WriteSmall as usize] = [130, 9 * M];
        let text = line(&t, &Held::default(), 5000).unwrap();
        assert!(text.contains("writable big 41 (595 MB)"), "{text}");
        assert!(
            text.contains("in the PC's memory: writable big 0 (0 MB), writable small 130 (9 MB)"),
            "{text}"
        );
        assert!(text.contains("a second:"));
    }
}

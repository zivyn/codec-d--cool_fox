//! The census of a pipelined lane (`VICTORY_PIPE=census`, E0 of PIPE1-LANE: diagnostics only, nothing about the lane's
//! behaviour changes).
//!
//! The lane does one submission at a time: for the submission N+1 it prepares (gathers what to ask, asks the write watch,
//! looks at the title bytes under flights' writes, walks the refreshes: *P*) and then executes it (steps, the card's
//! copies, the send: *X*). A pipelined lane would prepare N+1 while N is executed. That is only right for what N+1's
//! preparing reads and decides if none of it depends on what N writes (its steps' writes into title memory, the copies it
//! refreshes, declares written or places on, the title memory its shaders declare written, which its flight lands later),
//! and only worth it if N+1 is in the line, translated, early enough in N's executing to be worked on beside it.
//!
//! This counts both, for pairs of consecutive submissions of the lane (sampled: one in `VICTORY_PIPE_SAMPLE`, 8 if unset;
//! the pair is the one that is the *foot* of the footprint, N, and the one after it, the *eval*, N+1; with 1 every
//! submission is both):
//!
//! - **the footprint of N**, when its executing begins: [`front2::Held`] of its lists (the rule stage A's second thread
//!   used: the copies a step declares written or places on, the grains it refreshes, the grains of title memory it writes,
//!   a step that may write anywhere), and, when it is sent, the title memory its shaders and read-backs declare written
//!   (what its flight will land);
//! - **what N+1's preparing reads**, when its preparing ends: the spans its refresh walk covers
//!   ([`prefetch::spans_of`], as `refresh_front` makes them), the per-copy span its asking covers (the hull of those, for
//!   the copies asked ahead) and the title bytes under flights' writes it found ([`stale_of`], the real ones). Each is put
//!   in the first kind of conflict with N's footprint that holds, or none (independent): by span count and by bytes (the
//!   cost of a walk is not known per span, so both are said, and the share is a range);
//! - **the times of N+1's preparing**: wall and the lane thread's cycles between the marks of `submit` (gather, ask,
//!   stale, walk; the plan is said apart), each stage weighted by the independent share of what it reads (the gather reads
//!   no title memory: all of it is independent);
//! - **the availability**: during N's executing the line is looked at (at its start, after its steps, at its card copies,
//!   at the heaps, at its end; nothing taken or marked, `queue::census_look`): the first time N+1 was seen in the line and
//!   translated, the share of N's executing that came after it. The line is looked at, not its time stamped, so this is a
//!   floor (N+1 may have been there before the look).
//!
//! The product of the two (per pair: independent wall times availability, summed, over the wall of the preparing) is what
//! PIPE1-LANE's kill rule reads: **below 0.35, option E stops**.
//!
//! Left out on purpose, said in the line: what N's take reads from copies that older refreshes made dirty (the rule of
//! `front2` treats it as safe), the plan (apart), the flights' landing order, the guards and the pools' own CPU (the cycles
//! are the lane thread's).

use super::*;

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Marks of a submission's preparing (`submit`), for the wall and cycles of each stage.
pub(super) const PLAN0: usize = 0;
pub(super) const PLAN1: usize = 1;
pub(super) const GATHER: usize = 2;
pub(super) const ASK: usize = 3;
pub(super) const STALE: usize = 4;
pub(super) const WALK: usize = 5;
pub(super) const STEPS: usize = 6;
const MARKS: usize = 7;

/// Kinds of conflict: 0 none, then `front2::WHY_*` (1 a step may write anywhere, 2 the copy is declared written or placed
/// on, 3 N refreshes a grain of the range, 4 N's steps write title memory in a grain of it), 5 N's shaders declare it
/// written (its flight lands it), 6 a flight already in the air writes it.
const K_DECLARED: usize = 5;
const K_AIR: usize = 6;
const KINDS: usize = 7;
const NAMES: [&str; KINDS] = ["none", "a step that may write anywhere", "copy declared or placed on", "grain N refreshes", "title memory N's steps write", "declared by N's shaders", "flights in the air"];

/// What reads are counted: the asking, the title bytes under flights, the refresh walk.
const STAGES: [&str; 3] = ["ask", "stale", "walk"];

/// Whether the census is on (`VICTORY_PIPE` names `census`; read once).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PIPE").is_ok_and(|v| v.split(',').any(|t| t.trim() == "census")))
}

/// One pair in this many is looked at (`VICTORY_PIPE_SAMPLE`, 8 if unset, at least 1).
fn sample() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_PIPE_SAMPLE").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(8).max(1))
}

/// Since the last line: submissions of the lane, nanoseconds the census itself took, pairs with no footprint of the
/// submission before (it was not sampled, or did not end).
static SUBS: AtomicU64 = AtomicU64::new(0);
static COST_NS: AtomicU64 = AtomicU64::new(0);
static NO_PREV: AtomicU64 = AtomicU64::new(0);
/// The number of the submission of the lane that is counted next.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// When the census began and the time-stamp counter then: cycles to milliseconds.
static ANCHOR: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

fn cycles_per_ms() -> f64 {
    let Some(&(began, cycles)) = ANCHOR.get() else {
        return 0.0;
    };
    let ms = began.elapsed().as_secs_f64() * 1e3;
    let got = crate::crit::tsc().saturating_sub(cycles);
    if ms > 100.0 && got > 0 { got as f64 / ms } else { 0.0 }
}

/// What a submission does to title memory and the copies, as far as the next one's preparing must keep clear of it.
struct Foot {
    held: front2::Held,
    /// The title memory its shaders and read-backs declare written, in order and joined: what its flight lands.
    declared: Vec<(usize, usize)>,
}

/// The first kind of conflict (`K_*`, `front2::WHY_*`) between `[from, to)` of the copy at `copy` and the footprint of the
/// submission before, or 0. With `air` the flights already in the air count too (the stale bytes are under them by
/// definition, so they are asked without).
fn kind_of(foot: &Foot, air: Option<&[(usize, usize)]>, copy: usize, from: usize, to: usize) -> usize {
    if let Some(why) = foot.held.why(copy, from, to) {
        return why;
    }
    if touches(&foot.declared, from, to) {
        return K_DECLARED;
    }
    if air.is_some_and(|air| touches(air, from, to)) {
        return K_AIR;
    }
    0
}

/// Spans and bytes by kind of conflict.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Tally {
    n: [u64; KINDS],
    bytes: [u64; KINDS],
}

impl Tally {
    fn add(&mut self, kind: usize, bytes: usize) {
        self.n[kind] += 1;
        self.bytes[kind] += bytes as u64;
    }

    /// The independent share by span count and by bytes: `[lowest, middle, highest]` (1 when there is nothing to read). With
    /// `loose` flights in the air count as independent.
    fn shares(&self, loose: bool) -> [f64; 3] {
        let by = |w: &[u64; KINDS]| {
            let total: u64 = w.iter().sum();
            if total == 0 { 1.0 } else { (w[0] + if loose { w[K_AIR] } else { 0 }) as f64 / total as f64 }
        };
        let (a, b) = (by(&self.n), by(&self.bytes));
        [a.min(b), (a + b) / 2.0, a.max(b)]
    }

    /// The share of what is read that is in `kind` (the mean of the share by count and by bytes).
    fn lost(&self, kind: usize) -> f64 {
        let by = |w: &[u64; KINDS]| {
            let total: u64 = w.iter().sum();
            if total == 0 { 0.0 } else { w[kind] as f64 / total as f64 }
        };
        (by(&self.n) + by(&self.bytes)) / 2.0
    }

    fn merge(&mut self, other: &Tally) {
        for k in 0..KINDS {
            self.n[k] += other.n[k];
            self.bytes[k] += other.bytes[k];
        }
    }
}

/// What the preparing of a submission reads, by kind of conflict: [ask, stale, walk].
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Sets([Tally; 3]);

/// What the preparing reads and its kinds of conflict with the footprint of the submission before: `spans` the refresh
/// walk's spans, `stale` (copy, from, to) the title bytes under flights, `air` what flights in the air write when the
/// preparing began.
fn sets_of(spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)], stale: &[(usize, usize, usize)], foot: &Foot, air: &[(usize, usize)]) -> Sets {
    let mut sets = Sets::default();
    // (The asking is per copy: the span of what it refreshes, if the copy is asked ahead.)
    let mut hulls: std::collections::BTreeMap<usize, (usize, usize)> = std::collections::BTreeMap::new();
    for (shadow, from, to) in spans {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        sets.0[2].add(kind_of(foot, Some(air), copy, *from, *to), to.saturating_sub(*from));
        if shadow.asked_ahead() {
            let hull = hulls.entry(copy).or_insert((*from, *to));
            hull.0 = hull.0.min(*from);
            hull.1 = hull.1.max(*to);
        }
    }
    for (copy, (from, to)) in hulls {
        sets.0[0].add(kind_of(foot, Some(air), copy, from, to), to.saturating_sub(from));
    }
    for &(copy, from, to) in stale {
        sets.0[1].add(kind_of(foot, None, copy, from, to), to.saturating_sub(from));
    }
    sets
}

/// The stages of a preparing (milliseconds, or cycles).
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Stages {
    gather: f64,
    ask: f64,
    stale: f64,
    walk: f64,
}

impl Stages {
    fn total(&self) -> f64 {
        self.gather + self.ask + self.stale + self.walk
    }

    fn add(&mut self, other: &Stages) {
        self.gather += other.gather;
        self.ask += other.ask;
        self.stale += other.stale;
        self.walk += other.walk;
    }

    /// The stages weighted by the shares (`i` picks lowest, middle or highest of each); the gather reads no title memory.
    fn weighted(&self, sets: &Sets, loose: bool, i: usize) -> f64 {
        self.gather + self.ask * sets.0[0].shares(loose)[i] + self.stale * sets.0[1].shares(false)[i] + self.walk * sets.0[2].shares(loose)[i]
    }
}

/// What the line looks showed during the executing of the submission before: the submission that was the next (its number
/// plus one, 0: none), the share of the executing that came after it was first seen ready, whether it was ready at the start
/// and whether entries that are no submission stood before it.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Avail {
    target: u64,
    a: f64,
    ready_at_start: bool,
    behind_present: bool,
}

/// `polls`: (nanoseconds since the executing began, the oldest submission in the line (number plus one, 0: none), its state
/// (2 ready, 1 not translated, 0 none), the entries before it that are no submission); `x_ns` the length of the executing.
fn availability(polls: &[(u64, u64, u8, u8)], x_ns: u64) -> Avail {
    let Some(last) = polls.iter().rev().find(|p| p.1 != 0) else {
        return Avail::default();
    };
    let target = last.1;
    let ready = polls.iter().find(|p| p.1 == target && p.2 == 2);
    let a = match ready {
        Some(p) if x_ns > 0 => (x_ns.saturating_sub(p.0) as f64 / x_ns as f64).clamp(0.0, 1.0),
        _ => 0.0,
    };
    let first = polls.first();
    Avail {
        target,
        a,
        ready_at_start: first.is_some_and(|p| p.1 == target && p.2 == 2),
        behind_present: first.is_some_and(|p| p.3 > 0),
    }
}

/// One pair, N then N+1: the times of the preparing of N+1 and what part of them does not depend on N, and how much of N's
/// executing N+1 was in the line for.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Pair {
    wall: Stages,
    cycles: Stages,
    /// The plan, apart (ms).
    plan: f64,
    /// N's executing (ms, the census's own time taken out).
    x_ms: f64,
    /// The wall that is independent: lowest, middle and highest of the shares; the middle with flights in the air counted as independent.
    ind_wall: [f64; 3],
    ind_wall_loose: f64,
    ind_cycles: f64,
    /// The product with the availability: wall (lowest, middle, highest) and cycles.
    prod_wall: [f64; 3],
    prod_cycles: f64,
    a: f64,
    /// The wall lost (ms) by stage (ask, stale, walk) and kind of conflict.
    lost: [[f64; KINDS]; 3],
    /// What the availability was: ready at the start, in the line but not translated, line empty, another entry was the
    /// next one, entries before it that are no submission.
    ready_at_start: bool,
    untranslated: bool,
    empty: bool,
    off: bool,
    behind_present: bool,
}

impl Pair {
    fn of(wall: Stages, cycles: Stages, plan: f64, x_ms: f64, sets: &Sets, avail: &Avail, number: u64) -> Pair {
        let mut pair = Pair { wall, cycles, plan, x_ms, ..Pair::default() };
        pair.ind_wall = [0, 1, 2].map(|i| wall.weighted(sets, false, i));
        pair.ind_wall_loose = wall.weighted(sets, true, 1);
        pair.ind_cycles = cycles.weighted(sets, false, 1);
        // The availability counts for this submission only if it is the one the line showed.
        pair.empty = avail.target == 0;
        pair.off = avail.target != 0 && avail.target != number;
        pair.a = if avail.target != 0 && avail.target == number { avail.a } else { 0.0 };
        pair.untranslated = avail.target == number && avail.target != 0 && avail.a == 0.0 && !avail.ready_at_start;
        pair.ready_at_start = avail.target == number && avail.target != 0 && avail.ready_at_start;
        pair.behind_present = avail.behind_present;
        pair.prod_wall = pair.ind_wall.map(|w| w * pair.a);
        pair.prod_cycles = pair.ind_cycles * pair.a;
        let stage_ms = [wall.ask, wall.stale, wall.walk];
        for (s, ms) in stage_ms.iter().enumerate() {
            for k in 1..KINDS {
                pair.lost[s][k] = ms * sets.0[s].lost(k);
            }
        }
        pair
    }
}

/// The pairs since the last line.
#[derive(Default)]
struct Agg {
    pairs: u64,
    wall: Stages,
    cycles: Stages,
    plan: f64,
    x_ms: f64,
    ind_wall: [f64; 3],
    ind_wall_loose: f64,
    ind_cycles: f64,
    prod_wall: [f64; 3],
    prod_cycles: f64,
    a: f64,
    lost: [[f64; KINDS]; 3],
    ready_at_start: u64,
    untranslated: u64,
    empty: u64,
    off: u64,
    behind_present: u64,
    kinds: [Tally; 3],
}

impl Agg {
    fn add(&mut self, pair: &Pair, sets: &Sets) {
        self.pairs += 1;
        self.wall.add(&pair.wall);
        self.cycles.add(&pair.cycles);
        self.plan += pair.plan;
        self.x_ms += pair.x_ms;
        for i in 0..3 {
            self.ind_wall[i] += pair.ind_wall[i];
            self.prod_wall[i] += pair.prod_wall[i];
        }
        self.ind_wall_loose += pair.ind_wall_loose;
        self.ind_cycles += pair.ind_cycles;
        self.prod_cycles += pair.prod_cycles;
        self.a += pair.a;
        for s in 0..3 {
            for k in 0..KINDS {
                self.lost[s][k] += pair.lost[s][k];
            }
            self.kinds[s].merge(&sets.0[s]);
        }
        self.ready_at_start += u64::from(pair.ready_at_start);
        self.untranslated += u64::from(pair.untranslated);
        self.empty += u64::from(pair.empty);
        self.off += u64::from(pair.off);
        self.behind_present += u64::from(pair.behind_present);
    }
}

static AGG: std::sync::Mutex<Option<Agg>> = std::sync::Mutex::new(None);

/// What the submission before left: its place in the count, what the line showed during its executing, its footprint.
struct Prev {
    seq: u64,
    avail: Avail,
    /// Its executing, milliseconds, less what the census took.
    x_ms: f64,
    foot: Foot,
}

static PREV: std::sync::Mutex<Option<Prev>> = std::sync::Mutex::new(None);

/// A submission of the lane, counted. Free (one test) when the census is off, the submission is not the lane's or is not
/// one of the sampled.
pub(super) struct Scope {
    /// 1: the footprint and the line's looks (N), 2: the preparing's reads and times (N+1); 0: none.
    role: u8,
    seq: u64,
    /// The number plus one of the entry (`queue::census_number`).
    number: u64,
    at: [Option<(std::time::Instant, u64)>; MARKS],
    air: Vec<(usize, usize)>,
    stale: Vec<(usize, usize, usize)>,
    x_began: Option<std::time::Instant>,
    polls: Vec<(u64, u64, u8, u8)>,
    foot: Option<Foot>,
    cost: std::time::Duration,
}

impl Scope {
    /// At the top of `submit`: whether this is a submission of the lane that is looked at (`late`: sent ahead, which is what
    /// the lane does).
    pub(super) fn begin(late: bool) -> Scope {
        let number = if late && on() { crate::queue::census_number() } else { 0 };
        if number == 0 {
            return Scope::none();
        }
        ANCHOR.get_or_init(|| (std::time::Instant::now(), crate::crit::tsc()));
        SUBS.fetch_add(1, Relaxed);
        let seq = SEQ.fetch_add(1, Relaxed);
        let k = sample();
        let role = if k == 1 { 3 } else { u8::from(seq % k == 0) | (u8::from(seq % k == 1) << 1) };
        Scope::new(role, seq, number)
    }

    fn none() -> Scope {
        Scope::new(0, 0, 0)
    }

    fn new(role: u8, seq: u64, number: u64) -> Scope {
        Scope {
            role,
            seq,
            number,
            at: [None; MARKS],
            air: Vec::new(),
            stale: Vec::new(),
            x_began: None,
            polls: Vec::new(),
            foot: None,
            cost: std::time::Duration::ZERO,
        }
    }

    /// A stage of the preparing begins here (`PLAN0`..`STEPS`).
    pub(super) fn mark(&mut self, which: usize) {
        if self.role & 2 == 0 {
            return;
        }
        if which == GATHER {
            // (What flights in the air write when the preparing begins; looked at before the stamp: it is not the gather's.)
            let began = std::time::Instant::now();
            self.air = super::line().written.clone();
            self.cost += began.elapsed();
        }
        self.at[which] = Some((std::time::Instant::now(), crate::crit::thread_cycles()));
    }

    /// The title bytes under flights' writes that the preparing found (copy, from, to), as it found them.
    pub(super) fn stale(&mut self, found: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
        if self.role & 2 == 0 {
            return;
        }
        self.stale = found.iter().map(|(shadow, from, to)| (std::sync::Arc::as_ptr(shadow) as usize, *from, *to)).collect();
    }

    /// The preparing is over and the executing begins: `runs` are the submission's lists with the plan's own in front,
    /// `title` the title's own. N+1's reads are counted against the footprint the submission before left; N's footprint is
    /// made and the line is looked at.
    pub(super) fn x_begins(&mut self, runs: &[&HostList], title: &[&HostList]) {
        if self.role == 0 {
            return;
        }
        let began = std::time::Instant::now();
        self.at[STEPS] = Some((began, crate::crit::thread_cycles()));
        if self.role & 2 != 0 {
            self.evaluate(title);
        }
        if self.role & 1 != 0 {
            self.foot = Some(Foot { held: front2::Held::of(runs), declared: Vec::new() });
            self.x_began = Some(std::time::Instant::now());
            self.look();
        }
        self.cost += began.elapsed();
    }

    /// Looks at the line (during the executing of N).
    pub(super) fn poll(&mut self) {
        let began = std::time::Instant::now();
        self.look();
        self.cost += began.elapsed();
    }

    fn look(&mut self) {
        // (Tests: the line of the process is not the test's.)
        #[cfg(test)]
        if NO_LOOK.load(Relaxed) {
            return;
        }
        let Some(began) = self.x_began.filter(|_| self.role & 1 != 0) else {
            return;
        };
        let (number, state, before) = crate::queue::census_look();
        self.polls.push((began.elapsed().as_nanos() as u64, number, state, before));
    }

    /// The submission is sent (its flight is not registered yet): its footprint is whole, and what the line showed is left
    /// for the one after it.
    pub(super) fn ends(&mut self, back: &[Declared], texture_back: &[(usize, usize)]) {
        if self.role & 1 == 0 {
            return;
        }
        self.poll();
        let (Some(began), Some(mut foot)) = (self.x_began, self.foot.take()) else {
            return;
        };
        let now = std::time::Instant::now();
        let x_ns = now.duration_since(began).as_nanos() as u64;
        join_ranges(&mut foot.declared, back.iter().flat_map(|(_, ranges)| ranges.iter().copied()).chain(texture_back.iter().copied()));
        let avail = availability(&self.polls, x_ns);
        let x_ms = x_ns.saturating_sub(self.cost.as_nanos() as u64) as f64 / 1e6;
        *PREV.lock().unwrap_or_else(|e| e.into_inner()) = Some(Prev { seq: self.seq, avail, x_ms, foot });
        self.cost += now.elapsed();
    }

    /// The wall (ms) and cycles of the stage that begins at mark `from`: up to the next mark that was made.
    fn span(&self, from: usize) -> (f64, f64) {
        let Some((t0, c0)) = self.at[from] else {
            return (0.0, 0.0);
        };
        match self.at[from + 1..].iter().flatten().next() {
            Some(&(t1, c1)) => (t1.duration_since(t0).as_secs_f64() * 1e3, c1.saturating_sub(c0) as f64),
            None => (0.0, 0.0),
        }
    }

    fn evaluate(&mut self, title: &[&HostList]) {
        let addresses: Vec<usize> = title.iter().map(|&run| std::ptr::from_ref::<HostList>(run) as usize).collect();
        // SAFETY: the lists of the submission this thread is preparing: nothing changes or takes them meanwhile.
        self.score(|| unsafe { prefetch::spans_of(&addresses, &[]) });
    }

    /// Counts the reads of this preparing (the refresh walk's `spans`, made only if the submission before left its
    /// footprint) against that footprint, and adds the pair.
    fn score(&mut self, spans: impl FnOnce() -> prefetch::Spans) {
        let prev = PREV.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(prev) = prev.filter(|p| p.seq + 1 == self.seq) else {
            NO_PREV.fetch_add(1, Relaxed);
            return;
        };
        let spans = spans();
        let sets = sets_of(&spans, &self.stale, &prev.foot, &self.air);
        let (gather, ask, stale, walk) = (self.span(GATHER), self.span(ASK), self.span(STALE), self.span(WALK));
        let wall = Stages { gather: gather.0, ask: ask.0, stale: stale.0, walk: walk.0 };
        let cycles = Stages { gather: gather.1, ask: ask.1, stale: stale.1, walk: walk.1 };
        let plan = self.span(PLAN0).0;
        let pair = Pair::of(wall, cycles, plan, prev.x_ms, &sets, &prev.avail, self.number);
        AGG.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Agg::default).add(&pair, &sets);
    }
}

/// Tests: the scopes do not look at the process's own line.
#[cfg(test)]
static NO_LOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Drop for Scope {
    fn drop(&mut self) {
        if self.role != 0 {
            COST_NS.fetch_add(self.cost.as_nanos() as u64, Relaxed);
        }
    }
}

/// For the frame-rate line (`host/frame_line.rs`): what the pairs of the last seconds say, per frame.
pub(super) fn report(frames: f64) {
    if !on() {
        return;
    }
    let (subs, cost, no_prev) = (SUBS.swap(0, Relaxed), COST_NS.swap(0, Relaxed), NO_PREV.swap(0, Relaxed));
    let agg = AGG.lock().unwrap_or_else(|e| e.into_inner()).take();
    let Some(a) = agg.filter(|a| a.pairs > 0) else {
        tracing::info!("pipe census (VICTORY_PIPE=census): no pair of submissions in these seconds ({subs} submissions, {no_prev} without the one before)");
        return;
    };
    if frames <= 0.0 {
        return;
    }
    let pairs = a.pairs as f64;
    // Per frame: the mean of a pair times the submissions of a frame.
    let scale = subs as f64 / pairs / frames;
    let per_sub = subs as f64 / frames;
    let cpm = cycles_per_ms();
    let cpu = |c: f64| if cpm > 0.0 { c / cpm } else { 0.0 };
    let pct = |num: f64, den: f64| if den > 0.0 { 100.0 * num / den } else { 0.0 };
    let wall = a.wall.total();
    let cycles = a.cycles.total();
    let share = |share: f64| pct(share, wall);
    let (f_lo, f_mid, f_hi) = (share(a.ind_wall[0]), share(a.ind_wall[1]), share(a.ind_wall[2]));
    let p_mid = share(a.prod_wall[1]);
    let verdict = if p_mid < 35.0 {
        "BELOW the line: stop E"
    } else if p_mid >= 50.0 {
        "above 50: go on to E1"
    } else {
        "between 35 and 50: E1 and a smaller P"
    };
    tracing::info!(
        "pipe census (VICTORY_PIPE=census, E0, shadow: nothing changes), {} pairs in {:.1} submissions a frame (1 in {}); per frame: \
         P(N+1) {:.1} ms wall (gather {:.1}, ask {:.1}, stale {:.1}, walk {:.1}), {:.1} ms lane cpu, the plan {:.1} ms apart; \
         independent of what N writes {:.1} ms wall = {:.0}% (range {:.0}..{:.0}%; flights in the air counted independent {:.0}%), cpu {:.0}%; \
         availability {:.0}% of N's executing ({:.1} ms a submission; N+1 ready when it began {:.0}%, in the line not translated {:.0}%, line empty {:.0}%, \
         another entry next {:.0}%, a present or signal before it {:.0}%); \
         product independent x availability {:.1} ms = {:.0}% of P (range {:.0}..{:.0}%), cpu {:.0}%: {}; \
         census cost {:.2} ms a frame, {} pairs without the footprint before",
        a.pairs,
        per_sub,
        sample(),
        wall * scale,
        a.wall.gather * scale,
        a.wall.ask * scale,
        a.wall.stale * scale,
        a.wall.walk * scale,
        cpu(cycles) * scale,
        a.plan * scale,
        a.ind_wall[1] * scale,
        f_mid,
        f_lo,
        f_hi,
        share(a.ind_wall_loose),
        pct(a.ind_cycles, cycles),
        100.0 * a.a / pairs,
        a.x_ms / pairs,
        100.0 * a.ready_at_start as f64 / pairs,
        100.0 * a.untranslated as f64 / pairs,
        100.0 * a.empty as f64 / pairs,
        100.0 * a.off as f64 / pairs,
        100.0 * a.behind_present as f64 / pairs,
        a.prod_wall[1] * scale,
        p_mid,
        share(a.prod_wall[0]),
        share(a.prod_wall[2]),
        pct(a.prod_cycles, cycles),
        verdict,
        cost as f64 / 1e6 / frames,
        no_prev,
    );
    // The conflicts: the wall of P that is lost to each kind, by stage, the largest first.
    let mut lost: Vec<(f64, usize, usize)> = Vec::new();
    for s in 0..3 {
        for k in 1..KINDS {
            if a.lost[s][k] > 0.0 {
                lost.push((a.lost[s][k] * scale, s, k));
            }
        }
    }
    lost.sort_by(|x, y| y.0.total_cmp(&x.0));
    let top: Vec<String> = lost.iter().take(5).map(|(ms, s, k)| format!("{} / {}: {:.2} ms", STAGES[*s], NAMES[*k], ms)).collect();
    let shares: Vec<String> = (0..3)
        .map(|s| {
            let t = &a.kinds[s];
            let n: u64 = t.n.iter().sum();
            let b: u64 = t.bytes.iter().sum();
            format!(
                "{} {:.1} spans/{:.1} MB a pair, {:.0}% of spans and {:.0}% of bytes independent",
                STAGES[s],
                n as f64 / pairs,
                b as f64 / pairs / 1e6,
                pct(t.n[0] as f64, n as f64),
                pct(t.bytes[0] as f64, b as f64)
            )
        })
        .collect();
    tracing::info!("pipe census conflicts, ms of P lost per frame by stage and kind (top): {}; what P reads: {}", top.join(", "), shares.join("; "));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::Shadow;
    use std::sync::Arc;

    const G: usize = crate::watch::PAGE;

    fn shadow() -> Arc<Shadow> {
        let data: &'static mut [u8] = Box::leak(vec![0u8; 0x1000].into_boxed_slice());
        Shadow::unbacked(0x4000_0000, data.as_mut_ptr(), 0x1000, true)
    }

    fn key(shadow: &Arc<Shadow>) -> usize {
        Arc::as_ptr(shadow) as usize
    }

    fn foot(steps: Vec<Step>, declared: Vec<(usize, usize)>) -> Foot {
        let mut held = front2::Held::default();
        held.note(steps.iter());
        let mut joined = Vec::new();
        join_ranges(&mut joined, declared);
        Foot { held: held.finish(), declared: joined }
    }

    /// Each kind of conflict is found, in the order of the rules, and a range nothing touches is independent.
    #[test]
    fn kinds_of_conflict_are_named_in_order() {
        let (a, b, c, d) = (shadow(), shadow(), shadow(), shadow());
        let foot = foot(
            vec![Step::Refresh(a.clone(), 10 * G, G), Step::GpuWrite(b.clone(), 20 * G, 8), Step::Copy(30 * G, 0, 10)],
            vec![(50 * G, 51 * G), (30 * G, 30 * G + 4)],
        );
        let air = vec![(50 * G + 5, 50 * G + 6), (70 * G, 72 * G)];
        let k = |copy: &Arc<Shadow>, from: usize, to: usize| kind_of(&foot, Some(&air[..]), key(copy), from, to);
        assert_eq!(k(&a, 10 * G, 10 * G + 1), front2::WHY_REFRESHED);
        assert_eq!(k(&b, 0, 1), front2::WHY_WHOLE);
        assert_eq!(k(&c, 30 * G, 30 * G + 1), front2::WHY_WROTE, "a step's write is named before the declaration over it");
        assert_eq!(k(&c, 50 * G, 50 * G + 1), K_DECLARED, "another copy of title memory the shaders write");
        assert_eq!(k(&c, 50 * G + 5, 50 * G + 6), K_DECLARED, "declared before the air");
        assert_eq!(k(&d, 70 * G, 71 * G), K_AIR);
        assert_eq!(k(&d, 0, G), 0);
        // Without the air (the stale bytes are under flights by definition).
        assert_eq!(kind_of(&foot, None, key(&d), 70 * G, 71 * G), 0);
        // A step that may write anywhere leaves nothing.
        let mut held = front2::Held::default();
        held.note([Step::Run(Box::new(|| {}))].iter());
        let any = Foot { held: held.finish(), declared: Vec::new() };
        assert_eq!(kind_of(&any, None, key(&d), 0, 1), front2::WHY_UNKNOWN);
    }

    /// The independent share is by count and by bytes, and a range of shares; flights in the air count only when loose.
    #[test]
    fn shares_are_by_count_and_by_bytes() {
        let mut t = Tally::default();
        assert_eq!(t.shares(false), [1.0, 1.0, 1.0], "nothing read is nothing in the way");
        // Nine small independent spans and one big one that N writes.
        for _ in 0..9 {
            t.add(0, 100);
        }
        t.add(front2::WHY_WROTE, 9100);
        let s = t.shares(false);
        let (by_bytes, by_count) = (900.0 / 10_000.0, 0.9);
        assert!((s[0] - by_bytes).abs() < 1e-9 && (s[2] - by_count).abs() < 1e-9 && (s[1] - (by_bytes + by_count) / 2.0).abs() < 1e-9);
        t.add(K_AIR, 100);
        assert!(t.shares(true)[2] > t.shares(false)[2], "the air counts only when loose");
        assert!((t.lost(front2::WHY_WROTE) - (1.0 / 11.0 + 9100.0 / 10_100.0) / 2.0).abs() < 1e-9);
    }

    /// Synthetic submissions: N writes what N+1 reads in the ring and refreshes one buffer N+1 refreshes too; the rest
    /// of N+1's reads are clear.
    #[test]
    fn the_reads_of_the_next_preparing_are_counted_against_the_footprint_of_the_one_before() {
        let (ring, constants, other) = (shadow(), shadow(), shadow());
        // N: copies into the ring's first 4 grains, refreshes the constants' first grain, declares a render target written.
        let n = foot(vec![Step::Copy(100 * G, 0, 4 * G), Step::Refresh(constants.clone(), 0, G)], vec![(900 * G, 904 * G)]);
        let spans = vec![
            (ring.clone(), 100 * G, 110 * G),      // the ring: 4 of its 10 grains are N's
            (ring.clone(), 200 * G, 202 * G),      // clear
            (constants.clone(), 0, 64),            // N refreshes this grain
            (constants.clone(), 2 * G, 3 * G),     // clear
            (other.clone(), 900 * G, 901 * G),     // under N's declared write
            (other.clone(), 5000 * G, 5001 * G),   // clear, but a flight in the air writes it
        ];
        let stale = vec![(key(&other), 900 * G, 901 * G), (key(&other), 7000 * G, 7001 * G)];
        let air = vec![(5000 * G, 5001 * G)];
        let sets = sets_of(&spans, &stale, &n, &air);
        let walk = &sets.0[2];
        assert_eq!(walk.n[0], 2);
        assert_eq!(walk.n[front2::WHY_WROTE], 1);
        assert_eq!(walk.n[front2::WHY_REFRESHED], 1);
        assert_eq!(walk.n[K_DECLARED], 1);
        assert_eq!(walk.n[K_AIR], 1);
        assert_eq!(walk.bytes[0], (2 * G + G) as u64);
        // The stale bytes: one under N's declared write, one clear.
        assert_eq!(sets.0[1].n[K_DECLARED], 1);
        assert_eq!(sets.0[1].n[0], 1);
        // The asking: the hull of the walk's spans of a copy, for the copies asked ahead (a copy made `unbacked` here is not).
        let asked: u64 = sets.0[0].n.iter().sum();
        assert_eq!(asked, [&ring, &constants, &other].iter().filter(|s| s.asked_ahead()).count() as u64);
    }

    /// The times of a preparing, weighted: a gather reads nothing, the rest by the share each read keeps.
    #[test]
    fn the_independent_wall_is_the_stages_weighted_by_their_shares() {
        let wall = Stages { gather: 2.0, ask: 4.0, stale: 10.0, walk: 20.0 };
        let cycles = Stages { gather: 1.0, ask: 1.0, stale: 1.0, walk: 1.0 };
        let mut sets = Sets::default();
        // The ask: all clear. The stale: all under N's declared writes. The walk: half by count and by bytes.
        sets.0[0].add(0, 10);
        sets.0[1].add(K_DECLARED, 10);
        sets.0[2].add(0, 10);
        sets.0[2].add(front2::WHY_WROTE, 10);
        let all = Avail { target: 7, a: 0.5, ready_at_start: false, behind_present: true };
        let pair = Pair::of(wall, cycles, 3.0, 12.0, &sets, &all, 7);
        assert!((pair.ind_wall[1] - (2.0 + 4.0 + 0.0 + 10.0)).abs() < 1e-9);
        assert!((pair.prod_wall[1] - pair.ind_wall[1] * 0.5).abs() < 1e-9);
        assert!((pair.ind_cycles - (1.0 + 1.0 + 0.0 + 0.5)).abs() < 1e-9);
        assert!(pair.behind_present && !pair.empty && !pair.off && !pair.untranslated && !pair.ready_at_start);
        // The lost wall is by stage and kind: the stale's 10 ms to N's declaration, half the walk's 20 to N's writes.
        assert!((pair.lost[1][K_DECLARED] - 10.0).abs() < 1e-9);
        assert!((pair.lost[2][front2::WHY_WROTE] - 10.0).abs() < 1e-9);
        // Flights in the air count only when loose.
        let mut air = Sets::default();
        air.0[2].add(K_AIR, 10);
        air.0[2].add(0, 10);
        let strict = Pair::of(wall, cycles, 0.0, 1.0, &air, &all, 7);
        assert!(strict.ind_wall_loose > strict.ind_wall[1]);
        // Everything in the way: only the gather is left. Nothing in the way: all of it.
        let mut blocked = Sets::default();
        for s in 0..3 {
            blocked.0[s].add(front2::WHY_UNKNOWN, 5);
        }
        let none = Pair::of(wall, cycles, 0.0, 1.0, &blocked, &all, 7);
        assert!((none.ind_wall[1] - 2.0).abs() < 1e-9);
        let clear = Pair::of(wall, cycles, 0.0, 1.0, &Sets::default(), &all, 7);
        assert!((clear.ind_wall[0] - wall.total()).abs() < 1e-9 && (clear.ind_wall[2] - wall.total()).abs() < 1e-9);
    }

    /// The availability is the share of N's executing that came after N+1 was first seen translated; the one that counts is the
    /// last one seen; no entry, a recording not translated, or another entry make it 0.
    #[test]
    fn availability_is_the_share_of_the_executing_after_the_next_was_seen_ready() {
        // Ready at the start.
        assert_eq!(availability(&[(0, 5, 2, 0), (40, 5, 2, 0), (100, 5, 2, 0)], 100), Avail { target: 5, a: 1.0, ready_at_start: true, behind_present: false });
        // Seen translated by the second look, at 40 of 100.
        let late = availability(&[(0, 5, 1, 1), (40, 5, 2, 1), (100, 5, 2, 1)], 100);
        assert_eq!((late.target, late.ready_at_start, late.behind_present), (5, false, true));
        assert!((late.a - 0.6).abs() < 1e-9);
        // Never translated: in the line, no availability.
        assert_eq!(availability(&[(0, 5, 1, 0), (100, 5, 1, 0)], 100).a, 0.0);
        // Nothing in the line at the start, one at the end: seen ready only at the end.
        let end = availability(&[(0, 0, 0, 0), (60, 0, 0, 0), (100, 6, 2, 0)], 100);
        assert_eq!((end.target, end.a), (6, 0.0));
        // Never anything.
        assert_eq!(availability(&[(0, 0, 0, 0), (100, 0, 0, 0)], 100), Avail::default());
        assert_eq!(availability(&[], 100), Avail::default());
        // The next that counts is the pair's: another entry than the one that was looked at is 0 and counted apart.
        let sets = Sets::default();
        let wall = Stages { gather: 1.0, ask: 0.0, stale: 0.0, walk: 1.0 };
        let off = Pair::of(wall, Stages::default(), 0.0, 5.0, &sets, &Avail { target: 5, a: 1.0, ready_at_start: true, behind_present: false }, 9);
        assert!(off.off && off.a == 0.0 && !off.ready_at_start && !off.empty);
        let empty = Pair::of(wall, Stages::default(), 0.0, 5.0, &sets, &Avail::default(), 9);
        assert!(empty.empty && empty.a == 0.0 && !empty.off);
    }

    /// Two submissions through the scopes: N leaves its footprint and what the line showed, N+1 is scored against them, and
    /// one that is not the one right after N finds none.
    #[test]
    fn a_submission_leaves_its_footprint_and_the_next_is_scored_against_it() {
        use std::time::{Duration, Instant};
        NO_LOOK.store(true, Relaxed);
        let (ring, other) = (shadow(), shadow());
        // N: a scope of the first role, executing for 100 ms; the oldest submission in the line (number 101 plus one) was
        // there but not translated at the start and ready at 40 ms; it declares title memory written.
        let mut n = Scope::new(1, 10, 100);
        n.x_began = Some(Instant::now() - Duration::from_millis(100));
        n.foot = Some(foot(vec![Step::Copy(100 * G, 0, 4 * G)], vec![]));
        n.polls = vec![(0, 101, 1, 0), (40_000_000, 101, 2, 0)];
        n.ends(&[(other.clone(), vec![(900 * G, 901 * G)])], &[(2000 * G, 2001 * G)]);
        {
            let held = PREV.lock().unwrap();
            let prev = held.as_ref().expect("the footprint is left");
            assert_eq!((prev.seq, prev.avail.target), (10, 101));
            assert!(prev.avail.a > 0.55 && prev.avail.a < 0.61, "{}", prev.avail.a);
            assert_eq!(prev.foot.declared, vec![(900 * G, 901 * G), (2000 * G, 2001 * G)]);
            assert!(prev.x_ms >= 99.0);
        }
        // N+1: the second role, the next in the count, the entry the line showed. Its preparing took 2 + 3 + 10 + 20 ms.
        let mut m = Scope::new(2, 11, 101);
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        m.at[GATHER] = Some((t0, 0));
        m.at[ASK] = Some((t0 + ms(2), 10));
        m.at[STALE] = Some((t0 + ms(5), 20));
        m.at[WALK] = Some((t0 + ms(15), 30));
        m.at[STEPS] = Some((t0 + ms(35), 40));
        m.stale = vec![(key(&other), 900 * G, 901 * G), (key(&other), 5000 * G, 5001 * G)];
        m.score(|| vec![(ring.clone(), 100 * G, 108 * G), (other.clone(), 5 * G, 6 * G)]);
        let agg = AGG.lock().unwrap().take().expect("a pair");
        assert_eq!(agg.pairs, 1);
        assert!((agg.wall.total() - 35.0).abs() < 1e-6 && (agg.wall.stale - 10.0).abs() < 1e-6 && (agg.cycles.total() - 40.0).abs() < 1e-9);
        // The ring is partly N's (a write), the stale bytes under N's own declaration are N's, the other one is not.
        assert_eq!((agg.kinds[2].n[front2::WHY_WROTE], agg.kinds[2].n[0]), (1, 1));
        assert_eq!((agg.kinds[1].n[K_DECLARED], agg.kinds[1].n[0]), (1, 1));
        assert!(agg.ind_wall[0] <= agg.ind_wall[1] && agg.ind_wall[1] <= agg.ind_wall[2] && agg.ind_wall[2] < agg.wall.total());
        assert!(agg.ind_wall[0] >= agg.wall.gather, "the gather reads nothing");
        assert!(agg.a > 0.55 && agg.a < 0.61 && agg.untranslated == 0 && agg.ready_at_start == 0 && agg.off == 0);
        assert!((agg.prod_wall[1] - agg.ind_wall[1] * agg.a).abs() < 1e-9);
        assert!(PREV.lock().unwrap().is_none(), "the footprint is for one pair");
        // Not the one right after: nothing to score against, counted.
        let before = NO_PREV.load(Relaxed);
        let mut late = Scope::new(2, 13, 102);
        late.score(Vec::new);
        assert_eq!(NO_PREV.load(Relaxed), before + 1);
        assert!(AGG.lock().unwrap().is_none());
        // A scope that is none does nothing at all.
        let mut none = Scope::begin(false);
        none.mark(GATHER);
        none.poll();
        none.stale(&[]);
        none.ends(&[], &[]);
        assert_eq!(none.role, 0);
    }

    /// Pairs add up, and the kill rule's product is read from the sums: P of 30 ms, 24 independent, N+1 there for 3 of 4 of
    /// N's executing.
    #[test]
    fn pairs_are_summed_for_the_line() {
        let wall = Stages { gather: 2.0, ask: 3.0, stale: 5.0, walk: 20.0 };
        let sets = Sets::default();
        let mut agg = Agg::default();
        for _ in 0..4 {
            let pair = Pair::of(wall, Stages::default(), 1.0, 40.0, &sets, &Avail { target: 3, a: 0.75, ready_at_start: false, behind_present: false }, 3);
            agg.add(&pair, &sets);
        }
        assert_eq!(agg.pairs, 4);
        assert!((agg.wall.total() - 120.0).abs() < 1e-9);
        assert!((agg.prod_wall[1] / agg.wall.total() - 0.75).abs() < 1e-9);
        assert!((agg.a / agg.pairs as f64 - 0.75).abs() < 1e-9);
    }
}

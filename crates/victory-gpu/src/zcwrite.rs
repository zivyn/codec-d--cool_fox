//! GPU-written title memory in place (ZC2, `VICTORY_INPLACE_WRITES`).
//!
//! With `VICTORY_INPLACE` / `VICTORY_ZEROCOPY` a buffer is the title's own memory: shaders read and write its bytes
//! and no copy stands between. Reading is safe on the console's rule (the card reads title memory when it runs, the
//! title fences its rings). Writing was not: a shader write into such a buffer was declared nowhere, so the rules of the
//! flights ([`crate::host`], `late`: a submission is sent without a wait and settled when the title or our own
//! preparing could see what it did) did not know the range, and a CPU step that read it (a title buffer copy, a fill,
//! a texture, a step of ours, another copy of the same pages) did not wait for the card. The tripwire counted such
//! writes and said "must be 0".
//!
//! The protocol this module adds, in four rules:
//!
//! 1. **Declared.** A shader write into an in-place buffer is declared as any other (`Shadow::gpu_writes` makes the
//!    `GpuWrite` step, `shader_writes` for unordered views): the range goes into the flight's `back` and so into the
//!    line's `written`, which every waiting rule reads (`late_blocked`: title buffer copies, fills, textures, steps that
//!    run code of ours on title memory, copies at their place). What is not done for it: no snapshot, no compare, no copy
//!    back (the shaders wrote the title's memory itself). Views the heap shows unordered that a shader may pick by index
//!    (`crate::picked`) cannot be told from the code: for a list that runs such a shader every unordered view of an
//!    in-place buffer is declared whole ([`shown`], [`picked_ranges`]). That is an over-declaration, which only waits.
//! 2. **Registered per flight.** The ranges of in-place buffers a flight declares are kept by the flight's number
//!    ([`Air`]), from the moment it is in the line to the moment it is landed. Beside `written` this tells which of the
//!    waiting rules concern in-place memory, so that the rules that never looked at a range can (steps of ours that read
//!    title memory: `Step::Host`, which `late_blocked` left alone), and so that the checks of the oracle have something
//!    to compare with.
//! 3. **Landed.** When the card has run a flight its in-place ranges are done with: the pages are told written to
//!    everything that copies the same title memory ([`land`], `watch::landed_beside`: the journal, the pages' landing
//!    frames, the other views of the pages, textures placed there), because the GPU's stores bypass the kernel's write
//!    watch and no guard faults on them. Only then does the title learn the card is done (the read-backs, bottom of
//!    pipe writes and fences are told behind it, in the line's order), so a title that fences its reads reads the bytes.
//! 4. **The title's own writes.** Memory a heap stands on cannot be guarded (`VirtualProtect` fails, error 87) and the
//!    title's CPU writes there are not seen: they reach the card when it runs, as on the console. A title that writes
//!    a range a flight still reads or writes without a fence is racing there on the console too; the host only does not
//!    make it worse: the flight that declares a range is in the air no longer than a landing (a landing is not
//!    delayed by the title's writes), and what the title is told (fences, values) is told after it.
//!
//! What it does not do, and says: a CPU read of an in-place range from the title's own thread (it faults on nothing, so
//! nothing can hold it) is the title's fence's business; a read of ours that cannot wait (a landing's read-back of an
//! earlier flight while a later one writes the range) is counted by site by the oracle ([`reading`]).
//!
//! The oracle (`VICTORY_ZEROCOPY_CHECK=1`, any build): the order check ([`reading`]: a CPU read of title memory while a
//! flight in the air declares the range, WARN `zero-copy stale`), and a shadow copy of sampled pieces of in-place
//! buffers made when their flights land and compared at the next landing ([`sample`]): bytes that changed with no
//! declared flight landed on the piece in between, in a buffer no CPU writer exists for (GPU-only), are an undeclared
//! GPU write.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use crate::shadow::Shadow;

/// `VICTORY_INPLACE_WRITES`: 0 (unset) in-place buffers are not written by shaders (the tripwire counts any such write);
/// 1 their writes are declared to the flights, waited for and told on landing (rules 1-3); 2 also a refresh of another
/// copy of the same pages waits for the flights that write them (counted at 1). Read once. Only the memory that
/// `VICTORY_INPLACE` / `VICTORY_ZEROCOPY` put in place is concerned.
pub(crate) fn level() -> u8 {
    #[cfg(test)]
    {
        let level = testing::LEVEL.load(Relaxed);
        if level != 0 {
            return level;
        }
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_INPLACE_WRITES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0u8)
            .min(2);
        // (Nothing is in place without one of them.)
        if crate::inplace::level() == 0 && crate::inplace::zero_level() == 0 {
            0
        } else {
            if level == 1 {
                tracing::warn!(
                    "VICTORY_INPLACE_WRITES=1 does not make a refresh of another copy of the same pages wait for the flights that write them: such a copy is one submission late. =2 is the safe mode"
                );
            }
            level
        }
    })
}

pub(crate) fn on() -> bool {
    level() > 0
}

/// `VICTORY_ZEROCOPY_CHECK=1`: the oracle. Read once.
pub(crate) fn check() -> bool {
    #[cfg(test)]
    if testing::CHECK.load(Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ZEROCOPY_CHECK").is_some_and(|v| v == "1"))
}

/// Counters: ranges declared (n, bytes), flights that declared, flights landed with ranges, landing notes (n, bytes,
/// microseconds), waits that were for in-place ranges (title steps that read: host, other), order violations,
/// pieces sampled, pieces compared, pieces changed with a declared landing between, changed with none (GPU-only buffer:
/// undeclared write), changed with none (CPU-written buffer), refreshes of other copies that touched a range in the air.
static COUNT: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
const C_DECLARED: usize = 0;
const C_FLIGHTS: usize = 2;
const C_LANDED: usize = 3;
const C_NOTES: usize = 4;
const C_HOST_WAITS: usize = 7;
const C_VIOLATIONS: usize = 8;
const C_SAMPLED: usize = 9;
const C_COMPARED: usize = 10;
const C_EXPECTED: usize = 11;
const C_UNDECLARED: usize = 12;
const C_MOVED: usize = 13;
const C_REFRESH_UNDER: usize = 14;
const C_WRITES_UNDER_READ: usize = 15;
const C_WINDOW_MOVED: usize = 16;
const C_MANY_VIEWS: usize = 17;
/// Landing notes let go (bytes) because no other copy covers them, and the microseconds the index of the copies took.
const C_NOTES_SKIPPED: usize = 18;
const C_INDEX_US: usize = 19;
/// Pieces whose change only an over-declared (picked) view explains.
const C_PICKED: usize = 20;
/// Waits for a landing's writes into title memory (n, microseconds, bytes the flights' landing targets).
const C_LANDS_WAITS: usize = 21;
const C_LANDS_US: usize = 22;
const C_LANDS_DECLARED: usize = 23;
/// Waits caused by an in-place rule of the submission's steps: n, microseconds.
const C_RULE_WAITS: usize = 24;
const C_RULE_US: usize = 25;
/// Time of the declaration (flight registry, aliases, reads): n, nanoseconds. Of the judging of steps (locked looks, one
/// in 64 timed, scaled): n, nanoseconds.
const C_DECLARE_N: usize = 26;
const C_DECLARE_NS: usize = 27;
const C_JUDGE_N: usize = 28;
const C_JUDGE_NS: usize = 29;

/// A shader write was declared into an in-place buffer of `len` bytes.
pub(crate) fn declared(len: u64) {
    COUNT[C_DECLARED].fetch_add(1, Relaxed);
    COUNT[C_DECLARED + 1].fetch_add(len, Relaxed);
}

/// `ranges` joined into `into` (both sorted, joined; empty ranges dropped).
fn join_into(into: &mut Vec<(usize, usize)>, ranges: Vec<(usize, usize)>) {
    into.extend(ranges.into_iter().filter(|r| r.0 < r.1));
    into.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(into.len());
    for &(from, to) in into.iter() {
        match joined.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => joined.push((from, to)),
        }
    }
    *into = joined;
}

/// What one flight in the air declares: its in-place ranges, and the same pages at the other addresses the title shows
/// them at (`aliases`: a step that reads title memory there waits too; they are told written at landing as they were when
/// the flight was made), and what its shaders may READ of in-place memory (`reads`: the ranges its lists bind, and the
/// same at the other addresses): a CPU write of ours there while it is in the air is a write under a reader.
#[derive(Default, Debug)]
struct Declares {
    number: u64,
    /// Everything it declares written (what the waiting rules read).
    ranges: Vec<(usize, usize)>,
    aliases: Vec<(usize, usize)>,
    reads: Vec<(usize, usize)>,
    /// The part of `ranges` that came from the shaders' own declarations (`GpuWrite` steps), and the part that is the
    /// over-declaration of the views a picking shader may store through (`picked`), each joined; they may overlap. The oracle
    /// tells a change that only the second explains from one the first explains (ZC3).
    precise: Vec<(usize, usize)>,
    picked: Vec<(usize, usize)>,
}

/// The in-place ranges the flights in the air declare, by the flight's number (the submission's): sorted and joined
/// within a flight. The registry is the flights' own bookkeeping seen from the in-place memory; the line's `written`
/// has the same ranges (with the copies' ones) and is what the rules that existed wait on.
#[derive(Default, Debug)]
pub(crate) struct Air {
    flights: Vec<Declares>,
}

/// A flight landed: its number, its in-place ranges and the other addresses of their pages when it was made, and of the
/// ranges the ones the shaders declared (`precise`) and the over-declared views (`picked`).
#[derive(Debug)]
pub(crate) struct Landed {
    pub(crate) number: u64,
    pub(crate) ranges: Vec<(usize, usize)>,
    pub(crate) aliases: Vec<(usize, usize)>,
    pub(crate) precise: Vec<(usize, usize)>,
    pub(crate) picked: Vec<(usize, usize)>,
}

impl Air {
    /// Flight `number` is in the air and declares `ranges` of in-place memory.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn declare(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.declare_with(number, ranges, Vec::new(), Vec::new());
    }

    /// [`Air::declare`], the same pages at `aliases`, and what the flight reads.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn declare_with(
        &mut self,
        number: u64,
        ranges: Vec<(usize, usize)>,
        aliases: Vec<(usize, usize)>,
        reads: Vec<(usize, usize)>,
    ) {
        let precise = ranges.clone();
        self.declare_origin(number, ranges, aliases, reads, precise, Vec::new());
    }

    /// [`Air::declare_with`], and where the ranges came from: `precise` the shaders' own declarations, `picked` the views
    /// declared whole because a shader that picks its views ran (`ranges` is both, and what the waiting rules read).
    pub(crate) fn declare_origin(
        &mut self,
        number: u64,
        ranges: Vec<(usize, usize)>,
        aliases: Vec<(usize, usize)>,
        reads: Vec<(usize, usize)>,
        precise: Vec<(usize, usize)>,
        picked: Vec<(usize, usize)>,
    ) {
        if !ranges.iter().any(|r| r.0 < r.1) && !reads.iter().any(|r| r.0 < r.1) {
            return;
        }
        let at = match self.flights.iter().position(|f| f.number == number) {
            Some(at) => at,
            None => {
                self.flights.push(Declares {
                    number,
                    ..Default::default()
                });
                self.flights.len() - 1
            }
        };
        join_into(&mut self.flights[at].ranges, ranges);
        join_into(&mut self.flights[at].aliases, aliases);
        join_into(&mut self.flights[at].reads, reads);
        join_into(&mut self.flights[at].precise, precise);
        join_into(&mut self.flights[at].picked, picked);
    }

    /// The flights `numbers` have landed: their ranges and the other addresses of them as they were when the flight was
    /// made, by flight.
    pub(crate) fn land(&mut self, numbers: &[u64]) -> Vec<Landed> {
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.flights.len() {
            if numbers.contains(&self.flights[i].number) {
                let f = self.flights.remove(i);
                done.push(Landed {
                    number: f.number,
                    ranges: f.ranges,
                    aliases: f.aliases,
                    precise: f.precise,
                    picked: f.picked,
                });
            } else {
                i += 1;
            }
        }
        done
    }

    /// The newest flight in the air that declares some of `[from, to)`, there or at the other addresses of its pages.
    pub(crate) fn touching(&self, from: usize, to: usize) -> Option<u64> {
        if from >= to {
            return None;
        }
        let hit = |ranges: &[(usize, usize)]| {
            let at = ranges.partition_point(|r| r.1 <= from);
            ranges.get(at).is_some_and(|r| r.0 < to)
        };
        self.flights
            .iter()
            .filter(|f| hit(&f.ranges) || hit(&f.aliases))
            .map(|f| f.number)
            .max()
    }

    /// The newest flight in the air whose shaders may read some of `[from, to)`.
    pub(crate) fn touching_reads(&self, from: usize, to: usize) -> Option<u64> {
        if from >= to {
            return None;
        }
        let hit = |ranges: &[(usize, usize)]| {
            let at = ranges.partition_point(|r| r.1 <= from);
            ranges.get(at).is_some_and(|r| r.0 < to)
        };
        self.flights
            .iter()
            .filter(|f| hit(&f.reads))
            .map(|f| f.number)
            .max()
    }

    pub(crate) fn len(&self) -> usize {
        self.flights.len()
    }
}

static AIR: std::sync::RwLock<Air> = std::sync::RwLock::new(Air {
    flights: Vec::new(),
});
/// Flights in [`AIR`], for the look that costs a load.
static IN_AIR: AtomicUsize = AtomicUsize::new(0);

fn air() -> std::sync::RwLockWriteGuard<'static, Air> {
    AIR.write().unwrap_or_else(|e| e.into_inner())
}

fn air_read() -> std::sync::RwLockReadGuard<'static, Air> {
    AIR.read().unwrap_or_else(|e| e.into_inner())
}

/// Whether a flight in the air declares in-place memory (a load).
pub(crate) fn any_air() -> bool {
    IN_AIR.load(Relaxed) > 0
}

/// The newest flight in the air that declares some of `[from, to)` of in-place memory.
pub(crate) fn touching(from: usize, to: usize) -> Option<u64> {
    if !any_air() {
        return None;
    }
    judged(|| air_read().touching(from, to))
}

/// The newest flight in the air whose shaders may read some of `[from, to)` of in-place memory.
pub(crate) fn touching_reads(from: usize, to: usize) -> Option<u64> {
    if !any_air() {
        return None;
    }
    judged(|| air_read().touching_reads(from, to))
}

/// The cost of the machinery, for the frame thread's CPU claim (ZC3): a locked look at the registry by a step's rule is
/// counted, and one in 64 is timed and scaled (a clock read for each would be a cost of its own).
fn judged<R>(f: impl FnOnce() -> R) -> R {
    let n = COUNT[C_JUDGE_N].fetch_add(1, Relaxed);
    if n % 64 != 0 {
        return f();
    }
    let began = std::time::Instant::now();
    let out = f();
    COUNT[C_JUDGE_NS].fetch_add(began.elapsed().as_nanos() as u64 * 64, Relaxed);
    out
}

/// The declaration of a submission's in-place ranges (the walk of its steps for what it reads, the aliases, the registry):
/// timed whole, a few times a frame.
pub(crate) fn declaring<R>(f: impl FnOnce() -> R) -> R {
    let began = std::time::Instant::now();
    let out = f();
    COUNT[C_DECLARE_N].fetch_add(1, Relaxed);
    COUNT[C_DECLARE_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    out
}

thread_local! {
    /// The step that stopped the submission this thread is preparing was stopped by a rule of the in-place protocol.
    static CAUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A rule of the in-place protocol stopped a step of the submission this thread is judging.
pub(crate) fn caused() {
    CAUSED.with(|c| c.set(true));
}

/// Forgets what [`caused`] said (before a submission is judged).
pub(crate) fn forget_caused() {
    CAUSED.with(|c| c.set(false));
}

/// Whether a rule of the protocol caused the stop that was just judged (and forgets it).
pub(crate) fn take_caused() -> bool {
    CAUSED.with(|c| c.replace(false))
}

/// The submission waited `took` for flights, and a rule of the protocol (not another) was what stopped it.
pub(crate) fn rule_waited(took: std::time::Duration) {
    COUNT[C_RULE_WAITS].fetch_add(1, Relaxed);
    COUNT[C_RULE_US].fetch_add(took.as_micros() as u64, Relaxed);
}

/// What the landing of a flight writes into title memory (its read-backs, the texels of its texture read-backs, its
/// bottom-of-pipe values), by the flight's number: a later submission whose shaders read or write the same bytes in place
/// must not be sent before the landing has put them there (on the console the later queue work runs after the copy). A
/// flight is done with its entry when [`crate::host::submissions`] says it has finished (no hook in the landing paths, so
/// no entry can be left behind).
static LANDS: Mutex<Vec<(u64, Vec<(usize, usize)>)>> = Mutex::new(Vec::new());
/// Entries in [`LANDS`], for the look that costs a load.
static IN_LANDS: AtomicUsize = AtomicUsize::new(0);

/// Flight `number` writes `ranges` of title memory when it lands.
pub(crate) fn lands_declare(number: u64, ranges: Vec<(usize, usize)>) {
    if !on() || !ranges.iter().any(|r| r.0 < r.1) {
        return;
    }
    let finished = crate::host::submissions().1;
    let mut lands = LANDS.lock().unwrap_or_else(|e| e.into_inner());
    lands.retain(|l| l.0 > finished);
    let mut joined = Vec::new();
    join_into(&mut joined, ranges);
    COUNT[C_LANDS_DECLARED].fetch_add(joined.iter().map(|r| (r.1 - r.0) as u64).sum(), Relaxed);
    lands.push((number, joined));
    IN_LANDS.store(lands.len(), Relaxed);
}

/// Whether some of `reads` lies in what a flight not yet finished writes into title memory when it lands (a load while no
/// flight is landing anything).
pub(crate) fn lands_hold(reads: &[(usize, usize)]) -> bool {
    lands_hold_at(reads, crate::host::submissions().1)
}

/// [`lands_hold`] with the number of the newest finished submission given.
fn lands_hold_at(reads: &[(usize, usize)], finished: u64) -> bool {
    if reads.is_empty() || IN_LANDS.load(Relaxed) == 0 {
        return false;
    }
    let lands = LANDS.lock().unwrap_or_else(|e| e.into_inner());
    let mut live: Vec<(usize, usize)> = Vec::new();
    join_into(
        &mut live,
        lands
            .iter()
            .filter(|l| l.0 > finished)
            .flat_map(|l| l.1.iter().copied())
            .collect(),
    );
    drop(lands);
    reads.iter().any(|&(from, to)| {
        let at = live.partition_point(|r| r.1 <= from);
        from < to && live.get(at).is_some_and(|r| r.0 < to)
    })
}

/// The same-submission rule (ZC3): lists in front of `next` write `written` in place with their shaders (declared) and `lands`
/// into title memory when they are landed. `next` may not be sent with them if one of its `Step::Host` steps (`host`) reads
/// some of `written` (it runs at preparing, before any of them has), or if a list of it reads or writes in place (`reads`)
/// some of `lands` (the landing comes after the lists have run; the console's queue would have run `next` after the copy).
/// The landing targets are also taken at the other addresses of their pages.
pub(crate) fn refuses_join(
    written: &[(usize, usize)],
    lands: &mut Vec<(usize, usize)>,
    reads: &dyn Fn() -> Vec<(usize, usize)>,
    host: &dyn Fn() -> Vec<(usize, usize)>,
) -> bool {
    let mut declared = Vec::new();
    join_into(&mut declared, written.to_vec());
    if !declared.is_empty() && host().iter().any(|&(from, to)| hits(&declared, from, to)) {
        return true;
    }
    if lands.is_empty() {
        return false;
    }
    with_aliases(lands);
    let mut landed = Vec::new();
    join_into(&mut landed, std::mem::take(lands));
    reads().iter().any(|&(from, to)| hits(&landed, from, to))
}

/// Whether `[from, to)` meets one of `ranges` (sorted, joined).
fn hits(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    from < to
        && ranges
            .get(ranges.partition_point(|r| r.1 <= from))
            .is_some_and(|r| r.0 < to)
}

/// `ranges` and the same pages at the other addresses the title shows them at.
fn with_aliases(ranges: &mut Vec<(usize, usize)>) {
    if !crate::inplace::any_aliases() {
        return;
    }
    for (from, to) in ranges.clone() {
        alias_of(from, to, &crate::inplace::shown_elsewhere(from, to), ranges);
        alias_of(from, to, &crate::inplace::shown_many(from, to), ranges);
    }
}

/// `VICTORY_INPLACE_LAND_VALUES=1`: the bottom-of-pipe values a landing writes (fences' companions, labels the title polls)
/// are landing targets too. Off by default: they are small writes into rings that later lists bind whole, so a hold on them
/// would stop nearly every submission, and what a shader reads of them is nothing the console's titles do. Read once.
pub(crate) fn land_values() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INPLACE_LAND_VALUES").is_some_and(|v| v == "1"))
}

/// Whether a flight not yet finished writes anything into title memory when it lands.
pub(crate) fn any_lands() -> bool {
    on() && IN_LANDS.load(Relaxed) > 0
}

/// The submission waited `took` for the landings of earlier flights to put their bytes into title memory.
pub(crate) fn lands_waited(took: std::time::Duration) {
    COUNT[C_LANDS_WAITS].fetch_add(1, Relaxed);
    COUNT[C_LANDS_US].fetch_add(took.as_micros() as u64, Relaxed);
}

/// A CPU write of ours into title memory `[from, to)` at submission (a title buffer copy's destination, a copy at its
/// place done on the CPU) lies in what a flight in the air may read in place: the console's GPU would run it after
/// that flight, so it waits for it (a copy is one flight's snapshot; in place there is no snapshot).
pub(crate) fn write_waits(from: usize, to: usize) -> bool {
    if !on() || touching_reads(from, to).is_none() {
        return false;
    }
    COUNT[C_WRITES_UNDER_READ].fetch_add(1, Relaxed);
    true
}

/// The in-place ranges among what a submission declares (`back`: per copy, its ranges), if the protocol is on.
pub(crate) fn ranges_of(back: &[(Arc<Shadow>, Vec<(usize, usize)>)]) -> Vec<(usize, usize)> {
    if !on() {
        return Vec::new();
    }
    back.iter()
        .filter(|(shadow, _)| shadow.in_place())
        .flat_map(|(_, ranges)| ranges.iter().copied())
        .collect()
}

/// For each 64 KiB page of `[from, to)` that the title shows at other addresses too (`page`, those addresses), the part of
/// the range that lies in the page, at each of the other addresses: pushed onto `out`.
fn alias_of(from: usize, to: usize, shown: &[(usize, Vec<usize>)], out: &mut Vec<(usize, usize)>) {
    const K64: usize = 64 << 10;
    for (page, others) in shown {
        let (a, b) = (from.max(*page), to.min(page + K64));
        if a >= b {
            continue;
        }
        for other in others {
            out.push((a - page + other, b - page + other));
        }
    }
}

/// The in-place ranges among what a submission declares, at the other addresses the title shows the same pages at: a
/// step that reads title memory there reads what the flight writes (the line's `written` is by address).
pub(crate) fn alias_ranges(back: &[(Arc<Shadow>, Vec<(usize, usize)>)]) -> Vec<(usize, usize)> {
    if !on() || !crate::inplace::any_aliases() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (_, ranges) in back.iter().filter(|(shadow, _)| shadow.in_place()) {
        for &(from, to) in ranges {
            alias_of(
                from,
                to,
                &crate::inplace::shown_elsewhere(from, to),
                &mut out,
            );
            // (The pages the title shows in very many places are not skipped: declared and noted at each.)
            let many = crate::inplace::shown_many(from, to);
            COUNT[C_MANY_VIEWS].fetch_add(many.len() as u64, Relaxed);
            alias_of(from, to, &many, &mut out);
        }
    }
    out
}

/// What a submission declares of in-place memory, as `prepare` hands it to the registry: where the declared ranges came
/// from (`precise`: the shaders' own declarations; `picked`: the whole views a picking shader may store through), what its
/// lists read, and what its landing writes into title memory (read-backs, values).
#[derive(Default)]
pub(crate) struct Origin {
    pub(crate) precise: Vec<(usize, usize)>,
    pub(crate) picked: Vec<(usize, usize)>,
    pub(crate) reads: Vec<(usize, usize)>,
    pub(crate) lands: Vec<(usize, usize)>,
}

/// Submission `number` is a flight now, declaring `back` and reading `reads` of in-place memory: the in-place ranges (and
/// their other addresses) are in the air until it lands. The other addresses of what it declares, for the caller to put
/// in the flight's written ranges.
pub(crate) fn flight_declared(
    number: u64,
    back: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    origin: Origin,
) -> Vec<(usize, usize)> {
    if !on() {
        return Vec::new();
    }
    declaring(|| {
        let Origin {
            precise,
            picked,
            mut reads,
            lands,
        } = origin;
        // (What it will write into title memory when it lands: a later submission that reads those bytes in place waits.)
        let mut lands = lands;
        with_aliases(&mut lands);
        lands_declare(number, lands);
        let ranges = ranges_of(back);
        if ranges.is_empty() && reads.is_empty() {
            return Vec::new();
        }
        let aliases = alias_ranges(back);
        // (What it reads is read at the other addresses of those pages too.)
        for (from, to) in reads.clone() {
            alias_of(
                from,
                to,
                &crate::inplace::shown_elsewhere(from, to),
                &mut reads,
            );
        }
        in_flight_origin(number, ranges, aliases.clone(), reads, precise, picked);
        aliases
    })
}

/// Submission `number` is a flight now: the in-place ranges it declares (and the same pages at `aliases`) are in the air
/// until it is landed, and what it reads in place.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn in_flight(
    number: u64,
    ranges: Vec<(usize, usize)>,
    aliases: Vec<(usize, usize)>,
    reads: Vec<(usize, usize)>,
) {
    let precise = ranges.clone();
    in_flight_origin(number, ranges, aliases, reads, precise, Vec::new());
}

/// [`in_flight`], and where the declared ranges came from ([`Air::declare_origin`]).
pub(crate) fn in_flight_origin(
    number: u64,
    ranges: Vec<(usize, usize)>,
    aliases: Vec<(usize, usize)>,
    reads: Vec<(usize, usize)>,
    precise: Vec<(usize, usize)>,
    picked: Vec<(usize, usize)>,
) {
    if ranges.is_empty() && reads.is_empty() {
        return;
    }
    let mut air = air();
    air.declare_origin(number, ranges, aliases, reads, precise, picked);
    IN_AIR.store(air.len(), Relaxed);
    COUNT[C_FLIGHTS].fetch_add(1, Relaxed);
}

/// The flights `numbers` leave the air: their ranges.
pub(crate) fn take_landed(numbers: &[u64]) -> Vec<Landed> {
    let mut air = air();
    let done = air.land(numbers);
    IN_AIR.store(air.len(), Relaxed);
    done
}

/// The flights `numbers` have run on the card: their in-place ranges are told to everything that copies the same
/// memory, and the oracle looks at its pieces. Call after the card is done with them and before the title is told.
pub(crate) fn land(numbers: &[u64]) {
    if !any_air() {
        return;
    }
    let done = take_landed(numbers);
    if done.is_empty() {
        return;
    }
    COUNT[C_LANDED].fetch_add(done.len() as u64, Relaxed);
    let started = std::time::Instant::now();
    // (The other addresses as they were when the flight was made: the title may have remapped since.)
    let mut all: Vec<(usize, usize)> = Vec::new();
    join_into(
        &mut all,
        done.iter()
            .flat_map(|d| d.ranges.iter().chain(d.aliases.iter()).copied())
            .collect(),
    );
    let notes = if note_filter() {
        filter_notes(&all)
    } else {
        all
    };
    note_written(&notes);
    COUNT[C_NOTES + 2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    if check() {
        let (mut precise, mut picked): (Vec<(usize, usize)>, Vec<(usize, usize)>) =
            (Vec::new(), Vec::new());
        join_into(
            &mut precise,
            done.iter()
                .flat_map(|d| d.precise.iter().copied())
                .collect(),
        );
        join_into(
            &mut picked,
            done.iter().flat_map(|d| d.picked.iter().copied()).collect(),
        );
        expected(&precise);
        expected_picked(&picked);
    }
}

/// `VICTORY_INPLACE_NOTE_FILTER` (1 unless `=0`): a landing notes only the ranges that some other copy of title memory covers
/// (`shadow::overlap`); the placed textures are told of every range as before ([`crate::descriptor::host::remapped`] looks at
/// its own span first). Read once.
fn note_filter() -> bool {
    #[cfg(test)]
    if testing::NO_FILTER.load(Relaxed) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_INPLACE_NOTE_FILTER").map_or(true, |v| v.trim() != "0")
    })
}

/// The coarseness of the filter of the notes: a range is cut in pieces of this many bytes, each kept or let go.
const NOTE_CHUNK: usize = 256 << 10;

/// `ranges` (sorted, joined) cut to the chunks that a copy that is not in place covers, joined again; the rest is only told
/// to the placed textures. Counts what was let go and what the index of the copies cost.
fn filter_notes(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let built = std::time::Instant::now();
    let index = crate::shadow::overlap_index_if(|s| !s.in_place());
    COUNT[C_INDEX_US].fetch_add(built.elapsed().as_micros() as u64, Relaxed);
    let (kept, let_go) = filter_with(ranges, &index);
    COUNT[C_NOTES_SKIPPED].fetch_add(let_go.iter().map(|r| (r.1 - r.0) as u64).sum(), Relaxed);
    for &(from, to) in &let_go {
        crate::descriptor::host::remapped(from, to - from);
    }
    kept
}

/// [`filter_notes`] over `index`: the ranges kept and the ranges let go (each joined).
fn filter_with(
    ranges: &[(usize, usize)],
    index: &crate::shadow::OverlapIndex,
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let (mut kept, mut let_go): (Vec<(usize, usize)>, Vec<(usize, usize)>) =
        (Vec::new(), Vec::new());
    let push = |into: &mut Vec<(usize, usize)>, from: usize, to: usize| match into.last_mut() {
        Some(last) if last.1 == from => last.1 = to,
        _ => into.push((from, to)),
    };
    for &(from, to) in ranges {
        let mut at = from;
        while at < to {
            // (Chunks on a grid, so that two ranges in one chunk are tested alike.)
            let end = ((at / NOTE_CHUNK + 1) * NOTE_CHUNK).min(to);
            if index.others(u64::MAX, at as u64, end as u64) {
                push(&mut kept, at, end);
            } else {
                push(&mut let_go, at, end);
            }
            at = end;
        }
    }
    (kept, let_go)
}

/// Title memory `ranges` (sorted, joined) was written by the card through the title's own pages: the journal, the
/// pages' landing frames, the pages at other addresses and the textures placed there are told, as for what a landing
/// puts in beside a guard.
fn note_written(ranges: &[(usize, usize)]) {
    const PAGE: usize = 4096;
    // At most this many pages in one note (the journal's lock is held for its notes).
    const MOST: usize = 4096;
    for &(from, to) in ranges {
        let mut at = from;
        while at < to {
            let first = at / PAGE;
            let last = ((to - 1) / PAGE).min(first + MOST - 1);
            let end = ((last + 1) * PAGE).min(to);
            let pages: Vec<usize> = (first..=last).collect();
            crate::watch::landed_beside(&pages, &[(at, end - at)]);
            COUNT[C_NOTES].fetch_add(1, Relaxed);
            COUNT[C_NOTES + 1].fetch_add((end - at) as u64, Relaxed);
            at = end;
        }
    }
}

/// A submission that was waited for ran and its `back` is done with: the in-place ranges among them are told written to
/// everything that copies the same memory, and the oracle looks.
pub(crate) fn landed_sync(back: &[(Arc<Shadow>, Vec<(usize, usize)>)]) {
    let mut ranges = ranges_of(back);
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match joined.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => joined.push((from, to)),
        }
    }
    note_written(&joined);
    if check() {
        expected(&joined);
        sample(back);
    }
}

/// With [`level`] 2: whether a refresh of `[from, to)` of a copy that is not in place lies in a range a flight in the
/// air writes (the bytes the refresh reads are the card's to write); counted at 1.
pub(crate) fn refresh_under(from: usize, to: usize) -> bool {
    // (Only at level 2: at 1 the answer would change nothing and the look costs a lock for each refresh of a frame.)
    if level() < 2 || !any_air() || touching(from, to).is_none() {
        return false;
    }
    COUNT[C_REFRESH_UNDER].fetch_add(1, Relaxed);
    true
}

/// A step of ours that reads title memory `[from, to)` (a `Step::Host`) would read under a flight that declares it: it
/// waits for the flight, as a title buffer copy does.
pub(crate) fn host_read_waits(from: usize, to: usize) -> bool {
    on() && touching(from, to).is_some()
}

/// A wait for in-place flights that a step of ours caused (counted where the wait is made, not where it is asked).
pub(crate) fn count_host_wait() {
    COUNT[C_HOST_WAITS].fetch_add(1, Relaxed);
    caused();
}

thread_local! {
    /// The thread is landing flights and telling the title (the oracle looks at what it reads then).
    static LANDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, the thread is landing flights: its reads of title memory ([`crate::rawread`]) are looked at by the oracle.
pub(crate) struct Landing(bool);

pub(crate) fn landing_scope() -> Landing {
    if check() {
        LANDING.with(|l| l.set(true));
        Landing(true)
    } else {
        Landing(false)
    }
}

impl Drop for Landing {
    fn drop(&mut self) {
        if self.0 {
            LANDING.with(|l| l.set(false));
        }
    }
}

/// The oracle: a write of ours into title memory `[from, to)` by `site` while landing flights (a read-back's texels, a
/// value) into memory a LATER flight in the air reads or writes in place: a write under a reader or a second writer,
/// which a landing cannot wait out (the later flight's own declaration would have to see it). Counted with the order
/// violations, told for the first eight.
pub(crate) fn landing_write(site: crate::rawread::Site, from: usize, to: usize) {
    if !check() || !any_air() || !LANDING.with(|l| l.get()) {
        return;
    }
    let Some(number) = touching(from, to).or_else(|| touching_reads(from, to)) else {
        return;
    };
    if COUNT[C_VIOLATIONS].fetch_add(1, Relaxed) < 8 {
        tracing::warn!(
            site = ?site,
            from = format_args!("{from:#x}"),
            bytes = to - from,
            flight = number,
            "zero-copy stale: a landing wrote title memory that a later flight in the air reads or writes in place"
        );
    }
}

/// The oracle: a read of title memory `[from, to)` by `site`, made by a thread that is landing flights (the read-backs
/// and counts it copies into title memory, and reads again). A flight in the air that declares the range is a read the
/// landing cannot wait for (it is a landing: waiting for a later flight from it would wait for itself): counted, told for
/// the first eight. A flight that landed with it is not in the air any more.
pub(crate) fn reading(site: crate::rawread::Site, from: usize, to: usize) {
    if !check() || !any_air() || !LANDING.with(|l| l.get()) {
        return;
    }
    let Some(number) = touching(from, to) else {
        return;
    };
    if COUNT[C_VIOLATIONS].fetch_add(1, Relaxed) < 8 {
        tracing::warn!(
            site = ?site,
            from = format_args!("{from:#x}"),
            bytes = to - from,
            flight = number,
            "zero-copy stale: a landing read title memory that a later flight in the air writes in place (it cannot wait for it)"
        );
    }
}

/// The unordered views of in-place buffers the heap shows (the pass over the heap's buffer views), by the heap's slot:
/// (heap, slot) -> the copy and the view. Declared by every submission that runs a shader that picks its views. A slot that
/// is written again or goes takes its view with it (ZC3: the views of slots that left were never dropped).
struct Slots {
    by_slot: std::collections::BTreeMap<(usize, u32), (u64, Weak<Shadow>, usize, usize)>,
    /// The same by copy (the copy's number, the copy, its views disjoint and in order), made when asked after a change.
    views: Vec<Views>,
    dirty: bool,
}

/// By the copy's number, the copy, the views (disjoint, in order).
type Views = (u64, Weak<Shadow>, Vec<(usize, usize)>);

static SHOWN: Mutex<Slots> = Mutex::new(Slots {
    by_slot: std::collections::BTreeMap::new(),
    views: Vec::new(),
    dirty: false,
});

/// Views of one copy kept apart; more than this and they are one hull (declared whole).
const MOST_VIEWS: usize = 64;

/// What one slot of the heap showed when the pass looked at it.
pub(crate) enum Slot {
    /// An unordered view of a copy: the copy, from, to.
    Unordered(Arc<Shadow>, u64, u64),
    /// Anything else, or nothing: what the slot showed before is not shown.
    Other,
    /// A draw's table makes it: not for the pass to say (what it showed before is left as it was).
    Tabled,
}

impl Slots {
    /// Slot `key` shows `view` now (`None`: no unordered view of a copy in place).
    fn set(&mut self, key: (usize, u32), view: Option<(u64, Weak<Shadow>, usize, usize)>) {
        let changed = match view {
            Some(view) => {
                let same = self
                    .by_slot
                    .get(&key)
                    .is_some_and(|old| old.0 == view.0 && old.2 == view.2 && old.3 == view.3);
                if !same {
                    self.by_slot.insert(key, view);
                }
                !same
            }
            None => self.by_slot.remove(&key).is_some(),
        };
        self.dirty |= changed;
    }

    /// `views` made again from the slots, if something changed (the copies that are gone leave with their slots).
    fn rebuild(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.by_slot.retain(|_, v| v.1.strong_count() > 0);
        let mut by_copy: Vec<Views> = Vec::new();
        for (id, copy, from, to) in self.by_slot.values() {
            let at = match by_copy.iter().position(|v| v.0 == *id) {
                Some(at) => at,
                None => {
                    by_copy.push((*id, copy.clone(), Vec::new()));
                    by_copy.len() - 1
                }
            };
            by_copy[at].2.push((*from, *to));
        }
        for v in &mut by_copy {
            let mut joined = Vec::new();
            join_into(&mut joined, std::mem::take(&mut v.2));
            if joined.len() > MOST_VIEWS {
                joined = vec![(joined[0].0, joined[joined.len() - 1].1)];
            }
            v.2 = joined;
        }
        self.views = by_copy;
    }
}

/// The pass over the heap `heap`'s buffer views looked at `slots`; `all` if it looked at every slot of the heap (what the
/// heap showed before is forgotten first). Of in-place copies only.
pub(crate) fn shown(heap: usize, slots: Vec<(u32, Slot)>, all: bool) {
    if !on() {
        return;
    }
    let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    if all {
        let keys: Vec<(usize, u32)> = shown
            .by_slot
            .range((heap, 0)..=(heap, u32::MAX))
            .map(|(k, _)| *k)
            .collect();
        for key in keys {
            shown.set(key, None);
        }
    }
    for (index, slot) in slots {
        let view = match slot {
            Slot::Tabled => continue,
            Slot::Unordered(copy, from, to) if copy.in_place() && from < to => {
                Some((copy.id(), Arc::downgrade(&copy), from as usize, to as usize))
            }
            Slot::Unordered(..) | Slot::Other => None,
        };
        shown.set((heap, index), view);
    }
}

/// What a list that runs a shader that picks its views declares of in-place buffers: every unordered view the heap
/// shows of them (copy, address, bytes), each view and not the hull of them.
pub(crate) fn picked_ranges() -> Vec<(Arc<Shadow>, usize, usize)> {
    if !on() {
        return Vec::new();
    }
    let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    shown.rebuild();
    shown
        .views
        .iter()
        .filter_map(|s| Some((s.1.upgrade()?, &s.2)))
        .flat_map(|(copy, ranges)| ranges.iter().map(move |&(a, b)| (copy.clone(), a, b - a)))
        .collect()
}

/// A shadow copy of a piece of an in-place buffer, made when a flight that declared it landed (or of one nobody declared:
/// the oracle also looks where no flight said it writes).
struct Piece {
    shadow: Weak<Shadow>,
    at: usize,
    bytes: Vec<u8>,
    /// A flight that declared the piece has landed since the copy was made: the bytes may have changed.
    expected: bool,
    /// Only the over-declaration of a picked view has landed on it since (no shader's own declaration): ZC3.
    picked: bool,
    gpu_only: bool,
    window: bool,
}

static PIECES: Mutex<Vec<Piece>> = Mutex::new(Vec::new());

/// Pieces sampled at most (`VICTORY_ZEROCOPY_CHECK_PIECES`, 256) and their size (4 KiB); when full the oldest go.
fn most_pieces() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_ZEROCOPY_CHECK_PIECES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(256)
    })
}

const PIECE: usize = 4096;

/// Flights that declared `landed` (sorted, joined) have landed: the pieces they touch may have changed legitimately.
pub(crate) fn expected(landed: &[(usize, usize)]) {
    let mut pieces = PIECES.lock().unwrap_or_else(|e| e.into_inner());
    for piece in pieces.iter_mut() {
        let (from, to) = (piece.at, piece.at + piece.bytes.len());
        let i = landed.partition_point(|r| r.1 <= from);
        if landed.get(i).is_some_and(|r| r.0 < to) {
            piece.expected = true;
        }
    }
}

/// Flights landed with the whole views of a picking shader declared (`landed`: sorted, joined): the pieces in them may have
/// changed, and only a view of that kind explains it unless [`expected`] says more. Not a verdict: a shader that picks its
/// view by index writes where nothing can say, but it is told apart from a range some shader declared.
pub(crate) fn expected_picked(landed: &[(usize, usize)]) {
    if landed.is_empty() {
        return;
    }
    let mut pieces = PIECES.lock().unwrap_or_else(|e| e.into_inner());
    for piece in pieces.iter_mut() {
        let (from, to) = (piece.at, piece.at + piece.bytes.len());
        let i = landed.partition_point(|r| r.1 <= from);
        if landed.get(i).is_some_and(|r| r.0 < to) {
            piece.picked = true;
        }
    }
}

fn read_piece(at: usize, out: &mut [u8]) -> bool {
    crate::rawread::read(crate::rawread::Site::DiagView, at, out)
}

/// The oracle, after the flights `done` (copy, its ranges) landed and the title has not been told yet: the pieces made
/// earlier are compared with the memory now, and a piece of each landed range is copied for the next time.
pub(crate) fn sample(done: &[(Arc<Shadow>, Vec<(usize, usize)>)]) {
    if !check() {
        return;
    }
    let mut pieces = PIECES.lock().unwrap_or_else(|e| e.into_inner());
    let mut now = vec![0u8; PIECE];
    pieces.retain_mut(|piece| {
        let Some(shadow) = piece.shadow.upgrade() else {
            return false;
        };
        // (Still declared by a flight in the air: looked at when that one lands.)
        if touching(piece.at, piece.at + piece.bytes.len()).is_some() {
            return true;
        }
        if !read_piece(piece.at, &mut now[..piece.bytes.len()]) {
            return false;
        }
        COUNT[C_COMPARED].fetch_add(1, Relaxed);
        if now[..piece.bytes.len()] == piece.bytes[..] {
            piece.expected = false;
            piece.picked = false;
            return true;
        }
        if piece.expected {
            COUNT[C_EXPECTED].fetch_add(1, Relaxed);
        } else if piece.picked {
            // Only the whole-view over-declaration of a picking shader explains it: a rate, told for the first few (a write
            // nobody declared inside such a view looks like this too: the numbers say how much of the oracle's "expected"
            // that was before the origin was kept).
            if COUNT[C_PICKED].fetch_add(1, Relaxed) < 4 {
                tracing::info!(
                    at = format_args!("{:#x}", piece.at),
                    buffer = format_args!("{:#x}+{:#x}", shadow.span().0, shadow.span().1),
                    gpu_only = piece.gpu_only,
                    "zero-copy oracle: bytes changed under the over-declaration of a picked view only (no declared range of a shader covers them)"
                );
            }
        } else if piece.gpu_only {
            // No CPU writer exists for it and no declared flight landed on it: a write nobody declared.
            if COUNT[C_UNDECLARED].fetch_add(1, Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{:#x}", piece.at),
                    buffer = format_args!("{:#x}+{:#x}", shadow.span().0, shadow.span().1),
                    "zero-copy stale: bytes of a GPU-only buffer in place changed with no declared flight landed on them (an undeclared shader write)"
                );
            }
        } else if piece.window {
            // A window: the title's CPU writes it by definition, so this is a rate and not a verdict (REFRESH_CHECK
            // and the order check are the others' evidence).
            COUNT[C_WINDOW_MOVED].fetch_add(1, Relaxed);
        } else {
            // The title's own write or an undeclared one: not told apart.
            COUNT[C_MOVED].fetch_add(1, Relaxed);
        }
        let n = piece.bytes.len();
        piece.bytes.copy_from_slice(&now[..n]);
        piece.expected = false;
        piece.picked = false;
        true
    });
    // Where to take new pieces: the ranges the landed flights declared, and (where no flight said anything) the views
    // the heap shows unordered of in-place buffers and the whole span of every in-place copy that landed: an undeclared
    // write is somewhere nobody declared.
    let mut candidates: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    for (shadow, ranges) in done.iter().filter(|(s, _)| s.in_place()) {
        candidates.extend(ranges.iter().map(|&(a, b)| (shadow.clone(), a, b)));
        let (start, len) = shadow.span();
        candidates.push((shadow.clone(), start as usize, (start + len) as usize));
    }
    {
        let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        shown.rebuild();
        for (_, copy, ranges) in shown.views.iter() {
            if let Some(copy) = copy.upgrade() {
                candidates.extend(ranges.iter().map(|&(a, b)| (copy.clone(), a, b)));
            }
        }
    }
    static TURN: AtomicU64 = AtomicU64::new(0);
    if !candidates.is_empty() {
        // A few new pieces a landing, from a different candidate each time; when full, the oldest are let go.
        for _ in 0..8usize.min(candidates.len()) {
            let turn = TURN.fetch_add(1, Relaxed) as usize;
            let (shadow, from, to) = &candidates[turn % candidates.len()];
            let first = from.div_ceil(PIECE) * PIECE;
            if first + PIECE > *to {
                continue;
            }
            let count = (to - first) / PIECE;
            let at = first + (turn / candidates.len() * 7919 + turn) % count * PIECE;
            if touching(at, at + PIECE).is_some() || pieces.iter().any(|p| p.at == at) {
                continue;
            }
            let mut bytes = vec![0u8; PIECE];
            if read_piece(at, &mut bytes) {
                if pieces.len() >= most_pieces().max(1) {
                    pieces.remove(0);
                }
                pieces.push(Piece {
                    shadow: Arc::downgrade(shadow),
                    at,
                    bytes,
                    expected: false,
                    picked: false,
                    gpu_only: shadow.gpu_only(),
                    window: shadow.is_window(),
                });
                COUNT[C_SAMPLED].fetch_add(1, Relaxed);
            }
        }
    }
}

/// Windows made as copies (not in place) by the memory they lie in: private memory (no view holds its first byte), one run
/// of one section (the in-place stage for views can take it), views otherwise (scattered over sections or with holes);
/// each as (count, bytes).
static WINDOWS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A window `[start, start + len)` of title memory outside buffers is made as a copy: counted by the kind of memory (the
/// census that says which stage of in-place windows can reach how many MB: `VICTORY_INPLACE_VIEWS` or private only).
pub(crate) fn window_made(start: u64, len: u64) {
    if crate::inplace::level() == 0 && crate::inplace::zero_level() == 0 {
        return;
    }
    let kind = match crate::inplace::cover(start as usize, len as usize) {
        crate::inplace::Cover::None => 0,
        crate::inplace::Cover::Run(..) => 1,
        _ => 2,
    };
    WINDOWS[kind * 2].fetch_add(1, Relaxed);
    WINDOWS[kind * 2 + 1].fetch_add(len, Relaxed);
}

/// The line of [`window_made`], every ten seconds while something is in place.
pub(crate) fn say_windows() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let w: Vec<u64> = WINDOWS.iter().map(|c| c.load(Relaxed)).collect();
    tracing::info!(
        "windows made as copies, by the memory they lie in (the census of in-place windows): private memory {} ({} MB),          one run of one section {} ({} MB), other view memory {} ({} MB)",
        w[0],
        w[1] >> 20,
        w[2],
        w[3] >> 20,
        w[4],
        w[5] >> 20
    );
}

/// The line every ten seconds while the protocol is on.
pub(crate) fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static COSTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let c: Vec<u64> = COUNT.iter().map(|c| c.load(Relaxed)).collect();
    tracing::info!(
        "in-place writes (VICTORY_INPLACE_WRITES={}): {} shader writes declared into in-place buffers, {} MB; {} flights declared them, {} landed,          {} landing notes of {} MB took {} ms (the filter of notes to ranges another copy covers let go {} MB; the index of copies took {} ms); {} pages shown in more than 64 places declared at each; steps of ours that waited for them {}, refreshes of other copies under a flight {} (waiting at 2);          oracle {}: {} order violations (must be 0); {} pieces sampled, {} compared, {} changed after a declared landing, {} changed under a picked view's over-declaration only (a rate),          {} changed with none in a GPU-only buffer (must be 0), {} changed with none in another buffer, {} in a window (the title's CPU writes included: rates, not verdicts);          CPU writes of ours held for a flight that reads in place {}",
        level(),
        c[C_DECLARED],
        c[C_DECLARED + 1] >> 20,
        c[C_FLIGHTS],
        c[C_LANDED],
        c[C_NOTES],
        c[C_NOTES + 1] >> 20,
        c[C_NOTES + 2] / 1000,
        c[C_NOTES_SKIPPED] >> 20,
        c[C_INDEX_US] / 1000,
        c[C_MANY_VIEWS],
        c[C_HOST_WAITS],
        c[C_REFRESH_UNDER],
        if check() { "on" } else { "off" },
        c[C_VIOLATIONS],
        c[C_SAMPLED],
        c[C_COMPARED],
        c[C_EXPECTED],
        c[C_PICKED],
        c[C_UNDECLARED],
        c[C_MOVED],
        c[C_WINDOW_MOVED],
        c[C_WRITES_UNDER_READ]
    );
    // The CPU the machinery costs the thread that prepares submissions, per frame since the line before, and since the start:
    // the declaration (walk of the steps for what they read, aliases, registries), the locked looks the steps' rules make
    // (one in 64 timed), the waits those rules and the landing targets caused. The saving is another row's to say
    // (`that thread worked` of the A/B pair); this is the price, readable without the oracle or REFRESH_CHECK.
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAMES.swap(frame, Relaxed)).max(1);
    let (declare, judge, rule, lands) = (
        c[C_DECLARE_NS] / 1000,
        c[C_JUDGE_NS] / 1000,
        c[C_RULE_US],
        c[C_LANDS_US],
    );
    let was = [0, 1, 2, 3].map(|i| COSTS[i].swap([declare, judge, rule, lands][i], Relaxed));
    let per = |now: u64, before: u64| now.saturating_sub(before) as f64 / 1000.0 / frames as f64;
    let total = |now: u64| now as f64 / 1000.0 / frame.max(1) as f64;
    tracing::info!(
        "in-place machinery CPU (VICTORY_INPLACE_WRITES={}), ms a frame over the last {} frames (since the start): declaring {:.3} ({:.3}), judging steps {:.3} ({:.3}) [{} locked looks],          waits caused by a rule of the protocol {:.3} ({:.3}) [{} waits], waits for earlier landings' writes into title memory {:.3} ({:.3}) [{} waits, {} MB of landing targets declared]; sum {:.3} ({:.3})",
        level(),
        frames,
        per(declare, was[0]),
        total(declare),
        per(judge, was[1]),
        total(judge),
        c[C_JUDGE_N],
        per(rule, was[2]),
        total(rule),
        c[C_RULE_WAITS],
        per(lands, was[3]),
        total(lands),
        c[C_LANDS_WAITS],
        c[C_LANDS_DECLARED] >> 20,
        per(declare + judge + rule + lands, was.iter().sum()),
        total(declare + judge + rule + lands)
    );
}

/// What the tests of other modules need: the protocol on at a level, the oracle on, the counters.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU8};

    pub(crate) static LEVEL: AtomicU8 = AtomicU8::new(0);
    pub(crate) static CHECK: AtomicBool = AtomicBool::new(false);
    pub(crate) static NO_FILTER: AtomicBool = AtomicBool::new(false);
    static TURN: Mutex<()> = Mutex::new(());

    /// While alive: the protocol is at `level`, the oracle on if `check`; one test at a time holds it.
    pub(crate) struct On(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    pub(crate) fn on(level: u8, check: bool) -> On {
        let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        LEVEL.store(level, Relaxed);
        CHECK.store(check, Relaxed);
        On(turn)
    }

    impl Drop for On {
        fn drop(&mut self) {
            LEVEL.store(0, Relaxed);
            CHECK.store(false, Relaxed);
        }
    }

    /// The oracle's counters: pieces sampled, compared, changed after a declared landing, changed with none in a GPU-only
    /// buffer, changed with none in another, order violations.
    pub(crate) fn oracle() -> [u64; 6] {
        [
            C_SAMPLED,
            C_COMPARED,
            C_EXPECTED,
            C_UNDECLARED,
            C_MOVED,
            C_VIOLATIONS,
        ]
        .map(|i| COUNT[i].load(Relaxed))
    }

    /// Pieces that changed with only a picked view's over-declaration landed on them.
    pub(crate) fn picked_changes() -> u64 {
        COUNT[C_PICKED].load(Relaxed)
    }

    /// The pieces the oracle keeps are dropped (tests are one process).
    pub(crate) fn forget_pieces() {
        PIECES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_is_in_the_air_from_its_flight_to_its_landing() {
        let mut air = Air::default();
        air.declare(
            7,
            vec![(0x1000, 0x2000), (0x1800, 0x3000), (0x9000, 0x9100)],
        );
        assert_eq!(
            air.flights[0].ranges,
            [(0x1000, 0x3000), (0x9000, 0x9100)],
            "joined within a flight"
        );
        assert_eq!(air.touching(0x2fff, 0x3001), Some(7));
        assert_eq!(
            air.touching(0x3000, 0x4000),
            None,
            "the end is not in the range"
        );
        assert_eq!(air.touching(0x0, 0x1000), None);
        assert_eq!(air.touching(0x90ff, 0x9200), Some(7));
        let done = air.land(&[7]);
        assert_eq!(done.len(), 1);
        assert_eq!(
            air.touching(0x1000, 0x3000),
            None,
            "landed: the read goes on"
        );
        assert_eq!(air.len(), 0);
    }

    #[test]
    fn a_range_two_flights_declare_waits_for_the_newer_and_is_free_when_both_landed() {
        let mut air = Air::default();
        air.declare(10, vec![(100, 200)]);
        air.declare(11, vec![(150, 250)]);
        air.declare(12, vec![(900, 950)]);
        assert_eq!(
            air.touching(160, 170),
            Some(11),
            "the newest flight that declares it"
        );
        assert_eq!(air.touching(120, 130), Some(10));
        air.land(&[10]);
        assert_eq!(
            air.touching(120, 130),
            None,
            "only flight 10 declared it and it landed"
        );
        assert_eq!(
            air.touching(160, 170),
            Some(11),
            "flight 11 still holds the shared part"
        );
        air.land(&[11, 12]);
        assert_eq!(air.len(), 0);
    }

    #[test]
    fn a_range_is_also_in_the_air_at_the_other_addresses_of_its_pages() {
        const K64: usize = 64 << 10;
        let (a, b) = (0x4000_0000usize, 0x9000_0000usize);
        // Pages 1 and 2 of the range are shown again at `b` and at `b + 5 pages` (the third at nowhere else).
        let shown = vec![
            (a + K64, vec![b, b + 5 * K64]),
            (a + 2 * K64, vec![b + K64]),
        ];
        let mut out = Vec::new();
        alias_of(a + K64 / 2, a + 2 * K64 + 16, &shown, &mut out);
        assert_eq!(
            out,
            [
                (b, b + K64),
                (b + 5 * K64, b + 6 * K64),
                (b + K64, b + K64 + 16)
            ],
            "cut to the range, shifted"
        );
        out.clear();
        alias_of(a, a + K64, &shown, &mut out);
        assert!(out.is_empty(), "the page before the shown ones");
        // What the flight declares and where else the pages are: all of it is in the air.
        let mut air = Air::default();
        let ranges = vec![(a + K64 / 2, a + 2 * K64 + 16)];
        let mut aliases = Vec::new();
        alias_of(a + K64 / 2, a + 2 * K64 + 16, &shown, &mut aliases);
        air.declare_with(6, ranges, aliases, Vec::new());
        assert_eq!(air.land(&[7]).len(), 0);
        assert_eq!(
            air.touching(b + 8, b + 9),
            Some(6),
            "a read at the other address waits"
        );
        assert_eq!(air.touching(b + 2 * K64, b + 3 * K64), None);
        let done = air.land(&[6]);
        assert_eq!(
            done[0].ranges,
            [(a + K64 / 2, a + 2 * K64 + 16)],
            "what is told written is the flight's own ranges"
        );
        assert_eq!(air.touching(b + 8, b + 9), None);
    }

    #[test]
    fn a_flight_that_only_reads_in_place_holds_writes_and_not_reads() {
        let mut air = Air::default();
        air.declare_with(21, Vec::new(), Vec::new(), vec![(100, 200), (150, 300)]);
        assert_eq!(air.len(), 1, "a flight with only reads is in the air");
        assert_eq!(
            air.touching_reads(250, 260),
            Some(21),
            "a write there would be under a reader"
        );
        assert_eq!(air.touching_reads(300, 310), None);
        assert_eq!(
            air.touching(250, 260),
            None,
            "nothing declared written: a read of it goes on"
        );
        air.declare_with(22, vec![(500, 600)], Vec::new(), vec![(580, 700)]);
        assert_eq!(air.touching_reads(650, 651), Some(22));
        assert_eq!(air.touching(650, 651), None);
        let done = air.land(&[21, 22]);
        assert_eq!(done.len(), 2);
        assert_eq!(air.touching_reads(250, 260), None, "landed");
    }

    #[test]
    fn a_flight_with_nothing_in_place_is_not_registered() {
        let mut air = Air::default();
        air.declare(1, Vec::new());
        air.declare(2, vec![(5, 5)]);
        assert_eq!(air.len(), 0);
    }

    #[test]
    fn the_registry_the_steps_ask_is_in_the_air_from_in_flight_to_landing() {
        // (The numbers and addresses are this test's own: the registry is the process's.)
        let base = 0x7a00_0000_0000usize;
        in_flight(
            9_000_001,
            vec![(base, base + 0x4000), (base + 0x10000, base + 0x10010)],
            Vec::new(),
            Vec::new(),
        );
        in_flight(
            9_000_002,
            vec![(base + 0x3000, base + 0x5000)],
            Vec::new(),
            Vec::new(),
        );
        assert!(any_air());
        assert_eq!(
            touching(base + 0x3800, base + 0x3801),
            Some(9_000_002),
            "the newer flight holds the shared part"
        );
        assert_eq!(touching(base + 0x1000, base + 0x2000), Some(9_000_001));
        assert_eq!(
            touching(base + 0x5000, base + 0x6000),
            None,
            "past the last range"
        );
        // The older one lands first, in the line's order: the part only it declared is free, the shared part is not.
        let first = take_landed(&[9_000_001]);
        assert_eq!(first.len(), 1);
        assert_eq!(touching(base + 0x1000, base + 0x2000), None);
        assert_eq!(touching(base + 0x3800, base + 0x3801), Some(9_000_002));
        assert_eq!(
            touching(base + 0x10000, base + 0x10001),
            None,
            "the second range of the first flight went with it"
        );
        take_landed(&[9_000_002]);
        assert_eq!(touching(base + 0x3800, base + 0x3801), None);
    }

    #[test]
    fn a_flight_that_declares_twice_is_one_flight() {
        let mut air = Air::default();
        air.declare(3, vec![(0, 10)]);
        air.declare(3, vec![(5, 20), (40, 50)]);
        assert_eq!(air.len(), 1);
        assert_eq!(air.flights[0].ranges, [(0, 20), (40, 50)]);
        assert_eq!(air.land(&[4]).len(), 0, "another number lands nothing");
        assert_eq!(air.land(&[3]).len(), 1);
    }

    #[test]
    fn a_landing_target_holds_a_later_read_until_its_flight_has_finished() {
        let _on = testing::on(1, false);
        let base = 0x7d00_0000_0000usize;
        lands_declare(
            9_500_001,
            vec![(base + 0x100, base + 0x180), (base + 0x1000, base + 0x1040)],
        );
        lands_declare(9_500_002, vec![(base + 0x9000, base + 0x9008)]);
        assert!(any_lands());
        // Flight 9,500,001 has not finished: what it puts in title memory is not there yet.
        assert!(
            lands_hold_at(&[(base + 0x17f, base + 0x200)], 9_499_999),
            "reads its last byte"
        );
        assert!(
            lands_hold_at(&[(base, base + 0x101)], 9_499_999),
            "reads its first"
        );
        assert!(
            !lands_hold_at(&[(base + 0x180, base + 0x1000)], 9_499_999),
            "the end is not in the range"
        );
        assert!(
            !lands_hold_at(&[(base, base + 0x100)], 9_499_999),
            "before it"
        );
        assert!(!lands_hold_at(&[], 9_499_999), "reads nothing");
        assert!(
            lands_hold_at(&[(base + 0x9004, base + 0x9005)], 9_500_001),
            "the other flight has not finished"
        );
        // The first has finished (the landing told the title): its bytes are in.
        assert!(!lands_hold_at(&[(base + 0x100, base + 0x180)], 9_500_001));
        assert!(
            !lands_hold_at(&[(base + 0x9000, base + 0x9008)], 9_500_002),
            "both finished"
        );
    }

    #[test]
    fn lists_that_land_into_what_the_next_part_reads_or_host_reads_what_they_write_are_not_joined()
    {
        let _on = testing::on(1, false);
        let none = || -> Vec<(usize, usize)> { Vec::new() };
        let written = [(0x1000usize, 0x2000usize)];
        // S3-1: a step of ours that runs at preparing reads what a list in front writes in place.
        assert!(refuses_join(&written, &mut Vec::new(), &none, &|| vec![(
            0x1fff, 0x2100
        )]));
        assert!(
            !refuses_join(&written, &mut Vec::new(), &none, &|| vec![(0x2000, 0x2100)]),
            "past the end"
        );
        assert!(
            !refuses_join(&[], &mut Vec::new(), &none, &|| vec![(0x1000, 0x2000)]),
            "nothing written in place"
        );
        // S2-7 in one submission: the next part reads or writes in place what a list in front lands afterwards.
        let mut lands = vec![(0x5000usize, 0x5040usize), (0x5020, 0x5100)];
        assert!(refuses_join(
            &[],
            &mut lands,
            &|| vec![(0x50ff, 0x5101)],
            &none
        ));
        let mut lands = vec![(0x5000usize, 0x5040usize)];
        assert!(
            !refuses_join(
                &[],
                &mut lands,
                &|| vec![(0x5040, 0x6000), (0x0, 0x5000)],
                &none
            ),
            "beside it"
        );
        let mut lands = vec![(0x5000usize, 0x5040usize)];
        assert!(
            !refuses_join(&[], &mut lands, &none, &|| vec![(0x5000, 0x5040)]),
            "a host step is judged by what shaders write, not by what lands"
        );
        let mut lands = Vec::new();
        assert!(
            !refuses_join(&[], &mut lands, &|| vec![(0, usize::MAX)], &none),
            "nothing lands"
        );
    }

    #[test]
    fn a_slot_of_the_heap_that_left_takes_its_view_and_the_views_of_one_heap_are_forgotten_by_that_heap()
     {
        let mut slots = Slots {
            by_slot: Default::default(),
            views: Vec::new(),
            dirty: false,
        };
        // (Slots hold the copy by `Weak`; one that is gone is let go with its slots: only the by-slot map is looked at here.)
        let view = |id: u64, from: usize, to: usize| Some((id, Weak::new(), from, to));
        slots.set((1, 5), view(7, 0x1000, 0x2000));
        slots.set((1, 6), view(7, 0x3000, 0x4000));
        slots.set((2, 5), view(7, 0x9000, 0xa000));
        assert_eq!(slots.by_slot.len(), 3);
        // The same view again is not a change; another is.
        slots.dirty = false;
        slots.set((1, 5), view(7, 0x1000, 0x2000));
        assert!(!slots.dirty);
        slots.set((1, 5), view(7, 0x1000, 0x2800));
        assert!(slots.dirty);
        // The slot is written with something else: its view goes, the others stay.
        slots.set((1, 5), None);
        assert_eq!(
            slots.by_slot.keys().copied().collect::<Vec<_>>(),
            [(1, 6), (2, 5)]
        );
        // Nothing to take away: not a change.
        slots.dirty = false;
        slots.set((1, 5), None);
        assert!(!slots.dirty);
    }

    #[test]
    fn views_of_a_copy_are_kept_apart_and_made_one_hull_past_the_most() {
        let mut v = Vec::new();
        join_into(
            &mut v,
            vec![(0x1000, 0x2000), (0x1800, 0x2800), (0x9000, 0x9100)],
        );
        assert_eq!(
            v,
            [(0x1000, 0x2800), (0x9000, 0x9100)],
            "each disjoint view, not the hull between them"
        );
    }

    #[test]
    fn the_origin_of_a_declaration_comes_back_at_landing() {
        let mut air = Air::default();
        // A shader's own range and the whole view of a picking shader, partly the same bytes.
        air.declare_origin(
            31,
            vec![(100, 300), (1000, 2000)],
            Vec::new(),
            Vec::new(),
            vec![(100, 300)],
            vec![(250, 300), (1000, 2000)],
        );
        let done = air.land(&[31]);
        assert_eq!(done.len(), 1);
        let d = &done[0];
        assert_eq!(d.number, 31);
        assert_eq!(d.ranges, [(100, 300), (1000, 2000)]);
        assert_eq!(d.precise, [(100, 300)], "what a shader declared");
        assert_eq!(
            d.picked,
            [(250, 300), (1000, 2000)],
            "what only the over-declaration holds"
        );
        // With no origin said the whole declaration is the shaders' own.
        air.declare(32, vec![(5, 9)]);
        let done = air.land(&[32]);
        assert_eq!(
            (done[0].precise.clone(), done[0].picked.clone()),
            (vec![(5, 9)], Vec::new())
        );
    }

    #[test]
    fn the_filter_of_notes_keeps_the_chunks_another_copy_covers_and_lets_the_rest_go() {
        use crate::shadow::OverlapIndex;
        let c = NOTE_CHUNK;
        // One other copy covers the second chunk of the first range and a byte of the third range.
        let index = OverlapIndex::of(vec![
            (c as u64 + 10, c as u64 + 20, 1),
            (10 * c as u64 + 5, 10 * c as u64 + 6, 2),
        ]);
        let ranges = vec![(0, 3 * c), (7 * c + 1, 7 * c + 5), (10 * c, 10 * c + 100)];
        let (kept, let_go) = filter_with(&ranges, &index);
        assert_eq!(kept, [(c, 2 * c), (10 * c, 10 * c + 100)]);
        assert_eq!(let_go, [(0, c), (2 * c, 3 * c), (7 * c + 1, 7 * c + 5)]);
        // Every byte is in one or the other.
        let total = |r: &[(usize, usize)]| r.iter().map(|x| x.1 - x.0).sum::<usize>();
        assert_eq!(total(&kept) + total(&let_go), total(&ranges));
        // No copy at all: nothing is noted, everything is told to the textures.
        let (kept, let_go) = filter_with(&ranges, &OverlapIndex::of(Vec::new()));
        assert!(kept.is_empty());
        assert_eq!(total(&let_go), total(&ranges));
        // Chunks that touch are one range.
        let all = OverlapIndex::of(vec![(0, 100 * c as u64, 3)]);
        assert_eq!(filter_with(&[(5, 4 * c + 7)], &all).0, [(5, 4 * c + 7)]);
    }
}

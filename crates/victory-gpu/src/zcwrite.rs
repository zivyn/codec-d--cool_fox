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
static COUNT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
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
/// them at (`aliases`: a step that reads title memory there waits too; nothing is told written there beyond what
/// [`note_written`] expands itself).
#[derive(Default, Debug)]
struct Declares {
    number: u64,
    ranges: Vec<(usize, usize)>,
    aliases: Vec<(usize, usize)>,
}

/// The in-place ranges the flights in the air declare, by the flight's number (the submission's): sorted and joined
/// within a flight. The registry is the flights' own bookkeeping seen from the in-place memory; the line's `written`
/// has the same ranges (with the copies' ones) and is what the rules that existed wait on.
#[derive(Default, Debug)]
pub(crate) struct Air {
    flights: Vec<Declares>,
}

impl Air {
    /// Flight `number` is in the air and declares `ranges` of in-place memory.
    pub(crate) fn declare(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.declare_with(number, ranges, Vec::new());
    }

    /// [`Air::declare`], and the same pages at `aliases`.
    pub(crate) fn declare_with(
        &mut self,
        number: u64,
        ranges: Vec<(usize, usize)>,
        aliases: Vec<(usize, usize)>,
    ) {
        if !ranges.iter().any(|r| r.0 < r.1) {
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
    }

    /// The flights `numbers` have landed: their ranges, by flight.
    pub(crate) fn land(&mut self, numbers: &[u64]) -> Vec<(u64, Vec<(usize, usize)>)> {
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.flights.len() {
            if numbers.contains(&self.flights[i].number) {
                let f = self.flights.remove(i);
                done.push((f.number, f.ranges));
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

    pub(crate) fn len(&self) -> usize {
        self.flights.len()
    }
}

static AIR: Mutex<Air> = Mutex::new(Air {
    flights: Vec::new(),
});
/// Flights in [`AIR`], for the look that costs a load.
static IN_AIR: AtomicUsize = AtomicUsize::new(0);

fn air() -> std::sync::MutexGuard<'static, Air> {
    AIR.lock().unwrap_or_else(|e| e.into_inner())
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
    air().touching(from, to)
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
        }
    }
    out
}

/// Submission `number` is a flight now, declaring `back`: the in-place ranges (and their other addresses) are in the air
/// until it lands. The other addresses, for the caller to put in the flight's written ranges.
pub(crate) fn flight_declared(
    number: u64,
    back: &[(Arc<Shadow>, Vec<(usize, usize)>)],
) -> Vec<(usize, usize)> {
    let ranges = ranges_of(back);
    if ranges.is_empty() {
        return Vec::new();
    }
    let aliases = alias_ranges(back);
    in_flight(number, ranges, aliases.clone());
    aliases
}

/// Submission `number` is a flight now: the in-place ranges it declares (and the same pages at `aliases`) are in the air
/// until it is landed.
pub(crate) fn in_flight(number: u64, ranges: Vec<(usize, usize)>, aliases: Vec<(usize, usize)>) {
    if ranges.is_empty() {
        return;
    }
    let mut air = air();
    air.declare_with(number, ranges, aliases);
    IN_AIR.store(air.len(), Relaxed);
    COUNT[C_FLIGHTS].fetch_add(1, Relaxed);
}

/// The flights `numbers` leave the air: their ranges.
pub(crate) fn take_landed(numbers: &[u64]) -> Vec<(u64, Vec<(usize, usize)>)> {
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
    let mut all: Vec<(usize, usize)> = done.iter().flat_map(|(_, r)| r.iter().copied()).collect();
    all.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(all.len());
    for (from, to) in all {
        match joined.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => joined.push((from, to)),
        }
    }
    note_written(&joined);
    COUNT[C_NOTES + 2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    if check() {
        expected(&joined);
    }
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
    if !any_air() || touching(from, to).is_none() {
        return false;
    }
    COUNT[C_REFRESH_UNDER].fetch_add(1, Relaxed);
    level() > 1
}

/// A step of ours that reads title memory `[from, to)` (a `Step::Host`) would read under a flight that declares it: it
/// waits for the flight, as a title buffer copy does.
pub(crate) fn host_read_waits(from: usize, to: usize) -> bool {
    if !on() || touching(from, to).is_none() {
        return false;
    }
    COUNT[C_HOST_WAITS].fetch_add(1, Relaxed);
    true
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

/// The unordered views of in-place buffers the heap shows (the pass over the heap's buffer views): by the copy's number,
/// the copy, the range. Declared whole by every submission that runs a shader that picks its views.
static SHOWN: Mutex<Vec<(u64, Weak<Shadow>, usize, usize)>> = Mutex::new(Vec::new());

/// The pass over the heap's buffer views found unordered views of copies (`views`: copy, from, to); `all` if those are all
/// there are. Of in-place copies only.
pub(crate) fn shown(views: &[(Arc<Shadow>, u64, u64)], all: bool) {
    if !on() {
        return;
    }
    let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    if all {
        shown.clear();
    }
    for (copy, from, to) in views.iter().filter(|v| v.0.in_place() && v.1 < v.2) {
        match shown.iter_mut().find(|s| s.0 == copy.id()) {
            Some(s) => (s.2, s.3) = (s.2.min(*from as usize), s.3.max(*to as usize)),
            None => shown.push((
                copy.id(),
                Arc::downgrade(copy),
                *from as usize,
                *to as usize,
            )),
        }
    }
    shown.retain(|s| s.1.strong_count() > 0);
}

/// What a list that runs a shader that picks its views declares of in-place buffers: every unordered view the heap
/// shows of them, whole (copy, address, bytes).
pub(crate) fn picked_ranges() -> Vec<(Arc<Shadow>, usize, usize)> {
    if !on() {
        return Vec::new();
    }
    let shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    shown
        .iter()
        .filter_map(|s| Some((s.1.upgrade()?, s.2, s.3 - s.2)))
        .collect()
}

/// A shadow copy of a piece of an in-place buffer, made when a flight that declared it landed.
struct Piece {
    shadow: Weak<Shadow>,
    at: usize,
    bytes: Vec<u8>,
    /// A flight that declared the piece has landed since the copy was made: the bytes may have changed.
    expected: bool,
    gpu_only: bool,
}

static PIECES: Mutex<Vec<Piece>> = Mutex::new(Vec::new());

/// Pieces sampled at most (`VICTORY_ZEROCOPY_CHECK_PIECES`, 256) and their size (4 KiB).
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
            return true;
        }
        if piece.expected {
            COUNT[C_EXPECTED].fetch_add(1, Relaxed);
        } else if piece.gpu_only {
            // No CPU writer exists for it and no declared flight landed on it: a write nobody declared.
            if COUNT[C_UNDECLARED].fetch_add(1, Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{:#x}", piece.at),
                    buffer = format_args!("{:#x}+{:#x}", shadow.span().0, shadow.span().1),
                    "zero-copy stale: bytes of a GPU-only buffer in place changed with no declared flight landed on them (an undeclared shader write)"
                );
            }
        } else {
            // The title's own write or an undeclared one: not told apart.
            COUNT[C_MOVED].fetch_add(1, Relaxed);
        }
        let n = piece.bytes.len();
        piece.bytes.copy_from_slice(&now[..n]);
        piece.expected = false;
        true
    });
    let room = most_pieces().saturating_sub(pieces.len());
    let mut made = 0;
    static TURN: AtomicU64 = AtomicU64::new(0);
    for (shadow, ranges) in done.iter().filter(|(s, _)| s.in_place()) {
        for &(from, to) in ranges {
            if made >= room {
                break;
            }
            // One piece of the range, a different one each time.
            let first = from.div_ceil(PIECE) * PIECE;
            if first + PIECE > to {
                continue;
            }
            let count = (to - first) / PIECE;
            let at = first + (TURN.fetch_add(1, Relaxed) as usize % count) * PIECE;
            if touching(at, at + PIECE).is_some() || pieces.iter().any(|p| p.at == at) {
                continue;
            }
            let mut bytes = vec![0u8; PIECE];
            if read_piece(at, &mut bytes) {
                pieces.push(Piece {
                    shadow: Arc::downgrade(shadow),
                    at,
                    bytes,
                    expected: false,
                    gpu_only: shadow.gpu_only(),
                });
                made += 1;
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
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let c: Vec<u64> = COUNT.iter().map(|c| c.load(Relaxed)).collect();
    tracing::info!(
        "in-place writes (VICTORY_INPLACE_WRITES={}): {} shader writes declared into in-place buffers, {} MB; {} flights declared them, {} landed, \
         {} landing notes of {} MB took {} ms; steps of ours that waited for them {}, refreshes of other copies under a flight {} (waiting at 2); \
         oracle {}: {} order violations (must be 0); {} pieces sampled, {} compared, {} changed after a declared landing, \
         {} changed with none in a GPU-only buffer (must be 0), {} changed with none in another buffer (the title's CPU writes included)",
        level(),
        c[C_DECLARED],
        c[C_DECLARED + 1] >> 20,
        c[C_FLIGHTS],
        c[C_LANDED],
        c[C_NOTES],
        c[C_NOTES + 1] >> 20,
        c[C_NOTES + 2] / 1000,
        c[C_HOST_WAITS],
        c[C_REFRESH_UNDER],
        if check() { "on" } else { "off" },
        c[C_VIOLATIONS],
        c[C_SAMPLED],
        c[C_COMPARED],
        c[C_EXPECTED],
        c[C_UNDECLARED],
        c[C_MOVED]
    );
}

/// What the tests of other modules need: the protocol on at a level, the oracle on, the counters.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU8};

    pub(crate) static LEVEL: AtomicU8 = AtomicU8::new(0);
    pub(crate) static CHECK: AtomicBool = AtomicBool::new(false);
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
        air.declare_with(6, ranges, aliases);
        assert_eq!(air.land(&[7]).len(), 0);
        assert_eq!(
            air.touching(b + 8, b + 9),
            Some(6),
            "a read at the other address waits"
        );
        assert_eq!(air.touching(b + 2 * K64, b + 3 * K64), None);
        let done = air.land(&[6]);
        assert_eq!(
            done[0].1,
            [(a + K64 / 2, a + 2 * K64 + 16)],
            "what is told written is the flight's own ranges"
        );
        assert_eq!(air.touching(b + 8, b + 9), None);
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
        );
        in_flight(9_000_002, vec![(base + 0x3000, base + 0x5000)], Vec::new());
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
}

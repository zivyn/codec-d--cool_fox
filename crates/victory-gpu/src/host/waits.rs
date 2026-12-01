//! What the lane waits for, per frame: the time of the thread that prepares submissions (`victory-submit`) that it
//! spent blocked, by the reason, and for whom, as lines of the frame-rate meter.
//!
//! The timeline (`VICTORY_TIMELINE`) sees the waits that go through `WaitOnAddress` (a `Mutex`, a `Condvar`) and not those
//! of a `RwLock` (the journal's, a copy's `merging`), and the lines of the write trackers count the waits of all
//! threads, the title's faults among them. This counts the lane's own, whatever the lock, at the places where it can
//! block: the claim on a range being asked about, the journal, the guards' stripes, the locks of a copy it puts the
//! title's bytes into, the joins of the work it gave to other threads, the flights it waits for (by what it needs them
//! for, and split by whether the card still runs them or the relay thread is landing them), the heaps' records, the
//! batch turn of a pool of kept threads, the submission lock, the join of stage A, a direct wait for a fence, and the
//! present path. The time the lane spends with nothing to do (the title has not submitted, the lists are not translated, a
//! fence or value is not met) is counted apart, as idle: it is not in the lane's "worked".
//!
//! Each wait has a reason ([`Wait`]), a duration, and the one it waited for ([`Who`]: a thread group, the card, a lock's
//! holders). Per reason the frame line gives how many waits, the time, the time by who, and percentiles: of each wait
//! (log2 bins, the upper edge) and of the lane's total in a frame (from present to present).
//!
//! Only blocked time is counted: a lock taken at once, or a join with nothing left to wait for, costs one failed
//! `try_lock` or one look at a counter. The switch is `VICTORY_LANE_WAITS` (on in diagnostics builds, `=0` off, `=1`
//! on in any build); a thread that is not the lane pays one thread-local read.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

mod kept;
pub(crate) use kept::{Site, classify, pages_overlap, units, units_for};

/// What the lane waits for. The idle kinds are last (see [`Wait::idle`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Wait {
    /// The claim on a range of title memory that another asking is at ([`crate::watch`]'s `Asking`).
    Hold,
    /// The journal of what the title wrote (a `RwLock`).
    Journal,
    /// A stripe of the guards.
    Guards,
    /// The locks of a copy the title's bytes are put into under shader writes (`Shadow::merging`, `before`): a landing of that
    /// copy holds them.
    CopyLocks,
    /// The end of the refreshes of copies the lane gave to the kept threads (`refresh_front`, a flush).
    JoinRefresh,
    /// The end of the pages compared on the threads kept for landing (`land::each_under`).
    JoinUnder,
    /// The end of the snapshots given to the kept threads.
    JoinSnapshots,
    /// The end of any other work given to the kept threads.
    JoinOther,
    /// Flights, for everything: a present, the sweep, a step of ours, a synchronous submission, the card having run
    /// them, bottom-of-pipe writes.
    Flights,
    /// The heaps' records.
    Heaps,
    /// Flights, until a memory value the title waits for is met.
    FlightsValue,
    /// Flights, until title memory that changed under shader writes can be put in.
    FlightsStale,
    /// Flights, until title memory a submission reads (a fill of upload memory, a buffer copy, a texture) is landed.
    FlightsRead,
    /// Flights, until there are fewer lists in the air.
    FlightsMost,
    /// Flights, for a blocking fence wait of the title's.
    FlightsFence,
    /// The turn at a pool of kept threads: another batch is at it (`land::Pool::each`).
    PoolTurn,
    /// The submission lock (`Host::submitted`).
    SubmitLock,
    /// The join of the thread of stage A (`VICTORY_STAGE_A`).
    StageA,
    /// A direct wait for the card's fence (flights not landed by the relay).
    CardFence,
    /// The present path (`show_planes`): the display's call.
    Present,
    /// Idle: nothing in the line (the title has not submitted).
    IdleTitle,
    /// Idle: the first entry stands at lists that are not translated yet.
    IdleTranslate,
    /// Idle: the first entry stands at a fence or a memory value not met.
    IdleGate,
}

const KINDS: usize = 23;
/// How many kinds there are (`crate::crit` keeps a table of them: a test holds the two together).
#[cfg(test)]
pub(crate) const KIND_COUNT: usize = KINDS;
/// The first idle kind.
const IDLE_FROM: usize = Wait::IdleTitle as usize;

impl Wait {
    /// Idle time is not a wait inside the lane's "worked".
    pub(crate) fn idle(self) -> bool {
        self as usize >= IDLE_FROM
    }
}

const NAMES: [&str; KINDS] = [
    "a range another asking holds",
    "the journal",
    "the guards",
    "a copy's locks under shader writes",
    "the refreshes on the kept threads",
    "the pages compared under flights",
    "the snapshots",
    "other work on the kept threads",
    "flights (a present, the sweep, a step, a sync submission)",
    "the heaps' records",
    "flights for a memory value",
    "flights for title memory changed under shader writes",
    "flights for title memory a submission reads",
    "flights for fewer lists in the air",
    "flights for a blocking fence wait",
    "the turn at a pool of kept threads",
    "the submission lock",
    "the thread of stage A",
    "the card's fence, waited for directly",
    "the present path",
    "idle: nothing in the line (the title has not submitted)",
    "idle: lists not translated yet",
    "idle: a fence or a memory value not met",
];

/// Whom the lane waited for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Who {
    /// The card: shaders and copies still running.
    Card,
    /// The relay and late-wait threads: landing what the card ran.
    Relay,
    /// The title's threads.
    Title,
    /// The thread of the heaps' records.
    HeapSync,
    /// The threads kept for landing, comparing, refreshing.
    Kept,
    /// The thread of stage A.
    StageA,
    /// The threads that translate lists.
    Translators,
    /// The display's call.
    Display,
    /// Another thread.
    Other,
}

const WHOS: usize = 9;

const WHO_NAMES: [&str; WHOS] = [
    "the card",
    "the relay thread landing",
    "title threads",
    "the heap-sync thread",
    "the kept threads",
    "the stage A thread",
    "the list translators",
    "the display",
    "another thread",
];

/// Whom a kind of wait is for, unless the place says otherwise.
const DEFAULT_WHO: [Who; KINDS] = [
    Who::Other,
    Who::Title,
    Who::Title,
    Who::Relay,
    Who::Kept,
    Who::Kept,
    Who::Kept,
    Who::Kept,
    Who::Card,
    Who::HeapSync,
    Who::Card,
    Who::Card,
    Who::Card,
    Who::Card,
    Who::Card,
    Who::Kept,
    Who::Relay,
    Who::StageA,
    Who::Card,
    Who::Display,
    Who::Title,
    Who::Translators,
    Who::Card,
];

/// Bins of the log2 histogram of one wait's time: bin `b` holds `2^(b-1)..2^b` nanoseconds.
const BUCKETS: usize = 41;
/// Bins of the lane's time in a frame, per reason (0.5 ms each; the last takes the rest) and in all (1 ms each).
const FRAME_BINS: usize = 80;
const TOTAL_BINS: usize = 160;

/// Since the last line, by kind and who: nanoseconds, and how many waits.
static NS: [AtomicU64; KINDS * WHOS] = [const { AtomicU64::new(0) }; KINDS * WHOS];
static COUNT: [AtomicU64; KINDS * WHOS] = [const { AtomicU64::new(0) }; KINDS * WHOS];
/// Since the last line, by kind: how long each wait was, in bins, and the longest, and what the last one waited for
/// (a flight's number).
static HIST: [AtomicU64; KINDS * BUCKETS] = [const { AtomicU64::new(0) }; KINDS * BUCKETS];
static LONGEST: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static LAST: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Never reset: what the frames' deltas are taken from.
static TOTAL: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// The lane's time per frame, kept at each present.
struct Frames {
    prev: [u64; KINDS],
    per: [[u32; FRAME_BINS]; KINDS],
    total: [u32; TOTAL_BINS],
    frames: u32,
}

static FRAMES: Mutex<Frames> =
    Mutex::new(Frames { prev: [0; KINDS], per: [[0; FRAME_BINS]; KINDS], total: [0; TOTAL_BINS], frames: 0 });

thread_local! {
    /// This is the lane.
    static LANE: Cell<bool> = const { Cell::new(false) };
    /// What a join of work given to the kept threads is counted as, by whoever gave it.
    static JOIN: Cell<Wait> = const { Cell::new(Wait::JoinOther) };
}

/// Whether the lane's waits are counted (`VICTORY_LANE_WAITS`: on in diagnostics builds; `=0` off, `=1` on).
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_LANE_WAITS").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        // (The critical-path trace reads the lane's waits: `VICTORY_CRIT` turns them on.)
        _ => cfg!(any(test, feature = "diagnostics")) || crate::crit::on(),
    })
}

/// The calling thread is the lane.
pub(crate) fn this_is_the_lane() {
    LANE.set(true);
    #[cfg(any(test, feature = "diagnostics"))]
    crate::parks::this_is_the_lane();
}

/// Whether the calling thread is the lane, and its waits are counted.
pub(crate) fn lane() -> bool {
    LANE.get() && on()
}

/// The bin of a wait of `ns`.
fn bucket(ns: u64) -> usize {
    ((64 - ns.max(1).leading_zeros()) as usize).min(BUCKETS - 1)
}

/// The lane waited `ns` for `what`, for whoever a wait of its kind is for; nothing if the calling thread is another.
pub(crate) fn note(what: Wait, ns: u64) {
    note_part(what, DEFAULT_WHO[what as usize], ns, 1);
}

/// The lane waited `ns` for `what`, for `who`.
pub(crate) fn note_who(what: Wait, who: Who, ns: u64) {
    note_part(what, who, ns, 1);
}

/// `ns` of one wait for `who`, `count` of it being counted as a wait (a wait that was for the card and then for the
/// relay is two parts, one of them counted).
pub(crate) fn note_part(what: Wait, who: Who, ns: u64, count: u64) {
    if !lane() {
        return;
    }
    let k = what as usize;
    let at = k * WHOS + who as usize;
    NS[at].fetch_add(ns, Ordering::Relaxed);
    COUNT[at].fetch_add(count, Ordering::Relaxed);
    TOTAL[k].fetch_add(ns, Ordering::Relaxed);
    crate::crit::lane_wait(k, who as usize, ns);
    // (Not the present path as a whole: it holds the phases and waits of the present job, which are named themselves.)
    #[cfg(any(test, feature = "diagnostics"))]
    {
        if what != Wait::Present {
            crate::lanestall::wait(k, who as usize, ns);
        }
    }
    if count > 0 {
        HIST[k * BUCKETS + bucket(ns)].fetch_add(count, Ordering::Relaxed);
        LONGEST[k].fetch_max(ns, Ordering::Relaxed);
    }
}

/// What the lane is waiting for in a wait of kind `what`: the number of the oldest flight it stands behind, for the line.
pub(crate) fn flight(what: Wait, number: u64) {
    if lane() {
        LAST[what as usize].store(number, Ordering::Relaxed);
    }
}

/// The lane stood idle `ns`, and the line was in the state `what` says.
pub(crate) fn idle(what: Wait, ns: u64) {
    debug_assert!(what.idle());
    // (For the census of the signals that went behind flights: how much of the lane's time was idle, PRIOFENCE1.)
    crate::idlelog::note(
        match what {
            Wait::IdleTranslate => crate::idlelog::LISTS,
            Wait::IdleGate => crate::idlelog::GATE,
            _ => crate::idlelog::TITLE,
        },
        ns,
    );
    note(what, ns);
}

/// `f`, its time counted as the lane's wait for `what` (when the lane is the caller).
pub(crate) fn timed<T>(what: Wait, f: impl FnOnce() -> T) -> T {
    if !lane() {
        return f();
    }
    let began = Instant::now();
    let got = f();
    note(what, began.elapsed().as_nanos() as u64);
    got
}

/// A lock taken as `try_it` says, at once, or else by `block`, whose time is the lane's wait for `what`, for `who`
/// (nothing is timed on another thread, nor when the lock was free).
pub(crate) fn acquire<G>(what: Wait, who: Who, try_it: impl FnOnce() -> Option<G>, block: impl FnOnce() -> G) -> G {
    if !lane() {
        return block();
    }
    if let Some(got) = try_it() {
        return got;
    }
    let began = Instant::now();
    let got = block();
    note_who(what, who, began.elapsed().as_nanos() as u64);
    got
}

/// The calling thread's joins are counted as `what` until this is dropped.
pub(crate) struct Joining(Wait);

pub(crate) fn joining(what: Wait) -> Joining {
    Joining(JOIN.replace(what))
}

impl Drop for Joining {
    fn drop(&mut self) {
        JOIN.set(self.0);
    }
}

/// The lane waited `ns` at a join of work it gave to the kept threads.
pub(crate) fn joined(ns: u64) {
    if lane() {
        note(JOIN.get(), ns);
        kept::waited(ns);
    }
}

/// The lane is at a join of work it gave to the kept threads from `site` until this is dropped: its joins are counted as
/// the site's kind and for the site ([`kept`]), and, with `VICTORY_CRIT`, its time is a phase of the lane.
pub(crate) struct At {
    kind: Wait,
    was: kept::Ctx,
    _phase: Option<crate::crit::Phase>,
}

pub(crate) fn at(site: Site) -> At {
    let kind = JOIN.replace(site.kind());
    let was = kept::enter(site);
    At { kind, was, _phase: site.phase().map(crate::crit::phase) }
}

impl Drop for At {
    fn drop(&mut self) {
        JOIN.set(self.kind);
        kept::leave(self.was);
    }
}

/// A frame of the lane is over (a present is sent): what it waited for in it, by reason, goes to the percentiles.
pub(crate) fn frame_done() {
    if !lane() {
        return;
    }
    let mut f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let mut all = 0u64;
    #[cfg(any(test, feature = "diagnostics"))]
    let mut deltas = [0u64; KINDS];
    for k in 0..KINDS {
        let now = TOTAL[k].load(Ordering::Relaxed);
        let delta = now.saturating_sub(f.prev[k]);
        f.prev[k] = now;
        #[cfg(any(test, feature = "diagnostics"))]
        {
            deltas[k] = delta;
        }
        if delta > 0 {
            let bin = ((delta / 500_000) as usize).min(FRAME_BINS - 1);
            f.per[k][bin] += 1;
        }
        if k < IDLE_FROM {
            all += delta;
        }
    }
    let bin = ((all / 1_000_000) as usize).min(TOTAL_BINS - 1);
    f.total[bin] += 1;
    f.frames += 1;
    drop(f);
    // (CUT10: a frame of the lane that took long says what it was made of.)
    #[cfg(any(test, feature = "diagnostics"))]
    crate::lanestall::frame_end(&deltas, IDLE_FROM);
}

/// The name of wait kind `k` (a number of [`Wait`]), for the lane-stall line.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn kind_name(k: usize) -> &'static str {
    NAMES.get(k).copied().unwrap_or("a wait of no known kind")
}

/// The name of who `w` (a number of [`Who`]) was waited for, for the lane-stall line.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn who_name(w: usize) -> &'static str {
    WHO_NAMES.get(w).copied().unwrap_or("no one known")
}

/// The value below which `q` (0..1) of the counts lie, as the upper edge of its bin of `step` (the last bin is open).
fn percentile<T: Copy + Into<u64>>(bins: &[T], q: f64, step: f64) -> f64 {
    let all: u64 = bins.iter().map(|&b| b.into()).sum();
    if all == 0 {
        return 0.0;
    }
    let want = ((all as f64 * q).ceil() as u64).max(1);
    let mut seen = 0u64;
    for (i, &b) in bins.iter().enumerate() {
        seen += b.into();
        if seen >= want {
            return (i + 1) as f64 * step;
        }
    }
    bins.len() as f64 * step
}

/// The longest wait (ms) below which `q` of the waits lay: the upper edge of a log2 bin, never above `longest`.
fn percentile_wait(bins: &[u64], q: f64, longest_ns: u64) -> f64 {
    let all: u64 = bins.iter().sum();
    if all == 0 {
        return 0.0;
    }
    let want = ((all as f64 * q).ceil() as u64).max(1);
    let mut seen = 0u64;
    for (b, &n) in bins.iter().enumerate() {
        seen += n;
        if seen >= want {
            let edge = if b >= 63 { u64::MAX } else { 1u64 << b };
            return edge.min(longest_ns.max(1)) as f64 / 1e6;
        }
    }
    longest_ns as f64 / 1e6
}

/// One window of the frame-rate meter, taken out of the counters.
struct Window {
    ns: [u64; KINDS * WHOS],
    count: [u64; KINDS * WHOS],
    hist: [u64; KINDS * BUCKETS],
    longest: [u64; KINDS],
    last: [u64; KINDS],
    frames: Frames,
}

/// The window [`line`] took, for [`report`], which comes after it in the meter.
static WINDOW: Mutex<Option<Box<Window>>> = Mutex::new(None);

/// Takes everything counted since the last window, leaving zeros.
fn take_window() -> Box<Window> {
    let swap = |a: &[AtomicU64]| -> Vec<u64> { a.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect() };
    let fill = |v: Vec<u64>, into: &mut [u64]| into.copy_from_slice(&v);
    let mut w = Box::new(Window {
        ns: [0; KINDS * WHOS],
        count: [0; KINDS * WHOS],
        hist: [0; KINDS * BUCKETS],
        longest: [0; KINDS],
        last: [0; KINDS],
        frames: Frames { prev: [0; KINDS], per: [[0; FRAME_BINS]; KINDS], total: [0; TOTAL_BINS], frames: 0 },
    });
    fill(swap(&NS), &mut w.ns);
    fill(swap(&COUNT), &mut w.count);
    fill(swap(&HIST), &mut w.hist);
    fill(swap(&LONGEST), &mut w.longest);
    fill(swap(&LAST), &mut w.last);
    let mut frames = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let prev = frames.prev;
    w.frames = std::mem::replace(
        &mut *frames,
        Frames { prev, per: [[0; FRAME_BINS]; KINDS], total: [0; TOTAL_BINS], frames: 0 },
    );
    w
}

/// The old line of the frame-rate meter: per frame, the lane's waits that took anything, by reason (the flights' reasons
/// are one here; the lines of [`report`] have them apart). Takes the window [`report`] then reads.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let w = take_window();
    let ns: Vec<f64> = (0..KINDS).map(|k| (0..WHOS).map(|who| w.ns[k * WHOS + who] as f64).sum()).collect();
    let count: Vec<f64> = (0..KINDS).map(|k| (0..WHOS).map(|who| w.count[k * WHOS + who] as f64).sum()).collect();
    *WINDOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(w);
    let all: f64 = ns[..IDLE_FROM].iter().sum();
    if all == 0.0 {
        return;
    }
    const FLIGHTS: [usize; 6] = [
        Wait::Flights as usize,
        Wait::FlightsValue as usize,
        Wait::FlightsStale as usize,
        Wait::FlightsRead as usize,
        Wait::FlightsMost as usize,
        Wait::FlightsFence as usize,
    ];
    let mut parts: Vec<String> = Vec::new();
    for k in (0..IDLE_FROM).filter(|k| !FLIGHTS.contains(k)) {
        if count[k] > 0.0 {
            parts.push(format!("{} {:.2} ms ({:.0})", NAMES[k], ns[k] / 1e6 / frames, count[k] / frames));
        }
    }
    let (flights_ns, flights_n): (f64, f64) = (FLIGHTS.iter().map(|&k| ns[k]).sum(), FLIGHTS.iter().map(|&k| count[k]).sum());
    if flights_n > 0.0 {
        parts.push(format!("flights {:.2} ms ({:.0})", flights_ns / 1e6 / frames, flights_n / frames));
    }
    tracing::info!(
        "the lane waited per frame, by what it was blocked on (ms, waits): {:.2} ms in all: {}",
        all / 1e6 / frames,
        parts.join(", ")
    );
}

/// The lines `lane waits per frame: <reason> <n> waits <ms> ms (<who>)`, one per reason that took anything, the longest
/// first, and the summary with the percentiles; `worked` is the lane's "worked" ms a frame. Reports the window [`line`]
/// took, or takes one.
pub(crate) fn report(frames: f64, worked: f64) {
    if !on() {
        return;
    }
    let w = WINDOW.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_else(take_window);
    kept::report(frames);
    struct Row {
        k: usize,
        ns: u64,
        count: u64,
        by: Vec<(usize, u64)>,
    }
    let mut rows: Vec<Row> = Vec::new();
    for k in 0..KINDS {
        let mut row = Row { k, ns: 0, count: 0, by: Vec::new() };
        for who in 0..WHOS {
            let ns = w.ns[k * WHOS + who];
            row.count += w.count[k * WHOS + who];
            row.ns += ns;
            if ns > 0 {
                row.by.push((who, ns));
            }
        }
        if row.ns > 0 || row.count > 0 {
            rows.push(row);
        }
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.ns));
    let (mut waits_ns, mut idle_ns) = (0u64, [0u64; 3]);
    for row in &rows {
        if row.k < IDLE_FROM {
            waits_ns += row.ns;
        } else {
            idle_ns[row.k - IDLE_FROM] = row.ns;
        }
    }
    // (Under 5 us a frame is not a line.)
    let least = 5_000 * frames as u64;
    for row in rows.iter().filter(|r| r.ns >= least) {
        let k = row.k;
        let bins = &w.hist[k * BUCKETS..(k + 1) * BUCKETS];
        let (longest, last) = (w.longest[k], w.last[k]);
        let mut by = row.by.clone();
        by.sort_by_key(|b| std::cmp::Reverse(b.1));
        let who: Vec<String> = by.iter().map(|&(who, ns)| format!("{} {:.2} ms", WHO_NAMES[who], ns as f64 / 1e6 / frames)).collect();
        tracing::info!(
            "lane waits per frame: {} {:.2} waits {:.2} ms ({}); per wait p50 {:.2} p95 {:.2} max {:.2} ms; per frame p50 {:.1} p95 {:.1} ms{}",
            NAMES[k],
            row.count as f64 / frames,
            row.ns as f64 / 1e6 / frames,
            who.join(", "),
            percentile_wait(bins, 0.5, longest),
            percentile_wait(bins, 0.95, longest),
            longest as f64 / 1e6,
            percentile(&w.frames.per[k], 0.5, 0.5),
            percentile(&w.frames.per[k], 0.95, 0.5),
            if last > 0 { format!("; last behind flight #{last}") } else { String::new() },
        );
    }
    if waits_ns == 0 && idle_ns.iter().all(|&n| n == 0) {
        return;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    tracing::info!(
        "lane waits summary per frame: {:.2} ms waiting of {:.1} ms worked ({:.0}%); in a frame (present to present, {} frames) p50 {:.1} p95 {:.1} p99 {:.1} ms;          idle, not in worked: {:.2} ms with nothing in the line (the title had not submitted), {:.2} ms at lists not translated yet, {:.2} ms at a fence or a value not met",
        ms(waits_ns),
        worked,
        if worked > 0.0 { 100.0 * ms(waits_ns) / worked } else { 0.0 },
        w.frames.frames,
        percentile(&w.frames.total, 0.5, 1.0),
        percentile(&w.frames.total, 0.95, 1.0),
        percentile(&w.frames.total, 0.99, 1.0),
        ms(idle_ns[0]),
        ms(idle_ns[1]),
        ms(idle_ns[2]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that is not the lane counts nothing; the lane counts what it waits, under the class the joiner set.
    #[test]
    fn only_the_lane_is_counted_and_a_join_goes_by_who_gave_the_work() {
        let total = |w: Wait| (0..WHOS).map(|who| NS[w as usize * WHOS + who].load(Ordering::Relaxed)).sum::<u64>();
        std::thread::spawn(move || {
            let before = total(Wait::Guards);
            note(Wait::Guards, 5);
            assert_eq!(total(Wait::Guards), before);
        })
        .join()
        .unwrap();
        std::thread::spawn(move || {
            this_is_the_lane();
            let (a, b) = (total(Wait::JoinRefresh), total(Wait::JoinOther));
            {
                let _giving = joining(Wait::JoinRefresh);
                joined(7);
                {
                    let _nested = joining(Wait::JoinUnder);
                    joined(1);
                }
                joined(3);
            }
            joined(11);
            assert!(total(Wait::JoinRefresh) >= a + 10);
            assert!(total(Wait::JoinOther) >= b + 11);
            let got = timed(Wait::Heaps, || 42);
            assert_eq!(got, 42);
        })
        .join()
        .unwrap();
    }

    /// The kinds, their names and their default who agree, and the idle kinds are the last.
    #[test]
    fn the_tables_agree() {
        assert_eq!(NAMES.len(), KINDS);
        assert_eq!(DEFAULT_WHO.len(), KINDS);
        assert_eq!(WHO_NAMES.len(), WHOS);
        assert_eq!(Wait::IdleGate as usize, KINDS - 1);
        assert!(Wait::IdleTitle.idle() && Wait::IdleTranslate.idle() && Wait::IdleGate.idle());
        assert!(!Wait::Present.idle() && !Wait::Flights.idle());
        assert_eq!(DEFAULT_WHO[Wait::Heaps as usize], Who::HeapSync);
        assert_eq!(DEFAULT_WHO[Wait::IdleTranslate as usize], Who::Translators);
        assert!(NAMES.iter().all(|n| !n.is_empty()));
    }

    /// A wait of `n` ns falls in the bin whose upper edge is at least `n`, and the edge is less than twice it.
    #[test]
    fn a_wait_is_binned_by_its_log2() {
        assert_eq!(bucket(0), 1);
        assert_eq!(bucket(1), 1);
        assert_eq!(bucket(2), 2);
        assert_eq!(bucket(3), 2);
        assert_eq!(bucket(4), 3);
        for ns in [1u64, 7, 1000, 123_456, 40_000_000, 3_000_000_000] {
            let b = bucket(ns);
            assert!((1u64 << b) >= ns && (1u64 << b) < 2 * ns.max(1) + 2, "{ns} in bin {b}");
        }
        assert_eq!(bucket(u64::MAX), BUCKETS - 1);
    }

    /// Percentiles of waits read the bins, and are never above the longest wait.
    #[test]
    fn percentiles_of_waits_are_edges_of_bins_up_to_the_longest() {
        let mut bins = vec![0u64; BUCKETS];
        // 90 waits of ~1 ms and 10 of ~40 ms.
        bins[bucket(1_000_000)] += 90;
        bins[bucket(40_000_000)] += 10;
        let p50 = percentile_wait(&bins, 0.5, 41_000_000);
        let p95 = percentile_wait(&bins, 0.95, 41_000_000);
        let p100 = percentile_wait(&bins, 1.0, 41_000_000);
        assert!((1.0..2.1).contains(&p50), "{p50}");
        assert!((40.0..=41.0).contains(&p95), "{p95}");
        assert!(p100 <= 41.0 + 1e-9, "{p100}");
        assert_eq!(percentile_wait(&[0; BUCKETS], 0.5, 5), 0.0);
    }

    /// Percentiles of the frames' times are the upper edges of linear bins.
    #[test]
    fn percentiles_of_frames_are_edges_of_linear_bins() {
        let mut bins = [0u32; FRAME_BINS];
        bins[0] = 50;
        bins[10] = 45;
        bins[FRAME_BINS - 1] = 5;
        assert_eq!(percentile(&bins, 0.5, 0.5), 0.5);
        assert_eq!(percentile(&bins, 0.95, 0.5), 5.5);
        assert_eq!(percentile(&bins, 1.0, 0.5), FRAME_BINS as f64 * 0.5);
        assert_eq!(percentile(&[0u32; 4], 0.5, 1.0), 0.0);
    }

    /// A lock that is free is taken at once and costs nothing counted; one that is held is waited for and counted by
    /// who, with its time; another thread than the lane counts nothing.
    #[test]
    fn a_held_lock_is_a_counted_wait_and_a_free_one_is_not() {
        let total = |w: Wait, who: Who| NS[w as usize * WHOS + who as usize].load(Ordering::Relaxed);
        let counted = |w: Wait, who: Who| COUNT[w as usize * WHOS + who as usize].load(Ordering::Relaxed);
        let lock = std::sync::Arc::new(Mutex::new(0u32));
        let held = lock.clone();
        std::thread::spawn(move || {
            this_is_the_lane();
            let (ns, n) = (total(Wait::SubmitLock, Who::Relay), counted(Wait::SubmitLock, Who::Relay));
            {
                let guard = acquire(Wait::SubmitLock, Who::Relay, || held.try_lock().ok(), || held.lock().unwrap());
                drop(guard);
            }
            assert_eq!(counted(Wait::SubmitLock, Who::Relay), n, "a free lock is not a wait");
            let holder = held.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let other = std::thread::spawn(move || {
                let _guard = holder.lock().unwrap();
                tx.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(30));
            });
            rx.recv().unwrap();
            let guard = acquire(Wait::SubmitLock, Who::Relay, || held.try_lock().ok(), || held.lock().unwrap());
            drop(guard);
            other.join().unwrap();
            assert_eq!(counted(Wait::SubmitLock, Who::Relay), n + 1);
            assert!(total(Wait::SubmitLock, Who::Relay) >= ns + 10_000_000, "the wait of the held lock is timed");
        })
        .join()
        .unwrap();
        // (Another thread: the lock is taken by `block`, nothing counted.)
        let (ns, n) = (total(Wait::SubmitLock, Who::Relay), counted(Wait::SubmitLock, Who::Relay));
        let again = lock.clone();
        std::thread::spawn(move || {
            let _guard = acquire(Wait::SubmitLock, Who::Relay, || again.try_lock().ok(), || again.lock().unwrap());
        })
        .join()
        .unwrap();
        assert_eq!((total(Wait::SubmitLock, Who::Relay), counted(Wait::SubmitLock, Who::Relay)), (ns, n));
    }

    /// A wait split in two parts is one wait with the time of both, each for its own who; an idle kind is not in a
    /// frame's total.
    #[test]
    fn a_wait_in_two_parts_is_one_wait_and_idle_is_not_in_a_frames_total() {
        let ns = |w: Wait, who: Who| NS[w as usize * WHOS + who as usize].load(Ordering::Relaxed);
        let n = |w: Wait, who: Who| COUNT[w as usize * WHOS + who as usize].load(Ordering::Relaxed);
        std::thread::spawn(move || {
            this_is_the_lane();
            let (card, relay) = (ns(Wait::FlightsRead, Who::Card), ns(Wait::FlightsRead, Who::Relay));
            let (card_n, relay_n) = (n(Wait::FlightsRead, Who::Card), n(Wait::FlightsRead, Who::Relay));
            note_part(Wait::FlightsRead, Who::Card, 3_000_000, 1);
            note_part(Wait::FlightsRead, Who::Relay, 2_000_000, 0);
            assert_eq!(ns(Wait::FlightsRead, Who::Card), card + 3_000_000);
            assert_eq!(ns(Wait::FlightsRead, Who::Relay), relay + 2_000_000);
            assert_eq!((n(Wait::FlightsRead, Who::Card), n(Wait::FlightsRead, Who::Relay)), (card_n + 1, relay_n));
            // A frame: 5 ms of waits and 100 ms idle.
            frame_done();
            let before = FRAMES.lock().unwrap().total;
            idle(Wait::IdleTitle, 100_000_000);
            note(Wait::Guards, 4_000_000);
            frame_done();
            let after = FRAMES.lock().unwrap().total;
            let changed: Vec<usize> = (0..TOTAL_BINS).filter(|&i| after[i] != before[i]).collect();
            // (Other tests' lane threads may add a few tens of ms of their own to the same delta, never the 100 idle.)
            assert!(changed.len() == 1 && (4..60).contains(&changed[0]), "4 ms of waits fall in the 4 ms bin or a little above, the idle 100 ms are not in it: {changed:?}");
        })
        .join()
        .unwrap();
    }
}

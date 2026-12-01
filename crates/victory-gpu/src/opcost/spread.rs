//! What `VICTORY_LIST_OPS` says besides the totals of each operation (XLATE2): how long the tail of its calls is (the 99th
//! percentile, and the longest), how much of its wall time was spent waiting for a lock the code counts
//! (`crate::lockstat`), what each translator is inside of right now (a watcher says when one stays inside an operation
//! for longer than `VICTORY_OP_WATCH_MS`, 250 by default), and for each chunk of a recording that takes longer than
//! `VICTORY_OP_SLOW_MS` (200) to translate, which operations its time went to.
//!
//! The totals of an operation say how much time all its calls took; they cannot say whether that is many calls of the
//! usual cost or a few that waited for seconds. The histogram does (four buckets to the octave, from 16 ns to 4 s, a bucket's
//! upper edge is what is said), and `lock wait` says how much of the wall time is a counted lock: the rest of the blocked
//! time of the sample is a wait nothing here names (the driver, a standard mutex, a page).
//!
//! Costs: a call adds a bucket count and two sums to its thread's tallies, which go to the totals with the rest; a call
//! of an operation that can take long also stores two words for the watcher. Off (`VICTORY_LIST_OPS` unset) none of it runs.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::{N, NAMES, Op};

/// Buckets of the histogram of a call's nanoseconds: four to the octave from 2^4 ns to 2^32 ns.
pub(super) const B: usize = 112;

/// The bucket of a call that took `ns`.
pub(super) fn bucket(ns: u64) -> usize {
    let ns = ns.max(16);
    let msb = 63 - ns.leading_zeros() as usize;
    let sub = ((ns >> (msb - 2)) & 3) as usize;
    ((msb - 4) * 4 + sub).min(B - 1)
}

/// The nanoseconds a bucket reaches up to (not included).
pub(super) fn bucket_top(i: usize) -> u64 {
    let msb = i / 4 + 4;
    let sub = (i % 4) as u64;
    (5 + sub) << (msb - 2)
}

/// The nanoseconds below which `share` (0 to 1) of the calls of a histogram lie, said as the top of the bucket they end in.
pub(super) fn percentile(hist: &[u64], share: f64) -> u64 {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 0;
    }
    let target = ((total as f64 * share).ceil() as u64).clamp(1, total);
    let mut seen = 0;
    for (i, &n) in hist.iter().enumerate() {
        seen += n;
        if seen >= target {
            return bucket_top(i);
        }
    }
    bucket_top(hist.len() - 1)
}

/// A time as a few characters.
pub(super) fn said(ns: u64) -> String {
    if ns < 1_000 {
        format!("{ns} ns")
    } else if ns < 1_000_000 {
        format!("{:.0} us", ns as f64 / 1e3)
    } else if ns < 1_000_000_000 {
        format!("{:.1} ms", ns as f64 / 1e6)
    } else {
        format!("{:.2} s", ns as f64 / 1e9)
    }
}

/// Counts that are not the time of an operation: the paths of the asks for a title buffer's copy, and the waits they make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Extra {
    /// An ask answered by what the thread remembers of it (`shadow::found`).
    LookupFound,
    /// An ask answered by the flat snapshot of the table of buffers.
    LookupSnap,
    /// An ask answered by the walk of the table, under its reader lock.
    LookupMap,
    /// An ask that was no buffer's and went to the windows (`shadow::loose`).
    LookupLoose,
    /// An ask that found a buffer with no copy yet and made it (or waited for whoever did).
    LookupMake,
    /// Snapshots of the table made, and the buffers in them.
    SnapBuilds,
    SnapBuffers,
}

const E: usize = 7;
const EXTRA_NAMES: [&str; E] = [
    "remembered",
    "snapshot",
    "table walk",
    "window",
    "copy made or waited for",
    "snapshots built",
    "buffers in them",
];

/// Histograms, waits in counted locks, longest calls and extra counts, all threads, since the last line.
static HIST: [[AtomicU64; B]; N] = [const { [const { AtomicU64::new(0) }; B] }; N];
static LOCK_NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static LONGEST: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static EXTRA: [AtomicU64; E] = [const { AtomicU64::new(0) }; E];
/// Nanoseconds of each operation by the kind of thread that ran it: the list translators (`victory-list-N`), the
/// `victory-aside` thread (it runs the first heap pass's `make_twinned` and `lookup`), the rest.
static BY_CLASS: [[AtomicU64; N]; 3] = [const { [const { AtomicU64::new(0) }; N] }; 3];
const CLASS_NAMES: [&str; 3] = ["list threads", "aside thread", "other threads"];

/// 0 for a list translator, 1 for the aside thread, 2 for any other, by the name of the thread asking.
fn class_of_this_thread() -> u8 {
    let t = std::thread::current();
    match t.name() {
        Some(n) if n.starts_with("victory-list") => 0,
        Some(n) if n.starts_with("victory-aside") => 1,
        _ => 2,
    }
}

/// One thread's tallies of these, not yet in the totals, and the ones of the chunk it translates.
pub(super) struct Spread {
    hist: [[u32; B]; N],
    lock_ns: [u64; N],
    longest: [u64; N],
    extra: [u64; E],
    by_class: [[u64; N]; 3],
    /// The kind of this thread (`class_of_this_thread`), 255 until it is looked at.
    class: u8,
    dirty: u64,
    /// The chunk in hand: calls, nanoseconds, longest, nanoseconds in counted locks, by operation.
    chunk: [(u64, u64, u64, u64); N],
}

impl Spread {
    pub(super) const fn new() -> Spread {
        Spread {
            hist: [[0; B]; N],
            lock_ns: [0; N],
            longest: [0; N],
            extra: [0; E],
            by_class: [[0; N]; 3],
            class: 255,
            dirty: 0,
            chunk: [(0, 0, 0, 0); N],
        }
    }

    /// A call of `op` that took `ns`, `lock` of them in counted locks.
    pub(super) fn record(&mut self, op: usize, ns: u64, lock: u64) {
        self.hist[op][bucket(ns)] += 1;
        self.lock_ns[op] += lock;
        self.longest[op] = self.longest[op].max(ns);
        self.dirty |= 1 << op;
        if self.class == 255 {
            self.class = class_of_this_thread();
        }
        self.by_class[usize::from(self.class)][op] += ns;
        let c = &mut self.chunk[op];
        c.0 += 1;
        c.1 += ns;
        c.2 = c.2.max(ns);
        c.3 += lock;
    }

    /// Into the totals.
    pub(super) fn flush(&mut self) {
        let mut dirty = std::mem::take(&mut self.dirty);
        while dirty != 0 {
            let op = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            for (total, mine) in HIST[op].iter().zip(self.hist[op].iter_mut()) {
                if *mine != 0 {
                    total.fetch_add(u64::from(*mine), Relaxed);
                    *mine = 0;
                }
            }
            for (total, mine) in BY_CLASS.iter().zip(&mut self.by_class) {
                total[op].fetch_add(std::mem::take(&mut mine[op]), Relaxed);
            }
            LOCK_NS[op].fetch_add(std::mem::take(&mut self.lock_ns[op]), Relaxed);
            LONGEST[op].fetch_max(std::mem::take(&mut self.longest[op]), Relaxed);
        }
        for (total, mine) in EXTRA.iter().zip(&mut self.extra) {
            if *mine != 0 {
                total.fetch_add(std::mem::take(mine), Relaxed);
            }
        }
    }

    pub(super) fn bump(&mut self, e: Extra, n: u64) {
        self.extra[e as usize] += n;
    }
}

/// Counts `n` of `e` (nothing when the operations are not timed).
pub(crate) fn bump(e: Extra, n: u64) {
    if !super::on() {
        return;
    }
    let _ = super::LOCAL.try_with(|local| {
        let mut local = local.borrow_mut();
        local.spread.bump(e, n);
        local.since += 1;
    });
}

thread_local! {
    /// Nanoseconds this thread has waited for counted locks (`crate::lockstat`), in all.
    static LOCK_WAIT: Cell<u64> = const { Cell::new(0) };
}

/// This thread waited `ns` for a counted lock.
pub(crate) fn lock_waited(ns: u64) {
    let _ = LOCK_WAIT.try_with(|c| c.set(c.get() + ns));
}

/// What this thread has waited for counted locks so far.
pub(super) fn lock_wait_now() -> u64 {
    LOCK_WAIT.try_with(Cell::get).unwrap_or(0)
}

/// Whether the waits for counted locks are timed for the operations (`VICTORY_LIST_OPS=2`, diagnostics builds).
pub(crate) fn wants_lock_waits() -> bool {
    super::split()
}

/// An operation that is followed by the watcher: the ones that can take long (not the tiny ones asked a hundred thousand times a second).
pub(super) fn tracked(op: Op) -> bool {
    !matches!(
        op,
        Op::ViewAt | Op::Keep | Op::Retire | Op::CopyDesc | Op::CreateView | Op::RecordKey
    )
}

/// Threads followed at most.
const SLOTS: usize = 32;

/// What a thread is inside of: the outermost operation and the innermost, each as operation (8 bits), the line of the call
/// that timed it (16 bits) and the microsecond it began (40 bits); 0 for none.
struct Flight {
    outer: AtomicU64,
    inner: AtomicU64,
}

static FLIGHTS: [Flight; SLOTS] = [const {
    Flight {
        outer: AtomicU64::new(0),
        inner: AtomicU64::new(0),
    }
}; SLOTS];
static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);
static SLOT_NAMES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn started() -> Instant {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *START.get_or_init(Instant::now)
}

fn now_us() -> u64 {
    started().elapsed().as_micros() as u64 & ((1 << 40) - 1)
}

fn pack(op: Op, line: u32, at_us: u64) -> u64 {
    (op as u64 + 1) << 56 | u64::from(line.min(0xffff)) << 40 | (at_us & ((1 << 40) - 1))
}

fn unpack(word: u64) -> Option<(usize, u32, u64)> {
    let op = (word >> 56) as usize;
    (op != 0 && op <= N).then(|| {
        (
            op - 1,
            ((word >> 40) & 0xffff) as u32,
            word & ((1 << 40) - 1),
        )
    })
}

struct Stack {
    slot: Option<usize>,
    /// Slots are taken once a thread; `true` once a thread has looked for one and found none.
    refused: bool,
    depth: usize,
    packed: [u64; 24],
}

thread_local! {
    static STACK: RefCell<Stack> = const { RefCell::new(Stack { slot: None, refused: false, depth: 0, packed: [0; 24] }) };
}

/// The thread begins `op` (called at `line`).
pub(super) fn enter(op: Op, line: u32) {
    let _ = STACK.try_with(|stack| {
        let mut s = stack.borrow_mut();
        if s.slot.is_none() && !s.refused {
            let i = NEXT_SLOT.fetch_add(1, Relaxed) as usize;
            if i < SLOTS {
                let name = std::thread::current().name().unwrap_or("?").to_string();
                let mut names = SLOT_NAMES.lock().unwrap_or_else(|e| e.into_inner());
                names.resize(i + 1, String::new());
                names[i] = name;
                drop(names);
                s.slot = Some(i);
                watcher();
            } else {
                s.refused = true;
            }
        }
        let depth = s.depth;
        if depth < s.packed.len() {
            s.packed[depth] = pack(op, line, now_us());
        }
        s.depth = depth + 1;
        if let Some(i) = s.slot
            && depth < s.packed.len()
        {
            let word = s.packed[depth];
            if depth == 0 {
                FLIGHTS[i].outer.store(word, Relaxed);
            }
            FLIGHTS[i].inner.store(word, Relaxed);
        }
    });
}

/// The thread is done with the operation it began last.
pub(super) fn leave() {
    let _ = STACK.try_with(|stack| {
        let mut s = stack.borrow_mut();
        s.depth = s.depth.saturating_sub(1);
        let depth = s.depth;
        if let Some(i) = s.slot
            && depth <= s.packed.len()
        {
            if depth == 0 {
                FLIGHTS[i].outer.store(0, Relaxed);
                FLIGHTS[i].inner.store(0, Relaxed);
            } else {
                FLIGHTS[i].inner.store(s.packed[depth - 1], Relaxed);
            }
        }
    });
}

fn watch_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_OP_WATCH_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(250)
    })
}

fn slow_chunk_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_OP_SLOW_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(200)
    })
}

/// Starts the watcher once: it says, for a thread that has been inside one operation for `VICTORY_OP_WATCH_MS` or more,
/// where it is, and again each time that time has doubled.
fn watcher() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-op-watch".into()).spawn(|| {
            let limit = watch_ms();
            let mut said_at: [(u64, u64); SLOTS] = [(0, 0); SLOTS];
            let mut lines = 0u32;
            loop {
                std::thread::sleep(Duration::from_millis(50));
                let now = now_us();
                for (i, flight) in FLIGHTS.iter().enumerate() {
                    let outer = flight.outer.load(Relaxed);
                    let Some((oop, oline, ostart)) = unpack(outer) else {
                        said_at[i] = (0, 0);
                        continue;
                    };
                    let age = now.saturating_sub(ostart) / 1000;
                    if age < limit || (said_at[i].0 == outer && age < said_at[i].1 * 2) || lines >= 400 {
                        continue;
                    }
                    said_at[i] = (outer, age);
                    lines += 1;
                    let inner = unpack(flight.inner.load(Relaxed));
                    let name = SLOT_NAMES.lock().unwrap_or_else(|e| e.into_inner()).get(i).cloned().unwrap_or_default();
                    let (iname, iline, iage) = match inner {
                        Some((iop, iline, istart)) => (NAMES[iop], iline, now.saturating_sub(istart) / 1000),
                        None => ("none", 0, 0),
                    };
                    tracing::warn!(
                        "a thread of ours has been inside one operation for {age} ms (VICTORY_LIST_OPS, VICTORY_OP_WATCH_MS={limit}): {name} is in {} (call at line {oline}); the innermost it is in now is {iname} (line {iline}) for {iage} ms",
                        NAMES[oop],
                    );
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread to watch the operations");
        }
    });
}

/// A chunk of a recording that is being translated: what it spent its time on is said if it took long.
pub(crate) struct Chunk(Option<Instant>);

/// Begins the account of a chunk on this thread.
pub(crate) fn chunk() -> Chunk {
    if !super::on() {
        return Chunk(None);
    }
    let _ = super::LOCAL.try_with(|local| local.borrow_mut().spread.chunk = [(0, 0, 0, 0); N]);
    Chunk(Some(Instant::now()))
}

impl Drop for Chunk {
    fn drop(&mut self) {
        let Some(begun) = self.0.take() else { return };
        let wall = begun.elapsed();
        if wall.as_millis() < u128::from(slow_chunk_ms()) {
            return;
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) >= 100 {
            return;
        }
        let rows = super::LOCAL
            .try_with(|local| local.borrow().spread.chunk)
            .unwrap_or([(0, 0, 0, 0); N]);
        let text = chunk_text(&rows);
        let name = std::thread::current().name().unwrap_or("?").to_string();
        tracing::warn!(
            "a chunk of a recording took {:.0} ms to translate on {name} (VICTORY_OP_SLOW_MS={}; each operation inside the next is in both): {text}",
            wall.as_secs_f64() * 1e3,
            slow_chunk_ms()
        );
    }
}

/// The operations of a chunk by the time they took, the longest first.
fn chunk_text(rows: &[(u64, u64, u64, u64); N]) -> String {
    let mut order: Vec<usize> = (0..N).filter(|&i| rows[i].0 > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(rows[i].1));
    let parts: Vec<String> = order
        .iter()
        .take(10)
        .map(|&i| {
            let (calls, ns, longest, lock) = rows[i];
            format!(
                "{} {} in {calls} calls (longest {}, counted locks {})",
                NAMES[i],
                said(ns),
                said(longest),
                said(lock)
            )
        })
        .collect();
    if parts.is_empty() {
        "no timed operation ran".to_string()
    } else {
        parts.join(", ")
    }
}

/// The second line of the operations, with the frame-rate line: for each operation that ran, its calls, mean, the tail,
/// and the share of its wall time that was a counted lock; and the paths of the asks for a buffer's copy.
pub(super) fn line(frames: f64, counts: &[(u64, u64); N]) {
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let seconds = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        last.replace(now)
            .map_or(1.0, |t| now.duration_since(t).as_secs_f64())
            .max(0.001)
    };
    let mut order: Vec<usize> = (0..N).filter(|&i| counts[i].0 > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(counts[i].1));
    let mut parts = Vec::new();
    for &i in order.iter().take(16) {
        let hist: Vec<u64> = HIST[i].iter().map(|c| c.swap(0, Relaxed)).collect();
        let lock = LOCK_NS[i].swap(0, Relaxed);
        let longest = LONGEST[i].swap(0, Relaxed);
        let classes: Vec<String> = BY_CLASS
            .iter()
            .zip(CLASS_NAMES)
            .map(|(by, name)| format!("{name} {:.1}", by[i].swap(0, Relaxed) as f64 / 1e6 / frames))
            .collect();
        let (calls, ns) = counts[i];
        parts.push(format!(
            "{} {:.0} calls a frame ({:.0} a second), mean {}, p99 <= {}, longest {}, counted locks {:.0}% of its wall time, ms a frame by thread: {}",
            NAMES[i],
            calls as f64 / frames,
            calls as f64 / seconds,
            said(ns / calls),
            said(percentile(&hist, 0.99)),
            said(longest),
            100.0 * lock as f64 / ns.max(1) as f64,
            classes.join(", ")
        ));
    }
    for &i in order.iter().skip(16) {
        for c in &HIST[i] {
            c.store(0, Relaxed);
        }
        LOCK_NS[i].store(0, Relaxed);
        LONGEST[i].store(0, Relaxed);
        for by in &BY_CLASS {
            by[i].store(0, Relaxed);
        }
    }
    if !parts.is_empty() {
        tracing::info!(
            "list translation by operation, spread (VICTORY_LIST_OPS=2 times the waits for counted locks; p99 is the top of the bucket it is in, four to the octave): {}",
            parts.join("; ")
        );
    }
    let extra: Vec<u64> = EXTRA.iter().map(|c| c.swap(0, Relaxed)).collect();
    if extra.iter().any(|&n| n > 0) {
        let said_extra: Vec<String> = extra
            .iter()
            .zip(EXTRA_NAMES)
            .filter(|(n, _)| **n > 0)
            .map(|(n, name)| format!("{name} {:.1} a frame", *n as f64 / frames))
            .collect();
        tracing::info!(
            "asks for a title buffer's copy by the way they were answered, with the snapshot of the table of buffers (VICTORY_LIST_OPS): {}",
            said_extra.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bucket_holds_the_call_and_reaches_a_quarter_octave_above_its_start() {
        for ns in [
            0u64,
            1,
            15,
            16,
            17,
            31,
            32,
            100,
            999,
            1_000,
            123_456,
            9_999_999,
            1 << 31,
            (1 << 32) + 5,
        ] {
            let b = bucket(ns);
            assert!(b < B);
            if ns >= 16 && ns < (1 << 32) {
                assert!(bucket_top(b) > ns, "{ns}: bucket {b} top {}", bucket_top(b));
                assert!(
                    bucket_top(b) as f64 <= ns as f64 * 1.26 + 4.0,
                    "{ns}: top {}",
                    bucket_top(b)
                );
            }
        }
        // Buckets grow with the time.
        let mut last = 0;
        for ns in (4..40u32).map(|k| 1u64 << (k / 2) | (k as u64 % 2) << (k / 2).saturating_sub(1))
        {
            assert!(bucket(ns) >= last);
            last = bucket(ns);
        }
    }

    #[test]
    fn the_99th_percentile_is_the_top_of_the_bucket_that_holds_the_99th_call() {
        let mut hist = vec![0u64; B];
        hist[bucket(100)] = 98;
        hist[bucket(100_000)] = 2;
        // 98 of 100 calls are fast: the 99th is one of the slow.
        let p = percentile(&hist, 0.99);
        assert_eq!(p, bucket_top(bucket(100_000)));
        hist[bucket(100)] = 991;
        hist[bucket(100_000)] = 9;
        assert_eq!(percentile(&hist, 0.99), bucket_top(bucket(100)));
        assert_eq!(percentile(&vec![0; B], 0.99), 0);
    }

    #[test]
    fn times_are_said_in_the_unit_that_fits() {
        assert_eq!(said(12), "12 ns");
        assert_eq!(said(12_000), "12 us");
        assert_eq!(said(3_400_000), "3.4 ms");
        assert_eq!(said(2_500_000_000), "2.50 s");
    }

    #[test]
    fn a_flight_word_gives_back_what_was_packed() {
        let word = pack(Op::Bind, 2504, 123_456_789);
        assert_eq!(unpack(word), Some((Op::Bind as usize, 2504, 123_456_789)));
        assert_eq!(unpack(0), None);
    }

    #[test]
    fn the_chunk_names_the_operations_by_time() {
        let mut rows = [(0u64, 0u64, 0u64, 0u64); N];
        rows[Op::Bind as usize] = (3, 900_000_000, 800_000_000, 5_000_000);
        rows[Op::Tables as usize] = (3, 700_000_000, 600_000_000, 0);
        let text = chunk_text(&rows);
        assert!(
            text.starts_with(
                "bind 900.0 ms in 3 calls (longest 800.0 ms, counted locks 5.0 ms), tables 700.0 ms"
            ),
            "{text}"
        );
        assert_eq!(chunk_text(&[(0, 0, 0, 0); N]), "no timed operation ran");
    }

    #[test]
    fn a_thread_tally_goes_to_the_totals_once() {
        let mut spread = Spread::new();
        spread.record(Op::Bind as usize, 1_000, 200);
        spread.record(Op::Bind as usize, 5_000, 0);
        spread.bump(Extra::LookupSnap, 3);
        spread.flush();
        spread.flush();
        let hist: Vec<u64> = HIST[Op::Bind as usize]
            .iter()
            .map(|c| c.load(Relaxed))
            .collect();
        assert!(hist.iter().sum::<u64>() >= 2);
        assert!(LOCK_NS[Op::Bind as usize].load(Relaxed) >= 200);
        assert!(LONGEST[Op::Bind as usize].load(Relaxed) >= 5_000);
        assert!(EXTRA[Extra::LookupSnap as usize].load(Relaxed) >= 3);
    }
}

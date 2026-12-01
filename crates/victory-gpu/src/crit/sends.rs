//! A record for each send of the lane (`VICTORY_SEND_STAMPS=1`; SPINE0, the stage S0 of ARCH6).
//!
//! The frame-level stamps of [`super`] (`lp_*`, `lk_*`) say where the lane's time goes in a frame; they cannot say which
//! phases the few heavy sends of a frame spend theirs in, nor what makes a send heavy. This keeps, for each send (one
//! submission handed to the card, the lane's unit of work between two `ExecuteCommandLists` hand-offs) and for the tail
//! of each frame (what the lane does from its last send to the end of its Present job):
//!
//! - which send: its number, the queue, how many lists, whether it was sent ahead, prepared by stage A, the present's own;
//! - the wall time since the last boundary (the previous send or tail), the gap to the previous send's end, the lane
//!   thread's processor cycles over that time;
//! - the wall, the cycles and the stamped wait of each lane phase (`crit::p`), every phase with the phases nested in it
//!   taken out, as the frame record has them; the lane's waits by kind (`host::waits::Wait`); the parks by wait function
//!   (`parks`, diagnostics exe);
//! - what the send moved: copies taken from title memory and their bytes, bytes sent up to the card and their runs
//!   (counted by every thread between the two boundaries: the refreshes of a send may be begun by a thread of the
//!   pool before the lane's turn, and the next send's begun inside this one's window).
//!
//! Cost: the lane adds each phase's time to a few fixed arrays of its own thread (no atomic, no lock) and reads the
//! thread's cycle counter at the edges of a phase (a system call of some 0.4 us); a send writes one record into a fixed
//! ring under a lock the collector holds for the copy of a few records. Nothing is allocated on the lane after the ring
//! is made, at the first send. Off, every hook is the load of a flag.
//!
//! Said every 5 s with the trace's line ([`Collector::lines`]): the sends and tails of the window, a histogram of the
//! sends' wall, what the sends of five ms or more have in common against the rest, and the heaviest few with their
//! phases. With `VICTORY_CRIT=<path>` the sends of a millisecond or more and every tail go to `<path>.sends.csv`, up to
//! a bound.

use std::cell::RefCell;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::math::{KIND_NAMES, PHASE_NAMES, PHASES, WAIT_KINDS};

/// The wait functions the park census tells apart (`parks`): the same list, in the same order.
pub(crate) const PARK_NAMES: [&str; 13] = [
    "WaitOnAddress",
    "AcquireSRWLockExclusive",
    "AcquireSRWLockShared",
    "EnterCriticalSection",
    "SleepConditionVariableSRW",
    "SleepConditionVariableCS",
    "WaitForSingleObject",
    "WaitForSingleObjectEx",
    "WaitForMultipleObjects",
    "Sleep",
    "SleepEx",
    "_Mtx_lock",
    "another",
];
const PK: usize = PARK_NAMES.len();
const P: usize = PHASES;
const K: usize = WAIT_KINDS;

/// The kinds of record.
pub(super) const SEND: u8 = 0;
pub(super) const TAIL: u8 = 1;

/// What a send was (bits of [`Rec::flags`]).
pub(crate) const F_LATE: u8 = 1;
pub(crate) const F_STAGED: u8 = 2;
pub(crate) const F_COMPUTE: u8 = 4;
pub(crate) const F_PRESENT: u8 = 8;

/// Records kept between two lines: a window of 5 s holds some 1,000.
const RING: usize = 2048;
/// A window's heaviest sends said, and the wall (milliseconds) from which a send counts as heavy.
const TOP: usize = 5;
const HEAVY_MS: f64 = 5.0;
/// A send this long (microseconds) or longer is a row of the file; every tail is. At most this many rows.
const CSV_US: u64 = 1_000;
const CSV_ROWS: u64 = 400_000;

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Whether the variable asks for the stamps (`VICTORY_SEND_STAMPS` set to anything but `0`); the trace goes on with it.
pub(super) fn env_on() -> bool {
    std::env::var("VICTORY_SEND_STAMPS").is_ok_and(|v| !v.is_empty() && v != "0")
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A test thread's own switch (the process's is read once from the environment, which the tests leave alone).
#[cfg(test)]
pub(super) fn force(on: bool) {
    FORCED.set(on);
}

/// Whether the stamps are on (read once).
#[inline]
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCED.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(env_on)
}

// ------------------------------------------------------------------------------------------------ the record

/// One send's record, or one frame's tail. Times are performance-counter ticks (saturated to 32 bits for the parts of a
/// phase: one phase does not last 7 minutes), cycles are the thread's.
#[derive(Clone)]
pub(super) struct Rec {
    pub kind: u8,
    pub flags: u8,
    pub lists: u16,
    pub frame: u64,
    pub number: u64,
    /// When the boundary was (ticks), the time since the one before, the time since the previous send's boundary (0 for the
    /// first and for a tail), the lane's cycles in between.
    pub t_end: u64,
    pub wall: u64,
    pub gap: u64,
    pub cycles: u64,
    /// Copies taken from title memory, their bytes, bytes sent up to the card and the runs they are.
    pub takes: u32,
    pub taken: u64,
    pub sent: u64,
    pub runs: u32,
    /// By phase: own wall, the part of it that was a stamped wait, own cycles.
    pub ph: [u32; P],
    pub phw: [u32; P],
    pub phc: [u64; P],
    /// The lane's waits by kind (`host::waits::Wait`), anywhere (inside a phase or not).
    pub lk: [u32; K],
    /// Parks by wait function: how many, and the nanoseconds.
    pub pk_n: [u16; PK],
    pub pk_ns: [u64; PK],
}

impl Rec {
    const fn new() -> Rec {
        Rec {
            kind: 0,
            flags: 0,
            lists: 0,
            frame: 0,
            number: 0,
            t_end: 0,
            wall: 0,
            gap: 0,
            cycles: 0,
            takes: 0,
            taken: 0,
            sent: 0,
            runs: 0,
            ph: [0; P],
            phw: [0; P],
            phc: [0; P],
            lk: [0; K],
            pk_n: [0; PK],
            pk_ns: [0; PK],
        }
    }

    /// The wall of the phases added (the time the lane spent outside every phase is `wall` less this).
    fn phased(&self) -> u64 {
        self.ph.iter().map(|&t| u64::from(t)).sum()
    }

    fn waited(&self) -> u64 {
        self.phw.iter().map(|&t| u64::from(t)).sum()
    }

    fn parked(&self) -> (u64, u64) {
        (
            self.pk_n.iter().map(|&n| u64::from(n)).sum(),
            self.pk_ns.iter().sum(),
        )
    }
}

fn sat(t: u64) -> u32 {
    u32::try_from(t).unwrap_or(u32::MAX)
}

fn sat16(n: u32) -> u16 {
    u16::try_from(n).unwrap_or(u16::MAX)
}

/// What the lane has added up since the last boundary, in the lane's own thread.
struct Acc {
    ph: [u64; P],
    phw: [u64; P],
    phc: [u64; P],
    lk: [u64; K],
    pk_n: [u32; PK],
    pk_ns: [u64; PK],
    /// The last boundary (ticks; 0: none yet), the last send's, the thread's cycles then, and the counters then.
    since: u64,
    since_send: u64,
    since_cycles: u64,
    counters: [u64; 4],
    /// The number of the last send this thread closed (a tail says it, so that a reader can number the sends of a frame).
    last_number: u64,
}

impl Acc {
    const fn new() -> Acc {
        Acc {
            ph: [0; P],
            phw: [0; P],
            phc: [0; P],
            lk: [0; K],
            pk_n: [0; PK],
            pk_ns: [0; PK],
            since: 0,
            since_send: 0,
            since_cycles: 0,
            counters: [0; 4],
            last_number: 0,
        }
    }

    fn phase_own(&mut self, id: usize, ticks: u64, cycles: u64) {
        if let Some(t) = self.ph.get_mut(id) {
            *t += ticks;
            self.phc[id] += cycles;
        }
    }

    fn phase_wait(&mut self, id: usize, ticks: u64) {
        if let Some(t) = self.phw.get_mut(id) {
            *t += ticks;
        }
    }

    fn kind_wait(&mut self, kind: usize, ticks: u64) {
        if let Some(t) = self.lk.get_mut(kind) {
            *t += ticks;
        }
    }

    fn park(&mut self, kind: usize, ns: u64) {
        let k = kind.min(PK - 1);
        self.pk_n[k] += 1;
        self.pk_ns[k] += ns;
    }

    /// A boundary at `now` (ticks) with the lane's `cycles` and the counters `counters` as they are: fills `rec` with what
    /// was added up since the last, and starts the next. The first boundary of a thread only starts (`false`).
    fn close(
        &mut self,
        rec: &mut Rec,
        kind: u8,
        now: u64,
        cycles: u64,
        counters: [u64; 4],
    ) -> bool {
        let first = self.since == 0;
        if !first {
            rec.kind = kind;
            rec.t_end = now;
            rec.wall = now.saturating_sub(self.since);
            rec.gap = if kind == SEND && self.since_send != 0 {
                now.saturating_sub(self.since_send)
            } else {
                0
            };
            rec.cycles = cycles.saturating_sub(self.since_cycles);
            rec.takes = sat(counters[0].saturating_sub(self.counters[0]));
            rec.taken = counters[1].saturating_sub(self.counters[1]);
            rec.sent = counters[2].saturating_sub(self.counters[2]);
            rec.runs = sat(counters[3].saturating_sub(self.counters[3]));
            for i in 0..P {
                rec.ph[i] = sat(self.ph[i]);
                rec.phw[i] = sat(self.phw[i]);
                rec.phc[i] = self.phc[i];
            }
            for i in 0..K {
                rec.lk[i] = sat(self.lk[i]);
            }
            for i in 0..PK {
                rec.pk_n[i] = sat16(self.pk_n[i]);
                rec.pk_ns[i] = self.pk_ns[i];
            }
        }
        self.ph = [0; P];
        self.phw = [0; P];
        self.phc = [0; P];
        self.lk = [0; K];
        self.pk_n = [0; PK];
        self.pk_ns = [0; PK];
        self.since = now;
        self.since_cycles = cycles;
        self.counters = counters;
        if kind == SEND {
            self.since_send = now;
        }
        !first
    }
}

thread_local! {
    static ACC: RefCell<Acc> = const { RefCell::new(Acc::new()) };
}

/// The lane's own work and moves, counted by every thread: copies taken from title memory and their bytes, bytes sent up to
/// the card and their runs.
static COUNTERS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn counters() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| COUNTERS[i].load(Relaxed))
}

/// A copy took `bytes` of title memory (`Shadow::take`).
#[inline]
pub(crate) fn taken(bytes: u64) {
    if on() {
        COUNTERS[0].fetch_add(1, Relaxed);
        COUNTERS[1].fetch_add(bytes, Relaxed);
    }
}

/// A send took `bytes` in `runs` runs to go up to the card (`send::take`).
#[inline]
pub(crate) fn sent_up(bytes: u64, runs: u64) {
    if on() {
        COUNTERS[2].fetch_add(bytes, Relaxed);
        COUNTERS[3].fetch_add(runs, Relaxed);
    }
}

/// The lane's phase `id` ended: its own `ticks` and `cycles`.
#[inline]
pub(super) fn phase_own(id: usize, ticks: u64, cycles: u64) {
    let _ = ACC.try_with(|a| a.borrow_mut().phase_own(id, ticks, cycles));
}

/// The lane waited `ticks` in phase `id`.
#[inline]
pub(super) fn phase_wait(id: usize, ticks: u64) {
    if on() {
        let _ = ACC.try_with(|a| a.borrow_mut().phase_wait(id, ticks));
    }
}

/// The lane waited `ticks` for a wait of kind `kind`.
#[inline]
pub(super) fn kind_wait(kind: usize, ticks: u64) {
    if on() {
        let _ = ACC.try_with(|a| a.borrow_mut().kind_wait(kind, ticks));
    }
}

/// The lane parked `ns` in a wait function of kind `kind` (an index of [`PARK_NAMES`]).
#[inline]
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
pub(crate) fn park(kind: usize, ns: u64) {
    if on() {
        let _ = ACC.try_with(|a| a.borrow_mut().park(kind, ns));
    }
}

// ------------------------------------------------------------------------------------------------ the ring

/// The records, a fixed ring: `next` counts what was written, the record `i` is at `i % RING`.
struct Ring {
    buf: Vec<Rec>,
    next: u64,
}

static RING_BUF: Mutex<Option<Ring>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<Ring>> {
    RING_BUF.lock().unwrap_or_else(|e| e.into_inner())
}

impl Ring {
    fn new() -> Ring {
        // (The one allocation: the places of all records.)
        Ring {
            buf: vec![Rec::new(); RING],
            next: 0,
        }
    }

    /// The place of the next record.
    fn place(&mut self) -> &mut Rec {
        let at = (self.next % RING as u64) as usize;
        &mut self.buf[at]
    }

    /// Copies the records from number `from` on into `out` (appended), returns the number the next read starts at and how many
    /// were overwritten before it got there.
    fn read_from(&self, from: u64, out: &mut Vec<Rec>) -> (u64, u64) {
        let oldest = self.next.saturating_sub(RING as u64);
        let start = from.max(oldest);
        for i in start..self.next {
            out.push(self.buf[(i % RING as u64) as usize].clone());
        }
        (self.next, start - from)
    }
}

/// A boundary of the lane (the thread calls with its own clock): a send of `number` (a record of that kind) or a frame's tail.
pub(super) fn boundary(
    kind: u8,
    frame: u64,
    number_: u64,
    lists: usize,
    flags: u8,
    now: u64,
    cycles: u64,
) {
    if !on() {
        return;
    }
    let counters = counters();
    let mut guard = lock();
    let ring = guard.get_or_insert_with(Ring::new);
    let (closed, number_) = ACC
        .try_with(|a| {
            let mut a = a.borrow_mut();
            let closed = a.close(ring.place(), kind, now, cycles, counters);
            if kind == SEND {
                a.last_number = number_;
            }
            (closed, a.last_number)
        })
        .unwrap_or((false, 0));
    if closed {
        let rec = ring.place();
        rec.frame = frame;
        rec.number = number_;
        rec.lists = u16::try_from(lists).unwrap_or(u16::MAX);
        rec.flags = flags;
        ring.next += 1;
    }
}

// ------------------------------------------------------------------------------------------------ the lines

/// What is read of the ring since the last line, and what is written.
pub(super) struct Collector {
    next: u64,
    window: Vec<Rec>,
    out: Option<Box<dyn Write + Send>>,
    rows: u64,
    csv_us: u64,
    rows_most: u64,
    heavy_ms: f64,
    top: usize,
}

impl Collector {
    pub(super) fn new(out: Option<Box<dyn Write + Send>>, base_epoch: (u64, u64)) -> Collector {
        let mut c = Collector {
            next: 0,
            window: Vec::with_capacity(RING),
            out,
            rows: 0,
            csv_us: number("VICTORY_SEND_STAMPS_CSV_US", CSV_US),
            rows_most: number("VICTORY_SEND_STAMPS_ROWS", CSV_ROWS),
            heavy_ms: number("VICTORY_SEND_STAMPS_HEAVY_MS", HEAVY_MS as u64) as f64,
            top: number("VICTORY_SEND_STAMPS_TOP", TOP as u64) as usize,
        };
        if let Some(w) = c.out.as_mut() {
            let _ = writeln!(
                w,
                "# victory send stamps v1 (SPINE0): freq={} base_epoch_ms={}; one row per send of {}+ us and per frame's tail, at most {} rows",
                base_epoch.0, base_epoch.1, c.csv_us, c.rows_most
            );
            let _ = writeln!(w, "{}", csv_header());
        }
        c
    }

    /// The records since the last call: written to the file, and said. `base` is the tick the trace began at, `freq` the
    /// ticks a second and `cycles_per_us` the thread's cycles in a microsecond (0: not known).
    pub(super) fn lines(
        &mut self,
        base: u64,
        freq: u64,
        cycles_per_us: f64,
        seconds: f64,
    ) -> Vec<String> {
        self.window.clear();
        let lost = match lock().as_ref() {
            Some(ring) => {
                let (next, lost) = ring.read_from(self.next, &mut self.window);
                self.next = next;
                lost
            }
            None => 0,
        };
        self.write_rows(base, freq, cycles_per_us);
        summarize(
            &self.window,
            freq,
            cycles_per_us,
            seconds,
            lost,
            self.heavy_ms,
            self.top,
        )
    }

    /// The rows of the window that go to the file: the sends of `csv_us` or more and every tail, up to the bound.
    fn write_rows(&mut self, base: u64, freq: u64, cycles_per_us: f64) {
        let Some(w) = self.out.as_mut() else {
            return;
        };
        for rec in &self.window {
            if self.rows >= self.rows_most {
                break;
            }
            if rec.kind == SEND && rec.wall * 1_000_000 < self.csv_us * freq {
                continue;
            }
            self.rows += 1;
            let _ = writeln!(w, "{}", csv_row(self.rows, rec, base, freq, cycles_per_us));
        }
        let _ = w.flush();
    }
}

pub(super) fn csv_header() -> String {
    let mut h = String::from(
        "n,kind,frame,number,queue,flags,lists,t_us,wall_us,gap_us,cpu_us,takes,taken_kb,sent_kb,sent_runs,parks,parks_us",
    );
    for k in KIND_NAMES {
        h.push_str(",lk_");
        h.push_str(k);
        h.push_str("_us");
    }
    for k in PHASE_NAMES {
        h.push_str(",lp_");
        h.push_str(k);
        h.push_str("_us");
    }
    for k in PHASE_NAMES {
        h.push_str(",lpw_");
        h.push_str(k);
        h.push_str("_us");
    }
    for k in PHASE_NAMES {
        h.push_str(",lpc_");
        h.push_str(k);
        h.push_str("_us");
    }
    for k in PARK_NAMES {
        h.push_str(",pk_");
        h.push_str(k);
        h.push_str("_us");
    }
    h
}

fn us(t: u64, freq: u64) -> u64 {
    (u128::from(t) * 1_000_000 / u128::from(freq.max(1))) as u64
}

fn ms(t: u64, freq: u64) -> f64 {
    t as f64 * 1000.0 / freq.max(1) as f64
}

fn cpu_us(cycles: u64, cycles_per_us: f64) -> u64 {
    if cycles_per_us > 0.0 {
        (cycles as f64 / cycles_per_us) as u64
    } else {
        0
    }
}

fn queue_name(rec: &Rec) -> &'static str {
    match (rec.kind, rec.flags & F_COMPUTE != 0) {
        (TAIL, _) => "tail",
        (_, true) => "compute",
        _ => "direct",
    }
}

/// A row of the file: a field that is 0 is left empty (most of 150 fields are).
pub(super) fn csv_row(n: u64, rec: &Rec, base: u64, freq: u64, cycles_per_us: f64) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(512);
    let (parks, parks_ns) = rec.parked();
    let _ = write!(
        s,
        "{n},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        if rec.kind == SEND { "send" } else { "tail" },
        rec.frame,
        rec.number,
        queue_name(rec),
        rec.flags,
        rec.lists,
        us(rec.t_end.saturating_sub(base), freq),
        us(rec.wall, freq),
        us(rec.gap, freq),
        cpu_us(rec.cycles, cycles_per_us),
        rec.takes,
        rec.taken / 1024,
        rec.sent / 1024,
        rec.runs,
        parks,
        parks_ns / 1000,
    );
    let field = |s: &mut String, v: u64| {
        s.push(',');
        if v != 0 {
            let _ = write!(s, "{v}");
        }
    };
    for &t in &rec.lk {
        field(&mut s, us(u64::from(t), freq));
    }
    for &t in &rec.ph {
        field(&mut s, us(u64::from(t), freq));
    }
    for &t in &rec.phw {
        field(&mut s, us(u64::from(t), freq));
    }
    for &c in &rec.phc {
        field(&mut s, cpu_us(c, cycles_per_us));
    }
    for &ns in &rec.pk_ns {
        field(&mut s, ns / 1000);
    }
    s
}

/// Upper edges (ms) of the bins of the histogram of the sends' wall; one more takes the rest.
const EDGES_MS: [f64; 8] = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0];

fn bin_of(wall_ms: f64) -> usize {
    EDGES_MS
        .iter()
        .position(|&e| wall_ms < e)
        .unwrap_or(EDGES_MS.len())
}

/// The phases the lines name by themselves, as the lane's budget does: (name, the phases it adds up).
fn main_columns() -> Vec<(&'static str, Vec<usize>)> {
    use super::math::p;
    vec![
        ("kept_front", vec![p::KEPT_FRONT]),
        ("card_before", vec![p::CARD_BEFORE]),
        ("kept_send", vec![p::KEPT_SEND]),
        ("steps", vec![p::STEPS]),
        ("plan", vec![p::PLAN, p::PLAN_STEPS]),
        // The sync list and what the card's copies leave after `card_before`.
        (
            "card(sync)",
            vec![p::CARD, p::CARD_DECLARE, p::CARD_PENDING],
        ),
        ("send(ECL)", vec![p::SEND]),
        ("heaps", vec![p::HEAPS]),
        (
            "tail",
            vec![
                p::NOTE,
                p::SETTLE,
                p::LAND,
                p::SWEEP,
                p::PRESENT_PREP,
                p::PRESENT_SEND,
                p::PRESENT_SL,
                p::PRESENT_SC,
                p::PRESENT_AFTER,
                p::PRESENT_METER,
                p::CRIT_LINE,
            ],
        ),
    ]
}

/// The lines of one window: `seconds` long, `recs` the records in it.
pub(super) fn summarize(
    recs: &[Rec],
    freq: u64,
    cycles_per_us: f64,
    seconds: f64,
    lost: u64,
    heavy_ms: f64,
    top: usize,
) -> Vec<String> {
    let sends: Vec<&Rec> = recs.iter().filter(|r| r.kind == SEND).collect();
    let tails: Vec<&Rec> = recs.iter().filter(|r| r.kind == TAIL).collect();
    if sends.is_empty() && tails.is_empty() {
        return Vec::new();
    }
    let frames = tails.len().max(1) as f64;
    let wall_ms = |r: &Rec| ms(r.wall, freq);
    let sum_sends: f64 = sends.iter().map(|r| wall_ms(r)).sum();
    let sum_tails: f64 = tails.iter().map(|r| wall_ms(r)).sum();
    let heavy: Vec<&Rec> = sends
        .iter()
        .copied()
        .filter(|r| wall_ms(r) >= heavy_ms)
        .collect();
    let heavy_wall: f64 = heavy.iter().map(|r| wall_ms(r)).sum();
    let mut out = Vec::new();
    out.push(format!(
        "sends (VICTORY_SEND_STAMPS, {seconds:.1} s, {:.0} frames): {} sends ({:.1} a frame) of {:.1} ms a frame and the tails {:.1} ms; {:.2} a frame of {heavy_ms:.0} ms or more carry {:.1} ms a frame ({:.0} % of the sends' wall){}",
        tails.len(),
        sends.len(),
        sends.len() as f64 / frames,
        sum_sends / frames,
        sum_tails / frames,
        heavy.len() as f64 / frames,
        heavy_wall / frames,
        if sum_sends > 0.0 { 100.0 * heavy_wall / sum_sends } else { 0.0 },
        if lost > 0 { format!("; records lost to the ring: {lost}") } else { String::new() },
    ));
    // The histogram of the sends' wall.
    let mut hist = [(0u64, 0.0f64); EDGES_MS.len() + 1];
    for r in &sends {
        let w = wall_ms(r);
        let b = &mut hist[bin_of(w)];
        b.0 += 1;
        b.1 += w;
    }
    let mut text = String::from("send wall histogram (sends, ms a frame):");
    for (i, (n, total)) in hist.iter().enumerate() {
        let label = if i < EDGES_MS.len() {
            format!("<{}", EDGES_MS[i])
        } else {
            format!(">={}", EDGES_MS[EDGES_MS.len() - 1])
        };
        text.push_str(&format!(" {label} ms {n} ({:.1}),", total / frames));
    }
    text.pop();
    out.push(text);
    // What the heavy sends have in common, against the rest.
    if !heavy.is_empty() {
        let rest: Vec<&Rec> = sends
            .iter()
            .copied()
            .filter(|r| wall_ms(r) < heavy_ms)
            .collect();
        out.push(common_line(&heavy, "heavy", freq, cycles_per_us));
        if !rest.is_empty() {
            out.push(common_line(&rest, "the rest", freq, cycles_per_us));
        }
    }
    // The heaviest few, with their phases.
    let mut order: Vec<&Rec> = sends.clone();
    order.sort_by_key(|r| std::cmp::Reverse(r.wall));
    for (i, r) in order.iter().take(top).enumerate() {
        out.push(heavy_line(i + 1, r, freq, cycles_per_us));
    }
    out
}

/// The means of a set of sends: the wall, what they moved and the main columns of their phases (ms a send).
fn common_line(set: &[&Rec], name: &str, freq: u64, cycles_per_us: f64) -> String {
    let n = set.len() as f64;
    let mean = |f: &dyn Fn(&Rec) -> f64| set.iter().map(|r| f(r)).sum::<f64>() / n;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let compute = set.iter().filter(|r| r.flags & F_COMPUTE != 0).count();
    let late = set.iter().filter(|r| r.flags & F_LATE != 0).count();
    let staged = set.iter().filter(|r| r.flags & F_STAGED != 0).count();
    let mut text = format!(
        "sends, {name} ({}): wall {:.2} ms, cpu {:.2}, gap {:.2}, stamped waits {:.2}, outside the phases {:.2}; {:.1} lists, {:.1} copies taken ({:.2} MB), {:.2} MB sent up in {:.0} runs, {:.1} parks ({:.2} ms); {compute} on the compute queue, {late} sent ahead, {staged} by stage A; phases (ms a send):",
        set.len(),
        mean(&|r| ms(r.wall, freq)),
        mean(&|r| cpu_us(r.cycles, cycles_per_us) as f64 / 1000.0),
        mean(&|r| ms(r.gap, freq)),
        mean(&|r| ms(r.waited(), freq)),
        mean(&|r| ms(r.wall.saturating_sub(r.phased()), freq)),
        mean(&|r| f64::from(r.lists)),
        mean(&|r| f64::from(r.takes)),
        mean(&|r| mb(r.taken)),
        mean(&|r| mb(r.sent)),
        mean(&|r| f64::from(r.runs)),
        mean(&|r| r.parked().0 as f64),
        mean(&|r| r.parked().1 as f64 / 1e6),
    );
    let columns = main_columns();
    let mut named = vec![false; P];
    for (label, ids) in &columns {
        let wall = mean(&|r| ids.iter().map(|&i| ms(u64::from(r.ph[i]), freq)).sum());
        let cpu = mean(&|r| {
            ids.iter()
                .map(|&i| cpu_us(r.phc[i], cycles_per_us) as f64 / 1000.0)
                .sum()
        });
        for &i in ids {
            named[i] = true;
        }
        text.push_str(&format!(" {label} {wall:.2} (cpu {cpu:.2}),"));
    }
    let other = mean(&|r| {
        (0..P)
            .filter(|&i| !named[i])
            .map(|i| ms(u64::from(r.ph[i]), freq))
            .sum()
    });
    text.push_str(&format!(" other {other:.2}"));
    text
}

/// One send, with its phases that took the most.
fn heavy_line(rank: usize, r: &Rec, freq: u64, cycles_per_us: f64) -> String {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let (parks, parks_ns) = r.parked();
    let mut text = format!(
        "heavy send #{rank}: frame {} number {} {} {} lists{}{}{}: wall {:.2} ms (cpu {:.2}, stamped waits {:.2}, outside the phases {:.2}), gap {:.2}; {} copies taken ({:.2} MB), {:.2} MB sent up in {} runs; phases:",
        r.frame,
        r.number,
        queue_name(r),
        r.lists,
        if r.flags & F_LATE != 0 {
            ", sent ahead"
        } else {
            ""
        },
        if r.flags & F_STAGED != 0 {
            ", stage A"
        } else {
            ""
        },
        if r.flags & F_PRESENT != 0 {
            ", the present's"
        } else {
            ""
        },
        ms(r.wall, freq),
        cpu_us(r.cycles, cycles_per_us) as f64 / 1000.0,
        ms(r.waited(), freq),
        ms(r.wall.saturating_sub(r.phased()), freq),
        ms(r.gap, freq),
        r.takes,
        mb(r.taken),
        mb(r.sent),
        r.runs,
    );
    let mut phases: Vec<usize> = (0..P).filter(|&i| r.ph[i] > 0).collect();
    phases.sort_by_key(|&i| std::cmp::Reverse(r.ph[i]));
    for &i in phases.iter().take(6) {
        text.push_str(&format!(
            " {} {:.2} (cpu {:.2}, wait {:.2}),",
            PHASE_NAMES[i],
            ms(u64::from(r.ph[i]), freq),
            cpu_us(r.phc[i], cycles_per_us) as f64 / 1000.0,
            ms(u64::from(r.phw[i]), freq),
        ));
    }
    text.push_str(" lane waits:");
    let mut kinds: Vec<usize> = (0..K).filter(|&i| r.lk[i] > 0).collect();
    kinds.sort_by_key(|&i| std::cmp::Reverse(r.lk[i]));
    for &i in kinds.iter().take(4) {
        text.push_str(&format!(
            " {} {:.2},",
            KIND_NAMES[i],
            ms(u64::from(r.lk[i]), freq)
        ));
    }
    text.push_str(&format!(
        " parks: {parks} in {:.2} ms",
        parks_ns as f64 / 1e6
    ));
    let mut by: Vec<usize> = (0..PK).filter(|&i| r.pk_ns[i] > 0).collect();
    by.sort_by_key(|&i| std::cmp::Reverse(r.pk_ns[i]));
    for &i in by.iter().take(3) {
        text.push_str(&format!(
            " {} {}x {:.2},",
            PARK_NAMES[i],
            r.pk_n[i],
            r.pk_ns[i] as f64 / 1e6
        ));
    }
    text.trim_end_matches(',').to_owned()
}

/// The record of `frame` in the ring, if it is still there (the tests').
#[cfg(test)]
pub(super) fn in_ring(frame: u64) -> Option<Rec> {
    let guard = lock();
    let ring = guard.as_ref()?;
    let mut all = Vec::new();
    ring.read_from(0, &mut all);
    all.into_iter().rev().find(|r| r.frame == frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crit::math::p;

    const FREQ: u64 = 10_000_000;

    fn ticks_of(ms: f64) -> u64 {
        (ms * FREQ as f64 / 1000.0) as u64
    }

    /// A send record made by hand: `wall_ms` long, with `front_ms` of it in `kept_front`.
    fn send(wall_ms: f64, front_ms: f64) -> Rec {
        let mut r = Rec::new();
        r.kind = SEND;
        r.wall = ticks_of(wall_ms);
        r.gap = r.wall;
        r.ph[p::KEPT_FRONT] = sat(ticks_of(front_ms));
        r.phw[p::KEPT_FRONT] = sat(ticks_of(front_ms / 2.0));
        r.phc[p::KEPT_FRONT] = 3_000_000;
        r.cycles = 6_000_000;
        r.lists = 3;
        r.takes = 12;
        r.taken = 3 << 20;
        r.sent = 2 << 20;
        r.runs = 40;
        r
    }

    #[test]
    fn the_phases_waits_and_parks_added_up_become_one_record_at_the_boundary() {
        let mut acc = Acc::new();
        let mut rec = Rec::new();
        // The first boundary of a thread only starts: there is nothing to say of the time before it.
        assert!(!acc.close(&mut rec, SEND, 1_000, 10, [0; 4]));
        acc.phase_own(p::KEPT_FRONT, 500, 2_000);
        acc.phase_own(p::KEPT_FRONT, 250, 1_000);
        acc.phase_wait(p::KEPT_FRONT, 300);
        acc.kind_wait(2, 40);
        acc.park(0, 5_000);
        acc.park(0, 7_000);
        acc.park(99, 1_000);
        assert!(acc.close(&mut rec, SEND, 5_000, 4_010, [3, 4096, 8192, 7]));
        assert_eq!(
            (rec.kind, rec.wall, rec.gap, rec.cycles),
            (SEND, 4_000, 4_000, 4_000)
        );
        assert_eq!(rec.ph[p::KEPT_FRONT], 750);
        assert_eq!(rec.phw[p::KEPT_FRONT], 300);
        assert_eq!(rec.phc[p::KEPT_FRONT], 3_000);
        assert_eq!(rec.lk[2], 40);
        assert_eq!((rec.pk_n[0], rec.pk_ns[0]), (2, 12_000));
        // (A kind that is not known goes to the last.)
        assert_eq!((rec.pk_n[PK - 1], rec.pk_ns[PK - 1]), (1, 1_000));
        assert_eq!(
            (rec.takes, rec.taken, rec.sent, rec.runs),
            (3, 4096, 8192, 7)
        );
        // The next record starts from nothing: what was added is not counted twice, and the counters are read as differences.
        let mut next = Rec::new();
        assert!(acc.close(&mut next, SEND, 6_000, 4_510, [4, 5096, 8192, 9]));
        assert_eq!((next.wall, next.gap, next.cycles), (1_000, 1_000, 500));
        assert_eq!(next.ph[p::KEPT_FRONT], 0);
        assert_eq!(next.lk[2], 0);
        assert_eq!(next.pk_n[0], 0);
        assert_eq!(
            (next.takes, next.taken, next.sent, next.runs),
            (1, 1000, 0, 2)
        );
        // A tail has no gap, and does not move the last send's time: the next send's gap runs from that send.
        let mut tail = Rec::new();
        assert!(acc.close(&mut tail, TAIL, 9_000, 5_000, [4, 5096, 8192, 9]));
        assert_eq!((tail.kind, tail.wall, tail.gap), (TAIL, 3_000, 0));
        let mut after = Rec::new();
        assert!(acc.close(&mut after, SEND, 9_500, 5_100, [4, 5096, 8192, 9]));
        assert_eq!((after.wall, after.gap), (500, 3_500));
    }

    #[test]
    fn a_phase_or_kind_that_does_not_exist_is_dropped_and_a_long_time_saturates() {
        let mut acc = Acc::new();
        acc.phase_own(P + 3, 10, 10);
        acc.phase_wait(P + 3, 10);
        acc.kind_wait(K + 3, 10);
        acc.phase_own(p::STEPS, u64::MAX / 2, 1);
        let mut rec = Rec::new();
        acc.close(&mut rec, SEND, 1, 0, [0; 4]);
        assert!(acc.close(&mut rec, SEND, 2, 0, [0; 4]));
        assert_eq!(
            rec.ph[p::STEPS],
            0,
            "(the second record holds nothing: the first only started)"
        );
        let mut acc = Acc::new();
        acc.close(&mut rec, SEND, 1, 0, [0; 4]);
        acc.phase_own(p::STEPS, u64::MAX / 2, 1);
        assert!(acc.close(&mut rec, SEND, 2, 0, [0; 4]));
        assert_eq!(rec.ph[p::STEPS], u32::MAX);
    }

    #[test]
    fn the_ring_keeps_the_last_records_and_counts_what_the_reader_missed() {
        let mut ring = Ring::new();
        let mut out = Vec::new();
        for i in 0..(RING as u64 + 10) {
            let at = ring.place();
            at.number = i + 1;
            ring.next += 1;
        }
        let (next, lost) = ring.read_from(0, &mut out);
        assert_eq!(next, RING as u64 + 10);
        assert_eq!(lost, 10);
        assert_eq!(out.len(), RING);
        assert_eq!(out[0].number, 11);
        assert_eq!(out.last().unwrap().number, RING as u64 + 10);
        // Reading on from where it stopped gives nothing, and one more record gives one.
        let mut more = Vec::new();
        assert_eq!(ring.read_from(next, &mut more), (next, 0));
        assert!(more.is_empty());
        ring.place().number = 7;
        ring.next += 1;
        assert_eq!(ring.read_from(next, &mut more), (next + 1, 0));
        assert_eq!(more.len(), 1);
    }

    #[test]
    fn the_summary_names_the_heaviest_sends_with_their_phases_and_bins_the_wall() {
        let mut recs: Vec<Rec> = (0..20).map(|_| send(0.4, 0.1)).collect();
        recs.push(send(12.0, 7.5));
        recs.push(send(6.0, 1.0));
        recs.push(send(30.0, 20.0));
        let mut tail = Rec::new();
        tail.kind = TAIL;
        tail.wall = ticks_of(4.0);
        recs.push(tail);
        let mut heavy = recs[22].clone();
        heavy.number = 99;
        heavy.frame = 7;
        heavy.flags = F_COMPUTE | F_LATE;
        recs[22] = heavy;
        let lines = summarize(&recs, FREQ, 3_000.0, 5.0, 0, 5.0, 2);
        let text = lines.join("\n");
        // One frame (one tail): 23 sends, three of them heavy and carrying the larger part of the wall.
        assert!(lines[0].contains("23 sends"), "{text}");
        assert!(lines[0].contains("3.00 a frame of 5 ms or more"), "{text}");
        // The histogram has a bin for the 30 ms send (20..50 ms) and for each of the others.
        assert!(lines[1].contains("<0.5 ms 20 ("), "{text}");
        assert!(lines[1].contains("<50 ms 1 ("), "{text}");
        assert!(lines[1].contains("<20 ms 1 ("), "{text}");
        // The heavy and the rest are said, and the heaviest first, as many as asked, with the phase that took the most.
        assert!(text.contains("sends, heavy (3)"), "{text}");
        assert!(text.contains("sends, the rest (20)"), "{text}");
        let tops: Vec<&String> = lines
            .iter()
            .filter(|l| l.starts_with("heavy send #"))
            .collect();
        assert_eq!(tops.len(), 2, "{text}");
        assert!(
            tops[0].contains("#1: frame 7 number 99 compute 3 lists, sent ahead: wall 30.00 ms"),
            "{text}"
        );
        assert!(
            tops[0].contains("kept_front 20.00 (cpu 1.00, wait 10.00)"),
            "{text}"
        );
        assert!(
            tops[1].contains("#2") && tops[1].contains("wall 12.00 ms"),
            "{text}"
        );
        // The common line carries what the sends moved.
        assert!(
            text.contains("3.0 lists, 12.0 copies taken (3.00 MB), 2.00 MB sent up in 40 runs"),
            "{text}"
        );
        // Nothing to say of an empty window.
        assert!(summarize(&[], FREQ, 3_000.0, 5.0, 0, 5.0, 2).is_empty());
    }

    #[test]
    fn a_row_of_the_file_has_the_columns_of_the_header_and_leaves_zeros_empty() {
        let mut r = send(8.0, 5.0);
        r.frame = 12;
        r.number = 345;
        r.flags = F_LATE;
        r.pk_n[0] = 2;
        r.pk_ns[0] = 1_500_000;
        r.lk[12] = sat(ticks_of(2.0));
        let header = csv_header();
        let row = csv_row(1, &r, 0, FREQ, 3_000.0);
        assert_eq!(header.split(',').count(), row.split(',').count());
        let cols: Vec<&str> = header.split(',').collect();
        let vals: Vec<&str> = row.split(',').collect();
        let at = |name: &str| vals[cols.iter().position(|c| *c == name).unwrap()];
        assert_eq!(at("kind"), "send");
        assert_eq!(at("frame"), "12");
        assert_eq!(at("number"), "345");
        assert_eq!(at("queue"), "direct");
        assert_eq!(at("lists"), "3");
        assert_eq!(at("wall_us"), "8000");
        assert_eq!(at("cpu_us"), "2000");
        assert_eq!(at("taken_kb"), "3072");
        assert_eq!(at("sent_kb"), "2048");
        assert_eq!(at("lp_kept_front_us"), "5000");
        assert_eq!(at("lpw_kept_front_us"), "2500");
        assert_eq!(at("lpc_kept_front_us"), "1000");
        assert_eq!(at("lk_flights_read_us"), "2000");
        assert_eq!(at("pk_WaitOnAddress_us"), "1500");
        assert_eq!(at("parks"), "2");
        // A phase that took nothing is an empty field.
        assert_eq!(at("lp_steps_us"), "");
        assert!(cols.contains(&"lp_card_before_us") && cols.contains(&"lpc_plan_steps_us"));
    }

    #[test]
    fn the_collector_writes_the_heavy_sends_and_the_tails_and_stops_at_its_bound() {
        use std::sync::Arc;
        #[derive(Clone, Default)]
        struct Sink(Arc<Mutex<Vec<u8>>>);
        impl Write for Sink {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let sink = Sink::default();
        let mut c = Collector::new(Some(Box::new(sink.clone())), (FREQ, 0));
        c.csv_us = 1_000;
        c.rows_most = 3;
        // The window the collector reads is filled by hand (the ring is the process's; `lines` reads it, here empty).
        c.window = vec![send(0.5, 0.1), send(2.0, 1.0), {
            let mut t = Rec::new();
            t.kind = TAIL;
            t.wall = ticks_of(3.0);
            t
        }];
        c.write_rows(0, FREQ, 0.0);
        let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        // The head, the header, then the 2 ms send and the tail (not the half millisecond one).
        assert!(lines[0].starts_with("# victory send stamps v1"), "{text}");
        assert!(lines[1].starts_with("n,kind,frame,number,queue"), "{text}");
        assert_eq!(lines.len(), 4, "{text}");
        assert!(
            lines[2].starts_with("1,send,") && lines[3].starts_with("2,tail,"),
            "{text}"
        );
    }

    #[test]
    fn the_names_of_the_parks_are_the_census_names_and_the_main_columns_name_real_phases() {
        assert_eq!(PARK_NAMES.len(), PK);
        let mut seen = vec![false; P];
        for (_, ids) in main_columns() {
            for i in ids {
                assert!(i < P);
                assert!(!seen[i], "{} is in two columns", PHASE_NAMES[i]);
                seen[i] = true;
            }
        }
        assert_eq!(PHASE_NAMES[p::KEPT_FRONT], "kept_front");
        assert_eq!(PHASE_NAMES[p::CARD_BEFORE], "card_before");
        assert_eq!(PHASE_NAMES[p::KEPT_SEND], "kept_send");
    }

    #[test]
    fn the_hooks_of_the_lane_end_in_a_record_of_the_ring_and_count_nothing_when_off() {
        // (Off for this thread: nothing is added, counted or written.)
        let before = counters();
        taken(10);
        sent_up(10, 1);
        park(0, 5);
        phase_wait(p::STEPS, 5);
        boundary(SEND, 9001, 1, 1, 0, 100, 1);
        assert_eq!(counters(), before);
        assert!(in_ring(9001).is_none());
        // On for this thread: the first boundary starts, the second says what came between.
        force(true);
        boundary(SEND, 9002, 1, 1, 0, 1_000, 10);
        phase_own(p::KEPT_SEND, 700, 3_000);
        phase_wait(p::KEPT_SEND, 200);
        kind_wait(12, 90);
        park(6, 40_000);
        taken(4096);
        sent_up(1 << 20, 9);
        boundary(SEND, 9002, 77, 4, F_LATE | F_STAGED, 6_000, 8_010);
        // A tail says the number of the last send of the thread.
        boundary(TAIL, 9003, 0, 0, 0, 7_000, 8_020);
        force(false);
        assert_eq!(in_ring(9003).map(|r| (r.kind, r.number)), Some((TAIL, 77)));
        let rec = in_ring(9002).expect("the second boundary of the thread wrote a record");
        assert_eq!(
            (rec.number, rec.lists, rec.flags),
            (77, 4, F_LATE | F_STAGED)
        );
        assert_eq!((rec.wall, rec.cycles), (5_000, 8_000));
        assert_eq!(
            (
                rec.ph[p::KEPT_SEND],
                rec.phw[p::KEPT_SEND],
                rec.phc[p::KEPT_SEND]
            ),
            (700, 200, 3_000)
        );
        assert_eq!((rec.lk[12], rec.pk_n[6], rec.pk_ns[6]), (90, 1, 40_000));
        // (The counters are the process's: other threads of the tests may add, never take away.)
        assert!(rec.takes >= 1 && rec.taken >= 4096 && rec.sent >= 1 << 20 && rec.runs >= 9);
    }

    #[test]
    fn a_record_is_small_enough_for_the_ring_to_stay_a_couple_of_megabytes() {
        assert!(
            std::mem::size_of::<Rec>() * RING < 4 << 20,
            "{}",
            std::mem::size_of::<Rec>()
        );
    }
}

//! Where the title's own frame goes: `VICTORY_TITLE_STATS=1` (or `=<path>`, which also writes `<path>.own.csv` (not `.frames.csv`: `VICTORY_CRIT` writes that, and two writers of one name left the short new rows over the head of the old file, TITLE6) and
//! `<path>.threads.csv`).
//!
//! TITLE1. The title's frame is ~93 ms on the machine and the console runs the same code in under 33 ms; the profiles say
//! what the title's threads execute but not what each critical thread is doing with its wall time, so this measures it,
//! for the thread that calls `Present` (the end of the title's frame chain: it waits for its own job threads) and for
//! every other title thread:
//!
//! - **run**: processor time of the thread (cycles of the thread: a wait is not in them);
//! - **waits in its imports** (objects, addresses, condition variables, sleeps, and yields: `Sleep(0)`/`SwitchToThread`),
//!   timed by wrappers of the title's imports that `syncshim` binds when this is on;
//! - **other**: wall time that is neither: ready for a processor (descheduled), blocked in one of our locks or write-fault
//!   handlers, page faults, I/O. For the present thread this is exact (its own wall time minus the first two); for the
//!   others it is shown beside the system's own view of them, sampled 20 times a second from the table of threads: the share
//!   of the samples in which the thread was **ready** (wants a processor and has none) is the descheduled part.
//!
//! What it prints every 5 s (with the CPU census):
//! 1. the present thread: period, the gate (the time it waits inside `Present` for the lane: not the title's own), the title's
//!    own frame (period minus the gate, median/p95/max), and the own frame as run + waits by kind + other;
//! 2. the title's busiest threads: ms a frame of each of those, the share of samples ready, switches a frame, where the
//!    thread woke (logical processors) and how busy the sibling of those processors was;
//! 3. the process: page faults a frame, system-wide and process-wide ready threads (a machine with more runnable threads than
//!    logical processors), whether a hypervisor is under the OS (every TLB miss then walks two page tables), and whether
//!    large pages could be asked for (the privilege);
//! 4. what each title thread's affinity, ideal processor and priority are, once, and again when they change.
//!
//! Off: a wrapper of an import is not even bound (see `syncshim::wanted`); the hook in `Present` is one load of a flag.

use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessorNumber, GetCurrentThread, GetCurrentThreadId,
};
use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

use crate::threadcpu::census::{Kind, Row};

/// What a title thread blocks in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum W {
    Object,
    Address,
    Cond,
    Sleep,
    Yield,
}

pub(crate) const KINDS: usize = 5;
const NAMES: [&str; KINDS] = ["objects", "addresses", "conditions", "sleeps", "yields"];
/// Logical processors a thread's wakes are told apart on.
const CPUS: usize = 64;
/// Threads that can be told apart.
const SLOTS: usize = 256;

// ---------------------------------------------------------------------------------------------------------------------
// The switch.

/// `VICTORY_TITLE_STATS`: nothing or `0`: off; `1`: on; anything else: on, and the files beginning with it.
pub(crate) fn parse_setting(text: &str) -> (bool, Option<String>) {
    match text.trim() {
        "" | "0" => (false, None),
        "1" => (true, None),
        path => (true, Some(path.to_string())),
    }
}

fn setting() -> &'static (bool, Option<String>) {
    static S: OnceLock<(bool, Option<String>)> = OnceLock::new();
    S.get_or_init(|| {
        std::env::var("VICTORY_TITLE_STATS").map_or((false, None), |v| parse_setting(&v))
    })
}

#[cfg(test)]
static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the statistics are on in this run (decided when the title's imports are bound, so a read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCED.load(Relaxed) {
        return true;
    }
    setting().0
}

// ---------------------------------------------------------------------------------------------------------------------
// The clock.

fn ticks() -> i64 {
    let mut t = 0i64;
    // SAFETY: an out pointer of the right size.
    unsafe { QueryPerformanceCounter(&mut t) };
    t
}

/// Nanoseconds in a tick of [`ticks`].
fn tick_ns() -> f64 {
    static NS: OnceLock<f64> = OnceLock::new();
    *NS.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: an out pointer of the right size.
        unsafe { QueryPerformanceFrequency(&mut f) };
        1e9 / (f.max(1) as f64)
    })
}

fn cycles_now() -> u64 {
    let mut c = 0u64;
    // SAFETY: the pseudo handle of this thread and an out pointer of the right size.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// Thread cycles in a nanosecond (counted at the rate of the timestamp counter).
fn cycles_per_ns() -> f64 {
    static GHZ: OnceLock<f64> = OnceLock::new();
    *GHZ.get_or_init(|| {
        let (before, began) = (cycles_now(), std::time::Instant::now());
        while began.elapsed() < std::time::Duration::from_millis(3) {
            std::hint::spin_loop();
        }
        let ns = began.elapsed().as_nanos().max(1) as f64;
        (cycles_now().saturating_sub(before) as f64 / ns).max(0.1)
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// What each thread counts: a slot of its own, found by a thread-local.

/// What the waits of one thread add up to (ticks of the clock), and how many there were; where it woke.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Waits {
    pub t: [u64; KINDS],
    pub n: [u64; KINDS],
    pub polls: u64,
    pub cpu: [u32; CPUS],
}

impl Waits {
    pub(crate) const fn zero() -> Self {
        Self {
            t: [0; KINDS],
            n: [0; KINDS],
            polls: 0,
            cpu: [0; CPUS],
        }
    }

    /// What was added since `was`.
    pub(crate) fn since(&self, was: &Waits) -> Waits {
        let mut out = Waits::zero();
        for i in 0..KINDS {
            out.t[i] = self.t[i].saturating_sub(was.t[i]);
            out.n[i] = self.n[i].saturating_sub(was.n[i]);
        }
        out.polls = self.polls.saturating_sub(was.polls);
        for i in 0..CPUS {
            out.cpu[i] = self.cpu[i].saturating_sub(was.cpu[i]);
        }
        out
    }

    fn add(&mut self, o: &Waits) {
        for i in 0..KINDS {
            self.t[i] += o.t[i];
            self.n[i] += o.n[i];
        }
        self.polls += o.polls;
        for i in 0..CPUS {
            self.cpu[i] += o.cpu[i];
        }
    }

    /// Wall ns of all the waits.
    pub(crate) fn wait_ns(&self) -> f64 {
        self.t.iter().sum::<u64>() as f64 * tick_ns()
    }
}

#[repr(align(64))]
struct Slot {
    tid: AtomicU32,
    t: [AtomicU64; KINDS],
    n: [AtomicU64; KINDS],
    polls: AtomicU64,
    cpu: [AtomicU32; CPUS],
}

impl Slot {
    const fn new() -> Self {
        Self {
            tid: AtomicU32::new(0),
            t: [const { AtomicU64::new(0) }; KINDS],
            n: [const { AtomicU64::new(0) }; KINDS],
            polls: AtomicU64::new(0),
            cpu: [const { AtomicU32::new(0) }; CPUS],
        }
    }

    fn read(&self) -> Waits {
        let mut w = Waits::zero();
        for i in 0..KINDS {
            w.t[i] = self.t[i].load(Relaxed);
            w.n[i] = self.n[i].load(Relaxed);
        }
        w.polls = self.polls.load(Relaxed);
        for i in 0..CPUS {
            w.cpu[i] = self.cpu[i].load(Relaxed);
        }
        w
    }
}

static TABLE: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];
static NEXT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// 0: not yet; `usize::MAX`: no slot left; otherwise slot + 1.
    static MINE: Cell<usize> = const { Cell::new(0) };
}

fn mine() -> Option<&'static Slot> {
    match MINE.get() {
        usize::MAX => None,
        0 => {
            let n = NEXT.fetch_add(1, Relaxed);
            if n >= SLOTS {
                MINE.set(usize::MAX);
                return None;
            }
            // SAFETY: a plain query.
            TABLE[n].tid.store(unsafe { GetCurrentThreadId() }, Relaxed);
            MINE.set(n + 1);
            Some(&TABLE[n])
        }
        n => Some(&TABLE[n - 1]),
    }
}

/// Runs `call` (a blocking import of the title's) and adds its wall time to the calling thread's. A call that is not
/// blocking (a poll) is counted by [`polled`].
pub(crate) fn timed<R>(kind: W, call: impl FnOnce() -> R) -> R {
    if !on() {
        return call();
    }
    let began = ticks();
    let result = call();
    // What the call left in the thread's last error is the title's to read after it: nothing here may change it.
    let error = last_error();
    let spent = ticks().saturating_sub(began).max(0) as u64;
    if let Some(s) = mine() {
        s.t[kind as usize].fetch_add(spent, Relaxed);
        s.n[kind as usize].fetch_add(1, Relaxed);
        // SAFETY: a plain query.
        let cpu = unsafe { GetCurrentProcessorNumber() } as usize;
        s.cpu[cpu.min(CPUS - 1)].fetch_add(1, Relaxed);
    }
    set_last_error(error);
    result
}

/// The calling thread's last error (what `GetLastError` says).
pub(crate) fn last_error() -> u32 {
    // SAFETY: a plain query of this thread.
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

pub(crate) fn set_last_error(error: u32) {
    // SAFETY: a plain store in this thread.
    unsafe { windows_sys::Win32::Foundation::SetLastError(error) };
}

/// Runs `f` and leaves the thread's last error as it was: for what is said or counted around a call of the title's.
pub(crate) fn keeping_last_error<R>(f: impl FnOnce() -> R) -> R {
    let error = last_error();
    let result = f();
    set_last_error(error);
    result
}

/// For tests: the statistics are on in this process.
#[cfg(test)]
pub(crate) fn force_on_for_tests() {
    FORCED.store(true, Relaxed);
}

/// A wait with a timeout of 0.
pub(crate) fn polled() {
    if on()
        && let Some(s) = mine()
    {
        s.polls.fetch_add(1, Relaxed);
    }
}

/// Every thread that has a slot: what its waits add up to, by thread id (the slots of a reused id add).
fn collect() -> HashMap<u32, Waits> {
    let used = NEXT.load(Relaxed).min(SLOTS);
    let mut by: HashMap<u32, Waits> = HashMap::new();
    for s in &TABLE[..used] {
        let tid = s.tid.load(Relaxed);
        if tid != 0 {
            by.entry(tid).or_insert_with(Waits::zero).add(&s.read());
        }
    }
    by
}

// ---------------------------------------------------------------------------------------------------------------------
// The title's frame, as the thread that presents it sees it.

/// One frame of the present thread: from one call of `Present` to the next.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    pub period_ns: f64,
    /// The time inside the previous `Present` call (the wait for the lane): not the title's own.
    pub gate_ns: f64,
    pub run_ns: f64,
    pub waits: Waits,
}

impl Sample {
    pub(crate) fn own_ns(&self) -> f64 {
        (self.period_ns - self.gate_ns).max(0.0)
    }

    /// The part of the title's own frame that is neither running nor waiting in an import: ready for a processor, blocked
    /// in a lock or fault handler of ours, page faults, I/O.
    pub(crate) fn other_ns(&self) -> f64 {
        (self.own_ns() - self.run_ns - self.waits.wait_ns()).max(0.0)
    }
}

/// The samples of a window, and what they add up to.
#[derive(Clone, Debug, Default)]
pub(crate) struct Window {
    pub period: f64,
    pub gate: f64,
    pub run: f64,
    pub other: f64,
    pub waits: [f64; KINDS],
    pub calls: [u64; KINDS],
    pub polls: u64,
    pub own: Vec<f64>,
}

impl Window {
    pub(crate) fn frames(&self) -> usize {
        self.own.len()
    }

    pub(crate) fn add(&mut self, s: &Sample) {
        self.period += s.period_ns;
        self.gate += s.gate_ns;
        self.run += s.run_ns;
        self.other += s.other_ns();
        for i in 0..KINDS {
            self.waits[i] += s.waits.t[i] as f64 * tick_ns();
            self.calls[i] += s.waits.n[i];
        }
        self.polls += s.waits.polls;
        self.own.push(s.own_ns());
    }

    /// The line of the window, ms a frame. `None` with no frame in it.
    pub(crate) fn text(&self, tid: u32, name: &str) -> Option<String> {
        let n = self.frames();
        if n == 0 {
            return None;
        }
        let ms = |ns: f64| ns / 1e6 / n as f64;
        let mut own = self.own.clone();
        own.sort_by(|a, b| a.total_cmp(b));
        let at = |q: f64| own[((own.len() - 1) as f64 * q).round() as usize] / 1e6;
        let own_mean = ms(self.period - self.gate);
        let pct = |ns: f64| {
            if own_mean > 0.0 {
                ms(ns) / own_mean * 100.0
            } else {
                0.0
            }
        };
        let waits: Vec<String> = (0..KINDS)
            .filter(|&i| self.calls[i] > 0)
            .map(|i| {
                format!(
                    "{} {:.1} ({:.0} calls)",
                    NAMES[i],
                    ms(self.waits[i]),
                    self.calls[i] as f64 / n as f64
                )
            })
            .collect();
        let total_waits: f64 = self.waits.iter().sum();
        Some(format!(
            "title frame, as the thread that presents it (tid {tid} {name}) sees it, over {n} presents (VICTORY_TITLE_STATS): period {:.1} ms = the gate {:.1} (waiting inside Present for the lane) + the title's own {:.1} (median {:.1}, p95 {:.1}, max {:.1}); the own frame is running {:.1} ({:.0}%) + waiting in imports {:.1} ({:.0}%: {}) + other {:.1} ({:.0}%: ready for a processor, our locks and fault handlers, page faults); polls with a timeout of 0 {:.0} a frame",
            ms(self.period),
            ms(self.gate),
            own_mean,
            at(0.5),
            at(0.95),
            at(1.0),
            ms(self.run),
            pct(self.run),
            ms(total_waits),
            pct(total_waits),
            if waits.is_empty() {
                "none".to_string()
            } else {
                waits.join(", ")
            },
            ms(self.other),
            pct(self.other),
            self.polls as f64 / n as f64
        ))
    }
}

struct Enter {
    at: i64,
    cycles: u64,
    waits: Waits,
}

struct Frames {
    tid: u32,
    prev: Option<Enter>,
    prev_exit: Option<i64>,
    window: Window,
    csv: Option<std::io::BufWriter<std::fs::File>>,
    count: u64,
}

static FRAMES: Mutex<Option<Frames>> = Mutex::new(None);

fn frames() -> std::sync::MutexGuard<'static, Option<Frames>> {
    FRAMES.lock().unwrap_or_else(|e| e.into_inner())
}

fn csv_open(suffix: &str, header: &str) -> Option<std::io::BufWriter<std::fs::File>> {
    let path = setting().1.as_ref()?;
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(format!("{path}.{suffix}.csv")).ok()?);
    writeln!(w, "{header}").ok()?;
    Some(w)
}

/// The title's `Present` call: from here until it is dropped.
pub(crate) struct PresentSpan(Option<i64>);

/// The title calls `Present` on this thread.
pub(crate) fn present() -> PresentSpan {
    if !on() {
        return PresentSpan(None);
    }
    let at = ticks();
    let cycles = cycles_now();
    let waits = mine().map(Slot::read).unwrap_or_else(Waits::zero);
    // SAFETY: a plain query.
    let tid = unsafe { GetCurrentThreadId() };
    let mut guard = frames();
    let f = guard.get_or_insert_with(|| Frames {
        tid,
        prev: None,
        prev_exit: None,
        window: Window::default(),
        csv: csv_open(
            "own",
            "frame,period_ms,gate_ms,own_ms,run_ms,other_ms,w_objects_ms,w_addresses_ms,w_conditions_ms,w_sleeps_ms,w_yields_ms,polls",
        ),
        count: 0,
    });
    if f.tid != tid {
        // The title presents from another thread now: start over with it.
        f.tid = tid;
        f.prev = None;
        f.prev_exit = None;
    }
    if let Some(p) = f.prev.take() {
        let tn = tick_ns();
        let sample = Sample {
            period_ns: at.saturating_sub(p.at) as f64 * tn,
            gate_ns: f
                .prev_exit
                .map_or(0.0, |e| e.saturating_sub(p.at) as f64 * tn),
            run_ns: cycles.saturating_sub(p.cycles) as f64 / cycles_per_ns(),
            waits: waits.since(&p.waits),
        };
        f.count += 1;
        if let Some(csv) = f.csv.as_mut() {
            let ms = |ns: f64| ns / 1e6;
            let w = |i: usize| ms(sample.waits.t[i] as f64 * tn);
            let _ = writeln!(
                csv,
                "{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{}",
                f.count,
                ms(sample.period_ns),
                ms(sample.gate_ns),
                ms(sample.own_ns()),
                ms(sample.run_ns),
                ms(sample.other_ns()),
                w(0),
                w(1),
                w(2),
                w(3),
                w(4),
                sample.waits.polls
            );
        }
        f.window.add(&sample);
    }
    f.prev = Some(Enter { at, cycles, waits });
    f.prev_exit = None;
    PresentSpan(Some(at))
}

impl Drop for PresentSpan {
    fn drop(&mut self) {
        if self.0.is_some()
            && let Some(f) = frames().as_mut()
        {
            f.prev_exit = Some(ticks());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The table of threads, sampled: ready or not.

const SYSTEM_THREAD_PRIORITY: usize = 0x38;
const SYSTEM_THREAD_BASE: usize = 0x3C;
const SYSTEM_THREAD_WAIT_REASON: usize = 0x48;
// The layout of the table is `switches`'.
use crate::threadcpu::switches::{
    PROCESS_FIRST_THREAD, PROCESS_PID, PROCESS_THREADS, THREAD_ID, THREAD_SIZE, THREAD_STATE,
    THREAD_SWITCHES,
};

/// What the table says of one thread of ours at a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seen {
    pub tid: u32,
    /// `KTHREAD_STATE`: 1 ready, 2 running, 3 standby, 5 waiting, 7 deferred ready.
    pub state: u32,
    pub switches: u32,
    pub priority: i32,
    pub base: i32,
    pub wait_reason: u32,
}

impl Seen {
    fn ready(&self) -> bool {
        matches!(self.state, 1 | 3 | 7)
    }
}

/// One look at the system's table: our threads, and how many threads of all processes are ready and running.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Look {
    pub ours: Vec<Seen>,
    pub system_ready: u32,
    pub system_running: u32,
}

fn u32_at(buf: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(buf: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(buf.get(at..at + 8)?.try_into().ok()?))
}

/// A table of every process the system filled in: our threads (process `pid`) and the counts of ready and running threads of
/// all. `None` when the table is cut short before our process.
pub(crate) fn parse_look(buf: &[u8], pid: u32) -> Option<Look> {
    let mut look = Look::default();
    let mut found = false;
    let mut at = 0usize;
    loop {
        let next = u32_at(buf, at)? as usize;
        let count = u32_at(buf, at + PROCESS_THREADS as usize)? as usize;
        let ours = u64_at(buf, at + PROCESS_PID)? == u64::from(pid);
        for i in 0..count {
            let t = at + PROCESS_FIRST_THREAD + i * THREAD_SIZE;
            let Some(state) = u32_at(buf, t + THREAD_STATE) else {
                break;
            };
            match state {
                1 | 3 | 7 => look.system_ready += 1,
                2 => look.system_running += 1,
                _ => {}
            }
            if ours {
                look.ours.push(Seen {
                    tid: u64_at(buf, t + THREAD_ID)? as u32,
                    state,
                    switches: u32_at(buf, t + THREAD_SWITCHES)?,
                    priority: u32_at(buf, t + SYSTEM_THREAD_PRIORITY)? as i32,
                    base: u32_at(buf, t + SYSTEM_THREAD_BASE)? as i32,
                    wait_reason: u32_at(buf, t + SYSTEM_THREAD_WAIT_REASON)?,
                });
            }
        }
        found |= ours;
        if next == 0 {
            return found.then_some(look);
        }
        at += next;
    }
}

/// The table, read into a buffer kept between calls.
#[derive(Default)]
struct TableReader {
    buf: Vec<u8>,
}

impl TableReader {
    fn look(&mut self) -> Option<Look> {
        use crate::threadcpu::switches::{
            MOST_BYTES, STATUS_INFO_LENGTH_MISMATCH, SYSTEM_PROCESS_INFORMATION, query,
        };
        let call = query()?;
        if self.buf.len() < 1 << 20 {
            self.buf.resize(1 << 20, 0);
        }
        for _ in 0..6 {
            let mut needed = 0u32;
            // SAFETY: the buffer is as long as the length given; the call writes at most that and the length it needs.
            let status = unsafe {
                call(
                    SYSTEM_PROCESS_INFORMATION,
                    self.buf.as_mut_ptr(),
                    self.buf.len() as u32,
                    &mut needed,
                )
            };
            if status >= 0 {
                // SAFETY: a plain query.
                let pid = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() };
                return parse_look(&self.buf, pid);
            }
            if status != STATUS_INFO_LENGTH_MISMATCH {
                return None;
            }
            let size = (needed as usize + (256 << 10)).max(self.buf.len() + (256 << 10));
            if size > MOST_BYTES {
                return None;
            }
            self.buf.resize(size, 0);
        }
        None
    }
}

/// How often each thread was running, ready and waiting at the looks since the last line, and the system's ready threads.
#[derive(Default)]
pub(crate) struct Looks {
    pub looks: u32,
    by: HashMap<u32, [u32; 3]>,
    pub system_ready: u64,
    pub system_running: u64,
    pub process_ready: u64,
    last_switches: HashMap<u32, u32>,
}

impl Looks {
    pub(crate) fn add(&mut self, look: &Look) {
        self.looks += 1;
        self.system_ready += u64::from(look.system_ready);
        self.system_running += u64::from(look.system_running);
        for s in &look.ours {
            let e = self.by.entry(s.tid).or_insert([0; 3]);
            match s.state {
                2 => e[0] += 1,
                1 | 3 | 7 => {
                    e[1] += 1;
                    self.process_ready += 1;
                }
                _ => e[2] += 1,
            }
            self.last_switches.insert(s.tid, s.switches);
        }
    }

    /// The share of the looks (0..1) in which `tid` was ready for a processor.
    pub(crate) fn ready_share(&self, tid: u32) -> Option<f64> {
        let e = self.by.get(&tid)?;
        let n = e.iter().sum::<u32>();
        (n > 0).then(|| f64::from(e[1]) / f64::from(n))
    }

    pub(crate) fn running_share(&self, tid: u32) -> Option<f64> {
        let e = self.by.get(&tid)?;
        let n = e.iter().sum::<u32>();
        (n > 0).then(|| f64::from(e[0]) / f64::from(n))
    }
}

static LOOKS: Mutex<Option<Looks>> = Mutex::new(None);

fn looks() -> std::sync::MutexGuard<'static, Option<Looks>> {
    LOOKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sampling thread, started by the first line (`VICTORY_TITLE_STATS_HZ`, 20).
fn start_sampler() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let hz: u64 = std::env::var("VICTORY_TITLE_STATS_HZ")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(20)
            .clamp(1, 200);
        let spawned = std::thread::Builder::new().name("victory-title-stats".into()).spawn(move || {
            let mut reader = TableReader::default();
            let every = std::time::Duration::from_micros(1_000_000 / hz);
            loop {
                std::thread::sleep(every);
                if let Some(look) = reader.look() {
                    looks().get_or_insert_with(Looks::default).add(&look);
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title statistics: the sampling thread could not be started");
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// The lines of the census.

/// What the title's threads did in a window, one row each.
#[derive(Clone, Debug)]
pub(crate) struct ThreadRow {
    pub tid: u32,
    pub name: String,
    pub run_ms: f64,
    pub user_ms: f64,
    pub waits: Waits,
    pub ready: Option<f64>,
    pub running: Option<f64>,
}

/// The text of the busiest threads: ms a frame of running and of waits, the share of looks ready, where it woke.
pub(crate) fn threads_text(
    rows: &[ThreadRow],
    frames: u64,
    wall_ms: f64,
    busy: &[f64],
    topo: &[crate::place::Core],
) -> String {
    let f = frames.max(1) as f64;
    let parts: Vec<String> = rows
        .iter()
        .map(|r| {
            let waits_ms = r.waits.wait_ns() / 1e6 / f;
            let run = r.run_ms / f;
            let calls: f64 = r.waits.n.iter().sum::<u64>() as f64 / f;
            // Of the wall time of a frame: running, waiting in imports, the rest (ready, our locks, faults, I/O).
            let frame_ms = wall_ms / f;
            let rest = (frame_ms - run - waits_ms).max(0.0);
            let sib = crate::place::sibling_busy(topo, &r.waits.cpu, busy).map_or("-".to_string(), |s| format!("{:.0}%", s * 100.0));
            format!(
                "{} {}: runs {:.1} ms a frame ({:.0}% user), waits in imports {:.1} ms ({:.1} calls), the rest {:.1} ms{}{}, woke on {}, sibling busy {}",
                r.tid,
                if r.name.is_empty() { "-" } else { &r.name },
                run,
                if r.run_ms > 0.0 { r.user_ms / r.run_ms * 100.0 } else { 0.0 },
                waits_ms,
                calls,
                rest,
                r.ready.map_or(String::new(), |x| format!(", ready at {:.0}% of the looks", x * 100.0)),
                r.running.map_or(String::new(), |x| format!(", running at {:.0}%", x * 100.0)),
                crate::place::hist_text(&r.waits.cpu, 3),
                sib
            )
        })
        .collect();
    parts.join("; ")
}

/// One title thread's scheduling, as a text.
fn attrs_text(a: &crate::place::Attrs, sets: Option<&Seen>) -> String {
    format!(
        "priority {} (base {}), affinity {:#x}, ideal processor {}{}",
        a.priority,
        a.base,
        a.affinity,
        a.ideal.map_or("-".to_string(), |i| i.to_string()),
        sets.map_or(String::new(), |s| format!(
            ", at the last look {}",
            state_name(s.state)
        ))
    )
}

fn state_name(state: u32) -> &'static str {
    match state {
        1 => "ready",
        2 => "running",
        3 => "standby",
        5 => "waiting",
        7 => "deferred ready",
        _ => "other",
    }
}

/// Whether a hypervisor is under this system (CPUID leaf 1, ECX bit 31): then the processor walks two sets of page tables
/// on every miss of the TLB, which 4 KiB pages make often.
pub(crate) fn hypervisor() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: CPUID leaf 1 exists on every processor that runs this.
        unsafe { std::arch::x86_64::__cpuid(1).ecx >> 31 & 1 == 1 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether the process token holds the privilege to lock pages in memory (`SeLockMemoryPrivilege`), which large pages
/// need: `Some(enabled)` when it is held, `None` when it is not (the account has not been given the right).
fn lock_memory_privilege() -> Option<bool> {
    use windows_sys::Win32::Foundation::{CloseHandle, LUID};
    use windows_sys::Win32::Security::{
        GetTokenInformation, LookupPrivilegeValueW, TOKEN_QUERY, TokenPrivileges,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
    let mut luid = LUID {
        LowPart: 0,
        HighPart: 0,
    };
    // SAFETY: a NUL-terminated name and an out structure.
    if unsafe { LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) } == 0 {
        return None;
    }
    let mut token = std::ptr::null_mut();
    // SAFETY: the pseudo handle of this process and an out handle, closed below.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return None;
    }
    let mut needed = 0u32;
    // SAFETY: asks for the length.
    unsafe { GetTokenInformation(token, TokenPrivileges, std::ptr::null_mut(), 0, &mut needed) };
    let mut buf = vec![0u8; (needed as usize).max(64)];
    // SAFETY: the buffer is as long as the length given.
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenPrivileges,
            buf.as_mut_ptr().cast(),
            buf.len() as u32,
            &mut needed,
        )
    } != 0;
    // SAFETY: opened above.
    unsafe { CloseHandle(token) };
    if !ok {
        return None;
    }
    privilege_in(&buf, luid.LowPart, luid.HighPart)
}

/// In a `TOKEN_PRIVILEGES` (a count, then 12 bytes each: the LUID's two halves and the attributes): whether the privilege is
/// held, and enabled (`SE_PRIVILEGE_ENABLED_BY_DEFAULT` 1 or `SE_PRIVILEGE_ENABLED` 2).
pub(crate) fn privilege_in(buf: &[u8], low: u32, high: i32) -> Option<bool> {
    let count = u32_at(buf, 0)? as usize;
    (0..count).find_map(|i| {
        let at = 4 + 12 * i;
        (u32_at(buf, at)? == low && u32_at(buf, at + 4)? as i32 == high)
            .then(|| u32_at(buf, at + 8).map_or(false, |a| a & 3 != 0))
    })
}

/// The machine's memory-system facts, once.
fn memory_facts() -> String {
    // SAFETY: a plain query.
    let minimum = unsafe { windows_sys::Win32::System::Memory::GetLargePageMinimum() };
    format!(
        "hypervisor under the OS: {} (then every TLB miss walks two page tables); large page minimum {} KiB; the right to lock pages in memory (large pages): {}; the title's memory is 4 KiB pages (its private memory is write-watched, which large pages cannot be, and its 64 KiB views of one section are mapped one at a time)",
        if hypervisor() { "yes" } else { "no" },
        minimum >> 10,
        match lock_memory_privilege() {
            None => "not given to this account".to_string(),
            Some(true) => "given and enabled".to_string(),
            Some(false) => "given, not enabled in this process".to_string(),
        }
    )
}

struct LineState {
    last: HashMap<u32, Waits>,
    last_run: HashMap<u32, (u64, u64)>,
    attrs: HashMap<u32, String>,
    cpu_before: Vec<(u64, u64)>,
    topo: Vec<crate::place::Core>,
    faults: u32,
    announced: bool,
    csv: Option<std::io::BufWriter<std::fs::File>>,
    window: u64,
}

static LINE: Mutex<Option<LineState>> = Mutex::new(None);

/// The process's page faults since it began.
fn page_faults() -> u32 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: zeroed is a valid PROCESS_MEMORY_COUNTERS; an out structure of the size given.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
        c.PageFaultCount
    }
}

/// The lines of the title's statistics, with the numbers since the line before (called by the CPU census with the rows it
/// has walked: `was` is what each thread had run at the line before).
pub(crate) fn line(
    rows: &[Row],
    was: &HashMap<u32, (u64, u64)>,
    wall_ms: f64,
    frames_in_window: u64,
) {
    if !on() {
        return;
    }
    start_sampler();
    let mut guard = LINE.lock().unwrap_or_else(|e| e.into_inner());
    let st = guard.get_or_insert_with(|| {
        let topo = crate::place::topology(&crate::sched::system_cpu_sets(), &crate::place::os_cores());
        LineState {
            last: HashMap::new(),
            last_run: HashMap::new(),
            attrs: HashMap::new(),
            cpu_before: crate::place::cpu_times().unwrap_or_default(),
            topo,
            faults: page_faults(),
            announced: false,
            csv: csv_open(
                "threads",
                "window,tid,name,run_ms_per_frame,user_ms_per_frame,w_objects_ms,w_addresses_ms,w_conditions_ms,w_sleeps_ms,w_yields_ms,calls_per_frame,ready_share,running_share",
            ),
            window: 0,
        }
    });
    if !st.announced {
        st.announced = true;
        tracing::info!(
            "title statistics (VICTORY_TITLE_STATS): {}; {}",
            memory_facts(),
            crate::titlecpu::calls_text()
        );
    }
    let f = frames_in_window.max(1) as f64;
    st.window += 1;
    // The title's own frame, as the present thread sees it.
    let (present_tid, window) = {
        let mut g = frames();
        match g.as_mut() {
            Some(fr) => (fr.tid, std::mem::take(&mut fr.window)),
            None => (0, Window::default()),
        }
    };
    if let Some(text) = window.text(
        present_tid,
        rows.iter()
            .find(|r| r.tid == present_tid)
            .map_or("", |r| r.name.as_str()),
    ) {
        tracing::info!("{text}");
    }
    // Every title thread.
    let waits_now = collect();
    let taken = looks().take().unwrap_or_default();
    let mut thread_rows: Vec<ThreadRow> = Vec::new();
    for r in rows.iter().filter(|r| r.kind == Kind::Title) {
        let now = waits_now.get(&r.tid).cloned().unwrap_or_else(Waits::zero);
        let w = match st.last.insert(r.tid, now.clone()) {
            Some(before) => now.since(&before),
            None => Waits::zero(),
        };
        let (wu, wk) = was.get(&r.tid).copied().unwrap_or((r.user, r.kernel));
        let user = r.user.saturating_sub(wu) as f64 / 1e4;
        let kernel = r.kernel.saturating_sub(wk) as f64 / 1e4;
        st.last_run.insert(r.tid, (r.user, r.kernel));
        thread_rows.push(ThreadRow {
            tid: r.tid,
            name: r.name.clone(),
            run_ms: user + kernel,
            user_ms: user,
            waits: w,
            ready: taken.ready_share(r.tid),
            running: taken.running_share(r.tid),
        });
    }
    st.last.retain(|t, _| rows.iter().any(|r| r.tid == *t));
    thread_rows.sort_by(|a, b| b.run_ms.total_cmp(&a.run_ms));
    let times = crate::place::cpu_times().unwrap_or_default();
    let busy = crate::place::busy_between(&st.cpu_before, &times);
    st.cpu_before = times;
    if let Some(csv) = st.csv.as_mut() {
        for r in thread_rows.iter().filter(|r| r.run_ms / f >= 0.05) {
            let w = |i: usize| r.waits.t[i] as f64 * tick_ns() / 1e6 / f;
            let _ = writeln!(
                csv,
                "{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{},{}",
                st.window,
                r.tid,
                r.name.replace(',', ";"),
                r.run_ms / f,
                r.user_ms / f,
                w(0),
                w(1),
                w(2),
                w(3),
                w(4),
                r.waits.n.iter().sum::<u64>() as f64 / f,
                r.ready.map_or(String::new(), |x| format!("{x:.3}")),
                r.running.map_or(String::new(), |x| format!("{x:.3}"))
            );
        }
        let _ = csv.flush();
    }
    let busiest: Vec<ThreadRow> = thread_rows
        .iter()
        .filter(|r| r.run_ms / f >= 0.5)
        .take(8)
        .cloned()
        .collect();
    let all_run: f64 = thread_rows.iter().map(|r| r.run_ms).sum::<f64>() / f;
    let all_wait: f64 = thread_rows
        .iter()
        .map(|r| r.waits.wait_ns() / 1e6)
        .sum::<f64>()
        / f;
    tracing::info!(
        "title threads, ms a frame over {frames_in_window} frames in {wall_ms:.0} ms: {} threads together run {all_run:.1} and wait in imports {all_wait:.1} ({} threads of them run over 0.5); the busiest: {}",
        thread_rows.len(),
        thread_rows.iter().filter(|r| r.run_ms / f >= 0.5).count(),
        threads_text(&busiest, frames_in_window, wall_ms, &busy, &st.topo)
    );
    // The process: faults and runnable threads.
    let faults = page_faults();
    let n = f64::from(taken.looks.max(1));
    tracing::info!(
        "title statistics, the process: page faults {:.0} a frame; at {} looks of the table of threads (VICTORY_TITLE_STATS_HZ) {:.1} of our threads were ready for a processor on average and {:.1} running, in the whole system {:.1} ready and {:.1} running (a machine with 12 logical processors and more runnable threads than that makes every thread wait for a core)",
        f64::from(faults.wrapping_sub(st.faults)) / f,
        taken.looks,
        taken.process_ready as f64 / n,
        taken.by_running() / n,
        taken.system_ready as f64 / n,
        taken.system_running as f64 / n,
    );
    st.faults = faults;
    // What the title does with its threads.
    let by_tid: HashMap<u32, &Row> = rows.iter().map(|r| (r.tid, r)).collect();
    let mut changed = Vec::new();
    for r in rows.iter().filter(|r| r.kind == Kind::Title) {
        if let Some(a) = crate::place::thread_attrs(r.tid) {
            let text = attrs_text(&a, None);
            if st.attrs.get(&r.tid) != Some(&text) {
                st.attrs.insert(r.tid, text.clone());
                changed.push(format!(
                    "{} {}: {}",
                    r.tid,
                    by_tid.get(&r.tid).map_or("", |r| r.name.as_str()),
                    text
                ));
            }
        }
    }
    st.attrs.retain(|t, _| by_tid.contains_key(t));
    if !changed.is_empty() {
        tracing::info!(
            "title threads' scheduling (new or changed; {} threads): {}",
            changed.len(),
            changed.join("; ")
        );
    }
}

impl Looks {
    fn by_running(&self) -> f64 {
        self.by.values().map(|e| f64::from(e[0])).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_a_flag_or_a_path() {
        assert_eq!(parse_setting(""), (false, None));
        assert_eq!(parse_setting("0"), (false, None));
        assert_eq!(parse_setting(" 1 "), (true, None));
        assert_eq!(
            parse_setting("G:\\runs\\x"),
            (true, Some("G:\\runs\\x".to_string()))
        );
    }

    fn sample(period_ms: f64, gate_ms: f64, run_ms: f64, object_ms: f64, sleep_ms: f64) -> Sample {
        let mut waits = Waits::zero();
        waits.t[W::Object as usize] = (object_ms * 1e6 / tick_ns()) as u64;
        waits.n[W::Object as usize] = 40;
        waits.t[W::Sleep as usize] = (sleep_ms * 1e6 / tick_ns()) as u64;
        waits.n[W::Sleep as usize] = if sleep_ms > 0.0 { 3 } else { 0 };
        waits.polls = 200;
        Sample {
            period_ns: period_ms * 1e6,
            gate_ns: gate_ms * 1e6,
            run_ns: run_ms * 1e6,
            waits,
        }
    }

    /// A frame of 117 ms with 24 at the gate: the title's own is 93, of which 50 running, 25 waiting, the rest other.
    #[test]
    fn the_own_frame_is_the_period_less_the_gate_and_splits_into_run_waits_and_other() {
        let s = sample(117.0, 24.0, 50.0, 20.0, 5.0);
        assert!((s.own_ns() / 1e6 - 93.0).abs() < 1e-6);
        assert!(
            (s.other_ns() / 1e6 - 18.0).abs() < 0.01,
            "{}",
            s.other_ns() / 1e6
        );
        // A thread that ran and waited more than its wall (clocks that do not agree) leaves no negative remainder.
        assert_eq!(sample(100.0, 0.0, 90.0, 30.0, 0.0).other_ns(), 0.0);
    }

    #[test]
    fn a_window_adds_frames_and_says_its_percentiles() {
        let mut w = Window::default();
        assert!(w.text(1, "t").is_none());
        for i in 0..10 {
            w.add(&sample(100.0 + i as f64, 20.0, 40.0, 10.0, 0.0));
        }
        let text = w.text(77, "main").expect("a line");
        assert!(
            text.contains("tid 77 main") && text.contains("over 10 presents"),
            "{text}"
        );
        assert!(
            text.contains("objects 10.0 (40 calls)") && text.contains("running 40.0"),
            "{text}"
        );
        assert!(text.contains("max 89.0"), "{text}");
        assert!(!text.contains("sleeps"), "{text}");
        assert_eq!(w.frames(), 10);
    }

    #[test]
    fn waits_are_taken_since_and_added() {
        let mut a = Waits::zero();
        a.t[2] = 10;
        a.n[2] = 1;
        a.cpu[3] = 4;
        let mut b = a.clone();
        b.t[2] = 25;
        b.n[2] = 3;
        b.cpu[3] = 9;
        b.polls = 5;
        let d = b.since(&a);
        assert_eq!((d.t[2], d.n[2], d.cpu[3], d.polls), (15, 2, 5, 5));
        let mut sum = a.clone();
        sum.add(&d);
        assert_eq!(sum, b);
        // Nothing goes below zero if the counters were reset.
        assert_eq!(a.since(&b).t[2], 0);
    }

    /// Calls of a blocking import add to the calling thread's slot and to nobody else's; polls and wake processors too.
    #[test]
    fn a_thread_counts_its_own_waits_by_kind_and_where_it_woke() {
        FORCED.store(true, Relaxed);
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
        let handles: Vec<_> = (0..3)
            .map(|k| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    for _ in 0..(k + 1) * 4 {
                        timed(W::Yield, || {
                            std::thread::sleep(std::time::Duration::from_micros(200))
                        });
                    }
                    timed(W::Object, || ());
                    polled();
                    // (All three alive at once: no thread id is used twice.)
                    barrier.wait();
                    // SAFETY: a plain query.
                    unsafe { GetCurrentThreadId() }
                })
            })
            .collect();
        let ids: Vec<u32> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let all = collect();
        for (k, tid) in ids.iter().enumerate() {
            let w = &all[tid];
            assert_eq!(w.n[W::Yield as usize], (k as u64 + 1) * 4, "thread {k}");
            assert_eq!(w.n[W::Object as usize], 1);
            assert_eq!(w.polls, 1);
            assert!(w.t[W::Yield as usize] > 0);
            assert_eq!(
                w.cpu.iter().sum::<u32>() as u64,
                w.n.iter().sum::<u64>(),
                "one wake place for each timed call"
            );
        }
    }

    /// The table of two processes made by hand: our threads' state, priority and wait reason are read at their offsets, and
    /// the ready and running threads of both are counted.
    #[test]
    fn the_look_reads_our_threads_and_counts_the_ready_ones_of_the_system() {
        let first = PROCESS_FIRST_THREAD + 2 * THREAD_SIZE;
        let mut buf = vec![0u8; first + PROCESS_FIRST_THREAD + 2 * THREAD_SIZE];
        let put = |buf: &mut [u8], at: usize, bytes: &[u8]| {
            buf[at..at + bytes.len()].copy_from_slice(bytes)
        };
        put(&mut buf, 0, &(first as u32).to_le_bytes());
        put(&mut buf, PROCESS_THREADS as usize, &2u32.to_le_bytes());
        put(&mut buf, PROCESS_PID, &4242u64.to_le_bytes());
        for (i, (tid, state, prio, reason)) in [(100u32, 5u32, 8i32, 7u32), (101, 1, 10, 0)]
            .into_iter()
            .enumerate()
        {
            let t = PROCESS_FIRST_THREAD + i * THREAD_SIZE;
            put(&mut buf, t + THREAD_ID, &u64::from(tid).to_le_bytes());
            put(&mut buf, t + THREAD_STATE, &state.to_le_bytes());
            put(&mut buf, t + SYSTEM_THREAD_PRIORITY, &prio.to_le_bytes());
            put(&mut buf, t + SYSTEM_THREAD_BASE, &8i32.to_le_bytes());
            put(
                &mut buf,
                t + SYSTEM_THREAD_WAIT_REASON,
                &reason.to_le_bytes(),
            );
        }
        put(
            &mut buf,
            first + PROCESS_THREADS as usize,
            &2u32.to_le_bytes(),
        );
        put(&mut buf, first + PROCESS_PID, &77u64.to_le_bytes());
        for (i, state) in [1u32, 2].into_iter().enumerate() {
            let t = first + PROCESS_FIRST_THREAD + i * THREAD_SIZE;
            put(&mut buf, t + THREAD_ID, &(200 + i as u64).to_le_bytes());
            put(&mut buf, t + THREAD_STATE, &state.to_le_bytes());
        }
        let look = parse_look(&buf, 4242).expect("our process");
        assert_eq!(look.ours.len(), 2);
        assert_eq!(
            (
                look.ours[0].tid,
                look.ours[0].state,
                look.ours[0].priority,
                look.ours[0].wait_reason
            ),
            (100, 5, 8, 7)
        );
        assert!(look.ours[1].ready() && look.ours[1].priority == 10 && look.ours[1].base == 8);
        assert_eq!((look.system_ready, look.system_running), (2, 1));
        assert_eq!(parse_look(&buf, 5), None);
        assert_eq!(parse_look(&[], 4242), None);
    }

    #[test]
    fn the_ready_share_is_the_looks_a_thread_was_ready_in() {
        let mut l = Looks::default();
        let seen = |tid, state| Seen {
            tid,
            state,
            switches: 0,
            priority: 8,
            base: 8,
            wait_reason: 0,
        };
        for state in [2, 1, 1, 5] {
            l.add(&Look {
                ours: vec![seen(9, state)],
                system_ready: 3,
                system_running: 4,
            });
        }
        assert_eq!(l.looks, 4);
        assert_eq!(l.ready_share(9), Some(0.5));
        assert_eq!(l.running_share(9), Some(0.25));
        assert_eq!(l.ready_share(10), None);
        assert_eq!(
            (l.system_ready, l.system_running, l.process_ready),
            (12, 16, 2)
        );
    }

    #[test]
    fn the_thread_line_says_run_waits_and_the_rest_of_each_frame() {
        let mut waits = Waits::zero();
        waits.t[W::Object as usize] = (200.0 * 1e6 / tick_ns()) as u64;
        waits.n[W::Object as usize] = 100;
        waits.cpu[3] = 10;
        let rows = vec![ThreadRow {
            tid: 5,
            name: "job".into(),
            run_ms: 400.0,
            user_ms: 300.0,
            waits,
            ready: Some(0.1),
            running: None,
        }];
        // 10 frames in 1000 ms: 40 ms running, 20 waiting, 40 the rest.
        let text = threads_text(&rows, 10, 1000.0, &[0.0; 12], &[]);
        assert!(
            text.contains("5 job: runs 40.0 ms a frame (75% user)"),
            "{text}"
        );
        assert!(
            text.contains(
                "waits in imports 20.0 ms (10.0 calls), the rest 40.0 ms, ready at 10% of the looks"
            ),
            "{text}"
        );
        assert!(text.contains("cpu3 100%"), "{text}");
    }

    #[test]
    fn the_lock_memory_privilege_is_found_in_a_token_privileges_buffer() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&2u32.to_le_bytes());
        for (low, high, attr) in [(5u32, 0i32, 0u32), (13, 0, 2)] {
            buf.extend_from_slice(&low.to_le_bytes());
            buf.extend_from_slice(&high.to_le_bytes());
            buf.extend_from_slice(&attr.to_le_bytes());
        }
        assert_eq!(privilege_in(&buf, 13, 0), Some(true));
        assert_eq!(privilege_in(&buf, 5, 0), Some(false));
        assert_eq!(privilege_in(&buf, 6, 0), None);
        assert_eq!(privilege_in(&buf[..10], 13, 0), None);
    }

    #[test]
    fn the_machine_facts_are_found_on_any_machine() {
        let facts = memory_facts();
        assert!(
            facts.contains("hypervisor under the OS") && facts.contains("large page minimum"),
            "{facts}"
        );
    }
}

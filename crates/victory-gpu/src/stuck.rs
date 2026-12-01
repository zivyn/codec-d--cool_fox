//! A backstop for a title that stops beginning frames (HANG41, the LEV41d-CHK-R hang): what every thread of the process was doing,
//! and a way out of a swap chain's `Present` that does not come back.
//!
//! Three things are here.
//!
//! - [`dump`] puts one line a thread in the log: its id, its name and its stack as `module+rva` (the offsets are those of the
//!   images' own symbols; the `.pdb` of the build says the function). The title's own watchdog ends it 30 s after its last
//!   frame, and until now what it ended in was unknown: the log of the three hangs that had Streamline's "Pacer flush has timed
//!   out" said only that the title did not begin a frame.
//! - [`Watch`], the rules of a thread that looks every quarter of a second ([`start`]): the title has not begun a frame for a
//!   few seconds (the frame count of [`crate::frame`] stands still), a `Present` of ours has been in its call for a few seconds
//!   ([`PRESENT`], set by the lane around the call), or Streamline said that one of its workers timed out. Each makes a dump,
//!   once or a few times, not oftener than a few seconds, a dozen in a process; a `Present` that stays in its call longer makes a
//!   rescue ([`crate::streamline::rescue_present`]: frame generation is switched off from another thread, which is what a
//!   stuck pacer or worker of Streamline's may be waiting for).
//! - Nothing here waits for anything of the layer's: the watch reads atomics, and a dump suspends each thread for the one call that
//!   reads its registers.
//!
//! `VICTORY_STUCK_S` (6): seconds without a frame (and without a return from a `Present`: 4 at most) before the first dump; `0`:
//! no thread at all. `VICTORY_PRESENT_RESCUE_S` (8): seconds in a `Present` before the rescue; `0`: no rescue.
//!
//! How a thread is read without stopping the process (DUMP1, REVIEW46 S1b: the first version walked the live stack after the
//! resume, and a thread that exited at that moment freed it under the unwinder: an access violation of the whole process, which
//! killed a test process once and could have killed the title while it reported a hang). The thread is opened (the handle keeps
//! its object alive) and suspended; a thread that cannot be suspended or whose context cannot be taken is listed without frames (it
//! is gone or going). While it is suspended it cannot exit, and the one thing done is `GetThreadContext` and a `ReadProcessMemory` of its
//! own stack (a system call: memory that is not there is an error, not a fault) into a buffer made before the first suspend; no
//! allocation, no log, no lock of ours and no unwinder (which takes the loader's function-table lock) runs while any thread is
//! suspended. Then the thread is resumed, and its stack is walked over the copy, with the registers moved into it. The dump is
//! bounded in threads and in time, skips the calling thread, and a thread that exits at any point costs a line without frames.
//! A thread that waits does not change its frames while it is read; one that runs gives a stack of one moment.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::NtQueryInformationThread;
use windows_sys::Win32::Foundation::{CloseHandle, HMODULE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext, ReadProcessMemory,
    RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread,
    ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

/// Frames listed for a thread.
const FRAMES: usize = 40;
/// The most dumps in a process, and the least time between two.
const MOST: u64 = 12;
const APART: Duration = Duration::from_secs(2);

/// Milliseconds since the first call, and never 0 (0 stands for "not set" in the atomics below).
pub(crate) fn clock_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Calls that may not come back, and when the one in progress began (the swap chain's `Present`: Streamline's proxy waits for its
/// workers in it, and the driver for the display).
pub(crate) struct Calls {
    /// [`clock_ms`] at the begin of the call in progress; 0: none.
    began: AtomicU64,
    /// Calls begun.
    count: AtomicU64,
}

/// The call is in progress for as long as this lives.
#[must_use = "the call is in progress while this lives"]
pub(crate) struct InCall<'a>(&'a Calls);

impl Drop for InCall<'_> {
    fn drop(&mut self) {
        self.0.began.store(0, Ordering::Release);
    }
}

impl Calls {
    pub(crate) const fn new() -> Self {
        Calls {
            began: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    /// A call begins.
    pub(crate) fn enter(&self) -> InCall<'_> {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.began.store(clock_ms(), Ordering::Release);
        InCall(self)
    }

    /// The number of the call in progress and how long it has lasted at `now`, if one is.
    pub(crate) fn in_call(&self, now: u64) -> Option<(u64, u64)> {
        let began = self.began.load(Ordering::Acquire);
        (began != 0).then(|| {
            (
                self.count.load(Ordering::Relaxed),
                now.saturating_sub(began),
            )
        })
    }
}

/// The host's present calls (`host.rs`, around `IDXGISwapChain::Present`).
pub(crate) static PRESENT: Calls = Calls::new();

/// How long things stand before the watch acts, in ms (0: the thing is not watched).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// The title has not begun a frame for this long: a dump (and again every [`Config::again`], up to [`Config::most`]).
    pub(crate) title: u64,
    /// A `Present` has been in its call for this long: a dump.
    pub(crate) present: u64,
    /// A `Present` has been in its call for this long: the rescue.
    pub(crate) rescue: u64,
    /// Between two dumps of one stand.
    pub(crate) again: u64,
    /// Dumps of one stand.
    pub(crate) most: u32,
    /// A dump of a stand that has lasted less than this (ms) is a routine one: the title stalls that long in a healthy run (a
    /// compile, a load: 21 stalls of 8 s or more in one healthy 15 minute run), and they must not spend the dumps a hang needs.
    pub(crate) routine_below: u64,
    /// Routine dumps in the process (the rest of the dumps are for stands of [`Config::routine_below`] or more, a `Present` in its
    /// call and Streamline's timeouts).
    pub(crate) routine_most: u32,
}

impl Config {
    /// What the variables say (`None`: no watch).
    pub(crate) fn from_env() -> Option<Config> {
        let seconds = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let stuck = seconds("VICTORY_STUCK_S", 6);
        if stuck == 0 {
            return None;
        }
        Some(Config {
            title: stuck * 1000,
            present: (stuck * 1000).min(4000),
            rescue: seconds("VICTORY_PRESENT_RESCUE_S", 8) * 1000,
            again: 10_000,
            most: 3,
            routine_below: 20_000,
            routine_most: 4,
        })
    }
}

/// What the watch asks to be done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    /// Dump the stacks of the threads; the text is the reason.
    Dump(String),
    /// A `Present` that has lasted this many ms, or a title that has stood without a frame, after Streamline's workers timed out:
    /// frame generation off, from this thread.
    Rescue(u64),
}

/// The rules: what the watch has seen and what it has already done about it.
pub(crate) struct Watch {
    cfg: Config,
    frame: u64,
    frame_at: u64,
    title_dumps: u32,
    /// Dumps made so far of stands that had lasted less than [`Config::routine_below`] (all stands of the process).
    routine_dumps: u32,
    /// Streamline's timeouts counted when the stand of the frame began.
    troubles_then: u64,
    rescued_frame: bool,
    present_no: u64,
    present_dumped: bool,
    present_rescued: bool,
    troubles_seen: u64,
    trouble_due: u64,
    trouble_dumps: u32,
}

impl Watch {
    pub(crate) fn new(cfg: Config, now: u64, frame: u64, troubles: u64) -> Self {
        Watch {
            cfg,
            frame,
            frame_at: now,
            title_dumps: 0,
            routine_dumps: 0,
            troubles_then: troubles,
            rescued_frame: false,
            present_no: 0,
            present_dumped: false,
            present_rescued: false,
            troubles_seen: troubles,
            trouble_due: 0,
            trouble_dumps: 0,
        }
    }

    /// One look: the clock, the title's frame count, the `Present` in progress (its number and how long it has lasted) and how many
    /// times Streamline said that a worker timed out.
    pub(crate) fn poll(
        &mut self,
        now: u64,
        frame: u64,
        present: Option<(u64, u64)>,
        troubles: u64,
    ) -> Vec<Action> {
        let mut out = Vec::new();
        let cfg = self.cfg;
        // The title: a frame begun ends the stand.
        if frame != self.frame {
            self.frame = frame;
            self.frame_at = now;
            self.title_dumps = 0;
            self.troubles_then = troubles;
            self.rescued_frame = false;
        } else {
            let stood = now.saturating_sub(self.frame_at);
            if cfg.title != 0
                && self.title_dumps < cfg.most
                && stood >= cfg.title + u64::from(self.title_dumps) * cfg.again
            {
                self.title_dumps += 1;
                // A stand shorter than `routine_below` has its own small budget; a hang that comes after it is spent still gets the
                // dump of its 26th second (and a `Present` or Streamline timeout is never routine).
                let routine = stood < cfg.routine_below;
                if routine {
                    self.routine_dumps += 1;
                }
                if !routine || self.routine_dumps <= cfg.routine_most {
                    out.push(Action::Dump(format!(
                        "the title has not begun a frame for {} s",
                        stood / 1000
                    )));
                }
            }
            // A worker of Streamline's timed out since the frame was last begun, and the title still stands: frame generation goes off
            // from here, the way a `Present` that does not come back is helped (once a stand).
            if cfg.rescue != 0
                && !self.rescued_frame
                && troubles > self.troubles_then
                && stood >= cfg.rescue + 2000
            {
                self.rescued_frame = true;
                out.push(Action::Rescue(stood));
            }
        }
        // A `Present` in its call.
        if let Some((number, age)) = present {
            if number != self.present_no {
                self.present_no = number;
                self.present_dumped = false;
                self.present_rescued = false;
            }
            if cfg.present != 0 && !self.present_dumped && age >= cfg.present {
                self.present_dumped = true;
                out.push(Action::Dump(format!(
                    "the swap chain's Present has not returned for {} s",
                    age / 1000
                )));
            }
            if cfg.rescue != 0 && !self.present_rescued && age >= cfg.rescue {
                self.present_rescued = true;
                out.push(Action::Rescue(age));
            }
        }
        // Streamline said a worker timed out: a second later, while whatever it waits for is probably still there, a dump.
        if troubles > self.troubles_seen {
            self.troubles_seen = troubles;
            if self.trouble_due == 0 {
                self.trouble_due = now + 1000;
            }
        }
        if self.trouble_due != 0 && now >= self.trouble_due {
            self.trouble_due = 0;
            if self.trouble_dumps < 3 {
                self.trouble_dumps += 1;
                out.push(Action::Dump(
                    "Streamline said that a worker of its own timed out".into(),
                ));
            }
        }
        out
    }
}

/// The loop of the watch: a look every `tick`, until `stop` says so. The dump and the rescue are given, so that a test can stand in for them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    watch: Watch,
    calls: &Calls,
    tick: Duration,
    stop: &std::sync::atomic::AtomicBool,
    frame: impl Fn() -> u64,
    troubles: impl Fn() -> u64,
    dump: impl FnMut(&str),
    rescue: impl FnMut(u64),
) {
    run_with(watch, calls, tick, stop, frame, troubles, dump, rescue, |_, _| {});
}

/// [`run`] with `each`, which is called at every look with the clock and the way to dump (TILE1: the hold on the title's watchdog while a
/// call of `UpdateTileMappings` does not return, `crate::tilecap`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with(
    mut watch: Watch,
    calls: &Calls,
    tick: Duration,
    stop: &std::sync::atomic::AtomicBool,
    frame: impl Fn() -> u64,
    troubles: impl Fn() -> u64,
    mut dump: impl FnMut(&str),
    mut rescue: impl FnMut(u64),
    mut each: impl FnMut(u64, &mut dyn FnMut(&str)),
) {
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(tick);
        let now = clock_ms();
        for action in watch.poll(now, frame(), calls.in_call(now), troubles()) {
            match action {
                Action::Dump(why) => dump(&why),
                Action::Rescue(ms) => rescue(ms),
            }
        }
        // (The clock again: a dump above may have taken seconds.)
        each(clock_ms(), &mut dump);
    }
}

/// Starts the watch of the process (once; at the start of the lane).
pub(crate) fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Some(cfg) = Config::from_env() else { return };
        let spawned = std::thread::Builder::new().name("victory-stuck".into()).spawn(move || {
            static NEVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            let now = clock_ms();
            let watch = Watch::new(cfg, now, crate::frame::current(), crate::streamline::pacer_troubles());
            // (A dump or a rescue that panics ends the look, not the process.)
            // (TILE1: while a call of `UpdateTileMappings` does not return, the title's watchdog is held, up to a bound.)
            let mut tiles = crate::tilecap::hold_on().then(|| crate::tilecap::Watcher::new(crate::tilecap::HoldRule::from_env()));
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_with(
                    watch,
                    &PRESENT,
                    Duration::from_millis(250),
                    &NEVER,
                    crate::frame::current,
                    crate::streamline::pacer_troubles,
                    dump,
                    crate::streamline::rescue_present,
                    |now, dump| {
                        if let Some(tiles) = tiles.as_mut() {
                            tiles.look(now, dump);
                        }
                    },
                )
            }));
            if ended.is_err() {
                tracing::warn!("the thread that looks for a stuck title ended on a panic");
            }
        });
        match spawned {
            Ok(_) => tracing::info!(
                title_s = cfg.title / 1000,
                present_rescue_s = cfg.rescue / 1000,
                "a thread looks for a title that does not begin frames (VICTORY_STUCK_S; VICTORY_PRESENT_RESCUE_S): it dumps the stacks of every thread"
            ),
            Err(e) => tracing::warn!(error = %e, "no thread to look for a stuck title"),
        }
    });
}

/// `GetThreadContext` wants a 16-byte aligned context, and so does the unwinder.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Words of a thread's stack copied while it is suspended (256 KB: forty frames of ordinary code are a few KB; a thread whose top
/// frames are larger is listed as far as the copy goes).
const COPY_WORDS: usize = 32 * 1024;
/// Words after the copy that are never written (64 KB, zeros): the buffer is `COPY_WORDS + SLACK_WORDS` long. The walk ends before
/// the margin at the end of the copy, but the unwinder reads a frame's saved registers at the stack pointer plus the frame's size,
/// and the frame of a thread whose stack was cut at the copy can be a few KB: over the slack it reads zeros, never past the buffer.
const SLACK_WORDS: usize = 8 * 1024;
/// The words of the buffer a dump makes once and every thread is copied into.
const BUF_WORDS: usize = COPY_WORDS + SLACK_WORDS;
/// The most threads read in a dump, and the most time a dump takes (a process with thousands of threads, or one that does not let a
/// thread be read, is not worth stopping the watch for).
const MOST_THREADS: usize = 2048;
const WALL: Duration = Duration::from_secs(5);

/// What the threads were doing, said once in a while: `why` is what is waited for and for how long. The calling thread's own stack is
/// not listed (it is the one that looks).
pub(crate) fn dump(why: &str) {
    dump_of(why, |_| true);
}

/// [`dump`] of the threads `keep` says yes to.
fn dump_of(why: &str, keep: impl Fn(u32) -> bool) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| at.elapsed() < APART) || COUNT.load(Ordering::Relaxed) >= MOST {
            return;
        }
        *last = Some(Instant::now());
    }
    let number = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    // TILE1: the call of `UpdateTileMappings` in progress, the card and what waits (atomics and try-locks: before any thread is suspended).
    tracing::warn!("STUCK {number} ({why}): {}", crate::tilecap::report());
    // PRIOFENCE1: the fence the title's wait loop polls (the spinner of the cutscene entry, TITLE7), where its signal stands in
    // our line and how far along what stands before it is. Before any thread is suspended: it takes no lock (the line's is tried).
    tracing::warn!("STUCK {number} ({why}): fences the title polls: {}", crate::queue::polled_report());
    dump_numbered(number, why, keep);
}

/// The dump itself, without the budget of [`dump_of`] (the tests make many). Returns the threads read and the threads left out.
///
/// Nothing allocates, logs or takes a lock of ours while a thread is suspended: the copy buffer is made here, before the first
/// suspend, and [`read_with`] only calls `GetThreadContext` and `ReadProcessMemory` (a system call that reads the thread's stack
/// into the buffer and answers an error, not a fault, for memory that is gone) in between. The walk and the log are after the
/// resume, over the copy.
fn dump_numbered(number: u64, why: &str, keep: impl Fn(u32) -> bool) -> (usize, usize) {
    let began = Instant::now();
    let mut buf = vec![0u64; BUF_WORDS];
    let mut threads = thread_ids();
    let listed = threads.len();
    threads.truncate(MOST_THREADS);
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    let (mut seen, mut skipped) = (0usize, listed.saturating_sub(MOST_THREADS));
    let mut late = false;
    for tid in threads.into_iter().filter(|&t| t != me && keep(t)) {
        if began.elapsed() > WALL {
            late = true;
            skipped += 1;
            continue;
        }
        let Some((name, stack)) = read_with(tid, &mut buf) else {
            // (Gone, or not to be opened: a thread that exits while the list is read is the usual case.)
            skipped += 1;
            continue;
        };
        seen += 1;
        let frames: Vec<String> = stack
            .iter()
            .enumerate()
            .map(|(i, &at)| format!("#{i} {}", locate(at as usize)))
            .collect();
        tracing::warn!(
            "STUCK {number} ({why}): thread {tid} {name:?}: {}",
            frames.join(" ")
        );
    }
    let said = if skipped == 0 {
        String::new()
    } else {
        format!(
            ", {skipped} not read{}",
            if late { " (out of time)" } else { "" }
        )
    };
    tracing::warn!(
        "STUCK {number} ({why}): {seen} threads read in {} ms{said}",
        began.elapsed().as_millis()
    );
    (seen, skipped)
}

/// The ids of the threads of this process.
fn thread_ids() -> Vec<u32> {
    let mut out = Vec::new();
    // SAFETY: a snapshot of the threads of the system, closed below.
    let (process, snap) = unsafe {
        (
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snap == INVALID_HANDLE_VALUE {
        return out;
    }
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snap` is open and `entry` is sized.
    let mut more = unsafe { Thread32First(snap, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            out.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snap, &mut entry) } != 0;
    }
    // SAFETY: opened above.
    unsafe { CloseHandle(snap) };
    out
}

/// Bytes at `from` in this process copied to `to`, by the system call that reads another process's memory: memory that is not
/// there is a short count, never a fault. Returns the bytes copied.
///
/// # Safety
/// `to` is valid for writes of `n` bytes.
unsafe fn read_mem(from: usize, to: *mut u8, n: usize) -> usize {
    let mut got = 0usize;
    // SAFETY: `to` is valid for `n` bytes (the caller); `from` is only read by the system, which checks it.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            from as *const c_void,
            to.cast(),
            n,
            &mut got,
        )
    };
    if ok != 0 { n } else { got.min(n) }
}

/// The name and the stack (instruction first, then the callers' return addresses) of thread `tid`, if it can be read.
#[cfg(test)]
fn read(tid: u32) -> Option<(String, Vec<u64>)> {
    read_with(tid, &mut vec![0u64; BUF_WORDS])
}

/// [`read`] with the buffer the stack is copied into.
///
/// The thread is held by a handle (the thread object stays whatever happens to the thread), and it is read only if it was suspended
/// and its context was taken: a thread that exited since the list was made cannot be suspended and is listed without frames. While
/// it is suspended it cannot exit, so its TEB and its stack stand; the part of the stack in use is copied then, and everything
/// after the resume is done over the copy, never over the live stack.
fn read_with(tid: u32, buf: &mut [u64]) -> Option<(String, Vec<u64>)> {
    // SAFETY: a thread of this process, opened for what is done with it and closed below.
    let thread = unsafe {
        OpenThread(
            THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
            0,
            tid,
        )
    };
    if thread.is_null() {
        return None;
    }
    let mut name = String::new();
    let mut text = null_mut();
    // SAFETY: the system allocates the string; it is freed here.
    unsafe {
        if GetThreadDescription(thread, &mut text) >= 0 && !text.is_null() {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
        }
    }
    // The address of its thread block (`ThreadBasicInformation`: status, TEB address, ...). Only a number here: the block is read
    // below, while the thread is suspended and by a call that does not fault.
    let mut basic = [0usize; 6];
    // SAFETY: writes at most the six words of the structure.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            0,
            basic.as_mut_ptr().cast(),
            size_of_val(&basic) as u32,
            null_mut(),
        )
    };
    let teb = if status >= 0 { basic[1] } else { 0 };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
    // SAFETY: the thread is suspended for the context and the copy of its stack, and resumed at once; nothing in between
    // allocates, logs or takes a lock (`GetThreadContext`, `ReadProcessMemory` and the arithmetic of `freeze_stack`).
    let frozen = unsafe {
        if SuspendThread(thread) == u32::MAX {
            None
        } else {
            let known = GetThreadContext(thread, &mut context.0) != 0;
            let window = if known {
                freeze_stack(teb, &context.0, buf)
            } else {
                None
            };
            // (A thread left suspended would be the worst outcome of a dump: try again if the resume fails.)
            for _ in 0..3 {
                if ResumeThread(thread) != u32::MAX {
                    break;
                }
            }
            known.then_some(window)
        }
    };
    // SAFETY: opened above.
    unsafe { CloseHandle(thread) };
    match frozen {
        None => Some((name, Vec::new())),
        Some(window) => Some((name, walk(context, window, buf))),
    }
}

/// With the thread suspended: copies the used part of its stack (from its stack pointer up, to its stack base or `COPY_WORDS` words)
/// into `buf`, whose last `SLACK_WORDS` words are left alone. Returns the bytes copied and the stack base, or `None` if the thread is on a stack that is not its own (or a
/// copy that could not be made): then only its instruction is listed.
fn freeze_stack(teb: usize, context: &CONTEXT, buf: &mut [u64]) -> Option<(usize, usize)> {
    if teb == 0 {
        return None;
    }
    let mut high = 0usize;
    // SAFETY: writes the one word of `high`; the TEB's stack base is its second word.
    let got = unsafe {
        read_mem(
            teb + size_of::<usize>(),
            (&raw mut high).cast(),
            size_of::<usize>(),
        )
    };
    let rsp = context.Rsp as usize;
    if got != size_of::<usize>() || rsp & 7 != 0 || rsp >= high {
        return None;
    }
    let want = (high - rsp)
        .min(COPY_WORDS * size_of::<u64>())
        .min(size_of_val(buf));
    // SAFETY: `buf` is valid for `want` bytes.
    let copied = unsafe { read_mem(rsp, buf.as_mut_ptr().cast(), want) } & !7;
    (copied >= 16).then_some((copied, high))
}

/// The return addresses of the frames of a thread that stood at `context`, by the unwind data of each image (code without it is
/// taken to have its return address at the stack pointer), over the copy of its stack (`window`: the bytes copied and the base of
/// the real stack; none: the instruction alone). The unwinder reads the copy only: the registers that point into the real stack
/// are moved into the copy before each step and after it, and a walk that would need more of the stack than was copied ends.
fn walk(mut context: Aligned, window: Option<(usize, usize)>, buf: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(FRAMES);
    out.push(context.0.Rip);
    let Some((len, high)) = window else {
        return out;
    };
    let orig = context.0.Rsp as usize;
    let copy = buf.as_ptr() as usize;
    let end = copy + len;
    let context = &mut context.0;
    if !into_copy(context, orig, len, copy, high) {
        return out;
    }
    while out.len() < FRAMES {
        let rsp = context.Rsp as usize;
        // (A margin below the end of the copy: the unwinder reads a frame's saved registers, and the last frames are not worth it.)
        if rsp < copy || rsp & 7 != 0 || rsp + 0x200 > end {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside the copy (checked above).
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy and so is the stack it reads (its stack pointer and its
            // frame registers are inside the buffer, which stays alive through the walk).
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        // What the unwinder restored from the copy is an address of the real stack: into the copy it goes.
        if !into_copy(context, orig, len, copy, high) || context.Rip == 0 {
            break;
        }
        out.push(context.Rip);
    }
    out
}

/// Moves every register that holds an address of the stack bytes that were copied (`orig`, `len`) to the same place in the copy
/// (`copy`). False if one points into the rest of the real stack (`orig + len` up to `high`): the walk would have to read it.
fn into_copy(context: &mut CONTEXT, orig: usize, len: usize, copy: usize, high: usize) -> bool {
    let c = context;
    let regs = [
        &mut c.Rax, &mut c.Rcx, &mut c.Rdx, &mut c.Rbx, &mut c.Rsp, &mut c.Rbp, &mut c.Rsi,
        &mut c.Rdi, &mut c.R8, &mut c.R9, &mut c.R10, &mut c.R11, &mut c.R12, &mut c.R13,
        &mut c.R14, &mut c.R15,
    ];
    for reg in regs {
        let v = *reg as usize;
        if (orig..orig + len).contains(&v) {
            *reg = (v - orig + copy) as u64;
        } else if (orig + len..high).contains(&v) {
            return false;
        }
    }
    true
}

/// `module+rva`, or the bare address.
fn locate(address: usize) -> String {
    let mut module: HMODULE = null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    format!("{name}+{:#x}", address - module as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32};

    fn config() -> Config {
        Config {
            title: 6000,
            present: 4000,
            rescue: 8000,
            again: 10_000,
            most: 3,
            routine_below: 20_000,
            routine_most: 4,
        }
    }

    fn dumps(actions: &[Action]) -> Vec<&str> {
        actions
            .iter()
            .filter_map(|a| {
                if let Action::Dump(w) = a {
                    Some(w.as_str())
                } else {
                    None
                }
            })
            .collect()
    }

    #[test]
    fn a_title_that_begins_frames_is_left_alone() {
        let mut watch = Watch::new(config(), 1000, 0, 0);
        for step in 1..200u64 {
            assert!(watch.poll(1000 + step * 250, step, None, 0).is_empty());
        }
    }

    #[test]
    fn a_title_that_stands_gets_a_dump_at_the_bound_and_again_up_to_the_most() {
        let mut watch = Watch::new(config(), 1000, 7, 0);
        let mut said = Vec::new();
        for step in 1..=240u64 {
            let now = 1000 + step * 250;
            for action in watch.poll(now, 7, None, 0) {
                said.push((now - 1000, action));
            }
        }
        // 6 s, 16 s, 26 s of standing, and no more.
        assert_eq!(said.len(), 3, "{said:?}");
        assert_eq!(said[0].0, 6000);
        assert_eq!(said[1].0, 16_000);
        assert_eq!(said[2].0, 26_000);
        assert!(matches!(&said[0].1, Action::Dump(w) if w.contains("6 s")));
    }

    #[test]
    fn stalls_of_a_healthy_run_do_not_spend_the_dumps_a_hang_needs() {
        // Ten stands of 8 s (a frame begins after each), then a title that never begins another frame.
        let mut watch = Watch::new(config(), 0, 0, 0);
        let (mut now, mut frame, mut routine, mut real) = (0u64, 0u64, 0usize, Vec::new());
        for _ in 0..10 {
            for _ in 0..32 {
                now += 250;
                routine += dumps(&watch.poll(now, frame, None, 0)).len();
            }
            frame += 1;
            assert!(watch.poll(now + 250, frame, None, 0).is_empty());
            now += 250;
        }
        assert_eq!(routine, 4, "ten routine stands get four dumps");
        let began = now;
        for _ in 0..200 {
            now += 250;
            for a in watch.poll(now, frame, None, 0) {
                if let Action::Dump(w) = a {
                    real.push((now - began, w));
                }
            }
        }
        // The 6 s and 16 s dumps of the stand that does not end are routine (budget spent): the 26 s one is made.
        assert_eq!(real.len(), 1, "{real:?}");
        assert!(
            real[0].0 >= 26_000 && real[0].1.contains("26 s"),
            "{real:?}"
        );
        // A Present in its call and a Streamline timeout are not routine.
        assert_eq!(
            dumps(&watch.poll(now + 250, frame + 1, Some((9, 4000)), 0)).len(),
            1
        );
        assert_eq!(
            dumps(&watch.poll(now + 500, frame + 1, Some((9, 4250)), 1)).len(),
            0
        );
        assert_eq!(
            dumps(&watch.poll(now + 1600, frame + 1, Some((9, 5350)), 1)).len(),
            1
        );
    }

    #[test]
    fn a_frame_begun_starts_the_stand_again() {
        let mut watch = Watch::new(config(), 0, 1, 0);
        assert_eq!(dumps(&watch.poll(6000, 1, None, 0)).len(), 1);
        assert!(watch.poll(6250, 2, None, 0).is_empty());
        assert!(watch.poll(11_000, 2, None, 0).is_empty());
        assert_eq!(dumps(&watch.poll(12_250, 2, None, 0)).len(), 1);
    }

    #[test]
    fn a_present_that_does_not_return_is_dumped_once_and_rescued_once() {
        let mut watch = Watch::new(
            Config {
                title: 0,
                ..config()
            },
            0,
            1,
            0,
        );
        let mut said = Vec::new();
        for step in 1..=100u64 {
            let now = step * 250;
            for action in watch.poll(now, 1, Some((5, now)), 0) {
                said.push((now, action));
            }
        }
        assert_eq!(said.len(), 2, "{said:?}");
        assert_eq!(said[0].0, 4000);
        assert!(matches!(&said[0].1, Action::Dump(w) if w.contains("Present")));
        assert_eq!(said[1].0, 8000);
        assert_eq!(said[1].1, Action::Rescue(8000));
    }

    #[test]
    fn the_next_present_is_a_new_call_and_is_watched_again() {
        let mut watch = Watch::new(
            Config {
                title: 0,
                ..config()
            },
            0,
            1,
            0,
        );
        assert_eq!(watch.poll(8000, 1, Some((1, 8000)), 0).len(), 2);
        assert!(watch.poll(8250, 1, Some((1, 8250)), 0).is_empty());
        assert_eq!(watch.poll(16_000, 1, Some((2, 8000)), 0).len(), 2);
    }

    #[test]
    fn a_worker_that_timed_out_is_dumped_a_second_later_and_three_times_at_most() {
        let mut watch = Watch::new(
            Config {
                title: 0,
                present: 0,
                rescue: 0,
                ..config()
            },
            0,
            1,
            0,
        );
        assert!(watch.poll(100, 1, None, 1).is_empty());
        assert!(watch.poll(600, 1, None, 1).is_empty());
        assert_eq!(dumps(&watch.poll(1100, 1, None, 1)).len(), 1);
        let mut total = 1;
        for n in 2..10u64 {
            watch.poll(n * 5000, 1, None, n);
            total += dumps(&watch.poll(n * 5000 + 1000, 1, None, n)).len();
        }
        assert_eq!(total, 3);
    }

    #[test]
    fn a_title_that_stands_after_a_worker_timed_out_is_rescued_once() {
        let mut watch = Watch::new(config(), 0, 1, 0);
        let mut rescues = 0;
        for step in 1..=200u64 {
            let now = step * 250;
            // The worker timed out at 1 s of the stand.
            let troubles = u64::from(now >= 1000);
            rescues += watch
                .poll(now, 1, None, troubles)
                .iter()
                .filter(|a| matches!(a, Action::Rescue(_)))
                .count();
        }
        assert_eq!(rescues, 1);
        // Without a timeout of Streamline's, a title that stands is dumped but not rescued.
        let mut watch = Watch::new(config(), 0, 1, 0);
        for step in 1..=200u64 {
            assert!(
                !watch
                    .poll(step * 250, 1, None, 0)
                    .iter()
                    .any(|a| matches!(a, Action::Rescue(_)))
            );
        }
    }

    #[test]
    fn the_calls_tracker_says_how_long_a_call_has_lasted_and_nothing_after_it() {
        let calls = Calls::new();
        assert_eq!(calls.in_call(clock_ms()), None);
        {
            let _in = calls.enter();
            let (number, age) = calls.in_call(clock_ms() + 500).expect("a call in progress");
            assert_eq!(number, 1);
            assert!(age >= 500);
        }
        assert_eq!(calls.in_call(clock_ms()), None);
        let _again = calls.enter();
        assert_eq!(calls.in_call(clock_ms()).map(|c| c.0), Some(2));
    }

    /// A pacer that never returns (a call that is still in progress when the test ends it): the loop of the watch dumps once and
    /// rescues once, and goes on being quiet when the call is over.
    #[test]
    fn a_simulated_present_that_never_returns_is_dumped_and_rescued_by_the_loop() {
        let calls: &'static Calls = Box::leak(Box::new(Calls::new()));
        let release = Arc::new(AtomicBool::new(false));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let dumped = Arc::new(Mutex::new(Vec::<String>::new()));
        let rescued = Arc::new(AtomicU32::new(0));
        let hung = {
            let release = release.clone();
            std::thread::spawn(move || {
                let _in = calls.enter();
                while !release.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
        };
        let cfg = Config {
            title: 0,
            present: 200,
            rescue: 500,
            again: 10_000,
            most: 3,
            routine_below: 20_000,
            routine_most: 4,
        };
        let looker = {
            let (dumped, rescued) = (dumped.clone(), rescued.clone());
            std::thread::spawn(move || {
                run(
                    Watch::new(cfg, clock_ms(), 1, 0),
                    calls,
                    Duration::from_millis(20),
                    stop,
                    || 1,
                    || 0,
                    |why| dumped.lock().unwrap().push(why.to_string()),
                    |_| {
                        rescued.fetch_add(1, Ordering::SeqCst);
                    },
                )
            })
        };
        std::thread::sleep(Duration::from_millis(1500));
        release.store(true, Ordering::Relaxed);
        hung.join().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        stop.store(true, Ordering::Relaxed);
        looker.join().unwrap();
        let said = dumped.lock().unwrap().clone();
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("Present has not returned"), "{said:?}");
        assert_eq!(rescued.load(Ordering::SeqCst), 1);
    }

    /// TILE1: the hook of the loop is called at every look, with a clock that is read again after the dumps, and the way to dump.
    #[test]
    fn the_hook_of_the_loop_is_called_at_every_look_with_the_clock_and_the_way_to_dump() {
        let calls: &'static Calls = Box::leak(Box::new(Calls::new()));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let dumped = Mutex::new(Vec::<String>::new());
        let looks = AtomicU32::new(0);
        let last = AtomicU64::new(0);
        run_with(
            Watch::new(config(), clock_ms(), 1, 0),
            calls,
            Duration::from_millis(5),
            stop,
            || 1,
            || 0,
            |why| dumped.lock().unwrap().push(why.to_string()),
            |_| {},
            |now, dump| {
                assert!(now >= last.swap(now, Ordering::SeqCst), "the clock went back");
                let n = looks.fetch_add(1, Ordering::SeqCst) + 1;
                if n == 2 {
                    dump("from the hook");
                }
                if n == 4 {
                    stop.store(true, Ordering::Relaxed);
                }
            },
        );
        assert_eq!(looks.load(Ordering::SeqCst), 4);
        assert_eq!(dumped.lock().unwrap().as_slice(), ["from the hook"]);
    }

    /// A thread that waits is found by its name and its stack names the function it waits in; the calling thread is not listed,
    /// and a process with threads running is not stopped by it.
    #[test]
    fn a_waiting_thread_is_read_with_its_name_and_a_stack() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<u32>();
        let waiter = std::thread::Builder::new()
            .name("victory-stuck-test".into())
            .spawn(move || {
                // SAFETY: a plain query.
                ready_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                let _ = rx.recv();
            })
            .unwrap();
        let tid = ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(thread_ids().contains(&tid));
        let (name, stack) = read(tid).expect("a thread of this process");
        // (The name is set by the standard library after the thread starts: it may be empty on a system without descriptions.)
        assert!(name.is_empty() || name == "victory-stuck-test", "{name}");
        assert!(
            stack.len() >= 3,
            "the stack of a thread that waits has frames: {stack:x?}"
        );
        assert!(stack.iter().all(|&at| at != 0));
        assert!(
            stack.iter().any(|&at| locate(at as usize).contains('+')),
            "some frame is in an image"
        );
        // The dump itself runs (it says what it read to the log), over the waiting thread alone.
        dump_of("a test", |t| t == tid);
        tx.send(()).unwrap();
        waiter.join().unwrap();
    }

    /// A frame of about 16 KB that calls itself `depth` times and then waits: a stack whose top frames are larger than the copy
    /// of a thread's stack lets the walk see (it ends at the end of the copy, it does not read past it).
    #[inline(never)]
    fn deep(depth: u32, rx: &std::sync::mpsc::Receiver<()>) -> u8 {
        let mut pad = [0u8; 16 * 1024];
        pad[(depth as usize * 7) % pad.len()] = depth as u8;
        let pad = std::hint::black_box(pad);
        if depth == 0 {
            let _ = rx.recv();
        } else {
            deep(depth - 1, rx);
        }
        pad[depth as usize % pad.len()]
    }

    /// A thread with a stack deeper than the copy is read as far as the copy goes, and without a fault.
    #[test]
    fn a_thread_with_a_stack_larger_than_the_copy_is_read_as_far_as_it_goes() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<u32>();
        let waiter = std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn(move || {
                // SAFETY: a plain query.
                ready_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                deep(120, &rx);
            })
            .unwrap();
        let tid = ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let (_, stack) = read(tid).expect("a thread of this process");
        assert!(!stack.is_empty() && stack.len() <= FRAMES, "{stack:x?}");
        assert!(stack.iter().all(|&at| at != 0));
        tx.send(()).unwrap();
        waiter.join().unwrap();
    }

    /// A frame of 16 KB that calls itself `depth` times and then runs `then`: more than the copy of stack is in use under `then`.
    #[inline(never)]
    fn deep_then(depth: u32, then: &mut dyn FnMut()) -> u8 {
        let mut pad = [0u8; 16 * 1024];
        pad[(depth as usize * 7) % pad.len()] = depth as u8;
        let pad = std::hint::black_box(pad);
        if depth == 0 {
            then();
        } else {
            deep_then(depth - 1, then);
        }
        pad[depth as usize % pad.len()]
    }

    /// REVIEW47 S3-1: the copy of a stack larger than the copy never writes into the slack after it, which the unwinder may read
    /// when a frame at the end of the copy is a few KB (zeros there, not the heap past the buffer).
    #[test]
    fn a_stack_larger_than_the_copy_leaves_the_slack_of_the_buffer_alone() {
        assert_eq!(BUF_WORDS - COPY_WORDS, 8192);
        let seen = std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn(|| {
                let mut seen = None;
                deep_then(40, &mut || {
                    let here = 0u64;
                    // The thread block address, as `read_with` asks for it (only the copy of the own stack is made here).
                    let mut basic = [0usize; 6];
                    // SAFETY: writes at most the six words of the structure; the pseudo handle is of this thread.
                    let status = unsafe {
                        NtQueryInformationThread(
                            windows_sys::Win32::System::Threading::GetCurrentThread(),
                            0,
                            basic.as_mut_ptr().cast(),
                            size_of_val(&basic) as u32,
                            null_mut(),
                        )
                    };
                    assert!(status >= 0);
                    // SAFETY: zeroed is a valid CONTEXT.
                    let mut context = Aligned(unsafe { std::mem::zeroed() });
                    context.0.Rsp = ((&raw const here) as u64) & !7;
                    let mut buf = vec![u64::MAX; BUF_WORDS];
                    let window = freeze_stack(basic[1], &context.0, &mut buf);
                    let slack = buf[COPY_WORDS..].iter().all(|&w| w == u64::MAX);
                    seen = Some((window.map(|(len, _)| len), slack));
                });
                seen
            })
            .unwrap()
            .join()
            .unwrap();
        let (len, slack) = seen.expect("the closure ran");
        assert_eq!(len, Some(COPY_WORDS * 8), "the copy is cut at COPY_WORDS");
        assert!(slack, "the slack after the copy was written");
    }

    /// The race of REVIEW46 S1b: every thread of the process is read while threads start and exit all the time (the crash of
    /// `test-page-refresh (1)`: the walk was over the stack of a thread that had exited). Several spawners churn threads of all
    /// sorts (an empty one, one that uses some stack, one that names itself and waits a moment) while the dump of every thread is
    /// made fifty times. Nothing may fault, and nothing may be left suspended: the spawners go on making threads during the dumps.
    #[test]
    fn dumping_every_thread_while_threads_start_and_exit_does_not_fault_or_leave_one_stopped() {
        fn churn(kind: u32, made: &AtomicU64, stop: &AtomicBool) {
            let mut n = 0u32;
            while !stop.load(Ordering::Relaxed) {
                n = n.wrapping_add(1);
                let h = match (kind + n) % 3 {
                    0 => std::thread::spawn(|| {}),
                    1 => std::thread::spawn(|| {
                        std::hint::black_box(deep_for_churn(6));
                    }),
                    _ => std::thread::Builder::new()
                        .name("victory-churn".into())
                        .spawn(|| std::thread::sleep(Duration::from_micros(300)))
                        .unwrap(),
                };
                h.join().unwrap();
                made.fetch_add(1, Ordering::Relaxed);
            }
        }
        #[inline(never)]
        fn deep_for_churn(depth: u32) -> u8 {
            let mut pad = [0u8; 2048];
            pad[depth as usize] = depth as u8;
            let pad = std::hint::black_box(pad);
            if depth == 0 {
                pad[0]
            } else {
                deep_for_churn(depth - 1).wrapping_add(pad[1])
            }
        }
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let made: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let spawners: Vec<_> = (0..3)
            .map(|k| std::thread::spawn(move || churn(k, made, stop)))
            .collect();
        std::thread::sleep(Duration::from_millis(50));
        let (mut read_total, mut gone_total) = (0usize, 0usize);
        for round in 0..50u64 {
            let before = made.load(Ordering::Relaxed);
            let (seen, gone) = dump_numbered(1000 + round, "the churn test", |_| true);
            read_total += seen;
            gone_total += gone;
            assert!(
                seen >= 3,
                "the spawners and the test's own threads are read: {seen}"
            );
            // The spawners are not left stopped by a dump: they make more threads within a moment.
            let mut tries = 0;
            while made.load(Ordering::Relaxed) == before {
                tries += 1;
                assert!(
                    tries < 500,
                    "no thread was made for 5 s after dump {round}: a thread was left suspended"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        stop.store(true, Ordering::Relaxed);
        for s in spawners {
            s.join().unwrap();
        }
        assert!(
            read_total >= 150,
            "{read_total} threads read, {gone_total} gone"
        );
    }
}

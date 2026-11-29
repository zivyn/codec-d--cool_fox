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
//! How a thread is read without stopping the process: each thread is suspended only for `GetThreadContext` (microseconds, no
//! allocation, no lock of ours while it is suspended), resumed, and its stack walked after, from the saved context, over its own
//! stack memory (bounded by its stack base). A thread that waits does not change its frames while it is read; one that runs
//! gives a stack that may be made of two moments, which is said by being a different stack the next time.

use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::NtQueryInformationThread;
use windows_sys::Win32::Foundation::{CloseHandle, HMODULE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext,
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
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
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
    mut watch: Watch,
    calls: &Calls,
    tick: Duration,
    stop: &std::sync::atomic::AtomicBool,
    frame: impl Fn() -> u64,
    troubles: impl Fn() -> u64,
    mut dump: impl FnMut(&str),
    mut rescue: impl FnMut(u64),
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
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(
                    watch,
                    &PRESENT,
                    Duration::from_millis(250),
                    &NEVER,
                    crate::frame::current,
                    crate::streamline::pacer_troubles,
                    dump,
                    crate::streamline::rescue_present,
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

/// What the threads were doing, said once in a while: `why` is what is waited for and for how long. The calling thread's own stack is
/// not listed (it is the one that looks).
pub(crate) fn dump(why: &str) {
    dump_of(why, |_| true);
}

/// [`dump`] of the threads `keep` says yes to (a test reads only its own: reading every thread of a test process walks the
/// stacks of threads that exit at that moment, which is the nit S1b of REVIEW46 and crashed `test-page-refresh (1)` once).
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
    let began = Instant::now();
    let threads = thread_ids();
    // (Everything that allocates or takes a lock is done with the threads running: contexts are taken one at a time, each thread
    // suspended for a call or two.)
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    let mut seen = 0usize;
    for tid in threads.into_iter().filter(|&t| t != me && keep(t)) {
        let Some((name, stack)) = read(tid) else {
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
    tracing::warn!(
        "STUCK {number} ({why}): {seen} threads read in {} ms",
        began.elapsed().as_millis()
    );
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

/// The name and the stack (instruction first, then the callers' return addresses) of thread `tid`, if it can be read.
fn read(tid: u32) -> Option<(String, Vec<u64>)> {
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
    // The end of its stack: the stack base of its thread block (`ThreadBasicInformation`: status, TEB address, ...).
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
    let high = if status >= 0 && basic[1] != 0 {
        // SAFETY: the thread block of a thread of this process: `StackBase` is the second word of its first structure.
        unsafe { ((basic[1] + size_of::<usize>()) as *const usize).read_volatile() }
    } else {
        0
    };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
    // SAFETY: the thread is suspended for the one call that reads its registers, and resumed at once; nothing here allocates or
    // locks in between.
    let known = unsafe {
        if SuspendThread(thread) == u32::MAX {
            false
        } else {
            let known = GetThreadContext(thread, &mut context.0) != 0;
            ResumeThread(thread);
            known
        }
    };
    // SAFETY: opened above.
    unsafe { CloseHandle(thread) };
    if !known || high == 0 {
        return Some((name, Vec::new()));
    }
    Some((name, walk(context, high)))
}

/// The return addresses of the frames of a thread that stood at `context`, by the unwind data of each image (code without it is
/// taken to have its return address at the stack pointer), over the stack up to `high` only.
fn walk(mut context: Aligned, high: usize) -> Vec<u64> {
    let low = context.0.Rsp as usize;
    let mut out = Vec::with_capacity(FRAMES);
    out.push(context.0.Rip);
    let context = &mut context.0;
    while out.len() < FRAMES {
        let rsp = context.Rsp as usize;
        // (A margin below the base: the unwinder reads a frame's saved registers, and the last frames of a thread are not worth a fault.)
        if rsp < low || rsp & 7 != 0 || rsp + 0x200 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside the thread's stack (checked above).
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy; the stack it reads lies between `rsp` and `high`.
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
        if context.Rip == 0 {
            break;
        }
        out.push(context.Rip);
    }
    out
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
}

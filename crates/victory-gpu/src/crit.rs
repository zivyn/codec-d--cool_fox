//! The critical path of a frame, stamped (`VICTORY_CRIT`).
//!
//! Cutting CPU time often does not move the frame: the process does ~900 ms of CPU a frame on 12 logical processors,
//! and the frame is not the sum of anything, it is the longest chain of things that wait for each other. This trace
//! stamps the points of that chain, per frame, with a few atomic operations each and no allocation:
//!
//! - the title: Present N called and returned (it returns when the lane has finished Present N-1: the title is at most
//!   one frame ahead, `VICTORY_SUBMIT_FRAMES`), its submission calls, what it was blocked on in our code (the present,
//!   room in the line, drains, the frame-event sleeps), the waits of its imports (the present thread's and all threads'),
//!   the present thread's processor cycles, and the present thread's long waits as events (what it waited on, the title's
//!   code that called, who set the event it waited for: a fence of ours, `fence::set`, or a title thread's `SetEvent`);
//! - the translators: recordings made and finished, the time between;
//! - the lane (`victory-submit`): its first job of the frame, its Present job's start and end, its time in jobs, every
//!   wait it counts (`host::waits`) by group and kind, and the longer ones as events;
//! - the card: every send (the card clock's signal after it) and, from a thread of ours that waits for each of those
//!   signals, when the card finished it; from them the time the card was busy and the time it stood empty;
//! - inside the host's present: the copy sent, the swap chain's Present called and returned;
//! - the lane's phases ([`phase`]): where the lane's own time goes inside a frame (choosing an entry, the submission
//!   lock, planning, the sweep, the write-watch asking, the refreshes, the steps, the snapshots, the card's copies, the
//!   heaps' records, the send, the settles, the present's record, the swap chain's call, the frame meter), each with the
//!   phases nested in it taken out and with the part of it that was a wait of `host::waits`; two stamps of the
//!   performance counter and one atomic addition each, on the lane only.
//!
//! Every [`line`] (the 5 s line of the frame meter) closes the frames that are done, says one summary line (which side
//! bound the frames, what the bound side's period is made of, the slack of the others) and, with
//! `VICTORY_CRIT=<path>`, appends the frames to `<path>.frames.csv` and the events to `<path>.events.csv`, for the
//! reader `crit-read.py` (kept with the pilot tools, outside the repository: the policy lists no .py), which walks each
//! frame's chain and says which segment was critical and the slack of every other. `VICTORY_CRIT=1` says the lines
//! only. Off, every stamp is one load of a flag; in a release build it is the same (nothing needs the diagnostics
//! feature, but the lane's waits are counted: `VICTORY_LANE_WAITS` goes on with it).

mod chain;
mod math;
pub(crate) mod own;
mod path;
mod ring;
pub(crate) mod sends;

use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use math::f::*;
pub(crate) use math::p;
use ring::{Clock, Events, Slots, Trace};

/// Frames kept, and how many ahead of the title's present are open for stamps.
const RING: usize = 1024;
const HEAD: u64 = 16;
/// Events kept between two lines.
const EVENTS: usize = 1 << 19;
/// Frames closed only when this many behind both the title and the lane (the card's completions come late).
const MARGIN: u64 = 4;
/// A lane wait at least this long (nanoseconds) is an event of its own.
const LONG_WAIT_NS: u64 = 50_000;
/// Sends waiting for their completion stamp, at most.
const SENDS_MOST: usize = 8192;

static SLOTS: Slots<RING> = Slots::new();
static EV: Events<EVENTS> = Events::new();
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

/// The last Present the title called, the frame the lane is at (the number of its last Present job plus one; 0 before
/// the first), the first frame seen, how far the slots are open, and the thread that calls Present.
static TITLE_N: AtomicU64 = AtomicU64::new(0);
static LANE_N: AtomicU64 = AtomicU64::new(0);
static FIRST_N: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);
static PRESENT_TID: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn env_value() -> Option<String> {
    std::env::var("VICTORY_CRIT")
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
        // (The records of the sends, `VICTORY_SEND_STAMPS`, read the lane's phases and waits: they put the trace on, the lines
        // only, if it was not asked for.)
        .or_else(|| sends::env_on().then(|| "1".to_owned()))
}

/// Whether the trace is on (`VICTORY_CRIT`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_value().is_some();
        if on {
            let _ = clock();
        }
        on
    })
}

fn freq() -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        (f as u64).max(1)
    })
}

/// The performance counter.
pub(crate) fn ticks() -> u64 {
    let mut t = 0i64;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut t) };
    t as u64
}

/// Now, or 0 when the trace is off: what a hook that times something takes before, and gives back after.
#[inline]
pub(crate) fn now() -> u64 {
    if on() { ticks() } else { 0 }
}

#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
fn tsc() -> u64 {
    // SAFETY: reads the time-stamp counter.
    unsafe { std::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn tsc() -> u64 {
    0
}

fn clock() -> &'static Clock {
    static CLOCK: OnceLock<Clock> = OnceLock::new();
    CLOCK.get_or_init(|| Clock {
        base: ticks(),
        freq: freq(),
        epoch_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
        tsc0: tsc(),
    })
}

fn ns_to_ticks_at(ns: u64, freq: u64) -> u64 {
    (u128::from(ns) * u128::from(freq) / 1_000_000_000) as u64
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    fn QueryProcessCycleTime(process: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
}

fn thread_cycles() -> u64 {
    let mut c = 0u64;
    // SAFETY: the calling thread's pseudo handle and a valid out pointer.
    unsafe {
        QueryThreadCycleTime(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            &mut c,
        )
    };
    c
}

fn process_cycles() -> u64 {
    let mut c = 0u64;
    // SAFETY: our own process's pseudo handle and a valid out pointer.
    unsafe {
        QueryProcessCycleTime(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            &mut c,
        )
    };
    c
}

fn thread_id() -> u64 {
    // SAFETY: a plain query.
    u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
}

/// The frame the title is building.
pub(crate) fn title_frame() -> u64 {
    TITLE_N.load(Acquire) + 1
}

/// The frame the lane is working on.
fn lane_frame() -> u64 {
    LANE_N.load(Acquire).max(1)
}

/// Opens the places of the frames up to `frame + HEAD`.
fn ensure_open(frame: u64) {
    let to = frame + HEAD;
    let from = OPENED.load(Acquire);
    if to <= from {
        return;
    }
    if OPENED.compare_exchange(from, to, AcqRel, Acquire).is_ok() {
        let start = if from == 0 { frame } else { from + 1 };
        for n in start..=to {
            SLOTS.open(n);
        }
    }
}

/// What the title was blocked on in our code.
pub(crate) const ROOM: usize = 1;
pub(crate) const DRAIN: usize = 2;
pub(crate) const PACE: usize = 3;
const PRESENT: usize = 0;

/// What an import of the title's waits on, for the present thread's waits.
pub(crate) const WAIT_OBJ: usize = 0;
pub(crate) const WAIT_ADDR: usize = 1;
pub(crate) const WAIT_COND: usize = 2;
pub(crate) const WAIT_SLEEP: usize = 3;

/// The title calls Present `frame` (called before the present goes in the line).
pub(crate) fn title_present(frame: u64) {
    if !on() {
        return;
    }
    let now = ticks();
    let _ = FIRST_N.compare_exchange(0, frame, AcqRel, Acquire);
    let _ = LANE_N.compare_exchange(0, frame, AcqRel, Acquire);
    ensure_open(frame);
    SLOTS.put(frame, T_CALL, now);
    SLOTS.put(frame, PT_CYC, thread_cycles());
    PRESENT_TID.store(thread_id(), Relaxed);
    TITLE_N.store(frame, Release);
}

/// The title's Present `frame` returns, after waiting `waited` ticks for the lane.
pub(crate) fn title_present_ret(frame: u64, waited: u64) {
    if !on() {
        return;
    }
    let now = ticks();
    SLOTS.add(frame, W_PRESENT, waited);
    SLOTS.last(frame, T_RET, now);
    if waited >= ns_to_ticks_at(LONG_WAIT_NS, freq()) {
        EV.push(math::EV_TITLE_WAIT, now, frame, [waited, PRESENT as u64, 0]);
    }
}

/// A submission call of the title's, from its entry to its return.
pub(crate) struct Submit(u64);

pub(crate) fn submit() -> Submit {
    if !on() {
        return Submit(0);
    }
    let frame = title_frame();
    SLOTS.first(frame, T_FIRST_SUBMIT, ticks());
    SLOTS.add(frame, SUBMITS, 1);
    Submit(frame)
}

impl Drop for Submit {
    fn drop(&mut self) {
        if self.0 != 0 {
            SLOTS.last(self.0, T_LAST_SUBMIT, ticks());
        }
    }
}

/// A title thread was blocked in our code (`ROOM`, `DRAIN`, `PACE`) since `began` ([`now`]).
pub(crate) fn blocked(what: usize, began: u64) {
    if began == 0 {
        return;
    }
    let (frame, end) = (title_frame(), ticks());
    let took = end.saturating_sub(began);
    let field = match what {
        ROOM => W_ROOM,
        DRAIN => W_DRAIN,
        _ => W_PACE,
    };
    SLOTS.add(frame, field, took);
    if took >= ns_to_ticks_at(LONG_WAIT_NS, freq()) {
        EV.push(math::EV_TITLE_WAIT, end, frame, [took, what as u64, 0]);
    }
}

/// A wait of the present thread at least this long (nanoseconds) is an event of its own.
const PT_WAIT_NS: u64 = 200_000;

/// What the present thread is waiting on now (the handle, or the address; 0: nothing), for [`title_set`].
static PT_WAITING: AtomicU64 = AtomicU64::new(0);

/// A wait in one of the title's imports begins (`ms` the time it was given; `what` the handle or address it waits on, 0 for
/// a sleep): the moment, or 0 when the trace is off or the call does not wait. The present thread says what it waits on, and
/// every thread's wait is noted in the table that tells a wake whether anyone waits for it ([`chain`]).
#[inline]
pub(crate) fn wait_begin(ms: u32, what: usize) -> u64 {
    if ms == 0 || !on() {
        return 0;
    }
    if thread_id() == PRESENT_TID.load(Relaxed) {
        PT_WAITING.store(what as u64, Relaxed);
    }
    chain::waiting(what);
    ticks()
}

/// The other handles of a wait for several (the first is `wait_begin`'s): noted as waited on, and forgotten by
/// [`wait_more_end`]. `objects` holds `n` handles.
pub(crate) fn wait_more(objects: *const usize, n: u32) {
    if on() {
        for i in 1..n.min(MANY_MOST) as usize {
            // SAFETY: the caller of the wait passed `n` handles, and the wait has not begun.
            chain::waiting(unsafe { *objects.add(i) });
        }
    }
}

/// The wait for several ended.
pub(crate) fn wait_more_end(objects: *const usize, n: u32) {
    if on() {
        for i in 1..n.min(MANY_MOST) as usize {
            // SAFETY: as in [`wait_more`]; the array is the caller's, alive for the whole call.
            chain::stopped(unsafe { *objects.add(i) });
        }
    }
}

/// Handles of a wait for several that are noted, at most.
const MANY_MOST: u32 = 8;

/// A wait in one of the title's imports ended; it began at `began` ([`wait_begin`]). The present thread's are told apart,
/// and the long ones of every thread are events: how long, what kind and what it waited on, and who called.
#[inline(never)]
pub(crate) fn wait_end(began: u64, class: usize, what: usize) {
    if began == 0 {
        return;
    }
    let _keep = KeepError::new();
    if class != WAIT_SLEEP {
        chain::stopped(what);
    }
    let (frame, end) = (title_frame(), ticks());
    let took = end.saturating_sub(began);
    own::wait(took);
    SLOTS.add(frame, TA_WAIT, took);
    let pt = thread_id() == PRESENT_TID.load(Relaxed);
    if pt {
        PT_WAITING.store(0, Relaxed);
        SLOTS.add(frame, PT_WAIT_OBJ + class.min(3), took);
    }
    if took >= ns_to_ticks_at(PT_WAIT_NS, freq()) {
        let (first, deeper) = callers();
        if pt {
            EV.push(
                math::EV_PT_WAIT,
                end,
                frame,
                [took, math::pt_wait_what(class, what), first],
            );
            if class == WAIT_OBJ {
                chain::describe_once(what);
            }
        }
        chain::wait_ended(end, took, class, what, first, deeper);
        own::snapshot(math::EV_TWAIT, end, frame, chain::thread_index());
    }
}

/// A title thread wakes `what` (a handle or an address): a moment, if some thread waits on it; `kind` is one of
/// the numbers of the event file head (`EVENT_KINDS`), `count` what a semaphore was given.
#[inline(always)]
pub(crate) fn woke(what: usize, kind: u64, count: u64) {
    if on() {
        chain::woke(what, kind, count);
    }
}

/// The title made an event or a semaphore (`kind` 0 event, 1 semaphore, 2 and 3 the extended calls) from `caller`.
#[inline(never)]
pub(crate) fn made(handle: usize, kind: u8, a: u32, b: u32) {
    if on() {
        let _keep = KeepError::new();
        chain::made(handle, kind, caller(), a, b);
    }
}

/// A title thread was in a call of ours for `ns` (`site` says which: 0 map pages, 1 unmap, 2 scatter, 3 alias map, 4 virtual
/// alloc, 5 virtual free; `pages` how many). Only the long ones are events.
pub(crate) fn ours(site: u64, ns: u64, pages: u64) {
    if on() && ns >= OURS_NS {
        chain::ours(site, ns, pages);
    }
}

/// A call of ours at least this long (nanoseconds) is an event.
const OURS_NS: u64 = 300_000;

/// Ticks in microseconds.
fn ticks_to_us(t: u64) -> u64 {
    (u128::from(t) * 1_000_000 / u128::from(freq())) as u64
}

/// The title sets an event (`SetEvent`): if it is the one the present thread waits on, who did it and when. (The
/// wake of that thread: with the wait's end, the time between is the wake's latency.)
#[inline(never)]
pub(crate) fn title_set(handle: usize) {
    if !on() || handle == 0 || PT_WAITING.load(Relaxed) != handle as u64 {
        return;
    }
    EV.push(
        math::EV_PT_WOKEN,
        ticks(),
        title_frame(),
        [handle as u64, caller(), thread_id()],
    );
}

/// A fence of ours reached `value` and set the event `event` the title asked to be told by (`fence` its address).
pub(crate) fn fence_set(event: usize, fence: usize, value: u64) {
    if on() {
        EV.push(
            math::EV_FENCE_SET,
            ticks(),
            title_frame(),
            [event as u64, fence as u64, value],
        );
    }
}

/// The title asked a fence of ours to set `event` at `value` (`SetEventOnCompletion`), and it was not reached yet.
pub(crate) fn fence_ask(event: usize, fence: usize, value: u64) {
    if on() {
        EV.push(
            math::EV_FENCE_ASK,
            ticks(),
            title_frame(),
            [event as u64, fence as u64, value],
        );
    }
}

/// The return address of whoever called our caller's caller (the title's code, for a hook that its call reaches): where
/// the call came from, as the address itself (the reader groups by it; the title's image base is in the log).
#[inline(never)]
fn caller() -> u64 {
    let mut frame = std::ptr::null_mut();
    // SAFETY: room for one frame; skips this function, the hook that called it and the wrapper of the import.
    let got = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            3,
            1,
            &mut frame,
            std::ptr::null_mut(),
        )
    };
    if got == 1 { frame as u64 } else { 0 }
}

/// The thread's last error as it was, put back when this goes: the title reads it after its calls, and what the hooks say
/// or allocate must not change it.
pub(crate) struct KeepError(u32);

impl KeepError {
    pub(crate) fn new() -> KeepError {
        // SAFETY: a plain query.
        KeepError(unsafe { windows_sys::Win32::Foundation::GetLastError() })
    }
}

impl Drop for KeepError {
    fn drop(&mut self) {
        // SAFETY: a plain call.
        unsafe { windows_sys::Win32::Foundation::SetLastError(self.0) };
    }
}

/// The return addresses of the title's code above the import's wrapper: the one that called it and the two above (0 where the
/// stack ends).
#[inline(never)]
fn callers() -> (u64, [u64; 2]) {
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 3];
    // SAFETY: room for three frames; skips this function, the hook that called it and the wrapper of the import.
    let got = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            3,
            3,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    } as usize;
    let at = |i: usize| if i < got { frames[i] as u64 } else { 0 };
    (at(0), [at(1), at(2)])
}

/// A recording is made: the frame the title is in and when.
pub(crate) fn recording_born() -> (u64, u64) {
    if !on() {
        return (0, 0);
    }
    let frame = title_frame();
    SLOTS.add(frame, TR_CREATED, 1);
    (frame, ticks())
}

/// A recording of `frame`, made at `born`, is translated.
pub(crate) fn recording_done(frame: u64, born: u64) {
    if frame == 0 {
        return;
    }
    let now = ticks();
    let latency = now.saturating_sub(born);
    SLOTS.add(frame, TR_DONE, 1);
    SLOTS.last(frame, TR_DONE_LAST, now);
    SLOTS.add(frame, TR_LAT_SUM, latency);
    SLOTS.last(frame, TR_LAT_MAX, latency);
    EV.push(math::EV_TRANSLATED, now, frame, [born, 0, 0]);
}

/// A translator spent the time since `began` ([`now`]) on a recording of `frame`.
pub(crate) fn translated(frame: u64, began: u64) {
    if frame != 0 && began != 0 {
        SLOTS.add(frame, TR_WORK, ticks().saturating_sub(began));
    }
}

/// The lane begins a job: the frame it is at and when (0: off).
pub(crate) fn lane_job() -> (u64, u64) {
    if !on() {
        return (0, 0);
    }
    let (frame, now) = (lane_frame(), ticks());
    SLOTS.first(frame, L_FIRST, now);
    SLOTS.add(frame, L_JOBS, 1);
    (frame, now)
}

/// The job begun at `began` ([`lane_job`]) is done.
pub(crate) fn lane_job_end(began: (u64, u64)) {
    if began.1 != 0 {
        SLOTS.add(began.0, L_BUSY, ticks().saturating_sub(began.1));
    }
}

/// The lane's Present job of `frame` begins (`ends` false) or ends. The end moves the lane to the next frame.
pub(crate) fn lane_present(frame: u64, ends: bool) {
    if !on() {
        return;
    }
    let now = ticks();
    if ends {
        SLOTS.put(frame, L_PRES_END, now);
        SLOTS.put(frame, P_CYC, process_cycles());
        // (What the lane did since its last send, to the end of its Present job.)
        if sends::on() {
            sends::boundary(sends::TAIL, frame, 0, 0, 0, now, thread_cycles());
        }
        LANE_N.store(frame + 1, Release);
    } else {
        SLOTS.put(frame, L_PRES_START, now);
    }
}

/// Where the lane is among its phases: the one it is in (`NONE`: none) and the time the phases that ended inside it took.
#[derive(Clone, Copy)]
struct Inside {
    phase: usize,
    children: u64,
    /// The processor cycles of the phases that ended inside it (only with `VICTORY_SEND_STAMPS`).
    cycles: u64,
}

const NONE: usize = usize::MAX;

thread_local! {
    static INSIDE: std::cell::Cell<Inside> = const { std::cell::Cell::new(Inside { phase: NONE, children: 0, cycles: 0 }) };
}

/// The phase the calling thread (the lane) is in, an index of `math::PHASE_NAMES`, or none: outside the phases, or the trace
/// is off (the phases are only stamped with `VICTORY_CRIT`). For the park census (`crate::parks`).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn current_phase() -> Option<usize> {
    let phase = INSIDE.get().phase;
    (phase != NONE).then_some(phase)
}

/// How many phases the lane has (`math::PHASES`).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) const PHASE_COUNT: usize = math::PHASES;

/// The name of lane phase `i` (an index of `math::PHASE_NAMES`).
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn phase_name(i: usize) -> &'static str {
    math::PHASE_NAMES.get(i).copied().unwrap_or("outside the phases")
}

/// A phase of the lane's work, from [`phase`] to its drop (or [`Phase::next`], which ends it and begins another). The time
/// goes to the lane frame it began in, as its own time with the phases inside it left out (they have their own).
pub(crate) struct Phase {
    id: usize,
    frame: u64,
    began: u64,
    /// The thread's cycles when it began (0: not read, the sends are not stamped).
    cycles: u64,
    outer: Inside,
}

/// The lane begins phase `id` (one of `crit::p`). Free (no stamp) when the trace is off or the caller is not the lane.
#[inline]
pub(crate) fn phase(id: usize) -> Phase {
    if !on() || !crate::host::waits::lane() {
        return Phase::none();
    }
    Phase::begin(id)
}

impl Phase {
    const fn none() -> Phase {
        Phase {
            id: 0,
            frame: 0,
            began: 0,
            cycles: 0,
            outer: Inside {
                phase: NONE,
                children: 0,
                cycles: 0,
            },
        }
    }

    fn begin(id: usize) -> Phase {
        let outer = INSIDE.replace(Inside {
            phase: id,
            children: 0,
            cycles: 0,
        });
        let cycles = if sends::on() { thread_cycles() } else { 0 };
        Phase {
            id,
            frame: lane_frame(),
            began: ticks(),
            cycles,
            outer,
        }
    }

    /// This phase ends here and `id` begins, in the same place of the nesting.
    #[inline]
    pub(crate) fn next(&mut self, id: usize) {
        if self.began == 0 {
            return;
        }
        self.end();
        *self = Phase::begin(id);
    }

    fn end(&mut self) {
        if self.began == 0 {
            return;
        }
        let total = ticks().saturating_sub(self.began);
        let cycles = if self.cycles != 0 {
            thread_cycles().saturating_sub(self.cycles)
        } else {
            0
        };
        let inside = INSIDE.replace(Inside {
            phase: self.outer.phase,
            children: self.outer.children + total,
            cycles: self.outer.cycles + cycles,
        });
        let own = total.saturating_sub(inside.children);
        SLOTS.add(self.frame, LP_SELF + self.id, own);
        if self.cycles != 0 {
            sends::phase_own(self.id, own, cycles.saturating_sub(inside.cycles));
        }
        self.began = 0;
    }
}

impl Drop for Phase {
    #[inline]
    fn drop(&mut self) {
        if self.began != 0 {
            self.end();
        }
    }
}

/// A wait of `took` ticks of `kind`, noted in lane frame `frame`, is the part of the phase the lane is in that it spent waiting
/// (not the present path's wait, which is the whole of the present job with the phases of it inside; not the idle kinds,
/// which are outside any phase).
fn in_phase_wait(frame: u64, kind: usize, took: u64) {
    let inside = INSIDE.get().phase;
    if inside != NONE && kind != crate::host::waits::Wait::Present as usize {
        SLOTS.add(frame, LP_WAIT + inside, took);
        sends::phase_wait(inside, took);
    }
}

/// A stage of the host's present of `frame`: 0 the copy to the back buffer sent, 1 the swap chain's Present called,
/// 2 it returned.
pub(crate) fn host_present(frame: u64, stage: usize) {
    if !on() {
        return;
    }
    let field = [H_COPY_SENT, H_SC_CALL, H_SC_RET][stage.min(2)];
    SLOTS.put(frame, field, ticks());
}

/// The lane waited `ns` for `kind` (`host::waits::Wait`), for `who` (`host::waits::Who`).
pub(crate) fn lane_wait(kind: usize, who: usize, ns: u64) {
    if !on() {
        return;
    }
    let frame = lane_frame();
    let took = ns_to_ticks_at(ns, freq());
    SLOTS.add(frame, LW_GROUP + math::group(kind, who), took);
    if kind < math::WAIT_KINDS {
        SLOTS.add(frame, LW_KIND + kind, took);
    }
    in_phase_wait(frame, kind, took);
    sends::kind_wait(kind, took);
    if ns >= LONG_WAIT_NS {
        EV.push(
            math::EV_LANE_WAIT,
            ticks(),
            frame,
            [took, kind as u64, who as u64],
        );
    }
}

/// A send of the lane's (or another's under the submission lock) went to the card, and the card clock's fence was told to
/// signal `value` behind it: when, and which frame.
struct Sent {
    value: u64,
    at: u64,
    frame: u64,
}

static SENDS: Mutex<VecDeque<Sent>> = Mutex::new(VecDeque::new());
static SENDS_MOVED: Condvar = Condvar::new();
/// When the last send that was found complete was.
static PREV_DONE: AtomicU64 = AtomicU64::new(0);

/// Lists went to the card and the card clock's fence will signal `value` behind them.
pub(crate) fn card_sent(value: u64) {
    if !on() {
        return;
    }
    let (frame, at) = (lane_frame(), ticks());
    SLOTS.first(frame, G_FIRST_SEND, at);
    SLOTS.last(frame, G_LAST_SEND, at);
    SLOTS.add(frame, G_SENDS, 1);
    EV.push(math::EV_SEND, at, frame, [value, 0, 0]);
    let mut sends = lock(&SENDS);
    if sends.len() >= SENDS_MOST {
        sends.pop_front();
    }
    sends.push_back(Sent { value, at, frame });
    drop(sends);
    SENDS_MOVED.notify_one();
}

/// The value of the oldest send not found complete yet; waits until there is one.
pub(crate) fn first_pending() -> u64 {
    let mut sends = lock(&SENDS);
    loop {
        if let Some(first) = sends.front() {
            return first.value;
        }
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
}

/// The fence has reached `completed`, seen at `now`: every send up to it is done.
pub(crate) fn sends_done(completed: u64, now: u64) {
    let mut sends = lock(&SENDS);
    while let Some(first) = sends.front() {
        if first.value > completed {
            break;
        }
        let Some(Sent { value, at, frame }) = sends.pop_front() else {
            break;
        };
        let prev = PREV_DONE.swap(now, Relaxed);
        let (busy, gap) = math::busy_gap(prev, at, now);
        SLOTS.add(frame, G_BUSY, busy);
        SLOTS.add(frame, G_GAP, gap);
        SLOTS.last(frame, G_DONE_LAST, now);
        EV.push(math::EV_DONE, now, frame, [value, at, 0]);
    }
}

/// The path the files go beside (`VICTORY_CRIT=<path>`), if there is one.
fn trace_path() -> Option<String> {
    env_value().filter(|text| text.len() > 1)
}

/// A send of the lane's went to the card (`submission` is the number it was given, `lists` how many lists it holds, `flags`
/// what it was, `sends::F_*`): the record of the sends ([`sends`], `VICTORY_SEND_STAMPS`) closes here. Only the lane stamps.
pub(crate) fn send_done(submission: u64, lists: usize, flags: u8) {
    if !sends::on() || !crate::host::waits::lane() {
        return;
    }
    sends::boundary(sends::SEND, lane_frame(), submission, lists, flags, ticks(), thread_cycles());
}

/// What the records of the sends are written and said with.
static SEND_LINES: Mutex<Option<sends::Collector>> = Mutex::new(None);
/// When the last line of the sends was said (ticks).
static SENDS_AT: AtomicU64 = AtomicU64::new(0);

fn send_lines() -> Vec<String> {
    let (c, now) = (clock(), ticks());
    let at = SENDS_AT.swap(now, Relaxed);
    let seconds = if at == 0 { 0.0 } else { now.saturating_sub(at) as f64 / c.freq as f64 };
    let elapsed_us = now.saturating_sub(c.base) as f64 * 1_000_000.0 / c.freq as f64;
    let cycles_per_us = if elapsed_us > 100_000.0 { tsc().wrapping_sub(c.tsc0) as f64 / elapsed_us } else { 0.0 };
    let mut guard = lock(&SEND_LINES);
    let collector = guard.get_or_insert_with(|| {
        let out = trace_path().and_then(|path| {
            let file = std::fs::File::create(format!("{path}.sends.csv")).ok()?;
            Some(Box::new(std::io::BufWriter::new(file)) as Box<dyn Write + Send>)
        });
        sends::Collector::new(out, (c.freq, c.epoch_ms))
    });
    collector.lines(c.base, c.freq, cycles_per_us, seconds)
}

fn make_trace() -> Trace {
    let path = trace_path();
    let open = |what: &str| -> Option<Box<dyn Write + Send>> {
        let file = std::fs::File::create(format!("{}.{what}.csv", path.as_ref()?)).ok()?;
        Some(Box::new(std::io::BufWriter::new(file)))
    };
    Trace::new(
        *clock(),
        FIRST_N.load(Acquire),
        open("frames"),
        open("events"),
    )
}

/// The frame-rate line's turn: closes the frames that are done, writes them and the events, and says the summary.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let mut guard = lock(&TRACE);
    let trace = guard.get_or_insert_with(make_trace);
    let horizon = TITLE_N
        .load(Acquire)
        .min(LANE_N.load(Acquire))
        .saturating_sub(MARGIN);
    trace.collect(&SLOTS, &EV, horizon, ticks(), tsc());
    let lines = trace.summary();
    drop(guard);
    for text in lines {
        tracing::info!("{}", text);
    }
    // (SPINE0: the sends of the window, by phase.)
    if sends::on() {
        for text in send_lines() {
            tracing::info!("{}", text);
        }
    }
    // (TITLE6: where the title threads' time goes in our code, over the frames since the last line.)
    let frames_now = TITLE_N.load(Acquire);
    let frames = frames_now.saturating_sub(OWN_LAST.swap(frames_now, Relaxed));
    for text in own::lines(frames as f64) {
        tracing::info!("{}", text);
    }
}

/// The title frame the last line of [`own::lines`] was said at.
static OWN_LAST: AtomicU64 = AtomicU64::new(0);

/// A bell that a thread waits for: rung any number of times while it is away, it answers once.
struct Bell {
    rung: Mutex<bool>,
    ready: Condvar,
}

impl Bell {
    const fn new() -> Bell {
        Bell {
            rung: Mutex::new(false),
            ready: Condvar::new(),
        }
    }

    fn ring(&self) {
        *lock(&self.rung) = true;
        self.ready.notify_one();
    }

    /// Whether it was rung since the last time (taken).
    #[cfg(test)]
    fn take(&self) -> bool {
        std::mem::take(&mut *lock(&self.rung))
    }

    fn wait(&self) {
        let mut rung = lock(&self.rung);
        while !*rung {
            rung = self.ready.wait(rung).unwrap_or_else(|e| e.into_inner());
        }
        *rung = false;
    }
}

static BELL: Bell = Bell::new();

/// Whether the trace's collector is run by a thread of its own and not by the lane (`VICTORY_CRIT_ASIDE`, on with the trace;
/// `=0` runs it where the frame meter says its lines, on the lane, as the traces before it did).
fn aside() -> bool {
    static ASIDE: OnceLock<bool> = OnceLock::new();
    *ASIDE.get_or_init(|| {
        std::env::var("VICTORY_CRIT_ASIDE").is_ok_and(|v| v != "0")
            || std::env::var_os("VICTORY_CRIT_ASIDE").is_none()
    })
}

/// The frame meter's turn for the trace: [`line`], by a thread of its own (the collector walks every frame of the window
/// and writes two files: work the lane should not do in the frames it is stamping; with `=0` it is the phase `crit_line`), or inline, as a phase
/// of the lane, with `VICTORY_CRIT_ASIDE=0`.
pub(crate) fn line_aside() {
    if !on() {
        return;
    }
    if !aside() {
        let _collecting = phase(p::CRIT_LINE);
        line();
        return;
    }
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-crit-line".into())
            .spawn(|| {
                loop {
                    BELL.wait();
                    line();
                }
            });
    });
    BELL.ring();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::waits::{Wait, Who};

    #[test]
    fn a_bell_rung_while_the_thread_is_away_answers_once() {
        let bell = Bell::new();
        assert!(!bell.take());
        bell.ring();
        bell.ring();
        assert!(bell.take());
        assert!(!bell.take());
        // A thread that waits is let go by the ring, and the bell is quiet again.
        let bell = std::sync::Arc::new(Bell::new());
        let waiting = {
            let bell = bell.clone();
            std::thread::spawn(move || bell.wait())
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        bell.ring();
        waiting.join().unwrap();
        assert!(!bell.take());
        // One rung before the wait is not lost.
        bell.ring();
        bell.wait();
    }

    #[test]
    fn nanoseconds_become_ticks_at_the_counters_rate() {
        assert_eq!(ns_to_ticks_at(1_000_000, 10_000_000), 10_000);
        assert_eq!(ns_to_ticks_at(50_000, 10_000_000), 500);
        assert!(ns_to_ticks_at(u64::MAX / 2, 10_000_000) > 0);
    }

    #[test]
    fn the_wait_kinds_and_whos_the_lane_counts_are_the_ones_the_groups_assume() {
        assert_eq!(crate::host::waits::KIND_COUNT, math::WAIT_KINDS);
        assert_eq!(Wait::IdleTitle as usize, 20);
        assert_eq!(Wait::IdleTranslate as usize, 21);
        assert_eq!(Wait::IdleGate as usize, 22);
        assert_eq!(Wait::Present as usize, 19);
        assert_eq!(Wait::FlightsRead as usize, 12);
        assert_eq!(Wait::Heaps as usize, 9);
        assert_eq!(Wait::Guards as usize, 2);
        assert_eq!(math::KIND_NAMES[Wait::FlightsRead as usize], "flights_read");
        assert_eq!(math::KIND_NAMES[Wait::StageA as usize], "stage_a");
        assert_eq!(math::KIND_NAMES[Wait::CardFence as usize], "card_fence");
        assert_eq!(Who::Card as usize, 0);
        assert_eq!(Who::Relay as usize, 1);
        assert_eq!(Who::Title as usize, 2);
        assert_eq!(Who::HeapSync as usize, 3);
        assert_eq!(Who::Kept as usize, 4);
        assert_eq!(Who::StageA as usize, 5);
        assert_eq!(Who::Translators as usize, 6);
        assert_eq!(Who::Display as usize, 7);
        assert_eq!(Who::Other as usize, 8);
        assert_eq!(
            math::group(Wait::FlightsRead as usize, Who::Card as usize),
            math::G_CARD
        );
        assert_eq!(
            math::group(Wait::FlightsRead as usize, Who::Relay as usize),
            math::G_LANDING
        );
        assert_eq!(
            math::group(Wait::IdleTranslate as usize, Who::Translators as usize),
            math::G_IDLE_TRANSLATE
        );
    }

    #[test]
    fn the_clock_runs_forward_and_the_cycle_counters_answer() {
        let (a, b) = (ticks(), ticks());
        assert!(a > 0 && b >= a);
        assert!(freq() >= 1_000_000);
        assert!(thread_cycles() > 0);
        assert!(process_cycles() > 0);
        assert!(thread_id() > 0);
    }

    #[test]
    fn a_phase_takes_its_own_time_and_leaves_the_time_of_the_phases_inside_it_to_them() {
        // (The trace is off in the tests: the gate of `phase` is not passed, the phases are begun by hand, in lane frame 1.)
        // Time is spent by spinning on the counter: a sleep may last far longer than asked on a busy machine.
        let spin = |ms: f64| {
            let end = ticks() + (ms * freq() as f64 / 1000.0) as u64;
            while ticks() < end {
                std::hint::spin_loop();
            }
        };
        SLOTS.open(1);
        // (The records of the sends for this thread too: what each phase took, and its cycles, are in the record of frame 4242.)
        sends::force(true);
        sends::boundary(sends::SEND, 4242, 0, 0, 0, ticks(), thread_cycles());
        let (began, ms) = (ticks(), |t: u64| t as f64 * 1000.0 / freq() as f64);
        let mut outer = Phase::begin(p::STEPS);
        spin(4.0);
        let mut inner = Phase::begin(p::FLUSH);
        spin(3.0);
        // A wait in the inner phase, one of the present path's (not counted), one in the outer after the inner is over.
        in_phase_wait(1, crate::host::waits::Wait::Heaps as usize, 7);
        in_phase_wait(1, crate::host::waits::Wait::Present as usize, 1000);
        inner.next(p::SNAP);
        spin(2.0);
        drop(inner);
        in_phase_wait(1, crate::host::waits::Wait::Flights as usize, 5);
        spin(1.0);
        outer.next(p::JOB);
        drop(outer);
        let all = ms(ticks() - began);
        let v = SLOTS.read(1).unwrap();
        let (steps, flush, snap, job) = (
            ms(v[LP_SELF + p::STEPS]),
            ms(v[LP_SELF + p::FLUSH]),
            ms(v[LP_SELF + p::SNAP]),
            ms(v[LP_SELF + p::JOB]),
        );
        // Each is its own time: at least what was spent in it (4 + 1 ms; 3; 2) and not what was spent in the phases
        // inside it (a descheduled spin may add to any of them, so no upper bound but the whole).
        assert!(steps >= 5.0, "steps {steps}");
        assert!(flush >= 3.0, "flush {flush}");
        assert!(snap >= 2.0, "snap {snap}");
        assert!(steps < all - 5.0 + 1.0, "steps {steps} of {all}");
        // They add up to the time the outer one was open: nothing is counted twice, nothing is lost.
        let sum = steps + flush + snap + job;
        assert!(sum <= all + 0.01, "{sum} of {all}");
        assert!(sum >= all - 10.0, "{sum} of {all}");
        sends::boundary(sends::SEND, 4242, 8, 1, 0, ticks(), thread_cycles());
        sends::force(false);
        let record = sends::in_ring(4242).expect("the send's record");
        for id in [p::STEPS, p::FLUSH, p::SNAP, p::JOB] {
            assert_eq!(u64::from(record.ph[id]), v[LP_SELF + id], "phase {id}");
        }
        assert_eq!((record.phw[p::FLUSH], record.phw[p::STEPS]), (7, 5));
        // (Spun for 4 + 1 ms in the outer phase and 3 in the inner: the cycles follow the time, not the nested phases' own.)
        assert!(record.phc[p::STEPS] > 0 && record.phc[p::FLUSH] > 0, "{:?}", &record.phc[..16]);
        assert!(record.phc[p::STEPS] < record.cycles, "{} of {}", record.phc[p::STEPS], record.cycles);
        // The waits went to the phase the lane was in.
        assert_eq!(v[LP_WAIT + p::FLUSH], 7);
        assert_eq!(v[LP_WAIT + p::STEPS], 5);
        assert_eq!(v[LP_WAIT + p::SNAP], 0);
        // Out of every phase, a wait is no phase's.
        in_phase_wait(1, crate::host::waits::Wait::Heaps as usize, 9);
        assert_eq!(SLOTS.read(1).unwrap()[LP_WAIT + p::FLUSH], 7);
    }

    #[test]
    fn off_nothing_is_stamped_and_the_hooks_are_free_to_call() {
        // (The variable is not set in the tests.)
        if on() {
            return;
        }
        assert_eq!(now(), 0);
        drop(phase(p::STEP));
        phase(p::SEND).next(p::NOTE);
        assert_eq!(recording_born(), (0, 0));
        assert_eq!(lane_job(), (0, 0));
        drop(submit());
        blocked(ROOM, 0);
        wait_end(0, WAIT_OBJ, 0);
        woke(0x5a4, 0, 0);
        made(0x5a4, 0, 0, 0);
        ours(0, 10_000_000, 1);
        assert_eq!(wait_begin(5, 1), 0);
        title_set(1);
        fence_set(1, 2, 3);
        fence_ask(1, 2, 3);
        title_present(5);
        title_present_ret(5, 10);
        line_aside();
        lane_wait(8, 0, 1_000_000);
        send_done(1, 1, 0);
        sends::taken(5);
        sends::park(1, 5);
        card_sent(1);
        assert_eq!(title_frame(), 1);
        line();
    }
}

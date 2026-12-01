//! The title's waits and wakes, counted, and its yield loops eased: the title's imports of `Sleep`, `SwitchToThread`, the
//! wait and wake calls are bound to these wrappers when one of the two switches below asks (`import`; nothing is wrapped
//! otherwise, and a wrapper is a counter and a jump).
//!
//! - `VICTORY_SYNC_STAT=1`: a line every 5 s (with the thread census) says how many of each call the title makes a
//!   second: `Sleep(0)`, `Sleep(n)`, `SwitchToThread`, the waits (with a timeout of 0, which is a poll, apart), the
//!   wakes (`SetEvent`, `ReleaseSemaphore`, `WakeByAddress*`, the condition variables). It is the rate the profiler's
//!   cycle weights cannot give: a wait that is parked costs no processor time, a wait that is polled or a wake that
//!   comes a million times does.
//! - `VICTORY_YIELD_EASE=1` (live in the A/B): a thread that calls `Sleep(0)` or `SwitchToThread` again and again, each
//!   call within [`STREAK_GAP_US`] of the one before, is a yield loop (a wait that spins and gives its turn away: on
//!   the console `mwaitx`; here a trip into the kernel per pass that takes a processor all the same). After
//!   [`FREE_YIELDS`] of them the next call sleeps a millisecond instead, which ends the streak: a loop costs a tenth of
//!   a processor and not the whole one, at the price of up to 1 ms before it notices what it waits for.

//! - `VICTORY_FENCE_WAIT=<µs>` (live in the A/B; `=1` is [`FENCE_SPIN_US`]): the `Sleep(0)` of the title's fence wait is
//!   not a yield here. What the title calls the 13-27 thousand `Sleep(0)` a frame is one function, the wait for a
//!   fence's value (`ID3D12Fence` on the console: it asks the fence for its GPU address, then reads the value there in a
//!   loop of `mwaitx` and `Sleep(0)`); the value is the one our landing sets (`fence::set`), so the loop spins for
//!   as long as we take. With the switch on the loop does what the console's `mwaitx` did: it waits for the value to be
//!   written. It looks at the value awake (with `pause`, no system call) for the first `<µs>` of a wait and then
//!   blocks on the value's address (`WaitOnAddress`, 1 ms at most), which `fence::set` wakes. The census says how long
//!   the title waits for each type of queue's fence, how late our set is after the wait began and how late the title
//!   notices it (`VICTORY_SYNC_STAT=1`, or with the switch on).

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed};

type Handle = *mut c_void;

/// Yields in a row (each within [`STREAK_GAP_US`] of the one before) that are let through before one sleeps.
pub(crate) const FREE_YIELDS: u32 = 48;
/// A yield that comes later than this after the last one is the first of a new streak.
pub(crate) const STREAK_GAP_US: u64 = 150;

/// What the calls of a thread in a row are: how many, and when (µs since the start) the last ended.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Streak {
    count: u32,
    last_us: u64,
}

/// The next yield, at `now_us`: the streak it makes and whether it should sleep (the ease is on).
pub(crate) fn next_yield(before: Streak, now_us: u64) -> (Streak, bool) {
    let count = if before.count > 0 && now_us.saturating_sub(before.last_us) <= STREAK_GAP_US {
        before.count + 1
    } else {
        1
    };
    // A sleep ends the streak: the call after it begins a new one.
    let sleeps = count > FREE_YIELDS;
    (
        Streak {
            count: if sleeps { 0 } else { count },
            last_us: now_us,
        },
        sleeps,
    )
}

pub(crate) fn micros() -> u64 {
    // (A test may put a clock of its own in place of the real one, for this thread only: what a test asserts about gaps
    // between passes then does not depend on what a busy runner does with its sleeps.)
    #[cfg(test)]
    if let Some(t) = FAKE_US.with(Cell::get) {
        return t;
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

#[cfg(test)]
thread_local! {
    /// The clock of a test thread, in place of [`micros`]'s own: `None` is the real one.
    static FAKE_US: Cell<Option<u64>> = const { Cell::new(None) };
}

thread_local! {
    static STREAK: Cell<Streak> = const { Cell::new(Streak { count: 0, last_us: 0 }) };
}

#[repr(align(64))]
struct Counter(AtomicU64);

/// What is counted.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum C {
    Sleep0,
    SleepN,
    Switch,
    Wait,
    Poll,
    WaitMany,
    SetEvent,
    Semaphore,
    WaitAddress,
    WakeAddress,
    CondWait,
    CondWake,
    Eased,
    /// A `Sleep(0)` of a thread in a fence wait (the title asked a fence for its address a moment ago).
    FenceYield,
    /// Of them, ones answered by looking at the value awake, ones that found it moved, ones that blocked on it and were
    /// woken (or found it moved), ones that blocked and ran out the bound.
    FenceSpun,
    FenceMoved,
    FenceWoken,
    FenceTimeout,
}

const NAMES: [&str; 18] = [
    "Sleep(0)",
    "Sleep(n)",
    "SwitchToThread",
    "WaitForSingleObject",
    "WaitForSingleObject(0) polls",
    "WaitForMultipleObjects",
    "SetEvent",
    "ReleaseSemaphore",
    "WaitOnAddress",
    "WakeByAddress",
    "SleepConditionVariable",
    "WakeConditionVariable",
    "yields turned into a sleep",
    "Sleep(0) of fence waits",
    "of them spun awake (VICTORY_FENCE_WAIT)",
    "of them found the value moved",
    "of them blocked and woken",
    "of them blocked and timed out",
];

static COUNTS: [Counter; NAMES.len()] = [const { Counter(AtomicU64::new(0)) }; NAMES.len()];

fn count(what: C) {
    COUNTS[what as usize].0.fetch_add(1, Relaxed);
}

/// Whether the yield ease is on now.
fn eases() -> bool {
    crate::ab::live_flag!("VICTORY_YIELD_EASE")
}

/// Whether the shim is wanted at all in this run (decided when the title's imports are bound).
fn wanted() -> bool {
    let env = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("VICTORY_YIELD_EASE").is_some()
        || crate::ab::bit("VICTORY_FENCE_WAIT").is_some()
    {
        return true;
    }
    let fence = std::env::var_os("VICTORY_FENCE_WAIT").is_some_and(|v| !v.is_empty() && v != "0");
    env("VICTORY_SYNC_STAT")
        || env("VICTORY_YIELD_EASE")
        || fence
        || crate::crit::on()
        || crate::titlestat::on()
}

// ---- The title's fence waits ------------------------------------------------------------------------------------------

/// How long a wait looks at the value awake before it blocks on it (µs) when `VICTORY_FENCE_WAIT` is `1`: the waits
/// that are over within a few passes cost what they did, the ones that last do not hold a processor.
pub(crate) const FENCE_SPIN_US: u64 = 40;
/// A `Sleep(0)` that comes later than this after the end of the wait's last one is not part of the wait.
const FENCE_GAP_US: u64 = 400;
/// The longest gap (µs) after which a pass is still the next one of its wait when the passes are only counted: the
/// thread was not running for a while (a quantum or two on a busy machine), not done waiting.
const FENCE_HELD_US: u64 = 30_000;
/// A wait that has lasted this long (µs) is dropped: the thread went on to something else that yields, and a thread that
/// asked a fence for its address for another reason is not made to wait on it.
const FENCE_MAX_US: u64 = 200_000;
/// How long before the last pass of a wait began (µs) the set that ended it may have been made.
const SET_SLACK_US: u64 = 100;
/// What one awake look lasts at most (µs): the value is read about every 0.2 µs and the clock after each eight.
const FENCE_SLICE_US: u64 = 6;
/// The longest one blocked pass lasts (ms): for a value written without a wake of its address.
const FENCE_BLOCK_MS: u32 = 1;

/// The µs of looking awake that a text of `VICTORY_FENCE_WAIT` means (0: off; `1`: [`FENCE_SPIN_US`]).
fn spin_of(text: Option<&str>) -> u64 {
    match text.map(str::trim).and_then(|t| t.parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(1) => FENCE_SPIN_US,
        Some(n) => n,
    }
}

/// `VICTORY_FENCE_WAIT` now (µs of looking awake before blocking; 0 off). May change while the title runs (`VICTORY_AB`).
fn fence_wait_us() -> u64 {
    crate::ab::live_value!("VICTORY_FENCE_WAIT", u64, spin_of)
}

/// Whether the imports are bound (so the title's `Sleep` comes here and `gpu_address` has a thread to tell).
static BOUND: AtomicBool = AtomicBool::new(false);

/// What a thread knows of the fence wait it is in, if it is: the fence's cell, when the wait began (the title asked the
/// fence for its address), when its last `Sleep(0)` ended, how many it made, the value last seen and when that was set.
#[derive(Clone, Copy)]
struct Mark {
    cell: Option<&'static crate::fence::Cell>,
    began_us: u64,
    last_us: u64,
    passes: u32,
    seen: u64,
    /// When the last pass began (`last_us` is when it ended).
    start_us: u64,
}

impl Mark {
    const NONE: Mark = Mark {
        cell: None,
        began_us: 0,
        last_us: 0,
        passes: 0,
        seen: 0,
        start_us: 0,
    };
}

thread_local! {
    static MARK: Cell<Mark> = const { Cell::new(Mark::NONE) };
}

/// Waits that made at least one `Sleep(0)`, the time they took (from the title's ask for the address to the end of their
/// last pass), how long after the wait began our `fence::set` was (that is the wait that is ours), how long after the set
/// the last pass ended (what the title takes to notice), and the time spent blocked; then by the type of queue that
/// signals the fence (direct, bundle, compute, copy, and 4: no signal seen), the first three of those.
static FW_ALL: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static FW_BY: [[AtomicU64; 3]; 5] = [const { [const { AtomicU64::new(0) }; 3] }; 5];
const FW_EPISODES: usize = 0;
const FW_WAIT: usize = 1;
const FW_LATE: usize = 2;
const FW_NOTICE: usize = 3;
const FW_BLOCKED: usize = 4;
/// The time from the title's signal to our set, of the sets the waits ended with.
const FW_QUEUED: usize = 5;

/// The title asks `cell`'s fence for its GPU address: a wait for its value begins (and the one this thread was in is over).
pub(crate) fn fence_wait_begins(cell: &'static crate::fence::Cell) {
    // (The fence is one the title looks at now: the STUCK dump names it, and `VICTORY_FENCE_PRIO` has what its signal stands
    // behind go first.)
    crate::fence::poll_begins(cell);
    if crate::queue::fence_prio() {
        crate::queue::prio_scan();
    }
    if !BOUND.load(Relaxed) {
        return;
    }
    let now = micros();
    MARK.with(|m| {
        book(m.get());
        m.set(Mark {
            cell: Some(cell),
            began_us: now,
            last_us: now,
            passes: 0,
            seen: cell.value.load(Acquire),
            start_us: now,
        });
    });
}

/// A wait that made `Sleep(0)` calls is over: what it cost and how much of it was ours.
fn book(m: Mark) {
    let Some(cell) = m.cell else { return };
    if m.passes == 0 {
        return;
    }
    let wait = m.last_us.saturating_sub(m.began_us);
    // The set that ended the wait is the first one after its last pass began (a little before: the set may come between
    // the title's read and the pass); one before the wait began was not what it waited for.
    let set = cell.first_set_from(m.start_us.saturating_sub(SET_SLACK_US).max(m.began_us));
    let (late, notice, queued) = match set {
        Some((t, call)) => (
            t - m.began_us,
            m.last_us.saturating_sub(t),
            // How long our set took from the signal the title handed us, and so how much of it was behind the title's
            // own work before the wait began.
            call.map_or(0, |c| t.saturating_sub(c)),
        ),
        None => (0, 0, 0),
    };
    let by = (cell.signaller.load(Relaxed) as usize)
        .saturating_sub(1)
        .min(4);
    FW_ALL[FW_EPISODES].fetch_add(1, Relaxed);
    FW_ALL[FW_WAIT].fetch_add(wait, Relaxed);
    FW_ALL[FW_LATE].fetch_add(late, Relaxed);
    FW_ALL[FW_NOTICE].fetch_add(notice, Relaxed);
    FW_ALL[FW_QUEUED].fetch_add(queued, Relaxed);
    FW_BY[by][0].fetch_add(1, Relaxed);
    FW_BY[by][1].fetch_add(wait, Relaxed);
    FW_BY[by][2].fetch_add(late, Relaxed);
}

/// A `Sleep(0)`: whether it belongs to a fence wait and was answered here, so that no yield is to be made. A call of a
/// thread that is not in a wait, or of one whose wait is over, returns false at once and is the title's yield as before.
fn fence_yield() -> bool {
    if !BOUND.load(Relaxed) {
        return false;
    }
    fence_yield_with(fence_wait_us())
}

/// [`fence_yield`] with `VICTORY_FENCE_WAIT` as `spin` says (0: only counts the pass).
fn fence_yield_with(spin: u64) -> bool {
    let mut m = MARK.with(Cell::get);
    let Some(cell) = m.cell else { return false };
    let now = micros();
    // A pass that comes later than the gap after the last one still belongs to the wait when the title only counts them
    // (`spin` 0): a thread that is ready for a processor on a busy machine loses its place for a quantum in the middle of a
    // wait, and the waits were ended there (DX-1: 114 passes of 39,000 a frame were booked to waits, and the waits it
    // booked took 1.7 ms of the 36 ms a frame the thread spent in `Sleep(0)`).
    let gap = now.saturating_sub(m.last_us);
    let held = spin == 0 && gap <= FENCE_HELD_US;
    if (gap > FENCE_GAP_US && !held) || now.saturating_sub(m.began_us) > FENCE_MAX_US {
        // Not the next pass of that wait (or a wait that goes on for ever): it is over, and this yield is something else.
        book(m);
        MARK.with(|x| x.set(Mark::NONE));
        return false;
    }
    count(C::FenceYield);
    m.passes = m.passes.saturating_add(1);
    m.start_us = now;
    let answered = spin > 0 && fence_pass(cell, &mut m, now, spin);
    if !answered {
        m.last_us = now;
    }
    MARK.with(|x| x.set(m));
    answered
}

/// One pass of a wait that is being eased: looks at the value awake while the wait is young, blocks on it after. Always
/// true (the pass is answered), and leaves in `m` what the title was told.
fn fence_pass(cell: &'static crate::fence::Cell, m: &mut Mark, now: u64, spin: u64) -> bool {
    let seen = cell.value.load(Acquire);
    if seen != m.seen {
        // It moved since the last look: nothing to wait for here, the title reads it again at once.
        count(C::FenceMoved);
        m.seen = seen;
        m.last_us = micros();
        return true;
    }
    if now.saturating_sub(m.began_us) < spin {
        count(C::FenceSpun);
        let mut at = now;
        while at < now + FENCE_SLICE_US && cell.value.load(Acquire) == seen {
            for _ in 0..8 {
                std::hint::spin_loop();
            }
            at = micros();
        }
        m.seen = cell.value.load(Acquire);
        if m.seen != seen {}
        m.last_us = micros();
        return true;
    }
    // Blocked on the value's address until a set wakes it; the compare is the value seen, so one that moved since the
    // look above returns at once. (What the call leaves in the thread's last error is the title's to read.)
    let error = crate::titlestat::last_error();
    let at = (&raw const cell.value) as usize;
    let began = crate::crit::wait_begin(FENCE_BLOCK_MS, at);
    // SAFETY: the cell is never freed; the comparand is a local of 8 bytes.
    let woken = crate::titlestat::timed(crate::titlestat::W::Yield, || unsafe {
        windows_sys::Win32::System::Threading::WaitOnAddress(
            at as *const c_void,
            (&raw const seen).cast(),
            8,
            FENCE_BLOCK_MS,
        ) != 0
    });
    crate::crit::wait_end(began, crate::crit::WAIT_ADDR, at);
    crate::titlestat::set_last_error(error);
    count(if woken {
        C::FenceWoken
    } else {
        C::FenceTimeout
    });
    let after = micros();
    FW_ALL[FW_BLOCKED].fetch_add(after.saturating_sub(now), Relaxed);
    m.seen = cell.value.load(Acquire);
    m.last_us = after;
    true
}

fn stat_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_STAT").is_some_and(|v| v == "1"))
}

/// A yield: `real` as the title asked, or, in a streak that went on, a sleep of a millisecond.
fn yielded(count_as: C, real: impl FnOnce()) {
    count(count_as);
    // The `Sleep(0)` of a fence wait (`VICTORY_FENCE_WAIT`): answered by looking at, or waiting for, the value.
    if count_as == C::Sleep0 {
        // (A pass of the wait loop: the fence stays marked, and with `VICTORY_FENCE_PRIO` the line is looked at every few ms.)
        if crate::fence::poll_pass(crate::queue::fence_prio()) {
            crate::queue::prio_scan();
        }
        if fence_yield() {
            return;
        }
    }
    // (`VICTORY_TITLE_OWN`: the time of a yield is the processor given away: the thread is ready and not running.)
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Yield);
    if eases() {
        let (streak, sleeps) = next_yield(STREAK.with(Cell::get), micros());
        STREAK.with(|s| s.set(streak));
        if sleeps {
            count(C::Eased);
            // SAFETY: a plain call.
            crate::titlestat::timed(crate::titlestat::W::Sleep, || unsafe {
                windows_sys::Win32::System::Threading::Sleep(1)
            });
            STREAK.with(|s| {
                s.set(Streak {
                    count: 0,
                    last_us: micros(),
                })
            });
            return;
        }
    }
    crate::titlestat::timed(crate::titlestat::W::Yield, real);
}

macro_rules! real {
    ($index:expr, $type:ty) => {
        // SAFETY: the function of that name as the host has it, noted by `import` before the title ran.
        unsafe { std::mem::transmute::<usize, $type>(REAL[$index].load(Relaxed)) }
    };
}

/// The host's own functions, by the order of [`NAMES_WRAPPED`].
static REAL: [AtomicUsize; 24] = [const { AtomicUsize::new(0) }; 24];

const NAMES_WRAPPED: [&str; 24] = [
    "Sleep",
    "SleepEx",
    "SwitchToThread",
    "WaitForSingleObject",
    "WaitForSingleObjectEx",
    "WaitForMultipleObjects",
    "SetEvent",
    "ReleaseSemaphore",
    "WaitOnAddress",
    "WakeByAddressSingle",
    "WakeByAddressAll",
    "SleepConditionVariableSRW",
    "SleepConditionVariableCS",
    "WakeConditionVariable",
    "WakeAllConditionVariable",
    "WaitForMultipleObjectsEx",
    // The objects the title makes and the other ways it wakes (for the trace: `VICTORY_CRIT`).
    "CreateEventW",
    "CreateEventExW",
    "CreateSemaphoreW",
    "CreateSemaphoreExW",
    "PulseEvent",
    "SignalObjectAndWait",
    "NtSetEvent",
    "NtReleaseSemaphore",
];

unsafe extern "system" fn sleep(ms: u32) {
    let real = real!(0, unsafe extern "system" fn(u32));
    if ms == 0 {
        yielded(C::Sleep0, || unsafe { real(0) });
    } else {
        count(C::SleepN);
        let began = crate::crit::wait_begin(ms, 0);
        // SAFETY: the caller's own call.
        crate::titlestat::timed(crate::titlestat::W::Sleep, || unsafe { real(ms) });
        crate::crit::wait_end(began, crate::crit::WAIT_SLEEP, ms as usize);
    }
}

unsafe extern "system" fn sleep_ex(ms: u32, alertable: i32) -> u32 {
    let real = real!(1, unsafe extern "system" fn(u32, i32) -> u32);
    if ms == 0 && alertable == 0 {
        let mut result = 0;
        yielded(C::Sleep0, || result = unsafe { real(0, 0) });
        result
    } else {
        count(if ms == 0 { C::Sleep0 } else { C::SleepN });
        let began = crate::crit::wait_begin(ms, 0);
        let kind = if ms == 0 {
            crate::titlestat::W::Yield
        } else {
            crate::titlestat::W::Sleep
        };
        // SAFETY: the caller's own call.
        let result = crate::titlestat::timed(kind, || unsafe { real(ms, alertable) });
        crate::crit::wait_end(began, crate::crit::WAIT_SLEEP, ms as usize);
        result
    }
}

unsafe extern "system" fn switch_to_thread() -> i32 {
    let real = real!(2, unsafe extern "system" fn() -> i32);
    let mut result = 1;
    yielded(C::Switch, || result = unsafe { real() });
    result
}

unsafe extern "system" fn wait_single(object: Handle, ms: u32) -> u32 {
    count(if ms == 0 { C::Poll } else { C::Wait });
    let began = crate::crit::wait_begin(ms, object as usize);
    let real = real!(3, unsafe extern "system" fn(Handle, u32) -> u32);
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe {
        real(object, ms)
    });
    crate::crit::wait_end(began, crate::crit::WAIT_OBJ, object as usize);
    result
}

unsafe extern "system" fn wait_single_ex(object: Handle, ms: u32, alertable: i32) -> u32 {
    count(if ms == 0 { C::Poll } else { C::Wait });
    let began = crate::crit::wait_begin(ms, object as usize);
    let real = real!(4, unsafe extern "system" fn(Handle, u32, i32) -> u32);
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe {
        real(object, ms, alertable)
    });
    crate::crit::wait_end(began, crate::crit::WAIT_OBJ, object as usize);
    result
}

unsafe extern "system" fn wait_many(n: u32, objects: *const Handle, all: i32, ms: u32) -> u32 {
    count(C::WaitMany);
    // SAFETY: the caller passes `n` handles; read only to say what the present thread waits on.
    let first = if crate::crit::on() && n > 0 && !objects.is_null() {
        unsafe { *objects as usize }
    } else {
        0
    };
    let began = crate::crit::wait_begin(ms, first);
    if began != 0 {
        crate::crit::wait_more(objects.cast(), n);
    }
    let real = real!(
        5,
        unsafe extern "system" fn(u32, *const Handle, i32, u32) -> u32
    );
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe {
        real(n, objects, all, ms)
    });
    if began != 0 {
        crate::crit::wait_more_end(objects.cast(), n);
    }
    crate::crit::wait_end(began, crate::crit::WAIT_OBJ, first);
    result
}

unsafe extern "system" fn wait_many_ex(
    n: u32,
    objects: *const Handle,
    all: i32,
    ms: u32,
    alertable: i32,
) -> u32 {
    count(C::WaitMany);
    // SAFETY: the caller passes `n` handles; read only to say what the present thread waits on.
    let first = if crate::crit::on() && n > 0 && !objects.is_null() {
        unsafe { *objects as usize }
    } else {
        0
    };
    let began = crate::crit::wait_begin(ms, first);
    if began != 0 {
        crate::crit::wait_more(objects.cast(), n);
    }
    let real = real!(
        15,
        unsafe extern "system" fn(u32, *const Handle, i32, u32, i32) -> u32
    );
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe {
        real(n, objects, all, ms, alertable)
    });
    if began != 0 {
        crate::crit::wait_more_end(objects.cast(), n);
    }
    crate::crit::wait_end(began, crate::crit::WAIT_OBJ, first);
    result
}

unsafe extern "system" fn set_event(object: Handle) -> i32 {
    count(C::SetEvent);
    crate::crit::title_set(object as usize);
    crate::crit::woke(object as usize, WAKE_SET_EVENT, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(6, unsafe extern "system" fn(Handle) -> i32)(object) }
}

unsafe extern "system" fn release_semaphore(object: Handle, n: i32, before: *mut i32) -> i32 {
    count(C::Semaphore);
    crate::crit::woke(object as usize, WAKE_SEMAPHORE, n.max(0) as u64);
    // SAFETY: the caller's own call.
    unsafe { real!(7, unsafe extern "system" fn(Handle, i32, *mut i32) -> i32)(object, n, before) }
}

unsafe extern "system" fn wait_on_address(
    at: Handle,
    compare: Handle,
    size: usize,
    ms: u32,
) -> i32 {
    count(C::WaitAddress);
    let began = crate::crit::wait_begin(ms, at as usize);
    let real = real!(
        8,
        unsafe extern "system" fn(Handle, Handle, usize, u32) -> i32
    );
    let result = blocking(crate::titlestat::W::Address, ms, || unsafe {
        real(at, compare, size, ms)
    });
    crate::crit::wait_end(began, crate::crit::WAIT_ADDR, at as usize);
    result
}

unsafe extern "system" fn wake_single(at: Handle) {
    count(C::WakeAddress);
    crate::crit::woke(at as usize, WAKE_ADDRESS_ONE, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(9, unsafe extern "system" fn(Handle))(at) }
}

unsafe extern "system" fn wake_all(at: Handle) {
    count(C::WakeAddress);
    crate::crit::woke(at as usize, WAKE_ADDRESS_ALL, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(10, unsafe extern "system" fn(Handle))(at) }
}

unsafe extern "system" fn cond_wait_srw(at: Handle, lock: Handle, ms: u32, flags: u32) -> i32 {
    count(C::CondWait);
    let began = crate::crit::wait_begin(ms, at as usize);
    let real = real!(
        11,
        unsafe extern "system" fn(Handle, Handle, u32, u32) -> i32
    );
    let result = blocking(crate::titlestat::W::Cond, ms, || unsafe {
        real(at, lock, ms, flags)
    });
    crate::crit::wait_end(began, crate::crit::WAIT_COND, at as usize);
    result
}

unsafe extern "system" fn cond_wait_cs(at: Handle, lock: Handle, ms: u32) -> i32 {
    count(C::CondWait);
    let began = crate::crit::wait_begin(ms, at as usize);
    let real = real!(12, unsafe extern "system" fn(Handle, Handle, u32) -> i32);
    let result = blocking(crate::titlestat::W::Cond, ms, || unsafe {
        real(at, lock, ms)
    });
    crate::crit::wait_end(began, crate::crit::WAIT_COND, at as usize);
    result
}

unsafe extern "system" fn cond_wake(at: Handle) {
    count(C::CondWake);
    crate::crit::woke(at as usize, WAKE_COND_ONE, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(13, unsafe extern "system" fn(Handle))(at) }
}

unsafe extern "system" fn cond_wake_all(at: Handle) {
    count(C::CondWake);
    crate::crit::woke(at as usize, WAKE_COND_ALL, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(14, unsafe extern "system" fn(Handle))(at) }
}

const WAKE_SET_EVENT: u64 = 0;
const WAKE_SEMAPHORE: u64 = 1;
const WAKE_PULSE: u64 = 2;
const WAKE_ADDRESS_ONE: u64 = 3;
const WAKE_ADDRESS_ALL: u64 = 4;
const WAKE_COND_ONE: u64 = 5;
const WAKE_COND_ALL: u64 = 6;
const WAKE_NT: u64 = 7;

unsafe extern "system" fn create_event_w(
    attributes: *const c_void,
    manual: i32,
    initial: i32,
    name: *const u16,
) -> Handle {
    // SAFETY: the caller's own call.
    let handle = unsafe {
        real!(
            16,
            unsafe extern "system" fn(*const c_void, i32, i32, *const u16) -> Handle
        )(attributes, manual, initial, name)
    };
    crate::crit::made(handle as usize, 0, manual as u32, initial as u32);
    handle
}

unsafe extern "system" fn create_event_ex_w(
    attributes: *const c_void,
    name: *const u16,
    flags: u32,
    access: u32,
) -> Handle {
    // SAFETY: the caller's own call.
    let handle = unsafe {
        real!(
            17,
            unsafe extern "system" fn(*const c_void, *const u16, u32, u32) -> Handle
        )(attributes, name, flags, access)
    };
    crate::crit::made(handle as usize, 2, flags, access);
    handle
}

unsafe extern "system" fn create_semaphore_w(
    attributes: *const c_void,
    initial: i32,
    maximum: i32,
    name: *const u16,
) -> Handle {
    // SAFETY: the caller's own call.
    let handle = unsafe {
        real!(
            18,
            unsafe extern "system" fn(*const c_void, i32, i32, *const u16) -> Handle
        )(attributes, initial, maximum, name)
    };
    crate::crit::made(handle as usize, 1, initial as u32, maximum as u32);
    handle
}

unsafe extern "system" fn create_semaphore_ex_w(
    attributes: *const c_void,
    initial: i32,
    maximum: i32,
    name: *const u16,
    flags: u32,
    access: u32,
) -> Handle {
    // SAFETY: the caller's own call.
    let handle = unsafe {
        real!(
            19,
            unsafe extern "system" fn(*const c_void, i32, i32, *const u16, u32, u32) -> Handle
        )(attributes, initial, maximum, name, flags, access)
    };
    crate::crit::made(handle as usize, 3, initial as u32, maximum as u32);
    handle
}

unsafe extern "system" fn pulse_event(object: Handle) -> i32 {
    count(C::SetEvent);
    crate::crit::woke(object as usize, WAKE_PULSE, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(20, unsafe extern "system" fn(Handle) -> i32)(object) }
}

unsafe extern "system" fn signal_and_wait(
    signal: Handle,
    object: Handle,
    ms: u32,
    alertable: i32,
) -> u32 {
    count(C::Wait);
    crate::crit::woke(signal as usize, WAKE_PULSE, 1);
    let began = crate::crit::wait_begin(ms, object as usize);
    let real = real!(
        21,
        unsafe extern "system" fn(Handle, Handle, u32, i32) -> u32
    );
    // SAFETY: the caller's own call.
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe {
        real(signal, object, ms, alertable)
    });
    crate::crit::wait_end(began, crate::crit::WAIT_OBJ, object as usize);
    result
}

unsafe extern "system" fn nt_set_event(object: Handle, previous: *mut i32) -> i32 {
    count(C::SetEvent);
    crate::crit::woke(object as usize, WAKE_NT, 0);
    // SAFETY: the caller's own call.
    unsafe { real!(22, unsafe extern "system" fn(Handle, *mut i32) -> i32)(object, previous) }
}

unsafe extern "system" fn nt_release_semaphore(
    object: Handle,
    release: i32,
    previous: *mut i32,
) -> i32 {
    count(C::Semaphore);
    crate::crit::woke(object as usize, WAKE_NT, release.max(0) as u64);
    // SAFETY: the caller's own call.
    unsafe {
        real!(23, unsafe extern "system" fn(Handle, i32, *mut i32) -> i32)(
            object, release, previous,
        )
    }
}

/// A call that may block: a poll (a timeout of 0) is counted, any other is timed, by `VICTORY_TITLE_STATS`.
fn blocking<R>(kind: crate::titlestat::W, ms: u32, call: impl FnOnce() -> R) -> R {
    if ms == 0 {
        crate::titlestat::polled();
        call()
    } else {
        crate::titlestat::timed(kind, call)
    }
}

fn wrapper(index: usize) -> usize {
    match index {
        0 => sleep as *const () as usize,
        1 => sleep_ex as *const () as usize,
        2 => switch_to_thread as *const () as usize,
        3 => wait_single as *const () as usize,
        4 => wait_single_ex as *const () as usize,
        5 => wait_many as *const () as usize,
        6 => set_event as *const () as usize,
        7 => release_semaphore as *const () as usize,
        8 => wait_on_address as *const () as usize,
        9 => wake_single as *const () as usize,
        10 => wake_all as *const () as usize,
        11 => cond_wait_srw as *const () as usize,
        12 => cond_wait_cs as *const () as usize,
        13 => cond_wake as *const () as usize,
        14 => cond_wake_all as *const () as usize,
        15 => wait_many_ex as *const () as usize,
        16 => create_event_w as *const () as usize,
        17 => create_event_ex_w as *const () as usize,
        18 => create_semaphore_w as *const () as usize,
        19 => create_semaphore_ex_w as *const () as usize,
        20 => pulse_event as *const () as usize,
        21 => signal_and_wait as *const () as usize,
        22 => nt_set_event as *const () as usize,
        23 => nt_release_semaphore as *const () as usize,
        _ => 0,
    }
}

/// A title thread was in one of our memory imports for `ns` (`site`: 0 map pages, 1 unmap, 2 scatter, 3 alias map, 4 virtual
/// alloc, 5 virtual free; `pages` how many): an event of the trace (`VICTORY_CRIT`) when it was long. The place the thread
/// spent in our code and not the title's, for the chain of waits.
pub fn title_call(site: u64, ns: u64, pages: u64) {
    crate::crit::ours(site, ns, pages);
}

/// The families of our code a title thread can be booked in for `VICTORY_TITLE_OWN` (perf/title6), for the host crate: the
/// title's memory imports, its file reads, its audio calls.
pub const OWN_MEM: u8 = 2;
pub const OWN_FILE: u8 = 8;
pub const OWN_AUDIO: u8 = 9;

/// The thread is in one of our families until this drops: its time is booked to it, and taken from what it interrupted. One
/// load of a flag when `VICTORY_TITLE_OWN` is off.
pub struct OwnScope(#[allow(dead_code)] crate::crit::own::Scope);

/// Enters a family of [`OWN_MEM`], [`OWN_FILE`], [`OWN_AUDIO`].
pub fn own_scope(family: u8) -> OwnScope {
    OwnScope(crate::crit::own::scope(crate::crit::own::Cat::from_u8(family)))
}

/// Whether an import is one of the calls that wait, wake or make what they work on (said once each, with the trace on).
fn is_sync_name(name: &str) -> bool {
    [
        "Wait",
        "Release",
        "Signal",
        "Pulse",
        "Wake",
        "Event",
        "Semaphore",
        "Mutex",
        "Timer",
        "Condition",
        "Sleep",
        "Yield",
        "Alert",
        "Apc",
        "Queue",
    ]
    .iter()
    .any(|word| name.contains(word))
}

/// What the title's import of `name`, which the host has at `address`, is bound to: the address itself, or our wrapper.
pub fn import(name: &str, address: usize) -> usize {
    if !wanted() {
        return address;
    }
    BOUND.store(true, Relaxed);
    if crate::crit::on() && is_sync_name(name) {
        tracing::info!(
            "title import {name} bound (VICTORY_CRIT: the calls the title can wait and wake with)"
        );
    }
    let Some(index) = NAMES_WRAPPED.iter().position(|n| *n == name) else {
        return address;
    };
    // The first address the host gave is the function; another import of the same name (from another DLL of the
    // same API set) gets the same wrapper.
    let _ = REAL[index].compare_exchange(0, address, Relaxed, Relaxed);
    wrapper(index)
}

/// Writes what the counts say since the last line, if `VICTORY_SYNC_STAT=1`: a second of each call.
pub(crate) fn line() {
    if !stat_on() {
        fence_line();
        return;
    }
    static LAST: std::sync::Mutex<Option<(std::time::Instant, [u64; NAMES.len()])>> =
        std::sync::Mutex::new(None);
    let now: [u64; NAMES.len()] = std::array::from_fn(|i| COUNTS[i].0.load(Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let at = std::time::Instant::now();
    if let Some((then, was)) = last.replace((at, now)) {
        let wall = at.duration_since(then).as_secs_f64().max(1e-9);
        tracing::info!("{}", text(&now, &was, wall));
    }
    drop(last);
    fence_line();
}

/// What the fence waits counted, at a moment: the totals, by queue type, and the frames presented (0 if not counted).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Waits {
    all: [u64; 6],
    by: [[u64; 3]; 5],
    frames: u64,
}

fn waits_now() -> Waits {
    #[cfg(feature = "diagnostics")]
    let frames = crate::queue::presented();
    #[cfg(not(feature = "diagnostics"))]
    let frames = 0;
    Waits {
        all: std::array::from_fn(|i| FW_ALL[i].load(Relaxed)),
        by: std::array::from_fn(|t| std::array::from_fn(|i| FW_BY[t][i].load(Relaxed))),
        frames,
    }
}

/// The census of the title's fence waits since the last line (with the sync counters, `VICTORY_SYNC_STAT=1`, or when
/// `VICTORY_FENCE_WAIT` is named).
fn fence_line() {
    static LAST: std::sync::Mutex<Option<(std::time::Instant, Waits)>> =
        std::sync::Mutex::new(None);
    let named = fence_wait_us() > 0
        || (BOUND.load(Relaxed) && FW_ALL[FW_EPISODES].load(Relaxed) > 0)
        || crate::host::fence_early_named();
    if !stat_on() && !named {
        return;
    }
    let now = waits_now();
    let at = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((then, was)) = last.replace((at, now)) {
        let wall = at.duration_since(then).as_secs_f64().max(1e-9);
        if let Some(line) = fence_text(&now, &was, wall, fence_wait_us()) {
            tracing::info!("{line}");
        }
        let (sets, sum, longest) = crate::fence::latency_take();
        let frames = now.frames.saturating_sub(was.frames) as f64;
        if let Some(line) = latency_text(
            sets,
            sum,
            longest,
            if frames > 0.0 { frames } else { wall },
            frames > 0.0,
        ) {
            tracing::info!("{line}");
        }
        if let Some(line) = told_text(
            &crate::fence::told_take(),
            if frames > 0.0 { frames } else { wall },
            frames > 0.0,
            crate::host::fence_early_mode(),
        ) {
            tracing::info!("{line}");
        }
    }
}

/// What the lane part of a row of [`crate::fence::told_take`] was, in mean ms a signal: the lane idle (at lists not translated
/// yet, at a fence or a memory value, with nothing in the line) and the rest, the lane in its own phases (or not at the
/// line: a signal can be handed to us while the lane is between two looks).
fn lane_split(r: &[u64; 9]) -> String {
    let ms = |us: u64| us as f64 / r[0].max(1) as f64 / 1000.0;
    let idle = r[6] + r[7] + r[8];
    format!(
        "{:.1} ms = idle {:.1} (lists not translated {:.1}, fence or memory value {:.1}, nothing in the line {:.1}) + in phases {:.1}",
        ms(r[1]),
        ms(idle),
        ms(r[6]),
        ms(r[7]),
        ms(r[8]),
        ms(r[1].saturating_sub(idle))
    )
}

/// The line of the signals that went behind flights (`VICTORY_FENCE_EARLY`, [`crate::fence::told`]): by the type of the
/// queue that signals, how many a frame, the time from the title's signal to our set and its parts (our lane, the thread
/// that lands busy with earlier flights, the card not done, the signal's own landing) and the flights that stood behind it
/// in its landing. `None` when none went. `mode` is the switch now (it may flip in the A/B between lines).
fn told_text(rows: &[[u64; 9]; 5], per: f64, frames: bool, mode: u8) -> Option<String> {
    let types = ["direct", "bundle", "compute", "copy", "unknown"];
    let ms = |us: u64, n: u64| us as f64 / n as f64 / 1000.0;
    let parts: Vec<String> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r[0] > 0)
        .map(|(t, r)| {
            format!(
                "{} {:.2} signals, {:.1} ms = lane {:.1} + thread busy {:.1} + card {:.1} + landing {:.1}, {:.2} flights behind it in its landing; the lane part {}",
                types[t],
                r[0] as f64 / per,
                ms(r[1] + r[2] + r[3] + r[4], r[0]),
                ms(r[1], r[0]),
                ms(r[2], r[0]),
                ms(r[3], r[0]),
                ms(r[4], r[0]),
                r[5] as f64 / r[0] as f64,
                lane_split(r)
            )
        })
        .collect();
    if parts.is_empty() {
        return None;
    }
    Some(format!(
        "the signals that went behind flights, a {} (VICTORY_FENCE_EARLY={mode}; mean ms from the title's signal to our set, by the queue that signals: the title's call to the line, the line while the thread that lands was busy with earlier flights, the line while the card had not run the flights before it, its own landing): {}",
        if frames { "frame" } else { "second" },
        parts.join("; ")
    ))
}

/// The line of the fence sets themselves: how long after the title handed us each signal we set the fence, whether or not
/// the title waited for it. `per` is the frames (`frames`) or the seconds the sets were counted over.
fn latency_text(sets: u64, sum_us: u64, longest_us: u64, per: f64, frames: bool) -> Option<String> {
    if sets == 0 {
        return None;
    }
    Some(format!(
        "our fence sets, a {}: {:.1} sets, {:.1} ms from the title's signal to our set on average, {:.1} ms at most (the signal a queue or the fence is handed, to `fence::set`: our lane, the card and the landing; what a title thread waits for in a fence wait is this less what the title did before it began to wait)",
        if frames { "frame" } else { "second" },
        sets as f64 / per,
        sum_us as f64 / sets as f64 / 1000.0,
        longest_us as f64 / 1000.0
    ))
}

/// The line of [`fence_line`]: `None` when no wait ended since the last (the title makes none).
fn fence_text(now: &Waits, was: &Waits, wall: f64, spin: u64) -> Option<String> {
    let d = |a: u64, b: u64| a.saturating_sub(b) as f64;
    let episodes = d(now.all[FW_EPISODES], was.all[FW_EPISODES]);
    if episodes <= 0.0 {
        return None;
    }
    let frames = d(now.frames, was.frames);
    // A frame when the frames are counted (diagnostics), else a second.
    let (per, unit) = if frames > 0.0 {
        (frames, "frame")
    } else {
        (wall, "second")
    };
    let ms = |us: f64| us / 1000.0 / per;
    let types = ["direct", "bundle", "compute", "copy", "unknown"];
    let by: Vec<String> = (0..5)
        .filter(|&t| now.by[t][0] > was.by[t][0])
        .map(|t| {
            let n = d(now.by[t][0], was.by[t][0]);
            format!(
                "{} {:.2} waits, {:.1} ms, ours {:.1} ms (mean {:.0} us, {:.0} us)",
                types[t],
                n / per,
                ms(d(now.by[t][1], was.by[t][1])),
                ms(d(now.by[t][2], was.by[t][2])),
                d(now.by[t][1], was.by[t][1]) / n,
                d(now.by[t][2], was.by[t][2]) / n
            )
        })
        .collect();
    Some(format!(
        "the title's fence waits, a {unit} (the title asks a fence for its address, then calls Sleep(0); VICTORY_FENCE_WAIT={spin}): {:.2} waits took {:.1} ms, our set came {:.1} ms after they began (and {:.1} ms on average after the title's signal), and the title took {:.2} ms to notice it; {:.1} ms of them blocked on the value; by the queue that signals: {}",
        episodes / per,
        ms(d(now.all[FW_WAIT], was.all[FW_WAIT])),
        ms(d(now.all[FW_LATE], was.all[FW_LATE])),
        d(now.all[FW_QUEUED], was.all[FW_QUEUED]) / episodes / 1000.0,
        ms(d(now.all[FW_NOTICE], was.all[FW_NOTICE])),
        ms(d(now.all[FW_BLOCKED], was.all[FW_BLOCKED])),
        by.join("; ")
    ))
}

/// The line: the calls of the title's threads, a second.
fn text(now: &[u64; NAMES.len()], was: &[u64; NAMES.len()], wall: f64) -> String {
    let parts: Vec<String> = NAMES
        .iter()
        .zip(now.iter().zip(was))
        .filter(|(_, (n, w))| n > w)
        .map(|(name, (n, w))| format!("{name} {:.0}", (n - w) as f64 / wall))
        .collect();
    format!(
        "the title's waits and wakes, calls a second over {wall:.1} s (VICTORY_SYNC_STAT; a poll is a wait with a timeout of 0): {}",
        if parts.is_empty() {
            "none".into()
        } else {
            parts.join(", ")
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that yields again and again within the gap lets [`FREE_YIELDS`] through and sleeps the next, after
    /// which it starts again; one that pauses between its yields never sleeps.
    #[test]
    fn a_yield_loop_sleeps_after_its_free_yields_and_a_slow_one_never_does() {
        let mut s = Streak::default();
        let mut t = 1_000u64;
        for i in 1..=FREE_YIELDS {
            let (next, sleeps) = next_yield(s, t);
            assert!(!sleeps, "yield {i}");
            assert_eq!(next.count, i);
            s = next;
            t += 3;
        }
        let (next, sleeps) = next_yield(s, t);
        assert!(sleeps);
        assert_eq!(next.count, 0, "a sleep ends the streak");
        // The next yield, right after the sleep, is the first of a new streak.
        let (after, sleeps) = next_yield(next, t + 1_100);
        assert!(!sleeps);
        assert_eq!(after.count, 1);
        // Yields more than the gap apart are all first ones.
        let mut s = Streak::default();
        let mut t = 0;
        for _ in 0..500 {
            t += STREAK_GAP_US + 1;
            let (next, sleeps) = next_yield(s, t);
            assert!(!sleeps);
            assert_eq!(next.count, 1);
            s = next;
        }
        // Right at the gap still counts as the same streak.
        let (a, _) = next_yield(Streak::default(), 10);
        let (b, _) = next_yield(a, 10 + STREAK_GAP_US);
        assert_eq!(b.count, 2);
    }

    #[test]
    fn the_names_and_the_functions_wrapped_agree_and_the_line_says_a_second_of_each() {
        assert!((0..NAMES_WRAPPED.len()).all(|i| wrapper(i) != 0));
        assert_eq!(wrapper(NAMES_WRAPPED.len()), 0);
        let mut now = [0u64; NAMES.len()];
        let was = [0u64; NAMES.len()];
        now[C::Sleep0 as usize] = 5_000;
        now[C::SetEvent as usize] = 20;
        let t = text(&now, &was, 2.0);
        assert!(
            t.contains("Sleep(0) 2500") && t.contains("SetEvent 10") && !t.contains("Poll"),
            "{t}"
        );
        assert!(text(&was, &was, 1.0).ends_with("none"));
    }

    /// Bound as the title's imports, `Sleep` and `SetEvent` go through and keep their meaning.
    #[test]
    fn a_bound_import_calls_the_real_function_and_counts_it() {
        use windows_sys::Win32::System::Threading::{
            CreateEventW, SetEvent, Sleep, WaitForSingleObject,
        };
        // SAFETY: plain calls on an event made here.
        unsafe {
            REAL[0].store(Sleep as *const () as usize, Relaxed);
            REAL[3].store(WaitForSingleObject as *const () as usize, Relaxed);
            REAL[6].store(SetEvent as *const () as usize, Relaxed);
            let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            let before: Vec<u64> = COUNTS.iter().map(|c| c.0.load(Relaxed)).collect();
            assert_eq!(set_event(event), 1);
            assert_eq!(wait_single(event, 0), 0, "a set event is signalled");
            assert_eq!(wait_single(event, 5), 0);
            sleep(2);
            sleep(0);
            let after: Vec<u64> = COUNTS.iter().map(|c| c.0.load(Relaxed)).collect();
            let grew = |c: C| after[c as usize] - before[c as usize];
            assert!(
                grew(C::SetEvent) >= 1
                    && grew(C::Poll) >= 1
                    && grew(C::Wait) >= 1
                    && grew(C::SleepN) >= 1
                    && grew(C::Sleep0) >= 1
            );
            windows_sys::Win32::Foundation::CloseHandle(event);
        }
    }

    fn a_cell(signaller: u32) -> &'static crate::fence::Cell {
        Box::leak(Box::new(crate::fence::Cell::new(0, signaller)))
    }

    fn grew(before: &[u64], c: C) -> u64 {
        COUNTS[c as usize].0.load(Relaxed) - before[c as usize]
    }

    fn counts() -> Vec<u64> {
        COUNTS.iter().map(|c| c.0.load(Relaxed)).collect()
    }

    /// `VICTORY_FENCE_WAIT`: nothing, 0 and what is not a number are off, 1 is the default, any other number is the us.
    #[test]
    fn the_switch_reads_off_default_and_a_number() {
        assert_eq!(spin_of(None), 0);
        assert_eq!(spin_of(Some("0")), 0);
        assert_eq!(spin_of(Some("")), 0);
        assert_eq!(spin_of(Some("soon")), 0);
        assert_eq!(spin_of(Some("1")), FENCE_SPIN_US);
        assert_eq!(spin_of(Some(" 120 ")), 120);
    }

    /// What one round of the fence-wait test saw: after which call the thread's last error was not the title's.
    struct Round {
        took: std::time::Duration,
        passes: u32,
        begun_again: u32,
        yields: u64,
        blocked: u64,
        /// (the call it came after, the value got), the first few; the error is put back to 1234 after each.
        lost: Vec<(&'static str, u32)>,
    }

    /// The thread's last error is not `1234` (the title's): notes where, and puts it back so the next call is looked at.
    fn keeps_1234(lost: &mut Vec<(&'static str, u32)>, after: &'static str) {
        let got = crate::titlestat::last_error();
        if got != 1234 {
            if lost.len() < 16 {
                lost.push((after, got));
            }
            crate::titlestat::set_last_error(1234);
        }
    }

    fn blocks_so_far() -> u64 {
        COUNTS[C::FenceWoken as usize].0.load(Relaxed)
            + COUNTS[C::FenceTimeout as usize].0.load(Relaxed)
    }

    /// One wait of the fence test: a thread that begins a wait and yields (40 us of look, then it blocks) until a set
    /// `set_ms` later ends it. The thread's last error (the title's, 1234) is looked at after EACH call, so that what
    /// changes it is told by name.
    fn a_fence_wait_round(set_ms: u64) -> Round {
        use windows_sys::Win32::System::Threading::WakeByAddressAll;
        BOUND.store(true, Relaxed);
        let cell = a_cell(0);
        let before = counts();
        fence_wait_begins(cell);
        let at = (&raw const cell.value) as usize;
        let setter = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(set_ms));
            cell.stamp(micros().max(1));
            cell.value.store(5, std::sync::atomic::Ordering::Release);
            // SAFETY: the cell is never freed.
            unsafe { WakeByAddressAll(at as *const c_void) };
        });
        let mut lost = Vec::new();
        // SAFETY: a plain store in this thread.
        unsafe { windows_sys::Win32::Foundation::SetLastError(1234) };
        let began = std::time::Instant::now();
        let (mut passes, mut begun_again) = (0u32, 0u32);
        while cell.value.load(Acquire) < 5 && began.elapsed() < std::time::Duration::from_secs(20) {
            let (spun, blocked) = (
                COUNTS[C::FenceSpun as usize].0.load(Relaxed),
                blocks_so_far(),
            );
            let answered = fence_yield_with(40);
            let got = crate::titlestat::last_error();
            if got != 1234 {
                // The kind of pass, from the counters (nothing else of this thread's has run since the call).
                let kind = if !answered {
                    "a pass too slow (not ours)"
                } else if blocks_so_far() > blocked {
                    "a pass that blocked"
                } else if COUNTS[C::FenceSpun as usize].0.load(Relaxed) > spun {
                    "a pass that spun"
                } else {
                    "a pass that saw the value move"
                };
                if lost.len() < 16 {
                    lost.push((kind, got));
                }
                crate::titlestat::set_last_error(1234);
            }
            if answered {
                passes += 1;
            } else {
                // A pass this thread was too slow to make (a busy runner) ends the wait: it is the title's own yield, and
                // the wait begins again.
                begun_again += 1;
                fence_wait_begins(cell);
                keeps_1234(&mut lost, "fence_wait_begins");
                std::thread::sleep(std::time::Duration::from_millis(1));
                // `std`'s sleep is the test's own call and not the shim's, and it leaves the last error at 0 (a CI probe
                // of 2026-11-30: lost after each of ~2,800 such sleeps on loaded runners, after none of the ~140,000
                // fence passes), so the title's error is put back for what is looked at next.
                crate::titlestat::set_last_error(1234);
            }
        }
        let took = began.elapsed();
        setter.join().unwrap();
        Round {
            took,
            passes,
            begun_again,
            yields: grew(&before, C::FenceYield),
            blocked: grew(&before, C::FenceWoken) + grew(&before, C::FenceTimeout),
            lost,
        }
    }

    /// A thread that asked a fence for its address and then yields looks at the value awake for the spin and then
    /// blocks on it: a wait of 60 ms is a few passes and not tens of thousands, the set ends it, and what the title
    /// reads in its last error is left alone.
    #[test]
    fn a_fence_wait_looks_awake_then_blocks_and_the_set_ends_it() {
        let r = a_fence_wait_round(60);
        assert!(
            r.took >= std::time::Duration::from_millis(60),
            "{:?}",
            r.took
        );
        // Unblocked, 60 ms is tens of thousands of passes (a pass of the title's loop is a few us).
        assert!(r.passes < 5_000, "{} passes", r.passes);
        assert!(r.yields >= 1 || r.begun_again > 0);
        assert!(
            r.blocked >= 1 || r.begun_again > 0,
            "it blocked at least once"
        );
        assert!(
            r.lost.is_empty(),
            "the title's last error is its own, lost after: {:?}",
            r.lost
        );
    }

    /// A value that moved since the last look is not waited for: the pass returns at once, so no set is missed between
    /// the title's read and ours.
    #[test]
    fn a_value_that_moved_is_not_waited_for() {
        BOUND.store(true, Relaxed);
        let cell = a_cell(0);
        let before = counts();
        // (A thread that is slow between the begin and the pass, on a busy runner, has lost the wait: it begins again.)
        let moved = (0..50).any(|_| {
            fence_wait_begins(cell);
            cell.value.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            let began = std::time::Instant::now();
            fence_yield_with(1) && began.elapsed() < std::time::Duration::from_millis(5)
        });
        assert!(moved);
        assert!(grew(&before, C::FenceMoved) >= 1);
        // Seen now: the next pass is one of the wait (looking awake inside the spin).
        let spun = (0..50).any(|_| {
            fence_wait_begins(cell);
            fence_yield_with(1_000_000)
        });
        assert!(spun);
        assert!(grew(&before, C::FenceSpun) >= 1);
    }

    /// Off (0), or a `Sleep(0)` that is not the next pass of a wait (the gap), or of a thread that asked no fence: the
    /// title's own yield, counted and left alone.
    #[test]
    fn a_yield_that_is_not_a_fence_wait_is_the_titles_own() {
        BOUND.store(true, Relaxed);
        let cell = a_cell(0);
        fence_wait_begins(cell);
        assert!(!fence_yield_with(0), "off: only counted");
        std::thread::sleep(std::time::Duration::from_micros(FENCE_GAP_US + 3_000));
        assert!(
            !fence_yield_with(40),
            "the wait is over: the next yield is something else"
        );
        assert!(!fence_yield_with(40), "and the thread is in no wait now");
        // A thread that never asked.
        std::thread::spawn(|| assert!(!fence_yield_with(40)))
            .join()
            .unwrap();
    }

    /// A pass that comes after more than the gap is still a pass of its wait when the passes are only counted (a thread
    /// that is ready for a processor loses its place for a quantum in the middle of a wait), not when the wait is eased.
    /// On a clock of the test's own: the gap is exact, whatever a busy runner does with a sleep (it took more than the 30
    /// ms the pass is held for, which ended the wait, in a run beside 16 busy processes).
    #[test]
    fn a_pass_after_a_longer_gap_is_still_the_wait_when_the_passes_are_only_counted() {
        BOUND.store(true, Relaxed);
        let cell = a_cell(0);
        FAKE_US.with(|c| c.set(Some(1_000_000)));
        fence_wait_begins(cell);
        assert!(!fence_yield_with(0));
        FAKE_US.with(|c| c.set(Some(1_000_000 + FENCE_GAP_US + 3_000)));
        assert!(
            !fence_yield_with(0),
            "counted, and the yield is the title's"
        );
        let mark = MARK.with(Cell::get);
        assert!(mark.cell.is_some(), "the wait goes on");
        assert_eq!(mark.passes, 2);
        // The same gap with the wait eased is not a pass of it; a gap past the hold is not one either when only counted.
        FAKE_US.with(|c| c.set(Some(1_000_000 + 2 * (FENCE_GAP_US + 3_000))));
        assert!(!fence_yield_with(40));
        assert!(MARK.with(|m| m.get().cell.is_none()), "eased: over");
        fence_wait_begins(cell);
        assert!(!fence_yield_with(0));
        FAKE_US.with(|c| c.set(Some(1_000_000 + 2 * (FENCE_GAP_US + 3_000) + FENCE_HELD_US + 1)));
        assert!(!fence_yield_with(0));
        assert!(
            MARK.with(|m| m.get().cell.is_none()),
            "a gap past the hold: over"
        );
        FAKE_US.with(|c| c.set(None));
    }

    /// A wait that has gone on for [`FENCE_MAX_US`] is not one: the thread's yields are its own again.
    #[test]
    fn a_wait_that_never_ends_is_dropped() {
        BOUND.store(true, Relaxed);
        let cell = a_cell(0);
        // (The clock starts with the first use: a test run early has to wait for it to be past the limit.)
        while micros() < FENCE_MAX_US + 60_000 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let now = micros();
        MARK.with(|m| {
            m.set(Mark {
                cell: Some(cell),
                began_us: now - (FENCE_MAX_US + 50_000),
                last_us: now,
                passes: 3,
                seen: 0,
                start_us: now,
            })
        });
        // (A busy runner may take more than the gap to get here: the answer is the same.)
        assert!(!fence_yield_with(40));
        assert!(MARK.with(|m| m.get().cell.is_none()));
    }

    /// A wait that is over books what it took, how long after its beginning the set came and how long after the set the
    /// title noticed, under the type of the queue that signals the fence.
    #[test]
    fn a_wait_that_is_over_books_its_time_and_what_was_ours() {
        // Type 2 (a compute queue's fence, stored plus one): nothing else here books under it.
        let cell = a_cell(3);
        let all = |i: usize| FW_ALL[i].load(Relaxed);
        let (e, w, l, n) = (all(FW_EPISODES), all(FW_WAIT), all(FW_LATE), all(FW_NOTICE));
        let by = |i: usize| FW_BY[2][i].load(Relaxed);
        let (be, bw, bl) = (by(0), by(1), by(2));
        // The signal reached us at 400 and was answered at 1000.
        cell.call(400, 7);
        assert_eq!(cell.stamp(1_000), Some(600));
        let q = all(FW_QUEUED);
        book(Mark {
            cell: Some(cell),
            began_us: 100,
            last_us: 1_100,
            passes: 5,
            seen: 4,
            start_us: 1_050,
        });
        assert_eq!((by(0) - be, by(1) - bw, by(2) - bl), (1, 1_000, 900));
        assert!(
            all(FW_EPISODES) > e
                && all(FW_WAIT) >= w + 1_000
                && all(FW_LATE) >= l + 900
                && all(FW_NOTICE) >= n + 100
                && all(FW_QUEUED) >= q + 600
        );
        // A set before the wait began (here 1 ms before it) was not what it waited for; a wait with no pass is not a wait.
        book(Mark {
            cell: Some(cell),
            began_us: 5_000,
            last_us: 6_000,
            passes: 2,
            seen: 4,
            start_us: 5_900,
        });
        assert_eq!((by(0) - be, by(1) - bw, by(2) - bl), (2, 2_000, 900));
        book(Mark {
            cell: Some(cell),
            began_us: 5_000,
            last_us: 6_000,
            passes: 0,
            seen: 4,
            start_us: 0,
        });
        assert_eq!(by(0) - be, 2);
    }

    #[test]
    fn the_fence_line_says_waits_and_what_was_ours_a_frame() {
        let mut now = Waits::default();
        let was = Waits::default();
        assert_eq!(fence_text(&now, &was, 5.0, 0), None, "no wait, no line");
        now.all[FW_EPISODES] = 20;
        now.all[FW_WAIT] = 400_000;
        now.all[FW_LATE] = 300_000;
        now.all[FW_NOTICE] = 2_000;
        now.all[FW_QUEUED] = 600_000;
        now.all[FW_BLOCKED] = 350_000;
        now.by[0] = [20, 400_000, 300_000];
        now.frames = 10;
        let line = fence_text(&now, &was, 5.0, 40).expect("a line");
        assert!(
            line.contains("a frame")
                && line.contains("2.00 waits took 40.0 ms")
                && line.contains("30.0 ms after")
                && line.contains("(and 30.0 ms on average after the title's signal)"),
            "{line}"
        );
        assert!(
            line.contains("direct 2.00 waits, 40.0 ms, ours 30.0 ms")
                && line.contains("VICTORY_FENCE_WAIT=40"),
            "{line}"
        );
        // Without frames counted it is a second.
        now.frames = 0;
        assert!(
            fence_text(&now, &was, 5.0, 0)
                .expect("a line")
                .contains("a second")
        );
        // The sets themselves.
        assert_eq!(latency_text(0, 0, 0, 1.0, true), None);
        let line = latency_text(20, 600_000, 90_000, 10.0, true).expect("a line");
        assert!(
            line.contains("a frame: 2.0 sets")
                && line.contains("30.0 ms from the title's signal")
                && line.contains("90.0 ms at most"),
            "{line}"
        );
    }

    /// The line of the signals behind flights names the queue type, the parts of the mean latency (they add up) and the flights
    /// that stood behind it, and says nothing when none went.
    #[test]
    fn the_line_of_the_signals_behind_flights_gives_the_parts_by_queue() {
        let none = [[0u64; 9]; 5];
        assert_eq!(told_text(&none, 10.0, true, 1), None);
        let mut rows = none;
        // Direct: 40 signals in 10 frames, with sums (µs) of lane 40 ms, busy 80 ms, card 120 ms, landing 160 ms, 80 behind.
        rows[0] = [40, 40_000, 80_000, 120_000, 160_000, 80, 0, 0, 0];
        // Copy: 10 signals, 5 ms in all, all of it the lane.
        rows[3] = [10, 50_000, 0, 0, 0, 0, 0, 0, 0];
        let line = told_text(&rows, 10.0, true, 2).expect("a line");
        assert!(
            line.contains("VICTORY_FENCE_EARLY=2")
                && line.contains("a frame")
                && line.contains("direct 4.00 signals, 10.0 ms = lane 1.0 + thread busy 2.0 + card 3.0 + landing 4.0, 2.00 flights behind it")
                && line.contains("copy 1.00 signals, 5.0 ms = lane 5.0 + thread busy 0.0 + card 0.0 + landing 0.0, 0.00 flights behind it")
                && !line.contains("compute"),
            "{line}"
        );
    }

    /// The lane part of the compute signals is said as idle, by kind, and the rest: the lane in its own phases (PRIOFENCE1).
    #[test]
    fn the_lane_part_of_a_signal_is_split_into_idle_by_kind_and_the_phases() {
        let mut rows = [[0u64; 9]; 5];
        // Compute: 2 signals, lane 4 s in all, of which the lane was idle 1.5 s at lists and 0.5 s at a value.
        rows[2] = [2, 4_000_000, 20_000, 10_000, 4_000, 2, 1_500_000, 500_000, 0];
        let line = told_text(&rows, 1.0, true, 3).expect("a line");
        assert!(
            line.contains(
                "the lane part 2000.0 ms = idle 1000.0 (lists not translated 750.0, fence or memory value 250.0, nothing in the line 0.0) + in phases 1000.0"
            ),
            "{line}"
        );
        // Idle that is more than the lane part (the clocks are two threads') leaves no negative phases.
        rows[2][6] = 9_000_000;
        let line = told_text(&rows, 1.0, true, 3).expect("a line");
        assert!(line.contains("+ in phases 0.0"), "{line}");
    }
}

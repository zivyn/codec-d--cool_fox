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

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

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

fn micros() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

thread_local! {
    static STREAK: Cell<Streak> = const { Cell::new(Streak { count: 0, last_us: 0 }) };
}

#[repr(align(64))]
struct Counter(AtomicU64);

/// What is counted.
#[derive(Clone, Copy)]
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
}

const NAMES: [&str; 13] = [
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
    if crate::ab::bit("VICTORY_YIELD_EASE").is_some() {
        return true;
    }
    env("VICTORY_SYNC_STAT") || env("VICTORY_YIELD_EASE") || crate::crit::on() || crate::titlestat::on()
}

fn stat_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_STAT").is_some_and(|v| v == "1"))
}

/// A yield: `real` as the title asked, or, in a streak that went on, a sleep of a millisecond.
fn yielded(count_as: C, real: impl FnOnce()) {
    count(count_as);
    // (`VICTORY_TITLE_OWN`: the time of a yield is the processor given away: the thread is ready and not running.)
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Yield);
    if eases() {
        let (streak, sleeps) = next_yield(STREAK.with(Cell::get), micros());
        STREAK.with(|s| s.set(streak));
        if sleeps {
            count(C::Eased);
            // SAFETY: a plain call.
            crate::titlestat::timed(crate::titlestat::W::Sleep, || unsafe { windows_sys::Win32::System::Threading::Sleep(1) });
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
        let kind = if ms == 0 { crate::titlestat::W::Yield } else { crate::titlestat::W::Sleep };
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
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe { real(object, ms) });
    crate::crit::wait_end(began, crate::crit::WAIT_OBJ, object as usize);
    result
}

unsafe extern "system" fn wait_single_ex(object: Handle, ms: u32, alertable: i32) -> u32 {
    count(if ms == 0 { C::Poll } else { C::Wait });
    let began = crate::crit::wait_begin(ms, object as usize);
    let real = real!(4, unsafe extern "system" fn(Handle, u32, i32) -> u32);
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe { real(object, ms, alertable) });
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
    let real = real!(5, unsafe extern "system" fn(u32, *const Handle, i32, u32) -> u32);
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe { real(n, objects, all, ms) });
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
    let real = real!(15, unsafe extern "system" fn(u32, *const Handle, i32, u32, i32) -> u32);
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe { real(n, objects, all, ms, alertable) });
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
    let real = real!(8, unsafe extern "system" fn(Handle, Handle, usize, u32) -> i32);
    let result = blocking(crate::titlestat::W::Address, ms, || unsafe { real(at, compare, size, ms) });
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
    let real = real!(11, unsafe extern "system" fn(Handle, Handle, u32, u32) -> i32);
    let result = blocking(crate::titlestat::W::Cond, ms, || unsafe { real(at, lock, ms, flags) });
    crate::crit::wait_end(began, crate::crit::WAIT_COND, at as usize);
    result
}

unsafe extern "system" fn cond_wait_cs(at: Handle, lock: Handle, ms: u32) -> i32 {
    count(C::CondWait);
    let began = crate::crit::wait_begin(ms, at as usize);
    let real = real!(12, unsafe extern "system" fn(Handle, Handle, u32) -> i32);
    let result = blocking(crate::titlestat::W::Cond, ms, || unsafe { real(at, lock, ms) });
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
    let real = real!(21, unsafe extern "system" fn(Handle, Handle, u32, i32) -> u32);
    // SAFETY: the caller's own call.
    let result = blocking(crate::titlestat::W::Object, ms, || unsafe { real(signal, object, ms, alertable) });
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
}

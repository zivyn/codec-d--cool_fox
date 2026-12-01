//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// What a fence keeps where the title reads it: the value, at the fence's GPU address, and the little the title's wait
/// loops are told of ([`crate::syncshim`]'s fence waits). It lives on cache lines of its own and is never freed (128
/// bytes a fence): a thread that is still looking at the value of a fence the title has just released looks at memory
/// that is there, as the title itself may. A released fence's cell goes to a pool ([`Pool`]) and is given to a new fence
/// only after a quarantine long enough for such a late reader to be gone, so a title that makes fences all the time does
/// not grow the heap by 128 bytes each.
#[repr(C, align(64))]
pub(crate) struct Cell {
    /// Titles read it straight from memory, at the fence's GPU address.
    pub(crate) value: AtomicU64,
    /// The last four sets by [`set`] and the last four signals handed to us (the title's `Signal`, on a queue or on the fence),
    /// round and round: the number of the event in the high 24 bits, the time (µs, `syncshim::micros`) in the low 40, 0 for
    /// none yet. The first set answers the first signal, and so on.
    sets: [AtomicU64; 4],
    calls: [AtomicU64; 4],
    /// The value of each of the last four signals handed to us, in the places of `calls` (the signal that goes behind
    /// flights finds its own time by its value: a fence's values only go up).
    call_values: [AtomicU64; 4],
    nsets: AtomicU32,
    ncalls: AtomicU32,
    /// The type of the queue that last signalled it, plus one (0: none yet).
    pub(crate) signaller: AtomicU32,
    /// When a title thread last looked at the value in a wait (the pool's clock, ms, plus one: 0 is never): the title asked
    /// for the address, or was in the `Sleep(0)` of the wait that follows it (`VICTORY_FENCE_PRIO`, the STUCK dump).
    polled: AtomicU32,
}

const TIME_BITS: u32 = 40;
const TIME_MASK: u64 = (1 << TIME_BITS) - 1;

fn pack(n: u32, us: u64) -> u64 {
    (u64::from(n & 0xff_ffff) << TIME_BITS) | (us & TIME_MASK)
}

impl Cell {
    /// Makes it the cell of a new fence with `value`, as [`Cell::new`] made it (no fence uses the cell now).
    fn reuse(&self, value: u64) {
        for a in self.sets.iter().chain(&self.calls).chain(&self.call_values) {
            a.store(0, Ordering::Relaxed);
        }
        self.nsets.store(0, Ordering::Relaxed);
        self.ncalls.store(0, Ordering::Relaxed);
        self.signaller.store(0, Ordering::Relaxed);
        self.polled.store(0, Ordering::Relaxed);
        self.value.store(value, Ordering::Release);
    }

    pub(crate) const fn new(value: u64, signaller: u32) -> Cell {
        Cell {
            value: AtomicU64::new(value),
            sets: [const { AtomicU64::new(0) }; 4],
            calls: [const { AtomicU64::new(0) }; 4],
            call_values: [const { AtomicU64::new(0) }; 4],
            nsets: AtomicU32::new(0),
            ncalls: AtomicU32::new(0),
            signaller: AtomicU32::new(signaller),
            polled: AtomicU32::new(0),
        }
    }

    /// A title thread looks at the value in a wait, at `ms` (a pool clock reading, [`poll_ms`]).
    pub(crate) fn poll(&self, ms: u32) {
        if self.polled.load(Ordering::Relaxed) != ms {
            self.polled.store(ms, Ordering::Relaxed);
        }
    }

    /// Whether a title thread looked at the value in the last `window` ms before `now` (a [`poll_ms`] reading).
    pub(crate) fn polled_within(&self, now: u32, window: u32) -> bool {
        let at = self.polled.load(Ordering::Relaxed);
        at != 0 && now.saturating_sub(at) <= window
    }

    /// The last value handed to us in a signal (the newest of the last four), if any.
    pub(crate) fn last_signal(&self) -> Option<u64> {
        (0..4)
            .filter(|&i| self.calls[i].load(Ordering::Relaxed) != 0)
            .map(|i| self.call_values[i].load(Ordering::Relaxed))
            .max()
    }

    /// When the last set was made (µs on the shim's clock), if there was one.
    pub(crate) fn last_set_at(&self) -> Option<u64> {
        self.sets
            .iter()
            .map(|s| s.load(Ordering::Relaxed))
            .filter(|&e| e != 0)
            .map(|e| e & TIME_MASK)
            .max()
    }

    /// The title hands us a signal of `value` at `us` (`us` is not 0).
    pub(crate) fn call(&self, us: u64, value: u64) {
        let n = self.ncalls.fetch_add(1, Ordering::Relaxed);
        self.call_values[n as usize % 4].store(value, Ordering::Relaxed);
        self.calls[n as usize % 4].store(pack(n, us), Ordering::Relaxed);
    }

    /// When the title handed us the signal of `value`, if it is one of the last four (the newest, if a value came twice).
    pub(crate) fn call_time_of(&self, value: u64) -> Option<u64> {
        (0..4)
            .filter_map(|i| {
                let c = self.calls[i].load(Ordering::Relaxed);
                (c != 0 && self.call_values[i].load(Ordering::Relaxed) == value).then_some(c)
            })
            .max_by_key(|c| c >> TIME_BITS)
            .map(|c| c & TIME_MASK)
    }

    /// Notes a set at `us` (not 0), before the value is stored, so that a thread that sees the value finds the time of the
    /// set that made it; the sets come one at a time (the caller holds the fence's lock). The time from the signal that it
    /// answers to now, if that is known.
    pub(crate) fn stamp(&self, us: u64) -> Option<u64> {
        let n = self.nsets.fetch_add(1, Ordering::Relaxed);
        self.sets[n as usize % 4].store(pack(n, us), Ordering::Relaxed);
        self.call_of(n).map(|at| us.saturating_sub(at))
    }

    /// When the signal that set number `n` answers was handed to us, if it is still there and is the right one.
    fn call_of(&self, n: u32) -> Option<u64> {
        let c = self.calls[n as usize % 4].load(Ordering::Relaxed);
        (c != 0 && c >> TIME_BITS == u64::from(n & 0xff_ffff)).then_some(c & TIME_MASK)
    }

    /// The first of the last four sets that was made at or after `from` (µs): when, and when the signal it answers was
    /// handed to us, if that is known.
    pub(crate) fn first_set_from(&self, from: u64) -> Option<(u64, Option<u64>)> {
        let (n, at) = self
            .sets
            .iter()
            .map(|s| s.load(Ordering::Relaxed))
            .filter(|&e| e != 0 && e & TIME_MASK >= from)
            .map(|e| ((e >> TIME_BITS) as u32, e & TIME_MASK))
            .min_by_key(|&(_, at)| at)?;
        Some((at, self.call_of(n)))
    }
}

/// The signals answered since the last look, the time from each (a signal handed to us) to its set, and the longest.
static LATENCY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The sets since the last call, the sum of their latencies (µs: the title's signal to our set) and the longest.
pub(crate) fn latency_take() -> (u64, u64, u64) {
    let n = LATENCY[0].swap(0, Ordering::Relaxed);
    (
        n,
        LATENCY[1].swap(0, Ordering::Relaxed),
        LATENCY[2].swap(0, Ordering::Relaxed),
    )
}

/// How long a released fence's cell waits before a new fence may have it (µs): the title polls the address of a fence it
/// has just released for a few frames at most; this is minutes of them.
const QUARANTINE_US: u64 = 30_000_000;

/// The cells of released fences, oldest first, each with the time (µs) it was released, and the counts for the log line.
#[derive(Default)]
struct Pool {
    retired: std::collections::VecDeque<(u64, &'static Cell)>,
    /// Cells allocated, cells given to a new fence again.
    made: u64,
    reused: u64,
}

impl Pool {
    /// A cell with `initial` for a fence made at `now` (µs): the oldest retired one if it has been out of use for the
    /// quarantine, a new one otherwise.
    fn take(&mut self, now: u64, initial: u64) -> &'static Cell {
        if let Some(&(at, cell)) = self.retired.front()
            && now.saturating_sub(at) >= QUARANTINE_US
        {
            self.retired.pop_front();
            self.reused += 1;
            cell.reuse(initial);
            return cell;
        }
        self.made += 1;
        Box::leak(Box::new(Cell::new(initial, 0)))
    }

    /// The fence is released at `now` (µs): its cell waits for a new one.
    fn give_back(&mut self, now: u64, cell: &'static Cell) {
        self.retired.push_back((now, cell));
    }
}

static POOL: Mutex<Pool> = Mutex::new(Pool {
    retired: std::collections::VecDeque::new(),
    made: 0,
    reused: 0,
});

/// Microseconds since the first fence work (the pool's clock, which exists on every platform).
fn pool_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

fn pool_cell(initial: u64) -> &'static Cell {
    let now = pool_clock();
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let cell = pool.take(now, initial);
    // (A line when the cells made pass 64, 128, 256 and so on: a title that leaks them shows here, at the log's own pace.)
    if pool.made >= 64 && pool.made.is_power_of_two() && pool.reused < pool.made {
        tracing::info!(
            "fence cells (128 bytes each, kept for late readers of a fence's address): {} made, {} reused, {} released and in quarantine",
            pool.made,
            pool.reused,
            pool.retired.len()
        );
    }
    cell
}

// ---- Which fence a title thread looks at ---------------------------------------------------------------------------------

/// The pool clock in ms, plus one (never 0): what [`Cell::poll`] keeps.
pub(crate) fn poll_ms() -> u32 {
    (pool_clock() / 1000) as u32 + 1
}

/// How long after its last pass a fence still counts as one a title thread waits for now (ms): a wait that is going on makes a
/// pass every few µs, so this is a little more than a thread's quantum on a busy machine, not the memory of last frame's wait.
pub(crate) const POLL_WINDOW_MS: u32 = 50;
/// A wait is one that is going on when it has lasted this long (µs): the title asks for a fence's address at every wait it
/// begins, and most are over in a few passes.
const WAIT_MIN_US: u64 = 2_000;
/// A thread that polls a fence and makes no pass for this long (µs) is not in the wait any more.
const POLL_GAP_US: u64 = 250_000;
/// How often (µs) the spinning thread has the line looked at while its wait goes on (`VICTORY_FENCE_PRIO`).
const SCAN_US: u64 = 2_000;
/// How often (µs) a spinning thread says it is still there (its cell's stamp, the table of pollers).
const STAMP_US: u64 = 1_000;

/// The last time any fence was looked at (a [`poll_ms`] reading; 0: never), so that the lane need not look at the fences
/// when no title thread waits for one.
static LAST_POLL_MS: AtomicU32 = AtomicU32::new(0);

/// The [`poll_ms`] reading of the last pass of a wait that has lasted [`WAIT_MIN_US`] (0: none yet).
pub(crate) fn last_poll_ms() -> u32 {
    LAST_POLL_MS.load(Ordering::Relaxed)
}

/// Whether a title thread was in a wait that has lasted [`WAIT_MIN_US`] in the last [`POLL_WINDOW_MS`].
pub(crate) fn polling_active() -> bool {
    let at = LAST_POLL_MS.load(Ordering::Relaxed);
    at != 0 && poll_ms().saturating_sub(at) <= POLL_WINDOW_MS
}

/// Whether the signal of `value` on `fence` is one a title thread may wait for now: a thread has waited on the fence for at
/// least [`WAIT_MIN_US`] and made a pass in the last [`POLL_WINDOW_MS`] (`now`: a [`poll_ms`] reading), and its value is not
/// there yet. (Which value the title waits for is not known to us: the line marks only the oldest signal above the value.)
pub(crate) fn polled_pending(fence: This, value: u64, now: u32) -> bool {
    if fence.is_null() {
        return false;
    }
    let cell = self::fence(fence).cell;
    cell.polled_within(now, POLL_WINDOW_MS) && cell.value.load(Ordering::Acquire) < value
}

/// The cell of `fence` (never freed).
pub(crate) fn cell_of(fence: This) -> &'static Cell {
    self::fence(fence).cell
}

/// The threads that were seen waiting, the last few: the thread, the fence's cell, when the wait began and when its last
/// pass was (µs of the pool clock; 0: never).
struct Poller {
    tid: AtomicU32,
    cell: AtomicUsize,
    began_us: AtomicU64,
    last_us: AtomicU64,
}

const POLLERS: usize = 16;
static POLLER: [Poller; POLLERS] = [const {
    Poller { tid: AtomicU32::new(0), cell: AtomicUsize::new(0), began_us: AtomicU64::new(0), last_us: AtomicU64::new(0) }
}; POLLERS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

/// What a thread knows of the wait it polls in.
#[derive(Clone, Copy)]
struct Pass {
    cell: Option<&'static Cell>,
    slot: usize,
    /// When the wait began, the last pass, the last time the line was asked to look, the last time the stamps were written (µs).
    began_us: u64,
    last_us: u64,
    scanned_us: u64,
    stamped_us: u64,
}

impl Pass {
    const NONE: Pass = Pass { cell: None, slot: 0, began_us: 0, last_us: 0, scanned_us: 0, stamped_us: 0 };
}

thread_local! {
    static PASS: std::cell::Cell<Pass> = const { std::cell::Cell::new(Pass::NONE) };
    static SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

fn thread_number() -> u32 {
    #[cfg(windows)]
    // SAFETY: a plain query.
    return unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    #[cfg(not(windows))]
    0
}

/// The calling thread begins a wait on `cell`'s fence (the title asked for its address). The fence is not marked yet: most
/// waits are over in a few passes; the passes ([`poll_pass`]) mark it once the wait has lasted [`WAIT_MIN_US`].
pub(crate) fn poll_begins(cell: &'static Cell) {
    let now = pool_clock();
    let slot = SLOT.with(|s| {
        if s.get() == usize::MAX {
            s.set(NEXT_SLOT.fetch_add(1, Ordering::Relaxed) % POLLERS);
        }
        s.get()
    });
    let p = &POLLER[slot];
    p.tid.store(thread_number(), Ordering::Relaxed);
    p.cell.store(std::ptr::from_ref(cell) as usize, Ordering::Relaxed);
    p.began_us.store(now, Ordering::Relaxed);
    p.last_us.store(now, Ordering::Relaxed);
    PASS.with(|c| c.set(Pass { cell: Some(cell), slot, began_us: now, last_us: now, scanned_us: now, stamped_us: 0 }));
}

/// The calling thread, if it is in a wait begun by [`poll_begins`], made a pass (the `Sleep(0)` of the title's wait loop).
/// Once the wait has lasted [`WAIT_MIN_US`] keeps the fence marked as waited for (a stamp a millisecond) and says, if `scan`,
/// whether the line is due to be looked at for what the wait stands behind (every [`SCAN_US`]).
pub(crate) fn poll_pass(scan: bool) -> bool {
    let mut p = PASS.with(std::cell::Cell::get);
    let Some(cell) = p.cell else { return false };
    let now = pool_clock();
    if now.saturating_sub(p.last_us) > POLL_GAP_US {
        PASS.with(|c| c.set(Pass::NONE));
        return false;
    }
    p.last_us = now;
    if now.saturating_sub(p.began_us) < WAIT_MIN_US {
        PASS.with(|c| c.set(p));
        return false;
    }
    if now.saturating_sub(p.stamped_us) >= STAMP_US {
        let ms = (now / 1000) as u32 + 1;
        cell.poll(ms);
        LAST_POLL_MS.store(ms, Ordering::Relaxed);
        POLLER[p.slot].last_us.store(now, Ordering::Relaxed);
        p.stamped_us = now;
    }
    let due = scan && now.saturating_sub(p.scanned_us) >= SCAN_US;
    if due {
        p.scanned_us = now;
    }
    PASS.with(|c| c.set(p));
    due
}

/// A wait that was seen, for the STUCK dump.
pub(crate) struct Polled {
    pub(crate) thread: u32,
    pub(crate) cell: &'static Cell,
    /// How long ago the wait began and how long ago its last pass was (µs).
    pub(crate) began_ago_us: u64,
    pub(crate) last_ago_us: u64,
}

/// The waits whose last pass was less than `within_us` ago, the longest-lasting first.
pub(crate) fn pollers(within_us: u64) -> Vec<Polled> {
    let now = pool_clock();
    let mut out: Vec<Polled> = POLLER
        .iter()
        .filter_map(|p| {
            let (cell, last) = (p.cell.load(Ordering::Relaxed), p.last_us.load(Ordering::Relaxed));
            if cell == 0 || last == 0 || now.saturating_sub(last) > within_us {
                return None;
            }
            // SAFETY: the address of a cell made by `Box::leak` and never freed.
            let cell: &'static Cell = unsafe { &*(cell as *const Cell) };
            Some(Polled {
                thread: p.tid.load(Ordering::Relaxed),
                cell,
                began_ago_us: now.saturating_sub(p.began_us.load(Ordering::Relaxed)),
                last_ago_us: now.saturating_sub(last),
            })
        })
        .collect();
    out.sort_by_key(|p| std::cmp::Reverse(p.began_ago_us));
    out
}

impl Cell {
    /// The cell as the STUCK dump says it: where the title reads it (the address the title's wait loop has in a register),
    /// the value, the last signal handed to us and the queue's type, and when the last set was.
    pub(crate) fn describe(&self) -> String {
        let now = now_us();
        let kind = self.signaller.load(Ordering::Relaxed);
        let types = ["direct", "bundle", "compute", "copy"];
        let last = self.last_signal().map_or("none".to_string(), |v| v.to_string());
        let set = self
            .last_set_at()
            .map_or("no set yet".to_string(), |at| format!("last set {} ms ago", now.saturating_sub(at) / 1000));
        format!(
            "fence at {:#x}: value {}, last signal handed to us {last} (queue type {}), {set}",
            (&raw const self.value) as usize,
            self.value.load(Ordering::Acquire),
            if kind == 0 { "unknown" } else { types.get(kind as usize - 1).copied().unwrap_or("other") },
        )
    }
}

#[repr(C)]
struct Fence {
    object: Object,
    cell: &'static Cell,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

impl Drop for Fence {
    fn drop(&mut self) {
        // (The cell is not freed: a thread may still look at the address. It is given again after the quarantine.)
        let now = pool_clock();
        POOL.lock().unwrap_or_else(|e| e.into_inner()).give_back(now, self.cell);
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        cell: pool_cell(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Fence);
    fence(this).cell.value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Fence);
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Fence);
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.cell.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            #[cfg(windows)]
            crate::crit::fence_set(event as usize, this as usize, value);
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        #[cfg(windows)]
        if crate::host::late() {
            drop(waiters);
            crate::queue::before_sync();
            crate::host::settle_for_fence();
            if fence.cell.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
            loop {
                let current = fence.cell.value.load(Ordering::Acquire);
                if current >= value {
                    return S_OK;
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let ms = (deadline - now).as_millis().min(10) as u32;
                // SAFETY: wait on the atomic u64 until woken by WakeByAddressAll or timeout.
                unsafe {
                    windows_sys::Win32::System::Threading::WaitOnAddress(
                        (&raw const fence.cell.value).cast(),
                        (&raw const current).cast(),
                        size_of::<u64>(),
                        ms.max(1),
                    );
                }
                crate::queue::release_held(false);
            }
            if fence.cell.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "blocking fence wait timed out");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    #[cfg(windows)]
    crate::crit::fence_ask(event as usize, this as usize, value);
    waiters.push((value, event as usize));
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    // (When, before the value: a thread that sees the value reads the time of the set that made it.)
    if let Some(us) = fence.cell.stamp(now_us()) {
        LATENCY[0].fetch_add(1, Ordering::Relaxed);
        LATENCY[1].fetch_add(us, Ordering::Relaxed);
        LATENCY[2].fetch_max(us, Ordering::Relaxed);
    }
    fence.cell.value.store(value, Ordering::Release);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            #[cfg(windows)]
            crate::crit::fence_set(event, this as usize, wanted);
            set_event(event);
        }
        !reached
    });
    drop(waiters);
    #[cfg(windows)]
    // SAFETY: wake any guest thread polling/blocking via WaitOnAddress on the fence's GPU VA.
    unsafe {
        windows_sys::Win32::System::Threading::WakeByAddressAll(
            (&raw const fence.cell.value).cast(),
        );
    }
}
/// The title's `Signal` on the fence itself: a signal handed to us, answered at once.
extern "system" fn signal_called(this: This, value: u64) -> HRESULT {
    fence(this).cell.call(now_us(), value);
    signal(this, value)
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Fence);
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses). The title's fence wait asks for it each time it starts
/// (`GetGpuAddress`, then it reads the value there with `monitorx`/`mwaitx` and `Sleep(0)`): that is where a wait
/// begins as far as this side can tell ([`crate::syncshim`] notes it for the `Sleep(0)` that follows).
extern "system" fn gpu_address(this: This) -> u64 {
    let cell = fence(this).cell;
    #[cfg(windows)]
    crate::syncshim::fence_wait_begins(cell);
    (&raw const cell.value) as u64
}

/// Microseconds on the clock the shim's waits use (0 where there is none).
fn now_us() -> u64 {
    #[cfg(windows)]
    {
        crate::syncshim::micros().max(1)
    }
    #[cfg(not(windows))]
    0
}

/// The type of the queue that signals `fence` (a list's own type: 0 direct, 2 compute, 3 copy), for the waits' census.
pub(crate) fn note_signaller(fence: This, queue_type: u32, value: u64) {
    if !fence.is_null() {
        let cell = self::fence(fence).cell;
        cell.signaller
            .store(queue_type.saturating_add(1), Ordering::Relaxed);
        // (The queue's `Signal` is a signal handed to us: its set comes when the flights before it have landed.)
        cell.call(now_us(), value);
    }
}

/// When the title handed us the signal of `value` on `fence`, and the type of the queue that signals it (a list's own
/// type: 0 direct, 2 compute, 3 copy; 4 if none was noted), for the census of the signals that go behind flights.
pub(crate) fn call_of(fence: This, value: u64) -> (Option<u64>, u32) {
    if fence.is_null() {
        return (None, 4);
    }
    let cell = self::fence(fence).cell;
    let kind = cell.signaller.load(Ordering::Relaxed);
    (
        cell.call_time_of(value),
        if kind == 0 { 4 } else { (kind - 1).min(4) },
    )
}

/// What the signals that went behind flights cost before our set, by the type of the queue (direct, bundle, compute, copy,
/// unknown), in microseconds, since the last line: how many, and the sums of the time from the title's call to the line
/// (our lane), in the line while the thread that lands was busy with earlier flights, in the line while the card had not
/// run the flights before it, in its own landing, and of flights behind it in the landing it was told in; and, of the lane's
/// idle time inside the lane part, at lists not translated yet, at a fence or a memory value, with nothing in the line (the
/// rest of the lane part is the lane in its own phases).
static TOLD: [[AtomicU64; 9]; 5] = [const { [const { AtomicU64::new(0) }; 9] }; 5];

/// A signal that went behind flights was set: its queue's type (`call_of`) and the parts of its latency.
pub(crate) fn told(kind: u32, lane: u64, busy: u64, card: u64, landing: u64, behind: u64, idle: [u64; 3]) {
    let row = &TOLD[(kind as usize).min(4)];
    for (cell, add) in row.iter().zip([1, lane, busy, card, landing, behind, idle[0], idle[1], idle[2]]) {
        cell.fetch_add(add, Ordering::Relaxed);
    }
}

/// [`told`]'s sums since the last call, by the type of queue.
pub(crate) fn told_take() -> [[u64; 9]; 5] {
    std::array::from_fn(|t| std::array::from_fn(|i| TOLD[t][i].swap(0, Ordering::Relaxed)))
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal_called as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A set stamps when it was made (the census of the title's fence waits reads it), the queue that signals is noted, and
    /// the value lives where the title is told (`GetGpuAddress`), on a cache line of its own that is never freed.
    #[test]
    fn a_set_is_stamped_and_the_signaller_noted_where_the_title_reads_the_value() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let cell = fence(f).cell;
        assert_eq!(
            (
                cell.first_set_from(0),
                cell.signaller.load(Ordering::Relaxed)
            ),
            (None, 0)
        );
        assert_eq!(std::mem::size_of::<Cell>(), 128);
        note_signaller(f, 2, 9);
        assert_eq!(cell.signaller.load(Ordering::Relaxed), 3);
        note_signaller(std::ptr::null(), 2, 9);
        set(f, 9);
        assert_eq!(cell.value.load(Ordering::Acquire), 9);
        #[cfg(windows)]
        {
            // The set answers the signal the queue handed us: both times are known, the signal first.
            let (at, call) = cell.first_set_from(1).expect("a set");
            assert!(call.is_some_and(|c| c <= at), "{call:?} {at}");
            assert!(latency_take().0 >= 1);
            // A set with no signal before it answers none.
            set(f, 10);
            assert_eq!(cell.call_of(1), None);
        }
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(f, 0x60)(f),
            (&raw const cell.value) as u64
        );
        assert_eq!(std::mem::align_of::<Cell>(), 64);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
        // (The cell outlives the fence.)
        assert!(cell.value.load(Ordering::Acquire) >= 9);
    }

    /// A fence the title begins a wait on is one it looks at for a second, and a signal above its value is one it waits for;
    /// the passes of the wait keep it so, and the table of waits says which thread waits for which cell.
    #[test]
    fn a_fence_the_title_waits_on_is_marked_and_its_signals_above_the_value_are_pending() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let cell = fence(f).cell;
        // Not looked at: nothing is pending, whatever the value.
        assert!(!polled_pending(f, 5, poll_ms()));
        assert!(!cell.polled_within(poll_ms(), POLL_WINDOW_MS));
        // A pass of a thread that is in no wait does nothing and asks for nothing.
        assert!(!poll_pass(true));
        poll_begins(cell);
        // A wait that has just begun is not marked: most are over in a few passes.
        assert!(!polled_pending(f, 5, poll_ms()));
        std::thread::sleep(std::time::Duration::from_millis(4));
        assert!(!poll_pass(false));
        assert!(polling_active());
        assert!(polled_pending(f, 5, poll_ms()));
        // Not above the value: not pending. Null fence: not pending.
        assert!(!polled_pending(f, 1, poll_ms()));
        assert!(!polled_pending(std::ptr::null(), 5, poll_ms()));
        // The look expires.
        assert!(!cell.polled_within(poll_ms() + POLL_WINDOW_MS + 2, POLL_WINDOW_MS));
        // A pass a few ms after the wait began asks for a look at the line, and only when asked to.
        std::thread::sleep(std::time::Duration::from_millis(4));
        assert!(!poll_pass(false));
        assert!(poll_pass(true));
        // The mark goes out a window after the last pass.
        assert!(!cell.polled_within(poll_ms() + POLL_WINDOW_MS + 2, POLL_WINDOW_MS));
        // The wait is seen in the table of waits, with its cell.
        let seen = pollers(10_000_000);
        assert!(seen.iter().any(|p| std::ptr::eq(p.cell, cell)));
        assert!(cell.describe().contains(&format!("{:#x}", (&raw const cell.value) as usize)));
        // Reached: no longer pending.
        set(f, 7);
        assert!(!polled_pending(f, 5, poll_ms()));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A thread that makes no pass for a while is out of its wait: its next `Sleep(0)` is no more a pass of it.
    #[test]
    fn a_thread_that_stops_passing_is_out_of_its_wait() {
        let handle = std::thread::spawn(|| {
            let mut f = std::ptr::null();
            assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
            poll_begins(fence(f).cell);
            std::thread::sleep(std::time::Duration::from_micros(POLL_GAP_US + 20_000));
            let due = poll_pass(true);
            // (And it stays out: no cell is kept.)
            (due, poll_pass(true))
        });
        assert_eq!(handle.join().unwrap(), (false, false));
    }

    /// A released fence's cell is not freed, and goes to a new fence only after the quarantine, as new as a new one.
    #[test]
    fn a_released_cell_is_given_again_only_after_the_quarantine() {
        let mut pool = Pool::default();
        let a = pool.take(0, 7);
        a.call(5, 3);
        a.stamp(6);
        a.signaller.store(2, Ordering::Relaxed);
        a.value.store(9, Ordering::Release);
        pool.give_back(100, a);
        // Inside the quarantine: a new cell (the old one may be read yet).
        let b = pool.take(100 + QUARANTINE_US - 1, 1);
        assert!(!std::ptr::eq(a, b));
        assert_eq!((pool.made, pool.reused, pool.retired.len()), (2, 0, 1));
        // After it: the same cell, as a new one is.
        let c = pool.take(100 + QUARANTINE_US, 4);
        assert!(std::ptr::eq(a, c));
        assert_eq!((pool.made, pool.reused, pool.retired.len()), (2, 1, 0));
        assert_eq!(c.value.load(Ordering::Acquire), 4);
        assert_eq!(c.first_set_from(0), None);
        assert_eq!(c.call_time_of(3), None);
        assert_eq!(c.signaller.load(Ordering::Relaxed), 0);
        // The sets and signals count from the first again.
        assert_eq!(c.stamp(8), None);
        assert_eq!(c.first_set_from(0).map(|s| s.0), Some(8));
        // Cells given back come back in order, and no cell is made for them.
        pool.give_back(200, b);
        pool.give_back(300, c);
        let again = (pool.take(200 + QUARANTINE_US, 0), pool.take(300 + QUARANTINE_US, 0));
        assert!(std::ptr::eq(again.0, b) && std::ptr::eq(again.1, c));
        assert_eq!(pool.made, 2);
    }

    /// Releasing the fence puts its cell in the pool, and the cell is still there to read.
    #[test]
    fn a_fence_that_is_released_gives_its_cell_back() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let cell = fence(f).cell;
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        assert!(pool.retired.iter().any(|&(_, c)| std::ptr::eq(c, cell)));
        drop(pool);
        // (Not freed: a late reader finds the value.)
        assert_eq!(cell.value.load(Ordering::Acquire), 1);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}

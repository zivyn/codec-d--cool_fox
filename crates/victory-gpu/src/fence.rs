//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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
    /// The path tag ([`crate::waittags::path`]) of each of the signals in `calls`, one byte each, in the same places: which
    /// way the value is made (WAITC1).
    tags: AtomicU32,
    /// The type of the queue that last signalled it, plus one (0: none yet).
    pub(crate) signaller: AtomicU32,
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
        self.tags.store(0, Ordering::Relaxed);
        self.signaller.store(0, Ordering::Relaxed);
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
            tags: AtomicU32::new(0),
            signaller: AtomicU32::new(signaller),
        }
    }

    /// The title hands us a signal of `value` at `us` (`us` is not 0).
    pub(crate) fn call(&self, us: u64, value: u64) {
        let n = self.ncalls.fetch_add(1, Ordering::Relaxed);
        self.set_tag_byte(n as usize % 4, 0);
        self.call_values[n as usize % 4].store(value, Ordering::Relaxed);
        self.calls[n as usize % 4].store(pack(n, us), Ordering::Relaxed);
    }

    fn set_tag_byte(&self, slot: usize, path: u8) {
        let shift = 8 * slot as u32;
        let _ = self.tags.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
            Some((t & !(0xff << shift)) | (u32::from(path) << shift))
        });
    }

    /// The slot of the signal that makes `value`: the one of the smallest value that is at least `value` (the newest of them).
    fn slot_for(&self, value: u64) -> Option<usize> {
        (0..4)
            .filter_map(|i| {
                let c = self.calls[i].load(Ordering::Relaxed);
                let v = self.call_values[i].load(Ordering::Relaxed);
                (c != 0 && v >= value).then_some((v, std::cmp::Reverse(c >> TIME_BITS), i))
            })
            .min()
            .map(|(_, _, i)| i)
    }

    /// Says which way the signal that makes `value` goes ([`crate::waittags::path`]), if it was handed to us.
    pub(crate) fn tag(&self, value: u64, path: u8) {
        if let Some(i) = self.slot_for(value) {
            self.set_tag_byte(i, path);
        }
    }

    /// The path of the signal that makes `value` and when it was handed to us (µs), if it is one of the last four.
    pub(crate) fn tag_of(&self, value: u64) -> Option<(u8, u64)> {
        let i = self.slot_for(value)?;
        let at = self.calls[i].load(Ordering::Relaxed) & TIME_MASK;
        Some((((self.tags.load(Ordering::Relaxed) >> (8 * i as u32)) & 0xff) as u8, at))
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
    if crate::waittags::on() {
        if let Some((path, at)) = fence.cell.tag_of(value) {
            if now_us() >= at && at > 0 {
                crate::waittags::made(path, now_us() - at);
            }
        }
    }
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
    tag(this, value, crate::waittags::path::CPU);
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
        tag(fence, value, crate::waittags::from_queue(queue_type));
    }
}

/// Says which way the signal of `value` on `fence` goes (WAITC1: what the lane's wait at it reports).
pub(crate) fn tag(fence: This, value: u64, path: u8) {
    if !fence.is_null() && crate::waittags::on() {
        self::fence(fence).cell.tag(value, path);
    }
}

/// The signal of `value` on `fence` was sent behind the flights in the air: it is set when they have landed.
pub(crate) fn tag_late(fence: This, value: u64) {
    if !fence.is_null() && crate::waittags::on() {
        let cell = self::fence(fence).cell;
        if let Some((path, _)) = cell.tag_of(value) {
            cell.tag(value, crate::waittags::to_late(path));
        }
    }
}

/// The path of the signal that makes `value` on `fence` and when it was handed to us (µs on [`micros`]'s clock);
/// [`crate::waittags::path::NONE`] if none was.
pub(crate) fn tag_of(fence: This, value: u64) -> (u8, Option<u64>) {
    match self::fence(fence).cell.tag_of(value) {
        Some((path, at)) => (path, Some(at)),
        None => (crate::waittags::path::NONE, None),
    }
}

/// Microseconds on the clock the signals' times are stamped with.
pub(crate) fn micros() -> u64 {
    now_us()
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
/// run the flights before it, in its own landing, and of flights behind it in the landing it was told in.
static TOLD: [[AtomicU64; 6]; 5] = [const { [const { AtomicU64::new(0) }; 6] }; 5];

/// A signal that went behind flights was set: its queue's type (`call_of`) and the parts of its latency.
pub(crate) fn told(kind: u32, lane: u64, busy: u64, card: u64, landing: u64, behind: u64) {
    let row = &TOLD[(kind as usize).min(4)];
    for (cell, add) in row.iter().zip([1, lane, busy, card, landing, behind]) {
        cell.fetch_add(add, Ordering::Relaxed);
    }
}

/// [`told`]'s sums since the last call, by the type of queue.
pub(crate) fn told_take() -> [[u64; 6]; 5] {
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

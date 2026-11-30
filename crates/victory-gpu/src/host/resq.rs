//! New memory made resident without a thread waiting for it (`VICTORY_RESIDENT_ASYNC=1`, off; RES1).
//!
//! `ID3D12Device::MakeResident` comes back when the system has the memory in place, 3 to 5 ms with the card at its
//! budget (the system demotes other memory to make room), and the calls are served one batch at a time
//! (`host::combine`): in the opening cutscene eight list translators stand in it (`make_resident` is 96 % blocked in
//! `VICTORY_LIST_OPS=2`, `loose` 93 % and `shadow lookup` 89 %, which is one wait: the window of title memory is made
//! under the write lock of its table), and the lane waits for lists no translator has finished (CUT7: 56 to 148 ms
//! of a frame). With the switch on, the buffers [`host::Host::upload_buffer`], `shared_buffer` and `uav_buffer` make
//! are asked for with `ID3D12Device3::EnqueueMakeResident` and the thread goes on: the system's answer is a fence,
//! and **every queue that runs our lists is told to wait for that fence before it runs anything more** (`queue.Wait`,
//! the card's side of the wait: no thread of ours stands in it).
//!
//! ## The invariant, and what keeps it
//!
//! **RESIDENT-BEFORE-LISTS.** *When [`Engine::request`] returns, every queue of the engine has been told to wait for
//! the fence of the request (and a queue made later is told before it is registered, [`Engine::register`]), so no list
//! that is sent to any of them after that, which includes every list that is recorded after the buffer exists, runs
//! before the memory is resident.* A list that was sent before the request cannot name the buffer (it did not exist).
//!
//! 1. The thread that asks joins a group (`combine`): the one that finds nothing running does the work for the others
//!    that joined meanwhile, and the others return after it has asked the system *and* has put the waits on the queues
//!    (not after the memory is resident). A thread alone pays what one call and a few `Wait`s cost, tens of microseconds.
//! 2. The request is noted (under the engine's lock) before the system is asked, together with the queues as they are
//!    then; a queue registered later finds it noted and waits for it itself. So a queue is never missed, and one that is
//!    told twice waits twice for the same value (harmless).
//! 3. **No lock of the engine is held across the call to the system** or across a `Wait`: other threads read the
//!    outstanding requests, register queues and ask for more meanwhile.
//! 4. A request the system refuses at once (no `ID3D12Device3`, `DENY_OVERBUDGET` over the budget) lets go the queues that
//!    may have waited for its fence (the fence is signalled from the CPU) and is made the old way, with the bounded
//!    blocking call (`host::bounded`), by the thread that leads the batch.
//! 5. **Back pressure**: with [`Limits::max`] requests outstanding, or the oldest one outstanding for [`Limits::stale`]
//!    (the room bound, 500 ms), or the breaker of `degrade` open, the request is not taken (`Ok(false)`) and the caller
//!    makes the memory resident the old way, bounded: the card at its budget cannot be asked for more than the system
//!    can give, and a card that stands still is answered as it was (a failed allocation). A request that has been
//!    outstanding for the slow bound (300 ms) says so to the governor (`room`) once, as a slow call did.
//! 6. Fences are reused: a fence whose request is done comes back with the next value, so a wait that is still on a
//!    queue for the old value is satisfied and one for the new value waits for the new request.
//!
//! Textures (RESID1, `VICTORY_TEX_RESIDENT_ASYNC=1`, off): the host textures `resource::hosted` makes are asked for the
//! same way, one ask each ([`Engine::request_ticket`]: its own fence, every queue told to wait before it returns), and
//! the asker keeps a [`Ticket`]. The slots are what a queue wait cannot protect, so the **texture is shown to no slot
//! of a descriptor heap before its ticket is done**: a slot written meanwhile waits as for a texture without a host
//! copy (`resource::host_waits`, made by `make_waiting` after `settle_pending` sees the fence), and a slot a draw
//! makes at once (`resource::host_resident`) has the thread wait for the fence, at most the room bound, and is not
//! made past it. Lists that name the texture are sent after the ask and wait on every queue. Blocks of textures, the
//! depth twins and the windows of card memory stay waited for.
//!
//! What is not covered: the heaps of textures (`pool`) and the twins stay as they were. Their slots in the
//! descriptor heaps are read by lists already in the air, which is what lost the device in runs n08, n11 and n15
//! (`host::wait_resident`), and a queue wait cannot protect a list that was sent before. Buffers have views too
//! (slots); no run lost the device to a buffer, and the pilot rows say what to look for (tasks/res1.md).
//!
//! Tests: the engine is generic over a driver (the system's calls), and the tests use a recording driver: the order of
//! the asks and the waits, a batch shared by threads, no lock held across the ask, a queue registered meanwhile, back
//! pressure and the reuse of fences, a refused ask.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use super::combine::Combine;

/// What the engine needs of the system: the calls it makes. The tests give it a recording one.
pub(super) trait Driver {
    type Object: Clone + Send;
    type Fence: Clone + Send + Sync;
    type Queue: Clone + Send + Sync;
    /// A fence that has the value 0.
    fn new_fence(&self) -> windows::core::Result<Self::Fence>;
    /// Asks the system to make `objects` resident and to signal `fence` with `value` when it has; comes back at once.
    fn enqueue(
        &self,
        objects: &[Self::Object],
        fence: &Self::Fence,
        value: u64,
    ) -> windows::core::Result<()>;
    /// Tells `queue` to wait for `fence` to reach `value` before it runs what is put on it after this.
    fn wait(
        &self,
        queue: &Self::Queue,
        fence: &Self::Fence,
        value: u64,
    ) -> windows::core::Result<()>;
    /// What the fence has reached.
    fn completed(&self, fence: &Self::Fence) -> u64;
    /// Signals the fence with `value` from the CPU (lets go the queues that wait for it).
    fn release(&self, fence: &Self::Fence, value: u64);
    /// The old way: comes back when the objects are resident (and mapped).
    fn now(&self, objects: &[Self::Object]) -> windows::core::Result<()>;
    /// A request has been outstanding for the slow bound.
    fn slow(&self, _age: Duration) {}
}

/// What bounds the requests outstanding.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    /// Requests outstanding at most (a request is a batch).
    pub(super) max: usize,
    /// The age of the oldest request outstanding from which no more are taken.
    pub(super) stale: Duration,
    /// The age from which the oldest outstanding request is said to be slow ([`Driver::slow`]).
    pub(super) slow: Duration,
}

struct Request<D: Driver> {
    id: u64,
    fence: D::Fence,
    value: u64,
    /// Kept alive until the system is through with them.
    _objects: Vec<D::Object>,
    at: Instant,
    said_slow: bool,
}

struct State<D: Driver> {
    /// The queues that run our lists: each is told to wait for every request.
    queues: Vec<D::Queue>,
    /// Requests not known to be done, oldest first.
    requests: Vec<Request<D>>,
    /// Fences of requests that are done, with the value the next request uses.
    spare: Vec<(D::Fence, u64)>,
    next_id: u64,
}

/// Counters, in [`Engine::counts`].
mod count {
    /// Objects asked for.
    pub(super) const ASKED: usize = 0;
    /// Batches asked for (calls of the system).
    pub(super) const BATCHES: usize = 1;
    /// Asks that were not taken (back pressure, the breaker): the caller made them the old way.
    pub(super) const REFUSED: usize = 2;
    /// Batches made the old way after the system refused the ask.
    pub(super) const FALLBACKS: usize = 3;
    /// Requests seen done, the milliseconds-in-microseconds they were outstanding when seen, the longest.
    pub(super) const DONE: usize = 4;
    pub(super) const DONE_US: usize = 5;
    pub(super) const DONE_MAX_US: usize = 6;
    /// The most requests outstanding at once.
    pub(super) const OUT_MAX: usize = 7;
    /// Requests said to be slow.
    pub(super) const SLOW: usize = 8;
    /// Waits put on queues.
    pub(super) const WAITS: usize = 9;
    /// Requests taken with a ticket (a texture the thread looks at again, [`Engine::request_ticket`]).
    pub(super) const TICKETS: usize = 10;
    pub(super) const N: usize = 11;
}

pub(super) struct Engine<D: Driver> {
    group: Combine<D::Object>,
    state: Mutex<State<D>>,
    counts: [AtomicU64; count::N],
}

enum Outcome {
    Deferred,
    Cannot,
    Failed(windows::core::Error),
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl<D: Driver> Engine<D> {
    pub(super) const fn new() -> Engine<D> {
        Engine {
            group: Combine::new(),
            state: Mutex::new(State {
                queues: Vec::new(),
                requests: Vec::new(),
                spare: Vec::new(),
                next_id: 0,
            }),
            counts: [const { AtomicU64::new(0) }; count::N],
        }
    }

    /// A queue that runs our lists: it waits, from now on, for every request, and first for those outstanding.
    pub(super) fn register(&self, d: &D, queue: D::Queue) {
        let mut st = locked(&self.state);
        Self::wait_for_outstanding(d, &st, &queue);
        st.queues.push(queue);
    }

    /// A queue of the moment, not kept: it waits for what is outstanding now, and for nothing after it.
    pub(super) fn catch_up(&self, d: &D, queue: &D::Queue) {
        let st = locked(&self.state);
        Self::wait_for_outstanding(d, &st, queue);
    }

    fn wait_for_outstanding(d: &D, st: &State<D>, queue: &D::Queue) {
        for r in &st.requests {
            if d.completed(&r.fence) < r.value {
                let _ = d.wait(queue, &r.fence, r.value);
            }
        }
    }

    /// Requests outstanding (not known to be done).
    pub(super) fn outstanding(&self) -> usize {
        locked(&self.state).requests.len()
    }

    /// `Ok(true)`: the object is on its way and every queue waits for it (or it was made resident the old way because
    /// the system refused the ask); `Ok(false)`: not taken, the caller makes it resident itself; `Err`: it could not be.
    pub(super) fn request(
        &self,
        d: &D,
        object: D::Object,
        limits: &Limits,
    ) -> windows::core::Result<bool> {
        self.reap(d);
        if !self.admit(d, limits) {
            self.counts[count::REFUSED].fetch_add(1, Relaxed);
            return Ok(false);
        }
        let asked = self.counts[count::ASKED].fetch_add(1, Relaxed) + 1;
        self.group.join(object, |items| self.batch(d, items))?;
        if asked.is_multiple_of(1000) {
            tracing::info!("{}", self.summary());
        }
        Ok(true)
    }

    /// [`Engine::request`] for one object the asker looks at again (a texture: no slot of a descriptor heap may show it
    /// until the system has it, which `done` says). The ask is not joined to a group: its own fence and its own batch
    /// of one, with every queue told to wait for it before this returns. `Ok(None)`: not taken (back pressure, the
    /// breaker, the system refused the ask, no fence): the caller makes the memory resident the old way. `Ok(Some)`:
    /// the memory is on its way; the ticket is its fence and the value that says it is there.
    pub(super) fn request_ticket(
        &self,
        d: &D,
        object: D::Object,
        limits: &Limits,
    ) -> windows::core::Result<Option<(D::Fence, u64)>> {
        self.reap(d);
        if !self.admit(d, limits) {
            self.counts[count::REFUSED].fetch_add(1, Relaxed);
            return Ok(None);
        }
        let asked = self.counts[count::ASKED].fetch_add(1, Relaxed) + 1;
        self.counts[count::BATCHES].fetch_add(1, Relaxed);
        self.counts[count::TICKETS].fetch_add(1, Relaxed);
        let mut ticket = None;
        let outcome = self.arrange_with(d, &[object], &mut ticket);
        if asked.is_multiple_of(1000) {
            tracing::info!("{}", self.summary());
        }
        match outcome {
            Outcome::Deferred => Ok(ticket),
            Outcome::Failed(e) => Err(e),
            Outcome::Cannot => {
                self.counts[count::FALLBACKS].fetch_add(1, Relaxed);
                Ok(None)
            }
        }
    }

    /// Whether the system has answered a ticket of [`Engine::request_ticket`].
    #[cfg(test)]
    pub(super) fn done(&self, d: &D, ticket: &(D::Fence, u64)) -> bool {
        d.completed(&ticket.0) >= ticket.1
    }

    /// Whether another request may be taken; says once, outside the lock, that the oldest one is slow.
    fn admit(&self, d: &D, limits: &Limits) -> bool {
        let mut slow = None;
        let taken = {
            let mut st = locked(&self.state);
            if st.requests.len() >= limits.max {
                false
            } else {
                let mut taken = true;
                for r in st.requests.iter_mut() {
                    if d.completed(&r.fence) >= r.value {
                        continue;
                    }
                    let age = r.at.elapsed();
                    if age >= limits.stale {
                        taken = false;
                    }
                    if age >= limits.slow && !r.said_slow {
                        r.said_slow = true;
                        slow = Some(age);
                    }
                    break;
                }
                taken
            }
        };
        if let Some(age) = slow {
            self.counts[count::SLOW].fetch_add(1, Relaxed);
            d.slow(age);
        }
        taken
    }

    /// The work of one batch: the system is asked, the queues are told. Failures are for every thread of the batch.
    fn batch(&self, d: &D, items: Vec<(u64, D::Object)>) -> Vec<(u64, windows::core::Error)> {
        self.counts[count::BATCHES].fetch_add(1, Relaxed);
        let objects: Vec<D::Object> = items.iter().map(|(_, o)| o.clone()).collect();
        let all = |e: windows::core::Error| {
            items
                .iter()
                .map(|(id, _)| (*id, e.clone()))
                .collect::<Vec<_>>()
        };
        match self.arrange(d, &objects) {
            Outcome::Deferred => Vec::new(),
            Outcome::Failed(e) => all(e),
            Outcome::Cannot => {
                self.counts[count::FALLBACKS].fetch_add(1, Relaxed);
                match d.now(&objects) {
                    Ok(()) => Vec::new(),
                    Err(e) => all(e),
                }
            }
        }
    }

    fn arrange(&self, d: &D, objects: &[D::Object]) -> Outcome {
        self.arrange_with(d, objects, &mut None)
    }

    /// [`Engine::arrange`]; on `Deferred` `ticket` holds the fence and the value the request is done at.
    fn arrange_with(
        &self,
        d: &D,
        objects: &[D::Object],
        ticket: &mut Option<(D::Fence, u64)>,
    ) -> Outcome {
        let spare = locked(&self.state).spare.pop();
        let (fence, value) = match spare {
            Some(spare) => spare,
            None => match d.new_fence() {
                Ok(fence) => (fence, 1),
                Err(_) => return Outcome::Cannot,
            },
        };
        // Noted before the system is asked, with the queues as they are: a queue made after this finds it noted.
        let (id, queues) = {
            let mut st = locked(&self.state);
            let id = st.next_id;
            st.next_id += 1;
            st.requests.push(Request {
                id,
                fence: fence.clone(),
                value,
                _objects: objects.to_vec(),
                at: Instant::now(),
                said_slow: false,
            });
            self.counts[count::OUT_MAX].fetch_max(st.requests.len() as u64, Relaxed);
            (id, st.queues.clone())
        };
        // (No lock is held from here: the call of the system and the waits.)
        if d.enqueue(objects, &fence, value).is_err() {
            // Whatever a queue was told to wait for on this fence is let go; the request is not outstanding.
            d.release(&fence, value);
            let mut st = locked(&self.state);
            st.requests.retain(|r| r.id != id);
            st.spare.push((fence, value + 1));
            return Outcome::Cannot;
        }
        let mut failed = None;
        for q in &queues {
            self.counts[count::WAITS].fetch_add(1, Relaxed);
            if let Err(e) = d.wait(q, &fence, value) {
                failed.get_or_insert(e);
            }
        }
        match failed {
            Some(e) => Outcome::Failed(e),
            None => {
                *ticket = Some((fence, value));
                Outcome::Deferred
            }
        }
    }

    /// Lets go of the requests that are done. Never waits for the lock.
    pub(super) fn reap(&self, d: &D) {
        let mut st = match self.state.try_lock() {
            Ok(st) => st,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        if st.requests.is_empty() {
            return;
        }
        let State {
            requests, spare, ..
        } = &mut *st;
        requests.retain(|r| {
            if d.completed(&r.fence) < r.value {
                return true;
            }
            let us = r.at.elapsed().as_micros() as u64;
            self.counts[count::DONE].fetch_add(1, Relaxed);
            self.counts[count::DONE_US].fetch_add(us, Relaxed);
            self.counts[count::DONE_MAX_US].fetch_max(us, Relaxed);
            spare.push((r.fence.clone(), r.value + 1));
            false
        });
    }

    /// The counters, as a line.
    pub(super) fn summary(&self) -> String {
        let c = |i: usize| self.counts[i].load(Relaxed);
        let done = c(count::DONE).max(1);
        format!(
            "new memory made resident without a thread waiting for it (VICTORY_RESIDENT_ASYNC=1), since the start: {} buffers in {} calls of the system ({} refused at once and made the old way, {} asks the system refused), {} waits put on queues, {} asks of textures the thread looks at again (VICTORY_TEX_RESIDENT_ASYNC); {} requests seen done after {:.1} ms on average (longest {:.1} ms), {} slow, at most {} outstanding, {} now",
            c(count::ASKED),
            c(count::BATCHES),
            c(count::REFUSED),
            c(count::FALLBACKS),
            c(count::WAITS),
            c(count::TICKETS),
            c(count::DONE),
            c(count::DONE_US) as f64 / done as f64 / 1000.0,
            c(count::DONE_MAX_US) as f64 / 1000.0,
            c(count::SLOW),
            c(count::OUT_MAX),
            self.outstanding(),
        )
    }
}

// ----- The system's side -----

#[derive(Clone)]
pub(super) struct Obj(ID3D12Pageable);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Obj {}

#[derive(Clone)]
pub(super) struct Fence(ID3D12Fence);
// SAFETY: as above.
unsafe impl Send for Fence {}
// SAFETY: as above.
unsafe impl Sync for Fence {}

#[derive(Clone)]
pub(super) struct Queue(ID3D12CommandQueue);
// SAFETY: as above.
unsafe impl Send for Queue {}
// SAFETY: as above.
unsafe impl Sync for Queue {}

/// The device the engine asks.
pub(super) struct Dev(ID3D12Device);

/// `VICTORY_RESIDENT_ASYNC_DENY=1`: the system refuses an ask that would take the card over its budget (the buffer is
/// then made the old way, bounded) instead of making room for it.
fn deny() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENT_ASYNC_DENY").is_some_and(|v| v == "1"))
}

impl Driver for Dev {
    type Object = Obj;
    type Fence = Fence;
    type Queue = Queue;

    fn new_fence(&self) -> windows::core::Result<Fence> {
        // SAFETY: plain object creation.
        unsafe { self.0.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map(Fence)
    }

    fn enqueue(&self, objects: &[Obj], fence: &Fence, value: u64) -> windows::core::Result<()> {
        let device: ID3D12Device3 = self.0.cast()?;
        let objects: Vec<Option<ID3D12Pageable>> =
            objects.iter().map(|o| Some(o.0.clone())).collect();
        let flag = if deny() {
            D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET
        } else {
            D3D12_RESIDENCY_FLAG_NONE
        };
        // SAFETY: live objects and a fence of the device's; the caller keeps the objects until the fence says it is done.
        unsafe { device.EnqueueMakeResident(flag, &objects, &fence.0, value) }
    }

    fn wait(&self, queue: &Queue, fence: &Fence, value: u64) -> windows::core::Result<()> {
        // SAFETY: a live queue and fence of the device's.
        unsafe { queue.0.Wait(&fence.0, value) }
    }

    fn completed(&self, fence: &Fence) -> u64 {
        // SAFETY: a plain query of a live fence.
        unsafe { fence.0.GetCompletedValue() }
    }

    fn release(&self, fence: &Fence, value: u64) {
        // SAFETY: a live fence; a value above what it has reached.
        let _ = unsafe { fence.0.Signal(value) };
    }

    fn now(&self, objects: &[Obj]) -> windows::core::Result<()> {
        let objects: Vec<Option<ID3D12Pageable>> =
            objects.iter().map(|o| Some(o.0.clone())).collect();
        super::bounded::make_resident(&self.0, &objects)?;
        super::mapped(&self.0)
    }

    fn slow(&self, _age: Duration) {
        crate::room::distress(crate::room::Cause::SlowResident);
    }
}

static ENGINE: Engine<Dev> = Engine::new();

/// Whether `VICTORY_RESIDENT_ASYNC` is on (since integ51 unless `=0`; read once: the requests outstanding when it changes
/// would have to be waited for).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::ab::bundle_on(std::env::var_os("VICTORY_RESIDENT_ASYNC").as_deref()))
}

/// `VICTORY_RESIDENT_ASYNC_MAX` (256): the most requests outstanding.
fn limits() -> &'static Limits {
    static LIMITS: OnceLock<Limits> = OnceLock::new();
    LIMITS.get_or_init(|| Limits {
        max: crate::degrade::parse_ms(
            std::env::var("VICTORY_RESIDENT_ASYNC_MAX").ok().as_deref(),
            256,
        )
        .max(1) as usize,
        stale: crate::degrade::bound(crate::degrade::Site::Resident)
            .unwrap_or(Duration::from_millis(500)),
        slow: Duration::from_millis(crate::room::SLOW_MS),
    })
}

/// A queue that runs our lists, once it is made: it waits for the memory asked for with the switch on. Without the
/// switch this does nothing.
pub(super) fn register(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if on() {
        ENGINE.register(&Dev(device.clone()), Queue(queue.clone()));
    }
}

/// A queue made for a moment (a probe, a test): it waits for what is outstanding now, and is not kept.
pub(super) fn catch_up(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if on() {
        ENGINE.catch_up(&Dev(device.clone()), &Queue(queue.clone()));
    }
}

/// What a thread that asked for a texture to be made resident keeps: the fence of the ask and the value that says the
/// memory is there. A slot of a descriptor heap may show the texture, and a thread may read what it holds, only when
/// [`Ticket::done`] says so; lists sent after the ask wait for it on every queue (the engine's invariant).
#[derive(Clone)]
pub(crate) struct Ticket(Fence, u64);

impl Ticket {
    /// Whether the system has made the memory resident (a plain query of the fence).
    pub(crate) fn done(&self) -> bool {
        // SAFETY: a plain query of a live fence.
        unsafe { self.0.0.GetCompletedValue() >= self.1 }
    }

    /// Waits until the memory is resident, at most `bound`; whether it is. A thread that stands here is the wait the
    /// ask did not make: it is for a slot that shaders read, the first time one is made from the texture.
    pub(crate) fn wait(&self, bound: Duration) -> bool {
        if self.done() {
            return true;
        }
        let ms = bound.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32;
        // SAFETY: a live fence, an event of ours that nobody else waits on, closed before this returns (a late signal
        // of a fence whose event is closed is harmless: the system holds no handle of it).
        unsafe {
            let Ok(event) = CreateEventW(None, false, false, None) else {
                return false;
            };
            let set = self.0.0.SetEventOnCompletion(self.1, event);
            let reached = set.is_ok() && WaitForSingleObject(event, ms) == WAIT_OBJECT_0;
            let _ = CloseHandle(event);
            reached || self.done()
        }
    }
}

/// [`resident`] for a texture the asker looks at again: `Ok(Some(ticket))` says the memory is on its way and every
/// queue waits for it; no slot of a descriptor heap may show the texture before `ticket.done()`. `Ok(None)`: not taken
/// (back pressure, the breaker, the system refused the ask): make it resident the old way.
pub(super) fn resident_ticket(
    device: &ID3D12Device,
    object: ID3D12Pageable,
) -> windows::core::Result<Option<Ticket>> {
    if crate::degrade::tripped(crate::degrade::Site::Resident) {
        return Ok(None);
    }
    Ok(ENGINE
        .request_ticket(&Dev(device.clone()), Obj(object), limits())?
        .map(|(fence, value)| Ticket(fence, value)))
}

/// Asks for `object` to be made resident without waiting for it. `Ok(false)`: not taken, make it the old way.
pub(super) fn resident(
    device: &ID3D12Device,
    object: ID3D12Pageable,
) -> windows::core::Result<bool> {
    // (The breaker is open: the answer is the old call's, refused at once.)
    if crate::degrade::tripped(crate::degrade::Site::Resident) {
        return Ok(false);
    }
    ENGINE.request(&Dev(device.clone()), Obj(object), limits())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::SeqCst};

    #[derive(Clone, Debug, PartialEq)]
    enum Ev {
        Enqueue {
            objects: Vec<u32>,
            fence: usize,
            value: u64,
        },
        Wait {
            queue: u32,
            fence: usize,
            value: u64,
        },
        Release {
            fence: usize,
            value: u64,
        },
        Now(Vec<u32>),
        /// A list that names `object` is sent to `queue`.
        Submit {
            queue: u32,
            object: u32,
        },
        Slow,
    }

    struct MockFence {
        id: usize,
        reached: AtomicU64,
    }

    /// Records every call in one log (the order of the log is the order the calls took the log's lock).
    #[derive(Default)]
    struct Mock {
        log: Mutex<Vec<Ev>>,
        fences_made: AtomicUsize,
        fail_enqueue: AtomicBool,
        fail_now: AtomicBool,
        fail_wait_on: Mutex<Option<u32>>,
        /// The ask takes this long, with no lock of the engine held.
        enqueue_takes: Mutex<Duration>,
        /// The ask stops here until opened (`entered` says it is in).
        gate: Mutex<Option<Arc<(Mutex<bool>, std::sync::Condvar)>>>,
        entered: AtomicBool,
    }

    impl Mock {
        fn events(&self) -> Vec<Ev> {
            self.log.lock().unwrap().clone()
        }
        fn note(&self, e: Ev) {
            self.log.lock().unwrap().push(e);
        }
        /// A thread sends a list that names `object` to `queue`, as the lane does once its lists are made.
        fn submit(&self, queue: u32, object: u32) {
            self.note(Ev::Submit { queue, object });
        }
    }

    impl Driver for Arc<Mock> {
        type Object = u32;
        type Fence = Arc<MockFence>;
        type Queue = u32;

        fn new_fence(&self) -> windows::core::Result<Arc<MockFence>> {
            let id = self.fences_made.fetch_add(1, SeqCst);
            Ok(Arc::new(MockFence {
                id,
                reached: AtomicU64::new(0),
            }))
        }

        fn enqueue(
            &self,
            objects: &[u32],
            fence: &Arc<MockFence>,
            value: u64,
        ) -> windows::core::Result<()> {
            self.entered.store(true, SeqCst);
            let gate = self.gate.lock().unwrap().clone();
            if let Some(gate) = gate {
                let mut open = gate.0.lock().unwrap();
                while !*open {
                    open = gate.1.wait(open).unwrap();
                }
            }
            let takes = *self.enqueue_takes.lock().unwrap();
            if !takes.is_zero() {
                std::thread::sleep(takes);
            }
            if self.fail_enqueue.load(SeqCst) {
                return Err(windows::core::Error::from(
                    windows::Win32::Foundation::E_OUTOFMEMORY,
                ));
            }
            self.note(Ev::Enqueue {
                objects: objects.to_vec(),
                fence: fence.id,
                value,
            });
            Ok(())
        }

        fn wait(
            &self,
            queue: &u32,
            fence: &Arc<MockFence>,
            value: u64,
        ) -> windows::core::Result<()> {
            if *self.fail_wait_on.lock().unwrap() == Some(*queue) {
                return Err(windows::core::Error::from(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            self.note(Ev::Wait {
                queue: *queue,
                fence: fence.id,
                value,
            });
            Ok(())
        }

        fn completed(&self, fence: &Arc<MockFence>) -> u64 {
            fence.reached.load(SeqCst)
        }

        fn release(&self, fence: &Arc<MockFence>, value: u64) {
            fence.reached.fetch_max(value, SeqCst);
            self.note(Ev::Release {
                fence: fence.id,
                value,
            });
        }

        fn now(&self, objects: &[u32]) -> windows::core::Result<()> {
            self.note(Ev::Now(objects.to_vec()));
            if self.fail_now.load(SeqCst) {
                return Err(windows::core::Error::from(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            Ok(())
        }

        fn slow(&self, _age: Duration) {
            self.note(Ev::Slow);
        }
    }

    const OPEN: Limits = Limits {
        max: 1000,
        stale: Duration::from_secs(3600),
        slow: Duration::from_secs(3600),
    };

    fn engine() -> (Arc<Engine<Arc<Mock>>>, Arc<Mock>) {
        (Arc::new(Engine::new()), Arc::new(Mock::default()))
    }

    /// Whether, in `log`, a wait of `queue` on a fence that was asked for with `object` comes before position `at`.
    fn waited_before(log: &[Ev], at: usize, queue: u32, object: u32) -> bool {
        log[..at].iter().any(|e| match e {
            Ev::Wait { queue: q, fence, value } if *q == queue => log[..at].iter().any(|a| {
                matches!(a, Ev::Enqueue { objects, fence: f, value: v } if objects.contains(&object) && f == fence && v == value)
            }),
            _ => false,
        })
    }

    #[test]
    fn a_request_comes_back_with_every_queue_told_to_wait_and_the_memory_not_yet_there() {
        let (engine, mock) = engine();
        for q in [1, 2, 3] {
            engine.register(&mock, q);
        }
        let began = Instant::now();
        assert!(engine.request(&mock, 7, &OPEN).unwrap());
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "it does not wait for the system"
        );
        let log = mock.events();
        // The ask first, then a wait of each queue, on the fence of the ask.
        assert_eq!(
            log[0],
            Ev::Enqueue {
                objects: vec![7],
                fence: 0,
                value: 1
            }
        );
        for q in [1, 2, 3] {
            assert!(
                log.contains(&Ev::Wait {
                    queue: q,
                    fence: 0,
                    value: 1
                }),
                "queue {q}: {log:?}"
            );
        }
        assert_eq!(
            engine.outstanding(),
            1,
            "and the memory is not there yet: the fence is not reached"
        );
    }

    #[test]
    fn a_queue_of_the_moment_waits_for_what_is_outstanding_and_is_not_kept() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        assert!(engine.request(&mock, 1, &OPEN).unwrap());
        engine.catch_up(&mock, &5);
        assert!(mock.events().contains(&Ev::Wait {
            queue: 5,
            fence: 0,
            value: 1
        }));
        assert!(engine.request(&mock, 2, &OPEN).unwrap());
        assert!(
            !mock.events().iter().any(|e| matches!(
                e,
                Ev::Wait {
                    queue: 5,
                    fence: 1,
                    ..
                }
            )),
            "not told of what comes after"
        );
    }

    /// A texture is asked for alone, with a ticket: every queue waits for its fence before the ask returns, the memory
    /// is not there yet (the ticket is not done), and it is done when the system has reached the value.
    #[test]
    fn a_ticket_is_done_only_when_its_fence_has_reached_its_value_and_every_queue_waits_for_it() {
        let (engine, mock) = engine();
        for q in [1, 2] {
            engine.register(&mock, q);
        }
        let ticket = engine
            .request_ticket(&mock, 5, &OPEN)
            .unwrap()
            .expect("taken");
        let log = mock.events();
        assert_eq!(
            log[0],
            Ev::Enqueue {
                objects: vec![5],
                fence: 0,
                value: 1
            }
        );
        for q in [1, 2] {
            assert!(
                log.contains(&Ev::Wait {
                    queue: q,
                    fence: 0,
                    value: 1
                }),
                "queue {q}: {log:?}"
            );
        }
        assert!(
            !engine.done(&mock, &ticket),
            "the system has not answered yet"
        );
        ticket.0.reached.store(ticket.1, SeqCst);
        assert!(engine.done(&mock, &ticket));
        // A queue made after the ask waits for it only while it is not done.
        engine.register(&mock, 9);
        assert!(
            !mock
                .events()
                .iter()
                .any(|e| matches!(e, Ev::Wait { queue: 9, .. })),
            "a request that is done is not waited for"
        );
        assert_eq!(engine.counts[count::TICKETS].load(SeqCst), 1);
    }

    /// Back pressure and a refusal of the system give no ticket: the caller makes the memory resident the old way, and
    /// no queue stays waiting for a fence nobody signals.
    #[test]
    fn no_ticket_is_given_under_back_pressure_or_when_the_system_refuses() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        let one = Limits {
            max: 1,
            ..OPEN
        };
        assert!(engine.request_ticket(&mock, 1, &one).unwrap().is_some());
        assert!(
            engine.request_ticket(&mock, 2, &one).unwrap().is_none(),
            "one outstanding is the most"
        );
        assert_eq!(engine.counts[count::REFUSED].load(SeqCst), 1);
        let (engine, mock) = self::engine();
        engine.register(&mock, 1);
        mock.fail_enqueue.store(true, SeqCst);
        assert!(engine.request_ticket(&mock, 3, &OPEN).unwrap().is_none());
        assert!(
            mock.events()
                .iter()
                .any(|e| matches!(e, Ev::Release { fence: 0, value: 1 })),
            "what a queue may have waited for is let go"
        );
        assert_eq!(engine.outstanding(), 0);
        assert_eq!(engine.counts[count::FALLBACKS].load(SeqCst), 1);
    }

    #[test]
    fn a_queue_made_later_waits_for_what_is_still_outstanding_and_not_for_what_is_done() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        assert!(engine.request(&mock, 1, &OPEN).unwrap());
        assert!(engine.request(&mock, 2, &OPEN).unwrap());
        // The first request is done.
        let first = {
            let st = engine.state.lock().unwrap();
            st.requests[0].fence.clone()
        };
        first.reached.store(1, SeqCst);
        engine.register(&mock, 9);
        let log = mock.events();
        let waits9: Vec<&Ev> = log
            .iter()
            .filter(|e| matches!(e, Ev::Wait { queue: 9, .. }))
            .collect();
        assert_eq!(
            waits9,
            [&Ev::Wait {
                queue: 9,
                fence: 1,
                value: 1
            }],
            "only the one still outstanding: {log:?}"
        );
        // And it is told of the ones that follow.
        assert!(engine.request(&mock, 3, &OPEN).unwrap());
        assert!(
            mock.events().contains(&Ev::Wait {
                queue: 9,
                fence: 0,
                value: 2
            }),
            "{:?}",
            mock.events()
        );
    }

    /// The property that matters: whatever the threads do, a list that names a buffer and is sent after its request
    /// returned is behind a wait of its queue for a fence of an ask that included the buffer.
    #[test]
    fn no_list_that_names_a_buffer_is_sent_before_its_queue_waits_for_the_residency_fence() {
        let (engine, mock) = engine();
        *mock.enqueue_takes.lock().unwrap() = Duration::from_millis(2);
        let queues = [1u32, 2, 3];
        for q in queues {
            engine.register(&mock, q);
        }
        let threads: Vec<_> = (0..8u32)
            .map(|t| {
                let (engine, mock) = (engine.clone(), mock.clone());
                std::thread::spawn(move || {
                    for i in 0..40u32 {
                        let object = t * 1000 + i;
                        assert!(engine.request(&mock, object, &OPEN).unwrap());
                        // Queues are made while the others ask.
                        if t == 0 && i == 20 {
                            engine.register(&mock, 4);
                        }
                        for q in [1u32, 2, 3] {
                            mock.submit(q, object);
                        }
                        // Some of the fences are done by now.
                        if i % 5 == 0 {
                            let st = engine.state.lock().unwrap();
                            for r in st.requests.iter() {
                                r.fence.reached.fetch_max(r.value, SeqCst);
                            }
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let log = mock.events();
        let mut submits = 0;
        for (at, e) in log.iter().enumerate() {
            if let Ev::Submit { queue, object } = e {
                submits += 1;
                assert!(
                    waited_before(&log, at, *queue, *object),
                    "object {object} sent to queue {queue} before its wait"
                );
            }
        }
        assert_eq!(submits, 8 * 40 * 3);
        // Every object was asked for exactly once.
        let mut asked: Vec<u32> = log
            .iter()
            .filter_map(|e| match e {
                Ev::Enqueue { objects, .. } => Some(objects.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        asked.sort_unstable();
        let mut all: Vec<u32> = (0..8u32)
            .flat_map(|t| (0..40u32).map(move |i| t * 1000 + i))
            .collect();
        all.sort_unstable();
        assert_eq!(asked, all);
    }

    #[test]
    fn threads_that_ask_while_the_system_is_asked_share_the_next_ask() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        *mock.enqueue_takes.lock().unwrap() = Duration::from_millis(30);
        let threads: Vec<_> = (0..8u32)
            .map(|t| {
                let (engine, mock) = (engine.clone(), mock.clone());
                std::thread::spawn(move || {
                    assert!(engine.request(&mock, t, &OPEN).unwrap());
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let log = mock.events();
        let asks = log
            .iter()
            .filter(|e| matches!(e, Ev::Enqueue { .. }))
            .count();
        assert!(asks < 8, "{asks} asks for 8 threads");
        assert_eq!(engine.counts[count::ASKED].load(SeqCst), 8);
        assert_eq!(engine.counts[count::BATCHES].load(SeqCst) as usize, asks);
    }

    /// The engine's lock is not held across the ask of the system: others read, register and ask meanwhile.
    #[test]
    fn the_lock_is_not_held_while_the_system_is_asked() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        *mock.gate.lock().unwrap() = Some(gate.clone());
        let asker = {
            let (engine, mock) = (engine.clone(), mock.clone());
            std::thread::spawn(move || engine.request(&mock, 5, &OPEN).unwrap())
        };
        while !mock.entered.load(SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        // The ask is in the system, stopped. Others can use the engine.
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let (engine, mock) = (engine.clone(), mock.clone());
            std::thread::spawn(move || {
                let seen = engine.outstanding();
                engine.register(&mock, 6);
                let _ = tx.send(seen);
            });
        }
        let seen = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the engine's lock was held across the ask");
        assert_eq!(seen, 1, "the request is noted before the system is asked");
        // And the queue made meanwhile waits for the request all the same.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        assert!(asker.join().unwrap());
        let log = mock.events();
        assert!(
            log.iter().any(|e| matches!(
                e,
                Ev::Wait {
                    queue: 6,
                    fence: 0,
                    value: 1
                }
            )),
            "{log:?}"
        );
        assert!(
            log.iter().any(|e| matches!(
                e,
                Ev::Wait {
                    queue: 1,
                    fence: 0,
                    value: 1
                }
            )),
            "{log:?}"
        );
    }

    #[test]
    fn with_too_many_outstanding_the_ask_is_not_taken_and_fences_are_reused_when_they_are_done() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        let limits = Limits { max: 2, ..OPEN };
        assert!(engine.request(&mock, 1, &limits).unwrap());
        assert!(engine.request(&mock, 2, &limits).unwrap());
        assert!(
            !engine.request(&mock, 3, &limits).unwrap(),
            "back pressure: the caller makes it the old way"
        );
        assert_eq!(
            mock.events()
                .iter()
                .filter(|e| matches!(e, Ev::Enqueue { .. }))
                .count(),
            2
        );
        assert_eq!(engine.counts[count::REFUSED].load(SeqCst), 1);
        // The system is through with the first: room again, and its fence comes back with the next value.
        engine.state.lock().unwrap().requests[0]
            .fence
            .reached
            .store(1, SeqCst);
        assert!(engine.request(&mock, 4, &limits).unwrap());
        let log = mock.events();
        assert!(
            log.contains(&Ev::Enqueue {
                objects: vec![4],
                fence: 0,
                value: 2
            }),
            "{log:?}"
        );
        assert_eq!(mock.fences_made.load(SeqCst), 2, "no third fence was made");
    }

    #[test]
    fn an_ask_outstanding_for_too_long_is_slow_once_and_then_nothing_more_is_taken() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        let limits = Limits {
            max: 100,
            stale: Duration::from_millis(400),
            slow: Duration::from_millis(30),
        };
        assert!(engine.request(&mock, 1, &limits).unwrap());
        assert!(engine.request(&mock, 2, &limits).unwrap());
        std::thread::sleep(Duration::from_millis(60));
        assert!(
            engine.request(&mock, 3, &limits).unwrap(),
            "slow, not yet stale"
        );
        assert!(engine.request(&mock, 4, &limits).unwrap());
        assert_eq!(
            mock.events().iter().filter(|e| **e == Ev::Slow).count(),
            1,
            "said once"
        );
        std::thread::sleep(Duration::from_millis(420));
        assert!(
            !engine.request(&mock, 5, &limits).unwrap(),
            "stale: the card does not answer, nothing more is asked"
        );
        // It answers: the others are taken again.
        for r in engine.state.lock().unwrap().requests.iter() {
            r.fence.reached.fetch_max(r.value, SeqCst);
        }
        assert!(engine.request(&mock, 6, &limits).unwrap());
    }

    #[test]
    fn an_ask_the_system_refuses_lets_the_queues_go_and_is_made_the_old_way() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        mock.fail_enqueue.store(true, SeqCst);
        assert!(
            engine.request(&mock, 8, &OPEN).unwrap(),
            "made resident the old way"
        );
        let log = mock.events();
        assert_eq!(log, [Ev::Release { fence: 0, value: 1 }, Ev::Now(vec![8])]);
        assert_eq!(engine.outstanding(), 0);
        assert_eq!(engine.counts[count::FALLBACKS].load(SeqCst), 1);
        // The old way refused too: the thread is told.
        mock.fail_now.store(true, SeqCst);
        assert!(engine.request(&mock, 9, &OPEN).is_err());
        // The fence is the same one, with the next value.
        mock.fail_enqueue.store(false, SeqCst);
        assert!(engine.request(&mock, 10, &OPEN).unwrap());
        assert_eq!(mock.fences_made.load(SeqCst), 1);
        assert!(mock.events().contains(&Ev::Enqueue {
            objects: vec![10],
            fence: 0,
            value: 3
        }));
    }

    #[test]
    fn a_queue_that_could_not_be_told_fails_the_thread_that_asked() {
        let (engine, mock) = engine();
        engine.register(&mock, 1);
        engine.register(&mock, 2);
        *mock.fail_wait_on.lock().unwrap() = Some(2);
        assert!(engine.request(&mock, 3, &OPEN).is_err());
        // The other queue was told all the same.
        assert!(mock.events().contains(&Ev::Wait {
            queue: 1,
            fence: 0,
            value: 1
        }));
    }

    fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The system's end on the software adapter (the same calls the card gets): a buffer made not resident is asked
    /// for, the queue registered before it stands behind the fence, a signal put on the queue after it is reached
    /// only once the memory is resident, and the request is then done and let go.
    #[test]
    fn on_the_software_adapter_the_queue_stands_behind_the_fence_of_the_ask() {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        let engine: Engine<Dev> = Engine::new();
        let dev = Dev(device.clone());
        // SAFETY: plain object creation and use of objects of the test's own.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("a queue");
            engine.register(&dev, Queue(queue.clone()));
            let mut buffer: Option<ID3D12Resource> = None;
            let made = device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 1 << 16,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            );
            let (Ok(()), Some(buffer)) = (made, buffer) else {
                return;
            };
            let pageable: ID3D12Pageable = buffer.cast().expect("pageable");
            assert!(engine.request(&dev, Obj(pageable), &OPEN).expect("asked"));
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            queue.Signal(&fence, 1).expect("a signal");
            let event = CreateEventW(None, false, false, None).expect("an event");
            fence
                .SetEventOnCompletion(1, event)
                .expect("an event on the fence");
            assert_eq!(
                WaitForSingleObject(event, 20_000),
                WAIT_OBJECT_0,
                "the queue went on past the wait"
            );
            let _ = CloseHandle(event);
            engine.reap(&dev);
            assert_eq!(engine.outstanding(), 0, "the ask is done and let go");
        }
    }

    /// The ticket of a texture's ask on the software adapter: a texture made not resident is asked for with a ticket,
    /// the ticket's wait comes back with the memory resident (the same calls the card gets), and the ticket is done
    /// from then on.
    #[test]
    fn on_the_software_adapter_a_ticket_says_done_once_the_memory_is_resident() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        let engine: Engine<Dev> = Engine::new();
        let dev = Dev(device.clone());
        // SAFETY: plain object creation and use of objects of the test's own.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("a queue");
            engine.register(&dev, Queue(queue));
            let mut texture: Option<ID3D12Resource> = None;
            let made = device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 256,
                    Height: 256,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            );
            let (Ok(()), Some(texture)) = (made, texture) else {
                return;
            };
            let pageable: ID3D12Pageable = texture.cast().expect("pageable");
            let Ok(Some((fence, value))) = engine.request_ticket(&dev, Obj(pageable), &OPEN) else {
                return;
            };
            let ticket = Ticket(fence, value);
            assert!(
                ticket.wait(Duration::from_secs(20)),
                "the system answers on the software adapter"
            );
            assert!(ticket.done());
            assert!(ticket.wait(Duration::ZERO), "done is done, whatever the bound");
            engine.reap(&dev);
            assert_eq!(engine.outstanding(), 0, "the ask is done and let go");
        }
    }

    // ----- REVCUT: the levers of the cutscene together (RESIDENT_ASYNC, SHARED_POOL, LOCK_ASIDE) -----

    struct Dice(u64);

    impl Dice {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    struct GFence {
        reached: AtomicU64,
    }

    /// What a list names: a buffer made with an ask of the system, or the piece of a block (by the holder's number).
    enum Named {
        Buffer(u32),
        Piece(u64),
    }

    enum Item {
        Wait(Arc<GFence>, u64),
        List(Vec<Named>, Vec<Arc<Held>>),
    }

    /// The card and the system, as the engine sees them: every queue runs its items in order, a wait stands until its
    /// fence is reached, a list runs when it is at the front. The system finishes the asks in any order, late.
    #[derive(Default)]
    struct Gpu {
        queues: Mutex<std::collections::BTreeMap<u32, std::collections::VecDeque<Item>>>,
        pending: Mutex<Vec<(Vec<u32>, Arc<GFence>, u64)>>,
        resident: Mutex<std::collections::HashSet<u32>>,
    }

    impl Driver for Arc<Gpu> {
        type Object = u32;
        type Fence = Arc<GFence>;
        type Queue = u32;

        fn new_fence(&self) -> windows::core::Result<Arc<GFence>> {
            Ok(Arc::new(GFence {
                reached: AtomicU64::new(0),
            }))
        }

        fn enqueue(
            &self,
            objects: &[u32],
            fence: &Arc<GFence>,
            value: u64,
        ) -> windows::core::Result<()> {
            locked(&self.pending).push((objects.to_vec(), fence.clone(), value));
            Ok(())
        }

        fn wait(&self, queue: &u32, fence: &Arc<GFence>, value: u64) -> windows::core::Result<()> {
            locked(&self.queues)
                .entry(*queue)
                .or_default()
                .push_back(Item::Wait(fence.clone(), value));
            Ok(())
        }

        fn completed(&self, fence: &Arc<GFence>) -> u64 {
            fence.reached.load(SeqCst)
        }

        fn release(&self, fence: &Arc<GFence>, value: u64) {
            fence.reached.fetch_max(value, SeqCst);
        }

        fn now(&self, objects: &[u32]) -> windows::core::Result<()> {
            locked(&self.resident).extend(objects.iter().copied());
            Ok(())
        }
    }

    struct Live {
        holder: u64,
        block: usize,
        start: u64,
        len: u64,
    }

    /// What the title's side holds: the real pool of the PC-side pieces, a clock the threads move, the pieces out, the
    /// pieces resting, and what went wrong.
    struct World {
        pool: crate::pool::model::Shared,
        clock: AtomicU64,
        live: Mutex<Vec<Live>>,
        resting: Mutex<Vec<(usize, u64, u64, u64)>>,
        violations: Mutex<Vec<String>>,
        recycled: AtomicU64,
    }

    impl World {
        fn now(&self) -> u64 {
            self.clock.load(SeqCst)
        }

        fn violate(&self, what: String) {
            locked(&self.violations).push(what);
        }
    }

    /// A piece of a block held by lists and by its maker: given back to the pool when the last of them goes, as the
    /// buffer's hook does.
    struct Held {
        id: u64,
        cut: crate::pool::model::Cut,
        world: Arc<World>,
    }

    impl Drop for Held {
        fn drop(&mut self) {
            let now = self.world.now();
            locked(&self.world.live).retain(|l| l.holder != self.id);
            locked(&self.world.resting).push((
                self.cut.block,
                self.cut.start,
                self.cut.len,
                now + crate::pool::model::REST_MS,
            ));
            self.world.pool.give(&self.cut, now);
        }
    }

    impl Gpu {
        /// One step: the system may finish an ask (any of them; all of them when `finish_all`), then one queue goes on
        /// by one item if it can.
        fn step(&self, world: &World, dice: &mut Dice, finish_all: bool) {
            // (While the clock is low the system finishes nothing: the queues stand behind their waits for longer than
            // a piece rests.)
            let hold = !finish_all && world.now() < 3000;
            loop {
                let done = {
                    let mut pending = locked(&self.pending);
                    if hold || pending.is_empty() || !(finish_all || dice.below(3) == 0) {
                        None
                    } else {
                        let i = dice.below(pending.len() as u64) as usize;
                        Some(pending.swap_remove(i))
                    }
                };
                let Some((objects, fence, value)) = done else {
                    break;
                };
                locked(&self.resident).extend(objects);
                fence.reached.fetch_max(value, SeqCst);
                if !finish_all {
                    break;
                }
            }
            let item = {
                let mut queues = locked(&self.queues);
                let ids: Vec<u32> = queues.keys().copied().collect();
                if ids.is_empty() {
                    return;
                }
                let id = ids[dice.below(ids.len() as u64) as usize];
                let Some(queue) = queues.get_mut(&id) else {
                    return;
                };
                let ready = match queue.front() {
                    None => false,
                    Some(Item::Wait(fence, value)) => fence.reached.load(SeqCst) >= *value,
                    Some(Item::List(..)) => true,
                };
                if ready { queue.pop_front() } else { None }
            };
            if let Some(Item::List(names, held)) = item {
                for name in &names {
                    match name {
                        Named::Buffer(o) => {
                            if !locked(&self.resident).contains(o) {
                                world.violate(format!("a list ran before buffer {o} was resident"));
                            }
                        }
                        Named::Piece(id) => {
                            if !locked(&world.live).iter().any(|l| l.holder == *id) {
                                world.violate(format!(
                                    "a list ran over piece {id} after it was given back"
                                ));
                            }
                        }
                    }
                }
                // The list is done: its references go.
                drop(held);
            }
        }

        fn drained(&self) -> bool {
            locked(&self.pending).is_empty() && locked(&self.queues).values().all(|q| q.is_empty())
        }
    }

    struct Table {
        windows: Mutex<std::collections::BTreeMap<u64, u32>>,
        making: crate::claims::Claims,
    }

    const TOGETHER: Limits = Limits {
        max: 6,
        stale: Duration::from_secs(3600),
        slow: Duration::from_secs(3600),
    };

    /// `Host::shared_buffer`'s committed way with `VICTORY_RESIDENT_ASYNC=1`: the ask is taken (every queue waits), or
    /// refused by the back pressure and made the old way.
    fn made_resident(engine: &Engine<Arc<Gpu>>, gpu: &Arc<Gpu>, id: u32) {
        if !engine.request(gpu, id, &TOGETHER).unwrap() {
            gpu.now(&[id]).unwrap();
        }
    }

    fn sent(
        gpu: &Gpu,
        queues: &AtomicU32,
        dice: &mut Dice,
        names: Vec<Named>,
        held: Vec<Arc<Held>>,
    ) {
        let queue = 1 + dice.below(u64::from(queues.load(SeqCst))) as u32;
        locked(&gpu.queues)
            .entry(queue)
            .or_default()
            .push_back(Item::List(names, held));
    }

    /// A piece cut from a block that stands as `pool::shared_piece` does (it never makes one: with none that has
    /// room it is `None`, and the caller makes an allocation of its own), with the checks that no piece comes from a
    /// block before it is resident and mapped and that nothing is cut that another buffer holds or that rests.
    fn piece_cut(world: &Arc<World>, dice: &mut Dice, id: u64) -> Option<Arc<Held>> {
        let size = 65536 * (1 + dice.below(16));
        let cut = world.pool.take(size, world.now())?;
        let now = world.now();
        if !cut.resident {
            world.violate(format!(
                "block {}: a piece was cut before it was resident and mapped",
                cut.block
            ));
        }
        {
            let mut live = locked(&world.live);
            if live.iter().any(|l| {
                l.block == cut.block && l.start < cut.start + cut.len && cut.start < l.start + l.len
            }) {
                world.violate(format!(
                    "block {} at {:#x}: cut while a buffer holds it",
                    cut.block, cut.start
                ));
            }
            if locked(&world.resting).iter().any(|r| {
                r.0 == cut.block && r.1 < cut.start + cut.len && cut.start < r.1 + r.2 && r.3 > now
            }) {
                world.violate(format!(
                    "block {} at {:#x}: cut again before it rested",
                    cut.block, cut.start
                ));
            }
            live.push(Live {
                holder: id,
                block: cut.block,
                start: cut.start,
                len: cut.len,
            });
        }
        if cut.again {
            world.recycled.fetch_add(1, SeqCst);
        }
        Some(Arc::new(Held {
            id,
            cut,
            world: world.clone(),
        }))
    }

    struct Rig<'a> {
        world: &'a Arc<World>,
        engine: &'a Engine<Arc<Gpu>>,
        gpu: &'a Arc<Gpu>,
        table: &'a Table,
        queues: &'a AtomicU32,
    }

    /// A thread of the title's side: pieces of blocks, buffers asked for, and windows made with the table's lock let go
    /// (`VICTORY_LOCK_ASIDE`: a claim on the key), each named by lists that are sent only after it is made.
    fn thread_of_the_title(rig: &Rig<'_>, t: u32, round: u32, iters: u32) {
        let mut dice = Dice(
            0x9E37_79B9_7F4A_7C15
                ^ (u64::from(t) + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)
                ^ u64::from(round),
        );
        for i in 0..iters {
            rig.world.clock.fetch_add(20, SeqCst);
            if round == 0 && t == 0 && i == iters / 3 {
                // A queue made while the others ask.
                rig.engine.register(rig.gpu, 5);
                rig.queues.store(5, SeqCst);
            }
            let lists = 1 + dice.below(3);
            match dice.below(5) {
                0..=2 => {
                    let id = (u64::from(round) * 1000 + u64::from(t)) * 1_000_000 + u64::from(i);
                    if let Some(held) = piece_cut(rig.world, &mut dice, id) {
                        for _ in 0..lists {
                            sent(
                                rig.gpu,
                                rig.queues,
                                &mut dice,
                                vec![Named::Piece(id)],
                                vec![held.clone()],
                            );
                        }
                    } else {
                        // No block with room stood: an allocation of its own, made resident the async way.
                        let id = 2_000_000 + (round * 4 + t) * 10_000 + i;
                        made_resident(rig.engine, rig.gpu, id);
                        for _ in 0..lists {
                            sent(
                                rig.gpu,
                                rig.queues,
                                &mut dice,
                                vec![Named::Buffer(id)],
                                Vec::new(),
                            );
                        }
                    }
                }
                3 => {
                    let id = (round * 4 + t) * 10_000 + i;
                    made_resident(rig.engine, rig.gpu, id);
                    for _ in 0..lists {
                        sent(
                            rig.gpu,
                            rig.queues,
                            &mut dice,
                            vec![Named::Buffer(id)],
                            Vec::new(),
                        );
                    }
                }
                _ => {
                    let key = dice.below(6);
                    let found = locked(&rig.table.windows).get(&key).copied();
                    let id = match found {
                        Some(id) => id,
                        None => match rig.table.making.claim((key, 0), || {}) {
                            // The maker was done when this stopped waiting: the window is in the table.
                            None => match locked(&rig.table.windows).get(&key).copied() {
                                Some(id) => id,
                                None => continue,
                            },
                            Some(_claim) => {
                                let id = 1_000_000 + (round * 4 + t) * 10_000 + i;
                                made_resident(rig.engine, rig.gpu, id);
                                *locked(&rig.table.windows).entry(key).or_insert(id)
                            }
                        },
                    };
                    for _ in 0..lists {
                        sent(
                            rig.gpu,
                            rig.queues,
                            &mut dice,
                            vec![Named::Buffer(id)],
                            Vec::new(),
                        );
                    }
                }
            }
            std::thread::yield_now();
        }
    }

    /// RESIDENT_ASYNC, SHARED_POOL and LOCK_ASIDE together: four threads cut pieces from the real pool (blocks made
    /// resident by a maker thread with no lock held; an ask with no room is an allocation of its own), ask for buffers and make windows aside, a queue is made meanwhile,
    /// the system answers late and in any order (not at all for the first 3 s of the model's clock), and the card runs
    /// the queues. No list runs before its buffer is resident; no piece is cut while a buffer holds it or before it
    /// rested, though lists stand behind waits for longer than a piece rests; and every ask is let go in the end.
    #[test]
    fn the_cutscene_set_together_never_runs_a_list_before_its_memory_or_over_a_piece_that_came_back()
     {
        let world = Arc::new(World {
            pool: crate::pool::model::Shared::new(),
            clock: AtomicU64::new(1000),
            live: Mutex::new(Vec::new()),
            resting: Mutex::new(Vec::new()),
            violations: Mutex::new(Vec::new()),
            recycled: AtomicU64::new(0),
        });
        let gpu = Arc::new(Gpu::default());
        let engine = Engine::<Arc<Gpu>>::new();
        let table = Table {
            windows: Mutex::new(std::collections::BTreeMap::new()),
            making: crate::claims::Claims::new(),
        };
        let queues = AtomicU32::new(4);
        for q in 1..=4 {
            engine.register(&gpu, q);
        }
        let stop = AtomicBool::new(false);
        let began = Instant::now();
        std::thread::scope(|outer| {
            let card = outer.spawn(|| {
                let mut dice = Dice(0x1234_5678_9ABC_DEF1);
                loop {
                    let stopping = stop.load(SeqCst);
                    gpu.step(&world, &mut dice, stopping);
                    if stopping && gpu.drained() {
                        break;
                    }
                    assert!(
                        began.elapsed() < Duration::from_secs(120),
                        "the card never drained its queues"
                    );
                    std::thread::yield_now();
                }
            });
            // The block maker: woken by the asks, it makes blocks with no lock of the pool held (the residency call
            // takes a while) while the threads of the title go on cutting from the others.
            let maker = outer.spawn(|| {
                while !stop.load(SeqCst) {
                    if world.pool.wanted() {
                        world
                            .pool
                            .make_round(|| std::thread::sleep(Duration::from_micros(300)));
                    } else {
                        std::thread::yield_now();
                    }
                }
            });
            let rig = Rig {
                world: &world,
                engine: &engine,
                gpu: &gpu,
                table: &table,
                queues: &queues,
            };
            for round in 0..3u32 {
                std::thread::scope(|inner| {
                    for t in 0..4u32 {
                        let rig = &rig;
                        inner.spawn(move || thread_of_the_title(rig, t, round, 120));
                    }
                });
                // Everything sent is run (the system answers), and then the pieces rest and come again.
                while !gpu.drained() {
                    assert!(
                        began.elapsed() < Duration::from_secs(120),
                        "the queues stand"
                    );
                    std::thread::yield_now();
                }
                world.clock.fetch_add(3000, SeqCst);
            }
            stop.store(true, SeqCst);
            maker.join().unwrap();
            card.join().unwrap();
        });
        let violations = locked(&world.violations).clone();
        assert!(violations.is_empty(), "{violations:#?}");
        engine.reap(&gpu);
        assert_eq!(engine.outstanding(), 0, "every ask is done and let go");
        assert!(
            locked(&world.live).is_empty(),
            "every piece came back to the pool"
        );
        assert!(
            world.recycled.load(SeqCst) > 0,
            "memory was cut again (the model has teeth)"
        );
        assert!(engine.counts[count::ASKED].load(SeqCst) > 0);
        assert!(world.pool.blocks() >= 1);
        eprintln!(
            "{} blocks made; {} asks found none with room and were allocations of their own",
            world.pool.blocks(),
            world.pool.behind()
        );
    }
}

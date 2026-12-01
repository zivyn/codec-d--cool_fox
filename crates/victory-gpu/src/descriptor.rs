//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

pub(crate) mod shapes;
#[cfg(windows)]
pub(crate) mod cache;
#[cfg(windows)]
pub(crate) mod cost;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub(crate) mod lazy;
#[cfg(windows)]
pub(crate) mod lifetimes;
#[cfg(windows)]
pub(crate) mod persist;
#[cfg(windows)]
pub(crate) mod ring;
#[cfg(windows)]
pub(crate) mod runs;
#[cfg(windows)]
pub(crate) mod slots;
#[cfg(windows)]
pub(crate) mod sparse;
#[cfg(windows)]
pub(crate) mod usage;
#[cfg(windows)]
pub(crate) mod window;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                if !self.samplers() {
                    // The heap is known: with `VICTORY_HEAP_EARLY=1` a helper begins to make what the first pass over its
                    // buffer views would make.
                    crate::draw::early::start();
                }
                Some(h)
            })
            .as_ref()
    }

    /// The host heap if it was made already (never makes it: its commit is what a boot needs for its page pool).
    #[cfg(windows)]
    pub(crate) fn host_made(&self) -> Option<&host::HostHeap> {
        self.host.get()?.as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// Makes the host slots of the title's writes left to a round (`VICTORY_BINDLESS_LAZY`) now, on this thread: a pass
    /// that reads what a write notes (the buffers' and textures' sets, the strides, the structures' addresses) calls it
    /// first, so that it sees what the title wrote before it began. Returns how many.
    #[cfg(windows)]
    pub(crate) fn flush_lazy(&self) -> usize {
        let (Some(Some(host)), Some(step)) = (self.host.get(), increment(self.desc.kind)) else {
            return 0;
        };
        let slots = host.lazy_take();
        for &index in &slots {
            host.mirror(index, self.start + u64::from(index) * u64::from(step), false);
        }
        lazy::count(lazy::PASS, slots.len() as u64);
        slots.len()
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let find = cost::stage(cost::Stage::Find);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    drop(find);
    mirror_in(heap, handle, mirror_fast());
}

/// What [`mirror`] does for `handle` once its heap is found (held alive by the caller). With `fast` a heap whose
/// host heap is made is not asked through the lock of the slots written before it was: they were all replayed
/// when it was published.
#[cfg(windows)]
fn mirror_in(heap: &Heap, handle: u64, fast: bool) {
    let Some(index) = heap.index(handle) else {
        return;
    };
    let find = cost::stage(cost::Stage::Find);
    let host = if fast { heap.host.get() } else { None };
    let host = match host {
        Some(host) => host,
        None => {
            let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
            match heap.host.get() {
                None => {
                    pending.push(index);
                    return;
                }
                Some(host) => {
                    drop(pending);
                    host
                }
            }
        }
    };
    drop(find);
    if let Some(host) = host {
        let _mirror = cost::stage(cost::Stage::Mirror);
        // SAFETY: the handle is a descriptor slot in title memory.
        if !heap.samplers() && unsafe { (handle as *const u32).read_unaligned() } == VIEW_TAG {
            host.usage().written(index, host.count());
        }
        // The record is written; the slot is made by a round or a pass (`VICTORY_BINDLESS_LAZY`).
        if lazy_on() && host.lazily(index, handle) {
            return;
        }
        host.mirror(index, handle, false);
    }
}

/// [`mirror`] for `count` descriptors `step` bytes apart from `handle`: with `VICTORY_MIRROR_FAST` the heap is found
/// once for the run (and the host heap's slots are not asked through the lock of the pending ones), not once for each.
#[cfg(windows)]
fn mirror_range(handle: u64, count: u64, step: u64) {
    mirror_range_with(handle, count, step, mirror_fast());
}

#[cfg(windows)]
fn mirror_range_with(handle: u64, count: u64, step: u64, fast: bool) {
    if count == 0 {
        return;
    }
    if count == 1 || step == 0 || !fast {
        for i in 0..count {
            mirror(handle + i * step);
        }
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = handle;
    let end = handle.saturating_add(count * step);
    while at < end {
        let Some(&(_, heap_end, heap_at)) = heaps
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&at))
        else {
            // (Not in a heap of ours: nothing to make, and the next may be.)
            at += step;
            continue;
        };
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes the `SHADER_HEAPS` lock held here.
        let heap = unsafe { &*(heap_at as *const Heap) };
        // The run of this heap: the descriptors that start in it.
        let run_end = end.min(heap_end);
        while at < run_end {
            mirror_in(heap, at, true);
            at += step;
        }
    }
}

/// Whether descriptors are mirrored by runs and without the lock of the pending ones once the host heap is made
/// (`VICTORY_MIRROR_FAST=1`; live in an A/B).
#[cfg(windows)]
fn mirror_fast() -> bool {
    crate::ab::live_flag!("VICTORY_MIRROR_FAST") || lean()
}

/// Whether a title thread's descriptor write does without what it can: the lock of the queue of textures and of the spans
/// of placed textures for a slot that is in neither, the lock of the pending slots, the look at the view a slot never
/// had (`VICTORY_DESC_LEAN=1`; live in an A/B; DESC1).
#[cfg(windows)]
pub(crate) fn lean() -> bool {
    #[cfg(test)]
    if TEST_LEAN.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_DESC_LEAN")
}

/// The tests that set the switch (what lean does must not show in what the heap holds).
#[cfg(all(windows, test))]
pub(crate) static TEST_LEAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a title thread's descriptor write leaves the making of the host slot to a round of the heap sync or to the
/// pass that reads it (`VICTORY_BINDLESS_LAZY=1`; live in an A/B; BIND3). Needs the rounds (`VICTORY_HEAP_SYNC`).
#[cfg(windows)]
fn lazy_on() -> bool {
    lazy::mode() && sync_on()
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The rounds submissions asked the thread for, and those done.
///
/// A round covers every ask made before it began, not one ask: two
/// submissions that begin while a round runs share the next one (a round
/// that begins after an ask sees what the title wrote before it).
#[cfg(windows)]
#[derive(Default)]
struct Rounds {
    asked: u64,
    done: u64,
    /// With `VICTORY_HEAP_FENCE`: the fence the card's queue waits on for the rounds (made on the first wait that needs it,
    /// with the rounds done so far as its value), and the value it was last signalled to.
    fence: Option<windows::Win32::Graphics::Direct3D12::ID3D12Fence>,
    fenced: bool,
    signalled: u64,
}

#[cfg(windows)]
impl Rounds {
    /// A submission asks for a round; the number it waits for.
    fn ask(&mut self) -> u64 {
        self.asked += 1;
        self.asked
    }

    fn pending(&self) -> bool {
        self.done < self.asked
    }

    /// A round begins: it covers the asks up to this one.
    fn begin(&self) -> u64 {
        self.asked
    }

    fn finish(&mut self, covered: u64) {
        self.done = self.done.max(covered);
    }

    /// The fence is there (or, in a test, stands for one) with `done` as its value: from now on every round that ends says
    /// so through [`Rounds::due_signal`].
    fn fence_made(&mut self) {
        self.fenced = true;
        self.signalled = self.done;
    }

    /// The value the fence is to be signalled to now that a round ended, if there is a fence and it has not reached it. The
    /// value only rises: a round covers what the ones before it did.
    fn due_signal(&mut self) -> Option<u64> {
        if self.fenced && self.done > self.signalled {
            self.signalled = self.done;
            Some(self.done)
        } else {
            None
        }
    }

    fn covers(&self, mine: u64) -> bool {
        self.done >= mine
    }
}

/// How many doublings of the wait between early rounds follow rounds that
/// found nothing (`VICTORY_HEAP_SYNC_BACKOFF=<n>`, 2 if not given: up to four
/// times as long; `0`: the same wait always). A round that finds nothing
/// still asks the kernel about the whole heap (and resets what it finds, with
/// a flush of the other processors' translations), and the 4 ms ones went on
/// for the whole of a 190 ms frame of which the title records in 64.
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_HEAP_SYNC_BACKOFF=0` against the 2 of the unset
/// variable: read for each wait, which is only a length of time; the count of quiet rounds is the thread's own.)
#[cfg(windows)]
fn sync_backoff() -> u32 {
    crate::ab::live_value!("VICTORY_HEAP_SYNC_BACKOFF", u32, backoff_steps)
}

/// The steps of [`sync_backoff`] as the text of the variable says (none: 2, at most 6).
#[cfg(any(windows, test))]
fn backoff_steps(text: Option<&str>) -> u32 {
    text.and_then(|v| v.trim().parse().ok()).unwrap_or(2u32).min(6)
}

/// The wait before an early round after `quiet` rounds in a row that found
/// nothing.
#[cfg(windows)]
fn early_wait(every: std::time::Duration, quiet: u32, steps: u32) -> std::time::Duration {
    every * (1u32 << quiet.min(steps))
}

/// A submission has asked for a round that has not begun: an early round
/// leaves what it has not done to it.
#[cfg(windows)]
static SYNC_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<Rounds>, std::sync::Condvar) =
    (std::sync::Mutex::new(Rounds { asked: 0, done: 0, fence: None, fenced: false, signalled: 0 }), std::sync::Condvar::new());

/// Since the last frame line, the thread's rounds: for submissions, early,
/// early ones that found nothing, and the longest for a submission in
/// microseconds.
#[cfg(windows)]
static SYNC_ROUND_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

/// Starts the thread that makes the rounds, once: whether there is one.
#[cfg(windows)]
fn sync_thread() -> bool {
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            use std::sync::atomic::Ordering::Relaxed;
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            crate::cores::prioritize("victory-heap-sync", crate::cores::Role::Helper);
            crate::sched::this_is_a_helper(crate::sched::Helper::HeapSync);
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends: the asks it began with are met.
            struct Over(u64);
            impl Drop for Over {
                fn drop(&mut self) {
                    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                    let before = rounds.done;
                    rounds.finish(self.0);
                    // The card's queue may be waiting for these asks (`VICTORY_HEAP_FENCE`). It is signalled under the lock
                    // that says they are done and that the fence is made, so that a fence made while the round ran is
                    // signalled by it, and one made after has the asks in its first value.
                    if let Some(value) = rounds.due_signal()
                        && let Some(fence) = &rounds.fence
                    {
                        // SAFETY: a fence of ours; the value rises.
                        let _ = unsafe { fence.Signal(value) };
                    }
                    FENCE_STATS[2].fetch_add(rounds.done - before, std::sync::atomic::Ordering::Relaxed);
                    drop(rounds);
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            // Rounds in a row that found nothing.
            let mut quiet = 0u32;
            loop {
                let mut r = rounds();
                let mut asked = r.pending();
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.pending();
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, early_wait(every, quiet, sync_backoff())).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.pending();
                    if over.timed_out() {
                        break;
                    }
                }
                let covers = r.begin();
                SYNC_ASKED.store(false, std::sync::atomic::Ordering::Release);
                drop(r);
                let began = std::time::Instant::now();
                let _over = asked.then(|| {
                    last = began;
                    Over(covers)
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                // (A round that panicked found something, as far as we know.)
                let found = std::panic::catch_unwind(|| sync_round(!asked)).unwrap_or(true);
                quiet = if found { 0 } else { quiet.saturating_add(1) };
                let micros = began.elapsed().as_micros() as u64;
                if asked {
                    SYNC_ROUND_COUNTS[0].fetch_add(1, Relaxed);
                    SYNC_ROUND_COUNTS[3].fetch_max(micros, Relaxed);
                } else {
                    SYNC_ROUND_COUNTS[1].fetch_add(1, Relaxed);
                    SYNC_ROUND_COUNTS[2].fetch_add(u64::from(!found), Relaxed);
                }
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    THREAD.load(std::sync::atomic::Ordering::Acquire)
}

/// A round asked for ahead of a submission's preparing (`VICTORY_HEAPS_EARLY`):
/// the number to wait for ([`SyncedHeaps::asked`]), or 0 if the rounds are not
/// made by a thread of ours. It is asked when the title's call is in the
/// line: a round that begins after it sees all the title wrote before the
/// call, which is all the submission needs, and is made while the thread
/// prepares what is before it.
#[cfg(windows)]
pub(crate) fn ask_round() -> u64 {
    if !sync_aside() || !sync_thread() {
        return 0;
    }
    let mine = {
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        SYNC_ASKED.store(true, std::sync::atomic::Ordering::Release);
        rounds.ask()
    };
    SYNC_ROUNDS.1.notify_all();
    mine
}

#[cfg(windows)]
impl SyncedHeaps {
    /// No round: nothing to wait for (a list that reads no descriptor the title copied into a placed heap,
    /// `VICTORY_PRESENT_THREAD` bit 2).
    pub(crate) fn none() -> Self {
        SyncedHeaps(None)
    }

    /// What a round asked for ahead ([`ask_round`]) is waited for as one begun
    /// now would be.
    pub(crate) fn asked(mine: u64) -> Self {
        SyncedHeaps(Some(mine))
    }
}

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    if !sync_thread() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mine = {
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        SYNC_ASKED.store(true, std::sync::atomic::Ordering::Release);
        rounds.ask()
    };
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        wait_for_rounds(rounds, mine);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Waits, on this thread, until the rounds cover ask `mine`.
#[cfg(windows)]
fn wait_for_rounds(mut rounds: std::sync::MutexGuard<'_, Rounds>, mine: u64) {
    // (Raised to the highest priority while the lane waits for it: `VICTORY_WAIT_BOOST`.)
    let _boost = (!rounds.covers(mine)).then(|| crate::sched::boost(crate::sched::Helper::HeapSync));
    while !rounds.covers(mine) {
        rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
    }
}

/// Whether the card's queue, and not the submitting thread, waits for the heaps' records of a submission sent ahead
/// (`VICTORY_HEAP_FENCE=1`; off by default; live in an A/B). With it a round is also asked for as the submission comes into
/// the line ([`ask_round`], as `VICTORY_HEAPS_EARLY` does).
///
/// The records are what the card reads through the host heap: they have to be made before the lists that index them
/// RUN, not before the thread that prepares them goes on. The thread left a round in the hands of the heap-sync thread and
/// stood at its end, for the 15 rounds of a frame, 6.6 ms of the critical path of the frame, the first round after the
/// title's burst of records the long ones (13 to 27 ms). With the switch the queue is given a wait on a fence the
/// heap-sync thread signals when the round that covers the ask ends; the thread goes on to the next submission. A round
/// covers every ask made before it began, so asks made while one runs share the next: fewer rounds, and a round that was
/// the start of a submission's wait no longer stops the thread that asked.
#[cfg(windows)]
pub(crate) fn fence_on() -> bool {
    crate::ab::live_flag!("VICTORY_HEAP_FENCE")
}

/// Since the last frame line: submissions sent with a wait of the card's queue on a round, submissions whose round was done
/// when they were sent, the asks the rounds covered, and the submissions that waited here as before (no fence could be made).
#[cfg(windows)]
static FENCE_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(windows)]
impl SyncedHeaps {
    /// What the queue of a submission sent ahead is to wait for instead of this thread (`VICTORY_HEAP_FENCE`): the fence and
    /// the value it reaches when the round that covers the ask ends, or none if the round is done already (or there is
    /// no round: they were made in place). The thread does not wait. If no fence can be made it waits as it always did.
    pub(crate) fn for_the_queue(
        mut self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    ) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Fence, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        let mine = self.0.take()?;
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        if rounds.covers(mine) {
            FENCE_STATS[1].fetch_add(1, Relaxed);
            return None;
        }
        if rounds.fence.is_none() {
            // SAFETY: a fence of ours, made with what the rounds have done as its value.
            match unsafe { device.CreateFence::<windows::Win32::Graphics::Direct3D12::ID3D12Fence>(rounds.done, windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE) } {
                Ok(fence) => {
                    rounds.fence = Some(fence);
                    rounds.fence_made();
                }
                Err(e) => {
                    tracing::warn!(error = %e, "no fence for the heaps' records: waiting for them as before");
                    FENCE_STATS[3].fetch_add(1, Relaxed);
                    let began = std::time::Instant::now();
                    wait_for_rounds(rounds, mine);
                    SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                    return None;
                }
            }
        }
        FENCE_STATS[0].fetch_add(1, Relaxed);
        rounds.fence.clone().map(|fence| (fence, mine))
    }
}

/// With the frame line: what [`SyncedHeaps::for_the_queue`] did per frame over `frames`.
#[cfg(windows)]
fn fence_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [queued, found, asks, plain] = [0, 1, 2, 3].map(|i| FENCE_STATS[i].swap(0, Relaxed));
    if queued + found + plain == 0 {
        return;
    }
    tracing::info!(
        "heaps' records waited for by the card's queue (VICTORY_HEAP_FENCE=1): per frame {:.1} submissions sent with a wait on the \
         heap-sync thread's fence, {:.1} whose round was done already, {:.1} that waited here for want of a fence; {:.1} asks \
         covered by the rounds of the frame",
        queued as f64 / frames,
        found as f64 / frames,
        plain as f64 / frames,
        asks as f64 / frames
    );
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
///
/// Whether there was anything to look at: changed pages or records due.
#[cfg(windows)]
pub(crate) fn sync_heaps() -> bool {
    sync_round(false)
}

/// A round of [`sync_heaps`]. An `early` one (the thread's own, between the
/// submissions') also makes the records that fall due in the next frame, and
/// leaves that to a submission's round, a chunk at a time, if one is asked
/// for meanwhile.
///
/// The log of run 3 of integration 2 had 45 ms of rounds a frame, 16 for
/// submissions and 5 early, the longest for a submission 32 to 64 ms, and
/// 28 ms of the 45 in none of the split's parts: one round a frame, the first
/// after the frame changed, held the records that fell due. A record that waited four frames for a draw to read it through a table
/// is made one frame sooner then: made from the record as it stands, as
/// any round does, and a draw that read it in the frame between would have
/// made the same view.
#[cfg(windows)]
fn sync_round(early: bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return false;
    }
    let mut found = false;
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let mut due = 0u64;
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let due_at = frame + u64::from(early);
        let before = host.copied_before(due_at);
        let (mut past, mut past_highest) = (0u64, None::<u32>);
        let log_past_on = past_log();
        let mut past_slots: Vec<u32> = Vec::new();
        found |= !before.is_empty();
        // The writes the title's threads left to a round (`VICTORY_BINDLESS_LAZY`): made here, beside the rest.
        let lazies = host.lazy_take();
        if !lazies.is_empty() {
            found = true;
            let began = std::time::Instant::now();
            let undone = std::sync::Mutex::new(Vec::new());
            let made = std::sync::atomic::AtomicU64::new(0);
            crate::land::each_view(true, lazies.len().div_ceil(SYNC_AT_A_TIME), &|n| {
                let chunk = lazies.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default();
                // (An early round leaves what it has not done to the submission's, as for the records that fell due.)
                if early && SYNC_ASKED.load(std::sync::atomic::Ordering::Acquire) {
                    undone.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(chunk);
                    return;
                }
                for &index in chunk {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
                made.fetch_add(chunk.len() as u64, Relaxed);
            });
            host.lazy_put_back(&undone.into_inner().unwrap_or_else(|e| e.into_inner()));
            lazy::count(lazy::ROUND, made.into_inner());
            lazy::count(lazy::ROUND_NS, since(began));
        }
        let began = std::time::Instant::now();
        let (of_tables, made, left) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::Mutex::new(Vec::new()));
        crate::land::each_view(true, before.len().div_ceil(SYNC_AT_A_TIME), &|n| {
            let chunk = before.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default();
            if early && SYNC_ASKED.load(std::sync::atomic::Ordering::Acquire) {
                left.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(chunk);
                return;
            }
            for &index in chunk {
                if host.copied_tabled(index, due_at) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                    made.fetch_add(1, Relaxed);
                }
            }
        });
        host.copied_requeue(due_at, left.into_inner().unwrap_or_else(|e| e.into_inner()));
        let (of_tables, made) = (of_tables.into_inner(), made.into_inner());
        tabled += of_tables;
        mirrored += made;
        kinds[4] += made;
        due += since(began);
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let began = std::time::Instant::now();
        let taken = written.take(start as usize, end as usize);
        spent[0] += since(began);
        found |= !taken.is_empty();
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for (range_from, range_end) in taken {
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < range_end {
                parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end)));
                page += crate::watch::PAGE;
            }
        }
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(SYNC_PAGES).map(|_| Default::default()).collect();
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            for &(from, to) in parts.chunks(SYNC_PAGES).nth(n).unwrap_or_default() {
                // The page's records are read through the kernel, into a
                // copy: a page the title unmaps meanwhile fails the read
                // where 2,048 reads in place would fault.
                page_bytes.resize(to - from, 0);
                if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                    continue;
                }
                out.pages += 1;
                out.views += u64::from(crate::watch::guarded(from, to));
                out.bytes += (to - from) as u64;
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                if !samplers {
                    let (n, highest) = views_past(
                        &page_bytes,
                        from - start as usize,
                        step,
                        mirrored_count,
                        if log_past_on { Some(&mut out.past_slots) } else { None },
                        &mut |slot| host.usage().found_past(slot),
                    );
                    out.past += n;
                    out.past_highest = out.past_highest.max(highest);
                }
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let Some(records) = page_bytes.get((start + first * step) as usize - from..) else {
                    continue;
                };
                let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                out.looked += count;
                // Only the records that are not the ones last seen
                // there (`host::Copied::changes`).
                changed.clear();
                // SAFETY: the parts are ranges of the heap apart from one
                // another, and only records that lie whole in one are its.
                unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                for &index in &changed {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if !samplers && word(0) == VIEW_TAG {
                        host.usage().found(index);
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            past += part.past;
            past_highest = past_highest.max(part.past_highest);
            past_slots.append(&mut part.past_slots);
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        crate::land::each_view(true, make.len().div_ceil(SYNC_AT_A_TIME), &|n| {
            for &index in make.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        spent[2] += since(began);
        // The views pinned past the host's slots, made again if the title
        // changed their records; those that waited for a table's slot.
        if !samplers {
            host.tail_sync(start, step);
        }
        if let Some(highest) = past_highest {
            past_slots.sort_unstable();
            for &slot in &past_slots {
                log_past(slot, start + u64::from(slot) * step, host.count());
            }
            note_views_past(past, highest, heap.desc.count, host.count());
        }
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making, due]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    found
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// View records the title wrote past the host heap's title slots, and
    /// the highest slot of them ([`views_past`]).
    past: u64,
    past_highest: Option<u32>,
    /// Those slots, with `VICTORY_PAST_LOG=1` (up to [`PAST_SLOTS`] a part).
    past_slots: Vec<u32>,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    usage_line();
    fence_line(frames);
    lazy::line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4, 5].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let rounds = [0, 1, 2, 3].map(|i| SYNC_ROUND_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making, {:.2} making the records that fell due;          rounds of the thread (VICTORY_HEAP_SYNC_BACKOFF={}): {:.1} for submissions, {:.1} early of which {:.1} found nothing,          the longest for a submission {:.2} ms",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames,
        split[5] / 1e6 / frames,
        sync_backoff(),
        rounds[0] / frames,
        rounds[1] / frames,
        rounds[2] / frames,
        rounds[3] / 1000.0
    );
}

/// Says what the title does with each of its big view heaps (the ones of
/// 65,536 slots or more), when it changed since last said ([`usage::Usage`]).
#[cfg(windows)]
fn usage_line() {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if heap.samplers() || heap.desc.count < 1 << 16 {
            continue;
        }
        if let Some(Some(host)) = heap.host.get() {
            host.usage().line(heap.desc.count, host.count(), host.tail_pinned());
        }
    }
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// How many view records lie in the bytes of one changed page of a title view
/// heap past the first `mirrored_count` slots (those the host heap has no slot
/// for: it holds at most 1,000,000 views on NVIDIA, fewer title slots than the
/// title's heap), and the highest slot of them (the first [`PAST_SLOTS`] are
/// added to `slots`, if given). `page_from` is the page's offset in the heap.
/// They are the title's tables' ring (see [`note_views_past`]).
#[cfg(windows)]
fn views_past(
    page: &[u8],
    page_from: usize,
    step: u64,
    mirrored_count: u32,
    mut slots: Option<&mut Vec<u32>>,
    found_at: &mut dyn FnMut(u32),
) -> (u64, Option<u32>) {
    let step = step as usize;
    if step < 4 {
        return (0, None);
    }
    let first = page_from.div_ceil(step).max(mirrored_count as usize);
    let mut found = (0u64, None);
    for slot in first.. {
        let at = slot * step - page_from;
        let Some(record) = page.get(at..at + step) else { break };
        if u32::from_le_bytes([record[0], record[1], record[2], record[3]]) == VIEW_TAG {
            found = (found.0 + 1, Some(slot as u32));
            found_at(slot as u32);
            if let Some(slots) = slots.as_deref_mut()
                && slots.len() < PAST_SLOTS
            {
                slots.push(slot as u32);
            }
        }
    }
    found
}

/// The most slots [`views_past`] keeps a part.
#[cfg(windows)]
const PAST_SLOTS: usize = 4096;

/// Whether each slot of the title past the host heap's is logged once, with
/// what its record names (`VICTORY_PAST_LOG=1`): the first 256 of them.
#[cfg(windows)]
fn past_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAST_LOG").is_some_and(|v| v == "1"))
}

/// Says what the record at `handle`, title slot `slot`, names, once for the
/// slot ([`past_log`]).
#[cfg(windows)]
fn log_past(slot: u32, handle: u64, count: u32) {
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<u32>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= 256 || !seen.insert(slot) {
        return;
    }
    drop(seen);
    let Some([_, i, generation]) = record_at(handle) else { return };
    let kind = match generation >> KIND_SHIFT {
        0 => "table entry",
        CONSTANT => "constant buffer view",
        PLACED => "placed view",
        _ => "unknown",
    };
    let view = view_at(i, generation).map_or_else(|| "gone".to_owned(), |v| format!("{v:?}").chars().take(300).collect());
    tracing::info!(slot, past = slot - count.min(slot), block = slot / 4096, in_block = slot % 4096, "title view past the host heap: {kind}: {view}");
}

/// Says (a few times) that the title wrote views to slots the host heap has
/// none for.
#[cfg(windows)]
fn note_views_past(count: u64, highest: u32, title: u32, host: u32) {
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let total = TOTAL.fetch_add(count, std::sync::atomic::Ordering::Relaxed) + count;
    let before = SEEN.fetch_max(highest, std::sync::atomic::Ordering::Relaxed);
    // First time, then each time it climbs by 16,384 slots.
    if highest >= before.saturating_add(1 << 14) || before == 0 {
        tracing::info!(
            highest,
            total,
            title,
            host,
            "the title keeps view records past the host heap's title slots: its tables' ring spans the whole of its heap, and draws read those tables through snapshots in dynamic slots (VICTORY_PAST_LOG=1 says what they are); a draw that reads one by its index would warn: title slot past the host heap"
        );
    }
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// The title heap that [`hold_view_heap`] has in use (0: none), for `Heap::drop` to wait for.
#[cfg(windows)]
static HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `f` of the title's largest view heap whose host heap is made, if there is one and the registry is not busy (nothing is
/// waited for). The heap is marked in use for `f`, which `Heap::drop` waits for (two seconds at most), so a thread that
/// is not the title's (the idle texture helper, `VICTORY_TEX_AHEAD_IDLE`) can use it for a step without holding the
/// registry's lock, which the calls inside the step may take again.
#[cfg(windows)]
pub(crate) fn hold_view_heap<T>(f: impl FnOnce(&Heap, &host::HostHeap) -> T) -> Option<T> {
    use std::sync::atomic::Ordering::SeqCst;
    let at = {
        let heaps = SHADER_HEAPS.try_read().ok()?;
        let (at, _) = heaps
            .iter()
            // SAFETY: registered heaps are live (removed when dropped).
            .map(|&(_, _, at)| (at, unsafe { &*(at as *const Heap) }))
            .filter(|(_, heap)| !heap.samplers())
            .filter_map(|(at, heap)| Some((at, heap.host.get()?.as_ref()?.count())))
            .max_by_key(|&(_, count)| count)?;
        // (Set while the registry is held shared: `Heap::drop` takes it alone before it looks at the mark.)
        HELD.store(at, SeqCst);
        at
    };
    // SAFETY: the mark above keeps `Heap::drop` from finishing while this runs.
    let heap = unsafe { &*(at as *const Heap) };
    let out = heap.host.get().and_then(|h| h.as_ref()).map(|host| f(heap, host));
    HELD.store(0, SeqCst);
    out
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

/// [`constant_slot`] for several slots of one heap, `(index, gpu, size)` each,
/// in order (`VICTORY_LEAN_STEPS`): the buffer is held once for all of them
/// (a slot that already shows it takes no hold), and the heaps are looked at
/// once for each sixty-four slots, with their lock held for those (as it is
/// for each by [`constant_slot`]: a thread that wants the lock to change the
/// heaps is not kept waiting for thousands of slots).
#[cfg(windows)]
pub(crate) fn constant_slots(
    heap: usize,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    slots: impl Iterator<Item = (u32, u64, u32)>,
) {
    const CHUNK: usize = 64;
    let held = Some(buffer.clone());
    let mut slots = slots.peekable();
    while slots.peek().is_some() {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            for (index, gpu, size) in slots.by_ref().take(CHUNK) {
                host.constant_at_held(index, buffer, &held, gpu, size);
            }
        } else {
            // (A heap that is gone: nothing can read the slots.)
            return;
        }
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        #[cfg(windows)]
        if let Some(written) = &self.written {
            let (from, to) = written.range();
            crate::watch::heap_dropped(from, to);
        }
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        drop(heaps);
        // A step of the idle texture helper that uses this heap is let finish (it marked it under the registry's lock).
        #[cfg(windows)]
        {
            let waited = std::time::Instant::now();
            while HELD.load(std::sync::atomic::Ordering::SeqCst) == at
                && waited.elapsed() < std::time::Duration::from_secs(2)
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Rtv);
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Dsv);
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, each kept once ([`shapes::Shapes`]).
    shapes: shapes::Shapes,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: shapes::Shapes::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// Whether a thread keeps the shapes it asked for ([`shape_known`]; `VICTORY_SHAPE_CACHE=1`, live in an A/B).
fn shape_cache() -> bool {
    crate::ab::live_flag!("VICTORY_SHAPE_CACHE")
}

/// Shapes a thread keeps: a number never changes once a shape has it (the table only grows), so what a thread
/// found stays true. A direct-mapped table of 128 by a hash of the shape.
const SHAPE_KEPT: usize = 128;

type ShapeKept = [Option<(Shape, u32)>; SHAPE_KEPT];

thread_local! {
    static SHAPES_SEEN: std::cell::RefCell<ShapeKept> = const { std::cell::RefCell::new([const { None }; SHAPE_KEPT]) };
}

/// Where in [`ShapeKept`] `shape` goes (the top bits of a multiplicative hash of all its words).
fn shape_slot(shape: &Shape) -> usize {
    let mut h = u64::from(shape.0);
    for &word in shape.1.iter().chain(shape.2.iter()) {
        h = (h.rotate_left(5) ^ u64::from(word)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    (h >> 57) as usize % SHAPE_KEPT
}

/// The number of `shape` (a new one if it has none), from what this thread kept when it can: the table of shapes
/// is asked for each view of placed memory the title makes, from several threads, under one lock.
fn shape_known(shape: &Shape) -> Option<u32> {
    let slot = shape_slot(shape);
    let kept = SHAPES_SEEN.with_borrow(|seen| match &seen[slot] {
        Some((kept, number)) if kept == shape => Some(*number),
        _ => None,
    });
    if kept.is_some() {
        return kept;
    }
    let known = views_read().shapes.get(shape);
    let number = known.or_else(|| views_write().shape(*shape))?;
    SHAPES_SEEN.with_borrow_mut(|seen| seen[slot] = Some((*shape, number)));
    Some(number)
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        self.shapes.number(shape, SHAPES)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.at((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        VIEWS_CHANGED.changed(i);
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let shape = if shape_cache() {
                        shape_known(&shape)
                    } else {
                        let known = views_read().shapes.get(&shape);
                        known.or_else(|| views_write().shape(shape))
                    };
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.bytes(),
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    // (Textures whose memory was asked for without waiting, VICTORY_TEX_RESIDENT_ASYNC, that the system has made
    // resident since: their slots are made now, not before.)
    crate::resource::settle_pending();
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    #[cfg(windows)]
    let words = cost::stage(cost::Stage::Words);
    let [i, generation] = words_for(view);
    #[cfg(windows)]
    drop(words);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // The entries freed, with the generation they had: the descriptors the shared store made for them go (`VICTORY_BINDLESS`).
    #[cfg(windows)]
    let mut dead = Vec::new();
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        VIEWS_CHANGED.changed(i);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        #[cfg(windows)]
        dead.push((i, generation));
    }
    #[cfg(windows)]
    {
        drop(views);
        host::forget_shared(&dead);
    }
}

/// Entries of the table of views that were freed or made another view ([`crate::viewat`]).
static VIEWS_CHANGED: crate::viewat::Log = crate::viewat::Log::new();

thread_local! {
    /// What this thread read from the table of views and has not been told changed.
    static NEAR: std::cell::RefCell<crate::viewat::Near> = const { std::cell::RefCell::new(crate::viewat::Near::new()) };
}

/// Whether a thread answers `view_at` from a table of its own where it can (`VICTORY_VIEW_AT_CACHE=1`; off by default).
fn view_at_near() -> bool {
    crate::ab::live_flag!("VICTORY_VIEW_AT_CACHE")
}

/// [`view_at`] for a table entry, without the lock of the table when this thread read it before and nobody changed it.
fn entry_near(i: u32, generation: u32) -> Option<View> {
    if let Some(view) = NEAR.with(|n| n.borrow_mut().get(&VIEWS_CHANGED, i, generation)) {
        return Some(view);
    }
    let view = {
        let views = views_read();
        let (view, current) = views.list.get(i as usize)?;
        if *current != generation {
            return None;
        }
        view.clone()
    };
    NEAR.with(|n| n.borrow_mut().put(i, generation, &view));
    Some(view)
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    let _time = crate::opcost::time(crate::opcost::Op::ViewAt);
    match generation >> KIND_SHIFT {
        0 if view_at_near() => entry_near(i, generation),
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// Whether the record words `i` and `generation` still name the view they named: an entry of the table of views keeps its
/// generation until it is freed, and a view the words hold whole (a constant buffer, placed memory) cannot be freed.
#[cfg(windows)]
pub(crate) fn entry_is_current(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => views_read().list.get(i as usize).is_some_and(|(_, current)| *current == generation),
        _ => true,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
///
/// A null `desc` writes a null CBV (`Constant(0, 0)`), matching D3D12's
/// `CreateConstantBufferView` with a null description. Leaving the slot
/// untouched would keep a stale view active.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Cbv);
    let view = match words(desc) {
        Some([lo, hi, size, _]) => {
            let address = u64::from(lo) | u64::from(hi) << 32;
            View::Constant(address, size)
        }
        None => View::Constant(0, 0),
    };
    record(handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Srv);
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Uav);
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::PlacedSrv);
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::PlacedUav);
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Sampler);
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::SamplerX);
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::CopySimple);
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    #[cfg(windows)]
    _call.slots(u64::from(count));
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        mirror_range(dst, u64::from(count), step);
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let _own = crate::crit::own::scope(crate::crit::own::Cat::Descriptor);
    #[cfg(windows)]
    let _call = cost::call(cost::Kind::Copy);
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if let Some(written) = &heap.written {
        // (A placed heap the title writes as bytes: its blocks are named for private memory, `VICTORY_HEAP_PRIVATE`.)
        let (from, to) = written.range();
        crate::watch::heap_created(from, to);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(all(test, windows))]
mod gate_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    /// Views the title writes past the host heap's title slots are found
    /// by slot, whatever the page's offset.
    #[cfg(windows)]
    #[test]
    fn views_past_the_host_heap_are_counted() {
        let step = 32usize;
        let record = |tag: u32| {
            let mut r = vec![0u8; step];
            r[..4].copy_from_slice(&tag.to_le_bytes());
            r
        };
        // A page of eight slots starting at slot 10: 12 (a view) is
        // before the limit of 14, 14 and 17 are views, 15 holds none.
        let mut page = Vec::new();
        for slot in 10..18u32 {
            page.extend(record(if matches!(slot, 12 | 14 | 17) { VIEW_TAG } else { 0 }));
        }
        let mut slots = Vec::new();
        assert_eq!(views_past(&page, 10 * step, step as u64, 14, Some(&mut slots), &mut |_| {}), (2, Some(17)));
        assert_eq!(slots, [14, 17]);
        assert_eq!(views_past(&page, 10 * step, step as u64, 18, None, &mut |_| {}), (0, None));
        assert_eq!(views_past(&page, 10 * step, step as u64, 0, None, &mut |_| {}), (3, Some(17)));
        // A page that does not start on a record: the first whole one counts
        // and a cut-off last one does not.
        let mut seen = Vec::new();
        assert_eq!(views_past(&page[8..page.len() - 8], 10 * step + 8, step as u64, 0, None, &mut |s| seen.push(s)), (2, Some(14)));
        assert_eq!(seen, [12, 14], "every slot found is told");
    }

    /// A round covers every ask made before it began, and only those.
    #[cfg(windows)]
    #[test]
    fn a_round_meets_the_asks_made_before_it_began() {
        let mut rounds = Rounds::default();
        assert!(!rounds.pending());
        let first = rounds.ask();
        // The round begins; two more submissions ask while it runs.
        let covers = rounds.begin();
        let (second, third) = (rounds.ask(), rounds.ask());
        rounds.finish(covers);
        assert!(rounds.covers(first));
        assert!(!rounds.covers(second) && !rounds.covers(third), "asked after the round began: it may have missed their records");
        assert!(rounds.pending());
        // One round for both of them, not one each.
        let covers = rounds.begin();
        rounds.finish(covers);
        assert!(rounds.covers(second) && rounds.covers(third));
        assert!(!rounds.pending());
        // A round that finishes late does not take back what a later one met.
        rounds.finish(first);
        assert!(rounds.covers(third));
    }

    /// Early rounds wait longer after rounds that found nothing, up to a limit.
    #[cfg(windows)]
    #[test]
    fn early_rounds_back_off_while_nothing_is_found() {
        let every = std::time::Duration::from_millis(4);
        let waits: Vec<u128> = (0..6).map(|quiet| early_wait(every, quiet, 2).as_millis()).collect();
        assert_eq!(waits, [4, 8, 16, 16, 16, 16]);
        assert!((0..6).all(|quiet| early_wait(every, quiet, 0) == every), "no steps: the same wait always");
        // The text of the variable, as `VICTORY_AB` gives it in its phases (unset against `=0`).
        assert_eq!([None, Some("0"), Some(" 3 "), Some("9"), Some("x")].map(backoff_steps), [2, 0, 3, 6, 2]);
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Mirroring a run of descriptors asks each slot of the run once, in order, whichever way it is done, and
    /// leaves out what is not in the heap: before it, after it.
    #[cfg(windows)]
    #[test]
    fn a_run_of_descriptors_is_mirrored_slot_by_slot_as_one_by_one() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 32,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 32 * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        let start = memory as u64;
        let pending = || std::mem::take(&mut *heap(h).pending.lock().unwrap());
        // Nothing written yet: the host heap is not made, so each slot waits in `pending`.
        pending();
        for (at, count, want) in [
            (start + 5 * 32, 4u64, vec![5u32, 6, 7, 8]),
            (start + 5 * 32, 1, vec![5]),
            (start, 32, (0..32).collect()),
            // Two slots before the heap, and two of it.
            (start - 2 * 32, 4, vec![0, 1]),
            // Two slots at the end, and two past it.
            (start + 30 * 32, 4, vec![30, 31]),
            (start + 33 * 32, 3, vec![]),
        ] {
            for fast in [false, true] {
                mirror_range_with(at, count, 32, fast);
                assert_eq!(pending(), want, "from {at:#x}, {count} slots, fast {fast}");
            }
        }
        // The same for one at a time, as `copy_simple` did.
        for i in 0..32 {
            mirror(start + i * 32);
        }
        assert_eq!(pending(), (0..32).collect::<Vec<u32>>());
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// With `VICTORY_BINDLESS_LAZY` a title thread's write leaves the host slot alone (the descriptor a list already
    /// recorded read stays in it) and a round, a pass or a draw makes it from the record: the same state at the end as
    /// the write that mirrors at once leaves, for a view, a view over a view, a null (zeros copied over a view) and the
    /// same record again.
    #[cfg(windows)]
    #[test]
    fn a_lazy_write_leaves_the_slot_to_a_round_and_ends_as_the_eager_write_does() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        type States = (Vec<bool>, Vec<bool>);
        // Slot states (made or not) before and after the heap's flush, for the same writes made lazily or not.
        let run = |deferred: bool| -> Option<States> {
            let memory = unsafe {
                VirtualAlloc(std::ptr::null(), crate::watch::PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            };
            assert!(!memory.is_null());
            let desc = HeapDesc { kind: VIEWS_KIND, count: 32, flags: SHADER_VISIBLE, nodes: 1 };
            let mut h: This = std::ptr::null();
            assert_eq!(create(desc, Placement { address: memory as u64, size: 32 * 32 }, &mut h), S_OK);
            let at = |i: u64| memory as u64 + i * 32;
            let made = || -> Option<Vec<bool>> { heap(h).host().map(|host| (0..32).map(|i| host.made(i)).collect()) };
            let result = (|| {
                let host = heap(h).host()?;
                let null = std::ptr::null();
                // The first writes, made at once in both: a view in slots 5, 6 and 8.
                for i in [5, 6, 8] {
                    create_srv(null, null, std::ptr::null(), at(i));
                }
                heap(h).flush_lazy();
                assert_eq!(&made()?[5..9], [true, true, false, true]);
                lazy::TEST_LAZY.with(|c| c.set(Some(deferred)));
                // A constant buffer view over 5 (it is read by draws: no host view of its own), zeros over 6 (a null), the
                // record 8 holds again, a view in 7 and in 9.
                create_cbv(null, &[0x1000, 1, 256, 0], at(5));
                let mut zeros = [0u64; 4];
                copy_simple(null, 1, at(6), zeros.as_mut_ptr() as u64, 0);
                create_srv(null, null, std::ptr::null(), at(8));
                create_srv(null, null, std::ptr::null(), at(7));
                create_srv(null, null, std::ptr::null(), at(9));
                // A draw that reads slot 9 through a table makes it from the record, with no round before it.
                assert_eq!(host.mirror(9, at(9), true), Some(View::Shader(0, None)));
                lazy::TEST_LAZY.with(|c| c.set(None));
                let before = made()?;
                heap(h).flush_lazy();
                assert!(host.lazy_take().is_empty(), "nothing is left dirty");
                Some((before, made()?))
            })();
            lazy::TEST_LAZY.with(|c| c.set(None));
            slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            // SAFETY: this allocation belongs to the test.
            unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
            result
        };
        let (Some(eager), Some(late)) = (run(false), run(true)) else {
            return; // no host GPU
        };
        let slots = 5..10;
        // Made at once: 5 and 6 no longer show a view, 7 and 9 do, 8 does.
        assert_eq!(eager.0[slots.clone()], [false, false, true, true, true], "eager");
        // Left alone by the writes: 5 and 6 still show what they showed, 7 is not made, 9 was made by the draw.
        assert_eq!(late.0[slots.clone()], [true, true, false, true, true], "lazy, before the flush");
        // And the same after it.
        assert_eq!(eager.1, late.1);
        assert_eq!(late.1[slots], [false, false, true, true, true], "lazy, after the flush");
    }

    /// A shape a thread kept is the number the table gave it, for this thread and for another, and a new shape
    /// gets a new number.
    #[test]
    fn the_shapes_a_thread_keeps_are_the_numbers_of_the_table() {
        let shape = |seed: u32, unordered: bool| -> Shape {
            (unordered, std::array::from_fn(|k| 0x5ee1_0000 + seed * 64 + k as u32), std::array::from_fn(|k| 0x7a71_0000 + seed + k as u32))
        };
        let numbers: Vec<u32> = (0..300)
            .map(|n| shape_known(&shape(n, n.is_multiple_of(2))).expect("room for shapes"))
            .collect();
        // 300 shapes through a table of 128 places: every one is found again, kept or not, with its number.
        for round in 0..2 {
            for (n, &number) in numbers.iter().enumerate() {
                let n = n as u32;
                assert_eq!(shape_known(&shape(n, n.is_multiple_of(2))), Some(number), "round {round}");
                assert_eq!(VIEWS.read().unwrap().shapes.get(&shape(n, n.is_multiple_of(2))), Some(number));
            }
        }
        let mut distinct = numbers.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 300, "a number for each shape");
        let seen_elsewhere = std::thread::spawn(move || {
            (0..300u32).map(|n| shape_known(&shape(n, n.is_multiple_of(2)))).collect::<Vec<_>>()
        })
        .join()
        .unwrap();
        assert_eq!(seen_elsewhere, numbers.iter().map(|&n| Some(n)).collect::<Vec<_>>());
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}

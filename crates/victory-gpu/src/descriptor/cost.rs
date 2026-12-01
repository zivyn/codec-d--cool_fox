//! What the descriptor calls of the title's threads cost, by call and by stage (`VICTORY_TITLE_OWN=1`, with
//! `VICTORY_CRIT`; DESC1).
//!
//! TITLE6 booked all of them as one family ("descriptors (create, copy)": 114 thread-ms a frame in 19,958 calls). This
//! says which call it is (create of a constant buffer view, of a shader view of memory the title placed, of an object, a
//! sampler, a render target; a copy of one run, a copy of ranges) and, inside the mirroring each of them ends in, where
//! the time goes: the lookup of the heap, the wait for the lock of the slot, the notes the slot's view leaves for the
//! passes (the queue of textures, the spans of placed textures: each behind a lock all threads share), the host view
//! made (or taken from the cache of made ones), the null view a slot left for a draw gets, the resource the slot keeps.
//!
//! Only numbered title threads are counted (`own::title_thread`); the numbers are wall time (performance counter
//! ticks), inclusive: a stage that holds another says so by its name (`notes` holds the waits for the two locks that
//! are in it), and `copy` holds the `copy_simple` calls it makes. Off, a call or a stage is one load of a flag.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The title's entry points that write descriptors.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Kind {
    Cbv,
    Srv,
    Uav,
    PlacedSrv,
    PlacedUav,
    Sampler,
    SamplerX,
    Rtv,
    Dsv,
    CopySimple,
    Copy,
}

const KINDS: usize = 11;
const KIND_NAMES: [&str; KINDS] = [
    "create_cbv",
    "create_srv",
    "create_uav",
    "create_placed_srv",
    "create_placed_uav",
    "create_sampler",
    "create_sampler_x",
    "create_rtv",
    "create_dsv (holds its rtv)",
    "copy_simple",
    "copy (holds its copy_simples)",
];

/// The parts of a descriptor call.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Stage {
    /// The record's words (`words_for`: the table of views, the shapes).
    Words,
    /// Finding the heap the handle lies in and, without `VICTORY_MIRROR_FAST`, the lock of the slots written before
    /// the host heap was made.
    Find,
    /// The host heap's `mirror` of one slot, whole.
    Mirror,
    /// A slot whose record was made from already (nothing to do).
    Quick,
    /// Waits for the lock of the slot (only a lock that had to be waited for; calls are those waits).
    MadeWait,
    /// `note_buffer`: what the slot's view leaves for the passes, whole.
    Notes,
    /// Waits for the lock of the queue of textures (inside `Notes`).
    TexturesWait,
    /// Waits for the lock of the spans of placed textures (inside `Notes`).
    PlacedWait,
    /// Notes the lean path did without a lock: the queue of textures, the spans.
    Lean,
    /// The host view made, or taken from the cache.
    Make,
    /// The null view of a slot that is left for a draw, and its copy into the heap.
    Null,
    /// What the slot keeps ("the resource it shows").
    Keep,
    /// A view found in the cache of made ones (calls; the ticks are the copy).
    CacheHit,
    /// A view looked for there and not found, or found for another copy of the texture (calls).
    CacheMiss,
    /// A view put there (calls; the ticks are the copy).
    CacheStore,
}

const STAGES: usize = 15;
const STAGE_NAMES: [&str; STAGES] = [
    "record words",
    "find the heap",
    "mirror of a slot",
    "slot made already",
    "waits for the slot's lock",
    "notes for the passes",
    "waits for the queue of textures",
    "waits for the spans of placed textures",
    "notes done without a lock",
    "host view made",
    "null view and its copy",
    "what the slot keeps",
    "cache hits",
    "cache misses",
    "cache stores",
];

static CALLS: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];
static PARTS: [[AtomicU64; 2]; STAGES] = [const { [const { AtomicU64::new(0) }; 2] }; STAGES];

/// The call is timed until the guard drops.
pub(crate) struct Call {
    kind: usize,
    began: u64,
}

#[inline]
pub(crate) fn call(kind: Kind) -> Call {
    if !crate::crit::own::title_thread() {
        return Call { kind: 0, began: 0 };
    }
    Call { kind: kind as usize, began: crate::crit::ticks().max(1) }
}

impl Call {
    /// Slots the call wrote (a copy's descriptors).
    #[inline]
    pub(crate) fn slots(&self, n: u64) {
        if self.began != 0 {
            CALLS[self.kind][2].fetch_add(n, Relaxed);
        }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        if self.began != 0 {
            let spent = crate::crit::ticks().saturating_sub(self.began);
            CALLS[self.kind][0].fetch_add(1, Relaxed);
            CALLS[self.kind][1].fetch_add(spent, Relaxed);
        }
    }
}

/// The stage is timed until the guard drops.
pub(crate) struct Timed {
    stage: usize,
    began: u64,
}

#[inline]
pub(crate) fn stage(stage: Stage) -> Timed {
    if !crate::crit::own::title_thread() {
        return Timed { stage: 0, began: 0 };
    }
    Timed { stage: stage as usize, began: crate::crit::ticks().max(1) }
}

impl Drop for Timed {
    fn drop(&mut self) {
        if self.began != 0 {
            add(self.stage, crate::crit::ticks().saturating_sub(self.began));
        }
    }
}

fn add(stage: usize, ticks: u64) {
    PARTS[stage][0].fetch_add(1, Relaxed);
    PARTS[stage][1].fetch_add(ticks, Relaxed);
}

/// A count of `stage` with no time (the thread is a title thread).
#[inline]
pub(crate) fn count(stage: Stage) {
    if crate::crit::own::title_thread() {
        add(stage as usize, 0);
    }
}

/// Takes `lock`; if it had to be waited for by a title thread, the wait is booked to `stage`.
#[inline]
pub(crate) fn lock<'a, T>(lock: &'a std::sync::Mutex<T>, stage: Stage) -> std::sync::MutexGuard<'a, T> {
    if !crate::crit::own::title_thread() {
        return lock.lock().unwrap_or_else(|e| e.into_inner());
    }
    match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = crate::crit::ticks();
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            add(stage as usize, crate::crit::ticks().saturating_sub(began));
            guard
        }
    }
}

/// Threads blocked on the lock of the queue of textures now ([`textures_lock`]): the walk over the queue made in pieces
/// (`VICTORY_TEXQ_CHUNK`) waits for them between its pieces.
static TEXTURES_WANTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether a thread is blocked on the lock of the queue of textures.
#[inline]
pub(crate) fn textures_wanted() -> bool {
    TEXTURES_WANTED.load(Relaxed) != 0
}

/// Takes the lock of the queue of textures: as [`lock`] for a title thread (a wait is booked to the stage), and a thread
/// of any kind that has to wait is counted while it does.
#[inline]
pub(crate) fn textures_lock<T>(lock: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            TEXTURES_WANTED.fetch_add(1, Relaxed);
            let title = crate::crit::own::title_thread();
            let began = if title { crate::crit::ticks() } else { 0 };
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            TEXTURES_WANTED.fetch_sub(1, Relaxed);
            if title {
                add(Stage::TexturesWait as usize, crate::crit::ticks().saturating_sub(began));
            }
            guard
        }
    }
}

/// The walks of the queue of textures made in pieces: walks, pieces, nanoseconds in all, the longest piece held, and
/// the nanoseconds the walk gave to a thread that was blocked (`VICTORY_TEXQ_CHUNK`).
static TEXQ: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(crate) fn texq_walk(pieces: u64, ns: u64, longest: u64, gave: u64) {
    TEXQ[0].fetch_add(1, Relaxed);
    TEXQ[1].fetch_add(pieces, Relaxed);
    TEXQ[2].fetch_add(ns, Relaxed);
    TEXQ[3].fetch_max(longest, Relaxed);
    TEXQ[4].fetch_add(gave, Relaxed);
}

/// Who held a slot's lock when a title thread had to wait for it: title threads, list translators, the lane, other
/// threads of ours, other threads (0: nobody had it by the time it was looked at).
const WHO: [&str; 6] = ["nobody", "a title thread", "a list translator", "the lane", "another thread of ours", "another"];
static HELD_BY: [[AtomicU64; 3]; 6] = [const { [const { AtomicU64::new(0) }; 3] }; 6];

/// Waits of title threads for a slot's lock by who held it and by the waiter's own priority at the time (`VICTORY_TITLE_BOOST`
/// raises it: the pilot reads whether the waits behind the translators and the lane grow when the waiter is above them):
/// count and ticks. The priority is -2 to +2 (beyond: the nearest), then one more for a read that failed.
static HELD_PRIO: [[[AtomicU64; 2]; 6]; 6] = [const { [const { [const { AtomicU64::new(0) }; 2] }; 6] }; 6];
const PRIO_NAMES: [&str; 6] = ["<=-2", "-1", "normal", "+1", ">=+2", "unknown"];

/// The calling thread's priority as an index of [`HELD_PRIO`]'s second level.
fn priority_slot() -> usize {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    // SAFETY: a plain query on the pseudo handle of the calling thread.
    let p = unsafe { GetThreadPriority(GetCurrentThread()) };
    prio_index(p)
}

fn prio_index(priority: i32) -> usize {
    // (0x7fffffff is the call's error value.)
    if priority == i32::MAX { 5 } else { (priority.clamp(-2, 2) + 2) as usize }
}

fn who_am_i() -> u8 {
    thread_local! {
        static WHO_AM_I: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    WHO_AM_I.with(|c| {
        if c.get() == 0 {
            let class = if crate::crit::own::title_thread() {
                1
            } else {
                match std::thread::current().name() {
                    Some(n) if n.starts_with("victory-list") => 2,
                    Some("victory-submit") => 3,
                    Some(n) if n.starts_with("victory-") => 4,
                    _ => 5,
                }
            };
            c.set(class);
        }
        c.get()
    })
}

/// The entry points that hold a slot's lock (`HostHeap::*`), for the hold-time counters and for the name of who a title
/// thread waited behind.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Site {
    Mirror,
    Flip,
    Publish,
    ShowLater,
    Gone,
    Remade,
    MadeFrom,
}

const SITES: [&str; 7] = ["mirror", "flip", "publish", "show_later", "gone", "remade", "made_from"];

/// Edges of the hold-time histogram, in microseconds: a hold is in the first bucket whose edge it does not pass (the last
/// bucket holds the rest).
const EDGES_US: [u64; 6] = [5, 20, 100, 500, 1000, 2000];
static HOLD_N: [[AtomicU64; 7]; 6] = [const { [const { AtomicU64::new(0) }; 7] }; 6];
static HOLD_T: [[AtomicU64; 7]; 6] = [const { [const { AtomicU64::new(0) }; 7] }; 6];
/// By entry point: holds of 0.5 ms and longer (count, ticks, the longest).
static LONG: [[AtomicU64; 3]; 7] = [const { [const { AtomicU64::new(0) }; 3] }; 7];
/// `VICTORY_SLOT_ASIDE`: [made ahead outside the lock, ticks that took, a writer that found its record gone by the time
/// it had the lock, retirements held back until the lock was let go, flips whose checks were made before the lock].
static ASIDE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Index of a counter of [`ASIDE`].
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Aside {
    Warmed,
    WarmTicks,
    Stale,
    Deferred,
    Hoisted,
}

#[inline]
pub(crate) fn aside_add(what: Aside, n: u64) {
    ASIDE[what as usize].fetch_add(n, Relaxed);
}

/// What a thread has to let go after the last slot lock it holds is let go (`VICTORY_SLOT_ASIDE`): the resources a slot
/// stopped showing, which are retired by the thread that replaced them (a release of the last reference of a resource
/// is a driver call).
pub(crate) struct Later<T> {
    depth: u32,
    items: Vec<T>,
    /// The vector of the last batch, given back ([`Later::give_back`]): the next batch does not allocate.
    spare: Vec<T>,
}

impl<T> Later<T> {
    pub(crate) const fn new() -> Self {
        Later { depth: 0, items: Vec::new(), spare: Vec::new() }
    }

    /// A lock is taken that holds `put`s back.
    pub(crate) fn enter(&mut self) {
        self.depth += 1;
    }

    /// `item` is held back if a lock is held; else it is given back to be dealt with now.
    pub(crate) fn put(&mut self, item: T) -> Option<T> {
        if self.depth == 0 {
            return Some(item);
        }
        self.items.push(item);
        None
    }

    /// A lock is let go: what was held back, when it was the last.
    pub(crate) fn leave(&mut self) -> Vec<T> {
        self.depth = self.depth.saturating_sub(1);
        if self.depth == 0 && !self.items.is_empty() {
            std::mem::replace(&mut self.items, std::mem::take(&mut self.spare))
        } else {
            Vec::new()
        }
    }

    /// The vector [`Later::leave`] gave, emptied, to be used again.
    pub(crate) fn give_back(&mut self, mut batch: Vec<T>) {
        batch.clear();
        if batch.capacity() > self.spare.capacity() {
            self.spare = batch;
        }
    }

    #[cfg(test)]
    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }
}

thread_local! {
    static LATER: std::cell::RefCell<Later<windows::Win32::Graphics::Direct3D12::ID3D12Resource>> =
        const { std::cell::RefCell::new(Later::new()) };
}

/// `old` is retired now, or, when this thread holds a slot lock taken with `VICTORY_SLOT_ASIDE`, when it lets the last
/// of them go.
pub(crate) fn retire_later(old: windows::Win32::Graphics::Direct3D12::ID3D12Resource) {
    let mut old = Some(old);
    // (A thread that is ending has no place to hold it: it is retired here.)
    let _ = LATER.try_with(|l| {
        if let Some(back) = old.take().and_then(|o| l.borrow_mut().put(o)) {
            old = Some(back);
        } else {
            aside_add(Aside::Deferred, 1);
        }
    });
    if let Some(old) = old {
        crate::host::retire_resource(old);
    }
}

/// A slot's lock, held. Counts how long (by who held it and by entry point, with `VICTORY_TITLE_OWN`) and, when taken
/// `aside` (`VICTORY_SLOT_ASIDE`), lets go what the slot stopped showing only after it is let go.
pub(crate) struct MadeGuard<'a> {
    guard: std::mem::ManuallyDrop<std::sync::MutexGuard<'a, ()>>,
    began: u64,
    who: u8,
    site: Site,
    aside: bool,
}

impl Drop for MadeGuard<'_> {
    fn drop(&mut self) {
        if self.began != 0 {
            let ticks = crate::crit::ticks().saturating_sub(self.began);
            let us = crate::crit::own::ticks_us(ticks);
            let bucket = EDGES_US.iter().position(|&e| us <= e).unwrap_or(EDGES_US.len());
            let who = self.who.min(5) as usize;
            HOLD_N[who][bucket].fetch_add(1, Relaxed);
            HOLD_T[who][bucket].fetch_add(ticks, Relaxed);
            if us >= 500 {
                let l = &LONG[self.site as usize];
                l[0].fetch_add(1, Relaxed);
                l[1].fetch_add(ticks, Relaxed);
                l[2].fetch_max(ticks, Relaxed);
            }
        }
        // SAFETY: dropped once, here; nothing touches the guard after.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.guard) };
        if self.aside {
            let mut items = LATER.try_with(|l| l.borrow_mut().leave()).unwrap_or_default();
            if !items.is_empty() {
                for old in items.drain(..) {
                    crate::host::retire_resource(old);
                }
                let _ = LATER.try_with(|l| l.borrow_mut().give_back(items));
            }
        }
    }
}

/// Takes a slot's lock; `holder` says who took it last (set after the lock is taken, with `VICTORY_TITLE_OWN`: the class
/// of thread and the entry point), and a wait of a title thread is booked to the stage and to the holder it found.
#[inline]
pub(crate) fn made_lock<'a>(
    lock: &'a std::sync::Mutex<()>,
    holder: &std::sync::atomic::AtomicU8,
    site: Site,
    aside: bool,
) -> MadeGuard<'a> {
    if aside {
        let _ = LATER.try_with(|l| l.borrow_mut().enter());
    }
    if !crate::crit::own::on() {
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        return MadeGuard { guard: std::mem::ManuallyDrop::new(guard), began: 0, who: 0, site, aside };
    }
    let guard = match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let title = crate::crit::own::title_thread();
            let (began, by) = if title { (crate::crit::ticks(), holder.load(Relaxed)) } else { (0, 0) };
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if title {
                let waited = crate::crit::ticks().saturating_sub(began);
                add(Stage::MadeWait as usize, waited);
                let h = &HELD_BY[(by & 7).min(5) as usize];
                h[0].fetch_add(1, Relaxed);
                h[1].fetch_add(waited, Relaxed);
                h[2].fetch_max(waited, Relaxed);
                // (After the wait: the read of the priority does not lengthen it.)
                let hp = &HELD_PRIO[(by & 7).min(5) as usize][priority_slot()];
                hp[0].fetch_add(1, Relaxed);
                hp[1].fetch_add(waited, Relaxed);
                if by & 7 != 0 {
                    let s = &BEHIND[((by >> 3) as usize).min(SITES.len() - 1)];
                    s[0].fetch_add(1, Relaxed);
                    s[1].fetch_add(waited, Relaxed);
                }
            }
            guard
        }
    };
    let who = who_am_i();
    holder.store(who | (site as u8) << 3, Relaxed);
    MadeGuard { guard: std::mem::ManuallyDrop::new(guard), began: crate::crit::ticks(), who, site, aside }
}

/// Waits of title threads by the entry point of the holder (count, ticks).
static BEHIND: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];

/// The lines of the hold times and of what `VICTORY_SLOT_ASIDE` did.
fn hold_lines(frames: f64) -> Vec<String> {
    let ms = |ticks: u64| crate::crit::own::ticks_us(ticks) as f64 / 1000.0 / frames;
    let label = |i: usize| match i {
        0 => format!("<={}us", EDGES_US[0]),
        i if i < EDGES_US.len() => format!("<={}us", EDGES_US[i]),
        _ => format!(">{}us", EDGES_US[EDGES_US.len() - 1]),
    };
    let mut by_who = Vec::new();
    for (name, (n, t)) in WHO.iter().zip(HOLD_N.iter().zip(HOLD_T.iter())) {
        let counts: Vec<u64> = n.iter().map(|c| c.swap(0, Relaxed)).collect();
        let ticks: Vec<u64> = t.iter().map(|c| c.swap(0, Relaxed)).collect();
        let all: u64 = counts.iter().sum();
        if all == 0 {
            continue;
        }
        let cells: Vec<String> = counts
            .iter()
            .zip(ticks.iter())
            .enumerate()
            .filter(|(_, (c, _))| **c != 0)
            .map(|(i, (c, t))| format!("{} {:.1} x {:.2} ms", label(i), *c as f64 / frames, ms(*t)))
            .collect();
        by_who.push(format!("{name}: {}", cells.join(", ")));
    }
    let mut long = Vec::new();
    for (name, l) in SITES.iter().zip(LONG.iter()) {
        let (n, t, most) = (l[0].swap(0, Relaxed), l[1].swap(0, Relaxed), l[2].swap(0, Relaxed));
        if n != 0 {
            long.push(format!(
                "{name} {:.2} x {:.2} ms (longest {:.2})",
                n as f64 / frames,
                ms(t),
                crate::crit::own::ticks_us(most) as f64 / 1000.0
            ));
        }
    }
    let mut behind = Vec::new();
    for (name, s) in SITES.iter().zip(BEHIND.iter()) {
        let (n, t) = (s[0].swap(0, Relaxed), s[1].swap(0, Relaxed));
        if n != 0 {
            behind.push(format!("{name} {:.1} x {:.2} ms", n as f64 / frames, ms(t)));
        }
    }
    let mut prio = Vec::new();
    for (name, rows) in WHO.iter().zip(HELD_PRIO.iter()) {
        for (level, c) in PRIO_NAMES.iter().zip(rows.iter()) {
            let (n, t) = (c[0].swap(0, Relaxed), c[1].swap(0, Relaxed));
            if n != 0 {
                prio.push(format!("{name} / waiter {level}: {:.1} x {:.2} ms", n as f64 / frames, ms(t)));
            }
        }
    }
    let a: Vec<u64> = ASIDE.iter().map(|c| c.swap(0, Relaxed)).collect();
    let aside = format!(
        "VICTORY_SLOT_ASIDE a frame: {:.1} views made ahead outside the lock ({:.2} ms), {:.2} writers that found their record changed by the time they had the lock (left to the newer writer), {:.1} retirements let go after the lock, {:.1} flips checked before the lock",
        a[0] as f64 / frames,
        ms(a[1]),
        a[2] as f64 / frames,
        a[3] as f64 / frames,
        a[4] as f64 / frames
    );
    vec![format!(
        "slot lock (VICTORY_TITLE_OWN), a frame: holds by who held, thread-ms (all threads): {}; holds of 0.5 ms or more by entry point: {}; title waits by the entry point of who held: {}; title waits by who held and the waiter's own priority (VICTORY_TITLE_BOOST; the lane is HIGHEST, a list translator normal or below): {}; {aside}",
        if by_who.is_empty() { String::from("none") } else { by_who.join("; ") },
        if long.is_empty() { String::from("none") } else { long.join("; ") },
        if behind.is_empty() { String::from("none") } else { behind.join("; ") },
        if prio.is_empty() { String::from("none") } else { prio.join("; ") }
    )]
}

/// The 5 s lines: per call and per stage, a frame, over all numbered title threads.
pub(crate) fn lines(frames: f64) -> Vec<String> {
    if !crate::crit::own::on() || frames < 1.0 {
        return Vec::new();
    }
    let ms = |ticks: u64| crate::crit::own::ticks_us(ticks) as f64 / 1000.0 / frames;
    let mut calls = Vec::new();
    for (name, c) in KIND_NAMES.iter().zip(CALLS.iter()) {
        let (n, t, slots) = (c[0].swap(0, Relaxed), c[1].swap(0, Relaxed), c[2].swap(0, Relaxed));
        if n == 0 {
            continue;
        }
        let us = crate::crit::own::ticks_us(t) as f64 / n as f64;
        if slots > 0 {
            calls.push(format!("{name} {:.0} calls {:.2} ms ({us:.2} us each, {:.0} slots)", n as f64 / frames, ms(t), slots as f64 / frames));
        } else {
            calls.push(format!("{name} {:.0} calls {:.2} ms ({us:.2} us each)", n as f64 / frames, ms(t)));
        }
    }
    let mut stages = Vec::new();
    for (name, c) in STAGE_NAMES.iter().zip(PARTS.iter()) {
        let (n, t) = (c[0].swap(0, Relaxed), c[1].swap(0, Relaxed));
        if n == 0 {
            continue;
        }
        if t == 0 {
            stages.push(format!("{name} {:.0}", n as f64 / frames));
        } else {
            stages.push(format!("{name} {:.0} x {:.2} ms", n as f64 / frames, ms(t)));
        }
    }
    if calls.is_empty() && stages.is_empty() {
        return Vec::new();
    }
    let mut held = Vec::new();
    for (name, h) in WHO.iter().zip(HELD_BY.iter()) {
        let (n, t, longest) = (h[0].swap(0, Relaxed), h[1].swap(0, Relaxed), h[2].swap(0, Relaxed));
        if n != 0 {
            held.push(format!("{name} {:.1} x {:.2} ms (longest {:.2})", n as f64 / frames, ms(t), crate::crit::own::ticks_us(longest) as f64 / 1000.0));
        }
    }
    let (walks, pieces, ns, longest, gave) = (
        TEXQ[0].swap(0, Relaxed),
        TEXQ[1].swap(0, Relaxed),
        TEXQ[2].swap(0, Relaxed),
        TEXQ[3].swap(0, Relaxed),
        TEXQ[4].swap(0, Relaxed),
    );
    let walked = if walks == 0 {
        String::from("none made in pieces")
    } else {
        format!(
            "{:.2} walks, {:.1} pieces a walk, {:.0} us a walk, the longest piece held {:.0} us, {:.0} us a walk given to a blocked thread",
            walks as f64 / frames,
            pieces as f64 / walks as f64,
            ns as f64 / 1000.0 / walks as f64,
            longest as f64 / 1000.0,
            gave as f64 / 1000.0 / walks as f64
        )
    };
    let lock_line = format!(
        "title threads, waits for a slot's lock by who held it, a frame (VICTORY_TITLE_OWN): {}; the walk over the queue of textures (VICTORY_TEXQ_CHUNK): {walked}",
        if held.is_empty() { String::from("none") } else { held.join("; ") }
    );
    let mut out = vec![lock_line];
    out.extend(hold_lines(frames));
    out.push(format!(
        "title threads, descriptor calls by kind, a frame over {frames:.0} frames (VICTORY_TITLE_OWN; wall thread-ms, a call that holds another counts it too): {}; and by stage (count x thread-ms; a slot's mirror holds the stages below it, the lock waits are only the waits): {}",
        calls.join("; "),
        stages.join("; ")
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_is_taken_whoever_asks_and_nothing_is_said_without_title_threads() {
        let m = std::sync::Mutex::new(5);
        assert_eq!(*lock(&m, Stage::MadeWait), 5);
        *lock(&m, Stage::PlacedWait) += 1;
        assert_eq!(*lock(&m, Stage::TexturesWait), 6);
        {
            // (Not a numbered title thread: nothing is counted, and dropping a guard books nothing.)
            let _call = call(Kind::Cbv);
            let _stage = stage(Stage::Notes);
            count(Stage::Quick);
        }
        assert!(lines(10.0).is_empty());
        assert!(lines(0.0).is_empty());
    }

    #[test]
    fn the_priority_of_a_waiter_has_a_bucket() {
        assert_eq!(prio_index(-15), 0);
        assert_eq!(prio_index(-2), 0);
        assert_eq!(prio_index(-1), 1);
        assert_eq!(prio_index(0), 2);
        assert_eq!(prio_index(1), 3);
        assert_eq!(prio_index(2), 4);
        assert_eq!(prio_index(15), 4);
        assert_eq!(prio_index(i32::MAX), 5);
        // (The thread running the test: any priority has a bucket.)
        assert!(priority_slot() < PRIO_NAMES.len());
    }

    /// What a thread lets go while it holds slot locks is held back until the last is let go, and not before.
    #[test]
    fn what_is_let_go_under_slot_locks_waits_for_the_last_of_them() {
        let mut later: Later<u32> = Later::new();
        // No lock: dealt with now.
        assert_eq!(later.put(1), Some(1));
        later.enter();
        later.enter();
        assert_eq!(later.depth(), 2);
        assert_eq!(later.put(2), None);
        assert_eq!(later.put(3), None);
        // The inner lock let go: nothing yet.
        assert!(later.leave().is_empty());
        assert_eq!(later.put(4), None);
        // The outer: all of them, in order.
        assert_eq!(later.leave(), vec![2, 3, 4]);
        assert_eq!(later.depth(), 0);
        // The vector given back is the next batch's: no allocation for it.
        let mut batch = vec![2, 3, 4];
        batch.reserve(64);
        let capacity = batch.capacity();
        later.give_back(batch);
        later.enter();
        assert_eq!(later.put(6), None);
        let again = later.leave();
        assert_eq!(again, vec![6]);
        assert!(later.items.capacity() >= capacity, "the spare vector is the next batch's");
        assert_eq!(later.put(5), Some(5));
        // A lock let go that was never taken does nothing.
        assert!(later.leave().is_empty());
        assert_eq!(later.depth(), 0);
    }

    /// The guard of a slot's lock excludes, counts its holds, and lets go what was held back only after it unlocks.
    #[test]
    fn the_guard_of_a_slot_lock_excludes_and_unlocks_before_it_lets_go() {
        let lock = std::sync::Mutex::new(());
        let holder = std::sync::atomic::AtomicU8::new(0);
        let inside = std::sync::atomic::AtomicU32::new(0);
        let total = std::sync::atomic::AtomicU32::new(0);
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    for i in 0..2000 {
                        let g = made_lock(&lock, &holder, Site::Mirror, i % 2 == 0);
                        assert_eq!(inside.fetch_add(1, Relaxed), 0, "two threads hold the lock");
                        total.fetch_add(1, Relaxed);
                        inside.fetch_sub(1, Relaxed);
                        drop(g);
                    }
                    LATER.with(|l| assert_eq!(l.borrow().depth(), 0, "every lock taken aside was let go"));
                });
            }
        });
        assert_eq!(total.load(Relaxed), 12000);
    }
}

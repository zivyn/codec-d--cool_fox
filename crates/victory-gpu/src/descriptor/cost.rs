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

/// Takes a slot's lock; `holder` says who took it last (set after the lock is taken, with `VICTORY_TITLE_OWN`), and a
/// wait of a title thread is booked to the stage and to the holder it found.
#[inline]
pub(crate) fn made_lock<'a>(lock: &'a std::sync::Mutex<()>, holder: &std::sync::atomic::AtomicU8) -> std::sync::MutexGuard<'a, ()> {
    if !crate::crit::own::on() {
        return lock.lock().unwrap_or_else(|e| e.into_inner());
    }
    let guard = match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let title = crate::crit::own::title_thread();
            let (began, by) = if title { (crate::crit::ticks(), holder.load(Relaxed).min(5)) } else { (0, 0) };
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if title {
                let waited = crate::crit::ticks().saturating_sub(began);
                add(Stage::MadeWait as usize, waited);
                let h = &HELD_BY[by as usize];
                h[0].fetch_add(1, Relaxed);
                h[1].fetch_add(waited, Relaxed);
                h[2].fetch_max(waited, Relaxed);
            }
            guard
        }
    };
    holder.store(who_am_i(), Relaxed);
    guard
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
    vec![lock_line, format!(
        "title threads, descriptor calls by kind, a frame over {frames:.0} frames (VICTORY_TITLE_OWN; wall thread-ms, a call that holds another counts it too): {}; and by stage (count x thread-ms; a slot's mirror holds the stages below it, the lock waits are only the waits): {}",
        calls.join("; "),
        stages.join("; ")
    )]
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
}

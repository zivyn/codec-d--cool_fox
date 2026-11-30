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
    vec![format!(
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

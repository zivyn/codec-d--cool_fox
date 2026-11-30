//! Who holds the guards' stripes, and for how long, by what the holder was doing (a diagnostics build; GUARD2).
//!
//! A title thread that faults on a guarded block waits for a stripe of the guards (`super::lock_stripe`). The
//! counters of `faultstat` name the THREAD that took the stripe last; this names the KIND of work it was doing under
//! it, and how long each kind holds a stripe (all holds, not only the ones a fault waited for), so that the holder
//! that makes the wait long is read off a log instead of guessed from the code:
//!
//! - `Fault`: a title thread opening the block it wrote (the change of protection, ~15 us, and the bookkeeping);
//! - `Ask`: the lane's asking, which guards the blocks the title wrote again, a unit at a time (`super::guard`);
//! - `Landing`: what shaders wrote going into title memory, which opens the blocks of its span (`super::landing`);
//! - `Kernel`: the runtime's own writes into title memory (`super::writing`, `super::kernel_writing`);
//! - `Remap`: the runtime changing what title memory shows (`super::title_memory_changed`);
//! - `Other`: all else (publishing, the holes, a test).
//!
//! Without diagnostics this is a tag that is two stores and nothing else.

use std::cell::Cell;

/// What a thread is doing when it takes a stripe.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Kind {
    Other = 0,
    Fault = 1,
    Ask = 2,
    Landing = 3,
    Kernel = 4,
    Remap = 5,
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const KINDS: usize = 6;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const NAMES: [&str; KINDS] = ["other", "title fault opening", "lane asking", "landing opening", "kernel write opening", "runtime remap"];

thread_local! {
    static KIND: Cell<Kind> = const { Cell::new(Kind::Other) };
}

/// The kind of work this thread is doing, until dropped (the one before comes back then).
pub(super) struct Tag(Kind);

impl Tag {
    pub(super) fn new(kind: Kind) -> Tag {
        Tag(KIND.replace(kind))
    }
}

impl Drop for Tag {
    fn drop(&mut self) {
        KIND.set(self.0);
    }
}

/// What this thread is doing now.
pub(super) fn current() -> Kind {
    KIND.get()
}

#[cfg(not(feature = "diagnostics"))]
#[allow(dead_code)]
pub(super) mod stat {
    use super::Kind;
    use std::time::Duration;

    /// A thread took `stripe` while doing `kind`.
    #[inline(always)]
    pub(in crate::watch) fn took(_stripe: usize, _kind: Kind) {}
    /// What the thread that took `stripe` last was doing.
    #[inline(always)]
    pub(in crate::watch) fn holder_kind(_stripe: usize) -> Kind {
        Kind::Other
    }
    /// A thread did `kind` and let go of its stripes, having held them since `since`.
    #[inline(always)]
    pub(in crate::watch) fn released(_kind: Kind, _held: Duration) {}
    /// A title thread in the fault handler waited `d` for a stripe that a thread doing `kind` held.
    #[inline(always)]
    pub(in crate::watch) fn waited_on(_kind: Kind, _d: Duration) {}
    /// The lane waited `d` for a stripe that a thread doing `kind` held (LOCK1).
    #[inline(always)]
    pub(in crate::watch) fn lane_waited_on(_kind: Kind, _d: Duration) {}
}

#[cfg(feature = "diagnostics")]
pub(super) mod stat {
    use super::{KINDS, Kind, NAMES};
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
    use std::time::Duration;

    /// Per kind: holds, ns held, the longest hold in ns, holds over 100 us, holds over 500 us.
    static HOLD: [[AtomicU64; 5]; KINDS] = [const { [const { AtomicU64::new(0) }; 5] }; KINDS];
    /// Per kind of holder: the waits of the title's faults for a stripe it held (count, ns waited), and the lane's (LOCK1: count,
    /// ns waited).
    static WAIT: [[AtomicU64; 4]; KINDS] = [const { [const { AtomicU64::new(0) }; 4] }; KINDS];
    /// What the thread that took each stripe last was doing.
    static HOLDER: [AtomicU8; 64] = [const { AtomicU8::new(0) }; 64];

    pub(in crate::watch) fn took(stripe: usize, kind: Kind) {
        HOLDER[stripe % HOLDER.len()].store(kind as u8, Relaxed);
    }

    pub(in crate::watch) fn holder_kind(stripe: usize) -> Kind {
        match HOLDER[stripe % HOLDER.len()].load(Relaxed) {
            1 => Kind::Fault,
            2 => Kind::Ask,
            3 => Kind::Landing,
            4 => Kind::Kernel,
            5 => Kind::Remap,
            _ => Kind::Other,
        }
    }

    pub(in crate::watch) fn released(kind: Kind, held: Duration) {
        let (k, ns) = (kind as usize, held.as_nanos().min(u128::from(u64::MAX)) as u64);
        let slot = &HOLD[k];
        slot[0].fetch_add(1, Relaxed);
        slot[1].fetch_add(ns, Relaxed);
        slot[2].fetch_max(ns, Relaxed);
        if ns > 100_000 {
            slot[3].fetch_add(1, Relaxed);
        }
        if ns > 500_000 {
            slot[4].fetch_add(1, Relaxed);
        }
    }

    pub(in crate::watch) fn waited_on(kind: Kind, d: Duration) {
        let slot = &WAIT[kind as usize];
        slot[0].fetch_add(1, Relaxed);
        slot[1].fetch_add(d.as_nanos().min(u128::from(u64::MAX)) as u64, Relaxed);
    }

    pub(in crate::watch) fn lane_waited_on(kind: Kind, d: Duration) {
        let slot = &WAIT[kind as usize];
        slot[2].fetch_add(1, Relaxed);
        slot[3].fetch_add(d.as_nanos().min(u128::from(u64::MAX)) as u64, Relaxed);
    }

    /// The line of the log, per frame: for each kind of holder, the holds (a frame, ms in all, the longest, how many over 100
    /// us and over 500 us) and the waits of the title's faults and of the lane for a stripe it held (a frame, ms).
    pub(in crate::watch) fn line(frames: f64) -> String {
        let frames = frames.max(1.0);
        let mut parts = Vec::new();
        for k in 0..KINDS {
            let v: [u64; 5] = std::array::from_fn(|i| HOLD[k][i].swap(0, Relaxed));
            let w: [u64; 4] = std::array::from_fn(|i| WAIT[k][i].swap(0, Relaxed));
            if v[0] == 0 && w[0] == 0 && w[2] == 0 {
                continue;
            }
            parts.push(format!(
                "{}: held {:.1} a frame {:.2} ms in all (longest {:.2} ms, {:.1} over 100 us, {:.1} over 500 us), the title's faults waited for it {:.1} a frame {:.2} ms, the lane waited for it {:.1} a frame {:.2} ms",
                NAMES[k],
                v[0] as f64 / frames,
                v[1] as f64 / 1e6 / frames,
                v[2] as f64 / 1e6,
                v[3] as f64 / frames,
                v[4] as f64 / frames,
                w[0] as f64 / frames,
                w[1] as f64 / 1e6 / frames,
                w[2] as f64 / frames,
                w[3] as f64 / 1e6 / frames
            ));
        }
        format!("the guards' stripes by what holds them (GUARD2): {}", if parts.is_empty() { "none".into() } else { parts.join("; ") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tag_is_what_the_thread_does_until_it_is_dropped_and_nests() {
        assert_eq!(current(), Kind::Other);
        {
            let _ask = Tag::new(Kind::Ask);
            assert_eq!(current(), Kind::Ask);
            {
                let _fault = Tag::new(Kind::Fault);
                assert_eq!(current(), Kind::Fault);
            }
            assert_eq!(current(), Kind::Ask);
        }
        assert_eq!(current(), Kind::Other);
    }
}

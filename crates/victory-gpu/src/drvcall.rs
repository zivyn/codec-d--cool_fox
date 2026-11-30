//! A census of the D3D12 calls of the lane (`VICTORY_CRIT`): how many a frame, of which kind, how many
//! microseconds each one takes on the thread that makes it.
//!
//! The lane's driver calls are ~18 % of its processor time in the profile (D3D12Core and the driver's user-mode
//! part), but a profile says samples, not calls. These counters say calls: one relaxed addition each, and for the
//! calls that are made a few dozen times a frame (`ExecuteCommandLists`, `Signal`, a list's `Reset` and `Close`,
//! an allocator's `Reset`) two reads of the performance counter around the call. Off (no `VICTORY_CRIT`), every hook is
//! one load of a flag. The collector's window line (`crit::ring`) adds one line a window: per frame, the lane's
//! calls by kind and what the calls that were timed took (`line`), and the same for the other threads that make them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a hook counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum K {
    /// `ExecuteCommandLists` (calls, timed).
    Execute,
    /// The lists those calls were given (a count; no time).
    ExecuteLists,
    /// `ID3D12CommandQueue::Signal` (calls, timed).
    Signal,
    /// `ID3D12GraphicsCommandList::Reset` (calls, timed; the allocator's reset is its own kind).
    ListReset,
    /// `ID3D12CommandAllocator::Reset` (calls, timed).
    AllocReset,
    /// `ID3D12GraphicsCommandList::Close` (calls, timed).
    Close,
    /// `CopyBufferRegion` (calls, counted by the batch of a run: no time).
    CopyBuffer,
    /// `ResourceBarrier` (calls).
    BarrierCall,
    /// The barriers those calls were given.
    Barrier,
    /// The state preludes recorded, one list each (the lists of a submission that give its textures their first state).
    Prelude,
    /// The preludes that were not recorded because their moves went into the one list ahead (`VICTORY_PRELUDE_FOLD`).
    PreludeFolded,
    /// The calls of `ExecuteCommandLists` that were not made because the parts of a joined submission went in one call and
    /// the sync list went with the submission's lists (`VICTORY_ONE_CALL`, `VICTORY_SYNC_FOLD`, `VICTORY_ECL_BATCH`).
    ExecuteSaved,
}

const KINDS: usize = 12;

/// The names of the kinds, in order, and whether the kind is timed.
const NAMES: [(&str, bool); KINDS] = [
    ("ExecuteCommandLists", true),
    ("lists given to it", false),
    ("Signal", true),
    ("list Reset", true),
    ("allocator Reset", true),
    ("Close", true),
    ("CopyBufferRegion", false),
    ("ResourceBarrier", false),
    ("barriers given to it", false),
    ("preludes recorded", false),
    ("preludes folded away", false),
    ("ExecuteCommandLists calls saved by the batch", false),
];

/// Calls and ticks by kind: index 0 the lane, 1 the other threads.
static CALLS: [[AtomicU64; KINDS]; 2] = [const { [const { AtomicU64::new(0) }; KINDS] }; 2];
static TICKS: [[AtomicU64; KINDS]; 2] = [const { [const { AtomicU64::new(0) }; KINDS] }; 2];

/// Whether the census is on (it goes with `VICTORY_CRIT`; read once).
#[inline]
pub(crate) fn on() -> bool {
    crate::crit::on()
}

fn side() -> usize {
    usize::from(!crate::host::waits::lane())
}

/// `n` calls (or things) of `kind`, made now.
#[inline]
pub(crate) fn count(kind: K, n: u64) {
    if on() {
        CALLS[side()][kind as usize].fetch_add(n, Relaxed);
    }
}

/// A call of `kind` that is being timed: the call is counted, and its length added, when this is dropped.
pub(crate) struct Timed {
    kind: K,
    since: u64,
    side: usize,
}

/// Begins timing a call of `kind` (nothing is read when the census is off).
#[inline]
pub(crate) fn time(kind: K) -> Timed {
    if on() {
        Timed {
            kind,
            since: crate::crit::ticks().max(1),
            side: side(),
        }
    } else {
        Timed {
            kind,
            since: 0,
            side: 0,
        }
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        if self.since != 0 {
            let took = crate::crit::ticks().saturating_sub(self.since);
            CALLS[self.side][self.kind as usize].fetch_add(1, Relaxed);
            TICKS[self.side][self.kind as usize].fetch_add(took, Relaxed);
        }
    }
}

fn freq() -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        (f as u64).max(1)
    })
}

/// The line for a window of `frames` frames: for the lane and for the other threads, what was counted a frame and, for
/// the timed kinds, the time a frame and a call take; the counters start again. Nothing if no frame or nothing counted.
pub(crate) fn line(frames: usize) -> Option<String> {
    if frames == 0 || !on() {
        return None;
    }
    let take = |side: usize| -> ([u64; KINDS], [u64; KINDS]) {
        (
            std::array::from_fn(|i| CALLS[side][i].swap(0, Relaxed)),
            std::array::from_fn(|i| TICKS[side][i].swap(0, Relaxed)),
        )
    };
    let (lane, other) = (take(0), take(1));
    let mut text = String::new();
    for (who, (calls, ticks)) in [("lane", lane), ("other threads", other)] {
        if let Some(part) = describe(frames, &calls, &ticks, freq()) {
            if text.is_empty() {
                text =
                    format!("driver calls a frame, last window (VICTORY_CRIT, {frames} frames):");
            }
            text.push_str(&format!(" [{who}] {part}"));
        }
    }
    (!text.is_empty()).then_some(text)
}

/// The text for one side: each kind that was counted, `name calls (ms a frame, us a call)`.
fn describe(
    frames: usize,
    calls: &[u64; KINDS],
    ticks: &[u64; KINDS],
    freq: u64,
) -> Option<String> {
    use std::fmt::Write as _;
    let mut text = String::new();
    for (i, (name, timed)) in NAMES.iter().enumerate() {
        if calls[i] == 0 {
            continue;
        }
        let per_frame = calls[i] as f64 / frames as f64;
        if *timed {
            let ms = ticks[i] as f64 * 1000.0 / freq as f64;
            let _ = write!(
                text,
                " {name} {per_frame:.1} ({:.2} ms, {:.0} us a call);",
                ms / frames as f64,
                ms * 1000.0 / calls[i] as f64
            );
        } else {
            let _ = write!(text, " {name} {per_frame:.1};");
        }
    }
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_names_agree_with_the_kinds() {
        assert_eq!(NAMES.len(), KINDS);
        assert_eq!(K::ExecuteSaved as usize, KINDS - 1);
        assert!(
            NAMES[K::Execute as usize].1
                && NAMES[K::Signal as usize].1
                && NAMES[K::Close as usize].1
        );
        assert!(!NAMES[K::CopyBuffer as usize].1);
    }

    #[test]
    fn a_side_that_counted_nothing_says_nothing() {
        assert_eq!(describe(10, &[0; KINDS], &[0; KINDS], 10_000_000), None);
    }

    #[test]
    fn calls_are_said_a_frame_and_the_timed_ones_with_their_length() {
        let mut calls = [0; KINDS];
        let mut ticks = [0; KINDS];
        // 40 calls in 10 frames, 20 ms in all (frequency 10 MHz: 200,000 ticks): 4 a frame, 2 ms a frame, 500 us a call.
        calls[K::Execute as usize] = 40;
        ticks[K::Execute as usize] = 200_000;
        calls[K::CopyBuffer as usize] = 25;
        let text = describe(10, &calls, &ticks, 10_000_000).unwrap();
        assert!(
            text.contains("ExecuteCommandLists 4.0 (2.00 ms, 500 us a call);"),
            "{text}"
        );
        assert!(text.contains("CopyBufferRegion 2.5;"), "{text}");
        assert!(!text.contains("Signal"), "{text}");
    }

    #[test]
    fn a_timed_call_off_the_trace_counts_nothing() {
        // (The census goes with `VICTORY_CRIT`, which the tests do not set.)
        let before = CALLS[1][K::Close as usize].load(Relaxed);
        drop(time(K::Close));
        count(K::Close, 5);
        assert_eq!(CALLS[1][K::Close as usize].load(Relaxed), before);
        assert_eq!(line(10), None);
    }
}

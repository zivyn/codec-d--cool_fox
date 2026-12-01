//! Null views made once and copied (`VICTORY_NULL_CACHE=1`, off by default; FIRSTBIND1, stage 2).
//!
//! A slot whose view the host cannot make (`HostHeap::make_at` -> `null_for`) got a null view made by a
//! `CreateShaderResourceView` / `CreateUnorderedAccessView` / `CreateConstantBufferView` call into the slot. A STUCK dump 2 s
//! into a cutscene's entry had one of the 8 list translators in `null_like` (`descriptor::host`), inside `D3D12Core` and the
//! driver, from `fill_entry` of a table: a creation call takes the driver's device lock, which the other translators wait
//! for as well.
//!
//! A null view is a pure function of a few things: the SRV's title dimension (`null_like` keeps only `words[1]` of its
//! description), the UAV's canonical dimension or buffer-ness, and nothing at all for the 2D, buffer and constant buffer ones.
//! So with the switch on each kind is made ONCE in a small CPU-only heap and the slot gets `CopyDescriptorsSimple` of it: a
//! copy of a descriptor is the memory copy that the driver does without its lock (the same call `fill_null` uses to fill a
//! whole heap). What the slot holds is the same descriptor (the test compares bytes). Off: the creation calls as before.
//!
//! The counters run on or off: how many null views were asked for a second, how many were created, how many were copied from
//! the cache (the creates saved), and how many `make_at` calls there were and how many of them left a null view (the line
//! `null views per second`, with the frame statistics).

use crate::host::host;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

/// Whether null views are cached (`VICTORY_NULL_CACHE=1`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NULL_CACHE").is_some_and(|v| v == "1"))
}

/// Kinds of null view, the slot each has in the cache: the 2D texture one, the raw buffer one, the SRVs of the other
/// dimensions of the title (2 to 10, the number is the slot), the constant buffer one, the UAV of a buffer and the UAVs of a
/// texture by canonical dimension.
pub(super) const NULL_2D: usize = 0;
pub(super) const NULL_BUFFER: usize = 1;
pub(super) const CBV: usize = 11;
pub(super) const UAV_BUFFER: usize = 12;
const SLOTS: usize = 32;

/// The kind of the null SRV `null_like` makes for the title dimension `dimension` (2 to 10).
pub(super) fn srv_like(dimension: u32) -> usize {
    debug_assert!((2..=10).contains(&dimension));
    dimension as usize
}

/// The kind of the null texture UAV `null_uav_desc(dimension)` makes: one per dimension it tells apart (1D 2, 1D array 3,
/// 2D array 5, 3D 8), 2D (4) for any other.
pub(super) fn uav(dimension: Option<u32>) -> usize {
    13 + match dimension {
        Some(d @ (2 | 3 | 5 | 8)) => d as usize,
        _ => 4,
    }
}

/// Null views asked for, created, copied from the cache; `make_at` calls and the ones that left a null view.
pub(super) static ASKED: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
pub(super) static MAKE_AT: AtomicU64 = AtomicU64::new(0);
pub(super) static MAKE_AT_NULL: AtomicU64 = AtomicU64::new(0);

/// The cache: a heap of [`SLOTS`] descriptors outside any shader's reach, and which of its slots are made.
struct Cache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    made: [AtomicBool; SLOTS],
    /// Held while a slot is made (once a kind).
    making: Mutex<()>,
}

fn cache() -> Option<&'static Cache> {
    static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let host = host()?;
            // SAFETY: plain heap creation; the handle is of the heap just made.
            unsafe {
                let heap: ID3D12DescriptorHeap = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: SLOTS as u32,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        NodeMask: 0,
                    })
                    .ok()?;
                let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                let step = host
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                Some(Cache {
                    _heap: heap,
                    start,
                    step,
                    made: [const { AtomicBool::new(false) }; SLOTS],
                    making: Mutex::new(()),
                })
            }
        })
        .as_ref()
}

/// Puts the null view of `kind` in the slot `at`: `make(to)` creates it into the descriptor `to`. With the cache it is
/// created once, into the cache's slot of that kind, and copied to `at`; else it is created into `at`.
pub(super) fn null(
    kind: usize,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    make: impl Fn(D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    null_in(on(), kind, at, make);
}

/// [`null`] with the switch given.
pub(super) fn null_in(
    cached: bool,
    kind: usize,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    make: impl Fn(D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    ASKED.fetch_add(1, Relaxed);
    let (Some(cache), Some(host)) = (cached.then(cache).flatten(), host()) else {
        MADE.fetch_add(1, Relaxed);
        return make(at);
    };
    debug_assert!(kind < SLOTS);
    let src = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cache.start + kind * cache.step,
    };
    if !cache.made[kind].load(Acquire) {
        let _making = cache.making.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.made[kind].load(Acquire) {
            make(src);
            cache.made[kind].store(true, Release);
            MADE.fetch_add(1, Relaxed);
        } else {
            COPIED.fetch_add(1, Relaxed);
        }
    } else {
        COPIED.fetch_add(1, Relaxed);
    }
    // SAFETY: the cache's slot is made and no shader reads that heap; `at` is a slot of one of ours.
    unsafe {
        host.device
            .CopyDescriptorsSimple(1, at, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
}

/// The line of the second's counts (the frame statistics call it), when there were any.
pub(crate) fn line() {
    let [asked, made, copied, calls, nulls] =
        [&ASKED, &MADE, &COPIED, &MAKE_AT, &MAKE_AT_NULL].map(|c| c.swap(0, Relaxed));
    if asked + calls == 0 {
        return;
    }
    tracing::info!(
        "null views per second (VICTORY_NULL_CACHE={}): {asked} asked, {made} created, {copied} copied from the cache (creates saved); {calls} make_at calls, {nulls} of them left a null view",
        u8::from(on())
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind has a slot of its own inside the cache.
    #[test]
    fn the_kinds_have_slots_of_their_own() {
        let mut kinds = vec![NULL_2D, NULL_BUFFER, CBV, UAV_BUFFER];
        kinds.extend((2..=10).map(srv_like));
        kinds.extend(
            [
                None,
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(8),
            ]
            .map(uav),
        );
        kinds.sort_unstable();
        kinds.dedup();
        // 4 + 9 SRV dimensions + the UAV's 2D (None, 0, 1 and 4 give one), 1D, 1D array, 2D array and 3D.
        assert_eq!(kinds.len(), 4 + 9 + 5);
        assert!(kinds.iter().all(|&k| k < SLOTS));
        assert_eq!(
            uav(Some(6)),
            uav(None),
            "a dimension it does not tell apart is the 2D one"
        );
    }
}

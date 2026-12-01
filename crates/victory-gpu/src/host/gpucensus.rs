//! Diagnostics: the card's own time of four kinds of work of ours that sit INSIDE the title's lists, by timestamps
//! (`VICTORY_GPU_CENSUS=1`; docs/switches.md).
//!
//! The laps of `VICTORY_CARD_SPANS=2` time whole lists, and `VICTORY_GPU_TIMING` times every command alone (a serial
//! run of 250 ms frames). Neither says, in a normal frame, what the card spends on the passes the translation puts
//! between the title's commands, nor on the upscaler: those were estimates (alias copies 1.9-3.0 ms from the timed
//! rows, the clamp passes 1.2-1.9, DLSS super resolution 1-1.5). Here two or three stamps stand inside the list
//! around each such pass, are resolved into one read-back buffer, and are added up by class every few seconds:
//!
//! - DLSS: before and after the recording of `slEvaluateFeature` into the title's list (the upscaling's own
//!   dispatches, barriers and copies);
//! - alias copies (an R32 write read as another format): stamp 0 before the state changes of the copy, stamp 1 after
//!   them, stamp 2 after the three buffer transitions and the copies;
//! - clamp passes of one record, and the batched clamp passes: stamp 0 before the wait for every earlier shader
//!   write, stamp 1 behind it (and the state change of the scratch buffer), stamp 2 behind the pass.
//!
//! What a bracket costs and what it reads: a timestamp is written when the commands before it have finished, so a
//! stamp is itself a wait for the work in front of it. The first stretch of a clamp bracket (stamp 0 to stamp 1) is
//! therefore what the card spends on the wait's own latency, and the rest is the pass; the overlap the title's
//! neighbouring dispatches would have had across a bracket is lost, so the card's busy with the census on is a little
//! higher than with it off (compare the two: the census line says how many brackets a frame there are). The stamps
//! are ours only: nothing of the title is stamped.

// (Without a host nothing calls it; the pure parts have tests that run in every build.)

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{HOST, Host};

/// The kinds of bracket.
pub(crate) mod class {
    pub const DLSS: u8 = 0;
    pub const ALIAS: u8 = 1;
    pub const CLAMP: u8 = 2;
    pub const BATCH: u8 = 3;
    pub const KINDS: usize = 4;
    pub const NAMES: [&str; KINDS] = [
        "DLSS upscaling",
        "alias copies",
        "clamp passes (one record)",
        "clamp batch passes",
    ];
    /// What stamp 0 to stamp 1 is, in the line.
    pub const FIRST: [&str; KINDS] = ["-", "state changes before the copies", "the wait before the pass", "the wait before the pass"];
}

/// Brackets in the ring before one is used again (a frame has some 250).
const SLOTS: usize = 32768;
/// Stamps of a bracket.
const STAMPS: usize = 3;
/// The newest brackets that are not read yet (their lists may not have run).
const NEWEST: usize = 1024;

/// `VICTORY_GPU_CENSUS=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_CENSUS").is_some_and(|v| v == "1"))
}

struct Census {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapped results, `STAMPS` a slot.
    data: usize,
    ticks_per_ms: f64,
}

// SAFETY: free-threaded objects and a mapping only read behind the reader's lock.
unsafe impl Send for Census {}
unsafe impl Sync for Census {}

static CENSUS: OnceLock<Option<Census>> = OnceLock::new();
/// The tickets given out so far (a ticket's slot is the ticket modulo `SLOTS`).
static NEXT: AtomicUsize = AtomicUsize::new(0);
/// The class of the bracket a slot holds, plus one (0: none).
static CLASS: [AtomicU8; SLOTS] = [const { AtomicU8::new(0) }; SLOTS];

/// What the reader has added up since the last line.
#[derive(Default)]
struct Sums {
    /// The next ticket to read.
    read: usize,
    /// Tickets lost to the ring, and slots whose list had not run (or never will).
    lost: u64,
    unrun: u64,
    /// By class: brackets, ticks of stamp 0 to stamp 2, ticks of stamp 0 to stamp 1, the longest bracket.
    count: [u64; class::KINDS],
    total: [u64; class::KINDS],
    first: [u64; class::KINDS],
    longest: [u64; class::KINDS],
}

static SUMS: Mutex<Option<Sums>> = Mutex::new(None);

impl Host {
    fn make_census(&self) -> Option<Census> {
        let n = SLOTS * STAMPS;
        // SAFETY: plain object creation and a mapping of the read-back buffer.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: n as u32, NodeMask: 0 },
                    &mut heap,
                )
                .inspect_err(|e| tracing::warn!(error = %e, "VICTORY_GPU_CENSUS: no query heap"))
                .ok()?;
            let heap = heap?;
            let back = self.read_back_buffer(8 * n as u64)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).ok()?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, 8 * n);
            let ticks_per_ms = self.queue.GetTimestampFrequency().ok()? as f64 / 1000.0;
            Some(Census { heap, back, data: data as usize, ticks_per_ms })
        }
    }
}

/// A bracket of `class` is about to be recorded: its slot, if the census is on and the host is made.
pub(crate) fn mark(class: u8) -> Option<usize> {
    if !on() {
        return None;
    }
    let census = CENSUS.get_or_init(|| HOST.get().and_then(|h| h.as_ref()).and_then(Host::make_census)).as_ref()?;
    let ticket = NEXT.fetch_add(1, Relaxed);
    let slot = ticket % SLOTS;
    // SAFETY: inside the mapping; the slot's last bracket was read long ago (the ring is 30 frames deep).
    unsafe { std::ptr::write_bytes((census.data as *mut u64).add(slot * STAMPS), 0, STAMPS) };
    CLASS[slot].store(class + 1, Relaxed);
    Some(slot)
}

/// Stamp `k` of the bracket `slot` at this point of `list`.
///
/// # Safety
/// An open list on a queue that has timestamps (drawing or compute).
pub(crate) unsafe fn stamp(list: &ID3D12GraphicsCommandList, slot: Option<usize>, k: usize) {
    let Some(slot) = slot else {
        return;
    };
    let Some(Some(census)) = CENSUS.get() else {
        return;
    };
    let at = (slot * STAMPS + k) as u32;
    // SAFETY: the caller's; the heap and the buffer live as long as the process.
    unsafe {
        list.EndQuery(&census.heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
        list.ResolveQueryData(&census.heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &census.back, u64::from(at) * 8);
    }
}

/// The ticks between stamps `a` and `b` of one bracket, if both were written.
fn between(a: u64, b: u64) -> Option<u64> {
    (a != 0 && b >= a).then(|| b - a)
}

/// Adds up the brackets given out since the last line, but not the newest ones.
fn read(census: &Census, sums: &mut Sums) {
    let next = NEXT.load(Relaxed);
    let upto = next.saturating_sub(NEWEST);
    let oldest = next.saturating_sub(SLOTS - 2 * NEWEST);
    if sums.read < oldest {
        sums.lost += (oldest - sums.read) as u64;
        sums.read = oldest;
    }
    while sums.read < upto {
        let slot = sums.read % SLOTS;
        sums.read += 1;
        let class = CLASS[slot].load(Relaxed);
        if class == 0 {
            continue;
        }
        let class = usize::from(class - 1);
        // SAFETY: inside the mapping; written by the card at whole words.
        let s: [u64; STAMPS] = unsafe {
            let at = (census.data as *const u64).add(slot * STAMPS);
            std::array::from_fn(|i| at.add(i).read_volatile())
        };
        let Some(all) = between(s[0], s[2]) else {
            sums.unrun += 1;
            continue;
        };
        sums.count[class] += 1;
        sums.total[class] += all;
        sums.first[class] += between(s[0], s[1]).unwrap_or(0);
        sums.longest[class] = sums.longest[class].max(all);
    }
}

/// For the frame-rate line: what the brackets read since the last line say, per frame.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(Some(census)) = CENSUS.get() else {
        return;
    };
    let mut guard = SUMS.lock().unwrap_or_else(|e| e.into_inner());
    let sums = guard.get_or_insert_with(Sums::default);
    read(census, sums);
    let ms = |t: u64| t as f64 / census.ticks_per_ms / frames;
    let n = |c: u64| c as f64 / frames;
    let part = |k: usize| {
        let (count, total, first) = (sums.count[k], sums.total[k], sums.first[k]);
        let each = if count > 0 { total as f64 * 1000.0 / census.ticks_per_ms / count as f64 } else { 0.0 };
        let mut text = format!(
            "{} {:.2} ms in {:.1} ({:.1} us each, the longest {:.2} ms",
            class::NAMES[k],
            ms(total),
            n(count),
            each,
            sums.longest[k] as f64 / census.ticks_per_ms
        );
        if k != class::DLSS as usize {
            text.push_str(&format!("; of it {} {:.2} ms", class::FIRST[k], ms(first)));
        }
        text.push(')');
        text
    };
    let by = (0..class::KINDS).map(part).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "GPU census per frame (VICTORY_GPU_CENSUS=1, stamps inside the lists around our own passes; a stamp waits for the work before it, so the brackets add their own drains; {} slots not run, {} lost to the ring): {by}",
        sums.unrun,
        sums.lost
    );
    sums.count = [0; class::KINDS];
    sums.total = [0; class::KINDS];
    sums.first = [0; class::KINDS];
    sums.longest = [0; class::KINDS];
    sums.unrun = 0;
    sums.lost = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_needs_both_stamps_and_their_order() {
        assert_eq!(between(10, 25), Some(15));
        assert_eq!(between(0, 25), None);
        assert_eq!(between(30, 25), None);
        assert_eq!(between(7, 7), Some(0));
    }

    #[test]
    fn the_census_is_off_unless_asked_for() {
        // (The tests do not set the switch; a mark takes no slot without it.)
        if std::env::var_os("VICTORY_GPU_CENSUS").is_none() {
            let before = NEXT.load(Relaxed);
            assert_eq!(mark(class::ALIAS), None);
            assert_eq!(NEXT.load(Relaxed), before);
        }
    }
}

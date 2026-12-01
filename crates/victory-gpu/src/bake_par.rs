//! `VICTORY_BAKE_PAR=<n>` (off): the title-memory probes of the decoration bake's texture pass on `n` threads.
//!
//! The pass (`draw.rs` `State::heap_textures`, with a bake's `sync`) is one loop over the due slots on one thread. For each
//! slot it asks the kernel how much of the texture's memory is mapped (`texture::mapped_bytes`: a view lookup, or a query of
//! the working set by 64 KiB block), makes the host texture and its staging, and records the copies into the list in hand.
//! The recording is the pass's order (the list, the chunk, the budget in bytes, the slots published after their chunk): it
//! stays on the one thread, slot by slot, as it was. What does not depend on that order is the question to the kernel about a
//! slot's memory, a pure read of the process's address space: it is asked for the next [`WINDOW`] slots at once, by `n`
//! threads (the pass's thread is one of them), and the loop reads each slot's answer in its turn. The answer is stored with
//! the address and length it was asked for and used only if the loop's own view lookup gives the same ones (a title that
//! rewrote the descriptor in between makes the loop ask itself), so the loop decides exactly as it did: byte for byte the
//! same uploads in the same order, only the time of the question moves.
//!
//! What this does not take off the pass's thread (the next step, a split of the slots by texture with a list of its own
//! for each shard, merged in the order of the slots): the view lookups, the host texture and staging made for each slot,
//! the recording, the budget. The line of the bake says how much the probes cost (`par_probe_busy_ms`: the sum of the
//! threads' time in them; `par_probe_wall_ms`: what the pass waited for them; `par_probes`) so the pilot can see what share
//! of `pass_ms` this moved and what share is left.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Slots asked about at once.
pub(crate) const WINDOW: usize = 64;
/// The most threads (the pass's own included).
const MOST: usize = 8;

/// The number of threads that the text of `VICTORY_BAKE_PAR` asks for: 0 for no text, `0`, `1` (one thread is the pass
/// itself: off) and a text that is not a number; `on` is 4; else the number, at most [`MOST`].
pub(crate) fn threads_of(text: Option<&str>) -> usize {
    let Some(text) = text.map(str::trim) else {
        return 0;
    };
    if text.eq_ignore_ascii_case("on") {
        return 4;
    }
    match text.parse::<usize>() {
        Ok(n) if n >= 2 => n.min(MOST),
        _ => 0,
    }
}

/// [`threads_of`] of the variable, read once. 0: the pass asks for each slot itself, as before.
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| threads_of(std::env::var("VICTORY_BAKE_PAR").ok().as_deref()))
}

/// Since the last [`take_stats`]: microseconds the threads spent in the function (summed), microseconds the caller waited
/// for the whole map, and the items mapped on more than one thread.
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The stats of the bake that ends, and zero for the next: (busy us, wall us, items).
pub(crate) fn take_stats() -> [u64; 3] {
    [
        STATS[0].swap(0, Relaxed),
        STATS[1].swap(0, Relaxed),
        STATS[2].swap(0, Relaxed),
    ]
}

/// `[f(&items[0]), f(&items[1]), ..]`, as `map` of an iterator gives them, with the work cut into `threads` runs of
/// consecutive items: the caller does the first and scoped threads the others, and the results are put together in the
/// order of the items, whatever order the threads finished in. Fewer than a few items per thread are done by the caller
/// alone (a thread costs more than a probe). A panic of `f` on any thread is the caller's panic.
pub(crate) fn map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    const SMALLEST_RUN: usize = 4;
    let began = std::time::Instant::now();
    let threads = threads
        .clamp(1, MOST)
        .min(items.len() / SMALLEST_RUN)
        .max(1);
    if threads == 1 {
        let out: Vec<R> = items.iter().map(&f).collect();
        let us = began.elapsed().as_micros() as u64;
        STATS[0].fetch_add(us, Relaxed);
        STATS[1].fetch_add(us, Relaxed);
        return out;
    }
    let run = items.len().div_ceil(threads);
    let busy = AtomicU64::new(0);
    let timed = |part: &[T]| -> Vec<R> {
        let at = std::time::Instant::now();
        let out: Vec<R> = part.iter().map(&f).collect();
        busy.fetch_add(at.elapsed().as_micros() as u64, Relaxed);
        out
    };
    let timed = &timed;
    let mut parts: Vec<std::thread::Result<Vec<R>>> = Vec::new();
    let first = std::thread::scope(|scope| {
        let handles: Vec<_> = items[run..]
            .chunks(run)
            .map(|part| scope.spawn(move || timed(part)))
            .collect();
        let first = timed(&items[..run]);
        parts.extend(handles.into_iter().map(|h| h.join()));
        first
    });
    let mut out = first;
    out.reserve(items.len() - out.len());
    for part in parts {
        match part {
            Ok(part) => out.extend(part),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
    STATS[0].fetch_add(busy.load(Relaxed), Relaxed);
    STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[2].fetch_add(items.len() as u64, Relaxed);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_text() {
        assert_eq!(threads_of(None), 0);
        assert_eq!(threads_of(Some("")), 0);
        assert_eq!(threads_of(Some("0")), 0);
        assert_eq!(threads_of(Some("1")), 0);
        assert_eq!(threads_of(Some("x")), 0);
        assert_eq!(threads_of(Some("2")), 2);
        assert_eq!(threads_of(Some(" 4 ")), 4);
        assert_eq!(threads_of(Some("on")), 4);
        assert_eq!(threads_of(Some("64")), MOST);
    }

    /// The results are the serial map's, item for item and in the same order, for every number of threads and every length
    /// (the cuts between runs fall everywhere: 0 items, 1, a run too short for a thread, a length that is not a multiple).
    #[test]
    fn the_parallel_map_gives_the_serial_results_in_the_serial_order() {
        let f = |x: &u64| x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (x >> 3);
        for n in [0usize, 1, 3, 4, 7, 8, 9, 63, 64, 65, 200, 1001] {
            let items: Vec<u64> = (0..n as u64).map(|i| i * i + 7).collect();
            let serial: Vec<u64> = items.iter().map(f).collect();
            for threads in 1..=9 {
                assert_eq!(
                    map(&items, threads, f),
                    serial,
                    "{n} items on {threads} threads"
                );
            }
        }
    }

    /// Threads that finish in the opposite order do not change the order of the results.
    #[test]
    fn the_order_of_the_results_does_not_depend_on_which_thread_is_done_first() {
        let items: Vec<u64> = (0..64).collect();
        // The first run is the slowest: it ends last.
        let out = map(&items, 4, |&x| {
            if x < 16 {
                std::thread::sleep(std::time::Duration::from_millis(30));
            }
            x * 3
        });
        assert_eq!(out, items.iter().map(|x| x * 3).collect::<Vec<_>>());
    }

    #[test]
    fn a_panic_in_a_thread_is_the_callers_panic() {
        let items: Vec<u64> = (0..64).collect();
        let failed = std::panic::catch_unwind(|| {
            map(
                &items,
                4,
                |&x| if x == 40 { panic!("a probe fails") } else { x },
            )
        });
        assert!(failed.is_err());
        // (And the next map works.)
        assert_eq!(map(&items, 4, |&x| x), items);
    }

    /// The probe of the pass on memory of our own, some blocks committed and some not: the parallel answers are the serial
    /// ones, for ranges that start and end anywhere.
    #[test]
    fn the_mapped_bytes_of_the_probes_are_the_same_on_one_thread_and_on_several() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 8 << 20;
        const BLOCK: usize = 64 << 10;
        // SAFETY: a private reservation of our own, committed in part and written by this thread alone before the
        // threads read it.
        unsafe {
            let base =
                VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            for block in 0..SIZE / BLOCK {
                // Three blocks of four are committed (and touched, so that they are in the working set).
                if block % 4 != 3 {
                    let at = base.add(block * BLOCK);
                    assert_eq!(
                        VirtualAlloc(at.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE),
                        at.cast()
                    );
                    at.write_bytes(0x5a, BLOCK);
                }
            }
            let start = base as usize;
            let mut x = 0x2545_f491_4f6c_dd1du64;
            let ranges: Vec<Option<(usize, usize)>> = (0..300)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let at = start + (x as usize % (SIZE - BLOCK));
                    let len = 1 + ((x >> 20) as usize % (SIZE / 8));
                    (i % 10 != 9).then_some((at, len.min(start + SIZE - at)))
                })
                .collect();
            let ask = |r: &Option<(usize, usize)>| {
                r.map(|(at, len)| (at, len, crate::texture::mapped_bytes(at as *const u8, len)))
            };
            let serial: Vec<_> = ranges.iter().map(ask).collect();
            assert!(
                serial.iter().flatten().any(|&(_, _, mapped)| mapped > 0),
                "no range had anything mapped"
            );
            for threads in [2, 3, 4, 8] {
                assert_eq!(map(&ranges, threads, ask), serial, "{threads} threads");
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }
}

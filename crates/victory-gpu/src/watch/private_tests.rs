//! Tests of WATCH2's GPU half: private runs (`super::private`) asked about with the guards' views in one range. The
//! runtime's half (making and putting back) has its tests in `victory-hle` xmem (`private_tests`).

use super::*;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE,
    VirtualAlloc2, VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// A placeholder of `a + p + c` blocks: `a` blocks of a view of a section, `p` blocks of write-watched private memory (one
/// allocation, told to `super::private`), `c` blocks of a view.
#[allow(dead_code)]
struct Layout {
    at: usize,
    a: usize,
    p: usize,
    c: usize,
    section: usize,
}

fn layout(a: usize, p: usize, c: usize) -> Layout {
    let total = a + p + c;
    // SAFETY (all): a placeholder, a section and views of our own, which stay for the process.
    unsafe {
        let _map = title_memory_remapping();
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            total * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(at, 0);
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            ((a + c).max(1) * PAGE) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        crate::title_memory_section(section as usize, ((a + c).max(1) * PAGE) as u64, true);
        // The pieces, each its own placeholder, cut off the front in order.
        let mut at_piece = at;
        for piece in [a, p] {
            if piece > 0 {
                VirtualFree(
                    at_piece as *mut _,
                    piece * PAGE,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                at_piece += piece * PAGE;
            }
        }
        let map = |to: usize, blocks: usize, offset: usize| {
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (offset * PAGE) as u64,
                blocks * PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            title_memory_remapped(to, blocks * PAGE);
            crate::title_memory_view(to, blocks * PAGE, section as usize, (offset * PAGE) as u64);
        };
        if a > 0 {
            map(at, a, 0);
        }
        if c > 0 {
            map(at + (a + p) * PAGE, c, a);
        }
        if p > 0 {
            let to = at + a * PAGE;
            let got = VirtualAlloc2(
                GetCurrentProcess(),
                to as *const _,
                p * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(
                got as usize, to,
                "write-watched memory in place of a placeholder"
            );
            title_memory_remapped(to, p * PAGE);
            title_memory_private(to, p * PAGE);
        }
        Layout {
            at,
            a,
            p,
            c,
            section: section as usize,
        }
    }
}

impl Layout {
    fn end(&self) -> usize {
        self.at + (self.a + self.p + self.c) * PAGE
    }

    fn block(&self, i: usize) -> usize {
        self.at / PAGE + i
    }

    /// Writes one byte of kernel page `part` of block `i`.
    fn write(&self, i: usize, part: usize) {
        // SAFETY: committed memory of the layout.
        unsafe { ((self.at + i * PAGE + part * KERNEL_PAGE + 8) as *mut u8).write_volatile(1) };
    }

    /// The blocks of the range found written by an asking after `since`, the asking's number.
    fn ask(&self, since: u64) -> (u64, Vec<usize>) {
        let (now, written) = writes(self.at, self.end(), true).expect("watched or guarded");
        (
            now,
            written
                .into_iter()
                .filter(|w| w.1 > since)
                .map(|w| w.0 - self.at / PAGE)
                .collect(),
        )
    }
}

/// A run of private blocks is asked about by the kernel: what the title wrote is told, by the 4 KiB page, once.
#[test]
fn a_private_run_tells_the_pages_written_and_each_once() {
    let l = layout(0, 4, 0);
    assert!(private::any(l.block(0), l.block(4)));
    let (first, _) = l.ask(0);
    l.write(1, 3);
    l.write(3, 15);
    l.write(3, 0);
    let (second, blocks) = l.ask(first);
    assert_eq!(blocks, [1, 3]);
    let parts = parts_written(&[(l.block(1), first), (l.block(3), first)]);
    assert_eq!(parts, [1 << 3, 1 | 1 << 15]);
    let (_, blocks) = l.ask(second);
    assert!(blocks.is_empty(), "told once: {blocks:?}");
    title_memory_unprivate(l.at, 4 * PAGE);
    assert!(!private::any(l.block(0), l.block(4)));
}

/// A range with views and a private run between: each kind answers for its own blocks, in one asking.
#[test]
fn a_range_of_views_and_a_private_run_is_asked_about_in_segments() {
    let l = layout(2, 3, 2);
    let (mut last, _) = l.ask(0);
    for round in 0..40usize {
        let block = round * 5 % 7;
        l.write(block, round % PARTS);
        let (now, blocks) = l.ask(last);
        assert!(
            blocks.contains(&block),
            "round {round}: block {block} was written and not told: {blocks:?}"
        );
        // The private run's blocks are told by their pages; the views' by their blocks: nothing else is told.
        assert_eq!(blocks, [block], "round {round}");
        last = now;
        // And once.
        let (now, again) = l.ask(last);
        assert!(again.is_empty(), "round {round}: {again:?}");
        last = now;
    }
    title_memory_unprivate(l.at + 2 * PAGE, 3 * PAGE);
}

/// `VICTORY_LANE_LEAN`: a private run cut out of a range is asked about as it is, not cut out again: what is told is what the
/// other way tells, whichever of the two a thread is in (the ask of one layout alternates them).
#[test]
fn the_lean_asking_of_a_private_run_tells_what_the_old_one_tells() {
    let l = layout(2, 3, 2);
    let (mut last, _) = l.ask(0);
    for round in 0..40usize {
        crate::lane14::force(round % 2 == 0);
        let block = round * 5 % 7;
        l.write(block, round % PARTS);
        l.write((block + 3) % 7, (round + 5) % PARTS);
        let (now, blocks) = l.ask(last);
        let mut want = vec![block, (block + 3) % 7];
        want.sort_unstable();
        assert_eq!(blocks, want, "round {round}");
        last = now;
        let (now, again) = l.ask(last);
        assert!(again.is_empty(), "round {round}: {again:?}");
        last = now;
    }
    crate::lane14::force(false);
    // (The segments of a range are the same ones whole: one private run is one segment.)
    assert_eq!(private::segments(l.block(2), l.block(5)), [(true, l.block(2), l.block(5))]);
    assert_eq!(private::segments(l.block(1), l.block(6)), [(false, l.block(1), l.block(2)), (true, l.block(2), l.block(5)), (false, l.block(5), l.block(6))]);
    title_memory_unprivate(l.at + 2 * PAGE, 3 * PAGE);
}

/// What a kernel that refuses (the memory is not watched) is answered with is every page written: never a missed write.
#[test]
fn a_run_the_kernel_refuses_is_told_whole() {
    use windows_sys::Win32::System::Memory::VirtualAlloc;
    // SAFETY: memory of our own, not write-watched.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            2 * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    let (first, last) = (at / PAGE, at / PAGE + 2);
    // (A run named private that is not: what the runtime's mistake or a freed run would look like.)
    super::private::title_memory_private(at, 2 * PAGE);
    let (_, written) = writes(at, at + 2 * PAGE, true).expect("answered");
    assert_eq!(
        written.iter().map(|w| w.0).collect::<Vec<_>>(),
        (first..last).collect::<Vec<_>>()
    );
    title_memory_unprivate(at, 2 * PAGE);
}

/// What the title wrote in a run just before it is put back to views is told by the next asking.
#[test]
fn what_was_written_before_a_run_is_given_back_is_told() {
    let l = layout(1, 2, 0);
    let (first, _) = l.ask(0);
    l.write(1, 7);
    title_memory_unprivate(l.at + PAGE, 2 * PAGE);
    // (Views again, in the test's world: the blocks are guarded or reported by the next asking either way.)
    let (_, blocks) = l.ask(first);
    assert!(blocks.contains(&1), "{blocks:?}");
}

/// Threads write pages of a range that is views, a private run and views, and ask about parts of it at the same time:
/// whoever wrote before asking is told of it (the check of `many_askers_tests`, across the two kinds of memory).
#[test]
fn no_write_is_lost_between_askers_across_views_and_a_private_run() {
    const THREADS: usize = 6;
    let l = layout(3, 4, 3);
    let blocks = l.a + l.p + l.c;
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let l = &l;
            s.spawn(move || {
                let mut last = [0u64; 10];
                let mut seed = t as u64 * 7919 + 1;
                let mut next = |n: usize| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as usize % n
                };
                for _ in 0..1500 {
                    let block = next(blocks);
                    let from = block - next(block.min(4) + 1);
                    let to = block + 1 + next((blocks - block).min(4));
                    // SAFETY: committed memory of the layout; what racing writers leave in it does not matter.
                    unsafe {
                        ((l.at + block * PAGE + next(PARTS) * KERNEL_PAGE + t * 8) as *mut u64)
                            .write_volatile(1)
                    };
                    let (now, written) = writes(l.at + from * PAGE, l.at + to * PAGE, true)
                        .expect("watched or guarded");
                    let number = written
                        .iter()
                        .find(|w| w.0 == l.at / PAGE + block)
                        .map_or(0, |w| w.1);
                    assert!(
                        number > last[block],
                        "block {block}: {number} is not after {}",
                        last[block]
                    );
                    for x in &mut last[from..to] {
                        *x = now;
                    }
                }
            });
        }
    });
    title_memory_unprivate(l.at + 3 * PAGE, 4 * PAGE);
}

/// A block that faults in enough frames in a row is named to the runtime, once.
#[test]
fn hot_blocks_are_named_to_the_backer_after_their_streak() {
    struct Stub;
    impl PrivateBacker for Stub {
        fn promote(&self, _blocks: &[usize]) -> usize {
            0
        }
        fn demote_all(&self) -> usize {
            0
        }
    }
    static STUB: Stub = Stub;
    let _ = set_private_backer(&STUB);
    private::LEVEL_IN_TEST.set(1);
    let block = 0x7777_0000usize;
    let frame = 100u64;
    let mut entry = 0;
    for f in 0..3 {
        entry = hot_after(entry, frame + f);
        private::consider(block, entry, frame + f);
        assert_eq!(
            private::CANDIDATES.contains(block),
            f == 2,
            "after {} frames",
            f + 1
        );
    }
    // Not twice, and not after it was made.
    private::CANDIDATES.remove(block);
    private::PRIVATE.insert(block);
    private::consider(block, entry, frame + 2);
    assert!(!private::CANDIDATES.contains(block));
    private::PRIVATE.remove(block);
    private::LEVEL_IN_TEST.set(0);
}

/// A placed heap is named to the runtime until its blocks are private (not twice at once: it rests between looks, longer when
/// the runtime made nothing), again when a run of it was put back, and never with the switch off.
#[test]
fn a_descriptor_heap_is_named_to_the_runtime_until_its_blocks_are_private() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::time::{Duration, Instant};
    const BASE: usize = 0x6A00_0000;
    const BLOCKS: usize = 6;
    struct Stub {
        asked: Mutex<Vec<Vec<usize>>>,
        make: AtomicBool,
    }
    impl PrivateBacker for Stub {
        fn promote(&self, blocks: &[usize]) -> usize {
            // (The heaps other tests made are named too: only this test's are looked at.)
            let mine: Vec<usize> = blocks
                .iter()
                .copied()
                .filter(|b| (BASE..BASE + BLOCKS).contains(b))
                .collect();
            if mine.is_empty() {
                return 0;
            }
            self.asked.lock().unwrap().push(mine.clone());
            if self.make.load(Relaxed) {
                mine.iter().for_each(|&b| {
                    private::PRIVATE.insert(b);
                });
                mine.len()
            } else {
                0
            }
        }
        fn demote_all(&self) -> usize {
            0
        }
    }
    let stub = Stub {
        asked: Mutex::new(Vec::new()),
        make: AtomicBool::new(false),
    };
    let asked = || stub.asked.lock().unwrap().len();
    let (start, end) = (BASE * PAGE, (BASE + BLOCKS) * PAGE);
    heap_created(start, end);
    assert!((BASE..BASE + BLOCKS).all(|b| private::HEAP_BLOCKS.contains(b)));
    assert!(!private::HEAP_BLOCKS.contains(BASE + BLOCKS));
    let t0 = Instant::now();
    // The switch is off: nothing is asked.
    private::HEAP_IN_TEST.set(false);
    private::promote_heaps(&stub, t0);
    assert_eq!(asked(), 0);
    private::HEAP_IN_TEST.set(true);
    // On: every block is named, once; it rests, and the runtime made none, so it rests for a second.
    private::promote_heaps(&stub, t0);
    assert_eq!(asked(), 1);
    assert_eq!(
        stub.asked.lock().unwrap()[0],
        (BASE..BASE + BLOCKS).collect::<Vec<_>>()
    );
    private::promote_heaps(&stub, t0 + Duration::from_millis(200));
    assert_eq!(asked(), 1, "named again while it rests");
    // The runtime can now: a look later it is named again, and all of it is made.
    stub.make.store(true, Relaxed);
    private::promote_heaps(&stub, t0 + Duration::from_secs(5));
    assert_eq!(asked(), 2);
    assert!((BASE..BASE + BLOCKS).all(|b| private::PRIVATE.contains(b)));
    // All private: it is not named, however late the look.
    private::promote_heaps(&stub, t0 + Duration::from_secs(60));
    assert_eq!(asked(), 2);
    // A run of it is put back to views: those blocks are named, and only they.
    private::PRIVATE.remove(BASE + 2);
    private::PRIVATE.remove(BASE + 3);
    private::promote_heaps(&stub, t0 + Duration::from_secs(120));
    assert_eq!(asked(), 3);
    assert_eq!(stub.asked.lock().unwrap()[2], [BASE + 2, BASE + 3]);
    // The heap is gone: nobody names it, and the census forgets its blocks.
    heap_dropped(start, end);
    assert!((BASE..BASE + BLOCKS).all(|b| !private::HEAP_BLOCKS.contains(b)));
    for b in BASE..BASE + BLOCKS {
        private::PRIVATE.remove(b);
    }
    private::promote_heaps(&stub, t0 + Duration::from_secs(240));
    assert_eq!(asked(), 3);
    private::HEAP_IN_TEST.set(false);
}

/// The records of a descriptor heap in views and a private run, written by title threads while another thread asks the way
/// the heap-sync rounds do (`Tracked::take`): no write is lost, and what a round hands over is never older than what the
/// title had written (and published) before the round began, so no record the card reads is stale.
#[test]
fn heap_records_are_never_lost_or_stale_across_views_and_a_private_run() {
    use std::sync::atomic::{
        AtomicU64,
        Ordering::{Acquire, Release},
    };
    const SLOT: usize = 32;
    const WRITERS: usize = 4;
    const WRITES: usize = 40_000;
    let l = layout(2, 4, 2);
    let slots = (l.a + l.p + l.c) * PAGE / SLOT;
    let tracked = track(l.at, l.end() - l.at, true).expect("watched or guarded");
    let committed: Vec<AtomicU64> = (0..slots).map(|_| AtomicU64::new(0)).collect();
    let done = AtomicU64::new(0);
    let read = |slot: usize| {
        // SAFETY: committed memory of the layout.
        unsafe { ((l.at + slot * SLOT) as *const u64).read_volatile() }
    };
    // What the host's copy of the heap holds, made from the ranges a round hands over.
    let mut mirror = vec![0u64; slots];
    let round = |mirror: &mut [u64]| {
        let snap: Vec<u64> = committed.iter().map(|c| c.load(Acquire)).collect();
        for (from, to) in tracked.take(l.at, l.end()) {
            for slot in (from - l.at) / SLOT..(to - l.at).div_ceil(SLOT) {
                mirror[slot] = read(slot);
            }
        }
        for slot in 0..slots {
            assert!(
                mirror[slot] >= snap[slot],
                "record {slot} (block {}): the round holds version {} and {} was published before it began",
                slot * SLOT / PAGE,
                mirror[slot],
                snap[slot]
            );
        }
    };
    std::thread::scope(|s| {
        for t in 0..WRITERS {
            let (committed, done) = (&committed, &done);
            let at = l.at;
            s.spawn(move || {
                let mut seed = t as u64 * 104_729 + 3;
                let mut next = |n: usize| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as usize % n
                };
                let mut version = vec![0u64; slots];
                for i in 0..WRITES {
                    // (Each thread has its records, a quarter of them: slot % WRITERS == t.)
                    let slot = next(slots / WRITERS) * WRITERS + t;
                    version[slot] += 1;
                    // SAFETY: committed memory of the layout; the slot is this thread's.
                    unsafe { ((at + slot * SLOT) as *mut u64).write_volatile(version[slot]) };
                    committed[slot].store(version[slot], Release);
                    if i % 64 == 0 {
                        std::thread::yield_now();
                    }
                }
                done.fetch_add(1, Release);
            });
        }
        while done.load(Acquire) < WRITERS as u64 {
            round(&mut mirror);
        }
    });
    // The writers are done: one more round, and the host's copy is the heap.
    round(&mut mirror);
    for slot in 0..slots {
        assert_eq!(
            mirror[slot],
            read(slot),
            "record {slot} (block {})",
            slot * SLOT / PAGE
        );
    }
    title_memory_unprivate(l.at + l.a * PAGE, l.p * PAGE);
}

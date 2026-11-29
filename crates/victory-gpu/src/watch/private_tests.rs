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
        private::consider(block, entry, frame + f, false);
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
    private::consider(block, entry, frame + 2, true);
    assert!(!private::CANDIDATES.contains(block));
    private::PRIVATE.remove(block);
    private::LEVEL_IN_TEST.set(0);
}

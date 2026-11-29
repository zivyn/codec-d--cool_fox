//! `VICTORY_REFRESH_PRUNE` and `VICTORY_REFRESH_PREFETCH` (`refresh3.rs`): the spans a prune leaves are the serial prune's, in
//! the same order, whatever the parts and the threads; and the bytes of a front flush with them are the serial flush's.

use super::Batch;
use super::refresh_tests::ONE;
use crate::refresh3::{self, Prune, Span};
use crate::shadow::Shadow;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n.max(1)
    }
}

/// Copies of no memory at all, at addresses of their own (nothing of them is read).
fn fakes(count: usize) -> Vec<Arc<Shadow>> {
    static DATA: [u8; 8] = [0; 8];
    (0..count)
        .map(|i| {
            Shadow::unbacked(
                ((1usize << 33) + i * (1 << 24)) as u64,
                DATA.as_ptr().cast_mut(),
                8 << 20,
                false,
            )
        })
        .collect()
}

/// A rule that depends on the span alone, as a copy's answer does on its notes: two thirds of the spans are known.
fn known(_: &Shadow, from: usize, to: usize) -> bool {
    (from / 4096 + to / 8192) % 3 != 1
}

#[test]
fn a_prune_leaves_the_spans_the_serial_prune_leaves_in_their_order() {
    let copies = fakes(37);
    let mut random = Random(0x1234_5678_9ABC_DEF1);
    let before = refresh3::across_total();
    for round in 0..200 {
        let n = random.below(900);
        let spans: Vec<Span> = (0..n)
            .map(|_| {
                let from = random.below(1 << 22);
                (
                    copies[random.below(copies.len())].clone(),
                    from,
                    from + 1 + random.below(1 << 16),
                )
            })
            .collect();
        let want: Vec<(usize, usize, usize)> = spans
            .iter()
            .filter(|s| !known(&s.0, s.1, s.2))
            .map(|s| (Arc::as_ptr(&s.0) as usize, s.1, s.2))
            .collect();
        for prune in [
            Prune::of_test(1, 1, false),
            Prune::of_test(1, 3, true),
            Prune::of_test(2, 7, true),
            Prune::of_test(96, 32, false),
            Prune::of_test(96, 32, true),
            Prune::of_test(512, 256, true),
        ] {
            for wide in [true, false] {
                let mut got = spans.clone();
                refresh3::retain_spans(&mut got, wide, prune, known);
                let got: Vec<_> = got
                    .iter()
                    .map(|s| (Arc::as_ptr(&s.0) as usize, s.1, s.2))
                    .collect();
                assert_eq!(
                    got, want,
                    "round {round}: {n} spans, wide {wide}, {prune:?}"
                );
            }
        }
    }
    assert!(
        refresh3::across_total() > before,
        "no prune was across the threads"
    );
}

#[test]
fn the_spans_that_no_copy_noted_are_the_same_ones_across_threads() {
    // (Copies of no memory note nothing. The numbers are by copy, as the records of a pass hold them.)
    let copies = fakes(29);
    let mut random = Random(0x0F0F_1234_5678_ABCD);
    for round in 0..100 {
        let n = random.below(700);
        let spans: Vec<(u32, usize, usize)> = (0..n)
            .map(|_| {
                let copy = random.below(copies.len());
                let from = (1usize << 33) + copy * (1 << 24) + random.below(1 << 22);
                (copy as u32, from, from + 1 + random.below(1 << 16))
            })
            .collect();
        let want: Vec<usize> = (0..n)
            .filter(|&i| {
                !copies[spans[i].0 as usize].nothing_new_noted(spans[i].1, spans[i].2 - spans[i].1)
            })
            .collect();
        for prune in [
            Prune::of_test(1, 2, true),
            Prune::of_test(50, 32, false),
            Prune::of_test(1000, 256, true),
        ] {
            for wide in [true, false] {
                assert_eq!(
                    refresh3::unnoted(&copies, &spans, wide, prune),
                    want,
                    "round {round}: {n} spans, wide {wide}, {prune:?}"
                );
            }
        }
    }
}

fn title(len: usize) -> usize {
    // SAFETY: a plain allocation, never given back (copies of it stay in the guards).
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    at
}

fn memory(len: usize) -> *mut u8 {
    // SAFETY: a plain allocation.
    unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
        .cast()
    }
}

/// A front flush pruned across the threads, with the lines ahead, leaves each copy holding what title memory holds in every
/// span, as the flush with neither switch does, whatever the title wrote between the flushes (300 rounds, many spans in
/// each, so that the parts are several).
#[test]
fn a_front_flush_pruned_across_threads_leaves_what_the_old_flush_leaves() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    const LEN: usize = 12 * PAGE;
    let region = title(LEN);
    let shapes = [
        (0, LEN),
        (100, LEN - 5000),
        (3 * PAGE + 777, 9 * PAGE + 10),
        (8 * PAGE, 8 * PAGE + 300),
        (PAGE, 10 * PAGE),
        (5 * PAGE + 5, 7 * PAGE),
    ];
    // Three sets of copies of the same memory: the old flush, the prune across threads, the lines ahead alone.
    let sets: Vec<Vec<(Arc<Shadow>, *mut u8, usize, usize)>> = (0..3)
        .map(|_| {
            shapes
                .iter()
                .map(|&(from, to)| {
                    let data = memory(to - from);
                    (
                        Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false),
                        data,
                        region + from,
                        to - from,
                    )
                })
                .collect()
        })
        .collect();
    let mut random = Random(0xFEED_5EED_0BAD_CAFE);
    let across_before = refresh3::across_total();
    for round in 0..300 {
        for _ in 0..1 + random.below(6) {
            // SAFETY: title memory of the test's own.
            unsafe {
                ((region + random.below(LEN)) as *mut u8)
                    .write_volatile(1 + random.below(250) as u8)
            };
        }
        // Many spans inside the copies, of both sizes: the look is the one that is asked of a flush of few, the noted look of many.
        let many = if round % 2 == 0 {
            3 + random.below(20)
        } else {
            260 + random.below(200)
        };
        let spans: Vec<(usize, usize, usize)> = (0..many)
            .map(|_| {
                let copy = random.below(shapes.len());
                let (start, len) = (sets[0][copy].2, sets[0][copy].3);
                let from = start + random.below(len);
                (
                    copy,
                    from,
                    (from + 1 + random.below(2 * PAGE)).min(start + len),
                )
            })
            .collect();
        for (which, set) in sets.iter().enumerate() {
            match which {
                0 => refresh3::force(None, false),
                1 => refresh3::force(Some(2), true),
                _ => refresh3::force(Some(0), true),
            }
            let list = spans
                .iter()
                .map(|&(copy, from, to)| (set[copy].0.clone(), from, to))
                .collect();
            Batch::new(true).front_go(list, Vec::new(), None, false);
            refresh3::force(None, false);
        }
        for (which, set) in sets.iter().enumerate() {
            for &(copy, from, to) in &spans {
                let (data, start) = (set[copy].1, set[copy].2);
                // SAFETY: the copy's own bytes and title memory, which nobody writes now.
                let (held, title) = unsafe {
                    (
                        std::slice::from_raw_parts(data.add(from - start), to - from),
                        std::slice::from_raw_parts(from as *const u8, to - from),
                    )
                };
                assert!(
                    held == title,
                    "round {round}: set {which} does not hold what the title holds at {from:#x}..{to:#x}"
                );
            }
        }
    }
    assert!(
        refresh3::across_total() > across_before,
        "no flush was pruned across the threads"
    );
}

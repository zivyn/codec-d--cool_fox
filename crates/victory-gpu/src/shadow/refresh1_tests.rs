//! perf/refresh1: no changed byte is missed by a refresh whatever the mode of `VICTORY_PAGE_REFRESH`, with the title
//! writing while the copies are refreshed (the invariant: a write that was done before a refresh began is in the copy
//! when the refresh has ended), and what a frame's refresh walk costs by mode on write-watched memory of the runner's
//! (`refresh_bench_*`, ignored: the CI's `bench_refresh` runs them in release).

use super::{PAGE, Shadow};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;

fn region(pages: usize) -> usize {
    // SAFETY: memory of ours, released by the test that asks for it.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    at
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n.max(1)
    }
}

/// A copy of `[start, start + len)` of the region, in `mode`, and the bytes it keeps (`side`, never moved).
struct Copy {
    shadow: Arc<Shadow>,
    side: Vec<u8>,
    mode: u8,
    start: usize,
    len: usize,
}

fn copy_of(start: usize, len: usize, mode: u8) -> Copy {
    let mut side = vec![0u8; len];
    let shadow = Shadow::unbacked(start as u64, side.as_mut_ptr(), len as u64, false);
    Copy {
        shadow,
        side,
        mode,
        start,
        len,
    }
}

/// What a submission's flush does to one span of a copy, in the order `Batch::front_go` does it: the gate that needs no
/// look, the look, the refresh. Returns the bytes copied. (The copy's mode is the thread's: set here.)
fn refresh_span(c: &Copy, from: usize, to: usize) -> usize {
    crate::pagedrive::force_mode(Some(c.mode));
    let len = to - from;
    let copied = if c.shadow.nothing_new_noted(from, len) || c.shadow.nothing_new(from, len) {
        0
    } else {
        c.shadow.update(from, len)
    };
    crate::pagedrive::force_mode(None);
    copied
}

/// The title's writers' slots: eight bytes at a place in each page, each owned by one writer, holding how many times it
/// was written. `done[slot]` is that count once the write was made.
struct Slots {
    at: usize,
    pages: usize,
    done: Vec<AtomicU64>,
}

const SLOTS_PER_PAGE: usize = 24;

impl Slots {
    fn new(at: usize, pages: usize) -> Slots {
        Slots {
            at,
            pages,
            done: (0..pages * SLOTS_PER_PAGE)
                .map(|_| AtomicU64::new(0))
                .collect(),
        }
    }

    /// The address of a slot: spread over the page, none on the first or last bytes of it.
    fn address(&self, slot: usize) -> usize {
        self.at + (slot / SLOTS_PER_PAGE) * PAGE + 4000 + (slot % SLOTS_PER_PAGE) * 2656
    }
}

/// `writers` threads that write their slots (slot `s` is the writer's if `s % writers` is its number), at random, until
/// `stop`.
fn write_until(slots: &Slots, writers: usize, stop: &AtomicBool) {
    std::thread::scope(|scope| {
        for w in 0..writers {
            scope.spawn(move || {
                let mut random = Random(0x9E37_79B9_7F4A_7C15 ^ ((w as u64 + 1) << 32));
                let mine = slots.pages * SLOTS_PER_PAGE / writers;
                while !stop.load(Ordering::Relaxed) {
                    let slot = random.below(mine) * writers + w;
                    let next = slots.done[slot].load(Ordering::Relaxed) + 1;
                    // SAFETY: inside the region, which the test keeps until the writers are joined.
                    unsafe { (slots.address(slot) as *mut u64).write_volatile(next) };
                    slots.done[slot].store(next, Ordering::Release);
                    if next % 64 == 0 {
                        std::thread::yield_now();
                    }
                }
            });
        }
    });
}

/// The slots wholly inside `[from, to)`, with how many writes of each were done by now.
fn done_in(slots: &Slots, from: usize, to: usize) -> Vec<(usize, u64)> {
    (0..slots.pages * SLOTS_PER_PAGE)
        .filter(|&s| slots.address(s) >= from && slots.address(s) + 8 <= to)
        .map(|s| (s, slots.done[s].load(Ordering::Acquire)))
        .collect()
}

/// Refreshes of copies in the modes 0, 1 and 2, in ranges that cut pages, one asking for the round standing now and then,
/// while writers write: after each, every slot the writers had written before the round began and that lies in the range
/// is in the copy (as the copy's bytes say: not older than what was done).
fn no_write_is_missed(seconds: u64) {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    const N: usize = 16;
    let at = region(N);
    let slots = Slots::new(at, N);
    // Whole, and partial ones that begin and end inside pages.
    let shape = [
        (0, N * PAGE),
        (0, N * PAGE),
        (0, N * PAGE),
        (3 * PAGE + 777, 8 * PAGE + 10),
        (PAGE / 2, 12 * PAGE),
    ];
    let mut copies: Vec<Copy> = Vec::new();
    for mode in [0u8, 1, 2] {
        for &(from, len) in &shape {
            copies.push(copy_of(at + from, len, mode));
        }
    }
    let missed_before = crate::pagedrive::missed_total();
    let stop = AtomicBool::new(false);
    let mut failures: Vec<String> = Vec::new();
    let mut rounds = 0u64;
    std::thread::scope(|scope| {
        let writing = scope.spawn(|| write_until(&slots, 3, &stop));
        let mut random = Random(0xA5A5_1234_5678_9ABD);
        let began = std::time::Instant::now();
        while began.elapsed().as_secs() < seconds && failures.is_empty() {
            rounds += 1;
            // A range that cuts pages at both ends, a few pages long, now and then the whole region.
            let (from, to) = if random.below(8) == 0 {
                (at, at + N * PAGE)
            } else {
                let from = at + random.below(N * PAGE - 1);
                (from, (from + 1 + random.below(5 * PAGE)).min(at + N * PAGE))
            };
            // What was written before the round began.
            let before = done_in(&slots, from, to);
            let asking = random.below(2) == 0;
            if asking {
                crate::watch::ask_once(&[(from, to)]);
            }
            // The copies in turn, a thread each as the kept threads do the jobs of a flush.
            std::thread::scope(|jobs| {
                for c in copies.iter() {
                    // (Each job writes its own copy's bytes, through the copy's pointer, and nothing else does.)
                    jobs.spawn(move || {
                        let (a, b) = (from.max(c.start), to.min(c.start + c.len));
                        if a < b {
                            refresh_span(c, a, b);
                        }
                    });
                }
            });
            if asking {
                crate::watch::ask_once_end();
            }
            for (i, c) in copies.iter().enumerate() {
                for &(slot, count) in &before {
                    let address = slots.address(slot);
                    if address < c.start
                        || address + 8 > c.start + c.len
                        || address < from
                        || address + 8 > to
                    {
                        continue;
                    }
                    let held = u64::from_le_bytes(
                        c.side[address - c.start..address - c.start + 8]
                            .try_into()
                            .unwrap(),
                    );
                    if held < count {
                        failures.push(format!(
                            "round {rounds}: copy {i} (mode {}, {:#x}+{:#x}) refreshed {from:#x}..{to:#x} (asking {asking}) holds write {held} of slot {slot}, \
                             {count} was done before the round began",
                            c.mode,
                            c.start - at,
                            c.len
                        ));
                        break;
                    }
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        writing.join().unwrap();
    });
    assert!(failures.is_empty(), "a write was missed: {}", failures[0]);
    // The writers are done: refresh everything, and every copy is the title's memory.
    crate::watch::ask_once(&[(at, at + N * PAGE)]);
    for c in &copies {
        refresh_span(c, c.start, c.start + c.len);
    }
    crate::watch::ask_once_end();
    for (i, c) in copies.iter().enumerate() {
        // SAFETY: the region, with nobody writing.
        let title = unsafe { std::slice::from_raw_parts(c.start as *const u8, c.len) };
        assert!(
            c.side == title,
            "copy {i} (mode {}) does not end as the title's memory is, after {rounds} rounds",
            c.mode
        );
    }
    assert_eq!(
        crate::pagedrive::missed_total(),
        missed_before,
        "the journal says pages stale that the ledger does not hold"
    );
    for c in &copies {
        crate::pagedrive::retire(c.shadow.ledger());
    }
    // SAFETY: the region made above, with no thread on it.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    assert!(rounds > 20, "the test made {rounds} rounds");
}

/// The title writes while copies in the three modes are refreshed, ranges cutting pages and the asking standing or not:
/// no write done before a refresh began is missing from the copy after it, and the copies end as the title's memory is.
#[test]
fn a_write_done_before_a_refresh_is_in_the_copy_after_it_in_every_mode() {
    no_write_is_missed(2);
}

/// The same for a long time (the CI's `bench_refresh` job runs it).
#[test]
#[ignore]
fn refresh_stress_no_write_is_missed() {
    let seconds = std::env::var("VICTORY_STRESS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    no_write_is_missed(seconds);
    println!("refresh_bench stress: {seconds} s, no write missed");
}

/// What a frame's refresh walk costs on write-watched memory, by mode: a big view (a copy of 2,900 pages that holds one
/// entry in the journal for each page the title ever wrote), small copies, the title writing a few hundred pages a frame,
/// 14 submissions of some 190 spans: the asking, the gate, the look, the refresh, in nanoseconds a span and
/// microseconds a submission, on one thread (the lane's own part) and then on four.
#[test]
#[ignore]
fn refresh_bench_walk_by_mode() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    const BIG: usize = 2900;
    const SMALL: usize = 600;
    const SMALL_PAGES: usize = 2;
    const PAGES: usize = BIG + SMALL * SMALL_PAGES;
    const SUBS: usize = 14;
    const FRAMES: usize = 40;
    const WARM: usize = 8;
    const WRITES: usize = 600;
    let at = region(PAGES);
    let write = |page: usize, offset: usize, byte: u8| {
        // SAFETY: inside the region.
        unsafe { ((at + page * PAGE + offset) as *mut u8).write_volatile(byte) }
    };
    for mode in [0u8, 2] {
        let mut copies = vec![copy_of(at, BIG * PAGE, mode)];
        for i in 0..SMALL {
            copies.push(copy_of(
                at + (BIG + i * SMALL_PAGES) * PAGE,
                SMALL_PAGES * PAGE,
                mode,
            ));
        }
        // Every page written once, asked about, and every copy takes everything: the journal holds all of it.
        for page in 0..PAGES {
            write(page, 7, 1);
        }
        crate::watch::ask_once(&[(at, at + PAGES * PAGE)]);
        for c in &copies {
            refresh_span(c, c.start, c.start + c.len);
        }
        crate::watch::ask_once_end();
        let mut random = Random(0x1357_9BDF_2468_ACE1);
        let mut byte = 1u8;
        let mut totals = [0f64; 4];
        let mut counts = [0u64; 3];
        let mut bytes = 0usize;
        let mut spans_all = 0usize;
        let mut frames_done = 0usize;
        for frame in 0..WARM + FRAMES {
            let measured = frame >= WARM;
            for _ in 0..SUBS {
                // The title's writes of this part of the frame.
                for _ in 0..WRITES / SUBS {
                    byte = byte.wrapping_add(1).max(1);
                    write(random.below(PAGES), 100 + random.below(60_000), byte);
                }
                // The spans of the submission: some on the big view, most whole small copies.
                let mut spans: Vec<(usize, usize, usize)> = Vec::new();
                for _ in 0..20 {
                    let first = random.below(BIG - 8);
                    let long = random.below(10) == 0;
                    let pages = 1 + random.below(if long { 64 } else { 3 });
                    let (a, b) = (
                        at + first * PAGE + random.below(PAGE / 2),
                        at + (first + pages.min(BIG - first)) * PAGE,
                    );
                    spans.push((0, a, b));
                }
                for _ in 0..170 {
                    let i = 1 + random.below(SMALL);
                    spans.push((i, copies[i].start, copies[i].start + copies[i].len));
                }
                let t = std::time::Instant::now();
                let ranges: Vec<(usize, usize)> = spans.iter().map(|&(_, a, b)| (a, b)).collect();
                crate::watch::ask_once(&ranges);
                let asked = t.elapsed();
                crate::pagedrive::force_mode(Some(mode));
                let t = std::time::Instant::now();
                let mut left: Vec<usize> = Vec::new();
                for (i, &(c, a, b)) in spans.iter().enumerate() {
                    if !copies[c].shadow.nothing_new_noted(a, b - a) {
                        left.push(i);
                    }
                }
                let gated = t.elapsed();
                let t = std::time::Instant::now();
                let mut stale: Vec<usize> = Vec::new();
                for &i in &left {
                    let (c, a, b) = spans[i];
                    if !copies[c].shadow.nothing_new(a, b - a) {
                        stale.push(i);
                    }
                }
                let looked = t.elapsed();
                let t = std::time::Instant::now();
                let mut copied = 0usize;
                for &i in &stale {
                    let (c, a, b) = spans[i];
                    copied += copies[c].shadow.update(a, b - a);
                }
                let updated = t.elapsed();
                crate::pagedrive::force_mode(None);
                crate::watch::ask_once_end();
                if measured {
                    totals[0] += asked.as_nanos() as f64;
                    totals[1] += gated.as_nanos() as f64;
                    totals[2] += looked.as_nanos() as f64;
                    totals[3] += updated.as_nanos() as f64;
                    counts[0] += spans.len() as u64;
                    counts[1] += left.len() as u64;
                    counts[2] += stale.len() as u64;
                    bytes += copied;
                    spans_all += spans.len();
                }
            }
            if measured {
                frames_done += 1;
            }
        }
        let f = frames_done as f64;
        println!(
            "refresh_bench mode {mode}: per frame {:.0} spans, {:.0} left after the gate, {:.0} stale after the look, {:.2} MB copied; \
             ms a frame: asking {:.3}, gate {:.3}, look {:.3}, refresh {:.3} (all {:.3}); ns a span: gate {:.0}, look {:.0} (of those left), refresh {:.0} (of those stale)",
            counts[0] as f64 / f,
            counts[1] as f64 / f,
            counts[2] as f64 / f,
            bytes as f64 / f / 1e6,
            totals[0] / f / 1e6,
            totals[1] / f / 1e6,
            totals[2] / f / 1e6,
            totals[3] / f / 1e6,
            (totals[0] + totals[1] + totals[2] + totals[3]) / f / 1e6,
            totals[1] / spans_all as f64,
            totals[2] / counts[1].max(1) as f64,
            totals[3] / counts[2].max(1) as f64,
        );
        // Everything once more: every copy is the title's memory.
        crate::watch::ask_once(&[(at, at + PAGES * PAGE)]);
        for c in &copies {
            refresh_span(c, c.start, c.start + c.len);
        }
        crate::watch::ask_once_end();
        for (i, c) in copies.iter().enumerate() {
            // SAFETY: the region, nobody writes.
            let title = unsafe { std::slice::from_raw_parts(c.start as *const u8, c.len) };
            assert!(
                c.side == title,
                "copy {i} (mode {mode}) does not end as the title's memory is"
            );
        }
        for c in &copies {
            crate::pagedrive::retire(c.shadow.ledger());
        }
    }
    // SAFETY: the region made above.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
}

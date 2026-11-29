//! What the kernel's asking costs on this machine, for the job `bench-wwatch` (release, ignored): a call over clean memory
//! by the size of the range, a call that finds and resets pages by their number, the same with other threads running (the
//! reset has to flush what the other cores hold of the pages), a call the kernel refuses, and the ranges of a submission
//! asked one by one against asked in one call. Each row: `wwatch1_bench <what> <param> median <us> mean <us>`.

use super::*;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, ResetWriteWatch, VirtualAlloc, VirtualFree,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;
const MIB: usize = 1 << 20;
const SIZE: usize = 512 * MIB;

fn write(at: usize) {
    // SAFETY: committed memory of ours.
    unsafe { (at as *mut u8).write_volatile(1) }
}

/// `k` pages of the range written, spread over it.
fn dirty(at: usize, len: usize, k: usize) {
    for i in 0..k {
        write(at + (len / k.max(1) * i) / KERNEL_PAGE * KERNEL_PAGE);
    }
}

fn stat(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v.iter().sum::<f64>() / v.len() as f64)
}

fn row(what: &str, param: &str, (median, mean): (f64, f64)) {
    eprintln!("wwatch1_bench {what} {param} median {median:.1} mean {mean:.1}");
}

struct Asker {
    found: Vec<usize>,
}

impl Asker {
    /// One call: the pages it found (`usize::MAX` if the kernel refused) and the microseconds it took.
    fn ask(&mut self, at: usize, len: usize, flags: u32) -> (usize, f64) {
        let mut count = len / KERNEL_PAGE;
        let mut granularity = 0;
        let began = std::time::Instant::now();
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe { GetWriteWatch(flags, at as *const _, len, self.found.as_mut_ptr().cast(), &mut count, &mut granularity) } != 0;
        let us = began.elapsed().as_nanos() as f64 / 1e3;
        (if failed { usize::MAX } else { count }, us)
    }
}

#[test]
#[ignore = "a measure for the runner (job bench-wwatch)"]
fn wwatch1_bench_kernel_asking() {
    // SAFETY: a fresh write-watched allocation, freed at the end.
    let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    for at in (base..base + SIZE).step_by(KERNEL_PAGE) {
        write(at);
    }
    // SAFETY: our allocation.
    unsafe { ResetWriteWatch(base as *const _, SIZE) };
    let mut asker = Asker { found: vec![0usize; SIZE / KERNEL_PAGE] };
    for run in 0..2usize {
        let spinners = run * 3;
        let stop = Arc::new(AtomicBool::new(false));
        let threads: Vec<_> = (0..spinners)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    // Running on their own cores, reading the memory the asking resets.
                    let mut sum = 0u64;
                    while !stop.load(Relaxed) {
                        for at in (base..base + 64 * MIB).step_by(64 * KERNEL_PAGE) {
                            // SAFETY: committed memory of ours.
                            sum += u64::from(unsafe { (at as *const u8).read_volatile() });
                        }
                    }
                    sum
                })
            })
            .collect();
        let tag = if spinners == 0 { "alone" } else { "3threads" };
        for len in [64 << 10, MIB, 4 * MIB, 16 * MIB, 64 * MIB, 256 * MIB, 512 * MIB] {
            let n = if len > 64 * MIB { 60 } else { 300 };
            let times = (0..n).map(|_| asker.ask(base, len, 1).1).collect();
            row(&format!("clean_{tag}_range_kib"), &format!("{}", len >> 10), stat(times));
        }
        for k in [0usize, 1, 16, 64, 256, 1024, 4096] {
            let (mut with_reset, mut without, mut resets, mut counts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..120 {
                dirty(base, 64 * MIB, k);
                let (n, us) = asker.ask(base, 64 * MIB, 1);
                counts.push(n as f64);
                with_reset.push(us);
                dirty(base, 64 * MIB, k);
                without.push(asker.ask(base, 64 * MIB, 0).1);
                let began = std::time::Instant::now();
                // SAFETY: our allocation.
                unsafe { ResetWriteWatch(base as *const _, 64 * MIB) };
                resets.push(began.elapsed().as_nanos() as f64 / 1e3);
            }
            row(&format!("found_{tag}_reset_flag_pages"), &format!("{k}"), stat(with_reset));
            row(&format!("found_{tag}_no_flag_pages"), &format!("{k}"), stat(without));
            row(&format!("found_{tag}_reset_call_after_no_flag_pages"), &format!("{k}"), stat(resets));
            row(&format!("found_{tag}_count_pages"), &format!("{k}"), stat(counts));
        }
        // The ranges of a submission: 14 of 6 MiB, 10 MiB apart, 20 pages written in each.
        let ranges: Vec<(usize, usize)> = (0..14).map(|i| (base + i * 10 * MIB, 6 * MIB)).collect();
        let span = (ranges[13].0 + ranges[13].1) - base;
        let (mut each, mut union, mut again) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..120 {
            for &(at, len) in &ranges {
                dirty(at, len, 20);
            }
            let began = std::time::Instant::now();
            for &(at, len) in &ranges {
                asker.ask(at, len, 1);
            }
            each.push(began.elapsed().as_nanos() as f64 / 1e3);
            for &(at, len) in &ranges {
                dirty(at, len, 20);
            }
            union.push(asker.ask(base, span, 1).1);
            again.push(asker.ask(base, span, 1).1);
        }
        row(&format!("submission_{tag}_14_calls_total_us"), "14x6MiB", stat(each));
        row(&format!("submission_{tag}_1_call_total_us"), "134MiB", stat(union));
        row(&format!("submission_{tag}_1_call_clean_again_us"), "134MiB", stat(again));
        stop.store(true, Relaxed);
        for t in threads {
            t.join().unwrap();
        }
    }
    // A call the kernel refuses: a range of ordinary memory, and one that runs past the end of the allocation.
    // SAFETY: a fresh allocation, freed below.
    let plain = unsafe { VirtualAlloc(std::ptr::null(), 4 * MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(plain, 0);
    let times = (0..300).map(|_| asker.ask(plain, 4 * MIB, 1).1).collect();
    row("refused_plain_memory_us", "4MiB", stat(times));
    let times = (0..300).map(|_| asker.ask(base + SIZE - MIB, 2 * MIB, 1).1).collect();
    row("refused_past_the_end_us", "2MiB", stat(times));
    // SAFETY: our allocations.
    unsafe {
        VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        VirtualFree(base as *mut _, 0, MEM_RELEASE);
    }
}

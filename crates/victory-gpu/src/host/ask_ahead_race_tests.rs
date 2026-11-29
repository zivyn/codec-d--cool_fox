use super::Batch;
use crate::shadow::Shadow;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// Write-watched title memory for the test, never given back.
fn title(len: usize) -> usize {
    // SAFETY: a plain allocation.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize };
    assert_ne!(at, 0);
    at
}

/// A copy's memory.
fn memory(len: usize) -> *mut u8 {
    // SAFETY: a plain allocation.
    unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
}

/// An asking ahead (`ask_ahead`, a flush's) that looks for an asking that stands, waits for the hold of the ranges while
/// another thread makes one that stands (`ask_once`, a submission's), and goes on, must not put its ranges in the standing
/// asking's place: the journal would answer for them, as asked once, until that asking ends, and a copy of them would not
/// be refreshed for what the title wrote after (the stale bytes that failed
/// `refresh_tests::a_flush_done_by_one_thread_leaves_what_the_pool_leaves` now and then on CI, when it ran in the same
/// process as a test that makes askings that stand). The other thread's step is done by the test itself, at the point
/// the hook gives, so the schedule is the same every time.
#[test]
fn an_asking_ahead_does_not_take_the_place_of_one_that_stands() {
    let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    const LEN: usize = 12 * PAGE;
    let (mine, other) = (title(LEN), title(LEN));
    let shapes = [(0, 4 * PAGE), (6 * PAGE, 10 * PAGE)];
    let copies: Vec<(Arc<Shadow>, *mut u8, usize, usize)> = shapes
        .iter()
        .map(|&(from, to)| {
            let data = memory(to - from);
            (Shadow::unbacked((mine + from) as u64, data, (to - from) as u64, false), data, mine + from, to - from)
        })
        .collect();
    let spans: Vec<(usize, usize)> = copies.iter().map(|c| (c.2, c.2 + c.3)).collect();
    let write_each = |round: usize, step: usize| {
        for (k, c) in copies.iter().enumerate() {
            // SAFETY: title memory of the test's own.
            unsafe { ((c.2 + (round * 7919 + k * 104_729 + step * 13) % c.3) as *mut u8).write_volatile(1 + (round + step + k) as u8) };
        }
    };
    let flush = || {
        let list = copies.iter().map(|c| (c.0.clone(), c.2, c.2 + c.3)).collect();
        Batch::default().front_go(list, Vec::new(), None, false);
    };
    for round in 0..40 {
        write_each(round, 0);
        // The flush's asking, and what a flush does after its refreshes. Another thread's asking comes in at the hook.
        let others = vec![(other, other + LEN)];
        crate::watch::before_hold(Box::new(move || crate::watch::ask_once(&others)));
        crate::watch::ask_ahead(&spans);
        crate::watch::ask_ahead_done();
        // The copies are brought up to date, then the title writes more: what the journal was not told is the kernel's to say.
        flush();
        write_each(round, 1);
        flush();
        for c in &copies {
            // SAFETY: the copy's own bytes and title memory, which nobody writes now.
            let (held, title) = unsafe { (std::slice::from_raw_parts(c.1, c.3), std::slice::from_raw_parts(c.2 as *const u8, c.3)) };
            assert!(held == title, "round {round}: a copy does not hold what the title holds ({})", crate::watch::state_line());
        }
        crate::watch::ask_once_end();
    }
}

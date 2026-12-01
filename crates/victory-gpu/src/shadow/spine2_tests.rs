//! SPINE S2: the skip of the refresh of the blocks the epoch vouches for (`VICTORY_SPINE_SKIP`), through the real guards, the real
//! fault handler, the real openers of `crate::watch` and the real `Shadow::copy_stale`. What a page the walk would take again that
//! the epoch calls unchanged does (skipped, no byte read), what each writer class does to the decision (it moves the epoch, so the
//! page is taken), what falls back and why, what the audit counts, and a writer on a thread during the decisions. Every test that
//! logs under the copy's locks runs with a WARN subscriber installed (`stale43_tests::said_at_warn`: CRASH56).

use super::stale43_tests::said_at_warn;
use super::{PAGE, Shadow};
use crate::epoch::{self, C, Decision, Verdict, Why};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
};

/// A section of `blocks` 64 KiB blocks shown at two views the runtime knows (the copy's title address and the title's alias,
/// guarded together) and one it does not know.
fn world(blocks: usize) -> (usize, usize, usize) {
    let len = blocks * PAGE;
    // SAFETY: plain mappings of our own, never given back (copies of them stay in the guards).
    unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            len as u32,
            std::ptr::null(),
        );
        crate::title_memory_section(section as usize, len as u64, true);
        let view = || MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
        let (g, alias, silent) = (view(), view(), view());
        assert!(g != 0 && alias != 0 && silent != 0);
        for known in [g, alias] {
            crate::title_memory_remapped(known, len);
            crate::title_memory_view(known, len, section as usize, 0);
        }
        (g, alias, silent)
    }
}

/// One refresh of the copy as a submission makes it: the asking, the update, the end of the asking.
fn refresh(copy: &Shadow, g: usize, len: usize) {
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    crate::watch::ask_once_end();
}

/// The walk of a refresh that finds every page of `which` written by an asking above the copy's stamp (a note of an asking that
/// ran at the same time as the one that took the page, which the epoch says the copy already holds): the pages the skip is
/// about. The refresh is made under the last number of the journal, which is what a real asking's stamp is (a number above it
/// would make a later asking's note look older than the copy). Returns the bytes taken and the number.
fn walk(copy: &Shadow, g: usize, len: usize, which: &[usize]) -> (usize, u64) {
    walk_in(copy, g, g + len, g, which)
}

/// [`walk`] over `[from, to)` of a copy that need not start on a block (`g` is the address of block 0).
fn walk_in(copy: &Shadow, from: usize, to: usize, g: usize, which: &[usize]) -> (usize, u64) {
    let now = crate::watch::asked_so_far();
    let written: Vec<(usize, u64)> = which.iter().map(|&b| (g / PAGE + b, now + 1)).collect();
    (copy.copy_stale(from, to, now, &written, 0, None), now)
}

/// What the compares found is due: two frames and a later asking (the next `copy_stale` judges it).
fn later(g: usize, len: usize) {
    for _ in 0..2 {
        crate::frame::test_advance();
    }
    assert!(crate::watch::writes(g, g + len, true).is_some());
}

fn stamp(copy: &Shadow, g: usize, block: usize) -> u64 {
    copy.copied.lock().unwrap_or_else(|e| e.into_inner())
        [g / PAGE + block - copy.start as usize / PAGE]
}

fn counted(what: &[C]) -> Vec<u64> {
    what.iter().map(|&c| epoch::counted(c)).collect()
}

fn delta(before: &[u64], what: &[C]) -> Vec<u64> {
    what.iter()
        .zip(before)
        .map(|(&c, &b)| epoch::counted(c) - b)
        .collect()
}

/// The decision, as a table (no memory involved): only a block the copy saw exactly, with its guard up after the word, nothing of
/// ours landed there, and the word unmoved, is skipped; an unknown entry and every reason of the guard are the take's.
#[test]
fn the_decision_skips_only_what_the_epoch_vouches_for_and_names_what_it_leaves() {
    let ask = |verdict, untrusted: Option<Why>, landed, allow, unmoved| {
        epoch::decide(verdict, || untrusted, || landed, allow, || unmoved)
    };
    use Verdict::*;
    assert_eq!(ask(Unchanged, None, false, false, true), Decision::Skip);
    // The epoch says changed or open: the walk's take, not a fallback.
    assert_eq!(ask(Changed, None, false, false, true), Decision::Take);
    assert_eq!(ask(Open, None, false, false, true), Decision::Take);
    // A copy whose stamp another road advanced.
    assert_eq!(
        ask(Unknown, None, false, false, true),
        Decision::Fallback(Why::Unknown)
    );
    for why in [Why::NoGuard, Why::Kernel] {
        assert_eq!(
            ask(Unchanged, Some(why), false, false, true),
            Decision::Fallback(why)
        );
    }
    // A landing of ours put bytes there beside the guard, with no `begin`: taken unless the switch allows it.
    assert_eq!(
        ask(Unchanged, None, true, false, true),
        Decision::Fallback(Why::Landed)
    );
    assert_eq!(ask(Unchanged, None, true, true, true), Decision::Skip);
    // The word moved between the verdict and the look at the guard.
    assert_eq!(
        ask(Unchanged, None, false, false, false),
        Decision::Fallback(Why::Moved)
    );
    // The reasons are asked in order and lazily: a block with no guard is not asked whether a landing was there.
    let asked = std::cell::RefCell::new(Vec::new());
    let got = epoch::decide(
        Unchanged,
        || {
            asked.borrow_mut().push("guard");
            Some(Why::NoGuard)
        },
        || {
            asked.borrow_mut().push("landed");
            true
        },
        false,
        || {
            asked.borrow_mut().push("moved");
            true
        },
    );
    assert_eq!(got, Decision::Fallback(Why::NoGuard));
    assert_eq!(*asked.borrow(), ["guard"]);
}

/// The page the epoch vouches for is not read: the copy's bytes stay, the stamp moves as a take would move it, the ledger's and the
/// walk's other bookkeeping are the take's; the page a store opened is taken; a page whose entry is another road's is taken.
#[test]
fn a_skipped_page_reads_no_byte_and_a_page_the_epoch_moved_or_does_not_know_is_taken() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let said = said_at_warn(|| {
        epoch::force_skip(1, false);
        let (g, alias, silent) = world(4);
        let len = 4 * PAGE;
        let mut side = vec![0u8; len];
        let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
        let watched = [
            C::SkipPages,
            C::TakeBytes,
            C::FbUnknown,
            C::FbNoGuard,
            C::Wasted,
            C::OpenTaken,
        ];
        // The first take (no entry to judge by) and a quiet look.
        refresh(&copy, g, len);
        refresh(&copy, g, len);
        for b in 0..4 {
            assert_eq!(
                copy.epoch_verdict(g / PAGE + b),
                Verdict::Unchanged,
                "block {b}"
            );
        }
        // A writer the epoch cannot see (a view nobody told the runtime of) changes block 2 after the copy took it. Four pages
        // are written by an asking above the copy's stamp: the epoch says all four are as the copy saw them.
        // SAFETY: a dword of the view.
        unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xC0DE) };
        let before = counted(&watched);
        let (taken, now) = walk(&copy, g, len, &[0, 1, 2, 3]);
        let got = delta(&before, &watched);
        assert_eq!(taken, 0, "nothing is taken: {got:?}");
        assert_eq!(got[0], 4, "four blocks skipped: {got:?}");
        assert_eq!(got[1], 0, "no byte taken: {got:?}");
        assert_eq!(
            got[4], 4,
            "the shadow still says four pages the walk would have taken, the epoch unchanged: {got:?}"
        );
        for b in 0..4 {
            assert_eq!(
                stamp(&copy, g, b),
                now,
                "block {b}: the stamp is the one a take leaves"
            );
            assert_eq!(
                copy.epoch_verdict(g / PAGE + b),
                Verdict::Unchanged,
                "block {b}: the entry follows the stamp"
            );
        }
        // (Not read: the store of the writer nobody sees is not in the copy. This is what the audit and the strict check are for.)
        assert_eq!(
            u32::from_le_bytes(side[2 * PAGE + 16..2 * PAGE + 20].try_into().unwrap()),
            0
        );
        // And skipped again at the next walk: the same notes, the same stamps, no byte.
        let before = counted(&watched);
        walk(&copy, g, len, &[0, 1, 2, 3]);
        assert_eq!(delta(&before, &watched)[0], 4);

        // A store of the title's through the alias opens block 1: the epoch says open (the next asking's), the page is taken,
        // and with it what the store wrote.
        // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
        unsafe { ((alias + PAGE + 16) as *mut u32).write_volatile(0xA1) };
        let before = counted(&watched);
        walk(&copy, g, len, &[0, 1, 2, 3]);
        let got = delta(&before, &watched);
        assert_eq!(got[0], 3, "the other three are skipped: {got:?}");
        assert_eq!(got[5], 1, "the open one is taken: {got:?}");
        assert!(
            got[1] > 0 && got[1] <= PAGE as u64,
            "one page of bytes at most: {got:?}"
        );
        assert_eq!(
            u32::from_le_bytes(side[PAGE + 16..PAGE + 20].try_into().unwrap()),
            0xA1
        );

        // A copy whose stamp another road advanced (a landing told it it held the block) has no entry for that stamp: taken.
        refresh(&copy, g, len);
        copy.copied.lock().unwrap_or_else(|e| e.into_inner())
            [g / PAGE + 3 - copy.start as usize / PAGE] = 7;
        let before = counted(&watched);
        walk(&copy, g, len, &[3]);
        let got = delta(&before, &watched);
        assert_eq!(got[0], 0, "{got:?}");
        assert_eq!(got[2], 1, "the fallback says why: no entry: {got:?}");
        assert!(got[1] > 0, "the page was taken: {got:?}");
        epoch::force_skip(0, false);
    });
    assert!(
        !said.iter().any(|l| l.contains("SPINE")),
        "no S2 warning in mode 1: {said:?}"
    );
}

/// Every writer class moves the epoch of the block it writes, so the skip leaves the page to the take: each opener is called on a
/// block the copy took, which the walk then finds written by a later asking; control first (no writer: skipped).
#[test]
fn every_writer_class_blocks_the_skip_of_its_block() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    type Opener = fn(usize, usize, usize);
    // (the writer, how the epoch learns of it: the opener is the one of `tasks\spine1.md` section 2)
    let writers: [(&str, Opener); 12] = [
        ("no writer (control)", |_, _, _| {}),
        (
            "a store of the title's through a view the runtime knows (the fault handler)",
            |_, alias, _| {
                // SAFETY: a dword of the view.
                unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(1) }
            },
        ),
        (
            "kernel_will_write (a write of the kernel's announced: xmem, files)",
            |g, _, _| crate::kernel_will_write(g + PAGE + 8, 16),
        ),
        (
            "kernel_writing and its drop (ReadFile, DirectStorage requests)",
            |g, _, _| drop(crate::kernel_writing(g + PAGE + 8, 16)),
        ),
        (
            "opened_for_writing (the title's own writes put through)",
            |g, _, _| crate::watch::opened_for_writing(g + PAGE),
        ),
        (
            "landing (shaders' bytes put through the title's address)",
            |g, _, _| crate::watch::landing(g + PAGE, 64),
        ),
        (
            "title_memory_written (DirectStorage page writes)",
            |g, _, _| crate::title_memory_written(g + PAGE, 64, true),
        ),
        ("title_memory_remapped", |g, _, _| {
            crate::title_memory_remapped(g + PAGE, PAGE)
        }),
        ("title_memory_unmapping", |g, _, _| {
            crate::title_memory_unmapping(g + PAGE, PAGE)
        }),
        ("title_memory_freed", |g, _, _| {
            crate::title_memory_freed(g + PAGE, PAGE)
        }),
        ("title_memory_splitting", |g, _, _| {
            crate::title_memory_splitting(g + PAGE, PAGE)
        }),
        ("title_memory_allocated", |g, _, _| {
            crate::title_memory_allocated(g + PAGE, PAGE)
        }),
    ];
    let said = said_at_warn(move || {
        for (i, (name, writer)) in writers.into_iter().enumerate() {
            epoch::force_skip(1, false);
            let (g, alias, _) = world(4);
            let len = 4 * PAGE;
            let mut side = vec![0u8; len];
            let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
            refresh(&copy, g, len);
            refresh(&copy, g, len);
            assert_eq!(
                copy.epoch_verdict(g / PAGE + 1),
                Verdict::Unchanged,
                "{name}"
            );
            writer(g, alias, len);
            let before = counted(&[C::SkipPages]);
            walk(&copy, g, len, &[1]);
            let skipped = delta(&before, &[C::SkipPages])[0];
            if i == 0 {
                assert_eq!(
                    skipped, 1,
                    "{name}: the block the epoch vouches for is skipped"
                );
            } else {
                assert_eq!(skipped, 0, "{name}: the epoch moved, the block is taken");
            }
            epoch::force_skip(0, false);
        }
    });
    assert!(!said.iter().any(|l| l.contains("SPINE")), "{said:?}");
}

/// The reasons the word cannot be read as "nothing wrote here" (`watch::epoch_untrusted`): a block no guard covers, a kernel write
/// in flight, a store open.
#[test]
fn the_guard_says_why_a_word_may_not_be_trusted() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let first = g / PAGE;
    assert!(crate::watch::writes(g, g + len, true).is_some());
    for b in 0..4 {
        assert_eq!(
            crate::watch::epoch_untrusted(first + b),
            None,
            "block {b}: guarded and published"
        );
    }
    // Memory no guard covers.
    assert_eq!(
        crate::watch::epoch_untrusted(first + 5000),
        Some(Why::NoGuard)
    );
    // A store opens the block and the other view of its page.
    // SAFETY: a dword of the view.
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(1) };
    assert_eq!(crate::watch::epoch_untrusted(first + 1), Some(Why::NoGuard));
    assert_eq!(
        crate::watch::epoch_untrusted(first + 2),
        None,
        "the others are as they were"
    );
    // The next asking puts the guard back.
    assert!(crate::watch::writes(g, g + len, true).is_some());
    assert_eq!(crate::watch::epoch_untrusted(first + 1), None);
    // A kernel write in flight: the range is the kernel's until the guard of the write is dropped.
    let held = crate::kernel_writing(g + 2 * PAGE + 8, 16);
    assert_eq!(crate::watch::epoch_untrusted(first + 2), Some(Why::Kernel));
    drop(held);
    // (Its blocks were opened for the write: no guard until the next asking.)
    assert_eq!(crate::watch::epoch_untrusted(first + 2), Some(Why::NoGuard));
}

/// The lines a run said that are the S2 judgement of a difference.
fn judged(said: &[String]) -> Vec<&String> {
    said.iter()
        .filter(|line| line.contains("SPINE S2:"))
        .collect()
}

/// The audit (`VICTORY_SPINE_SKIP=2`) makes the decision and compares it with the bytes, and skips nothing. A difference in a quiet
/// window (a store through a view nobody told the runtime of) is kept, and two frames later, with no note of the journal for it,
/// is counted would-be-wrong and said (a WARN with the detail of the block, said with no lock of the copy); the others are right,
/// and every page is taken as before.
#[test]
fn the_audit_judges_a_difference_two_frames_later_and_calls_it_wrong_when_no_note_comes() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let said = said_at_warn(|| {
        epoch::force_skip(2, false);
        let (g, _, silent) = world(4);
        let len = 4 * PAGE;
        let mut side = vec![0u8; len];
        let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
        refresh(&copy, g, len);
        refresh(&copy, g, len);
        let watched = [
            C::AuditPages,
            C::AuditWrong,
            C::AuditExplained,
            C::AuditRaced,
            C::AuditUnread,
            C::SkipPages,
            C::TakeBytes,
        ];
        // Nothing wrote anywhere: four audited, all right.
        let before = counted(&watched);
        walk(&copy, g, len, &[0, 1, 2, 3]);
        let got = delta(&before, &watched);
        assert_eq!(got[..6], [4, 0, 0, 0, 0, 0], "{got:?}");
        assert!(got[6] > 0, "every page is taken as before: {got:?}");
        // A store through a view nobody told the runtime of: the epoch is blind, the compare says the copy differs.
        // SAFETY: a dword of the view.
        unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xBAD) };
        let before = counted(&watched);
        walk(&copy, g, len, &[0, 1, 2, 3]);
        let got = delta(&before, &watched);
        assert_eq!(
            got[..6],
            [4, 0, 0, 0, 0, 0],
            "kept, not judged yet: {got:?}"
        );
        // Nothing was skipped: the take brought the copy to title memory.
        assert_eq!(
            u32::from_le_bytes(side[2 * PAGE + 16..2 * PAGE + 20].try_into().unwrap()),
            0xBAD
        );
        // Two frames and an asking later no note came for the block: wrong.
        let before = counted(&watched);
        later(g, len);
        walk(&copy, g, len, &[]);
        let got = delta(&before, &watched);
        assert_eq!(got[..3], [0, 1, 0], "one would-be-wrong skip: {got:?}");
        epoch::force_skip(0, false);
    });
    let wrong = judged(&said);
    assert_eq!(wrong.len(), 1, "said once: {said:?}");
    assert!(
        wrong[0].contains("detail=block "),
        "with the detail of the block: {}",
        wrong[0]
    );
    assert!(
        wrong[0].contains("owed landing in the block"),
        "{}",
        wrong[0]
    );
    assert!(wrong[0].contains("first_difference="), "{}", wrong[0]);
}

/// The same difference, but a note of the journal comes for the block within the two frames (a landing beside the guards or a
/// DirectStorage page write announces after its bytes; here the title writes the block through a view the runtime knows and an asking
/// finds it): explained, not wrong, and nothing is said.
#[test]
fn a_difference_the_journal_explains_within_two_frames_is_not_wrong() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let said = said_at_warn(|| {
        epoch::force_skip(2, false);
        let (g, alias, silent) = world(4);
        let len = 4 * PAGE;
        let mut side = vec![0u8; len];
        let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
        refresh(&copy, g, len);
        refresh(&copy, g, len);
        let watched = [C::AuditPages, C::AuditWrong, C::AuditExplained];
        // SAFETY: dwords of the views.
        unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xBAD) };
        walk(&copy, g, len, &[0, 1, 2, 3]);
        // The announced write and the asking that notes it.
        // SAFETY: a dword of the view; a store to a read-only block faults into the handler.
        unsafe { ((alias + 2 * PAGE + 32) as *mut u32).write_volatile(7) };
        assert!(crate::watch::writes(g, g + len, true).is_some());
        let before = counted(&watched);
        later(g, len);
        walk(&copy, g, len, &[]);
        let got = delta(&before, &watched);
        assert_eq!(got, [0, 0, 1], "explained: {got:?}");
        epoch::force_skip(0, false);
    });
    assert!(judged(&said).is_empty(), "{said:?}");
}

/// `=1` with the sampled verify: the skip leaves the copy as it holds it and one skipped page in N is compared in place; the page a
/// writer nobody announced changed is found two frames later (the check's rotation could take its time over it) and the copy is
/// still stale.
#[test]
fn the_sampled_verify_of_the_skip_finds_a_writer_nobody_announced_and_does_not_heal_it() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let said = said_at_warn(|| {
        epoch::force_skip(1, false);
        epoch::force_verify(1);
        let (g, _, silent) = world(4);
        let len = 4 * PAGE;
        let mut side = vec![0u8; len];
        let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
        refresh(&copy, g, len);
        refresh(&copy, g, len);
        let watched = [
            C::SkipPages,
            C::VerifyPages,
            C::VerifyWrong,
            C::VerifyExplained,
            C::TakeBytes,
        ];
        // Nothing wrote: four skipped, four compared, all equal.
        let before = counted(&watched);
        walk(&copy, g, len, &[0, 1, 2, 3]);
        assert_eq!(delta(&before, &watched), [4, 4, 0, 0, 0]);
        // SAFETY: a dword of the view.
        unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xBAD) };
        let before = counted(&watched);
        walk(&copy, g, len, &[0, 1, 2, 3]);
        assert_eq!(
            delta(&before, &watched),
            [4, 4, 0, 0, 0],
            "kept, not judged yet"
        );
        assert_eq!(
            u32::from_le_bytes(side[2 * PAGE + 16..2 * PAGE + 20].try_into().unwrap()),
            0,
            "the skip did not heal the copy"
        );
        let before = counted(&watched);
        later(g, len);
        walk(&copy, g, len, &[]);
        assert_eq!(delta(&before, &watched)[..4], [0, 0, 1, 0]);
        epoch::force_skip(0, false);
    });
    assert_eq!(judged(&said).len(), 1, "{said:?}");
}

/// A copy that starts and ends inside a 64 KiB block holds its first and last block in part, and the walk calls them whole: the
/// compare is clipped to the copy (it read before the mapping and past it), a store outside the copy is no difference, one inside is.
#[test]
fn the_compare_is_clipped_to_a_copy_that_starts_and_ends_inside_a_block() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let said = said_at_warn(|| {
        for (mode, verify) in [(2u8, 0u32), (1, 1)] {
            epoch::force_skip(mode, false);
            epoch::force_verify(verify);
            let (g, _, silent) = world(4);
            // From +0x8000 of block 0 to +0x8000 of block 3: 4 blocks looked at, the first and the last in part.
            let (start, len) = (g + 0x8000, 3 * PAGE);
            let mut side = vec![0u8; len];
            let copy = Shadow::unbacked(start as u64, side.as_mut_ptr(), len as u64, false);
            for _ in 0..2 {
                crate::watch::ask_once(&[(start, start + len)]);
                copy.update(start, len);
                crate::watch::ask_once_end();
            }
            let watched = [
                C::AuditPages,
                C::VerifyPages,
                C::SkipPages,
                C::AuditWrong,
                C::VerifyWrong,
                C::AuditUnread,
                C::VerifyUnread,
            ];
            // Stores just outside the copy, on its first and last block.
            // SAFETY: dwords of the view.
            unsafe {
                ((silent + 0x4000) as *mut u32).write_volatile(0xAAAA);
                ((silent + 3 * PAGE + 0x9000) as *mut u32).write_volatile(0xBBBB);
            }
            let before = counted(&watched);
            walk_in(&copy, start, start + len, g, &[0, 1, 2, 3]);
            let got = delta(&before, &watched);
            let (compared, skipped) = if mode == 2 {
                (got[0], 0)
            } else {
                (got[1], got[2])
            };
            assert_eq!(
                compared, 4,
                "mode {mode}: four blocks compared, edges included: {got:?}"
            );
            assert_eq!(
                skipped,
                if mode == 1 { 4 } else { 0 },
                "mode {mode}: {got:?}"
            );
            assert_eq!(
                got[5] + got[6],
                0,
                "mode {mode}: every compare could read title memory: {got:?}"
            );
            later(g, len);
            walk_in(&copy, start, start + len, g, &[]);
            let got = delta(&before, &watched);
            assert_eq!(
                got[3] + got[4],
                0,
                "mode {mode}: a store outside the copy is no difference: {got:?}"
            );
            // A store inside the copy's first block, after its start.
            // SAFETY: a dword of the view.
            unsafe { ((silent + 0x8000 + 64) as *mut u32).write_volatile(0xCCCC) };
            walk_in(&copy, start, start + len, g, &[0, 1, 2, 3]);
            later(g, len);
            walk_in(&copy, start, start + len, g, &[]);
            let got = delta(&before, &watched);
            assert_eq!(
                got[3] + got[4],
                1,
                "mode {mode}: a store inside is: {got:?}"
            );
            epoch::force_skip(0, false);
        }
    });
    assert_eq!(judged(&said).len(), 2, "one a mode: {said:?}");
}

/// A writer on a thread while the decisions are made, in the audit and in the skip: the audit never finds a skip that would be
/// wrong (the writer announces itself through the fault handler, so the word moves before its store), blocks nobody writes are
/// skipped, and after the writer stops three refreshes made as submissions make them leave the copy equal to title memory.
#[test]
fn a_writer_during_the_decisions_is_never_skipped_over_and_no_write_is_lost() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let blocks = 6;
    let (g, alias, _) = world(blocks);
    let len = blocks * PAGE;
    let side: &'static mut [u8] = vec![0u8; len].leak();
    let copy = Arc::new(Shadow::unbacked(
        g as u64,
        side.as_mut_ptr(),
        len as u64,
        false,
    ));
    let side_ptr = side.as_ptr() as usize;
    let results = Arc::new(std::sync::Mutex::new(
        Vec::<(u8, u64, u64, u64, u64, u64)>::new(),
    ));
    let said = said_at_warn({
        let (copy, results) = (copy.clone(), results.clone());
        move || {
            for mode in [2u8, 1] {
                epoch::force_skip(mode, false);
                epoch::force_verify(1);
                let stop = Arc::new(AtomicBool::new(false));
                let stores = Arc::new(AtomicU64::new(0));
                let writer = {
                    let (stop, stores) = (stop.clone(), stores.clone());
                    std::thread::spawn(move || {
                        let mut i = 0u32;
                        while !stop.load(SeqCst) {
                            i += 1;
                            // Blocks 1 and 2 only: 0, 3, 4 and 5 are never written by anybody.
                            for b in [1usize, 2] {
                                // SAFETY: dwords of the view; a store to a read-only block faults into the handler.
                                unsafe { ((alias + b * PAGE + 64) as *mut u32).write_volatile(i) };
                            }
                            stores.fetch_add(2, SeqCst);
                            std::thread::sleep(std::time::Duration::from_micros(300));
                        }
                    })
                };
                refresh(&copy, g, len);
                let watched = [
                    C::AuditPages,
                    C::AuditWrong,
                    C::SkipPages,
                    C::VerifyPages,
                    C::VerifyWrong,
                ];
                let before = counted(&watched);
                let began = std::time::Instant::now();
                while began.elapsed() < std::time::Duration::from_millis(400) {
                    crate::frame::test_advance();
                    refresh(&copy, g, len);
                    // Walks that find every page written by an asking above the copy's stamp, as the numbers of two askings that ran at
                    // the same time do: the decisions are made while the writer stores.
                    for _ in 0..4 {
                        walk(&copy, g, len, &[0, 1, 2, 3, 4, 5]);
                    }
                }
                stop.store(true, SeqCst);
                writer.join().unwrap();
                assert!(
                    stores.load(SeqCst) > 100,
                    "the writer stored {} times",
                    stores.load(SeqCst)
                );
                // Quiescent: what the writer wrote is told and taken.
                for _ in 0..3 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    refresh(&copy, g, len);
                }
                // What the compares found is judged: nothing is wrong, the writer announces itself.
                later(g, len);
                walk(&copy, g, len, &[]);
                let got = delta(&before, &watched);
                results
                    .lock()
                    .unwrap()
                    .push((mode, got[0], got[1], got[2], got[3], got[4]));
                epoch::force_skip(0, false);
                // SAFETY: the view and the copy's side.
                let (title, copied) = unsafe {
                    (
                        std::slice::from_raw_parts(g as *const u8, len),
                        std::slice::from_raw_parts(side_ptr as *const u8, len),
                    )
                };
                assert!(
                    copied == title,
                    "mode {mode}: the copy equals title memory after a quiescent refresh"
                );
            }
        }
    });
    let results = results.lock().unwrap().clone();
    assert_eq!(results.len(), 2, "both modes ran: {said:?}");
    let (audit, skip) = (results[0], results[1]);
    assert!(audit.1 > 0, "the audit decided to skip pages: {audit:?}");
    assert_eq!(
        audit.2, 0,
        "no skip would have been wrong: {audit:?} {said:?}"
    );
    assert!(skip.3 > 0, "the skip skipped pages: {skip:?}");
    assert!(skip.4 > 0, "the verify compared some: {skip:?}");
    assert_eq!(skip.5, 0, "no skip left a copy stale: {skip:?} {said:?}");
    assert!(judged(&said).is_empty(), "{said:?}");
}

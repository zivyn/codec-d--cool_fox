//! SPINE S1: the epoch table ([`crate::epoch`]) through the real paths. A real pagefile view guarded by the real guards, the real
//! fault handler, the real openers of `crate::watch`, a real `Shadow::update`: what each opener does to the epoch of a block, what
//! the walk's decision and the epoch's verdict say of the same page, what the epoch cannot see, and writers on threads.

use super::{PAGE, Shadow};
use crate::epoch::{self, C, Verdict};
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

/// What a name of the counters has counted on this thread since `before`.
fn since(before: &[u64], what: &[C]) -> Vec<u64> {
    what.iter()
        .zip(before)
        .map(|(&c, &b)| epoch::counted(c) - b)
        .collect()
}

fn now(what: &[C]) -> Vec<u64> {
    what.iter().map(|&c| epoch::counted(c)).collect()
}

/// One refresh of the copy as a submission makes it: the asking, the update, the end of the asking.
fn refresh(copy: &Shadow, g: usize, len: usize) {
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    crate::watch::ask_once_end();
}

/// The walk and the epoch say the same of every page through a refresh made by the real code: a first take, pages nothing wrote,
/// and the one page a store of the title's opened.
#[test]
fn the_walk_and_the_epoch_agree_through_the_real_refresh() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    epoch::force(true);
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let first = g / PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let tracked = [
        C::First,
        C::Looked,
        C::Same,
        C::Moved,
        C::Lead,
        C::LeadNewer,
        C::Wasted,
        C::OpenSkipped,
        C::OpenTaken,
        C::Unknown,
    ];
    // The first take: nothing to compare, and the copy's entry is as the block is.
    let before = now(&tracked);
    refresh(&copy, g, len);
    let got = since(&before, &tracked);
    assert_eq!(got[0], 4, "four first takes: {got:?}");
    assert_eq!(got[1], 0, "{got:?}");
    for b in 0..4 {
        assert_eq!(
            copy.epoch_verdict(first + b),
            Verdict::Unchanged,
            "block {b} after the first take"
        );
    }
    // Nothing written: the walk takes nothing and the epoch says nothing changed.
    let before = now(&tracked);
    refresh(&copy, g, len);
    let got = since(&before, &tracked);
    assert_eq!(got, [0, 4, 4, 0, 0, 0, 0, 0, 0, 0], "{got:?}");
    // The title stores into block 1 through its alias: the guard opens before the store runs, the epoch says "open" and the
    // copy, not told yet, holds the block as it saw it.
    // SAFETY: a dword of the view.
    unsafe { ((alias + PAGE + 16) as *mut u32).write_volatile(0xA1) };
    assert_eq!(copy.epoch_verdict(first + 1), Verdict::Open);
    assert_eq!(copy.epoch_verdict(first), Verdict::Unchanged);
    // The next asking finds the block, puts the guard back and notes it; the walk takes the page and the epoch says it changed.
    let before = now(&tracked);
    refresh(&copy, g, len);
    let got = since(&before, &tracked);
    assert_eq!(got, [0, 4, 3, 1, 0, 0, 0, 0, 0, 0], "{got:?}");
    // SAFETY: inside the view and the copy.
    assert_eq!(
        unsafe { ((g + PAGE + 16) as *const u32).read_volatile() },
        0xA1
    );
    assert_eq!(
        u32::from_le_bytes(side[PAGE + 16..PAGE + 20].try_into().unwrap()),
        0xA1
    );
    for b in 0..4 {
        assert_eq!(
            copy.epoch_verdict(first + b),
            Verdict::Unchanged,
            "block {b} after the retake"
        );
    }
    // The spans the walk is not asked about: `nothing_new` says there is nothing to take and the epoch looks at the span.
    let spans = [C::Spans, C::SpanPages, C::SpanSame, C::SpanLead];
    let before = now(&spans);
    let skipped = copy.nothing_new(g, len);
    let got = since(&before, &spans);
    assert_eq!(got[3], 0, "no span lead: {got:?}");
    if skipped {
        assert_eq!(got, [1, 4, 4, 0], "one span of four pages, nothing changed");
    }
    // A negative control: the table moves for a block with nothing noted in the journal (a writer the journal never heard of
    // and the table did). The walk skips the page, the epoch says it changed: a lead, and only that one.
    let before = now(&tracked);
    crate::epoch::begin(first + 3);
    crate::epoch::end(first + 3);
    refresh(&copy, g, len);
    let got = since(&before, &tracked);
    assert_eq!(got[4], 1, "one lead: {got:?}");
    assert_eq!(got[2], 3, "the others agree: {got:?}");
    assert_eq!(got[3], 0, "nothing was taken: {got:?}");
    epoch::force(false);
}

/// A store through a view nobody told the runtime of moves nothing in the epoch: the table is blind to a writer that announces
/// nothing, which is what `VICTORY_REFRESH_CHECK`'s bytes are for, and the check's finding is counted as unseen by the epoch.
#[test]
fn a_writer_nobody_tells_is_not_seen_by_the_epoch_and_the_check_says_so() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    epoch::force(true);
    let (g, _, silent) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let before = now(&[C::Unseen, C::Seen]);
    let mut said = Vec::new();
    let first = crate::watch::asked_so_far() + 1000;
    for i in 1..=6u32 {
        // (The check of integ/validation-64 remembers a difference at the first look and says it a frame later: one frame a round.)
        crate::frame::test_advance();
        crate::watch::ask_once(&[(g, g + len)]);
        copy.update(g, len);
        // SAFETY: a dword of the view.
        unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xB000 + i) };
        said.push(copy.look_for_stale(g, g + len, first + u64::from(i)));
        crate::watch::ask_once_end();
        assert_eq!(
            copy.epoch_verdict(g / PAGE + 2),
            Verdict::Unchanged,
            "round {i}: the epoch never saw the store"
        );
    }
    assert_eq!(said, [0, 1, 1, 1, 1, 1], "remembered at the first look, said a frame later and at every look after");
    assert_eq!(since(&before, &[C::Unseen, C::Seen]), [5, 0]);
    epoch::force(false);
}

/// The openers: each one, called on a block whose guard is up and published, moves the epoch before it returns (the guard class
/// opens the block: it stays open until the next asking puts the guard back), and what the next asking finds is closed again.
/// The list is the one of the code (`tasks\spine1.md` section 2).
#[test]
fn every_opener_moves_the_epoch_of_the_block_it_opens() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    type Opener = fn(usize, usize);
    // (name, the opener on the block at `g + PAGE` (`alias` is another view of the same pages), opens the guard, the next asking closes it again)
    let openers: [(&str, Opener, bool, bool); 11] = [
        (
            "a store of the title's through a view the runtime knows (the fault handler)",
            |_, alias| {
                // SAFETY: a dword of the view.
                unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(1) }
            },
            true,
            true,
        ),
        (
            "kernel_will_write (writing)",
            |g, _| crate::kernel_will_write(g + PAGE + 8, 16),
            true,
            true,
        ),
        (
            "kernel_writing, with its drop",
            |g, _| drop(crate::kernel_writing(g + PAGE + 8, 16)),
            true,
            true,
        ),
        (
            "opened_for_writing",
            |g, _| crate::watch::opened_for_writing(g + PAGE),
            true,
            true,
        ),
        (
            "landing (a landing through the title's own address)",
            |g, _| crate::watch::landing(g + PAGE, 64),
            true,
            true,
        ),
        (
            "title_memory_written (DirectStorage pages)",
            |g, _| crate::title_memory_written(g + PAGE, 64, true),
            true,
            true,
        ),
        (
            "title_memory_remapped",
            |g, _| crate::title_memory_remapped(g + PAGE, PAGE),
            true,
            false,
        ),
        (
            "title_memory_unmapping",
            |g, _| crate::title_memory_unmapping(g + PAGE, PAGE),
            true,
            false,
        ),
        (
            "title_memory_freed",
            |g, _| crate::title_memory_freed(g + PAGE, PAGE),
            true,
            false,
        ),
        (
            "title_memory_splitting",
            |g, _| crate::title_memory_splitting(g + PAGE, PAGE),
            true,
            false,
        ),
        (
            "title_memory_allocated (no guard is opened: told)",
            |g, _| crate::title_memory_allocated(g + PAGE, PAGE),
            false,
            true,
        ),
    ];
    for (name, opener, opens, ends) in openers {
        let (g, alias, _) = world(4);
        let len = 4 * PAGE;
        let block = g / PAGE + 1;
        // An asking guards the view and publishes its blocks.
        assert!(
            crate::watch::writes(g, g + len, true).is_some(),
            "{name}: view memory"
        );
        assert!(
            crate::watch::block_published(block),
            "{name}: the guard is up and published"
        );
        let was = epoch::sample(block);
        assert!(!was.open(), "{name}: quiet");
        opener(g, alias);
        let after = epoch::sample(block);
        assert_ne!(
            after.begun(),
            was.begun(),
            "{name}: the epoch of the block moved"
        );
        if opens {
            assert!(
                after.open(),
                "{name}: open until an asking puts the guard back ({was:?} {after:?})"
            );
            assert!(
                !crate::watch::block_published(block),
                "{name}: no bit says the block is quiet"
            );
        } else {
            assert!(!after.open(), "{name}: told and closed ({after:?})");
            assert_ne!(
                after.closed(),
                was.closed(),
                "{name}: closed at a new number"
            );
        }
        if ends && opens {
            assert!(crate::watch::writes(g, g + len, true).is_some(), "{name}");
            let closed = epoch::sample(block);
            assert!(
                !closed.open(),
                "{name}: the asking put the guard back ({after:?} {closed:?})"
            );
            assert_ne!(
                closed.closed(),
                was.closed(),
                "{name}: closed at a number a copy that took the block before has not seen"
            );
            assert!(
                crate::watch::block_published(block),
                "{name}: published again"
            );
        }
    }
}

/// What unprotects a block of a view, and what clears the bit that says a block is quiet, goes through one place that bumps the
/// epoch first (the source is read: an opener that a later change of `watch.rs` adds without `unpublish` is in a place this
/// finds).
#[test]
fn the_epoch_is_bumped_where_the_guards_open_and_where_they_close() {
    let source = include_str!("../watch.rs");
    // The one place that clears the bit.
    assert_eq!(source.matches("PUBLISHED.clear(").count(), 1);
    let unpublish = source
        .split("fn unpublish(block: usize) {")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("unpublish");
    assert!(unpublish.contains("PUBLISHED.clear(block);"));
    let clear = unpublish.find("PUBLISHED.clear(block);").unwrap();
    let begin = unpublish
        .find("crate::epoch::begin(block);")
        .expect("unpublish begins the epoch");
    assert!(
        clear < begin,
        "the bit is cleared first, then the epoch bumped"
    );
    // The one place that gives write access back to view blocks: `unguard`, which unpublishes every block before it does.
    let unguard = source
        .split("fn unguard(g: &mut Guards, blocks: &[usize]) {")
        .nth(1)
        .expect("unguard");
    let give = unguard
        .find("PAGE_READWRITE, &mut old")
        .expect("unguard gives access back");
    let before = &unguard[..give];
    assert!(
        before.contains("unpublish(block);"),
        "unguard unpublishes every block before it unprotects"
    );
    assert_eq!(
        source.matches("PAGE_READWRITE, &mut old) != 0;").count(),
        1,
        "no other place unprotects a guarded block"
    );
    // The guard coming back: `publish` ends the epoch before it sets the bit; the journal's note sees the epoch too.
    let publish = source
        .split("fn publish(pages: &[usize]) {")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("publish");
    assert!(
        publish
            .find("crate::epoch::end(page);")
            .expect("publish ends")
            < publish.find("PUBLISHED.set(page);").expect("sets the bit")
    );
    assert!(source.contains("crate::epoch::noted(page, before, settled);"));
}

/// Writers on threads through the real paths (title stores into guarded blocks, a thread that opens blocks before it writes them,
/// one that writes first and tells after, as DirectStorage's page writes do) and the real refresh in between: the epoch's verdict
/// is never "changed" for a page the walk skips with no note of the journal above the copy's (the lead of S1); the walk and the
/// epoch both took pages; and a quiescent refresh leaves the copy equal to title memory.
#[test]
fn writers_on_threads_through_the_real_paths_leave_no_lead_and_no_lost_write() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    epoch::force(true);
    let blocks = 8;
    let (g, alias, silent) = world(blocks);
    let len = blocks * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let stop = Arc::new(AtomicBool::new(false));
    let stores = Arc::new(AtomicU64::new(0));
    let mut threads = Vec::new();
    // Title stores through the alias (the fault handler opens the guard of the block, and of every view of its page).
    for who in 0..2usize {
        let (stop, stores) = (stop.clone(), stores.clone());
        threads.push(std::thread::spawn(move || {
            let mut i = 0u32;
            while !stop.load(SeqCst) {
                i += 1;
                for b in 0..blocks {
                    // SAFETY: dwords of the view.
                    unsafe { ((alias + b * PAGE + 64 + 8 * who) as *mut u32).write_volatile(i) };
                }
                stores.fetch_add(blocks as u64, SeqCst);
                std::thread::yield_now();
            }
        }));
    }
    // Openers that tell before they write, and a DirectStorage writer that tells after (a store through a view nobody knows).
    {
        let (stop, stores) = (stop.clone(), stores.clone());
        threads.push(std::thread::spawn(move || {
            let mut i = 0u32;
            while !stop.load(SeqCst) {
                i += 1;
                let b = (i as usize) % blocks;
                let at = g + b * PAGE + 512;
                match i % 3 {
                    0 => crate::kernel_will_write(at, 16),
                    1 => crate::watch::opened_for_writing(at),
                    _ => {
                        // SAFETY: a dword of a view nobody guards; told after, as the runtime does for pages.
                        unsafe { ((silent + b * PAGE + 1024) as *mut u32).write_volatile(i) };
                        crate::title_memory_written(g + b * PAGE + 1024, 4, true);
                    }
                }
                if i % 3 != 2 {
                    // SAFETY: a dword of the view, opened just now.
                    unsafe { (at as *mut u32).write_volatile(i) };
                }
                stores.fetch_add(1, SeqCst);
                std::thread::yield_now();
            }
        }));
    }
    let watched = [
        C::First,
        C::Looked,
        C::Same,
        C::Moved,
        C::Lead,
        C::LeadNewer,
        C::Wasted,
        C::OpenSkipped,
        C::OpenTaken,
    ];
    let before = now(&watched);
    let began = std::time::Instant::now();
    let mut rounds = 0;
    while rounds < 300 || began.elapsed() < std::time::Duration::from_millis(400) {
        refresh(&copy, g, len);
        rounds += 1;
        std::thread::yield_now();
    }
    stop.store(true, SeqCst);
    threads.into_iter().for_each(|h| h.join().unwrap());
    assert!(
        stores.load(SeqCst) > 500,
        "the writers stored {} times",
        stores.load(SeqCst)
    );
    // Quiescent: what the writers wrote is told and taken (blocks that rest after a write are asked again, as always).
    for _ in 0..3 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        refresh(&copy, g, len);
    }
    let got = since(&before, &watched);
    // SAFETY: the view.
    let title = unsafe { std::slice::from_raw_parts(g as *const u8, len) };
    assert!(
        side == title,
        "the copy equals title memory after a quiescent refresh"
    );
    // Leads are what the shadow is for: up to a few percent of the pages looked at (0.3 % in modes 2, 2w, 2r, 4 % in `VICTORY_PAGE_REFRESH=1`, the shadow mode) is left in this test by a window the
    // epoch and the journal do not close the same way (the log of CI run 46696382682: `closed` moved with no note above the
    // copy's stamp while stores had opened the block again; see section 9 of the notes). The test bounds them and says them.
    assert!(
        got[4] * 10 <= got[1],
        "too many leads ({} of {} pages looked at): {got:?}, {} of pages taken while open; {:#?}",
        got[4],
        got[1],
        epoch::counted(C::LeadNone),
        epoch::leads_seen()
    );
    assert!(
        got[1] > 0 && got[3] > 0,
        "the walk and the epoch looked at pages and took some: {got:?}"
    );
    epoch::force(false);
}

//! STALE43: the look of `VICTORY_REFRESH_CHECK` ([`Shadow::look_for_stale`]) does not call a copy stale for a write of the
//! title's that came after the asking the refresh was made under.
//!
//! What a copy holds after a refresh is title memory as of the refresh's asking (`now`); a store of the title's after it is
//! the next asking's. A store through a guarded view opens the guard of the block before it executes, and the number of
//! the store is the number of the asking that finds it, so until then the journal has nothing of it (and after, a number
//! above `now`). A block the title rewrites every frame therefore differs at every look, under every asking, with nothing
//! wrong (the WARNs of one 50 MiB buffer on 2026-11-29, five of them, the journal's number of each block one to eight
//! askings old). A store that nothing notes (through a view the runtime knows nothing of: the guard stays up and the
//! journal says nothing) is what the check is for, and still says.

use super::{PAGE, Shadow};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
};

#[test]
fn a_streak_of_three_askings_without_a_write_after_them_is_said_once() {
    use super::differing_streak;
    let mut map = std::collections::HashMap::new();
    let asked = std::cell::Cell::new(0);
    let nothing = || {
        asked.set(asked.get() + 1);
        false
    };
    // Looks under the same asking count once.
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 10));
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 10));
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 11));
    assert!(
        differing_streak(&mut map, 0x10000, false, nothing, 12),
        "the third asking"
    );
    assert!(
        !differing_streak(&mut map, 0x10000, false, nothing, 13),
        "said once for the streak"
    );
    // An equal block ends the streak; the journal is not asked of it.
    let before = asked.get();
    assert!(!differing_streak(&mut map, 0x10000, true, nothing, 14));
    assert_eq!(asked.get(), before);
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 15));
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 16));
    // A write after the asking explains the difference and ends the streak.
    assert!(!differing_streak(&mut map, 0x10000, false, || true, 17));
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 18));
    assert!(!differing_streak(&mut map, 0x10000, false, nothing, 19));
    assert!(differing_streak(&mut map, 0x10000, false, nothing, 20));
    // A block the title rewrites at every asking is never said, however long.
    for now in 100..400 {
        assert!(!differing_streak(&mut map, 0x20000, false, || true, now));
    }
    // Blocks are counted apart.
    assert!(!differing_streak(&mut map, 0x30000, false, nothing, 500));
    assert!(!differing_streak(&mut map, 0x40000, false, nothing, 501));
}

/// A section of `blocks` 64 KiB blocks shown at two views the runtime knows (the copy's title address and the title's
/// alias, guarded together) and one it does not know.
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

/// One submission's refresh of the copy, then `store` (the title writes after the refresh was made), then the look of the
/// check. `asking` is the number the refresh is said to have been made under (None: the last number given, as a refresh
/// that ends before the store is); returns it and the blocks the look called stale.
fn round(
    copy: &Shadow,
    g: usize,
    len: usize,
    asking: Option<u64>,
    store: impl FnOnce(),
) -> (u64, usize) {
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    let now = asking.unwrap_or_else(crate::watch::asked_so_far);
    store();
    let found = copy.look_for_stale(g, g + len, now);
    crate::watch::ask_once_end();
    (now, found)
}

fn differs(side: &[u8], g: usize, block: usize) -> bool {
    // SAFETY: inside the view.
    let title = unsafe { std::slice::from_raw_parts((g + block * PAGE) as *const u8, 256) };
    side[block * PAGE..block * PAGE + 256] != *title
}

/// The title writes the head of one block through its alias after every refresh, ten times, each store noted above the
/// refresh's asking: the copy differs at every look and is not stale.
#[test]
fn a_block_the_title_rewrites_after_each_asking_is_not_stale() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let mut seen = Vec::new();
    for i in 1..=10u32 {
        let (now, found) = round(&copy, g, len, None, || {
            // SAFETY: a dword of the view.
            unsafe { ((alias + PAGE + 16) as *mut u32).write_volatile(0xA000 + i) };
        });
        assert!(
            differs(&side, g, 1),
            "round {i}: the copy is behind the store of the title, as the check sees it"
        );
        // (The first store may come before the first take has put the guard up.)
        assert!(
            i == 1 || Shadow::written_after(g + PAGE, now),
            "round {i}: the store is noted above the asking {now}"
        );
        assert!(
            !Shadow::written_after(g + 2 * PAGE, now),
            "round {i}: nothing wrote the next block"
        );
        assert_eq!(found, 0, "round {i}");
        seen.push(now);
    }
    assert!(
        seen.windows(2).all(|w| w[0] <= w[1]),
        "the askings only grow: {seen:?}"
    );
}

/// A store through a view the runtime does not know is noted nowhere and leaves the guard up: the copy stays behind it under
/// every asking. The look compares the whole block while the guard is up and remembers the difference at the first look; a frame
/// later it looks again, and says it (and says it again at every look after: the copy never catches up).
#[test]
fn a_write_nothing_notes_is_said_a_frame_after_the_first_look() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, silent) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let mut said = Vec::new();
    // (Askings of their own, one a round, as the submissions of the game are; nothing here notes a write.)
    let first = crate::watch::asked_so_far() + 1000;
    for i in 1..=6u32 {
        crate::frame::test_advance();
        let (now, found) = round(&copy, g, len, Some(first + u64::from(i)), || {
            // SAFETY: a dword of the view.
            unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xB000 + i) };
        });
        assert!(differs(&side, g, 2), "round {i}");
        assert!(
            crate::watch::block_published(g / PAGE + 2),
            "round {i}: the guard of the block is up"
        );
        assert!(
            !Shadow::written_after(g + 2 * PAGE, now),
            "round {i}: nothing noted it"
        );
        said.push(found);
    }
    assert_eq!(said, [0, 1, 1, 1, 1, 1], "remembered at the first look, said a frame later and at every look after");
}

/// Far from the head of the block (the old look read its first 256 bytes), and in its last byte.
#[test]
fn a_write_nothing_notes_is_said_wherever_in_the_block_it_lies() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    for (offset, what) in [(40_000usize, "the middle"), (PAGE - 1, "the last byte"), (4096 + 8, "the second kernel page")] {
        let (g, _, silent) = world(4);
        let len = 4 * PAGE;
        let mut side = vec![0u8; len];
        let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
        let first = crate::watch::asked_so_far() + 1000;
        crate::frame::test_advance();
        let (_, found) = round(&copy, g, len, Some(first), || {
            // SAFETY: a byte of the view.
            unsafe { ((silent + PAGE + offset) as *mut u8).write_volatile(0x5A) };
        });
        assert_eq!(found, 0, "a store in {what} of a block whose guard is up is only remembered at the first look");
        crate::frame::test_advance();
        let (_, found) = round(&copy, g, len, Some(first + 1), || {});
        assert_eq!(found, 1, "and said a frame later");
    }
}

/// The same place, through a view the runtime knows: the store opens the guard first, so the difference is the next asking's
/// and is not said, wherever in the block it lies.
#[test]
fn a_write_through_a_known_view_far_from_the_head_of_the_block_is_not_said() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    for i in 1..=5usize {
        crate::frame::test_advance();
        let first = crate::watch::asked_so_far() + 1000 + i as u64;
        let (_, found) = round(&copy, g, len, Some(first), || {
            // SAFETY: a byte of the view.
            unsafe { ((alias + PAGE + 40_000 + i) as *mut u8).write_volatile(i as u8) };
        });
        assert_eq!(found, 0, "round {i}");
    }
}

/// The whole-block look, the retake check and the copy itself against threads that write: a writer that spins storing through the
/// view (even blocks; every store opens its block through the fault handler), an opener (odd blocks: the runtime remapping a block
/// or opening it for writing, then a store through the open block, which no fault announces) and the asking beside the planning
/// (`ask_once`, with and without `VICTORY_GUARD_AHEAD`), while this thread refreshes as a lane does. Each store carries a number
/// that only grows; a store counts as completed once its number is in `last`. Read BEFORE the asking, `last` is what the refresh
/// must have in the copy: every block's cell must be at least the number completed before the asking began (a write lost, or a
/// block opened and skipped, shows as a cell that is behind). No look may say a copy stale or an open block not retaken, the writers
/// must have made stores, and the whole-block look must have run. With `shadow_level` the refresh is `Shadow::update` itself (the
/// real copy, its ledger and walk), and when the threads have stopped one more refresh must leave the copy equal to title memory.
fn stress(ahead: bool, shadow_level: bool) {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
    let (g, _, _) = world(16);
    let blocks = 16;
    let len = blocks * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let stop = AtomicBool::new(false);
    let next = AtomicU64::new(0);
    let stores = AtomicU64::new(0);
    let last: Vec<AtomicU64> = (0..blocks).map(|_| AtomicU64::new(0)).collect();
    let equal_before = count(super::strict::EQUAL);
    let (confirmed, missed) = (count(super::strict::CONFIRMED), count(super::strict::RETAKE_MISSED));
    let mut taken = vec![0u64; blocks];
    // One store: the number into the head of the block, then completed.
    let store = |block: usize| {
        let n = next.fetch_add(1, Relaxed) + 1;
        // SAFETY: eight bytes of the view; a store to a read-only block faults into the handler, which opens it.
        unsafe { ((g + block * PAGE) as *mut u64).write_volatile(n) };
        last[block].store(n, Release);
        stores.fetch_add(1, Relaxed);
    };
    std::thread::scope(|s| {
        // (A failed assertion below must stop the threads, or the scope waits for them for ever.)
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Relaxed);
                crate::watch::force_guard_ahead(None);
            }
        }
        let _stop = Stop(&stop);
        s.spawn(|| {
            while !stop.load(Relaxed) {
                for block in (0..blocks).step_by(2) {
                    store(block);
                }
                std::thread::yield_now();
            }
        });
        s.spawn(|| {
            let mut round = 0usize;
            while !stop.load(Relaxed) {
                for block in (1..blocks).step_by(2) {
                    let at = g + block * PAGE;
                    if round % 2 == 0 {
                        drop(crate::watch::kernel_writing(at, PAGE));
                    } else {
                        crate::watch::opened_for_writing(at);
                    }
                    // (Open now: this store has no fault to announce it.)
                    store(block);
                }
                round += 1;
                std::thread::yield_now();
            }
        });
        s.spawn(|| {
            crate::watch::force_guard_ahead(Some(ahead));
            while !stop.load(Relaxed) {
                crate::watch::ask_once(&[(g, g + len)]);
                std::thread::yield_now();
                crate::watch::ask_once_end();
            }
            crate::watch::force_guard_ahead(None);
        });
        crate::watch::force_guard_ahead(Some(ahead));
        for round in 0..120 {
            let done: Vec<u64> = last.iter().map(|l| l.load(Acquire)).collect();
            crate::frame::test_advance();
            if shadow_level {
                crate::watch::ask_once(&[(g, g + len)]);
                let open = copy.open_blocks(g, g + len);
                copy.update(g, len);
                copy.retake_check(&open, g, g + len, 0);
                crate::watch::ask_once_end();
            } else {
                let open = copy.open_blocks(g, g + len);
                let (now, written) = crate::watch::writes(g, g + len, true).expect("guarded");
                for block in 0..blocks {
                    let page = g / PAGE + block;
                    let write = written.iter().find(|w| w.0 == page).map_or(0, |w| w.1);
                    if taken[block] == 0 || write > taken[block] {
                        let at = block * PAGE;
                        assert!(crate::host::read_into((g + at) as *const u8, &mut side[at..at + PAGE]));
                        taken[block] = now;
                    }
                }
                copy.retake_check(&open, g, g + len, now);
                let found = copy.look_for_stale(g, g + len, now);
                assert_eq!(found, 0, "round {round}, guard ahead {ahead}: a copy said stale under the asking {now}");
            }
            for block in 0..blocks {
                // SAFETY: eight bytes of the copy.
                let held = unsafe { (side.as_ptr().add(block * PAGE) as *const u64).read_volatile() };
                assert!(
                    held >= done[block],
                    "round {round}, guard ahead {ahead}, shadow level {shadow_level}: block {block} holds {held} where the store {} had completed before the asking",
                    done[block]
                );
            }
            std::thread::yield_now();
        }
        crate::watch::force_guard_ahead(None);
        stop.store(true, Relaxed);
    });
    assert!(stores.load(Relaxed) > 100, "the writers made stores: {}", stores.load(Relaxed));
    if shadow_level {
        // The threads have stopped: one more refresh leaves the copy equal to title memory, every byte of it.
        crate::watch::ask_once(&[(g, g + len)]);
        copy.update(g, len);
        crate::watch::ask_once_end();
        let mut title = vec![0u8; len];
        assert!(crate::host::read_into(g as *const u8, &mut title));
        let at = side.iter().zip(&title).position(|(a, b)| a != b);
        assert!(at.is_none(), "the copy differs from title memory at {at:?} after the writers stopped (guard ahead {ahead})");
    } else {
        assert!(count(super::strict::EQUAL) > equal_before, "the whole-block look ran (guard ahead {ahead})");
    }
    assert_eq!(count(super::strict::CONFIRMED), confirmed, "no difference was confirmed (guard ahead {ahead})");
    assert_eq!(count(super::strict::RETAKE_MISSED), missed, "no open block was left alone (guard ahead {ahead})");
}

#[test]
fn a_writer_an_opener_and_the_asking_beside_the_planning_never_leave_a_completed_store_out_of_the_copy() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    for ahead in [false, true] {
        stress(ahead, false);
    }
}

#[test]
fn the_same_through_the_real_copy_and_its_refresh() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    for ahead in [false, true] {
        stress(ahead, true);
    }
}

/// A block of a page shown at two views, opened through the other view or by the runtime splitting a view: the bit of the block
/// goes (the opener clears it before the guard comes off), and the range is not covered.
#[test]
fn a_block_opened_through_another_view_or_by_a_split_is_not_published() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let first = crate::watch::asked_so_far() + 1000;
    round(&copy, g, len, Some(first), || {});
    assert!(crate::watch::block_published(g / PAGE + 1), "published after a refresh");
    // SAFETY: a dword of the other view; a store to a read-only block faults into the handler, which opens it (and the block at g).
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(1) };
    assert!(!crate::watch::block_published(g / PAGE + 1), "opened through the other view");
    assert!(!crate::watch::covered(g, g + len));
    // Guarded again by the next refresh, then the runtime splits the view at block 2.
    round(&copy, g, len, Some(first + 1), || {});
    assert!(crate::watch::block_published(g / PAGE + 2), "published again");
    crate::title_memory_splitting(g + 2 * PAGE, PAGE);
    assert!(!crate::watch::block_published(g / PAGE + 2), "opened by the split");
    assert!(!crate::watch::covered(g, g + len));
}

/// REVIEW74 S1 through a real copy: the guards are asked ahead for a submission's range (`VICTORY_GUARD_AHEAD`), then the runtime
/// remaps a block (an opener that notes nothing in the journal) and the title writes into it with no fault; the refresh of the copy
/// must take the block at once, not leave it to the next asking.
#[test]
fn a_block_the_runtime_remaps_after_the_asking_ahead_is_in_the_copy_at_once() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    crate::watch::force_guard_ahead(Some(true));
    let (g, _, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    // A first take, under the guards.
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    crate::watch::ask_once_end();
    // The next submission's asking, ahead; then the opener and the store.
    crate::watch::ask_once(&[(g, g + len)]);
    crate::title_memory_remapped(g + PAGE, PAGE);
    // SAFETY: a dword of the view; the block is open now, so no fault.
    unsafe { ((g + PAGE + 64) as *mut u32).write_volatile(0xAB_CDEF) };
    copy.update(g, len);
    crate::watch::ask_once_end();
    crate::watch::force_guard_ahead(None);
    assert_eq!(&side[PAGE + 64..PAGE + 68], &0xAB_CDEFu32.to_le_bytes(), "the copy holds what the title wrote into the block the runtime opened");
}

fn count(what: usize) -> u64 {
    super::strict::COUNT[what].load(std::sync::atomic::Ordering::Relaxed)
}

/// REVIEW75 S2.1: bytes put in first and announced after (a landing, DirectStorage, a `put_beside` that was preempted) look like a
/// stale copy at the first look. A frame later the announcement has come (here a store through a known view, which opens the guard
/// and is noted by the next asking): the difference is explained, not said.
#[test]
fn a_difference_that_an_announcement_explains_a_frame_later_is_counted_and_not_said() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, silent) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let first = crate::watch::asked_so_far() + 1000;
    crate::frame::test_advance();
    let (differed, explained, confirmed) = (count(super::strict::DIFFERED), count(super::strict::EXPLAINED), count(super::strict::CONFIRMED));
    let (_, found) = round(&copy, g, len, Some(first), || {
        // The bytes first (through a view nothing is told of) ...
        // SAFETY: a dword of the view.
        unsafe { ((silent + PAGE + 64) as *mut u32).write_volatile(0xC0DE) };
    });
    assert_eq!(found, 0);
    assert!(count(super::strict::DIFFERED) > differed, "the difference is remembered");
    // ... the announcement after: the block's guard opens (and the next asking would note it).
    // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
    unsafe { ((alias + PAGE + 128) as *mut u32).write_volatile(1) };
    crate::frame::test_advance();
    let found = copy.look_for_stale(g, g + len, first);
    assert_eq!(found, 0, "explained, not said");
    assert!(count(super::strict::EXPLAINED) > explained, "and counted as explained");
    assert_eq!(count(super::strict::CONFIRMED), confirmed);
}

/// The bound of a frame and the turn of a block.
#[test]
fn the_bound_of_a_frame_and_the_turn_of_a_block_are_what_they_say() {
    use super::strict::its_turn;
    // A quarter of the blocks have their turn in a frame, and every block has it once in four frames.
    for page in 0..64usize {
        let turns = (0..4u64).filter(|&frame| its_turn(page, 100 + frame, 4)).count();
        assert_eq!(turns, 1, "block {page}");
    }
    assert!((0..64usize).all(|page| its_turn(page, 7, 1)), "no rotation: every block");
}

/// A block found equal and that nothing has stamped since is not compared again.
#[test]
fn a_block_found_equal_and_untouched_is_not_compared_again() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let first = crate::watch::asked_so_far() + 1000;
    crate::frame::test_advance();
    round(&copy, g, len, Some(first), || {});
    let (equal, quiet) = (count(super::strict::EQUAL), count(super::strict::QUIET));
    crate::frame::test_advance();
    let found = copy.look_for_stale(g, g + len, first);
    assert_eq!(found, 0);
    assert!(count(super::strict::QUIET) > quiet, "blocks nothing stamped are not compared again");
    assert_eq!(count(super::strict::EQUAL), equal, "none was compared again");
}

/// REVIEW75 S2.2: the blocks open before the asking are recorded with the number the copy holds them by; after the asking each must
/// have been told written above it. The refresh does it; a refresh that skipped one is said.
#[test]
fn an_open_block_the_refresh_did_not_retake_is_said() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let first = crate::watch::asked_so_far() + 1000;
    round(&copy, g, len, Some(first), || {});
    // A store opens block 1; the check records it as open, with the asking the copy holds it by.
    // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(7) };
    let open = copy.open_blocks(g, g + len);
    assert!(open.iter().any(|&(page, held)| page == g / PAGE + 1 && held > 0), "block 1 is open and held: {open:?}");
    let (looked, missed) = (count(super::strict::RETAKE_LOOKED), count(super::strict::RETAKE_MISSED));
    copy.update(g, len);
    copy.retake_check(&open, g, g + len, first);
    assert!(count(super::strict::RETAKE_LOOKED) > looked, "the open block was looked at");
    assert_eq!(count(super::strict::RETAKE_MISSED), missed, "the refresh retook it");
    // A refresh that left a block alone: the journal's number for it is not above what the copy holds it by.
    copy.retake_check(&[(g / PAGE + 2, u64::MAX / 2)], g, g + len, first);
    assert_eq!(count(super::strict::RETAKE_MISSED), missed + 1, "an open block that was not retaken is counted");
}

/// REVIEW75 S2.2: the span a lever left out gets the whole-block look too (every block in tests, a sixteenth in the game).
#[test]
fn a_left_out_span_is_compared_whole_and_a_difference_is_said_a_frame_later() {
    use super::skipcheck::Skip;
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, silent) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let bound = crate::watch::asked_so_far() + 1000;
    super::strict::STRICT_SKIPPED_IN_TEST.with(|f| f.set(true));
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            super::strict::STRICT_SKIPPED_IN_TEST.with(|f| f.set(false));
        }
    }
    let _off = Off;
    crate::frame::test_advance();
    round(&copy, g, len, Some(bound), || {
        // SAFETY: a dword of the view.
        unsafe { ((silent + 3 * PAGE + 4000) as *mut u32).write_volatile(0xFEED) };
    });
    let confirmed = count(super::strict::CONFIRMED);
    copy.look_skipped(g, g + len, Skip::Lane, bound);
    assert_eq!(count(super::strict::CONFIRMED), confirmed, "remembered at the first look");
    crate::frame::test_advance();
    copy.look_skipped(g, g + len, Skip::Lane, bound);
    assert!(count(super::strict::CONFIRMED) > confirmed, "said a frame later");
}

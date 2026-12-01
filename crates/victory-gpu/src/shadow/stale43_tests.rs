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
    let (confirmed, missed, behind) = (count(super::strict::CONFIRMED), count(super::strict::RETAKE_MISSED), count(super::strict::BEHIND));
    // (The real copy with the check run inside its refresh, as `VICTORY_REFRESH_CHECK=1` does: the open blocks recorded and retaken,
    // the whole-block look, and the copy against the journal.)
    let _check = shadow_level.then(CheckOn::new);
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
                copy.update(g, len);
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
    assert_eq!(count(super::strict::BEHIND), behind, "no copy was behind the journal (guard ahead {ahead}, shadow level {shadow_level})");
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
    // Whatever the rotation (not only a power of two): once in R frames in a row.
    for rotation in [3u64, 5, 7, 13, 94] {
        for page in 0..200usize {
            let turns = (0..rotation).filter(|&frame| its_turn(page, 1000 + frame, rotation)).count();
            assert_eq!(turns, 1, "block {page}, rotation {rotation}");
        }
    }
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
    // (A later asking: a difference is not said before one.)
    crate::watch::ask_once(&[(g, g + len)]);
    crate::watch::ask_once_end();
    copy.look_skipped(g, g + len, Skip::Lane, bound);
    assert!(count(super::strict::CONFIRMED) > confirmed, "said a frame later");
}

/// Puts a thread-local of the check back when the test is over (or fails).
struct Undo(Option<Box<dyn FnOnce()>>);

impl Undo {
    fn new(undo: impl FnOnce() + 'static) -> Undo {
        Undo(Some(Box::new(undo)))
    }
}

impl Drop for Undo {
    fn drop(&mut self) {
        if let Some(undo) = self.0.take() {
            undo();
        }
    }
}

/// The check run inside the refresh, as `VICTORY_REFRESH_CHECK=1` does, on this thread.
struct CheckOn;

impl CheckOn {
    fn new() -> CheckOn {
        super::strict::CHECK_IN_TEST.with(|c| c.set(true));
        CheckOn
    }
}

impl Drop for CheckOn {
    fn drop(&mut self) {
        super::strict::CHECK_IN_TEST.with(|c| c.set(false));
    }
}

/// A bound and a least rotation of this test's own, with the turns of the frame counted afresh.
fn bound_and_rotation(cap: u64, rotation: u64) -> Undo {
    super::strict::CONFIG_IN_TEST.with(|c| c.set((cap, rotation)));
    super::strict::TURNS.reset();
    super::strict::SKIPPED_TURNS.reset();
    Undo::new(|| {
        super::strict::CONFIG_IN_TEST.with(|c| c.set((0, 1)));
        super::strict::TURNS.reset();
        super::strict::SKIPPED_TURNS.reset();
    })
}

/// The whole-block look of left-out spans on, for this test.
fn skipped_looks_on() -> Undo {
    super::strict::STRICT_SKIPPED_IN_TEST.with(|f| f.set(true));
    Undo::new(|| super::strict::STRICT_SKIPPED_IN_TEST.with(|f| f.set(false)))
}

/// REVIEW76 S1.1: a block found equal and that nothing has stamped is quiet, but not for ever. A store that nothing announces and that
/// leaves no stamp (a view the runtime does not know; an opener that forgot to unpublish) is hidden by the quiet for the frames it lasts
/// and then said, within the quiet frames and the two looks of the confirm.
#[test]
fn a_silent_store_after_an_equal_look_is_said_within_the_quiet_frames() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, silent) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let k = super::strict::quiet_frames();
    assert!(k > 0, "the quiet is on by default");
    let first = crate::watch::asked_so_far() + 1000;
    crate::frame::test_advance();
    round(&copy, g, len, Some(first), || {});
    assert!(super::strict::equal_in(copy.id, g / PAGE + 2).is_some(), "block 2 was compared whole and found equal");
    let (confirmed, quiet) = (count(super::strict::CONFIRMED), count(super::strict::QUIET));
    let mut said_in = None;
    for i in 1..=k + 4 {
        crate::frame::test_advance();
        round(&copy, g, len, Some(first + i), || {
            if i == 1 {
                // SAFETY: a dword of the view; nothing is told of it.
                unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xD00D) };
            }
        });
        if said_in.is_none() && count(super::strict::CONFIRMED) > confirmed {
            said_in = Some(i);
        }
    }
    assert!(count(super::strict::QUIET) > quiet, "the block was quiet for a while (the look was blind to the store, for the quiet frames)");
    let said_in = said_in.expect("the store was said");
    assert!(said_in <= k + 2, "said {said_in} frames after the store, with {k} quiet frames");
    assert!(said_in > 1, "and not at once: it was quiet");
}

/// REVIEW76 S1.1: a block compared in part (the end of a refreshed range inside it) is not marked quiet for the whole.
#[test]
fn a_block_compared_in_part_is_not_marked_quiet() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    let now = crate::watch::asked_so_far();
    let equal = count(super::strict::EQUAL);
    copy.look_for_stale(g + 1000, g + PAGE - 1000, now);
    crate::watch::ask_once_end();
    assert!(count(super::strict::EQUAL) > equal, "the part was compared and equal");
    assert!(super::strict::equal_in(copy.id, g / PAGE).is_none(), "but the block is not marked equal");
}

/// REVIEW76 S1.2: private memory and memory that is no view are not "open blocks" (the asking owes them no note), so the retake check does
/// not fire on them; a view block the title opened is.
#[test]
fn private_blocks_and_blocks_that_are_no_view_are_not_open_blocks() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};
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
    // Block 1: a store opens it (a view). Block 2: opened, and private in the bits.
    // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(7) };
    crate::watch::opened_for_writing(g + 2 * PAGE);
    crate::watch::private_for_test(g / PAGE + 2, true);
    let _private = Undo::new({
        let block = g / PAGE + 2;
        move || crate::watch::private_for_test(block, false)
    });
    let open = copy.open_blocks(g, g + len);
    assert!(open.iter().any(|&(page, held)| page == g / PAGE + 1 && held > 0), "the view block is open: {open:?}");
    assert!(!open.iter().any(|&(page, _)| page == g / PAGE + 2), "the private block is not: {open:?}");
    // Memory that is no view: not clean, not absent, nobody's bit, and not an open block either; the view block of the same call is.
    // SAFETY: a plain allocation of our own, released below.
    let heap = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert!(heap != 0);
    let heap_first = heap.next_multiple_of(PAGE) / PAGE;
    assert!(crate::watch::blocks_open(heap_first, heap_first + 2, 16).is_empty(), "memory that is no view is not open");
    assert!(!crate::watch::blocks_open(g / PAGE, g / PAGE + 4, 16).is_empty(), "(the view block is, in the same look)");
    // SAFETY: the allocation above.
    unsafe { VirtualFree(heap as *mut _, 0, MEM_RELEASE) };
    // The private bit goes (the refresh would ask the kernel for a private run), and two refreshes retake what the list holds.
    crate::watch::private_for_test(g / PAGE + 2, false);
    let missed = count(super::strict::RETAKE_MISSED);
    for i in 1..=2u64 {
        crate::watch::ask_once(&[(g, g + len)]);
        copy.update(g, len);
        copy.retake_check(&open, g, g + len, first + i);
        crate::watch::ask_once_end();
    }
    assert_eq!(count(super::strict::RETAKE_MISSED), missed, "no open block was left alone");
}

/// REVIEW76 S2.1: the bound is a rotation over all the blocks, not the first that come. Three threads ask for a turn for 2,000 blocks,
/// frame after frame, with a bound of 200 a frame: never more than the bound is admitted in a frame, the rotation is the one the demand
/// asks for, and every block, those of the thread that comes last as well, has its turn.
#[test]
fn the_bound_is_a_rotation_over_all_the_blocks_and_not_the_first_that_come() {
    use super::strict::{Admit, Turns};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let turns = Turns::new();
    let (cap, least, pages) = (200u64, 4u64, 2000usize);
    let mut seen = vec![false; pages];
    let mut over = 0u64;
    for frame in 1000..1080u64 {
        let admitted = AtomicU64::new(0);
        let found = std::sync::Mutex::new(Vec::new());
        let turned_away = AtomicU64::new(0);
        std::thread::scope(|s| {
            for thread in 0..3usize {
                let (turns, admitted, found, turned_away) = (&turns, &admitted, &found, &turned_away);
                s.spawn(move || {
                    for page in (thread..pages).step_by(3) {
                        match turns.admit(page, frame, cap, least) {
                            Admit::Turn => {
                                admitted.fetch_add(1, Relaxed);
                                found.lock().unwrap_or_else(|e| e.into_inner()).push(page);
                            }
                            Admit::OverBound => {
                                turned_away.fetch_add(1, Relaxed);
                            }
                            Admit::NotTurn => {}
                        }
                    }
                });
            }
        });
        assert!(admitted.load(Relaxed) <= cap, "frame {frame}: {} admitted against a bound of {cap}", admitted.load(Relaxed));
        if frame > 1005 {
            over += turned_away.load(Relaxed);
        }
        for page in found.into_inner().unwrap_or_else(|e| e.into_inner()) {
            seen[page] = true;
        }
    }
    let never: Vec<usize> = (0..pages).filter(|&page| !seen[page]).collect();
    assert!(never.is_empty(), "{} blocks never had their turn, the first {:?}", never.len(), &never[..never.len().min(8)]);
    // (2,000 blocks of demand, a quarter more, over 200 a frame: 13 frames.)
    assert!((12..=24).contains(&turns.rotation()), "the rotation follows the demand: {}", turns.rotation());
    assert!(over < 600, "once the rotation has settled the bound rarely turns a block away: {over}");
}

/// REVIEW76 S2.1: a real copy with a bound and a rotation (both on, as in the game): no frame looks at more blocks than the bound, and
/// over a few rotations every block has been looked at whole.
#[test]
fn the_bound_and_the_rotation_on_a_real_copy_cover_every_block() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let _config = bound_and_rotation(6, 4);
    let blocks = 16;
    let (g, _, _) = world(blocks);
    let len = blocks * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let first = crate::watch::asked_so_far() + 1000;
    let (not_turn, over) = (count(super::strict::NOT_TURN), count(super::strict::OVER_BOUND));
    let mut most = 0;
    for i in 0..60u64 {
        crate::frame::test_advance();
        let (before, frame) = (count(super::strict::EQUAL), crate::frame::current());
        round(&copy, g, len, Some(first + i), || {});
        // (Another test may turn the frame meanwhile: the bound is a frame's.)
        if crate::frame::current() == frame {
            most = most.max(count(super::strict::EQUAL) - before);
        }
    }
    assert!(most <= 6, "no frame looked at more blocks than the bound: {most}");
    assert!(most > 0, "and some did");
    assert!(count(super::strict::NOT_TURN) > not_turn, "blocks not in their turn are counted");
    let _ = over;
    for block in 0..blocks {
        assert!(super::strict::equal_in(copy.id, g / PAGE + block).is_some(), "block {block} was never looked at whole");
    }
}

/// REVIEW76 S2.2: the whole-block look of left-out spans has a bound of its own, and its time is counted.
#[test]
fn the_whole_block_look_of_left_out_spans_is_bounded_and_timed() {
    use super::skipcheck::Skip;
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let _on = skipped_looks_on();
    let _config = bound_and_rotation(2, 1);
    let blocks = 8;
    let (g, _, _) = world(blocks);
    let len = blocks * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    let bound = crate::watch::asked_so_far();
    let (whole, over, ns) = (
        super::strict::SKIPPED_WHOLE.load(std::sync::atomic::Ordering::Relaxed),
        count(super::strict::SKIPPED_OVER),
        count(super::strict::SKIPPED_NS),
    );
    copy.look_skipped(g, g + len, Skip::Lane, bound);
    crate::watch::ask_once_end();
    let looked = super::strict::SKIPPED_WHOLE.load(std::sync::atomic::Ordering::Relaxed) - whole;
    assert_eq!(looked, 2, "two blocks of eight, the bound of the frame");
    assert_eq!(count(super::strict::SKIPPED_OVER) - over, 6, "the others are over the bound");
    assert!(count(super::strict::SKIPPED_NS) > ns, "the time of the look is counted");
}

/// REVIEW76 S2.3: a difference is said only at a later look with ALL of: a later asking, the wall time, no landing in progress.
#[test]
fn a_difference_is_not_said_before_a_later_asking_the_wall_time_and_the_end_of_a_landing() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, silent) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let first = crate::watch::asked_so_far() + 1000;
    crate::frame::test_advance();
    round(&copy, g, len, Some(first), || {
        // SAFETY: a dword of the view; nothing is told of it.
        unsafe { ((silent + 2 * PAGE + 16) as *mut u32).write_volatile(0xFACE) };
    });
    let confirmed = count(super::strict::CONFIRMED);
    // A frame later, but no asking since the first look.
    crate::frame::test_advance();
    copy.look_for_stale(g, g + len, first);
    assert_eq!(count(super::strict::CONFIRMED), confirmed, "no asking since");
    // An asking, and a landing on the block in this frame and the one before.
    crate::watch::ask_once(&[(g, g + len)]);
    crate::watch::ask_once_end();
    crate::frame::test_advance();
    crate::watch::landed_for_test(g + 2 * PAGE, PAGE);
    crate::frame::test_advance();
    let deferred = count(super::strict::DEFERRED);
    copy.look_for_stale(g, g + len, first);
    assert_eq!(count(super::strict::CONFIRMED), confirmed, "a landing was on the block a frame ago");
    assert!(count(super::strict::DEFERRED) > deferred, "and the confirm is carried, counted");
    // The wall time: 200 ms are asked for, and have not passed.
    super::strict::WALL_IN_TEST.with(|w| w.set(std::time::Duration::from_millis(200)));
    let _wall = Undo::new(|| super::strict::WALL_IN_TEST.with(|w| w.set(std::time::Duration::ZERO)));
    crate::frame::test_advance();
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    crate::watch::ask_once_end();
    copy.look_for_stale(g, g + len, first);
    assert_eq!(count(super::strict::CONFIRMED), confirmed, "too early in wall time");
    std::thread::sleep(std::time::Duration::from_millis(250));
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    crate::watch::ask_once_end();
    copy.look_for_stale(g, g + len, first);
    assert!(count(super::strict::CONFIRMED) > confirmed, "said once all three hold");
}

/// REVIEW76 S2.4, the test REVIEW76 found missing: a refresh that skips a block it should take (the take of the real `Shadow::update`
/// leaves one page out, as a ledger that lost a note or a decision that answered "nothing new" would) is seen by the check inside the
/// refresh, with no bytes. The retake check does not see it (the asking noted the block); the journal check does.
#[test]
fn a_refresh_that_skips_a_block_is_caught_without_bytes_through_the_real_path() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let _check = CheckOn::new();
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let refresh = || {
        crate::frame::test_advance();
        crate::watch::ask_once(&[(g, g + len)]);
        copy.update(g, len);
        crate::watch::ask_once_end();
    };
    let (behind, looked) = (count(super::strict::BEHIND), count(super::strict::BEHIND_LOOKED));
    refresh();
    refresh();
    assert!(count(super::strict::BEHIND_LOOKED) > looked, "the check ran inside the refresh");
    assert_eq!(count(super::strict::BEHIND), behind, "an honest refresh leaves nothing behind");
    // The title writes block 1 through a view the runtime knows (its guard opens), and the refresh leaves that block out.
    // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(0x1234_5678) };
    super::strict::LEAVE_OUT_IN_TEST.with(|c| c.set(Some(g / PAGE + 1)));
    let _leave = Undo::new(|| super::strict::LEAVE_OUT_IN_TEST.with(|c| c.set(None)));
    let missed = count(super::strict::RETAKE_MISSED);
    refresh();
    assert!(count(super::strict::BEHIND) > behind, "the copy is behind the journal and the check says so");
    assert_eq!(count(super::strict::RETAKE_MISSED), missed, "(the asking did note the block: the retake check has nothing to say)");
    assert_ne!(&side[PAGE + 8..PAGE + 12], &0x1234_5678u32.to_le_bytes(), "and it is: the copy does not hold what the title wrote");
}

/// REVIEW76 S2.4 on the skip path: a span the lane (or a lever) left out whose blocks the journal says were written, by an asking at or
/// below the decision's, after the copy took them, is said with no bytes; the same span after a refresh is not.
#[test]
fn a_left_out_span_behind_the_journal_is_said_without_bytes() {
    use super::skipcheck::Skip;
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let _on = skipped_looks_on();
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    crate::watch::ask_once_end();
    // The title writes block 1; the next asking notes it; the lane leaves the span out, with no refresh.
    // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(0x77) };
    crate::frame::test_advance();
    // (The guards are asked as the lane's refresh asks them, and note the block; the refresh itself is not made.)
    let (bound, _) = crate::watch::writes(g, g + len, true).expect("guarded");
    assert!(crate::watch::journal_written(g / PAGE + 1) > 0 && crate::watch::journal_written(g / PAGE + 1) <= bound, "the journal has the block");
    let behind = count(super::strict::BEHIND);
    copy.look_skipped(g, g + len, Skip::Lane, bound);
    assert!(count(super::strict::BEHIND) > behind, "the span was left out with a block behind the journal");
    // The refresh takes it; the span is then not behind.
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    let bound = crate::watch::asked_so_far();
    let behind = count(super::strict::BEHIND);
    copy.look_skipped(g, g + len, Skip::Lane, bound);
    crate::watch::ask_once_end();
    assert_eq!(count(super::strict::BEHIND), behind, "after the refresh nothing is behind");
}

// CRASH56 (2026-12-01): the warn of a copy found behind the journal builds its `detail` field with a call that locked the copy's table
// (`copied`) which the caller held, and the title froze. Tests have no subscriber, so no field of an event is ever built in them: the
// tests above passed. These install one at WARN, which builds every field as the game's log does, and give the work a deadline.

/// A subscriber that takes the events at WARN and above and keeps each one's fields as text (`name=value | ...`).
struct Warns(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

struct Fields(String);

impl tracing::field::Visit for Fields {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0 += &format!("{}={} | ", field.name(), value);
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0 += &format!("{}={:?} | ", field.name(), value);
    }
}

impl tracing::Subscriber for Warns {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::WARN
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(fields.0);
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

/// Runs `work` on a thread of its own with a WARN subscriber installed, and returns the events it said. A work that does not end
/// within 30 s ends the test run with `DEADLOCK` on stderr (the thread it leaves is stuck on a lock it asked for twice, or on one nobody
/// releases): with the CRASH56 code, this is how both tests below end.
fn said_at_warn(work: impl FnOnce() + Send + 'static) -> Vec<String> {
    let said = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (done, wait) = std::sync::mpsc::channel();
    let sink = std::sync::Arc::clone(&said);
    std::thread::Builder::new()
        .name("warn-subscriber-test".into())
        .spawn(move || {
            tracing::subscriber::with_default(Warns(sink), work);
            let _ = done.send(());
        })
        .expect("a thread");
    match wait.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(()) => {}
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            // (Not a panic: the thread that is stuck holds what it holds, and the tests that come after it would wait for it as well: the
            // run would hang instead of failing. The process ends here, with the reason on its stderr.)
            // (Written to the process's stderr itself: `eprintln!` is captured by the test harness and lost when the process ends.)
            use std::io::Write;
            let _ = std::io::stderr().write_all(b"
DEADLOCK: a test's work did not end in 30 s with a subscriber at WARN (a log field asked for a lock its caller holds); ending the test run
");
            std::process::exit(101);
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("the work panicked (see above)"),
    }
    std::mem::take(&mut *said.lock().unwrap_or_else(|e| e.into_inner()))
}

/// What the warn of a block behind the journal must say, whatever path found it: the source, the block, and the detail with the stamp the
/// copy holds read from its table (`block 0x..: the copy holds it by asking Some(N), the journal says written by asking M, ...`).
fn assert_behind_said(said: &[String], source: &str, block: usize) {
    let all = said.join("\n");
    let line = said
        .iter()
        .find(|line| line.contains("behind the journal after its refresh"))
        .unwrap_or_else(|| panic!("the warn of a copy behind the journal was not said: {all}"));
    assert!(line.contains(&format!("source={source} | ")), "the source is named: {line}");
    assert!(line.contains(&format!("block={block:#x} | ")), "the block is named: {line}");
    assert!(
        line.contains(&format!("detail=block {block:#x}: the copy holds it by asking Some(")),
        "the detail has the stamp of the block: {line}"
    );
    assert!(line.contains(", the journal says written by asking "), "and the journal's number: {line}");
    assert!(!line.contains("unknown (the copy's table was in use)"), "the stamp was read from the table the caller holds: {line}");
}

/// CRASH56, the skip path: `behind_in_skipped` holds `copied` while the warn builds its detail.
#[test]
fn a_left_out_span_behind_the_journal_is_said_with_its_detail_and_does_not_deadlock() {
    use super::skipcheck::Skip;
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let side: &'static mut [u8] = vec![0u8; len].leak();
    let copy = std::sync::Arc::new(Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false));
    crate::frame::test_advance();
    crate::watch::ask_once(&[(g, g + len)]);
    copy.update(g, len);
    crate::watch::ask_once_end();
    // The title writes block 1; the next asking notes it; the lane leaves the span out, with no refresh.
    // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
    unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(0x77) };
    crate::frame::test_advance();
    let (bound, _) = crate::watch::writes(g, g + len, true).expect("guarded");
    let behind = count(super::strict::BEHIND);
    let said = said_at_warn({
        let copy = std::sync::Arc::clone(&copy);
        move || {
            let _on = skipped_looks_on();
            copy.look_skipped(g, g + len, Skip::Lane, bound);
        }
    });
    assert!(count(super::strict::BEHIND) > behind, "the span was left out with a block behind the journal");
    assert_behind_said(&said, "the dirty lane (VICTORY_DIRTY_LANE)", g / PAGE + 1);
}

/// CRASH56, the refresh path: `copy_stale` holds `copied` while `behind_the_journal` says the warn.
#[test]
fn a_refresh_that_skips_a_block_is_said_with_its_detail_and_does_not_deadlock() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, alias, _) = world(4);
    let len = 4 * PAGE;
    let side: &'static mut [u8] = vec![0u8; len].leak();
    let copy = std::sync::Arc::new(Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false));
    let behind = count(super::strict::BEHIND);
    let said = said_at_warn({
        let copy = std::sync::Arc::clone(&copy);
        move || {
            let _check = CheckOn::new();
            let refresh = || {
                crate::frame::test_advance();
                crate::watch::ask_once(&[(g, g + len)]);
                copy.update(g, len);
                crate::watch::ask_once_end();
            };
            refresh();
            refresh();
            // The title writes block 1 through a view the runtime knows, and the refresh leaves that block out.
            // SAFETY: a dword of the view; a store to a read-only block faults into the handler, which opens it.
            unsafe { ((alias + PAGE + 8) as *mut u32).write_volatile(0x1234_5678) };
            super::strict::LEAVE_OUT_IN_TEST.with(|c| c.set(Some(g / PAGE + 1)));
            let _leave = Undo::new(|| super::strict::LEAVE_OUT_IN_TEST.with(|c| c.set(None)));
            refresh();
        }
    });
    assert!(count(super::strict::BEHIND) > behind, "the copy is behind the journal and the check says so");
    assert_behind_said(&said, "the refresh", g / PAGE + 1);
}

/// The detail of a block does not wait for the table of the copy: a caller that holds it (or any other thread) gets "unknown" for the
/// stamp, at once.
#[test]
fn the_detail_of_a_block_does_not_wait_for_the_copys_table() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let (g, _, _) = world(2);
    let len = 2 * PAGE;
    let mut side = vec![0u8; len];
    let copy = Shadow::unbacked(g as u64, side.as_mut_ptr(), len as u64, false);
    let free = copy.stale_detail(g);
    assert!(free.contains("the copy holds it by asking ") && !free.contains("unknown"), "{free}");
    let table = copy.copied.lock().unwrap_or_else(|e| e.into_inner());
    let busy = copy.stale_detail(g);
    assert!(busy.contains("the copy holds it by asking unknown (the copy's table was in use),"), "{busy}");
    // What a caller that holds the table says: the stamp it reads from it.
    let held = copy.stale_detail_held(g, &format!("{:?}", table.first().copied()));
    assert!(held.contains(&format!("the copy holds it by asking {:?},", table.first().copied())), "{held}");
    drop(table);
}

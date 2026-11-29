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

/// A store through a view the runtime does not know is noted nowhere: the copy stays behind it under every asking, and the
/// look says so at the third, once.
#[test]
fn a_write_nothing_notes_is_still_said_at_the_third_asking() {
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
    assert_eq!(said, [0, 0, 1, 0, 0, 0], "said once, at the third asking");
}

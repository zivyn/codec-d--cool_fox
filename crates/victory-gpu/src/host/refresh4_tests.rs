//! `VICTORY_REFRESH_WHOLE` (`refresh4.rs`, `Shadow::widened`): a refresh takes the whole pages it touches, cut to the copy, and
//! never writes over what shaders of a flight write or what a landing owes. The 120-round stress tests of the refresh model run
//! again with the switch on in `refresh_tests` (`..._with_whole_pages`).

use super::refresh_tests::{ONE, PAGE, Random, WHOLE, memory, submission, title};
use crate::shadow::Shadow;
use std::sync::Arc;

/// One refresh as a submission makes it: its own asking, the copy's range, the asking's end. Returns the bytes copied.
fn refresh_one(copy: &Shadow, at: usize, len: usize) -> usize {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    crate::watch::ask_once(&[(at, at + len)]);
    let copied = copy.update(at, len);
    crate::watch::ask_once_end();
    copied
}

/// Title memory of the test's own, whose copies take whole pages when `whole`.
fn memory_of(len: usize, view: bool, whole: bool) -> usize {
    WHOLE.with(|w| w.set(whole));
    let at = title(len, view);
    WHOLE.with(|w| w.set(false));
    at
}

/// A refresh of a few bytes of a page the title wrote takes the whole page, so that the next refresh of other bytes of it copies
/// nothing until the title writes it again; without the switch the page stays changed and the next range that cuts it copies
/// it again (the page is never stamped, and no `ranged` record holds that range).
#[test]
fn a_partial_refresh_takes_the_whole_page_when_asked_to() {
    for view in [false, true] {
        let mut again = [0usize; 2];
        let mut carried = [0u8; 2];
        let mut switch_on = [false; 2];
        for (which, whole) in [false, true].into_iter().enumerate() {
            let region = memory_of(4 * PAGE, view, whole);
            // (The suite may run with the switch on for everything, `VICTORY_REFRESH_WHOLE=1`: then both copies take whole pages.)
            let whole = crate::refresh4::whole_on(region);
            switch_on[which] = whole;
            let data = memory(4 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, false);
            // SAFETY (all blocks): the test's own memory, written by this thread.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 4 * PAGE) };
            // (Taken whole, twice: the copy is known to be watched, and every page is stamped.)
            refresh_one(&copy, region, 4 * PAGE);
            refresh_one(&copy, region, 4 * PAGE);
            let (a, b) = (region + PAGE + 100, region + PAGE + 30_000);
            unsafe {
                (a as *mut u8).write_volatile(7);
                (b as *mut u8).write_volatile(9);
            }
            assert!(
                refresh_one(&copy, a - 36, 16) > 0,
                "view {view}, whole {whole}: the written page is copied"
            );
            carried[which] = unsafe { data.add(b - region).read_volatile() };
            // The other end of the page, a different range: copied again, or nothing.
            again[which] = refresh_one(&copy, b - 4, 16);
            if whole {
                // And as often as it is asked, nothing, once the page is taken.
                assert_eq!(refresh_one(&copy, a - 36, 16), 0, "view {view}: nor again");
                assert_eq!(refresh_one(&copy, b - 4, 16), 0, "view {view}: nor again");
            }
            // Written again: with whole pages it is copied again, by whichever range reaches it.
            unsafe { (b as *mut u8).write_volatile(11) };
            let copied = refresh_one(&copy, a - 36, 16);
            if whole {
                assert_eq!(unsafe { data.add(a - region).read_volatile() }, 7);
                assert!(copied > 0, "view {view}: written again");
                assert_eq!(
                    unsafe { data.add(b - region).read_volatile() },
                    11,
                    "view {view}: the page was taken whole"
                );
            }
        }
        assert!(
            switch_on[1],
            "the copy of the forced memory takes whole pages"
        );
        assert_eq!(
            carried[1], 9,
            "view {view}: the bytes of the page the range did not name came with it"
        );
        if switch_on[0] {
            continue;
        }
        assert_eq!(
            carried[0], 1,
            "view {view}: and without the switch they did not"
        );
        assert!(
            again[0] > 0,
            "view {view}: a page left changed is copied again by the next range that cuts it"
        );
        assert_eq!(again[1], 0, "view {view}: a page taken whole is not");
    }
}

/// A widened refresh stops short of the range shaders of a flight are writing: the bytes the copy holds there (the GPU's, that
/// title memory does not hold yet) are not overwritten, and the bytes of the page around it are taken.
#[test]
fn a_widened_refresh_stops_short_of_what_shaders_are_writing() {
    for view in [false, true] {
        let region = memory_of(3 * PAGE, view, true);
        let data = memory(3 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (3 * PAGE) as u64, false);
        // SAFETY (all blocks): the test's own memory.
        unsafe { std::ptr::write_bytes(region as *mut u8, 1, 3 * PAGE) };
        refresh_one(&copy, region, 3 * PAGE);
        refresh_one(&copy, region, 3 * PAGE);
        // A flight's shaders write the page's last 64 bytes and the first 64 bytes of the next; what they wrote is in the copy,
        // not in title memory.
        let (a, b) = (region + PAGE - 64, region + PAGE + 64);
        copy.writing(a, b - a);
        unsafe {
            data.add(PAGE - 8).write_volatile(0xee);
            data.add(PAGE + 8).write_volatile(0xdd);
            ((region + 100) as *mut u8).write_volatile(7);
            ((region + PAGE - 100) as *mut u8).write_volatile(5);
            ((region + PAGE + 3000) as *mut u8).write_volatile(3);
        }
        // A refresh of a few bytes far from them.
        refresh_one(&copy, region + 64, 16);
        let at = |i: usize| unsafe { data.add(i).read_volatile() };
        assert_eq!(
            at(100),
            7,
            "view {view}: the page's bytes before the shaders' range came with it"
        );
        assert_eq!(at(PAGE - 100), 5, "view {view}: up to it");
        assert_eq!(
            at(PAGE - 8),
            0xee,
            "view {view}: the GPU's bytes are not overwritten"
        );
        assert_eq!(
            at(PAGE + 8),
            0xdd,
            "view {view}: nor those of the next page"
        );
        // A refresh that reaches the next page: its bytes after the range.
        refresh_one(&copy, region + PAGE + 1000, 16);
        assert_eq!(
            at(PAGE + 3000),
            3,
            "view {view}: the page after the range, taken"
        );
        assert_eq!(
            at(PAGE + 8),
            0xdd,
            "view {view}: the range is still the GPU's"
        );
        copy.copy_back_done(&[(a, b)]);
    }
}

/// Whatever is written where, and wherever the copies (of both kinds of memory, over one another, cut mid-page or not) are
/// refreshed, with the refreshes taking whole pages: a refreshed range holds what title memory holds, and so does every byte of
/// the pages it touches that the copy holds, once the copy is known to be write-watched (the widened refresh took them).
#[test]
fn widened_refreshes_hold_title_memory_over_the_pages_they_touch() {
    let mut random = Random(0x0BAD_C0DE_1357_9BDF);
    const LEN: usize = 24 * PAGE;
    let regions = [memory_of(LEN, false, true), memory_of(LEN, true, true)];
    let mut copies = Vec::new();
    for &region in &regions {
        for (from, to) in [
            (0, LEN),
            (100, LEN - 5000),
            (3 * PAGE + 777, 9 * PAGE + 10),
            (8 * PAGE, 8 * PAGE + 300),
            (PAGE, 20 * PAGE),
        ] {
            let data = memory(to - from);
            copies.push((
                Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false),
                data,
            ));
        }
    }
    // Per copy: refreshed at least once (so that it is known to be write-watched, and its refreshes are widened).
    let mut known = vec![false; copies.len()];
    let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
    let (mut widened_checked, mut rounds_with) = (0usize, 0usize);
    for round in 0..600 {
        for _ in 0..random.below(4) {
            let at = regions[random.below(2)] + random.below(LEN - 64);
            let n = 1 + random.below(60);
            if random.below(3) == 0 {
                // What shaders wrote.
                let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                let now: Vec<u8> = was
                    .iter()
                    .map(|b| {
                        if random.below(2) == 0 {
                            *b
                        } else {
                            random.below(256) as u8
                        }
                    })
                    .collect();
                Shadow::put(at, &was, &now);
                continue;
            }
            for i in 0..n {
                unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
            }
        }
        let mut ranges: Vec<(usize, Arc<Shadow>, usize, usize)> = Vec::new();
        for (i, (shadow, _)) in copies.iter().enumerate() {
            if random.below(3) == 0 {
                continue;
            }
            let (start, len) = shadow.span();
            let (start, len) = (start as usize, len as usize);
            let from = if random.below(2) == 0 {
                0
            } else {
                random.below(len)
            };
            let n = if random.below(2) == 0 {
                len - from
            } else {
                1 + random.below((len - from).min(3 * PAGE))
            };
            ranges.push((i, shadow.clone(), start + from, n));
        }
        if ranges.is_empty() {
            continue;
        }
        let was_known = known.clone();
        let asked: Vec<_> = ranges.iter().map(|r| (r.1.clone(), r.2, r.3)).collect();
        submission(&asked, 1 + random.below(3));
        rounds_with += 1;
        for (i, shadow, at, n) in &ranges {
            known[*i] = true;
            let data = copies[*i].1;
            let (start, len) = shadow.span();
            let (start, end) = (start as usize, (start + len) as usize);
            let same = |a: usize, b: usize| unsafe {
                std::slice::from_raw_parts(a as *const u8, b - a)
                    == std::slice::from_raw_parts(data.add(a - start), b - a)
            };
            assert!(
                same(*at, at + n),
                "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}",
                byte(*at)
            );
            if was_known[*i] {
                // The pages the range touches, cut to the copy: the refresh took them whole.
                let (low, high) = (
                    (at / PAGE * PAGE).max(start),
                    ((at + n).div_ceil(PAGE) * PAGE).min(end),
                );
                assert!(
                    same(low, high),
                    "round {round}: the pages of {at:#x}+{n:#x} ({low:#x}..{high:#x}) of a copy at {start:#x}"
                );
                widened_checked += 1;
            }
        }
    }
    assert!(
        widened_checked > 100 && rounds_with > 100,
        "{widened_checked} widened refreshes checked in {rounds_with} rounds"
    );
}

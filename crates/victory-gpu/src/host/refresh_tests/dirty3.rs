//! DIRTY3: the look at the copies the lane left out whole (`VICTORY_DIRTY_LANE=3` with `VICTORY_REFRESH_CHECK=1`,
//! `dirtylane::check_left_out`) says a copy is stale only for a write the decision should have held.
//!
//! The pilot's PLAN2-C2'' put the lane back to the shadow for one copy of 64 KiB in about 23,000 refreshes looked at: the check
//! asked the journal as it stood AFTER the flush, with every asking made meanwhile (by the prefetch, the asking beside the planning,
//! another submission's), and called the copy stale for a write the title made after the decision, which the next submission's
//! asking finds and takes (as the walk takes it). The look now counts only what an asking up to the decision's own
//! (`watch::asking_bound`, read before the drain) found written, and not what was noted before the copy's ledger existed.
//!
//! - the write found by a later asking is not stale (counted apart), and the look as it was calls the same copy stale;
//! - a write found at or below the bound that the copy does not hold is stale (the negative control: the look still looks);
//! - a copy made again where a dropped one stood is decided on its own bits;
//! - the same with the title writing and other threads asking while the flushes run.

use super::super::Step;
use super::super::onepass::Pass;
use super::{Batch, Carded, ONE, PAGE, Random, title};
use crate::dirtylane::{self, Why};
use crate::shadow::skipcheck;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// What a test of this module sets for its thread, undone whichever way it ends: the driven page mode, the flush done on this
/// thread, the lane deciding by copy number (never audited), the checks on.
struct Setting;

impl Setting {
    fn new() -> Setting {
        dirtylane::force_acting(Some(0));
        dirtylane::force_stage3();
        crate::pagedrive::force_mode(Some(2));
        crate::refresh1::force_inline(Some(u64::MAX));
        skipcheck::force(Some(true));
        Setting
    }
}

impl Drop for Setting {
    fn drop(&mut self) {
        skipcheck::force(None);
        crate::pagedrive::force_mode(None);
        crate::refresh1::force_inline(None);
        dirtylane::force_acting(None);
    }
}

fn write(at: usize, value: u32) {
    // SAFETY: a dword of the test's own memory.
    unsafe { (at as *mut u32).write_volatile(value) };
}

/// A copy of private write-watched memory taken whole until its record says nothing is to be taken (no asking stands when it
/// returns).
fn settled(region: usize, len: usize) -> Carded {
    let c = Carded::new(region, len, 3);
    let slot = c.shadow.dirty_slot();
    // (The first looks at fresh write-watched memory find its pages written: the kernel zeroed them.)
    for round in 0..8 {
        crate::watch::ask_once(&[(region, region + len)]);
        crate::pagedrive::drain();
        if dirtylane::decide_covered(slot, region + 100, region + len - 100) == Why::Skip {
            crate::watch::ask_once_end();
            return c;
        }
        Batch::default().front_go(
            vec![(c.shadow.clone(), region, region + len)],
            Vec::new(),
            None,
            false,
        );
        crate::watch::ask_once_end();
        assert!(round < 7, "the record never said nothing is to be taken");
    }
    unreachable!()
}

/// The front flush of a submission that refreshes `[from, to)` of the copy, as the pass over its steps makes it (with the asking
/// standing); whether the lane left the copy out whole. The look at the copies left out is made by the flush (`REFRESH_CHECK`).
fn left_out_whole(c: &Carded, from: usize, to: usize) -> bool {
    let steps = vec![Step::Refresh(c.shadow.clone(), from, to - from)];
    let mut pass = Pass::default();
    pass.add(&[steps]);
    Batch::default().refresh_front_pass(&mut pass, &[]);
    pass.skipped
        .iter()
        .any(|&(n, ..)| Arc::ptr_eq(&pass.copies[n as usize], &c.shadow))
}

/// A write that an asking made after the decision finds is for the next submission: not stale. The look as it was, which asked the
/// journal as it stands, called the copy stale.
#[test]
fn a_write_found_by_an_asking_after_the_decision_is_not_a_stale_copy_left_out() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new();
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let (id, slot) = (c.shadow.ledger().id(), c.shadow.dirty_slot());
    let (from, to) = (region + 100, region + LEN - 100);
    crate::watch::ask_once(&[(region, region + LEN)]);
    // The decision is made as of this asking: the bound first, then the drain.
    let bound = crate::watch::asking_bound();
    crate::pagedrive::drain();
    assert_eq!(
        dirtylane::decide_covered(slot, from, to),
        Why::Skip,
        "the copy is clean and covered"
    );
    // The title writes a dword of the fourth page, and another thread's asking finds it.
    write(region + 3 * PAGE + 8, 0xABCD);
    let later = crate::watch::ask_standing(&[(region, region + LEN)], None);
    let (looked, stale) = c.shadow.stale_in(from, to).expect("the asking stands");
    assert!(
        looked > 0 && stale > 0,
        "the look as it was calls the copy stale for a write found after the decision ({looked} looked at, {stale} stale)"
    );
    let found = c
        .shadow
        .stale_by(from, to, bound)
        .expect("the asking stands");
    assert_eq!((found.stale(), found.newer), (0, 1), "{found:?}");
    let copies = vec![c.shadow.clone()];
    let refs = [(0u32, from, to)];
    let before = dirtylane::left_out_looks();
    dirtylane::check_left_out(&copies, &refs, bound);
    let after = dirtylane::left_out_looks();
    assert_eq!(after.0, before.0 + 1, "the refresh was looked at");
    assert_eq!(
        after.1, before.1,
        "a write found after the decision is not stale"
    );
    assert_eq!(after.2, before.2 + 1, "it is counted apart");
    assert!(!dirtylane::missed_ids().contains(&id));
    assert!(
        dirtylane::acting(),
        "the lane was not put back to the shadow"
    );
    crate::watch::end_standing(later);
    crate::watch::ask_once_end();
}

/// The negative control: a write found at or below the bound, in a page the copy does not hold, is stale (the look still looks),
/// and puts the lane back to the shadow.
#[test]
fn a_write_found_before_the_decision_that_the_copy_does_not_hold_is_stale() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new();
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let id = c.shadow.ledger().id();
    let (from, to) = (region + 100, region + LEN - 100);
    crate::watch::ask_once(&[(region, region + LEN)]);
    write(region + 5 * PAGE + 8, 0xABCD);
    let found_by = crate::watch::ask_standing(&[(region, region + LEN)], None);
    let bound = crate::watch::asking_bound();
    let found = c
        .shadow
        .stale_by(from, to, bound)
        .expect("the asking stands");
    assert_eq!((found.stale(), found.newer), (1, 0), "{found:?}");
    assert_eq!(found.written + found.landed, 1, "{found:?}");
    let copies = vec![c.shadow.clone()];
    let refs = [(0u32, from, to)];
    let before = dirtylane::left_out_looks();
    dirtylane::check_left_out(&copies, &refs, bound);
    let after = dirtylane::left_out_looks();
    assert_eq!(
        after.1,
        before.1 + 1,
        "a write the decision should have held is stale"
    );
    assert!(dirtylane::missed_ids().contains(&id));
    assert!(!dirtylane::acting(), "the lane is back to the shadow");
    crate::watch::end_standing(found_by);
    crate::watch::ask_once_end();
}

/// A copy made again where a dropped one stood has its own record and its own ledger: it is not left out until its own bits say
/// so, and then the look finds it clean.
#[test]
fn a_copy_made_again_where_a_dropped_one_stood_is_decided_on_its_own_bits() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new();
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let (from, to) = (region + 100, region + LEN - 100);
    let first = settled(region, LEN);
    let first_id = first.shadow.ledger().id();
    crate::watch::ask_once(&[(region, region + LEN)]);
    assert!(
        left_out_whole(&first, from, to),
        "a clean, covered copy is left out whole"
    );
    crate::watch::ask_once_end();
    drop(first);
    let again = Carded::new(region, LEN, 3);
    let again_id = again.shadow.ledger().id();
    assert_ne!(again_id, first_id, "a copy made again is another copy");
    assert_ne!(
        dirtylane::flags(again.shadow.dirty_slot()) & dirtylane::UNWATCHED,
        0,
        "it is not known to be watched until it was taken"
    );
    crate::watch::ask_once(&[(region, region + LEN)]);
    assert!(
        !left_out_whole(&again, from, to),
        "a copy never taken is kept"
    );
    crate::watch::ask_once_end();
    drop(again);
    let third = settled(region, LEN);
    let before = dirtylane::left_out_looks();
    crate::watch::ask_once(&[(region, region + LEN)]);
    assert!(left_out_whole(&third, from, to));
    crate::watch::ask_once_end();
    let after = dirtylane::left_out_looks();
    assert!(after.0 > before.0, "the refresh was looked at");
    assert_eq!(after.1, before.1, "and found clean");
    let missed = dirtylane::missed_ids();
    assert!(
        !missed.contains(&first_id)
            && !missed.contains(&again_id)
            && !missed.contains(&third.shadow.ledger().id())
    );
}

/// The window itself, deterministic: the title writes a dword of the copy and an asking finds it between the front flush and the
/// look (what `AFTER_FRONT_FLUSH` runs). The lane left the copy out rightly (clean as of its asking); the look must not call it stale.
#[test]
fn a_write_found_between_the_flush_and_the_look_is_not_a_stale_copy_left_out() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new();
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let id = c.shadow.ledger().id();
    let (from, to) = (region + 100, region + LEN - 100);
    let before = dirtylane::left_out_looks();
    super::super::batches::AFTER_FRONT_FLUSH.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            write(region + 4 * PAGE + 8, 0x1234);
            let standing = crate::watch::ask_standing(&[(region, region + LEN)], None);
            crate::watch::end_standing(standing);
        }));
    });
    crate::watch::ask_once(&[(region, region + LEN)]);
    let left_out = left_out_whole(&c, from, to);
    crate::watch::ask_once_end();
    super::super::batches::AFTER_FRONT_FLUSH.with(|hook| *hook.borrow_mut() = None);
    let after = dirtylane::left_out_looks();
    assert!(left_out, "the lane left the clean copy out");
    assert_eq!(after.0, before.0 + 1, "the refresh was looked at");
    assert_eq!(after.1, before.1, "a write found after the decision is not stale");
    assert_eq!(after.2, before.2 + 1, "it is counted apart");
    assert!(!dirtylane::missed_ids().contains(&id));
    assert!(dirtylane::acting(), "the lane was not put back to the shadow");
}

/// The title writes dwords of the copy while other threads ask about it (the prefetch's and the asking beside the planning's
/// stand for them) and the flushes of the lane, which leaves the copy out whenever it is clean, run one after the other: no
/// look at the copies left out calls the copy stale, and the lane leaves it out.
#[test]
fn copies_left_out_while_the_title_writes_and_other_threads_ask_are_not_called_stale() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new();
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let id = c.shadow.ledger().id();
    let (from, to) = (region + 100, region + LEN - 100);
    let (left_before, _) = dirtylane::stage3_totals();
    let before = dirtylane::left_out_looks();
    let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(600, |n: usize| n * 5);
    let stop = AtomicBool::new(false);
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    std::thread::scope(|s| {
        let stop = &stop;
        // The title: a dword of a page, now and then.
        s.spawn(move || {
            let mut random = Random(0x5EED_0000_0000_0001);
            let mut value = 0u32;
            while !stop.load(Ordering::Relaxed) {
                value += 1;
                write(region + random.below(LEN / 4) * 4, value);
                std::thread::sleep(std::time::Duration::from_micros(300));
            }
        });
        // Another thread's askings, which find what the title wrote and note it with numbers above the flush's.
        s.spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let standing = crate::watch::ask_standing(&[(region, region + LEN)], None);
                crate::watch::end_standing(standing);
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        });
        let _stop = Stop(stop);
        for _ in 0..rounds {
            crate::watch::ask_once(&[(region, region + LEN)]);
            left_out_whole(&c, from, to);
            crate::watch::ask_once_end();
        }
    });
    let after = dirtylane::left_out_looks();
    let (left, _) = dirtylane::stage3_totals();
    eprintln!(
        "dirty3: {rounds} flushes, the copy left out in {}, {} looks, {} found a write by a later asking, {} stale",
        left - left_before,
        after.0 - before.0,
        after.2 - before.2,
        after.1 - before.1
    );
    assert!(
        left > left_before,
        "the lane never left the copy out: the test proves nothing"
    );
    assert!(
        after.0 > before.0,
        "the look never looked at a refresh of the copy"
    );
    assert_eq!(after.1, before.1, "a copy left out was called stale");
    assert!(!dirtylane::missed_ids().contains(&id));
    assert!(dirtylane::acting(), "the lane was put back to the shadow");
}

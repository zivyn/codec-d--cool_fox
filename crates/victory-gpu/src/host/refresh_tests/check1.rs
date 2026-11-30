//! CHECK1: the oracles of `VICTORY_REFRESH_CHECK=1` for what the levers of the refresh path leave out
//! (`crate::shadow::skipcheck`), each with a negative control: a lever made wrong on purpose is found, and a lever that is
//! right is not.
//!
//! - S2-1: the journal's look at the front flush's skips no longer needs `VICTORY_REFRESH_NARROW`.
//! - S2-2: a span the lane or the prune leaves out of the front flush is compared by bytes with title memory (256 bytes of each
//!   64 KiB block, under the asking that stands); a block that differs under three askings in a row, with no write of the title's
//!   after the asking, is stale, counted by the lever that left it out.
//! - S2-3: a range `VICTORY_UNDER_GATE` leaves alone under flights' writes is asked of the journal, which does not share the
//!   ledger's facts; if a page of it was written after the copy took it the merge runs anyway, and it is counted.
//!
//! The lane's wrong skip is a record that lost its bit (as the lane's own tests make one: `dirtylane::clear`); the prune's and the
//! gate's are made by the hooks of the tests (`skipcheck::force_broken`, `force_broken_gate`): there is no ledger hole to make
//! with the title's own writes, which the asking always finds.

use super::super::Step;
use super::super::onepass::Pass;
use super::{Batch, Carded, ONE, PAGE, front_by_pass, title};
use crate::dirtylane::{self, Why};
use crate::shadow::skipcheck::{self, Skip};
use crate::shadow::{Locks, Merged, Shadow};
use std::sync::Arc;

/// What a test of this module sets for its thread, undone whichever way it ends.
struct Setting;

impl Setting {
    /// The driven page mode, the flush done on this thread, the checks on; the lane acts if `lane` (with the audit every `every`th
    /// flush, 0: never), by copy number if `stage3`.
    fn new(lane: Option<u64>, stage3: bool) -> Setting {
        crate::pagedrive::force_mode(Some(2));
        crate::refresh1::force_inline(Some(u64::MAX));
        if let Some(every) = lane {
            dirtylane::force_acting(Some(every));
            if stage3 {
                dirtylane::force_stage3();
            }
        }
        Setting
    }
}

impl Drop for Setting {
    fn drop(&mut self) {
        skipcheck::force(None);
        skipcheck::force_broken(None);
        crate::pagedrive::force_mode(None);
        crate::refresh1::force_inline(None);
        crate::refresh3::force(None, false);
        crate::shadow::under_gate_for_test(None);
        dirtylane::force_acting(None);
    }
}

fn bytes(at: usize, len: usize) -> &'static [u8] {
    // SAFETY: the test's own memory, written by nobody while this is looked at.
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }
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

/// One submission whose front flush refreshes `[from, to)` of `shadow`, by address, with the asking over `[region, region + len)`.
fn front(shadow: &Arc<Shadow>, region: usize, len: usize, from: usize, to: usize) {
    crate::watch::ask_once(&[(region, region + len)]);
    crate::pagedrive::drain();
    Batch::default().front_go(vec![(shadow.clone(), from, to)], Vec::new(), None, false);
    crate::watch::ask_once_end();
}

/// The same as the pass over the steps makes it (`VICTORY_ONE_PASS`): the copy is refreshed over `[from, to)` and given to shaders
/// (so the lane keeps it whole and decides its span by span).
fn front_given(shadow: &Arc<Shadow>, region: usize, len: usize, from: usize, to: usize) {
    crate::watch::ask_once(&[(region, region + len)]);
    crate::pagedrive::drain();
    let steps = vec![
        Step::Refresh(shadow.clone(), from, to - from),
        Step::GpuWrite(shadow.clone(), from, 100),
    ];
    let mut pass = Pass::default();
    pass.add(&[steps]);
    Batch::default().refresh_front_pass(&mut pass, &[]);
    crate::watch::ask_once_end();
}

/// A lane that is right leaves out spans that hold title memory: looked at, none stale.
#[test]
fn a_span_the_lane_leaves_out_rightly_is_looked_at_and_none_is_stale() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new(Some(0), false);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    skipcheck::force(Some(true));
    let before = skipcheck::totals(Skip::Lane);
    for _ in 0..5 {
        front(&c.shadow, region, LEN, region + 100, region + LEN - 100);
    }
    let after = skipcheck::totals(Skip::Lane);
    assert!(
        after[1] > before[1],
        "no block of a span the lane left out was looked at: {before:?} {after:?}"
    );
    assert_eq!(
        after[2], before[2],
        "a block of a span the lane left out differs from title memory: {before:?} {after:?}"
    );
    assert_eq!(
        after[3], before[3],
        "a span the lane left out is stale: {before:?} {after:?}"
    );
}

/// The negative control of the lane's: a record that lost its bit says clean for a page the title wrote; the lane leaves the span
/// out, and the bytes say stale at the third asking.
#[test]
fn a_span_the_lane_leaves_out_wrongly_is_found_stale_by_the_bytes() {
    for by_number in [false, true] {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let _setting = Setting::new(Some(0), by_number);
        const LEN: usize = 8 * PAGE;
        let region = title(LEN, false);
        let c = settled(region, LEN);
        let slot = c.shadow.dirty_slot();
        skipcheck::force(Some(true));
        let before = skipcheck::totals(Skip::Lane);
        // The title writes a dword; the next submission's asking finds it and the ledger holds the page; the record's bit is lost.
        write(region + 3 * PAGE + 8, 0x7171);
        for round in 0..4 {
            crate::watch::ask_once(&[(region, region + LEN)]);
            crate::pagedrive::drain();
            if round == 0 {
                assert_eq!(dirtylane::decide(slot, region, region + LEN), Why::Dirty);
                dirtylane::clear(slot, dirtylane::DIRTY);
            }
            crate::watch::ask_once_end();
            if by_number {
                front_given(&c.shadow, region, LEN, region + 100, region + LEN - 100);
            } else {
                front(&c.shadow, region, LEN, region + 100, region + LEN - 100);
            }
        }
        let after = skipcheck::totals(Skip::Lane);
        assert!(
            bytes(c.data, LEN) != bytes(region, LEN),
            "by number {by_number}: the lane did leave the span out and the copy lacks the title's write"
        );
        assert!(
            after[2] > before[2],
            "by number {by_number}: no block differed: {before:?} {after:?}"
        );
        assert!(
            after[3] > before[3],
            "by number {by_number}: the span the lane left out was not found stale: {before:?} {after:?}"
        );
    }
}

/// The negative control of the prune's: every span is said to hold nothing new (the walk's own prune, and with the switches of
/// `VICTORY_REFRESH_PRUNE` the prune of that module); the copy never took what the title wrote.
#[test]
fn a_span_the_prune_leaves_out_wrongly_is_found_stale_by_the_bytes() {
    for (lever, prune) in [(Skip::Walk, false), (Skip::Prune, true)] {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let _setting = Setting::new(None, false);
        const LEN: usize = 8 * PAGE;
        let region = title(LEN, false);
        let c = Carded::new(region, LEN, 3);
        if prune {
            crate::refresh3::force(Some(2), true);
        }
        write(region + 2 * PAGE + 8, 0x5252);
        skipcheck::force(Some(true));
        // (A prune that is right takes the copy whole: nothing is left out, nothing looked at.)
        let right = skipcheck::totals(lever);
        front(&c.shadow, region, LEN, region, region + LEN);
        assert_eq!(
            skipcheck::totals(lever),
            right,
            "{lever:?}: a copy never taken was left out"
        );
        assert!(
            bytes(c.data, LEN) == bytes(region, LEN),
            "{lever:?}: the refresh took the copy"
        );
        // A prune that is wrong, on a copy that never took what the title wrote.
        let other = Carded::new(region, LEN, 3);
        skipcheck::force_broken(Some(lever));
        let before = skipcheck::totals(lever);
        for _ in 0..4 {
            front(&other.shadow, region, LEN, region, region + LEN);
        }
        let after = skipcheck::totals(lever);
        assert!(
            after[1] > before[1],
            "{lever:?}: no block looked at: {before:?} {after:?}"
        );
        assert!(
            after[3] > before[3],
            "{lever:?}: the span the prune left out was not found stale: {before:?} {after:?}"
        );
        assert!(
            bytes(other.data, LEN) != bytes(region, LEN),
            "{lever:?}: the wrong prune left the copy as it was"
        );
    }
}

/// The prune of a front flush made from the pass (more than 256 spans: the copies' notes are asked before the copies are held):
/// the same negative control.
#[test]
fn a_span_the_prune_of_the_pass_leaves_out_wrongly_is_found_stale_by_the_bytes() {
    for (lever, prune) in [(Skip::Walk, false), (Skip::Prune, true)] {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let _setting = Setting::new(None, false);
        const COPIES: usize = 260;
        let region = title(COPIES * PAGE, false);
        if prune {
            crate::refresh3::force(Some(2), true);
        }
        let copies: Vec<_> = (0..COPIES)
            .map(|i| {
                write(region + i * PAGE + 8, 0x4000 + i as u32);
                Carded::new(region + i * PAGE, PAGE, 3)
            })
            .collect();
        let refs: Vec<_> = copies
            .iter()
            .map(|c| (c.shadow.clone(), c.start, c.len))
            .collect();
        skipcheck::force(Some(true));
        skipcheck::force_broken(Some(lever));
        let before = skipcheck::totals(lever);
        for _ in 0..4 {
            crate::watch::ask_once(&[(region, region + COPIES * PAGE)]);
            crate::pagedrive::drain();
            front_by_pass(&mut Batch::default(), &refs, None);
            crate::watch::ask_once_end();
        }
        let after = skipcheck::totals(lever);
        assert!(
            after[0] >= before[0] + COPIES as u64,
            "{lever:?}: the spans were not all looked at: {before:?} {after:?}"
        );
        assert!(
            after[3] >= before[3] + COPIES as u64,
            "{lever:?}: the spans the prune left out were not found stale: {before:?} {after:?}"
        );
    }
}

/// The negative control of the gate's, and the gate that is right: a range that holds a page the title wrote since the copy took
/// it is not left alone, whatever the gate says; the copy holds the title's word after the merge; and a gate that is right is
/// asked of the journal and found right.
#[test]
fn a_range_the_gate_leaves_alone_wrongly_is_found_stale_by_the_journal_and_merged_anyway() {
    const LEN: usize = 8 * PAGE;
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new(None, false);
    crate::shadow::under_gate_for_test(Some(true));
    let region = title(LEN, false);
    let c = Carded::new(region, LEN, 0);
    let asked = [(c.start, c.start + c.len)];
    // As a submission does: asked once, the copy taken whole, then its shaders are given all of it.
    crate::watch::ask_once(&asked);
    c.shadow.update(c.start, c.len);
    c.shadow.writing(c.start, c.len);
    crate::watch::ask_once_end();
    let at = 3 * PAGE + 64;
    let word = || u32::from_le_bytes(bytes(c.data + at, 4).try_into().unwrap());
    let merge = || {
        let mut runs = usize::MAX;
        crate::watch::ask_once(&asked);
        let found = c
            .shadow
            .merge_under_writes_with(c.start, c.len, &mut runs, Locks::Wait);
        crate::watch::ask_once_end();
        assert_eq!(found, Merged::Done);
    };
    // (The first look at fresh memory finds every page written: one look takes them in.)
    skipcheck::force(Some(false));
    merge();
    let _ = crate::shadow::under_gated();
    // The gate that is right: rounds in which the title wrote nothing and rounds in which it wrote a dword.
    skipcheck::force(Some(true));
    let right = skipcheck::gate_totals();
    let mut last = 0u32;
    for round in 0..6u32 {
        if round % 2 == 1 {
            last = 0x7000 + round;
            write(c.start + at, last);
        }
        merge();
        assert_eq!(
            word(),
            last,
            "round {round}: the copy holds the title's last word"
        );
    }
    let still_right = skipcheck::gate_totals();
    assert_eq!(
        still_right[1], right[1],
        "a gate that is right was found wrong: {right:?} {still_right:?}"
    );
    if crate::watch::light() {
        assert!(
            still_right[0] > right[0],
            "no range the gate left alone was asked of the journal: {right:?} {still_right:?}"
        );
    }
    // The wrong gate: it says every range is quiet. Without the check the merge is left out and the copy is stale ...
    skipcheck::force_broken_gate(true);
    skipcheck::force(Some(false));
    write(c.start + at, 0x7777);
    merge();
    assert_ne!(
        word(),
        0x7777,
        "the wrong gate did not leave the merge out: the test proves nothing"
    );
    // ... with it the journal says a page was written after the copy took it, and the merge runs.
    skipcheck::force(Some(true));
    let before = skipcheck::gate_totals();
    merge();
    let after = skipcheck::gate_totals();
    assert!(
        after[1] > before[1],
        "the range the gate left alone wrongly was not found: {before:?} {after:?}"
    );
    assert_eq!(
        word(),
        0x7777,
        "the merge ran anyway and put the title's word in"
    );
    skipcheck::force_broken_gate(false);
}

/// S2-1: the journal's look at the front flush no longer needs the narrowing, and finds a copy that holds a page the title wrote
/// since it took it, in the ranges the steps refer to.
#[test]
fn the_look_at_the_front_flush_does_not_need_the_narrowing() {
    use super::super::ByCopy;
    use super::super::batches::{check_front, front_checking};
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new(None, false);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    skipcheck::force(Some(true));
    assert!(
        front_checking(),
        "the check of the front flush stands whenever REFRESH_CHECK is on"
    );
    let key = Arc::as_ptr(&c.shadow) as usize;
    let mut copies = ByCopy::default();
    copies.insert(key, c.shadow.clone());
    let (from, to) = (region + PAGE, region + 5 * PAGE);
    let stale = || super::super::REFRESH_SIZE[8].load(std::sync::atomic::Ordering::Relaxed);
    // Nothing was written: nothing is stale.
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    let before = stale();
    check_front(&copies, &[(key, from, to)], &[(key, region, region + LEN)]);
    assert_eq!(
        stale(),
        before,
        "a copy that holds what the title holds is stale"
    );
    crate::watch::ask_once_end();
    // The title writes a page of it and the copy is not refreshed (a span a lever left out): the look finds it.
    write(region + 3 * PAGE + 8, 0x1234);
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    let before = stale();
    check_front(&copies, &[(key, from, to)], &[(key, region, region + LEN)]);
    assert!(
        stale() > before,
        "the look did not find the page the title wrote"
    );
    crate::watch::ask_once_end();
}

/// WARN1: bytes of the copy that are not title memory's with nothing noted (what a landing's merge, a write of a view nobody knows
/// or a hot block of the title's leaves: the 67 WARNs a run of the pilot's, on a dozen copies, with the levers off as well as on).
/// The journal says the copy is current, so a refresh without the lever would take nothing there either: the lever is not the
/// one called stale. It is counted apart, and said in an INFO.
#[test]
fn bytes_that_differ_with_the_journal_saying_the_copy_current_are_not_the_levers_fault() {
    for by_number in [false, true] {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let _setting = Setting::new(Some(0), by_number);
        const LEN: usize = 8 * PAGE;
        let region = title(LEN, false);
        let c = settled(region, LEN);
        skipcheck::force(Some(true));
        let before = skipcheck::totals(Skip::Lane);
        write(c.data + 3 * PAGE + 8, 0x1357);
        for _ in 0..5 {
            if by_number {
                front_given(&c.shadow, region, LEN, region + 100, region + LEN - 100);
            } else {
                front(&c.shadow, region, LEN, region + 100, region + LEN - 100);
            }
        }
        let after = skipcheck::totals(Skip::Lane);
        assert!(
            bytes(c.data, LEN) != bytes(region, LEN),
            "by number {by_number}: the lane left the span out and the copy still differs"
        );
        assert!(
            after[2] > before[2],
            "by number {by_number}: the block did not differ: {before:?} {after:?}"
        );
        assert_eq!(
            after[3], before[3],
            "by number {by_number}: the lane was called stale for a difference the journal does not back: {before:?} {after:?}"
        );
        assert_eq!(
            after[5],
            before[5] + 1,
            "by number {by_number}: counted apart once, at the third asking: {before:?} {after:?}"
        );
    }
}

/// The rule of the look as of the decision: a page the title wrote after the copy took it is stale for the decisions made at
/// or after the asking that found it, and not for one made before (the write is the next submission's); a copy that took it
/// again is current.
#[test]
fn the_journals_rule_at_the_decision_counts_the_writes_up_to_its_asking() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new(Some(0), false);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let at = region + 3 * PAGE;
    let whole = (region, region + LEN);
    assert!(
        !c.shadow.decision_at(at, u64::MAX, whole).stale,
        "a copy taken whole is current"
    );
    write(at + 8, 0x7272);
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    crate::watch::ask_once_end();
    let found = crate::watch::journal_written(at / PAGE);
    assert!(found > 0);
    assert!(
        c.shadow.decision_at(at, found, whole).stale,
        "a write noted by an asking up to the decision's, after the copy took the page, is stale"
    );
    assert!(
        !c.shadow.decision_at(at, found - 1, whole).stale,
        "a write found by an asking after the decision is the next submission's"
    );
    assert!(
        !c.shadow
            .decision_at(region + 2 * PAGE, u64::MAX, whole)
            .stale,
        "a page nobody wrote is current"
    );
    front(&c.shadow, region, LEN, region, region + LEN);
    assert!(
        !c.shadow.decision_at(at, u64::MAX, whole).stale,
        "the copy took the page again"
    );
}

/// PRUNE1: the first and the last block of a span that does not begin and end on a block's edge. The refresh took the span whole
/// (`ranged` is the span), the pages it holds only in part never got a stamp of their own, and the ledger keeps their entries (no
/// take settles a page in part): that is the state of the private heap copies of the pilot's levers-off run (4 WARNs, all at the
/// unaligned start of a span the walk's own prune had left out rightly, the interior blocks of it called current by the same
/// rule). The rule of the look has to read the range as the refresh and the gate do: for the span, not for the block.
#[test]
fn the_ends_of_a_span_that_a_refresh_took_whole_are_current_by_the_span() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new(None, false);
    const LEN: usize = 8 * PAGE;
    const SKEW: usize = 0x5c00;
    let region = title(LEN, false);
    let c = Carded::new(region, LEN, 3);
    let (from, to) = (region + PAGE + SKEW, region + 5 * PAGE + SKEW);
    // The first look at fresh write-watched memory finds every page written: the ends are noted, and stay noted (a take of a page in
    // part settles none).
    front(&c.shadow, region, LEN, from, to);
    crate::pagedrive::drain();
    let span = (from, to);
    let (first, last) = (from / PAGE, to / PAGE);
    for at in [from, first * PAGE + PAGE, last * PAGE] {
        assert!(
            !c.shadow.decision_at(at, u64::MAX, span).stale,
            "{at:#x}: a span taken whole, and not written since, is current at its ends too"
        );
    }
    // The title writes the page that the span holds in part; the asking finds it: stale at the decision the asking is below, for
    // the first block and the last, and not for a decision made before the asking.
    for page in [first, last] {
        write(page * PAGE + PAGE - 64, 0x4242);
        crate::watch::ask_once(&[(region, region + LEN)]);
        crate::pagedrive::drain();
        crate::watch::ask_once_end();
        let found = crate::watch::journal_written(page);
        let at = if page == first { from } else { last * PAGE };
        assert!(
            c.shadow.decision_at(at, found, span).stale,
            "page {page:#x}: a write after the span was taken is stale by the span too"
        );
        assert!(
            !c.shadow.decision_at(at, found - 1, span).stale,
            "page {page:#x}: a write found by a later asking is the next submission's"
        );
    }
}

/// PRUNE1, the whole way: the walk's own prune leaves out a span that starts inside a block (as the pilot's private heap copies
/// are cut), bytes of the copy that are not title memory's differ for three askings, and the journal says the copy current: counted
/// apart, not STALE. (With the rule that asked for a range that holds the whole block this was the WARN of the pilot's rows.)
#[test]
fn a_span_that_starts_inside_a_block_is_not_called_stale_for_the_block() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _setting = Setting::new(None, false);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = Carded::new(region, LEN, 3);
    let (from, to) = (region + PAGE + 0x5c00, region + 5 * PAGE + 0x5c00);
    // (The first looks at fresh write-watched memory find its pages written, as `settled` has it: refreshed until the walk's own
    // prune says there is nothing new in the span.)
    let mut quiet = false;
    for _ in 0..8 {
        front(&c.shadow, region, LEN, from, to);
        crate::watch::ask_once(&[(region, region + LEN)]);
        crate::pagedrive::drain();
        quiet = c.shadow.nothing_new(from, to - from);
        crate::watch::ask_once_end();
        if quiet {
            break;
        }
    }
    assert!(quiet, "the walk's prune never left the unaligned span out");
    skipcheck::force(Some(true));
    let before = skipcheck::totals(Skip::Walk);
    // The copy's bytes are changed with nothing noted, in the first 256 bytes of the span.
    write(c.data + (from - region) + 8, 0x1357);
    for _ in 0..5 {
        front(&c.shadow, region, LEN, from, to);
    }
    let after = skipcheck::totals(Skip::Walk);
    assert!(
        bytes(c.data + (from - region), 256) != bytes(from, 256),
        "the walk's prune left the span out and its first bytes still differ"
    );
    assert!(
        after[2] > before[2],
        "the block did not differ: {before:?} {after:?}"
    );
    assert_eq!(
        after[3], before[3],
        "the walk's prune was called stale for a span the copy took whole: {before:?} {after:?}"
    );
    assert_eq!(
        after[5],
        before[5] + 1,
        "counted apart once, at the third asking: {before:?} {after:?}"
    );
}

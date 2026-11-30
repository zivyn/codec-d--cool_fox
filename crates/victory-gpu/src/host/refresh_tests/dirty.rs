//! LANE9 stage 1 (`VICTORY_DIRTY_LANE`, shadow; always on in the tests): the dense index of the lane driven by the pages
//! the title wrote (`crate::dirtylane`) against copies of section views shown at three addresses, with writers.
//!
//! The index says "a refresh of this span finds nothing to take" (`Why::Skip`). What that must mean, and what the first
//! test checks at every submission in which the title does not write while the asking is made: the copy already holds
//! title memory in the span, byte for byte, BEFORE any refresh. A submission with writers going on (the second half of
//! the test) is checked by the walk itself: `copy_stale` asks the journal, which does not share the ledger's facts,
//! whenever the index says `Skip`, and counts a refresh that takes pages where the index said `Skip` (both end up in
//! `dirtylane::missed_ids`, which must hold none of these copies).
//!
//! LANE9 stage 2 (`VICTORY_DIRTY_LANE=2`, forced on the test's thread): the same model with the lane ACTING, where a span the
//! record says clean and covered is left out of the front flush and nothing refreshes it: the copies must still hold title
//! memory byte for byte at every submission whose asking the title does not write through (the model's exact rounds); and the
//! rules of stage 2: a span a title copy of the submission writes is never left out, the audited flush leaves nothing out, and
//! a take where the record said clean puts the lane back to the shadow.
//!
//! LANE10 stage 3 (`VICTORY_DIRTY_LANE=3`, forced on the test's thread, with the pass over the steps): the same model with the front flush
//! made from the pass, where a copy whose record says clean and every refresh of which is held, covered and not written is left out
//! WHOLE before any span is made; and the rules of stage 3: a copy a title copy of the submission writes in, or a list gives to
//! shaders, or that the record does not hold in every refresh, is kept whole; the audited flush leaves nothing out and a take of
//! pages the ledger lost, from a copy it would have left out, puts the lane back to the shadow.

use super::super::Step;
use super::super::onepass::Pass;
use super::alias::many_views;
use super::{Batch, Carded, MaskOn, ONE, PAGE, Random, front_by_pass, memory, title};
use crate::dirtylane::{self, Act, Why};
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

struct Over {
    shadow: Arc<Shadow>,
    start: usize,
    len: usize,
    data: usize,
}

/// The driven mode (the default of the game, not of the library's tests) and the refreshes of a flush done on this thread:
/// the ledgers are settled by the refreshes only in the driven mode, and a mode is the thread's own.
struct Driven;

impl Driven {
    fn on() -> Driven {
        crate::pagedrive::force_mode(Some(2));
        crate::refresh1::force_inline(Some(u64::MAX));
        Driven
    }

    /// The same, and the lane acts (`VICTORY_DIRTY_LANE=2`) with the audit every `every`th flush (0: never).
    fn acting(every: u64) -> Driven {
        dirtylane::force_acting(Some(every));
        Driven::on()
    }

    /// The same, and the lane decides by copy number (`VICTORY_DIRTY_LANE=3`, through the pass over the steps).
    fn acting3(every: u64) -> Driven {
        dirtylane::force_acting(Some(every));
        dirtylane::force_stage3();
        Driven::on()
    }
}

impl Drop for Driven {
    fn drop(&mut self) {
        crate::pagedrive::force_mode(None);
        crate::refresh1::force_inline(None);
        dirtylane::force_acting(None);
    }
}

fn bytes(at: usize, len: usize) -> &'static [u8] {
    // SAFETY: the test's own memory, written by nobody while this is looked at (or only by the title's writers, in a check
    // that does not compare).
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }
}

#[test]
fn the_index_skips_only_what_a_copy_holds_through_aliases_and_writers() {
    model(false, false);
}

/// The same model with the lane acting: what the index says clean is left out of the flush, and after each submission of the
/// exact rounds every copy still holds title memory in all of the spans.
#[test]
fn the_acting_lane_leaves_out_only_what_a_copy_holds_through_aliases_and_writers() {
    model(true, false);
}

/// The same with the lane deciding by copy number: the front flush of each submission is made from the pass over its steps, and
/// a copy all of whose refreshes the record holds is left out whole.
#[test]
fn the_lane_deciding_by_copy_number_leaves_out_only_what_a_copy_holds_through_aliases_and_writers()
{
    model(true, true);
}

/// DLANE1: the acting lane's model with the held-pages mask (`VICTORY_DIRTY_MASK`): a span of a dirty copy that holds no page of
/// its ledger is left out, and the exact rounds check that every copy still holds title memory in all of its spans.
#[test]
fn the_acting_lane_with_the_held_pages_mask_leaves_out_only_what_a_copy_holds_through_aliases_and_writers()
 {
    let _mask = MaskOn::on();
    model(true, false);
}

/// The same by copy number: a dirty copy is left out whole where its refreshes and their hull hold no page of its ledger.
#[test]
fn the_lane_deciding_by_copy_number_with_the_held_pages_mask_leaves_out_only_what_a_copy_holds_through_aliases_and_writers()
 {
    let _mask = MaskOn::on();
    model(true, true);
}

/// The shadow's look with the mask: where the record says `Skip` for a span of a dirty copy, the copy holds title memory in it.
#[test]
fn the_index_with_the_held_pages_mask_skips_only_what_a_copy_holds_through_aliases_and_writers() {
    let _mask = MaskOn::on();
    model(false, false);
}

fn model(acting: bool, stage3: bool) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = if acting && stage3 {
        Driven::acting3(0)
    } else if acting {
        Driven::acting(0)
    } else {
        Driven::on()
    };
    let left_out_before = dirtylane::acted_totals().0;
    const LEN: usize = 16 * PAGE;
    let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);
    // One section at three addresses: the copies are over the first two, the title writes through all three.
    let views = many_views(LEN, 2);
    let shapes = [
        (0usize, 0usize, LEN),
        (0, 700, LEN - 9000),
        (1, 3 * PAGE + 17, 6 * PAGE + 3),
        (1, PAGE / 2, 5 * PAGE),
        (0, 8 * PAGE, 4 * PAGE + 300),
        (1, 2 * PAGE + 4096, 9 * PAGE),
    ];
    let copies: Vec<Over> = shapes
        .iter()
        .map(|&(view, offset, len)| {
            let start = views[view] + offset;
            let data = memory(len);
            Over {
                shadow: Shadow::unbacked(start as u64, data, len as u64, false),
                start,
                len,
                data: data as usize,
            }
        })
        .collect();
    let write = |random: &mut Random, n: usize| {
        for _ in 0..n {
            let view = views[random.below(3)];
            let at = view + random.below(LEN / 4) * 4;
            // SAFETY: a dword of the section's view.
            unsafe { (at as *mut u32).write_volatile(1 + random.below(1 << 20) as u32) };
        }
    };
    // One submission: the asking, what the index says (and, if `exact`, what the copies hold before any refresh), the
    // refreshes of the spans in a flush, the asking's end. Counts the spans skipped and those found dirty.
    let submit = |random: &mut Random, exact: bool, stats: &mut [usize; 3]| {
        let spans: Vec<(usize, usize, usize)> = (0..3 + random.below(8))
            .map(|_| {
                let c = random.below(copies.len());
                let (start, len) = (copies[c].start, copies[c].len);
                match random.below(3) {
                    0 => (c, start, start + len),
                    1 => (c, start + len / 3, start + len / 3 + len / 2),
                    _ => {
                        let from = start + random.below(len);
                        (
                            c,
                            from,
                            (from + 1 + random.below(3 * PAGE)).min(start + len),
                        )
                    }
                }
            })
            .collect();
        let ranges: Vec<(usize, usize)> = spans.iter().map(|&(_, from, to)| (from, to)).collect();
        crate::watch::ask_once(&ranges);
        crate::pagedrive::drain();
        if exact {
            for &(c, from, to) in &spans {
                let copy = &copies[c];
                match dirtylane::decide_covered(copy.shadow.dirty_slot(), from, to) {
                    Why::Skip => {
                        stats[0] += 1;
                        assert!(
                            bytes(copy.data + (from - copy.start), to - from)
                                == bytes(from, to - from),
                            "the index says nothing is to be taken at {from:#x}..{to:#x} of copy {c} and the copy does not hold the title's bytes"
                        );
                    }
                    Why::Dirty => stats[1] += 1,
                    _ => stats[2] += 1,
                }
            }
        }
        if stage3 {
            // (Each span is a refresh of the copy in a list of the pass; the steps after find what is ahead by number, which this
            // model does not play: what it checks is what the front flush leaves in the copies.)
            let refs: Vec<_> = spans
                .iter()
                .map(|&(c, from, to)| (copies[c].shadow.clone(), from, to - from))
                .collect();
            front_by_pass(&mut Batch::default(), &refs, None);
        } else {
            let list = spans
                .iter()
                .map(|&(c, from, to)| (copies[c].shadow.clone(), from, to))
                .collect();
            Batch::default().front_go(list, Vec::new(), None, false);
        }
        crate::watch::ask_once_end();
        if exact {
            for &(c, from, to) in &spans {
                let copy = &copies[c];
                assert!(
                    bytes(copy.data + (from - copy.start), to - from) == bytes(from, to - from),
                    "round: copy {c} does not hold the title's bytes at {from:#x}..{to:#x} after its refresh"
                );
            }
        }
    };
    let mut stats = [0usize; 3];
    let mut random = Random(0xD1D1_5EED_1234_ABCD);
    // The title writes between the submissions, a few dwords through any of the three addresses; the first ones are taken
    // whole, then the same spans come back and mostly nothing was written in them.
    for _ in 0..rounds {
        let n = random.below(4);
        write(&mut random, n);
        submit(&mut random, true, &mut stats);
    }
    // Writers on two threads, the submissions beside them; every tenth round the writers wait and the exact check runs.
    let stop = AtomicBool::new(false);
    let still = std::sync::RwLock::new(());
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (stop, still, views) = (&stop, &still, &views);
            s.spawn(move || {
                let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                while !stop.load(Ordering::Relaxed) {
                    {
                        let _moving = still.read().unwrap();
                        for _ in 0..3 {
                            let at = views[random.below(3)] + random.below(LEN / 8) * 8 + 4 * t;
                            // SAFETY: a dword of the section's view.
                            unsafe {
                                (at as *mut u32).write_volatile(1 + random.below(1 << 20) as u32)
                            };
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
            });
        }
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let _stop = Stop(&stop);
        for round in 0..rounds {
            if round % 10 == 9 {
                let _still = still.write().unwrap();
                submit(&mut random, true, &mut stats);
            } else {
                submit(&mut random, false, &mut stats);
            }
        }
    });
    eprintln!(
        "dirty lane test: {} spans skipped by the index, {} dirty, {} other",
        stats[0], stats[1], stats[2]
    );
    assert!(
        stats[0] > 0,
        "the index never said nothing was to be taken: the test proves nothing"
    );
    assert!(
        stats[1] > 0,
        "the index never found a copy dirty: the test proves nothing"
    );
    if acting {
        assert!(
            dirtylane::acted_totals().0 > left_out_before,
            "the lane never left a span out: the test proves nothing"
        );
    }
    let (ids, missed) = (
        copies
            .iter()
            .map(|c| c.shadow.ledger().id())
            .collect::<Vec<_>>(),
        dirtylane::missed_ids(),
    );
    assert!(
        ids.iter().all(|id| !missed.contains(id)),
        "the index said nothing was to be taken where the walk took pages, or the journal says a copy was stale: {missed:?}"
    );
}

/// A copy of private write-watched memory taken whole until its record says nothing is to be taken, with the submission's
/// asking left standing over it.
fn settled(region: usize, len: usize) -> Carded {
    let c = Carded::new(region, len, 3);
    let slot = c.shadow.dirty_slot();
    // (The first looks at fresh write-watched memory find its pages written: the kernel zeroed them.)
    for round in 0..8 {
        crate::watch::ask_once(&[(region, region + len)]);
        crate::pagedrive::drain();
        if dirtylane::decide_covered(slot, region + 100, region + len - 100) == Why::Skip {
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

/// A span that a title copy of the submission writes (a page of it) is never left out, whatever the record says; the
/// others of the copy are.
#[test]
fn a_span_a_title_copy_writes_is_never_left_out_whatever_the_record_says() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::acting(0);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let spans = |from: usize, to: usize| vec![(c.shadow.clone(), from, to)];
    // Nothing is written: the record says clean and the asking covers it, so it is left out.
    let mut act = Act::begin(&[]).expect("the lane acts");
    let mut left = spans(region + 100, region + LEN - 100);
    act.retain(&mut left);
    assert!(left.is_empty(), "a clean, covered span is left out");
    drop(act);
    // A title copy of the submission writes eight bytes of the third page: every span that shares that page stays, the others
    // go.
    let mut act =
        Act::begin(&[(region + 2 * PAGE + 8, region + 2 * PAGE + 16)]).expect("the lane acts");
    let mut kept = spans(region + 100, region + LEN - 100);
    act.retain(&mut kept);
    assert_eq!(kept.len(), 1, "the span the copy writes in is kept");
    let mut kept = spans(region + 2 * PAGE, region + 3 * PAGE);
    act.retain(&mut kept);
    assert_eq!(kept.len(), 1, "the page the copy writes in is kept");
    let mut left = spans(region + 3 * PAGE, region + LEN);
    act.retain(&mut left);
    assert!(left.is_empty(), "the pages after it are clean: left out");
    let mut left = spans(region, region + 2 * PAGE);
    act.retain(&mut left);
    assert!(left.is_empty(), "the pages before it are clean: left out");
    drop(act);
    // The flush takes what the steps write from the batch (a copy at its place writes where the span is).
    let mut batch = Batch::default();
    batch.front_written = vec![(region + 5 * PAGE, region + 6 * PAGE)];
    batch.front_go(
        spans(region + 5 * PAGE + 4, region + 5 * PAGE + 400),
        Vec::new(),
        None,
        false,
    );
    assert!(
        batch.front_written.is_empty(),
        "the flush took the list of what the steps write"
    );
    crate::watch::ask_once_end();
    assert!(!dirtylane::missed_ids().contains(&c.shadow.ledger().id()));
}

/// The audited flush leaves nothing out, and a take where the record says nothing is to be taken (a record that lost its bit:
/// made here) puts the lane back to the shadow, with a WARN and the copy named among the misses.
#[test]
fn the_audit_leaves_nothing_out_and_a_take_where_the_record_said_clean_puts_the_lane_back_to_the_shadow()
 {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::acting(1);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let slot = c.shadow.dirty_slot();
    let found_before: u64 = dirtylane::missed_total().iter().sum();
    let mut act = Act::begin(&[]).expect("the lane acts");
    assert!(act.audited(), "every flush is audited");
    let mut kept = vec![(c.shadow.clone(), region + 100, region + LEN - 100)];
    act.retain(&mut kept);
    assert_eq!(kept.len(), 1, "an audited flush leaves nothing out");
    drop(act);
    // The title writes a dword; the next submission's asking finds it and the ledger holds the page; the record's bit is lost.
    // SAFETY: a dword of the test's own memory.
    unsafe { ((region + 3 * PAGE + 8) as *mut u32).write_volatile(0x5151) };
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    assert_eq!(
        dirtylane::decide(slot, region + 100, region + LEN - 100),
        Why::Dirty
    );
    dirtylane::clear(slot, dirtylane::DIRTY);
    assert_eq!(
        dirtylane::decide_covered(slot, region + 100, region + LEN - 100),
        Why::Skip,
        "the lost bit says nothing is to be taken"
    );
    assert!(dirtylane::acting());
    Batch::default().front_go(
        vec![(c.shadow.clone(), region, region + LEN)],
        Vec::new(),
        None,
        false,
    );
    crate::watch::ask_once_end();
    assert!(
        !dirtylane::acting(),
        "the walk took a page the record said was clean: back to the shadow"
    );
    assert!(Act::begin(&[]).is_none(), "the shadow does not act");
    assert!(
        dirtylane::missed_total().iter().sum::<u64>() > found_before,
        "the take was counted among the would-be misses"
    );
    // (The copy holds the title's bytes: the audited flush walked it.)
    assert!(
        bytes(c.data, LEN) == bytes(region, LEN),
        "the audited flush took the page"
    );
}

/// The table of the asking runs says what the journal says of a span, for private memory (asked) and a section view (known
/// by the guards' bits), over many spans.
#[test]
fn the_table_of_the_asking_runs_says_what_the_journal_says() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    const LEN: usize = 16 * PAGE;
    let mut random = Random(0xC0FE_C0FE_1234_5678);
    for view in [false, true] {
        let region = title(LEN, view);
        crate::watch::ask_once(&[
            (region + PAGE + 5, region + 4 * PAGE),
            (region + 6 * PAGE, region + 7 * PAGE + 100),
            (region + 12 * PAGE + 7, region + 13 * PAGE),
        ]);
        let mut table = crate::watch::Coverage::default();
        table.take();
        let mut said = [0usize; 2];
        for _ in 0..4000 {
            let from = region + random.below(LEN);
            let to = (from + 1 + random.below(5 * PAGE)).min(region + LEN);
            let (a, b) = (table.covers(from, to), crate::watch::covered(from, to));
            assert_eq!(
                a, b,
                "view {view}: the table and the journal differ at {from:#x}..{to:#x}"
            );
            said[usize::from(a)] += 1;
        }
        assert!(
            view || (said[0] > 0 && said[1] > 0),
            "the spans never fell on both sides ({view}): {said:?}"
        );
        crate::watch::ask_once_end();
    }
}

/// A copy in the card's memory: the record says "not known watched" until its first refresh, the flight declared to its
/// shaders is in the record from the declaration (under `pending`'s lock) until the range is copied back, and a copy
/// with a flight on it is never skipped.
#[test]
fn a_flight_declared_to_a_copy_is_in_its_record_until_it_is_copied_back() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::on();
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = Carded::new(region, LEN, 3);
    let slot = c.shadow.dirty_slot();
    assert_ne!(slot, dirtylane::NONE);
    assert_ne!(
        dirtylane::flags(slot) & dirtylane::UNWATCHED,
        0,
        "a copy never refreshed is not known watched"
    );
    assert_eq!(
        dirtylane::decide(slot, region, region + LEN),
        Why::Unwatched
    );
    // (The first looks at fresh write-watched memory find its pages written: the kernel zeroed them. A few submissions
    // take them, and then nothing is written and the record says nothing is to be taken.)
    let mut skipped = false;
    for round in 0..8 {
        crate::watch::ask_once(&[(region, region + LEN)]);
        crate::pagedrive::drain();
        if dirtylane::decide_covered(slot, region + 100, region + LEN - 100) == Why::Skip {
            skipped = true;
            break;
        }
        Batch::default().front_go(
            vec![(c.shadow.clone(), region, region + LEN)],
            Vec::new(),
            None,
            false,
        );
        crate::watch::ask_once_end();
        assert_eq!(
            dirtylane::flags(slot) & dirtylane::UNWATCHED,
            0,
            "round {round}: the copy was refreshed, so it is known watched"
        );
    }
    assert!(
        skipped,
        "the record never said nothing is to be taken of a copy taken whole and not written"
    );
    crate::watch::ask_once_end();
    c.shadow.writing(region + PAGE, 1000);
    assert_ne!(dirtylane::flags(slot) & dirtylane::FLIGHT, 0);
    assert_eq!(
        dirtylane::decide(slot, region + 100, region + LEN - 100),
        Why::Flight
    );
    assert!(c.shadow.writes_pending());
    c.shadow
        .copy_back_done(&[(region + PAGE, region + PAGE + 1000)]);
    assert!(!c.shadow.writes_pending());
    assert_eq!(
        dirtylane::flags(slot) & dirtylane::FLIGHT,
        0,
        "the range is copied back: the flight is out of the record"
    );
    // The title writes a dword: the asking finds it, the record says dirty, and the walk's refresh takes it and clears it.
    // SAFETY: a dword of the test's own memory.
    unsafe { ((region + 3 * PAGE + 8) as *mut u32).write_volatile(0xABCD) };
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    assert_eq!(dirtylane::decide(slot, region, region + LEN), Why::Dirty);
    Batch::default().front_go(
        vec![(c.shadow.clone(), region, region + LEN)],
        Vec::new(),
        None,
        false,
    );
    crate::watch::ask_once_end();
    assert_eq!(
        dirtylane::flags(slot) & dirtylane::DIRTY,
        0,
        "the refresh took the page: the ledger and the record are empty"
    );
    let id = c.shadow.ledger().id();
    assert!(!dirtylane::missed_ids().contains(&id));
}

/// Whether the lane left the copy `c` out whole in the front flush of a submission, made from the pass over its steps, that refreshes
/// `refs` of it and, if `given`, gives `(address, bytes)` of it to shaders and, if `copy`, makes a title copy of `(address, bytes)`.
fn left_out_whole(
    c: &Carded,
    refs: &[(usize, usize)],
    given: Option<(usize, usize)>,
    copy: Option<(usize, usize)>,
) -> bool {
    let mut steps: Vec<Step> = refs
        .iter()
        .map(|&(from, to)| Step::Refresh(c.shadow.clone(), from, to - from))
        .collect();
    if let Some((at, len)) = given {
        steps.push(Step::GpuWrite(c.shadow.clone(), at, len));
    }
    if let Some((dst, len)) = copy {
        steps.push(Step::Copy(dst, 0x1000, len));
    }
    let mut pass = Pass::default();
    pass.add(&[steps]);
    Batch::default().refresh_front_pass(&mut pass, &[]);
    pass.skipped
        .iter()
        .any(|&(n, ..)| Arc::ptr_eq(&pass.copies[n as usize], &c.shadow))
}

/// The copy is left out whole only if no list gives it to shaders, its record is clean and holds every one of its refreshes, the
/// asking covers them and no title copy of the submission writes in a page of any of them; a copy that is not stays whole in the
/// flush (its clean refreshes too), and what the walk then does is the old walk's.
#[test]
fn a_copy_is_left_out_whole_only_if_every_refresh_of_it_holds() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::acting3(0);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let whole = (region + 100, region + LEN - 100);
    let (left_before, _) = dirtylane::stage3_totals();
    assert!(
        left_out_whole(&c, &[whole], None, None),
        "a clean, covered copy is left out whole"
    );
    assert!(
        left_out_whole(
            &c,
            &[
                (region + PAGE, region + 2 * PAGE),
                (region + 5 * PAGE + 7, region + 6 * PAGE),
                (region + PAGE + 5, region + PAGE + 9)
            ],
            None,
            None
        ),
        "three refreshes, all held: left out"
    );
    assert!(dirtylane::stage3_totals().0 >= left_before + 2);
    // A list gives it to shaders: kept.
    assert!(
        !left_out_whole(&c, &[whole], Some((region + PAGE, 100)), None),
        "a copy given to shaders is kept"
    );
    // A title copy of the submission writes eight bytes of the third page.
    let write = Some((region + 2 * PAGE + 8, 8));
    assert!(
        !left_out_whole(&c, &[whole], None, write),
        "a refresh that shares a page with a title copy: kept"
    );
    assert!(
        !left_out_whole(
            &c,
            &[
                (region, region + PAGE),
                (region + 2 * PAGE, region + 3 * PAGE)
            ],
            None,
            write
        ),
        "one of two refreshes shares the page: the whole copy is kept"
    );
    assert!(
        left_out_whole(
            &c,
            &[
                (region + 3 * PAGE, region + LEN),
                (region, region + 2 * PAGE)
            ],
            None,
            write
        ),
        "refreshes of the clean pages: left out"
    );
    // A copy never taken (a second copy over the same memory): its record is not known watched.
    let fresh = Carded::new(region, LEN, 3);
    assert_ne!(
        dirtylane::flags(fresh.shadow.dirty_slot()) & dirtylane::UNWATCHED,
        0
    );
    assert!(
        !left_out_whole(&fresh, &[whole], None, None),
        "a copy not known to be watched is kept"
    );
    crate::watch::ask_once_end();
    let missed = dirtylane::missed_ids();
    assert!(!missed.contains(&c.shadow.ledger().id()));
    assert!(!missed.contains(&fresh.shadow.ledger().id()));
}

/// The audited flush of the lane deciding by copy number leaves nothing out and counts the copy it would have left out whole; a
/// take of pages written since the copy took them, from that copy, where its record says clean (a record that lost its bit: made
/// here) puts the lane back to the shadow, with the copy among the misses.
#[test]
fn an_audited_flush_by_copy_number_leaves_nothing_out_and_a_lost_page_puts_the_lane_back_to_the_shadow()
 {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::acting3(1);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let slot = c.shadow.dirty_slot();
    let (_, would_before) = dirtylane::stage3_totals();
    let found_before: u64 = dirtylane::missed_total().iter().sum();
    assert!(
        !left_out_whole(&c, &[(region + 100, region + LEN - 100)], None, None),
        "an audited flush leaves nothing out"
    );
    assert!(
        dirtylane::stage3_totals().1 > would_before,
        "the audited flush counted the copy it would have left out"
    );
    assert!(dirtylane::acting(), "nothing was found yet");
    // The title writes a dword; the next submission's asking finds it and the ledger holds the page; the record's bit is lost.
    // SAFETY: a dword of the test's own memory.
    unsafe { ((region + 3 * PAGE + 8) as *mut u32).write_volatile(0x7171) };
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    assert_eq!(dirtylane::decide(slot, region, region + LEN), Why::Dirty);
    dirtylane::clear(slot, dirtylane::DIRTY);
    assert!(!left_out_whole(&c, &[(region, region + LEN)], None, None));
    crate::watch::ask_once_end();
    assert!(
        !dirtylane::acting(),
        "the walk took a page the record said was clean: back to the shadow"
    );
    assert!(
        dirtylane::missed_total().iter().sum::<u64>() > found_before,
        "the take was counted among the would-be misses"
    );
    assert!(
        dirtylane::missed_ids().contains(&c.shadow.ledger().id()),
        "the copy is named"
    );
    assert!(
        bytes(c.data, LEN) == bytes(region, LEN),
        "the audited flush took the page"
    );
}

/// LANE11: the shadow's check of a refresh reads the record AFTER the notes of that refresh's own asking are in the ledgers. A
/// copy of a section view learns of a title write only when its refresh asks (`writes_with` -> `writes` notes the unpublished
/// block and puts the guard back), so the notes are queued when the walk begins; the driven modes drain them in
/// `pagedrive::written`, the old walk (mode 0) does not, and the record, whose ledger a driven refresh had emptied, said `Skip`
/// for a page the walk took at once (the two would-be misses of the mixed-mode `at_once` tests, and of the game under
/// `VICTORY_PAGE_REFRESH=0` or an A/B of it). In every mode the copy must hold the write and the shadow must name no miss.
#[test]
fn the_shadow_reads_the_record_after_the_notes_of_the_refreshs_own_asking_in_every_page_mode() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    const LEN: usize = 8 * PAGE;
    for mode in [0u8, 1, 2] {
        let region = title(LEN, true);
        let data = memory(LEN);
        let shadow = Shadow::unbacked(region as u64, data, LEN as u64, false);
        let slot = shadow.dirty_slot();
        // Driven: the ledger is settled and the record says nothing is to be taken.
        crate::pagedrive::force_mode(Some(2));
        let mut quiet = false;
        for _ in 0..8 {
            shadow.update(region, LEN);
            crate::pagedrive::drain();
            if dirtylane::decide_covered(slot, region, region + LEN) == Why::Skip {
                quiet = true;
                break;
            }
        }
        assert!(quiet, "the record never said nothing is to be taken");
        // The title writes a dword of the view: only the guard knows, until the refresh asks.
        // SAFETY: a dword of the test's own view.
        unsafe {
            ((region + 3 * PAGE + 8) as *mut u32).write_volatile(0x1111_0000 + u32::from(mode))
        };
        crate::pagedrive::force_mode(Some(mode));
        shadow.update(region, LEN);
        crate::pagedrive::force_mode(None);
        assert!(
            bytes(data as usize, LEN) == bytes(region, LEN),
            "mode {mode}: the refresh left the copy without the title's write"
        );
        assert!(
            !dirtylane::missed_ids().contains(&shadow.ledger().id()),
            "mode {mode}: the shadow read the record before the notes of the refresh's own asking were in the ledger"
        );
    }
}

/// DLANE1, stage 3: a copy whose ledger holds a page is no longer kept whole. With the mask on it is left out whole when every refresh
/// of it and the hull of them hold no page of the ledger; with it off, or when a refresh or the hull holds the page, it is kept (and what
/// the walk then does is the old walk's: the copy ends up holding the title's bytes).
#[test]
fn a_dirty_copy_is_left_out_whole_where_its_ledger_holds_no_page_and_only_with_the_mask() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::acting3(0);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let slot = c.shadow.dirty_slot();
    // The title writes a dword of the fourth page: the asking finds it, the ledger holds that page.
    // SAFETY: a dword of the test's own memory.
    unsafe { ((region + 3 * PAGE + 8) as *mut u32).write_volatile(0x7172) };
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    assert_ne!(
        dirtylane::flags(slot) & dirtylane::DIRTY,
        0,
        "the ledger holds the page"
    );
    let low = (region + PAGE, region + 2 * PAGE);
    let high = (region + 5 * PAGE, region + 7 * PAGE);
    {
        let _mask = MaskOn::on();
        let (left_before, _) = dirtylane::stage3_totals();
        assert!(
            left_out_whole(&c, &[low], None, None),
            "a refresh of pages the ledger does not hold: the dirty copy is left out"
        );
        assert!(
            left_out_whole(&c, &[high], None, None),
            "the same, above the page"
        );
        assert!(dirtylane::stage3_totals().0 >= left_before + 2);
        // A list gives it to shaders, or a title copy of the submission writes in a refresh: kept, whatever the mask says.
        assert!(
            !left_out_whole(&c, &[low], Some((region + PAGE, 100)), None),
            "given to shaders: kept"
        );
        assert!(
            !left_out_whole(&c, &[low], None, Some((region + PAGE + 8, 8))),
            "a title copy writes in it: kept"
        );
    }
    // The mask off: a dirty copy is kept whole, as before.
    assert!(
        !left_out_whole(&c, &[low], None, None),
        "without the mask a dirty copy is kept"
    );
    assert!(!left_out_whole(&c, &[high], None, None));
    assert_ne!(
        dirtylane::flags(slot) & dirtylane::DIRTY,
        0,
        "the refreshes of other pages left the page held"
    );
    {
        // The refreshes lie below and above the page and the hull holds it: kept (the gap between them is ahead for the copy as well).
        // (The spans that follow may join the two and take the page.)
        let _mask = MaskOn::on();
        assert!(
            !left_out_whole(&c, &[low, high], None, None),
            "the hull holds the page: kept"
        );
    }
    // The title writes again: a refresh of the held page is never left out, and the walk takes the page.
    // SAFETY: a dword of the test's own memory.
    unsafe { ((region + 3 * PAGE + 16) as *mut u32).write_volatile(0x7173) };
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    assert_ne!(dirtylane::flags(slot) & dirtylane::DIRTY, 0);
    {
        let _mask = MaskOn::on();
        assert!(
            !left_out_whole(
                &c,
                &[(region + 3 * PAGE + 8, region + 3 * PAGE + 32)],
                None,
                None
            ),
            "a refresh of the held page: kept"
        );
    }
    crate::watch::ask_once_end();
    assert_eq!(
        dirtylane::flags(slot) & dirtylane::DIRTY,
        0,
        "the walk took the page and the ledger is empty"
    );
    assert!(
        bytes(c.data + 3 * PAGE, PAGE) == bytes(region + 3 * PAGE, PAGE),
        "the copy holds the title's write"
    );
    assert!(!dirtylane::missed_ids().contains(&c.shadow.ledger().id()));
}

/// DLANE1, stage 2: the spans of a front flush that lie where the ledger of a dirty copy holds no page are left out with the mask on and
/// kept with it off; a span that holds the page is kept either way, and the copy holds the title's bytes after.
#[test]
fn the_spans_of_a_dirty_copy_that_hold_no_page_of_its_ledger_are_left_out_only_with_the_mask() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::acting(0);
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, false);
    let c = settled(region, LEN);
    let slot = c.shadow.dirty_slot();
    // SAFETY: a dword of the test's own memory.
    unsafe { ((region + 3 * PAGE + 8) as *mut u32).write_volatile(0x9191) };
    crate::watch::ask_once(&[(region, region + LEN)]);
    crate::pagedrive::drain();
    assert_ne!(dirtylane::flags(slot) & dirtylane::DIRTY, 0);
    let (below, above, with_page) = (
        (region + PAGE, region + 2 * PAGE),
        (region + 5 * PAGE, region + 7 * PAGE),
        (region + 2 * PAGE, region + 4 * PAGE),
    );
    // What the lane says of each span of a flush that begins now (the asking stands over the copy).
    let says = |span: (usize, usize)| {
        let mut act = Act::begin(&[]).expect("the lane acts");
        act.skips(slot, span.0, span.1)
    };
    assert!(
        !says(below) && !says(above) && !says(with_page),
        "without the mask a dirty copy's spans are kept"
    );
    {
        let _mask = MaskOn::on();
        assert!(
            says(below) && says(above),
            "with it the two spans that hold no page of the ledger are left out"
        );
        assert!(!says(with_page), "a span with the page is kept");
        assert!(
            !says((region + 3 * PAGE + 8, region + 3 * PAGE + 12)),
            "a span of the page itself is kept"
        );
        // A flush with the mask on leaves the two out and takes the page in the third.
        Batch::default().front_go(
            vec![
                (c.shadow.clone(), below.0, below.1),
                (c.shadow.clone(), with_page.0, with_page.1),
                (c.shadow.clone(), above.0, above.1),
            ],
            Vec::new(),
            None,
            false,
        );
    }
    crate::watch::ask_once_end();
    assert_eq!(
        dirtylane::flags(slot) & dirtylane::DIRTY,
        0,
        "the span with the page took it"
    );
    assert!(
        bytes(c.data + 3 * PAGE, PAGE) == bytes(region + 3 * PAGE, PAGE),
        "the copy holds the title's write"
    );
    assert!(!dirtylane::missed_ids().contains(&c.shadow.ledger().id()));
}

//! LANE9 stage 1 (`VICTORY_DIRTY_LANE`, shadow; always on in the tests): the dense index of the lane driven by the pages
//! the title wrote (`crate::dirtylane`) against copies of section views shown at three addresses, with writers.
//!
//! The index says "a refresh of this span finds nothing to take" (`Why::Skip`). What that must mean, and what the first
//! test checks at every submission in which the title does not write while the asking is made: the copy already holds
//! title memory in the span, byte for byte, BEFORE any refresh. A submission with writers going on (the second half of
//! the test) is checked by the walk itself: `copy_stale` asks the journal, which does not share the ledger's facts,
//! whenever the index says `Skip`, and counts a refresh that takes pages where the index said `Skip` (both end up in
//! `dirtylane::missed_ids`, which must hold none of these copies).

use super::alias::many_views;
use super::{Batch, Carded, ONE, PAGE, Random, memory, title};
use crate::dirtylane::{self, Why};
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
}

impl Drop for Driven {
    fn drop(&mut self) {
        crate::pagedrive::force_mode(None);
        crate::refresh1::force_inline(None);
    }
}

fn bytes(at: usize, len: usize) -> &'static [u8] {
    // SAFETY: the test's own memory, written by nobody while this is looked at (or only by the title's writers, in a check
    // that does not compare).
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }
}

#[test]
fn the_index_skips_only_what_a_copy_holds_through_aliases_and_writers() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let _driven = Driven::on();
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
        let list = spans
            .iter()
            .map(|&(c, from, to)| (copies[c].shadow.clone(), from, to))
            .collect();
        Batch::default().front_go(list, Vec::new(), None, false);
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

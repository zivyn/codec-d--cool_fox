//! PROP2 (PROP1 generalised: any overlap, and the other views of the pages): the landing gives its twins the bytes on the card (`VICTORY_LAND_PROPAGATE`, `crate::shadow::prop`), with the card's side
//! played by the tests as the stress test of this module plays it: a copy's card side is a vector of bytes, the sends copy the dirty
//! ranges of the CPU side into it, and the copies that landings queued (`prop::drain`) are made first in the same step, as
//! `Host::card_before` records them first in the list that brings the copies up to date.
//!
//! What is looked at:
//! - the twin's refresh finds nothing to read for the block (its stamp is current, its CPU side stays behind), and the card side holds
//!   the bytes the flight wrote once the copy is made;
//! - a title write after the landing, even one that writes back the value the twin's CPU side holds, reaches the card side (the
//!   take of a copy that keeps no stores sends whole ranges, it never compares with the stale CPU side);
//! - a refresh that takes the block before the copy is made drops it, and one after it sends over it;
//! - a twin with bytes waiting to go up, or a source with bytes waiting, is not given the block;
//! - a twin that keeps stores (or is declared written, which settles it the same way) is settled first;
//! - a twin that covers only part of the block, or of the source, or starts in the middle of it, is given the bytes the two share, at
//!   the offsets of each; a twin at another view of the pages (`VICTORY_LAND_PROPAGATE_ALIAS`) is given them at its own block; two
//!   landings of one block from two sources leave the block to the refresh;
//! - everything at once, with title writers, flights and landings on other threads: at every still moment the card side of the twin
//!   is title memory, and its CPU side is, wherever the block is not ahead.

use super::{Carded, PAGE, Random, memory, submission, title};
use crate::land::{BLOCK, Notes};
use crate::shadow::{Shadow, prop};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn bytes(at: usize, len: usize) -> &'static [u8] {
    // SAFETY: the test's own memory, written by nobody while this is looked at.
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }
}

/// The step of a submission on the card, as `Host::card_before` makes it: the copies queued by landings first (the card's bytes of
/// the source over the twin's), then what changed on the CPU sides goes up. `all`: the source of any copy has the lower index.
fn step(all: &[&Carded]) {
    let twins: Vec<&Arc<Shadow>> = all.iter().map(|c| &c.shadow).collect();
    step_with(all, prop::drain_of(&twins));
}

/// [`step`] with the copies of an earlier drain (a list recorded before, whose copies the card runs first, ahead of the sends of this
/// one).
fn step_with(all: &[&Carded], given: Vec<prop::Given>) {
    for g in given {
        let at = |s: &Arc<Shadow>| {
            all.iter()
                .position(|c| Arc::ptr_eq(&c.shadow, s))
                .expect("a copy the test knows")
        };
        let (si, di) = (at(&g.src), at(&g.dst));
        assert_ne!(si, di);
        let (src_at, at, len) = (g.src_at as usize, g.at as usize, g.len as usize);
        assert!(src_at + len <= all[si].len && at + len <= all[di].len, "the copy lies inside both copies");
        let (low, high) = (si.min(di), si.max(di));
        let mut first = all[low].card.lock().unwrap();
        let mut second = all[high].card.lock().unwrap();
        if si < di {
            let (from, to) = (&first.2, &mut second.2);
            to[at..at + len].copy_from_slice(&from[src_at..src_at + len]);
        } else {
            let (from, to) = (&second.2, &mut first.2);
            to[at..at + len].copy_from_slice(&from[src_at..src_at + len]);
        }
    }
    for c in all {
        c.send();
    }
}

/// Shaders of a flight write `value` into the dwords of `[from, to)` (offsets) of `c`, declared as the list's are.
fn fly(c: &Carded, from: usize, to: usize, value: u32) {
    c.shadow.writing(c.start + from, to - from);
    let mut card = c.card.lock().unwrap();
    for at in (from..to).step_by(4) {
        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
}

/// The flight of `ranges` is landed as the relay lands it (the card's bytes, by piece, merged into title memory, and the notes of the
/// job flushed with the propagation asked for).
fn land(c: &Carded, ranges: &[(usize, usize)], mode: u8) {
    let (after, now) = {
        let card = c.card.lock().unwrap();
        (card.0, card.2.clone())
    };
    let mut pieces = Vec::new();
    for &(from, to) in ranges {
        let mut at = from;
        while at < to {
            let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
            pieces.push((at, next, now.as_ptr() as usize + at));
            at = next;
        }
    }
    let mut notes = Notes::default();
    // SAFETY: the bytes of `now`, which stay; each piece once.
    unsafe { c.shadow.land_card(&pieces, after, &mut notes) };
    notes.flush_with(true, mode);
    let done: Vec<_> = ranges
        .iter()
        .map(|&(a, b)| (c.start + a, c.start + b))
        .collect();
    c.shadow.copy_back_done(&done);
    c.card.lock().unwrap().1 = after;
}

/// The source, its twin, the title memory of both, and a submission that took it all (and sent it up).
fn pair(blocks: usize) -> (usize, Carded, Carded, Vec<(Arc<Shadow>, usize, usize)>) {
    assert!(crate::safecopy::on());
    let len = blocks * PAGE;
    let region = title(len, true);
    let (a, b) = (Carded::new(region, len, 3), Carded::new(region, len, 5));
    for c in [&a, &b] {
        crate::shadow::patch::register(&c.shadow);
    }
    let ranges = vec![
        (a.shadow.clone(), region, len),
        (b.shadow.clone(), region, len),
    ];
    submission(&ranges, 1);
    step(&[&a, &b]);
    b.shadow.learn_now();
    (region, a, b, ranges)
}

fn title_write(at: usize, value: u32) {
    // SAFETY: a dword of the test's view of title memory.
    unsafe { (at as *mut u32).write_volatile(value) };
}

/// A landing gives its twin the bytes on the card and stamps it current; its CPU side stays behind; a write of the title's after the
/// landing, of the very value the twin's CPU side holds, still reaches the card (the card holds the flight's bytes there).
#[test]
fn a_landing_gives_a_twin_the_bytes_on_the_card_and_a_title_write_over_them_is_sent() {
    let (region, a, b, ranges) = pair(4);
    let block = (region + PAGE) / BLOCK;
    let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
    fly(&a, from, to, 0x7000_0001);
    land(&a, &[(from, to)], prop::MODE_BIT);
    assert_eq!(
        bytes(region + from, 4096),
        &0x7000_0001u32.to_le_bytes().repeat(1024)[..],
        "the landing put the flight's bytes into title memory"
    );
    assert!(b.shadow.is_ahead(block), "the twin was given the block");
    assert_eq!(
        b.shadow.ahead_waiting(),
        1,
        "and the copy on the card waits for its list"
    );
    let (_, written) = crate::watch::writes(region, region + 4 * PAGE, true).expect("a view");
    let write = written.iter().find(|w| w.0 == block).map_or(0, |w| w.1);
    assert!(
        write > 0 && b.shadow.stamp_of(block) >= write,
        "stamped with the landing's note ({write})"
    );
    assert_ne!(
        bytes(b.data + from, 4096),
        bytes(region + from, 4096),
        "its CPU side was not given the bytes"
    );
    // The copy on the card is made, and the twin's card side holds the flight's bytes, which its CPU side does not.
    step(&[&a, &b]);
    {
        let card = b.card.lock().unwrap();
        assert_eq!(
            &card.2[from..to],
            bytes(region + from, 4096),
            "the twin's card side holds the landed bytes"
        );
    }
    assert_eq!(b.shadow.ahead_waiting(), 0);
    assert!(
        b.shadow.is_ahead(block),
        "still ahead: its CPU side is behind"
    );
    // The title writes back the value the twin's CPU side holds (zero), over a landed dword.
    title_write(region + from + 12, 0);
    submission(&ranges, 1);
    assert!(
        !b.shadow.is_ahead(block),
        "the refresh that took the block dropped the mark"
    );
    step(&[&a, &b]);
    for c in [&a, &b] {
        assert_eq!(
            &c.card.lock().unwrap().2[..],
            bytes(region, 4 * PAGE),
            "the card side of a copy is title memory"
        );
        assert_eq!(
            bytes(c.data, 4 * PAGE),
            bytes(region, 4 * PAGE),
            "and so is its CPU side"
        );
    }
}

/// A refresh that takes the block before the copy is made drops the copy: it never goes over the bytes the refresh sent.
#[test]
fn a_refresh_that_takes_a_block_before_the_copy_is_recorded_drops_it() {
    let (region, a, b, ranges) = pair(4);
    let block = (region + PAGE) / BLOCK;
    let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
    fly(&a, from, to, 0x7000_0002);
    land(&a, &[(from, to)], prop::MODE_BIT);
    assert!(b.shadow.is_ahead(block) && b.shadow.ahead_waiting() == 1);
    // The title writes a dword of the block (back to the value of before the flight) before the step.
    title_write(region + from + 8, 0);
    submission(&ranges, 1);
    assert!(
        !b.shadow.is_ahead(block) && b.shadow.ahead_waiting() == 0,
        "the mark is gone with the refresh"
    );
    let queued = prop::drain_of(&[&b.shadow]);
    assert!(
        queued.iter().all(|g| !Arc::ptr_eq(&g.dst, &b.shadow)),
        "and the copy is not made"
    );
    step(&[&a, &b]);
    for c in [&a, &b] {
        assert_eq!(
            &c.card.lock().unwrap().2[..],
            bytes(region, 4 * PAGE),
            "the card side of a copy is title memory"
        );
    }
}

/// Bytes of the twin's, or of the source's, that wait to go up to the card are not under a copy of the source's card side:
/// the block is left to the refresh.
#[test]
fn a_twin_with_bytes_waiting_or_a_source_with_bytes_waiting_is_not_given_the_block() {
    for twin_waits in [true, false] {
        let (region, a, b, ranges) = pair(4);
        let block = (region + PAGE) / BLOCK;
        // A flight writes the third page of the block; while it is in the air the title writes a dword of the first page of
        // it; both copies take that; only one sends it up before the flight lands.
        let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
        fly(&a, from, to, 0x7000_0003);
        title_write(region + PAGE + 16, 0x1111);
        submission(&ranges, 1);
        if twin_waits {
            a.send();
        } else {
            b.send();
        }
        land(&a, &[(from, to)], prop::MODE_BIT);
        assert!(
            !b.shadow.is_ahead(block),
            "twin waits {twin_waits}: the block is left to the refresh"
        );
        submission(&ranges, 1);
        step(&[&a, &b]);
        for c in [&a, &b] {
            assert_eq!(
                &c.card.lock().unwrap().2[..],
                bytes(region, 4 * PAGE),
                "twin waits {twin_waits}: the card side of a copy is title memory"
            );
            assert_eq!(
                bytes(c.data, 4 * PAGE),
                bytes(region, 4 * PAGE),
                "twin waits {twin_waits}: and so is its CPU side"
            );
        }
    }
}

/// A twin that keeps the stores of shaders (the settling is the one a declaration of shader writes makes) has its ahead blocks taken
/// from title memory into its CPU side and sent: nothing compares with a stale CPU side afterwards.
#[test]
fn a_twin_that_keeps_stores_or_is_declared_written_is_settled_first() {
    let (region, a, b, _ranges) = pair(4);
    let block = (region + PAGE) / BLOCK;
    let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
    fly(&a, from, to, 0x7000_0004);
    land(&a, &[(from, to)], prop::MODE_BIT);
    step(&[&a, &b]);
    assert!(b.shadow.is_ahead(block));
    b.shadow.keep_stores();
    assert!(!b.shadow.is_ahead(block), "settled");
    assert_eq!(
        bytes(b.data, 4 * PAGE),
        bytes(region, 4 * PAGE),
        "its CPU side is title memory"
    );
    step(&[&a, &b]);
    assert_eq!(
        &b.card.lock().unwrap().2[..],
        bytes(region, 4 * PAGE),
        "and its card side"
    );
}

/// Copies over a title memory of `blocks` blocks: the source over all of it, and a twin over `[b_at, b_at + b_len)` (offsets), both taken
/// by a submission that sent them up, the twin learned.
fn pair_at(blocks: usize, b_at: usize, b_len: usize) -> (usize, Carded, Carded, Vec<(Arc<Shadow>, usize, usize)>) {
    assert!(crate::safecopy::on());
    let len = blocks * PAGE;
    let region = title(len, true);
    let (a, b) = (Carded::new(region, len, 3), Carded::new(region + b_at, b_len, 5));
    for c in [&a, &b] {
        crate::shadow::patch::register(&c.shadow);
    }
    let ranges = vec![(a.shadow.clone(), region, len), (b.shadow.clone(), region + b_at, b_len)];
    submission(&ranges, 1);
    step(&[&a, &b]);
    b.shadow.learn_now();
    (region, a, b, ranges)
}

/// The twin's card side is title memory at its own addresses, and so is its CPU side in every block that is not ahead (an ahead
/// block's CPU side is behind by design until a refresh takes the block).
fn twin_is_title(b: &Carded, what: &str) {
    assert_eq!(&b.card.lock().unwrap().2[..], bytes(b.start, b.len), "{what}: the twin's card side is title memory");
    for block in b.start / BLOCK..=(b.start + b.len - 1) / BLOCK {
        if !b.shadow.is_ahead(block) {
            let (lo, hi) = ((block * BLOCK).max(b.start), ((block + 1) * BLOCK).min(b.start + b.len));
            assert_eq!(
                bytes(b.data + (lo - b.start), hi - lo),
                bytes(lo, hi - lo),
                "{what}: the twin's CPU side in block {block:#x}, which is not ahead"
            );
        }
    }
}

/// A twin that starts in the middle of a block, ends in the middle of another, or lies inside the source's block, is given the
/// bytes the two share in the block, at the offsets of each; what it does not cover is not asked of the source, and the title's
/// write over the landed bytes still reaches its card side.
#[test]
fn a_twin_that_overlaps_the_source_in_part_is_given_the_bytes_they_share() {
    // (Offset and length of the twin in a source of five blocks.)
    for (b_at, b_len) in [
        (PAGE / 2, 2 * PAGE),
        (PAGE + 4096, PAGE / 2),
        (2 * PAGE - 8192, 3 * PAGE + 8192),
        (3 * PAGE, 2 * PAGE),
    ] {
        let what = format!("twin at {b_at:#x} for {b_len:#x}");
        let (region, a, b, ranges) = pair_at(5, b_at, b_len);
        // A flight writes a page in each of the source's blocks; the landing is told to give the twins what they share.
        let flown: Vec<(usize, usize)> = (0..5)
            .map(|k| (k * PAGE + 4 * 4096, k * PAGE + 5 * 4096))
            .collect();
        for &(from, to) in &flown {
            fly(&a, from, to, 0x7100_0000 + from as u32 / 4096);
        }
        land(&a, &flown, prop::MODE_BIT);
        let first = (region + b_at) / BLOCK;
        let last = (region + b_at + b_len - 1) / BLOCK;
        let mut given = 0;
        for block in first..=last {
            if b.shadow.is_ahead(block) {
                given += 1;
                let (src, src_block, lo, hi) = b.shadow.ahead_source(block).expect("a source");
                assert!(Arc::ptr_eq(&src, &a.shadow) && src_block == block, "{what}: same addresses, the same block");
                assert!(lo < hi && hi <= PAGE, "{what}: the bytes are inside the block");
                let (b_lo, b_hi) = (block * BLOCK + lo, block * BLOCK + hi);
                assert!(
                    b_lo >= b.start && b_hi <= b.start + b.len,
                    "{what}: the bytes are inside the twin ({b_lo:#x}..{b_hi:#x})"
                );
            }
        }
        assert!(given > 0, "{what}: the twin was given at least a block");
        step(&[&a, &b]);
        // What the twin holds of the pages the flight wrote (the ones inside it) is the flight's.
        for &(from, to) in &flown {
            let (at, end) = (region + from, region + to);
            if at >= b.start && end <= b.start + b.len {
                let block = at / BLOCK;
                if b.shadow.is_ahead(block) {
                    assert_eq!(
                        &b.card.lock().unwrap().2[at - b.start..end - b.start],
                        bytes(at, end - at),
                        "{what}: the twin's card side holds the landed page at {at:#x}"
                    );
                }
            }
        }
        // The title writes the old value back over a landed dword inside the twin, and a dword outside it.
        let inside = (b.start + b.len / 2) / 4 * 4;
        let landed_inside = flown
            .iter()
            .map(|&(from, _)| region + from)
            .find(|&at| at >= b.start && at + 4096 <= b.start + b.len);
        if let Some(at) = landed_inside {
            title_write(at + 8, 0);
        }
        title_write(inside + 4, 0x2222);
        title_write(region + 16, 0x3333);
        submission(&ranges, 1);
        step(&[&a, &b]);
        twin_is_title(&b, &what);
        assert_eq!(&a.card.lock().unwrap().2[..], bytes(region, 5 * PAGE), "{what}: the source's card side is title memory");
    }
}

/// The twin is at ANOTHER view of the pages (the title shows one physical page at two addresses): the landing through the source's
/// address gives it the bytes at its own block (`VICTORY_LAND_PROPAGATE_ALIAS`), and a title write through either view reaches its
/// card side. Without the alias bit nothing is given.
#[test]
fn a_twin_at_another_view_of_the_pages_is_given_the_bytes_at_its_own_block() {
    for bits in [prop::MODE_BIT, prop::MODE_BIT | prop::ALIAS_BIT] {
        let len = 4 * PAGE;
        let views = super::alias::many_views(len, 1);
        let (v0, v1) = (views[0], views[1]);
        let (a, b) = (Carded::new(v0, len, 3), Carded::new(v1, len, 5));
        for c in [&a, &b] {
            crate::shadow::patch::register(&c.shadow);
        }
        let ranges = vec![(a.shadow.clone(), v0, len), (b.shadow.clone(), v1, len)];
        submission(&ranges, 1);
        step(&[&a, &b]);
        b.shadow.learn_now();
        let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
        fly(&a, from, to, 0x7200_0001);
        land(&a, &[(from, to)], bits);
        let block = (v1 + PAGE) / BLOCK;
        let alias = bits & prop::ALIAS_BIT != 0;
        assert_eq!(b.shadow.is_ahead(block), alias, "bits {bits}: the twin at the other view is given the block only with the alias bit");
        step(&[&a, &b]);
        if alias {
            let (src, src_block, lo, hi) = b.shadow.ahead_source(block).expect("a source");
            assert!(Arc::ptr_eq(&src, &a.shadow) && src_block == (v0 + PAGE) / BLOCK, "the source's own block, not the twin's");
            assert_eq!((lo, hi), (0, PAGE));
            assert_eq!(
                &b.card.lock().unwrap().2[from..to],
                bytes(v0 + from, 4096),
                "the twin's card side holds the landed page, seen at its own address"
            );
            assert_eq!(bytes(v1 + from, 4096), bytes(v0 + from, 4096), "(the title shows the same bytes at both views)");
            // The title writes the old value back through the twin's own view, over a landed dword.
            title_write(v1 + from + 12, 0);
        } else {
            // A title write through the other view is taken as it is today.
            title_write(v1 + from + 12, 0x1234);
        }
        submission(&ranges, 1);
        step(&[&a, &b]);
        assert!(!b.shadow.is_ahead(block), "bits {bits}: the refresh took the block");
        for c in [&a, &b] {
            assert_eq!(&c.card.lock().unwrap().2[..], bytes(c.start, len), "bits {bits}: the card side of a copy is title memory");
            assert_eq!(bytes(c.data, len), bytes(c.start, len), "bits {bits}: and so is its CPU side");
        }
    }
}

/// Two landings of one block from two sources: the second cannot be told from the first in one mark, the block is left to the
/// refresh (a note above the stamp), and nothing of either source's is lost on the twin.
#[test]
fn two_sources_landing_in_one_block_leave_the_block_to_the_refresh() {
    assert!(crate::safecopy::on());
    let len = 4 * PAGE;
    let region = title(len, true);
    let (a1, a2, b) = (Carded::new(region, len, 3), Carded::new(region, len, 1), Carded::new(region, len, 5));
    for c in [&a1, &a2, &b] {
        crate::shadow::patch::register(&c.shadow);
    }
    let ranges = vec![
        (a1.shadow.clone(), region, len),
        (a2.shadow.clone(), region, len),
        (b.shadow.clone(), region, len),
    ];
    submission(&ranges, 1);
    step(&[&a1, &a2, &b]);
    b.shadow.learn_now();
    let block = (region + PAGE) / BLOCK;
    let (from, to) = (PAGE + 4096, PAGE + 2 * 4096);
    fly(&a1, from, to, 0x7300_0001);
    land(&a1, &[(from, to)], prop::MODE_BIT);
    assert!(b.shadow.is_ahead(block), "the first landing gave the twin the block");
    let (from2, to2) = (PAGE + 5 * 4096, PAGE + 6 * 4096);
    fly(&a2, from2, to2, 0x7300_0002);
    land(&a2, &[(from2, to2)], prop::MODE_BIT);
    let held = b.shadow.ahead_source(block).map(|s| s.0.id());
    assert!(held.is_none() || held == Some(a1.shadow.id()), "the first mark stands or is gone, never the second's");
    submission(&ranges, 1);
    step(&[&a1, &a2, &b]);
    for c in [&a1, &a2, &b] {
        assert_eq!(&c.card.lock().unwrap().2[..], bytes(region, len), "class {}: the card side of a copy is title memory", c.class);
    }
    twin_is_title(&b, "two sources");
}

/// REVIEW79 S1.1: a twin that took the block itself AFTER the landing's note (its stamp is at or above the note) is not given it: a
/// copy of the source's card side would go after the twin's own send and could carry older bytes over newer ones, with the block
/// stamped current and nothing to retake it.
#[test]
fn a_twin_that_took_the_block_after_the_landing_is_not_given_it() {
    let (region, a, b, ranges) = pair(4);
    let block = (region + PAGE) / BLOCK;
    let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
    fly(&a, from, to, 0x7400_0001);
    // The landing alone (nothing asked of the twins): the block is noted written.
    land(&a, &[(from, to)], 0);
    let (_, written) = crate::watch::writes(region, region + 4 * PAGE, true).expect("a view");
    let note = written.iter().find(|w| w.0 == block).map_or(0, |w| w.1);
    assert!(note > 0, "the landing noted the block");
    // The title writes the block after the note, and the twin's refresh takes it whole, stamping it above the note.
    title_write(region + from + 12, 0x55);
    submission(&ranges, 1);
    assert!(b.shadow.stamp_of(block) >= note, "the twin took the block after the note");
    // The landing job's own call, late.
    let mv = prop::Move { src_block: block, dst_block: block, lo: 0, hi: PAGE, alias: false };
    assert_eq!(b.shadow.prop_landed(&a.shadow, mv, 0, note, true), prop::Propagated::NotHeld);
    assert!(!b.shadow.is_ahead(block) && b.shadow.ahead_waiting() == 0, "nothing is marked or queued");
    step(&[&a, &b]);
    twin_is_title(&b, "late call");
    assert_eq!(&a.card.lock().unwrap().2[..], bytes(region, 4 * PAGE), "the source's card side is title memory");
}

/// A list recorded with the copy (a drain) is followed by a title write, a refresh that takes the block whole and its send: the card
/// runs the copy first, the send after it, and the twin ends as title memory (the `FORCED` order).
#[test]
fn a_send_taken_after_the_copy_was_drained_goes_after_it() {
    let (region, a, b, ranges) = pair(4);
    let block = (region + PAGE) / BLOCK;
    let (from, to) = (PAGE + 2 * 4096, PAGE + 3 * 4096);
    fly(&a, from, to, 0x7400_0002);
    land(&a, &[(from, to)], prop::MODE_BIT);
    assert!(b.shadow.is_ahead(block));
    let drained = prop::drain_of(&[&b.shadow]);
    assert!(!drained.is_empty(), "the copy was taken out for its list");
    title_write(region + from + 8, 0);
    submission(&ranges, 1);
    assert!(!b.shadow.is_ahead(block), "the refresh took the block");
    step_with(&[&a, &b], drained);
    twin_is_title(&b, "forced");
    assert_eq!(&a.card.lock().unwrap().2[..], bytes(region, 4 * PAGE), "the source's card side is title memory");
}

/// REVIEW79 S2.1: the copies of a drain are in passes, in none of which a buffer is the source of one and the destination of another.
#[test]
fn the_copies_of_a_drain_are_in_passes_where_no_buffer_has_two_roles() {
    assert_eq!(prop::passes(&[(1, 2), (2, 3), (4, 2), (5, 6)]), vec![vec![0, 2, 3], vec![1]]);
    assert_eq!(prop::passes(&[(1, 2), (3, 2), (1, 4)]), vec![vec![0, 1, 2]], "no pass is made of nothing");
    let mut random = Random(0x5EED_0000_0000_0079);
    for round in 0..300 {
        let n = 1 + random.below(12);
        let pairs: Vec<(usize, usize)> = (0..n)
            .map(|_| {
                let src = 1 + random.below(6);
                let mut dst = 1 + random.below(6);
                if dst == src {
                    dst = src % 6 + 1;
                }
                (src, dst)
            })
            .collect();
        let passes = prop::passes(&pairs);
        let mut seen = vec![0; n];
        for pass in &passes {
            assert!(!pass.is_empty(), "round {round}");
            for &i in pass {
                seen[i] += 1;
                for &j in pass {
                    assert_ne!(pairs[i].0, pairs[j].1, "round {round}: buffer {} is a source and a destination in one pass", pairs[i].0);
                }
            }
        }
        assert!(seen.iter().all(|&k| k == 1), "round {round}: every pair once, in {passes:?} for {pairs:?}");
    }
}

/// Where the twin of the stress test is: over the source's own span, over part of it (starting in the middle of a block, ending
/// in another, shorter than the source), or at another view of the same pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layout {
    Same,
    Part,
    View,
}

/// Every lever at once, on the stress model of this module's parent: the title writes on two threads, flights write the source on
/// the card and are landed (with the propagation asked for) on others, and the submissions refresh the source, its twin and a copy in
/// the PC's memory, with the twin kept learned. At every still moment the twin's card side is title memory (the copies queued by the
/// landings made), its CPU side is wherever the block is not ahead, and the check of what the propagation leaves out (against the
/// source) found nothing stale. With the twin at another view of the pages, the title's threads write through one view each.
fn stress(layout: Layout) {
    assert!(crate::safecopy::on());
    const LEN: usize = 24 * PAGE;
    let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);
    let views = if layout == Layout::View { super::alias::many_views(LEN, 1) } else { vec![title(LEN, true)] };
    let region = views[0];
    let carded = match layout {
        Layout::Same => [Carded::new(region, LEN, 3), Carded::new(region, LEN, 5)],
        Layout::Part => [
            Carded::new(region, LEN, 3),
            Carded::new(region + PAGE / 2, 13 * PAGE + 3 * 4096, 5),
        ],
        Layout::View => [Carded::new(region, LEN, 3), Carded::new(views[1], LEN, 5)],
    };
    // (What the source and the twin are on the title's side: where each writes and looks.)
    let (twin_start, twin_len) = (carded[1].start, carded[1].len);
    let plain = {
        let (start, len) = (region + PAGE / 2, 6 * PAGE + 3);
        let data = memory(len);
        (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
    };
    for c in &carded {
        crate::shadow::patch::register(&c.shadow);
    }
    crate::shadow::patch::register(&plain.0);
    let stale_before = crate::shadow::skipcheck::totals(crate::shadow::skipcheck::Skip::Prop)[3];
    let bits = prop::MODE_BIT | prop::ALIAS_BIT;
    let stop = AtomicBool::new(false);
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let still = std::sync::RwLock::new(());
    let (fly_to, flights) = std::sync::mpsc::channel::<(Vec<(usize, usize)>, u32)>();
    let mut ahead_seen = 0usize;
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (stop, still) = (&stop, &still);
            // (Through the view of its own, at the other view of the pages.)
            let through = if layout == Layout::View { views[t] } else { region };
            s.spawn(move || {
                let mut random = Random(0x9999_1234_0000_0001 + t as u64 * 0x1111);
                let mut value = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    {
                        let _moving = still.read().unwrap();
                        for _ in 0..3 {
                            value += 1;
                            // (The dwords the flights write are the eighth of each eight that the title's threads leave alone.)
                            let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                            title_write(through + at, value);
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
            });
        }
        {
            let (a, stop) = (&carded[0], &stop);
            s.spawn(move || {
                let _stop = Stop(stop);
                while let Ok((ranges, _value)) = flights.recv() {
                    land(a, &ranges, bits);
                    a.flying.store(false, Ordering::Release);
                }
            });
        }
        let _stop = Stop(&stop);
        let mut random = Random(0x1BAD_B002_2345_6789);
        let check = |round: usize, random: &mut Random, quiet: bool| {
            let a = &carded[0];
            if a.shadow.writes_pending() {
                let mut runs = usize::MAX;
                assert!(!a.shadow.merge_under_writes(a.start, a.len, &mut runs), "round {round}");
            }
            let mut ranges = Vec::new();
            for (shadow, start, len) in [
                (&carded[0].shadow, carded[0].start, carded[0].len),
                (&carded[1].shadow, twin_start, twin_len),
                (&plain.0, plain.1, plain.2),
            ] {
                // All of it, or a part.
                let (from, n) = match random.below(3) {
                    _ if quiet => (0, len),
                    0 => (0, len),
                    1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                    _ => {
                        let from = random.below(len / 4) * 4;
                        (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                    }
                };
                ranges.push((shadow.clone(), start + from, n));
            }
            submission(&ranges, 1 + random.below(3));
            step(&[&carded[0], &carded[1]]);
        };
        let mut value = 1u32;
        check(0, &mut random, true);
        for round in 0..rounds {
            carded[1].shadow.learn_now();
            plain.0.learn_now();
            check(round, &mut random, false);
            // The flight of this submission: its shaders' writes.
            let a = &carded[0];
            if !a.flying.swap(true, Ordering::Acquire) {
                value += 1;
                let mut ranges: Vec<(usize, usize)> = Vec::new();
                let first = random.below(6) * PAGE / 2;
                for k in 0..2 {
                    let from = first + k * 9 * PAGE + 4 * random.below(9000);
                    let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(a.len);
                    if from < to {
                        ranges.push((from, to));
                    }
                }
                for &(from, to) in &ranges {
                    a.shadow.writing(a.start + from, to - from);
                }
                {
                    let mut card = a.card.lock().unwrap();
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| at % 32 == 4 * a.class) {
                            card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                fly_to.send((ranges, value)).unwrap();
            }
            let blocks = twin_start / BLOCK..=(twin_start + twin_len - 1) / BLOCK;
            ahead_seen += blocks.filter(|&b| carded[1].shadow.is_ahead(b)).count();
            if round % 20 != 19 {
                continue;
            }
            // Still: no flight in the air, no title write.
            let _still = still.write().unwrap();
            while a.flying.load(Ordering::Acquire) {
                assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                std::thread::yield_now();
            }
            check(round, &mut random, true);
            // (A second look at the still memory: what the first left ahead is made on the card.)
            check(round, &mut random, true);
            // The check of what the propagation leaves out looks at every block that is ahead (against the source).
            carded[1]
                .shadow
                .look_ahead_blocks(twin_start, twin_start + twin_len, crate::watch::asked_so_far());
            let first = |x: &[u8], y: &[u8]| x.iter().zip(y).position(|(p, q)| p != q);
            for c in &carded {
                assert_eq!(
                    first(&c.card.lock().unwrap().2, bytes(c.start, c.len)),
                    None,
                    "{layout:?} round {round}: the card side of the copy of class {}",
                    c.class
                );
            }
            assert_eq!(
                first(bytes(carded[0].data, LEN), bytes(region, LEN)),
                None,
                "{layout:?} round {round}: the source's CPU side"
            );
            // The twin's CPU side, in each block of it that is not ahead (the part of the block the twin covers).
            let twin = &carded[1];
            for block in twin_start / BLOCK..=(twin_start + twin_len - 1) / BLOCK {
                if !twin.shadow.is_ahead(block) {
                    let (lo, hi) = ((block * BLOCK).max(twin_start), ((block + 1) * BLOCK).min(twin_start + twin_len));
                    assert_eq!(
                        first(bytes(twin.data + (lo - twin_start), hi - lo), bytes(lo, hi - lo)),
                        None,
                        "{layout:?} round {round}: the twin's CPU side, block {block:#x}, which is not ahead"
                    );
                }
            }
            assert_eq!(
                first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)),
                None,
                "{layout:?} round {round}: the copy in the PC's memory"
            );
        }
        drop(fly_to);
    });
    // (Seen ahead at a moment after a round, or only given: a refresh of whole pages takes a block before the round ends.)
    // (With the lane acting every submission refreshes the twin's blocks the moment after a landing's note, so the twin has taken
    // them by the time the job offers them (a stamp at or above the note: REVIEW79 S1.1) and is given few or none: the tests above give
    // the blocks deterministically in each layout; here the count is said.)
    let given = carded[1].shadow.ahead_given();
    eprintln!("{layout:?}: the twin was given {given} blocks, seen ahead at {ahead_seen} moments");
    assert!(
        crate::dirtylane::acting() || ahead_seen > 0 || given > 0,
        "{layout:?}: the landings never gave the twin a block: the test proves nothing"
    );
    assert_eq!(
        crate::shadow::skipcheck::totals(crate::shadow::skipcheck::Skip::Prop)[3],
        stale_before,
        "{layout:?}: the check found a block the twin was given that is not title memory's"
    );
}

/// The twin has the source's span.
#[test]
fn landings_title_writes_and_propagating_refreshes_at_once() {
    stress(Layout::Same);
}

/// The twin covers part of the source, from the middle of a block to the middle of another.
#[test]
fn landings_title_writes_and_propagating_refreshes_at_once_with_a_twin_over_part_of_the_source() {
    stress(Layout::Part);
}

/// The twin is at another view of the same pages; the title writes through both views.
#[test]
fn landings_title_writes_and_propagating_refreshes_at_once_with_a_twin_at_another_view() {
    stress(Layout::View);
}

/// REVIEW85 S2-1: the sync list moves the source of a pair COMMON -> COPY_SOURCE -> COMMON, so the route books it as WRITTEN (a reader of
/// it on the other queue is waited for) unless `VICTORY_LAND_PROPAGATE_SRC_READ=1` asks for the cheaper booking; a copy that is a
/// destination of any pair, or that the call sends to as well, is written in either case.
#[test]
fn a_propagation_books_its_source_as_written_unless_asked_to_read_it() {
    use crate::host::lanes::Footprint;
    let (a, b, c) = (
        Carded::new(title(4 * PAGE, false), 4 * PAGE, 0),
        Carded::new(title(4 * PAGE, false), 4 * PAGE, 0),
        Carded::new(title(4 * PAGE, false), 4 * PAGE, 0),
    );
    let pair = |s: &Carded, d: &Carded| prop::Given { src: s.shadow.clone(), dst: d.shadow.clone(), src_at: 0, at: 0, len: PAGE as u64, alias: false };
    // What a flight of the other queue that reads the source's card side books.
    let reader = |c: &Carded| {
        let mut fp = Footprint::default();
        fp.card_read(c.shadow.id(), 0, u32::MAX);
        fp.sealed()
    };
    let booked = |only_read: &[u64], c: &Carded| {
        let mut fp = Footprint::default();
        fp.synced(c.shadow.id(), only_read);
        fp.sealed()
    };
    // Default: both copies are named in the call (so the plan keeps them), none is only read: the other queue's reader of the source
    // is waited for, and so is its writer; the destination is written.
    let given = vec![pair(&a, &b)];
    let mut dirty: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    let only_read = prop::book(&mut dirty, &given, false);
    assert!(only_read.is_empty(), "the default books the source written");
    assert_eq!(dirty.len(), 2, "both copies are named in the call");
    assert!(booked(&only_read, &a).conflicts(&reader(&a)), "a reader of the source on the other queue is waited for");
    assert!(booked(&only_read, &b).conflicts(&reader(&b)));
    // The switch: the source is only read, the flights that write it are waited for and the readers are not; the destination is written.
    let mut dirty: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    let only_read = prop::book(&mut dirty, &given, true);
    assert_eq!(only_read, vec![a.shadow.id()]);
    assert!(!booked(&only_read, &a).conflicts(&reader(&a)));
    let mut writer = Footprint::default();
    writer.card_write(a.shadow.id(), 0, u32::MAX);
    assert!(booked(&only_read, &a).conflicts(&writer.sealed()), "a flight that writes the source is still waited for");
    assert!(booked(&only_read, &b).conflicts(&reader(&b)), "the destination is written");
    // A source that is the destination of another pair, or that the call sends to as well, is written even with the switch.
    let chain = vec![pair(&a, &b), pair(&c, &a)];
    let mut dirty: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    let only_read = prop::book(&mut dirty, &chain, true);
    assert_eq!(only_read, vec![c.shadow.id()], "a is a destination too: written");
    let mut dirty = vec![(a.shadow.clone(), vec![(0usize, 16usize)])];
    let only_read = prop::book(&mut dirty, &given, true);
    assert!(only_read.is_empty(), "the call sends to the source: written");
    assert_eq!(dirty.len(), 2);
    assert_eq!(dirty[0].1, vec![(0, 16)], "what the call sends is not touched");
}

/// `VICTORY_PROP_READBACK=1`: the card's bytes of a pair, read back right after the copy, are compared with the source's CPU bytes
/// taken when the list was recorded (`crate::host::propcheck`). The card is played as in the other tests here (vectors): a copy at
/// the right place passes, the same copy at a shifted offset of the twin, over the wrong bytes or never made is a MISMATCH at the first
/// byte that is another, and a source that moved on since the list was recorded says nothing.
#[test]
fn the_readback_of_a_propagated_block_finds_a_copy_that_went_to_the_wrong_place() {
    use crate::host::propcheck::{Verdict, judge};
    // A source whose CPU side holds the landed bytes (a pattern with no repeats within a block), and the twin over part of it (starts
    // 5 pages into a 8-page source, so the offsets of the two differ).
    let region = title(12 * PAGE, false);
    let a = Carded::new(region, 8 * PAGE, 0);
    let b = Carded::new(region + 5 * PAGE, 6 * PAGE, 0);
    let pattern = |i: usize| (i.wrapping_mul(2_654_435_761) >> 13) as u8;
    for i in 0..a.len {
        // SAFETY: the test's own memory.
        unsafe { *(a.data as *mut u8).add(i) = pattern(i) };
    }
    a.card.lock().unwrap().2.iter_mut().enumerate().for_each(|(i, x)| *x = pattern(i));
    // The pair the landing queued for block 6 of the source: the twin's block 1.
    let g = prop::Given { src: a.shadow.clone(), dst: b.shadow.clone(), src_at: (6 * PAGE) as u64, at: PAGE as u64, len: PAGE as u64, alias: false };
    let expect = g.src.cpu_bytes(g.src_at, g.len).expect("inside the source");
    assert_eq!(expect[..16], (0..16).map(|i| pattern(6 * PAGE + i)).collect::<Vec<u8>>()[..]);
    let copy = |at: usize| {
        // The card: the source's card bytes over the twin's, `at` bytes from where the pair says.
        let from = a.card.lock().unwrap().2[g.src_at as usize..(g.src_at + g.len) as usize].to_vec();
        let mut card = b.card.lock().unwrap();
        let n = from.len().min(card.2.len() - g.at as usize - at);
        card.2[g.at as usize + at..g.at as usize + at + n].copy_from_slice(&from[..n]);
    };
    let window = |c: &Carded, at: u64| c.card.lock().unwrap().2[at as usize..(at + g.len) as usize].to_vec();
    let now = g.src.cpu_bytes(g.src_at, g.len).unwrap();
    // The copy as the pair says: equal.
    copy(0);
    assert_eq!(judge(&expect, &now, &window(&a, g.src_at), &window(&b, g.at)), Verdict::Equal);
    // The same copy 64 bytes late in the twin: the first byte of the window is the twin's own (older) byte.
    b.card.lock().unwrap().2[g.at as usize..(g.at + g.len) as usize].fill(0xEE);
    copy(64);
    assert!(matches!(judge(&expect, &now, &window(&a, g.src_at), &window(&b, g.at)), Verdict::Mismatch(0)));
    // The copy never made (the card is given the block by nobody): a mismatch where the pattern is not 0xEE.
    b.card.lock().unwrap().2[g.at as usize..(g.at + g.len) as usize].fill(0xEE);
    let Verdict::Mismatch(k) = judge(&expect, &now, &window(&a, g.src_at), &window(&b, g.at)) else {
        panic!("a block the card was never given is a mismatch");
    };
    assert_eq!(k, expect.iter().position(|&x| x != 0xEE).unwrap());
    // A flight wrote the source's card again after the landing and the pair took it along: the twin has what the source's card has.
    {
        let mut card = a.card.lock().unwrap();
        card.2[g.src_at as usize + 10..g.src_at as usize + 20].fill(0x11);
    }
    copy(0);
    assert_eq!(judge(&expect, &now, &window(&a, g.src_at), &window(&b, g.at)), Verdict::SourceAhead);
    // ... and a refresh took the source's block again (its CPU side is not what it was): nothing is said of a block that differs.
    // SAFETY: the test's own memory.
    unsafe { *(a.data as *mut u8).add(g.src_at as usize + 3) ^= 0xff };
    let later = g.src.cpu_bytes(g.src_at, g.len).unwrap();
    b.card.lock().unwrap().2[g.at as usize..(g.at + g.len) as usize].fill(0xEE);
    assert_eq!(judge(&expect, &later, &window(&a, g.src_at), &window(&b, g.at)), Verdict::SourceChanged);
    // The window is bounded by the copy: a read past its end is no bytes.
    assert!(g.src.cpu_bytes(a.len as u64 - 8, 16).is_none());
}

use super::*;
use crate::shadow::Shadow;
use crate::wide::{Forced, force, notes};

const PIECE: usize = 64 << 10;
const LEN: usize = 40 << 20;

/// A copy of `LEN` bytes of title memory in the card's memory, with no buffer behind it (never let go), from a start that
/// is a piece.
fn copy(at: usize) -> std::sync::Arc<Shadow> {
    let one = card_copy(at);
    // (As the heap's window is: what shaders store and nobody declares stays, `Shadow::keep_stores`.)
    one.keep_stores();
    one
}

/// A copy in the card's memory that does not keep the shaders' stores: a refresh of it sends whole pages.
fn card_copy(at: usize) -> std::sync::Arc<Shadow> {
    let data = Box::leak(vec![0u8; LEN].into_boxed_slice()).as_mut_ptr();
    Shadow::unbacked(at as u64, data, LEN as u64, true)
}

/// What the steps of `list` declare written, in order.
fn declared(list: &HostList) -> Vec<(usize, usize)> {
    list.deferred()
        .copies
        .iter()
        .filter_map(|step| match step {
            Step::GpuWrite(_, at, len) => Some((*at, *at + *len)),
            _ => None,
        })
        .collect()
}

/// A shader range of 40 MiB of a copy in the card's memory is declared as the runs of the pieces found written, when the
/// switch is on and the copy has been learned; whole, as before, otherwise (a range under the least, a copy that is not
/// in the card's memory); the same declaration made again adds no step until a piece is found; the check says what was left
/// out.
#[test]
fn a_big_range_is_declared_as_the_runs_of_the_pieces_found_written() {
    let Some(host) = host() else {
        return;
    };
    let start = 0x2_0000_0000usize;
    let p = |n: usize| start + n * PIECE;
    let one = copy(start);
    let _forced = force(Forced {
        on: true,
        check: false,
        warm: Some(0),
        least: Some(1 << 20),
    });
    let list = host.new_list().unwrap();
    // Nothing found yet: nothing of the range is declared.
    one.shader_writes(&list, start as u64, LEN as u64);
    assert!(
        declared(&list).is_empty(),
        "nothing is noted: nothing is declared"
    );
    // Found by the compare: pieces 5 and 6, 9, 100 (a look finds them, `late`, or a declaration, not).
    {
        let mut found = notes();
        found.found(&one, 5 * PIECE, 7 * PIECE, false);
        found.found(&one, 9 * PIECE + 8, 9 * PIECE + 16, false);
        found.found(&one, 100 * PIECE, 100 * PIECE + 1, false);
    }
    one.shader_writes(&list, start as u64, LEN as u64);
    assert_eq!(
        declared(&list),
        [(p(5), p(7)), (p(9), p(10)), (p(100), p(101))]
    );
    // Declared again, a thousand times: the same steps.
    for _ in 0..1000 {
        one.shader_writes(&list, start as u64, LEN as u64);
    }
    assert_eq!(declared(&list).len(), 3);
    // A view of the middle of the range: the pieces in it, cut to it.
    one.shader_writes(&list, (p(6) + 4096) as u64, (20 * PIECE) as u64);
    // (The run of piece 9 was declared as it is: once.)
    assert_eq!(declared(&list)[3..], [(p(6) + 4096, p(7))]);
    // A piece is found: what is declared the next time has it, and the declared runs the list holds are the union.
    notes().found(&one, 50 * PIECE, 51 * PIECE, true);
    one.shader_writes(&list, start as u64, LEN as u64);
    let mut now = declared(&list);
    now.sort_unstable();
    now.dedup();
    assert!(
        now.contains(&(p(50), p(51))),
        "the new piece is declared: {now:?}"
    );
    // What the submission declares (one list, each range once): the runs, and the declared ranges of the copy cover them.
    let all = crate::host::landing::declared_writes(&[&list]);
    assert_eq!(all.len(), 1);
    let ranges = &all[0].1;
    for piece in [5, 6, 9, 50, 100] {
        assert!(
            ranges.iter().any(|r| r.0 <= p(piece) && p(piece) < r.1),
            "piece {piece} is declared"
        );
    }
    for piece in [0, 4, 7, 8, 10, 49, 51, 99, 101, 600] {
        assert!(
            !ranges.iter().any(|r| r.0 <= p(piece) && p(piece) < r.1),
            "piece {piece} is left out"
        );
    }
    // Under the least: whole. (As a copy that is not in the card's memory is.)
    let small = host.new_list().unwrap();
    one.shader_writes(&small, start as u64, (512 << 10) as u64);
    assert_eq!(declared(&small), [(start, start + (512 << 10))]);
    let plain = {
        let data = Box::leak(vec![0u8; LEN].into_boxed_slice()).as_mut_ptr();
        Shadow::unbacked(0x3_0000_0000, data, LEN as u64, false)
    };
    let plain_list = host.new_list().unwrap();
    plain.shader_writes(&plain_list, 0x3_0000_0000, LEN as u64);
    assert_eq!(
        declared(&plain_list),
        [(0x3_0000_0000, 0x3_0000_0000 + LEN)]
    );
    // The ranges the host writes itself are exact, never narrowed.
    let exact = host.new_list().unwrap();
    one.gpu_writes(&exact, start as u64, LEN as u64);
    assert_eq!(declared(&exact), [(start, start + LEN)]);
}

/// With the check on, what the declaration left out of the range goes to the compare: the parts between the runs, each
/// once, nothing that is declared.
#[test]
fn the_check_compares_what_the_declaration_left_out() {
    let Some(host) = host() else {
        return;
    };
    let start = 0x4_0000_0000usize;
    let p = |n: usize| start + n * PIECE;
    let one = copy(start);
    let _forced = force(Forced {
        on: true,
        check: true,
        warm: Some(0),
        least: Some(1 << 20),
    });
    // (The copy is known to `crate::wide` by the first declaration of a big range of it.)
    let first = host.new_list().unwrap();
    one.shader_writes(&first, start as u64, (20 * PIECE) as u64);
    notes_for(&one, &[(2, 3), (10, 12)]);
    let list = host.new_list().unwrap();
    one.shader_writes(&list, start as u64, (20 * PIECE) as u64);
    // Twice: the same rests once.
    one.shader_writes(&list, start as u64, (20 * PIECE) as u64);
    let rests = HostList::wide_rest_of(&[&list]);
    let spans: Vec<(usize, usize)> = rests.iter().map(|r| (r.1, r.1 + r.2)).collect();
    assert_eq!(spans, [(p(0), p(2)), (p(3), p(10)), (p(12), p(20))]);
    // The submission declares piece 6 as well (a fill, say): the rest is cut around it, and the piece is looked at once.
    let declared_too = vec![(
        one.clone(),
        vec![(p(2), p(3)), (p(10), p(12)), (p(6) + 100, p(6) + 200)],
    )];
    let cut = crate::wide::rest(rests, &declared_too);
    let cut: Vec<(usize, usize)> = cut.iter().map(|r| (r.1, r.1 + r.2)).collect();
    assert_eq!(
        cut,
        [(p(0), p(2)), (p(3), p(6)), (p(7), p(10)), (p(12), p(20))]
    );
}

fn notes_for(copy: &std::sync::Arc<Shadow>, pieces: &[(usize, usize)]) {
    let mut found = notes();
    for &(from, to) in pieces {
        found.found(copy, from * PIECE, to * PIECE, false);
    }
}

/// A big card copy that does not keep the shaders' stores is never narrowed, however much of it was found written and
/// however long it was learned: the refresh of a copy that sends whole pages would put title bytes over what a shader
/// stored in a piece the declaration left out. It is declared whole, each time; once it keeps stores it is narrowed.
#[test]
fn a_big_copy_that_does_not_keep_stores_is_never_narrowed() {
    let Some(host) = host() else {
        return;
    };
    let start = 0x5_0000_0000usize;
    let p = |n: usize| start + n * PIECE;
    let one = card_copy(start);
    assert!(!one.keeps_stores());
    let _forced = force(Forced {
        on: true,
        check: false,
        warm: Some(0),
        least: Some(1 << 20),
    });
    for round in 0..3 {
        // Pieces found written, as the compare would say, however many times.
        notes_for(&one, &[(5, 7), (9, 10)]);
        let list = host.new_list().unwrap();
        one.shader_writes(&list, start as u64, LEN as u64);
        assert_eq!(
            declared(&list),
            [(start, start + LEN)],
            "round {round}: whole, not the runs of the noted pieces"
        );
    }
    // (It was never learned either: the compare's notes of a copy `crate::wide` knows nothing of are dropped.)
    // The same copy once it keeps stores (the structure builder opened it): learned and narrowed from then on.
    one.keep_stores();
    one.shader_writes(&host.new_list().unwrap(), start as u64, LEN as u64);
    notes_for(&one, &[(5, 7), (9, 10)]);
    let list = host.new_list().unwrap();
    one.shader_writes(&list, start as u64, LEN as u64);
    let mut now = declared(&list);
    now.sort_unstable();
    assert_eq!(now, [(p(5), p(7)), (p(9), p(10))]);
}

/// A copy freed and made anew at the same address begins warm: it is declared whole until it has been learned again,
/// whatever the old copy had found, and a list's memory of a declaration of the old one does not stand in for it.
#[test]
fn a_copy_made_anew_at_the_same_address_begins_whole() {
    let Some(host) = host() else {
        return;
    };
    let start = 0x6_0000_0000usize;
    let p = |n: usize| start + n * PIECE;
    let _forced = force(Forced {
        on: true,
        check: false,
        warm: Some(50),
        least: Some(1 << 20),
    });
    let old = copy(start);
    // Learned: warm for a while, pieces found, then more frames than the warm-up.
    let list = host.new_list().unwrap();
    old.shader_writes(&list, start as u64, LEN as u64);
    assert_eq!(declared(&list), [(start, start + LEN)], "warm: whole");
    notes_for(&old, &[(5, 7), (9, 10)]);
    for _ in 0..30 {
        crate::frame::test_advance();
    }
    old.shader_writes(&list, start as u64, LEN as u64);
    for _ in 0..30 {
        crate::frame::test_advance();
    }
    let learned = host.new_list().unwrap();
    old.shader_writes(&learned, start as u64, LEN as u64);
    let mut now = declared(&learned);
    now.sort_unstable();
    assert_eq!(
        now,
        [(p(5), p(7)), (p(9), p(10))],
        "the old copy is narrowed"
    );
    // The same list, the same range, the same generation of notes: a new copy at the same address (and so the same
    // range) must still declare, and whole.
    let new = copy(start);
    assert_ne!(new.id(), old.id());
    new.shader_writes(&learned, start as u64, LEN as u64);
    assert_eq!(
        declared(&learned).last().copied(),
        Some((start, start + LEN)),
        "the new copy is declared whole in the list that held the old one's runs"
    );
    let fresh = host.new_list().unwrap();
    new.shader_writes(&fresh, start as u64, LEN as u64);
    assert_eq!(declared(&fresh), [(start, start + LEN)]);
    // Pieces found of the old copy say nothing of the new one (the compare's notes are of the copy asked about).
    assert!(
        !declared(&fresh).iter().any(|r| r.1 - r.0 < LEN),
        "no narrowed run for the new copy"
    );
}

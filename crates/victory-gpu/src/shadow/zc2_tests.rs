//! perf/zc2 (`VICTORY_INPLACE_WRITES`, `VICTORY_ZEROCOPY_CHECK`, [`crate::zcwrite`]): shader writes into title memory in
//! place. The oracle's shadow copy of a piece of an in-place buffer, on the software adapter's heap over memory of the
//! test's own: a write nobody declared is told in a GPU-only buffer, a write a declared flight landed on is not, a piece a
//! flight in the air declares is left alone until it lands.

use super::{Arc, Shadow};
use crate::zcwrite::{self, testing};
use windows_sys::Win32::System::Memory as mem;

const K64: usize = 64 << 10;

/// Private memory of the test's own, `pages` of 64 KiB, filled with `byte`.
fn region(pages: usize, byte: u8) -> usize {
    // SAFETY: an allocation of the test's own, released by it.
    unsafe {
        let base = mem::VirtualAlloc(
            std::ptr::null(),
            pages * K64,
            mem::MEM_RESERVE | mem::MEM_COMMIT,
            mem::PAGE_READWRITE,
        )
        .cast::<u8>();
        assert!(!base.is_null());
        std::ptr::write_bytes(base, byte, pages * K64);
        base as usize
    }
}

fn fill(at: usize, len: usize, byte: u8) {
    // SAFETY: inside the test's own allocation.
    unsafe { std::ptr::write_bytes(at as *mut u8, byte, len) };
}

/// A GPU-only (or not) title buffer of `len` bytes in place over `start`, on the software adapter; `None` without one.
fn placed(start: usize, len: usize, gpu_only: bool) -> Option<Arc<Shadow>> {
    let device = crate::inplace::tests::warp()?;
    let placed = crate::inplace::place_part(&device, start as u64, len as u64).ok()?;
    let shadow = Shadow::placed(placed, start as u64, len as u64, false);
    shadow
        .gpu_only
        .store(gpu_only, std::sync::atomic::Ordering::Release);
    Some(Arc::new(shadow))
}

fn release(shadow: Arc<Shadow>, base: usize) {
    drop(shadow);
    let freed = (0..500).any(|_| {
        // SAFETY: the test's own allocation.
        let done = !crate::inplace::pinned_in(base as u64, 1)
            && unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) } != 0;
        if !done {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        done
    });
    assert!(freed, "the heap keeps the pages");
}

/// The shadow copy the oracle keeps of an in-place GPU-only buffer: unchanged bytes are quiet; bytes that changed after
/// a flight that declared them landed are expected; bytes that changed with no flight landed on them are an undeclared
/// shader write (counted, told); a piece a flight in the air declares is not compared until it lands.
#[test]
fn the_oracle_tells_an_undeclared_write_to_a_gpu_only_buffer_in_place() {
    let _turn = crate::indirect::tests::warp_turn();
    let _on = testing::on(1, true);
    testing::forget_pieces();
    let base = region(2, 0x11);
    let Some(shadow) = placed(base, 2 * K64, true) else {
        // SAFETY: the test's own allocation, never opened.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
        return;
    };
    let range = (base, base + 2 * K64);
    let [sampled0, compared0, expected0, undeclared0, moved0, ..] = testing::oracle();

    // The flight landed: a piece is copied.
    zcwrite::sample(&[(shadow.clone(), vec![range])]);
    let [sampled, ..] = testing::oracle();
    // (A piece of the declared range and one of the whole buffer, where nobody declared anything: n pieces.)
    let n = sampled - sampled0;
    assert!(n >= 1, "pieces of the landed range are copied");

    // Nothing changed: compared, quiet.
    zcwrite::sample(&[]);
    let [_, compared, expected, undeclared, ..] = testing::oracle();
    assert_eq!(
        (compared, expected, undeclared),
        (compared0 + n, expected0, undeclared0)
    );

    // The shaders wrote and nobody declared it (the whole buffer: the piece is somewhere in it).
    fill(base, 2 * K64, 0x22);
    zcwrite::sample(&[]);
    let [_, compared, expected, undeclared, moved, _] = testing::oracle();
    assert_eq!(compared, compared0 + 2 * n);
    assert_eq!(
        undeclared,
        undeclared0 + n,
        "bytes of a GPU-only buffer changed with no flight landed on them"
    );
    assert_eq!((expected, moved), (expected0, moved0));

    // The same change after a flight that declared it landed on it: expected, and the copy follows.
    fill(base, 2 * K64, 0x33);
    zcwrite::expected(&[range]);
    zcwrite::sample(&[]);
    let [_, _, expected, undeclared, ..] = testing::oracle();
    assert_eq!((expected, undeclared), (expected0 + n, undeclared0 + n));
    zcwrite::sample(&[]);
    assert_eq!(
        testing::oracle()[3],
        undeclared0 + n,
        "the copy took the bytes: quiet again"
    );

    // A flight in the air declares the buffer: the piece is not looked at until it lands, whatever the bytes do.
    let flight = 9_200_001;
    zcwrite::in_flight(flight, vec![range], Vec::new(), Vec::new());
    fill(base, 2 * K64, 0x44);
    let before = testing::oracle();
    zcwrite::sample(&[]);
    assert_eq!(
        testing::oracle()[1],
        before[1],
        "not compared while a flight declares it"
    );
    zcwrite::take_landed(&[flight]);
    zcwrite::expected(&[range]);
    zcwrite::sample(&[]);
    let after = testing::oracle();
    assert_eq!(
        (after[2], after[3]),
        (before[2] + n, before[3]),
        "landed: expected, not undeclared"
    );

    testing::forget_pieces();
    release(shadow, base);
}

/// A buffer the title's CPU writes (not GPU-only) is told apart: the change is counted, not warned of.
#[test]
fn a_change_in_a_buffer_the_cpu_writes_is_counted_apart() {
    let _turn = crate::indirect::tests::warp_turn();
    let _on = testing::on(1, true);
    testing::forget_pieces();
    let base = region(1, 0x55);
    let Some(shadow) = placed(base, K64, false) else {
        // SAFETY: the test's own allocation, never opened.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
        return;
    };
    let [_, _, _, undeclared0, moved0, _] = testing::oracle();
    let sampled0 = testing::oracle()[0];
    zcwrite::sample(&[(shadow.clone(), vec![(base, base + K64)])]);
    let n = testing::oracle()[0] - sampled0;
    assert!(n >= 1);
    fill(base, K64, 0x66);
    zcwrite::sample(&[]);
    let [_, _, _, undeclared, moved, _] = testing::oracle();
    assert_eq!((undeclared, moved), (undeclared0, moved0 + n));
    testing::forget_pieces();
    release(shadow, base);
}

/// ZC3: the oracle keeps where a declaration came from. A change that the shaders' own declarations explain is "expected"; one
/// that only the whole-view over-declaration of a picking shader explains is counted apart (it used to be "expected" too, and
/// masked an undeclared second writer inside the views); one nothing explains in a GPU-only buffer is still told.
#[test]
fn a_change_only_a_picked_view_explains_is_counted_apart_from_a_declared_one() {
    let _turn = crate::indirect::tests::warp_turn();
    let _on = testing::on(1, true);
    testing::forget_pieces();
    let base = region(2, 0x11);
    let Some(shadow) = placed(base, 2 * K64, true) else {
        // SAFETY: the test's own allocation, never opened.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
        return;
    };
    let range = (base, base + 2 * K64);
    let [sampled0, _, expected0, undeclared0, ..] = testing::oracle();
    let picked0 = testing::picked_changes();
    zcwrite::sample(&[(shadow.clone(), vec![range])]);
    let n = testing::oracle()[0] - sampled0;
    assert!(n >= 1);
    // Bytes change; only the over-declaration of a view landed on them.
    fill(base, 2 * K64, 0x22);
    zcwrite::expected_picked(&[range]);
    zcwrite::sample(&[]);
    let [_, _, expected, undeclared, ..] = testing::oracle();
    assert_eq!(
        testing::picked_changes(),
        picked0 + n,
        "told apart: only a picked view explains it"
    );
    assert_eq!(
        (expected, undeclared),
        (expected0, undeclared0),
        "neither expected nor an undeclared write"
    );
    // A shader's own declaration explains it: expected, as before.
    fill(base, 2 * K64, 0x33);
    zcwrite::expected(&[range]);
    zcwrite::expected_picked(&[range]);
    zcwrite::sample(&[]);
    let [_, _, expected, undeclared, ..] = testing::oracle();
    assert_eq!(
        (expected, undeclared, testing::picked_changes()),
        (expected0 + n, undeclared0, picked0 + n)
    );
    // Nothing explains it: told.
    fill(base, 2 * K64, 0x44);
    zcwrite::sample(&[]);
    assert_eq!(testing::oracle()[3], undeclared0 + n);
    testing::forget_pieces();
    release(shadow, base);
}

/// ZC3: the unordered views the heap shows of an in-place buffer go with their slots. A slot written again takes its old
/// view away, a slot that went does, a draw's table's is left alone, a pass over a whole heap forgets only that heap's.
#[test]
fn a_view_whose_slot_left_is_not_declared_any_more() {
    let _turn = crate::indirect::tests::warp_turn();
    let _on = testing::on(1, false);
    let base = region(1, 0x11);
    let Some(shadow) = placed(base, K64, true) else {
        // SAFETY: the test's own allocation, never opened.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
        return;
    };
    let (heap_a, heap_b) = (0x1111usize, 0x2222usize);
    let view =
        |from: usize, to: usize| zcwrite::Slot::Unordered(shadow.clone(), from as u64, to as u64);
    let mine = || -> Vec<(usize, usize)> {
        zcwrite::picked_ranges()
            .into_iter()
            .filter(|(copy, ..)| Arc::ptr_eq(copy, &shadow))
            .map(|(_, at, len)| (at, at + len))
            .collect()
    };
    zcwrite::shown(
        heap_a,
        vec![
            (1, view(base, base + 0x100)),
            (2, view(base + 0x1000, base + 0x1100)),
        ],
        true,
    );
    zcwrite::shown(heap_b, vec![(1, view(base + 0x8000, base + 0x8100))], true);
    assert_eq!(
        mine(),
        [
            (base, base + 0x100),
            (base + 0x1000, base + 0x1100),
            (base + 0x8000, base + 0x8100)
        ]
    );
    // Slot 1 of heap A is written again and shows another place: the old view is not declared any more.
    zcwrite::shown(heap_a, vec![(1, view(base + 0x2000, base + 0x2100))], false);
    assert_eq!(
        mine(),
        [
            (base + 0x1000, base + 0x1100),
            (base + 0x2000, base + 0x2100),
            (base + 0x8000, base + 0x8100)
        ]
    );
    // Slot 2 went (shows nothing): its view goes.
    zcwrite::shown(heap_a, vec![(2, zcwrite::Slot::Other)], false);
    assert_eq!(
        mine(),
        [
            (base + 0x2000, base + 0x2100),
            (base + 0x8000, base + 0x8100)
        ]
    );
    // A draw's table makes slot 1 now: what it showed is left as it was.
    zcwrite::shown(heap_a, vec![(1, zcwrite::Slot::Tabled)], false);
    assert_eq!(
        mine(),
        [
            (base + 0x2000, base + 0x2100),
            (base + 0x8000, base + 0x8100)
        ]
    );
    // A pass over all of heap A that finds one slot: the others of A go, heap B's stays.
    zcwrite::shown(heap_a, vec![(5, view(base + 0x4000, base + 0x4100))], true);
    assert_eq!(
        mine(),
        [
            (base + 0x4000, base + 0x4100),
            (base + 0x8000, base + 0x8100)
        ]
    );
    zcwrite::shown(heap_a, Vec::new(), true);
    zcwrite::shown(heap_b, Vec::new(), true);
    assert!(mine().is_empty());
    release(shadow, base);
}

/// ZC3, S3-8 (1): a submission registers its flight with `flight_declared` and the landing takes it out with `land`, the two
/// calls `send_late` and `relay_land` make: a step of ours that reads the range waits in between and goes on after; what the
/// flight writes into title memory when it lands holds a later read until its number has finished, whichever way the flight
/// went out of the air.
#[test]
fn a_flight_declared_by_the_submission_is_taken_out_of_the_air_by_its_landing() {
    let _turn = crate::indirect::tests::warp_turn();
    let _on = testing::on(1, false);
    let base = region(1, 0x11);
    let Some(shadow) = placed(base, K64, true) else {
        // SAFETY: the test's own allocation, never opened.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
        return;
    };
    let number = 9_600_001u64;
    let back = vec![(shadow.clone(), vec![(base + 0x100, base + 0x200)])];
    let origin = zcwrite::Origin {
        precise: vec![(base + 0x100, base + 0x200)],
        reads: vec![(base + 0x4000, base + 0x4100)],
        lands: vec![(base + 0x8000, base + 0x8010)],
        ..Default::default()
    };
    zcwrite::flight_declared(number, &back, origin);
    assert!(
        zcwrite::host_read_waits(base + 0x180, base + 0x190),
        "in the air: a step that reads it waits"
    );
    assert!(
        zcwrite::write_waits(base + 0x4010, base + 0x4020),
        "what it reads: a CPU write there waits"
    );
    assert!(
        zcwrite::lands_hold(&[(base + 0x8008, base + 0x8009)]),
        "what it lands: a later read waits"
    );
    assert!(
        !zcwrite::lands_hold(&[(base + 0x180, base + 0x190)]),
        "(what it writes with shaders is the card's order, not a landing's)"
    );
    // The landing, as `relay_land` calls it.
    zcwrite::land(&[number]);
    assert!(
        !zcwrite::host_read_waits(base + 0x180, base + 0x190),
        "landed: the step goes on"
    );
    assert!(
        !zcwrite::write_waits(base + 0x4010, base + 0x4020),
        "landed: the write goes on"
    );
    // (The landing's read-backs come after `land`: the target stands until the number has finished.)
    assert!(
        zcwrite::lands_hold(&[(base + 0x8008, base + 0x8009)])
            || crate::host::submissions().1 >= number
    );
    drop(back);
    release(shadow, base);
}

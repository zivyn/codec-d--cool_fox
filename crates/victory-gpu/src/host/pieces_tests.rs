//! `VICTORY_REFRESH_PIECES` (`host/pieces.rs`): the plan (what the pieces are, their order, that a long span is cut and
//! the cut covers it), the claims (the copies' limit, nothing lost or run twice), and the bytes (what the pieces refresh
//! is what the title's memory holds, with writers running, as the serial walk leaves the copy).

use super::pieces::{self, Kind, Plan, Run};
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n.max(1)
    }
}

/// One asking at a time (it is one for the process): the lock of the other tests of the refreshes.
use super::refresh_tests::ONE;

fn region(pages: usize) -> usize {
    // SAFETY: memory of ours, released by the test that asks for it.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    at
}

/// A copy of `[start, start + len)` of title memory and the bytes it keeps.
struct Held {
    shadow: Arc<Shadow>,
    side: Vec<u8>,
    start: usize,
    len: usize,
}

fn held(start: usize, len: usize) -> Held {
    let mut side = vec![0u8; len];
    let shadow = Shadow::unbacked(start as u64, side.as_mut_ptr(), len as u64, false);
    Held {
        shadow,
        side,
        start,
        len,
    }
}

/// Copies of no memory at all, at addresses of their own, for the plans (nothing of them is read).
fn fakes(count: usize) -> Vec<Arc<Shadow>> {
    static DATA: [u8; 8] = [0; 8];
    (0..count)
        .map(|i| {
            Shadow::unbacked(
                ((1usize << 32) + i * (1 << 28)) as u64,
                DATA.as_ptr().cast_mut(),
                64 << 20,
                false,
            )
        })
        .collect()
}

/// What a plan must be, whatever it was made of: every span is in exactly one run, or cut into pieces that hold exactly its
/// range; the runs are one copy's, contiguous, in the order the spans came; the pieces go costliest first.
fn check(plan: &Plan, spans: &[(Arc<Shadow>, usize, usize)]) {
    let mut seen = vec![0u32; spans.len()];
    let mut cut: Vec<Vec<(usize, usize)>> = vec![Vec::new(); spans.len()];
    for piece in &plan.pieces {
        match piece.kind {
            Kind::Spans => {
                let run = &plan.order[piece.a as usize..(piece.a + piece.b) as usize];
                assert!(!run.is_empty());
                for pair in run.windows(2) {
                    assert!(pair[0] < pair[1], "a run is in the order the spans came");
                }
                for &span in run {
                    seen[span as usize] += 1;
                    assert!(
                        Arc::ptr_eq(&spans[span as usize].0, &spans[run[0] as usize].0),
                        "a run is of one copy"
                    );
                }
            }
            Kind::Cut => cut[piece.a as usize].push((piece.from, piece.to)),
            Kind::Texture => panic!("no textures here"),
        }
    }
    for (span, pieces) in cut.iter_mut().enumerate() {
        if pieces.is_empty() {
            continue;
        }
        assert_eq!(seen[span], 0, "a span cut is in no run");
        seen[span] += 1;
        pieces.sort_unstable();
        let (_, from, to) = plan
            .cuts
            .iter()
            .copied()
            .find(|c| c.0 == span)
            .expect("a span cut is in `cuts`");
        assert_eq!(pieces[0].0, from);
        assert_eq!(pieces.last().unwrap().1, to);
        for pair in pieces.windows(2) {
            assert_eq!(
                pair[0].1, pair[1].0,
                "the pieces of a span follow each other"
            );
            assert_eq!(pair[0].1 % PAGE, 0, "and meet at a page line");
        }
        assert!(pieces.len() >= 1 && pieces.len() <= 8);
    }
    assert!(
        seen.iter().all(|&n| n == 1),
        "every span is in one place: {seen:?}"
    );
    for pair in plan.pieces.windows(2) {
        assert!(pair[0].cost >= pair[1].cost, "costliest first");
    }
    assert_eq!(plan.cuts.len(), plan.notes.len());
}

/// A copy whose refreshes took long, and a span of it of many pages: it is cut at page lines into several pieces that
/// hold its range exactly, the first beginning where the span does and the last ending where it ends.
#[test]
fn a_huge_span_is_cut_at_page_lines_into_pieces_that_cover_it() {
    let copy = fakes(1).remove(0);
    copy.note_refresh_cost(6000);
    let (from, to) = (
        copy.span().0 as usize + 777,
        copy.span().0 as usize + 40 * PAGE + 4321,
    );
    let spans = vec![(copy.clone(), from, to)];
    let mut plan = Plan::default();
    plan.build(&spans, &[], false, 3);
    check(&plan, &spans);
    assert_eq!(plan.cuts, vec![(0, from, to)]);
    assert!(
        plan.pieces.len() >= 2 && plan.pieces.iter().all(|p| p.kind == Kind::Cut),
        "{:?}",
        plan.pieces
    );
    // A span that is cheap is one run, whole.
    let cheap = fakes(1).remove(0);
    let spans = vec![(
        cheap.clone(),
        cheap.span().0 as usize,
        cheap.span().0 as usize + 2 * PAGE,
    )];
    plan.build(&spans, &[], false, 3);
    check(&plan, &spans);
    assert!(plan.cuts.is_empty());
    assert_eq!(plan.pieces.len(), 1);
    assert_eq!(plan.pieces[0].kind, Kind::Spans);
}

/// A copy that has hundreds of narrow spans (`VICTORY_REFRESH_NARROW`) is not one job: it is runs of them, several pieces,
/// each a run in the order the spans came.
#[test]
fn a_copy_of_hundreds_of_spans_is_given_in_runs() {
    let copy = fakes(1).remove(0);
    let base = copy.span().0 as usize;
    let spans: Vec<_> = (0..500)
        .map(|i| (copy.clone(), base + i * 8192, base + i * 8192 + 4096))
        .collect();
    let mut plan = Plan::default();
    plan.build(&spans, &[], false, 2);
    check(&plan, &spans);
    assert!(plan.pieces.len() >= 4, "{} pieces", plan.pieces.len());
    assert!(
        plan.pieces
            .iter()
            .all(|p| p.kind == Kind::Spans && p.b as usize <= 64)
    );
    let all: usize = plan.pieces.iter().map(|p| p.b as usize).sum();
    assert_eq!(all, 500, "every span is in a run");
}

/// Any mix of copies, spans and costs: the plan always holds every span once, the pieces go costliest first, and the same
/// plan is made from the same flush.
#[test]
fn a_plan_holds_every_span_once_whatever_the_flush_is() {
    let copies = fakes(24);
    let mut random = Random(0x51CE_0F_F1CE_1234);
    let mut plan = Plan::default();
    for round in 0..300 {
        for copy in &copies {
            if random.below(3) == 0 {
                copy.note_refresh_cost(1 + random.below(20_000) as u64);
            }
        }
        let n = random.below(400);
        let spans: Vec<_> = (0..n)
            .map(|_| {
                let copy = &copies[random.below(copies.len())];
                let base = copy.span().0 as usize;
                let from = base + random.below(60 << 20);
                (copy.clone(), from, from + 1 + random.below(3 << 20))
            })
            .collect();
        plan.build(&spans, &[], false, 1 + random.below(4) as u32);
        check(&plan, &spans);
        let first: Vec<(u32, u32, u32, usize)> = plan
            .pieces
            .iter()
            .map(|p| (p.cost, p.copy, p.a, p.from))
            .collect();
        plan.build(&spans, &[], false, 4);
        let again: Vec<(u32, u32, u32, usize)> = plan
            .pieces
            .iter()
            .map(|p| (p.cost, p.copy, p.a, p.from))
            .collect();
        assert_eq!(first, again, "round {round}: the same flush, the same plan");
    }
}

/// Threads take pieces with `claim` and `release`: each is taken once, none is lost, and the pieces of one copy are not
/// run more than `cap` at a time (the claims only: nothing is refreshed).
#[test]
fn the_claims_run_each_piece_once_and_a_copy_in_at_most_cap_pieces() {
    for cap in [1u32, 2, 3] {
        let copies = fakes(5);
        for copy in &copies {
            copy.note_refresh_cost(9000);
        }
        let spans: Vec<_> = copies
            .iter()
            .map(|c| {
                (
                    c.clone(),
                    c.span().0 as usize,
                    c.span().0 as usize + 60 * PAGE,
                )
            })
            .collect();
        let mut plan = Plan::default();
        plan.build(&spans, &[], false, cap);
        let pieces = plan.pieces.len();
        assert!(pieces >= 5 * 2);
        let ran: Vec<AtomicU32> = (0..pieces).map(|_| AtomicU32::new(0)).collect();
        let now: Vec<AtomicU32> = (0..5).map(|_| AtomicU32::new(0)).collect();
        let most = AtomicU32::new(0);
        let plan = &plan;
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while let Some(at) = plan.claim() {
                        ran[at].fetch_add(1, Ordering::SeqCst);
                        let copy = plan.pieces[at].copy as usize;
                        let inside = now[copy].fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(inside, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_micros(300));
                        now[copy].fetch_sub(1, Ordering::SeqCst);
                        plan.release(at);
                    }
                });
            }
        });
        assert!(
            most.load(Ordering::SeqCst) <= cap,
            "cap {cap}: {} pieces of a copy at once",
            most.load(Ordering::SeqCst)
        );
        // (A thread leaves when what is left is of copies that are full: the threads that have them take those. Whatever
        // is left when all are done is taken by whoever asks.)
        while let Some(at) = plan.claim() {
            ran[at].fetch_add(1, Ordering::SeqCst);
            plan.release(at);
        }
        assert!(
            ran.iter().all(|n| n.load(Ordering::SeqCst) == 1),
            "cap {cap}: a piece was lost or run twice"
        );
        assert!(plan.claim().is_none());
    }
}

/// One huge copy is not one job: with room for two at once two of its pieces are taken together, a third waits until one
/// is released, and the one it gets is the largest left.
#[test]
fn the_pieces_of_one_huge_copy_can_be_run_together_up_to_the_cap() {
    let copy = fakes(1).remove(0);
    copy.note_refresh_cost(8000);
    let base = copy.span().0 as usize;
    let spans = vec![(copy.clone(), base, base + 48 * PAGE)];
    let mut plan = Plan::default();
    plan.build(&spans, &[], false, 2);
    assert!(plan.pieces.len() >= 3);
    let (a, b) = (
        plan.claim().expect("a first"),
        plan.claim().expect("a second, at once"),
    );
    assert_ne!(a, b);
    assert!(plan.claim().is_none(), "a third waits for a place");
    plan.release(a);
    let c = plan.claim().expect("a place is free");
    assert!(c != a && c != b);
    // The largest left: the order is the plan's.
    assert!(c > b.max(a));
    plan.release(b);
    plan.release(c);
    let mut left = 0;
    while let Some(at) = plan.claim() {
        left += 1;
        plan.release(at);
    }
    assert_eq!(2 + 1 + left, plan.pieces.len());
}

/// Writers write slots (eight bytes each, `SLOTS` to a page, each owned by one writer) and count how many times.
struct Slots {
    at: usize,
    pages: usize,
    done: Vec<AtomicU64>,
}

const SLOTS: usize = 24;

impl Slots {
    fn new(at: usize, pages: usize) -> Slots {
        Slots {
            at,
            pages,
            done: (0..pages * SLOTS).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    fn address(&self, slot: usize) -> usize {
        self.at + (slot / SLOTS) * PAGE + 4000 + (slot % SLOTS) * 2656
    }

    fn write_until(&self, writers: usize, stop: &AtomicBool) {
        std::thread::scope(|scope| {
            for w in 0..writers {
                scope.spawn(move || {
                    let mut random = Random(0x9E37_79B9_7F4A_7C15 ^ ((w as u64 + 1) << 32));
                    let mine = self.pages * SLOTS / writers;
                    while !stop.load(Ordering::Relaxed) {
                        let slot = random.below(mine) * writers + w;
                        let next = self.done[slot].load(Ordering::Relaxed) + 1;
                        // SAFETY: inside the region, which the test keeps until the writers are joined.
                        unsafe { (self.address(slot) as *mut u64).write_volatile(next) };
                        self.done[slot].store(next, Ordering::Release);
                        if next % 64 == 0 {
                            std::thread::yield_now();
                        }
                    }
                });
            }
        });
    }

    fn done_in(&self, from: usize, to: usize) -> Vec<(usize, u64)> {
        (0..self.pages * SLOTS)
            .filter(|&s| self.address(s) >= from && self.address(s) + 8 <= to)
            .map(|s| (s, self.done[s].load(Ordering::Acquire)))
            .collect()
    }
}

/// `threads` threads in `mode` take pieces of `plan` until none is left, and the spans cut are noted. Returns how many.
fn drive(plan: &Plan, spans: &[(Arc<Shadow>, usize, usize)], threads: usize, mode: u8) -> usize {
    let run = Run {
        plan,
        spans,
        due: &[],
        many: false,
    };
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                crate::pagedrive::force_mode(Some(mode));
                run.drive();
                crate::pagedrive::force_mode(None);
            });
        }
    });
    run.drive();
    pieces::finish(plan, spans)
}

/// The title writes while copies are refreshed in pieces by several threads, in ranges that cut pages, long and cheap, the
/// asking standing or not: no write done before the round began is missing from a copy after it, and when the writers are
/// done and everything is refreshed, each copy is the title's memory. In each mode of `VICTORY_PAGE_REFRESH`.
/// Whether `held` is what a copy can read of a slot whose writes each add one, from `low` writes (done before the copy began)
/// to `high` (done by now): the copy reads the bytes one after the other while the writer goes on, and a writer's store of
/// eight bytes is seen torn by a copy that moves bytes (the carry of the count: its low byte from after it, the others from
/// before it), so each byte of `held` has to be that byte of some count between the two, not the count itself.
fn could_be(held: u64, low: u64, high: u64) -> bool {
    if high < low || high - low > 4096 {
        return true;
    }
    (0..8).all(|b| {
        let want = (held >> (8 * b)) & 0xFF;
        (low..=high).any(|v| (v >> (8 * b)) & 0xFF == want)
    })
}

/// Which parts of the scheme a stress run has on (to say where a miss comes from): a second span of a copy apart from the
/// first, spans cut, and how many pieces of a copy run at once.
#[derive(Clone, Copy)]
struct Knobs {
    extra: bool,
    cut: bool,
    cap: Option<u32>,
    /// The last copy: where it begins in the region and how long it is.
    last: (usize, usize),
    /// The spans refreshed one after the other by this thread with `Batch::update` (no plan, no pieces): the old walk.
    serial: bool,
}

const LAST: (usize, usize) = (50 * PAGE, 9 * PAGE + 3000);
const ALL: Knobs = Knobs {
    extra: true,
    cut: true,
    cap: None,
    last: LAST,
    serial: false,
};

fn pieces_keep_what_the_title_wrote(mode: u8, millis: u64, knobs: Knobs) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    const N: usize = 64;
    let at = region(N);
    let slots = Slots::new(at, N);
    let shapes = [
        (0, N * PAGE),
        (777, N * PAGE - 5000),
        (3 * PAGE + 123, 40 * PAGE + 9),
        (20 * PAGE, 3 * PAGE),
        (PAGE / 2, 30 * PAGE),
        knobs.last,
    ];
    let copies: Vec<Held> = shapes
        .iter()
        .map(|&(from, len)| held(at + from, len))
        .collect();
    let stop = AtomicBool::new(false);
    let mut failures: Vec<String> = Vec::new();
    let (mut rounds, mut cut_spans) = (0u64, 0usize);
    std::thread::scope(|scope| {
        let writing = scope.spawn(|| slots.write_until(3, &stop));
        let mut random = Random(0xA5A5_1234_5678_9ABD ^ u64::from(mode));
        let began = std::time::Instant::now();
        while began.elapsed().as_millis() < u128::from(millis) && failures.is_empty() {
            rounds += 1;
            let (from, to) = if random.below(6) == 0 {
                (at, at + N * PAGE)
            } else {
                let from = at + random.below(N * PAGE - 1);
                (
                    from,
                    (from + 1 + random.below(40 * PAGE)).min(at + N * PAGE),
                )
            };
            let before = slots.done_in(from, to);
            let asking = random.below(2) == 0;
            if asking {
                crate::watch::ask_once(&[(from, to)]);
            }
            let mut spans: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
            for c in &copies {
                let (a, b) = (from.max(c.start), to.min(c.start + c.len));
                if a < b && random.below(4) != 0 {
                    // Mostly long ones, the others as they come: the copies that took long are cut.
                    if random.below(3) != 0 {
                        c.shadow.note_refresh_cost(50_000);
                    }
                    spans.push((c.shadow.clone(), a, b));
                    // Another span of the same copy, apart (narrowed refreshes).
                    if knobs.extra && random.below(4) == 0 && b + 2 * PAGE < c.start + c.len {
                        spans.push((
                            c.shadow.clone(),
                            b + PAGE + 5,
                            (b + 2 * PAGE).min(c.start + c.len),
                        ));
                    }
                }
            }
            if knobs.serial {
                crate::pagedrive::force_mode(Some(mode));
                for (shadow, from, to) in &spans {
                    super::Batch::update(shadow, *from, *to);
                }
                crate::pagedrive::force_mode(None);
            } else {
                let mut plan = Plan::default();
                plan.build(
                    &spans,
                    &[],
                    false,
                    knobs.cap.unwrap_or(1 + random.below(4) as u32),
                );
                check(&plan, &spans);
                cut_spans += plan.cuts.len();
                drive(&plan, &spans, 1 + random.below(4), mode);
            }
            if asking {
                crate::watch::ask_once_end();
            }
            for c in &copies {
                for &(slot, count) in &before {
                    let address = slots.address(slot);
                    if address < c.start
                        || address + 8 > c.start + c.len
                        || address < from
                        || address + 8 > to
                    {
                        continue;
                    }
                    if !spans.iter().any(|s| {
                        Arc::ptr_eq(&s.0, &c.shadow) && s.1 <= address && address + 8 <= s.2
                    }) {
                        continue;
                    }
                    let held = u64::from_le_bytes(
                        c.side[address - c.start..address - c.start + 8]
                            .try_into()
                            .unwrap(),
                    );
                    if held < count
                        && !could_be(held, count, slots.done[slot].load(Ordering::Acquire))
                    {
                        failures.push(format!(
                            "round {rounds}: copy {:#x}+{:#x} refreshed {from:#x}..{to:#x} (asking {asking}, mode {mode}) holds write {held} of slot {slot}, {count} was done before",
                            c.start - at,
                            c.len
                        ));
                        break;
                    }
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
        writing.join().unwrap();
    });
    assert!(failures.is_empty(), "a write was missed: {}", failures[0]);
    // The writers are done: everything refreshed in pieces is the title's memory.
    crate::watch::ask_once(&[(at, at + N * PAGE)]);
    for c in &copies {
        c.shadow.note_refresh_cost(80_000);
    }
    let spans: Vec<_> = copies
        .iter()
        .map(|c| (c.shadow.clone(), c.start, c.start + c.len))
        .collect();
    let mut plan = Plan::default();
    plan.build(&spans, &[], false, 3);
    check(&plan, &spans);
    drive(&plan, &spans, 4, mode);
    crate::watch::ask_once_end();
    for c in &copies {
        // SAFETY: the region, with nobody writing.
        let title = unsafe { std::slice::from_raw_parts(c.start as *const u8, c.len) };
        assert!(
            c.side == title,
            "copy {:#x}+{:#x} (mode {mode}) does not end as the title's memory is, after {rounds} rounds",
            c.start - at,
            c.len
        );
    }
    for c in &copies {
        crate::pagedrive::retire(c.shadow.ledger());
    }
    // SAFETY: the region made above, with no thread on it.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    super::pieces::TEST_NO_CUT.store(false, Ordering::Relaxed);
    assert!(rounds > 10, "the test made {rounds} rounds");
    assert!(
        !knobs.cut || cut_spans > 5,
        "the test cut {cut_spans} spans"
    );
}

#[test]
fn pieces_keep_what_the_title_wrote_in_the_walk_mode() {
    pieces_keep_what_the_title_wrote(0, 700, ALL);
}

#[test]
fn pieces_keep_what_the_title_wrote_in_the_shadow_mode() {
    pieces_keep_what_the_title_wrote(1, 700, ALL);
}

#[test]
fn pieces_keep_what_the_title_wrote_in_the_driven_mode() {
    pieces_keep_what_the_title_wrote(2, 700, ALL);
}

fn stress_seconds() -> u64 {
    std::env::var("VICTORY_STRESS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60)
}

/// The same for a long time, the scheme whole (the CI's `bench_refresh` job).
#[test]
#[ignore]
fn refresh_stress_pieces_no_write_is_missed() {
    for mode in [0, 1, 2] {
        pieces_keep_what_the_title_wrote(mode, stress_seconds() * 1000 / 3 + 1, ALL);
    }
}

/// The scheme whole with a last copy that begins or ends one byte into a page (a copy that begins at an odd address is read
/// by a copy that moves bytes at an odd offset: the slots are torn more often, and `could_be` says what is a tear).
fn odd_shape(last: (usize, usize)) {
    let knobs = Knobs { last, ..ALL };
    pieces_keep_what_the_title_wrote(1, stress_seconds() * 1000 / 2, knobs);
}

#[test]
#[ignore]
fn refresh_stress_pieces_odd_shape_one_byte_in_at_both_ends() {
    odd_shape((50 * PAGE + 1, 9 * PAGE));
}

#[test]
#[ignore]
fn refresh_stress_pieces_odd_shape_begins_one_byte_in() {
    odd_shape((50 * PAGE + 1, 9 * PAGE - 1));
}

/// A span refreshed in pieces ends as the same span refreshed by one call: the same bytes, and it is noted whole, so that
/// the next look at it (the whole span) is answered as it is for the call's copy.
#[test]
fn a_span_cut_in_pieces_is_the_bytes_and_the_note_of_one_call() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    for mode in [0u8, 1, 2] {
        const N: usize = 56;
        let at = region(N);
        for page in 0..N {
            // SAFETY: inside the region.
            unsafe { ((at + page * PAGE + 11) as *mut u8).write_volatile(3 + page as u8) };
        }
        let (from, len) = (at + PAGE / 2 + 5, 48 * PAGE + 77);
        let (cut, serial) = (held(from, len), held(from, len));
        crate::watch::ask_once(&[(from, from + len)]);
        crate::pagedrive::force_mode(Some(mode));
        serial.shadow.update(from, len);
        crate::pagedrive::force_mode(None);
        cut.shadow.note_refresh_cost(60_000);
        let spans = vec![(cut.shadow.clone(), from, from + len)];
        let mut plan = Plan::default();
        plan.build(&spans, &[], false, 3);
        check(&plan, &spans);
        assert_eq!(plan.cuts.len(), 1, "the span is cut");
        assert!(plan.pieces.len() >= 3);
        let noted = drive(&plan, &spans, 3, mode);
        crate::watch::ask_once_end();
        assert_eq!(cut.side, serial.side, "mode {mode}: the same bytes");
        // SAFETY: the region, with nobody writing.
        assert!(cut.side == unsafe { std::slice::from_raw_parts(from as *const u8, len) });
        if crate::watch::light() {
            assert_eq!(noted, 1, "mode {mode}: the span is noted whole");
            assert_ne!(
                cut.shadow.ranged_under(from, from + len),
                0,
                "mode {mode}: a range that holds it whole is known"
            );
            assert_ne!(serial.shadow.ranged_under(from, from + len), 0);
        }
        // Nothing written since: both are asked the same of the whole span.
        crate::watch::ask_once(&[(from, from + len)]);
        crate::pagedrive::force_mode(Some(mode));
        assert_eq!(
            cut.shadow.nothing_new(from, len),
            serial.shadow.nothing_new(from, len),
            "mode {mode}: the look at the span"
        );
        crate::pagedrive::force_mode(None);
        crate::watch::ask_once_end();
        crate::pagedrive::retire(cut.shadow.ledger());
        crate::pagedrive::retire(serial.shadow.ledger());
        // SAFETY: made above, no thread on it.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

/// The lanes of a flush that has only a few spans, or one: no thread is needed, and the flush is done as it was.
#[test]
fn a_flush_of_one_piece_is_run_by_the_thread_that_asks() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 4;
    let at = region(N);
    // SAFETY: inside the region.
    unsafe { ((at + 9) as *mut u8).write_volatile(77) };
    let c = held(at, N * PAGE);
    let spans = vec![(c.shadow.clone(), at, at + N * PAGE)];
    let mut plan = Plan::default();
    plan.build(&spans, &[], false, 2);
    assert_eq!(plan.pieces.len(), 1);
    pieces::run(&plan, &spans, &[], false);
    assert_eq!(c.side[9], 77);
    crate::pagedrive::retire(c.shadow.ledger());
    // SAFETY: made above, no thread on it.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
}

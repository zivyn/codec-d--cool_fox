//! perf/upload1 (`VICTORY_UPLOAD_DIRECT`, [`crate::host::direct`]): what the refreshes write into upload memory as they copy,
//! and what the submissions send from it, reach the card's side as the old way (out of the CPU side at the submission) does.
//!
//! A model of the card: each copy has a card side (bytes), and a submission's sends are taken as `send::take` takes them
//! (the pieces of the dirty ranges that records hold are runs read from the records' chunks, the rest is copied out of the
//! CPU side at once into the submission's memory), put in a line of flights, and run on the card's side a few submissions
//! later, as the card does (the chunks are let go of then and not before). The title writes memory between refreshes, the
//! copies are refreshed in the three modes of `VICTORY_PAGE_REFRESH`, some in pieces cut for threads
//! (`VICTORY_REFRESH_PIECES`), and other writers note ranges (`resend`) and write the CPU side without a note
//! (`placed_copy`). After each flight runs, the card holds, in every range it was sent, the bytes the CPU side held when it
//! was taken; at the end every copy is title memory on both sides. The same script is run with the switch off and on, and
//! the card's side must be the same at every step.

use super::{PAGE, Shadow};
use crate::host::direct;
use std::collections::VecDeque;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;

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

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n.max(1)
    }
}

/// The switch forced for the length of a test (and put back, panic or not).
struct Forced;

impl Forced {
    fn on(on: bool) -> Forced {
        direct::FORCED.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        Forced
    }
}

impl Drop for Forced {
    fn drop(&mut self) {
        direct::FORCED.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A copy in the card's memory over `[start, start + len)` of the region, its CPU side (`side`, never moved) and the model of
/// its card side (`card`).
struct Held {
    shadow: Arc<Shadow>,
    side: Vec<u8>,
    card: Vec<u8>,
    start: usize,
    len: usize,
    mode: u8,
    /// Refreshed in pieces (`VICTORY_REFRESH_PIECES`).
    pieces: bool,
}

fn held(start: usize, len: usize, mode: u8, pieces: bool) -> Held {
    let mut side = vec![0u8; len];
    let shadow = Shadow::unbacked(start as u64, side.as_mut_ptr(), len as u64, true);
    Held {
        shadow,
        side,
        card: vec![0u8; len],
        start,
        len,
        mode,
        pieces,
    }
}

/// `Batch::front_go`'s order for one span: the gate that needs no look, the look, the refresh.
fn refresh(c: &Held, from: usize, to: usize) -> usize {
    crate::pagedrive::force_mode(Some(c.mode));
    let len = to - from;
    let copied = if c.shadow.nothing_new_noted(from, len) || c.shadow.nothing_new(from, len) {
        0
    } else {
        c.shadow.update(from, len)
    };
    crate::pagedrive::force_mode(None);
    copied
}

/// A span in `pieces` pieces cut at page lines, each by its own thread under one note, then the note of the span
/// (`host::pieces`).
fn refresh_in_pieces(c: &Held, from: usize, to: usize, random: &mut Random) {
    let first = from / PAGE + 1;
    let last = to / PAGE;
    if !c.pieces || last <= first + 1 || !c.shadow.may_be_cut() {
        refresh(c, from, to);
        return;
    }
    let mut cuts = vec![from];
    for _ in 0..1 + random.below(3) {
        cuts.push((first + random.below(last - first)) * PAGE);
    }
    cuts.push(to);
    cuts.sort_unstable();
    cuts.dedup();
    let note = crate::shadow::cut::CutNote::default();
    std::thread::scope(|scope| {
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let note = &note;
            scope.spawn(move || {
                note.wrap(|| {
                    refresh(c, a, b);
                });
            });
        }
    });
    c.shadow.finish_cut(from, to, &note);
}

/// What one copy sends in a submission: runs (read from the chunks, or from `memory`, the submission's own, filled at the
/// taking), and what the card's side must hold in the ranges once they have run (the CPU side's bytes at the taking).
struct Sent {
    index: usize,
    runs: Vec<direct::Run>,
    memory: Vec<u8>,
    truth: Vec<(usize, usize, Vec<u8>)>,
}

struct Flight {
    sent: Vec<Sent>,
    chunks: Vec<Arc<direct::Chunk>>,
}

/// `send::take`: the dirty ranges and records of every copy, cut by the records; the CPU-side parts copied into the
/// submission's memory now. `from_records`: whether the records are used (else every byte is from the CPU side, as before).
fn take(copies: &[Held], sent_as: u64, from_records: bool) -> (Flight, usize) {
    let mut flight = Flight {
        sent: Vec::new(),
        chunks: Vec::new(),
    };
    let mut ring_runs = 0;
    for (index, c) in copies.iter().enumerate() {
        let (ranges, mut recs) = c.shadow.card_take(sent_as);
        if ranges.is_empty() {
            continue;
        }
        let (kept, mut runs) = if from_records {
            direct::sources(&ranges, &mut recs, &mut flight.chunks, |a, b| {
                b - a <= 256 && a % 4 == 0 && (b - a) % 4 == 0
            })
        } else {
            (ranges.clone(), Vec::new())
        };
        ring_runs += runs.len();
        let mut memory = Vec::new();
        for &(a, b) in &kept {
            runs.push(direct::Run {
                at: a,
                source: 0,
                from: memory.len() as u64,
                n: b - a,
            });
            memory.extend_from_slice(&c.side[a..b]);
        }
        let truth = ranges
            .iter()
            .map(|&(a, b)| (a, b, c.side[a..b].to_vec()))
            .collect();
        for rec in recs {
            direct::pool().release(rec.chunk);
        }
        flight.sent.push(Sent {
            index,
            runs,
            memory,
            truth,
        });
    }
    (flight, ring_runs)
}

/// The card runs a flight: the copies, from the chunks and the memory; then the card's side holds what the CPU side held at
/// the taking in every range sent. The chunks are let go of (`send::give_back`).
fn run(flight: Flight, copies: &mut [Held]) {
    for sent in &flight.sent {
        let card = &mut copies[sent.index].card;
        for run in &sent.runs {
            let bytes: &[u8] = match run.source {
                0 => &sent.memory[run.from as usize..run.from as usize + run.n],
                k => {
                    // SAFETY: a segment written once; the chunk is held by the flight, which has not been given back.
                    unsafe { flight.chunks[k as usize - 1].read(run.from, run.n) }
                }
            };
            card[run.at..run.at + run.n].copy_from_slice(bytes);
        }
        for (a, b, truth) in &sent.truth {
            assert!(
                card[*a..*b] == truth[..],
                "copy {} ({:?}): the card holds {a}..{b} as it was not when it was taken",
                sent.index,
                run_modes(&sent.runs)
            );
        }
    }
    for chunk in flight.chunks {
        direct::pool().release(chunk);
    }
}

fn run_modes(runs: &[direct::Run]) -> (usize, usize) {
    (
        runs.iter().filter(|r| r.source == 0).count(),
        runs.iter().filter(|r| r.source != 0).count(),
    )
}

/// One history of the title's writes, refreshes, takings and runs of flights, with the switch on or off; the card's side of
/// every copy after each flight ran, and how many runs were read from records.
fn script(seed: u64, on: bool, rounds: usize) -> (Vec<u64>, usize) {
    assert!(crate::safecopy::on());
    const N: usize = 24;
    let at = region(N);
    let _forced = Forced::on(on);
    let write = |page: usize, offset: usize, byte: u8| {
        // SAFETY: inside the region.
        unsafe { ((at + page * PAGE + offset) as *mut u8).write_volatile(byte) }
    };
    let mut random = Random(seed);
    let mut copies = vec![
        held(at, N * PAGE, 0, false),
        held(at, N * PAGE, 1, true),
        held(at, N * PAGE, 2, false),
        held(at, N * PAGE, 2, true),
        held(at + 3 * PAGE + 777, 8 * PAGE + 10, 2, true),
        held(at + PAGE / 2, 12 * PAGE, 1, false),
    ];
    let mut flights: VecDeque<Flight> = VecDeque::new();
    let mut images: Vec<u64> = Vec::new();
    let (mut sent_as, mut ring_runs, mut byte) = (0u64, 0usize, 0u8);
    // (A hash of the card's side of every copy: the two histories are compared step by step without keeping their bytes.)
    let image = |copies: &[Held]| -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        for c in copies {
            c.card.hash(&mut hasher);
        }
        hasher.finish()
    };
    for round in 0..rounds {
        // The title writes, a few places, a few bytes at times more than a dword.
        for _ in 0..1 + random.below(5) {
            byte = byte.wrapping_add(1).max(1);
            let (page, offset) = (random.below(N), random.below(PAGE - 64));
            for k in 0..1 + random.below(40) {
                write(page, offset + k, byte);
            }
        }
        // A refresh of a span (in pieces if the copy is), the write watch asked about it sometimes.
        let from = random.below(N);
        let to = (from + 1 + random.below(8)).min(N);
        let (a, b) = (at + from * PAGE, at + to * PAGE);
        let asking = random.below(2) == 0;
        if asking {
            crate::watch::ask_once(&[(a, b)]);
        }
        for c in &copies {
            let (lo, hi) = (a.max(c.start), b.min(c.start + c.len));
            if lo < hi {
                refresh_in_pieces(c, lo, hi, &mut random);
            }
        }
        if asking {
            crate::watch::ask_once_end();
        }
        // Another writer notes a range of a copy (the landing's merge, a resend), or writes the CPU side and tells nothing
        // (a copy of the title's lists put in place of a refresh): both take what the records hold of it.
        if round % 5 == 3 {
            let c = &copies[random.below(copies.len())];
            let lo = random.below(c.len - 100);
            let hi = lo + 1 + random.below(3 * PAGE).min(c.len - lo - 1);
            c.shadow.resend(lo, hi);
        }
        // A submission takes what changed, and an older one has run on the card.
        if round % 2 == 1 {
            sent_as += 1;
            let (flight, runs) = take(&copies, sent_as, on);
            ring_runs += runs;
            flights.push_back(flight);
        }
        while flights.len() > 2 {
            let flight = flights.pop_front().unwrap();
            run(flight, &mut copies);
            images.push(image(&copies));
        }
    }
    // The title is quiet: everything is taken, sent and run, and both sides of every copy are the title's memory.
    crate::watch::ask_once(&[(at, at + N * PAGE)]);
    for c in &copies {
        refresh(c, c.start, c.start + c.len);
    }
    crate::watch::ask_once_end();
    sent_as += 1;
    let (flight, runs) = take(&copies, sent_as, on);
    ring_runs += runs;
    flights.push_back(flight);
    while let Some(flight) = flights.pop_front() {
        run(flight, &mut copies);
        images.push(image(&copies));
    }
    for (i, c) in copies.iter().enumerate() {
        // SAFETY: the region, with nobody writing.
        let title = unsafe { std::slice::from_raw_parts(c.start as *const u8, c.len) };
        assert!(
            c.side == title,
            "copy {i} (mode {}) is not title memory on its CPU side (switch {on})",
            c.mode
        );
        assert!(
            c.card == title,
            "copy {i} (mode {}) is not title memory on the card's side (switch {on})",
            c.mode
        );
    }
    for c in &copies {
        crate::pagedrive::retire(c.shadow.ledger());
    }
    // SAFETY: the region made above, with no thread on it.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    (images, ring_runs)
}

/// The bytes that reach the card's side are the same with the switch on and off, step by step, in the three modes of
/// `VICTORY_PAGE_REFRESH` and with spans refreshed in pieces, with other writers noting ranges, and the chunks are used up
/// and made again many times over (a chunk is 4 MiB in the tests) without a flight finding its bytes changed.
#[test]
fn the_card_is_sent_the_same_bytes_whether_the_refreshes_wrote_them_ahead_or_not() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for seed in [0x5eed_0001_u64, 0xabcd_0002, 0x1234_5678_9abc] {
        let (off, none) = script(seed, false, 160);
        let (on, from_ring) = script(seed, true, 160);
        assert_eq!(none, 0, "the switch is off and runs were read from records");
        assert!(
            from_ring > 20,
            "seed {seed:#x}: only {from_ring} runs were read from records"
        );
        assert_eq!(off.len(), on.len());
        for (i, (a, b)) in off.iter().zip(&on).enumerate() {
            assert!(
                a == b,
                "seed {seed:#x}: the card's side differs after flight {i}"
            );
        }
    }
}

/// A write of the CPU side that is not noted for the card (`placed_copy`) takes the records of its bytes out: what the
/// submission sends of that range is the CPU side's, not the chunk's older bytes.
#[test]
fn a_placed_copy_over_recorded_bytes_is_sent_from_the_cpu_side() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let _forced = Forced::on(true);
    let mut side = vec![0x11u8; 8 * PAGE];
    let shadow = Shadow::unbacked(0x4000_0000, side.as_mut_ptr(), side.len() as u64, true);
    // The refresh copied the whole copy (here: the bytes are in the CPU side), and wrote them ahead as well.
    shadow.card_copied(0, 8 * PAGE);
    let placed = (2 * PAGE + 100, 2 * PAGE + 2100);
    // The title's lists copy other bytes to a place in the copy: the CPU side takes them, the records of them must go.
    side[placed.0..placed.1].fill(0xab);
    shadow.card_unrecord(placed.0, placed.1);
    let (ranges, mut recs) = shadow.card_take(1);
    assert_eq!(ranges, vec![(0, 8 * PAGE)]);
    assert!(
        !recs.is_empty(),
        "the copy wrote nothing ahead (direct on: {})",
        direct::on()
    );
    let mut chunks = Vec::new();
    let (kept, runs) = direct::sources(&ranges, &mut recs, &mut chunks, |_, _| false);
    assert!(
        runs.iter()
            .all(|r| r.at + r.n <= placed.0 || r.at >= placed.1),
        "a run is read from a record over the bytes a placed copy wrote: {runs:?}"
    );
    assert_eq!(
        kept,
        vec![placed],
        "the placed bytes, and nothing else, are sent from the CPU side"
    );
    // What is sent is the CPU side's bytes everywhere.
    let mut card = vec![0u8; 8 * PAGE];
    for run in &runs {
        // SAFETY: a segment written once, and not clipped.
        card[run.at..run.at + run.n]
            .copy_from_slice(unsafe { chunks[run.source as usize - 1].read(run.from, run.n) });
    }
    for &(a, b) in &kept {
        card[a..b].copy_from_slice(&side[a..b]);
    }
    assert!(card == side);
    for rec in recs {
        direct::pool().release(rec.chunk);
    }
}

/// A range shorter than the least (or one that is a few words, which the sends make pairs of) is no record: the CPU side
/// has it.
#[test]
fn small_copies_are_left_to_the_cpu_side() {
    let _one = super::narrow_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert!(crate::safecopy::on());
    let at = region(2);
    let _forced = Forced::on(true);
    let c = held(at, 2 * PAGE, 2, false);
    // SAFETY: inside the region.
    unsafe { ((at + 10) as *mut u8).write_volatile(9) };
    c.shadow.update(at, 2 * PAGE);
    let (ranges, recs) = c.shadow.card_take(1);
    assert!(!ranges.is_empty());
    // (Two pages taken whole: they are records. A write of a few bytes to the copy later is not.)
    for rec in recs {
        direct::pool().release(rec.chunk);
    }
    // SAFETY: inside the region.
    unsafe { ((at + 20) as *mut u8).write_volatile(5) };
    c.shadow.resend(20, 24);
    let (ranges, recs) = c.shadow.card_take(2);
    assert_eq!(ranges, vec![(20, 24)]);
    assert!(recs.is_empty());
    crate::pagedrive::retire(c.shadow.ledger());
    // SAFETY: the region made above.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
}

use super::*;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

/// Set by the test that needs the switch on, for the rest of the process (what the switch changes is which kernel calls
/// are made, so the tests that run beside it do not mind).
pub(super) static FORCED: AtomicBool = AtomicBool::new(false);
/// Set by the test that proves the others can fail: a run counts as asked after every ticket.
pub(super) static BREAK: AtomicBool = AtomicBool::new(false);

const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// The cells of a page, one in each of the kernel's pages.
const CELLS: usize = PAGE / KERNEL_PAGE;
const PAGES: usize = 48;

/// A run holds a piece only if it was asked after the ticket, whole inside it, and not forgotten since; a run that is
/// asked again takes the place of what it overlaps.
#[test]
fn a_run_holds_a_piece_only_if_asked_after_the_ticket_and_not_changed_since() {
    let mut table = Table::default();
    table.record(100, 200, 10);
    table.record(300, 400, 20);
    assert_eq!(table.holding(100, 200, 5), Some((100, 200)));
    assert_eq!(table.holding(150, 160, 9), Some((100, 200)));
    assert_eq!(table.holding(150, 160, 10), None, "asked after the ticket, not at it");
    assert_eq!(table.holding(150, 250, 5), None, "a piece that is not inside it");
    assert_eq!(table.holding(250, 260, 5), None);
    assert_eq!(table.holding(99, 150, 5), None);
    assert_eq!(table.holding(300, 301, 19), Some((300, 400)));
    table.record(150, 350, 30);
    assert_eq!(table.holding(100, 120, 5), None, "what the new run overlapped is gone");
    assert_eq!(table.holding(310, 320, 5), Some((150, 350)));
    assert_eq!(table.holding(160, 340, 29), Some((150, 350)));
    table.forget(340, 341);
    assert_eq!(table.holding(160, 170, 0), None, "memory changed hands in it");

    let mut table = Table::default();
    table.record(0, 10, 5);
    table.record(20, 30, 5);
    let mut pieces = vec![(1, 2), (3, 4), (10, 12), (21, 22), (0, 11)];
    let mut seen = Vec::new();
    let covered = table.take_held(&mut pieces, 4, &mut seen);
    assert_eq!(covered, [(1, 2), (3, 4), (21, 22)]);
    assert_eq!(pieces, [(10, 12), (0, 11)]);
    assert_eq!(seen, [(0, 10), (20, 30)]);
    let mut pieces = vec![(1, 2)];
    assert!(table.take_held(&mut pieces, 5, &mut seen).is_empty(), "asked at the ticket, not after it");
    assert_eq!(pieces, [(1, 2)]);
}

/// With no ticket nothing is held, and a group has the latest ticket unless one of it has none.
#[test]
fn no_ticket_holds_nothing_and_a_group_has_the_latest() {
    let mut pieces = vec![(1, 2)];
    let mut seen = Vec::new();
    assert!(split(&mut pieces, 0, &mut seen).is_empty());
    assert_eq!(pieces, [(1, 2)]);
    assert_eq!([join(0, 5), join(5, 0), join(3, 9), join(9, 3), join(0, 0)], [0, 0, 9, 9, 0]);
    let (a, b) = (ticket(), ticket());
    assert!(b > a && a > 0);
}

/// Write-watched memory that three threads write: every cell has one writer, which puts a number that only grows into it
/// and then says it did.
struct Region {
    base: usize,
}

impl Region {
    fn new() -> Region {
        // SAFETY: a fresh write-watched allocation, freed when the region is dropped.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        Region { base }
    }

    fn cell(&self, cell: usize) -> *mut u64 {
        (self.base + cell * KERNEL_PAGE) as *mut u64
    }

    fn read(&self, page: usize) -> [u64; CELLS] {
        // SAFETY: committed memory of ours.
        std::array::from_fn(|k| unsafe { self.cell(page * CELLS + k).read_volatile() })
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: our allocation.
        unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// A copy of a page: the asking it took it at, and the bytes.
type Held = Option<(u64, [u64; CELLS])>;

/// A refresh of pages `[first, last)` of the region as a host copy makes it: the answer of the asking that stands, or
/// else the kernel's, read first, then the bytes of the pages written since the copy took them.
fn refresh(region: &Region, held: &mut [Held], (first, last): (usize, usize)) {
    let (start, end) = (region.base + first * PAGE, region.base + last * PAGE);
    let (now, written) = asked(start, end).or_else(|| writes(start, end, false)).expect("watched");
    for page in first..last {
        let at = region.base / PAGE + page;
        let write = written.iter().find(|w| w.0 == at).map_or(0, |w| w.1);
        if held[page].as_ref().is_none_or(|(taken, _)| write > *taken) {
            held[page] = Some((now, region.read(page)));
        }
    }
}

fn round_kind(round: usize) -> usize {
    round % 3
}

/// Every cell of the pages of `ranges` holds at least what the title had written before the ticket.
fn verify(region: &Region, held: &[Held], ranges: &[(usize, usize)], seen: &[u64], round: usize) -> Result<(), String> {
    for &(first, last) in ranges {
        for page in first..last {
            let (_, bytes) = held[page].expect("refreshed");
            for (k, &byte) in bytes.iter().enumerate() {
                let cell = page * CELLS + k;
                if byte < seen[cell] {
                    return Err(format!(
                        "round {round} (kind {}): page {page} cell {cell} holds {byte} where {} was written before the ticket (base {:#x})",
                        round_kind(round),
                        seen[cell],
                        region.base
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The title writes from three threads while a thread asks ahead (`pass`, as the thread of the switch does), and
/// submissions come in, are asked about and are refreshed, with a lag between: whatever the title wrote before a
/// submission's ticket is in every copy the submission refreshed, whoever asked about it, whether a run asked ahead after
/// the ticket held the range or the submission asked the kernel itself, however the askings of the thread and of the
/// submissions interleave with the writes, and with copies that stay and are refreshed again and again.
#[test]
fn no_write_before_a_ticket_is_lost_whoever_asks() {
    let (rounds, covered) = stress(2500).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("no_write_before_a_ticket_is_lost: {rounds} submissions, {covered} pieces held by a run asked ahead");
    assert!(covered > 0, "the run held nothing in {rounds} submissions: the way that skips the kernel was not exercised");
}

/// The same, with a run taken for one asked after every ticket: a write the title made after the run's call and before
/// the ticket is then in no copy, and the test says so (the red of the one above).
#[test]
#[ignore = "run by the job bench-wwatch, alone: it breaks the rule the other tests keep"]
fn wwatch1_bench_red_a_run_asked_before_the_ticket_loses_writes() {
    BREAK.store(true, SeqCst);
    let lost = stress(8000);
    BREAK.store(false, SeqCst);
    eprintln!("wwatch1_bench red: {lost:?}");
    assert!(lost.is_err(), "the test did not see a write lost with a run taken for one asked after every ticket");
}

/// The rounds of the test above for `millis` (more while no run has held a piece): how many submissions, and how many
/// of their pieces a run asked ahead held; or the first write that is in no copy.
fn stress(millis: u64) -> Result<(usize, u64), String> {
    let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    FORCED.store(true, SeqCst);
    let region = Arc::new(Region::new());
    let cells = PAGES * CELLS;
    let done: Arc<Vec<AtomicU64>> = Arc::new((0..cells).map(|_| AtomicU64::new(0)).collect());
    let stop = Arc::new(AtomicBool::new(false));
    let first_page = region.base / PAGE;
    const WRITERS: usize = 3;
    let mut threads = Vec::new();
    for w in 0..WRITERS {
        let (region, done, stop) = (region.clone(), done.clone(), stop.clone());
        threads.push(std::thread::spawn(move || {
            let mut random = Random(0x9e37_79b9_7f4a_7c15 ^ ((w as u64 + 1) * 0x1234_5679));
            while !stop.load(Relaxed) {
                let cell = random.below(cells / WRITERS) * WRITERS + w;
                let value = done[cell].load(Relaxed) + 1;
                // SAFETY: committed memory of ours; this thread is the cell's only writer.
                unsafe { region.cell(cell).write_volatile(value) };
                done[cell].store(value, Release);
                if random.below(4) == 0 {
                    std::thread::yield_now();
                }
            }
        }));
    }
    let helper = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                remember(&[(first_page, first_page + PAGES)]);
                pass();
                std::thread::sleep(std::time::Duration::from_micros(300));
            }
        })
    };
    let covered_before = STATS[COVERED].load(Relaxed);
    let mut held: Vec<Held> = vec![None; PAGES];
    let mut random = Random(0xdead_beef_cafe_f00d);
    let began = std::time::Instant::now();
    let mut rounds = 0;
    let mut lost = None;
    while lost.is_none()
        && (began.elapsed() < std::time::Duration::from_millis(millis)
            || (STATS[COVERED].load(Relaxed) == covered_before && began.elapsed() < std::time::Duration::from_secs(8)))
    {
        rounds += 1;
        // The title: what it wrote, then the submission comes into the line.
        let seen: Vec<u64> = done.iter().map(|d| d.load(Acquire)).collect();
        let stamp = ticket();
        // The lag of the line.
        match random.below(4) {
            0 => {}
            1 => std::thread::yield_now(),
            _ => std::thread::sleep(std::time::Duration::from_micros(200 + random.below(2500) as u64)),
        }
        let ranges: Vec<(usize, usize)> = (0..2 + random.below(6))
            .map(|_| {
                let first = random.below(PAGES - 1);
                (first, first + 1 + random.below(6.min(PAGES - first)))
            })
            .collect();
        let bytes: Vec<(usize, usize)> = ranges.iter().map(|&(a, b)| (region.base + a * PAGE, region.base + b * PAGE)).collect();
        match round_kind(rounds) {
            0 => ask_once_since(&bytes, stamp),
            1 => ask_once_since(&bytes, 0),
            _ => {
                let standing = ask_standing_since(&bytes, None, stamp);
                for &range in &ranges {
                    refresh(&region, &mut held, range);
                }
                end_standing(standing);
                lost = verify(&region, &held, &ranges, &seen, rounds).err();
                continue;
            }
        }
        for &range in &ranges {
            refresh(&region, &mut held, range);
        }
        ask_once_end();
        lost = verify(&region, &held, &ranges, &seen, rounds).err();
    }
    stop.store(true, Relaxed);
    helper.join().unwrap();
    for t in threads {
        t.join().unwrap();
    }
    match lost {
        Some(lost) => Err(lost),
        None => Ok((rounds, STATS[COVERED].load(Relaxed) - covered_before)),
    }
}

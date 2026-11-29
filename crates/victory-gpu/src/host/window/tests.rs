//! Tests of the window of stage A: the claim, the numbers, the footprints, the lane's turn and the late writes, against a model
//! of title memory, host copies and what each step observed, with real threads and the real [`Window`].

use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const G: usize = crate::watch::PAGE;
const CELLS: usize = 40;
const COPY_CELLS: usize = 5;
const BASE: usize = 0x5000_0000;

fn cell(i: usize) -> usize {
    BASE + i * G
}

/// One step of a submission, by cells.
#[derive(Clone, Copy, Debug)]
enum Op {
    /// Cell `dst` of title memory = cell `src` + 1 (a title buffer copy).
    Copy { dst: usize, src: usize },
    /// Host copy cell `at` = title memory cell `at`.
    Refresh { at: usize },
    /// What the step observes of cell `src`.
    Fill { src: usize },
}

impl Op {
    fn access(self) -> Vec<whole::Access> {
        match self {
            Op::Copy { dst, src } => vec![
                whole::Access::Write(cell(dst), cell(dst) + G),
                whole::Access::Read(cell(src), cell(src) + G),
            ],
            Op::Refresh { at } => vec![whole::Access::Refresh(
                at / COPY_CELLS,
                cell(at),
                cell(at) + G,
            )],
            Op::Fill { src } => vec![whole::Access::Read(cell(src), cell(src) + G)],
        }
    }

    fn cells(self) -> Vec<usize> {
        match self {
            Op::Copy { dst, src } => vec![dst, src],
            Op::Refresh { at } => vec![at],
            Op::Fill { src } => vec![src],
        }
    }
}

/// What the line holds, in the order of the title's calls (what the queues do among themselves decides which entries are
/// named, [`chain_from`]).
enum Item {
    Sub {
        queue: usize,
        ops: Vec<Op>,
        foot: whole::Foot,
    },
    Present,
    Wait {
        queue: usize,
        met: bool,
    },
    Signal,
    /// The title writes title memory (announced to the runtime).
    Title {
        cell: usize,
        value: u64,
    },
}

fn random_ops(rng: &mut Rng) -> Vec<Op> {
    (0..1 + rng.below(5))
        .map(|_| {
            let pick = |rng: &mut Rng| rng.below(CELLS as u64) as usize;
            match rng.below(3) {
                0 => Op::Copy {
                    dst: pick(rng),
                    src: pick(rng),
                },
                1 => Op::Refresh { at: pick(rng) },
                _ => Op::Fill { src: pick(rng) },
            }
        })
        .collect()
}

/// A random line over three queues: submissions, presents, waits that are met and not, signals, and writes of the title.
fn random_line(rng: &mut Rng) -> Vec<Item> {
    let mut items: Vec<Item> = Vec::new();
    for _ in 0..10 + rng.below(24) {
        let queue = rng.below(3) as usize;
        items.push(match rng.below(10) {
            0 => Item::Present,
            1 => Item::Wait {
                queue,
                met: rng.below(3) != 0,
            },
            2 => Item::Signal,
            3 => Item::Title {
                cell: rng.below(CELLS as u64) as usize,
                value: 5000 + rng.below(1000),
            },
            _ => {
                let ops = random_ops(rng);
                let foot = whole::Foot::from_accesses(ops.iter().flat_map(|o| o.access()));
                Item::Sub { queue, ops, foot }
            }
        });
    }
    // (The title does not write what a submission that cannot be done again touches: that would be a race of the title's own.)
    let mut unsafe_cells: Vec<usize> = Vec::new();
    for item in &items {
        if let Item::Sub { ops, foot, .. } = item {
            if !foot.redoable() {
                unsafe_cells.extend(ops.iter().flat_map(|o| o.cells()));
            }
        }
    }
    items.retain(|item| match item {
        Item::Title { cell, .. } => !unsafe_cells.contains(cell),
        _ => true,
    });
    items
}

/// The entries the line names from the submission at `p` (the first is the offered), the way the line does: no present before
/// one, no submission on a queue that stands at a wait that is not met.
fn chain_from(items: &[Item], p: usize, depth: usize) -> Vec<(u64, Vec<usize>, Vec<usize>)> {
    let mut chain = vec![(p as u64, vec![p], Vec::new())];
    let mut held = [false; 3];
    let mut q = p + 1;
    while chain.len() < depth && q < items.len() {
        match &items[q] {
            Item::Present => break,
            Item::Wait { queue, met } => held[*queue] |= !met,
            Item::Signal | Item::Title { .. } => {}
            Item::Sub { queue, .. } => {
                if held[*queue] {
                    break;
                }
                chain.push((q as u64, vec![q], Vec::new()));
            }
        }
        q += 1;
    }
    chain
}

/// Title memory, the host copies, what each step observed, and the numbers the entries took.
struct World {
    memory: Vec<AtomicU64>,
    host: Vec<AtomicU64>,
    seen: Mutex<Vec<Vec<u64>>>,
    numbers: Mutex<Vec<Option<u64>>>,
    counter: AtomicU64,
}

type State = (Vec<u64>, Vec<u64>, Vec<Vec<u64>>);

impl World {
    fn new(rng: &mut Rng, entries: usize) -> World {
        World {
            memory: (0..CELLS)
                .map(|_| AtomicU64::new(rng.below(1000)))
                .collect(),
            host: (0..CELLS).map(|_| AtomicU64::new(0)).collect(),
            seen: Mutex::new(vec![Vec::new(); entries]),
            numbers: Mutex::new(vec![None; entries]),
            counter: AtomicU64::new(100),
        }
    }

    fn step(&self, entry: usize, op: Op) {
        use std::sync::atomic::Ordering::SeqCst;
        match op {
            Op::Copy { dst, src } => {
                self.memory[dst].store(self.memory[src].load(SeqCst) + 1, SeqCst)
            }
            Op::Refresh { at } => self.host[at].store(self.memory[at].load(SeqCst), SeqCst),
            Op::Fill { src } => {
                self.seen.lock().unwrap()[entry].push(self.memory[src].load(SeqCst))
            }
        }
    }

    /// The steps of an entry (what it observed before is forgotten: it is done again over what is there now).
    fn run(&self, entry: usize, ops: &[Op]) {
        self.seen.lock().unwrap()[entry].clear();
        for &op in ops {
            self.step(entry, op);
            std::thread::yield_now();
        }
    }

    fn state(&self) -> State {
        use std::sync::atomic::Ordering::SeqCst;
        (
            self.memory.iter().map(|v| v.load(SeqCst)).collect(),
            self.host.iter().map(|v| v.load(SeqCst)).collect(),
            self.seen.lock().unwrap().clone(),
        )
    }
}

/// The serial lane: the line in order, each submission's steps when its turn comes, each write of the title where it stands.
fn serial(items: &[Item], world: &World) {
    for (p, item) in items.iter().enumerate() {
        match item {
            Item::Sub { ops, .. } => world.run(p, ops),
            Item::Title { cell, value } => {
                world.memory[*cell].store(*value, std::sync::atomic::Ordering::SeqCst)
            }
            _ => {}
        }
    }
}

/// What a thread of the window does with an entry claimed: refuse it for the footprints, take its number from the one before,
/// tell the window, do the steps.
fn work(world: &World, window: &Window<u64>, items: &[Item], claim: Claim) {
    use std::sync::atomic::Ordering::SeqCst;
    let idx = claim.entry as usize;
    let Item::Sub { ops, foot, .. } = &items[idx] else {
        window.finish_err(claim.entry);
        return;
    };
    if claim.before.conflicts(foot).is_some() {
        window.finish_err(claim.entry);
        return;
    }
    if world
        .counter
        .compare_exchange(claim.after, claim.after + 1, SeqCst, SeqCst)
        .is_err()
    {
        window.finish_err(claim.entry);
        return;
    }
    let number = claim.after + 1;
    world.numbers.lock().unwrap()[idx] = Some(number);
    window.committed(
        claim.entry,
        &claim.lists,
        &claim.parts,
        foot.clone(),
        number,
    );
    world.run(idx, ops);
    let _ = window.finish_ok(claim.entry, number);
}

/// What the run counted.
#[derive(Default, Debug)]
struct Seen {
    by_window: usize,
    by_front: usize,
    by_lane: usize,
    redone: usize,
    dirty_kept: usize,
}

/// The pipeline: the lane (this thread) goes through the line, naming the chain at each submission, offering it, taking what was
/// done; `victory-front` is a thread per entry offered to it; the window's threads claim and do; the title writes where it stands
/// in the line and tells the window. With `flip` another thread changes the depth as fast as it can. Checks the state against the
/// serial lane's and the order of the numbers, and says what happened.
fn run(seed: u64, flip: bool) -> Seen {
    use std::sync::atomic::Ordering::SeqCst;
    let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    let items = Arc::new(random_line(&mut rng));
    let reference = World::new(&mut Rng(seed ^ 0xabcd), items.len());
    let world = Arc::new(World::new(&mut Rng(seed ^ 0xabcd), items.len()));
    serial(&items, &reference);
    let window: Arc<Window<u64>> = Arc::new(Window::new());
    let depth = Arc::new(AtomicUsize::new(2 + rng.below(4) as usize));
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    for _ in 0..3 {
        let (world, window, items, depth, stop) = (
            world.clone(),
            window.clone(),
            items.clone(),
            depth.clone(),
            stop.clone(),
        );
        threads.push(std::thread::spawn(move || {
            while !stop.load(SeqCst) {
                match window.claim(depth.load(SeqCst), true) {
                    Some(claim) => work(&world, &window, &items, claim),
                    None => std::thread::yield_now(),
                }
            }
        }));
    }
    if flip {
        let (depth, stop) = (depth.clone(), stop.clone());
        let mut rng = Rng(seed | 3);
        threads.push(std::thread::spawn(move || {
            while !stop.load(SeqCst) {
                depth.store(1 + rng.below(5) as usize, SeqCst);
                std::thread::yield_now();
            }
        }));
    }
    let mut seen = Seen::default();
    for p in 0..items.len() {
        match &items[p] {
            Item::Title { cell: c, value } => {
                world.memory[*c].store(*value, SeqCst);
                window.announce(cell(*c), 1, None);
            }
            Item::Sub { ops, .. } => {
                let chain = chain_from(&items, p, depth.load(SeqCst));
                window.name(&chain);
                // (`victory-front` is joined by the lane before it takes anything of the entry: `front::join`.)
                let by_front = window.offer_first(p as u64, &[p], &[]) == Offer::Front;
                if by_front {
                    let (world, window, items) = (world.clone(), window.clone(), items.clone());
                    std::thread::spawn(move || {
                        let Item::Sub { ops, foot, .. } = &items[p] else {
                            return;
                        };
                        let number = world.counter.fetch_add(1, SeqCst) + 1;
                        world.numbers.lock().unwrap()[p] = Some(number);
                        window.committed(p as u64, &[p], &[], foot.clone(), number);
                        world.run(p, ops);
                    })
                    .join()
                    .unwrap();
                }
                let taken = window.take(&[p], &[]);
                assert!(
                    taken.strays.is_empty(),
                    "seed {seed}: an entry was never taken: the lane keeps the order it named"
                );
                let prepared = if by_front {
                    seen.by_front += 1;
                    true
                } else if taken.front.is_some() {
                    seen.by_window += 1;
                    true
                } else {
                    seen.by_lane += 1;
                    let number = world.counter.fetch_add(1, SeqCst) + 1;
                    world.numbers.lock().unwrap()[p] = Some(number);
                    world.run(p, ops);
                    false
                };
                // The title wrote into what it read since its number was taken: done again if that gives what once does.
                if prepared && taken.dirty {
                    if taken.redoable {
                        world.run(p, ops);
                        seen.redone += 1;
                    } else {
                        seen.dirty_kept += 1;
                    }
                }
            }
            _ => {}
        }
    }
    stop.store(true, SeqCst);
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(
        window.untaken(),
        0,
        "seed {seed}: every entry that has its number was taken"
    );
    let (got, want) = (world.state(), reference.state());
    assert_eq!(got.0, want.0, "seed {seed}: title memory");
    assert_eq!(got.1, want.1, "seed {seed}: host copies");
    assert_eq!(got.2, want.2, "seed {seed}: what each step observed");
    let numbers = world.numbers.lock().unwrap().clone();
    let numbered: Vec<u64> = numbers.iter().flatten().copied().collect();
    assert!(
        numbered.windows(2).all(|w| w[0] < w[1]),
        "seed {seed}: numbers follow the line's order: {numbers:?}"
    );
    seen
}

/// At random, lines of submissions, presents, waits (met and not), signals and writes of the title over three queues, with the
/// window's threads doing entries ahead beside `victory-front`'s and the lane's, the title writing where it stands in the line
/// and announcing it: what is left (title memory, host copies, what each step observed) is what the serial lane leaves, the
/// entries are numbered in the order of the line, and every entry that has a number is taken, in order.
#[test]
fn the_window_makes_the_state_of_the_serial_lane_whatever_the_line_the_queues_and_the_title_do() {
    let mut all = Seen::default();
    for seed in 1..=240u64 {
        let seen = run(seed, false);
        all.by_window += seen.by_window;
        all.by_front += seen.by_front;
        all.by_lane += seen.by_lane;
        all.redone += seen.redone;
        all.dirty_kept += seen.dirty_kept;
    }
    assert!(
        all.by_window > 100,
        "the threads of the window did entries: {all:?}"
    );
    assert!(
        all.by_lane > 0 && all.by_front > 50,
        "entries refused or given back are done by others: {all:?}"
    );
    assert!(
        all.redone > 0,
        "a write of the title into an entry done ahead makes it be done again: {all:?}"
    );
}

/// The same with the depth changed as fast as another thread can (the switch flipped under load): the state is the serial one
/// every time.
#[test]
fn flipping_the_depth_under_load_keeps_the_serial_state_and_the_order() {
    let mut by_window = 0;
    for seed in 1..=240u64 {
        by_window += run(seed ^ 0x5151, true).by_window;
    }
    assert!(
        by_window > 50,
        "{by_window} entries were done by the window while it flipped"
    );
}

fn chain(entries: &[u64]) -> Vec<(u64, Vec<usize>, Vec<usize>)> {
    entries
        .iter()
        .map(|&e| (e, vec![e as usize + 100], Vec::new()))
        .collect()
}

fn foot(accesses: &[whole::Access]) -> whole::Foot {
    whole::Foot::from_accesses(accesses.iter().copied())
}

/// A thread of the window gets an entry only when the one before it in the chain has its number, with the footprints of
/// everything that has one and is not released, at most `depth` entries ahead; `victory-front`'s entry is not claimed by it.
#[test]
fn an_entry_is_claimed_after_the_one_before_it_has_its_number_with_the_union_of_what_stands() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3, 4]));
    assert_eq!(w.offer_first(1, &[101], &[]), Offer::Front);
    assert!(
        w.claim(3, true).is_none(),
        "the entry before it has no number yet"
    );
    w.committed(
        1,
        &[101],
        &[],
        foot(&[whole::Access::Write(cell(0), cell(0) + 8)]),
        11,
    );
    assert!(
        w.claim(3, false).is_none(),
        "nothing starts while a thread waits for a number of its own"
    );
    let two = w.claim(3, true).expect("entry 2");
    assert_eq!((two.entry, two.after), (2, 11));
    assert!(
        two.before
            .conflicts(&foot(&[whole::Access::Read(cell(0), cell(0) + 8)]))
            .is_some(),
        "the union holds entry 1's write"
    );
    assert!(
        w.claim(3, true).is_none(),
        "entry 3 waits for entry 2's number"
    );
    w.committed(
        2,
        &[102],
        &[],
        foot(&[whole::Access::Read(cell(9), cell(9) + 8)]),
        12,
    );
    let three = w.claim(3, true).expect("entry 3");
    assert_eq!((three.entry, three.after), (3, 12));
    assert!(
        three
            .before
            .conflicts(&foot(&[whole::Access::Write(cell(9), cell(9) + 8)]))
            .is_some(),
        "and entry 2's read"
    );
    w.committed(3, &[103], &[], foot(&[]), 13);
    assert!(
        w.claim(3, true).is_none(),
        "three are numbered and not taken: the depth"
    );
    assert!(w.claim(4, true).is_some(), "a deeper window starts entry 4");
}

/// The lane's turn waits for its own slot and no other, takes what was done once, lets go of what stands before it (what was
/// done and never taken comes back as a stray), and an entry given back is the lane's.
#[test]
fn the_lane_takes_its_own_slot_in_order_and_lets_go_of_what_stands_before_it() {
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    w.name(&chain(&[1, 2, 3]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(3, true).unwrap();
    w.committed(2, &[102], &[], foot(&[]), 12);
    let three = w.claim(3, true).unwrap();
    // Entry 3 is done; entry 2 is not: the lane at 2 waits for 2 only, and takes it when it is done.
    w.committed(3, &[103], &[], foot(&[]), 13);
    assert!(w.finish_ok(three.entry, 13).is_ok());
    let waiter = {
        let w = w.clone();
        std::thread::spawn(move || w.take(&[102], &[]))
    };
    std::thread::sleep(std::time::Duration::from_millis(30));
    assert!(
        !waiter.is_finished(),
        "entry 2 is not done: the lane waits for it, though entry 3 is"
    );
    assert!(w.finish_ok(two.entry, 12).is_ok());
    let taken = waiter.join().unwrap();
    assert_eq!((taken.front, taken.dirty), (Some(12), false));
    // Entry 1 was `victory-front`'s and is released with entry 2's taking; entry 3 stays, done.
    assert_eq!(w.untaken(), 1);
    let taken = w.take(&[103], &[]);
    assert_eq!(taken.front, Some(13));
    assert_eq!(w.untaken(), 0);
    // A given-back entry is the lane's: nothing comes back, and nothing claims it afterwards.
    let w: Window<u64> = Window::new();
    w.name(&chain(&[5, 6]));
    w.offer_first(5, &[105], &[]);
    w.committed(5, &[105], &[], foot(&[]), 21);
    let six = w.claim(2, true).unwrap();
    w.finish_err(six.entry);
    assert!(w.take(&[106], &[]).front.is_none());
    assert!(w.claim(3, true).is_none());
    // Done and never taken: a stray when a later one is taken.
    let w: Window<u64> = Window::new();
    w.name(&chain(&[7, 8, 9]));
    w.offer_first(7, &[107], &[]);
    w.committed(7, &[107], &[], foot(&[]), 31);
    let eight = w.claim(3, true).unwrap();
    w.committed(8, &[108], &[], foot(&[]), 32);
    let nine = w.claim(3, true).unwrap();
    w.committed(9, &[109], &[], foot(&[]), 33);
    assert!(w.finish_ok(eight.entry, 32).is_ok() && w.finish_ok(nine.entry, 33).is_ok());
    let taken = w.take(&[109], &[]);
    assert_eq!(
        (taken.front, taken.strays),
        (Some(33), vec![32]),
        "the lane skipped entry 8: it is given back, parked"
    );
}

/// A write of the title that the runtime announces marks the entries that have their number and touch it (by grain), not the one
/// whose own steps wrote it, once each.
#[test]
fn an_announced_write_marks_the_entries_it_touches_and_only_those() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3]));
    w.offer_first(1, &[101], &[]);
    w.committed(
        1,
        &[101],
        &[],
        foot(&[whole::Access::Read(cell(4), cell(4) + 8)]),
        11,
    );
    let _two = w.claim(3, true).unwrap();
    w.committed(
        2,
        &[102],
        &[],
        foot(&[whole::Access::Write(cell(8), cell(8) + 8)]),
        12,
    );
    assert_eq!(w.announce(cell(20), 8, None), 0, "nothing touches it");
    assert_eq!(
        w.announce(cell(4) + 100, 8, Some(1)),
        0,
        "the thread doing entry 1 wrote it"
    );
    assert_eq!(
        w.announce(cell(4) + 100, 8, None),
        1,
        "entry 1 reads that grain"
    );
    assert_eq!(w.announce(cell(8), 8, None), 1, "entry 2 writes it");
    assert_eq!(w.announce(cell(8), 8, None), 0, "marked once");
    assert!(w.finish_ok(2, 12).is_ok());
    let taken = w.take(&[102], &[]);
    assert!(
        taken.dirty && taken.redoable,
        "it was marked, and its steps can be done again"
    );
    // The one `victory-front` did says so too.
    let taken = w.take(&[101], &[]);
    assert!(taken.front.is_none(), "it is in `front::DONE`");
}

/// What stands for every entry that is numbered and not taken holds the threads that make a number of their own back.
#[test]
fn entries_numbered_and_not_taken_are_pending_until_the_lane_takes_them() {
    let w: Window<u64> = Window::new();
    assert!(!w.pending());
    w.name(&chain(&[1, 2]));
    assert!(!w.pending(), "named is not numbered");
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    assert!(w.pending());
    let _ = w.take(&[101], &[]);
    assert!(!w.pending());
}

#[test]
fn the_depth_is_read_as_a_number_between_one_and_the_most() {
    assert_eq!(parse_depth(None), 1);
    assert_eq!(parse_depth(Some("3")), 3);
    assert_eq!(parse_depth(Some(" 4 ")), 4);
    assert_eq!(parse_depth(Some("0")), 1);
    assert_eq!(parse_depth(Some("99")), MOST_DEPTH);
    assert_eq!(parse_depth(Some("many")), 1);
}

/// With the depth flipped down (the A/B) entries that a thread of the window has numbered, is doing or has done still stand: the
/// offer asks the window, not the depth, who has an entry, or `victory-front` would do the same entry a second time beside the
/// thread that has it (two numbers, the steps twice, the first number never sent).
#[test]
fn an_entry_a_thread_of_the_window_has_is_held_whatever_the_depth_says_until_the_lane_takes_it() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3, 4]));
    assert!(!w.holds(2, &[102], &[]), "named: nobody has it");
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    assert!(!w.holds(1, &[101], &[]), "the one `victory-front` does is not the window's");
    let two = w.claim(3, true).expect("entry 2");
    assert!(w.holds(2, &[102], &[]), "claimed");
    assert!(!w.holds(2, &[102], &[1]), "other parts are other lists");
    assert!(!w.holds(2, &[999], &[]), "other lists");
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert!(w.holds(2, &[102], &[]), "numbered, being done");
    assert!(!w.holds(3, &[103], &[]), "the one after it is named only");
    assert!(w.finish_ok(two.entry, 12).is_ok());
    assert!(w.holds(2, &[102], &[]), "done, waiting for the lane");
    let _ = w.take(&[102], &[]);
    assert!(!w.holds(2, &[102], &[]), "taken: the lane has it");
    // Given back before its number: the lane's (or `victory-front`'s), not the window's.
    let three = w.claim(3, true).expect("entry 3");
    assert!(w.holds(3, &[103], &[]));
    w.finish_err(three.entry);
    assert!(!w.holds(3, &[103], &[]));
}

/// What the lane does with an entry the title wrote into since its number: nothing if it did not, again if the steps give the
/// same twice, and never again for an entry with a plan for the card (a redo makes a `Front` with no plan, and the slots the plan
/// committed would show its buffer, given back).
#[test]
fn an_entry_with_a_plan_for_the_card_is_never_done_again() {
    assert_eq!(repair(false, true, false), Repair::Nothing);
    assert_eq!(repair(false, false, true), Repair::Nothing);
    assert_eq!(repair(true, true, false), Repair::Redo);
    assert_eq!(repair(true, false, false), Repair::Keep, "its steps read what steps write");
    assert_eq!(repair(true, true, true), Repair::Keep, "planned for the card");
    assert_eq!(repair(true, false, true), Repair::Keep);
}

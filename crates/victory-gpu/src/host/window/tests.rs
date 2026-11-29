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
    /// The entry declares that shaders write cell `at` (STAGE10): the declaration is made in the order of the line.
    Declare { at: usize },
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
            Op::Declare { at } => vec![whole::Access::Decl(cell(at), cell(at) + G)],
        }
    }

    fn cells(self) -> Vec<usize> {
        match self {
            Op::Copy { dst, src } => vec![dst, src],
            Op::Refresh { at } => vec![at],
            Op::Fill { src } => vec![src],
            Op::Declare { at } => vec![at],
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
            match rng.below(7) {
                0 | 1 => Op::Copy {
                    dst: pick(rng),
                    src: pick(rng),
                },
                2 | 3 => Op::Refresh { at: pick(rng) },
                4 | 5 => Op::Fill { src: pick(rng) },
                // (A few cells: entries that declare the same range are common, which is what the order is for.)
                _ => Op::Declare { at: rng.below(6) as usize },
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
    /// The entries that declared each cell, in the order they did.
    declared: Mutex<Vec<Vec<usize>>>,
    /// Entries that waited for the stage of an entry before them that declares what they declare.
    ordered: AtomicUsize,
}

type State = (Vec<u64>, Vec<u64>, Vec<Vec<u64>>, Vec<Vec<usize>>);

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
            declared: Mutex::new(vec![Vec::new(); CELLS]),
            ordered: AtomicUsize::new(0),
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
            Op::Declare { at } => self.declared.lock().unwrap()[at].push(entry),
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
            self.declared.lock().unwrap().clone(),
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
    let (entry, lists, parts, after) = (claim.entry, claim.lists, claim.parts, claim.after);
    let ctx = whole::Ctx { before: claim.before, after, window: true, running: claim.running };
    if ctx.refuse_with(foot, true).is_some() {
        window.finish_err(entry);
        return;
    }
    // (What it declares that an entry before it, still doing its stage, declares too: it declares after that stage is over.)
    let waits = ctx.declare_after(foot);
    // (Before its number the thread says so: the lane may have taken the entry back from a thread that was slow.)
    if !window.confirm(entry) {
        window.finish_err(entry);
        return;
    }
    if world
        .counter
        .compare_exchange(after, after + 1, SeqCst, SeqCst)
        .is_err()
    {
        window.finish_err(entry);
        return;
    }
    let number = after + 1;
    world.numbers.lock().unwrap()[idx] = Some(number);
    window.committed(entry, &lists, &parts, foot.clone(), number);
    if !waits.is_empty() {
        world.ordered.fetch_add(1, SeqCst);
        let (over, _) = window.wait_staged_within(&waits, std::time::Duration::from_secs(20));
        assert!(over, "the entries {waits:?} before entry {entry} finished their stage");
    }
    world.run(idx, ops);
    let _ = window.finish_ok(entry, number);
}

/// What the run counted.
#[derive(Default, Debug)]
struct Seen {
    by_window: usize,
    by_front: usize,
    by_lane: usize,
    redone: usize,
    dirty_kept: usize,
    lane_numbered: usize,
    ordered: usize,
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
                        window.front_done(p as u64);
                    })
                    .join()
                    .unwrap();
                }
                let taken = window.take(&[p], &[], Some(p as u64));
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
                    // (The entries behind it in the chain go on from its number, beside what the lane does for it.)
                    if let Item::Sub { foot, .. } = &items[p] {
                        if window.wants_number(p as u64, &[p], &[]) {
                            assert!(window.lane_numbered(p as u64, &[p], &[], foot.clone(), number));
                            seen.lane_numbered += 1;
                        }
                    }
                    world.run(p, ops);
                    window.front_done(p as u64);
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
    assert_eq!(window.parked(), 0, "seed {seed}: the lane keeps the order it named: nothing stands parked");
    let (got, want) = (world.state(), reference.state());
    assert_eq!(got.0, want.0, "seed {seed}: title memory");
    assert_eq!(got.1, want.1, "seed {seed}: host copies");
    assert_eq!(got.2, want.2, "seed {seed}: what each step observed");
    assert_eq!(got.3, want.3, "seed {seed}: the order the entries declared each range in");
    seen.ordered = world.ordered.load(SeqCst);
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
        all.lane_numbered += seen.lane_numbered;
        all.ordered += seen.ordered;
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
    assert!(
        all.lane_numbered > 0,
        "entries the lane does itself are numbered in the window, and the chain goes on from them: {all:?}"
    );
    assert!(
        all.ordered > 0,
        "entries that declare what an entry before them declares waited for its stage: {all:?}"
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
        std::thread::spawn(move || w.take(&[102], &[], None))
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
    let taken = w.take(&[103], &[], None);
    assert_eq!(taken.front, Some(13));
    assert_eq!(w.untaken(), 0);
    // A given-back entry is the lane's: nothing comes back, and nothing claims it afterwards.
    let w: Window<u64> = Window::new();
    w.name(&chain(&[5, 6]));
    w.offer_first(5, &[105], &[]);
    w.committed(5, &[105], &[], foot(&[]), 21);
    let six = w.claim(2, true).unwrap();
    w.finish_err(six.entry);
    assert!(w.take(&[106], &[], None).front.is_none());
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
    let taken = w.take(&[109], &[], None);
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
    let taken = w.take(&[102], &[], None);
    assert!(
        taken.dirty && taken.redoable,
        "it was marked, and its steps can be done again"
    );
    // The one `victory-front` did says so too.
    let taken = w.take(&[101], &[], None);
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
    let _ = w.take(&[101], &[], None);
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
    let _ = w.take(&[102], &[], None);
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

/// An entry that was done and not taken because the lane did a later one first keeps its footprint in what later claims are
/// checked against, and keeps being marked by the title's writes, until its own turn: its stage B has not happened. (Before, the
/// slot was released with the later one's taking, and an entry could be prepared beside the stray's stage B unchecked.)
#[test]
fn a_stray_keeps_its_footprint_and_its_marks_until_the_lane_takes_its_own_lists() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3, 4]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let _two = w.claim(4, true).unwrap();
    w.committed(2, &[102], &[], foot(&[whole::Access::Write(cell(5), cell(5) + 8)]), 12);
    let _three = w.claim(4, true).unwrap();
    w.committed(3, &[103], &[], foot(&[whole::Access::Read(cell(9), cell(9) + 8)]), 13);
    assert!(w.finish_ok(2, 12).is_ok() && w.finish_ok(3, 13).is_ok());
    // The lane takes entry 1, then skips entry 2 for entry 3.
    let _ = w.take(&[101], &[], Some(1));
    let taken = w.take(&[103], &[], Some(3));
    assert_eq!((taken.front, taken.strays), (Some(13), vec![12]), "entry 2 comes back as a stray, to be parked");
    assert_eq!(w.parked(), 1, "its slot stays: the lane has not done its stage B");
    assert_eq!(w.untaken(), 0, "it does not count against the depth, nor hold back threads that make a number of their own");
    assert!(!w.pending());
    // An entry claimed now is checked against the stray's write.
    let four = w.claim(4, true).expect("entry 4");
    assert!(
        four.before.conflicts(&foot(&[whole::Access::Read(cell(5), cell(5) + 8)])).is_some(),
        "entry 2's write is still in the union: entry 4 is not prepared beside the stray's stage B unchecked"
    );
    // The title writes what the stray read or wrote: it is marked, for the lane's turn.
    assert_eq!(w.announce(cell(5), 8, None), 1);
    assert!(w.holds(2, &[102], &[]), "it is not offered to anybody again");
    assert_eq!(w.offer_first(2, &[102], &[]), Offer::Pool);
    // Its own turn: the work comes from the parked store, the slot says what the title wrote since, and the slot is released later.
    let own = w.take(&[102], &[], Some(2));
    assert!(own.front.is_none() && own.dirty && own.redoable, "the parked work is the front's; the slot says it is dirty and can be done again");
    assert_eq!(w.parked(), 0);
}

/// What `victory-front` did and the lane skipped is a stray too: its slot stays until its turn or until it is let go of
/// (its entry left the line, or too much waited).
#[test]
fn what_victory_front_did_and_the_lane_skipped_stays_until_its_turn_or_is_let_go_of() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[whole::Access::Write(cell(2), cell(2) + 8)]), 11);
    let _two = w.claim(3, true).unwrap();
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert!(w.finish_ok(2, 12).is_ok());
    let taken = w.take(&[102], &[], Some(2));
    assert_eq!(taken.front, Some(12));
    assert_eq!(w.parked(), 1, "entry 1 was numbered and the lane did not take it first");
    assert_eq!(w.announce(cell(2), 8, None), 1, "the title's write marks it");
    assert!(w.holds(1, &[101], &[]));
    assert_eq!(w.let_go(2), 0, "only parked slots are let go of");
    assert_eq!(w.let_go(1), 1);
    assert_eq!(w.parked(), 0);
    // Reaped: the entries the line does not hold any more.
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let _two = w.claim(2, true).unwrap();
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert!(w.finish_ok(2, 12).is_ok());
    let _ = w.take(&[102], &[], Some(2));
    assert_eq!(w.parked(), 1);
    assert_eq!(w.reap(|_| true), 0, "the line still holds it");
    assert_eq!(w.reap(|entry| entry != 1), 1, "it does not");
    assert_eq!(w.parked(), 0);
}

/// A slot that has the same lists as the lane's entry but is another entry's is a pooled list's address reused: the lane does not
/// take its work.
#[test]
fn the_lane_takes_the_slot_of_its_own_entry_not_one_of_the_same_lists_of_another() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[5, 6]));
    w.offer_first(5, &[105], &[]);
    w.committed(5, &[105], &[], foot(&[]), 11);
    let six = w.claim(2, true).unwrap();
    w.committed(6, &[106], &[], foot(&[]), 12);
    assert!(w.finish_ok(six.entry, 12).is_ok());
    // The submission the lane does is entry 9, which got the pooled list the stale slot of entry 6 stands for.
    let taken = w.take(&[106], &[], Some(9));
    assert!(taken.front.is_none() && taken.strays.is_empty(), "no slot of entry 9: nothing is taken, nothing is released");
    assert_eq!(w.untaken(), 2);
    assert_eq!(w.take(&[106], &[], Some(6)).front, Some(12));
}

/// An entry the window did not take (given back, or `victory-front` declined it) is done by the lane, which takes a number of
/// its own: the entries after it in the chain go on from that number, against the footprint of what the lane does, instead of
/// waiting for the next offer.
#[test]
fn the_chain_goes_on_from_the_number_the_lane_took_for_an_entry_nobody_prepared() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3, 4]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(4, true).unwrap();
    w.finish_err(two.entry);
    assert!(w.claim(4, true).is_none(), "entry 3 follows an entry that has no number");
    let _ = w.take(&[101], &[], Some(1));
    // The lane's turn at entry 2: nobody has it.
    let taken = w.take(&[102], &[], Some(2));
    assert!(taken.front.is_none());
    assert!(w.wants_number(2, &[102], &[]));
    assert!(!w.wants_number(2, &[999], &[]), "other lists");
    assert!(w.lane_numbered(2, &[102], &[], foot(&[whole::Access::Write(cell(7), cell(7) + 8)]), 12));
    assert!(!w.wants_number(2, &[102], &[]), "numbered once");
    let three = w.claim(4, true).expect("entry 3 goes on from the lane's number");
    assert_eq!((three.entry, three.after), (3, 12));
    assert!(
        three.before.conflicts(&foot(&[whole::Access::Read(cell(7), cell(7) + 8)])).is_some(),
        "it is prepared beside what the lane does for entry 2, against its footprint"
    );
    assert_eq!(w.untaken(), 0, "the lane's own entry is taken: it does not hold the depth or the threads that make a number");
}

/// A number taken by someone else while entries stand numbered and not taken (they will be sent after it) is counted.
#[test]
fn a_number_taken_below_entries_numbered_and_not_taken_is_counted_as_a_skew() {
    let w: Window<u64> = Window::new();
    assert_eq!(w.skewed_by(5), 0, "nothing stands");
    w.name(&chain(&[1, 2, 3]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let _two = w.claim(3, true).unwrap();
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert_eq!(w.skewed_by(13), 2, "numbers 11 and 12 will be sent after 13");
    assert_eq!(w.skewed_by(12), 1);
    assert_eq!(w.skewed_by(11), 0);
    let _ = w.take(&[101], &[], Some(1));
    assert_eq!(w.skewed_by(13), 1, "the lane took the first");
}

/// The lane waits for a slot of the window with no bound; it says so, once for each wait, with the entry and its state.
#[test]
fn the_lane_says_once_when_it_waits_longer_than_the_limit_for_an_entry_of_the_window() {
    let slow = |limit_ms: u64, wait_ms: u64| {
        let w: Arc<Window<u64>> = Arc::new(Window::new());
        w.name(&chain(&[1, 2]));
        w.offer_first(1, &[101], &[]);
        w.committed(1, &[101], &[], foot(&[]), 11);
        let two = w.claim(2, true).unwrap();
        w.committed(2, &[102], &[], foot(&[]), 12);
        let lane = {
            let w = w.clone();
            std::thread::spawn(move || w.take_within(&[102], &[], Some(2), std::time::Duration::from_millis(limit_ms), std::time::Duration::from_secs(60)))
        };
        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
        assert!(w.finish_ok(two.entry, 12).is_ok());
        lane.join().unwrap()
    };
    let taken = slow(20, 200);
    assert_eq!((taken.slow, taken.front), (1, Some(12)), "over the limit: once, however long it goes on");
    assert!(taken.waited >= 150_000_000);
    let taken = slow(60_000, 30);
    assert_eq!((taken.slow, taken.front), (0, Some(12)), "under the limit: nothing is said");
    // What it says.
    let slot: Slot<u64> = Slot {
        entry: 7,
        lists: vec![1, 2],
        parts: Vec::new(),
        follows: None,
        st: St::Running,
        by_front: false,
        number: Some(33),
        foot: None,
        done: None,
        dirty: true,
        confirmed: false,
        staged: false,
    };
    let text = describe_wait(std::time::Duration::from_millis(250), &slot);
    for part in ["250 ms", "entry 7", "2 lists", "Running", "Some(33)", "title wrote into it since: true"] {
        assert!(text.contains(part), "{text:?} names {part}");
    }
}

/// Named, claimed by a thread of the window, given back: the lane that comes to the entry does not wait for anything (the slot
/// is the lane's, at once). The hang of S8-0 was a lane that stood still with the window doing nothing: every claim was given back.
#[test]
fn an_entry_that_was_named_claimed_and_given_back_does_not_make_the_lane_wait() {
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    w.name(&chain(&[1, 2, 3]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(3, true).expect("entry 2 is claimed");
    w.finish_err(two.entry);
    let (sent, received) = std::sync::mpsc::channel();
    let lane = {
        let w = w.clone();
        std::thread::spawn(move || {
            let _ = w.take(&[101], &[], Some(1));
            let taken = w.take(&[102], &[], Some(2));
            sent.send((taken.front, taken.waited, taken.slow, taken.revoked)).unwrap();
        })
    };
    let got = received.recv_timeout(std::time::Duration::from_secs(10)).expect("the lane did not wait for an entry that was given back");
    lane.join().unwrap();
    assert_eq!(got, (None, 0, 0, 0), "nothing taken, no wait, nothing said");
    assert!(w.wants_number(2, &[102], &[]), "the slot is the lane's");
    // And a thread that claimed it and gave it back after the lane's turn changes nothing.
    w.finish_err(two.entry);
    assert!(w.wants_number(2, &[102], &[]));
}

/// A thread that claimed an entry and does not say it is about to number it (it is slow, or stuck before its number) does not
/// hold the lane for more than the limit: the entry is the lane's, and the thread is told no when it asks.
#[test]
fn a_claim_that_never_answers_is_taken_back_and_the_thread_may_not_number_the_entry() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2, 3]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(3, true).expect("entry 2");
    let _ = w.take(&[101], &[], Some(1));
    let began = std::time::Instant::now();
    let taken = w.take_within(&[102], &[], Some(2), std::time::Duration::from_secs(60), std::time::Duration::from_millis(40));
    assert!(began.elapsed() >= std::time::Duration::from_millis(40) && began.elapsed() < std::time::Duration::from_secs(5));
    assert_eq!((taken.front, taken.revoked), (None, 1));
    assert!(!w.confirm(two.entry), "the thread is told no: it gives the entry back before its number");
    assert!(w.wants_number(2, &[102], &[]), "the lane does it, and the chain goes on from its number");
    assert!(w.lane_numbered(2, &[102], &[], foot(&[]), 12));
    let three = w.claim(3, true).expect("entry 3");
    assert_eq!((three.entry, three.after), (3, 12));
}

/// A thread that has said it is about to number the entry is waited for, however long its steps take (the watchdog says so).
#[test]
fn a_thread_that_confirmed_is_waited_for_past_the_claim_limit() {
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    w.name(&chain(&[1, 2]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(2, true).expect("entry 2");
    assert!(w.confirm(two.entry));
    let lane = {
        let w = w.clone();
        std::thread::spawn(move || w.take_within(&[102], &[], Some(2), std::time::Duration::from_secs(60), std::time::Duration::from_millis(10)))
    };
    std::thread::sleep(std::time::Duration::from_millis(120));
    assert!(!lane.is_finished(), "the thread has its number to take: the lane waits");
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert!(w.finish_ok(two.entry, 12).is_ok());
    let taken = lane.join().unwrap();
    assert_eq!((taken.front, taken.revoked), (Some(12), 0));
}


/// A window of entries that declare shaders write ranges (STAGE10): an entry that declares a range an entry before it declares, and
/// that entry's stage is not over, is told to wait for it; entries that declare other ranges, or whose stage is over, are not.
#[test]
fn an_entry_waits_for_the_stage_of_the_entries_that_declare_what_it_declares() {
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    w.name(&chain(&[1, 2, 3]));
    assert_eq!(w.offer_first(1, &[101], &[]), Offer::Front);
    let decl = |lo: usize, hi: usize| foot(&[whole::Access::Decl(cell(lo), cell(hi))]);
    // `victory-front` has entry 1's number and is doing its steps.
    w.committed(1, &[101], &[], decl(4, 6), 11);
    let two = w.claim(3, true).expect("entry 2");
    assert_eq!(two.running.iter().map(|r| r.0).collect::<Vec<_>>(), vec![1], "entry 1 has not finished its stage");
    let mine = decl(5, 8);
    let ctx = whole::Ctx { before: two.before, after: two.after, window: true, running: two.running };
    assert_eq!(ctx.refuse_with(&mine, true), None, "ranges that overlap are not a conflict in the window");
    assert_eq!(ctx.declare_after(&mine), vec![1], "but they are declared in the order of the line");
    assert!(ctx.declare_after(&decl(20, 22)).is_empty(), "other ranges wait for nobody");
    assert!(ctx.refuse_with(&foot(&[whole::Access::Read(cell(5), cell(5) + 8)]), true).is_some(), "a read of a declared range is a conflict");
    // It waits until `victory-front` says its stage is over.
    let waiter = {
        let w = w.clone();
        std::thread::spawn(move || w.wait_staged_within(&[1], std::time::Duration::from_secs(10)))
    };
    std::thread::sleep(std::time::Duration::from_millis(40));
    assert!(!waiter.is_finished(), "entry 1's stage is not over");
    w.front_done(1);
    let (over, waited) = waiter.join().unwrap();
    assert!(over && waited >= 30_000_000, "{over} {waited}");
    // A window thread's entry is over when it finishes, and a wait that runs out says so.
    w.committed(2, &[102], &[], decl(20, 21), 12);
    assert!(!w.wait_staged_within(&[2], std::time::Duration::from_millis(30)).0, "entry 2 is still doing its steps");
    assert!(w.finish_ok(2, 12).is_ok());
    assert!(w.wait_staged_within(&[2], std::time::Duration::from_millis(30)).0);
    // An entry the window does not have any more is over, and entries that declare nothing are not waited for.
    assert!(w.wait_staged_within(&[99], std::time::Duration::from_millis(30)).0);
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[whole::Access::Write(cell(0), cell(0) + 8)]), 11);
    assert!(w.claim(3, true).expect("entry 2").running.is_empty(), "entry 1 declares nothing");
}

/// REVIEW11 S2: an entry whose wait for the declaration order runs out is told so (it is given back to the lane, never goes on), and
/// the time out is counted; one whose entries finish in time goes on.
#[test]
fn a_wait_for_the_declaration_order_that_runs_out_says_no_and_is_counted() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2]));
    assert_eq!(w.offer_first(1, &[101], &[]), Offer::Front);
    let decl = foot(&[whole::Access::Decl(cell(4), cell(6))]);
    // `victory-front` has entry 1's number and has not finished its stage.
    w.committed(1, &[101], &[], decl, 11);
    let before = STATS[ORDERED_TIMEOUT].load(Ordering::Relaxed);
    assert!(!wait_staged_in(&w, &[1], std::time::Duration::from_millis(30)), "entry 1 is still doing its steps: the entry may not go on");
    assert!(STATS[ORDERED_TIMEOUT].load(Ordering::Relaxed) > before, "the timeout is counted");
    w.front_done(1);
    let before = STATS[ORDERED_TIMEOUT].load(Ordering::Relaxed);
    assert!(wait_staged_in(&w, &[1], std::time::Duration::from_millis(30)), "its stage is over now");
    assert!(STATS[ORDERED_TIMEOUT].load(Ordering::Relaxed) >= before);
}

/// The lane does an entry itself and numbers it in the window: the entries after it that declare what it declares wait until the
/// lane says its steps are over.
#[test]
fn the_lane_s_own_entry_is_waited_for_until_its_steps_are_over() {
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2]));
    // (Entry 1 was named, nobody claimed it: the lane takes it, finds it its own, numbers it in the window.)
    let taken = w.take(&[101], &[], Some(1));
    assert_eq!((taken.front, taken.unclaimed), (None, 1), "named and never claimed is counted");
    assert!(w.wants_number(1, &[101], &[]));
    let decl = foot(&[whole::Access::Decl(cell(3), cell(4))]);
    assert!(w.lane_numbered(1, &[101], &[], decl, 11));
    assert!(!w.wait_staged_within(&[1], std::time::Duration::from_millis(30)).0, "the lane is at the start of its steps");
    let two = w.claim(3, true).expect("entry 2 follows the lane's number");
    assert_eq!(two.running.iter().map(|r| r.0).collect::<Vec<_>>(), vec![1]);
    w.front_done(1);
    assert!(w.wait_staged_within(&[1], std::time::Duration::from_millis(30)).0);
    // Asked again, the same entry is not unclaimed twice.
    assert_eq!(w.take(&[101], &[], Some(1)).unclaimed, 0);
}

/// Entries with declarations in a random line, done by real threads beside `victory-front` and the lane, declare each range in the
/// order of the line (what the model keeps beside the steps' effects): the same as the serial lane, whatever the threads do.
#[test]
fn declaring_entries_are_let_through_and_ordered_whatever_the_threads_do() {
    let mut declaring = 0usize;
    let mut ordered = 0usize;
    for seed in 1..=200u64 {
        let seen = run(seed ^ 0x77d1, seed % 3 == 0);
        ordered += seen.ordered;
        declaring += seen.by_window;
    }
    assert!(declaring > 100, "{declaring} entries were done by the window");
    assert!(ordered > 0, "{ordered} entries waited for an entry before them that declares what they declare");
}

/// Runs `f` on a thread and says so, instead of hanging the test run, if it does not end in `limit`.
fn within<T: Send + 'static>(limit: std::time::Duration, what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(limit).unwrap_or_else(|_| panic!("HANG11: {what} did not end in {limit:?}: the lane waits for work nobody does"))
}

/// HANG11 (the S8-0, S10-0 and S11-0 hangs, "the window holds: 23296:Running#11550+ 23296:Named/front"): a thread of the window
/// had entry 2 for some lists and finished it; the line offered the same entry number again for other lists, to `victory-front`,
/// which took its number and said so to the window. The window found the slot of the number (the thread's, for the first lists),
/// made it "Running" again with nobody to finish it, and kept the second slot "Named" for ever: the lane's turn for the second
/// lists waited for the first slot, for ever. One slot for each entry number, and a commit that finds the slot of other lists
/// leaves it alone: the lane's turn ends, and what the thread did stays for its own lists.
#[test]
fn an_entry_offered_again_for_other_lists_does_not_leave_the_lane_waiting_for_work_nobody_does() {
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    w.name(&chain(&[1, 2, 3]));
    assert_eq!(w.offer_first(1, &[101], &[]), Offer::Front);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(3, true).expect("entry 2");
    assert!(w.confirm(two.entry));
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert!(w.finish_ok(2, 12).is_ok(), "the thread of the window did entry 2: it stands done");
    let _ = w.take(&[101], &[], Some(1));
    // The line offers entry 2 again, for other lists (and parts): whoever is told to prepare it does what `victory-front` does.
    let by_front = w.offer_first(2, &[202], &[7]) == Offer::Front;
    if by_front {
        w.committed(2, &[202], &[7], foot(&[]), 13);
        w.front_done(2);
    }
    assert!(Window::unique(&w.lock().slots), "one slot for each entry number");
    let taken = {
        let w = w.clone();
        within(std::time::Duration::from_secs(5), "the lane's turn for entry 2 under its new lists", move || w.take(&[202], &[7], Some(2)))
    };
    assert!(taken.front.is_none(), "nothing was done for the new lists by a thread of the window: they are `victory-front`'s or the lane's");
    // What the thread did stays for the lists it was done for: it is a stray when a later entry is taken (and parked for its turn).
    let later = w.take(&[103], &[], Some(3));
    assert!(later.front.is_none() && later.strays == vec![12], "{:?} {:?}", later.front, later.strays);
}

/// A thread that claimed the entry and has not said it will number it is told no when the line offers the entry again for other
/// lists, and the entry is `victory-front`'s; one that said so has its number, and the entry is the lane's.
#[test]
fn an_entry_claimed_and_offered_again_for_other_lists_is_front_s_and_the_thread_is_told_no() {
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    w.name(&chain(&[1, 2]));
    assert_eq!(w.offer_first(1, &[101], &[]), Offer::Front);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(3, true).expect("entry 2");
    // (The thread has not said it is about to take the number.)
    assert_eq!(w.offer_first(2, &[202], &[]), Offer::Front, "nobody numbered it: it is made again for the new lists, and `victory-front` has it");
    assert!(!w.confirm(two.entry), "the thread is told no, before its number");
    w.finish_err(two.entry);
    w.committed(2, &[202], &[], foot(&[]), 12);
    w.front_done(2);
    assert!(Window::unique(&w.lock().slots));
    let _ = w.take(&[101], &[], Some(1));
    let taken = within(std::time::Duration::from_secs(5), "the lane's turn", {
        let w = w.clone();
        move || w.take(&[202], &[], Some(2))
    });
    assert!(taken.front.is_none(), "it is in `front::DONE`");
    assert_eq!(w.untaken(), 0);
    // A thread that confirmed has its number: the lane does the entry itself and the thread's work stands for its lists.
    let w: Window<u64> = Window::new();
    w.name(&chain(&[1, 2]));
    w.offer_first(1, &[101], &[]);
    w.committed(1, &[101], &[], foot(&[]), 11);
    let two = w.claim(3, true).expect("entry 2");
    assert!(w.confirm(two.entry));
    assert_ne!(w.offer_first(2, &[202], &[]), Offer::Front, "a thread is about to number it: not given to `victory-front`");
    assert!(Window::unique(&w.lock().slots));
    w.committed(2, &[102], &[], foot(&[]), 12);
    assert!(w.finish_ok(2, 12).is_ok());
    assert!(Window::unique(&w.lock().slots));
}

/// At random: entries offered again for other lists, and for the same ones, with threads of the window claiming, confirming,
/// numbering and finishing at their own pace, `victory-front` numbering what it is given, and the lane taking in order: the lane's
/// turn always ends, and no two slots ever carry one entry number.
#[test]
fn the_lane_s_turn_ends_whatever_the_line_offers_again_and_the_threads_do() {
    for seed in 1..=300u64 {
        within(std::time::Duration::from_secs(60), &format!("seed {seed}"), move || offered_again(seed));
    }
}

fn offered_again(seed: u64) {
    use std::sync::atomic::Ordering::SeqCst;
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let entries = 8 + rng.below(10);
    let other: Vec<bool> = (0..entries).map(|_| rng.below(3) == 0).collect();
    let pause: Vec<u64> = (0..entries * 4).map(|_| rng.below(4)).collect();
    let pause = Arc::new(pause);
    let w: Arc<Window<u64>> = Arc::new(Window::new());
    let counter = Arc::new(AtomicU64::new(100));
    let stop = Arc::new(AtomicBool::new(false));
    fn nap(n: u64) {
        match n {
            0 => {}
            1 => std::thread::yield_now(),
            n => std::thread::sleep(std::time::Duration::from_micros(n * 80)),
        }
    }
    let mut threads = Vec::new();
    for t in 0..3u64 {
        let (w, counter, stop, pause) = (w.clone(), counter.clone(), stop.clone(), pause.clone());
        threads.push(std::thread::spawn(move || {
            let mut at = t as usize;
            while !stop.load(SeqCst) {
                let Some(claim) = w.claim(3, true) else {
                    std::thread::yield_now();
                    continue;
                };
                at += 1;
                nap(pause[at % pause.len()]);
                if !w.confirm(claim.entry) {
                    w.finish_err(claim.entry);
                    continue;
                }
                nap(pause[(at + 1) % pause.len()]);
                if counter.compare_exchange(claim.after, claim.after + 1, SeqCst, SeqCst).is_err() {
                    w.finish_err(claim.entry);
                    continue;
                }
                let number = claim.after + 1;
                w.committed(claim.entry, &claim.lists, &claim.parts, foot(&[]), number);
                nap(pause[(at + 2) % pause.len()]);
                let _ = w.finish_ok(claim.entry, number);
            }
        }));
    }
    for p in 0..entries {
        let entry = p + 1;
        let ahead: Vec<u64> = (entry..=entries).take(3).collect();
        w.name(&chain(&ahead));
        let (lists, parts): (Vec<usize>, Vec<usize>) = if other[p as usize] { (vec![entry as usize + 1000], vec![9]) } else { (vec![entry as usize + 100], Vec::new()) };
        nap(pause[(p * 4) as usize]);
        let by_front = w.offer_first(entry, &lists, &parts) == Offer::Front;
        if by_front {
            // (`victory-front`: numbers what it is given, says so, does its steps, and the lane joins it before its turn.)
            let (w, counter, lists, parts, pause) = (w.clone(), counter.clone(), lists.clone(), parts.clone(), pause.clone());
            std::thread::spawn(move || {
                nap(pause[(p * 4 + 1) as usize]);
                let number = counter.fetch_add(1, SeqCst) + 1;
                w.committed(entry, &lists, &parts, foot(&[]), number);
                nap(pause[(p * 4 + 2) as usize]);
                w.front_done(entry);
            })
            .join()
            .unwrap();
        }
        assert!(Window::unique(&w.lock().slots), "seed {seed}: one slot for each entry number");
        let taken = w.take(&lists, &parts, Some(entry));
        assert!(Window::unique(&w.lock().slots), "seed {seed}: one slot for each entry number");
        if !by_front && taken.front.is_none() {
            // (The lane prepares it: it numbers it in the window when the slot is its own, and the chain goes on from there.)
            let number = counter.fetch_add(1, SeqCst) + 1;
            if w.wants_number(entry, &lists, &parts) {
                assert!(w.lane_numbered(entry, &lists, &parts, foot(&[]), number));
            }
            w.front_done(entry);
        }
    }
    stop.store(true, SeqCst);
    for t in threads {
        t.join().unwrap();
    }
    assert!(Window::unique(&w.lock().slots), "seed {seed}: one slot for each entry number");
}

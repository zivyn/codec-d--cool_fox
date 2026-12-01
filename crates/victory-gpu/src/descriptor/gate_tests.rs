//! The watermark of the heap-sync rounds and the wait the card's queue is given on it (`VICTORY_HEAP_FENCE`): what a round
//! covers, what the fence says, and that a submission whose lists are given to the card never runs before the records the
//! title wrote ahead of its ask are in the host heap, with the thread that sent it never having waited. No card is used: the
//! card is a thread that starts a submission when the fence has reached its ask, and the title's records are a counter.

use super::Rounds;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// How long a thread of the model may go without anything moving before the model is called hung. Not a speed bound: the
/// model's threads give each other the processor all the time, and on a runner with 16 busy processes beside it a seed
/// takes minutes (the lane of one took more than the 20 s it was once given, in 5 of 13 runs beside 6 or 16 busy processes, and the order the test is for
/// was never broken).
const STALL: Duration = Duration::from_secs(120);

/// A small generator, so that a failing order can be run again by its seed.
struct Rng(u64);

impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.bits() % n.max(1)
    }

    /// Gives other threads the processor a few times, as a thread that is late or early would.
    fn dawdle(&mut self) {
        for _ in 0..self.below(40) {
            std::thread::yield_now();
        }
        if self.below(50) == 0 {
            std::thread::sleep(Duration::from_micros(self.below(300)));
        }
    }
}

#[test]
fn a_round_covers_every_ask_made_before_it_began() {
    let mut rounds = Rounds::default();
    let a = rounds.ask();
    let b = rounds.ask();
    assert!(rounds.pending());
    let covers = rounds.begin();
    // An ask made while the round runs is not covered by it.
    let c = rounds.ask();
    rounds.finish(covers);
    assert!(rounds.covers(a) && rounds.covers(b));
    assert!(!rounds.covers(c));
    assert!(rounds.pending());
    let covers = rounds.begin();
    rounds.finish(covers);
    assert!(rounds.covers(c));
    assert!(!rounds.pending());
}

#[test]
fn the_fence_only_rises_and_says_what_the_rounds_covered() {
    let mut rounds = Rounds::default();
    // Without a fence nothing is said.
    let a = rounds.ask();
    let covers = rounds.begin();
    rounds.finish(covers);
    assert_eq!(rounds.due_signal(), None);
    // A fence made after those rounds starts at what they did, so that a wait on `a` is met.
    rounds.fence_made();
    assert_eq!(rounds.signalled, a);
    assert_eq!(rounds.due_signal(), None, "nothing new since it was made");
    let b = rounds.ask();
    let c = rounds.ask();
    let covers = rounds.begin();
    rounds.finish(covers);
    assert_eq!(rounds.due_signal(), Some(c), "one signal covers both asks");
    assert!(b < c);
    assert_eq!(
        rounds.due_signal(),
        None,
        "the same value is not signalled twice"
    );
    // A round that ended late, with fewer asks than another, does not take the value down.
    rounds.finish(a);
    assert_eq!(rounds.done, c);
    assert_eq!(rounds.due_signal(), None);
}

#[test]
fn a_fence_made_while_a_round_runs_is_signalled_by_it() {
    let mut rounds = Rounds::default();
    let mine = rounds.ask();
    let covers = rounds.begin();
    // The lane finds the ask not covered and makes the fence (value: what is done, 0).
    assert!(!rounds.covers(mine));
    rounds.fence_made();
    assert_eq!(rounds.signalled, 0);
    rounds.finish(covers);
    assert_eq!(rounds.due_signal(), Some(mine));
}

/// One run of the model: a lane that asks and hands each submission to the card without waiting, a heap-sync thread that
/// makes rounds (some early, for no ask), and a card that starts a submission when its fence value is reached.
/// Returns (asks, rounds that covered asks).
fn model(seed: u64, submissions: u64) -> (u64, u64) {
    struct Shared {
        rounds: Mutex<Rounds>,
        wake: Condvar,
        /// The title's records written so far, and the most that a round has put into the host heap.
        written: AtomicU64,
        synced: AtomicU64,
        /// The fence's value as the card sees it.
        fence: AtomicU64,
        stop: std::sync::atomic::AtomicBool,
        rounds_with_asks: AtomicU64,
    }
    let shared = Arc::new(Shared {
        rounds: Mutex::new(Rounds::default()),
        wake: Condvar::new(),
        written: AtomicU64::new(0),
        synced: AtomicU64::new(0),
        fence: AtomicU64::new(0),
        stop: std::sync::atomic::AtomicBool::new(false),
        rounds_with_asks: AtomicU64::new(0),
    });
    // The thread of the rounds, as `sync_thread` makes them.
    let sync = {
        let shared = shared.clone();
        std::thread::spawn(move || {
            let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15 | 1);
            loop {
                let mut r = shared.rounds.lock().unwrap();
                let mut asked = r.pending();
                let mut waited = 0;
                while !asked && !shared.stop.load(SeqCst) {
                    let (back, over) = shared
                        .wake
                        .wait_timeout(r, Duration::from_micros(200))
                        .unwrap();
                    r = back;
                    asked = r.pending();
                    waited += 1;
                    // An early round, for no ask, now and then.
                    if over.timed_out() && waited % 3 == 0 {
                        break;
                    }
                }
                if !asked && shared.stop.load(SeqCst) {
                    return;
                }
                let covers = r.begin();
                drop(r);
                // What the title wrote before the ask is read, then the round takes its time, then it is in the host heap.
                let seen = shared.written.load(SeqCst);
                rng.dawdle();
                shared.synced.fetch_max(seen, SeqCst);
                if asked {
                    let mut r = shared.rounds.lock().unwrap();
                    let before = r.done;
                    r.finish(covers);
                    if let Some(value) = r.due_signal() {
                        let was = shared.fence.fetch_max(value, SeqCst);
                        assert!(value >= was, "the fence went down");
                    }
                    if r.done > before {
                        shared.rounds_with_asks.fetch_add(1, SeqCst);
                    }
                    drop(r);
                    shared.wake.notify_all();
                }
            }
        })
    };
    // The card: submissions in order, each with its ask, what the title had written before it, and whether the wait was
    // needed.
    let (to_card, from_lane) = std::sync::mpsc::channel::<(u64, u64, bool)>();
    let card = {
        let shared = shared.clone();
        std::thread::spawn(move || {
            let mut rng = Rng(seed.rotate_left(17) | 1);
            for _ in 0..submissions {
                let (mine, written, waits) = from_lane
                    .recv_timeout(STALL)
                    .expect("the lane sent every submission");
                let began = Instant::now();
                if waits {
                    while shared.fence.load(SeqCst) < mine {
                        assert!(
                            began.elapsed() < STALL,
                            "the card waits for a round that never ends (ask {mine})"
                        );
                        std::thread::yield_now();
                    }
                }
                // The lists run: the records the title wrote before the ask are in the host heap.
                assert!(
                    shared.synced.load(SeqCst) >= written,
                    "a submission ran before the records of its ask were made (ask {mine})"
                );
                rng.dawdle();
            }
        })
    };
    // The lane: it never waits, and it takes the lock only to ask and to look.
    let mut rng = Rng(seed | 1);
    for _ in 0..submissions {
        rng.dawdle();
        // The title writes some records, and then calls.
        let more = 1 + rng.below(5);
        let written = shared.written.fetch_add(more, SeqCst) + more;
        let mut r = shared.rounds.lock().unwrap();
        let mine = r.ask();
        drop(r);
        shared.wake.notify_all();
        rng.dawdle();
        // The send: a round done already needs no wait; else the queue is told to wait on the fence (made on the first need).
        let mut r = shared.rounds.lock().unwrap();
        let waits = !r.covers(mine);
        if waits && !r.fenced {
            r.fence_made();
            shared.fence.fetch_max(r.done, SeqCst);
        }
        drop(r);
        to_card.send((mine, written, waits)).unwrap();
    }
    // (The lane never waits for a round, by what it does above: it asks and looks under the lock and sends. A lane held up by
    // the rounds would leave the card without its submissions, which the card above says.)
    card.join().unwrap();
    shared.stop.store(true, SeqCst);
    shared.wake.notify_all();
    sync.join().unwrap();
    (submissions, shared.rounds_with_asks.load(SeqCst))
}

#[test]
fn a_submission_never_runs_before_the_records_of_its_ask_in_any_order() {
    // 150 orders. The model's threads give each other the processor all the time, which costs nothing on a free machine (the
    // 150 take about a second) and a quantum a time on one with busy processes beside it (minutes): there the orders stop
    // after a budget of time, no sooner than the 5th. Fewer orders looked at, never a failure for being slow.
    let budget = Instant::now();
    for seed in 1..=150u64 {
        if seed > 5 && budget.elapsed() > Duration::from_secs(40) {
            break;
        }
        let (asks, rounds) = model(seed.wrapping_mul(0x2545_F491_4F6C_DD1D), 120);
        // (With a slow lane every ask has a round of its own; never more rounds than asks.)
        assert!(rounds <= asks, "more rounds than asks (seed {seed})");
    }
}

#[test]
fn many_asks_at_once_are_met_by_a_few_rounds_and_nothing_hangs() {
    // The lane asks 500 times before the thread has made one round: the next round covers them all.
    let mut rounds = Rounds::default();
    rounds.fence_made();
    let last = (0..500).map(|_| rounds.ask()).last().unwrap();
    let covers = rounds.begin();
    assert_eq!(covers, last);
    rounds.finish(covers);
    assert_eq!(rounds.due_signal(), Some(last));
    assert!((1..=last).all(|n| rounds.covers(n)));
}

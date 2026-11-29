//! Tests of the mark of finished numbers: what waits for a number to be over (retired objects, descriptor slot flips) must not
//! see a number over while a lower one is not.

use super::*;
use std::sync::Arc;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// The largest `m` with every number `1..=m` in `done`.
fn model(done: &[bool]) -> u64 {
    done.iter().take_while(|&&d| d).count() as u64
}

/// The old rule, `FINISHED.store(last)`: the mark was the number of the last flight landed, whatever stood below it.
#[test]
fn a_number_finished_above_one_that_is_not_does_not_raise_the_mark() {
    let marks = Marks::new();
    assert_eq!(marks.finish_all(&[1, 2]), 2);
    // The window numbered 3, 4 and 5 ahead; the lane, which does an entry nobody prepared, takes 6 and sends it first.
    assert_eq!(marks.finish_all(&[6]), 2, "3, 4 and 5 are not sent: nothing above 2 is over");
    assert_eq!(marks.waiting(), 1);
    assert_eq!(marks.finish_all(&[3]), 3);
    assert_eq!(marks.finish_all(&[5]), 3, "4 is not");
    assert_eq!(marks.finish_all(&[4]), 6, "the hole is filled: 3, 4, 5 and 6 are over together");
    assert_eq!(marks.waiting(), 0);
}

/// A flight lands the numbers it carries, one after the other, in the order the lane sent them: more than one in a batch.
#[test]
fn a_batch_of_flights_that_lands_together_moves_the_mark_over_all_of_them() {
    let marks = Marks::new();
    assert_eq!(marks.finish_all(&[3, 1, 2]), 3, "in any order within a batch");
    assert_eq!(marks.finish_all(&[3, 2]), 3, "a number finished again changes nothing");
    assert_eq!(marks.finish_all(&[]), 3);
}

/// What was prepared for a number and never sent gives the number up, or the mark would stand below it for good.
#[test]
fn a_number_given_up_unsent_fills_its_hole() {
    let marks = Marks::new();
    marks.finish_all(&[1, 3, 4]);
    assert_eq!(marks.mark(), 1);
    assert_eq!(marks.abandon(2), 4);
    let counts = marks.counts();
    assert_eq!(counts.abandoned, 1);
    assert_eq!(marks.counts().abandoned, 0, "counted once");
}

/// At random: every order of finishing the numbers `1..=N`, the mark after each is what the model says and never falls.
#[test]
fn whatever_the_order_the_numbers_finish_in_the_mark_is_the_first_hole() {
    for seed in 1..=300u64 {
        let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
        let count = 1 + rng.below(60) as usize;
        let mut order: Vec<u64> = (1..=count as u64).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let marks = Marks::new();
        let mut done = vec![false; count];
        let mut last = 0;
        let mut at = 0;
        while at < order.len() {
            // (In batches of one to four, as flights land.)
            let batch = (1 + rng.below(4) as usize).min(order.len() - at);
            for &n in &order[at..at + batch] {
                done[n as usize - 1] = true;
            }
            let mark = marks.finish_all(&order[at..at + batch]);
            at += batch;
            assert_eq!(mark, model(&done), "seed {seed}: after {at} of {count}");
            assert!(mark >= last, "seed {seed}: the mark never falls");
            last = mark;
        }
        assert_eq!(last, count as u64, "seed {seed}");
        assert_eq!(marks.waiting(), 0, "seed {seed}");
    }
}

/// The landing thread, the lane and the threads of stage A give numbers up at the same time: the mark ends at the last, and a
/// reader never sees it above the model's first hole.
#[test]
fn numbers_finished_by_threads_at_once_end_at_the_last_and_never_pass_a_hole() {
    for seed in 1..=40u64 {
        let marks = Arc::new(Marks::new());
        let count = 400u64;
        let finished: Arc<Vec<std::sync::atomic::AtomicBool>> = Arc::new((0..count).map(|_| std::sync::atomic::AtomicBool::new(false)).collect());
        let mut threads = Vec::new();
        for t in 0..4u64 {
            let (marks, finished) = (marks.clone(), finished.clone());
            threads.push(std::thread::spawn(move || {
                let mut rng = Rng((seed << 8 | t).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                let mut mine: Vec<u64> = (1..=count).filter(|n| n % 4 == t).collect();
                for i in (1..mine.len()).rev() {
                    mine.swap(i, rng.below(i as u64 + 1) as usize);
                }
                for n in mine {
                    // (Marked before it is told, so that a mark above a number not marked is a mark that passed a hole.)
                    finished[n as usize - 1].store(true, std::sync::atomic::Ordering::SeqCst);
                    let mark = if n % 7 == 0 { marks.abandon(n) } else { marks.finish_all(&[n]) };
                    for below in 1..=mark {
                        assert!(
                            finished[below as usize - 1].load(std::sync::atomic::Ordering::SeqCst),
                            "seed {seed}: the mark {mark} stands over number {below}, which did not finish"
                        );
                    }
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(marks.mark(), count, "seed {seed}");
        assert_eq!(marks.waiting(), 0, "seed {seed}");
    }
}

/// A number nobody finishes (a lost entry) must not stop the mark for good: given up with a count, after a bounded wait.
#[test]
fn a_hole_that_is_never_filled_is_given_up_after_a_bounded_wait() {
    let marks = Marks::new();
    // Number 1 is never finished; the ones above it are, one at a time.
    for n in 2..=(HOLE_MOST as u64 + 1) {
        assert_eq!(marks.finish_all(&[n]), 0, "number 1 is not over: nothing is");
    }
    assert_eq!(marks.waiting(), HOLE_MOST);
    let mark = marks.finish_all(&[HOLE_MOST as u64 + 2]);
    assert_eq!(mark, HOLE_MOST as u64 + 2, "the hole was given up: the numbers above it are over");
    assert_eq!(marks.waiting(), 0);
    let counts = marks.counts();
    assert_eq!(counts.forced, 1);
    assert!(counts.most > HOLE_MOST);
    // The number that was given up finishes late: nothing changes.
    assert_eq!(marks.finish_all(&[1]), mark);
}

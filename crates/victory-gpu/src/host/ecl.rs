//! The calls of `ExecuteCommandLists` a submission sent ahead is given to the queue in (`VICTORY_ECL_BATCH`).
//!
//! The lane gave the queue ~35 calls a frame in ~13 submissions (PLAN2-DX1, the census line of `VICTORY_CRIT`): one call
//! for each part a submission joined (~14: the parts go in the same submission, behind one `Signal`), one call of its own
//! for the list that brings the copies in the card's memory up to date (~8, `card_before`), and the one call of the
//! submission's lists (~13). A call costs the lane ~30 us of its own (the entry into the driver, 31 % of it in the kernel)
//! besides ~7 us for each list it carries (LEV41-SCR's windows with `VICTORY_ONE_CALL` on and off, 23.4 and 37.1 calls of
//! 291 and 295 lists: 2.87 and 3.28 ms). Neither reaches the card any earlier than the one call that holds them all: the
//! lists are all recorded and closed when the first call is made.
//!
//! `VICTORY_ECL_BATCH=1` is the two cuts of that together, each of which also has a switch of its own that this one does
//! not replace (either one on is on):
//!
//! - `VICTORY_ONE_CALL`: the parts of a joined submission are in one call, not one for each part;
//! - `VICTORY_SYNC_FOLD`: the sync list goes first in the call of the submission's lists, not in a call of its own.
//!
//! What stays as it was, and is what the landing reads: the lists and their order on the queue (a part's lists after the
//! part before them, the sync list before the lists that read what it copies), the one `Signal` of the submission's
//! number behind its last list and no other `Signal` of that number, the card's clock behind it, and the count of sends
//! on the queue (`landing::ON_QUEUE`) that the call holding the sync list takes with it. [`calls`] is the one place that
//! says how the lists are cut into calls; both ways of sending (the lane's own and the ordered thread's) use it.

use std::ops::Range;

/// Whether the parts of a joined submission go in one call (`VICTORY_ONE_CALL` or `VICTORY_ECL_BATCH`).
pub(super) fn one_call() -> bool {
    crate::ab::live_flag!("VICTORY_ONE_CALL") || crate::ab::live_flag!("VICTORY_ECL_BATCH")
}

/// Whether the sync list goes in the call of the submission's lists (`VICTORY_SYNC_FOLD` or `VICTORY_ECL_BATCH`).
pub(super) fn sync_fold() -> bool {
    sync_fold_on() || crate::ab::live_flag!("VICTORY_ECL_BATCH")
}

/// `VICTORY_SYNC_FOLD` itself: on unless `=0` since integ56 (CB1-AB1), off in this crate's own tests unless `=1`.
pub(super) fn sync_fold_on() -> bool {
    crate::ab::live_flag_bundle!("VICTORY_SYNC_FOLD")
}

/// The lists `0..len` of a submission cut into the calls they are given in: a call ends where the next of `cuts` (the
/// places of the lists that begin a later call, in order) says. Every list is in one call, in its place; a call is never
/// empty (a cut at 0, at the place of the one before it, or past the end makes no call: the queue is not entered for
/// nothing, and the call that holds the first list is the first call whatever the cuts say). No `cuts` is one call.
pub(super) fn calls(cuts: &[usize], len: usize) -> Vec<Range<usize>> {
    let mut made = Vec::with_capacity(cuts.len() + 1);
    let mut from = 0;
    for &to in cuts.iter().chain([&len]) {
        let to = to.min(len);
        if to > from {
            made.push(from..to);
            from = to;
        }
    }
    made
}

/// The calls not made, for the census (`drvcall::K::ExecuteSaved`): one for each part joined into the call before it and
/// one if the sync list went in the submission's call instead of its own.
pub(super) fn saved(parts_joined: usize, sync_folded: bool) -> u64 {
    (parts_joined + usize::from(sync_folded)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Seed(u64);
    impl Seed {
        fn next(&mut self, below: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % below.max(1)
        }
    }

    #[test]
    fn no_cuts_is_one_call_and_nothing_is_no_call() {
        assert_eq!(calls(&[], 9), vec![0..9]);
        assert_eq!(calls(&[], 0), Vec::<Range<usize>>::new());
        assert_eq!(calls(&[3, 5], 9), vec![0..3, 3..5, 5..9]);
    }

    #[test]
    fn a_call_is_never_empty_and_the_first_holds_the_first_list() {
        // A cut at the start, a repeated cut, a cut at the end and one past it make no call of their own.
        assert_eq!(calls(&[0, 3, 3, 9, 12], 9), vec![0..3, 3..9]);
        assert_eq!(calls(&[9], 9), vec![0..9]);
    }

    #[test]
    fn every_list_is_in_one_call_in_its_place() {
        let mut seed = Seed(7);
        for _ in 0..4_000 {
            let len = seed.next(40);
            let mut cuts: Vec<usize> = (0..seed.next(8)).map(|_| seed.next(len + 3)).collect();
            cuts.sort_unstable();
            let made = calls(&cuts, len);
            let flat: Vec<usize> = made.iter().flat_map(Clone::clone).collect();
            assert_eq!(flat, (0..len).collect::<Vec<_>>(), "{cuts:?} over {len}");
            assert!(made.iter().all(|r| !r.is_empty()), "{made:?}");
            assert!(made.windows(2).all(|w| w[0].end == w[1].start), "{made:?}");
            // Every call after the first begins at a cut that was asked for.
            assert!(
                made.iter().skip(1).all(|r| cuts.contains(&r.start)),
                "{made:?} from {cuts:?}"
            );
            assert!(made.len() <= cuts.len() + 1);
        }
    }

    /// What the queue is told, in order, in the model below.
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Told {
        /// A call of `ExecuteCommandLists` with these lists.
        Execute(Vec<u32>),
        /// A signal of the fence at this value.
        Signal(u64),
        /// The count of sends on the queue became this (`landing::ON_QUEUE`) in the step of the call before it.
        OnQueue(u64),
    }

    /// One submission of the model: the lists of each part (lists have a number that is theirs for the whole run) and the
    /// sync list that goes with it, if there is one.
    struct Sub {
        parts: Vec<Vec<u32>>,
        sync: Option<u32>,
    }

    /// The lane's way of giving the queue a run of submissions: what `Host::submit` does, with the sync list sent from
    /// `card_before` (`fold` false: a call of its own, before the submission is prepared) or first in the submission's
    /// first call, and the parts in calls of their own or in one.
    fn give(subs: &[Sub], one_call: bool, fold: bool) -> Vec<Told> {
        let mut told = Vec::new();
        let (mut value, mut on_queue) = (0u64, 0u64);
        for sub in subs {
            if let Some(sync) = sub.sync
                && !fold
            {
                told.push(Told::Execute(vec![sync]));
                on_queue += 1;
                told.push(Told::OnQueue(on_queue));
            }
            let mut lists: Vec<u32> = Vec::new();
            let mut firsts = Vec::new();
            for part in &sub.parts {
                firsts.push(lists.len());
                lists.extend(part);
            }
            let sync_in = sub.sync.filter(|_| fold);
            if let Some(sync) = sync_in {
                // `folded::put_first`: the list goes first and every place after it moves one on.
                lists.insert(0, sync);
                firsts.iter_mut().for_each(|f| *f += 1);
            }
            let cuts: Vec<usize> = if one_call {
                Vec::new()
            } else {
                firsts.iter().skip(1).copied().collect()
            };
            for (i, range) in calls(&cuts, lists.len()).into_iter().enumerate() {
                told.push(Told::Execute(lists[range].to_vec()));
                if i == 0 && sync_in.is_some() {
                    on_queue += 1;
                    told.push(Told::OnQueue(on_queue));
                }
            }
            value += 1;
            told.push(Told::Signal(value));
        }
        told
    }

    /// The lists that have been given to the queue by each signal, as a landing waiting for that value would see them.
    fn done_at_each_signal(told: &[Told]) -> Vec<(u64, Vec<u32>)> {
        let mut seen: Vec<u32> = Vec::new();
        let mut out = Vec::new();
        for event in told {
            match event {
                Told::Execute(lists) => seen.extend(lists),
                Told::Signal(v) => out.push((*v, seen.clone())),
                Told::OnQueue(_) => {}
            }
        }
        out
    }

    fn run_of_submissions(seed: &mut Seed) -> Vec<Sub> {
        let mut next = 0u32;
        (0..1 + seed.next(12))
            .map(|_| {
                let parts = (0..1 + seed.next(4))
                    .map(|_| {
                        (0..1 + seed.next(5))
                            .map(|_| {
                                next += 1;
                                next
                            })
                            .collect()
                    })
                    .collect();
                let sync = (seed.next(3) != 0).then(|| {
                    next += 1;
                    next
                });
                Sub { parts, sync }
            })
            .collect()
    }

    #[test]
    fn the_lists_signals_and_sends_are_the_same_whichever_way_they_are_given() {
        let mut seed = Seed(11);
        for _ in 0..3_000 {
            let subs = run_of_submissions(&mut seed);
            let plain = give(&subs, false, false);
            // The order of the lists on the queue (the sync list of a submission just before its first list) and where
            // each signal falls among them: what a landing that waits for a value sees done.
            let order = |told: &[Told]| -> Vec<u32> {
                told.iter()
                    .filter_map(|t| {
                        if let Told::Execute(l) = t {
                            Some(l.clone())
                        } else {
                            None
                        }
                    })
                    .flatten()
                    .collect()
            };
            let signals = |told: &[Told]| -> Vec<u64> {
                told.iter()
                    .filter_map(|t| {
                        if let Told::Signal(v) = t {
                            Some(*v)
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            for (one, fold) in [(true, false), (false, true), (true, true)] {
                let told = give(&subs, one, fold);
                assert_eq!(order(&told), order(&plain), "one call {one}, fold {fold}");
                assert_eq!(
                    signals(&told),
                    signals(&plain),
                    "one call {one}, fold {fold}"
                );
                assert_eq!(
                    done_at_each_signal(&told),
                    done_at_each_signal(&plain),
                    "one call {one}, fold {fold}"
                );
                // One signal for each submission, rising by one, and never fewer calls than the plain way made.
                assert_eq!(signals(&told), (1..=subs.len() as u64).collect::<Vec<_>>());
                let count = |t: &[Told]| t.iter().filter(|t| matches!(t, Told::Execute(_))).count();
                assert!(count(&told) <= count(&plain));
                // The count of sends on the queue takes each sync list's number with the call that holds that list, in order.
                let counts: Vec<u64> = told
                    .iter()
                    .filter_map(|t| {
                        if let Told::OnQueue(n) = t {
                            Some(*n)
                        } else {
                            None
                        }
                    })
                    .collect();
                assert_eq!(
                    counts,
                    (1..=subs.iter().filter(|s| s.sync.is_some()).count() as u64)
                        .collect::<Vec<_>>()
                );
            }
            // With both on a submission is one call: as many calls as submissions.
            let batch = give(&subs, true, true);
            assert_eq!(
                batch
                    .iter()
                    .filter(|t| matches!(t, Told::Execute(_)))
                    .count(),
                subs.len()
            );
        }
    }

    #[test]
    fn the_calls_saved_are_the_parts_joined_and_the_sync_lists_folded() {
        assert_eq!(saved(0, false), 0);
        assert_eq!(saved(2, false), 2);
        assert_eq!(saved(2, true), 3);
    }
}

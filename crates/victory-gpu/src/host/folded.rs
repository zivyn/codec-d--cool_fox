//! The state preludes of one submission, folded into one list ahead of its lists (`VICTORY_PRELUDE_FOLD`).
//!
//! A title list is recorded as if its textures were in the states it first uses them in; at submission
//! [`HostList::prelude`] records, for each list whose textures are not, a list of ours with the transitions that bring
//! them there (an allocator and a list: `Reset`, the barriers, `Close`, and a list more in the call of
//! `ExecuteCommandLists`). A frame has ~60 of them in ~10 submissions (the lane's profile: the resets, the barriers and the
//! closes of the preludes are some 2.5 ms of the lane's ~50 ms of processor time).
//!
//! Which of those moves must stay where they are? A texture's transition from the state the card left it in to the
//! first state a list uses it in does not depend on the lists before it in the submission **if none of them names the
//! texture**: they leave it as it is. Those moves (the texture's first use in the submission) go into one list in front
//! of all the lists of the submission; the moves of a texture an earlier list of the submission named (its state was
//! changed by the lists in between) stay in the prelude of the list they belong to, in order. The result on the queue
//! is the same sequence of states for every texture, and the same state at the start of every list.
//!
//! Left to the old way, unchanged: lists of the compute type and lists with depth textures that have a colour twin (their
//! prelude copies between the sides at that place of the submission), whose textures are only named, so that a later
//! list does not hoist a move of them. The folded list is recorded in the prelude pair (allocator, list) of the first list
//! of the submission whose prelude would have held nothing else, so that no pair is used twice in a submission.

use super::*;

/// What a list's prelude comes to.
pub(super) enum Pre {
    /// The list needs nothing before it.
    Nothing,
    /// A closed list of ours that goes right before it.
    List(ID3D12CommandList),
    /// Its moves are in the [`Fold`]; no list of its own.
    Folded,
}

/// What a list's prelude comes to when the submission's preludes are placed by a [`Stab`].
pub(super) enum Stabbed {
    /// The list needs nothing right before it (its moves, if any, went to an earlier place).
    Nothing,
    /// A closed list of ours that goes right before it (made as ever).
    List(ID3D12CommandList),
    /// A list of moves goes right before it: not recorded yet.
    Slot,
}

/// The folded preludes of the lists of one submission, as they are met in order.
pub(super) struct Fold<B = D3D12_RESOURCE_BARRIER> {
    /// The textures (by their copy's address) a list of the submission has named already.
    seen: std::collections::HashSet<usize>,
    /// The moves to make ahead of everything, in the order they were met.
    ahead: Vec<B>,
    /// The first list (its place in the submission) whose prelude held nothing but folded moves: the one whose pair of
    /// objects records them.
    donor: Option<usize>,
}

impl<B> Default for Fold<B> {
    fn default() -> Self {
        Self {
            seen: std::collections::HashSet::new(),
            ahead: Vec::new(),
            donor: None,
        }
    }
}

/// What stays in a list's own prelude, and whether its moves went ahead.
pub(super) struct Placed<B> {
    pub(super) own: Vec<B>,
    pub(super) folded: bool,
}

impl<B> Fold<B> {
    /// A list of the submission names the texture `key` (and no move of it goes ahead after this).
    pub(super) fn name(&mut self, key: usize) {
        self.seen.insert(key);
    }

    /// The list `at` of the submission, which names `named` (by key) and moves textures by `moves` (key and move, in
    /// the order of the list's states): the moves of the textures no earlier list named go ahead, the others stay.
    /// A list that has stay-behind moves keeps its first-use ones too until a donor exists, so that a submission
    /// with no list of only first-use moves is made as before.
    pub(super) fn place(
        &mut self,
        at: usize,
        moves: Vec<(usize, B)>,
        named: impl IntoIterator<Item = usize>,
    ) -> Placed<B> {
        let mut own = Vec::new();
        let mut first = Vec::new();
        for (key, b) in moves {
            if self.seen.contains(&key) {
                own.push(b);
            } else {
                first.push(b);
            }
        }
        for key in named {
            self.seen.insert(key);
        }
        if own.is_empty() {
            if first.is_empty() {
                return Placed { own, folded: false };
            }
            self.donor.get_or_insert(at);
            self.ahead.extend(first);
            return Placed { own, folded: true };
        }
        if self.donor.is_some() {
            self.ahead.extend(first);
        } else {
            own.extend(first);
        }
        Placed { own, folded: false }
    }

    /// The list that records the moves ahead, and the moves.
    pub(super) fn donor(&self) -> Option<usize> {
        self.donor
    }

    pub(super) fn ahead(&self) -> &[B] {
        &self.ahead
    }
}

/// What [`Stab::place`] did with a list's moves.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Put {
    /// The list moves nothing.
    Nothing,
    /// A list of moves goes right before this list (its moves are in [`Stab::boundaries`], with those hoisted into it
    /// by the lists after).
    Slot,
    /// Every move went into the list of moves of an earlier place: this list has none of its own.
    Hoisted,
}

/// The state preludes of one submission placed at as few places as the rule allows (`VICTORY_PRELUDE_STAB`).
///
/// A move of texture T for the list at `k` may be made at any place from just after the last list that named T (before
/// the list at `lo + 1`) to right before `k`: the lists in between leave T as it is, so the move starts from the same
/// state wherever it is made in that stretch, and the state the list at `k` finds is the same. Each move is therefore a
/// stretch of places, and the lists of moves are the places that stab every stretch: the greedy rule (walk the lists in
/// order, put a move into the latest list of moves already made if its stretch reaches it, else make the list of moves
/// at `k`) makes the fewest. [`Fold`] is the case that puts every first-use move into one list at the start.
pub(super) struct Stab<B = D3D12_RESOURCE_BARRIER> {
    /// For each texture (by its copy's address), the place of the last list that named it.
    named: std::collections::HashMap<usize, usize>,
    /// The lists of moves, in order: the place of the list they go before, and the moves.
    boundaries: Vec<(usize, Vec<B>)>,
}

impl<B> Default for Stab<B> {
    fn default() -> Self {
        Self {
            named: std::collections::HashMap::new(),
            boundaries: Vec::new(),
        }
    }
}

impl<B> Stab<B> {
    /// The list at `at` names the texture `key` and leaves its own prelude alone (a list of the compute type, or with
    /// depth textures that have a twin): no move of it goes to a place before this list.
    pub(super) fn name(&mut self, at: usize, key: usize) {
        self.named.insert(key, at);
    }

    /// The list at `at`, which names `named` (by key) and moves textures by `moves` (key and move, in the order of the
    /// list's states). If every move reaches the latest list of moves they go into it; else the list at `at` has a list
    /// of moves of its own, with all of its moves.
    pub(super) fn place(
        &mut self,
        at: usize,
        moves: Vec<(usize, B)>,
        named: impl IntoIterator<Item = usize>,
    ) -> Put {
        let latest = self.boundaries.last().map(|(place, _)| *place);
        let reaches = |key: usize, named: &std::collections::HashMap<usize, usize>| {
            latest.is_some_and(|p| named.get(&key).is_none_or(|&last| last < p))
        };
        let put = if moves.is_empty() {
            Put::Nothing
        } else if moves.iter().all(|(key, _)| reaches(*key, &self.named)) {
            if let Some((_, into)) = self.boundaries.last_mut() {
                into.extend(moves.into_iter().map(|(_, b)| b));
            }
            Put::Hoisted
        } else {
            self.boundaries
                .push((at, moves.into_iter().map(|(_, b)| b).collect()));
            Put::Slot
        };
        for key in named {
            self.named.insert(key, at);
        }
        put
    }

    /// The lists of moves: the place of the list each goes before, and its moves, in the order of the places.
    pub(super) fn boundaries(&self) -> &[(usize, Vec<B>)] {
        &self.boundaries
    }
}

/// `item` first among `lists`, and the places the runs begin at (`firsts`) after it.
pub(super) fn put_first<T>(lists: &mut Vec<T>, firsts: &mut [usize], item: T) {
    lists.insert(0, item);
    firsts.iter_mut().for_each(|first| *first += 1);
}

/// [`put_first`] with what the laps (`VICTORY_CARD_SPANS=2`) keep for each list, one entry a list: `lap_lists` stamps nothing
/// if `kinds`, `labels` and `lists` are not the same length.
#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn put_first_lapped<T>(
    lists: &mut Vec<T>,
    firsts: &mut [usize],
    kinds: &mut Vec<u8>,
    labels: &mut Vec<u32>,
    item: T,
    kind: u8,
) {
    put_first(lists, firsts, item);
    kinds.insert(0, kind);
    labels.insert(0, 0);
}

impl HostList {
    /// [`HostList::prelude`], for the list at place `at` of a submission whose preludes are folded.
    pub(super) fn prelude_folding(
        &self,
        at: usize,
        hand: &mut Vec<D3D12_RESOURCE_BARRIER>,
        fold: &mut Fold,
    ) -> Pre {
        let simple = !self.compute
            && self
                .twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
        if !simple {
            {
                let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                for key in states.keys() {
                    fold.name(*key);
                }
            }
            {
                let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
                for u in twins.values() {
                    fold.name(std::sync::Arc::as_ptr(&u.depth) as usize);
                    fold.name(std::sync::Arc::as_ptr(&u.twin.colour) as usize);
                }
            }
            return match self.prelude(hand) {
                Some(list) => Pre::List(list),
                None => Pre::Nothing,
            };
        }
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let placed = {
            let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let mut moves = Vec::new();
            for (key, (first, last, copy)) in states.iter() {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                if real != *first {
                    moves.push((
                        *key,
                        transition(&copy.texture, host_state(real), host_state(*first)),
                    ));
                }
            }
            fold.place(at, moves, states.keys().copied())
        };
        if placed.folded {
            crate::drvcall::count(crate::drvcall::K::PreludeFolded, 1);
            return Pre::Folded;
        }
        if placed.own.is_empty() {
            return Pre::Nothing;
        }
        let Some((allocator, list)) = self.prelude_pair(false) else {
            fail(format_args!("no host list for a state prelude"));
        };
        crate::drvcall::count(crate::drvcall::K::Prelude, 1);
        crate::drvcall::count(crate::drvcall::K::BarrierCall, 1);
        crate::drvcall::count(crate::drvcall::K::Barrier, placed.own.len() as u64);
        // SAFETY: the prelude is not executing (every submission is waited for); the textures are live (the list's
        // states hold them).
        let recorded = unsafe {
            let _alloc = crate::drvcall::time(crate::drvcall::K::AllocReset);
            allocator.Reset().and_then(|()| {
                drop(_alloc);
                let _reset = crate::drvcall::time(crate::drvcall::K::ListReset);
                list.Reset(&allocator, None)?;
                drop(_reset);
                list.ResourceBarrier(&placed.own);
                let _close = crate::drvcall::time(crate::drvcall::K::Close);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        match list.cast::<ID3D12CommandList>() {
            Ok(list) => Pre::List(list),
            Err(_) => Pre::Nothing,
        }
    }

    /// [`HostList::prelude`], for the list at place `at` of a submission whose preludes are placed by a [`Stab`]
    /// (`VICTORY_PRELUDE_STAB`): a list that is not simple makes its own prelude as it always did; a simple one has its
    /// moves put at the places [`Stab::place`] says, and a place that gets a list of moves is told as `Stabbed::Slot`
    /// (the list is recorded after the walk, with `fold_record`, in this list's prelude pair).
    pub(super) fn prelude_stabbing(
        &self,
        at: usize,
        hand: &mut Vec<D3D12_RESOURCE_BARRIER>,
        stab: &mut Stab,
    ) -> Stabbed {
        let simple = !self.compute
            && self
                .twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
        if !simple {
            {
                let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                for key in states.keys() {
                    stab.name(at, *key);
                }
            }
            {
                let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
                for u in twins.values() {
                    stab.name(at, std::sync::Arc::as_ptr(&u.depth) as usize);
                    stab.name(at, std::sync::Arc::as_ptr(&u.twin.colour) as usize);
                }
            }
            return match self.prelude(hand) {
                Some(list) => Stabbed::List(list),
                None => Stabbed::Nothing,
            };
        }
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let put = {
            let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let mut moves = Vec::new();
            for (key, (first, last, copy)) in states.iter() {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                if real != *first {
                    moves.push((
                        *key,
                        transition(&copy.texture, host_state(real), host_state(*first)),
                    ));
                }
            }
            stab.place(at, moves, states.keys().copied())
        };
        match put {
            Put::Nothing => Stabbed::Nothing,
            Put::Hoisted => {
                crate::drvcall::count(crate::drvcall::K::PreludeFolded, 1);
                Stabbed::Nothing
            }
            Put::Slot => Stabbed::Slot,
        }
    }

    /// The list of the moves a [`Fold`] put ahead, recorded in this list's prelude pair, which its own prelude did
    /// not use in this submission.
    pub(super) fn fold_record(
        &self,
        ahead: &[D3D12_RESOURCE_BARRIER],
    ) -> Option<ID3D12CommandList> {
        let (allocator, list) = self.prelude_pair(false)?;
        crate::drvcall::count(crate::drvcall::K::Prelude, 1);
        crate::drvcall::count(crate::drvcall::K::BarrierCall, 1);
        crate::drvcall::count(crate::drvcall::K::Barrier, ahead.len() as u64);
        // SAFETY: as in `prelude_folding`: the pair is this list's, not executing; the textures are held by the states of
        // the lists the moves came from, which live until the submission has landed.
        let recorded = unsafe {
            let _alloc = crate::drvcall::time(crate::drvcall::K::AllocReset);
            allocator.Reset().and_then(|()| {
                drop(_alloc);
                let _reset = crate::drvcall::time(crate::drvcall::K::ListReset);
                list.Reset(&allocator, None)?;
                drop(_reset);
                list.ResourceBarrier(ahead);
                let _close = crate::drvcall::time(crate::drvcall::K::Close);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!(
                "the folded host state prelude did not record ({e})"
            ));
        }
        list.cast::<ID3D12CommandList>().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A tiny generator (the tests need no crate for random numbers).
    struct Seed(u64);
    impl Seed {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) % n
        }
    }

    /// A move of a texture on the queue: (texture, from, to).
    type Move = (usize, u32, u32);

    /// One list of a submission: the textures it names, with the state it first uses each in and the one it leaves it in.
    type Uses = Vec<(usize, u32, u32)>;

    enum Step {
        Move(Move),
        List(Uses),
    }

    /// What the queue does, in the order given: every move starts from the state its texture is in, and every list finds
    /// its textures in the states it first uses them in. The states after.
    fn run(start: &HashMap<usize, u32>, sequence: &[Step]) -> HashMap<usize, u32> {
        let mut state = start.clone();
        for step in sequence {
            match step {
                Step::Move((t, from, to)) => {
                    assert_eq!(
                        state[t], *from,
                        "a move of texture {t} starts from the wrong state"
                    );
                    state.insert(*t, *to);
                }
                Step::List(uses) => {
                    for &(t, first, last) in uses {
                        assert_eq!(
                            state[&t], first,
                            "a list finds texture {t} in the wrong state"
                        );
                        state.insert(t, last);
                    }
                }
            }
        }
        state
    }

    /// The old way: for each list, its moves from the state the textures are in, then the list. And how many lists of moves.
    fn old_way(start: &HashMap<usize, u32>, lists: &[Uses]) -> (Vec<Step>, usize) {
        let mut real = start.clone();
        let mut out = Vec::new();
        let mut preludes = 0;
        for uses in lists {
            let mut moved = false;
            for &(t, first, last) in uses {
                let was = real.insert(t, last).unwrap();
                if was != first {
                    out.push(Step::Move((t, was, first)));
                    moved = true;
                }
            }
            preludes += usize::from(moved);
            out.push(Step::List(uses.clone()));
        }
        (out, preludes)
    }

    /// The folded way, with the decision of the production code ([`Fold::place`]). And how many lists of moves.
    fn folded_way(start: &HashMap<usize, u32>, lists: &[Uses]) -> (Vec<Step>, usize) {
        let mut real = start.clone();
        let mut fold: Fold<Move> = Fold::default();
        let mut own: Vec<Vec<Move>> = Vec::new();
        for (at, uses) in lists.iter().enumerate() {
            let mut moves = Vec::new();
            for &(t, first, last) in uses {
                let was = real.insert(t, last).unwrap();
                if was != first {
                    moves.push((t, (t, was, first)));
                }
            }
            own.push(fold.place(at, moves, uses.iter().map(|u| u.0)).own);
        }
        let mut out: Vec<Step> = fold.ahead().iter().map(|m| Step::Move(*m)).collect();
        let mut preludes = usize::from(fold.donor().is_some());
        for (uses, own) in lists.iter().zip(own) {
            preludes += usize::from(!own.is_empty());
            out.extend(own.into_iter().map(Step::Move));
            out.push(Step::List(uses.clone()));
        }
        if let Some(donor) = fold.donor() {
            assert!(donor < lists.len());
        }
        (out, preludes)
    }

    #[test]
    fn folded_preludes_leave_every_texture_in_the_same_states_at_the_same_places() {
        let mut seed = Seed(0x9E37_79B9_7F4A_7C15);
        let (mut old_total, mut new_total) = (0, 0);
        for round in 0..3000 {
            let textures = 1 + seed.below(8) as usize;
            let start: HashMap<usize, u32> =
                (0..textures).map(|t| (t, seed.below(4) as u32)).collect();
            let lists: Vec<Uses> = (0..1 + seed.below(12))
                .map(|_| {
                    let mut uses: Uses = Vec::new();
                    for t in 0..textures {
                        if seed.below(3) == 0 {
                            let first = seed.below(4) as u32;
                            let last = if seed.below(2) == 0 {
                                first
                            } else {
                                seed.below(4) as u32
                            };
                            uses.push((t, first, last));
                        }
                    }
                    uses
                })
                .collect();
            let (old, old_preludes) = old_way(&start, &lists);
            let (new, new_preludes) = folded_way(&start, &lists);
            // Both find every list's textures in the states it wants, and leave the same states.
            assert_eq!(run(&start, &old), run(&start, &new), "round {round}");
            // The same moves in all, and never more lists of them.
            let moves =
                |steps: &[Step]| steps.iter().filter(|s| matches!(s, Step::Move(_))).count();
            assert_eq!(moves(&old), moves(&new), "round {round}");
            assert!(
                new_preludes <= old_preludes,
                "round {round}: {new_preludes} lists against {old_preludes}"
            );
            old_total += old_preludes;
            new_total += new_preludes;
        }
        // (The model must be able to save lists, or the test says nothing about the folding.)
        assert!(new_total < old_total, "{new_total} against {old_total}");
    }

    #[test]
    fn a_texture_named_by_an_earlier_list_is_not_moved_ahead() {
        let mut fold: Fold<&str> = Fold::default();
        // List 0 names textures 1 and 2 and moves texture 1 (first use): it goes ahead, and list 0 is the donor.
        let a = fold.place(0, vec![(1, "t1")], [1, 2]);
        assert!(a.folded && a.own.is_empty());
        assert_eq!(fold.donor(), Some(0));
        // List 1 moves texture 2 (named by list 0: it stays) and texture 3 (first use: it goes ahead, a donor exists).
        let b = fold.place(1, vec![(2, "t2"), (3, "t3")], [2, 3]);
        assert!(!b.folded);
        assert_eq!(b.own, vec!["t2"]);
        assert_eq!(fold.ahead(), &["t1", "t3"]);
        // List 2 moves only texture 1 again: it stays.
        let c = fold.place(2, vec![(1, "t1b")], [1]);
        assert!(!c.folded);
        assert_eq!(c.own, vec!["t1b"]);
        // List 3 moves nothing.
        let d = fold.place(3, Vec::new(), [9]);
        assert!(!d.folded && d.own.is_empty());
        assert_eq!(fold.donor(), Some(0));
    }

    #[test]
    fn a_list_with_both_kinds_of_moves_keeps_them_together_until_there_is_a_donor() {
        let mut fold: Fold<&str> = Fold::default();
        fold.name(7);
        let c = fold.place(0, vec![(7, "s"), (8, "f")], [7, 8]);
        assert!(!c.folded);
        assert_eq!(c.own, vec!["s", "f"]);
        assert!(fold.ahead().is_empty() && fold.donor().is_none());
        // A later list of only first-use moves is the donor; then a mixed one sends its first-use moves ahead.
        let d = fold.place(1, vec![(9, "n")], [9]);
        assert!(d.folded);
        let e = fold.place(2, vec![(7, "s2"), (10, "f2")], [7, 10]);
        assert_eq!(e.own, vec!["s2"]);
        assert_eq!(fold.ahead(), &["n", "f2"]);
        assert_eq!(fold.donor(), Some(1));
    }

    #[test]
    fn the_folded_list_goes_first_and_the_runs_keep_their_cuts() {
        // Runs begin at 0 (two lists), 2 (one list) and 3 (two lists): a second call of ExecuteCommandLists begins at run 1.
        let mut lists = vec!["a0", "a1", "b0", "c0", "c1"];
        let mut firsts = vec![0, 2, 3];
        put_first(&mut lists, &mut firsts, "ahead");
        assert_eq!(lists, vec!["ahead", "a0", "a1", "b0", "c0", "c1"]);
        assert_eq!(firsts, vec![1, 3, 4]);
        // The call that holds run 0 is the folded list and run 0 (and what comes before the cut at run 1); the next is the rest.
        assert_eq!(&lists[..firsts[1]], &["ahead", "a0", "a1"]);
        assert_eq!(&lists[firsts[1]..], &["b0", "c0", "c1"]);
    }

    /// The kinds and labels of the laps stay one for each list when the folded list goes first (they were not: `lap_lists`
    /// found them different from the lists and stamped nothing with `VICTORY_PRELUDE_FOLD` and `VICTORY_CARD_SPANS=2`).
    #[test]
    fn the_folded_list_has_a_kind_and_a_label_like_every_list() {
        let mut lists = vec!["a0", "b0", "b1"];
        let mut firsts = vec![0, 1];
        let mut kinds = vec![1u8, 2, 2];
        let mut labels = vec![7u32, 8, 9];
        put_first_lapped(&mut lists, &mut firsts, &mut kinds, &mut labels, "ahead", 5);
        // (The guard of `Host::lap_lists`.)
        assert!(kinds.len() == lists.len() && labels.len() == lists.len());
        assert_eq!(kinds, [5, 1, 2, 2]);
        assert_eq!(labels, [0, 7, 8, 9]);
        assert_eq!(firsts, [1, 2]);
    }

    /// The stabbed way, with the decision of the production code ([`Stab::place`]): the list of moves of each place goes
    /// right before the list there. And how many lists of moves.
    fn stabbed_way(start: &HashMap<usize, u32>, lists: &[Uses]) -> (Vec<Step>, usize) {
        let mut real = start.clone();
        let mut stab: Stab<Move> = Stab::default();
        for (at, uses) in lists.iter().enumerate() {
            let mut moves = Vec::new();
            for &(t, first, last) in uses {
                let was = real.insert(t, last).unwrap();
                if was != first {
                    moves.push((t, (t, was, first)));
                }
            }
            let put = stab.place(at, moves, uses.iter().map(|u| u.0));
            // A list of moves is made at a place if and only if the rule says Slot.
            assert_eq!(
                put == Put::Slot,
                stab.boundaries().last().is_some_and(|b| b.0 == at)
            );
        }
        let mut out = Vec::new();
        for (at, uses) in lists.iter().enumerate() {
            if let Some((_, moves)) = stab.boundaries().iter().find(|b| b.0 == at) {
                out.extend(moves.iter().map(|m| Step::Move(*m)));
            }
            out.push(Step::List(uses.clone()));
        }
        (out, stab.boundaries().len())
    }

    /// A random submission of up to 12 lists over up to 8 textures, the lists naming a third of them.
    fn random_lists(seed: &mut Seed) -> (HashMap<usize, u32>, Vec<Uses>) {
        let textures = 1 + seed.below(8) as usize;
        let start: HashMap<usize, u32> = (0..textures).map(|t| (t, seed.below(4) as u32)).collect();
        let lists: Vec<Uses> = (0..1 + seed.below(12))
            .map(|_| {
                let mut uses: Uses = Vec::new();
                for t in 0..textures {
                    if seed.below(3) == 0 {
                        let first = seed.below(4) as u32;
                        let last = if seed.below(2) == 0 {
                            first
                        } else {
                            seed.below(4) as u32
                        };
                        uses.push((t, first, last));
                    }
                }
                uses
            })
            .collect();
        (start, lists)
    }

    #[test]
    fn stabbed_preludes_leave_every_texture_in_the_same_states_at_the_same_places() {
        let mut seed = Seed(0x1234_5678_9ABC_DEF1);
        let (mut old_total, mut fold_total, mut stab_total) = (0, 0, 0);
        for round in 0..5000 {
            let (start, lists) = random_lists(&mut seed);
            let (old, old_preludes) = old_way(&start, &lists);
            let (fold, fold_preludes) = folded_way(&start, &lists);
            let (stab, stab_preludes) = stabbed_way(&start, &lists);
            // `run` asserts that every move starts from the state its texture is in and every list finds its textures in
            // the states it first uses them in: the same final states as the old way.
            assert_eq!(run(&start, &old), run(&start, &stab), "round {round}");
            let moves =
                |steps: &[Step]| steps.iter().filter(|s| matches!(s, Step::Move(_))).count();
            assert_eq!(moves(&old), moves(&stab), "round {round}");
            // Never more lists of moves than the old way or the fold made.
            assert!(
                stab_preludes <= old_preludes,
                "round {round}: {stab_preludes} against {old_preludes}"
            );
            assert!(
                stab_preludes <= fold_preludes,
                "round {round}: {stab_preludes} against the fold's {fold_preludes}"
            );
            let _ = fold;
            old_total += old_preludes;
            fold_total += fold_preludes;
            stab_total += stab_preludes;
        }
        // (The model must be able to save lists, and more than the fold does.)
        assert!(
            stab_total < fold_total && fold_total < old_total,
            "{stab_total} {fold_total} {old_total}"
        );
    }

    #[test]
    fn a_move_reaches_back_to_the_latest_list_of_moves_if_no_list_in_between_names_its_texture() {
        let mut stab: Stab<&str> = Stab::default();
        // List 0 moves texture 1: a list of moves before it.
        assert_eq!(stab.place(0, vec![(1, "a")], [1]), Put::Slot);
        // List 1 names texture 2 and moves nothing.
        assert_eq!(stab.place(1, Vec::new(), [2]), Put::Nothing);
        // List 2 moves texture 2 (named by list 1, after the place 0: it cannot reach back) and texture 3: a list of its own.
        assert_eq!(stab.place(2, vec![(2, "b"), (3, "c")], [2, 3]), Put::Slot);
        // List 3 moves texture 4 (never named) and texture 3 (named by list 2, at the latest place: no).
        assert_eq!(stab.place(3, vec![(4, "d"), (3, "e")], [4, 3]), Put::Slot);
        // List 4 moves texture 5 and list 5 texture 6 (never named): both reach the latest place, list 3's.
        assert_eq!(stab.place(4, vec![(5, "f")], [5]), Put::Hoisted);
        assert_eq!(stab.place(5, vec![(6, "g")], [6]), Put::Hoisted);
        // Texture 1 again, after list 0 named it, the latest place being list 3's: it reaches.
        assert_eq!(stab.place(6, vec![(1, "h")], [1]), Put::Hoisted);
        let places: Vec<_> = stab
            .boundaries()
            .iter()
            .map(|(p, m)| (*p, m.clone()))
            .collect();
        assert_eq!(
            places,
            vec![
                (0, vec!["a"]),
                (2, vec!["b", "c"]),
                (3, vec!["d", "e", "f", "g", "h"])
            ]
        );
    }

    #[test]
    fn a_list_that_names_a_texture_without_a_prelude_of_its_own_stops_moves_of_it_reaching_back() {
        let mut stab: Stab<&str> = Stab::default();
        assert_eq!(stab.place(0, vec![(1, "a")], [1]), Put::Slot);
        // A list of the old way (compute or with twins) at place 1 names texture 2.
        stab.name(1, 2);
        // Texture 2 may not be moved to the place 0 for list 2: list 1 named it after.
        assert_eq!(stab.place(2, vec![(2, "b")], [2]), Put::Slot);
        // Texture 7 was never named: it reaches back to the latest place, 2.
        assert_eq!(stab.place(3, vec![(7, "c")], [7]), Put::Hoisted);
        assert_eq!(stab.boundaries()[1].1, vec!["b", "c"]);
    }
}

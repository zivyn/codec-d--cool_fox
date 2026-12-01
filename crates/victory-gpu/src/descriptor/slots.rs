//! Which dynamic slots of a host view heap are taken (FIRSTBIND1).
//!
//! One bit a slot instead of one byte (`Vec<bool>`): the search for a run of free slots, which every table made afresh and
//! every root SRV's one-view slot does under the heap's lock (`HostHeap::dynamic`), walks 64 slots a step. A heap of
//! 254,976 dynamic slots had a search of 255,000 byte compares whenever the slots near the cursor were taken (0.33 ms at
//! 131,072 slots, run 45), and 3 of 24 samples of the list translators 2 s into a cutscene's entry were waiting for that
//! lock (premake1.md section 7). The search finds the same slot as the byte walk did (the tests keep that walk as the model).

/// The taken slots of a heap, a bit each.
pub(crate) struct Taken {
    words: Vec<u64>,
    len: usize,
}

impl Taken {
    /// `len` slots, all free.
    pub(crate) fn new(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    /// The slots there are.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether slot `i` is taken; `None` past the last slot.
    pub(crate) fn get(&self, i: usize) -> Option<bool> {
        (i < self.len).then(|| self.words[i >> 6] >> (i & 63) & 1 != 0)
    }

    /// Whether slot `i` is taken (`i` below [`Taken::len`]).
    pub(crate) fn is_taken(&self, i: usize) -> bool {
        assert!(i < self.len, "slot {i} of {}", self.len);
        self.words[i >> 6] >> (i & 63) & 1 != 0
    }

    /// Slot `i` is taken or free (`i` below [`Taken::len`]).
    pub(crate) fn set(&mut self, i: usize, taken: bool) {
        assert!(i < self.len, "slot {i} of {}", self.len);
        if taken {
            self.words[i >> 6] |= 1 << (i & 63);
        } else {
            self.words[i >> 6] &= !(1 << (i & 63));
        }
    }

    /// The bits of word `w` that lie in `[from, to)`.
    fn mask(w: usize, from: usize, to: usize) -> u64 {
        let base = w << 6;
        let lo = from.max(base) - base;
        let hi = to.min(base + 64) - base;
        debug_assert!(lo < hi && hi <= 64);
        (!0u64 << lo) & (!0u64 >> (64 - hi))
    }

    /// Slots `from .. to` are all taken or all free (`to` at most [`Taken::len`]).
    pub(crate) fn fill(&mut self, from: usize, to: usize, taken: bool) {
        assert!(to <= self.len, "slots up to {to} of {}", self.len);
        if from >= to {
            return;
        }
        for w in from >> 6..=(to - 1) >> 6 {
            let mask = Self::mask(w, from, to);
            if taken {
                self.words[w] |= mask;
            } else {
                self.words[w] &= !mask;
            }
        }
    }

    /// How many of slots `from .. to` are taken (`to` at most [`Taken::len`]).
    pub(crate) fn count(&self, from: usize, to: usize) -> usize {
        assert!(to <= self.len, "slots up to {to} of {}", self.len);
        if from >= to {
            return 0;
        }
        (from >> 6..=(to - 1) >> 6)
            .map(|w| (self.words[w] & Self::mask(w, from, to)).count_ones() as usize)
            .sum()
    }

    /// Whether any of slots `from .. to` is taken.
    pub(crate) fn any(&self, from: usize, to: usize) -> bool {
        self.next_is(from, to.min(self.len), true) < to.min(self.len)
    }

    /// The first slot of `[i, to)` that is taken (`taken`) or free (not `taken`), or `to` if there is none.
    fn next_is(&self, mut i: usize, to: usize, taken: bool) -> usize {
        while i < to {
            let w = self.words[i >> 6];
            let shifted = (if taken { w } else { !w }) >> (i & 63);
            if shifted != 0 {
                return (i + shifted.trailing_zeros() as usize).min(to);
            }
            i = (i | 63) + 1;
        }
        to
    }

    /// The first run of `n` free slots that lies in `[from, to)`: its first slot.
    pub(crate) fn find_run(&self, from: usize, to: usize, n: usize) -> Option<usize> {
        let to = to.min(self.len);
        let mut i = from;
        while n > 0 && i + n <= to {
            let free = self.next_is(i, to, false);
            if free + n > to {
                return None;
            }
            let end = free + n;
            let blocked = self.next_is(free, end, true);
            if blocked == end {
                return Some(free);
            }
            i = blocked + 1;
        }
        None
    }

    /// The search of `HostHeap::dynamic` for `n` free slots in a ring of `end` slots, a cursor at `cursor`: from the
    /// cursor on, then from the start (to `n - 1` past the cursor, so that a run that lies across the cursor is not
    /// missed). A run does not wrap past `end`.
    pub(crate) fn find_ring(&self, cursor: usize, end: usize, n: usize) -> Option<usize> {
        let end = end.min(self.len);
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
        self.find_run(cursor, end, n)
            .or_else(|| self.find_run(0, second_end, n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// The search as it was written before the bits: one slot a step, a run counted from the cursor, then from the start.
    fn walk(taken: &[bool], cursor: usize, end: usize, n: usize) -> Option<usize> {
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
        let mut run = 0;
        let mut last = usize::MAX;
        for at in (cursor..end).chain(0..second_end) {
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                return Some(at + 1 - n);
            }
        }
        None
    }

    /// A small generator, so that the tests need no crate and run the same every time.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, below: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % below.max(1)
        }
    }

    /// Whatever the lengths, fills and cursors, the bits find the slot the byte walk found, count what it counts, and
    /// say `get` as a `Vec<bool>` does.
    #[test]
    fn the_bits_find_the_slot_the_byte_walk_found() {
        let mut rng = Lcg(7);
        for len in [1usize, 2, 63, 64, 65, 127, 128, 129, 300, 1000] {
            let mut bits = Taken::new(len);
            let mut model = vec![false; len];
            for round in 0..400 {
                let a = rng.next(len + 1);
                let b = (a + rng.next(len + 1)).min(len);
                // Mostly taken at first, then given back, so that runs of every length turn up.
                let value = (round / 100) % 2 == 0 || rng.next(5) == 0;
                bits.fill(a, b, value);
                model[a..b].fill(value);
                if rng.next(3) == 0 {
                    let i = rng.next(len);
                    let v = rng.next(2) == 0;
                    bits.set(i, v);
                    model[i] = v;
                }
                for _ in 0..8 {
                    let cursor = rng.next(len);
                    let n = 1 + rng.next(len.min(70));
                    assert_eq!(
                        bits.find_ring(cursor, len, n),
                        walk(&model, cursor, len, n),
                        "len {len} cursor {cursor} n {n}"
                    );
                    let (from, to) = (rng.next(len + 1), rng.next(len + 1));
                    let (from, to) = (from.min(to), from.max(to));
                    assert_eq!(
                        bits.count(from, to),
                        model[from..to].iter().filter(|t| **t).count()
                    );
                    assert_eq!(bits.any(from, to), model[from..to].iter().any(|t| *t));
                    assert_eq!(bits.get(cursor), model.get(cursor).copied());
                }
                assert_eq!(bits.get(len), None);
            }
        }
    }

    /// No slots (a sampler heap's), a run longer than the heap, and the cursor on the last slot.
    #[test]
    fn the_edges_of_the_ring() {
        let none = Taken::new(0);
        assert_eq!(none.find_ring(0, 0, 1), None);
        assert!(!none.any(0, 0));
        assert_eq!(none.count(0, 0), 0);
        assert_eq!(none.get(0), None);
        let mut bits = Taken::new(100);
        assert_eq!(bits.find_ring(0, 100, 101), None, "longer than the heap");
        assert_eq!(bits.find_ring(0, 100, 100), Some(0));
        assert_eq!(
            bits.find_ring(99, 100, 1),
            Some(99),
            "the last slot, from the cursor"
        );
        assert_eq!(
            bits.find_ring(99, 100, 2),
            Some(0),
            "a run does not wrap: the start of the ring"
        );
        bits.set(99, true);
        assert_eq!(bits.find_ring(99, 100, 1), Some(0));
    }

    /// A ring with every slot taken, or only runs too short, finds nothing; one free slot is found wherever it lies.
    #[test]
    fn a_full_ring_finds_nothing_and_one_free_slot_is_found() {
        let mut bits = Taken::new(200);
        bits.fill(0, 200, true);
        assert_eq!(bits.find_ring(17, 200, 1), None);
        for free in [0usize, 63, 64, 199] {
            bits.set(free, false);
            for cursor in [0usize, 1, 63, 64, 100, 199] {
                assert_eq!(
                    bits.find_ring(cursor, 200, 1),
                    Some(free),
                    "free {free} cursor {cursor}"
                );
            }
            assert_eq!(bits.find_ring(0, 200, 2), None);
            bits.set(free, true);
        }
        // A run across the cursor is found from the start of the ring.
        bits.fill(60, 70, false);
        assert_eq!(bits.find_ring(65, 200, 10), Some(60));
        // A run does not wrap past the end.
        let mut bits = Taken::new(130);
        bits.fill(0, 130, true);
        bits.fill(125, 130, false);
        bits.fill(0, 3, false);
        assert_eq!(bits.find_ring(120, 130, 8), None);
        assert_eq!(bits.find_ring(120, 130, 5), Some(125));
    }

    /// Threads taking and giving back runs through one lock, as the heap's tables do: no two hold a slot at once, every
    /// run lies inside the ring, and when they are done every slot is free again.
    #[test]
    fn threads_taking_and_giving_back_runs_never_hold_a_slot_together() {
        const SLOTS: usize = 1000;
        let heap = Mutex::new((0usize, Taken::new(SLOTS)));
        let owners: Vec<std::sync::atomic::AtomicU32> =
            (0..SLOTS).map(|_| Default::default()).collect();
        std::thread::scope(|scope| {
            for t in 1..=8u32 {
                let (heap, owners) = (&heap, &owners);
                scope.spawn(move || {
                    let mut rng = Lcg(u64::from(t) * 977);
                    let mut held: Vec<(usize, usize)> = Vec::new();
                    for _ in 0..4000 {
                        if held.len() < 6 && rng.next(3) != 0 {
                            let n = 1 + rng.next(40);
                            let found = {
                                let mut guard = heap.lock().unwrap();
                                let (next, taken) = &mut *guard;
                                let found = taken.find_ring(*next, SLOTS, n);
                                if let Some(first) = found {
                                    taken.fill(first, first + n, true);
                                    *next = ((first + n) % SLOTS) as u32 as usize;
                                }
                                found
                            };
                            if let Some(first) = found {
                                assert!(first + n <= SLOTS, "a run past the end");
                                for slot in &owners[first..first + n] {
                                    assert_eq!(
                                        slot.swap(t, std::sync::atomic::Ordering::SeqCst),
                                        0,
                                        "slot held by two threads"
                                    );
                                }
                                held.push((first, n));
                            }
                        } else if let Some((first, n)) = held.pop() {
                            for slot in &owners[first..first + n] {
                                assert_eq!(slot.swap(0, std::sync::atomic::Ordering::SeqCst), t);
                            }
                            heap.lock().unwrap().1.fill(first, first + n, false);
                        }
                    }
                    for (first, n) in held {
                        for slot in &owners[first..first + n] {
                            slot.store(0, std::sync::atomic::Ordering::SeqCst);
                        }
                        heap.lock().unwrap().1.fill(first, first + n, false);
                    }
                });
            }
        });
        assert_eq!(heap.lock().unwrap().1.count(0, SLOTS), 0);
    }
}

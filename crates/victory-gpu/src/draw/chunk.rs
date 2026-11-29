//! Dynamic slots a list takes in runs (`VICTORY_DYNAMIC_CHUNK=<slots>`).
//!
//! A table made afresh asked the host heap for its own `n` slots (a lock and a scan of the taken ones: 1.3 us a
//! table, 14 ms of all threads a frame in the world). A list that makes many small tables takes one run for
//! several of them instead and hands the tables out of it; the run is given back with the list (the same way the
//! single tables were: [`super::State`] `dynamic`), its unused end with it. The only cost is the unused end held
//! until the list has run, so a run is taken only while the heap has room to spare
//! ([`crate::descriptor::host::HostHeap::dynamic_roomy`]) and only for tables of at most half a run.

/// The size of a run, 0 for none (`VICTORY_DYNAMIC_CHUNK`; unset or under 2: none; the A/B flips it at any instant: a
/// list goes on handing out of the run it has, and takes the next by the new size).
pub(super) fn size() -> u32 {
    crate::ab::live_value!("VICTORY_DYNAMIC_CHUNK", u32, parse)
}

fn parse(text: Option<&str>) -> u32 {
    match text.and_then(|t| t.trim().parse::<u32>().ok()) {
        Some(n) if n >= 2 => n.min(1024),
        _ => 0,
    }
}

/// The run a list is handing tables out of.
#[derive(Default)]
pub(super) struct Chunk {
    heap: usize,
    next: u32,
    end: u32,
}

/// What [`Chunk::take`] gives: the table's first slot, and the run to give back with the list if this took one (first
/// slot, slots).
pub(super) type Taken = (u32, Option<(u32, u32)>);

impl Chunk {
    /// `n` slots of the heap `heap`: out of the run if it has them, else out of a new run of `size` slots (when
    /// `size` is at least twice `n`), else a run of their own. `get(k, settle)` takes `k` consecutive dynamic slots
    /// (`settle`: the host may wait for the card to give some back first).
    pub(super) fn take(
        &mut self,
        heap: usize,
        n: u32,
        size: u32,
        mut get: impl FnMut(u32, bool) -> Option<u32>,
    ) -> Option<Taken> {
        if self.heap == heap && n <= self.end - self.next {
            let first = self.next;
            self.next += n;
            return Some((first, None));
        }
        if size >= 2
            && n.saturating_mul(2) <= size
            && let Some(first) = get(size, false)
        {
            *self = Chunk {
                heap,
                next: first + n,
                end: first + size,
            };
            return Some((first, Some((first, size))));
        }
        get(n, true).map(|first| (first, Some((first, n))))
    }

    /// The list gave its slots back.
    pub(super) fn clear(&mut self) {
        *self = Chunk::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heap of `slots` that hands out runs in order and says no when out (the real one searches; the runs it gives
    /// are the same to the list).
    struct Heap {
        next: u32,
        slots: u32,
        asked: u32,
    }

    impl Heap {
        fn get(&mut self, k: u32, _settle: bool) -> Option<u32> {
            self.asked += 1;
            (self.next + k <= self.slots).then(|| {
                let at = self.next;
                self.next += k;
                at
            })
        }
    }

    /// Tables of one list come out of one run one after another, none overlaps another or leaves the run, the heap
    /// is asked once a run, and the run is the only thing to give back.
    #[test]
    fn tables_are_handed_out_of_a_run_without_asking_the_heap() {
        let mut heap = Heap {
            next: 100,
            slots: 1000,
            asked: 0,
        };
        let mut chunk = Chunk::default();
        let mut tables = Vec::new();
        let mut runs = Vec::new();
        for n in [8, 8, 8, 8, 3, 8, 8] {
            let (first, run) = chunk.take(1, n, 32, |k, s| heap.get(k, s)).unwrap();
            tables.push((first, n));
            runs.extend(run);
        }
        assert_eq!(
            runs,
            [(100, 32), (132, 32)],
            "two runs of 32 hold 51 slots of tables"
        );
        assert_eq!(heap.asked, 2);
        assert_eq!(tables[0], (100, 8));
        assert_eq!(tables[3], (124, 8));
        assert_eq!(
            tables[4],
            (132, 3),
            "the first run is full (4 x 8): the next table starts the second"
        );
        for (i, &(a, na)) in tables.iter().enumerate() {
            assert!(
                runs.iter().any(|&(r, len)| a >= r && a + na <= r + len),
                "table {i} lies in a run"
            );
            for &(b, nb) in &tables[i + 1..] {
                assert!(
                    a + na <= b || b + nb <= a,
                    "tables {a}+{na} and {b}+{nb} overlap"
                );
            }
        }
    }

    /// A table of more than half a run, another heap's table and a heap without room for a run take slots of their
    /// own; when even those are not there the table is not made.
    #[test]
    fn big_tables_other_heaps_and_a_full_heap_take_their_own_slots() {
        let mut heap = Heap {
            next: 0,
            slots: 70,
            asked: 0,
        };
        let mut chunk = Chunk::default();
        // Over half a run of 32: its own slots, no run is started.
        assert_eq!(
            chunk.take(1, 20, 32, |k, s| heap.get(k, s)),
            Some((0, Some((0, 20))))
        );
        // A run for the next small one; the heap then has 18 slots left.
        assert_eq!(
            chunk.take(1, 4, 32, |k, s| heap.get(k, s)),
            Some((20, Some((20, 32))))
        );
        // Another heap does not use that run, and the heap has no room for a run of its own (18 left): its own 4 slots.
        assert_eq!(
            chunk.take(2, 4, 32, |k, s| heap.get(k, s)),
            Some((52, Some((52, 4))))
        );
        // The run of heap 1 is still there.
        assert_eq!(
            chunk.take(1, 4, 32, |k, s| heap.get(k, s)),
            Some((24, None))
        );
        // Nothing left that fits.
        assert_eq!(chunk.take(3, 40, 32, |k, s| heap.get(k, s)), None);
        // Without a size (the host short of room) a table still comes out of the run the list has...
        assert_eq!(chunk.take(1, 9, 0, |k, s| heap.get(k, s)), Some((28, None)));
        // ... and takes its own slots when the list has none.
        chunk.clear();
        assert_eq!(chunk.heap, 0);
        assert_eq!(
            chunk.take(1, 9, 0, |k, s| heap.get(k, s)),
            Some((56, Some((56, 9))))
        );
    }

    #[test]
    fn the_size_reads_a_number_of_at_least_two() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("1")), 0);
        assert_eq!(parse(Some("x")), 0);
        assert_eq!(parse(Some("32")), 32);
        assert_eq!(parse(Some("100000")), 1024);
    }
}

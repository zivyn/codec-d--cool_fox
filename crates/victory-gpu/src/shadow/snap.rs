//! A flat copy of the table of title buffers ([`super::BUFFERS`]) for the asks that find a copy that is made already
//! (`VICTORY_BUFFER_SNAP`).
//!
//! Every view a draw names asks `lookup(address, len)` which buffer holds the range: forty thousand asks a frame from the
//! eight threads that translate lists, each one through the table's reader lock (a word they all change) and a walk of the
//! map's nodes backwards from the address. The table changes a time or two a frame ([`super::BUFFERS_CHANGED`]), and
//! between two changes every one of those asks has an answer that does not move. A thread that asked in vain of the
//! small memory that keeps exact asks ([`super::FOUND`]: a thousand slots for some thousands of different ranges) finds
//! here the buffer by its start, in a sorted array of numbers, with no lock.
//!
//! What it says is what the map's walk says: the buffers are in the order of the map (start, then resource), the walk
//! looks at the 64 whose start is at or below the address, nearest first, and takes the first that reaches the range's
//! end. Which copy a buffer has is looked at when the first ask for it has been answered by the map ([`Snap::resolve`]),
//! by a weak hold (the copies are let go of when nobody holds them: the snapshot must not hold them), and then by every
//! thread until the table changes. A snapshot is of one value of the count of changes; it is not looked at once the count
//! has moved, nor is an answer handed out if it moved while the hold was taken (as [`super::found`] does).

use std::sync::{Arc, OnceLock, Weak};

/// How many buffers at or below the address the map's walk looks at.
const REACH: usize = 64;

/// With `VICTORY_SNAP_RANGE`: how many changes of the table a snapshot may be behind, and how many buffers nearer than the
/// answer one of them may put in the walk's way (a buffer registered between the answer and the ask that does not reach the
/// ask's end is skipped by the walk, but it takes one of its [`REACH`] places): an answer is only given from the nearest
/// `REACH - RANGE_SLACK` buffers, so that no run of at most `RANGE_SLACK` such registrations can push it out of the walk.
pub(super) const RANGE_SLACK: usize = 16;

/// The buffers of the table when its count of changes was `stamp`: their starts and ends in the map's order, and for each
/// a hold on its copy once it is known.
pub(super) struct Snap<T> {
    stamp: u64,
    /// With `VICTORY_SNAP_RANGE`: the count of the log of changes (`crate::changes`) when the table was read.
    log: u64,
    starts: Vec<u64>,
    ends: Vec<u64>,
    copies: Vec<OnceLock<Weak<T>>>,
}

impl<T> Snap<T> {
    /// A snapshot of `buffers` (start, end), in the order of the map, for the count `stamp` (read before the map was).
    pub(super) fn build(stamp: u64, buffers: impl ExactSizeIterator<Item = (u64, u64)>) -> Snap<T> {
        let mut starts = Vec::with_capacity(buffers.len());
        let mut ends = Vec::with_capacity(buffers.len());
        for (start, end) in buffers {
            starts.push(start);
            ends.push(end);
        }
        let copies = std::iter::repeat_with(OnceLock::new)
            .take(starts.len())
            .collect();
        Snap {
            stamp,
            log: 0,
            starts,
            ends,
            copies,
        }
    }

    pub(super) fn stamp(&self) -> u64 {
        self.stamp
    }

    /// The same, said to hold as long as no change of the log after `log` lies in an ask's range.
    pub(super) fn with_log(mut self, log: u64) -> Snap<T> {
        self.log = log;
        self
    }

    /// The count of the log of changes this snapshot was made at.
    pub(super) fn log(&self) -> u64 {
        self.log
    }

    /// The number of buffers.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.starts.len()
    }

    /// The buffer the walk of the map finds for the range `[address, end)`: of the `REACH` that start at or below
    /// `address`, nearest first, the first that ends at or past `end`.
    fn find(&self, address: u64, end: u64) -> Option<usize> {
        self.find_within(address, end, REACH)
    }

    /// As [`Snap::find`] among the `reach` nearest only.
    fn find_within(&self, address: u64, end: u64, reach: usize) -> Option<usize> {
        let at_or_below = self.starts.partition_point(|&start| start <= address);
        (at_or_below.saturating_sub(reach)..at_or_below)
            .rev()
            .find(|&i| self.ends[i] >= end)
    }

    /// As [`Snap::answer`] for a snapshot that is behind the table (`VICTORY_SNAP_RANGE`): the buffer is looked for among
    /// the nearest `REACH - RANGE_SLACK`, and `still(log)` says whether nothing logged since the snapshot lies in the ask's
    /// range and the snapshot is not more than `RANGE_SLACK` changes behind (it is asked after the hold was taken, with a
    /// fence between, as `answer`'s is). The buffer's own change, a registration over it or a let-go of its copy, is a
    /// change of the range the ask lies in.
    pub(super) fn answer_ranged(
        &self,
        address: u64,
        end: u64,
        still: impl Fn(u64) -> bool,
    ) -> Option<Arc<T>> {
        let i = self.find_within(address, end, REACH - RANGE_SLACK)?;
        let copy = self.copies[i].get()?.upgrade()?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        still(self.log).then_some(copy)
    }

    /// The copy of the buffer that holds `[address, end)`, if it is known and still held; `still` says whether the
    /// table has not changed since the count `stamp` (it is asked after the hold was taken, with a fence between).
    pub(super) fn answer(
        &self,
        address: u64,
        end: u64,
        still: impl Fn(u64) -> bool,
    ) -> Option<Arc<T>> {
        let copy = self.copies[self.find(address, end)?].get()?.upgrade()?;
        // Whoever takes the table to let a copy go that nobody holds finds it held now, or had counted before.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        still(self.stamp).then_some(copy)
    }

    /// The map answered the ask `[address, end)` with the buffer that starts at `start` and ends at `buffer_end`, whose
    /// copy is `copy`, while it held the table unchanged since this snapshot: the snapshot keeps a hold on the copy, if
    /// the buffer it finds for the ask is that one. Whether it did.
    pub(super) fn resolve(
        &self,
        address: u64,
        end: u64,
        start: u64,
        buffer_end: u64,
        copy: &Arc<T>,
    ) -> bool {
        let Some(i) = self.find(address, end) else {
            return false;
        };
        if self.starts[i] != start || self.ends[i] != buffer_end {
            return false;
        }
        // (A second thread that does it too leaves the first one's hold.)
        let _ = self.copies[i].set(Arc::downgrade(copy));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn xorshift(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// The map's own walk, as `lookup` takes it.
    fn walk(
        map: &BTreeMap<(u64, usize), u64>,
        address: u64,
        end: u64,
    ) -> Option<((u64, usize), u64)> {
        map.range(..=(address, usize::MAX))
            .rev()
            .take(REACH)
            .find(|(_, e)| **e >= end)
            .map(|(k, &e)| (*k, e))
    }

    /// Buffers of every shape (some nested, some at one start, some far apart, some more than the reach below an ask),
    /// and asks of every kind: the flat array finds the buffer the map's walk does.
    #[test]
    fn the_flat_array_finds_the_buffer_the_walk_of_the_map_finds() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut hits = 0;
        let mut misses = 0;
        for round in 0..200 {
            let mut map: BTreeMap<(u64, usize), u64> = BTreeMap::new();
            let count = 1 + xorshift(&mut seed) % if round % 5 == 0 { 400 } else { 40 };
            for r in 0..count {
                // Starts on a grid of 256 so that some share a start; sizes from a few bytes to far past the rest.
                let start = 0x10_0000 + (xorshift(&mut seed) % 600) * 256;
                let len = match xorshift(&mut seed) % 4 {
                    0 => 1 + xorshift(&mut seed) % 64,
                    1 => 256 * (1 + xorshift(&mut seed) % 8),
                    2 => 256 * (1 + xorshift(&mut seed) % 120),
                    _ => 256 * 700,
                };
                map.insert((start, r as usize + 1), start + len);
            }
            let snap: Snap<u8> = Snap::build(7, map.iter().map(|(k, &e)| (k.0, e)));
            assert_eq!(snap.len(), map.len());
            for _ in 0..600 {
                let address = 0x10_0000 - 512 + xorshift(&mut seed) % (601 * 256 + 1024);
                let len = match xorshift(&mut seed) % 3 {
                    0 => 1,
                    1 => 1 + xorshift(&mut seed) % 512,
                    _ => 1 + xorshift(&mut seed) % 70_000,
                };
                let end = address + len;
                let want = walk(&map, address, end);
                let got = snap.find(address, end);
                match (want, got) {
                    (Some((key, e)), Some(i)) => {
                        assert_eq!(
                            (snap.starts[i], snap.ends[i]),
                            (key.0, e),
                            "round {round} ask {address:#x}+{len}"
                        );
                        // The same place in the order of the map (buffers that share a start are told apart by it).
                        let below = map.range(..=(address, usize::MAX)).count();
                        let from_end = map
                            .range(..=(address, usize::MAX))
                            .rev()
                            .position(|(k, _)| *k == key)
                            .expect("found");
                        assert_eq!(i, below - 1 - from_end, "same place in the order");
                        hits += 1;
                    }
                    (None, None) => misses += 1,
                    other => panic!(
                        "round {round} ask {address:#x}+{len}: the map says {:?}, the array {:?}",
                        other.0, other.1
                    ),
                }
            }
        }
        assert!(hits > 1_000 && misses > 0, "{hits} found, {misses} not");
    }

    /// A buffer more than the reach below the ask is not seen, as in the walk (the 64 nearest are looked at).
    #[test]
    fn a_buffer_past_the_reach_is_not_looked_at() {
        let mut map = BTreeMap::new();
        // One big buffer first, then 70 small ones that do not reach an ask beyond them.
        map.insert((0x1000, 1), 0x10_0000);
        for i in 0..70u64 {
            map.insert((0x2000 + i * 0x10, 2 + i as usize), 0x2000 + i * 0x10 + 8);
        }
        let snap: Snap<u8> = Snap::build(1, map.iter().map(|(k, &e)| (k.0, e)));
        assert_eq!(walk(&map, 0x8000, 0x8004), None);
        assert_eq!(snap.find(0x8000, 0x8004), None);
        // With fewer between, it is the big one.
        for i in 0..20u64 {
            map.remove(&(0x2000 + i * 0x10, 2 + i as usize));
        }
        let snap: Snap<u8> = Snap::build(1, map.iter().map(|(k, &e)| (k.0, e)));
        assert_eq!(walk(&map, 0x8000, 0x8004).map(|(k, _)| k.0), Some(0x1000));
        assert_eq!(
            snap.find(0x8000, 0x8004).map(|i| snap.starts[i]),
            Some(0x1000)
        );
    }

    /// The hold on a copy: unknown until the map has answered, then the copy while it is held elsewhere, nothing when
    /// the table has moved or the copy is gone, and never a hold that keeps the copy alive.
    #[test]
    fn a_copy_is_answered_once_known_while_held_and_the_table_still() {
        let map: BTreeMap<(u64, usize), u64> =
            [((0x1000u64, 1usize), 0x2000u64), ((0x3000, 2), 0x3800)]
                .into_iter()
                .collect();
        let snap: Snap<String> = Snap::build(5, map.iter().map(|(k, &e)| (k.0, e)));
        let still = |stamp: u64| stamp == 5;
        let copy = Arc::new("copy".to_string());
        // Not known yet: no answer (the map is asked, and says).
        assert!(snap.answer(0x1100, 0x1200, still).is_none());
        // The map's answer for another buffer than the array finds for the ask is not taken.
        assert!(!snap.resolve(0x1100, 0x1200, 0x3000, 0x3800, &copy));
        assert!(!snap.resolve(0x1100, 0x1200, 0x1000, 0x2001, &copy));
        assert!(snap.resolve(0x1100, 0x1200, 0x1000, 0x2000, &copy));
        let got = snap.answer(0x1100, 0x1200, still).expect("known now");
        assert!(Arc::ptr_eq(&got, &copy));
        // Another range in the same buffer, whatever its length that fits.
        assert!(Arc::ptr_eq(
            &snap.answer(0x1000, 0x2000, still).expect("the whole of it"),
            &copy
        ));
        assert!(
            snap.answer(0x1000, 0x2001, still).is_none(),
            "past its end: another buffer or none"
        );
        // The table moved: no answer (and the copy is left as it is).
        assert!(snap.answer(0x1100, 0x1200, |_| false).is_none());
        // The array holds no strong hold: 2 now (the copy and `got`).
        assert_eq!(Arc::strong_count(&copy), 2);
        drop(got);
        assert_eq!(Arc::strong_count(&copy), 1);
        // The copy goes: no answer.
        drop(copy);
        assert!(snap.answer(0x1100, 0x1200, still).is_none());
    }

    /// A reader asks while another resolves, on every thread of a pool, and each answer is the buffer's copy.
    #[test]
    fn threads_asking_and_resolving_see_only_the_copies_of_the_buffers() {
        let map: BTreeMap<(u64, usize), u64> = (0..200u64)
            .map(|i| {
                (
                    (0x1000 + i * 0x1000, i as usize + 1),
                    0x1000 + i * 0x1000 + 0x800,
                )
            })
            .collect();
        let copies: Vec<Arc<u64>> = (0..200u64).map(|i| Arc::new(i)).collect();
        let snap: Snap<u64> = Snap::build(9, map.iter().map(|(k, &e)| (k.0, e)));
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let (snap, copies) = (&snap, &copies);
                s.spawn(move || {
                    let mut seed = 0x9e37_79b9_7f4a_7c15_u64 ^ t;
                    for _ in 0..50_000 {
                        let i = (xorshift(&mut seed) % 200) as usize;
                        let address = 0x1000 + i as u64 * 0x1000 + xorshift(&mut seed) % 0x700;
                        match snap.answer(address, address + 8, |_| true) {
                            Some(c) => assert_eq!(*c, i as u64),
                            None => assert!(snap.resolve(
                                address,
                                address + 8,
                                0x1000 + i as u64 * 0x1000,
                                0x1000 + i as u64 * 0x1000 + 0x800,
                                &copies[i]
                            )),
                        }
                    }
                });
            }
        });
    }

    /// Which buffer holds a range, 4,000 buffers, by the walk of the map under its reader lock and by the flat array with
    /// the hold on the copy taken, on one thread and on four (an ignored test, the `bench_list2` input of the CI).
    #[test]
    #[ignore = "benchmark (build.yml bench_list2)"]
    fn list2_bench_buffer_find() {
        use std::sync::RwLock;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut map: BTreeMap<(u64, usize), u64> = BTreeMap::new();
        let mut start = 0x1000_0000u64;
        for r in 0..4000usize {
            start += 0x1000 * (1 + xorshift(&mut seed) % 64);
            let len = 0x100 * (1 + xorshift(&mut seed) % 600);
            map.insert((start, r + 1), start + len);
        }
        let asks: Vec<(u64, u64)> = (0..4096)
            .map(|_| {
                let (&(s, _), &e) = map
                    .iter()
                    .nth((xorshift(&mut seed) % 4000) as usize)
                    .expect("a buffer");
                let at = s + xorshift(&mut seed) % (e - s).max(1);
                (at, (at + 64).min(e))
            })
            .collect();
        let snap: Snap<u64> = Snap::build(1, map.iter().map(|(k, &e)| (k.0, e)));
        let copies: Vec<Arc<u64>> = (0..map.len() as u64).map(Arc::new).collect();
        for &(at, end) in &asks {
            let i = snap.find(at, end).expect("inside a buffer");
            let _ = snap.resolve(at, end, snap.starts[i], snap.ends[i], &copies[i]);
        }
        let locked = RwLock::new(map);
        for threads in [1usize, 4] {
            let mut best = [f64::MAX; 2];
            for _ in 0..7 {
                for way in 0..2 {
                    let t = std::time::Instant::now();
                    let found: usize = std::thread::scope(|sc| {
                        (0..threads)
                            .map(|n| {
                                let (asks, locked, snap) = (&asks, &locked, &snap);
                                sc.spawn(move || {
                                    let mut found = 0usize;
                                    for round in 0..300 {
                                        for &(at, end) in
                                            asks.iter().cycle().skip(n * 97 + round).take(4096)
                                        {
                                            if way == 0 {
                                                let map = locked.read().unwrap();
                                                let hit = map
                                                    .range(..=(at, usize::MAX))
                                                    .rev()
                                                    .take(REACH)
                                                    .find(|(_, e)| **e >= end);
                                                found += usize::from(hit.is_some());
                                            } else {
                                                found += usize::from(
                                                    snap.answer(at, end, |_| true).is_some(),
                                                );
                                            }
                                        }
                                    }
                                    found
                                })
                            })
                            .collect::<Vec<_>>()
                            .into_iter()
                            .map(|h| h.join().expect("a thread"))
                            .sum()
                    });
                    assert_eq!(found, threads * 300 * 4096);
                    best[way] = best[way]
                        .min(t.elapsed().as_secs_f64() * 1e9 / (threads * 300 * 4096) as f64);
                }
            }
            println!(
                "list2_bench_buffer_find: {threads} thread(s), ns an ask: map walk under the lock {:.1}, flat array {:.1}",
                best[0], best[1]
            );
        }
    }
    /// A snapshot that is behind the table (`VICTORY_SNAP_RANGE`) answers while the caller says nothing in the ask's range
    /// changed, never from a buffer further than `REACH - RANGE_SLACK` below the ask, and not once the caller says no.
    #[test]
    fn a_snapshot_behind_the_table_answers_by_the_range_and_only_from_the_nearest() {
        let mut map = BTreeMap::new();
        map.insert((0x1000, 1), 0x2000u64);
        // 60 small buffers between the big one and the ask that do not reach it.
        for i in 0..60u64 {
            map.insert((0x3000 + i * 0x10, 2 + i as usize), 0x3000 + i * 0x10 + 8);
        }
        map.insert((0x9000, 100), 0xa000);
        let snap: Snap<u8> = Snap::build(1, map.iter().map(|(k, &e)| (k.0, e))).with_log(40);
        assert_eq!(snap.log(), 40);
        let copy = Arc::new(7u8);
        // The nearest: found, and kept as a hold once known.
        assert!(snap.resolve(0x9100, 0x9104, 0x9000, 0xa000, &copy));
        assert_eq!(snap.answer_ranged(0x9100, 0x9104, |log| log == 40).as_deref(), Some(&7));
        // The caller says something changed there: nothing.
        assert_eq!(snap.answer_ranged(0x9100, 0x9104, |_| false), None);
        // The big buffer is the 62nd below an ask beyond the small ones: within the walk's reach (64), past the 48 an
        // answer from a snapshot that is behind may come from.
        assert_eq!(walk(&map, 0x8000, 0x8004).map(|(k, _)| k.0), None);
        let mut small = map.clone();
        for i in 0..30u64 {
            small.remove(&(0x3000 + i * 0x10, 2 + i as usize));
        }
        let snap: Snap<u8> = Snap::build(1, small.iter().map(|(k, &e)| (k.0, e))).with_log(1);
        assert_eq!(walk(&small, 0x1800, 0x1804).map(|(k, _)| k.0), Some(0x1000));
        let big = Arc::new(9u8);
        assert!(snap.resolve(0x1800, 0x1804, 0x1000, 0x2000, &big));
        assert_eq!(snap.answer_ranged(0x1800, 0x1804, |_| true).as_deref(), Some(&9));
        // With 31 small ones below an ask above them, the big one is the 33rd: answered; with 61, the 62nd: not.
        let mut few = BTreeMap::new();
        few.insert((0x1000, 1), 0x20_0000u64);
        for i in 0..50u64 {
            few.insert((0x3000 + i * 0x10, 2 + i as usize), 0x3000 + i * 0x10 + 8);
        }
        let snap: Snap<u8> = Snap::build(1, few.iter().map(|(k, &e)| (k.0, e))).with_log(1);
        assert_eq!(walk(&few, 0x8000, 0x8004).map(|(k, _)| k.0), Some(0x1000));
        assert!(snap.resolve(0x8000, 0x8004, 0x1000, 0x20_0000, &big));
        // The 51st below: within 64, past 48.
        assert_eq!(snap.answer_ranged(0x8000, 0x8004, |_| true), None);
        assert_eq!(snap.answer(0x8000, 0x8004, |_| true).as_deref(), Some(&9));
    }
}

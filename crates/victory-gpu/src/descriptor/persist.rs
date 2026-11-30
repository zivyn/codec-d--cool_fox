//! Persistent host descriptors with stable slots (`VICTORY_BINDLESS=1`; BIND1 stage 1).
//!
//! The list threads made the host descriptor of every view their tables hold again for every recording (14,230 a
//! frame, 2.6 to 3.2 us each, `VIEW_CACHE=0`), each thread for itself, though the title shows the same few thousand
//! views frame after frame. Here a descriptor that was made for a view stays in one CPU-only heap the threads share,
//! at a **stable slot**, and a table is built by copying the slots of its views (`CopyDescriptors`, one call for the
//! table) instead of creating them.
//!
//! What a slot is, and what keeps it safe:
//! - **Keyed by content.** A view is named by the entry of the table of views and its generation (the record's two
//!   words), and a view of one entry and generation is one view for good (a freed entry comes back with another
//!   generation, `descriptor::forget`). What the host makes of the view is decided by what the entry says of the
//!   host's copies, which is the entry's *validity* (`host.rs` `Valid`): a buffer view by the state of the copies of
//!   title memory (`shadow::stamp`), a view of a texture by the host copy's serial and the first level it shows. A
//!   hit is used only while it holds; otherwise the entry is dropped and the view made again in a slot of its own.
//! - **Refcounted.** A slot is leased ([`Lease`]) to the one entry made in it, and the entry is an `Arc`: the table
//!   holds one, and each recording that found the view holds one until it begins again. A slot goes back to the free
//!   list when the last `Arc` is gone, so a slot a thread is about to copy from is never written for another view
//!   (eviction and invalidation drop the table's `Arc`, never the slot under a reader).
//! - **Freed on resource death.** The title's `forget` of a resource gives the entries of its views away (new
//!   generation) and drops the descriptors made for them ([`Table::forget`]); the sweep ([`Table::sweep`]) drops
//!   what no recording asked for in [`MAX_AGE_MS`] (the entry holds the host resource it shows, so a dead one is
//!   not held for long). The GPU never reads these slots: a table is a copy of them into the shader-visible heap,
//!   and that slot keeps its own reference of the resource until it is rewritten (as before), so a slot freed or
//!   reused here is no hazard for a frame in flight.
//! - **Bounded.** [`SHARDS`] shards of [`PAIRS`] slot pairs (a view and its raw twin); a full shard drops its
//!   oldest entries ([`Table::lease`]), and a shard whose every slot is held by a reader gives none (the caller
//!   makes the view in a slot of the thread's own, as before).
//!
//! The table is generic over what an entry holds (the host's `ListMade`), so that its rules are tested without a
//! device.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

/// `VICTORY_BINDLESS`: 0 off (the default), 1 the shared store, 2 the same, and each view found is compared with one made
/// again (the descriptor's bytes and the resource it shows; differences are counted and said).
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(forced) = TEST_MODE.with(std::cell::Cell::get) {
        return forced;
    }
    fn parse(text: Option<&str>) -> u8 {
        match text {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    }
    crate::ab::live_value!("VICTORY_BINDLESS", u8, parse)
}

/// `VICTORY_BINDLESS_RUNS` (BIND2; needs `VICTORY_BINDLESS=1`, the store is where the runs' entries come from): 0 off (the
/// default); 1 tables with no constant buffer that the host made afresh each list are made once into a persistent run of
/// the shader-visible heap (`descriptor/runs.rs`) and found again by their records; 2 the same, and each run found is
/// compared with views made again; 3 as 1, and tables with constant buffers too, for programs translated with
/// `VICTORY_TABLE_OVERLAY=1` (a translation switch: it is in the shader cache's key): the run holds the other entries and
/// the constant buffers are a small delta table of the call; 4 as 3 with the comparison.
pub(crate) fn runs_mode() -> u8 {
    #[cfg(test)]
    if let Some(forced) = TEST_RUNS.with(std::cell::Cell::get) {
        return forced;
    }
    fn parse(text: Option<&str>) -> u8 {
        match text {
            Some("1") => 1,
            Some("2") => 2,
            Some("3") => 3,
            Some("4") => 4,
            _ => 0,
        }
    }
    crate::ab::live_value!("VICTORY_BINDLESS_RUNS", u8, parse)
}

#[cfg(test)]
thread_local! {
    /// What [`mode`] says on this thread (a test's own: tests on other threads run with the real one).
    pub(crate) static TEST_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// The same for [`runs_mode`].
    pub(crate) static TEST_RUNS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Shards of the table (a power of two): a lock each, and slots of their own.
pub(crate) const SHARDS: usize = 64;
/// Slot pairs of a shard.
pub(crate) const PAIRS: u32 = 512;
/// What an entry no recording asked for lives, in milliseconds.
pub(crate) const MAX_AGE_MS: u64 = 1000;
/// How often the sweep runs, in milliseconds.
const SWEEP_EVERY_MS: u64 = 250;
/// Entries a full shard gives up, at most, to find one slot.
const EVICT_TRIES: usize = 8;

/// Since the last frame line: found and valid, found stale, made and kept, made with no slot to keep it in, dropped
/// for room, dropped by the sweep, dropped by a resource's death, compared with one made again and differing.
pub(crate) static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
pub(crate) const HIT: usize = 0;
pub(crate) const STALE: usize = 1;
pub(crate) const MADE: usize = 2;
pub(crate) const NO_ROOM: usize = 3;
pub(crate) const EVICTED: usize = 4;
pub(crate) const SWEPT: usize = 5;
pub(crate) const DIED: usize = 6;
pub(crate) const COMPARED: usize = 7;
pub(crate) const DIFFERING: usize = 8;

pub(crate) fn count(which: usize) {
    COUNTS[which].fetch_add(1, Relaxed);
}

/// The key of the view a record names: the entry of the table of views and its generation.
pub(crate) fn key(words: [u32; 3]) -> u64 {
    u64::from(words[2]) << 32 | u64::from(words[1])
}

/// A fast hash of a key (the keys are well spread already: an index and a generation).
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, i: u64) {
        let x = (self.0 ^ i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = x ^ (x >> 32);
    }
}

type Map<V> = HashMap<u64, Stored<V>, BuildHasherDefault<KeyHasher>>;

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The free slot pairs of one shard.
struct Free(Mutex<Vec<u32>>);

/// The right to one slot pair (the first of two descriptors: the view and its raw twin) until it is dropped. Given
/// back to its shard when the entry that holds it is gone from the table and from every recording.
pub(crate) struct Lease {
    free: Arc<Free>,
    pair: u32,
}

impl Lease {
    /// The slot pair's number: its descriptors are `2 * pair` and `2 * pair + 1`.
    pub(crate) fn pair(&self) -> u32 {
        self.pair
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        locked(&self.free.0).push(self.pair);
    }
}

struct Stored<V> {
    value: Arc<V>,
    /// Which publication of the key it is (the order list may hold an older one of the same key).
    seq: u64,
    /// When a recording last asked for it.
    used: u64,
}

struct Inner<V> {
    map: Map<V>,
    /// Oldest first.
    order: VecDeque<(u64, u64)>,
    seq: u64,
}

struct Shard<V> {
    inner: Mutex<Inner<V>>,
    free: Arc<Free>,
}

/// Entries by key, each in a slot pair of its own.
pub(crate) struct Table<V> {
    shards: Box<[Shard<V>]>,
}

impl<V> Table<V> {
    /// A table of `shards` shards (a power of two) of `pairs` slot pairs each.
    pub(crate) fn new(shards: usize, pairs: u32) -> Self {
        assert!(shards.is_power_of_two());
        let shards = (0..shards as u32)
            .map(|s| Shard {
                inner: Mutex::new(Inner { map: Map::default(), order: VecDeque::new(), seq: 0 }),
                // (The first pair is the one taken first.)
                free: Arc::new(Free(Mutex::new((s * pairs..(s + 1) * pairs).rev().collect()))),
            })
            .collect();
        Table { shards }
    }

    fn shard(&self, key: u64) -> &Shard<V> {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        &self.shards[h as usize & (self.shards.len() - 1)]
    }

    /// The entry for `key`, if the table has one, marked as asked for at `now`. (Whether it holds is the caller's to
    /// say: [`Table::remove_if`] drops it when it does not.)
    pub(crate) fn find(&self, key: u64, now: u64) -> Option<Arc<V>> {
        let mut inner = locked(&self.shard(key).inner);
        let stored = inner.map.get_mut(&key)?;
        stored.used = now;
        Some(stored.value.clone())
    }

    /// A free slot pair of the shard `key` is in; when it has none, its oldest entries go (those nobody holds free their
    /// slots; those a recording holds free them when it lets go). `None`: every slot is held.
    pub(crate) fn lease(&self, key: u64) -> Option<Lease> {
        let shard = self.shard(key);
        let take = || locked(&shard.free.0).pop().map(|pair| Lease { free: shard.free.clone(), pair });
        for _ in 0..EVICT_TRIES {
            if let Some(lease) = take() {
                return Some(lease);
            }
            let victim = {
                let mut inner = locked(&shard.inner);
                let mut victim = None;
                while let Some((k, seq)) = inner.order.pop_front() {
                    if inner.map.get(&k).is_some_and(|s| s.seq == seq) {
                        victim = inner.map.remove(&k).map(|s| s.value);
                        break;
                    }
                }
                victim
            };
            match victim {
                // (Dropped here, outside the lock: its slot comes back when no recording holds it.)
                Some(v) => {
                    drop(v);
                    count(EVICTED);
                }
                None => break,
            }
        }
        let got = take();
        if got.is_none() {
            count(NO_ROOM);
        }
        got
    }

    /// Puts `value` in the table for `key` unless it has an entry for it (another thread made the view too): whether it
    /// did. The caller uses its own value either way (it was made now; the other may have been made before a change).
    pub(crate) fn publish(&self, key: u64, value: &Arc<V>, now: u64) -> bool {
        let mut inner = locked(&self.shard(key).inner);
        if inner.map.contains_key(&key) {
            return false;
        }
        inner.seq += 1;
        let seq = inner.seq;
        inner.order.push_back((key, seq));
        // (Old publications of keys that left stay in the order list until their turn comes: bound it.)
        if inner.order.len() > 4 * PAIRS as usize {
            let Inner { map, order, .. } = &mut *inner;
            order.retain(|(k, s)| map.get(k).is_some_and(|m| m.seq == *s));
        }
        inner.map.insert(key, Stored { value: value.clone(), seq, used: now });
        true
    }

    /// Drops the entry for `key` if it is `value` (a stale one the caller found).
    pub(crate) fn remove_if(&self, key: u64, value: &Arc<V>) -> bool {
        let gone = {
            let mut inner = locked(&self.shard(key).inner);
            let same = inner.map.get(&key).is_some_and(|s| Arc::ptr_eq(&s.value, value));
            if same { inner.map.remove(&key).map(|s| s.value) } else { None }
        };
        gone.is_some()
    }

    /// Drops the entry for `key`, whatever it is (the view it was made for is gone). Whether there was one.
    pub(crate) fn forget(&self, key: u64) -> bool {
        let gone = locked(&self.shard(key).inner).map.remove(&key).map(|s| s.value);
        gone.is_some()
    }

    /// Drops the entries nobody asked for since `now - max_age`: how many.
    pub(crate) fn sweep(&self, now: u64, max_age: u64) -> usize {
        let mut total = 0;
        for shard in &*self.shards {
            let old: Vec<Arc<V>> = {
                let mut inner = locked(&shard.inner);
                let dead: Vec<u64> =
                    inner.map.iter().filter(|(_, s)| now.saturating_sub(s.used) > max_age).map(|(&k, _)| k).collect();
                dead.into_iter().filter_map(|k| inner.map.remove(&k)).map(|s| s.value).collect()
            };
            total += old.len();
            // (Dropped outside the lock.)
            drop(old);
        }
        total
    }

    /// The entries the table holds.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.shards.iter().map(|s| locked(&s.inner).map.len()).sum()
    }

    /// The slot pairs not leased.
    #[cfg(test)]
    pub(crate) fn free(&self) -> usize {
        self.shards.iter().map(|s| locked(&s.free.0).len()).sum()
    }
}

/// Runs the sweep of `table` if its time has come (one thread does, whoever asks first).
pub(crate) fn tick<V>(table: &Table<V>, now: u64, next: &AtomicU64) {
    let due = next.load(Relaxed);
    if now < due || next.compare_exchange(due, now + SWEEP_EVERY_MS, Relaxed, Relaxed).is_err() {
        return;
    }
    let n = table.sweep(now, MAX_AGE_MS);
    if n > 0 {
        COUNTS[SWEPT].fetch_add(n as u64, Relaxed);
    }
}

#[cfg(windows)]
pub(crate) use heap::CpuHeap;

#[cfg(windows)]
mod heap {
    use windows::Win32::Graphics::Direct3D12::*;

    use crate::host::host;

    /// A heap of the CPU's (not shader visible: the one kind of heap a descriptor is copied from) for the descriptors
    /// of the store.
    pub(crate) struct CpuHeap {
        _heap: ID3D12DescriptorHeap,
        start: usize,
        step: usize,
        count: u32,
    }

    // SAFETY: descriptor heaps are free-threaded; a slot is written by the one thread that holds its lease and read
    // only after the entry made in it was published under the table's lock.
    unsafe impl Send for CpuHeap {}
    // SAFETY: as above.
    unsafe impl Sync for CpuHeap {}

    impl CpuHeap {
        pub(crate) fn new(count: u32) -> Option<CpuHeap> {
            let host = host()?;
            // SAFETY: plain heap creation, of the kind the staging slots are (CPU only).
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: count,
                    ..Default::default()
                })
            }
            .inspect_err(|e| tracing::warn!(error = %e, "no heap for the persistent descriptors"))
            .ok()?;
            // SAFETY: a live heap, plain queries.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                )
            };
            Some(CpuHeap { _heap: heap, start, step, count })
        }

        /// The address its descriptors begin at.
        pub(crate) fn start(&self) -> usize {
            self.start
        }

        /// The descriptor `i` of the heap.
        pub(crate) fn at(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
            debug_assert!(i < self.count);
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
        }
    }
}

/// With the frame line: what the store did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let asked = c[HIT] + c[STALE] + c[MADE] + c[NO_ROOM];
    if asked + c[SWEPT] + c[DIED] == 0.0 || frames <= 0.0 {
        return;
    }
    tracing::info!(
        "persistent descriptors per frame (VICTORY_BINDLESS={}): {:.0} found and valid ({:.0}% of the {:.0} asked for), {:.0} found stale, \
         {:.0} made and kept, {:.0} made with no slot free, {:.1} dropped for room, {:.1} swept, {:.1} dropped with their resource, \
         {:.0} compared with one made again ({:.0} differing)",
        mode(),
        c[HIT] / frames,
        if asked > 0.0 { 100.0 * c[HIT] / asked } else { 0.0 },
        asked / frames,
        c[STALE] / frames,
        c[MADE] / frames,
        c[NO_ROOM] / frames,
        c[EVICTED] / frames,
        c[SWEPT] / frames,
        c[DIED] / frames,
        c[COMPARED] / frames,
        c[DIFFERING] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an entry holds in the tests: the slot it was made in, and (in the test of threads) the live entries by slot.
    struct Entry {
        key: u64,
        lease: Lease,
        live: Option<Arc<Mutex<HashMap<u32, u64>>>>,
    }

    impl Drop for Entry {
        fn drop(&mut self) {
            // (Before the lease goes back: no entry made in this slot is live while this one is.)
            if let Some(live) = &self.live {
                assert_eq!(locked(live).remove(&self.lease.pair()), Some(self.key));
            }
        }
    }

    fn make_entry(key: u64, lease: Lease, live: Option<&Arc<Mutex<HashMap<u32, u64>>>>) -> Arc<Entry> {
        if let Some(live) = live {
            assert!(locked(live).insert(lease.pair(), key).is_none(), "slot {} is leased twice", lease.pair());
        }
        Arc::new(Entry { key, lease, live: live.cloned() })
    }

    fn made(table: &Table<Entry>, key: u64, now: u64) -> Option<Arc<Entry>> {
        let lease = table.lease(key)?;
        let entry = make_entry(key, lease, None);
        table.publish(key, &entry, now);
        Some(entry)
    }

    /// Keys of one shard, so that the shard's slots are all the test has to count.
    fn same_shard(table: &Table<Entry>, n: usize) -> Vec<u64> {
        let first = table.shard(1) as *const _;
        (1u64..).filter(|&k| std::ptr::eq(table.shard(k), first)).take(n).collect()
    }

    #[test]
    fn a_key_is_the_entry_and_its_generation() {
        assert_eq!(key([7, 1, 2]), 2 << 32 | 1);
        assert_ne!(key([7, 1, 2]), key([7, 1, 3]));
        assert_ne!(key([7, 1, 2]), key([7, 2, 2]));
        // (The tag is the record's kind, not the view's.)
        assert_eq!(key([7, 1, 2]), key([8, 1, 2]));
    }

    #[test]
    fn a_found_entry_is_the_one_published_and_its_slot_is_its_own() {
        let table = Table::new(4, 8);
        let a = made(&table, 1, 10).unwrap();
        let b = made(&table, 2, 10).unwrap();
        assert!(Arc::ptr_eq(&table.find(1, 11).unwrap(), &a));
        assert!(Arc::ptr_eq(&table.find(2, 11).unwrap(), &b));
        assert!(table.find(3, 11).is_none());
        assert_ne!(a.lease.pair(), b.lease.pair());
        assert_eq!(a.key, 1);
        assert_eq!(table.len(), 2);
        assert_eq!(table.free(), 4 * 8 - 2);
    }

    #[test]
    fn a_slot_is_free_again_when_the_last_holder_lets_go_and_not_before() {
        let table = Table::new(1, 4);
        let a = made(&table, 1, 0).unwrap();
        let pair = a.lease.pair();
        // The table drops it (stale): the slot is still the recording's.
        assert!(table.remove_if(1, &a));
        assert!(table.find(1, 0).is_none());
        assert_eq!(table.free(), 3);
        // Every new view gets another slot while the reader holds this one.
        let others: Vec<_> = (2..5).map(|k| made(&table, k, 0).unwrap()).collect();
        assert!(others.iter().all(|e| e.lease.pair() != pair));
        assert_eq!(table.free(), 0);
        // The reader lets go: the slot comes back and is the next one made.
        drop(a);
        assert_eq!(table.free(), 1);
        let again = made(&table, 9, 0);
        assert_eq!(again.unwrap().lease.pair(), pair);
    }

    #[test]
    fn a_slot_a_reader_holds_is_never_given_to_another_view_even_when_the_shard_is_full() {
        let table = Table::new(2, 2);
        let keys = same_shard(&table, 6);
        // Two slots, both held by readers: the table finds none for a third, and takes nobody's.
        let a = made(&table, keys[0], 0).unwrap();
        let b = made(&table, keys[1], 0).unwrap();
        assert!(table.lease(keys[2]).is_none());
        // (Both were dropped from the table to make room, and are still the readers'.)
        assert!(table.find(keys[0], 0).is_none() && table.find(keys[1], 0).is_none());
        let (pa, pb) = (a.lease.pair(), b.lease.pair());
        assert_ne!(pa, pb);
        // One reader lets go: its slot is the one given, the other stays out of reach.
        drop(a);
        let c = made(&table, keys[3], 0).unwrap();
        assert_eq!(c.lease.pair(), pa);
        assert_ne!(c.lease.pair(), pb);
        drop((b, c));
    }

    #[test]
    fn a_full_shard_drops_its_oldest_entries_for_room() {
        let table = Table::new(1, 3);
        let keys: Vec<u64> = vec![10, 11, 12, 13, 14];
        for &k in &keys[..3] {
            drop(made(&table, k, 0).unwrap());
        }
        assert_eq!(table.free(), 0);
        // The fourth makes the first go, the fifth the second.
        let d = made(&table, keys[3], 0).unwrap();
        assert!(table.find(keys[0], 1).is_none());
        let e = made(&table, keys[4], 0).unwrap();
        assert!(table.find(keys[1], 1).is_none());
        assert!(table.find(keys[2], 1).is_some() && table.find(keys[3], 1).is_some());
        assert!(table.find(keys[4], 1).is_some());
        drop((d, e));
        assert_eq!(table.len(), 3);
    }

    #[test]
    fn a_key_made_again_is_not_dropped_for_room_by_its_old_turn() {
        let table = Table::new(1, 3);
        let a = made(&table, 1, 0).unwrap();
        drop(made(&table, 2, 0).unwrap());
        drop(made(&table, 3, 0).unwrap());
        // 1 goes stale and is made again: it is the newest now, not the oldest.
        assert!(table.remove_if(1, &a));
        drop(a);
        let a2 = made(&table, 1, 0).unwrap();
        // The next one takes the oldest that is left (2), not 1 by its first turn.
        drop(made(&table, 4, 0).unwrap());
        assert!(table.find(2, 1).is_none());
        assert!(Arc::ptr_eq(&table.find(1, 1).unwrap(), &a2));
        assert!(table.find(3, 1).is_some() && table.find(4, 1).is_some());
    }

    #[test]
    fn two_threads_that_made_one_view_leave_one_entry_and_each_keeps_its_own() {
        let table = Table::new(1, 4);
        let first = made(&table, 5, 0).unwrap();
        let lease = table.lease(5).unwrap();
        let second = make_entry(5, lease, None);
        assert!(!table.publish(5, &second, 1));
        assert!(Arc::ptr_eq(&table.find(5, 2).unwrap(), &first));
        // The loser's slot is its own until it lets go, then free.
        assert_eq!(table.free(), 2);
        drop(second);
        assert_eq!(table.free(), 3);
        // A stale entry another thread already replaced is not dropped by the one that found it.
        let old = first;
        assert!(table.remove_if(5, &old));
        let newer = made(&table, 5, 3).unwrap();
        assert!(!table.remove_if(5, &old));
        assert!(Arc::ptr_eq(&table.find(5, 4).unwrap(), &newer));
    }

    #[test]
    fn the_death_of_a_view_drops_its_descriptor_and_a_new_generation_is_another_key() {
        let table = Table::new(2, 4);
        let reader = made(&table, key([0, 3, 1]), 0).unwrap();
        assert!(table.forget(key([0, 3, 1])));
        assert!(!table.forget(key([0, 3, 1])));
        assert!(table.find(key([0, 3, 1]), 0).is_none());
        // The entry comes back under the next generation, in a slot of its own.
        let next = made(&table, key([0, 3, 2]), 0).unwrap();
        assert_ne!(next.lease.pair(), reader.lease.pair());
        assert!(table.find(key([0, 3, 1]), 0).is_none());
        // The old slot is the reader's until it lets go.
        let free = table.free();
        drop(reader);
        assert_eq!(table.free(), free + 1);
    }

    #[test]
    fn the_sweep_drops_what_nobody_asked_for_and_keeps_what_was_asked_for() {
        let table = Table::new(2, 4);
        drop(made(&table, 1, 0).unwrap());
        drop(made(&table, 2, 0).unwrap());
        drop(made(&table, 3, 0).unwrap());
        // 2 is asked for again at 900, 3 held by a reader.
        assert!(table.find(2, 900).is_some());
        let held = table.find(3, 100).unwrap();
        assert_eq!(table.sweep(MAX_AGE_MS, MAX_AGE_MS), 0);
        assert_eq!(table.sweep(MAX_AGE_MS + 1, MAX_AGE_MS), 1);
        assert!(table.find(1, MAX_AGE_MS + 1).is_none());
        assert!(table.find(2, MAX_AGE_MS + 1).is_some());
        // 3 was asked for at 100 only: it goes, and its slot stays the reader's.
        assert_eq!(table.sweep(1200, MAX_AGE_MS), 1);
        let free = table.free();
        assert!(table.find(3, 1200).is_none());
        drop(held);
        assert_eq!(table.free(), free + 1);
    }

    #[test]
    fn the_sweep_runs_once_when_it_is_due() {
        let table = Table::new(1, 4);
        drop(made(&table, 1, 0).unwrap());
        let next = AtomicU64::new(0);
        tick(&table, 5000, &next);
        assert_eq!(table.len(), 0);
        assert_eq!(next.load(Relaxed), 5000 + SWEEP_EVERY_MS);
        // Not due again yet.
        drop(made(&table, 2, 0).unwrap());
        tick(&table, 5000 + SWEEP_EVERY_MS - 1, &next);
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn threads_that_make_and_drop_views_never_share_a_slot_and_leak_none() {
        let table = Arc::new(Table::<Entry>::new(4, 16));
        let live = Arc::new(Mutex::new(HashMap::new()));
        let handles: Vec<_> = (0..4u64)
            .map(|t| {
                let (table, live) = (table.clone(), live.clone());
                std::thread::spawn(move || {
                    let mut held: Vec<Arc<Entry>> = Vec::new();
                    for i in 0..2000u64 {
                        let key = (i * 7 + t) % 97;
                        if let Some(e) = table.find(key, i) {
                            assert_eq!(e.key, key);
                            held.push(e);
                        } else if let Some(lease) = table.lease(key) {
                            let e = make_entry(key, lease, Some(&live));
                            table.publish(key, &e, i);
                            held.push(e);
                        }
                        // A slot held twice is one entry held twice.
                        if held.len() > 6 {
                            let mut by_slot = HashMap::new();
                            for e in &held {
                                assert_eq!(*by_slot.entry(e.lease.pair()).or_insert(e.key), e.key);
                            }
                            held.drain(..3);
                        }
                        if i % 97 == 0 {
                            table.sweep(i, 20);
                        }
                    }
                    held
                })
            })
            .collect();
        let held: Vec<Vec<Arc<Entry>>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        // Everything given back: nothing but the table's entries and the readers' is out.
        let readers: std::collections::HashSet<u32> = held.iter().flatten().map(|e| e.lease.pair()).collect();
        drop(held);
        table.sweep(u64::MAX / 2, 0);
        assert_eq!(table.len(), 0);
        assert_eq!(table.free(), 4 * 16, "{} readers had slots", readers.len());
    }
}

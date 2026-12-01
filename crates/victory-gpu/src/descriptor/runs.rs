//! Persistent runs of the shader-visible heap (`VICTORY_BINDLESS_RUNS`; BIND2 stages 3 and 4).
//!
//! A descriptor table a draw reads is a run of `n` consecutive slots of the host's shader-visible view heap, made by the
//! list thread for the draw (`State::tables`): a descriptor copy and a keep for each of its entries, again for every
//! list, though 80 % of the entries are those of the call before and the title shows the same few thousand tables frame
//! after frame. Here a run whose entries are all views of the shared store (`persist`) is made once and **kept**: it lies
//! in a block of the heap's dynamic slots set aside for runs ([`Arena`]), is found again by the records of its entries
//! ([`Table`]), and a list that finds it copies nothing: the root dword points at the run's first slot.
//!
//! What keeps a run safe:
//! - **Immutable once published.** Nothing writes the slots of a run that is in the table: the run owns them until its
//!   last holder lets go ([`Run`]'s drop gives them back to the arena). A draw with other entries finds another run or
//!   makes one; a call that differs in a constant buffer only gets a small delta table of its own (stage 4).
//! - **Held by the lists that read it.** The table holds one `Arc` and each list that took the run holds one until the list
//!   has run (`State::tables_done`, the same point at which a list gives back the dynamic slots of its tables), so a run
//!   that is evicted, swept or found stale keeps its slots while a submitted list may still read them, and the
//!   next run made in them can only be written after the last such list has run.
//! - **Valid while its entries are** (`host.rs` `RunParts::holds`): each reuse compares the records of the table with the
//!   run's (the key is a hash; this is exact), checks that no entry of it was freed by the title (an epoch of deaths, so
//!   the walk is made once per death), and that what each descriptor was made for holds still (the store's rule: the copies
//!   of title memory, the host copy's serial and first level). A run that does not hold is dropped and made again.
//! - **Bounded, and apart.** The arena is a block at the end of the heap's dynamic slots (an eighth of them, at most
//!   [`ARENA_MOST`]); runs of up to [`MAX_N`] slots are given out of it by size, from the free list of that size, then
//!   from the unused end, then by splitting a larger free block; when none is left the oldest runs are evicted. Tables
//!   made as before never see the arena's slots, and a run cannot fragment the ring they are made in.
//!
//! The table and the arena are generic over what a run holds, so that their rules are tested without a device.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard};

/// The most slots of a run.
pub(crate) const MAX_N: u32 = 64;
/// The most slots of an arena.
pub(crate) const ARENA_MOST: u32 = 1 << 15;
/// Shards of the table (a power of two).
const SHARDS: usize = 16;
/// What a run no list asked for lives, in milliseconds.
pub(crate) const MAX_AGE_MS: u64 = 2000;
/// How often the sweep runs, in milliseconds.
const SWEEP_EVERY_MS: u64 = 250;
/// Runs a full arena gives up at a time, at most.
const EVICT_BATCH: usize = 64;

/// Since the last frame line: runs found and holding, found stale, made, made but kept by no one for the table (an entry
/// not of the store), made with no room in the arena, dropped for room, swept, entries walked by the checks of a run found,
/// runs compared with views made again and differing, the delta tables made (stage 4), and the tables left plain, by why.
pub(crate) static COUNTS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
pub(crate) const HIT: usize = 0;
pub(crate) const STALE: usize = 1;
pub(crate) const BUILT: usize = 2;
pub(crate) const UNKEPT: usize = 3;
pub(crate) const NO_ROOM: usize = 4;
pub(crate) const EVICTED: usize = 5;
pub(crate) const SWEPT: usize = 6;
pub(crate) const WALKED: usize = 7;
pub(crate) const COMPARED: usize = 8;
pub(crate) const DIFFERING: usize = 9;
pub(crate) const DELTAS: usize = 10;
/// Tables left plain because they lie in the host's own slots (their texture bookkeeping is the title slots'), have a
/// constant buffer and a program with no overlay words (or `VICTORY_BINDLESS_RUNS` below 3), are longer than [`MAX_N`], or are
/// read by an index, through windows or made sparse.
pub(crate) const WITHIN: usize = 11;
pub(crate) const NO_WORDS: usize = 12;
pub(crate) const LONG: usize = 13;
pub(crate) const OTHER: usize = 14;
/// Why a run made was kept for its list only: an entry no view of the store (none of the recording's: a constant buffer, a
/// placed texture, a view not made), or one made in the thread's own slot or with a window.
pub(crate) const MISSING: usize = 15;
pub(crate) const LOCAL: usize = 16;

pub(crate) fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// How many entries of the title's table of views were freed (a resource released), since the start: a run was found
/// alive at the epoch it records, and only a later one makes it look again.
static DEATHS: AtomicU64 = AtomicU64::new(0);

/// An entry of the table of views was freed.
pub(crate) fn died() {
    DEATHS.fetch_add(1, Release);
}

/// The epoch of deaths.
pub(crate) fn deaths() -> u64 {
    DEATHS.load(Acquire)
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct ArenaInner {
    /// The first slot of the block, and how many it has.
    first: u32,
    size: u32,
    /// The first slot of the block never given out.
    bump: u32,
    /// By length: the first slots of the runs given back.
    free: Vec<Vec<u32>>,
    /// The slots given out.
    held: u32,
}

/// A block of consecutive slots of the host heap that runs are given out of.
pub(crate) struct Arena {
    inner: Mutex<ArenaInner>,
}

impl Arena {
    /// An arena of the `size` slots from `first` (they are taken from the heap's dynamic slots by the caller).
    pub(crate) fn new(first: u32, size: u32) -> Arena {
        Arena {
            inner: Mutex::new(ArenaInner { first, size, bump: 0, free: vec![Vec::new(); MAX_N as usize + 1], held: 0 }),
        }
    }

    /// `n` consecutive slots (the first's index in the heap), or `None` when none are free. Taken until [`Arena::give`].
    pub(crate) fn alloc(&self, n: u32) -> Option<u32> {
        if n == 0 || n > MAX_N {
            return None;
        }
        let mut a = locked(&self.inner);
        let at = if let Some(at) = a.free[n as usize].pop() {
            at
        } else if a.bump + n <= a.size {
            let at = a.first + a.bump;
            a.bump += n;
            at
        } else {
            // A larger free block, split: the rest stays free.
            let m = (n + 1..=MAX_N).find(|&m| !a.free[m as usize].is_empty())?;
            let at = a.free[m as usize].pop()?;
            a.free[(m - n) as usize].push(at + n);
            at
        };
        a.held += n;
        Some(at)
    }

    /// Gives back the `n` slots from `at` that [`Arena::alloc`] gave.
    fn give(&self, at: u32, n: u32) {
        let mut a = locked(&self.inner);
        debug_assert!(at >= a.first && at + n <= a.first + a.size);
        a.free[n as usize].push(at);
        a.held = a.held.saturating_sub(n);
    }

    /// The first slot of the block.
    pub(crate) fn first(&self) -> u32 {
        locked(&self.inner).first
    }

    /// The slots given out now.
    pub(crate) fn held(&self) -> u32 {
        locked(&self.inner).held
    }

    /// The slots of the arena.
    pub(crate) fn size(&self) -> u32 {
        locked(&self.inner).size
    }
}

/// A run of `n` slots from `first` that lists read: it gives its slots back to the arena when the last holder lets go.
pub(crate) struct Run<P> {
    arena: Arc<Arena>,
    first: u32,
    n: u32,
    /// What it stands for, when it can be found again; `None`: made for the list that holds it only.
    pub(crate) parts: Option<P>,
    /// The epoch of deaths it was last found alive at.
    seen: AtomicU64,
}

impl<P> Run<P> {
    pub(crate) fn new(arena: Arc<Arena>, first: u32, n: u32, parts: Option<P>) -> Run<P> {
        Run { arena, first, n, parts, seen: AtomicU64::new(deaths()) }
    }

    /// The index of its first slot in the heap.
    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    pub(crate) fn n(&self) -> u32 {
        self.n
    }

    /// Whether it lies in `arena`.
    pub(crate) fn is_of(&self, arena: &Arc<Arena>) -> bool {
        Arc::ptr_eq(&self.arena, arena)
    }

    /// The epoch of deaths it was last found alive at.
    pub(crate) fn seen(&self) -> u64 {
        self.seen.load(Acquire)
    }

    /// It was found alive at `epoch` (never backwards).
    pub(crate) fn saw(&self, epoch: u64) {
        self.seen.fetch_max(epoch, AcqRel);
    }
}

impl<P> Drop for Run<P> {
    fn drop(&mut self) {
        // (What it stands for goes first: nothing says the slots are this run's after they are given back.)
        self.parts = None;
        self.arena.give(self.first, self.n);
    }
}

/// What a run is found by: the host heap, its slot count and a hash of the records of the entries.
pub(crate) type Key = (usize, u32, u64);

struct Stored<P> {
    run: Arc<Run<P>>,
    /// When a list last asked for it.
    used: u64,
}

type Map<P> = HashMap<Key, Stored<P>, BuildHasherDefault<AddressHash>>;

/// A fast hash of a key (the parts are well spread already).
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, i: u64) {
        let h = (self.0.rotate_left(5) ^ i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }

    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// The runs that can be found again, by key.
pub(crate) struct Table<P> {
    shards: Box<[Mutex<Map<P>>]>,
    next_sweep: AtomicU64,
    /// The shard the next eviction takes from.
    victim: AtomicUsize,
}

impl<P> Table<P> {
    pub(crate) fn new() -> Table<P> {
        Table {
            shards: (0..SHARDS).map(|_| Mutex::new(Map::default())).collect(),
            next_sweep: AtomicU64::new(0),
            victim: AtomicUsize::new(0),
        }
    }

    fn shard(&self, key: &Key) -> &Mutex<Map<P>> {
        let h = (key.2 ^ (key.0 as u64).rotate_left(21) ^ u64::from(key.1).rotate_left(47)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        &self.shards[h as usize & (SHARDS - 1)]
    }

    /// The run for `key`, if there is one, marked as asked for at `now`. (Whether it holds is the caller's to say.)
    pub(crate) fn find(&self, key: &Key, now: u64) -> Option<Arc<Run<P>>> {
        let mut map = locked(self.shard(key));
        let stored = map.get_mut(key)?;
        stored.used = now;
        Some(stored.run.clone())
    }

    /// Puts `run` in the table for `key` unless it has one (another list made it first): whether it did.
    pub(crate) fn publish(&self, key: Key, run: &Arc<Run<P>>, now: u64) -> bool {
        let mut map = locked(self.shard(&key));
        if map.contains_key(&key) {
            return false;
        }
        map.insert(key, Stored { run: run.clone(), used: now });
        true
    }

    /// Drops the entry for `key` if it is `run` (a stale one the caller found).
    pub(crate) fn remove_if(&self, key: &Key, run: &Arc<Run<P>>) -> bool {
        let gone = {
            let mut map = locked(self.shard(key));
            let same = map.get(key).is_some_and(|s| Arc::ptr_eq(&s.run, run));
            if same { map.remove(key).map(|s| s.run) } else { None }
        };
        gone.is_some()
    }

    /// Drops the runs nobody asked for since `now - max_age`: how many. (A run a list holds keeps its slots until the
    /// list lets go.)
    pub(crate) fn sweep(&self, now: u64, max_age: u64) -> usize {
        let mut total = 0;
        for shard in &*self.shards {
            let old: Vec<Arc<Run<P>>> = {
                let mut map = locked(shard);
                let dead: Vec<Key> = map.iter().filter(|(_, s)| now.saturating_sub(s.used) > max_age).map(|(&k, _)| k).collect();
                dead.into_iter().filter_map(|k| map.remove(&k)).map(|s| s.run).collect()
            };
            total += old.len();
            // (Dropped outside the lock.)
            drop(old);
        }
        total
    }

    /// Runs the sweep if its time has come (one thread does, whoever asks first).
    pub(crate) fn tick(&self, now: u64) {
        let due = self.next_sweep.load(Relaxed);
        if now < due || self.next_sweep.compare_exchange(due, now + SWEEP_EVERY_MS, Relaxed, Relaxed).is_err() {
            return;
        }
        let n = self.sweep(now, MAX_AGE_MS);
        if n > 0 {
            count(SWEPT, n as u64);
        }
    }

    /// Drops the oldest runs of one shard (the next in turn), at most [`EVICT_BATCH`] of them: how many. Their slots come
    /// back as the lists that hold them let go.
    pub(crate) fn evict_oldest(&self) -> usize {
        let shard = &self.shards[self.victim.fetch_add(1, Relaxed) & (SHARDS - 1)];
        let old: Vec<Arc<Run<P>>> = {
            let mut map = locked(shard);
            let mut by_age: Vec<(u64, Key)> = map.iter().map(|(&k, s)| (s.used, k)).collect();
            by_age.sort_unstable_by_key(|&(used, _)| used);
            by_age.truncate(EVICT_BATCH.min(by_age.len().div_ceil(2).max(1)));
            by_age.into_iter().filter_map(|(_, k)| map.remove(&k)).map(|s| s.run).collect()
        };
        let n = old.len();
        drop(old);
        if n > 0 {
            count(EVICTED, n as u64);
        }
        n
    }

    /// `n` slots of `arena`, evicting the oldest runs when it has none: `None` when it still has none.
    pub(crate) fn alloc(&self, arena: &Arena, n: u32) -> Option<u32> {
        if let Some(at) = arena.alloc(n) {
            return Some(at);
        }
        // (Every shard once at most: a shard may hold only runs lists still read, which free their slots later.)
        for _ in 0..SHARDS {
            if self.evict_oldest() == 0 {
                continue;
            }
            if let Some(at) = arena.alloc(n) {
                return Some(at);
            }
        }
        count(NO_ROOM, 1);
        None
    }

    /// The runs the table holds.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.shards.iter().map(|s| locked(s).len()).sum()
    }
}

/// The tables of the frame so far, as [`line`] will count them (nothing is cleared): `reused` found already made in a run,
/// `rebuilt` made afresh (kept for later lists or for the list only, with no room in the arena, or left plain), `deltas` the
/// delta tables made. `ring::line` says them beside the constant buffer ring's counts.
#[derive(Clone, Copy, Default)]
pub(crate) struct Peek {
    pub reused: f64,
    pub rebuilt: f64,
    pub deltas: f64,
}

pub(crate) fn peek() -> Peek {
    let c = |i: usize| COUNTS[i].load(Relaxed) as f64;
    Peek {
        reused: c(HIT),
        rebuilt: c(BUILT) + c(UNKEPT) + c(NO_ROOM) + c(WITHIN) + c(NO_WORDS) + c(LONG) + c(OTHER),
        deltas: c(DELTAS),
    }
}

/// With the frame line: what the runs did per frame over `frames`.
pub(crate) fn line(frames: f64, held: u32, size: u32) {
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    if c.iter().sum::<f64>() == 0.0 || frames <= 0.0 {
        return;
    }
    let asked = c[HIT] + c[STALE] + c[BUILT] + c[UNKEPT] + c[NO_ROOM];
    tracing::info!(
        "persistent runs per frame (VICTORY_BINDLESS_RUNS={}): {:.0} found and holding ({:.0}% of the {:.0} asked for), {:.0} found stale, \
         {:.0} made and kept, {:.0} made for the list only ({:.0} had an entry that is no view of the store, {:.0} one made in a thread's own slot or with a window), {:.0} with no room in the arena, {:.1} dropped for \
         room, {:.1} swept, {:.0} entries looked at in the runs found, {:.0} runs compared with views made again ({:.0} differing), \
         {:.0} delta tables; tables left plain: {:.0} in the host's own slots, {:.0} with constant buffers and no overlay words,          {:.0} longer than {MAX_N}, {:.0} read by index or through windows; the arena holds {held} of {size} slots",
        super::persist::runs_mode(),
        c[HIT] / frames,
        if asked > 0.0 { 100.0 * c[HIT] / asked } else { 0.0 },
        asked / frames,
        c[STALE] / frames,
        c[BUILT] / frames,
        c[UNKEPT] / frames,
        c[MISSING] / frames,
        c[LOCAL] / frames,
        c[NO_ROOM] / frames,
        c[EVICTED] / frames,
        c[SWEPT] / frames,
        c[WALKED] / frames,
        c[COMPARED] / frames,
        c[DIFFERING] / frames,
        c[DELTAS] / frames,
        c[WITHIN] / frames,
        c[NO_WORDS] / frames,
        c[LONG] / frames,
        c[OTHER] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(size: u32) -> Arc<Arena> {
        Arc::new(Arena::new(1000, size))
    }

    fn run(arena: &Arc<Arena>, n: u32) -> Arc<Run<u32>> {
        let at = arena.alloc(n).expect("room");
        Arc::new(Run::new(arena.clone(), at, n, Some(n)))
    }

    #[test]
    fn runs_do_not_overlap_and_lie_inside_the_arena() {
        let a = arena(64);
        let runs: Vec<_> = [6, 6, 1, 20, 31].iter().map(|&n| run(&a, n)).collect();
        let mut taken = [false; 64];
        for r in &runs {
            assert!(r.first() >= 1000 && r.first() + r.n() <= 1064);
            for s in r.first() - 1000..r.first() - 1000 + r.n() {
                assert!(!taken[s as usize], "slot {s} given twice");
                taken[s as usize] = true;
            }
        }
        assert_eq!(a.held(), 64);
        assert!(a.alloc(1).is_none());
    }

    #[test]
    fn a_run_gives_its_slots_back_when_the_last_holder_lets_go_and_not_before() {
        let a = arena(16);
        let first = run(&a, 8);
        let second = run(&a, 8);
        assert!(a.alloc(1).is_none());
        let table = Table::new();
        let key = (1usize, 8u32, 99u64);
        assert!(table.publish(key, &first, 0));
        let at = first.first();
        // The list that read it holds it: the table lets go, the slots stay taken.
        let list = table.find(&key, 1).unwrap();
        drop(first);
        assert!(table.remove_if(&key, &list));
        assert_eq!(a.held(), 16);
        assert!(a.alloc(8).is_none(), "the slots a list may still read were given to another run");
        drop(list);
        assert_eq!(a.held(), 8);
        // Now the same slots (the size's own free list) are the next run's.
        assert_eq!(a.alloc(8), Some(at));
        drop(second);
    }

    #[test]
    fn a_free_block_is_split_for_a_shorter_run_and_the_rest_stays_free() {
        let a = arena(16);
        let big = run(&a, 16);
        let at = big.first();
        drop(big);
        let three = a.alloc(3).unwrap();
        assert_eq!(three, at);
        let rest = a.alloc(13).unwrap();
        assert_eq!(rest, at + 3);
        assert!(a.alloc(1).is_none());
    }

    #[test]
    fn a_run_longer_than_the_most_is_not_given() {
        let a = arena(1024);
        assert!(a.alloc(MAX_N + 1).is_none());
        assert!(a.alloc(0).is_none());
        assert!(a.alloc(MAX_N).is_some());
    }

    #[test]
    fn a_full_arena_evicts_the_oldest_runs_and_a_run_a_list_holds_keeps_its_slots() {
        let a = arena(24);
        let table = Table::new();
        let mut held = Vec::new();
        for i in 0..3u64 {
            let r = run(&a, 8);
            assert!(table.publish((1, 8, i), &r, i));
            if i == 0 {
                // A list reads the oldest.
                held.push(r.clone());
            }
        }
        assert_eq!(table.len(), 3);
        // Room for 8 more only if an unheld run goes: the oldest is held, so the next oldest is the victim.
        let at = table.alloc(&a, 8).expect("room after eviction");
        assert!(held.iter().all(|h| h.first() != at), "a run a list holds was overwritten");
        assert!(table.len() < 3);
    }

    #[test]
    fn nothing_is_given_when_every_run_is_held() {
        let a = arena(16);
        let table = Table::new();
        let held: Vec<_> = (0..2u64)
            .map(|i| {
                let r = run(&a, 8);
                table.publish((1, 8, i), &r, i);
                r
            })
            .collect();
        assert!(table.alloc(&a, 8).is_none());
        drop(held);
    }

    #[test]
    fn a_publication_does_not_replace_a_run_found_there() {
        let a = arena(16);
        let table = Table::new();
        let (x, y) = (run(&a, 4), run(&a, 4));
        assert!(table.publish((1, 4, 7), &x, 0));
        assert!(!table.publish((1, 4, 7), &y, 0));
        assert!(Arc::ptr_eq(&table.find(&(1, 4, 7), 1).unwrap(), &x));
        // (Another heap's, or another length's, is another key.)
        assert!(table.find(&(2, 4, 7), 1).is_none());
        assert!(table.find(&(1, 5, 7), 1).is_none());
        // A stale one that is not the one in the table is not removed.
        assert!(!table.remove_if(&(1, 4, 7), &y));
        assert!(table.remove_if(&(1, 4, 7), &x));
    }

    #[test]
    fn the_sweep_drops_the_runs_nobody_asked_for() {
        let a = arena(32);
        let table = Table::new();
        let (old, young) = (run(&a, 4), run(&a, 4));
        table.publish((1, 4, 1), &old, 0);
        table.publish((1, 4, 2), &young, 0);
        table.find(&(1, 4, 2), 2500);
        assert_eq!(table.sweep(3000, MAX_AGE_MS), 1);
        assert!(table.find(&(1, 4, 1), 3000).is_none());
        assert!(table.find(&(1, 4, 2), 3000).is_some());
    }

    #[test]
    fn a_run_found_alive_is_not_looked_at_again_until_something_died() {
        let a = arena(8);
        let r = run(&a, 4);
        // (Other tests may free entries meanwhile: what is read once is the epoch.)
        let before = deaths();
        r.saw(before);
        assert_eq!(r.seen(), before);
        died();
        let now = deaths();
        assert!(now > r.seen());
        r.saw(now);
        assert_eq!(r.seen(), now);
        // (Never backwards.)
        r.saw(0);
        assert_eq!(r.seen(), now);
    }

    /// What a run of the stress test stands for: the slots it marks live while it exists.
    struct Guard {
        live: Arc<Mutex<[u8; 512]>>,
        at: u32,
        n: u32,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let mut l = locked(&self.live);
            for s in self.at - 1000..self.at - 1000 + self.n {
                l[s as usize] = 0;
            }
        }
    }

    /// Four threads make, find, hold and drop runs; no slot is held by two runs at once and none leaks.
    #[test]
    fn threads_never_share_a_slot_and_the_arena_is_whole_at_the_end() {
        let a = arena(512);
        let table = Arc::new(Table::<Guard>::new());
        let live = Arc::new(Mutex::new([0u8; 512]));
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let (a, table, live) = (a.clone(), table.clone(), live.clone());
                scope.spawn(move || {
                    let mut mine: Vec<Arc<Run<Guard>>> = Vec::new();
                    for i in 0..4000u64 {
                        let n = 1 + ((i * 7 + t) % 12) as u32;
                        let key = (1usize, n, i % 50);
                        let r = match table.find(&key, i) {
                            Some(r) => r,
                            None => match table.alloc(&a, n) {
                                Some(at) => {
                                    {
                                        let mut l = locked(&live);
                                        for s in at - 1000..at - 1000 + n {
                                            assert_eq!(l[s as usize], 0, "slot {s} is held by two runs");
                                            l[s as usize] = 1;
                                        }
                                    }
                                    let guard = Guard { live: live.clone(), at, n };
                                    let r = Arc::new(Run::new(a.clone(), at, n, Some(guard)));
                                    table.publish(key, &r, i);
                                    r
                                }
                                None => continue,
                            },
                        };
                        mine.push(r);
                        if mine.len() > 6 {
                            mine.remove(0);
                        }
                    }
                });
            }
        });
        // Everything the table holds goes; no list holds anything.
        table.sweep(u64::MAX, 0);
        assert_eq!(a.held(), 0, "slots leaked");
        assert!(locked(&live).iter().all(|&s| s == 0));
    }
}

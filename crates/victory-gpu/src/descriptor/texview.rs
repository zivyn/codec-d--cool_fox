//! Texture views made once for all lists and threads (`VICTORY_TEXVIEW_CACHE=1`, off by default; TEXVIEW1).
//!
//! The title's tables name views of textures (shader resource views, unordered access views) and every list that
//! reads a texture makes the host descriptor again: `ListViews::make` and `HostHeap::make_at` end in a
//! `CreateShaderResourceView` / `CreateUnorderedAccessView` into a staging slot, per thread and per recording. Only the
//! views of buffers have a cache across recordings (`VICTORY_VIEW_CACHE`), and the shared store of `VICTORY_BINDLESS`
//! (off) keys by the title's record. The creation call is a few microseconds in the driver (a lock that the eight list
//! translators share with every other creation).
//!
//! Here a view of a texture is a pure function of the texture's host copy and of the description, so it is made ONCE
//! into a slot of a CPU-only heap, and every later ask is `CopyDescriptorsSimple` of that slot into the staging slot
//! (the copy is the memory copy the driver does without the lock; the same call `nullcache` and `cache` use).
//!
//! **What a descriptor stands for (the key).** The host copy's serial ([`crate::resource::HostTexture::serial`]: a
//! host copy made in place of another, by residency or by compaction, has another one; serials are never reused), for
//! an unordered access view also the serials of the colour twin and of the depth plane's twin (0: none), the address of
//! the viewed resource, the first level the texture is shown from (levels on demand), and the title's full description
//! words (what the host makes of them is a function of those and of the copy, which the serial fixes). A texture made
//! again, grown, or shown from another level is another key: the old entry is never found again.
//!
//! **Invalidation.** The entries of a texture go when its host copy is dropped (`HostTexture::drop` -> [`forget`]), so
//! a freed texture does not hold slots; the rest is the LRU: a shard that is full gives up its least recently used
//! entry for a new one. No entry holds a reference to a texture (the cache must not keep the card's memory alive): a
//! descriptor of a freed texture is never copied, because nothing asks for its serial.
//!
//! **Threads.** [`SHARDS`] shards by the copy's serial, each a `Mutex` held for the lookup and for the copy out of its
//! slot (so no thread can reuse the slot under a copy), and never for a creation: a miss takes a free slot (or evicts the
//! least recently used) under the lock, creates the view into it OUTSIDE the lock, copies it to its place, and only
//! then publishes it (nobody else can read or reuse a slot between the two: it is in neither the map nor the free list).
//! A try-lock that failed is counted. The store ([`Store`]) knows nothing of the GPU: its tests drive it with plain
//! memory standing for the heap.
//!
//! The counters run on or off (the line `texture views per second`, with the frame statistics): asked, created
//! through the driver and the time they took, copied from the cache (the creates saved), evicted, dropped with their
//! texture, entries, waits for a shard.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};

use crate::host::host;
use windows::Win32::Graphics::Direct3D12::*;

/// Shards of the store (a power of two).
const SHARDS: usize = 64;
/// Entries the cache holds when `VICTORY_TEXVIEW_CACHE_ENTRIES` does not say (a multiple of [`SHARDS`]).
const DEFAULT_ENTRIES: usize = 16_384;

/// Whether texture views are cached (`VICTORY_TEXVIEW_CACHE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXVIEW_CACHE").is_some_and(|v| v == "1"))
}

/// The entries the cache holds (`VICTORY_TEXVIEW_CACHE_ENTRIES`, 1,024 to 262,144, rounded down to a multiple of 64).
fn entries() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let asked = std::env::var("VICTORY_TEXVIEW_CACHE_ENTRIES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_ENTRIES);
        asked.clamp(1024, 262_144) / SHARDS * SHARDS
    })
}

/// What kind of view a key is of.
pub(crate) const SRV: u8 = 0;
pub(crate) const UAV: u8 = 1;

/// What a cached descriptor stands for (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    hash: u64,
    kind: u8,
    /// The title's description is given (`desc` holds its words), or the view is of the whole texture.
    has_desc: bool,
    /// Serials of the host copy, of the colour twin, of the depth plane's twin (0: none).
    serials: [u64; 3],
    /// The viewed resource's address (the texture, a twin or a plane): serials make it unique, this is the belt.
    resource: usize,
    /// The first level shown, `u32::MAX`: not a texture made level by level.
    first: u32,
    desc: [u32; 10],
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// Mixes the words of a key into 64 bits (multiply-and-rotate, as FxHash does: the keys are not chosen by an attacker).
fn mix(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0u64;
    for w in words {
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 29)
}

impl Key {
    pub(crate) fn new(
        kind: u8,
        serials: [u64; 3],
        resource: usize,
        first: u32,
        desc: Option<&[u32; 10]>,
    ) -> Key {
        let words = desc.copied().unwrap_or([0; 10]);
        let mut key = Key {
            hash: 0,
            kind,
            has_desc: desc.is_some(),
            serials,
            resource,
            first,
            desc: words,
        };
        key.hash = mix([
            u64::from(kind) | u64::from(key.has_desc) << 8 | u64::from(first) << 32,
            serials[0],
            serials[1],
            serials[2],
            resource as u64,
        ]
        .into_iter()
        .chain(
            words
                .chunks(2)
                .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32),
        ));
        key
    }

    /// The host copy's serial: the shard and the texture the entry goes with.
    fn serial(&self) -> u64 {
        self.serials[0]
    }
}

/// The hasher of a map whose keys carry their hash.
#[derive(Default)]
struct Carried(u64);

impl Hasher for Carried {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, n: u64) {
        // (A key's own hash is mixed already; a serial is not, and its top bits must not all be the same.)
        self.0 = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Carried>>;

#[derive(Clone, Copy)]
struct Entry {
    slot: u32,
    /// Which resource the descriptor views: 0 the host copy, 1 its colour twin, 2 the depth plane's twin.
    which: u8,
    used: u64,
}

#[derive(Default)]
struct Shard {
    map: Map<Key, Entry>,
    free: Vec<u32>,
    /// Entries by the serial of their host copy, so the end of a texture that has none costs one lookup.
    serials: Map<u64, u32>,
    clock: u64,
}

impl Shard {
    fn add(&mut self, key: Key, entry: Entry) {
        *self.serials.entry(key.serial()).or_insert(0) += 1;
        self.map.insert(key, entry);
    }

    fn remove(&mut self, key: &Key) -> Option<Entry> {
        let entry = self.map.remove(key)?;
        if let Some(n) = self.serials.get_mut(&key.serial()) {
            *n -= 1;
            if *n == 0 {
                self.serials.remove(&key.serial());
            }
        }
        Some(entry)
    }
}

/// The counters (all the cache's, per second: [`line`] swaps them out).
pub(crate) static ASKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HITS: AtomicU64 = AtomicU64::new(0);
static CREATED: AtomicU64 = AtomicU64::new(0);
static CREATE_NS: AtomicU64 = AtomicU64::new(0);
static COPY_NS: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);
static CONTENDED: AtomicU64 = AtomicU64::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);

/// A creation call timed (on or off): `begin` before it, `created` after.
pub(crate) fn begin() -> std::time::Instant {
    std::time::Instant::now()
}

/// The creation call that began at `since` is done.
pub(crate) fn created(since: std::time::Instant) {
    CREATED.fetch_add(1, Relaxed);
    CREATE_NS.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
}

/// What [`Store::probe`] found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Found {
    /// The entry's view was copied out; which resource it views.
    Hit(u8),
    /// None; this slot is the key's to make (and publish or give back).
    Miss(u32),
    /// None and no slot to make it in: every slot of the shard is being made. Make the view as without the cache.
    Full,
}

/// The map of keys to slots, with the free slots and the LRU. Knows nothing of descriptors: the slot is a number.
pub(crate) struct Store {
    shards: Box<[Mutex<Shard>]>,
}

impl Store {
    /// A store of `entries` slots (a multiple of [`SHARDS`]), numbered from 0.
    pub(crate) fn new(entries: usize) -> Store {
        let per = (entries / SHARDS).max(1);
        let shards = (0..SHARDS)
            .map(|s| {
                Mutex::new(Shard {
                    free: ((s * per) as u32..((s + 1) * per) as u32).rev().collect(),
                    ..Shard::default()
                })
            })
            .collect();
        Store { shards }
    }

    fn shard_of(serial: u64) -> usize {
        (serial.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % SHARDS
    }

    fn lock(&self, shard: usize) -> MutexGuard<'_, Shard> {
        match self.shards[shard].try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                CONTENDED.fetch_add(1, Relaxed);
                self.shards[shard].lock().unwrap_or_else(|e| e.into_inner())
            }
        }
    }

    /// Looks the key up. If it is there, runs `copy(slot)` (under the shard's lock: the slot cannot be reused meanwhile)
    /// and says [`Found::Hit`]. If not, takes a slot for it (a free one, or the least recently used entry's) and says
    /// [`Found::Miss`]: the caller makes the view into that slot, then [`Store::publish`]es it or [`Store::give_back`]s the slot.
    pub(crate) fn probe(&self, key: &Key, copy: impl FnOnce(u32)) -> Found {
        let mut shard = self.lock(Self::shard_of(key.serial()));
        shard.clock += 1;
        let now = shard.clock;
        if let Some(entry) = shard.map.get_mut(key) {
            entry.used = now;
            let (slot, which) = (entry.slot, entry.which);
            copy(slot);
            return Found::Hit(which);
        }
        if let Some(slot) = shard.free.pop() {
            return Found::Miss(slot);
        }
        let oldest = shard
            .map
            .iter()
            .min_by_key(|(_, e)| e.used)
            .map(|(k, _)| *k);
        let Some(oldest) = oldest else {
            return Found::Full;
        };
        let entry = shard.remove(&oldest).map(|e| e.slot);
        EVICTED.fetch_add(1, Relaxed);
        ENTRIES.fetch_sub(1, Relaxed);
        entry.map_or(Found::Full, Found::Miss)
    }

    /// The view of `key` is in `slot` (a slot [`Store::probe`] gave): from now on it is found. If another thread
    /// published the key first, the slot goes back and this says false.
    pub(crate) fn publish(&self, key: Key, slot: u32, which: u8) -> bool {
        let mut shard = self.lock(Self::shard_of(key.serial()));
        if shard.map.contains_key(&key) {
            shard.free.push(slot);
            return false;
        }
        shard.clock += 1;
        let used = shard.clock;
        shard.add(key, Entry { slot, which, used });
        ENTRIES.fetch_add(1, Relaxed);
        true
    }

    /// A slot [`Store::probe`] gave is not used after all.
    pub(crate) fn give_back(&self, key: &Key, slot: u32) {
        self.lock(Self::shard_of(key.serial())).free.push(slot);
    }

    /// The host copy of serial `serial` is gone: its entries are too. How many.
    pub(crate) fn forget(&self, serial: u64) -> usize {
        let mut shard = self.lock(Self::shard_of(serial));
        if !shard.serials.contains_key(&serial) {
            return 0;
        }
        let keys: Vec<Key> = shard
            .map
            .keys()
            .filter(|k| k.serial() == serial)
            .copied()
            .collect();
        for key in &keys {
            if let Some(entry) = shard.remove(key) {
                shard.free.push(entry.slot);
            }
        }
        ENTRIES.fetch_sub(keys.len() as u64, Relaxed);
        INVALIDATED.fetch_add(keys.len() as u64, Relaxed);
        keys.len()
    }

    /// How many entries the store holds (tests).
    #[cfg(test)]
    fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).map.len())
            .sum()
    }
}

/// A host copy of serial `serial` was dropped.
pub(crate) fn forget(serial: u64) {
    if let Some(Some(cache)) = CACHE.get() {
        cache.store.forget(serial);
    }
}

/// The cache: the store and the CPU-only heap its slots are in.
struct Cache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    store: Store,
}

static CACHE: OnceLock<Option<Cache>> = OnceLock::new();

fn cache() -> Option<&'static Cache> {
    CACHE
        .get_or_init(|| {
            let host = host()?;
            let n = entries();
            // SAFETY: plain heap creation (CPU only, the kind the staging slots are); the handle is of the heap just made.
            unsafe {
                let heap: ID3D12DescriptorHeap = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: n as u32,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        NodeMask: 0,
                    })
                    .inspect_err(
                        |e| tracing::warn!(error = %e, "no heap for the cache of texture views"),
                    )
                    .ok()?;
                let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                let step = host
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                Some(Cache {
                    _heap: heap,
                    start,
                    step,
                    store: Store::new(n),
                })
            }
        })
        .as_ref()
}

impl Cache {
    fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step,
        }
    }
}

/// Where a view of a texture stands with the cache.
pub(crate) enum Probe {
    /// The cache is off, or has nothing to say: make the view as always.
    Off,
    /// The view is in `at` already (copied from the cache); it is of this resource (0 the copy, 1 its colour twin, 2 the plane's).
    Hit(u8),
    /// Not cached: create the view into [`Miss::handle`], then [`Miss::finish`].
    Miss(Miss),
}

/// A slot of the cache to make a view in.
pub(crate) struct Miss {
    cache: &'static Cache,
    key: Key,
    slot: u32,
    done: bool,
}

impl Miss {
    /// The CPU descriptor to create the view into.
    pub(crate) fn handle(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.cache.at(self.slot)
    }

    /// The view is made into [`Miss::handle`] (of resource `which`): copies it to `at` and keeps it in the cache.
    pub(crate) fn finish(mut self, at: D3D12_CPU_DESCRIPTOR_HANDLE, which: u8) {
        if let Some(host) = host() {
            let since = std::time::Instant::now();
            // SAFETY: the slot is ours until it is published (in no map and no free list); `at` is a staging slot of ours.
            unsafe {
                host.device.CopyDescriptorsSimple(
                    1,
                    at,
                    self.handle(),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                )
            };
            COPY_NS.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
        }
        self.done = true;
        self.cache.store.publish(self.key, self.slot, which);
    }
}

impl Drop for Miss {
    fn drop(&mut self) {
        if !self.done {
            self.cache.store.give_back(&self.key, self.slot);
        }
    }
}

/// Asks the cache for the view `key` at `at`: copied there on a hit, a slot to make it in on a miss. `kind` counts the ask.
pub(crate) fn probe(key: &Key, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Probe {
    let (Some(cache), Some(host)) = (cache(), host()) else {
        return Probe::Off;
    };
    let since = std::time::Instant::now();
    let found = cache.store.probe(key, |slot| {
        // SAFETY: the slot is made (it is in the map) and the shard's lock is held; `at` is a staging slot of ours.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1,
                at,
                cache.at(slot),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        };
    });
    match found {
        Found::Hit(which) => {
            HITS.fetch_add(1, Relaxed);
            COPY_NS.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
            Probe::Hit(which)
        }
        Found::Miss(slot) => Probe::Miss(Miss {
            cache,
            key: *key,
            slot,
            done: false,
        }),
        Found::Full => Probe::Off,
    }
}

/// Counts an ask for a view of `kind` ([`SRV`] or [`UAV`]), on or off.
pub(crate) fn asked(kind: u8) {
    ASKED[usize::from(kind)].fetch_add(1, Relaxed);
}

/// The line of the second's counts (the frame statistics call it), when there were any.
pub(crate) fn line() {
    let [
        srv,
        uav,
        hits,
        made,
        create_ns,
        copy_ns,
        evicted,
        dropped,
        waits,
    ] = [
        &ASKED[0],
        &ASKED[1],
        &HITS,
        &CREATED,
        &CREATE_NS,
        &COPY_NS,
        &EVICTED,
        &INVALIDATED,
        &CONTENDED,
    ]
    .map(|c| c.swap(0, Relaxed));
    if srv + uav == 0 {
        return;
    }
    tracing::info!(
        "texture views per second (VICTORY_TEXVIEW_CACHE={}): {srv} shader + {uav} unordered access asked, {made} created through the driver in {:.1} ms, {hits} copied from the cache (creates saved) in {:.1} ms, {evicted} entries evicted, {dropped} dropped with their texture, {} entries held, {waits} waits for a shard",
        u8::from(on()),
        create_ns as f64 / 1e6,
        copy_ns as f64 / 1e6,
        ENTRIES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn key(serial: u64, first: u32, word: u32) -> Key {
        let mut desc = [0u32; 10];
        desc[2] = word;
        Key::new(
            SRV,
            [serial, 0, 0],
            0x1000 + serial as usize,
            first,
            Some(&desc),
        )
    }

    /// Plain memory standing for the heap's slots: what a creation writes and a copy reads.
    struct Heap(Vec<AtomicU32>);

    impl Heap {
        fn new(n: usize) -> Heap {
            Heap((0..n).map(|_| AtomicU32::new(0)).collect())
        }
    }

    /// Looks `key` up as the descriptor code does: returns what was copied out (the "descriptor": a number the key
    /// made), making and publishing it on a miss.
    fn get(store: &Store, heap: &Heap, key: &Key, value: u32) -> (u32, bool) {
        let mut out = None;
        match store.probe(key, |slot| out = Some(heap.0[slot as usize].load(Relaxed))) {
            Found::Hit(_) => (out.unwrap(), true),
            Found::Miss(slot) => {
                heap.0[slot as usize].store(value, Relaxed);
                store.publish(*key, slot, 0);
                (value, false)
            }
            Found::Full => (value, false),
        }
    }

    #[test]
    fn a_key_is_the_copy_the_level_and_every_word_of_the_description() {
        let a = key(5, u32::MAX, 7);
        assert_eq!(a, key(5, u32::MAX, 7));
        assert_ne!(a, key(6, u32::MAX, 7), "another host copy of the texture");
        assert_ne!(a, key(5, 3, 7), "another first level");
        assert_ne!(a, key(5, u32::MAX, 8), "another word of the description");
        let mut desc = [0u32; 10];
        desc[2] = 7;
        assert_ne!(
            a,
            Key::new(SRV, [5, 0, 0], 0x1005, u32::MAX, None),
            "no description is not a zero one"
        );
        assert_ne!(
            a,
            Key::new(UAV, [5, 0, 0], 0x1005, u32::MAX, Some(&desc)),
            "a shader view is not an unordered one"
        );
        assert_ne!(
            a,
            Key::new(SRV, [5, 9, 0], 0x1005, u32::MAX, Some(&desc)),
            "another twin"
        );
        assert_ne!(
            a,
            Key::new(SRV, [5, 0, 0], 0x2005, u32::MAX, Some(&desc)),
            "another resource"
        );
        let b = Key::new(SRV, [5, 0, 0], 0x1005, u32::MAX, Some(&desc));
        assert_eq!(a, b);
        assert_eq!(a.hash, b.hash);
        assert_ne!(a.hash, key(6, u32::MAX, 7).hash);
    }

    #[test]
    fn a_view_is_made_once_and_found_after() {
        let store = Store::new(SHARDS * 4);
        let heap = Heap::new(SHARDS * 4);
        let k = key(1, u32::MAX, 1);
        assert_eq!(get(&store, &heap, &k, 111), (111, false));
        assert_eq!(
            get(&store, &heap, &k, 222),
            (111, true),
            "the second ask copies what the first made"
        );
        assert_eq!(
            get(&store, &heap, &key(1, u32::MAX, 2), 333),
            (333, false),
            "another description is another view"
        );
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn a_texture_made_again_does_not_find_the_old_one() {
        let store = Store::new(SHARDS * 16);
        let heap = Heap::new(SHARDS * 16);
        // The title's texture 40 had the host copy of serial 7; residency or compaction made it again as serial 8.
        assert_eq!(get(&store, &heap, &key(7, u32::MAX, 1), 70), (70, false));
        assert_eq!(get(&store, &heap, &key(8, u32::MAX, 1), 80), (80, false));
        assert_eq!(get(&store, &heap, &key(7, u32::MAX, 1), 0), (70, true));
        // The old copy is dropped: its entries go, the new one's stay.
        let before = INVALIDATED.load(Relaxed);
        assert_eq!(store.forget(7), 1);
        assert!(INVALIDATED.load(Relaxed) > before);
        assert_eq!(store.len(), 1);
        assert_eq!(get(&store, &heap, &key(8, u32::MAX, 1), 0), (80, true));
        assert_eq!(
            get(&store, &heap, &key(7, u32::MAX, 1), 71),
            (71, false),
            "made again after it went"
        );
        assert_eq!(
            store.forget(99),
            0,
            "a texture that never had a view costs nothing"
        );
        // A texture with several views loses them all, and a level shown from is another entry of the same texture.
        for word in 0..5 {
            get(&store, &heap, &key(9, u32::MAX, word), word);
        }
        get(&store, &heap, &key(9, 2, 0), 0);
        assert_eq!(store.forget(9), 6);
    }

    #[test]
    fn the_cache_never_holds_more_than_its_slots_and_gives_up_the_least_recently_used() {
        // 64 shards of one slot each would hold one entry per shard: use serials that share a shard.
        let store = Store::new(SHARDS * 3);
        let heap = Heap::new(SHARDS * 3);
        let shard = Store::shard_of(1);
        // Three keys of three textures of the same shard fill it.
        let serials: Vec<u64> = (1..)
            .filter(|s| Store::shard_of(*s) == shard)
            .take(5)
            .collect();
        let k = |i: usize| key(serials[i], u32::MAX, 0);
        for i in 0..3 {
            assert!(!get(&store, &heap, &k(i), 10 + i as u32).1);
        }
        // 0 is used again: 1 is now the oldest.
        assert!(get(&store, &heap, &k(0), 0).1);
        let evicted = EVICTED.load(Relaxed);
        assert!(!get(&store, &heap, &k(3), 13).1);
        assert!(EVICTED.load(Relaxed) > evicted);
        assert!(get(&store, &heap, &k(0), 0).1, "the one used last stays");
        assert!(get(&store, &heap, &k(2), 0).1);
        assert!(get(&store, &heap, &k(3), 0).1);
        assert!(
            !get(&store, &heap, &k(1), 11).1,
            "the least recently used went"
        );
        // However many are asked, a shard holds its three and no slot is given twice.
        for s in 0..200u64 {
            get(&store, &heap, &key(serials[4], s as u32, 0), s as u32);
        }
        let shard_entries = store.shards[shard].lock().unwrap().map.len();
        assert_eq!(shard_entries, 3);
        let mut slots: Vec<u32> = store.shards[shard]
            .lock()
            .unwrap()
            .map
            .values()
            .map(|e| e.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), 3);
        assert!(store.len() <= SHARDS * 3);
    }

    #[test]
    fn a_slot_given_back_or_lost_to_a_race_is_not_leaked() {
        let store = Store::new(SHARDS);
        let k = key(3, u32::MAX, 1);
        // One slot a shard. A miss takes it; a second ask of another key finds no slot and no entry to evict.
        let Found::Miss(slot) = store.probe(&k, |_| {}) else {
            panic!("a free slot")
        };
        let same_shard = (1..)
            .find(|s| *s != 3 && Store::shard_of(*s) == Store::shard_of(3))
            .unwrap();
        assert_eq!(
            store.probe(&key(same_shard, u32::MAX, 2), |_| {}),
            Found::Full
        );
        // The creator gives it back: the next ask has it.
        store.give_back(&k, slot);
        assert!(matches!(store.probe(&k, |_| {}), Found::Miss(s) if s == slot));
        // Two threads made the same key: the second publish loses and returns its slot.
        let store = Store::new(SHARDS * 2);
        let Found::Miss(a) = store.probe(&k, |_| {}) else {
            panic!()
        };
        let Found::Miss(b) = store.probe(&k, |_| {}) else {
            panic!()
        };
        assert_ne!(a, b);
        assert!(store.publish(k, a, 0));
        assert!(!store.publish(k, b, 0));
        assert_eq!(store.len(), 1);
        let Found::Miss(c) = store.probe(&key(3, 5, 1), |_| {}) else {
            panic!("the loser's slot is free again")
        };
        assert_eq!(c, b);
    }

    /// Eight threads asking, making, evicting and dropping textures at once: a hit always copies what its own key made
    /// (no slot is read while another key is written into it), no slot is in two entries, the bound holds.
    #[test]
    fn eight_threads_never_read_another_keys_slot() {
        const THREADS: usize = 8;
        const SLOTS: usize = SHARDS * 4;
        let store = std::sync::Arc::new(Store::new(SLOTS));
        let heap = std::sync::Arc::new(Heap::new(SLOTS));
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let (store, heap) = (store.clone(), heap.clone());
                std::thread::spawn(move || {
                    let mut seed = 0x1234_5678_9abc_def0u64
                        ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut next = move || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed
                    };
                    let (mut hits, mut misses) = (0u32, 0u32);
                    for _ in 0..40_000 {
                        let r = next();
                        // 600 textures, 3 views each: more than the 256 slots, so entries are evicted all the time.
                        let serial = 1 + r % 600;
                        let word = ((r >> 20) % 3) as u32;
                        let k = key(serial, u32::MAX, word);
                        // The "descriptor" a key makes: a number only that key makes.
                        let value = (serial as u32) << 4 | word;
                        let mut seen = None;
                        match store
                            .probe(&k, |slot| seen = Some(heap.0[slot as usize].load(Relaxed)))
                        {
                            Found::Hit(_) => {
                                hits += 1;
                                assert_eq!(
                                    seen,
                                    Some(value),
                                    "a hit copied another key's descriptor"
                                );
                            }
                            Found::Miss(slot) => {
                                misses += 1;
                                heap.0[slot as usize].store(value, Relaxed);
                                store.publish(k, slot, 0);
                            }
                            Found::Full => {}
                        }
                        if r % 97 == 0 {
                            // A texture ended (made again under another serial in the title).
                            store.forget(1 + (r >> 8) % 600);
                        }
                    }
                    (hits, misses)
                })
            })
            .collect();
        let (mut hits, mut misses) = (0, 0);
        for h in handles {
            let (a, b) = h.join().unwrap();
            hits += a;
            misses += b;
        }
        assert!(hits > 1000 && misses > 1000, "{hits} hits, {misses} misses");
        assert!(store.len() <= SLOTS);
        let mut slots = Vec::new();
        for s in store.shards.iter() {
            let shard = s.lock().unwrap();
            slots.extend(shard.map.values().map(|e| e.slot));
            let ours = shard.map.len() + shard.free.len();
            assert_eq!(
                ours,
                SLOTS / SHARDS,
                "a slot is lost or given twice in a shard"
            );
        }
        slots.sort_unstable();
        let n = slots.len();
        slots.dedup();
        assert_eq!(slots.len(), n, "a slot is in two entries");
    }

    /// With a device: the descriptor a hit copies is the one a creation call into the slot makes. (WARP in CI.)
    #[test]
    fn a_cached_view_is_the_descriptor_made_directly() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = host() else { return };
        let Some(_) = cache() else { return };
        let mut texture: Option<ID3D12Resource> = None;
        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 2,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        // SAFETY: plain resource creation.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            )
        };
        let Some(texture) = made.ok().and(texture) else {
            return;
        };
        // Three CPU slots to compare in: direct, from a miss, from a hit.
        // SAFETY: plain heap creation.
        let Ok(scratch) = (unsafe {
            host.device
                .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 3,
                    ..Default::default()
                })
        }) else {
            return;
        };
        // SAFETY: plain queries.
        let (start, step) = unsafe {
            (
                scratch.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
            )
        };
        let slot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * step,
        };
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 2,
                    ..Default::default()
                },
            },
        };
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        // A serial no host copy has (the cache is shared with the others tests of the process).
        let k = Key::new(
            SRV,
            [u64::MAX - 5, 0, 0],
            0xdead_0000,
            u32::MAX,
            Some(&[0; 10]),
        );
        // SAFETY: a live texture and a CPU slot.
        unsafe {
            host.device
                .CreateShaderResourceView(&texture, Some(&view), slot(0))
        };
        match probe(&k, slot(1)) {
            Probe::Miss(miss) => {
                // SAFETY: as above, into the cache's slot.
                unsafe {
                    host.device
                        .CreateShaderResourceView(&texture, Some(&view), miss.handle())
                };
                miss.finish(slot(1), 0);
            }
            _ => return,
        }
        assert_eq!(
            bytes(slot(0)),
            bytes(slot(1)),
            "the miss copies what it made"
        );
        assert!(matches!(probe(&k, slot(2)), Probe::Hit(0)));
        assert_eq!(
            bytes(slot(0)),
            bytes(slot(2)),
            "the hit copies the same descriptor"
        );
        forget(u64::MAX - 5);
        assert!(
            matches!(probe(&k, slot(2)), Probe::Miss(_)),
            "gone with its texture"
        );
    }
}

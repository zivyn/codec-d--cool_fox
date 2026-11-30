//! A ring of persistent constant buffer descriptors for the delta tables of calls served from runs (`VICTORY_BINDLESS_CBV`;
//! BIND4, stage S4b).
//!
//! `VICTORY_BINDLESS_RUNS=3|4` (BIND2) takes the constant buffers out of a table's persistent run: the call's constant buffers
//! are a **delta table**, made in dynamic slots of the list, one entry at a time (`draw/runs.rs` `run_delta`): a slice of the
//! list's scratch memory, a deferred fill of it, a `CreateConstantBufferView` and the raw twin's `CreateShaderResourceView`
//! each copied from the thread's staging heap into the slot, the slot's stride word and the hold on the buffer it shows. That
//! is four driver calls and two locks for each constant buffer of each call, and the dynamic slots are first-fit under one
//! mutex.
//!
//! Here the delta table of a call is a **call slot of a ring**. A call slot is `d` consecutive slots of a block of the host
//! heap set aside for it (the ring's region) whose descriptors were made once, for good, over `d` consecutive slices of a
//! persistent upload buffer, one slice for each constant buffer of the call, each the size (a multiple of 256, as the
//! descriptor's) of the buffer it stands for. A call takes a call slot of the **class** of its sizes (the list of the
//! constant buffers' sizes, in the order of the entries), has its constant bytes filled into the slices at the list's
//! submission (`HostList::defer_fill`, in the order of the list's steps, as the scratch fills were), and puts the slot's first
//! index in the delta word: no descriptor is made, copied or kept, and no dynamic slot is taken. The translated shader is the
//! overlay's, unchanged (`delta + popcount(mask & below)`): the call slot is consecutive in rank order.
//!
//! What keeps a call slot safe:
//! - **Owned by one list until it is reset** (`Deferred::ring`, cleared where the list's scratch chunks go back to the pool:
//!   `HostList::reset`, after every submission of the list ran and nothing reads its memory). The bytes of a slice are written
//!   by the fills of the list's submissions and read by the card for them; a list the title runs again without a reset writes
//!   and reads its own slots again. A slot goes back to its class's free list only when the lease drops.
//! - **Persistent descriptors never change**: a call slot's descriptors are made when the class grows and never rewritten, so
//!   no list in the air can read a slot being rewritten; the buffer they show is held by the descriptors' own hold and by the
//!   class for the life of the process.
//! - **Bounded**: the region's slots (a quarter of the heap's dynamic slots, at most [`REGION_MOST`]) and the upload bytes
//!   ([`Pool`]'s limit, `VICTORY_CBV_RING_MB`, 96 by default). A class that cannot grow, or a call that has no class (a
//!   constant buffer over 64 KiB, more than 32 entries, an entry that is no constant buffer of title memory, a list with placed
//!   copies), is served by the delta table made as before.
//!
//! The pool is generic over how a class grows (a closure), so its rules are tested without a device.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard};

/// The most slots of the region.
pub(crate) const REGION_MOST: u32 = 1 << 16;
/// The largest constant buffer a call slot holds (what a shader can index, and what the descriptor covers).
pub(crate) const LARGEST: u32 = 64 << 10;
/// The most bytes of the slices of one call slot.
pub(crate) const MAX_STRIDE: u32 = 256 << 10;
/// The most entries of a delta table (a mask dword).
pub(crate) const MAX_ENTRIES: usize = 32;
/// A class grows by at least this many call slots, and at least this many bytes (a buffer of the driver's smallest block).
const GROW_SLOTS: u32 = 4;
const GROW_BYTES: u32 = 64 << 10;
/// A class grows by at most this many bytes at a time.
const GROW_MOST: u32 = 4 << 20;
/// Shards of the table of classes (a power of two).
const SHARDS: usize = 16;

/// Since the last frame line: calls served from a free call slot, from one made when the class grew, calls left to the delta
/// table made as before by why (an entry that is not a constant buffer of title memory, a list with placed copies, sizes no
/// class holds, no room), the constant bytes the ring's fills copy, the nanoseconds of list-thread time in delta tables of
/// either kind, and the delta tables made as before (for the share of them).
pub(crate) static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(crate) const FREE: usize = 0;
pub(crate) const GROWN: usize = 1;
pub(crate) const NOT_CONSTANT: usize = 2;
pub(crate) const PLACED: usize = 3;
pub(crate) const BIG: usize = 4;
pub(crate) const NO_ROOM: usize = 5;
pub(crate) const BYTES: usize = 6;
pub(crate) const NS: usize = 7;
pub(crate) const PLAIN: usize = 8;
/// Call slots made (not calls), and the slices' bytes made.
pub(crate) const SLOTS_MADE: usize = 9;
pub(crate) const BYTES_MADE: usize = 10;
pub(crate) const NO_REGION: usize = 11;

/// Call slots leased now, and the classes made.
static HELD: AtomicU64 = AtomicU64::new(0);
static CLASSES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// Whether delta tables are served from the ring (`VICTORY_BINDLESS_CBV=1`; needs `VICTORY_BINDLESS_RUNS` 3 or 4, where the
/// delta tables are made).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_ON.with(std::cell::Cell::get) {
        return forced;
    }
    crate::ab::live_flag!("VICTORY_BINDLESS_CBV")
}

#[cfg(test)]
thread_local! {
    /// What [`on`] says on this thread (a test's own).
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The upload bytes the ring may hold, from `VICTORY_CBV_RING_MB` (96 by default).
pub(crate) fn limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_CBV_RING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(96)
            << 20
    })
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The size a descriptor covers for a constant buffer of `size` bytes (a multiple of 256); `None` for one a call slot does not
/// hold: empty, or over [`LARGEST`].
pub(crate) fn rounded(size: u32) -> Option<u32> {
    (size > 0 && size <= LARGEST).then(|| size.next_multiple_of(256))
}

/// What a class stands for: the sizes of the constant buffers of a call, in the order of its entries, and where each one's
/// slice lies in a call slot.
pub(crate) struct Layout {
    pub sizes: Box<[u32]>,
    pub offsets: Box<[u32]>,
    pub stride: u32,
}

impl Layout {
    /// The layout of a call whose constant buffers are `sizes` (as [`rounded`] gives them); `None` for none, too many or too
    /// big a call.
    fn new(sizes: &[u32]) -> Option<Layout> {
        if sizes.is_empty() || sizes.len() > MAX_ENTRIES {
            return None;
        }
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut at = 0u32;
        for &s in sizes {
            offsets.push(at);
            at = at.checked_add(s)?;
        }
        (at <= MAX_STRIDE).then(|| Layout {
            sizes: sizes.into(),
            offsets: offsets.into(),
            stride: at,
        })
    }
}

/// A call slot: the heap index of its first descriptor and the address of its first byte (upload memory, mapped for good).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub first: u32,
    pub data: usize,
}

struct Inner {
    /// The call slots nobody holds.
    free: Vec<Slot>,
    /// The call slots the class has made.
    made: u32,
}

/// The call slots of one list of sizes.
pub(crate) struct Class {
    layout: Layout,
    inner: Mutex<Inner>,
}

/// A call slot taken for a list: its slice of the call's `rank`th constant buffer is [`Lease::dst`], and the delta word is
/// [`Lease::first`]. Back in its class's free list when dropped.
pub(crate) struct Lease {
    class: Arc<Class>,
    slot: Slot,
}

impl Lease {
    /// The heap index of the call slot's first descriptor.
    pub(crate) fn first(&self) -> u32 {
        self.slot.first
    }

    /// Where the bytes of the call's `rank`th constant buffer go (`sizes[rank]` of them, at most).
    pub(crate) fn dst(&self, rank: usize) -> *mut u8 {
        (self.slot.data + self.class.layout.offsets[rank] as usize) as *mut u8
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        locked(&self.class.inner).free.push(self.slot);
        HELD.fetch_sub(1, Relaxed);
    }
}

/// Why a call has no call slot.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// A size no class holds (empty, over [`LARGEST`], too many entries, too many bytes).
    Big,
    /// The bytes or the region's slots are used up.
    NoRoom,
}

/// The classes by their sizes, and the bytes of slices they hold.
pub(crate) struct Pool {
    shards: [Mutex<HashMap<Box<[u32]>, Arc<Class>>>; SHARDS],
    bytes: AtomicU64,
    limit: u64,
}

impl Pool {
    pub(crate) fn new(limit: u64) -> Pool {
        Pool {
            shards: std::array::from_fn(|_| Mutex::new(HashMap::new())),
            bytes: AtomicU64::new(0),
            limit,
        }
    }

    /// The bytes of slices the pool holds.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(Relaxed)
    }

    /// A call slot for a call whose constant buffers are `sizes` bytes (not yet rounded). `grow(layout, n)` makes up to `n` call
    /// slots of the class when it has none free (the caller's descriptors and upload memory); it is called with the class
    /// locked, so one class grows once however many threads ask.
    pub(crate) fn take(
        &self,
        sizes: &[u32],
        grow: impl FnOnce(&Layout, u32) -> Option<Vec<Slot>>,
    ) -> Result<Lease, Refused> {
        let mut key = [0u32; MAX_ENTRIES];
        let key = key.get_mut(..sizes.len()).ok_or(Refused::Big)?;
        for (k, &s) in key.iter_mut().zip(sizes) {
            *k = rounded(s).ok_or(Refused::Big)?;
        }
        let class = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut h);
            let mut shard = locked(&self.shards[h.finish() as usize % SHARDS]);
            match shard.get(&*key) {
                Some(class) => class.clone(),
                None => {
                    let layout = Layout::new(key).ok_or(Refused::Big)?;
                    let class = Arc::new(Class {
                        layout,
                        inner: Mutex::new(Inner {
                            free: Vec::new(),
                            made: 0,
                        }),
                    });
                    shard.insert(Box::from(&*key), class.clone());
                    CLASSES.fetch_add(1, Relaxed);
                    class
                }
            }
        };
        let mut inner = locked(&class.inner);
        if let Some(slot) = inner.free.pop() {
            count(FREE, 1);
            HELD.fetch_add(1, Relaxed);
            drop(inner);
            return Ok(Lease { class, slot });
        }
        let layout = &class.layout;
        let want = (inner.made / 2)
            .max(GROW_SLOTS)
            .max(GROW_BYTES / layout.stride)
            .min((GROW_MOST / layout.stride).max(1));
        let bytes = u64::from(want) * u64::from(layout.stride);
        if self.bytes.fetch_add(bytes, Relaxed) + bytes > self.limit {
            self.bytes.fetch_sub(bytes, Relaxed);
            return Err(Refused::NoRoom);
        }
        let made = grow(layout, want).filter(|slots| !slots.is_empty());
        let Some(mut slots) = made else {
            self.bytes.fetch_sub(bytes, Relaxed);
            return Err(Refused::NoRoom);
        };
        slots.truncate(want as usize);
        let kept = slots.len() as u64 * u64::from(layout.stride);
        self.bytes.fetch_sub(bytes - kept, Relaxed);
        count(SLOTS_MADE, slots.len() as u64);
        count(BYTES_MADE, kept);
        inner.made += slots.len() as u32;
        let slot = slots.pop().ok_or(Refused::NoRoom)?;
        inner.free.extend(slots);
        count(GROWN, 1);
        HELD.fetch_add(1, Relaxed);
        drop(inner);
        Ok(Lease { class, slot })
    }
}

/// The ring of one host view heap: its region of heap slots and the pool.
pub(crate) struct Ring {
    first: u32,
    size: u32,
    /// The first slot of the region never given to a call slot.
    bump: AtomicU32,
    pub(crate) pool: Pool,
}

impl Ring {
    pub(crate) fn new(first: u32, size: u32, limit: u64) -> Ring {
        Ring {
            first,
            size,
            bump: AtomicU32::new(0),
            pool: Pool::new(limit),
        }
    }

    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    pub(crate) fn size(&self) -> u32 {
        self.size
    }

    /// `n` consecutive slots of the region (the first's heap index), for good; `None` when it has fewer left.
    pub(crate) fn take(&self, n: u32) -> Option<u32> {
        let mut at = self.bump.load(Relaxed);
        loop {
            let end = at.checked_add(n)?;
            if end > self.size {
                return None;
            }
            match self.bump.compare_exchange_weak(at, end, Relaxed, Relaxed) {
                Ok(_) => return Some(self.first + at),
                Err(now) => at = now,
            }
        }
    }

    /// The slots of the region given to call slots.
    pub(crate) fn used(&self) -> u32 {
        self.bump.load(Relaxed)
    }
}

/// Makes up to `n` call slots of `layout`: slots of the ring's region, one persistent upload buffer for all of them, and a
/// constant buffer descriptor (and its raw twin) of each slice, once, at the slot it belongs to.
pub(crate) fn grow(
    heap: &super::host::HostHeap,
    ring: &Ring,
    layout: &Layout,
    n: u32,
) -> Option<Vec<Slot>> {
    let d = layout.sizes.len() as u32;
    let mut firsts = Vec::with_capacity(n as usize);
    while firsts.len() < n as usize {
        match ring.take(d) {
            Some(first) => firsts.push(first),
            None => break,
        }
    }
    if firsts.is_empty() {
        count(NO_REGION, 1);
        return None;
    }
    let bytes = u64::from(layout.stride) * firsts.len() as u64;
    let Some((buffer, data)) = crate::host::host().and_then(|host| host.upload_buffer(bytes))
    else {
        tracing::warn!(
            bytes,
            "no upload buffer for a class of the ring of constant buffers (VICTORY_BINDLESS_CBV)"
        );
        return None;
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut slots = Vec::with_capacity(firsts.len());
    for (j, &first) in firsts.iter().enumerate() {
        let at = j as u64 * u64::from(layout.stride);
        for (r, (&size, &offset)) in layout.sizes.iter().zip(&layout.offsets).enumerate() {
            heap.constant_at(
                first + r as u32,
                &buffer,
                gpu + at + u64::from(offset),
                size,
            );
        }
        slots.push(Slot {
            first,
            data: data as usize + at as usize,
        });
    }
    Some(slots)
}

/// With the frame line: what the ring did per frame over `frames`, and what the delta tables of runs cost the list threads.
/// `runs` is what [`super::runs::peek`] says (found, made and kept, made for the list only, left plain, delta tables).
pub(crate) fn line(frames: f64, ring: Option<(u32, u32, u64)>, runs: super::runs::Peek) {
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    if frames <= 0.0 || (c.iter().sum::<f64>() == 0.0 && runs.reused + runs.rebuilt == 0.0) {
        return;
    }
    let (used, size, bytes) = ring.unwrap_or((0, 0, 0));
    let served = (c[FREE] + c[GROWN]) / frames;
    tracing::info!(
        "constant buffer ring per frame (VICTORY_BINDLESS_CBV={}): tables made afresh {:.0} (of {:.0} asked for, {:.0} found already made in a persistent run);          delta tables {:.0}: {served:.0} from the ring ({:.0} of them in a call slot made then), {:.0} made as before ({:.0} with an entry that is no constant buffer of          title memory, {:.0} in a list with placed copies, {:.0} with sizes no class holds, {:.0} with no room, {:.0} with no region);          {:.2} MB of constants written a frame; {:.1} ms a frame on the list threads in delta tables; {:.0} call slots made ({:.1} MB);          held now {} call slots, {} classes, the region {used} of {size} heap slots, {:.1} MB of upload memory",
        u8::from(on()),
        runs.rebuilt / frames,
        (runs.rebuilt + runs.reused) / frames,
        runs.reused / frames,
        runs.deltas / frames,
        c[GROWN] / frames,
        c[PLAIN] / frames,
        c[NOT_CONSTANT] / frames,
        c[PLACED] / frames,
        c[BIG] / frames,
        c[NO_ROOM] / frames,
        c[NO_REGION] / frames,
        c[BYTES] / frames / 1_048_576.0,
        c[NS] / frames / 1_000_000.0,
        c[SLOTS_MADE] / frames,
        c[BYTES_MADE] / 1_048_576.0,
        HELD.load(Relaxed),
        CLASSES.load(Relaxed),
        bytes as f64 / 1_048_576.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A pool whose classes grow by numbering slots out of one counter (no device).
    struct Fake {
        next: AtomicU32,
        grown: AtomicUsize,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                next: AtomicU32::new(1000),
                grown: AtomicUsize::new(0),
            }
        }

        fn grow(&self, layout: &Layout, n: u32) -> Option<Vec<Slot>> {
            self.grown.fetch_add(1, Relaxed);
            let d = layout.sizes.len() as u32;
            Some(
                (0..n)
                    .map(|j| {
                        let first = self.next.fetch_add(d, Relaxed);
                        Slot {
                            first,
                            data: 0x10_0000 + first as usize * 4096 + j as usize,
                        }
                    })
                    .collect(),
            )
        }
    }

    #[test]
    fn a_class_grows_once_and_serves_the_calls_of_its_sizes_from_its_free_slots() {
        let fake = Fake::new();
        let pool = Pool::new(1 << 30);
        let a = pool.take(&[100, 300], |l, n| fake.grow(l, n)).unwrap();
        // The slices are the sizes rounded to 256, in the order of the entries, one after the other.
        assert_eq!(a.class.layout.stride, 256 + 512);
        assert_eq!(a.dst(1) as usize - a.dst(0) as usize, 256);
        let first = a.first();
        // Calls of the same sizes (whatever the bytes within the rounding) take from the same class without growing.
        let b = pool
            .take(&[256, 257], |_, _| panic!("no growth wanted"))
            .unwrap();
        assert_ne!(first, b.first());
        assert_eq!(fake.grown.load(Relaxed), 1);
        // Another list of sizes is another class.
        let c = pool.take(&[100], |l, n| fake.grow(l, n)).unwrap();
        assert_eq!(fake.grown.load(Relaxed), 2);
        assert_ne!(c.first(), first);
    }

    #[test]
    fn a_slot_a_list_holds_is_not_given_to_another_until_it_is_dropped() {
        let fake = Fake::new();
        let pool = Pool::new(1 << 30);
        let mut held = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..40 {
            let lease = pool.take(&[512, 512, 256], |l, n| fake.grow(l, n)).unwrap();
            assert!(
                seen.insert(lease.first()),
                "slot {} given twice",
                lease.first()
            );
            held.push(lease);
        }
        let again = held[7].first();
        drop(held.swap_remove(7));
        let back = pool
            .take(&[512, 512, 256], |_, _| panic!("a slot was free"))
            .unwrap();
        assert_eq!(back.first(), again);
    }

    #[test]
    fn sizes_no_class_holds_are_refused_and_make_no_class() {
        let fake = Fake::new();
        let pool = Pool::new(1 << 30);
        let cases: [&[u32]; 5] = [
            &[],
            &[0],
            &[LARGEST + 1],
            &[LARGEST, LARGEST, LARGEST, LARGEST, LARGEST],
            &[1; 33],
        ];
        for sizes in cases {
            assert_eq!(
                pool.take(sizes, |l, n| fake.grow(l, n)).err(),
                Some(Refused::Big),
                "{sizes:?}"
            );
        }
        assert_eq!(fake.grown.load(Relaxed), 0);
        assert!(pool.take(&[LARGEST], |l, n| fake.grow(l, n)).is_ok());
    }

    #[test]
    fn the_byte_limit_stops_growth_and_a_failed_growth_gives_its_bytes_back() {
        let fake = Fake::new();
        // Room for the first growth of a 1 KiB class (64 slots of 1 KiB: GROW_BYTES) and not for a second class's.
        let pool = Pool::new(100 << 10);
        let a = pool.take(&[1024], |l, n| fake.grow(l, n)).unwrap();
        let used = pool.bytes();
        assert_eq!(used, u64::from(GROW_BYTES));
        assert_eq!(
            pool.take(&[2048], |l, n| fake.grow(l, n)).err(),
            Some(Refused::NoRoom)
        );
        assert_eq!(pool.bytes(), used);
        // A closure that makes none gives back what it was promised.
        let tiny = Pool::new(1 << 30);
        assert_eq!(tiny.take(&[512], |_, _| None).err(), Some(Refused::NoRoom));
        assert_eq!(tiny.bytes(), 0);
        // One that makes fewer than asked keeps the bytes of what it made.
        let some = tiny.take(&[512], |l, _| fake.grow(l, 3)).unwrap();
        assert_eq!(tiny.bytes(), 3 * 512);
        drop((a, some));
    }

    #[test]
    fn the_region_gives_consecutive_slots_for_good_and_runs_out() {
        let ring = Ring::new(500, 10, 0);
        assert_eq!(ring.take(4), Some(500));
        assert_eq!(ring.take(4), Some(504));
        assert_eq!(ring.take(4), None);
        assert_eq!(ring.take(2), Some(508));
        assert_eq!(ring.take(1), None);
        assert_eq!(ring.used(), 10);
    }

    #[test]
    fn threads_never_share_a_call_slot() {
        let fake = Fake::new();
        let pool = Pool::new(1 << 30);
        let live: Mutex<std::collections::HashSet<u32>> =
            Mutex::new(std::collections::HashSet::new());
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let (fake, pool, live) = (&fake, &pool, &live);
                s.spawn(move || {
                    let mut mine = Vec::new();
                    for i in 0..400u32 {
                        let sizes = [256 * (1 + (i + t) % 3), 256];
                        if let Ok(lease) = pool.take(&sizes, |l, n| fake.grow(l, n)) {
                            assert!(
                                locked(live).insert(lease.first()),
                                "slot {} live twice",
                                lease.first()
                            );
                            mine.push(lease);
                        }
                        if mine.len() > 20 {
                            let gone = mine.swap_remove(i as usize % mine.len());
                            assert!(locked(live).remove(&gone.first()));
                        }
                    }
                    for lease in mine {
                        assert!(locked(live).remove(&lease.first()));
                    }
                });
            }
        });
        assert!(locked(&live).is_empty());
    }
}

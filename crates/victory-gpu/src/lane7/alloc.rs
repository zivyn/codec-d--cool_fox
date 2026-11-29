//! A thread cache in front of the process heap, for the threads that prepare and send the frame
//! (`VICTORY_LANE_ALLOC=1`; off by default).
//!
//! The lane's profile is flat and a tenth of it is the heap: `RtlAllocateHeap`, `RtlFreeHeap`, `RtlpLowFragHeap*`
//! and the growth of vectors (PROF1, LANE6 section 1c: 10.3 % of the lane's CPU, 5.3 % of it `RawVec::finish_grow`).
//! The blocks are small (a span, a pair, a closure behind an `Arc`, a list of steps), made and let go of thousands of
//! times a frame by the same thread, and a heap shared by every thread of the process takes a trip through the
//! kernel's structures for each. Here a block under 4 KiB that a thread lets go of waits in a list of that thread's
//! own, and the next block of its size the thread asks for is that one: two loads and a store.
//!
//! What it is, exactly:
//!
//! - **Size classes.** A block of 4,096 bytes or less, with an alignment of 16 or less, is made by the heap in the
//!   size of its class (48 classes: steps of 16 bytes to 256, 32 to 512, 64 to 1,024, 128 to 2,048, 256 to 4,096; the
//!   most a block wastes is an eighth, and under 256 the heap's own 16-byte grain). This is **always** so, on every
//!   thread, switch on or off, so that a block made by any thread may be kept by any other: what is kept is a block
//!   of the class, whose size the class says whatever the layout of the one that lets it go. Anything else (bigger,
//!   or over-aligned) goes to the heap untouched, with its own layout.
//! - **The lists.** Only threads that adopted the cache ([`adopt_this_thread`]: the lane and the helpers it works
//!   with) keep blocks, and only while the cache is on ([`Cached::set_on`]). A block let go of goes to the head of its
//!   class's list in the thread's own table (a word of the block itself says the next one: no memory beside it) while
//!   the list is under its limit (64 blocks, fewer for the big classes: 64 KiB of a class at most). Past it half the
//!   list, a *batch*, goes to the depot of the class (a stack of batches behind a mutex, taken once for 8 to 32
//!   blocks) or, when the depot is full (256 KiB of a class), to the heap.
//! - **Both directions of a flow.** A block made on the lane and dropped on a helper (the `Arc` of a closure given to
//!   a pool) does not stay in the helper's list for ever: the helper's full list goes to the depot, and the lane's
//!   empty one is filled from it, a batch at a time.
//! - **Nothing is lost, nothing is read.** A block in a list is the heap's own block, whole; the heap does not know.
//!   A thread keeps at most about 3 MiB in its lists (48 classes of 64 KiB); a switch turned off flushes the lane's
//!   lists ([`Cached::flush_this_thread`]) and the rest wait for the next time the switch is on. A zeroed block from
//!   a list is zeroed again before it is handed out.
//!
//! No allocation happens in here, no lock but the depot's (held for a few instructions, never across a call of the
//! heap), and the lists are thread-local cells without a destructor, so the cache may be asked for from the
//! allocator itself at any point of a thread's life.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Size classes.
pub(crate) const CLASSES: usize = 48;
/// The biggest block the cache keeps.
pub(crate) const MAX_SMALL: usize = 4096;
/// The alignment of every block of a class (the heap's own on this platform).
const ALIGN: usize = 16;

/// The class a block of `size` bytes is of, and the size the heap makes it in. `None` for a block the cache leaves
/// alone.
pub(crate) const fn class_of(size: usize) -> Option<(usize, usize)> {
    let size = if size == 0 { 1 } else { size };
    let (first, base, step) = if size <= 256 {
        (0, 0, 16)
    } else if size <= 512 {
        (16, 256, 32)
    } else if size <= 1024 {
        (24, 512, 64)
    } else if size <= 2048 {
        (32, 1024, 128)
    } else if size <= MAX_SMALL {
        (40, 2048, 256)
    } else {
        return None;
    };
    let k = (size - base).div_ceil(step);
    Some((first + k - 1, base + k * step))
}

/// The size of the blocks of class `class`.
pub(crate) const fn class_size(class: usize) -> usize {
    if class < 16 {
        16 * (class + 1)
    } else if class < 24 {
        256 + 32 * (class - 15)
    } else if class < 32 {
        512 + 64 * (class - 23)
    } else if class < 40 {
        1024 + 128 * (class - 31)
    } else {
        2048 + 256 * (class - 39)
    }
}

/// How many blocks of the class a thread keeps (at most 64 KiB of them).
const fn limit(class: usize) -> u32 {
    let n = 65536 / class_size(class);
    if n < 8 {
        8
    } else if n > 64 {
        64
    } else {
        n as u32
    }
}

/// How many blocks go to the depot at a time.
const fn batch(class: usize) -> u32 {
    limit(class) / 2
}

/// How many batches of the class the depot keeps (about 256 KiB).
const fn depot_most(class: usize) -> u32 {
    let n = (256 << 10) / (batch(class) as usize * class_size(class));
    if n < 2 { 2 } else { n as u32 }
}

/// What a thread has done with its lists since it adopted the cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    /// Blocks handed out from the thread's own list.
    pub hits: u64,
    /// Blocks handed out from a batch of the depot.
    pub pulled: u64,
    /// Blocks asked for that no list had (made by the heap).
    pub misses: u64,
    /// Blocks let go of into the thread's own list.
    pub kept: u64,
    /// Batches given to the depot.
    pub pushed: u64,
    /// Blocks given back to the heap (the depot was full, or the lists were flushed).
    pub freed: u64,
}

struct Cache {
    opted: Cell<bool>,
    heads: [Cell<*mut u8>; CLASSES],
    counts: [Cell<u32>; CLASSES],
    stats: [Cell<u64>; 6],
}

thread_local! {
    // (No destructor, no lazy start: the allocator may ask for it at any moment of a thread's life.)
    static CACHE: Cache = const {
        Cache {
            opted: Cell::new(false),
            heads: [const { Cell::new(null_mut()) }; CLASSES],
            counts: [const { Cell::new(0) }; CLASSES],
            stats: [const { Cell::new(0) }; 6],
        }
    };
}

/// A stack of batches of one class: the first block of a batch says the next block of its own in its first word and
/// the first block of the batch below in its second.
struct Depot {
    top: *mut u8,
    batches: u32,
}

// SAFETY: the blocks are plain memory that whoever pops a batch owns; the stack is behind a mutex.
unsafe impl Send for Depot {}

static DEPOT: [Mutex<Depot>; CLASSES] = [const {
    Mutex::new(Depot {
        top: null_mut(),
        batches: 0,
    })
}; CLASSES];

fn depot(class: usize) -> std::sync::MutexGuard<'static, Depot> {
    DEPOT[class].lock().unwrap_or_else(|e| e.into_inner())
}

/// The block after `block` in its list.
///
/// # Safety
/// `block` is a block of a list (16 bytes or more, aligned).
unsafe fn next_of(block: *mut u8) -> *mut u8 {
    // SAFETY: the caller's.
    unsafe { block.cast::<*mut u8>().read() }
}

/// # Safety
/// As [`next_of`].
unsafe fn set_next(block: *mut u8, next: *mut u8) {
    // SAFETY: the caller's.
    unsafe { block.cast::<*mut u8>().write(next) }
}

/// The first block of the batch below `block`'s, in a depot.
///
/// # Safety
/// `block` is the first block of a batch.
unsafe fn below_of(block: *mut u8) -> *mut u8 {
    // SAFETY: the caller's; the second word of a block of 16 bytes or more.
    unsafe { block.cast::<*mut u8>().add(1).read() }
}

/// # Safety
/// As [`below_of`].
unsafe fn set_below(block: *mut u8, below: *mut u8) {
    // SAFETY: the caller's.
    unsafe { block.cast::<*mut u8>().add(1).write(below) }
}

impl Cache {
    fn count(&self, what: usize, n: u64) {
        self.stats[what].set(self.stats[what].get() + n);
    }

    /// A block of `class` from the lists, if there is one.
    fn take(&self, class: usize) -> *mut u8 {
        if !self.opted.get() {
            return null_mut();
        }
        let head = self.heads[class].get();
        if !head.is_null() {
            // SAFETY: a block of the list.
            self.heads[class].set(unsafe { next_of(head) });
            self.counts[class].set(self.counts[class].get() - 1);
            self.count(0, 1);
            return head;
        }
        let batch = {
            let mut depot = depot(class);
            let top = depot.top;
            if !top.is_null() {
                // SAFETY: the first block of the batch on top.
                depot.top = unsafe { below_of(top) };
                depot.batches -= 1;
            }
            top
        };
        if batch.is_null() {
            self.count(2, 1);
            return null_mut();
        }
        // SAFETY: a batch of `batch(class)` blocks, ours now.
        self.heads[class].set(unsafe { next_of(batch) });
        self.counts[class].set(batch_len(class) - 1);
        self.count(1, 1);
        batch
    }

    /// Keeps `block` of `class` if this thread keeps blocks; the heap gets what the list cannot hold.
    ///
    /// # Safety
    /// `block` is a block of the class, which nothing else uses.
    unsafe fn put<A: GlobalAlloc>(&self, inner: &A, class: usize, block: *mut u8) -> bool {
        if !self.opted.get() {
            return false;
        }
        if self.counts[class].get() >= limit(class) {
            // SAFETY: the list is full: its first `batch` blocks are cut off.
            unsafe { self.spill(inner, class) };
        }
        // SAFETY: the caller's block, ours from here.
        unsafe { set_next(block, self.heads[class].get()) };
        self.heads[class].set(block);
        self.counts[class].set(self.counts[class].get() + 1);
        self.count(3, 1);
        true
    }

    /// The first `batch(class)` blocks of the class's list go to the depot, or to the heap when it is full.
    ///
    /// # Safety
    /// The list holds at least a batch.
    unsafe fn spill<A: GlobalAlloc>(&self, inner: &A, class: usize) {
        let n = batch_len(class);
        let first = self.heads[class].get();
        let mut last = first;
        for _ in 1..n {
            // SAFETY: the list has more than `n` blocks.
            last = unsafe { next_of(last) };
        }
        // SAFETY: as above; the rest of the list stays.
        let rest = unsafe { next_of(last) };
        // SAFETY: `last` ends the batch.
        unsafe { set_next(last, null_mut()) };
        self.heads[class].set(rest);
        self.counts[class].set(self.counts[class].get() - n);
        {
            let mut depot = depot(class);
            if depot.batches < depot_most(class) {
                // SAFETY: `first` is the first block of the batch.
                unsafe { set_below(first, depot.top) };
                depot.top = first;
                depot.batches += 1;
                self.count(4, 1);
                return;
            }
        }
        let layout = class_layout(class_size(class));
        let mut block = first;
        while !block.is_null() {
            // SAFETY: a block of the batch, made by the heap in this layout.
            let next = unsafe { next_of(block) };
            // SAFETY: as above.
            unsafe { inner.dealloc(block, layout) };
            self.count(5, 1);
            block = next;
        }
    }

    /// Everything in the lists goes back to the heap.
    fn flush<A: GlobalAlloc>(&self, inner: &A) {
        for class in 0..CLASSES {
            let layout = class_layout(class_size(class));
            let mut block = self.heads[class].replace(null_mut());
            self.counts[class].set(0);
            while !block.is_null() {
                // SAFETY: a block of the list, made by the heap in the layout of its class.
                let next = unsafe { next_of(block) };
                // SAFETY: as above.
                unsafe { inner.dealloc(block, layout) };
                self.count(5, 1);
                block = next;
            }
        }
    }
}

/// How many blocks a batch of the class has.
const fn batch_len(class: usize) -> u32 {
    batch(class)
}

/// The layout the heap is asked for a block of a class in.
fn class_layout(size: usize) -> Layout {
    // SAFETY: a class's size is a multiple of 16 and far from `isize::MAX`.
    unsafe { Layout::from_size_align_unchecked(size, ALIGN) }
}

/// This thread keeps blocks from now on (while the cache is on).
pub(crate) fn adopt_this_thread() {
    CACHE.with(|c| c.opted.set(true));
}

/// What this thread's lists have done.
pub(crate) fn stats_this_thread() -> Stats {
    CACHE.with(|c| {
        let s = |i: usize| c.stats[i].get();
        Stats {
            hits: s(0),
            pulled: s(1),
            misses: s(2),
            kept: s(3),
            pushed: s(4),
            freed: s(5),
        }
    })
}

/// How many blocks this thread's lists hold now.
pub(crate) fn held_this_thread() -> usize {
    CACHE.with(|c| c.counts.iter().map(|n| n.get() as usize).sum())
}

/// The heap with the cache in front of it.
pub(crate) struct Cached<A> {
    inner: A,
    on: AtomicBool,
}

impl<A> Cached<A> {
    pub(crate) const fn new(inner: A) -> Self {
        Cached {
            inner,
            on: AtomicBool::new(false),
        }
    }

    /// Whether threads that adopted the cache keep blocks. May change at any instant: what is kept stays valid.
    pub(crate) fn set_on(&self, on: bool) {
        self.on.store(on, Relaxed);
    }

    pub(crate) fn is_on(&self) -> bool {
        self.on.load(Relaxed)
    }
}

impl<A: GlobalAlloc> Cached<A> {
    /// This thread's lists go back to the heap.
    pub(crate) fn flush_this_thread(&self) {
        CACHE.with(|c| c.flush(&self.inner));
    }

    /// The batches in the depot go back to the heap (a count of blocks).
    pub(crate) fn flush_depot(&self) -> usize {
        let mut freed = 0;
        for class in 0..CLASSES {
            let layout = class_layout(class_size(class));
            let mut batch = {
                let mut depot = depot(class);
                depot.batches = 0;
                std::mem::replace(&mut depot.top, null_mut())
            };
            while !batch.is_null() {
                // SAFETY: the first block of a batch of the depot.
                let below = unsafe { below_of(batch) };
                let mut block = batch;
                while !block.is_null() {
                    // SAFETY: a block of the batch, made by the heap in the layout of its class.
                    let next = unsafe { next_of(block) };
                    // SAFETY: as above.
                    unsafe { self.inner.dealloc(block, layout) };
                    freed += 1;
                    block = next;
                }
                batch = below;
            }
        }
        freed
    }
}

fn small(layout: Layout) -> Option<(usize, usize)> {
    if layout.align() <= ALIGN {
        class_of(layout.size())
    } else {
        None
    }
}

// SAFETY: every block of 4 KiB or less is a block of the inner allocator made in the layout of its class, whoever
// made it and wherever it is let go of; the lists only hold such blocks, and hand each out once.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Cached<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((class, size)) = small(layout) else {
            // SAFETY: the caller's contract.
            return unsafe { self.inner.alloc(layout) };
        };
        if self.on.load(Relaxed) {
            let block = CACHE.with(|c| c.take(class));
            if !block.is_null() {
                return block;
            }
        }
        // SAFETY: a layout of the class.
        unsafe { self.inner.alloc(class_layout(size)) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some((class, size)) = small(layout) else {
            // SAFETY: the caller's contract.
            return unsafe { self.inner.alloc_zeroed(layout) };
        };
        if self.on.load(Relaxed) {
            let block = CACHE.with(|c| c.take(class));
            if !block.is_null() {
                // SAFETY: a block of at least `layout.size()` bytes, ours.
                unsafe { block.write_bytes(0, layout.size()) };
                return block;
            }
        }
        // SAFETY: a layout of the class.
        unsafe { self.inner.alloc_zeroed(class_layout(size)) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let Some((class, size)) = small(layout) else {
            // SAFETY: the caller's contract.
            return unsafe { self.inner.dealloc(ptr, layout) };
        };
        // SAFETY: a block of the class, given up by its owner.
        if self.on.load(Relaxed) && CACHE.with(|c| unsafe { c.put(&self.inner, class, ptr) }) {
            return;
        }
        // SAFETY: made in the layout of its class.
        unsafe { self.inner.dealloc(ptr, class_layout(size)) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract: the new size is not zero and does not overflow with the alignment.
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        match (small(layout), small(new_layout)) {
            // Neither is a block of a class: the heap's own, which may grow it in place.
            (None, None) => {
                // SAFETY: the caller's contract.
                unsafe { self.inner.realloc(ptr, layout, new_size) }
            }
            // The same class: the block is what it is to be.
            (Some((a, _)), Some((b, _))) if a == b => ptr,
            _ => {
                // SAFETY: the caller's contract for the new layout.
                let moved = unsafe { self.alloc(new_layout) };
                if !moved.is_null() {
                    // SAFETY: two blocks, the old one holding `layout.size()` bytes and the new one `new_size`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, moved, layout.size().min(new_size));
                        self.dealloc(ptr, layout);
                    }
                }
                moved
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::System;
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The depot is the process's, and a test that counts what is in it must not share it with another.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Every test that looks at the numbers of a thread's lists runs on a thread of its own, with the cache adopted.
    fn on_a_thread<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::spawn(move || {
            adopt_this_thread();
            f()
        })
        .join()
        .expect("the test thread")
    }

    fn heap() -> Cached<System> {
        let heap = Cached::new(System);
        heap.set_on(true);
        heap
    }

    fn layout(size: usize, align: usize) -> Layout {
        Layout::from_size_align(size, align).unwrap()
    }

    #[test]
    fn classes_cover_every_size_and_waste_at_most_an_eighth() {
        let _serial = serial();
        for size in 1..=MAX_SMALL {
            let (class, made) = class_of(size).expect("a small size has a class");
            assert!(class < CLASSES, "{size}");
            assert!(made >= size && made % 16 == 0, "{size} in {made}");
            assert_eq!(class_size(class), made, "{size}");
            assert!(
                made - size < 16 || (made - size) * 8 <= size,
                "{size} in {made} wastes more than an eighth"
            );
            // The class is the first one that holds the size.
            if class > 0 {
                assert!(class_size(class - 1) < size, "{size}");
            }
        }
        assert_eq!(class_of(0), Some((0, 16)));
        assert_eq!(class_of(MAX_SMALL + 1), None);
        assert_eq!(class_of(usize::MAX), None);
        // The sizes of the classes rise.
        assert!((1..CLASSES).all(|c| class_size(c) > class_size(c - 1)));
        assert_eq!(class_size(CLASSES - 1), MAX_SMALL);
    }

    #[test]
    fn limits_keep_a_thread_to_a_few_megabytes() {
        let _serial = serial();
        let most: usize = (0..CLASSES)
            .map(|c| limit(c) as usize * class_size(c))
            .sum();
        assert!(most <= 4 << 20, "{most}");
        for c in 0..CLASSES {
            assert!(batch(c) >= 4 && batch(c) < limit(c), "{c}");
            assert!(
                depot_most(c) as usize * batch(c) as usize * class_size(c) <= 512 << 10,
                "{c}"
            );
        }
    }

    #[test]
    fn a_block_let_go_of_is_the_next_one_asked_for() {
        let _serial = serial();
        on_a_thread(|| {
            let heap = heap();
            let l = layout(40, 8);
            // SAFETY: blocks of the heap in layouts it was asked for.
            unsafe {
                let a = heap.alloc(l);
                heap.dealloc(a, l);
                let b = heap.alloc(l);
                assert_eq!(a, b);
                // Another size of the same class gets it too, another class does not.
                heap.dealloc(b, l);
                let c = heap.alloc(layout(33, 1));
                assert_eq!(a, c);
                heap.dealloc(c, layout(33, 1));
                let d = heap.alloc(layout(80, 16));
                assert_ne!(a, d);
                heap.dealloc(d, layout(80, 16));
                heap.flush_this_thread();
            }
            let s = stats_this_thread();
            assert_eq!(s.hits, 2);
            assert_eq!(s.kept, 4);
        });
    }

    #[test]
    fn a_thread_that_did_not_adopt_or_a_cache_that_is_off_keeps_nothing() {
        let _serial = serial();
        let heap = heap();
        // SAFETY: blocks of the heap in layouts it was asked for.
        unsafe {
            // (This thread did not adopt.)
            let l = layout(64, 8);
            let a = heap.alloc(l);
            heap.dealloc(a, l);
            assert_eq!(held_this_thread(), 0);
        }
        on_a_thread(|| {
            let heap = Cached::new(System);
            let l = layout(64, 8);
            // SAFETY: as above.
            unsafe {
                let a = heap.alloc(l);
                heap.dealloc(a, l);
            }
            assert_eq!(held_this_thread(), 0, "off");
            heap.set_on(true);
            // SAFETY: as above.
            unsafe {
                let a = heap.alloc(l);
                heap.dealloc(a, l);
            }
            assert_eq!(held_this_thread(), 1);
            heap.set_on(false);
            heap.flush_this_thread();
            assert_eq!(held_this_thread(), 0);
        });
    }

    #[test]
    fn big_and_over_aligned_blocks_go_to_the_heap_with_their_own_layout() {
        let _serial = serial();
        on_a_thread(|| {
            let heap = heap();
            for l in [
                layout(MAX_SMALL + 1, 8),
                layout(1 << 20, 16),
                layout(64, 32),
                layout(16, 4096),
                layout(8192, 64),
            ] {
                // SAFETY: blocks of the heap in layouts it was asked for.
                unsafe {
                    let a = heap.alloc(l);
                    assert!(!a.is_null());
                    assert_eq!(a as usize % l.align(), 0);
                    a.write_bytes(0xAB, l.size());
                    heap.dealloc(a, l);
                }
            }
            assert_eq!(held_this_thread(), 0);
        });
    }

    #[test]
    fn blocks_are_aligned_and_zeroed_blocks_are_zero_after_a_dirty_one_came_back() {
        let _serial = serial();
        on_a_thread(|| {
            let heap = heap();
            for size in 1..=MAX_SMALL {
                let l = layout(size, if size % 2 == 0 { 16 } else { 1 });
                // SAFETY: blocks of the heap in layouts it was asked for; bytes inside them.
                unsafe {
                    let a = heap.alloc(l);
                    assert_eq!(a as usize % 16, 0);
                    a.write_bytes(0xFF, size);
                    heap.dealloc(a, l);
                    let z = heap.alloc_zeroed(l);
                    assert_eq!(z, a, "the block that came back");
                    assert!((0..size).all(|i| *z.add(i) == 0), "{size}");
                    heap.dealloc(z, l);
                }
            }
            heap.flush_this_thread();
        });
    }

    #[test]
    fn realloc_keeps_the_bytes_in_a_class_and_across_classes() {
        let _serial = serial();
        on_a_thread(|| {
            let heap = heap();
            // SAFETY: blocks of the heap in layouts it was asked for; bytes inside them.
            unsafe {
                let mut size = 1;
                let mut l = layout(size, 8);
                let mut p = heap.alloc(l);
                for i in 0..size {
                    p.add(i).write((i % 251) as u8);
                }
                // Up through every class and into the heap's own blocks, then down again.
                let mut sizes: Vec<usize> = (0..14).map(|k| 1usize << k).collect();
                sizes.extend([9000, 70_000, 5000, 1000, 100, 17, 1]);
                for new in sizes {
                    let moved = heap.realloc(p, l, new);
                    assert!(!moved.is_null());
                    let kept = size.min(new);
                    assert!(
                        (0..kept).all(|i| *moved.add(i) == (i % 251) as u8),
                        "{size} to {new}"
                    );
                    for i in 0..new {
                        moved.add(i).write((i % 251) as u8);
                    }
                    p = moved;
                    size = new;
                    l = layout(size, 8);
                }
                heap.dealloc(p, l);
                // Inside one class the block stays where it is.
                let a = heap.alloc(layout(100, 8));
                assert_eq!(heap.realloc(a, layout(100, 8), 112), a);
                heap.dealloc(a, layout(112, 8));
                heap.flush_this_thread();
            }
        });
    }

    #[test]
    fn a_full_list_goes_to_the_depot_and_an_empty_one_is_filled_from_it() {
        let _serial = serial();
        on_a_thread(|| {
            // (The depot is the process's: this class is used by no other test.)
            let heap = heap();
            let l = layout(2048, 16);
            let (class, _) = class_of(2048).unwrap();
            let all = limit(class) as usize * 3;
            // SAFETY: blocks of the heap in layouts it was asked for.
            unsafe {
                let blocks: Vec<*mut u8> = (0..all).map(|_| heap.alloc(l)).collect();
                let distinct: HashSet<usize> = blocks.iter().map(|&b| b as usize).collect();
                assert_eq!(distinct.len(), all);
                for &b in &blocks {
                    heap.dealloc(b, l);
                }
                let s = stats_this_thread();
                assert!(s.pushed >= 1, "{s:?}");
                assert!(held_this_thread() <= limit(class) as usize);
                // Everything comes back from the lists and the depot, each block once, none from the heap.
                let before = stats_this_thread().misses;
                let again: Vec<*mut u8> = (0..all).map(|_| heap.alloc(l)).collect();
                let s = stats_this_thread();
                assert_eq!(s.misses, before, "{s:?}");
                assert!(s.pulled >= 1);
                let again_set: HashSet<usize> = again.iter().map(|&b| b as usize).collect();
                assert_eq!(again_set, distinct);
                for &b in &again {
                    heap.dealloc(b, l);
                }
                heap.flush_this_thread();
                heap.flush_depot();
            }
        });
    }

    #[test]
    fn a_full_depot_gives_blocks_back_to_the_heap() {
        let _serial = serial();
        on_a_thread(|| {
            let heap = heap();
            let l = layout(4096, 16);
            let (class, _) = class_of(4096).unwrap();
            let all = (limit(class) * (depot_most(class) + 6)) as usize;
            // SAFETY: blocks of the heap in layouts it was asked for.
            unsafe {
                let blocks: Vec<*mut u8> = (0..all).map(|_| heap.alloc(l)).collect();
                for &b in &blocks {
                    heap.dealloc(b, l);
                }
                assert!(stats_this_thread().freed > 0);
                assert!(held_this_thread() <= limit(class) as usize);
                heap.flush_this_thread();
                assert!(heap.flush_depot() > 0);
                assert_eq!(heap.flush_depot(), 0);
            }
        });
    }

    /// A simple generator.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// A model of what the program holds: every live block holds a pattern that names it, checked when it is let go.
    #[test]
    fn random_use_of_one_thread_never_hands_a_block_out_twice_or_changes_its_bytes() {
        let _serial = serial();
        on_a_thread(|| {
            let heap = heap();
            let mut rng = Rng(0x2545_F491_4F6C_DD1D);
            let mut live: Vec<(*mut u8, Layout, u8)> = Vec::new();
            let mut seen: HashSet<usize> = HashSet::new();
            for round in 0..60_000 {
                if live.len() < 200 || rng.next(100) < 48 {
                    let size = match rng.next(10) {
                        0..=5 => 1 + rng.next(256),
                        6..=8 => 1 + rng.next(1500),
                        _ => 1 + rng.next(6000),
                    };
                    let l = layout(size, [1, 8, 16][rng.next(3)]);
                    let tag = (round % 251) as u8 + 1;
                    // SAFETY: blocks of the heap in layouts it was asked for; bytes inside them.
                    let p = unsafe {
                        let p = if rng.next(4) == 0 {
                            heap.alloc_zeroed(l)
                        } else {
                            heap.alloc(l)
                        };
                        assert!(!p.is_null());
                        p.write_bytes(tag, size);
                        p
                    };
                    assert!(seen.insert(p as usize), "a block handed out twice");
                    live.push((p, l, tag));
                } else {
                    let i = rng.next(live.len());
                    let (p, l, tag) = live.swap_remove(i);
                    // SAFETY: a live block of the layout.
                    unsafe {
                        assert!(
                            (0..l.size()).all(|k| *p.add(k) == tag),
                            "bytes of a block changed"
                        );
                        if rng.next(5) == 0 {
                            let new = 1 + rng.next(3000);
                            let moved = heap.realloc(p, l, new);
                            let kept = l.size().min(new);
                            assert!((0..kept).all(|k| *moved.add(k) == tag));
                            moved.write_bytes(tag, new);
                            seen.remove(&(p as usize));
                            assert!(seen.insert(moved as usize));
                            live.push((moved, layout(new, l.align()), tag));
                        } else {
                            seen.remove(&(p as usize));
                            heap.dealloc(p, l);
                        }
                    }
                }
            }
            for (p, l, tag) in live {
                // SAFETY: a live block of the layout.
                unsafe {
                    assert!((0..l.size()).all(|k| *p.add(k) == tag));
                    heap.dealloc(p, l);
                }
            }
            heap.flush_this_thread();
        });
    }

    /// Producers make blocks and write their pattern, consumers on other threads check the pattern and let go: every
    /// block moves from one list to a depot to another list. A block seen twice at once, or with other bytes than
    /// its maker's, is a race.
    #[test]
    fn blocks_that_cross_between_threads_are_never_shared_and_never_changed() {
        let _serial = serial();
        let heap = Arc::new(heap());
        let live = Arc::new(Mutex::new(HashSet::<usize>::new()));
        let moved = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, usize, u8)>(512);
        let rx = Arc::new(Mutex::new(rx));
        let makers: Vec<_> = (0..3u64)
            .map(|m| {
                let (heap, live, tx) = (heap.clone(), live.clone(), tx.clone());
                std::thread::spawn(move || {
                    adopt_this_thread();
                    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (m + 1));
                    for n in 0..40_000 {
                        let size = 8 + rng.next(900);
                        let l = layout(size, 8);
                        let tag = ((n + m as usize) % 251) as u8 + 1;
                        // SAFETY: a block of the heap in a layout it was asked for.
                        let p = unsafe {
                            let p = heap.alloc(l);
                            p.write_bytes(tag, size);
                            p as usize
                        };
                        assert!(
                            live.lock().unwrap().insert(p),
                            "a block handed out while it was live"
                        );
                        tx.send((p, size, tag)).unwrap();
                    }
                    heap.flush_this_thread();
                })
            })
            .collect();
        drop(tx);
        let takers: Vec<_> = (0..2)
            .map(|_| {
                let (heap, live, rx, moved) =
                    (heap.clone(), live.clone(), rx.clone(), moved.clone());
                std::thread::spawn(move || {
                    adopt_this_thread();
                    loop {
                        let got = rx.lock().unwrap().recv();
                        let Ok((p, size, tag)) = got else { break };
                        // SAFETY: the block its maker made, in that layout, not yet let go of.
                        unsafe {
                            let b = p as *mut u8;
                            assert!(
                                (0..size).all(|k| *b.add(k) == tag),
                                "a block changed under its owner"
                            );
                            assert!(live.lock().unwrap().remove(&p));
                            heap.dealloc(b, layout(size, 8));
                        }
                        moved.fetch_add(1, Ordering::Relaxed);
                    }
                    heap.flush_this_thread();
                })
            })
            .collect();
        makers.into_iter().for_each(|t| t.join().unwrap());
        takers.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(moved.load(Ordering::Relaxed), 3 * 40_000);
        assert!(live.lock().unwrap().is_empty());
        heap.flush_depot();
    }

    /// The heap with the cache turned on and off while threads use it: a block made in one state is let go in the
    /// other.
    #[test]
    fn switching_the_cache_while_threads_use_it_loses_and_corrupts_nothing() {
        let _serial = serial();
        let heap = Arc::new(Cached::new(System));
        let stop = Arc::new(AtomicBool::new(false));
        let workers: Vec<_> = (0..4u64)
            .map(|w| {
                let (heap, stop) = (heap.clone(), stop.clone());
                std::thread::spawn(move || {
                    adopt_this_thread();
                    let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ (w + 7));
                    let mut held: Vec<(*mut u8, usize, u8)> = Vec::new();
                    let mut n = 0u64;
                    while !stop.load(Ordering::Relaxed) || n < 20_000 {
                        n += 1;
                        if held.len() < 64 || rng.next(2) == 0 {
                            let size = 1 + rng.next(2500);
                            let tag = (n % 250) as u8 + 1;
                            // SAFETY: a block of the heap in a layout it was asked for.
                            unsafe {
                                let p = heap.alloc(layout(size, 8));
                                p.write_bytes(tag, size);
                                held.push((p, size, tag));
                            }
                        } else {
                            let (p, size, tag) = held.swap_remove(rng.next(held.len()));
                            // SAFETY: a live block of the layout.
                            unsafe {
                                assert!((0..size).all(|k| *p.add(k) == tag));
                                heap.dealloc(p, layout(size, 8));
                            }
                        }
                    }
                    for (p, size, tag) in held {
                        // SAFETY: a live block of the layout.
                        unsafe {
                            assert!((0..size).all(|k| *p.add(k) == tag));
                            heap.dealloc(p, layout(size, 8));
                        }
                    }
                    heap.flush_this_thread();
                })
            })
            .collect();
        for flip in 0..400 {
            heap.set_on(flip % 2 == 0);
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        stop.store(true, Ordering::Relaxed);
        workers.into_iter().for_each(|t| t.join().unwrap());
        heap.flush_depot();
    }
}

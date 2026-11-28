//! The readers' lock of title memory, in stripes (`VICTORY_MAPPING_STRIPES=1`).
//!
//! One lock for all of title memory made every change of mapping wait for every read in place (a texture's refresh
//! holds it for the hash and the detile of the whole texture) and keep every new read waiting behind it, whatever
//! address the two were at: the runtime changes the mapping of a few pages, and a read of a texture on the other side
//! of the address space waited with the rest. What the lock keeps a read from is a view that is gone under it, and
//! that is a matter of the addresses the read and the change share, not of all of them.
//!
//! So the address space is cut in granules of 2 MiB, each of them in one of [`STRIPES`] stripes by a hash of its
//! number, and:
//! - a read names the bytes it reads and holds the stripes of their granules, shared;
//! - a change of mapping names the bytes it changes (the whole of each view it takes away, which it maps what stays of
//!   again) and holds the stripes of their granules alone;
//! - one that cannot name them (a read that looks at the views of a page wherever they are, a test) holds the
//!   one lock `all`: a change holds that too, so it waits for every such read, and such a read waits for any change.
//!
//! Two ranges that share a byte share a granule and so a stripe: a read and a change that could meet in a page always
//! wait for each other. Two that do not may share a stripe by the hash and wait without need, never the other way
//! round.
//!
//! Stripes are taken in the order of their numbers, by readers and by the change alike, and a change takes `all`
//! before them: nobody waits for a stripe below one it holds, so there is no cycle. The changes are one at a time (a
//! mutex of the lock: the runtime does them under its own lock already, and what is noted of a change in progress,
//! [`super::CHANGES`], is for one).
//!
//! A stripe is one word: the number of readers, a bit for a change that holds it and a bit for one that waits (new
//! readers do not pass a change that waits, as in the standard library's lock, so a change is never kept out by the
//! stream of reads). Waiting is `WaitOnAddress`, what a `Mutex` is made of.

use std::sync::atomic::{AtomicU32, Ordering::*};

use windows_sys::Win32::System::Threading::{WaitOnAddress, WakeByAddressAll};

/// How many stripes.
pub(super) const STRIPES: usize = 256;
const WORDS: usize = STRIPES / 64;
/// Granules are `1 << GRANULE` bytes.
const GRANULE: u32 = 21;
/// A range of this many granules or more takes all the stripes.
const WIDE: usize = STRIPES / 2;

/// Held by a change.
const WRITER: u32 = 1 << 31;
/// A change waits for the readers.
const PENDING: u32 = 1 << 30;
/// The readers' count.
const READERS: u32 = PENDING - 1;

/// Which stripes: a bit each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Mask([u64; WORDS]);

impl Mask {
    pub(super) const NONE: Mask = Mask([0; WORDS]);
    pub(super) const ALL: Mask = Mask([!0; WORDS]);

    /// The stripe of granule number `granule`.
    fn stripe_of(granule: usize) -> usize {
        ((granule as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
    }

    /// These stripes and those of the bytes `[at, at + len)` (`len` 0: the byte `at`).
    pub(super) fn with(mut self, at: usize, len: usize) -> Mask {
        let end = at.saturating_add(len.max(1));
        let (first, last) = (at >> GRANULE, (end - 1) >> GRANULE);
        if last - first >= WIDE {
            return Mask::ALL;
        }
        for granule in first..=last {
            let stripe = Mask::stripe_of(granule);
            self.0[stripe / 64] |= 1 << (stripe % 64);
        }
        self
    }

    pub(super) fn of(at: usize, len: usize) -> Mask {
        Mask::NONE.with(at, len)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn intersects(&self, other: &Mask) -> bool {
        self.0.iter().zip(&other.0).any(|(a, b)| a & b != 0)
    }

    pub(super) fn count(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The stripes, lowest first.
    fn each(&self, mut f: impl FnMut(usize)) {
        for (i, &word) in self.0.iter().enumerate() {
            let mut left = word;
            while left != 0 {
                f(i * 64 + left.trailing_zeros() as usize);
                left &= left - 1;
            }
        }
    }

    /// The stripes, highest first.
    fn each_down(&self, mut f: impl FnMut(usize)) {
        for (i, &word) in self.0.iter().enumerate().rev() {
            let mut left = word;
            while left != 0 {
                let bit = 63 - left.leading_zeros() as usize;
                f(i * 64 + bit);
                left &= !(1 << bit);
            }
        }
    }
}

/// A stripe: alone on its cache line, so that readers of different stripes do not share one.
#[repr(align(64))]
struct Cell(AtomicU32);

fn wait(word: &AtomicU32, seen: u32) {
    // SAFETY: waits for the word to be other than `seen` (it may return at any time: the callers look again).
    unsafe {
        WaitOnAddress(word.as_ptr().cast_const().cast(), (&raw const seen).cast(), size_of::<u32>(), 20);
    }
}

/// A wait of half a minute in a test is a deadlock: said, with where the waiter came from, and the process ends.
#[cfg(test)]
fn stuck(since: &mut Option<std::time::Instant>, what: &str, word: &AtomicU32) {
    let began = *since.get_or_insert_with(std::time::Instant::now);
    if began.elapsed() > std::time::Duration::from_secs(30) {
        // (Not through a macro that the test harness captures.)
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr(),
            "the stripes' lock is stuck in {what}: its word is {:#x}, thread {:?}
{}",
            word.load(Relaxed),
            std::thread::current().name(),
            std::backtrace::Backtrace::force_capture()
        );
        std::process::exit(102);
    }
}

fn wake(word: &AtomicU32) {
    // SAFETY: wakes the threads that wait on the word.
    unsafe { WakeByAddressAll(word.as_ptr().cast_const().cast()) };
}

impl Cell {
    const fn new() -> Cell {
        Cell(AtomicU32::new(0))
    }

    fn try_read(&self) -> bool {
        let mut now = self.0.load(Relaxed);
        loop {
            if now & (WRITER | PENDING) != 0 {
                return false;
            }
            match self.0.compare_exchange_weak(now, now + 1, Acquire, Relaxed) {
                Ok(_) => return true,
                Err(seen) => now = seen,
            }
        }
    }

    fn read(&self) {
        #[cfg(test)]
        let mut since = None;
        loop {
            let now = self.0.load(Relaxed);
            if now & (WRITER | PENDING) != 0 {
                #[cfg(test)]
                stuck(&mut since, "a read", &self.0);
                wait(&self.0, now);
                continue;
            }
            if self.0.compare_exchange_weak(now, now + 1, Acquire, Relaxed).is_ok() {
                return;
            }
        }
    }

    fn unread(&self) {
        let was = self.0.fetch_sub(1, Release);
        if was & PENDING != 0 && was & READERS == 1 {
            wake(&self.0);
        }
    }

    /// Alone. Only one thread at a time asks (the lock's writers' mutex).
    fn write(&self) {
        #[cfg(test)]
        let mut since = None;
        self.0.fetch_or(PENDING, Relaxed);
        loop {
            let now = self.0.load(Relaxed);
            if now & (READERS | WRITER) == 0 {
                // Only PENDING is left of it; it goes with the change taking the place.
                if self.0.compare_exchange(now, WRITER, Acquire, Relaxed).is_ok() {
                    return;
                }
                continue;
            }
            #[cfg(test)]
            stuck(&mut since, "a change", &self.0);
            wait(&self.0, now);
        }
    }

    fn unwrite(&self) {
        self.0.store(0, Release);
        wake(&self.0);
    }
}

/// The lock.
pub(super) struct Lock {
    stripes: [Cell; STRIPES],
    /// What a read of no particular range holds shared and a change holds alone.
    all: Cell,
    /// One change at a time.
    writers: std::sync::Mutex<()>,
}

/// What a read holds; given back when it is dropped.
pub(super) struct Held<'a> {
    lock: &'a Lock,
    /// `None`: `all`.
    mask: Option<Mask>,
}

/// What a change holds; given back when it is dropped.
pub(super) struct HeldAlone<'a> {
    lock: &'a Lock,
    mask: Mask,
    _writers: std::sync::MutexGuard<'a, ()>,
}

impl Lock {
    pub(super) const fn new() -> Lock {
        Lock { stripes: [const { Cell::new() }; STRIPES], all: Cell::new(), writers: std::sync::Mutex::new(()) }
    }

    /// The stripes of `mask`, shared, waiting for as long as it takes.
    pub(super) fn read(&self, mask: &Mask) -> Held<'_> {
        mask.each(|i| self.stripes[i].read());
        Held { lock: self, mask: Some(*mask) }
    }

    /// The stripes of `mask`, shared, if no change holds or waits for one of them.
    pub(super) fn try_read(&self, mask: &Mask) -> Option<Held<'_>> {
        let mut taken = Mask::NONE;
        let mut failed = false;
        mask.each(|i| {
            if failed {
                return;
            }
            if self.stripes[i].try_read() {
                taken.0[i / 64] |= 1 << (i % 64);
            } else {
                failed = true;
            }
        });
        if failed {
            taken.each_down(|i| self.stripes[i].unread());
            return None;
        }
        Some(Held { lock: self, mask: Some(*mask) })
    }

    /// The one lock of the reads that name no range, shared.
    pub(super) fn read_all(&self) -> Held<'_> {
        self.all.read();
        Held { lock: self, mask: None }
    }

    pub(super) fn try_read_all(&self) -> Option<Held<'_>> {
        self.all.try_read().then_some(Held { lock: self, mask: None })
    }

    /// `all` and the stripes of `mask`, alone.
    pub(super) fn write(&self, mask: &Mask) -> HeldAlone<'_> {
        let writers = self.writers.lock().unwrap_or_else(|e| e.into_inner());
        self.all.write();
        mask.each(|i| self.stripes[i].write());
        HeldAlone { lock: self, mask: *mask, _writers: writers }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        match &self.mask {
            Some(mask) => mask.each_down(|i| self.lock.stripes[i].unread()),
            None => self.lock.all.unread(),
        }
    }
}

impl Drop for HeldAlone<'_> {
    fn drop(&mut self) {
        self.mask.each_down(|i| self.lock.stripes[i].unwrite());
        self.lock.all.unwrite();
    }
}

impl Held<'_> {
    /// How many stripes: 0 for the lock of the reads that name no range.
    pub(super) fn stripes(&self) -> usize {
        self.mask.as_ref().map_or(0, Mask::count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64};
    use std::time::Duration;

    /// Ranges that share a byte share a stripe, whatever the hash does: the one thing the lock owes.
    #[test]
    fn ranges_that_share_a_byte_share_a_stripe() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 20) % n
        };
        for _ in 0..200_000 {
            let a = (next(1 << 36) as usize) & !0xfff;
            let alen = [1, 4096, 1 << 16, 3 << 20, 40 << 20, 300 << 20][next(6) as usize] + next(5000) as usize;
            // Some other range that holds the byte `a + next(alen)`.
            let inside = a + next(alen as u64) as usize;
            let before = next(1 << 22) as usize;
            let b = inside.saturating_sub(before);
            let blen = before + 1 + next(1 << 22) as usize;
            assert!(b <= inside && inside < b + blen);
            assert!(Mask::of(a, alen).intersects(&Mask::of(b, blen)), "{a:#x}+{alen:#x} and {b:#x}+{blen:#x} share {inside:#x}");
        }
        // A range of nothing is the byte it is at.
        assert!(Mask::of(0x4000_0000, 0).intersects(&Mask::of(0x3fff_ffff, 2)));
        // The top of the address space does not wrap.
        assert!(Mask::of(usize::MAX - 5, 100).count() >= 1);
        // A narrow range is a few stripes, a wide one all.
        assert!(Mask::of(0x10_0000_0000, 4 << 20).count() <= 3);
        assert_eq!(Mask::of(0, 1 << 40), Mask::ALL);
    }

    /// Ranges far apart mostly share nothing: what a change of one waits for, a read of the other does not.
    #[test]
    fn most_far_apart_ranges_share_no_stripe() {
        let mut alone = 0;
        for k in 0..1000usize {
            let a = Mask::of(0x1_0000_0000 + k * 0x40_0000, 1 << 20);
            let b = Mask::of(0x7_0000_0000 + k * 0x20_0000, 1 << 20);
            alone += usize::from(!a.intersects(&b));
        }
        assert!(alone > 950, "{alone} of 1000 pairs share no stripe");
    }

    /// Reads and changes by many threads over random ranges: no read is under way while a change holds one of its
    /// stripes, no two changes at once, none of the changes' own (unlocked) increments lost, and the one lock of the
    /// reads that name no range is as exclusive of the changes. A thread stuck is a failure, not a hang.
    #[test]
    fn readers_and_changes_exclude_each_other_by_stripe() {
        const BIG: i64 = 1 << 40;
        static LOCK: Lock = Lock::new();
        static HOLD: [AtomicI64; STRIPES] = [const { AtomicI64::new(0) }; STRIPES];
        static DATA: [AtomicU64; STRIPES] = [const { AtomicU64::new(0) }; STRIPES];
        static HOLD_ALL: AtomicI64 = AtomicI64::new(0);
        let owed: Vec<AtomicU64> = (0..STRIPES).map(|_| AtomicU64::new(0)).collect();
        let done = AtomicBool::new(false);
        let (threads, rounds) = (10usize, 3000u32);
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..600 {
                    std::thread::sleep(Duration::from_millis(100));
                    if done.load(SeqCst) {
                        return;
                    }
                }
                eprintln!("the stripes' lock is stuck");
                std::process::exit(101);
            });
            let working: Vec<_> = (0..threads)
                .map(|t| {
                    let owed = &owed;
                    s.spawn(move || {
                        let mut seed = 99 + t as u64 * 7919;
                        let mut next = |n: u64| {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            (seed >> 33) % n
                        };
                        for _ in 0..rounds {
                            let at = (next(64) as usize) << 21 | (next(1 << 21) as usize & !0xfff);
                            let len = [1usize, 1 << 16, 3 << 20, 9 << 20][next(4) as usize];
                            let mask = Mask::of(at, len);
                            match t % 5 {
                                // Ranged readers, one that does not wait too.
                                0..=2 => {
                                    let held = if next(3) == 0 {
                                        match LOCK.try_read(&mask) {
                                            Some(held) => held,
                                            None => LOCK.read(&mask),
                                        }
                                    } else {
                                        LOCK.read(&mask)
                                    };
                                    assert_eq!(held.stripes(), mask.count());
                                    let mut seen = Vec::new();
                                    mask.each(|i| {
                                        assert!(HOLD[i].fetch_add(1, SeqCst) >= 0, "a read met a change at stripe {i}");
                                        seen.push((i, DATA[i].load(SeqCst)));
                                    });
                                    for _ in 0..next(60) {
                                        std::hint::spin_loop();
                                    }
                                    for &(i, data) in &seen {
                                        assert_eq!(DATA[i].load(SeqCst), data, "a change went through a read at stripe {i}");
                                        HOLD[i].fetch_sub(1, SeqCst);
                                    }
                                }
                                // Reads of no range.
                                3 => {
                                    let held = if next(2) == 0 { LOCK.try_read_all() } else { Some(LOCK.read_all()) };
                                    if let Some(_held) = held {
                                        assert!(HOLD_ALL.fetch_add(1, SeqCst) >= 0, "a read of all met a change");
                                        for _ in 0..next(60) {
                                            std::hint::spin_loop();
                                        }
                                        HOLD_ALL.fetch_sub(1, SeqCst);
                                    }
                                }
                                // Changes, some of them of everything.
                                _ => {
                                    let mask = if next(40) == 0 { Mask::ALL } else { mask };
                                    let _alone = LOCK.write(&mask);
                                    assert_eq!(
                                        HOLD_ALL.compare_exchange(0, -BIG, SeqCst, SeqCst),
                                        Ok(0),
                                        "a change met a read of all or another change"
                                    );
                                    mask.each(|i| {
                                        assert_eq!(
                                            HOLD[i].compare_exchange(0, -BIG, SeqCst, SeqCst),
                                            Ok(0),
                                            "a change met a read or another change at stripe {i}"
                                        );
                                        // Not atomic on purpose: a second change in it loses one.
                                        let now = DATA[i].load(SeqCst);
                                        for _ in 0..next(20) {
                                            std::hint::spin_loop();
                                        }
                                        DATA[i].store(now + 1, SeqCst);
                                        owed[i].fetch_add(1, SeqCst);
                                    });
                                    mask.each(|i| {
                                        assert_eq!(HOLD[i].compare_exchange(-BIG, 0, SeqCst, SeqCst), Ok(-BIG), "a read got in");
                                    });
                                    assert_eq!(HOLD_ALL.compare_exchange(-BIG, 0, SeqCst, SeqCst), Ok(-BIG), "a read of all got in");
                                }
                            }
                        }
                    })
                })
                .collect();
            for w in working {
                w.join().unwrap();
            }
            done.store(true, SeqCst);
        });
        for i in 0..STRIPES {
            assert_eq!(DATA[i].load(SeqCst), owed[i].load(SeqCst), "a change was lost at stripe {i}");
        }
    }

    /// A change that waits is not passed by new reads of its stripes, and is let in when the readers are gone;
    /// a read of a stripe it does not hold goes on all the while.
    #[test]
    fn a_change_waits_for_its_readers_and_not_for_others() {
        static LOCK: Lock = Lock::new();
        let here = Mask::of(0x10_0000_0000, 1 << 16);
        let mut there = 0x20_0000_0000usize;
        while Mask::of(there, 1 << 16).intersects(&here) {
            there += 1 << 21;
        }
        let there = Mask::of(there, 1 << 16);
        let held = LOCK.read(&here);
        let changed = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _alone = LOCK.write(&here);
                changed.store(true, SeqCst);
            });
            std::thread::sleep(Duration::from_millis(100));
            assert!(!changed.load(SeqCst), "a change went past a reader");
            // The change waits for `here`; reads of `there` are not held up; new reads of `here` are not let past it.
            let other = LOCK.try_read(&there).expect("a read of other stripes while a change waits");
            drop(other);
            assert!(LOCK.try_read(&here).is_none(), "a read went past a change that waits");
            drop(held);
        });
        assert!(changed.load(SeqCst));
        assert!(LOCK.try_read(&here).is_some() && LOCK.try_read_all().is_some(), "all let go");
    }
}

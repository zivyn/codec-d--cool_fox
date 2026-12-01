//! What the global locks cost (`VICTORY_LOCK_STATS=1`; off: a relaxed load a call).
//!
//! The wrappers are the standard library's `Mutex` and `RwLock` with a name: they hand out the standard guards, so a
//! place that names `MutexGuard` or `RwLockReadGuard` does not change. With the switch on, a lock taken is counted, and
//! one that had to be waited for (`try_lock` said no) is timed: how often, how long in all, how long the longest. The
//! line (`take_line`, said with the memory calls' every 5 s) gives the table of one window, the biggest wait first.
//!
//! Only waits are timed, not holds: the places that want a hold (the readers' lock of title memory,
//! [`crate::mapping_stats`]) count it themselves and note their waits here through [`note`].
//!
//! Must live in a `static`: nothing here is registered, a lock is a slot of the table by the number it is made with.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{LockResult, MutexGuard, RwLockReadGuard, RwLockWriteGuard, TryLockError, TryLockResult};
use std::time::{Duration, Instant};

/// The slots of the table, by lock.
pub mod id {
    pub const PHYSICAL: usize = 0;
    pub const SHOWN: usize = 1;
    pub const PAGES: usize = 2;
    pub const BUFFERS: usize = 3;
    pub const LOOSE: usize = 4;
    pub const EXACT: usize = 5;
    pub const STAGING: usize = 6;
    pub const INPLACE_VIEWS: usize = 7;
    pub const DESCRIPTOR_VIEWS: usize = 8;
    /// The readers' lock of title memory: readers waiting for a change.
    pub const MAPPING_READ: usize = 9;
    /// The readers' lock of title memory: changes waiting for readers.
    pub const MAPPING_WRITE: usize = 10;
    pub const MAKING: usize = 11;
    pub const SHADER_HEAPS: usize = 12;
    pub const PLACED: usize = 13;
    /// The free dynamic descriptor slots of a host view heap (asked and released by every list thread).
    pub const DYNAMIC: usize = 14;
    /// The queue of the views whose host unmapping was handed to the worker (`VICTORY_UNMAP_LATER`).
    pub const UNMAP_QUEUE: usize = 15;
}

/// What each slot is called in the line, by number.
const NAMES: [&str; 16] = [
    "views (xmem PHYSICAL)",
    "shown (xmem SHOWN)",
    "pages (xmem PAGES)",
    "title buffers (shadow BUFFERS)",
    "loose windows (shadow LOOSE)",
    "views' own copies (shadow EXACT)",
    "texture staging table",
    "in-place views (inplace VIEWS)",
    "descriptor views (descriptor VIEWS)",
    "readers waiting for a change of mapping",
    "changes of mapping waiting for readers",
    "buffer copies being made (MAKING)",
    "shader heaps",
    "placed textures (resource PLACED_TEXTURES)",
    "free dynamic descriptor slots (descriptor next)",
    "unmapping queue (xmem later QUEUE)",
];

struct Stat {
    taken: AtomicU64,
    waited: AtomicU64,
    ns: AtomicU64,
    longest: AtomicU64,
}

static TABLE: [Stat; NAMES.len()] = [const {
    Stat { taken: AtomicU64::new(0), waited: AtomicU64::new(0), ns: AtomicU64::new(0), longest: AtomicU64::new(0) }
}; NAMES.len()];

/// 0: not looked at yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the locks are counted (`VICTORY_LOCK_STATS=1`).
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            // (`VICTORY_TITLE_OWN` counts the waits of these locks too: they are taken out of the scope they happen in.)
            let on = std::env::var_os("VICTORY_LOCK_STATS").is_some_and(|v| v == "1") || crate::crit::own::on()
                // (`VICTORY_LIST_OPS=2` says for each operation how much of its time was a counted lock's wait.)
                || crate::opcost::wants_lock_waits();
            // The first decision stands: a state put there meanwhile (a test turns the counting on) is not overwritten by one
            // that was read before it.
            match STATE.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed) {
                Ok(_) => on,
                Err(now) => now == 2,
            }
        }
    }
}

/// A lock of the table taken without waiting (`waited` `None`), or after `waited`.
#[inline]
pub fn note(slot: usize, waited: Option<Duration>) {
    if !enabled() {
        return;
    }
    let Some(stat) = TABLE.get(slot) else {
        return;
    };
    stat.taken.fetch_add(1, Relaxed);
    if let Some(d) = waited {
        let ns = d.as_nanos() as u64;
        stat.waited.fetch_add(1, Relaxed);
        stat.ns.fetch_add(ns, Relaxed);
        stat.longest.fetch_max(ns, Relaxed);
        crate::crit::own::lock_wait(ns);
        crate::opcost::lock_waited(ns);
    }
}

/// A standard `Mutex` that is counted when [`enabled`].
pub struct Mutex<T> {
    slot: usize,
    inner: std::sync::Mutex<T>,
    /// In a test: the takers that found the lock held and went on to wait for it (so that a test can know a waiter is there).
    #[cfg(test)]
    blocked: AtomicU64,
}

impl<T> Mutex<T> {
    pub const fn new(slot: usize, value: T) -> Mutex<T> {
        Mutex {
            slot,
            inner: std::sync::Mutex::new(value),
            #[cfg(test)]
            blocked: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn lock(&self) -> LockResult<MutexGuard<'_, T>> {
        if !enabled() {
            return self.inner.lock();
        }
        match self.inner.try_lock() {
            Ok(guard) => {
                note(self.slot, None);
                Ok(guard)
            }
            Err(TryLockError::Poisoned(e)) => {
                note(self.slot, None);
                Err(e)
            }
            Err(TryLockError::WouldBlock) => {
                #[cfg(test)]
                self.blocked.fetch_add(1, Relaxed);
                let asked = Instant::now();
                let got = self.inner.lock();
                note(self.slot, Some(asked.elapsed()));
                got
            }
        }
    }

    pub fn try_lock(&self) -> TryLockResult<MutexGuard<'_, T>> {
        self.inner.try_lock()
    }
}

impl<T: Default> Mutex<T> {
    pub fn with_default(slot: usize) -> Mutex<T> {
        Mutex::new(slot, T::default())
    }
}

/// A standard `RwLock` that is counted when [`enabled`].
pub struct RwLock<T> {
    slot: usize,
    inner: std::sync::RwLock<T>,
}

impl<T> RwLock<T> {
    pub const fn new(slot: usize, value: T) -> RwLock<T> {
        RwLock { slot, inner: std::sync::RwLock::new(value) }
    }

    #[inline]
    pub fn read(&self) -> LockResult<RwLockReadGuard<'_, T>> {
        if !enabled() {
            return self.inner.read();
        }
        match self.inner.try_read() {
            Ok(guard) => {
                note(self.slot, None);
                Ok(guard)
            }
            Err(TryLockError::Poisoned(e)) => {
                note(self.slot, None);
                Err(e)
            }
            Err(TryLockError::WouldBlock) => {
                let asked = Instant::now();
                let got = self.inner.read();
                note(self.slot, Some(asked.elapsed()));
                got
            }
        }
    }

    #[inline]
    pub fn write(&self) -> LockResult<RwLockWriteGuard<'_, T>> {
        if !enabled() {
            return self.inner.write();
        }
        match self.inner.try_write() {
            Ok(guard) => {
                note(self.slot, None);
                Ok(guard)
            }
            Err(TryLockError::Poisoned(e)) => {
                note(self.slot, None);
                Err(e)
            }
            Err(TryLockError::WouldBlock) => {
                let asked = Instant::now();
                let got = self.inner.write();
                note(self.slot, Some(asked.elapsed()));
                got
            }
        }
    }

    pub fn try_read(&self) -> TryLockResult<RwLockReadGuard<'_, T>> {
        self.inner.try_read()
    }

    pub fn try_write(&self) -> TryLockResult<RwLockWriteGuard<'_, T>> {
        self.inner.try_write()
    }
}

impl<T: Default> RwLock<T> {
    pub fn with_default(slot: usize) -> RwLock<T> {
        RwLock::new(slot, T::default())
    }
}

/// The table of the window that ends now (taken: counted from nothing again), the locks that were waited for first
/// (the longest total); `None` when the switch is off or nothing was taken.
pub fn take_line(seconds: f64) -> Option<String> {
    if !enabled() {
        return None;
    }
    let mut rows: Vec<(usize, u64, u64, u64, u64)> = TABLE
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.taken.swap(0, Relaxed), s.waited.swap(0, Relaxed), s.ns.swap(0, Relaxed), s.longest.swap(0, Relaxed)))
        .filter(|r| r.1 > 0)
        .collect();
    if rows.is_empty() {
        return None;
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.3));
    let list: Vec<String> = rows
        .iter()
        .map(|&(i, taken, waited, ns, longest)| {
            format!(
                "{}: {taken} taken ({:.0}/s), {waited} waited for ({:.1}%), {:.0} ms in all (longest {:.1} ms)",
                NAMES[i],
                taken as f64 / seconds.max(0.001),
                100.0 * waited as f64 / taken as f64,
                ns as f64 / 1e6,
                longest as f64 / 1e6
            )
        })
        .collect();
    Some(format!("lock stats, last {seconds:.1} s (VICTORY_LOCK_STATS): {}", list.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lock that is held is waited for and counted as such; one that is free is counted as taken.
    #[test]
    fn a_wait_is_counted_when_the_lock_was_held() {
        STATE.store(2, Relaxed);
        static LOCK: Mutex<u32> = Mutex::new(id::SHADER_HEAPS, 0);
        let _ = take_line(1.0);
        *LOCK.lock().unwrap() += 1;
        let held = LOCK.lock().unwrap();
        let waiter = std::thread::spawn(|| {
            *LOCK.lock().unwrap() += 1;
        });
        // The lock is let go once the waiter has found it held and is on its way to wait for it (no sleep that a busy runner
        // may stretch past the waiter's start: the thread may be late, the test waits for it).
        let began = Instant::now();
        while LOCK.blocked.load(Relaxed) == 0 {
            assert!(began.elapsed() < Duration::from_secs(120), "the waiter never found the lock held");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(5));
        drop(held);
        waiter.join().unwrap();
        let line = take_line(1.0).expect("something was taken");
        let row = line.split("; ").find(|r| r.contains("shader heaps")).expect("the row");
        assert!(row.contains("3 taken") && row.contains("1 waited for"), "{row}");
        assert_eq!(*LOCK.lock().unwrap(), 2);
        STATE.store(1, Relaxed);
    }
}

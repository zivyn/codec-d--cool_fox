//! `VICTORY_DROP_REAPER` (off; live in the A/B): the objects whose drop is a kernel call are dropped by one thread of their
//! own, at a low priority, so that no translator and no lane waits for `DestroyAllocation` inside a mutex (UNFOLD1).
//!
//! DRVLOCK1 read 34 STUCK dumps: the driver's allocation lock is held by threads of ours inside `CreateAllocation` and
//! `DestroyAllocation2`, and two of the eight holders were frees: a pool block let go under the pool's mutex
//! (`Pool::reclaim`, `*block = None`), and the card copies of a submission dropped by the landing's relay worker
//! (`Host::card_done`). A free does nothing the title waits for, so it can wait for a thread that has nothing else to do.
//!
//! [`give`] takes the value and drops it on the reaper's thread; the queue is bounded ([`DEPTH`]): the objects hold card memory
//! until they are dropped, so a full queue drops the value on the thread that gave it, as it did before. With the switch off
//! the value is dropped on the spot. Nothing is waited for, nothing is ordered: what is given is dead (nothing reads it
//! again), and dropping it later only holds its memory a little longer.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// The most values waiting: each may be a block of 64 MB of the card's memory, which stays allocated until it is dropped.
const DEPTH: usize = 16;

/// The most bytes waiting (as the givers say them: a pool block is 64 MB): the pool counts what it gave as free at once, so
/// what waits here is memory held past that point.
const MAX_BYTES: u64 = 256 << 20;

/// A value handed over to be dropped, and the bytes it holds (0: not known).
struct Held(Box<dyn Any>, u64);

// SAFETY: what is given is dropped, and nothing else is done with it: the objects are D3D12 objects, which are free-threaded
// (the same assumption the lane and the translators make for the lists and resources they hand over), or `Arc`s of such.
unsafe impl Send for Held {}

static QUEUE: Mutex<VecDeque<Held>> = Mutex::new(VecDeque::new());
/// The bytes of what waits in [`QUEUE`] (changed under its lock when put in, and by the thread when it takes one out).
static BYTES: AtomicU64 = AtomicU64::new(0);
static WAKE: Condvar = Condvar::new();
static THREAD: OnceLock<bool> = OnceLock::new();

/// Since the last frame-rate line: values queued, values dropped by the thread, nanoseconds of dropping, the longest drop (ns),
/// the most waiting at once, values dropped on the caller's thread because the queue was full.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const QUEUED: usize = 0;
const DROPPED: usize = 1;
const NS: usize = 2;
const LONGEST: usize = 3;
const MAX_DEPTH: usize = 4;
const FULL: usize = 5;

/// Tests: 1 on, 2 off, 0 as the variable says. Per THREAD (FLAKE8): the other tests of the crate (the pool's, the landing's)
/// give to the reaper too, and with a process-wide switch they put values in the queue the reaper tests were counting, and
/// took the queue's lock (`give` only tries it) in the instant a test gave: the value was then dropped on the test's thread.
#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Tests: whether the reaper's thread waits for work with nothing in its hands (set under the queue's lock, as it takes an item
/// or goes to sleep): then every drop it made is counted and it does not hold the lock.
#[cfg(test)]
static PARKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `VICTORY_DROP_REAPER=1` (off; live in the A/B).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    match FORCED.with(|f| f.get()) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag!("VICTORY_DROP_REAPER")
}

fn lock() -> std::sync::MutexGuard<'static, VecDeque<Held>> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the thread, if the switch is on (once). Called from places that hold no lock of the pools or the line (`pool::room`,
/// the landing's `card_done`): [`give`] never starts it, it may be called under a mutex and on the memory rescue's way.
pub(crate) fn start() {
    if on() {
        started();
    }
}

/// Starts the thread (once); whether there is one.
fn started() -> bool {
    *THREAD.get_or_init(|| {
        // (The queue never grows after this: `give` pushes at most `DEPTH`, so nothing allocates under its lock.)
        lock().reserve(DEPTH + 1);
        let spawned = std::thread::Builder::new().name("victory-reaper".to_string()).spawn(|| {
            lower_priority();
            loop {
                let item = {
                    let mut queue = lock();
                    loop {
                        if let Some(item) = queue.pop_front() {
                            #[cfg(test)]
                            PARKED.store(false, Relaxed);
                            break item;
                        }
                        #[cfg(test)]
                        PARKED.store(true, Relaxed);
                        queue = WAKE.wait(queue).unwrap_or_else(|e| e.into_inner());
                    }
                };
                BYTES.fetch_sub(item.1, Relaxed);
                let began = Instant::now();
                // (A drop that panics must not end the thread: the rest of what is given would never go.)
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(item)));
                let ns = began.elapsed().as_nanos() as u64;
                COUNTS[DROPPED].fetch_add(1, Relaxed);
                COUNTS[NS].fetch_add(ns, Relaxed);
                COUNTS[LONGEST].fetch_max(ns, Relaxed);
            }
        });
        match spawned {
            Ok(_) => true,
            Err(e) => {
                tracing::warn!(error = %e, "no thread to drop objects (VICTORY_DROP_REAPER): they are dropped where they are given");
                false
            }
        }
    })
}

#[cfg(windows)]
fn lower_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: this thread's own priority (THREAD_PRIORITY_BELOW_NORMAL).
    unsafe { SetThreadPriority(GetCurrentThread(), -1) };
}

#[cfg(not(windows))]
fn lower_priority() {}

/// Drops `value` on the reaper's thread (`VICTORY_DROP_REAPER=1`) once [`start`] has made it; else, or if the queue is full
/// (`DEPTH` values or `MAX_BYTES` bytes), or the queue's lock is taken, here and now. `bytes`: what the value holds (0: not
/// known). It boxes before it takes the lock and takes it with `try_lock`: it may be called on the way of the memory rescue
/// (which runs on the thread whose allocation failed, and may come back here), where nothing may wait or allocate under a lock.
pub(crate) fn give_sized<T: 'static>(value: T, bytes: u64) {
    if !on() || THREAD.get() != Some(&true) {
        drop(value);
        return;
    }
    let held = Held(Box::new(value), bytes);
    let mut queue = match QUEUE.try_lock() {
        Ok(queue) => queue,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            COUNTS[FULL].fetch_add(1, Relaxed);
            drop(held);
            return;
        }
    };
    if queue.len() >= DEPTH || (!queue.is_empty() && BYTES.load(Relaxed) + bytes > MAX_BYTES) {
        drop(queue);
        COUNTS[FULL].fetch_add(1, Relaxed);
        drop(held);
        return;
    }
    BYTES.fetch_add(bytes, Relaxed);
    queue.push_back(held);
    COUNTS[QUEUED].fetch_add(1, Relaxed);
    COUNTS[MAX_DEPTH].fetch_max(queue.len() as u64, Relaxed);
    drop(queue);
    WAKE.notify_one();
}

/// [`give_sized`] for a value whose bytes are not known.
pub(crate) fn give<T: 'static>(value: T) {
    give_sized(value, 0);
}

/// What is dropped when this goes, at the end of the scope that owns it, by [`give`]: for a function that returns from several
/// places and drops what it was given at its end.
pub(crate) struct Deferred<T: 'static>(Option<T>);

impl<T: 'static> Deferred<T> {
    pub(crate) fn new(value: T) -> Self {
        Deferred(Some(value))
    }
}

impl<T: 'static> Drop for Deferred<T> {
    fn drop(&mut self) {
        if let Some(value) = self.0.take() {
            give(value);
        }
    }
}

/// The line of the frame-rate report: what the reaper did since the last one, if it did anything or is on.
pub(crate) fn line(frames: f64) {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if !on() && c.iter().all(|&n| n == 0) {
        return;
    }
    let waiting = lock().len();
    let _ = frames;
    tracing::info!(
        "the reaper that drops objects whose drop is a kernel call (VICTORY_DROP_REAPER={}), in this window: queued {}, dropped {} in {:.1} ms (the longest {:.1} ms), at most {} waiting at once ({} waiting now), {} dropped by the thread that gave them because the queue was full",
        u8::from(on()),
        c[QUEUED],
        c[DROPPED],
        c[NS] as f64 / 1e6,
        c[LONGEST] as f64 / 1e6,
        c[MAX_DEPTH],
        waiting,
        c[FULL]
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::mpsc;
    use std::time::Duration;

    /// The tests share the queue, the thread and the counters.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    /// How long a test waits for the reaper's thread before it says it is stuck. A progress limit, not a speed one (FLAKE8): a
    /// loaded runner may take its time, a thread that never answers is still caught.
    const STALL: Duration = Duration::from_secs(120);

    /// A value that says on which thread it was dropped.
    struct Says(mpsc::Sender<String>);

    impl Drop for Says {
        fn drop(&mut self) {
            let _ = self
                .0
                .send(std::thread::current().name().unwrap_or("?").to_string());
        }
    }

    /// A value whose drop waits at a gate (so the thread is held inside a drop, and not in the queue's lock).
    struct Holds(Arc<(Mutex<bool>, Condvar)>);

    impl Drop for Holds {
        fn drop(&mut self) {
            let mut open = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*open {
                open = self.0.1.wait(open).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    fn open(gate: &Arc<(Mutex<bool>, Condvar)>) {
        *gate.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        gate.1.notify_all();
    }

    fn counts() -> Vec<u64> {
        COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect()
    }

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let began = Instant::now();
        while !done() {
            assert!(began.elapsed() < STALL, "stuck waiting for {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits until the reaper's thread has nothing in its hands: the queue is empty and the thread sleeps, so every drop it made is
    /// counted and it does not touch the queue's lock. A test that gives while the thread is still on its way back to sleep would
    /// have its `try_lock` refused (it then drops the value on its own thread, by design): the flake this is here for.
    fn idle() {
        wait_until("the reaper to be idle", || {
            lock().is_empty() && PARKED.load(Relaxed)
        });
    }

    /// Waits until the thread has taken what was given and is inside its drop.
    fn taken() {
        wait_until("the reaper to take a value", || lock().is_empty());
    }

    fn force(on: u8) {
        FORCED.with(|f| f.set(on));
    }

    fn here() -> String {
        std::thread::current().name().unwrap_or("?").to_string()
    }

    #[test]
    fn off_it_drops_where_it_is_given() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        force(2);
        idle_if_started();
        counts();
        let (tx, rx) = mpsc::channel();
        give(Says(tx));
        assert_eq!(rx.try_recv().unwrap(), here());
        assert!(counts().iter().all(|&n| n == 0), "nothing is counted off");
    }

    /// For a test that does not start the thread: waits for it only if an earlier test did.
    fn idle_if_started() {
        if THREAD.get() == Some(&true) {
            idle();
        }
    }

    #[test]
    fn on_it_drops_on_its_own_thread_and_counts() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        force(1);
        start();
        idle();
        counts();
        // One at a time, the thread asleep at each give: nothing else touches the queue, so every value goes to the thread, and
        // the count is exact (a drop is counted after it is made: `idle` waits for that).
        let (tx, rx) = mpsc::channel();
        for _ in 0..4 {
            give(Says(tx.clone()));
            assert_eq!(rx.recv_timeout(STALL).unwrap(), "victory-reaper");
            idle();
        }
        let c = counts();
        assert_eq!(c[QUEUED], 4, "{c:?}");
        assert_eq!(c[DROPPED], 4, "{c:?}");
        assert_eq!(c[MAX_DEPTH], 1, "{c:?}");
        assert_eq!(c[FULL], 0, "{c:?}");
        // Four waiting at once (the thread held inside a first drop, so it does not touch the queue's lock while they are
        // given): all four are dropped on the thread, and the most waiting at once was four.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        give(Holds(gate.clone()));
        taken();
        for _ in 0..4 {
            give(Says(tx.clone()));
        }
        assert_eq!(lock().len(), 4);
        assert!(rx.try_recv().is_err(), "they wait for the thread");
        open(&gate);
        for _ in 0..4 {
            assert_eq!(rx.recv_timeout(STALL).unwrap(), "victory-reaper");
        }
        idle();
        let c = counts();
        assert_eq!(c[QUEUED], 5, "{c:?}");
        assert_eq!(c[DROPPED], 5, "{c:?}");
        assert_eq!(c[MAX_DEPTH], 4, "{c:?}");
        assert_eq!(c[FULL], 0, "{c:?}");
    }

    #[test]
    fn a_full_queue_drops_on_the_giver_and_nothing_is_lost() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        force(1);
        start();
        idle();
        counts();
        // The thread is held in the first drop, so what comes after waits in the queue, and what does not fit is dropped here.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        give(Holds(gate.clone()));
        // (Wait until the thread has taken it: the queue is then empty and the thread is inside the drop.)
        taken();
        let (tx, rx) = mpsc::channel();
        for _ in 0..DEPTH + 3 {
            give(Says(tx.clone()));
        }
        // 3 did not fit: they were dropped here, at once.
        let mut at_home = 0;
        while let Ok(name) = rx.try_recv() {
            assert_eq!(name, here());
            at_home += 1;
        }
        assert_eq!(at_home, 3);
        assert_eq!(lock().len(), DEPTH);
        // Open the gate: the rest goes, on the thread.
        open(&gate);
        for _ in 0..DEPTH {
            assert_eq!(rx.recv_timeout(STALL).unwrap(), "victory-reaper");
        }
        idle();
        let c = counts();
        assert_eq!(c[FULL], 3);
        assert_eq!(c[MAX_DEPTH], DEPTH as u64);
    }

    #[test]
    fn a_deferred_value_goes_to_the_reaper_when_the_scope_ends_by_any_way() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        force(1);
        start();
        idle();
        counts();
        let (tx, rx) = mpsc::channel();
        let scope = |tx: mpsc::Sender<String>, leave_early: bool| {
            let _later = Deferred::new(Says(tx));
            if leave_early {
                return 1;
            }
            2
        };
        // (One after the other, the thread asleep at each: a give that finds the thread on its way to the queue's lock is
        // dropped at home, by design.)
        assert_eq!(scope(tx.clone(), true), 1);
        assert_eq!(rx.recv_timeout(STALL).unwrap(), "victory-reaper");
        idle();
        assert_eq!(scope(tx, false), 2);
        assert_eq!(rx.recv_timeout(STALL).unwrap(), "victory-reaper");
        idle();
        let c = counts();
        assert_eq!((c[QUEUED], c[DROPPED], c[FULL]), (2, 2, 0), "{c:?}");
    }

    #[test]
    fn the_bytes_bound_the_queue_too_and_a_queue_taken_is_not_waited_for() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        force(1);
        start();
        idle();
        counts();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        give(Holds(gate.clone()));
        taken();
        let (tx, rx) = mpsc::channel();
        let at_home = here();
        // 200 MB is queued; 100 MB more would pass 256 MB: dropped here.
        give_sized(Says(tx.clone()), 200 << 20);
        give_sized(Says(tx.clone()), 100 << 20);
        assert_eq!(rx.try_recv().unwrap(), at_home);
        assert!(rx.try_recv().is_err(), "the first one waits");
        // A small one still fits.
        give_sized(Says(tx.clone()), 1 << 20);
        assert!(rx.try_recv().is_err());
        // The queue's lock taken by somebody: the value is dropped here, not waited for.
        {
            let _taken = lock();
            give(Says(tx.clone()));
        }
        assert_eq!(rx.try_recv().unwrap(), at_home);
        open(&gate);
        for _ in 0..2 {
            assert_eq!(rx.recv_timeout(STALL).unwrap(), "victory-reaper");
        }
        // (The thread takes the bytes out when it takes the value, and counts the drop after it: idle is both.)
        idle();
        assert_eq!(BYTES.load(Relaxed), 0);
        let c = counts();
        assert_eq!(c[FULL], 2);
    }
}

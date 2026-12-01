//! Driver objects made ahead (`VICTORY_DRIVER_AHEAD=1`, off by default; FIRSTBIND1).
//!
//! The list translators of a cutscene's entry stall are blocked in the NVIDIA driver, not computing: 10 of 24 samples (STUCK
//! dumps 2 s into the stall, premake1.md section 7) were in the one critical section of `nvwgf2umx` that every object's
//! creation takes, 4 of them in `uav_buffer` (the card's 256-byte budget buffer of an indirect batch, `make_card_budget`)
//! and 3 in `new_list_of` (a command allocator and a list). Eight threads creating objects at once wait for each other there.
//!
//! The objects do not depend on what the title does, so a thread of ours makes them while nothing needs them (the seconds
//! the title spends recording, the whole of the game before the cutscene) and a list that needs one takes it from a shelf:
//! the lock is still held for each creation, but by one thread off the critical path, and the translator finds the object
//! made. A shelf that is empty is no wait: the caller makes the object itself, as before, so this can only move the cost.
//! What is kept on a shelf: command allocators with a list open on them (direct and compute, as `make_list` makes them) and
//! the budget buffers (256 bytes in the card's memory, in the common state, as `uav_buffer` gives them).
//!
//! `VICTORY_DRIVER_AHEAD_LISTS=<n>` sets the direct shelf (default 64); the compute shelf holds a quarter of it and the
//! budget shelf as many as the direct one.

use super::{Host, host};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, Once, OnceLock};
use std::time::Duration;
use windows::Win32::Graphics::Direct3D12::*;

/// An allocator and the list open on it.
pub(super) type Pair = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Whether the driver's objects are made ahead (`VICTORY_DRIVER_AHEAD=1`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DRIVER_AHEAD").is_some_and(|v| v == "1"))
}

/// The objects of one kind that are made and not yet taken.
struct Shelf<T> {
    items: Mutex<Vec<T>>,
    /// How many the helper keeps on it.
    target: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl<T> Shelf<T> {
    const fn new() -> Self {
        Self {
            items: Mutex::new(Vec::new()),
            target: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// The last one put, if any, counted as a hit or a miss, and how many are left: one lock.
    fn take(&self) -> (Option<T>, usize) {
        let (got, left) = {
            let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
            (items.pop(), items.len())
        };
        let count = if got.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        count.fetch_add(1, Relaxed);
        (got, left)
    }

    /// Whether `left` objects are under half the target: the helper is asked to come now.
    fn low(&self, left: usize) -> bool {
        left < self.target.load(Relaxed) / 2
    }

    /// Stops keeping objects of this kind (the helper could not make one).
    fn disable(&self) {
        self.target.store(0, Relaxed);
    }

    fn put(&self, item: T) {
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(item);
    }

    /// How many are on it.
    fn len(&self) -> usize {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Whether it holds fewer than its target.
    fn wants(&self) -> bool {
        self.len() < self.target.load(Relaxed)
    }

    /// (hits, misses) since the last call.
    fn counts(&self) -> (u64, u64) {
        (self.hits.swap(0, Relaxed), self.misses.swap(0, Relaxed))
    }
}

static DIRECT: Shelf<Pair> = Shelf::new();
static COMPUTE: Shelf<Pair> = Shelf::new();
static BUDGETS: Shelf<ID3D12Resource> = Shelf::new();

/// What the helper waits on between rounds; a taker that finds a shelf low wakes it.
static WAKE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// How long the helper sleeps when every shelf is full (a wake-up can be missed: this bounds it).
const REST: Duration = Duration::from_millis(250);

/// The pause after each object, so that the title's threads are served between two creations.
const GAP: Duration = Duration::from_micros(300);

fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let direct = std::env::var("VICTORY_DRIVER_AHEAD_LISTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .min(1024);
        DIRECT.target.store(direct, Relaxed);
        COMPUTE.target.store(direct / 4, Relaxed);
        BUDGETS.target.store(direct, Relaxed);
        if std::thread::Builder::new()
            .name("victory-driver-ahead".into())
            .spawn(run)
            .is_err()
        {
            tracing::warn!("the thread that makes the driver's objects ahead did not start");
        }
    });
}

/// An allocator and a list open on it, of the compute type if `compute`: as `make_list` makes them.
pub(super) fn pair(host: &Host, compute: bool) -> windows::core::Result<Pair> {
    let kind = if compute {
        D3D12_COMMAND_LIST_TYPE_COMPUTE
    } else {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    };
    // SAFETY: plain object creation.
    unsafe {
        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind)?;
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, kind, &allocator, None)?;
        Ok((allocator, list))
    }
}

/// A pair made ahead, if the shelf has one (`None`: off, or the shelf is empty: make one).
pub(super) fn list(compute: bool) -> Option<Pair> {
    if !on() {
        return None;
    }
    start();
    let shelf = if compute { &COMPUTE } else { &DIRECT };
    let (got, left) = shelf.take();
    if shelf.low(left) {
        wake();
    }
    got
}

/// A budget buffer made ahead, if the shelf has one.
pub(super) fn budget() -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    start();
    let (got, left) = BUDGETS.take();
    if BUDGETS.low(left) {
        wake();
    }
    got
}

/// Whether the helper waits on [`WAKE`] now: a taker notifies only then (a notify is a call into the kernel; the helper
/// that is making an object finds the shelf short when it looks again, and one that is about to sleep wakes by [`REST`]).
static SLEEPING: AtomicBool = AtomicBool::new(false);

fn wake() {
    if SLEEPING.load(Relaxed) {
        WAKE.1.notify_one();
    }
}

/// The helper: one object at a time, the shelf with the most missing first, until none is short; then it rests. An
/// object of one kind that cannot be made (the VRAM guard refuses a budget buffer, say) stops that kind only.
fn run() {
    let Some(host) = host() else { return };
    let began = std::time::Instant::now();
    let mut said = began;
    let mut made = 0u64;
    loop {
        // (Before the work and the rest alike: a run whose shelves stay full says its hits too.)
        if said.elapsed() >= Duration::from_secs(10) {
            said = std::time::Instant::now();
            let ((dh, dm), (ch, cm), (bh, bm)) =
                (DIRECT.counts(), COMPUTE.counts(), BUDGETS.counts());
            tracing::info!(
                made,
                direct_hits = dh,
                direct_misses = dm,
                compute_hits = ch,
                compute_misses = cm,
                budget_hits = bh,
                budget_misses = bm,
                at_s = began.elapsed().as_secs(),
                "driver objects made ahead (VICTORY_DRIVER_AHEAD), the takes since the last of these lines"
            );
        }
        if [&DIRECT.target, &COMPUTE.target]
            .iter()
            .all(|t| t.load(Relaxed) == 0)
            && (BUDGETS.target.load(Relaxed) == 0 || !budgets_wanted())
        {
            return;
        }
        let made_one = if DIRECT.wants() {
            make_pair(host, false, &DIRECT)
        } else if COMPUTE.wants() {
            make_pair(host, true, &COMPUTE)
        } else if BUDGETS.wants() && budgets_wanted() {
            match host.uav_buffer(256) {
                Some(buffer) => {
                    BUDGETS.put(buffer);
                    true
                }
                None => {
                    tracing::warn!(
                        "a budget buffer could not be made ahead: those are made by the lists from now on"
                    );
                    BUDGETS.disable();
                    false
                }
            }
        } else {
            let guard = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            SLEEPING.store(true, Relaxed);
            let _ = WAKE.1.wait_timeout(guard, REST);
            SLEEPING.store(false, Relaxed);
            continue;
        };
        if made_one {
            made += 1;
            std::thread::sleep(GAP);
        }
    }
}

/// Makes a pair for `shelf`; whether it could (when it could not, the shelf is given up: lists make their own).
fn make_pair(host: &Host, compute: bool, shelf: &Shelf<Pair>) -> bool {
    match pair(host, compute) {
        Ok(pair) => {
            shelf.put(pair);
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, compute, "a command list could not be made ahead: those are made by the callers from now on");
            shelf.disable();
            false
        }
    }
}

/// Whether lists take the card's budget buffer from the shelf: only where `make_card_budget` makes one of its own.
fn budgets_wanted() -> bool {
    super::card_budget() && !super::trim::budget_shared()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shelf gives each object once, the last put first, and counts what it could and could not give.
    #[test]
    fn a_shelf_gives_each_object_once_and_counts() {
        let shelf: Shelf<u32> = Shelf::new();
        shelf.target.store(4, Relaxed);
        assert!(shelf.wants() && shelf.low(0));
        assert_eq!(shelf.take(), (None, 0));
        for i in 0..4 {
            shelf.put(i);
        }
        assert!(!shelf.wants());
        assert_eq!(shelf.take(), (Some(3), 3));
        let (got, left) = shelf.take();
        assert_eq!((got, left), (Some(2), 2));
        assert!(
            shelf.wants() && !shelf.low(left),
            "two of four: not under half"
        );
        let (got, left) = shelf.take();
        assert_eq!((got, left), (Some(1), 1));
        assert!(shelf.low(left));
        assert_eq!(shelf.counts(), (3, 1));
        assert_eq!(shelf.counts(), (0, 0));
        // A kind that cannot be made is given up: nothing is wanted, and it is not low either.
        shelf.disable();
        assert!(!shelf.wants() && !shelf.low(0));
    }

    /// A helper filling a shelf while threads take from it: nothing is given twice or lost, and the ones that find it empty
    /// are only counted.
    #[test]
    fn takers_and_a_filler_share_a_shelf_without_loss() {
        static SHELF: Shelf<u32> = Shelf::new();
        const TOTAL: u32 = 4000;
        SHELF.target.store(16, Relaxed);
        let taken = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut next = 0;
                while next < TOTAL {
                    if SHELF.wants() {
                        SHELF.put(next);
                        next += 1;
                    } else {
                        std::thread::yield_now();
                    }
                }
            });
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    while mine.len() < (TOTAL / 4) as usize {
                        match SHELF.take().0 {
                            Some(x) => mine.push(x),
                            None => std::thread::yield_now(),
                        }
                    }
                    taken.lock().unwrap().extend(mine);
                });
            }
        });
        let mut all = taken.into_inner().unwrap();
        all.sort_unstable();
        assert_eq!(all, (0..TOTAL).collect::<Vec<_>>());
        assert_eq!(SHELF.counts().0, u64::from(TOTAL));
    }
}

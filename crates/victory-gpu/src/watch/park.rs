//! `VICTORY_GUARD_PARK=<microseconds>`: a title thread that wrote a block another thread is already opening goes to sleep on
//! the block's slot, not on the guards' stripe, and is woken by the opener the moment it is done (GUARD2).
//!
//! What a faulting thread waits for. A write to a guarded block ends in the handler, which takes the stripe of the block (and
//! of its other views), changes the block's protection (~15 us, the whole of what the opener holds the stripe for), notes it
//! written and lets go. In a burst (the title's job threads write their constants at the same instants: 12 threads, 290
//! opening faults and 110 more a frame) the stripe is one queue: every thread behind the first sleeps in the lock's queue, is
//! woken one at a time as each holder lets go, and takes its turn to find, 110 times a frame, that the block it wrote was
//! opened by the thread ahead of it (`a write to a block open already`: 290 us of waiting each, TITLE6-D1). Those waits are
//! the queue, not the work: the work was done by the first thread of the block.
//!
//! The first thread to enter the handler for a block says so (`Opening::enter`, a count in the block's slot). A thread that
//! comes in while the count is not zero knows another is opening the block, and does not queue for the stripe: it looks at
//! the block, then sleeps on the slot's word (`WaitOnAddress`) until the opener leaves the handler (the opener wakes every
//! thread asleep on the slot, once, in parallel, as it leaves, which is after the block is open: the change of protection
//! and the bookkeeping come first), and goes on without ever taking the stripe if the block is open. If it is not (the
//! opener found it open already, or failed, or the slot is shared with another block), or the time given is up, the thread
//! goes on to the stripe as it would have: the wait changes nothing of what the guards decide, it only changes where a
//! thread waits. It does not hold a stripe or any other lock of ours while it sleeps.
//!
//! Safe by construction: the thread returns from the handler (the title's write goes on) only when the block is not
//! guarded and is writable, exactly as the path that finds it open does; everything else is left to the stripe.

use std::sync::atomic::{
    AtomicU32, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Threading::{WaitOnAddress, WakeByAddressAll};

/// Slots; a block's is a hash of its number (blocks that share one only wake each other for nothing).
const SLOTS: usize = 4096;

/// What threads in the handler have to say about the blocks of a slot.
#[repr(align(16))]
struct Slot {
    /// Threads in the handler on a block of the slot (the opener, and those that sleep behind it).
    intent: AtomicU32,
    /// Threads asleep (or about to be) on `seq`.
    parked: AtomicU32,
    /// What they sleep on; changes when a thread leaves the handler while some are asleep.
    seq: AtomicU32,
}

static TABLE: [Slot; SLOTS] = [const { Slot { intent: AtomicU32::new(0), parked: AtomicU32::new(0), seq: AtomicU32::new(0) } }; SLOTS];

/// Since the last line of the log: threads that went to sleep behind another, those the opener's block was open for when they
/// woke, those that found nobody opening it any more, those that ran out of time, ns slept.
pub(super) static PARKS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn slot_index(block: usize) -> usize {
    ((block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % SLOTS
}

fn slot_of(block: usize) -> &'static Slot {
    &TABLE[slot_index(block)]
}

/// `VICTORY_GUARD_PARK`: the microseconds a thread that wrote a block another thread is opening may sleep behind that thread
/// (0: it queues for the stripe, as before; at most 5000).
pub(super) fn park_us() -> u64 {
    #[cfg(test)]
    {
        super::lean::EXTRA_IN_TEST.get().park_us
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_GUARD_PARK", u64, |v| {
            v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0).min(5000)
        })
    }
}

/// This thread is in the handler for a block until it is dropped; if it is the last to leave the block's slot while
/// some thread sleeps on it, or any leaves, those are woken.
pub(super) struct Opening {
    slot: &'static Slot,
    others: bool,
}

impl Opening {
    pub(super) fn enter(block: usize) -> Opening {
        let slot = slot_of(block);
        let before = slot.intent.fetch_add(1, SeqCst);
        Opening { slot, others: before > 0 }
    }

    /// Whether another thread was in the handler for a block of the slot when this one came in.
    pub(super) fn others(&self) -> bool {
        self.others
    }

    /// Sleeps behind the other threads of the slot for at most `limit`: whether `is_open` said the block was open (the thread
    /// asked for nothing and has nothing more to do). False: nobody else is in the handler for the slot any more, or the time
    /// is up, or the block is not open: the thread takes the stripe as it would have.
    pub(super) fn park(&self, limit: Duration, is_open: impl Fn() -> bool) -> bool {
        let began = Instant::now();
        // (A few looks first: the opener is mostly done in the time it takes to get this far.)
        for _ in 0..64 {
            if is_open() {
                PARKS[1].fetch_add(1, Relaxed);
                return true;
            }
            std::hint::spin_loop();
        }
        // (Before the first look at the word: the opener that leaves after this looks at `parked` and sees it.)
        self.slot.parked.fetch_add(1, SeqCst);
        let result = loop {
            let seen = self.slot.seq.load(SeqCst);
            if is_open() {
                PARKS[1].fetch_add(1, Relaxed);
                break true;
            }
            // (Nobody is left in the handler for the slot but threads asleep like this one, which are counted in `intent` and in
            // `parked` both: nobody is opening the block. Two sleepers behind an opener that left would each have counted the
            // other as the opener and waited to their limits.)
            if self.slot.intent.load(SeqCst) <= self.slot.parked.load(SeqCst) {
                PARKS[2].fetch_add(1, Relaxed);
                break false;
            }
            let left = limit.saturating_sub(began.elapsed());
            if left.is_zero() {
                PARKS[3].fetch_add(1, Relaxed);
                break false;
            }
            sleep_on(&self.slot.seq, seen, left.min(Duration::from_millis(2)));
        };
        self.slot.parked.fetch_sub(1, SeqCst);
        PARKS[0].fetch_add(1, Relaxed);
        PARKS[4].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        result
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        self.slot.intent.fetch_sub(1, SeqCst);
        // (After the count, before the look at the sleepers: one that begins to sleep after this look sees the count.)
        if self.slot.parked.load(SeqCst) > 0 {
            self.slot.seq.fetch_add(1, SeqCst);
            // SAFETY: wakes the threads asleep on the word.
            unsafe { WakeByAddressAll(self.slot.seq.as_ptr().cast_const().cast()) };
        }
    }
}

/// Sleeps while `word` is `seen`, for at most `limit` (at least a millisecond; it may return at any time: the callers look
/// again).
fn sleep_on(word: &AtomicU32, seen: u32, limit: Duration) {
    let ms = limit.as_millis().clamp(1, 2) as u32;
    // SAFETY: waits for the word to be other than `seen`.
    unsafe {
        WaitOnAddress(word.as_ptr().cast_const().cast(), (&raw const seen).cast(), size_of::<u32>(), ms);
    }
}

/// The counts since the last call, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) -> String {
    let frames = frames.max(1.0);
    let v: [u64; 5] = std::array::from_fn(|i| PARKS[i].swap(0, Relaxed));
    format!(
        "faults that slept behind the thread opening their block in place of the stripe (VICTORY_GUARD_PARK={}): {:.1} a frame, {:.1} found it open, {:.1} found nobody opening it, {:.1} ran out of time, {:.2} ms a frame slept",
        park_us(),
        v[0] as f64 / frames,
        v[1] as f64 / frames,
        v[2] as f64 / frames,
        v[3] as f64 / frames,
        v[4] as f64 / 1e6 / frames
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    /// A block of its own slot for each use (the slots are shared by every test of the process: a test that shared one would
    /// count another's thread among the opener's company).
    fn fresh() -> usize {
        static USED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
        let mut block = 0x7a00_0001 + used.len() * 7919;
        while used.contains(&slot_index(block)) {
            block += 1;
        }
        used.push(slot_index(block));
        block
    }

    #[test]
    fn the_first_thread_in_has_no_company_and_the_next_has() {
        let b = fresh();
        let first = Opening::enter(b);
        assert!(!first.others());
        let second = Opening::enter(b);
        assert!(second.others());
        drop(first);
        // The count is of the slot: a third one comes in while the second is.
        let third = Opening::enter(b);
        assert!(third.others());
        drop((second, third));
        let alone = Opening::enter(b);
        assert!(!alone.others());
    }

    #[test]
    fn a_thread_that_sleeps_behind_another_wakes_when_it_has_opened_the_block_and_leaves() {
        let b = fresh();
        let open = AtomicBool::new(false);
        let opener = Opening::enter(b);
        let began = Instant::now();
        std::thread::scope(|s| {
            let sleeper = s.spawn(|| {
                let behind = Opening::enter(b);
                assert!(behind.others());
                let found = behind.park(Duration::from_secs(5), || open.load(SeqCst));
                (found, Instant::now())
            });
            // (Long enough for it to be asleep.)
            std::thread::sleep(Duration::from_millis(60));
            open.store(true, SeqCst);
            let left = Instant::now();
            drop(opener);
            let (found, woke) = sleeper.join().unwrap();
            assert!(found, "the block was open when it woke");
            assert!(woke.duration_since(left) < Duration::from_millis(500), "woken by the opener, not by the clock: {:?}", woke.duration_since(left));
        });
        assert!(began.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn a_thread_that_finds_nobody_opening_the_block_goes_on_at_once_and_one_that_is_kept_waiting_gives_up_at_its_limit() {
        let (b, c) = (fresh(), fresh());
        // The opener leaves without opening: the sleeper is told no, at once.
        let opener = Opening::enter(b);
        std::thread::scope(|s| {
            let sleeper = s.spawn(|| {
                let behind = Opening::enter(b);
                let began = Instant::now();
                let found = behind.park(Duration::from_secs(5), || false);
                (found, began.elapsed())
            });
            std::thread::sleep(Duration::from_millis(60));
            drop(opener);
            let (found, took) = sleeper.join().unwrap();
            assert!(!found);
            assert!(took < Duration::from_secs(2), "{took:?}");
        });
        // An opener that stays and never opens it: the sleeper gives up at its limit and no later.
        let opener = Opening::enter(c);
        let behind = Opening::enter(c);
        let began = Instant::now();
        assert!(!behind.park(Duration::from_millis(30), || false));
        let took = began.elapsed();
        assert!(took >= Duration::from_millis(25) && took < Duration::from_secs(2), "{took:?}");
        drop((behind, opener));
    }

    #[test]
    fn sleepers_do_not_count_each_other_as_the_opener() {
        // Two threads behind an opener that leaves without opening the block: both are told no at once (REVIEW51 S2-2: each
        // counted the other and waited to its limit).
        let b = fresh();
        let opener = Opening::enter(b);
        let ready = AtomicU32::new(0);
        std::thread::scope(|s| {
            let sleepers: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        let behind = Opening::enter(b);
                        ready.fetch_add(1, SeqCst);
                        let began = Instant::now();
                        let found = behind.park(Duration::from_secs(10), || false);
                        (found, began.elapsed())
                    })
                })
                .collect();
            while ready.load(SeqCst) < 2 {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(100));
            drop(opener);
            for sleeper in sleepers {
                let (found, took) = sleeper.join().unwrap();
                assert!(!found);
                assert!(took < Duration::from_secs(3), "waited to its limit: {took:?}");
            }
        });
        // An opener that stays: two sleepers both wait for it, to their limit.
        let c = fresh();
        let opener = Opening::enter(c);
        std::thread::scope(|s| {
            let sleepers: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        let behind = Opening::enter(c);
                        let began = Instant::now();
                        let found = behind.park(Duration::from_millis(60), || false);
                        (found, began.elapsed())
                    })
                })
                .collect();
            for sleeper in sleepers {
                let (found, took) = sleeper.join().unwrap();
                assert!(!found);
                assert!(took >= Duration::from_millis(50), "gave up with the opener still there: {took:?}");
            }
        });
        drop(opener);
    }

    #[test]
    fn a_block_that_is_open_when_the_thread_looks_costs_no_sleep() {
        let b = fresh();
        let opener = Opening::enter(b);
        let behind = Opening::enter(b);
        let began = Instant::now();
        assert!(behind.park(Duration::from_secs(5), || true));
        assert!(began.elapsed() < Duration::from_millis(500));
        drop((behind, opener));
    }

    #[test]
    fn many_sleepers_are_all_woken_by_the_one_that_leaves() {
        let b = fresh();
        let open = AtomicBool::new(false);
        let opener = Opening::enter(b);
        let woken = AtomicU32::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let behind = Opening::enter(b);
                    if behind.park(Duration::from_secs(10), || open.load(SeqCst)) {
                        woken.fetch_add(1, SeqCst);
                    }
                });
            }
            std::thread::sleep(Duration::from_millis(100));
            open.store(true, SeqCst);
            drop(opener);
        });
        assert_eq!(woken.load(SeqCst), 8);
    }
}

//! The title's write faults on guarded view memory, taken in fewer and cheaper
//! trips (all off unless asked for, and live in the A/B):
//!
//! - `VICTORY_FAULT_AROUND=<n>`: a fault opens, with the block that faulted,
//!   up to `n - 1` blocks beside it that are read-only by our hand and that
//!   the title wrote in this frame or the one before ([`plan`]), in one change of
//!   protection ([`runs_of`]). `1` only batches the blocks an opening has
//!   (a kernel write's range); `0` and unset: one fault, one block, as before.
//! - `VICTORY_FAULT_SPIN=<microseconds>`: a title thread that faults on a
//!   stripe another thread holds looks for it again for that long before it
//!   sleeps on it ([`spin_for`]).
//! - `VICTORY_GUARD_HANDOFF=<microseconds>`: a helper that lets go of its stripes between two runs of blocks
//!   (`Guards::again`) waits, up to that long, for the threads asleep or spinning on them to take them first
//!   ([`hand_off`]).
//! - `VICTORY_ALIAS_BATCH=1`: the other views of a run of blocks are made
//!   read-only by one change of protection for each run of them that lies
//!   side by side (`super::cover_batched`).
//!
//! Why. A frame of the world has some 316 write faults on guarded blocks, and
//! each costs a change of protection (24 us on average, with all the
//! process's page faults and protection changes queueing for the same kernel
//! locks), a trip through the guards' stripes (190 us of waiting on average
//! for those that had to wait, 210 a frame) and our handler's own work. The
//! blocks that fault are nearly the same ones every frame, in runs: the title
//! writes the constants and the records of its lists in arrays. A block opened
//! beside the one that faulted is told as written at the next asking whether
//! it was written or not (it costs a copy of 64 KiB when it was not), and is
//! guarded again then, so nothing is missed.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The switches, for a test that sets them for the thread it runs on.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct Lean {
    pub(crate) around: usize,
    pub(crate) spin_us: u64,
    pub(crate) batch: bool,
    pub(crate) handoff_us: u64,
}

#[cfg(test)]
impl Lean {
    pub(crate) const OFF: Lean = Lean {
        around: 0,
        spin_us: 0,
        batch: false,
        handoff_us: 0,
    };
}

#[cfg(test)]
thread_local! {
    /// What the switches are for the faults and askings of this thread.
    pub(crate) static LEAN_IN_TEST: Cell<Lean> = const { Cell::new(Lean::OFF) };
}

#[cfg(test)]
thread_local! {
    /// The memory (block ranges, past the last) a test's threads own: a fault opens beside its block only blocks of
    /// these (none given: any). The tests of the guards run side by side in one process, their views lie next to each
    /// other, each thread works in its own mode of the guards (stripes, the one lock) and the block bits are
    /// global: a fault that opened the hot blocks beside its own, in another test's view, would do so under locks that
    /// test's threads do not hold, and race with them (a block made read-only and noted, or opened, by both: noted
    /// guarded and clean while writable, so that the title's writes are not told). In the title all threads share
    /// one mode (changed only through the gate), so there the blocks beside are always under the same locks.
    pub(crate) static OWN_IN_TEST: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether a fault may open `block` beside its own (in a test: only memory the test owns).
fn may_open(block: usize) -> bool {
    #[cfg(test)]
    {
        OWN_IN_TEST.with(|own| {
            let own = own.borrow();
            own.is_empty() || own.iter().any(|&(first, past)| (first..past).contains(&block))
        })
    }
    #[cfg(not(test))]
    {
        let _ = block;
        true
    }
}

/// `VICTORY_FAULT_AROUND`: the most blocks a fault opens (0: one).
pub(super) fn around() -> usize {
    #[cfg(test)]
    {
        LEAN_IN_TEST.get().around
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_FAULT_AROUND", usize, |v| {
            v.and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0)
                .min(super::UNIT)
        })
    }
}

/// `VICTORY_FAULT_SPIN`: microseconds a faulting thread looks for a stripe before it sleeps on it.
pub(super) fn spin_us() -> u64 {
    #[cfg(test)]
    {
        LEAN_IN_TEST.get().spin_us
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_FAULT_SPIN", u64, |v| {
            v.and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
                .min(1000)
        })
    }
}

/// `VICTORY_ALIAS_BATCH`: the other views of a run of blocks are guarded in one call for each run of them.
pub(super) fn alias_batch() -> bool {
    #[cfg(test)]
    {
        LEAN_IN_TEST.get().batch
    }
    #[cfg(not(test))]
    {
        crate::ab::live_flag!("VICTORY_ALIAS_BATCH")
    }
}

thread_local! {
    /// Whether this thread is in the write-fault handler.
    static FAULTING: Cell<bool> = const { Cell::new(false) };
}

/// This thread is in the fault handler until it is dropped.
pub(super) struct Faulting(bool);

impl Faulting {
    pub(super) fn enter() -> Faulting {
        Faulting(FAULTING.replace(true))
    }
}

impl Drop for Faulting {
    fn drop(&mut self) {
        FAULTING.set(self.0);
    }
}

/// Whether this thread is in the fault handler.
pub(super) fn faulting() -> bool {
    FAULTING.get()
}

/// The stripe `lock`, if it is free within [`spin_us`] of looking for it again and again; none if the thread is
/// not in the fault handler, or the time is up (it sleeps on the lock then, as before).
pub(super) fn spin_for(stripe: usize, lock: &'static Mutex<()>) -> Option<MutexGuard<'static, ()>> {
    if !faulting() {
        return None;
    }
    let us = spin_us();
    if us == 0 {
        return None;
    }
    // (A thread that lets go of the stripe for the waiters, `hand_off`, knows this one is one.)
    let _waiting = Waiting::on(stripe);
    let began = Instant::now();
    let limit = Duration::from_micros(us);
    loop {
        for _ in 0..32 {
            std::hint::spin_loop();
        }
        if let Ok(guard) = lock.try_lock() {
            super::faultstat::spun(true, began.elapsed());
            return Some(guard);
        }
        if began.elapsed() >= limit {
            super::faultstat::spun(false, began.elapsed());
            return None;
        }
    }
}

/// `VICTORY_GUARD_HANDOFF`: the most microseconds a thread that lets go of its stripes between two pieces of work waits for
/// the threads that want them (0: it takes them again at once, as before).
pub(super) fn handoff_us() -> u64 {
    #[cfg(test)]
    {
        LEAN_IN_TEST.get().handoff_us
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_GUARD_HANDOFF", u64, |v| {
            v.and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
                .min(5000)
        })
    }
}

/// Threads that wait for a stripe (asleep on its lock, or looking for it again and again), a count each.
static WAITING: [AtomicU32; super::STRIPES] = [const { AtomicU32::new(0) }; super::STRIPES];

/// This thread wants stripe `stripe` and has not got it, until it is dropped (it is dropped once the lock is taken).
pub(super) struct Waiting(usize);

impl Waiting {
    pub(super) fn on(stripe: usize) -> Waiting {
        let stripe = stripe.min(super::STRIPES - 1);
        WAITING[stripe].fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Waiting(stripe)
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        WAITING[self.0].fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Waits until `waiting` is 0 or `limit` is up (it looks, spins a little, then gives its turn away): whether it is 0.
/// The one that holds a lock and lets it go to take it again at once (a mutex is not handed over: the thread that was
/// woken finds it taken again and sleeps anew) waits here for the ones that want it to have had it.
pub(super) fn wait_for_none(waiting: &AtomicU32, limit: Duration) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    if waiting.load(Acquire) == 0 {
        return true;
    }
    let began = Instant::now();
    for _ in 0..64 {
        std::hint::spin_loop();
        if waiting.load(Acquire) == 0 {
            return true;
        }
    }
    loop {
        // (Its own turn, so that a thread that has just been woken, and wants a processor, may have this one.)
        std::thread::yield_now();
        if waiting.load(Acquire) == 0 {
            return true;
        }
        if began.elapsed() >= limit {
            return false;
        }
    }
}

/// A thread has let go of the stripes of `mask` and is to take them again: it gives the threads that wait for any of
/// them the time (at most [`handoff_us`] in all) to take them first. Not in the fault handler (the title's own threads
/// never delay themselves).
pub(super) fn hand_off(mask: u64) {
    let us = handoff_us();
    if us == 0 || mask == 0 || faulting() {
        return;
    }
    hand_off_in(&WAITING, mask, Duration::from_micros(us));
}

/// [`hand_off`] over the counts in `table` (a test's own), for at most `limit` in all.
fn hand_off_in(table: &[AtomicU32], mask: u64, limit: Duration) {
    use std::sync::atomic::Ordering::Acquire;
    let mut left = mask;
    let mut began: Option<Instant> = None;
    let mut got_through = true;
    while left != 0 {
        let stripe = left.trailing_zeros() as usize;
        left &= left - 1;
        let Some(waiting) = table.get(stripe) else {
            continue;
        };
        if waiting.load(Acquire) == 0 {
            continue;
        }
        let since = *began.get_or_insert_with(Instant::now);
        let spent = since.elapsed();
        if spent >= limit || !wait_for_none(waiting, limit - spent) {
            got_through = false;
            break;
        }
    }
    if let Some(since) = began {
        super::faultstat::handed(got_through, since.elapsed());
    }
}

/// Slots of [`HEAT`]: a block's is its number modulo this (blocks that share one only make each other seem hotter).
const SLOTS: usize = 1 << 18;

/// Per block, the frame a write fault last opened it (or one beside it did, [`kept`]) and how many frames in a row it
/// was kept so: the frame, plus one, in the upper 24 bits (0: never), the streak in the lower 8.
static HEAT: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];

/// How many frames in a row a block may be kept hot by the faults of those beside it, without a fault of its own.
const STREAK_MAX: u32 = 3;
const FRAME_MASK: u32 = 0x00FF_FFFF;

fn pack(frame: u64, streak: u32) -> u32 {
    ((frame.wrapping_add(1) as u32 & FRAME_MASK) << 8) | streak.min(0xFF)
}

/// How many frames before `frame` the entry was made (none: never).
fn age_of(entry: u32, frame: u64) -> Option<u32> {
    if entry == 0 {
        return None;
    }
    let now = frame.wrapping_add(1) as u32 & FRAME_MASK;
    Some(now.wrapping_sub(entry >> 8) & FRAME_MASK)
}

fn slot(block: usize) -> &'static AtomicU32 {
    &HEAT[block % SLOTS]
}

/// A write fault opened `block` in frame `frame`: how many frames before that something was noted of it (none:
/// never).
pub(super) fn faulted(block: usize, frame: u64) -> Option<u32> {
    age_of(slot(block).swap(pack(frame, 0), Relaxed), frame)
}

/// How many frames before `frame` `block` was opened by a fault of its own or kept hot (none: never).
pub(super) fn age(block: usize, frame: u64) -> Option<u32> {
    age_of(slot(block).load(Relaxed), frame)
}

/// Whether `block` was opened in this frame or the one before.
pub(super) fn hot(block: usize, frame: u64) -> bool {
    age(block, frame).is_some_and(|age| age <= 1)
}

/// `block` was opened in frame `frame` with the one that faulted. It stays hot for [`STREAK_MAX`] frames more at
/// most, without a fault of its own: a block the title no longer writes is not opened for ever.
pub(super) fn kept(block: usize, frame: u64) {
    let slot = slot(block);
    let entry = slot.load(Relaxed);
    if age_of(entry, frame).is_some_and(|age| age <= 1) && entry & 0xFF < STREAK_MAX {
        slot.store(pack(frame, (entry & 0xFF) + 1), Relaxed);
    }
}

/// The blocks `[first, past)` a fault on `block` opens: itself, and the hot ones that are read-only by our hand
/// beside it (after it first), `around() - 1` of them at most.
pub(super) fn plan(block: usize, frame: u64) -> (usize, usize) {
    let n = around();
    // (A block that is not read-only by our hand, another thread opened it: nothing beside it is the title's to be
    // opened with it.)
    if n < 2 || !super::PROTECTED.any(block, block + 1) {
        return (block, block + 1);
    }
    let mut extra = n - 1;
    let (mut first, mut past) = (block, block + 1);
    while extra > 0 && may_open(past) && super::PROTECTED.any(past, past + 1) && hot(past, frame) {
        past += 1;
        extra -= 1;
    }
    while extra > 0 && first > 0 && may_open(first - 1) && super::PROTECTED.any(first - 1, first) && hot(first - 1, frame)
    {
        first -= 1;
        extra -= 1;
    }
    (first, past)
}

/// `blocks` as runs of blocks side by side, `(first, past)`, in order (a block named twice is one).
pub(super) fn runs_of(blocks: &[usize]) -> Vec<(usize, usize)> {
    let mut sorted = blocks.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for block in sorted {
        match runs.last_mut() {
            Some(run) if run.1 == block => run.1 += 1,
            _ => runs.push((block, block + 1)),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_side_by_side_are_one_run_and_a_block_named_twice_is_one() {
        assert!(runs_of(&[]).is_empty());
        assert_eq!(
            runs_of(&[7, 5, 6, 9, 5, 12, 11]),
            [(5, 8), (9, 10), (11, 13)]
        );
    }

    #[test]
    fn a_block_is_hot_this_frame_and_the_next_and_kept_for_a_few_frames_without_a_fault() {
        // Blocks no memory has.
        let block = 0x7000_0123usize;
        assert_eq!(age(block, 100), None);
        assert!(!hot(block, 100));
        assert_eq!(faulted(block, 100), None);
        assert_eq!(age(block, 100), Some(0));
        assert!(hot(block, 100) && hot(block, 101) && !hot(block, 102));
        // Opened with a neighbour in the next frames: kept up to the streak, then it cools.
        let mut frame = 101;
        let mut kept_frames = 0u32;
        while hot(block, frame) && kept_frames < 20 {
            kept(block, frame);
            frame += 1;
            kept_frames += 1;
        }
        assert_eq!(
            kept_frames,
            STREAK_MAX + 1,
            "kept {STREAK_MAX} frames beyond the one it was hot in"
        );
        assert!(!hot(block, frame));
        // A fault of its own makes it hot again, with the age of the last note.
        assert_eq!(faulted(block, frame + 5), Some(7));
        assert!(hot(block, frame + 5));
    }

    /// A thread of ours that lets go of a lock between two runs and takes it again at once is not overtaken by one that
    /// sleeps on it (a mutex is not handed over); with the hand-off it is, at the first run's end.
    fn runs_until_overtaken(handoff: bool) -> usize {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
        static LOCK: Mutex<()> = Mutex::new(());
        // (The test's own counts: the stripes' are shared by every test of the guards.)
        let table = [AtomicU32::new(0)];
        let runs_done = AtomicUsize::new(0);
        let waiter_in = AtomicBool::new(false);
        let at_run = AtomicUsize::new(usize::MAX);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = LOCK.lock().unwrap();
                for run in 0..60 {
                    // A run of blocks: about 300 microseconds under the lock.
                    let began = Instant::now();
                    while began.elapsed() < Duration::from_micros(300) {
                        std::hint::spin_loop();
                    }
                    runs_done.store(run + 1, SeqCst);
                    if run == 2 {
                        waiter_in.store(true, SeqCst);
                        // (Let it come to the lock and sleep.)
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    drop(held);
                    if handoff {
                        hand_off_in(&table, 1, Duration::from_millis(5));
                    }
                    held = LOCK.lock().unwrap();
                }
                drop(held);
            });
            s.spawn(|| {
                while !waiter_in.load(SeqCst) {
                    std::thread::yield_now();
                }
                table[0].fetch_add(1, SeqCst);
                let _g = LOCK.lock().unwrap();
                table[0].fetch_sub(1, SeqCst);
                at_run.store(runs_done.load(SeqCst), SeqCst);
            });
        });
        at_run.load(SeqCst)
    }

    #[test]
    fn a_waiter_gets_the_lock_between_two_runs_when_the_holder_hands_off() {
        // With the hand-off the waiter has the lock at the end of the run it asked in (at the latest, one more).
        let got = (0..5).map(|_| runs_until_overtaken(true)).min().unwrap();
        assert!(got <= 5, "the waiter got the lock after {got} runs");
    }

    #[test]
    fn the_wait_for_waiters_ends_when_they_have_it_and_never_runs_past_its_limit() {
        use std::sync::atomic::Ordering::SeqCst;
        // Nobody waits: at once.
        let none = AtomicU32::new(0);
        let began = Instant::now();
        assert!(wait_for_none(&none, Duration::from_millis(500)));
        assert!(began.elapsed() < Duration::from_millis(100));
        // One waits and has it after a while: the wait ends then, well before the limit.
        let one = AtomicU32::new(1);
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                one.fetch_sub(1, SeqCst);
            });
            let began = Instant::now();
            assert!(wait_for_none(&one, Duration::from_secs(5)));
            let took = began.elapsed();
            assert!(took < Duration::from_secs(2), "{took:?}");
        });
        // One that never has it: the wait gives up at its limit.
        let stuck = AtomicU32::new(1);
        let began = Instant::now();
        assert!(!wait_for_none(&stuck, Duration::from_millis(20)));
        let took = began.elapsed();
        assert!(took >= Duration::from_millis(20) && took < Duration::from_secs(2), "{took:?}");
    }

    #[test]
    fn the_hand_off_is_off_without_the_switch_and_in_the_fault_handler_and_counts_the_waiting() {
        const STRIPE: usize = super::super::STRIPES - 2;
        let waiting = Waiting::on(STRIPE);
        LEAN_IN_TEST.set(Lean::OFF);
        let began = Instant::now();
        hand_off(1 << STRIPE);
        assert!(began.elapsed() < Duration::from_millis(50), "off: no wait");
        // On, a waiter that never comes: it waits for the limit and no longer.
        LEAN_IN_TEST.set(Lean { handoff_us: 20_000, ..Lean::OFF });
        let began = Instant::now();
        hand_off(1 << STRIPE);
        assert!(began.elapsed() >= Duration::from_millis(15) && began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
        // In the fault handler a thread never delays itself.
        let _in = Faulting::enter();
        let began = Instant::now();
        hand_off(1 << STRIPE);
        assert!(began.elapsed() < Duration::from_millis(15), "{:?}", began.elapsed());
        drop(_in);
        drop(waiting);
        LEAN_IN_TEST.set(Lean::OFF);
    }

    #[test]
    fn an_empty_entry_and_a_wrapped_frame_counter_have_ages() {
        assert_eq!(age_of(0, 5), None);
        assert_eq!(age_of(pack(5, 0), 5), Some(0));
        assert_eq!(age_of(pack(5, 2), 8), Some(3));
        // The counter in the entry has 24 bits.
        let near_top = u64::from(FRAME_MASK) - 1;
        assert_eq!(age_of(pack(near_top, 0), near_top + 3), Some(3));
    }
}

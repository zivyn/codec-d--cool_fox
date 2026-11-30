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
//! - `VICTORY_FAULT_WAIT=<microseconds>`: a title thread that faults on a block while the stripe is busy looks at the
//!   block, not at the stripe, for that long: most of the faults that find the block open (112 a frame, 19 of the 33 ms
//!   a frame of the title's threads in faults, TITLE4-CHK) are threads that slept on a stripe while another thread
//!   opened the very block they wrote ([`wait_for_open`]).
//! - `VICTORY_GUARD_PARK=<microseconds>`: a title thread that wrote a block another thread is already in the handler for
//!   sleeps on the block's slot, not in the queue of the stripe, and goes on when that thread is done (`super::park`, GUARD2).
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

/// The switches of TITLE5, for a test that sets them for the thread it runs on (apart from [`Lean`] so that its
/// literals stay as they are).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct Extra {
    /// `VICTORY_FAULT_WAIT`, microseconds.
    pub(crate) wait_us: u64,
    /// `VICTORY_GUARD_PIN`, frames.
    pub(crate) pin_frames: u32,
    /// Frames in a row a fault must have opened a block before it is pinned (3 in the title).
    pub(crate) pin_streak: u32,
    /// Askings a frame a pinned block may be told written again by (6 in the title).
    pub(crate) pin_notes: u32,
    /// Pins blocks that have no other view too.
    pub(crate) pin_all: bool,
    /// `VICTORY_GUARD_PARK`, microseconds.
    pub(crate) park_us: u64,
    /// `VICTORY_GUARD_PEEK` (LOCK1).
    pub(crate) peek: bool,
}

#[cfg(test)]
impl Extra {
    pub(crate) const OFF: Extra = Extra { wait_us: 0, pin_frames: 0, pin_streak: 3, pin_notes: 6, pin_all: false, park_us: 0, peek: false };
}

#[cfg(test)]
thread_local! {
    pub(crate) static EXTRA_IN_TEST: Cell<Extra> = const { Cell::new(Extra::OFF) };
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

/// `VICTORY_FAULT_WAIT`: microseconds a faulting thread looks at its block, in place of the busy stripe, before it sleeps
/// on the stripe.
pub(crate) fn wait_us() -> u64 {
    #[cfg(test)]
    {
        EXTRA_IN_TEST.get().wait_us
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_FAULT_WAIT", u64, |v| {
            v.and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
                .min(2000)
        })
    }
}

/// Whether the block a thread in the fault handler wrote was opened by another thread while it looked for it, and the
/// stripe `lock` of it is busy (`VICTORY_FAULT_WAIT`). `is_open` says whether the block is open. A thread that does not
/// find it open in the time given (or that finds the stripe free: it is no use to look) is not told so, and takes the
/// stripe as before; one that is told so has nothing more to do (the memory is writable, as after any open).
///
/// Why. The thread that opens a block holds the block's stripe for a change of protection (15 us) and a little more, and
/// a thread that wrote the same block meanwhile sleeps on the stripe behind it: when it wakes (a futex, on a machine whose
/// processors are 95 % busy) it finds the block open and nothing to do. The block is open the moment the change of
/// protection returns. This is the first of those two moments, with the thread's own processor held (a few pauses, then
/// its turn given away to the thread that holds the stripe, which may be waiting for a processor).
pub(super) fn wait_for_open(
    stripe: usize,
    lock: &'static Mutex<()>,
    is_open: impl Fn() -> bool,
) -> bool {
    if !faulting() {
        return false;
    }
    let us = wait_us();
    if us == 0 {
        return false;
    }
    // A free stripe: nothing to wait for (a block opened by another thread meanwhile is found as before).
    if lock.try_lock().is_ok() {
        return false;
    }
    let _waiting = Waiting::on(stripe);
    wait_for_open_in(lock, Duration::from_micros(us), is_open)
}

/// [`wait_for_open`] when the switch is on and the stripe busy.
fn wait_for_open_in(lock: &Mutex<()>, limit: Duration, is_open: impl Fn() -> bool) -> bool {
    let began = Instant::now();
    let mut rounds = 0u32;
    loop {
        for _ in 0..16 {
            std::hint::spin_loop();
            if is_open() {
                super::faultstat::waited_open(true, began.elapsed());
                return true;
            }
        }
        // (The stripe is free: this thread takes it as it would have, and finds the block as it is.)
        if lock.try_lock().is_ok() {
            super::faultstat::waited_open(false, began.elapsed());
            return false;
        }
        if began.elapsed() >= limit {
            super::faultstat::waited_open(false, began.elapsed());
            return false;
        }
        rounds += 1;
        if rounds >= 4 {
            // (Its own turn: the holder, or a thread it woke, may want this processor.)
            std::thread::yield_now();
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

/// The entry of `block` in `table` (a table of the heat of blocks, [`HEAT`] or a test's own).
fn slot_in(table: &[AtomicU32], block: usize) -> &AtomicU32 {
    &table[block % table.len()]
}

/// A write fault opened `block` in frame `frame`: how many frames before that something was noted of it (none:
/// never).
pub(super) fn faulted(block: usize, frame: u64) -> Option<u32> {
    faulted_in(&HEAT, block, frame)
}

fn faulted_in(table: &[AtomicU32], block: usize, frame: u64) -> Option<u32> {
    age_of(slot_in(table, block).swap(pack(frame, 0), Relaxed), frame)
}

/// How many frames before `frame` `block` was opened by a fault of its own or kept hot (none: never).
pub(super) fn age(block: usize, frame: u64) -> Option<u32> {
    age_in(&HEAT, block, frame)
}

fn age_in(table: &[AtomicU32], block: usize, frame: u64) -> Option<u32> {
    age_of(slot_in(table, block).load(Relaxed), frame)
}

/// Whether `block` was opened in this frame or the one before.
pub(super) fn hot(block: usize, frame: u64) -> bool {
    hot_in(&HEAT, block, frame)
}

fn hot_in(table: &[AtomicU32], block: usize, frame: u64) -> bool {
    age_in(table, block, frame).is_some_and(|age| age <= 1)
}

/// `block` was opened in frame `frame` with the one that faulted. It stays hot for [`STREAK_MAX`] frames more at
/// most, without a fault of its own: a block the title no longer writes is not opened for ever.
pub(super) fn kept(block: usize, frame: u64) {
    kept_in(&HEAT, block, frame);
}

fn kept_in(table: &[AtomicU32], block: usize, frame: u64) {
    let slot = slot_in(table, block);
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
        // The heat of a table of this test's own: the blocks of the title's memory, which the tests of the guards
        // fault in and out of the real one, may share any slot of it (a block is taken modulo its size).
        let table: Vec<AtomicU32> = (0..64).map(|_| AtomicU32::new(0)).collect();
        let hot = |block: usize, frame: u64| hot_in(&table, block, frame);
        // Blocks no memory has.
        let block = 0x7000_0123usize;
        assert_eq!(age_in(&table, block, 100), None);
        assert!(!hot(block, 100));
        assert_eq!(faulted_in(&table, block, 100), None);
        assert_eq!(age_in(&table, block, 100), Some(0));
        assert!(hot(block, 100) && hot(block, 101) && !hot(block, 102));
        // Opened with a neighbour in the next frames: kept up to the streak, then it cools.
        let mut frame = 101;
        let mut kept_frames = 0u32;
        while hot(block, frame) && kept_frames < 20 {
            kept_in(&table, block, frame);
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
        assert_eq!(faulted_in(&table, block, frame + 5), Some(7));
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
    fn a_fault_that_waits_for_its_block_returns_when_another_thread_opens_it_and_never_runs_past_its_limit() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        static LOCK: Mutex<()> = Mutex::new(());
        // The stripe is busy for 300 ms; the block is open after 5 ms: the wait ends with the block, long before the stripe.
        let open = AtomicBool::new(false);
        let (held, release) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                let _g = LOCK.lock().unwrap();
                held.store(true, SeqCst);
                while !release.load(SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            while !held.load(SeqCst) {
                std::thread::yield_now();
            }
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                open.store(true, SeqCst);
            });
            let began = Instant::now();
            assert!(wait_for_open_in(&LOCK, Duration::from_secs(5), || open.load(SeqCst)));
            assert!(began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
            // A block that is never opened by another: the wait gives up at its limit, and says no.
            let never = AtomicBool::new(false);
            let began = Instant::now();
            assert!(!wait_for_open_in(&LOCK, Duration::from_millis(20), || never.load(SeqCst)));
            let took = began.elapsed();
            assert!(took >= Duration::from_millis(20) && took < Duration::from_secs(2), "{took:?}");
            release.store(true, SeqCst);
        });
        // The stripe free: no wait, and no.
        let began = Instant::now();
        assert!(!wait_for_open_in(&LOCK, Duration::from_secs(5), || false));
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn the_wait_for_a_block_is_off_without_the_switch_and_outside_the_fault_handler() {
        static LOCK: Mutex<()> = Mutex::new(());
        let _held = LOCK.lock().unwrap();
        // (Another thread asks: the lock is this thread's.)
        std::thread::scope(|s| {
            s.spawn(|| {
                EXTRA_IN_TEST.set(Extra { wait_us: 50_000, ..Extra::OFF });
                // Not in the handler: no.
                let began = Instant::now();
                assert!(!wait_for_open(0, &LOCK, || true));
                assert!(began.elapsed() < Duration::from_millis(30));
                // In the handler, on: the block is open at once.
                let _in = Faulting::enter();
                assert!(wait_for_open(0, &LOCK, || true));
                // Off: no.
                EXTRA_IN_TEST.set(Extra::OFF);
                assert!(!wait_for_open(0, &LOCK, || true));
            });
        });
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

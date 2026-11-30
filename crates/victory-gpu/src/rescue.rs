//! Surviving the PC running out of commit (`VICTORY_COMMIT_RESCUE`, OOM1; on unless `=0`).
//!
//! Three things end a run when the PC's commit (physical memory plus page file, 55.9 GB on the test PC) is used up by the
//! title and by the user's other programs:
//!
//! - **A Rust allocation of ours fails.** The process heap returns null and Rust aborts (`0xC0000409`, "the PC has 11 MB
//!   free / 19 MB left to commit": VR2-0b-1 of 2026-11-29). [`Rescuing`] sits around the process heap: on a null it lets go
//!   of what we hold that is optional and asks again ([`rescue_with`]).
//! - **A commit of ours that the title waits on fails.** `XMemVirtualAlloc(MEM_COMMIT)` returns null and the commit of the
//!   pages a view shows (`XMemMapPhysicalPages`, the DirectStorage writes) returns false: a console never says no to
//!   either, so the title does not check ([`retry`]).
//! - **The PC pages instead of failing.** With the commit at 4-6 GB left and 2 GB of physical memory free, the system's
//!   own process ran at 100-124 % of a core for a minute (LEV49-CHK-1, 2026-11-30 00:05) and the title's frame stood still
//!   for 26 s: its own hang watchdog (`victory_game::watchdog`) ended the run on purpose with `0xc0000005 at
//!   +0x23cf683 (write 0x0)`, the signature that looks like a null returned by us and is not (CRASH1, CR1). [`Watch`]
//!   trims what we hold when the PC's memory level reaches `Tight` and holds the watchdog while it stays there.
//!
//! What is let go, in order, by [`Tier`]: `Pools` (staging blocks of upload memory, scratch chunks no list holds, memory the
//! submissions send up with), `Lists` (the pool of command-list preludes and of host lists that ran) and `Caches` (the
//! staging pieces textures keep as the reference of an unchanged texture, the idle caps of RAM3). Every one takes its
//! lock with `try_lock` and goes on without it: the failing thread may hold the lock itself (an allocation inside it),
//! so nothing here waits for a lock, and nothing here takes a lock of the title-memory modules of `victory-hle`.
//!
//! After each tier the call is made again; when all are let go the thread waits (20 ms, doubling to 250) and tries
//! again, for at most `VICTORY_COMMIT_RESCUE_MS` (5000) in all. A failure that follows another within 2 s does not
//! wait again (a title that asks for memory in a loop stalls once, not once per call). Only then is the failure returned.
//! One WARN says "the PC is out of memory: free memory or close programs" (and a line on the console); a line
//! summarizes at most one rescue in ten seconds. There is no on-screen mechanism in the host to put a note on.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, TryLockError};

/// What is let go, in the order it is let go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    Pools = 0,
    Lists = 1,
    Caches = 2,
}

/// The tiers, in order.
pub(crate) const TIERS: [Tier; 3] = [Tier::Pools, Tier::Lists, Tier::Caches];

/// What a rescue needs from the world, so that a test can fake it.
pub(crate) trait Env {
    /// Lets go of what `tier` holds that is optional; the bytes given back.
    fn free(&mut self, tier: Tier) -> u64;
    /// Milliseconds since some fixed moment.
    fn now_ms(&mut self) -> u64;
    fn sleep_ms(&mut self, ms: u64);
}

/// What one rescue did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Run {
    /// The call was made again after letting go of this tier and gave what was asked: `None` while it did not.
    pub(crate) rescued_by: Option<Tier>,
    /// The call was made again after waiting this many times, and gave it on the last.
    pub(crate) waits: u32,
    /// Times the call was made again.
    pub(crate) attempts: u32,
    pub(crate) freed: u64,
    pub(crate) spent_ms: u64,
}

/// The first wait, and the most one wait lasts, in milliseconds.
const WAIT_FROM_MS: u64 = 20;
const WAIT_MOST_MS: u64 = 250;

/// Asks again for what `attempt` could not get (it has failed once): after each tier is let go of, and then, waiting
/// between the asks, for at most `budget_ms` of the whole. Gives the value of the first ask that gives one, or `None` with
/// the time spent no more than `budget_ms` and one wait (`WAIT_MOST_MS`) over, however long each ask and each tier take.
pub(crate) fn rescue_with<T>(
    env: &mut impl Env,
    budget_ms: u64,
    mut attempt: impl FnMut() -> Option<T>,
) -> (Option<T>, Run) {
    fn since(env: &mut impl Env, began: u64) -> u64 {
        env.now_ms().saturating_sub(began)
    }
    let began = env.now_ms();
    let mut run = Run::default();
    for tier in TIERS {
        run.freed += env.free(tier);
        run.attempts += 1;
        if let Some(value) = attempt() {
            run.rescued_by = Some(tier);
            run.spent_ms = since(env, began);
            return (Some(value), run);
        }
        // (The next tier is let go of at once; out of time after one that took it, the ask is not repeated.)
        if since(env, began) >= budget_ms {
            run.spent_ms = since(env, began);
            return (None, run);
        }
    }
    let mut wait = WAIT_FROM_MS;
    loop {
        let so_far = since(env, began);
        if so_far >= budget_ms {
            run.spent_ms = so_far;
            return (None, run);
        }
        env.sleep_ms(wait.min(budget_ms - so_far));
        wait = (wait * 2).min(WAIT_MOST_MS);
        run.waits += 1;
        // What others gave back is ours to take; what we hold again (the pools fill as the title goes on) is let go of
        // again, the cheap tiers every time and the last one every fourth.
        run.freed += env.free(Tier::Pools);
        run.freed += env.free(Tier::Lists);
        if run.waits % 4 == 0 {
            run.freed += env.free(Tier::Caches);
        }
        run.attempts += 1;
        if let Some(value) = attempt() {
            run.spent_ms = since(env, began);
            return (Some(value), run);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The switch and its numbers. Read by `init` (from the thread that watches the memory and from the first rescue that
// finds it not read) and kept in atomics: the heap's own failure path must not read the environment (it allocates).

/// 0 not read yet (counts as on), 1 on, 2 off.
static STATE: AtomicU8 = AtomicU8::new(0);
static BUDGET_MS: AtomicU64 = AtomicU64::new(5_000);

/// Whether a failure to get memory is answered by letting go and asking again, and whether the PC's memory level is
/// watched. On unless `VICTORY_COMMIT_RESCUE=0` (or `off`, `false`).
pub fn enabled() -> bool {
    STATE.load(Relaxed) != 2
}

/// The state of `VICTORY_COMMIT_RESCUE` as the process reads it: what `init` kept, or, before it ran, what it will keep
/// (the startup line of the defaults asks).
pub(crate) fn as_read() -> bool {
    match STATE.load(Relaxed) {
        1 => true,
        2 => false,
        _ => crate::defaults::on_unless_off(std::env::var("VICTORY_COMMIT_RESCUE").ok().as_deref()),
    }
}

/// Reads `VICTORY_COMMIT_RESCUE` and `VICTORY_COMMIT_RESCUE_MS`, once; called when the process's memory watch starts.
/// (The environment is read here and nowhere on a failure path, which cannot allocate.)
pub(crate) fn init() {
    if STATE.load(Relaxed) != 0 {
        return;
    }
    let on = crate::defaults::on_unless_off(std::env::var("VICTORY_COMMIT_RESCUE").ok().as_deref());
    if let Some(ms) = std::env::var("VICTORY_COMMIT_RESCUE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        BUDGET_MS.store(ms.min(60_000), Relaxed);
    }
    STATE.store(if on { 1 } else { 2 }, Relaxed);
}

/// Whether a Windows error is the system saying it has no memory (and not an argument it refuses): not enough memory,
/// out of memory, no system resources, a quota, the commit limit.
pub fn is_memory_error(code: Option<i32>) -> bool {
    matches!(code, Some(8 | 14 | 1450 | 1453 | 1455))
}

/// [`is_memory_error`] for a request that had an address range to fit in (the title's 32-bit memory, below 4 GiB): with no
/// free run of that range the system answers `ERROR_NOT_ENOUGH_MEMORY` (8) too, and that is a lack of ADDRESS SPACE, which
/// letting go of what the host holds does not mend (the guards of `low_guards` make way for it afterwards) and which is no
/// stall of the PC's commit: it must not wait out the rescue's budget (REVIEW51). The commit limit (1455) and the others
/// stay.
pub fn is_commit_refusal(code: Option<i32>, address_bound: bool) -> bool {
    is_memory_error(code) && !(address_bound && code == Some(8))
}

// ---------------------------------------------------------------------------------------------------------------------
// The real world.

/// A lock taken or not at all: the one thing every way of letting go does with its locks.
pub(crate) fn try_lock<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Counters, for the memory line.
static RESCUES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3]; // began, got it, gave up
static BY_TIER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static WAITED_MS: AtomicU64 = AtomicU64::new(0);
static FREED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Let go of in advance ([`Watch`]), times and bytes.
static PREEMPTIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// When the last rescue gave up (ms of [`crate::host::now_ms`]; 0 never), and when the last summary was written.
static LAST_GAVE_UP: AtomicU64 = AtomicU64::new(0);
static LAST_SAID: AtomicU64 = AtomicU64::new(0);
/// One thread lets go at a time; the others wait for what it frees.
static LETTING_GO: AtomicBool = AtomicBool::new(false);

/// A failure that follows another within this long does not wait (the cost of one stall, not one per call).
const COOLDOWN_MS: u64 = 2_000;

thread_local! {
    /// The thread is inside a rescue already (an allocation of the rescue's own failed).
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

struct Real {
    began: std::time::Instant,
    /// This thread is the one that lets go; the others only wait.
    lets_go: bool,
    /// The caches may be let go of: not for the heap's own failure, which can come from inside the lock their drop takes.
    caches: bool,
}

impl Env for Real {
    fn free(&mut self, tier: Tier) -> u64 {
        if !self.lets_go || (tier == Tier::Caches && !self.caches) {
            return 0;
        }
        let bytes = let_go(tier);
        FREED.fetch_add(bytes, Relaxed);
        bytes
    }

    fn now_ms(&mut self) -> u64 {
        self.began.elapsed().as_millis() as u64
    }

    fn sleep_ms(&mut self, ms: u64) {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
}

/// Lets go of what `tier` holds, in the real process, without waiting for any lock; the bytes.
pub(crate) fn let_go(tier: Tier) -> u64 {
    match tier {
        Tier::Pools => crate::ram::let_go_pools(),
        Tier::Lists => crate::host::pools::let_go_lists(),
        Tier::Caches => crate::ram::let_go_caches(),
    }
}

/// Asks again for memory the host refused: `attempt` made the call and failed; `bytes` is what it asked for (for the
/// words), `what` says what it is, `call`: a call of the title's or of a worker's (not the heap's own failure): it holds
/// the title's watchdog while it waits and lets go of the caches too (the heap's own cannot: its thread allocates, and
/// may hold the lock a cache's drop takes). `None` when it still failed after letting go of what is ours and waiting, as
/// bounded above.
pub fn retry<T>(
    what: &'static str,
    bytes: usize,
    call: bool,
    attempt: impl FnMut() -> Option<T>,
) -> Option<T> {
    if !enabled() || INSIDE.get() {
        return None;
    }
    // (Set before anything that may allocate: the first read of the environment does, and its own failure must not begin
    // another rescue.)
    INSIDE.set(true);
    // (A guard, not a store after the call: a call that unwinds would leave the flag set and every later refusal on the
    // thread would be refused at once.)
    let _inside = Inside;
    init();
    if enabled() {
        retry_inside(what, bytes, call, attempt)
    } else {
        None
    }
}

/// The thread is inside a rescue until it is dropped (also when the rescue unwinds).
struct Inside;

impl Drop for Inside {
    fn drop(&mut self) {
        INSIDE.set(false);
    }
}

/// This thread is the one that lets go until it is dropped (also when the rescue unwinds: the others would wait for nothing).
struct Letting(bool);

impl Drop for Letting {
    fn drop(&mut self) {
        if self.0 {
            LETTING_GO.store(false, Relaxed);
        }
    }
}

fn retry_inside<T>(
    what: &'static str,
    bytes: usize,
    call: bool,
    attempt: impl FnMut() -> Option<T>,
) -> Option<T> {
    let now = crate::host::now_ms();
    RESCUES[0].fetch_add(1, Relaxed);
    let after_failure = LAST_GAVE_UP.load(Relaxed);
    let budget = if after_failure != 0 && now.saturating_sub(after_failure) < COOLDOWN_MS {
        SKIPPED.fetch_add(1, Relaxed);
        0
    } else {
        BUDGET_MS.load(Relaxed)
    };
    let lets_go = !LETTING_GO.swap(true, Relaxed);
    let letting = Letting(lets_go);
    // (The watchdog is held for what the wait is, the stall of our own that it counts; not in the heap's own path.)
    let _hold = (call && budget > 0)
        .then(|| victory_game::watchdog::hold("the PC is out of memory: waiting for it"));
    let mut env = Real {
        began: std::time::Instant::now(),
        lets_go,
        caches: call,
    };
    let (value, run) = rescue_with(&mut env, budget, attempt);
    drop(letting);
    WAITED_MS.fetch_add(run.spent_ms, Relaxed);
    let ended = crate::host::now_ms();
    match (&value, run.rescued_by) {
        (Some(_), by) => {
            RESCUES[1].fetch_add(1, Relaxed);
            BY_TIER[by.map_or(2, |t| t as usize)].fetch_add(1, Relaxed);
        }
        (None, _) => {
            RESCUES[2].fetch_add(1, Relaxed);
            LAST_GAVE_UP.store(ended.max(1), Relaxed);
        }
    }
    said(what, bytes, &run, value.is_some(), ended);
    value
}

/// The one WARN of the run, and a summary of a rescue every ten seconds at most.
fn said(what: &str, bytes: usize, run: &Run, got_it: bool, now: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            what,
            mib = bytes >> 20,
            "the PC is out of memory: free memory or close programs (the game lets go of what it can and waits before it gives up)"
        );
        eprintln!("VIctory: the PC is out of memory: free memory or close programs");
    });
    let last = LAST_SAID.load(Relaxed);
    if now < last.saturating_add(10_000) && last != 0
        || LAST_SAID
            .compare_exchange(last, now.max(1), Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    tracing::warn!(
        what,
        kib = bytes >> 10,
        got_it,
        let_go_by = ?run.rescued_by,
        waits = run.waits,
        attempts = run.attempts,
        freed_mib = run.freed >> 20,
        spent_ms = run.spent_ms,
        "commit rescue: memory was refused (VICTORY_COMMIT_RESCUE)"
    );
}

/// The process heap with the rescue behind it: a null from the heap is answered by letting go of what is ours and asking
/// again (before Rust aborts the process on it). The fast path is one comparison.
pub struct Rescuing<A>(A);

impl<A> Rescuing<A> {
    pub const fn new(inner: A) -> Rescuing<A> {
        Rescuing(inner)
    }
}

impl<A> std::ops::Deref for Rescuing<A> {
    type Target = A;
    fn deref(&self) -> &A {
        &self.0
    }
}

impl<A> Rescuing<A> {
    #[cold]
    #[inline(never)]
    fn again(&self, size: usize, mut ask: impl FnMut() -> *mut u8) -> *mut u8 {
        // Inside a rescue already (its own allocation failed): the others are the ones that can give memory back, so
        // wait for them a little, with nothing let go of.
        if INSIDE.get() {
            for _ in 0..20 {
                std::thread::sleep(std::time::Duration::from_millis(5));
                let at = ask();
                if !at.is_null() {
                    return at;
                }
            }
            return std::ptr::null_mut();
        }
        let got = retry("heap", size, false, || {
            let at = ask();
            (!at.is_null()).then_some(at as usize)
        });
        got.map_or(std::ptr::null_mut(), |at| at as *mut u8)
    }
}

// SAFETY: every call goes to the inner allocator; only a null answer is asked again, with the same arguments.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Rescuing<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract.
        let at = unsafe { self.0.alloc(layout) };
        if !at.is_null() || !enabled() {
            return at;
        }
        // SAFETY: as above.
        self.again(layout.size(), || unsafe { self.0.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract.
        let at = unsafe { self.0.alloc_zeroed(layout) };
        if !at.is_null() || !enabled() {
            return at;
        }
        // SAFETY: as above.
        self.again(layout.size(), || unsafe { self.0.alloc_zeroed(layout) })
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract.
        unsafe { self.0.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract.
        let at = unsafe { self.0.realloc(ptr, layout, new_size) };
        if !at.is_null() || !enabled() {
            return at;
        }
        // (A failed `realloc` leaves the block as it was: asking again is the same call.)
        // SAFETY: as above.
        self.again(new_size, || unsafe {
            self.0.realloc(ptr, layout, new_size)
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The memory watch: the PC's level, a trim in advance and the watchdog held.

/// How long the watchdog is held for one stretch at `Tight` or worse before it is left to count again, in milliseconds,
/// and how long the level stays under `Tight` before a hold may begin again.
const HOLD_MOST_MS: u64 = 120_000;
const HOLD_REARM_MS: u64 = 10_000;
/// How long after the level fell under `Tight` the hold is kept, and how often what is held is let go of again while at
/// `Tight` or worse.
const HOLD_LINGER_MS: u64 = 5_000;
const TRIM_EVERY_MS: u64 = 1_000;

/// What the thread of [`crate::ram`] keeps from one look to the next.
#[derive(Default)]
pub(crate) struct Watch {
    /// `Tight` or worse since (ms), or 0.
    since: u64,
    /// Under `Tight` since (ms), or 0.
    clear_since: u64,
    last_trim: u64,
    held_at: u64,
    /// The hold is kept, and the stretch it covers ended by its limit.
    capped: bool,
    hold: Option<victory_game::watchdog::Hold>,
}

/// What a look at the level asks the thread to do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Step {
    /// Let go of the pools and the lists now.
    pub(crate) trim: bool,
    /// Let go of the caches too (`Critical`).
    pub(crate) caches: bool,
    /// Hold the title's watchdog from now on.
    pub(crate) hold: bool,
    /// Give the hold up.
    pub(crate) release: bool,
}

impl Watch {
    /// The decisions, from the level at `now`: no side effect (the caller does them), so that they are tested.
    pub(crate) fn decide(&mut self, now: u64, tight: bool, critical: bool, held: bool) -> Step {
        let mut step = Step::default();
        if tight {
            self.clear_since = 0;
            if self.since == 0 {
                self.since = now;
                self.last_trim = 0;
            }
            if now.saturating_sub(self.last_trim) >= TRIM_EVERY_MS {
                self.last_trim = now;
                step.trim = true;
                step.caches = critical;
            }
            if !held && !self.capped {
                step.hold = true;
            } else if held && now.saturating_sub(self.held_at) >= HOLD_MOST_MS {
                step.release = true;
                self.capped = true;
            }
        } else {
            if self.clear_since == 0 {
                self.clear_since = now;
            }
            let clear = now.saturating_sub(self.clear_since);
            if held && clear >= HOLD_LINGER_MS {
                step.release = true;
            }
            if clear >= HOLD_REARM_MS {
                self.capped = false;
            }
            self.since = 0;
        }
        step
    }

    /// What one look does, from the level at `now`: [`Watch::decide`] with what the world says. `held`: a real hold is
    /// taken; `armed`: the title's watchdog can be held at all (before it is, a hold would be empty and the stretch would
    /// have none for the rest of it: nothing is taken, and the next look asks again).
    pub(crate) fn plan(&mut self, now: u64, level: u8, govern: bool, held: bool, armed: bool) -> Plan {
        let step = self.decide(now, level >= 2, level >= 3, held);
        Plan {
            // (At Tight what the host keeps is cut to the caps of the level, as the governor does: let go of to zero it would
            // be made again, write-combined and all, once a second for as long as the PC stays tight. Zero is for Critical.)
            advance: (step.trim && !govern).then(|| {
                if step.caches {
                    Advance::All
                } else {
                    Advance::Caps(crate::ram::caps(crate::ram::Level::Tight))
                }
            }),
            hold: step.hold && armed,
            release: step.release,
        }
    }

    /// One look: `level` the PC's memory level now (`Tight` is 2), `govern`: the governor lets go of what it caps by itself.
    pub(crate) fn look(&mut self, now: u64, level: u8, govern: bool) {
        let held = self.hold.is_some();
        let armed = victory_game::watchdog::armed();
        let plan = self.plan(now, level, govern, held, armed);
        if let Some(advance) = plan.advance {
            let bytes = match advance {
                Advance::Caps(caps) => crate::ram::let_go_pools_to(caps),
                Advance::All => let_go(Tier::Pools) + let_go(Tier::Lists) + let_go(Tier::Caches),
            };
            PREEMPTIVE[0].fetch_add(1, Relaxed);
            PREEMPTIVE[1].fetch_add(bytes, Relaxed);
            if bytes > 0 {
                tracing::info!(
                    level,
                    let_go_mib = bytes >> 20,
                    "the PC is short of memory: what the host holds for reuse was let go of in advance"
                );
            }
        }
        if plan.hold {
            self.held_at = now;
            self.hold = Some(victory_game::watchdog::hold("the PC is short of memory"));
            tracing::warn!(
                level,
                "the PC is short of memory: the title's watchdog is held while it lasts (at most 120 s)"
            );
        }
        if plan.release {
            self.hold = None;
        }
    }
}

/// What to let go of in advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Advance {
    /// Down to these caps (`Tight`).
    Caps(crate::ram::Caps),
    /// Everything optional: the pools, the lists and the caches (`Critical`).
    All,
}

/// What a look does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) advance: Option<Advance>,
    pub(crate) hold: bool,
    pub(crate) release: bool,
}

/// For the memory line.
#[cfg(feature = "diagnostics")]
pub(crate) fn line() -> String {
    format!(
        "memory, commit rescue (VICTORY_COMMIT_RESCUE={}, up to {} ms): refusals met {}, rescued {} (after the pools {}, the lists {}, the caches {}, \
         by waiting {}), gave up {}, {} of them at once (in the cooldown); waited {} ms, let go {} MB; in advance (the PC at tight or worse): {} trims, {} MB",
        u8::from(enabled()),
        BUDGET_MS.load(Relaxed),
        RESCUES[0].load(Relaxed),
        RESCUES[1].load(Relaxed),
        BY_TIER[0].load(Relaxed),
        BY_TIER[1].load(Relaxed),
        BY_TIER[2].load(Relaxed),
        RESCUES[1]
            .load(Relaxed)
            .saturating_sub(BY_TIER.iter().map(|c| c.load(Relaxed)).sum::<u64>()),
        RESCUES[2].load(Relaxed),
        SKIPPED.load(Relaxed),
        WAITED_MS.load(Relaxed),
        FREED.load(Relaxed) >> 20,
        PREEMPTIVE[0].load(Relaxed),
        PREEMPTIVE[1].load(Relaxed) >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests of the real rescue share its counters, its cooldown and its budget: one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// A world with a clock that only the calls move: each free, ask and sleep costs the time it is given.
    struct Fake {
        now: u64,
        /// What each tier gives back each time it is asked, in bytes.
        gives: [u64; 3],
        free_cost: u64,
        freed_calls: [u32; 3],
        slept: Vec<u64>,
        /// Called with the number of the free and the tier: lets a test make memory appear.
        on_free: Option<Box<dyn FnMut(u32, Tier)>>,
    }

    impl Fake {
        fn new(gives: [u64; 3]) -> Fake {
            Fake {
                now: 0,
                gives,
                free_cost: 1,
                freed_calls: [0; 3],
                slept: Vec::new(),
                on_free: None,
            }
        }
    }

    impl Env for Fake {
        fn free(&mut self, tier: Tier) -> u64 {
            self.now += self.free_cost;
            self.freed_calls[tier as usize] += 1;
            let n = self.freed_calls.iter().sum();
            if let Some(f) = self.on_free.as_mut() {
                f(n, tier);
            }
            self.gives[tier as usize]
        }

        fn now_ms(&mut self) -> u64 {
            self.now
        }

        fn sleep_ms(&mut self, ms: u64) {
            self.slept.push(ms);
            self.now += ms;
        }
    }

    /// A fake allocator that refuses `n` times, then gives.
    struct Refuses {
        left: std::rc::Rc<std::cell::Cell<u32>>,
        asked: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl Refuses {
        fn new(n: u32) -> Refuses {
            Refuses {
                left: std::rc::Rc::new(std::cell::Cell::new(n)),
                asked: Default::default(),
            }
        }

        fn ask(&self) -> Option<u32> {
            self.asked.set(self.asked.get() + 1);
            if self.left.get() > 0 {
                self.left.set(self.left.get() - 1);
                None
            } else {
                Some(7)
            }
        }
    }

    #[test]
    fn a_refusal_is_answered_by_letting_go_in_order_and_asking_again() {
        // The first ask failed already (it is the caller's): one refusal more, then the second tier's let-go is what gives.
        let alloc = Refuses::new(1);
        let mut env = Fake::new([100, 200, 300]);
        let (got, run) = rescue_with(&mut env, 5_000, || alloc.ask());
        assert_eq!(got, Some(7));
        assert_eq!(run.rescued_by, Some(Tier::Lists));
        assert_eq!(
            env.freed_calls,
            [1, 1, 0],
            "the caches stay when the lists were enough"
        );
        assert_eq!(run.freed, 300);
        assert_eq!(run.attempts, 2);
        assert_eq!(run.waits, 0);
        assert!(
            env.slept.is_empty(),
            "nothing is waited for while a tier can still be let go of"
        );
    }

    #[test]
    fn what_is_given_back_by_others_is_found_by_waiting() {
        // Every tier is let go of and the call still fails 5 times more: the sixth ask, after waits, gives.
        let alloc = Refuses::new(3 + 3);
        let mut env = Fake::new([0, 0, 0]);
        let (got, run) = rescue_with(&mut env, 5_000, || alloc.ask());
        assert_eq!(got, Some(7));
        assert_eq!(run.rescued_by, None);
        assert_eq!(run.waits, 4);
        assert_eq!(env.slept, vec![20, 40, 80, 160]);
        // The pools and the lists are let go of again at every wait, the caches at the fourth.
        assert_eq!(env.freed_calls, [1 + 4, 1 + 4, 1 + 1]);
    }

    #[test]
    fn the_time_spent_is_bounded_whatever_the_calls_cost() {
        for (budget, free_cost) in [
            (0, 1),
            (1, 1),
            (100, 1),
            (5_000, 1),
            (5_000, 40),
            (300, 700),
            (2_000, 3),
        ] {
            let alloc = Refuses::new(u32::MAX);
            let mut env = Fake::new([1 << 20, 0, 0]);
            env.free_cost = free_cost;
            let (got, run) = rescue_with(&mut env, budget, || alloc.ask());
            assert_eq!(got, None);
            // The budget (a wait is cut to what is left of it) and the three let-goes after the last wait.
            let slack = 3 * free_cost;
            assert!(
                run.spent_ms <= budget + slack,
                "budget {budget} cost {free_cost}: spent {}",
                run.spent_ms
            );
            assert_eq!(run.spent_ms, env.now);
            assert!(alloc.asked.get() < 100, "asked {} times", alloc.asked.get());
        }
    }

    #[test]
    fn no_budget_is_one_pass_over_the_tiers_and_no_wait() {
        let alloc = Refuses::new(u32::MAX);
        let mut env = Fake::new([5, 5, 5]);
        let (got, run) = rescue_with(&mut env, 0, || alloc.ask());
        assert_eq!(got, None);
        assert!(env.slept.is_empty());
        assert_eq!(run.attempts, 1, "out of time after the first tier");
    }

    #[test]
    fn memory_that_appears_while_waiting_is_taken_at_once() {
        let alloc = Refuses::new(u32::MAX);
        let left = alloc.left.clone();
        let mut env = Fake::new([0, 0, 0]);
        // After 8 lets-go (three tiers, then two a wait) the PC has memory again.
        env.on_free = Some(Box::new(move |n, _| {
            if n == 8 {
                left.set(0);
            }
        }));
        let (got, run) = rescue_with(&mut env, 5_000, || alloc.ask());
        assert_eq!(got, Some(7));
        assert_eq!(run.waits, 3);
    }

    #[test]
    fn the_rescue_takes_no_lock_that_a_thread_holds() {
        // The thread that fails holds the very lock a way of letting go would take (a push inside a locked list): the
        // lock is tried, not waited for, so the rescue ends, in time, with what it could not take left alone.
        static HELD: Mutex<Vec<u8>> = Mutex::new(Vec::new());
        struct Taking {
            gave: Vec<bool>,
        }
        impl Env for Taking {
            fn free(&mut self, _: Tier) -> u64 {
                self.gave.push(try_lock(&HELD).is_some());
                0
            }
            fn now_ms(&mut self) -> u64 {
                0
            }
            fn sleep_ms(&mut self, _: u64) {}
        }
        let guard = HELD.lock().unwrap();
        let mut env = Taking { gave: Vec::new() };
        let (got, _) = rescue_with(&mut env, 0, || None::<u8>);
        assert_eq!(got, None);
        assert_eq!(env.gave, vec![false], "the held lock was met and skipped");
        drop(guard);
        assert!(try_lock(&HELD).is_some());
    }

    #[test]
    fn a_poisoned_lock_is_taken_as_it_is() {
        static POISONED: Mutex<u8> = Mutex::new(0);
        let _ = std::thread::spawn(|| {
            let _g = POISONED.lock().unwrap();
            panic!("on purpose");
        })
        .join();
        assert!(try_lock(&POISONED).is_some());
    }

    #[test]
    fn only_the_systems_no_memory_answers_are_waited_on() {
        for code in [8, 14, 1450, 1453, 1455] {
            assert!(is_memory_error(Some(code)), "{code}");
        }
        for code in [Some(0), Some(5), Some(87), Some(487), None] {
            assert!(!is_memory_error(code), "{code:?}");
        }
    }

    #[test]
    fn a_request_with_no_room_in_its_address_range_is_not_a_refusal_of_commit() {
        // Below 4 GiB, "not enough memory" says the range has no free run (the guards make way for it, `xmem::low_guards`).
        assert!(!is_commit_refusal(Some(8), true));
        // Anywhere else it is the system having no memory, and so are the other answers, with or without a range.
        assert!(is_commit_refusal(Some(8), false));
        for code in [14, 1450, 1453, 1455] {
            assert!(is_commit_refusal(Some(code), true), "{code}");
            assert!(is_commit_refusal(Some(code), false), "{code}");
        }
        for code in [Some(0), Some(5), Some(87), Some(487), None] {
            assert!(!is_commit_refusal(code, true) && !is_commit_refusal(code, false), "{code:?}");
        }
    }

    #[test]
    fn the_real_retry_gives_the_value_it_finds_and_bounds_what_it_waits() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init();
        LAST_GAVE_UP.store(0, Relaxed);
        // Fails 3 times (a fake commit) with the real tiers behind it (empty here: nothing of the host is made).
        let mut left = 3;
        let began = std::time::Instant::now();
        let got = retry("a test", 1 << 20, false, || {
            if left > 0 {
                left -= 1;
                None
            } else {
                Some(1u8)
            }
        });
        assert_eq!(got, Some(1));
        assert!(began.elapsed() < std::time::Duration::from_secs(5));
        // A call that never succeeds gives up after the budget, and the next one right after it does not wait again.
        BUDGET_MS.store(300, Relaxed);
        let began = std::time::Instant::now();
        assert_eq!(retry("a test", 1 << 20, false, || None::<u8>), None);
        let first = began.elapsed();
        assert!(
            first >= std::time::Duration::from_millis(250)
                && first < std::time::Duration::from_millis(1_500),
            "{first:?}"
        );
        let began = std::time::Instant::now();
        assert_eq!(retry("a test", 1 << 20, false, || None::<u8>), None);
        assert!(
            began.elapsed() < std::time::Duration::from_millis(200),
            "the cooldown: {:?}",
            began.elapsed()
        );
        BUDGET_MS.store(5_000, Relaxed);
        LAST_GAVE_UP.store(0, Relaxed);
    }

    #[test]
    fn a_rescue_that_unwinds_leaves_the_thread_able_to_rescue_again() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init();
        LAST_GAVE_UP.store(0, Relaxed);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            retry("a test", 1 << 20, false, || -> Option<u8> {
                panic!("the call unwinds (a test)")
            })
        }));
        assert!(unwound.is_err());
        assert!(!INSIDE.get(), "the flag of the thread was left set");
        assert!(!LETTING_GO.load(Relaxed), "the one that lets go was left set");
        // The next refusal is answered, not refused at once.
        let mut left = 1;
        let got = retry("a test", 1 << 20, false, || {
            if left > 0 {
                left -= 1;
                None
            } else {
                Some(2u8)
            }
        });
        assert_eq!(got, Some(2));
        LAST_GAVE_UP.store(0, Relaxed);
    }

    #[test]
    fn a_retry_inside_a_retry_does_not_start_another() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init();
        LAST_GAVE_UP.store(0, Relaxed);
        let inner = retry("outer", 1, false, || {
            // The call of the rescue's own that fails inside it: refused at once (nothing waits for a rescue).
            assert_eq!(retry("inner", 1, false, || None::<u8>), None);
            Some(2u8)
        });
        // (The first ask is the caller's, the rescue begins after it failed: here the outer one gives on its first call.)
        assert_eq!(inner, Some(2));
    }

    /// An allocator that refuses its first calls and then gives, to see the heap's wrapper answer.
    struct Flaky {
        refuse: std::sync::atomic::AtomicU32,
    }

    // SAFETY: the system's allocator, with a few refusals before it.
    unsafe impl GlobalAlloc for Flaky {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if self.refuse.load(Relaxed) > 0 {
                self.refuse.fetch_sub(1, Relaxed);
                return std::ptr::null_mut();
            }
            // SAFETY: the caller's contract.
            unsafe { std::alloc::System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: the caller's contract.
            unsafe { std::alloc::System.dealloc(ptr, layout) }
        }
    }

    #[test]
    fn the_heap_that_refuses_a_few_times_gives_in_the_end() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init();
        LAST_GAVE_UP.store(0, Relaxed);
        let heap = Rescuing::new(Flaky { refuse: 4.into() });
        let layout = Layout::from_size_align(4096, 16).unwrap();
        // SAFETY: a layout of size > 0; the block is given back below.
        let at = unsafe { heap.alloc(layout) };
        assert!(!at.is_null(), "the refusals were answered");
        // SAFETY: the block just made, with its layout.
        unsafe { heap.dealloc(at, layout) };
        assert_eq!(heap.refuse.load(Relaxed), 0);
        LAST_GAVE_UP.store(0, Relaxed);
    }

    #[test]
    fn the_level_is_watched_with_one_trim_a_second_and_a_hold_that_ends() {
        let mut w = Watch::default();
        // Plenty: nothing.
        assert_eq!(w.decide(1_000, false, false, false), Step::default());
        // Tight: a trim and a hold; the second look in the same second trims no more.
        let s = w.decide(2_000, true, false, false);
        assert!(s.trim && s.hold && !s.caches && !s.release);
        let s = w.decide(2_300, true, false, true);
        assert_eq!(s, Step::default());
        // A second later a trim again; at critical the caches go too.
        let s = w.decide(3_100, true, true, true);
        assert!(s.trim && s.caches && !s.hold);
        // The level falls: kept for the linger, then given up.
        assert_eq!(w.decide(4_000, false, false, true), Step::default());
        assert!(!w.decide(8_000, false, false, true).release);
        assert!(w.decide(9_100, false, false, true).release);
    }

    #[test]
    fn at_tight_the_host_is_cut_to_the_caps_of_the_level_and_at_critical_to_nothing() {
        use crate::ram::{Level, caps};
        let mut w = Watch::default();
        // Tight, governor off: down to the caps of Tight, which are not zero (REVIEW51 S2-1).
        let p = w.plan(2_000, 2, false, false, true);
        assert_eq!(p.advance, Some(Advance::Caps(caps(Level::Tight))));
        let Some(Advance::Caps(c)) = p.advance else { unreachable!() };
        assert!(c.scratch > 0 && c.send > 0 && c.staging_blocks > 0);
        // Once a second, not oftener.
        assert_eq!(w.plan(2_400, 2, false, true, true).advance, None);
        assert_eq!(
            w.plan(3_100, 2, false, true, true).advance,
            Some(Advance::Caps(caps(Level::Tight)))
        );
        // Critical: everything.
        assert_eq!(w.plan(4_200, 3, false, true, true).advance, Some(Advance::All));
        // The governor on: it trims by its own caps, this only holds.
        let mut g = Watch::default();
        let p = g.plan(2_000, 2, true, false, true);
        assert_eq!(p.advance, None);
        assert!(p.hold);
    }

    #[test]
    fn a_watchdog_not_armed_yet_takes_no_hold_and_one_that_arms_is_held_in_the_same_stretch() {
        let mut w = Watch::default();
        // Tight during the load: nothing to hold yet, and nothing counted as taken.
        for t in (1_000..20_000).step_by(250) {
            let p = w.plan(t, 2, false, false, false);
            assert!(!p.hold && !p.release, "at {t}");
        }
        // It arms: the next look takes the hold, in the stretch that went on (REVIEW51 S2-3).
        let p = w.plan(20_250, 2, false, false, true);
        assert!(p.hold);
        // Held, it is not taken again.
        w.held_at = 20_250;
        assert!(!w.plan(20_500, 2, false, true, true).hold);
    }

    #[test]
    fn a_hold_does_not_outlast_its_limit_and_is_not_taken_again_at_once() {
        let mut w = Watch::default();
        let mut held = false;
        let mut t = 1_000;
        assert!(w.decide(t, true, false, held).hold);
        held = true;
        w.held_at = t;
        // Two minutes at tight: the hold is given up at its limit.
        let mut released = false;
        while t < 1_000 + 130_000 {
            t += 500;
            let s = w.decide(t, true, false, held);
            if s.release {
                released = true;
                held = false;
            }
            assert!(
                !(held && t > 1_000 + HOLD_MOST_MS + 500),
                "still held at {t}"
            );
            assert!(
                !(released && s.hold),
                "taken again while the stretch goes on"
            );
        }
        assert!(released);
        // The level clears for long enough: a new stretch may be held again.
        t += 1_000;
        w.decide(t, false, false, false);
        t += HOLD_REARM_MS + 1;
        w.decide(t, false, false, false);
        t += 1_000;
        assert!(w.decide(t, true, false, false).hold);
    }
}

//! What the thread that lands flights does besides landing, and how it waits for the card's fetch (`VICTORY_LAND_FAST`), and
//! the census of its own work.
//!
//! The thread that lands is the one the title's fences wait behind: a signal that enters the line while it is busy with
//! earlier flights is set only after that landing (DX-1, dayroom: of the 27.7 ms from a direct signal to our set, 17.6 ms
//! is that wait). Per frame the thread landed 14.4 flights in 8.9 landings in 40.4 ms, of which the merge of the fetched
//! pieces 16.7 (the jobs 44.4 ms on all threads), the wait for the fetches 10.4, the pieces to fetch 2.5, the flights'
//! read-backs 2.2, the fence sets 0.1, and what is left after the title is told 5.2 ms. About 2 ms of each landing is
//! what every landing costs whatever it lands (the fetch's round trip, the bookkeeping at its end), so a landing of one
//! flight is nearly as long as one of three, and `VICTORY_FENCE_EARLY` (more, smaller landings) pays that again.
//!
//! The bits of `VICTORY_LAND_FAST` (a number; live in the A/B):
//! - 1: the frees of the host's retired objects (`bury`: the descriptor slots' old resources the title let go of, some
//!   20,000 a frame, dropped when the card is past the submission that used them) run on a thread of their own
//!   (`victory-bury`) after the title is told, not on the thread that lands. They wait for the same submissions as before
//!   (`bury` is given the number of the last flight landed and keeps its lag), they are dropped by another thread, as the
//!   lane's own `bury` does with the objects the other threads retired; only when they are dropped moves, never before
//!   the card is past them.
//! - 2: the wait for a fetch of card copies' pieces looks at the fence's value for up to `VICTORY_LAND_SPIN_US`
//!   microseconds (150) before it blocks on the event: the copy of a landing's pieces takes a few hundred microseconds and
//!   the event's wake on a machine whose cores are all busy takes as long.
//!
//! What does not change: the order of the landing, what is landed, when the title is told (the same loop, in the same
//! order, after the same merges): the model test `host::early::tests::...frees...` keeps the fences' order, and that a
//! free never runs before its flight has landed, with the frees inline and deferred.
//!
//! Census (always compiled, printed every 5 s with the relay's line): per frame, the thread's time before the landing,
//! telling the title, in the frees (here and on the thread of their own), in the messages, the owed work and the line's
//! books after the title is told, and how often the look at the fence caught the fetch.

use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Condvar, Mutex, Once};

use super::*;

/// The bits of `VICTORY_LAND_FAST` (0 off; 1 frees on a thread of their own; 2 a look at the fetch's fence before the
/// event's wait). Live in the A/B.
pub(super) fn bits() -> u8 {
    fn of(text: Option<&str>) -> u8 {
        text.and_then(|t| t.trim().parse::<u8>().ok())
            .map_or(0, |n| n & 3)
    }
    crate::ab::live_value!("VICTORY_LAND_FAST", u8, of)
}

/// Since the last frame-rate line, microseconds unless said: the thread that lands, before a landing (owed landings
/// finished), telling the title, freeing here, freeing on the thread of their own, objects freed, the messages, the owed
/// work, the line's books at the end of a landing; fetch waits caught by a look at the fence, not caught, the microseconds
/// they looked; frees handed to the thread of their own.
pub(super) mod stat {
    pub(crate) const OPENING: usize = 0;
    pub(crate) const TELLING: usize = 1;
    pub(crate) const BURY_HERE: usize = 2;
    pub(crate) const BURY_THERE: usize = 3;
    pub(crate) const BURIED: usize = 4;
    pub(crate) const MESSAGES: usize = 5;
    pub(crate) const PENDING: usize = 6;
    pub(crate) const BOOKS: usize = 7;
    pub(crate) const SPIN_HIT: usize = 8;
    pub(crate) const SPIN_MISS: usize = 9;
    pub(crate) const SPIN_US: usize = 10;
    pub(crate) const HANDED: usize = 11;
    pub(crate) const COUNT: usize = 12;
}

pub(super) static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(super) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(super) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// The last submission whose objects the thread of their own is to free, and the thread's wake.
static WANT: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());
static UP: AtomicBool = AtomicBool::new(false);

/// Hands the frees up to submission `finished` to the thread of their own, if bit 1 is on: true. False: the caller frees.
pub(super) fn bury_later(finished: u64) -> bool {
    if bits() & 1 == 0 {
        return false;
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| match std::thread::Builder::new().name("victory-bury".into()).spawn(burier) {
        Ok(_) => UP.store(true, Release),
        Err(e) => tracing::warn!(error = %e, "no thread for the frees of retired objects (VICTORY_LAND_FAST=1): the thread that lands frees them"),
    });
    if !UP.load(Acquire) {
        return false;
    }
    want(
        &mut WANT.0.lock().unwrap_or_else(|e| e.into_inner()),
        finished,
    );
    WANT.1.notify_one();
    count(stat::HANDED, 1);
    true
}

/// A number the thread of the frees is to go up to: the highest asked, never lower.
fn want(at: &mut u64, finished: u64) {
    *at = (*at).max(finished);
}

/// What the thread of the frees does next: the number to go up to if it is above what it did, else none.
fn next(want: u64, done: u64) -> Option<u64> {
    (want > done).then_some(want)
}

fn burier() {
    crate::threadcpu::register("bury");
    let mut done = 0u64;
    loop {
        let finished = {
            let mut at = WANT.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(n) = next(*at, done) {
                    break n;
                }
                at = WANT.1.wait(at).unwrap_or_else(|e| e.into_inner());
            }
        };
        done = finished;
        let began = std::time::Instant::now();
        let n = bury(finished);
        count(stat::BURIED, n as u64);
        spent(stat::BURY_THERE, began);
    }
}

/// Microseconds (bit 2) the wait for a fetch looks at the fence's value before it blocks (`VICTORY_LAND_SPIN_US`).
fn spin_us() -> u64 {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("VICTORY_LAND_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(150u64)
            .min(2000)
    })
}

/// Looks until `done` says so or `budget` has passed: whether it did. (The look at a fence's value costs a few tens of
/// nanoseconds; the pause keeps the other thread of the core going.)
fn look_until(budget: std::time::Duration, mut done: impl FnMut() -> bool) -> bool {
    let began = std::time::Instant::now();
    loop {
        if done() {
            return true;
        }
        if began.elapsed() >= budget {
            return false;
        }
        std::hint::spin_loop();
    }
}

/// Bit 2: whether the fetch signalled as `value` on `fence` finished within the look. Then the wait for the event is not
/// needed; if not, the caller waits for the event as before. Always false with the bit off.
pub(super) fn fetch_done(fence: &ID3D12Fence, value: u64) -> bool {
    if bits() & 2 == 0 {
        return false;
    }
    let began = std::time::Instant::now();
    // SAFETY: a plain query of the fence's value, which only goes up.
    let caught = look_until(
        std::time::Duration::from_micros(spin_us()),
        || unsafe { fence.GetCompletedValue() } >= value,
    );
    count(
        if caught {
            stat::SPIN_HIT
        } else {
            stat::SPIN_MISS
        },
        1,
    );
    spent(stat::SPIN_US, began);
    caught
}

/// The per-frame line of the thread's own work (`frames` frames since the last).
pub(super) fn log(frames: f64) {
    let s: Vec<f64> = STATS
        .iter()
        .map(|r| r.swap(0, Relaxed) as f64 / frames)
        .collect();
    let ms = |which: usize| s[which] / 1000.0;
    tracing::info!(
        "the landing thread's own work per frame (VICTORY_LAND_FAST={}): {:.2} ms before a landing (owed landings finished), \
         {:.2} ms telling the title (read-backs, writes, fence sets); after it: frees {:.2} ms here and {:.2} ms on the thread of \
         their own ({:.0} objects, {:.1} handed to it), messages {:.2} ms, owed work {:.2} ms, the line's books {:.2} ms; the fetch's \
         wait was caught by a look at the fence {:.1} times and not {:.1} ({:.2} ms looking)",
        bits(),
        ms(stat::OPENING),
        ms(stat::TELLING),
        ms(stat::BURY_HERE),
        ms(stat::BURY_THERE),
        s[stat::BURIED],
        s[stat::HANDED],
        ms(stat::MESSAGES),
        ms(stat::PENDING),
        ms(stat::BOOKS),
        s[stat::SPIN_HIT],
        s[stat::SPIN_MISS],
        ms(stat::SPIN_US),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number the thread of the frees goes up to only rises, and it does nothing when it is already there.
    #[test]
    fn the_frees_go_up_to_the_highest_number_asked_and_never_twice() {
        let mut at = 0;
        want(&mut at, 5);
        want(&mut at, 3);
        assert_eq!(at, 5);
        assert_eq!(next(at, 0), Some(5));
        assert_eq!(next(at, 5), None);
        want(&mut at, 9);
        assert_eq!(next(at, 5), Some(9));
        assert_eq!(next(at, 9), None);
    }

    /// A look that finds what it looks for says so at once, one that never does gives up after its budget, and neither
    /// looks more than needed.
    #[test]
    fn a_look_ends_when_it_finds_or_when_its_budget_is_spent() {
        let mut looks = 0;
        assert!(look_until(std::time::Duration::from_millis(50), || {
            looks += 1;
            looks == 3
        }));
        assert_eq!(looks, 3);
        let began = std::time::Instant::now();
        assert!(!look_until(std::time::Duration::from_millis(2), || false));
        let spent = began.elapsed();
        assert!(spent >= std::time::Duration::from_millis(2), "{spent:?}");
        assert!(spent < std::time::Duration::from_millis(500), "{spent:?}");
        // No budget: one look.
        let mut once = 0;
        assert!(!look_until(std::time::Duration::ZERO, || {
            once += 1;
            false
        }));
        assert_eq!(once, 1);
    }
}

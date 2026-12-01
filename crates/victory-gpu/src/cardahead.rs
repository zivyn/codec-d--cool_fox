//! The twin of a copy in the card's memory, made while the lane stands idle (`VICTORY_CARD_BEFORE_AHEAD=1`, off; branch
//! perf/lanephase2).
//!
//! `Host::card_before`, the first thing a submission does for the card at the opening cutscene's entry (190-500 ms of the lane
//! there), makes the "before" twin of every copy whose shader writes are declared for the first time
//! ([`crate::shadow::Shadow::card_make_before`]): a device-local buffer of 16 bytes for each 64 KiB piece of the copy
//! (`Host::uav_buffer`: `CreateCommittedResource` and a residency call, under the driver's allocation lock that the
//! translators also stand in during the stall). It is the one part of `card_before` that needs nothing of the submission:
//! not its number (the host's `QUEUE_ORDER`, which orders what goes on the queue and the notes of what was sent), not its
//! lists, not the copy's bytes. The buffer is empty when it is made; what fills it, the hash of every piece of the copy after
//! the sends, stays in the submission's sync list (`whole`), which `card_make_before` still answers `true` for when it takes
//! the buffer made here instead of making one.
//!
//! So: a thread that records a list says here (from `Shadow::shader_writes` / `gpu_writes`) that a copy will be declared;
//! while the lane stands idle at a list not translated yet (the same stand as [`crate::prefill`]'s, which calls [`run`]) it
//! makes a few of those buffers, a few milliseconds at a time, and keeps them here, by the copy's number, until the submission
//! asks ([`adopt`]). The copy's own twin stays empty until then: every reader of a twin (`Shadow::has_before`, `card_sides`)
//! takes a copy that has one for a copy whose pieces are hashed, and this one's are not. A copy that is gone, or never declared
//! by a submission, lets its buffer go at the next [`run`].
//!
//! What it does not touch: the sends (`send::take`), the sync list, the order lock. What it adds: a CreateCommittedResource
//! on the idle lane while the translators may be in the same lock (so a stall that the lock makes could grow by what the lane
//! holds it: a few ms a go, and the next go after as long as the last took), and device memory for copies that are never
//! declared (at most [`MOST_MADE`] buffers of 64 KiB or so).
//!
//! The counters of what `card_make_before` makes at the submission ([`made_late`]) are kept whether the switch is on or not,
//! and said in a line once a second: that is how much of `card_before` this can take out at all.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

/// Copies waiting for their twin, at most (the oldest are let go when more come).
const MOST_QUEUE: usize = 4096;
/// Copies ever offered, at most (each is offered once).
const MOST_SEEN: usize = 1 << 17;
/// Twins made and not taken yet, at most.
const MOST_MADE: usize = 512;
/// One go makes at most this many, and stops after this long.
const GO_MAX: usize = 4;
const GO_LIMIT: std::time::Duration = std::time::Duration::from_millis(3);

/// Whether the twins are made early (`VICTORY_CARD_BEFORE_AHEAD=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BEFORE_AHEAD").is_some_and(|v| v == "1"))
}

#[derive(Default)]
struct Offers {
    queue: VecDeque<Weak<Shadow>>,
    /// The numbers of the copies offered already.
    seen: HashSet<u64>,
}

static OFFERS: Mutex<Option<Offers>> = Mutex::new(None);
/// What [`OFFERS`] holds (read without its lock).
static HELD: AtomicUsize = AtomicUsize::new(0);
/// The twins made and not taken yet, by the copy's number.
static MADE: Mutex<Option<HashMap<u64, (Weak<Shadow>, ID3D12Resource)>>> = Mutex::new(None);

static OFFERED: AtomicU64 = AtomicU64::new(0);
static MADE_AHEAD: AtomicU64 = AtomicU64::new(0);
static AHEAD_NS: AtomicU64 = AtomicU64::new(0);
static NOT_WANTED: AtomicU64 = AtomicU64::new(0);
static ADOPTED: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static LATE_NS: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);
static LAST_LINE_MS: AtomicU64 = AtomicU64::new(0);

/// A thread that records a list says shaders of the list will write the copy `copy`, a card copy, when it is submitted.
/// Never waits.
#[inline]
pub(crate) fn offer(copy: &Arc<Shadow>) {
    if !on() || !copy.wants_before_ahead() {
        return;
    }
    let Ok(mut offers) = OFFERS.try_lock() else {
        return;
    };
    let offers = offers.get_or_insert_with(Offers::default);
    if offers.seen.len() >= MOST_SEEN || !offers.seen.insert(copy.id()) {
        return;
    }
    if offers.queue.len() >= MOST_QUEUE {
        offers.queue.pop_front();
        LET_GO.fetch_add(1, Relaxed);
    }
    offers.queue.push_back(Arc::downgrade(copy));
    HELD.store(offers.queue.len(), Relaxed);
    OFFERED.fetch_add(1, Relaxed);
}

/// Whether [`run`] has copies to make twins for.
#[inline]
pub(crate) fn pending() -> bool {
    on() && HELD.load(Relaxed) > 0
}

/// The twin made for the copy numbered `id`, if one was (`Shadow::card_make_before`).
pub(crate) fn adopt(id: u64) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    let taken = MADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()?
        .remove(&id)?;
    ADOPTED.fetch_add(1, Relaxed);
    Some(taken.1)
}

/// `card_make_before` made a twin at the submission, and it took `ns`.
pub(crate) fn made_late(ns: u64) {
    LATE.fetch_add(1, Relaxed);
    LATE_NS.fetch_add(ns, Relaxed);
    report_late();
}

/// The lane stands idle at a list not translated yet: makes a few twins, at most [`GO_MAX`] and [`GO_LIMIT`] of the lane's time.
pub(crate) fn run() {
    if !on() {
        return;
    }
    let Some(host) = crate::host::host() else {
        crate::prefill::rest(std::time::Duration::from_millis(50));
        return;
    };
    let began = std::time::Instant::now();
    // (The twins of copies that are gone, or whose copy was let go without a submission taking them, are let go of here.)
    let held = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let map = made.get_or_insert_with(HashMap::new);
        let before = map.len();
        map.retain(|_, (copy, _)| copy.strong_count() > 0);
        LET_GO.fetch_add((before - map.len()) as u64, Relaxed);
        map.len()
    };
    let mut room = MOST_MADE.saturating_sub(held);
    let mut done = 0;
    while room > 0 && done < GO_MAX && began.elapsed() < GO_LIMIT {
        let next = {
            let mut offers = OFFERS.lock().unwrap_or_else(|e| e.into_inner());
            let Some(offers) = offers.as_mut() else {
                break;
            };
            let next = offers.queue.pop_front();
            HELD.store(offers.queue.len(), Relaxed);
            next
        };
        let Some(next) = next else {
            break;
        };
        let Some(copy) = next.upgrade() else {
            LET_GO.fetch_add(1, Relaxed);
            continue;
        };
        let at = std::time::Instant::now();
        let twin = copy.card_make_before_ahead(|size| {
            let twin = host.uav_buffer(crate::shadow::card_hash_bytes(size))?;
            crate::host::name(&twin, || {
                "title buffer on the card, hashes of its pieces".into()
            });
            Some(twin)
        });
        match twin {
            Some(twin) => {
                MADE.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(HashMap::new)
                    .insert(copy.id(), (Arc::downgrade(&copy), twin));
                MADE_AHEAD.fetch_add(1, Relaxed);
                AHEAD_NS.fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
                room -= 1;
                done += 1;
            }
            None => {
                NOT_WANTED.fetch_add(1, Relaxed);
            }
        }
    }
    // The next go after as long as this one took, as the prefill's (a go that made nothing, as many twins as are allowed held:
    // 5 ms, so that the lane does not come back at once).
    crate::prefill::rest(if done == 0 {
        began.elapsed().max(std::time::Duration::from_millis(5))
    } else {
        began.elapsed()
    });
    say_once_a_second();
}

/// One line a second at most, while the twins are made.
fn say_once_a_second() {
    let now = crate::host::coarse_ms();
    let last = LAST_LINE_MS.load(Relaxed);
    if now.saturating_sub(last) < 1000
        || LAST_LINE_MS
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    tracing::info!(
        "the twins of copies in the card's memory made while the lane stood idle (VICTORY_CARD_BEFORE_AHEAD=1), since the last line: {} copies offered, {} twins made early in {:.1} ms, {} copies not wanting one any more, {} taken by a submission, {} made by a submission after all ({:.1} ms), {} let go; {} copies waiting",
        take(&OFFERED),
        take(&MADE_AHEAD),
        take(&AHEAD_NS) as f64 / 1e6,
        take(&NOT_WANTED),
        take(&ADOPTED),
        take(&LATE),
        take(&LATE_NS) as f64 / 1e6,
        take(&LET_GO),
        HELD.load(Relaxed),
    );
}

/// With the switch off, a line once a second from the submission's side: how many twins the submissions made and how long it
/// took, the number that says whether making them early can win anything.
fn report_late() {
    if on() {
        return;
    }
    let now = crate::host::coarse_ms();
    let last = LAST_LINE_MS.load(Relaxed);
    if now.saturating_sub(last) < 1000
        || LAST_LINE_MS
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    tracing::info!(
        "twins of copies in the card's memory made by the submissions (VICTORY_CARD_BEFORE_AHEAD off), since the last line: {} made in {:.1} ms",
        LATE.swap(0, Relaxed),
        LATE_NS.swap(0, Relaxed) as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_made_or_taken_while_off() {
        // (The switch is read once from the environment: the tests run with it unset.)
        if on() {
            return;
        }
        assert!(!pending());
        assert!(adopt(1).is_none());
        run();
        assert!(!pending());
    }
}

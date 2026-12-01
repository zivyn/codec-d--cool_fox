//! The first taking of a copy's range while the lane stands idle (`VICTORY_FRONT_PREFILL=1`, off; branch perf/lanephase1).
//!
//! At the opening cutscene's entry the lane stands for seconds at "lists not translated yet" (the translators wait one
//! after the other for the driver's lock) and, when the list it stands at is done, its first submission's refreshes take
//! some 350-420 ms (`kept_front`, one flush, the largest of the frame) before anything goes on: the copies of the buffers
//! that list binds were made by the translators during the stall, none of their pages was ever taken (`pages the refreshes
//! took into copies per frame, by cause: ... never taken before`, 12,000 pages of 64 KiB a frame, 83 % of what the
//! refreshes take) and the lane, the kept threads and the processors stood idle meanwhile.
//!
//! This takes those pages early. A thread that records a list tells here, as the list's step is made
//! ([`crate::host::HostList::defer_refresh`]), which range of which copy the list will refresh at its submission. While the
//! lane stands idle at a list that is not translated yet ([`crate::queue`]'s idle wait), it takes the oldest of those
//! offers whose range nothing ever took ([`crate::shadow::Shadow::untaken`]) and refreshes it as the submission would,
//! with [`crate::shadow::Shadow::update`] on the kept threads and on its own, a few milliseconds at a time (it goes back to
//! the line when anything moves).
//!
//! Why the copy is right all the same: `update` asks the write watch about the range and takes the pages as of that asking,
//! exactly what a refresh of the submission does, only earlier. Whatever the title writes after it is noted by the kernel's
//! watch and the ledger and is taken again by the submission's own refresh, which finds the range no longer "nothing new"
//! and takes those pages alone. So the copy at the submission holds the same bytes as without this, whichever of the
//! title's writes came between (`VICTORY_REFRESH_CHECK` looks for the opposite). It runs on the lane's thread with the lane
//! between two entries, so no phase of the lane runs beside it; the other threads that touch a copy (landings, texture
//! refreshes, the kept threads of a flush) do so beside any refresh. A copy shaders write, a copy in place, and a copy of
//! memory the kernel does not watch (whose `update` takes the range whole every time and notes nothing: the early taking
//! would be done twice) are left out.
//!
//! Cost when off: a read of a flag at each step a list makes. When on: a try-lock and a push for each such step, and a look
//! at the offers only while the lane is idle at lists.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::shadow::Shadow;

/// Offers held at most; the oldest are let go when more come.
const MOST_OFFERS: usize = 4096;
/// A step smaller than this is not worth an offer.
const LEAST_BYTES: usize = 64 << 10;
/// What one go of [`run`] takes at most (bytes of range, offers looked at): a few ms of the kept threads.
const SLICE_BYTES: usize = 24 << 20;
const SLICE_LOOKS: usize = 192;
/// Copies whose early taking came to nothing (the memory is not watched): never offered again, this many at most.
const MOST_BAD: usize = 8192;

/// Whether the early taking is on (`VICTORY_FRONT_PREFILL=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRONT_PREFILL").is_some_and(|v| v == "1"))
}

/// A range of a copy that a list refreshes at its submission.
struct Offer {
    copy: Weak<Shadow>,
    from: usize,
    len: usize,
}

static QUEUE: Mutex<VecDeque<Offer>> = Mutex::new(VecDeque::new());
/// What [`QUEUE`] holds (read without its lock).
static HELD: AtomicUsize = AtomicUsize::new(0);
/// By address: the copies [`run`] took a range of and found it still untaken.
static BAD: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

static OFFERED: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);
static LOOKED: AtomicU64 = AtomicU64::new(0);
static TAKEN_RANGES: AtomicU64 = AtomicU64::new(0);
static TAKEN_BYTES: AtomicU64 = AtomicU64::new(0);
static NS: AtomicU64 = AtomicU64::new(0);
static GOES: AtomicU64 = AtomicU64::new(0);
static UNWATCHED: AtomicU64 = AtomicU64::new(0);
static LAST_LINE_MS: AtomicU64 = AtomicU64::new(0);

/// A thread that records a list says the list will refresh `[from, from + len)` of `copy` when it is submitted. Never waits.
#[inline]
pub(crate) fn offer(copy: &Arc<Shadow>, from: usize, len: usize) {
    if len < LEAST_BYTES || !on() {
        return;
    }
    let Ok(mut queue) = QUEUE.try_lock() else {
        return;
    };
    if queue.len() >= MOST_OFFERS {
        queue.pop_front();
        LET_GO.fetch_add(1, Relaxed);
    }
    queue.push_back(Offer {
        copy: Arc::downgrade(copy),
        from,
        len,
    });
    HELD.store(queue.len(), Relaxed);
    OFFERED.fetch_add(1, Relaxed);
}

/// Whether [`run`] has something to look at (one relaxed load).
#[inline]
pub(crate) fn pending() -> bool {
    on() && HELD.load(Relaxed) > 0
}

/// What [`pick`] says of an offer.
#[derive(Debug, PartialEq)]
pub(crate) enum Said {
    /// Take it.
    Take,
    /// Not this: leave it out (taken, in use, small, gone).
    Leave,
}

/// Takes offers off the front of `queue` until `bytes` of range or `looks` offers are looked at, `say` deciding each, and
/// groups those taken by copy (`key`), in the order each copy first came. A copy's ranges stay in the order offered.
fn pick<C: Clone>(
    queue: &mut VecDeque<(C, usize, usize)>,
    bytes: usize,
    looks: usize,
    key: impl Fn(&C) -> usize,
    say: impl Fn(&C, usize, usize) -> Said,
) -> Vec<(C, Vec<(usize, usize)>)> {
    let mut groups: Vec<(C, Vec<(usize, usize)>)> = Vec::new();
    let (mut spent, mut seen) = (0usize, 0usize);
    while spent < bytes && seen < looks {
        let Some((copy, from, len)) = queue.pop_front() else {
            break;
        };
        seen += 1;
        if say(&copy, from, len) == Said::Leave {
            continue;
        }
        spent += len;
        match groups.iter_mut().find(|(c, _)| key(c) == key(&copy)) {
            Some((_, ranges)) => ranges.push((from, from + len)),
            None => groups.push((copy, vec![(from, from + len)])),
        }
    }
    groups
}

/// The lane stands idle at a list that is not translated yet: takes a few milliseconds of the oldest offers' ranges that
/// nothing took, and returns (the caller looks at the line again and comes back while offers are held).
pub(crate) fn run() {
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let mut offers: VecDeque<(Arc<Shadow>, usize, usize)> = VecDeque::new();
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        // A copy that is gone is let go of at once; a slice's worth of the others is taken out.
        let mut at = 0;
        while at < SLICE_LOOKS * 2 && !queue.is_empty() {
            at += 1;
            let Some(offer) = queue.pop_front() else {
                break;
            };
            match offer.copy.upgrade() {
                Some(copy) => offers.push_back((copy, offer.from, offer.len)),
                None => {
                    LET_GO.fetch_add(1, Relaxed);
                }
            }
            if offers.len() >= SLICE_LOOKS {
                break;
            }
        }
        HELD.store(queue.len(), Relaxed);
    }
    let bad = BAD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default();
    let looked = offers.len() as u64;
    let groups = pick(
        &mut offers,
        SLICE_BYTES,
        SLICE_LOOKS,
        |c: &Arc<Shadow>| Arc::as_ptr(c) as usize,
        |c, from, len| {
            if bad.contains(&(Arc::as_ptr(c) as usize))
                || !c.untaken(from as u64, (from + len) as u64)
            {
                Said::Leave
            } else {
                Said::Take
            }
        },
    );
    LOOKED.fetch_add(looked, Relaxed);
    if groups.is_empty() {
        return;
    }
    let ranges: u64 = groups.iter().map(|g| g.1.len() as u64).sum();
    let taken = Arc::new(AtomicU64::new(0));
    let bad_found = Arc::new(Mutex::new(Vec::<usize>::new()));
    {
        let (taken, bad_found) = (taken.clone(), bad_found.clone());
        crate::shadow::wide_each(groups.len(), move |i| {
            let (copy, ranges) = &groups[i];
            for &(from, to) in ranges {
                taken.fetch_add(copy.update(from, to - from) as u64, Relaxed);
                // Still untaken after its refresh: the memory is not watched, a later refresh takes it whole again.
                if copy.untaken(from as u64, to as u64) {
                    bad_found
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(Arc::as_ptr(copy) as usize);
                    UNWATCHED.fetch_add(1, Relaxed);
                    break;
                }
            }
        });
    }
    let found = std::mem::take(&mut *bad_found.lock().unwrap_or_else(|e| e.into_inner()));
    if !found.is_empty() {
        let mut bad = BAD.lock().unwrap_or_else(|e| e.into_inner());
        let set = bad.get_or_insert_with(HashSet::new);
        if set.len() + found.len() > MOST_BAD {
            set.clear();
        }
        set.extend(found);
    }
    TAKEN_RANGES.fetch_add(ranges, Relaxed);
    TAKEN_BYTES.fetch_add(taken.load(Relaxed), Relaxed);
    NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    GOES.fetch_add(1, Relaxed);
    say_once_a_second();
}

/// One line a second at most, while the early taking works.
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
        "the first taking of copies' ranges while the lane stood idle at lists (VICTORY_FRONT_PREFILL=1), since the last line: {} offers made, {} let go (full or the copy gone), {} looked at, {} ranges taken in {} goes: {:.1} MB in {:.1} ms (the lane's wall, kept threads helping); {} copies left out for taking nothing (memory not watched); {} offers held",
        take(&OFFERED),
        take(&LET_GO),
        take(&LOOKED),
        take(&TAKEN_RANGES),
        take(&GOES),
        take(&TAKEN_BYTES) as f64 / 1e6,
        take(&NS) as f64 / 1e6,
        take(&UNWATCHED),
        HELD.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue(offers: &[(u32, usize, usize)]) -> VecDeque<(u32, usize, usize)> {
        offers.iter().copied().collect()
    }

    /// Offers are taken from the front, grouped by copy in the order each copy came, a copy's ranges in the order offered.
    #[test]
    fn offers_are_grouped_by_copy_in_the_order_they_came() {
        let mut q = queue(&[
            (1, 0, 100),
            (2, 0, 50),
            (1, 200, 100),
            (3, 10, 10),
            (2, 100, 50),
        ]);
        let got = pick(
            &mut q,
            usize::MAX,
            usize::MAX,
            |c| *c as usize,
            |_, _, _| Said::Take,
        );
        assert!(q.is_empty());
        assert_eq!(
            got,
            vec![
                (1, vec![(0, 100), (200, 300)]),
                (2, vec![(0, 50), (100, 150)]),
                (3, vec![(10, 20)])
            ]
        );
    }

    /// What `say` leaves out is gone (not put back) and takes nothing of the slice's bytes.
    #[test]
    fn a_range_that_is_left_out_costs_nothing_of_the_slice() {
        let mut q = queue(&[(1, 0, 1000), (2, 0, 600), (3, 0, 600), (4, 0, 600)]);
        let got = pick(
            &mut q,
            1000,
            usize::MAX,
            |c| *c as usize,
            |c, _, _| if *c == 1 { Said::Leave } else { Said::Take },
        );
        // 2 (600) is taken, 3 (600 more: 1200 >= 1000) ends the slice with 3 in it; 4 stays held.
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].0, 4);
    }

    /// The slice ends after `looks` offers whatever they were, so a queue of offers that are all left out cannot hold the lane.
    #[test]
    fn the_number_of_looks_bounds_a_slice() {
        let mut q = queue(&(0..100).map(|i| (i, 0, 10)).collect::<Vec<_>>());
        let got = pick(
            &mut q,
            usize::MAX,
            7,
            |c| *c as usize,
            |_, _, _| Said::Leave,
        );
        assert!(got.is_empty());
        assert_eq!(q.len(), 93);
    }

    /// Small steps and the switch off make no offer; offers are bounded and the oldest go first.
    #[test]
    fn the_queue_is_bounded_and_off_means_nothing_is_held() {
        // (The switch is read once from the environment: with it unset in the tests nothing is ever held.)
        if on() {
            return;
        }
        assert!(!pending());
        assert_eq!(HELD.load(Relaxed), 0);
    }
}

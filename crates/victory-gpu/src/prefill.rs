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
//! would be done twice) are left out. Not to be combined with `VICTORY_LAND_OWN`: a take lands what is owed over its range
//! and spends the copy's forced-landing budget earlier than the submission would.
//!
//! A go is bounded (`SLICE_BYTES` of range; `CHUNK` for one piece of one offer: a bigger offer is cut at a 64 KiB line and
//! its rest goes back to the front of the queue, as do the offers a go did not reach), and the lane takes the next go only
//! after as long as the last took (at most half of the wall). The wall time of a go is booked as idle at lists
//! (`lw_idle_translate`), so the stall's length reads the same with the switch on or off; the prefill's own line says how
//! much of it was this. `VICTORY_PREFILL_CHECK=1` (diagnostics) looks at whole blocks of what was taken, see [`check`].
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
/// What one go of [`run`] takes at most (bytes of range): a few ms of the kept threads.
const SLICE_BYTES: usize = 16 << 20;
/// What one piece of one offer is at most; the rest of a bigger offer waits for the next go.
const CHUNK: usize = 4 << 20;
/// Offers one go looks at at most.
const SLICE_LOOKS: usize = 192;
/// The lines of a copy's blocks (`shadow::PAGE`).
const BLOCK: usize = 64 << 10;
/// Copies whose early taking came to nothing (the memory is not watched): never offered again, this many at most.
const MOST_BAD: usize = 8192;
/// Ranges taken that [`check`] has not looked at yet, at most.
const MOST_RECORDS: usize = 65_536;
/// What [`check`] reads at most in one call (bytes).
const CHECK_BYTES: usize = 32 << 20;

/// Whether the early taking is on (`VICTORY_FRONT_PREFILL=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRONT_PREFILL").is_some_and(|v| v == "1"))
}

/// Whether what was taken early is looked at whole after the submissions' refreshes (`VICTORY_PREFILL_CHECK=1` with the
/// early taking on; read once; reads title memory again for every block it took: a row for the oracle, not for timing).
fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_PREFILL_CHECK").is_some_and(|v| v == "1"))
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
/// By the copy's number: the copies [`run`] took a range of and found it still untaken.
static BAD: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Ranges taken, for [`check`] (copy, from, to).
static RECORDS: Mutex<VecDeque<(Weak<Shadow>, usize, usize)>> = Mutex::new(VecDeque::new());
/// The microsecond (of [`now_us`]) before which [`run`] is not called again: it waits as long as the last go took.
static RESUME_US: AtomicU64 = AtomicU64::new(0);

static OFFERED: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);
static LOOKED: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static SPLIT: AtomicU64 = AtomicU64::new(0);
static TAKEN_RANGES: AtomicU64 = AtomicU64::new(0);
static TAKEN_BYTES: AtomicU64 = AtomicU64::new(0);
static NS: AtomicU64 = AtomicU64::new(0);
static GOES: AtomicU64 = AtomicU64::new(0);
static UNWATCHED: AtomicU64 = AtomicU64::new(0);
static LAST_LINE_MS: AtomicU64 = AtomicU64::new(0);
static CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CHECK_LINE_MS: AtomicU64 = AtomicU64::new(0);

fn now_us() -> u64 {
    static BASE: OnceLock<std::time::Instant> = OnceLock::new();
    BASE.get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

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

/// Whether [`run`] has something to look at and the last go was long enough ago (two relaxed loads).
#[inline]
pub(crate) fn pending() -> bool {
    ((on() && HELD.load(Relaxed) > 0) || crate::cardahead::pending()) && now_us() >= RESUME_US.load(Relaxed)
}

/// A go of the lane's idle work took `wall`: the next one comes after as long (at most half of the lane's wall).
pub(crate) fn rest(wall: std::time::Duration) {
    RESUME_US.fetch_max(now_us() + wall.as_micros() as u64, Relaxed);
}

/// What [`take_slice`] says of an offer.
#[derive(Debug, PartialEq)]
pub(crate) enum Said {
    /// Take it.
    Take,
    /// Not this: leave it out (taken, in use, not watched).
    Leave,
}

/// What one slice did.
#[derive(Debug, Default, PartialEq)]
struct Counts {
    /// Offers popped and looked at.
    looked: u64,
    /// Of them, left out for good.
    left_out: u64,
    /// Offers cut in two (the rest went back to the front).
    split: u64,
}

/// Takes offers off the front of `queue` until `bytes` of range are taken or `looks` offers are looked at, `say` deciding
/// each, and groups those taken by copy (`key`), in the order each copy first came, a copy's ranges in the order offered.
/// An offer bigger than `chunk` (or than what is left of `bytes`) is taken in part, cut at a 64 KiB line, and its rest goes
/// back to the front of the queue; an offer the slice does not reach stays where it was.
fn take_slice<C: Clone>(
    queue: &mut VecDeque<(C, usize, usize)>,
    bytes: usize,
    chunk: usize,
    looks: usize,
    key: impl Fn(&C) -> usize,
    say: impl Fn(&C, usize, usize) -> Said,
) -> (Vec<(C, Vec<(usize, usize)>)>, Counts) {
    let mut groups: Vec<(C, Vec<(usize, usize)>)> = Vec::new();
    let mut counts = Counts::default();
    let mut spent = 0usize;
    while spent < bytes && (counts.looked as usize) < looks {
        let Some((copy, from, len)) = queue.pop_front() else {
            break;
        };
        counts.looked += 1;
        if say(&copy, from, len) == Said::Leave {
            counts.left_out += 1;
            continue;
        }
        let room = bytes - spent;
        let mut cut = len.min(chunk).min(room);
        if cut < len {
            if cut < BLOCK {
                // Not worth a go of its own: the next slice takes it whole (and this look is not counted).
                queue.push_front((copy, from, len));
                counts.looked -= 1;
                break;
            }
            // At a line of 64 KiB, so that the pages taken are whole ones.
            let end = (from + cut) / BLOCK * BLOCK;
            if end > from {
                cut = end - from;
            }
            queue.push_front((copy.clone(), from + cut, len - cut));
            counts.split += 1;
        }
        spent += cut;
        match groups.iter_mut().find(|(c, _)| key(c) == key(&copy)) {
            Some((_, ranges)) => ranges.push((from, from + cut)),
            None => groups.push((copy, vec![(from, from + cut)])),
        }
    }
    (groups, counts)
}

/// `rest` goes back to the front of `queue`, in its order.
fn put_back<T>(queue: &mut VecDeque<T>, rest: VecDeque<T>) {
    for one in rest.into_iter().rev() {
        queue.push_front(one);
    }
}

/// The lane stands idle at a list that is not translated yet: takes a few milliseconds of the oldest offers' ranges that
/// nothing took, and returns (the caller looks at the line again and comes back while offers are held, after as long as
/// this took).
pub(crate) fn run() {
    // (`VICTORY_CARD_BEFORE_AHEAD`: first the twins of copies lists declared shader writes of, which take the lane's time as well
    // and set the pace themselves.)
    let whole = std::time::Instant::now();
    crate::cardahead::run();
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let mut local: VecDeque<(Arc<Shadow>, usize, usize)> = VecDeque::new();
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        // A copy that is gone is let go of at once; a go's worth of the others is taken out.
        while local.len() < SLICE_LOOKS {
            let Some(offer) = queue.pop_front() else {
                break;
            };
            match offer.copy.upgrade() {
                Some(copy) => local.push_back((copy, offer.from, offer.len)),
                None => {
                    LET_GO.fetch_add(1, Relaxed);
                }
            }
        }
        HELD.store(queue.len(), Relaxed);
    }
    let (groups, counts) = {
        let bad = BAD.lock().unwrap_or_else(|e| e.into_inner());
        take_slice(
            &mut local,
            SLICE_BYTES,
            CHUNK,
            SLICE_LOOKS,
            |c: &Arc<Shadow>| Arc::as_ptr(c) as usize,
            |c, from, len| {
                if bad.as_ref().is_some_and(|set| set.contains(&c.id()))
                    || !c.untaken(from as u64, (from + len) as u64)
                {
                    Said::Leave
                } else {
                    Said::Take
                }
            },
        )
    };
    // What the go did not reach goes back, first in line.
    if !local.is_empty() {
        let rest: VecDeque<Offer> = local
            .into_iter()
            .map(|(copy, from, len)| Offer {
                copy: Arc::downgrade(&copy),
                from,
                len,
            })
            .collect();
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        put_back(&mut queue, rest);
        while queue.len() > MOST_OFFERS {
            queue.pop_back();
            LET_GO.fetch_add(1, Relaxed);
        }
        HELD.store(queue.len(), Relaxed);
    }
    LOOKED.fetch_add(counts.looked, Relaxed);
    LEFT_OUT.fetch_add(counts.left_out, Relaxed);
    SPLIT.fetch_add(counts.split, Relaxed);
    if !groups.is_empty() {
        let ranges: u64 = groups.iter().map(|g| g.1.len() as u64).sum();
        let taken = Arc::new(AtomicU64::new(0));
        let bad_found = Arc::new(Mutex::new(Vec::<u64>::new()));
        let checking = check_on();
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
                            .push(copy.id());
                        UNWATCHED.fetch_add(1, Relaxed);
                        break;
                    }
                    if checking {
                        let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
                        if records.len() >= MOST_RECORDS {
                            records.pop_front();
                        }
                        records.push_back((Arc::downgrade(copy), from, to));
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
        GOES.fetch_add(1, Relaxed);
    }
    let wall = began.elapsed();
    NS.fetch_add(wall.as_nanos() as u64, Relaxed);
    // The next go after as long as this one took: at most half of the lane's wall (and of the kept threads').
    // (As long as the whole call took, the twins' go before it included: not as long as this part alone.)
    rest(whole.elapsed());
    say_once_a_second();
}

/// After the front refresh of a submission (`VICTORY_PREFILL_CHECK=1`): looks at WHOLE 64 KiB blocks of ranges taken early
/// (up to 32 MB of them a call; each range once) against title memory. A block whose bytes differ from the title's and that
/// the title did not write after the asking the copy holds it by was left stale by something: said as a WARN "prefill stale"
/// (the copy, the address, the asking, what the records say). `VICTORY_REFRESH_CHECK` reads 256 bytes of each 64 KiB block
/// and says so only after three askings; this reads all of it and says it at once. A write of the title's that no asking has
/// found yet and no guard saw (private memory the kernel watches) is also "stale" here: read a count of some blocks as such,
/// a count that grows with the ranges taken as a hole.
pub(crate) fn check() {
    if !check_on() {
        return;
    }
    let mut bytes = 0usize;
    let mut sum = [0u64; 3];
    while bytes < CHECK_BYTES {
        let Some((copy, from, to)) = RECORDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
        else {
            break;
        };
        let Some(copy) = copy.upgrade() else { continue };
        bytes += to - from;
        let [compared, not_taken, stale] = copy.look_whole_blocks(from, to);
        sum[0] += compared;
        sum[1] += not_taken;
        sum[2] += stale;
    }
    for (total, n) in CHECKED.iter().zip(sum) {
        total.fetch_add(n, Relaxed);
    }
    let now = crate::host::coarse_ms();
    let last = CHECK_LINE_MS.load(Relaxed);
    if now.saturating_sub(last) < 1000
        || CHECK_LINE_MS
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    tracing::info!(
        "the blocks taken early looked at whole after the refreshes (VICTORY_PREFILL_CHECK=1), since the last line: {} blocks of 64 KiB compared with title memory, {} not taken (skipped), {} stale (prefill stale); {} ranges waiting",
        take(&CHECKED[0]),
        take(&CHECKED[1]),
        take(&CHECKED[2]),
        RECORDS.lock().unwrap_or_else(|e| e.into_inner()).len(),
    );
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
        "the first taking of copies' ranges while the lane stood idle at lists (VICTORY_FRONT_PREFILL=1), since the last line: {} offers made, {} let go (full or the copy gone), {} looked at, {} of them left out (taken already or not watched), {} cut in two, {} ranges taken in {} goes: {:.1} MB; {:.1} ms of the lane's wall in all the goes (booked as idle at lists); {} copies left out for taking nothing (memory not watched); {} offers held",
        take(&OFFERED),
        take(&LET_GO),
        take(&LOOKED),
        take(&LEFT_OUT),
        take(&SPLIT),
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

    const K: usize = 1 << 10;

    fn queue(offers: &[(u32, usize, usize)]) -> VecDeque<(u32, usize, usize)> {
        offers.iter().copied().collect()
    }

    fn all(_: &u32, _: usize, _: usize) -> Said {
        Said::Take
    }

    /// Offers are taken from the front, grouped by copy in the order each copy came, a copy's ranges in the order offered.
    #[test]
    fn offers_are_grouped_by_copy_in_the_order_they_came() {
        let mut q = queue(&[
            (1, 0, 100 * K),
            (2, 0, 50 * K),
            (1, 200 * K, 100 * K),
            (3, 10 * K, 10 * K),
            (2, 100 * K, 50 * K),
        ]);
        let (got, counts) = take_slice(
            &mut q,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            |c| *c as usize,
            all,
        );
        assert!(q.is_empty());
        assert_eq!(
            counts,
            Counts {
                looked: 5,
                left_out: 0,
                split: 0
            }
        );
        assert_eq!(
            got,
            vec![
                (1, vec![(0, 100 * K), (200 * K, 300 * K)]),
                (2, vec![(0, 50 * K), (100 * K, 150 * K)]),
                (3, vec![(10 * K, 20 * K)])
            ]
        );
    }

    /// What `say` leaves out is gone and counted as left out; the offers a slice does not reach stay in the queue, in order,
    /// and are not counted as looked at.
    #[test]
    fn the_offers_a_slice_does_not_reach_stay_in_the_queue() {
        let mut q = queue(&[
            (1, 0, 1000 * K),
            (2, 0, 600 * K),
            (3, 0, 600 * K),
            (4, 0, 600 * K),
            (5, 0, 600 * K),
        ]);
        let say = |c: &u32, _: usize, _: usize| if *c == 1 { Said::Leave } else { Said::Take };
        let (got, counts) = take_slice(
            &mut q,
            1000 * K,
            usize::MAX,
            usize::MAX,
            |c| *c as usize,
            say,
        );
        // 1 left out; 2 whole (600); 3 cut at the 400 K that are left (down to the 64 K line: 384 K).
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(got[1].1, vec![(0, 384 * K)]);
        assert_eq!(
            counts,
            Counts {
                looked: 3,
                left_out: 1,
                split: 1
            }
        );
        // The rest of 3 is first, then 4 and 5 untouched.
        assert_eq!(
            q,
            queue(&[(3, 384 * K, 216 * K), (4, 0, 600 * K), (5, 0, 600 * K)])
        );
    }

    /// One offer is taken a chunk at a time: the piece ends at a 64 KiB line and the rest is first in the queue, so that the
    /// next slices take it, in order, until nothing is left (the pieces cover the offer exactly once).
    #[test]
    fn a_big_offer_is_cut_at_the_chunk_and_its_rest_comes_back() {
        let mut q = queue(&[(7, 100, 1000 * K)]);
        let mut covered = Vec::new();
        let mut slices = 0;
        while !q.is_empty() {
            let (got, _) = take_slice(
                &mut q,
                usize::MAX,
                256 * K,
                usize::MAX,
                |c| *c as usize,
                all,
            );
            for (_, ranges) in got {
                covered.extend(ranges);
            }
            slices += 1;
            assert!(slices < 100);
        }
        assert!(covered.len() >= 4, "a 1000 K offer in chunks of 256 K");
        assert_eq!(covered[0].0, 100);
        for pair in covered.windows(2) {
            assert_eq!(pair[0].1, pair[1].0, "no gap and no overlap");
        }
        assert_eq!(covered.last().unwrap().1, 100 + 1000 * K);
        // Every cut but the last is on a 64 KiB line, and no piece is over the chunk.
        for r in &covered[..covered.len() - 1] {
            assert_eq!(r.1 % (64 * K), 0);
        }
        assert!(covered.iter().all(|r| r.1 - r.0 <= 256 * K));
    }

    /// A slice never cuts an offer to less than a block: what is left of the slice's bytes under 64 KiB ends the slice with
    /// the offer back first in line, whole.
    #[test]
    fn a_slice_does_not_cut_an_offer_to_less_than_a_block() {
        let mut q = queue(&[(1, 0, 100 * K), (2, 0, 500 * K)]);
        let (got, counts) = take_slice(
            &mut q,
            200 * K,
            usize::MAX,
            usize::MAX,
            |c| *c as usize,
            all,
        );
        assert_eq!(got.len(), 2);
        assert_eq!(counts.split, 1);
        let mut q = queue(&[(1, 0, 100 * K), (2, 0, 500 * K)]);
        let (got, counts) =
            take_slice(&mut q, 60 * K, usize::MAX, usize::MAX, |c| *c as usize, all);
        // 100 K is over the 60 K the slice has, and a cut under 64 K is not made: the offer is whole next time.
        assert!(got.is_empty());
        assert_eq!(counts.split, 0);
        assert_eq!(q.front(), Some(&(1, 0, 100 * K)));
        assert_eq!(q.len(), 2);
    }

    /// The slice ends after `looks` offers whatever they were, so a queue of offers that are all left out cannot hold the lane,
    /// and the looks are the ones made.
    #[test]
    fn the_number_of_looks_bounds_a_slice() {
        let mut q = queue(&(0..100).map(|i| (i, 0, 10)).collect::<Vec<_>>());
        let (got, counts) = take_slice(
            &mut q,
            usize::MAX,
            usize::MAX,
            7,
            |c| *c as usize,
            |_, _, _| Said::Leave,
        );
        assert!(got.is_empty());
        assert_eq!(
            counts,
            Counts {
                looked: 7,
                left_out: 7,
                split: 0
            }
        );
        assert_eq!(q.len(), 93);
    }

    /// What a go does not reach goes back first in line, in the order it had, before what came meanwhile.
    #[test]
    fn leftovers_go_back_in_front_of_what_came_meanwhile() {
        let mut q: VecDeque<u32> = [10, 11].into_iter().collect();
        put_back(&mut q, [1, 2, 3].into_iter().collect());
        assert_eq!(q.into_iter().collect::<Vec<_>>(), vec![1, 2, 3, 10, 11]);
    }

    /// With the switch unset nothing is ever held and nothing is pending.
    #[test]
    fn off_means_nothing_is_held() {
        // (The switch is read once from the environment: with it unset in the tests nothing is ever held.)
        if on() {
            return;
        }
        assert!(!pending());
        assert_eq!(HELD.load(Relaxed), 0);
    }
}

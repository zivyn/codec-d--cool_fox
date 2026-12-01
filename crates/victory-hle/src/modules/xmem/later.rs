//! MAP2: the host's unmapping of a view that the title took away (`XMemMapPhysicalPages` with no pages, an alias map
//! of nothing) done by a worker, after the call has returned (`VICTORY_UNMAP_LATER`).
//!
//! A title thread that unmaps a page waits for `UnmapViewOfFile2`, which is 50 to 120 us when nothing else asks for the
//! process's address-space lock and 1 to 10 ms when the guards' protection changes and the other mapping calls do
//! (LEV43-SCR: 13.4 ms of every second of the steady dayroom, 42 ms of the load, in the 115 to 465 unmaps a second), and
//! it does it holding [`PHYSICAL`], so every other mapping call of the title waits for it too (8.5 of 26.3 ms a second of
//! the unmap calls were that wait, and the maps' wait for the lock was 16.6 ms a second). Nothing in the call needs the
//! host to be done: the title has no access to the page after the call (on the console it would fault), the views we
//! keep, what the title sees and what the GPU side was told are all changed before the host's call, and the address
//! is a placeholder only when the next call that wants it as one gets there.
//!
//! So the call hands the address to a worker thread and returns. The one thing that must not happen is a host call
//! that wants the placeholder meeting the view that is still there: a map over it (`MapViewOfFile3(REPLACE_PLACEHOLDER)`),
//! a cut or a join of placeholders, the title's own `VirtualFree` or `VirtualAlloc` of the range. Each of those calls
//! [`await_range`] first. It waits for the worker if the worker is unmapping that address, and unmaps it itself if the
//! worker has not begun: so the worst case is the call as it was (the unmapping done by the thread that wanted the
//! address, with no wait for a thread that was not scheduled), and a worker that never runs, or died, makes the switch
//! a no-op, never a hang. The worker takes no lock of the runtime's, so a thread may wait for it holding any.
//!
//! The views the unmapping takes away are only whole views inside the range of the call (a view that reaches past it is
//! unmapped and mapped again for what stays, which is the call itself and is done as before), and the call that maps
//! a page over views is not handed anything: its unmapping is followed by its map of the same address.

use super::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Condvar, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// In the queue, nobody has begun.
    Queued,
    /// A thread that asked for the address is making the host call.
    Doing,
    /// The worker is making the host call. Such an entry is never dropped while the worker lives: the call may end at
    /// any moment, and an address mapped again meanwhile would have its new view unmapped.
    Worker,
}

#[derive(Default)]
struct Queue {
    /// The views whose host unmapping is not done: address to bytes and state.
    entries: BTreeMap<usize, (usize, State)>,
    /// The addresses in the order they were handed (an address another thread took meanwhile is skipped).
    order: VecDeque<usize>,
    /// The worker is waiting for work.
    idle: bool,
    /// The worker was started (or could not be).
    started: bool,
    /// It was, and is running.
    running: bool,
    /// Threads waiting for an address in flight.
    waiting: usize,
}

static QUEUE: LazyLock<Mutex<Queue>> = LazyLock::new(Mutex::default);
static WORK: Condvar = Condvar::new();
static DONE: Condvar = Condvar::new();

/// Entries in [`QUEUE`]: what [`await_range`] looks at first (nothing handed: no lock taken).
static PENDING: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// Tests turn it on for the calls of their own thread (2): the tests run side by side, and a view handed over is
    /// not what the others expect of an unmapping.
    static FORCED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Tests: the calls of this thread hand views over (2) or as the environment says (0).
#[cfg(test)]
pub(super) fn force(value: u8) {
    FORCED.set(value);
}

/// Whether a call that takes whole views away and maps nothing hands their host unmapping to the worker
/// (`VICTORY_UNMAP_LATER`, on unless `=0` since integ51). Read once per call.
pub(super) fn wanted() -> bool {
    #[cfg(test)]
    if FORCED.get() == 2 {
        return true;
    }
    live_flag_bundle!("VICTORY_UNMAP_LATER")
}

/// Views whose host unmapping is not done.
pub(super) fn pending() -> usize {
    PENDING.load(Ordering::Acquire)
}

fn queue() -> std::sync::MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The host call: the view at `at` becomes a placeholder.
fn unmap_host(at: usize) {
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let done = counted(Call::Unmap, || unsafe {
        UnmapViewOfFile2(
            GetCurrentProcess(),
            MEMORY_MAPPED_VIEW_ADDRESS {
                Value: at as *mut c_void,
            },
            MEM_PRESERVE_PLACEHOLDER,
        )
    });
    if done == 0 {
        calls::later(calls::Later::Refused, 1);
    }
}

/// `at` is done: out of the queue, and whoever waits for it told.
fn finish(at: usize) {
    let mut q = queue();
    if q.entries.remove(&at).is_some() {
        PENDING.fetch_sub(1, Ordering::AcqRel);
    }
    let waiting = q.waiting;
    drop(q);
    if waiting != 0 {
        DONE.notify_all();
    }
}

/// Hands the host unmapping of the view of `size` bytes at `at` to the worker. False if it cannot be handed (no thread
/// to do it): the caller does it. The address is in the queue before this returns.
pub(super) fn hand(at: usize, size: usize) -> bool {
    let mut q = queue();
    if !q.started {
        q.started = true;
        // The readers of title memory in place finish the views of their bytes that are handed over before they look
        // at them: a view the host still has is a page they are told is there, and the worker may take it from under them.
        victory_gpu::set_unmap_finisher(await_range, pending_in);
        match std::thread::Builder::new()
            .name("title-unmap".into())
            .spawn(work)
        {
            Ok(_) => q.running = true,
            Err(error) => {
                tracing::warn!(%error, "the thread that unmaps views for VICTORY_UNMAP_LATER could not be made: unmapping as before");
            }
        }
    }
    if !q.running || !worker_alive() {
        return false;
    }
    if q.entries.insert(at, (size, State::Queued)).is_some() {
        // Cannot be: a view at `at` was in our views a moment ago, so a map over it waited for its earlier unmapping.
        tracing::warn!(
            at = format_args!("{at:#x}"),
            "an unmapping handed to the worker twice"
        );
    } else {
        PENDING.fetch_add(1, Ordering::AcqRel);
    }
    q.order.push_back(at);
    calls::later(calls::Later::Handed, 1);
    calls::later_depth(q.entries.len() as u64);
    let wake = q.idle;
    drop(q);
    if wake {
        WORK.notify_one();
    }
    true
}

/// Whether the worker thread is running: false only if it ended (it does not, but a panic in the host call would).
fn worker_alive() -> bool {
    ALIVE.load(Ordering::Acquire)
}

static ALIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Ends the worker's life as the flag for [`worker_alive`] when it unwinds.
struct Mourning;

impl Drop for Mourning {
    fn drop(&mut self) {
        ALIVE.store(false, Ordering::Release);
    }
}

/// Unmaps of a burst of the worker with `VICTORY_UNMAP_PACE` bit 2.
const BURST: usize = 16;

/// `VICTORY_UNMAP_PACE` (a sum of bits, 0 off; live in the A/B): how the worker takes its turns. Bit 1: it runs below normal
/// priority instead of above, so that the title's threads that map and unmap are not the ones that wait for a core or the
/// process's address-space lock while a queue of hundreds of views is worked off (the queue reached 142 to 512 views at
/// once in the dayroom, and the worker's calls are 90 to 95 % of what a long alias call spends in the host). Bit 2: it
/// unmaps at most [`BURST`] views and then stands aside for a millisecond, so that the lock is free for the title's calls
/// between the bursts. A call that wants an address whose view is still queued unmaps it itself, so a slower worker costs
/// the call as it was before the switch, never a wait.
fn pace() -> usize {
    #[cfg(test)]
    {
        let pace = PACE.load(Ordering::Relaxed);
        if pace != 0 {
            return pace;
        }
    }
    live_value!("VICTORY_UNMAP_PACE", usize, count_of)
}

/// Tests set the pace.
#[cfg(test)]
static PACE: AtomicUsize = AtomicUsize::new(0);

/// The worker's thread priority for `pace`: above normal as it always was, below normal with bit 1.
fn priority_of(pace: usize) -> i32 {
    use windows_sys::Win32::System::Threading::{
        THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL,
    };
    if pace & 1 != 0 {
        THREAD_PRIORITY_BELOW_NORMAL
    } else {
        THREAD_PRIORITY_ABOVE_NORMAL
    }
}

/// The worker has unmapped one more view: whether it stands aside now (`burst` counts the views since it last did).
fn stands_aside(pace: usize, burst: &mut usize) -> bool {
    if pace & 2 == 0 {
        *burst = 0;
        return false;
    }
    *burst += 1;
    if *burst >= BURST {
        *burst = 0;
        return true;
    }
    false
}

fn work() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    let _mourning = Mourning;
    // The page is a placeholder again when the next call wants it: a thread that is not scheduled leaves that call to
    // do the unmapping itself, so it is a thread that runs soon, not one that runs early.
    let mut priority = priority_of(0);
    // SAFETY: this thread's own pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) };
    let mut burst = 0;
    loop {
        let at = {
            let mut q = queue();
            loop {
                match q.order.pop_front() {
                    Some(at) => {
                        if let Some(entry) = q.entries.get_mut(&at)
                            && entry.1 == State::Queued
                        {
                            entry.1 = State::Worker;
                            break at;
                        }
                        // Taken by a thread that needed the address: skipped.
                    }
                    None => {
                        q.idle = true;
                        q = WORK.wait(q).unwrap_or_else(|e| e.into_inner());
                        q.idle = false;
                    }
                }
            }
        };
        #[cfg(test)]
        stall(at);
        let pace = pace();
        if priority_of(pace) != priority {
            priority = priority_of(pace);
            // SAFETY: this thread's own pseudo handle.
            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        }
        unmap_host(at);
        calls::later(calls::Later::ByWorker, 1);
        finish(at);
        if stands_aside(pace, &mut burst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The entries that overlap `[at, end)`: address, bytes, state.
fn overlapping(
    entries: &BTreeMap<usize, (usize, State)>,
    at: usize,
    end: usize,
) -> Vec<(usize, State)> {
    let before = entries
        .range(..=at)
        .next_back()
        .filter(|(start, (size, _))| *start + size > at);
    before
        .into_iter()
        .chain(entries.range(at.saturating_add(1)..end))
        .map(|(start, (_, state))| (*start, *state))
        .collect()
}

/// How long a thread waits for a host unmapping that is under way before it says so (it goes on waiting: the host call
/// may end at any moment, and until it does the address is not ours).
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(test)]
static PATIENCE_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(PATIENCE.as_millis() as u64);

fn patience() -> std::time::Duration {
    #[cfg(test)]
    return std::time::Duration::from_millis(PATIENCE_MS.load(Ordering::Relaxed));
    #[cfg(not(test))]
    return PATIENCE;
}

/// Tests: the worker, about to unmap `at`, tells `entered` and stands until `release` is sent.
#[cfg(test)]
struct Stall {
    at: usize,
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

#[cfg(test)]
static STALL: Mutex<Option<Stall>> = Mutex::new(None);

/// Tests that stall the worker take turns: the worker has one place to stand in.
#[cfg(test)]
static STALLING: Mutex<()> = Mutex::new(());

/// Tests: the bytes a test that stalls the worker needs left as they are: the calls that wait for everything handed over
/// (`XMemVirtualQuery` of the other tests, `await_all`) leave the views in them alone, as they would wait for the stalled
/// worker and unmap the ones it has not reached.
#[cfg(test)]
static FENCE: Mutex<Option<(usize, usize)>> = Mutex::new(None);

#[cfg(test)]
fn unfenced(hits: Vec<(usize, State)>, all: bool) -> Vec<(usize, State)> {
    let fence = *FENCE.lock().unwrap_or_else(|e| e.into_inner());
    match fence {
        Some((from, to)) if all => hits.into_iter().filter(|h| h.0 < from || h.0 >= to).collect(),
        _ => hits,
    }
}

#[cfg(test)]
fn stall(at: usize) {
    let mut held = STALL.lock().unwrap_or_else(|e| e.into_inner());
    if held.as_ref().is_some_and(|s| s.at == at) {
        let Stall {
            entered, release, ..
        } = held.take().unwrap();
        drop(held);
        entered.send(()).ok();
        release.recv().ok();
    }
}

/// Returns when no view whose host unmapping was handed over lies on a byte of `[at, at + len)` (`len` 0: the whole space
/// from `at` on): the ones the worker has not begun are unmapped here, the one it is unmapping is waited for.
pub(super) fn await_range(at: usize, len: usize) {
    if pending() == 0 {
        return;
    }
    let end = if len == 0 {
        usize::MAX
    } else {
        at.saturating_add(len)
    };
    let began = std::time::Instant::now();
    let mut blocked = false;
    let mut said = false;
    loop {
        let mut q = queue();
        let hits = overlapping(&q.entries, at, end);
        #[cfg(test)]
        let hits = unfenced(hits, len == 0);
        if hits.is_empty() {
            break;
        }
        let mine: Vec<usize> = hits
            .iter()
            .filter(|h| h.1 == State::Queued)
            .map(|h| h.0)
            .collect();
        if mine.is_empty() {
            // The worker (or another thread) is on it: a host call of tens of microseconds, usually.
            blocked = true;
            if began.elapsed() > patience() {
                // A host call that does not end. An entry the worker is in is NOT dropped: the call may end later, and
                // if the address was mapped again by then, the worker's unmapping would take the new view. Only if the
                // worker is dead (it unwound inside the call) is its entry nobody's.
                if !said {
                    said = true;
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        len,
                        "still waiting for the unmapping of a view handed to the worker"
                    );
                }
                if !worker_alive() {
                    for (start, state) in &hits {
                        if *state == State::Worker && q.entries.remove(start).is_some() {
                            PENDING.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                }
            }
            q.waiting += 1;
            let (mut q, _) = DONE
                .wait_timeout(q, std::time::Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner());
            q.waiting -= 1;
            continue;
        }
        for at in &mine {
            if let Some(entry) = q.entries.get_mut(at) {
                entry.1 = State::Doing;
            }
        }
        drop(q);
        blocked = true;
        for at in mine {
            unmap_host(at);
            calls::later(calls::Later::ByAsker, 1);
            finish(at);
        }
    }
    if blocked {
        calls::later_asked(began.elapsed().as_nanos() as u64);
    }
}

/// Whether a view whose host unmapping was handed over lies on a byte of `[at, at + len)` (`len` not 0).
pub(super) fn pending_in(at: usize, len: usize) -> bool {
    if pending() == 0 {
        return false;
    }
    !overlapping(&queue().entries, at, at.saturating_add(len)).is_empty()
}

/// Returns when nothing is handed over any more.
pub(super) fn await_all() {
    await_range(0, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host's state of the page at `at`.
    fn state(at: usize) -> u32 {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, at as *const c_void, &mut info), 1);
        info.host.State
    }

    /// `n` pages, each mapped alone (a view a page) at an address of a placeholder of ours.
    fn views(n: usize) -> (usize, Vec<usize>) {
        let mut pages = vec![0usize; n];
        let mut count = n;
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        let heap = XMemVirtualAlloc(
            std::ptr::null_mut(),
            n * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(heap, 0);
        for (k, page) in pages.iter().enumerate() {
            let at = (heap + k * PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, 1, page), at);
        }
        (heap, pages)
    }

    /// Takes every view of `heap` away and frees the pages.
    fn end(heap: usize, pages: &[usize]) {
        XMemMapPhysicalPages(heap as *mut c_void, pages.len(), std::ptr::null());
        await_range(heap, pages.len() * PAGE);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    #[test]
    fn nothing_handed_is_nothing_to_wait_for() {
        // (Other tests hand views over meanwhile: only an address of nobody's is looked at.)
        let start = std::time::Instant::now();
        await_range(0x1000, PAGE);
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    /// A worker that stands inside its host call is waited for, however long: the entry is not dropped, so the address is
    /// not taken for free, and an unmapping that ends late cannot meet a view mapped there meanwhile.
    #[test]
    fn a_stalled_worker_is_waited_for_and_its_entry_is_never_dropped() {
        let _turn = STALLING.lock().unwrap_or_else(|e| e.into_inner());
        let (heap, pages) = views(2);
        let at = heap + PAGE;
        // (FLAKE8: the calls of other tests that wait for every view handed over unmap the ones the worker has not begun on their
        // own thread, and then the worker never stands in this one: it timed out in 1 of 40 runs on 16 threads. The fence keeps
        // them off these two pages, as in the test of the read in place.)
        *FENCE.lock().unwrap() = Some((heap, heap + 2 * PAGE));
        let (entered, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release) = std::sync::mpsc::channel();
        *STALL.lock().unwrap() = Some(Stall {
            at,
            entered,
            release,
        });
        PATIENCE_MS.store(30, Ordering::Relaxed);
        force(2);
        assert_eq!(
            XMemMapPhysicalPages(at as *mut c_void, 1, std::ptr::null()),
            at as *mut c_void
        );
        force(0);
        let took = entered_rx.recv_timeout(NO_PROGRESS);
        let returned = std::sync::atomic::AtomicBool::new(false);
        let (waiting, entry) = std::thread::scope(|scope| {
            scope.spawn(|| {
                await_range(at, PAGE);
                returned.store(true, Ordering::SeqCst);
            });
            // Many times the patience: the waiter is still waiting, and the entry is still the worker's.
            std::thread::sleep(std::time::Duration::from_millis(400));
            let seen = (
                !returned.load(Ordering::SeqCst),
                queue().entries.get(&at).map(|e| e.1),
            );
            // Released before any assert, so that a failure does not leave the scope waiting.
            release_tx.send(()).unwrap();
            seen
        });
        *FENCE.lock().unwrap() = None;
        *STALL.lock().unwrap() = None;
        took.expect("the worker took the view");
        assert!(
            waiting,
            "the wait ended with the worker inside the host call"
        );
        assert_eq!(
            entry,
            Some(State::Worker),
            "the entry the worker is in was dropped"
        );
        PATIENCE_MS.store(PATIENCE.as_millis() as u64, Ordering::Relaxed);
        assert!(returned.load(Ordering::SeqCst));
        assert!(!queue().entries.contains_key(&at));
        assert_eq!(state(at), MEM_RESERVE);
        end(heap, &pages);
    }

    #[test]
    fn a_handed_view_is_gone_from_what_the_title_sees_at_once_and_a_placeholder_when_waited_for() {
        let n = 8;
        let (heap, pages) = views(n);
        force(2);
        let before = calls::later_so_far(calls::Later::Handed);
        let unmaps = calls::host_count(0);
        // Unmapping three of the pages hands three views over.
        let at = (heap + 2 * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(at, 3, std::ptr::null()), at);
        force(0);
        assert!(
            calls::later_so_far(calls::Later::Handed) >= before + 3,
            "three views are handed to the worker"
        );
        assert_eq!(
            calls::host_count(0),
            unmaps,
            "no host unmapping on the thread of the call"
        );
        // What the title sees: the three are gone and the others are there, at once.
        {
            let physical = physical();
            for k in 0..n {
                assert_eq!(
                    physical.covers(heap + k * PAGE),
                    !(2..5).contains(&k),
                    "page {k} in our views"
                );
            }
        }
        // The range waited for is placeholders, the rest of the heap is untouched.
        await_range(heap + 2 * PAGE, 3 * PAGE);
        for k in 0..n {
            let want = if (2..5).contains(&k) {
                MEM_RESERVE
            } else {
                MEM_COMMIT
            };
            assert_eq!(state(heap + k * PAGE), want, "page {k}");
        }
        // A page mapped over each placeholder (one at a time, as the title does).
        for k in 2..5 {
            let at = (heap + k * PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, 1, &pages[k - 2]), at);
            assert_eq!(state(heap + k * PAGE), MEM_COMMIT);
        }
        end(heap, &pages);
    }

    /// A map over the address of a view just handed over waits for or does that unmapping, whichever thread gets there
    /// first, and never meets the view: no page is lost, no map fails.
    #[test]
    fn a_map_at_once_over_a_handed_address_always_works() {
        let n = 16;
        let (heap, pages) = views(n);
        force(2);
        for round in 0..300usize {
            let at = (heap + (round % n) * PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
            // At once, with no wait of ours: another page over the address that may be unmapped or not yet.
            let page = &pages[(round * 7) % n];
            assert_eq!(XMemMapPhysicalPages(at, 1, page), at, "round {round}");
            // SAFETY: mapped read-write just now.
            unsafe { (at as *mut u8).write(round as u8) };
        }
        force(0);
        await_all();
        end(heap, &pages);
    }

    /// The title's own `VirtualFree` of a range whose views were just handed over does as it does when they were
    /// unmapped: the same answers, page by page.
    #[test]
    fn the_titles_free_of_a_range_waits_for_the_views_handed_over() {
        let n = 6;
        let mut answers: Vec<Vec<BOOL>> = Vec::new();
        for forced in [0, 2] {
            let (heap, pages) = views(n);
            force(forced);
            assert_eq!(
                XMemMapPhysicalPages(heap as *mut c_void, n, std::ptr::null()),
                heap as *mut c_void
            );
            force(0);
            answers.push(
                (0..n)
                    .map(|k| {
                        title_virtual_free((heap + k * PAGE) as *mut c_void, PAGE, MEM_RELEASE)
                    })
                    .collect(),
            );
            await_range(heap, n * PAGE);
            assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
        }
        assert_eq!(
            answers[0], answers[1],
            "a free after a handed unmapping answers as after an unmapping"
        );
    }

    /// Threads that unmap and map their own pages while their calls wait for the same ranges: nothing hangs, every page
    /// ends as the last call left it, nothing is left in the queue.
    #[test]
    fn threads_that_hand_over_and_threads_that_wait_meet_without_loss() {
        // (Not while a test has views fenced off from `await_all`: the queue is to be empty at the end.)
        let _turn = STALLING.lock().unwrap_or_else(|e| e.into_inner());
        force(2);
        std::thread::scope(|scope| {
            for t in 0..4usize {
                scope.spawn(move || {
                    force(2);
                    let n = 12;
                    let (heap, pages) = views(n);
                    let mut shows = vec![true; n];
                    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (t as u64 + 1);
                    let mut below = move |m: usize| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed % m as u64) as usize
                    };
                    for step in 0..400 {
                        let a = below(n - 2);
                        let at = (heap + a * PAGE) as *mut c_void;
                        if below(2) == 0 {
                            let m = 1 + below(3);
                            assert_eq!(XMemMapPhysicalPages(at, m, std::ptr::null()), at);
                            shows[a..a + m].fill(false);
                        } else {
                            // One page, as the title maps them.
                            let page = &pages[(a + step) % n];
                            assert_eq!(
                                XMemMapPhysicalPages(at, 1, page),
                                at,
                                "thread {t} step {step}"
                            );
                            shows[a] = true;
                        }
                    }
                    await_range(heap, n * PAGE);
                    for k in 0..n {
                        let want = if shows[k] { MEM_COMMIT } else { MEM_RESERVE };
                        assert_eq!(state(heap + k * PAGE), want, "thread {t} page {k}");
                    }
                    end(heap, &pages);
                });
            }
        });
        force(0);
        await_all();
        assert_eq!(pending(), 0);
    }

    /// How long a test waits for something to happen before it says it will not: a limit of NO progress (the worker never
    /// answers), not of speed: a loaded runner is slow, and that is no failure.
    const NO_PROGRESS: std::time::Duration = std::time::Duration::from_secs(120);

    /// Asks again and again for a read that does not wait until it is given (and drops it); false if it never is.
    fn asked_until_given<T>(mut ask: impl FnMut() -> Option<T>) -> bool {
        let began = std::time::Instant::now();
        loop {
            if ask().is_some() {
                return true;
            }
            if began.elapsed() > NO_PROGRESS {
                return false;
            }
            std::thread::yield_now();
        }
    }

    /// The host's state of the page at `at`, asked of the host alone (`state` waits for every view handed over).
    fn host_state(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) }, 0);
        info.State
    }

    /// A read of title memory in place (the hash of a streamed texture, G52-1) that holds the readers' lock finds the
    /// views of its bytes that were handed to the worker already unmapped: a view the host still has is a page that is
    /// told to be there, and the worker takes it from under the read ("reserved, never committed"). The worker stands
    /// inside its call for a first view, so that the one behind it in the queue is still mapped for the host when the
    /// read begins. A read of other bytes leaves it be; a read that does not wait is refused for views of its bytes
    /// and not for others; a read of the bytes the worker is in waits for its call to end.
    #[test]
    fn a_read_in_place_finds_the_views_handed_over_in_its_bytes_unmapped() {
        let _turn = STALLING.lock().unwrap_or_else(|e| e.into_inner());
        let (heap, pages) = views(5);
        let (first, second, clear, third, fourth) = (heap, heap + PAGE, heap + 2 * PAGE, heap + 3 * PAGE, heap + 4 * PAGE);
        *FENCE.lock().unwrap() = Some((heap, heap + 5 * PAGE));
        let (entered, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release) = std::sync::mpsc::channel();
        *STALL.lock().unwrap() = Some(Stall {
            at: first,
            entered,
            release,
        });
        force(2);
        // Views handed over: the worker takes the first and stands in its host call.
        assert_eq!(XMemMapPhysicalPages(heap as *mut c_void, 2, std::ptr::null()), heap as *mut c_void);
        assert_eq!(XMemMapPhysicalPages(third as *mut c_void, 2, std::ptr::null()), third as *mut c_void);
        force(0);
        let waited = entered_rx.recv_timeout(NO_PROGRESS);
        let mut seen = None;
        if waited.is_ok() {
            let still = (host_state(second), host_state(third));
            // Reading other bytes finishes nothing.
            drop(victory_gpu::title_memory_reading_of(clear, PAGE));
            let kept = (host_state(second), host_state(third));
            // A read that does not wait is refused for the views handed over in its bytes, and not for other bytes.
            // (The state the refusal is for: a view of `fourth` is handed over and still queued behind the stalled worker, and
            // there is none of `clear`.)
            let handed = (pending_in(fourth, PAGE), pending_in(clear, PAGE));
            let refused = victory_gpu::title_memory_reading_now_of(fourth, PAGE).is_none();
            // (A read that does not wait is also refused while any other test changes a mapping or waits to, whatever the
            // bytes: FLAKE8, it failed once on `beside` for being asked a single time. So a read that must be given is asked
            // until it is, and only a call that never answers fails: the views of its bytes are what refuses, and they stay.)
            let free = asked_until_given(|| victory_gpu::title_memory_reading_now_of(clear, PAGE));
            // A read that is only beside the title's memory is not.
            let beside = asked_until_given(|| victory_gpu::title_memory_reading_beside_now_of(fourth, PAGE));
            let reading = victory_gpu::title_memory_reading_of(second, PAGE);
            let gone = host_state(second);
            drop(reading);
            seen = Some((still, kept, handed, refused, free, beside, gone));
        }
        // The bytes the worker is in: a read waits for the call to end.
        let returned = std::sync::atomic::AtomicBool::new(false);
        let started = std::sync::atomic::AtomicBool::new(false);
        let mut blocked = false;
        std::thread::scope(|scope| {
            let reader = waited.is_ok().then(|| {
                scope.spawn(|| {
                    started.store(true, Ordering::SeqCst);
                    drop(victory_gpu::title_memory_reading_of(first, PAGE));
                    returned.store(true, Ordering::SeqCst);
                })
            });
            // (The 300 ms are counted from the reader's start, not from the spawn: a thread a loaded runner is slow to run
            // would have had no time to ask.)
            while reader.is_some() && !started.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
            blocked = !returned.load(Ordering::SeqCst);
            // Released before any assert, so that a failure does not leave the worker standing.
            release_tx.send(()).unwrap();
            if let Some(reader) = reader {
                reader.join().unwrap();
            }
        });
        *FENCE.lock().unwrap() = None;
        waited.expect("the worker took the first view");
        let (still, kept, handed, refused, free, beside, gone) = seen.unwrap();
        assert_eq!(still, (MEM_COMMIT, MEM_COMMIT), "the host still has the views that were handed over");
        assert_eq!(kept, (MEM_COMMIT, MEM_COMMIT), "a read of other bytes does not unmap them");
        assert_eq!(handed, (true, false), "a view of the fourth page is handed over and none of the clear one");
        assert!(refused, "a read that does not wait was given bytes with a view handed over");
        assert!(free, "a read that does not wait was refused bytes with no view handed over");
        assert!(beside, "a read beside the title's memory was refused");
        assert_eq!(gone, MEM_RESERVE, "a read of its bytes found the view still there");
        assert!(blocked, "a read of the bytes the worker is in did not wait for its call");
        assert!(returned.load(Ordering::SeqCst));
        assert_eq!(host_state(first), MEM_RESERVE, "the read came back with the view still there");
        await_range(heap, 5 * PAGE);
        assert_eq!(host_state(fourth), MEM_RESERVE);
        end(heap, &pages);
    }

    #[test]
    fn the_pace_is_a_priority_and_a_burst() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL,
        };
        assert_eq!(priority_of(0), THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(priority_of(2), THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(priority_of(1), THREAD_PRIORITY_BELOW_NORMAL);
        assert_eq!(priority_of(3), THREAD_PRIORITY_BELOW_NORMAL);
        // Without bit 2 it never stands aside; with it, once in every burst of unmaps.
        let mut burst = 5;
        assert!((0..100).all(|_| !stands_aside(1, &mut burst)) && burst == 0);
        let asides: Vec<usize> = (1..=100).filter(|_| stands_aside(2, &mut burst)).collect();
        assert_eq!(asides.len(), 100 / BURST);
        assert_eq!(count_of(Some(" 3 ")), 3);
        assert_eq!(count_of(Some("x")), 0);
        assert_eq!(count_of(None), 0);
    }

    /// With the worker paced (below normal priority, bursts of unmaps with a stand aside between them) every view handed
    /// over is unmapped, by the worker or by a thread of another test that wanted the address, the pages end as
    /// placeholders, and nothing is left in the queue: a burst may be longer than the queue, shorter, or leave a rest.
    #[test]
    fn a_paced_worker_unmaps_every_view_handed_to_it() {
        PACE.store(3, Ordering::Relaxed);
        let n = 40;
        let (heap, pages) = views(n);
        force(2);
        assert_eq!(
            XMemMapPhysicalPages(heap as *mut c_void, n, std::ptr::null()),
            heap as *mut c_void
        );
        force(0);
        // Nobody asks for the addresses: the worker does them all.
        let waited = std::time::Instant::now();
        while queue()
            .entries
            .range(heap..heap + n * PAGE)
            .next()
            .is_some()
        {
            assert!(
                waited.elapsed() < std::time::Duration::from_secs(20),
                "the worker left views in the queue"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        PACE.store(0, Ordering::Relaxed);
        for k in 0..n {
            assert_eq!(state(heap + k * PAGE), MEM_RESERVE, "page {k}");
        }
        end(heap, &pages);
    }
}

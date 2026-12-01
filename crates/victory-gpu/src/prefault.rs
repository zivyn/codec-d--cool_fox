//! The first touch of the pages of new host copies, made by a helper as soon as a list says it will refresh them
//! (`VICTORY_PREFAULT_COPIES=1`, off; branch perf/lanephase2).
//!
//! At the opening cutscene's entry the lane's first flush after the translators' stall (`kept_front`, 421-530 ms) takes some
//! 2.3 GB of pages into host copies the translators made during the stall (12,334 pages of 64 KiB a frame "never taken
//! before", 83 % of what the refreshes take) and the process takes 1.46 million page faults in the three frames of the window:
//! about 2.5 for each 4 KiB page first filled. A host copy is a buffer of a custom heap (`Host::shared_buffer`): the CPU's
//! first write to each of its pages is a page fault, taken by the thread that copies (a kept thread, or the lane), inside the
//! flush the lane waits for. Nobody wrote to those pages before the first fill, so every one of them faults there.
//!
//! `VICTORY_FRONT_PREFILL` ([`crate::prefill`]) takes the bytes early too, and with them the faults, but only while the lane
//! stands idle at a list not translated yet, a few milliseconds at a time, only the offers it reaches before the stall ends,
//! and with the copying (and so the title's memory read) that the bytes need. This does less and does it always: a helper at
//! a low priority, never on the lane, touches the pages of a range a list will refresh and nothing ever took, the moment the
//! list says so (`HostList::defer_refresh`, the same offers). It copies nothing, reads nothing of title memory, asks nothing of
//! the write watch, and holds no lock of a copy: a page it makes is a page the submission's refresh finds present. They stack:
//! with both, the prefill's copying finds the pages made.
//!
//! How the page is made: an atomic OR of 0 into the page's first byte (`lock or byte [page], 0`), which is a write as far as
//! the system is concerned (the page is made present and writable) and leaves the byte as it was. It is atomic against any
//! store of another thread to the same byte (a refresh that began meanwhile): the OR reads and writes the byte in one locked
//! step, so a store lands before it, and is read and written back, or after it. Nothing of the copy's bookkeeping is touched,
//! so a copy that a refresh took meanwhile is as right as one it did not. Only pages the working set query says are not in the
//! process's working set are touched (a page that is present costs the query and nothing else), and the query's answer is the
//! count of faults avoided. `PrefetchVirtualMemory` is not used: it brings in pages that have a backing, and these have none
//! until they are written. A read does not do either: it would map the shared zero page and the first write would fault again.
//!
//! Cost when off: a read of a flag at each step a list makes. When on: a try-lock and a push at each step of 64 KiB or more
//! (the prefill's offers, 4,096 held at most, the oldest let go), a wake of the helper when it was asleep, and the helper's
//! own time (the working set query is some 0.2 microseconds a page, a first touch a fault). RAM: the pages a refresh makes
//! anyway, but for a list that is never submitted, whose pages stay present.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use crate::shadow::Shadow;

/// Offers held at most; the oldest are let go when more come.
const MOST_OFFERS: usize = 8192;
/// A step smaller than this is not worth an offer.
const LEAST_BYTES: usize = 64 << 10;
/// The pages of a range are looked at and touched this many at a time.
const CHUNK_PAGES: usize = 1024;
/// Offers the helper takes out of the queue at a time.
const TAKE: usize = 64;
const PAGE: usize = 4096;

/// Whether the pages are made early (`VICTORY_PREFAULT_COPIES=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PREFAULT_COPIES").is_some_and(|v| v == "1"))
}

struct Offer {
    copy: Weak<Shadow>,
    from: usize,
    len: usize,
}

struct Shared {
    queue: Mutex<VecDeque<Offer>>,
    more: Condvar,
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let shared = SHARED.get_or_init(|| Shared {
        queue: Mutex::new(VecDeque::new()),
        more: Condvar::new(),
    });
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-prefault".into())
            .spawn(|| {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                // SAFETY: this thread's own priority.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                let shared = SHARED.get().expect("made above");
                loop {
                    let batch: Vec<Offer> = {
                        let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                        while queue.is_empty() {
                            queue = shared.more.wait(queue).unwrap_or_else(|e| e.into_inner());
                        }
                        let n = queue.len().min(TAKE);
                        queue.drain(..n).collect()
                    };
                    for offer in batch {
                        if let Some(copy) = offer.copy.upgrade() {
                            touch(&copy, offer.from, offer.len);
                        }
                    }
                    say_once_a_second();
                }
            });
    });
    shared
}

static OFFERED: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static PAGES_LOOKED: AtomicU64 = AtomicU64::new(0);
static PAGES_MADE: AtomicU64 = AtomicU64::new(0);
static NS: AtomicU64 = AtomicU64::new(0);
static FAULTS_SEEN: AtomicU64 = AtomicU64::new(0);
static LAST_LINE_MS: AtomicU64 = AtomicU64::new(0);

/// A thread that records a list says the list will refresh `[from, from + len)` of `copy` (title memory's addresses) when it is
/// submitted. Never waits.
#[inline]
pub(crate) fn offer(copy: &Arc<Shadow>, from: usize, len: usize) {
    if len < LEAST_BYTES || !on() {
        return;
    }
    let shared = shared();
    let Ok(mut queue) = shared.queue.try_lock() else {
        return;
    };
    if queue.len() >= MOST_OFFERS {
        queue.pop_front();
        LET_GO.fetch_add(1, Relaxed);
    }
    let asleep = queue.is_empty();
    queue.push_back(Offer {
        copy: Arc::downgrade(copy),
        from,
        len,
    });
    drop(queue);
    OFFERED.fetch_add(1, Relaxed);
    if asleep {
        shared.more.notify_one();
    }
}

/// The pages of a range of memory the working set query says are not in the process's working set, as the address of each.
fn missing(first: usize, pages: usize, out: &mut Vec<usize>) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `PSAPI_WORKING_SET_EX_INFORMATION`: the address asked about, and the answer's flags (bit 0: valid, in the working set).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Info {
        address: usize,
        flags: usize,
    }
    out.clear();
    let mut info: Vec<Info> = (0..pages)
        .map(|i| Info {
            address: first + i * PAGE,
            flags: 0,
        })
        .collect();
    // SAFETY: our own process, and an array of the structure the call fills, of the size given.
    let ok = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            info.as_mut_ptr().cast(),
            (info.len() * size_of::<Info>()) as u32,
        )
    };
    if ok == 0 {
        // (No answer: every page is touched, and counted as made.)
        out.extend(info.iter().map(|i| i.address));
        return;
    }
    out.extend(info.iter().filter(|i| i.flags & 1 == 0).map(|i| i.address));
}

/// Makes the pages of the host copy's memory for `[from, from + len)` of title memory present and writable, if nothing took the
/// range into the copy yet.
fn touch(copy: &Arc<Shadow>, from: usize, len: usize) {
    // A range something took already (a refresh, the prefill) has its pages; a copy shaders write is not one a refresh fills early.
    if !copy.untaken(from as u64, (from + len) as u64) {
        LEFT_OUT.fetch_add(1, Relaxed);
        return;
    }
    let Some((address, n)) = copy.host_range(from, len) else {
        LEFT_OUT.fetch_add(1, Relaxed);
        return;
    };
    let began = std::time::Instant::now();
    let (first, end) = (address / PAGE * PAGE, address + n);
    let mut absent = Vec::new();
    let mut at = first;
    while at < end {
        let pages = ((end - at).div_ceil(PAGE)).min(CHUNK_PAGES);
        missing(at, pages, &mut absent);
        PAGES_LOOKED.fetch_add(pages as u64, Relaxed);
        for &page in &absent {
            // SAFETY: a byte of the host copy's mapping (held by `copy`), at the start of a page that holds some of the range
            // (the first page's start may lie before the range, inside the same mapping's page). An OR of 0 changes no bit;
            // it is one locked step, so a store of another thread to the byte is before it or after it, never lost.
            unsafe { (*(page as *const AtomicU8)).fetch_or(0, Relaxed) };
        }
        PAGES_MADE.fetch_add(absent.len() as u64, Relaxed);
        at += pages * PAGE;
    }
    NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// The process's page faults so far.
fn faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

/// One line a second at most, while pages are made.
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
    let total = faults();
    let faults_now = total.saturating_sub(FAULTS_SEEN.swap(total, Relaxed));
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    tracing::info!(
        "the first touch of host copies' pages by a helper (VICTORY_PREFAULT_COPIES=1), since the last line: {} offers made, {} let go, {} left out (taken already or not a copy of ours), {} pages looked at, {} of them not present and made present ({:.1} MB; page faults the refreshes do not take), {:.1} ms of the helper's wall; the process took {} page faults in the second",
        take(&OFFERED),
        take(&LET_GO),
        take(&LEFT_OUT),
        take(&PAGES_LOOKED),
        PAGES_MADE.load(Relaxed),
        take(&PAGES_MADE) as f64 * PAGE as f64 / 1e6,
        take(&NS) as f64 / 1e6,
        faults_now,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_not_present_is_found_and_made_present_without_changing_a_byte() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const PAGES: usize = 8;
        // SAFETY: memory of ours, released at the end.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        // One page written, the rest never touched: they are not in the working set.
        // SAFETY: inside the allocation.
        unsafe { (base as *mut u8).write_volatile(0x5a) };
        let mut absent = Vec::new();
        missing(base, PAGES, &mut absent);
        assert!(!absent.contains(&base), "the written page is present");
        assert!(
            !absent.is_empty(),
            "the pages never written are not present"
        );
        for &page in &absent {
            // SAFETY: as in `touch`.
            unsafe { (*(page as *const AtomicU8)).fetch_or(0, Relaxed) };
        }
        missing(base, PAGES, &mut absent);
        assert!(absent.is_empty(), "all present now: {absent:?}");
        // SAFETY: inside the allocation.
        assert_eq!(unsafe { (base as *const u8).read_volatile() }, 0x5a);
        for page in 1..PAGES {
            // SAFETY: inside the allocation.
            assert_eq!(
                unsafe { ((base + page * PAGE) as *const u8).read_volatile() },
                0
            );
        }
        // SAFETY: the allocation made above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn nothing_is_held_while_off() {
        if on() {
            return;
        }
        assert_eq!(OFFERED.load(Relaxed), 0);
    }
}

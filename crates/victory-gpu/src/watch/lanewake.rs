//! LANEWAKE1 (`VICTORY_VALUE_WAKE=1`, off by default, live in the A/B): the lane that stands at a memory value the title's CPU
//! writes is woken by the title's store, not only by its 1 ms look.
//!
//! The lane (`crate::queue::behind`) is idle while the first entry of every queue waits for a value in title memory that no
//! flight in the line writes: the writer is a title thread, and nothing tells us when it has written, so the lane looked
//! every millisecond (TITLEWAIT1, VALWAIT1: 0.7-2 ms a hop, 6-9 hops a bad frame of the opening cutscene).
//!
//! What this does while the lane is parked at values (and only then):
//!
//! 1. [`arm`] puts a watch on the 4 KiB page of each value (at most [`SLOTS`]). The watch is the title's write itself:
//!    * a block that `watch` guards already (view memory a copy left read-only) faults on the title's first store, and the
//!      handler (which asks [`store`] first) notes it; nothing is protected here;
//!    * any other page, private (write-watched) or view memory that is shown at one address only, is made `PAGE_READONLY`
//!      for the 4 KiB of the value, under the stripe lock of its block, and only when that block is not guarded (so the
//!      two never share a page). Reads of the title and ours go on without a fault. The first store faults; [`store`] makes
//!      the page read-write again under the same lock (the kernel's dirty bit is set when the store runs again, so the
//!      write watch still sees it) and the store goes on. One fault a park, and none for a page the title does not write.
//!    * a page shown at several addresses, one straddled by the value, one the other guards of ours hold (`pagetrap`):
//!      not protected; the 1 ms look stays the only wake.
//! 2. The handler ([`store`]) stamps the time of the first store, sets the flag the lane reads ([`pending`]) and notifies
//!    the lane's condition variable (a `WakeByAddress`: no lock, nothing a faulting thread could wait on).
//! 3. The lane looks again at once. A store that does not meet the wait (another word of the page, a counter that steps)
//!    is a spurious wake: counted, and a page that does it [`BAN_AFTER`] times in [`BAN_WINDOW_MS`] is left to the poll
//!    for [`BAN_MS`].
//!
//! No missed wake: the lane arms first and reads the value after ([`arm_check`]), so a store before the arming is seen by
//! the read and one after it faults; what neither sees (a store through another address of the page, the kernel writing the
//! memory, a notify that came between the lane's last look and its wait) is the 1 ms look, which stays as it was. The
//! wait's timeout, the notifies of the line and the order of what the lane does are not changed.
//!
//! Counted ([`line`]): parks armed, the faults added (the page's own protection taken by the handler) and the stores that
//! the guards' faults showed anyway, wakes by store and by poll, spurious wakes, the time from the store to the lane's
//! look at it, and the estimate of what the poll would have cost more (the time from the store to the end of the
//! millisecond the lane was waiting for, at most 1 ms a wake).

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};

use super::{BLOCK, PROTECTED};
use crate::list::ValueWait;

/// The kernel's page, the unit of the protection.
const PAGE: usize = 4096;
/// Values watched at once (a queue each: the title has five queues, the lane looks at four).
pub(crate) const SLOTS: usize = 8;
/// A page whose stores woke the lane in vain this many times in [`BAN_WINDOW_MS`]...
const BAN_AFTER: u32 = 16;
const BAN_WINDOW_MS: u64 = 100;
/// ...is not watched for this long.
const BAN_MS: u64 = 1000;

struct Slot {
    /// The block watched, plus one (0: free).
    block: AtomicUsize,
    /// The page of the value.
    vpage: AtomicUsize,
    /// The page this module made read-only (0: none).
    page: AtomicUsize,
    /// What its protection was.
    old: AtomicU32,
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        block: AtomicUsize::new(0),
        vpage: AtomicUsize::new(0),
        page: AtomicUsize::new(0),
        old: AtomicU32::new(0),
    }
}; SLOTS];

/// Slots in use: what the handler asks first (one load when nothing is watched).
static ARMED_N: AtomicUsize = AtomicUsize::new(0);
/// The time of the first store since the lane last took it, plus one (0: none).
static STORE_NS: AtomicU64 = AtomicU64::new(0);
/// When the lane last armed (ns since the first call), for [`tidy`].
static LAST_ARM_NS: AtomicU64 = AtomicU64::new(0);

const PARKS: usize = 0;
const PROTECTS: usize = 1;
const OWN_FAULTS: usize = 2;
const SHARED_FAULTS: usize = 3;
const BY_STORE: usize = 4;
const BY_POLL: usize = 5;
const SPURIOUS: usize = 6;
const MET_AT_ARM: usize = 7;
const SAVED_NS: usize = 8;
const LATENCY_NS: usize = 9;
const LATENCY_MAX_NS: usize = 10;
const SKIPPED: usize = 11;
const BANNED: usize = 12;
const PROTECT_FAILED: usize = 13;
const COUNTS: usize = 14;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

fn epoch() -> &'static Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now)
}

/// Nanoseconds since the first call (never 0).
fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64 + 1
}

/// Whether anything is watched now: the handler's first question.
pub(super) fn armed() -> bool {
    ARMED_N.load(Relaxed) != 0
}

/// Whether a store was noted since the lane last took it.
pub(crate) fn pending() -> bool {
    STORE_NS.load(Acquire) != 0
}

fn protect(page: usize, to: u32) -> Option<u32> {
    let mut old = 0;
    // SAFETY: a page of title memory; only its protection changes.
    (unsafe { VirtualProtect(page as *const _, PAGE, to, &mut old) } != 0).then_some(old)
}

/// For the handler of `crate::watch`, on a write fault at `at`: whether this is a block watched; if so the lane is woken,
/// and whether the page's own protection was taken off (the store goes on) or is the guards' (they open the block).
pub(super) fn store(at: usize) -> bool {
    let block = at / BLOCK;
    let page = at & !(PAGE - 1);
    let mut watched = false;
    let mut ours: Option<&'static Slot> = None;
    for s in &TABLE {
        if s.block.load(Acquire) == block + 1 {
            watched = true;
            if s.page.load(Acquire) == page {
                ours = Some(s);
            }
        }
    }
    if !watched {
        return false;
    }
    // The first store since the lane took the last one keeps its time.
    let _ = STORE_NS.compare_exchange(0, now_ns(), AcqRel, Relaxed);
    crate::queue::wake_from_fault();
    let Some(slot) = ours else {
        add(SHARED_FAULTS, 1);
        return false;
    };
    let guards = super::guards_around(block, block + 1, false);
    let guarded = PROTECTED.any(block, block + 1);
    if !guarded {
        if slot.page.load(Acquire) == page {
            protect(page, slot.old.load(Relaxed));
            slot.page.store(0, Release);
        }
        add(OWN_FAULTS, 1);
    }
    drop(guards);
    // (Guarded meanwhile: the guards' protection is on the page and their handler opens the block.)
    !guarded
}

fn claim(block: usize, vpage: usize) -> Option<&'static Slot> {
    for s in &TABLE {
        if s.block.load(Acquire) == block + 1 && s.vpage.load(Relaxed) == vpage {
            return Some(s);
        }
    }
    for s in &TABLE {
        if s.block.load(Acquire) == 0 {
            s.vpage.store(vpage, Relaxed);
            s.page.store(0, Release);
            s.block.store(block + 1, Release);
            ARMED_N.fetch_add(1, SeqCst);
            return Some(s);
        }
    }
    None
}

/// Lets go of a slot: its page read-write again if it is ours and the block is not guarded.
fn release(s: &Slot) {
    let b = s.block.load(Acquire);
    if b == 0 {
        return;
    }
    let block = b - 1;
    let page = s.page.load(Acquire);
    if page != 0 {
        let guards = super::guards_around(block, block + 1, false);
        if !PROTECTED.any(block, block + 1) && s.page.load(Acquire) == page {
            protect(page, s.old.load(Relaxed));
        }
        s.page.store(0, Release);
        drop(guards);
    }
    s.block.store(0, Release);
    s.vpage.store(0, Relaxed);
    ARMED_N.fetch_sub(1, SeqCst);
}

/// Puts the own protection on the value's page if it may have one.
fn own(slot: &Slot, block: usize, vpage: usize) {
    let guards = super::guards_around(block, block + 1, false);
    if PROTECTED.any(block, block + 1) || crate::pagetrap::armed() {
        return;
    }
    add(PROTECTS, 1);
    match protect(vpage, PAGE_READONLY) {
        Some(PAGE_READWRITE) => {
            slot.old.store(PAGE_READWRITE, Relaxed);
            slot.page.store(vpage, Release);
        }
        // (Read-only already: ours from the look before, or not ours to change.)
        Some(PAGE_READONLY) => {}
        Some(old) => {
            // Not ours: as it was.
            protect(vpage, old);
            add(SKIPPED, 1);
        }
        None => add(PROTECT_FAILED, 1),
    }
    drop(guards);
}

/// Watches the pages of the values `waits` (at most [`SLOTS`]); the slots of values no longer waited for are let go. How
/// many values are watched. Idempotent: a page kept is asserted again.
pub(crate) fn arm(waits: &[Option<ValueWait>]) -> usize {
    let _ = epoch();
    let mut kept = [(0usize, 0usize); SLOTS];
    let mut n = 0;
    for w in waits.iter().flatten() {
        let (addr, bytes) = w.place();
        let vpage = addr & !(PAGE - 1);
        if (addr & (PAGE - 1)) + bytes > PAGE || banned(vpage) {
            add(SKIPPED, 1);
            continue;
        }
        let block = addr / BLOCK;
        // The views of the page: more than one address, and a store through another is not ours to see: the guards of those
        // views (if any) wake us; no protection of our own.
        let views = crate::inplace::pages_of(addr & !(BLOCK - 1));
        let alone = views.iter().all(|&v| v / BLOCK == block);
        let mut blocks = [block; 4];
        let mut m = 1;
        for &v in views.iter().filter(|&&v| v / BLOCK != block) {
            if m < blocks.len() && !blocks[..m].contains(&(v / BLOCK)) {
                blocks[m] = v / BLOCK;
                m += 1;
            }
        }
        for &b in &blocks[..m] {
            if n >= kept.len() {
                break;
            }
            if let Some(slot) = claim(b, vpage) {
                kept[n] = (b, vpage);
                n += 1;
                if b == block && alone {
                    own(slot, block, vpage);
                }
            }
        }
    }
    // What is no longer waited for.
    for s in &TABLE {
        let b = s.block.load(Acquire);
        if b != 0 && !kept[..n].contains(&(b - 1, s.vpage.load(Relaxed))) {
            release(s);
        }
    }
    LAST_ARM_NS.store(now_ns(), Relaxed);
    n
}

/// [`arm`], then the look: whether a value is met already (the store that came before the watch). The lane goes and looks
/// at once if so.
pub(crate) fn arm_check(waits: &[Option<ValueWait>]) -> bool {
    if arm(waits) == 0 {
        return false;
    }
    add(PARKS, 1);
    let met = waits.iter().flatten().any(|w| w.met());
    if met {
        add(MET_AT_ARM, 1);
    }
    met
}

/// The lane's wait ended: whether a store ended it (the lane looks), counting it. `began`: [`now`] when the wait began.
pub(crate) fn after(waits: &[Option<ValueWait>], began: u64, timed_out: bool) -> bool {
    let store = STORE_NS.swap(0, AcqRel);
    let met = waits.iter().flatten().any(|w| w.met());
    if store == 0 {
        if timed_out && met {
            add(BY_POLL, 1);
        }
        return false;
    }
    if met {
        let latency = now_ns().saturating_sub(store);
        add(BY_STORE, 1);
        add(LATENCY_NS, latency);
        COUNT[LATENCY_MAX_NS].fetch_max(latency, Relaxed);
        // The look that was due at the end of the millisecond: that much sooner than it.
        add(
            SAVED_NS,
            (began + 1_000_000).saturating_sub(store).min(1_000_000),
        );
    } else {
        add(SPURIOUS, 1);
        for w in waits.iter().flatten() {
            spurious(w.place().0 & !(PAGE - 1));
        }
    }
    true
}

/// The time to hand to [`after`] when a wait begins.
pub(crate) fn now() -> u64 {
    now_ns()
}

/// After a look of the lane: what was armed and not asserted again for a while (the lane went to work) is let go.
pub(crate) fn tidy() {
    if armed() && now_ns().saturating_sub(LAST_ARM_NS.load(Relaxed)) > 2_000_000 {
        TABLE.iter().for_each(release);
    }
}

struct Ban {
    page: usize,
    count: u32,
    since_ms: u64,
    until_ms: u64,
}

static BANS: Mutex<[Ban; 8]> = Mutex::new(
    [const {
        Ban {
            page: 0,
            count: 0,
            since_ms: 0,
            until_ms: 0,
        }
    }; 8],
);

fn ms() -> u64 {
    now_ns() / 1_000_000
}

fn banned(page: usize) -> bool {
    let now = ms();
    BANS.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|b| b.page == page && b.until_ms > now)
}

/// A store woke the lane for nothing at `page`.
fn spurious(page: usize) {
    let now = ms();
    let mut bans = BANS.lock().unwrap_or_else(|e| e.into_inner());
    let at = match bans.iter().position(|b| b.page == page) {
        Some(at) => at,
        None => {
            let at = (0..bans.len())
                .min_by_key(|&i| bans[i].since_ms)
                .unwrap_or(0);
            bans[at] = Ban {
                page,
                count: 0,
                since_ms: now,
                until_ms: 0,
            };
            at
        }
    };
    let b = &mut bans[at];
    if now.saturating_sub(b.since_ms) > BAN_WINDOW_MS {
        b.count = 0;
        b.since_ms = now;
    }
    b.count += 1;
    if b.count >= BAN_AFTER {
        b.count = 0;
        b.until_ms = now + BAN_MS;
        add(BANNED, 1);
    }
}

/// The census line (every five seconds, with the lane's), or none when nothing was watched.
pub(crate) fn line(frames: f64) -> Option<String> {
    let c: Vec<u64> = COUNT.iter().map(|c| c.swap(0, Relaxed)).collect();
    if c[PARKS] == 0 && c[OWN_FAULTS] == 0 && c[SHARED_FAULTS] == 0 {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let per = |n: u64| n as f64 / frames.max(1e-9);
    Some(format!(
        "the lane's wake at memory values, per frame (VICTORY_VALUE_WAKE): {:.1} looks armed, {:.1} protections set; wakes by the title's store {:.2} \
         (store to the lane's look {:.3} ms on average, {:.3} ms at most), wakes by the poll {:.2}, stores that woke it in vain {:.2}; faults added {:.2} \
         (the page's own protection taken off by the handler), stores the guards' faults showed anyway {:.2}; met already when armed {:.2}; estimate of \
         the poll's wait that the stores saved {:.2} ms; values left to the poll (straddle, ban, not protectable) {:.2}, pages banned {}, protections that failed {}",
        per(c[PARKS]),
        per(c[PROTECTS]),
        per(c[BY_STORE]),
        if c[BY_STORE] > 0 {
            ms(c[LATENCY_NS]) / c[BY_STORE] as f64
        } else {
            0.0
        },
        ms(c[LATENCY_MAX_NS]),
        per(c[BY_POLL]),
        per(c[SPURIOUS]),
        per(c[OWN_FAULTS]),
        per(c[SHARED_FAULTS]),
        per(c[MET_AT_ARM]),
        ms(c[SAVED_NS]) / frames.max(1e-9),
        per(c[SKIPPED]),
        c[BANNED],
        c[PROTECT_FAILED]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// The module's state is global: the tests take turns.
    static TURN: Mutex<()> = Mutex::new(());

    struct Region(usize);

    impl Region {
        fn new() -> Region {
            // SAFETY: a fresh private write-watched region of 4 blocks.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    4 * BLOCK,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_ne!(at, 0);
            Region(at)
        }
        fn word(&self, at: usize) -> &'static AtomicU32 {
            // SAFETY: inside the region, which outlives its users in the tests.
            unsafe { &*((self.0 + at) as *const AtomicU32) }
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            // SAFETY: the region this made.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn clean() {
        TABLE.iter().for_each(release);
        STORE_NS.store(0, SeqCst);
        COUNT.iter().for_each(|c| c.store(0, SeqCst));
    }

    /// Waits for the flag the handler sets, as the lane's wait does (without the condition variable): the time it took.
    fn wait_for_store(limit: Duration) -> Option<Duration> {
        let began = Instant::now();
        while !pending() {
            if began.elapsed() > limit {
                return None;
            }
            std::thread::sleep(Duration::from_micros(20));
        }
        Some(began.elapsed())
    }

    fn equals(region: &Region, at: usize, value: u32) -> Option<ValueWait> {
        Some(ValueWait::test(
            (region.0 + at) as u64,
            3,
            u64::from(value),
            false,
        ))
    }

    #[test]
    fn a_store_to_a_watched_page_wakes_the_lane_and_lands() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        // A value on the second page of the first block, a neighbour on the first.
        let at = PAGE + 64;
        let waits = [equals(&region, at, 7), None];
        assert!(!arm_check(&waits), "memory holds 0, the wait is for 7");
        assert!(armed());
        let word = region.word(at);
        let other = region.word(8);
        // A store to another page of the block goes through without a fault and wakes nothing.
        other.store(5, SeqCst);
        std::thread::sleep(Duration::from_millis(2));
        assert!(!pending());
        let writer = {
            let word = word as *const AtomicU32 as usize;
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                // SAFETY: the region's word.
                unsafe { &*(word as *const AtomicU32) }.store(7, SeqCst);
            })
        };
        let took = wait_for_store(Duration::from_millis(500)).expect("the store woke the flag");
        assert!(took < Duration::from_millis(100), "{took:?}");
        // The store ran again after the handler: the value is there, and it is met.
        writer.join().unwrap();
        assert_eq!(word.load(SeqCst), 7);
        assert!(after(&waits, now(), false));
        assert_eq!(COUNT[BY_STORE].load(SeqCst), 1);
        assert_eq!(COUNT[OWN_FAULTS].load(SeqCst), 1);
        // The page is read-write again: another store faults no more.
        word.store(8, SeqCst);
        assert_eq!(COUNT[OWN_FAULTS].load(SeqCst), 1);
        assert!(!pending());
        clean();
    }

    #[test]
    fn a_value_written_before_the_watch_is_found_by_the_look_after_it() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        region.word(PAGE).store(3, SeqCst);
        let waits = [equals(&region, PAGE, 3)];
        assert!(
            arm_check(&waits),
            "the value is there: no wait for a wake that has come"
        );
        assert_eq!(COUNT[MET_AT_ARM].load(SeqCst), 1);
        clean();
    }

    #[test]
    fn no_wake_is_missed_when_the_writer_races_the_arming() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Arc::new(Region::new());
        let done = Arc::new(AtomicBool::new(false));
        for round in 1..=200u32 {
            let waits = [equals(&region, 2 * PAGE + 16, round)];
            let writer = {
                let region = region.clone();
                let done = done.clone();
                std::thread::spawn(move || {
                    // Around the arming, some rounds before it.
                    std::thread::sleep(Duration::from_micros(u64::from(round % 7) * 40));
                    region.word(2 * PAGE + 16).store(round, SeqCst);
                    done.store(true, SeqCst);
                })
            };
            // The lane's wait: arm, look, wait for the store or the 1 ms look, until the value is met.
            let began = Instant::now();
            loop {
                if arm_check(&waits) {
                    break;
                }
                let t = now();
                let mut woke = false;
                let wait = Instant::now();
                while wait.elapsed() < Duration::from_millis(1) {
                    if pending() {
                        woke = true;
                        break;
                    }
                    std::hint::spin_loop();
                }
                if after(&waits, t, !woke) && waits.iter().flatten().any(|w| w.met()) {
                    break;
                }
                if waits.iter().flatten().any(|w| w.met()) {
                    break;
                }
                assert!(
                    began.elapsed() < Duration::from_millis(500),
                    "round {round}: the value was never seen"
                );
            }
            writer.join().unwrap();
            assert_eq!(region.word(2 * PAGE + 16).load(SeqCst), round);
            STORE_NS.store(0, SeqCst);
        }
        assert!(done.load(SeqCst));
        clean();
    }

    #[test]
    fn a_value_that_cannot_be_watched_is_left_to_the_poll() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        // A 64-bit value across a page boundary.
        let wide = Some(ValueWait::test((region.0 + PAGE - 4) as u64, 3, 1, true));
        assert!(!arm_check(&[wide]));
        assert!(!armed());
        // And a page that woke the lane in vain too often.
        let page = region.0 + 3 * PAGE;
        for _ in 0..BAN_AFTER {
            spurious(page);
        }
        let waits = [equals(&region, 3 * PAGE + 8, 1)];
        assert!(!arm_check(&waits));
        assert!(!armed(), "a banned page is not protected");
        assert_eq!(COUNT[BANNED].load(SeqCst), 1);
        // The poll still sees it.
        region.word(3 * PAGE + 8).store(1, SeqCst);
        assert!(waits.iter().flatten().all(|w| w.met()));
        BANS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter_mut()
            .for_each(|b| b.until_ms = 0);
        clean();
    }

    #[test]
    fn a_store_that_does_not_meet_the_wait_is_a_spurious_wake_and_the_watch_is_set_again() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, PAGE + 8, 9)];
        assert!(!arm_check(&waits));
        region.word(PAGE + 12).store(1, SeqCst);
        assert!(pending());
        assert!(after(&waits, now(), false), "it woke the lane, which looks");
        assert_eq!(COUNT[SPURIOUS].load(SeqCst), 1);
        // The page is open now; the next look sets the watch again.
        assert!(!arm_check(&waits));
        region.word(PAGE + 8).store(9, SeqCst);
        assert!(pending());
        assert!(after(&waits, now(), false));
        assert_eq!(COUNT[BY_STORE].load(SeqCst), 1);
        clean();
    }

    #[test]
    fn what_is_not_waited_for_any_more_is_let_go_and_its_page_is_writable() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, PAGE, 1)];
        assert!(!arm_check(&waits));
        // Another value: the first slot goes, with its protection.
        let other = [equals(&region, 2 * PAGE, 1)];
        assert!(!arm_check(&other));
        region.word(PAGE).store(5, SeqCst);
        assert!(!pending(), "the first page is not watched any more");
        TABLE.iter().for_each(release);
        assert!(!armed());
        region.word(2 * PAGE).store(5, SeqCst);
        assert!(!pending());
        clean();
    }
}

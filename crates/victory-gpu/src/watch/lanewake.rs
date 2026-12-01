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
//!      for the 4 KiB of the value ([`own`]), under the stripe lock of its block, and only when that block is not guarded,
//!      not left alone for the kernel's write and not being changed by the runtime. Reads of the title and ours go on
//!      without a fault. The first store faults; [`store`] makes the page read-write again under the same lock (the
//!      kernel's dirty bit is set when the store runs again, so the write watch still sees it) and the store goes on.
//!    * a page shown at several addresses, one straddled by the value, one the other guards of ours hold (`pagetrap`):
//!      not protected; the 1 ms look stays the only wake.
//! 2. The handler ([`store`]) stamps the time and the page of the first store, restores the page, sets the flag the lane
//!    reads ([`pending`]) and then notifies the lane's condition variable (a `WakeByAddress`: no lock).
//! 3. The lane looks again at once, and for up to [`RELOOK_US`] more when the value is not met yet (the store of a
//!    guarded block lands after the handler returns, 100-600 us later). A store that does not meet the wait (another word
//!    of the page, a counter that steps) is a spurious wake: counted, and the page that did it [`BAN_AFTER`] times in
//!    [`BAN_WINDOW_MS`] is left to the poll for [`BAN_MS`].
//!
//! The rules that keep the title's memory right (REVIEW81):
//! * Everything that changes a slot's page or its protection is done with the block's stripe held: the lane ([`own`] holds
//!   it from the question to the end, and gives up when it is busy), the handler ([`store`] takes it first and decides under
//!   it), and the hooks in `watch` (`unguard`, `protect_here`, `protect_alias`, `title_memory_changed`,
//!   `title_memory_freed`, `kernel_writing`, `writing`), which let the slot's page go before the guards or the runtime
//!   or the kernel change it ([`forget_pages_locked`], [`forget_locked`], [`release_locked`], [`release_range`]).
//! * A page is given back only if what was there is the read-only we set ([`restore`]); anything else is put back as it was.
//! * The kernel's own writes into a read-only page fail (a file read cut short): the hooks of `writing`, `open_for_writing`
//!   and `kernel_writing` let go first, and [`own`] does not set a page again for [`HOLD_OFF_NS`] after a `writing` (it has
//!   no end hook) nor while `kernel_writing` stands (the ranges `left_alone` knows).
//!
//! No missed wake: the lane arms first and reads the value after ([`arm_check`]), so a store before the arming is seen by
//! the read and one after it faults; what neither sees (a store through another address of the page, the kernel writing
//! the memory, a notify that came between the lane's last look and its wait) is the 1 ms look, which stays as it was.
//!
//! Counted ([`line`]): parks armed, the faults added and the stores the guards' faults showed anyway, wakes by store (met
//! at the first look, met within the relook) and by poll, spurious wakes, the time from the store to the lane's look at
//! it, and the estimate of what the poll would have cost more (the time from the store to the end of the millisecond the
//! lane was waiting for, at most 1 ms a wake).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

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
/// After a wake by a store whose value is not met at the first look, the lane looks again every [`RELOOK_STEP_US`] for
/// this long before it calls the wake spurious.
const RELOOK_US: u64 = 500;
const RELOOK_STEP_US: u64 = 20;
/// After the runtime's `writing` (the kernel is about to write title memory, no end told) no page is made read-only for this long.
const HOLD_OFF_NS: u64 = 5_000_000;

struct Slot {
    /// The block watched, plus one (0: free).
    block: AtomicUsize,
    /// The page of the value.
    vpage: AtomicUsize,
    /// The page this module made read-only (0: none). Changed only with the block's stripe held.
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
/// The lane has armed at least once (the hooks of the kernel's writes note themselves from then on).
static USED: AtomicBool = AtomicBool::new(false);
/// The time of the first store since the lane last took it, plus one (0: none).
static STORE_NS: AtomicU64 = AtomicU64::new(0);
/// The page of that store.
static STORE_PAGE: AtomicUsize = AtomicUsize::new(0);
/// When the lane last armed (ns since the first call), for [`tidy`].
static LAST_ARM_NS: AtomicU64 = AtomicU64::new(0);
/// No page is made read-only before this time (ns since the first call).
static HOLD_OFF_UNTIL_NS: AtomicU64 = AtomicU64::new(0);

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
const BY_STORE_LATE: usize = 14;
const BUSY: usize = 15;
const RELEASED: usize = 16;
const COUNTS: usize = 17;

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

/// Gives the page back as it was if it is still the read-only we set; anything else is put back as it was (it is not
/// ours: the guards', the title's, another protector's). Whether it was ours and is given back.
fn restore(page: usize, old: u32) -> bool {
    match protect(page, old) {
        Some(PAGE_READONLY) => true,
        Some(other) => {
            protect(page, other);
            false
        }
        None => {
            add(PROTECT_FAILED, 1);
            false
        }
    }
}

/// For the handler of `crate::watch`, on a write fault at `at`: whether this is a block watched; if so the lane is woken,
/// and whether the page's own protection was taken off (the store goes on) or is the guards' (they open the block).
///
/// The slot is found by the page of the value, and what it holds is read under the stripe lock: [`own`] holds it from
/// the protection to the note of it, so a store that faults on the page in between waits here, and finds the note.
pub(super) fn store(at: usize) -> bool {
    let block = at / BLOCK;
    let page = at & !(PAGE - 1);
    let mut watched = false;
    let mut mine: Option<&'static Slot> = None;
    for s in &TABLE {
        if s.block.load(Acquire) == block + 1 {
            watched = true;
            if s.vpage.load(Acquire) == page {
                mine = Some(s);
            }
        }
    }
    if !watched {
        return false;
    }
    // The first store since the lane took the last one keeps its time and its page.
    if STORE_NS
        .compare_exchange(0, now_ns(), AcqRel, Relaxed)
        .is_ok()
    {
        STORE_PAGE.store(page, Release);
    }
    let Some(slot) = mine else {
        add(SHARED_FAULTS, 1);
        crate::queue::wake_from_fault();
        return false;
    };
    // A guarded block is the guards' (their handler opens it and the store goes on); a private run of WATCH2 is changed by the
    // runtime in ways that put a read-only barrier on it (demote): nothing of ours is restored there.
    if PROTECTED.any(block, block + 1) || super::private::any(block, block + 1) {
        add(SHARED_FAULTS, 1);
        crate::queue::wake_from_fault();
        return false;
    }
    let guards = super::guards_around(block, block + 1, false);
    // The slot was found before the stripe was had: what it stands for is looked at again under it (the lane may have let it go
    // and taken it for another value meanwhile: the note it holds now is not this page's).
    let same = slot.block.load(Acquire) == block + 1 && slot.vpage.load(Acquire) == page;
    let guarded = PROTECTED.any(block, block + 1);
    let handled = if guarded {
        false
    } else if same && slot.page.compare_exchange(page, 0, AcqRel, Acquire).is_ok() {
        let given = restore(page, slot.old.load(Relaxed));
        if given {
            add(OWN_FAULTS, 1);
        }
        given
    } else {
        // Not held now: another thread's fault gave the page back (and the lane has not set it again: it would hold the
        // note, and the stripe is ours), or it was never ours. The store goes on if the page can be written.
        super::writable(at)
    };
    drop(guards);
    // After the restore: the lane's look finds the page writable, and the store about to run again lands within microseconds.
    crate::queue::wake_from_fault();
    handled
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

/// Lets go of a slot, with the block's stripe held: its page read-write again if `restore_page` and it is ours and the
/// block is not guarded. A slot let go twice counts once.
fn let_go(s: &Slot, restore_page: bool) {
    let b = s.block.load(Acquire);
    if b == 0 {
        return;
    }
    let page = s.page.swap(0, AcqRel);
    if restore_page && page != 0 && !PROTECTED.any(b - 1, b) {
        restore(page, s.old.load(Relaxed));
    }
    if s.block.swap(0, AcqRel) != 0 {
        s.vpage.store(0, Relaxed);
        if ARMED_N.fetch_sub(1, SeqCst) == 1 {
            // (Nothing is watched: a store noted for the park that ended is of no use to the next.)
            STORE_NS.store(0, Release);
        }
        add(RELEASED, 1);
    }
}

/// [`let_go`] with the stripe taken.
fn release(s: &Slot) {
    let b = s.block.load(Acquire);
    if b == 0 {
        return;
    }
    let block = b - 1;
    let guards = super::guards_around(block, block + 1, false);
    // (The slot is the one asked about only if it still stands for the block whose stripe is held.)
    if s.block.load(Acquire) == b {
        let_go(s, true);
    }
    drop(guards);
}

fn in_range(s: &Slot, first: usize, last: usize) -> bool {
    let b = s.block.load(Acquire);
    b != 0 && (first..last).contains(&(b - 1))
}

/// For the hooks of the guards (`protect_here`, `protect_alias`, `unguard`) with the stripes of `[first, last)` held:
/// a page of ours there is the guards' now, or the guards give the block back as it was: our note of it goes, nothing is
/// protected or restored. The slot stays, so a store to the guarded block still wakes the lane.
pub(super) fn forget_pages_locked(first: usize, last: usize) {
    if !armed() {
        return;
    }
    for s in TABLE.iter().filter(|s| in_range(s, first, last)) {
        s.page.store(0, Release);
    }
}

/// For the hooks of the guards that protect a block read-only (`protect_here`, `protect_alias`, `protect_alias_run`), with the
/// stripes of `[first, last)` held, before they decide: a page of ours there is given back (they protect it again if they go
/// on; if they do not, it must not stay read-only with no note). Not over a block that is guarded already.
pub(super) fn give_back_locked(first: usize, last: usize) {
    if !armed() {
        return;
    }
    for s in TABLE.iter().filter(|s| in_range(s, first, last)) {
        let b = s.block.load(Acquire);
        let page = s.page.swap(0, AcqRel);
        if page != 0 && b != 0 && !PROTECTED.any(b - 1, b) {
            restore(page, s.old.load(Relaxed));
        }
    }
}

/// For `title_memory_changed` with the stripes of `[first, last)` held: the memory there is changing (a view unmapped,
/// mapped, a placeholder joined): what we protected is the old memory's. Slots and notes go, nothing is restored.
pub(super) fn forget_locked(first: usize, last: usize) {
    if !armed() {
        return;
    }
    TABLE
        .iter()
        .filter(|s| in_range(s, first, last))
        .for_each(|s| let_go(s, false));
}

/// For `kernel_writing` with the stripes of `[first, last)` held: the pages there are given back and the slots go (the
/// kernel's range is told, so [`own`] does not set them again while it stands).
pub(super) fn release_locked(first: usize, last: usize) {
    if !armed() {
        return;
    }
    TABLE
        .iter()
        .filter(|s| in_range(s, first, last))
        .for_each(|s| let_go(s, true));
}

/// [`release_locked`] for a byte range, taking the stripes (not held): for `title_memory_freed` (the call may fail and leave
/// the page where it is) and for the kernel's writes.
pub(super) fn release_range(at: usize, len: usize) {
    if !armed() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    for s in TABLE.iter().filter(|s| in_range(s, first, last)) {
        release(s);
    }
}

/// The runtime is about to have the kernel write title memory `[at, at + len)` (`writing`, `open_for_writing`; no end is
/// told): the pages there are given back, and none is made read-only for a moment.
pub(super) fn kernel_writes(at: usize, len: usize) {
    if !USED.load(Relaxed) {
        return;
    }
    // (Before the pages are looked at, and as a fence: `own` asks it under the stripe, after it has the stripe.)
    HOLD_OFF_UNTIL_NS.swap(now_ns() + HOLD_OFF_NS, SeqCst);
    release_range(at, len);
}

/// The end of [`kernel_writes`]'s call: the moment before the kernel's write is counted from here.
pub(super) fn kernel_writes_end() {
    if USED.load(Relaxed) {
        HOLD_OFF_UNTIL_NS.swap(now_ns() + HOLD_OFF_NS, SeqCst);
    }
}

#[cfg(test)]
static AFTER_PROTECT: Mutex<Option<Box<dyn Fn() + Send>>> = Mutex::new(None);

/// Puts the own protection on the value's page if it may have one. With the stripe of the block, tried: busy, the value is
/// left to the poll (the lane never waits for a stripe here).
fn own(slot: &Slot, block: usize, vpage: usize) {
    // (Held already: the hooks of `watch` let it go when anything under it changes.)
    if slot.page.load(Acquire) == vpage {
        return;
    }
    // (Memory that is not the title's, or that the runtime or the guards change in their own ways: left to the poll.)
    if super::gated() || crate::fence::is_cell_page(vpage) {
        add(SKIPPED, 1);
        return;
    }
    // The stripe `guards_around` takes for a page that is shown at one address only.
    let stripe = super::stripe_of(block, super::shards());
    let Ok(held) = super::STRIPE[stripe].0.try_lock() else {
        add(BUSY, 1);
        return;
    };
    // (A hook may have let the slot go meanwhile.)
    if slot.block.load(Acquire) != block + 1 || slot.vpage.load(Relaxed) != vpage {
        return;
    }
    // (Under the stripe: `kernel_writes` sets the hold-off before it looks for the pages to give back, which waits for it.)
    if now_ns() < HOLD_OFF_UNTIL_NS.load(SeqCst) {
        add(SKIPPED, 1);
        return;
    }
    if PROTECTED.any(block, block + 1)
        || super::private::any(block, block + 1)
        || super::left_alone(block)
        || super::being_changed(block)
        || crate::pagetrap::armed()
        || crate::inplace::pages_of(block * BLOCK)
            .iter()
            .any(|&v| v / BLOCK != block)
    {
        add(SKIPPED, 1);
        return;
    }
    add(PROTECTS, 1);
    match protect(vpage, PAGE_READONLY) {
        Some(PAGE_READWRITE) => {
            #[cfg(test)]
            if let Some(hook) = AFTER_PROTECT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
            {
                hook();
            }
            slot.old.store(PAGE_READWRITE, Relaxed);
            slot.page.store(vpage, Release);
        }
        // (Read-only already, and not noted as ours: the guards', or the title's, or another protector's: not ours to change.)
        Some(PAGE_READONLY) => add(SKIPPED, 1),
        Some(old) => {
            // Not ours: as it was.
            protect(vpage, old);
            add(SKIPPED, 1);
        }
        None => add(PROTECT_FAILED, 1),
    }
    drop(held);
}

/// Watches the pages of the values `waits` (at most [`SLOTS`]); the slots of values no longer waited for are let go. How
/// many values are watched. Idempotent: a page kept is not protected again.
pub(crate) fn arm(waits: &[Option<ValueWait>]) -> usize {
    let _ = epoch();
    USED.store(true, Relaxed);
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
    let met = any_met(waits);
    if met {
        add(MET_AT_ARM, 1);
    }
    met
}

fn any_met(waits: &[Option<ValueWait>]) -> bool {
    waits.iter().flatten().any(|w| w.met())
}

/// The lane's wait ended: whether a store ended it (the lane looks), counting it. `began`: [`now`] when the wait began.
/// A store that ended it and did not meet the wait yet is looked for again for [`RELOOK_US`] (the store of a guarded block
/// lands after the handler returns).
pub(crate) fn after(waits: &[Option<ValueWait>], began: u64, timed_out: bool) -> bool {
    let store = STORE_NS.swap(0, AcqRel);
    let fault_page = STORE_PAGE.swap(0, AcqRel);
    let mut met = any_met(waits);
    if store == 0 {
        if timed_out && met {
            add(BY_POLL, 1);
        }
        return false;
    }
    let mut late = false;
    if !met {
        let until = Instant::now() + Duration::from_micros(relook_us());
        while !met && Instant::now() < until {
            let step = Instant::now();
            while step.elapsed() < Duration::from_micros(RELOOK_STEP_US) {
                std::hint::spin_loop();
            }
            met = any_met(waits);
        }
        late = met;
    }
    if met {
        let latency = now_ns().saturating_sub(store);
        add(BY_STORE, 1);
        if late {
            add(BY_STORE_LATE, 1);
        }
        add(LATENCY_NS, latency);
        COUNT[LATENCY_MAX_NS].fetch_max(latency, Relaxed);
        // The look that was due at the end of the millisecond: that much sooner than it.
        add(
            SAVED_NS,
            (began + 1_000_000).saturating_sub(store).min(1_000_000),
        );
    } else {
        add(SPURIOUS, 1);
        // Only the page that stored, and only if it is a page of a value waited for.
        if fault_page != 0
            && waits
                .iter()
                .flatten()
                .any(|w| w.place().0 & !(PAGE - 1) == fault_page)
        {
            spurious(fault_page);
        }
    }
    true
}

/// How long the lane looks again after a store that did not meet the wait (longer in the tests, which run on loaded machines).
fn relook_us() -> u64 {
    if cfg!(test) { 20_000 } else { RELOOK_US }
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
    if now.saturating_sub(b.since_ms) > if cfg!(test) { 60_000 } else { BAN_WINDOW_MS } {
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
         (of them {:.2} met only in the relook; store to the lane's look {:.3} ms on average, {:.3} ms at most), wakes by the poll {:.2}, stores that woke it in vain {:.2}; faults added {:.2} \
         (the page's own protection taken off by the handler), stores the guards' faults showed anyway {:.2}; met already when armed {:.2}; estimate of \
         the poll's wait that the stores saved {:.2} ms; values left to the poll (straddle, ban, hold-off, guarded, not protectable) {:.2}, stripe busy {:.2}, slots let go {:.2}, pages banned {}, protections that failed {}",
        per(c[PARKS]),
        per(c[PROTECTS]),
        per(c[BY_STORE]),
        per(c[BY_STORE_LATE]),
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
        per(c[BUSY]),
        per(c[RELEASED]),
        c[BANNED],
        c[PROTECT_FAILED]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;

    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtWriteVirtualMemory(
            process: *mut std::ffi::c_void,
            base: *mut std::ffi::c_void,
            buffer: *const std::ffi::c_void,
            size: usize,
            written: *mut usize,
        ) -> i32;
    }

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
        /// The 4 KiB pages (offsets) of the first block the kernel says were written; resets the watch.
        fn written(&self, reset: bool) -> Vec<usize> {
            let mut found = vec![std::ptr::null_mut::<std::ffi::c_void>(); BLOCK / PAGE];
            let mut count = found.len();
            let mut granularity = 0;
            // SAFETY: the buffer holds `count` entries; the region is write-watched.
            let r = unsafe {
                GetWriteWatch(
                    if reset { WRITE_WATCH_FLAG_RESET } else { 0 },
                    self.0 as *const _,
                    BLOCK,
                    found.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            assert_eq!(r, 0);
            found[..count]
                .iter()
                .map(|&p| p as usize - self.0)
                .collect()
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            // SAFETY: the region this made.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn clean() {
        *AFTER_PROTECT.lock().unwrap_or_else(|e| e.into_inner()) = None;
        TABLE.iter().for_each(release);
        STORE_NS.store(0, SeqCst);
        STORE_PAGE.store(0, SeqCst);
        HOLD_OFF_UNTIL_NS.store(0, SeqCst);
        COUNT.iter().for_each(|c| c.store(0, SeqCst));
        // (Regions reuse addresses: the counts of a page that stored in vain belong to the test that made them.)
        for b in BANS.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
            *b = Ban {
                page: 0,
                count: 0,
                since_ms: 0,
                until_ms: 0,
            };
        }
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

    /// Writes with the kernel's own call, which fails on a read-only page and changes no protection.
    fn kernel_write(at: usize, bytes: &[u8]) -> bool {
        let mut done = 0;
        // SAFETY: the kernel checks the destination.
        unsafe {
            NtWriteVirtualMemory(
                GetCurrentProcess() as *mut _,
                at as *mut _,
                bytes.as_ptr().cast(),
                bytes.len(),
                &mut done,
            ) >= 0
        }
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
        // The lane looks as soon as it is woken: the value is there at once or within the relook.
        assert!(after(&waits, now(), false));
        assert_eq!(
            COUNT[BY_STORE].load(SeqCst),
            1,
            "the lane saw the value when it woke"
        );
        assert_eq!(COUNT[SPURIOUS].load(SeqCst), 0);
        writer.join().unwrap();
        assert_eq!(word.load(SeqCst), 7);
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
                after(&waits, t, !woke);
                if any_met(&waits) {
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
    fn only_the_page_that_stored_is_counted_toward_a_ban() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        // Two values on two pages; a store to the first, not meeting it.
        let waits = [
            equals(&region, PAGE + 8, 9),
            equals(&region, 2 * PAGE + 8, 9),
        ];
        for _ in 0..BAN_AFTER {
            assert!(!arm_check(&waits));
            region.word(PAGE + 12).store(1, SeqCst);
            assert!(after(&waits, now(), false));
        }
        assert_eq!(COUNT[BANNED].load(SeqCst), 1);
        assert!(banned(region.0 + PAGE));
        assert!(
            !banned(region.0 + 2 * PAGE),
            "the page that never stored is not banned"
        );
        BANS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter_mut()
            .for_each(|b| b.until_ms = 0);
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

    /// S1.1: a title store that lands between the protection and the note of it waits for the stripe in the handler, and
    /// finds the note.
    #[test]
    fn a_store_between_the_protection_and_its_note_is_handled() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Arc::new(Region::new());
        let writer: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
        {
            let (region, writer) = (region.clone(), writer.clone());
            *AFTER_PROTECT.lock().unwrap() = Some(Box::new(move || {
                let region = region.clone();
                *writer.lock().unwrap() = Some(std::thread::spawn(move || {
                    region.word(PAGE + 64).store(11, SeqCst);
                }));
                // The store faults on the page now read-only, and its handler waits for the stripe this thread holds.
                std::thread::sleep(Duration::from_millis(30));
            }));
        }
        let waits = [equals(&region, PAGE + 64, 11)];
        arm_check(&waits);
        *AFTER_PROTECT.lock().unwrap() = None;
        let handle = writer.lock().unwrap().take().expect("the hook ran");
        handle
            .join()
            .expect("the store went on (the handler took it)");
        assert_eq!(region.word(PAGE + 64).load(SeqCst), 11);
        assert_eq!(COUNT[OWN_FAULTS].load(SeqCst), 1);
        assert!(any_met(&waits));
        clean();
    }

    /// S1.1: a thread that stores in a loop to the page while the lane arms it over and over.
    #[test]
    fn stores_in_a_loop_while_the_page_is_armed_over_and_over_never_fail() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Arc::new(Region::new());
        let stop = Arc::new(AtomicBool::new(false));
        let writer = {
            let (region, stop) = (region.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut n = 1u32;
                while !stop.load(Relaxed) {
                    region.word(PAGE + 64).store(n, Relaxed);
                    n = n.wrapping_add(1) | 1;
                }
                n
            })
        };
        let waits = [equals(&region, PAGE + 64, 0)];
        for _ in 0..10_000 {
            arm(&waits);
            STORE_NS.store(0, SeqCst);
        }
        stop.store(true, SeqCst);
        let last = writer.join().expect("no store failed");
        assert_ne!(last, 0);
        clean();
        region.word(PAGE + 64).store(1, SeqCst);
    }

    /// S1.2: the kernel's own write into a page we made read-only fails; the hooks of the runtime's `writing` and
    /// `kernel_writing` give the page back first, and no page is made read-only again while the kernel's range stands.
    #[test]
    fn the_kernel_writes_into_a_page_after_the_runtime_said_so() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, PAGE + 8, 1)];
        assert!(!arm_check(&waits));
        let at = region.0 + PAGE + 64;
        super::super::writing(at, 4);
        assert!(kernel_write(at, &[1, 0, 0, 0]), "the page was given back");
        assert_eq!(region.word(PAGE + 64).load(SeqCst), 1);
        // Held off for a moment: arming again leaves the page alone.
        assert!(!arm_check(&waits));
        assert!(
            kernel_write(at, &[2, 0, 0, 0]),
            "no page is made read-only just after `writing`"
        );
        HOLD_OFF_UNTIL_NS.store(0, SeqCst);
        // A file read: the range stands, and the page is not set again until it ends.
        assert!(!arm_check(&waits));
        let reading = super::super::kernel_writing(at, 4);
        assert!(!arm_check(&waits));
        assert!(
            kernel_write(at, &[3, 0, 0, 0]),
            "the kernel's range is left alone"
        );
        assert_eq!(region.word(PAGE + 64).load(SeqCst), 3);
        drop(reading);
        clean();
    }

    /// S1.3: the runtime's `title_memory_freed` and a change of what the memory shows give the pages back or forget them.
    #[test]
    fn a_free_or_a_change_of_the_memory_lets_the_slots_go() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, PAGE + 8, 1)];
        assert!(!arm_check(&waits));
        super::super::title_memory_freed(region.0, 0);
        assert!(!armed(), "the slot went with the free");
        assert!(
            kernel_write(region.0 + PAGE + 64, &[1, 0, 0, 0]),
            "and the page is read-write"
        );
        assert!(!arm_check(&waits));
        let first = region.0 / BLOCK;
        let guards = super::super::guards_for(first, first + 1, false);
        forget_locked(first, first + 1);
        drop(guards);
        assert!(!armed());
        // (The page was not given back by that: it is the memory that was. The test puts it back.)
        TABLE.iter().for_each(release);
        protect(region.0 + PAGE, PAGE_READWRITE);
        clean();
    }

    /// S2.4: the kernel's write watch counts a page the title wrote through the handler, whatever the resets.
    #[test]
    fn the_write_watch_still_counts_a_page_written_through_the_handler() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, 3 * PAGE + 8, 99)];
        region.written(true);
        // (a) a store before the arming, then arm and give back.
        region.word(3 * PAGE + 16).store(1, SeqCst);
        assert!(!arm_check(&waits));
        TABLE.iter().for_each(release);
        assert!(
            region.written(true).contains(&(3 * PAGE)),
            "a store before the arming is counted"
        );
        // (b) a store through the handler.
        assert!(!arm_check(&waits));
        region.word(3 * PAGE + 16).store(2, SeqCst);
        assert!(
            region.written(true).contains(&(3 * PAGE)),
            "a store through the handler is counted"
        );
        // (c) the watch reset between the arming and the store.
        assert!(!arm_check(&waits));
        region.written(true);
        region.word(3 * PAGE + 16).store(3, SeqCst);
        assert!(
            region.written(true).contains(&(3 * PAGE)),
            "a reset between the arming and the store"
        );
        // (d) written, protected, given back, written again after a reset.
        region.word(3 * PAGE + 16).store(4, SeqCst);
        assert!(!arm_check(&waits));
        TABLE.iter().for_each(release);
        region.written(true);
        region.word(3 * PAGE + 16).store(5, SeqCst);
        assert!(
            region.written(true).contains(&(3 * PAGE)),
            "written again after a reset"
        );
        clean();
    }

    /// REVIEW88 S2.2: a slot let go and taken for another value while the handler waits for the stripe keeps its new note.
    #[test]
    fn a_slot_taken_for_another_value_while_the_handler_waits_keeps_its_note() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Arc::new(Region::new());
        let waits = [equals(&region, PAGE + 64, 99)];
        assert!(!arm_check(&waits));
        let slot = TABLE.iter().find(|s| s.block.load(SeqCst) != 0).unwrap();
        assert_eq!(slot.page.load(SeqCst), region.0 + PAGE);
        let block = region.0 / BLOCK;
        let held = super::super::STRIPE[super::super::stripe_of(block, super::super::shards())]
            .0
            .lock()
            .unwrap();
        let writer = {
            let region = region.clone();
            std::thread::spawn(move || region.word(PAGE + 64).store(1, SeqCst))
        };
        // The store faults on the read-only page and its handler waits for the stripe we hold.
        std::thread::sleep(Duration::from_millis(30));
        let_go(slot, true);
        let page2 = region.0 + 2 * PAGE;
        let again = claim(block, page2).unwrap();
        assert!(
            std::ptr::eq(again, slot),
            "the same slot, for another value"
        );
        assert_eq!(protect(page2, PAGE_READONLY), Some(PAGE_READWRITE));
        again.old.store(PAGE_READWRITE, SeqCst);
        again.page.store(page2, SeqCst);
        drop(held);
        writer.join().expect("the store of the first page went on");
        assert_eq!(region.word(PAGE + 64).load(SeqCst), 1);
        assert_eq!(
            again.page.load(SeqCst),
            page2,
            "the note of the new value is not taken away"
        );
        // The new value's page still goes through the handler.
        region.word(2 * PAGE + 64).store(2, SeqCst);
        assert_eq!(region.word(2 * PAGE + 64).load(SeqCst), 2);
        assert_eq!(again.page.load(SeqCst), 0);
        clean();
    }

    /// REVIEW88 S2.3: the thread that comes into the handler after another gave the page back goes through if it can be written,
    /// and not if somebody else made it read-only.
    #[test]
    fn the_loser_of_two_faults_on_the_page_goes_through_when_the_page_is_writable() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, PAGE + 64, 99)];
        assert!(!arm_check(&waits));
        region.word(PAGE + 64).store(1, SeqCst);
        let at = region.0 + PAGE + 64;
        assert!(
            store(at),
            "the page is read-write: the late thread's store goes on"
        );
        // Read-only for another protector (not ours, not noted): not ours to open.
        assert_eq!(
            protect(region.0 + PAGE, PAGE_READONLY),
            Some(PAGE_READWRITE)
        );
        assert!(!store(at));
        protect(region.0 + PAGE, PAGE_READWRITE);
        clean();
    }

    /// REVIEW88 S2.4: a guard that decides not to protect (the kernel's range) leaves the page given back, not read-only with no note.
    #[test]
    fn a_guard_that_does_not_go_on_leaves_the_page_given_back() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        let waits = [equals(&region, PAGE + 8, 1)];
        assert!(!arm_check(&waits));
        let first = region.0 / BLOCK;
        super::super::kernel_add(first, first + 1);
        {
            let mut g = super::super::guards_for(first, first + 1, false);
            assert!(
                !super::super::protect_alias(&mut g, first),
                "left alone: no guard"
            );
            g.aliased.remove(first);
        }
        super::super::kernel_remove(first, first + 1);
        assert!(
            kernel_write(region.0 + PAGE + 64, &[7, 0, 0, 0]),
            "the page was given back"
        );
        assert!(TABLE.iter().all(|s| s.page.load(SeqCst) == 0));
        clean();
    }

    /// REVIEW88 S2.5: a block of a private run (WATCH2) is not made read-only by us.
    #[test]
    fn a_private_run_is_left_alone() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        super::super::install();
        clean();
        let region = Region::new();
        super::super::title_memory_private(region.0, 4 * BLOCK);
        let waits = [equals(&region, PAGE + 8, 1)];
        arm_check(&waits);
        assert_eq!(COUNT[PROTECTS].load(SeqCst), 0);
        assert!(
            kernel_write(region.0 + PAGE + 64, &[1, 0, 0, 0]),
            "no page was made read-only"
        );
        // A store to it wakes the lane (the slot stays) and is the title's own.
        region.word(PAGE + 8).store(5, SeqCst);
        super::super::title_memory_unprivate(region.0, 4 * BLOCK);
        clean();
    }
}

//! The read-trap census of the landing (`VICTORY_READ_CENSUS=1`, a measurement, off by default).
//!
//! The question (ARCH3, option C): of the bytes a landing fetches back from the card and puts into
//! title memory, how many does the title's CPU never read before the next landing writes the same
//! pages again? If most are never read, a lazy landing (the pages are guarded, the bytes come when
//! a thread reads them) would take the landing off the title's fence. ARCH3 stops option C below
//! 60 % never read and goes above 90 %.
//!
//! How it measures, without changing a result. After a piece is landed, a few of its 4 KiB pages
//! are picked (1 in `VICTORY_READ_CENSUS_EVERY` pieces of each class of copy, `..._PAGES` pages
//! of each) and made `PAGE_GUARD`: a private committed read-write page keeps read-write, a
//! read-only page (the title's write guards, `crate::watch`) keeps read-only. The first access of
//! any thread to such a page raises one guard page violation and the system takes the guard
//! off; the handler of `crate::watch` passes it to [`fault`], which notes it in a ring (nothing
//! is allocated or locked there) and lets the access go on: the thread reads or writes what was
//! there, as if nothing had happened. A write that follows to a read-only page faults as a write
//! to a guarded block does, as before.
//!
//! What a sample ends in, counted in the bytes it stands for (the piece's bytes over the pages
//! picked): the title's first access was a read (with its age in frames); it was a write; the next
//! landing of the page came before any access (the GPU overwrote what nobody read); or
//! `VICTORY_READ_CENSUS_FRAMES` frames went by with no access. A thread of ours that touched the
//! page (refreshes read title memory too) is told apart from the title's by its name, as
//! `crate::readprobe` does, and the page is armed again, a few times, to see who comes next.
//!
//! Blind spots, all of them toward "read": the kernel's own reads of title memory (a file write
//! from it) fail on a guarded page instead of faulting, and a thread of ours with no name counts
//! as the title's. Toward "never read": a read in the moments between our thread's touch and the
//! page being armed again, and a read after the window. The line says how many pages could not
//! be armed (views of mapped sections, pages in another state) and how many ended in our own
//! threads, so the reader knows how much of the landing the answer is about.
//!
//! The title's bytes are never changed and no protection is left behind: a guard still on a page
//! when its sample ends is taken off.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
    VirtualProtect, VirtualQuery,
};

use crate::readprobe::Kind;

const PAGE: usize = 4096;

/// The classes of copy a landing is told by (`Shadow::census_class`).
pub(crate) const CLASSES: usize = 6;
/// The class of what a landing put without knowing the copy (`shadow::put_changed`).
pub(crate) const LEGACY: usize = 5;
pub(crate) const NAMES: [&str; CLASSES] = [
    "card gpu-only",
    "card other",
    "pc window",
    "pc big",
    "pc small",
    "put",
];

/// What a sample ended in.
const READ: usize = 0;
const WROTE: usize = 1;
const OVER: usize = 2;
const WINDOW: usize = 3;
const OURS: usize = 4;
const OUTCOMES: usize = 5;

/// The age in frames of a first read: 0, 1, 2, 3-4, 5 or more.
const AGES: usize = 5;

/// How many times a page a thread of ours touched is armed again.
const REARMS: u64 = 8;

/// Slots of the table of armed pages, and how far from its home a page may sit.
const SLOTS: usize = 1 << 15;
const PROBES: usize = 8;

/// The state of a slot is in the low bits of its page address.
const STATE: usize = 3;
const ARMED: usize = 1;
const HIT: usize = 2;
const DONE: usize = 3;

/// How long a slot that is not armed any more still answers a late guard page violation (one raised
/// before the page was let go, reaching the handler after).
const GRACE_MS: u64 = 250;

/// The census level (`VICTORY_READ_CENSUS=1`: the line of MEAS1; `=2`: also the columns of the gate table of
/// PAGES1 section 1.2, a second line).
fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_READ_CENSUS").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether landings are counted and sampled: the census, or the shadow of the lazy landing
/// (`crate::pagetrap`, which takes the census's places in the landing and arms a hard trap instead of a guard).
pub(crate) fn on() -> bool {
    level() != 0 || crate::pagetrap::on()
}

/// Whether the census itself runs (the shadow, if it is on too, has the pages).
fn census_on() -> bool {
    level() != 0 && !crate::pagetrap::on()
}

/// Whether the columns of the gate table are counted and logged (`VICTORY_READ_CENSUS=2`).
fn extended() -> bool {
    level() == 2
}

/// What is sampled, and for how long a page is watched.
pub(crate) struct Config {
    /// One piece in this many, of each class.
    pub(crate) every: u64,
    /// Pages armed of a piece picked.
    pub(crate) pages: usize,
    /// Frames a page stays armed.
    pub(crate) window: u64,
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let number = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        Config {
            every: number("VICTORY_READ_CENSUS_EVERY", 4).max(1),
            pages: number("VICTORY_READ_CENSUS_PAGES", 2).clamp(1, MAX_PAGES as u64) as usize,
            window: number("VICTORY_READ_CENSUS_FRAMES", 8).max(1),
        }
    })
}

pub(crate) const MAX_PAGES: usize = 16;

fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// What a slot says of its sample.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Meta {
    /// The bytes it stands for, in 256s.
    weight: u64,
    class: usize,
    read_only: bool,
    rearms: u64,
    /// The frame it was armed in (low 32 bits).
    frame: u64,
}

impl Meta {
    fn pack(self) -> u64 {
        (self.weight & 0xF_FFFF)
            | (self.class as u64 & 15) << 20
            | u64::from(self.read_only) << 24
            | (self.rearms & 31) << 25
            | (self.frame & 0xFFFF_FFFF) << 32
    }

    fn unpack(v: u64) -> Meta {
        Meta {
            weight: v & 0xF_FFFF,
            class: (v >> 20 & 15) as usize % CLASSES,
            read_only: v >> 24 & 1 != 0,
            rearms: v >> 25 & 31,
            frame: v >> 32,
        }
    }

    fn bytes(self) -> u64 {
        self.weight * 256
    }
}

struct Slot {
    /// The page address, and its state in the low bits (0: free).
    key: AtomicUsize,
    meta: AtomicU64,
    /// When the sample ended (ms), for the grace.
    stamp: AtomicU64,
}

static TABLE: OnceLock<Box<[Slot]>> = OnceLock::new();

fn table() -> &'static [Slot] {
    TABLE.get_or_init(|| {
        (0..SLOTS)
            .map(|_| Slot {
                key: AtomicUsize::new(0),
                meta: AtomicU64::new(0),
                stamp: AtomicU64::new(0),
            })
            .collect()
    })
}

fn home(page: usize) -> usize {
    (((page / PAGE) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % SLOTS
}

/// The slot that holds `page` in any state, if there is one.
fn find(page: usize) -> Option<&'static Slot> {
    let table = TABLE.get()?;
    let at = home(page);
    (0..PROBES)
        .map(|i| &table[(at + i) % SLOTS])
        .find(|s| (s.key.load(Ordering::Acquire) & !(PAGE - 1)) == page)
}

/// Pages armed now (a quick way out for what has nothing to look for).
static ARMED_NOW: AtomicI64 = AtomicI64::new(0);

/// Per class and outcome: the bytes the samples stand for, and how many samples.
static BYTES: [AtomicU64; CLASSES * OUTCOMES] = [const { AtomicU64::new(0) }; CLASSES * OUTCOMES];
static SAMPLES: [AtomicU64; CLASSES * OUTCOMES] = [const { AtomicU64::new(0) }; CLASSES * OUTCOMES];
/// Per class, the bytes of first reads by age.
static AGE: [AtomicU64; CLASSES * AGES] = [const { AtomicU64::new(0) }; CLASSES * AGES];
/// Per class: bytes landed (pieces put, all of them), bytes put into title memory, bytes of pieces
/// where nothing differed.
static LANDED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MERGED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNCHANGED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Per class: the bytes the samples tried to stand for, and those of pages that could not be armed.
static TRIED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNARMABLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Per class: touches of a thread of ours, and the pieces seen (for the sampling).
static OURS_TOUCHES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static SEEN: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Per class: the bytes of the samples a thread of ours touched, whatever they ended in (and those that ended in
/// our touches), and of them the bytes that ended with no read by the title (`VICTORY_READ_CENSUS=2`).
static OURS_ANY: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static OURS_NEVER: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Per class and role: the touches of our threads (`VICTORY_READ_CENSUS=2`).
static ROLE_TOUCHES: [AtomicU64; CLASSES * ROLES] = [const { AtomicU64::new(0) }; CLASSES * ROLES];
/// The landed, merged and unchanged bytes at the last line.
static LAST: [AtomicU64; 3 * CLASSES] = [const { AtomicU64::new(0) }; 3 * CLASSES];
/// Pages armed, faults the handler took, notes lost to a full ring, threads gone, table full.
static TOTALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const ARMS: usize = 0;
const FAULTS: usize = 1;
const LOST: usize = 2;
const GONE: usize = 3;
const FULL: usize = 4;

fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

fn account(m: Meta, outcome: usize) {
    add(&BYTES[m.class * OUTCOMES + outcome], m.bytes());
    add(&SAMPLES[m.class * OUTCOMES + outcome], 1);
    // (A sample a thread of ours touched, whatever it ended in: the refresh read the landing's bytes.)
    if m.rearms > 0 || outcome == OURS {
        add(&OURS_ANY[m.class], m.bytes());
        if matches!(outcome, WROTE | OVER | WINDOW) {
            add(&OURS_NEVER[m.class], m.bytes());
        }
    }
}

/// The roles of our own threads a touch is told by (the names of the threads).
const ROLES: usize = 8;
const ROLE_NAMES: [&str; ROLES] = [
    "pool",
    "landing",
    "relay",
    "lane",
    "lists and heaps",
    "dstorage",
    "other",
    "gone",
];
const ROLE_OTHER: usize = 6;
const ROLE_GONE: usize = 7;

/// The role of a thread of ours by its name.
fn role_from_name(name: &str) -> usize {
    let is = |p: &str| name.starts_with(p);
    if is("victory-wide") || is("victory-under") {
        0
    } else if is("victory-land") {
        1
    } else if is("victory-relay") {
        2
    } else if is("victory-submit")
        || is("victory-send")
        || is("victory-late-wait")
        || is("victory-aside")
    {
        3
    } else if is("victory-list")
        || is("victory-front")
        || is("victory-heap-sync")
        || is("victory-views")
    {
        4
    } else if is("dstorage") {
        5
    } else {
        ROLE_OTHER
    }
}

/// The name of a thread of the process, if it has one and is alive.
fn thread_name(tid: usize) -> Option<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
    use windows_sys::Win32::System::Threading::{
        GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: a handle opened here and closed; the name is the system's, freed as asked.
    unsafe {
        let thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid as u32);
        if thread.is_null() {
            return None;
        }
        let mut name = std::ptr::null_mut();
        let mut text = None;
        if GetThreadDescription(thread, &mut name) >= 0 && !name.is_null() {
            let len = (0..).take_while(|&i| *name.add(i) != 0).count();
            text = Some(String::from_utf16_lossy(std::slice::from_raw_parts(
                name, len,
            )));
            LocalFree(name.cast());
        }
        CloseHandle(thread);
        text
    }
}

/// The role of a thread the drain found not to be the title's.
fn role_of(kind: Kind, tid: usize) -> usize {
    match kind {
        Kind::Gone => ROLE_GONE,
        Kind::DirectStorage => 5,
        _ => thread_name(tid).map_or(ROLE_OTHER, |n| role_from_name(&n)),
    }
}

/// The protection of the page if it is one a sample may be armed on: `Some(false)` for private
/// committed read-write memory, `Some(true)` for read-only memory.
fn armable(page: usize) -> Option<bool> {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT {
        return None;
    }
    if info.Protect == PAGE_READWRITE && info.Type == MEM_PRIVATE {
        Some(false)
    } else if info.Protect == PAGE_READONLY {
        Some(true)
    } else {
        None
    }
}

fn protection(page: usize) -> u32 {
    // SAFETY: as in `armable`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: as in `armable`.
    let n = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
    if n == 0 { 0 } else { info.Protect }
}

/// Takes the guard off a page, if it is still on, leaving the protection it had.
fn restore(page: usize, read_only: bool) {
    if protection(page) & PAGE_GUARD == 0 {
        return;
    }
    let base = if read_only {
        PAGE_READONLY
    } else {
        PAGE_READWRITE
    };
    let mut old = 0;
    // SAFETY: a page of title memory; only its protection changes.
    if unsafe { VirtualProtect(page as *const _, PAGE, base, &mut old) } != 0
        && old & PAGE_GUARD == 0
    {
        // Another protection (a guard of the writes, opened since): as it was.
        let mut now = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(page as *const _, PAGE, old, &mut now) };
    }
}

/// Puts the guard on a page that has `base` protection. Whether it went on.
fn guard(page: usize, read_only: bool) -> bool {
    let want = if read_only {
        PAGE_READONLY
    } else {
        PAGE_READWRITE
    };
    let mut old = 0;
    // SAFETY: a page of title memory; only its protection changes, and only if it was as asked.
    let done = unsafe { VirtualProtect(page as *const _, PAGE, want | PAGE_GUARD, &mut old) } != 0;
    if done && old == want {
        return true;
    }
    if done {
        // Not ours to guard: as it was.
        let mut now = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(page as *const _, PAGE, old, &mut now) };
    }
    false
}

enum Armed {
    Yes,
    Already,
    Not,
    Full,
}

/// Arms `page` for the sample `meta` (its `read_only` is set here).
fn arm_page(page: usize, mut meta: Meta) -> Armed {
    let Some(read_only) = armable(page) else {
        return Armed::Not;
    };
    meta.read_only = read_only;
    let table = table();
    let at = home(page);
    let mut chosen = None;
    for i in 0..PROBES {
        let slot = &table[(at + i) % SLOTS];
        let key = slot.key.load(Ordering::Acquire);
        if key != 0 && key & !(PAGE - 1) == page {
            if key & STATE == ARMED {
                return Armed::Already;
            }
            chosen = Some((slot, key));
            break;
        }
    }
    if chosen.is_none() {
        for i in 0..PROBES {
            let slot = &table[(at + i) % SLOTS];
            let key = slot.key.load(Ordering::Acquire);
            let spent = key & STATE != ARMED
                && now_ms().saturating_sub(slot.stamp.load(Ordering::Relaxed)) > GRACE_MS;
            if key == 0 || spent {
                chosen = Some((slot, key));
                break;
            }
        }
    }
    let Some((slot, seen)) = chosen else {
        add(&TOTALS[FULL], 1);
        return Armed::Full;
    };
    slot.meta.store(meta.pack(), Ordering::Relaxed);
    slot.stamp.store(now_ms(), Ordering::Relaxed);
    // The slot first: a fault right after the protection finds it.
    if slot
        .key
        .compare_exchange(seen, page | ARMED, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        add(&TOTALS[FULL], 1);
        return Armed::Full;
    }
    ARMED_NOW.fetch_add(1, Ordering::Relaxed);
    if guard(page, read_only) {
        add(&TOTALS[ARMS], 1);
        return Armed::Yes;
    }
    end_unarmed(slot, page);
    Armed::Not
}

/// A slot whose page could not be armed is let go.
fn end_unarmed(slot: &Slot, page: usize) {
    if slot
        .key
        .compare_exchange(
            page | ARMED,
            page | DONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok()
    {
        ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
        slot.stamp.store(now_ms(), Ordering::Relaxed);
    }
}

/// Ends the sample of an armed slot: the guard comes off, the outcome is counted. Whether this
/// call was the one that ended it.
fn resolve_armed(slot: &Slot, page: usize, outcome: usize) -> bool {
    if slot
        .key
        .compare_exchange(
            page | ARMED,
            page | DONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return false;
    }
    ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
    slot.stamp.store(now_ms(), Ordering::Relaxed);
    let m = Meta::unpack(slot.meta.load(Ordering::Relaxed));
    restore(page, m.read_only);
    account(m, outcome);
    true
}

/// The first access of a thread to a page armed here (a guard page violation, given by the handler
/// of `crate::watch`): noted, and the access goes on. Whether the page was ours.
pub(crate) fn fault(at: usize, rip: usize, write: bool) -> bool {
    let page = at & !(PAGE - 1);
    let Some(slot) = find(page) else {
        return false;
    };
    let key = slot.key.load(Ordering::Acquire);
    if key & STATE == ARMED {
        if slot
            .key
            .compare_exchange(key, page | HIT, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
            slot.stamp.store(now_ms(), Ordering::Relaxed);
            note(page, rip, write, slot.meta.load(Ordering::Relaxed));
        }
        // (Or another thread ended it a moment ago: the violation was raised for our guard all the same.)
        return true;
    }
    now_ms().saturating_sub(slot.stamp.load(Ordering::Relaxed)) <= GRACE_MS
}

/// Faults noted by the handler, not yet looked at: page, instruction, thread and whether it was a
/// write (`thread << 1 | write`), the slot's meta, the frame, and the number of the note (written last).
const RING: usize = 8192;
static RING_AT: [[AtomicUsize; 6]; RING] = [const { [const { AtomicUsize::new(0) }; 6] }; RING];
static HEAD: AtomicUsize = AtomicUsize::new(0);

fn note(page: usize, rip: usize, write: bool, meta: u64) {
    add(&TOTALS[FAULTS], 1);
    let i = HEAD.fetch_add(1, Ordering::SeqCst);
    let at = &RING_AT[i % RING];
    at[0].store(page, Ordering::Relaxed);
    at[1].store(rip, Ordering::Relaxed);
    // SAFETY: a plain read of the thread block.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as usize;
    at[2].store(tid << 1 | usize::from(write), Ordering::Relaxed);
    at[3].store(meta as usize, Ordering::Relaxed);
    at[4].store(crate::frame::current() as usize, Ordering::Relaxed);
    at[5].store(i + 1, Ordering::SeqCst);
}

struct Drain {
    next: usize,
    kinds: HashMap<usize, Kind>,
    /// The role of each thread of ours that touched a sample (`VICTORY_READ_CENSUS=2`).
    roles: HashMap<usize, usize>,
    /// How many touches of the title's were logged.
    logged: u32,
}

static DRAIN: Mutex<Option<Drain>> = Mutex::new(None);

/// Looks at the faults noted since the last time, with the thread kinds as the readprobe names them.
pub(crate) fn drain() {
    drain_with(&crate::readprobe::kind_of);
}

fn age_bucket(frames: u64) -> usize {
    match frames {
        0 => 0,
        1 => 1,
        2 => 2,
        3 | 4 => 3,
        _ => 4,
    }
}

fn drain_with(classify: &dyn Fn(usize) -> Kind) {
    let head = HEAD.load(Ordering::SeqCst);
    let Ok(mut guard) = DRAIN.try_lock() else {
        return;
    };
    let state = guard.get_or_insert_with(|| Drain {
        next: 0,
        kinds: HashMap::new(),
        roles: HashMap::new(),
        logged: 0,
    });
    if state.next == head {
        return;
    }
    let from = head.saturating_sub(RING).max(state.next);
    add(&TOTALS[LOST], (from - state.next) as u64);
    let mut i = from;
    while i < head {
        let at = &RING_AT[i % RING];
        if at[5].load(Ordering::SeqCst) != i + 1 {
            // Being written: the next time.
            break;
        }
        let (page, rip, who) = (
            at[0].load(Ordering::Relaxed),
            at[1].load(Ordering::Relaxed),
            at[2].load(Ordering::Relaxed),
        );
        let (meta, frame) = (
            at[3].load(Ordering::Relaxed) as u64,
            at[4].load(Ordering::Relaxed) as u64,
        );
        let (tid, write) = (who >> 1, who & 1 != 0);
        let m = Meta::unpack(meta);
        let kind = *state.kinds.entry(tid).or_insert_with(|| classify(tid));
        match kind {
            Kind::Title => {
                restore(page, m.read_only);
                if write {
                    account(m, WROTE);
                } else {
                    account(m, READ);
                    let age = age_bucket((frame as u32).wrapping_sub(m.frame as u32) as u64);
                    add(&AGE[m.class * AGES + age], m.bytes());
                }
                if state.logged < 8 {
                    state.logged += 1;
                    tracing::info!(
                        page = format_args!("{page:#x}"),
                        write,
                        thread = tid,
                        class = NAMES[m.class],
                        instruction = %crate::readprobe::module_of(rip),
                        "the title's thread touched a landed page first (VICTORY_READ_CENSUS)"
                    );
                }
            }
            Kind::Ours | Kind::DirectStorage | Kind::Gone => {
                if kind == Kind::Gone {
                    add(&TOTALS[GONE], 1);
                }
                add(&OURS_TOUCHES[m.class], 1);
                if extended() {
                    let role = *state.roles.entry(tid).or_insert_with(|| role_of(kind, tid));
                    add(&ROLE_TOUCHES[m.class * ROLES + role], 1);
                }
                rearm(page, m);
            }
        }
        i += 1;
    }
    state.next = i;
}

/// A thread of ours touched the page: the sample goes on, unless it has been through this too often
/// or the page is not as it was.
fn rearm(page: usize, m: Meta) {
    let Some(slot) = find(page) else {
        return;
    };
    if slot.key.load(Ordering::Acquire) != page | HIT {
        return;
    }
    if m.rearms >= REARMS || armable(page) != Some(m.read_only) {
        if slot
            .key
            .compare_exchange(page | HIT, page | DONE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            restore(page, m.read_only);
            account(m, OURS);
        }
        return;
    }
    slot.meta.store(
        Meta {
            rearms: m.rearms + 1,
            ..m
        }
        .pack(),
        Ordering::Relaxed,
    );
    if slot
        .key
        .compare_exchange(
            page | HIT,
            page | ARMED,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return;
    }
    ARMED_NOW.fetch_add(1, Ordering::Relaxed);
    if !guard(page, m.read_only) {
        end_unarmed(slot, page);
        account(m, OURS);
    }
}

/// Ends the samples of the pages of `[at, at + len)` that nobody touched: what shaders write there
/// next is about to be put.
pub(crate) fn before_range(at: usize, len: usize) {
    crate::pagetrap::before_range(at, len);
    end_range(at, len);
}

fn end_range(at: usize, len: usize) {
    if ARMED_NOW.load(Ordering::Relaxed) <= 0 || len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, (at + len - 1) / PAGE);
    if last - first > 2048 {
        for slot in table() {
            let key = slot.key.load(Ordering::Relaxed);
            let page = key & !(PAGE - 1);
            if key & STATE == ARMED && page / PAGE >= first && page / PAGE <= last {
                resolve_armed(slot, page, OVER);
            }
        }
        return;
    }
    for p in first..=last {
        if let Some(slot) = find(p * PAGE) {
            resolve_armed(slot, p * PAGE, OVER);
        }
    }
}

/// [`before_range`] of the ranges `parts` (offsets) of the piece at `title`.
pub(crate) fn before(title: usize, parts: &[(usize, usize)]) {
    crate::pagetrap::before(title, parts);
    if ARMED_NOW.load(Ordering::Relaxed) <= 0 {
        return;
    }
    for &(a, b) in parts {
        end_range(title + a, b.saturating_sub(a));
    }
}

/// Ends the samples older than `window` frames.
fn sweep(frame: u64, window: u64) {
    if ARMED_NOW.load(Ordering::Relaxed) <= 0 {
        return;
    }
    for slot in table() {
        let key = slot.key.load(Ordering::Relaxed);
        if key & STATE != ARMED {
            continue;
        }
        let m = Meta::unpack(slot.meta.load(Ordering::Relaxed));
        if u64::from((frame as u32).wrapping_sub(m.frame as u32)) >= window {
            resolve_armed(slot, key & !(PAGE - 1), WINDOW);
        }
    }
}

/// The pages of `parts` (offsets from `title`) to arm: up to `k`, spread over all of them, none
/// twice.
pub(crate) fn pick_pages(
    title: usize,
    parts: &[(usize, usize)],
    k: usize,
    seed: u64,
) -> ([usize; MAX_PAGES], usize) {
    let pages_of = |&(a, b): &(usize, usize)| {
        if b > a {
            (title + b - 1) / PAGE - (title + a) / PAGE + 1
        } else {
            0
        }
    };
    let total: usize = parts.iter().map(pages_of).sum();
    let mut out = [0usize; MAX_PAGES];
    if total == 0 {
        return (out, 0);
    }
    let n = k.min(MAX_PAGES).min(total);
    let stride = total / n;
    let base = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33) as usize % total;
    for (j, slot) in out.iter_mut().enumerate().take(n) {
        let mut index = (base + j * stride) % total;
        for part in parts {
            let pages = pages_of(part);
            if index < pages {
                *slot = ((title + part.0) / PAGE + index) * PAGE;
                break;
            }
            index -= pages;
        }
    }
    (out, n)
}

/// A piece was landed: `parts` (offsets from `title`) of copy class `class`, `put` bytes of them
/// new to title memory. Counted, and sampled.
pub(crate) fn landed(class: usize, title: usize, parts: &[(usize, usize)], put: u64) {
    if crate::pagetrap::on() {
        crate::pagetrap::landed(class, title, parts, put);
        return;
    }
    if !census_on() {
        return;
    }
    landed_with(config(), class, title, parts, put, crate::frame::current());
}

fn landed_with(
    cfg: &Config,
    class: usize,
    title: usize,
    parts: &[(usize, usize)],
    put: u64,
    frame: u64,
) {
    let class = class.min(CLASSES - 1);
    let total: u64 = parts.iter().map(|&(a, b)| b.saturating_sub(a) as u64).sum();
    if total == 0 {
        return;
    }
    add(&LANDED[class], total);
    if put == 0 {
        // Nothing differed: no read could need this landing.
        add(&UNCHANGED[class], total);
        return;
    }
    add(&MERGED[class], put);
    let seq = SEEN[class].fetch_add(1, Ordering::Relaxed);
    if seq % cfg.every == 0 {
        let (pages, n) = pick_pages(
            title,
            parts,
            cfg.pages,
            seq.wrapping_add(class as u64 * 7919),
        );
        let weight = (total / n.max(1) as u64 / 256).clamp(1, 0xF_FFFF);
        let meta = Meta {
            weight,
            class,
            read_only: false,
            rearms: 0,
            frame,
        };
        for &page in &pages[..n] {
            add(&TRIED[class], weight * 256);
            match arm_page(page, meta) {
                Armed::Yes | Armed::Already => {}
                Armed::Not | Armed::Full => add(&UNARMABLE[class], weight * 256),
            }
        }
    }
    static SWEPT: AtomicU64 = AtomicU64::new(u64::MAX);
    if SWEPT.swap(frame, Ordering::Relaxed) != frame {
        sweep(frame, cfg.window);
        drain();
    }
}

/// What one class of copy came to.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Row {
    merged: u64,
    bytes: [u64; OUTCOMES],
    age: [u64; AGES],
}

/// What the samples of a class say, as fractions of the bytes they ended in (not counting the pages
/// our own threads kept touching): read first, written first, overwritten untouched, window out
/// untouched; and the share never read (a write first is not a read), and the share never touched
/// (a write first counts as a use).
#[derive(Debug, PartialEq)]
struct Shares {
    read: f64,
    wrote: f64,
    over: f64,
    window: f64,
    never_read: f64,
    never_touched: f64,
}

fn shares(row: &Row) -> Option<Shares> {
    let b = &row.bytes;
    let ended = (b[READ] + b[WROTE] + b[OVER] + b[WINDOW]) as f64;
    if ended == 0.0 {
        return None;
    }
    let f = |n: u64| n as f64 / ended;
    Some(Shares {
        read: f(b[READ]),
        wrote: f(b[WROTE]),
        over: f(b[OVER]),
        window: f(b[WINDOW]),
        never_read: f(b[WROTE] + b[OVER] + b[WINDOW]),
        never_touched: f(b[OVER] + b[WINDOW]),
    })
}

/// The share of what landings put that the title never read (and never touched), over the classes
/// that have samples, each by the bytes it put; with the share of bytes those classes make.
fn gate(rows: &[Row]) -> Option<(f64, f64, f64)> {
    let all: u64 = rows.iter().map(|r| r.merged).sum();
    let (mut weight, mut read, mut touched) = (0u64, 0.0, 0.0);
    for row in rows {
        if let Some(s) = shares(row) {
            weight += row.merged;
            read += s.never_read * row.merged as f64;
            touched += s.never_touched * row.merged as f64;
        }
    }
    (weight > 0).then(|| {
        (
            read / weight as f64,
            touched / weight as f64,
            weight as f64 / all as f64,
        )
    })
}

fn row_of(class: usize) -> Row {
    let mut row = Row {
        merged: MERGED[class].load(Ordering::Relaxed),
        ..Row::default()
    };
    for (o, b) in row.bytes.iter_mut().enumerate() {
        *b = BYTES[class * OUTCOMES + o].load(Ordering::Relaxed);
    }
    for (a, b) in row.age.iter_mut().enumerate() {
        *b = AGE[class * AGES + a].load(Ordering::Relaxed);
    }
    row
}

/// For the frame-rate line: what landings put and how much of it the title read, since the start.
pub(crate) fn log(frames: f64) {
    if crate::pagetrap::on() {
        crate::pagetrap::log(frames);
        return;
    }
    if !census_on() {
        return;
    }
    drain();
    let cfg = config();
    let frames = frames.max(1.0);
    let mb = |n: u64| n as f64 / (1 << 20) as f64 / frames;
    let pct = |x: f64| (x * 100.0).round();
    let mut rows = Vec::new();
    let mut put_now = [0f64; CLASSES];
    let mut text = String::new();
    for (c, name) in NAMES.iter().enumerate() {
        let row = row_of(c);
        rows.push(row);
        let landed = LANDED[c].load(Ordering::Relaxed);
        let unchanged = UNCHANGED[c].load(Ordering::Relaxed);
        let since =
            |slot: usize, now: u64| now.saturating_sub(LAST[slot].swap(now, Ordering::Relaxed));
        let (landed_now, merged_now, unchanged_now) = (
            since(c, landed),
            since(CLASSES + c, row.merged),
            since(2 * CLASSES + c, unchanged),
        );
        put_now[c] = mb(merged_now);
        if landed == 0 {
            continue;
        }
        let tried = TRIED[c].load(Ordering::Relaxed);
        let unarmable = UNARMABLE[c].load(Ordering::Relaxed);
        let ours = OURS_TOUCHES[c].load(Ordering::Relaxed);
        let ended = |o: usize| SAMPLES[c * OUTCOMES + o].load(Ordering::Relaxed);
        let within =
            |n: usize| pct(row.age[..n].iter().sum::<u64>() as f64 / row.bytes[READ].max(1) as f64);
        text += &format!(
            "; {name}: {:.1} MB a frame landed ({:.1} put, {:.1} with nothing new)",
            mb(landed_now),
            mb(merged_now),
            mb(unchanged_now)
        );
        match shares(&row) {
            Some(s) => {
                text += &format!(
                    ", {} samples ended: read {}% (within 1 frame {}%, within 2 {}%), written first {}%, overwritten untouched {}%, window out untouched {}%, never read {}%",
                    (0..4).map(ended).sum::<u64>(),
                    pct(s.read),
                    within(2),
                    within(3),
                    pct(s.wrote),
                    pct(s.over),
                    pct(s.window),
                    pct(s.never_read)
                );
            }
            None => text += ", no sample ended yet",
        }
        text += &format!(
            "; {} touches of our own threads, {}% of the bytes tried not armable",
            ours,
            if tried > 0 {
                pct(unarmable as f64 / tried as f64)
            } else {
                0.0
            }
        );
    }
    let verdict = match gate(&rows) {
        Some((read, touched, covered)) => format!(
            "of what landings put into title memory the title never read {:.0}% (never touched {:.0}%), by the classes sampled, which put {:.0}% of the bytes; option C goes at 90% and stops under 60%",
            read * 100.0,
            touched * 100.0,
            covered * 100.0
        ),
        None => "no sample has ended yet".to_owned(),
    };
    let t = |i: usize| TOTALS[i].load(Ordering::Relaxed);
    tracing::info!(
        "read census (VICTORY_READ_CENSUS=1, one piece in {} of each class, {} pages of it, {} frames; results unchanged, a guarded page costs a fault): {verdict}{text}. Pages armed {}, handler faults {}, notes lost {}, threads gone {}, table full {}",
        cfg.every,
        cfg.pages,
        cfg.window,
        t(ARMS),
        t(FAULTS),
        t(LOST),
        t(GONE),
        t(FULL)
    );
    let extra: Vec<Extra> = (0..CLASSES).map(extra_of).collect();
    if extended() {
        tracing::info!(
            "read census gate table (VICTORY_READ_CENSUS=2, the table of PAGES1 section 1.2; never read 90% or more, ours touched 10% or less, written first 20% or less, not armable 20% or less, reads within 1 frame 20% or less open a class for S1 and S2; ours touched up to 50% needs S3): {}",
            gate_table(&rows, &extra, &put_now)
        );
    }
    window_line(rows, extra, &put_now);
}

/// Seconds of one window of the census ([`window_line`]).
const WINDOW_SECONDS: f64 = 60.0;

/// The counters at the start of the window the next [`window_line`] closes.
struct Mark {
    at: std::time::Instant,
    rows: Vec<Row>,
    extra: Vec<Extra>,
}

static MARK: Mutex<Option<Mark>> = Mutex::new(None);

/// What a class came to between two readings of its counters (a counter never goes down: a reset reads as nothing).
fn row_since(now: &Row, then: &Row) -> Row {
    let mut row = Row {
        merged: now.merged.saturating_sub(then.merged),
        ..Row::default()
    };
    for (o, b) in row.bytes.iter_mut().enumerate() {
        *b = now.bytes[o].saturating_sub(then.bytes[o]);
    }
    for (a, b) in row.age.iter_mut().enumerate() {
        *b = now.age[a].saturating_sub(then.age[a]);
    }
    row
}

/// As [`row_since`], for the extra columns of the gate table.
fn extra_since(now: &Extra, then: &Extra) -> Extra {
    let mut extra = Extra {
        ours_any: now.ours_any.saturating_sub(then.ours_any),
        ours_never: now.ours_never.saturating_sub(then.ours_never),
        tried: now.tried.saturating_sub(then.tried),
        unarmable: now.unarmable.saturating_sub(then.unarmable),
        roles: [0; ROLES],
    };
    for (r, n) in extra.roles.iter_mut().enumerate() {
        *n = now.roles[r].saturating_sub(then.roles[r]);
    }
    extra
}

/// The verdict of [`log`] over the given rows, without the classes' text.
fn verdict_of(rows: &[Row]) -> String {
    match gate(rows) {
        Some((read, touched, covered)) => format!(
            "of what landings put into title memory in the window the title never read {:.0}% (never touched {:.0}%), by the classes sampled, which put {:.0}% of the bytes; option C goes at 90% and stops under 60%",
            read * 100.0,
            touched * 100.0,
            covered * 100.0
        ),
        None => "no sample ended in the window".to_owned(),
    }
}

/// Once a minute: the census of the last minute alone. The shares of [`log`] are over everything since the start
/// (the cell, the load, the dayroom), so the line that the gate reads from t = 350 s is mixed with the first
/// minutes; this one is not, and the reader (`optc-read.py`) takes the windows after the steady state begins.
/// With `VICTORY_READ_CENSUS=2` the gate table of the window follows.
fn window_line(rows: Vec<Row>, extra: Vec<Extra>, put_now: &[f64]) {
    let now = std::time::Instant::now();
    let mut mark = MARK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(then) = mark.as_ref() else {
        *mark = Some(Mark {
            at: now,
            rows,
            extra,
        });
        return;
    };
    let seconds = now.duration_since(then.at).as_secs_f64();
    if seconds < WINDOW_SECONDS {
        return;
    }
    let win_rows: Vec<Row> = rows
        .iter()
        .zip(&then.rows)
        .map(|(a, b)| row_since(a, b))
        .collect();
    let win_extra: Vec<Extra> = extra
        .iter()
        .zip(&then.extra)
        .map(|(a, b)| extra_since(a, b))
        .collect();
    *mark = Some(Mark {
        at: now,
        rows,
        extra,
    });
    drop(mark);
    tracing::info!(
        "read census window (VICTORY_READ_CENSUS, the last {seconds:.0} s alone, not since the start): {}",
        verdict_of(&win_rows)
    );
    if extended() {
        tracing::info!(
            "read census gate table window (the last {seconds:.0} s alone; the same columns as the gate table; MB a frame are of the last 5 s): {}",
            gate_table(&win_rows, &win_extra, put_now)
        );
    }
}

/// What the columns of the gate table need beyond a class's row (`VICTORY_READ_CENSUS=2`).
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Extra {
    /// Bytes of the samples a thread of ours touched, whatever they ended in; of them those with no read.
    ours_any: u64,
    ours_never: u64,
    /// Bytes the samples tried to stand for, and of pages that could not be armed.
    tried: u64,
    unarmable: u64,
    /// Touches of our threads by role.
    roles: [u64; ROLES],
}

fn extra_of(class: usize) -> Extra {
    let mut extra = Extra {
        ours_any: OURS_ANY[class].load(Ordering::Relaxed),
        ours_never: OURS_NEVER[class].load(Ordering::Relaxed),
        tried: TRIED[class].load(Ordering::Relaxed),
        unarmable: UNARMABLE[class].load(Ordering::Relaxed),
        roles: [0; ROLES],
    };
    for (r, n) in extra.roles.iter_mut().enumerate() {
        *n = ROLE_TOUCHES[class * ROLES + r].load(Ordering::Relaxed);
    }
    extra
}

/// What the numbers of a class say about opening it to a lazy landing (PAGES1 section 1.2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gate {
    /// Open for S1 and S2.
    Open,
    /// Never read, but our own threads read the pages: S3 (the siblings take the bytes on the card) or nothing.
    NeedsS3,
    /// The title writes the pages the GPU wrote: a merge under its writes, not a read.
    OwnLook,
    /// Too much cannot be armed: the census is blind there.
    Blind,
    /// The title reads soon after the landing.
    Hot,
    /// Read too often, or our own threads read it too often.
    Closed,
    /// Between the gates.
    Between,
}

impl Gate {
    fn text(self) -> &'static str {
        match self {
            Gate::Open => "OPEN for S1/S2",
            Gate::NeedsS3 => "needs S3 (ours touched 10-50%)",
            Gate::OwnLook => "own look (written first above 20%)",
            Gate::Blind => "BLIND (not armable above 40%)",
            Gate::Hot => "hot (reads within 1 frame above 20%)",
            Gate::Closed => "closed (read, or ours touched above 50%)",
            Gate::Between => "between the gates, not open",
        }
    }
}

/// The numbers of a class as fractions.
#[derive(Clone, Copy, Debug)]
struct Numbers {
    never_read: f64,
    ours: f64,
    wrote: f64,
    not_armable: f64,
    within1: f64,
}

fn classify(n: &Numbers) -> Gate {
    if n.not_armable > 0.40 {
        Gate::Blind
    } else if n.never_read < 0.60 || n.ours > 0.50 {
        Gate::Closed
    } else if n.wrote > 0.20 {
        Gate::OwnLook
    } else if n.within1 > 0.20 {
        Gate::Hot
    } else if n.never_read >= 0.90 && n.not_armable <= 0.20 {
        if n.ours <= 0.10 {
            Gate::Open
        } else {
            Gate::NeedsS3
        }
    } else {
        Gate::Between
    }
}

/// The numbers of one class from its row and extras; None while no sample has ended.
fn numbers_of(row: &Row, extra: &Extra) -> Option<Numbers> {
    let ended_all: u64 = row.bytes.iter().sum();
    if ended_all == 0 {
        return None;
    }
    let s = shares(row);
    let share = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 / of as f64 };
    Some(Numbers {
        // (No sample that ended in a read, a write, a landing or the window: nothing to say about the title.)
        never_read: s.as_ref().map_or(0.0, |s| s.never_read),
        ours: share(extra.ours_any, ended_all),
        wrote: s.as_ref().map_or(0.0, |s| s.wrote),
        not_armable: share(extra.unarmable, extra.tried),
        within1: share(row.age[..2].iter().sum::<u64>(), row.bytes[READ]),
    })
}

/// The gate table of PAGES1 as text: per class its numbers and what they say, and the share of the bytes put
/// that the classes that pass carry. `put_now`: MB a frame each class put since the last line.
fn gate_table(rows: &[Row], extra: &[Extra], put_now: &[f64]) -> String {
    let all: u64 = rows.iter().map(|r| r.merged).sum();
    let share_of_put = |class: usize| {
        if all == 0 {
            0.0
        } else {
            rows[class].merged as f64 / all as f64
        }
    };
    let mut text = String::new();
    let (mut open, mut needs, mut open_names, mut needs_names) = (0.0, 0.0, Vec::new(), Vec::new());
    for (c, name) in NAMES.iter().enumerate() {
        let (row, ex) = (&rows[c], &extra[c]);
        if row.merged == 0 {
            continue;
        }
        let Some(n) = numbers_of(row, ex) else {
            text += &format!(
                "; {name}: carries {:.1} MB a frame ({:.0}% of the bytes put), no sample ended yet",
                put_now[c],
                share_of_put(c) * 100.0
            );
            continue;
        };
        let gate = classify(&n);
        match gate {
            Gate::Open => {
                open += share_of_put(c);
                open_names.push(*name);
            }
            Gate::NeedsS3 => {
                needs += share_of_put(c);
                needs_names.push(*name);
            }
            _ => {}
        }
        let ended_never = row.bytes[WROTE] + row.bytes[OVER] + row.bytes[WINDOW];
        let of_never = if ended_never == 0 {
            0.0
        } else {
            ex.ours_never as f64 / ended_never as f64
        };
        let who: Vec<String> = ROLE_NAMES
            .iter()
            .zip(ex.roles)
            .filter(|&(_, n)| n > 0)
            .map(|(r, n)| format!("{r} {n}"))
            .collect();
        text += &format!(
            "; {name}: carries {:.1} MB a frame ({:.0}% of the bytes put), never read {:.0}%, ours touched {:.0}% of the samples ({:.0}% of the never read; touches by who: {}), written first {:.0}%, not armable {:.0}%, reads within 1 frame {:.0}% -> {}",
            put_now[c],
            share_of_put(c) * 100.0,
            n.never_read * 100.0,
            n.ours * 100.0,
            of_never * 100.0,
            if who.is_empty() {
                "none".to_owned()
            } else {
                who.join(", ")
            },
            n.wrote * 100.0,
            n.not_armable * 100.0,
            n.within1 * 100.0,
            gate.text()
        );
    }
    text += &format!(
        "; classes open for S1/S2 [{}] carry {:.0}% of the bytes put (S1 pays from about 35%); classes that need S3 [{}] carry {:.0}%",
        open_names.join(", "),
        open * 100.0,
        needs_names.join(", "),
        needs * 100.0
    );
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    };

    /// The tests share the table, the counters and the process's handler.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    const EVERY_PIECE: Config = Config {
        every: 1,
        pages: 1,
        window: 8,
    };

    fn memory(pages: usize) -> usize {
        crate::watch::install();
        // SAFETY: memory of ours, released by the tests.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        at
    }

    fn release(at: usize) {
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A clean slate: nothing armed, nothing counted.
    fn reset() {
        if let Some(table) = TABLE.get() {
            for slot in table {
                let key = slot.key.load(Ordering::SeqCst);
                if key & STATE == ARMED {
                    restore(
                        key & !(PAGE - 1),
                        Meta::unpack(slot.meta.load(Ordering::SeqCst)).read_only,
                    );
                }
                slot.key.store(0, Ordering::SeqCst);
            }
        }
        ARMED_NOW.store(0, Ordering::SeqCst);
        for counter in BYTES
            .iter()
            .chain(&SAMPLES)
            .chain(&AGE)
            .chain(&LANDED)
            .chain(&MERGED)
        {
            counter.store(0, Ordering::SeqCst);
        }
        for counter in UNCHANGED
            .iter()
            .chain(&TRIED)
            .chain(&UNARMABLE)
            .chain(&OURS_TOUCHES)
            .chain(&OURS_ANY)
            .chain(&OURS_NEVER)
            .chain(&ROLE_TOUCHES)
            .chain(&SEEN)
        {
            counter.store(0, Ordering::SeqCst);
        }
        for counter in &TOTALS {
            counter.store(0, Ordering::SeqCst);
        }
        let head = HEAD.load(Ordering::SeqCst);
        let mut drain = DRAIN.lock().unwrap_or_else(|e| e.into_inner());
        *drain = Some(Drain {
            next: head,
            kinds: HashMap::new(),
            roles: HashMap::new(),
            logged: 99,
        });
    }

    fn title(_: usize) -> Kind {
        Kind::Title
    }

    /// The pages of `[at, at + n pages)` that are guarded now.
    fn guarded(at: usize, n: usize) -> Vec<usize> {
        (0..n)
            .map(|i| at + i * PAGE)
            .filter(|&p| protection(p) & PAGE_GUARD != 0)
            .collect()
    }

    fn bytes_of(class: usize, outcome: usize) -> u64 {
        BYTES[class * OUTCOMES + outcome].load(Ordering::SeqCst)
    }

    /// A landed page of a class is guarded; the title's read of it goes through, once, with what was
    /// there; it is counted as a read with its age and the protection is as before.
    #[test]
    fn a_title_read_of_a_landed_page_is_counted_and_goes_on() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(4);
        // SAFETY: inside the allocation.
        unsafe { ((at + 2 * PAGE + 9) as *mut u8).write(0x5a) };
        landed_with(
            &EVERY_PIECE,
            0,
            at,
            &[(0, 4 * PAGE)],
            4 * PAGE as u64,
            crate::frame::current(),
        );
        let armed = guarded(at, 4);
        assert_eq!(armed.len(), 1, "one page of the piece");
        assert_eq!(bytes_of(0, READ), 0);
        let page = armed[0];
        let read = std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { ((page + 9) as *const u8).read_volatile() }
        })
        .join()
        .unwrap();
        assert_eq!(
            read,
            if page == at + 2 * PAGE { 0x5a } else { 0 },
            "the read goes on and sees the bytes"
        );
        drain_with(&title);
        // The one page stands for the whole piece.
        assert_eq!(bytes_of(0, READ), 4 * PAGE as u64);
        assert_eq!(SAMPLES[READ].load(Ordering::SeqCst), 1);
        assert_eq!(
            AGE[0].load(Ordering::SeqCst),
            4 * PAGE as u64,
            "age 0 frames: nothing swept since"
        );
        assert!(guarded(at, 4).is_empty(), "no guard is left");
        assert_eq!(protection(page), PAGE_READWRITE);
        assert_eq!(ARMED_NOW.load(Ordering::SeqCst), 0);
        reset();
        release(at);
    }

    /// A write that comes first stands (the title's bytes are in), and is counted apart from a read.
    #[test]
    fn a_title_write_first_stands_and_is_counted_apart() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        landed_with(&EVERY_PIECE, 1, at, &[(0, PAGE)], PAGE as u64, 0);
        assert_eq!(guarded(at, 1).len(), 1);
        std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { ((at + 40) as *mut u8).write_volatile(7) };
        })
        .join()
        .unwrap();
        drain_with(&title);
        // SAFETY: inside the allocation.
        assert_eq!(unsafe { *((at + 40) as *const u8) }, 7);
        assert_eq!((bytes_of(1, WROTE), bytes_of(1, READ)), (PAGE as u64, 0));
        reset();
        release(at);
    }

    /// The next landing of the same pages ends an untouched sample as "overwritten before a read",
    /// and takes the guard off before it writes.
    #[test]
    fn the_next_landing_ends_an_untouched_sample_and_lets_the_page_go() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(2);
        landed_with(&EVERY_PIECE, 0, at, &[(0, 2 * PAGE)], 2 * PAGE as u64, 0);
        let page = guarded(at, 2)[0];
        // A landing of another page leaves it alone.
        let other = if page == at { at + PAGE } else { at };
        before_range(other, PAGE);
        assert_eq!(guarded(at, 2), vec![page]);
        before(at, &[(0, 2 * PAGE)]);
        assert!(guarded(at, 2).is_empty());
        assert_eq!(bytes_of(0, OVER), 2 * PAGE as u64);
        assert_eq!(ARMED_NOW.load(Ordering::SeqCst), 0);
        // A violation raised just before and handled just after still goes on.
        assert!(fault(page + 3, 0, false));
        drain_with(&title);
        assert_eq!(
            bytes_of(0, READ),
            0,
            "and is not counted as a read of a page that was let go"
        );
        reset();
        release(at);
    }

    /// A sample no thread touches within the window ends untouched, once the frames have gone by.
    #[test]
    fn a_sample_nobody_touches_ends_when_the_window_is_over() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        landed_with(&EVERY_PIECE, 3, at, &[(0, PAGE)], PAGE as u64, 10);
        sweep(17, 8);
        assert_eq!(guarded(at, 1).len(), 1, "seven frames: still watched");
        sweep(18, 8);
        assert!(guarded(at, 1).is_empty());
        assert_eq!(bytes_of(3, WINDOW), PAGE as u64);
        reset();
        release(at);
    }

    /// A thread of ours that touches the page does not end the sample: it is armed again and the
    /// title's read after it is the one counted.
    #[test]
    fn a_touch_of_ours_arms_the_page_again_and_the_titles_read_after_it_counts() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        landed_with(&EVERY_PIECE, 0, at, &[(0, PAGE)], PAGE as u64, 0);
        let ours_tid = std::thread::spawn(move || {
            // SAFETY: inside the allocation; a plain read of the thread block.
            unsafe {
                (at as *const u8).read_volatile();
                windows_sys::Win32::System::Threading::GetCurrentThreadId() as usize
            }
        })
        .join()
        .unwrap();
        let classify = move |tid: usize| {
            if tid == ours_tid {
                Kind::Ours
            } else {
                Kind::Title
            }
        };
        drain_with(&classify);
        assert_eq!(OURS_TOUCHES[0].load(Ordering::SeqCst), 1);
        assert_eq!(guarded(at, 1).len(), 1, "armed again");
        assert_eq!(
            bytes_of(0, READ) + bytes_of(0, OURS),
            0,
            "nothing ended yet"
        );
        std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { (at as *const u8).read_volatile() }
        })
        .join()
        .unwrap();
        drain_with(&classify);
        assert_eq!(bytes_of(0, READ), PAGE as u64);
        reset();
        release(at);
    }

    /// A page that is not private read-write or read-only memory is left
    /// as it is and counted as not armable; a read-only page is guarded without losing its protection.
    #[test]
    fn only_pages_that_can_take_a_guard_without_a_change_are_armed() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(3);
        let mut old = 0;
        // SAFETY: inside the allocation.
        unsafe {
            VirtualProtect(at as *const _, PAGE, PAGE_NOACCESS, &mut old);
            VirtualProtect((at + PAGE) as *const _, PAGE, PAGE_READONLY, &mut old);
        }
        landed_with(&EVERY_PIECE, 2, at, &[(0, PAGE)], PAGE as u64, 0);
        assert_eq!(protection(at), PAGE_NOACCESS, "left alone");
        assert_eq!(UNARMABLE[2].load(Ordering::SeqCst), PAGE as u64);
        landed_with(&EVERY_PIECE, 2, at + PAGE, &[(0, PAGE)], PAGE as u64, 0);
        assert_eq!(protection(at + PAGE), PAGE_READONLY | PAGE_GUARD);
        let read = std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { ((at + PAGE) as *const u8).read_volatile() }
        })
        .join()
        .unwrap();
        assert_eq!(read, 0);
        drain_with(&title);
        assert_eq!(protection(at + PAGE), PAGE_READONLY, "as it was");
        assert_eq!(bytes_of(2, READ), PAGE as u64);
        // A plain private page is armed.
        landed_with(&EVERY_PIECE, 2, at + 2 * PAGE, &[(0, PAGE)], PAGE as u64, 0);
        assert_eq!(guarded(at + 2 * PAGE, 1).len(), 1);
        reset();
        release(at);
    }

    /// Pieces of a class are sampled one in `every`, and a piece with nothing new is counted and
    /// never sampled.
    #[test]
    fn one_piece_in_n_of_a_class_is_sampled_and_unchanged_pieces_are_not() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(8);
        let cfg = Config {
            every: 4,
            pages: 1,
            window: 8,
        };
        for i in 0..8 {
            landed_with(&cfg, 0, at + i * PAGE, &[(0, PAGE)], PAGE as u64, 0);
        }
        assert_eq!(guarded(at, 8).len(), 2, "pieces 0 and 4");
        landed_with(&cfg, 0, at + 3 * PAGE, &[(0, PAGE)], 0, 0);
        assert_eq!(UNCHANGED[0].load(Ordering::SeqCst), PAGE as u64);
        assert_eq!(guarded(at, 8).len(), 2);
        assert_eq!(LANDED[0].load(Ordering::SeqCst), 9 * PAGE as u64);
        assert_eq!(MERGED[0].load(Ordering::SeqCst), 8 * PAGE as u64);
        reset();
        release(at);
    }

    /// The pages picked lie in the parts, are distinct, and are spread.
    #[test]
    fn the_pages_picked_are_in_the_parts_distinct_and_spread() {
        let title = 10 * PAGE + 100;
        let parts = [(0, 3 * PAGE), (8 * PAGE, 9 * PAGE)];
        for seed in 0..40 {
            let (pages, n) = pick_pages(title, &parts, 4, seed);
            assert_eq!(n, 4);
            let picked = &pages[..n];
            for (i, &p) in picked.iter().enumerate() {
                assert_eq!(p % PAGE, 0);
                let inside = parts
                    .iter()
                    .any(|&(a, b)| p + PAGE > title + a && p < title + b);
                assert!(inside, "{p:#x} outside the parts (seed {seed})");
                assert!(!picked[..i].contains(&p), "twice (seed {seed})");
            }
        }
        assert_eq!(pick_pages(title, &[(5, 5)], 2, 0).1, 0);
        let (_, n) = pick_pages(title, &[(0, 10)], 8, 1);
        assert_eq!(n, 1, "never more pages than the piece has");
    }

    /// The shares, and the gate over classes weighted by what they put into title memory.
    #[test]
    fn the_share_never_read_is_weighted_by_the_bytes_each_class_put() {
        let mut a = Row {
            merged: 900,
            ..Row::default()
        };
        a.bytes[READ] = 100;
        a.bytes[WROTE] = 100;
        a.bytes[OVER] = 600;
        a.bytes[WINDOW] = 200;
        a.bytes[OURS] = 5000;
        let mut b = Row {
            merged: 100,
            ..Row::default()
        };
        b.bytes[READ] = 500;
        b.bytes[OVER] = 500;
        let s = shares(&a).unwrap();
        assert_eq!(
            (s.read, s.wrote, s.never_read, s.never_touched),
            (0.1, 0.1, 0.9, 0.8)
        );
        assert_eq!(shares(&Row::default()), None);
        let (read, touched, covered) = gate(&[
            a,
            b,
            Row {
                merged: 1000,
                ..Row::default()
            },
        ])
        .unwrap();
        assert!((read - (0.9 * 900.0 + 0.5 * 100.0) / 1000.0).abs() < 1e-9);
        assert!((touched - (0.8 * 900.0 + 0.5 * 100.0) / 1000.0).abs() < 1e-9);
        assert!(
            (covered - 0.5).abs() < 1e-9,
            "a class with no sample is left out"
        );
        assert_eq!(
            gate(&[Row {
                merged: 5,
                ..Row::default()
            }]),
            None
        );
    }

    #[test]
    fn ages_are_bucketed() {
        assert_eq!(
            (0..8).map(age_bucket).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 3, 4, 4, 4]
        );
        let m = Meta {
            weight: 0xF_FFFF,
            class: 5,
            read_only: true,
            rearms: 31,
            frame: 0xDEAD_BEEF,
        };
        assert_eq!(Meta::unpack(m.pack()), m);
    }

    /// A page a thread of ours touched is "ours touched" whatever it ends in, and "ours touched with no read" when
    /// the next landing ends it; one the title read after our touch is ours touched too, but not of the never read.
    #[test]
    fn a_page_our_threads_touched_is_counted_as_ours_touched_whatever_it_ends_in() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(2);
        let cfg = Config {
            every: 1,
            pages: 1,
            window: 8,
        };
        landed_with(&cfg, 0, at, &[(0, PAGE)], PAGE as u64, 0);
        landed_with(&cfg, 0, at + PAGE, &[(0, PAGE)], PAGE as u64, 0);
        let ours_tid = std::thread::spawn(move || {
            // SAFETY: inside the allocation; a plain read of the thread block.
            unsafe {
                (at as *const u8).read_volatile();
                ((at + PAGE) as *const u8).read_volatile();
                windows_sys::Win32::System::Threading::GetCurrentThreadId() as usize
            }
        })
        .join()
        .unwrap();
        let classify = move |tid: usize| {
            if tid == ours_tid {
                Kind::Ours
            } else {
                Kind::Title
            }
        };
        drain_with(&classify);
        assert_eq!(guarded(at, 2).len(), 2, "both armed again");
        assert_eq!(OURS_ANY[0].load(Ordering::SeqCst), 0, "not ended yet");
        // The first page: the title reads it. The second: the next landing comes first.
        std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { (at as *const u8).read_volatile() }
        })
        .join()
        .unwrap();
        drain_with(&classify);
        before(at + PAGE, &[(0, PAGE)]);
        assert_eq!(bytes_of(0, READ), PAGE as u64);
        assert_eq!(bytes_of(0, OVER), PAGE as u64);
        assert_eq!(OURS_ANY[0].load(Ordering::SeqCst), 2 * PAGE as u64);
        assert_eq!(
            OURS_NEVER[0].load(Ordering::SeqCst),
            PAGE as u64,
            "only the one nobody read"
        );
        reset();
        release(at);
    }

    #[test]
    fn our_threads_are_told_apart_by_their_names() {
        let roles = |n: &str| ROLE_NAMES[role_from_name(n)];
        assert_eq!(roles("victory-wide-3"), "pool");
        assert_eq!(roles("victory-land-tail"), "landing");
        assert_eq!(roles("victory-relay"), "relay");
        assert_eq!(roles("victory-submit"), "lane");
        assert_eq!(roles("victory-heap-sync"), "lists and heaps");
        assert_eq!(roles("victory-list"), "lists and heaps");
        assert_eq!(roles("dstorage worker"), "dstorage");
        assert_eq!(roles("victory-tick"), "other");
        assert_eq!(role_of(Kind::Gone, 1), ROLE_GONE);
        assert_eq!(role_of(Kind::DirectStorage, 1), 5);
    }

    fn numbers(never_read: f64, ours: f64, wrote: f64, not_armable: f64, within1: f64) -> Numbers {
        Numbers {
            never_read,
            ours,
            wrote,
            not_armable,
            within1,
        }
    }

    /// The thresholds of the table of PAGES1 section 1.2, one at a time.
    #[test]
    fn the_gate_table_opens_a_class_only_when_every_number_passes() {
        assert_eq!(classify(&numbers(0.95, 0.05, 0.1, 0.1, 0.1)), Gate::Open);
        assert_eq!(classify(&numbers(0.95, 0.30, 0.1, 0.1, 0.1)), Gate::NeedsS3);
        assert_eq!(classify(&numbers(0.95, 0.60, 0.1, 0.1, 0.1)), Gate::Closed);
        assert_eq!(classify(&numbers(0.55, 0.0, 0.0, 0.0, 0.0)), Gate::Closed);
        assert_eq!(classify(&numbers(0.75, 0.0, 0.0, 0.0, 0.0)), Gate::Between);
        assert_eq!(classify(&numbers(0.95, 0.0, 0.3, 0.0, 0.0)), Gate::OwnLook);
        assert_eq!(classify(&numbers(0.95, 0.0, 0.0, 0.5, 0.0)), Gate::Blind);
        assert_eq!(
            classify(&numbers(0.95, 0.0, 0.0, 0.3, 0.0)),
            Gate::Between,
            "a census that cannot arm a fifth of the class does not open it"
        );
        assert_eq!(classify(&numbers(0.95, 0.0, 0.0, 0.0, 0.3)), Gate::Hot);
    }

    /// The numbers of a class from its row and extras, and the line that tells the classes that pass and the bytes they
    /// carry.
    #[test]
    fn the_gate_table_says_which_classes_open_and_what_share_of_the_bytes_they_carry() {
        let mut open = Row {
            merged: 600,
            ..Row::default()
        };
        open.bytes[READ] = 50;
        open.bytes[OVER] = 900;
        open.bytes[WINDOW] = 50;
        open.age[3] = 50;
        let mut hot = Row {
            merged: 400,
            ..Row::default()
        };
        hot.bytes[READ] = 300;
        hot.bytes[OVER] = 700;
        hot.age[0] = 300;
        let mut rows = vec![Row::default(); CLASSES];
        rows[0] = open;
        rows[1] = hot;
        let mut extra = vec![Extra::default(); CLASSES];
        extra[0] = Extra {
            ours_any: 40,
            ours_never: 40,
            tried: 1000,
            unarmable: 100,
            roles: [0, 0, 3, 0, 0, 0, 1, 0],
        };
        extra[1].tried = 1000;
        let n = numbers_of(&rows[0], &extra[0]).unwrap();
        assert!((n.never_read - 0.95).abs() < 1e-9);
        assert!((n.ours - 0.04).abs() < 1e-9);
        assert!((n.not_armable - 0.1).abs() < 1e-9);
        assert_eq!(n.within1, 0.0);
        assert_eq!(classify(&n), Gate::Open);
        assert_eq!(
            numbers_of(&Row::default(), &Extra::default()).map(|_| ()),
            None
        );
        let mut put = [0.0; CLASSES];
        put[0] = 6.0;
        put[1] = 4.0;
        let text = gate_table(&rows, &extra, &put);
        assert!(
            text.contains("card gpu-only: carries 6.0 MB a frame (60% of the bytes put)"),
            "{text}"
        );
        assert!(text.contains("relay 3, other 1"), "{text}");
        assert!(text.contains("OPEN for S1/S2"), "{text}");
        assert!(
            text.contains("hot (reads within 1 frame above 20%)"),
            "{text}"
        );
        assert!(
            text.contains("classes open for S1/S2 [card gpu-only] carry 60%"),
            "{text}"
        );
    }

    /// A window is what the counters gained since the last mark: the early samples (the cell, the load) leave it, and
    /// a counter that went down reads as nothing.
    #[test]
    fn a_window_holds_only_what_the_counters_gained_since_its_mark() {
        let mut then = Row {
            merged: 1000,
            ..Row::default()
        };
        then.bytes[READ] = 900;
        then.bytes[OVER] = 100;
        then.age[0] = 900;
        let mut now = then;
        now.merged = 1600;
        now.bytes[OVER] += 600;
        // The cumulative share is mixed with the first samples (900 of 1,600 read); the window's is not (all 600 never read).
        assert!((shares(&now).unwrap().never_read - 0.4375).abs() < 1e-9);
        let win = row_since(&now, &then);
        assert_eq!(win.merged, 600);
        assert_eq!(win.bytes[READ], 0);
        assert_eq!(win.bytes[OVER], 600);
        assert!((shares(&win).unwrap().never_read - 1.0).abs() < 1e-9);
        assert_eq!(row_since(&then, &now).merged, 0);
        assert_eq!(row_since(&then, &now).bytes[OVER], 0);
        let mut more = Extra::default();
        more.roles[2] = 5;
        more.tried = 40;
        let mut less = Extra::default();
        less.roles[2] = 2;
        less.tried = 50;
        let got = extra_since(&more, &less);
        assert_eq!((got.roles[2], got.tried), (3, 0));
        let mut rows = vec![Row::default(); CLASSES];
        rows[0] = win;
        let text = verdict_of(&rows);
        assert!(text.contains("never read 100%"), "{text}");
        assert!(
            verdict_of(&vec![Row::default(); CLASSES]).contains("no sample ended in the window")
        );
    }
}

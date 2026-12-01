//! S1-SHADOW of option C, the GPU-owned pages (`VICTORY_GPUPAGES=shadow`, a measurement, off by default).
//!
//! PAGES1 (the design): a lazy landing leaves what shaders wrote on the card and traps the title's pages over it; the
//! first access of any thread raises the trap and the bytes are fetched then. This module is that trap, with the
//! landing left EAGER, so the title always has the right bytes and nothing it sees can change: after a landing puts a
//! piece into title memory, a few of its pages are made `PAGE_NOACCESS` (a hard trap, not `PAGE_GUARD`: a guard is
//! consumed by the first access, and a second thread that reads the page right after passes with no fault and reads
//! what a lazy landing has not yet written, for as long as the first thread's fetch and merge take). The first access
//! of any thread raises an access violation that the handler of `crate::watch` gives to [`fault`] before anything
//! else, which makes the page readable, compares it with what the landing wrote, notes the fault, and lets the access
//! go on. A thread that comes to the page while another is in that is held until it is done (the lazy landing's wait),
//! and counted ([`RACES`]): under `PAGE_GUARD` each of them would have read stale bytes.
//!
//! What it measures, per class of copy (`Shadow::census_class`), as the census does (one landed piece in
//! `VICTORY_GPUPAGES_EVERY`, `VICTORY_GPUPAGES_PAGES` pages of it, the sample ends at the title's first access, the
//! next landing of the page, or after `VICTORY_GPUPAGES_FRAMES` frames):
//! - the verifier: what a lazy landing would have returned (the page as the landing wrote it, sixteen sums of 256
//!   bytes taken when the page was trapped) against what title memory holds at the trap. A line that differs is a
//!   would-be stale read: something changed the page without going through the trap, and the lazy landing would have
//!   served the old bytes or merged over the change. The stop rule of PAGES1 is any of them in a class;
//! - what ends a sample besides the title: our own threads (they read title memory: a refresh), our readers that land
//!   first (`host::read`, `owed::land_range`), the kernel hooks (`kernel_will_read`, `kernel_will_write`), remaps, and
//!   a trap lost to the guards of `crate::watch`, which set a whole 64 KiB block's protection and so undo a page's;
//! - the cost of a fault in the handler, on title threads and on ours, per frame.
//!
//! Does not change what the title or the card see: the eager landing runs as before, the trap is taken off at the
//! first access (the handler returns and the access runs on the page as it was), and a trap still on when its sample
//! ends is taken off. The kernel does not raise the handler for its own access to a `NOACCESS` page, which fails: the
//! hooks of the runtime (`kernel_will_read`, `kernel_will_write`) take the trap off beforehand, and a missed one shows
//! as a failed call of the title (`ERROR_NOACCESS`), which is the hole `kernel_will_read` closes. Do not combine with
//! `VICTORY_READ_CENSUS`, `VICTORY_READ_PROBE`, `VICTORY_LAND_LAZY`, `VICTORY_LAND_OWN` (the census gives way to this).

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, VirtualProtect, VirtualQuery,
};

use crate::readcensus::{CLASSES, MAX_PAGES, NAMES};
use crate::readprobe::Kind;

const PAGE: usize = 4096;
/// A page is summed in this many lines.
const LINES: usize = 16;
const LINE: usize = PAGE / LINES;

/// Slots of the table of trapped pages, and how far from its home a page may sit.
const SLOTS: usize = 1 << 14;
const PROBES: usize = 8;

/// The state of a slot is in the low bits of its page address: armed (the trap is on), held (one thread is in the
/// handler or in the end of the sample, the others wait), done.
const STATE: usize = 3;
const ARMED: usize = 1;
const HIT: usize = 2;
const DONE: usize = 3;

/// How long a slot that is done still answers a late violation (raised before the page was let go, handled after).
const GRACE_MS: u64 = 250;
/// How long a thread waits for the one in the handler before it lets the page go itself.
const PATIENCE_MS: u64 = 50;
/// How many times a page a thread of ours touched is trapped again.
const REARMS: u64 = 8;

/// What a sample ended in.
const READ: usize = 0;
const WROTE: usize = 1;
const OVER: usize = 2;
const WINDOW: usize = 3;
const OURS: usize = 4;
const READER: usize = 5;
const KERNEL: usize = 6;
const REMAP: usize = 7;
const LOST: usize = 8;
const OUTCOMES: usize = 9;
const OUTCOME_NAMES: [&str; OUTCOMES] = [
    "title read",
    "title wrote first",
    "overwritten untouched",
    "window out untouched",
    "our thread touched",
    "our reader landed first",
    "kernel hook",
    "remap",
    "trap lost",
];

/// Why a range of title memory is about to be read or written by something that does not fault into the handler, or
/// that lands first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cause {
    /// One of our readers (`host::read`, the refreshes).
    Reader,
    /// The kernel is about to read title memory for the title (`kernel_will_read`).
    KernelRead,
    /// The kernel is about to write title memory for the title (`kernel_will_write`).
    KernelWrite,
    /// A remap, an unmap or a free of the pages.
    Remap,
}

impl Cause {
    fn outcome(self) -> usize {
        match self {
            Cause::Reader => READER,
            Cause::KernelRead | Cause::KernelWrite => KERNEL,
            Cause::Remap => REMAP,
        }
    }
}

/// Whether the shadow runs (`VICTORY_GPUPAGES=shadow`, or `VICTORY_GPUPAGES_SHADOW=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let by_name = std::env::var("VICTORY_GPUPAGES")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("shadow"));
        let flag = std::env::var_os("VICTORY_GPUPAGES_SHADOW").is_some_and(|v| v == "1");
        // The audit of COWN2 rides on the shadow's traps.
        by_name || flag || crate::cown::on()
    })
}

/// What is sampled, and for how long a page is watched.
pub(crate) struct Config {
    /// One piece in this many, of each class.
    pub(crate) every: u64,
    /// Pages trapped of a piece picked.
    pub(crate) pages: usize,
    /// Frames a page stays trapped.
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
            every: number("VICTORY_GPUPAGES_EVERY", 4).max(1),
            pages: number("VICTORY_GPUPAGES_PAGES", 2).clamp(1, MAX_PAGES as u64) as usize,
            window: number("VICTORY_GPUPAGES_FRAMES", 8).max(1),
        }
    })
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// What a slot says of its sample.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Meta {
    /// The bytes it stands for, in 256s.
    weight: u64,
    class: usize,
    /// Trapped by `PAGE_GUARD` (the old way, for the tests), not `PAGE_NOACCESS`.
    guard: bool,
    rearms: u64,
    /// The frame it was trapped in (low 32 bits).
    frame: u64,
}

impl Meta {
    fn pack(self) -> u64 {
        (self.weight & 0xF_FFFF)
            | (self.class as u64 & 15) << 20
            | u64::from(self.guard) << 24
            | (self.rearms & 31) << 25
            | (self.frame & 0xFFFF_FFFF) << 32
    }

    fn unpack(v: u64) -> Meta {
        Meta {
            weight: v & 0xF_FFFF,
            class: (v >> 20 & 15) as usize % CLASSES,
            guard: v >> 24 & 1 != 0,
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
    /// The sums of the page's lines as the landing wrote it.
    sums: [AtomicU32; LINES],
}

static TABLE: OnceLock<Box<[Slot]>> = OnceLock::new();

fn table() -> &'static [Slot] {
    TABLE.get_or_init(|| {
        (0..SLOTS)
            .map(|_| Slot {
                key: AtomicUsize::new(0),
                meta: AtomicU64::new(0),
                stamp: AtomicU64::new(0),
                sums: [const { AtomicU32::new(0) }; LINES],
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

/// Pages trapped now (a quick way out for what has nothing to look for).
static ARMED_NOW: AtomicI64 = AtomicI64::new(0);

/// Per class and outcome: the bytes the samples stand for, and how many samples.
static BYTES: [AtomicU64; CLASSES * OUTCOMES] = [const { AtomicU64::new(0) }; CLASSES * OUTCOMES];
static SAMPLES: [AtomicU64; CLASSES * OUTCOMES] = [const { AtomicU64::new(0) }; CLASSES * OUTCOMES];
/// Per class: bytes landed, put into title memory, with nothing new; the bytes the samples tried to stand for and those
/// of pages that could not be trapped; the pieces seen (for the sampling).
static LANDED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MERGED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNCHANGED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static TRIED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNARMABLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static SEEN: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Per class, the verifier: title traps whose page was as the landing wrote it, those whose page was not (the
/// would-be stale reads, with the bytes they stand for), samples that ended with no trap and a page that is not as the
/// landing wrote it ("silent"), traps lost whose page had changed, and threads that came to a page while another was in
/// the handler.
static VERIFIED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static STALE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static STALE_BYTES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static SILENT: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static LOST_CHANGED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RACES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// The cost of a trap in the handler: nanoseconds and number on title threads, on ours; of all threads the longest
/// and the number by length (under 20 us, 100 us, 500 us, 2 ms, more).
static COST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const TITLE_NS: usize = 0;
const TITLE_N: usize = 1;
const OURS_NS: usize = 2;
const OURS_N: usize = 3;
const MAX_NS: usize = 4;
const WAIT_NS: usize = 5;
static LENGTHS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The landed, merged and unchanged bytes and the cost at the last line.
static LAST: [AtomicU64; 3 * CLASSES + 6] = [const { AtomicU64::new(0) }; 3 * CLASSES + 6];
/// Pages trapped, traps the handler took, notes lost to a full ring, threads gone, table full, threads that let a page go
/// after their patience, pages found still trapped with no sample.
static TOTALS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const ARMS: usize = 0;
const FAULTS: usize = 1;
const NOTES_LOST: usize = 2;
const GONE: usize = 3;
const FULL: usize = 4;
const TAKEOVERS: usize = 5;
const STRAYS: usize = 6;

fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

fn account(m: Meta, outcome: usize) {
    add(&BYTES[m.class * OUTCOMES + outcome], m.bytes());
    add(&SAMPLES[m.class * OUTCOMES + outcome], 1);
}

fn query(page: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// Whether the page is private committed read-write memory: the only kind a trap is put on (a page of a view has other
/// addresses, a read-only page is a write guard of `crate::watch`).
fn armable(page: usize) -> bool {
    query(page).is_some_and(|i| {
        i.State == MEM_COMMIT && i.Protect == PAGE_READWRITE && i.Type == MEM_PRIVATE
    })
}

fn protection(page: usize) -> u32 {
    query(page).map_or(0, |i| i.Protect)
}

/// Sets the protection of a page; what it was.
fn protect(page: usize, to: u32) -> Option<u32> {
    let mut old = 0;
    // SAFETY: a page of title memory; only its protection changes.
    (unsafe { VirtualProtect(page as *const _, PAGE, to, &mut old) } != 0).then_some(old)
}

/// The page is read-write again; if it was something else than what a trap or the first step of letting it go leaves
/// it as (a guard of `crate::watch` set meanwhile), that is put back.
fn lift_rw(page: usize) {
    if let Some(old) = protect(page, PAGE_READWRITE)
        && !matches!(old, PAGE_READONLY | PAGE_READWRITE | PAGE_NOACCESS)
    {
        protect(page, old);
    }
}

/// The sums of the sixteen lines of the page, which must be readable.
fn sums_of(page: usize) -> [u32; LINES] {
    let mut out = [0u32; LINES];
    for (i, sum) in out.iter_mut().enumerate() {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ i as u64;
        for j in 0..LINE / 8 {
            // SAFETY: the caller's: a readable page of title memory, aligned to 8; it may be written meanwhile (a
            // sum that is not what the page held is what the verifier is there to see).
            let w = unsafe { ((page + i * LINE + j * 8) as *const u64).read_volatile() };
            h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 29;
        }
        *sum = (h >> 32) as u32 ^ h as u32;
    }
    out
}

/// How many lines differ, and the first.
fn differing(slot: &Slot, now: &[u32; LINES]) -> (u8, u8) {
    let (mut n, mut first) = (0u8, 0u8);
    for (i, &sum) in now.iter().enumerate() {
        if slot.sums[i].load(Ordering::Relaxed) != sum {
            if n == 0 {
                first = i as u8;
            }
            n += 1;
        }
    }
    (n, first)
}

/// What a verification found: whether the page was our trap, and how the page compares with what the landing wrote.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Landed {
    ours: bool,
    diff: u8,
    first: u8,
}

/// The step of the lazy landing, here a look: makes the trapped page readable (not writable: a writer waits in the
/// handler for the end), and compares it with the sums taken when it was trapped. A page that is not our trap any more
/// (the guards of `crate::watch` set the protection of its whole block meanwhile) is left as it is and compared if it
/// can be read.
fn verify(slot: &Slot, page: usize, hard: bool) -> Landed {
    verify_at(slot, page, hard, true)
}

/// [`verify`], and for the byte audit of `crate::cown` whether this is the title's first access (`fault`) or the end of a
/// sample that nothing touched.
fn verify_at(slot: &Slot, page: usize, hard: bool, fault: bool) -> Landed {
    let (ours, readable) = if hard {
        match protect(page, PAGE_READONLY) {
            Some(PAGE_NOACCESS) => (true, true),
            Some(old) => {
                protect(page, old);
                (false, matches!(old, PAGE_READWRITE | PAGE_READONLY))
            }
            None => (false, false),
        }
    } else {
        let p = protection(page);
        let ours = p & !PAGE_GUARD == PAGE_READWRITE;
        if ours && p & PAGE_GUARD != 0 {
            protect(page, PAGE_READWRITE);
        }
        (ours, ours)
    };
    if !readable {
        return Landed {
            ours,
            ..Landed::default()
        };
    }
    if ours {
        crate::cown::on_verify(page, fault);
    }
    let (diff, first) = differing(slot, &sums_of(page));
    Landed { ours, diff, first }
}

enum Armed {
    Yes,
    Already,
    Not,
    Full,
}

/// Puts the trap on `page` (a landing just wrote it): the sums of what is there first, then the protection.
fn arm_page(page: usize, meta: Meta) -> Armed {
    if !armable(page) {
        return Armed::Not;
    }
    let table = table();
    let at = home(page);
    let mut chosen = None;
    for i in 0..PROBES {
        let slot = &table[(at + i) % SLOTS];
        let key = slot.key.load(Ordering::Acquire);
        if key != 0 && key & !(PAGE - 1) == page {
            if key & STATE != DONE {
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
            let spent = key & STATE == DONE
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
    // The slot first, and held (a thread that comes to it waits): its meta and sums are written before it is armed,
    // and a fault right after the protection finds it armed.
    if slot
        .key
        .compare_exchange(seen, page | HIT, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        add(&TOTALS[FULL], 1);
        return Armed::Full;
    }
    slot.meta.store(meta.pack(), Ordering::Relaxed);
    slot.stamp.store(now_ms(), Ordering::Relaxed);
    let sums = sums_of(page);
    for (s, v) in slot.sums.iter().zip(sums) {
        s.store(v, Ordering::Relaxed);
    }
    ARMED_NOW.fetch_add(1, Ordering::Relaxed);
    crate::cown::on_arm(page);
    slot.key.store(page | ARMED, Ordering::Release);
    let done = if meta.guard {
        protect(page, PAGE_READWRITE | PAGE_GUARD) == Some(PAGE_READWRITE)
    } else {
        match protect(page, PAGE_NOACCESS) {
            Some(PAGE_READWRITE) => true,
            Some(old) => {
                // Not ours to trap: as it was.
                protect(page, old);
                false
            }
            None => false,
        }
    };
    if !done {
        end_unarmed(slot, page);
        return Armed::Not;
    }
    // Another thread ended the sample between the slot and the protection (its look found the page not trapped yet):
    // the trap it did not see is taken off here.
    if slot.key.load(Ordering::Acquire) != page | ARMED {
        if meta.guard {
            if protection(page) & PAGE_GUARD != 0 {
                protect(page, PAGE_READWRITE);
            }
        } else if protection(page) == PAGE_NOACCESS {
            lift_rw(page);
        }
        return Armed::Yes;
    }
    add(&TOTALS[ARMS], 1);
    Armed::Yes
}

/// A slot whose page could not be trapped is let go.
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
        crate::cown::on_unarmed(page);
    }
}

/// Ends the sample of an armed slot with no access to it: the trap comes off, the page is compared, the outcome
/// is counted. Whether this call was the one that ended it.
fn resolve_armed(slot: &Slot, page: usize, outcome: usize) -> bool {
    if slot
        .key
        .compare_exchange(
            page | ARMED,
            page | HIT,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return false;
    }
    ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
    let m = Meta::unpack(slot.meta.load(Ordering::Relaxed));
    let got = verify_at(slot, page, !m.guard, false);
    if got.ours {
        lift_rw(page);
    }
    crate::cown::on_retire(page);
    slot.stamp.store(now_ms(), Ordering::Relaxed);
    slot.key.store(page | DONE, Ordering::Release);
    if !got.ours {
        account(m, LOST);
        if got.diff != 0 {
            add(&LOST_CHANGED[m.class], 1);
        }
        return true;
    }
    account(m, outcome);
    if got.diff != 0 && matches!(outcome, OVER | WINDOW) {
        // A page nobody trapped changed: a writer the trap does not see.
        add(&SILENT[m.class], 1);
    }
    true
}

/// A lazy landing for the tests of the hole of `PAGE_GUARD`: what runs between the claim of a trapped page and the
/// release of the threads that wait for it. In the game it is [`verify`].
#[cfg(test)]
type TestLander = std::sync::Arc<dyn Fn(&Slot, usize, bool) -> Landed + Send + Sync>;

#[cfg(test)]
static TEST_LANDER: Mutex<Option<TestLander>> = Mutex::new(None);

type Lander<'a> = &'a dyn Fn(&Slot, usize, bool) -> Landed;

/// An access violation (a hard trap) at `at`, given by the handler of `crate::watch` before anything else: noted, and
/// the access goes on. Whether the page was ours.
pub(crate) fn fault(at: usize, rip: usize, write: bool) -> bool {
    #[cfg(test)]
    {
        let lander = TEST_LANDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(lander) = lander {
            return fault_with(at, rip, write, false, &*lander);
        }
    }
    fault_with(at, rip, write, false, &verify)
}

/// A guard page violation at `at` (the old trap: only the tests arm one). Whether the page was ours.
pub(crate) fn fault_guard(at: usize, rip: usize, write: bool) -> bool {
    #[cfg(test)]
    {
        let lander = TEST_LANDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(lander) = lander {
            return fault_with(at, rip, write, true, &*lander);
        }
    }
    fault_with(at, rip, write, true, &verify)
}

fn fault_with(at: usize, rip: usize, write: bool, guard: bool, lander: Lander<'_>) -> bool {
    let page = at & !(PAGE - 1);
    let Some(slot) = find(page) else {
        return false;
    };
    let began = Instant::now();
    let mut raced = false;
    let mut spins = 0u32;
    loop {
        let key = slot.key.load(Ordering::Acquire);
        if key & !(PAGE - 1) != page {
            return false;
        }
        match key & STATE {
            ARMED => {
                if slot
                    .key
                    .compare_exchange(key, page | HIT, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
                crate::cown::on_pull_begin(page);
                let word = slot.meta.load(Ordering::Relaxed);
                let m = Meta::unpack(word);
                // What the lazy landing does while the others wait: here it compares.
                let got = lander(slot, page, !guard);
                if got.ours {
                    lift_rw(page);
                }
                crate::cown::on_pull_end(page);
                let cost = began.elapsed();
                slot.stamp.store(now_ms(), Ordering::Relaxed);
                if got.ours {
                    note(page, rip, write, word, got, cost);
                } else {
                    account(m, LOST);
                    if got.diff != 0 {
                        add(&LOST_CHANGED[m.class], 1);
                    }
                }
                slot.key.store(page | DONE, Ordering::Release);
                return got.ours;
            }
            HIT => {
                if !raced {
                    raced = true;
                    add(
                        &RACES[Meta::unpack(slot.meta.load(Ordering::Relaxed)).class],
                        1,
                    );
                }
                if began.elapsed() >= Duration::from_millis(PATIENCE_MS) {
                    // The thread in the handler does not come back: this one lets the page go.
                    lift_rw(page);
                    add(&TOTALS[TAKEOVERS], 1);
                    return true;
                }
                spins += 1;
                if spins < 200 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            _ => {
                if raced {
                    add(&COST[WAIT_NS], began.elapsed().as_nanos() as u64);
                }
                return late(slot, page, write);
            }
        }
    }
}

/// A violation at a page whose sample is done: raised before the page was let go and handled after, if the page is
/// as an access to it needs.
fn late(slot: &Slot, page: usize, write: bool) -> bool {
    if now_ms().saturating_sub(slot.stamp.load(Ordering::Relaxed)) > GRACE_MS {
        return false;
    }
    match protection(page) {
        PAGE_READWRITE => true,
        PAGE_READONLY => !write,
        PAGE_NOACCESS => {
            // A trap with no sample behind it would hold every access for good.
            lift_rw(page);
            add(&TOTALS[STRAYS], 1);
            true
        }
        _ => false,
    }
}

/// Faults noted by the handler, not yet looked at: page, instruction, thread and whether it was a write
/// (`thread << 1 | write`), the slot's meta, the frame, the verdict (lines that differ, the first, microseconds in the
/// handler), and the number of the note (written last).
const RING: usize = 4096;
const WORDS: usize = 7;
static RING_AT: [[AtomicUsize; WORDS]; RING] =
    [const { [const { AtomicUsize::new(0) }; WORDS] }; RING];
static HEAD: AtomicUsize = AtomicUsize::new(0);

fn note(page: usize, rip: usize, write: bool, meta: u64, got: Landed, cost: Duration) {
    add(&TOTALS[FAULTS], 1);
    let ns = cost.as_nanos() as u64;
    COST[MAX_NS].fetch_max(ns, Ordering::Relaxed);
    let us = ns / 1000;
    let bucket = match us {
        0..20 => 0,
        20..100 => 1,
        100..500 => 2,
        500..2000 => 3,
        _ => 4,
    };
    add(&LENGTHS[bucket], 1);
    let i = HEAD.fetch_add(1, Ordering::SeqCst);
    let at = &RING_AT[i % RING];
    at[0].store(page, Ordering::Relaxed);
    at[1].store(rip, Ordering::Relaxed);
    // SAFETY: a plain read of the thread block.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as usize;
    at[2].store(tid << 1 | usize::from(write), Ordering::Relaxed);
    at[3].store(meta as usize, Ordering::Relaxed);
    at[4].store(crate::frame::current() as usize, Ordering::Relaxed);
    let verdict =
        got.diff as usize | (got.first as usize) << 8 | (us.min(0xFFFF_FFFF) as usize) << 16;
    at[5].store(verdict, Ordering::Relaxed);
    at[6].store(i + 1, Ordering::SeqCst);
}

struct Drain {
    next: usize,
    kinds: HashMap<usize, Kind>,
    /// How many would-be stale reads were logged.
    logged: u32,
}

static DRAIN: Mutex<Option<Drain>> = Mutex::new(None);

/// Looks at the faults noted since the last time, with the thread kinds as the readprobe names them.
pub(crate) fn drain() {
    drain_with(&crate::readprobe::kind_of);
}

fn drain_with(classify: &dyn Fn(usize) -> Kind) {
    let head = HEAD.load(Ordering::SeqCst);
    let Ok(mut guard) = DRAIN.try_lock() else {
        return;
    };
    let state = guard.get_or_insert_with(|| Drain {
        next: 0,
        kinds: HashMap::new(),
        logged: 0,
    });
    if state.next == head {
        return;
    }
    let from = head.saturating_sub(RING).max(state.next);
    add(&TOTALS[NOTES_LOST], (from - state.next) as u64);
    let mut i = from;
    while i < head {
        let at = &RING_AT[i % RING];
        if at[6].load(Ordering::SeqCst) != i + 1 {
            // Being written: the next time.
            break;
        }
        let (page, rip, who) = (
            at[0].load(Ordering::Relaxed),
            at[1].load(Ordering::Relaxed),
            at[2].load(Ordering::Relaxed),
        );
        let (meta, frame, verdict) = (
            at[3].load(Ordering::Relaxed) as u64,
            at[4].load(Ordering::Relaxed) as u64,
            at[5].load(Ordering::Relaxed),
        );
        let (tid, write) = (who >> 1, who & 1 != 0);
        let (diff, first, us) = (
            (verdict & 0xFF) as u8,
            (verdict >> 8 & 0xFF) as usize,
            (verdict >> 16) as u64,
        );
        let m = Meta::unpack(meta);
        let kind = *state.kinds.entry(tid).or_insert_with(|| classify(tid));
        match kind {
            Kind::Title => {
                add(&COST[TITLE_NS], us * 1000);
                add(&COST[TITLE_N], 1);
                account(m, if write { WROTE } else { READ });
                if diff == 0 {
                    add(&VERIFIED[m.class], 1);
                } else {
                    add(&STALE[m.class], 1);
                    add(&STALE_BYTES[m.class], m.bytes());
                    if state.logged < 8 {
                        state.logged += 1;
                        tracing::warn!(
                            page = format_args!("{page:#x}"),
                            write,
                            thread = tid,
                            class = NAMES[m.class],
                            lines = diff,
                            first_line_at = first * LINE,
                            frames_since_landed = (frame as u32).wrapping_sub(m.frame as u32),
                            instruction = %crate::readprobe::module_of(rip),
                            "S1-SHADOW: a would-be stale read: the page is not as the landing wrote it and nothing went through the trap (VICTORY_GPUPAGES=shadow): STOP this class"
                        );
                    }
                }
            }
            Kind::Ours | Kind::DirectStorage | Kind::Gone => {
                if kind == Kind::Gone {
                    add(&TOTALS[GONE], 1);
                }
                add(&COST[OURS_NS], us * 1000);
                add(&COST[OURS_N], 1);
                rearm(page, m);
            }
        }
        i += 1;
    }
    state.next = i;
}

/// A thread of ours touched the page: the sample goes on, unless it has been through this too often or the page is not
/// as it was.
fn rearm(page: usize, m: Meta) {
    if m.rearms >= REARMS {
        account(m, OURS);
        return;
    }
    let next = Meta {
        rearms: m.rearms + 1,
        ..m
    };
    match arm_page(page, next) {
        Armed::Yes | Armed::Already => {}
        Armed::Not | Armed::Full => account(m, OURS),
    }
}

/// Ends the samples of the pages of `[at, at + len)` that nobody touched, as `outcome` says.
fn end_range(at: usize, len: usize, outcome: usize) {
    if ARMED_NOW.load(Ordering::Relaxed) <= 0 || len == 0 {
        return;
    }
    // (The length is the title's, a send or a write that may be as long as a size times a count saturated: no overflow.)
    let (first, last) = (at / PAGE, at.saturating_add(len - 1) / PAGE);
    if last - first > 2048 {
        for slot in table() {
            let key = slot.key.load(Ordering::Relaxed);
            let page = key & !(PAGE - 1);
            if key & STATE == ARMED && page / PAGE >= first && page / PAGE <= last {
                resolve_armed(slot, page, outcome);
            }
        }
        return;
    }
    for p in first..=last {
        if let Some(slot) = find(p * PAGE) {
            resolve_armed(slot, p * PAGE, outcome);
        }
    }
}

/// What shaders write over `[at, at + len)` next is about to be put: the samples nobody touched end.
pub(crate) fn before_range(at: usize, len: usize) {
    end_range(at, len, OVER);
}

/// [`before_range`] of the ranges `parts` (offsets) of the piece at `title`.
pub(crate) fn before(title: usize, parts: &[(usize, usize)]) {
    if ARMED_NOW.load(Ordering::Relaxed) <= 0 {
        return;
    }
    for &(a, b) in parts {
        end_range(title + a, b.saturating_sub(a), OVER);
    }
}

/// Something that does not fault into the handler, or that lands first, is about to read or write `[at, at + len)`:
/// the traps over it come off (the lazy landing lands the range here).
pub(crate) fn release(at: usize, len: usize, cause: Cause) {
    end_range(at, len, cause.outcome());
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

/// A piece was landed (eagerly, as before): `parts` (offsets from `title`) of copy class `class`, `put` bytes of
/// them new to title memory. Counted, and sampled.
pub(crate) fn landed(class: usize, title: usize, parts: &[(usize, usize)], put: u64) {
    if !on() {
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
        let (pages, n) = crate::readcensus::pick_pages(
            title,
            parts,
            cfg.pages,
            seq.wrapping_add(class as u64 * 7919),
        );
        let weight = (total / n.max(1) as u64 / 256).clamp(1, 0xF_FFFF);
        let meta = Meta {
            weight,
            class,
            guard: false,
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

/// What the line says of one class.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Row {
    bytes: [u64; OUTCOMES],
    samples: [u64; OUTCOMES],
}

fn row_of(class: usize) -> Row {
    let mut row = Row::default();
    for o in 0..OUTCOMES {
        row.bytes[o] = BYTES[class * OUTCOMES + o].load(Ordering::Relaxed);
        row.samples[o] = SAMPLES[class * OUTCOMES + o].load(Ordering::Relaxed);
    }
    row
}

/// The share of each outcome in the bytes the samples of a class ended in.
fn shares(row: &Row) -> Option<[f64; OUTCOMES]> {
    let all: u64 = row.bytes.iter().sum();
    (all > 0).then(|| {
        let mut out = [0.0; OUTCOMES];
        for (o, share) in out.iter_mut().enumerate() {
            *share = row.bytes[o] as f64 / all as f64;
        }
        out
    })
}

/// For the frame-rate line: what the landings put, what became of the traps, what the verifier found, and what the
/// traps cost, per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    drain();
    let cfg = config();
    let frames = frames.max(1.0);
    let mb = |n: u64| n as f64 / (1 << 20) as f64 / frames;
    let pct = |x: f64| (x * 100.0).round();
    let since = |slot: usize, now: u64| now.saturating_sub(LAST[slot].swap(now, Ordering::Relaxed));
    let mut text = String::new();
    let (mut stale_all, mut verified_all, mut races_all) = (0u64, 0u64, 0u64);
    for (c, name) in NAMES.iter().enumerate() {
        let row = row_of(c);
        let landed = LANDED[c].load(Ordering::Relaxed);
        let (landed_now, merged_now, unchanged_now) = (
            since(c, landed),
            since(CLASSES + c, MERGED[c].load(Ordering::Relaxed)),
            since(2 * CLASSES + c, UNCHANGED[c].load(Ordering::Relaxed)),
        );
        let (stale, verified, races) = (
            STALE[c].load(Ordering::Relaxed),
            VERIFIED[c].load(Ordering::Relaxed),
            RACES[c].load(Ordering::Relaxed),
        );
        stale_all += stale;
        verified_all += verified;
        races_all += races;
        if landed == 0 {
            continue;
        }
        text += &format!(
            "; {name}: {:.1} MB a frame landed ({:.1} put, {:.1} with nothing new)",
            mb(landed_now),
            mb(merged_now),
            mb(unchanged_now)
        );
        match shares(&row) {
            Some(s) => {
                let ended: u64 = row.samples.iter().sum();
                text += &format!(", {ended} samples ended:");
                for (o, share) in s.iter().enumerate() {
                    if *share > 0.0 {
                        text += &format!(" {} {}%,", OUTCOME_NAMES[o], pct(*share));
                    }
                }
            }
            None => text += ", no sample ended yet",
        }
        let (tried, unarmable) = (
            TRIED[c].load(Ordering::Relaxed),
            UNARMABLE[c].load(Ordering::Relaxed),
        );
        text += &format!(
            " verifier: {verified} title traps as the landing wrote them, WOULD-BE STALE {stale} ({:.1} MB), silent changes {}, trap lost with the page changed {}, second thread inside the window (stale under PAGE_GUARD) {races}; {}% of the bytes tried not armable",
            STALE_BYTES[c].load(Ordering::Relaxed) as f64 / (1 << 20) as f64,
            SILENT[c].load(Ordering::Relaxed),
            LOST_CHANGED[c].load(Ordering::Relaxed),
            if tried > 0 {
                pct(unarmable as f64 / tried as f64)
            } else {
                0.0
            }
        );
    }
    let (title_ns, title_n, ours_ns, ours_n) = (
        since(3 * CLASSES, COST[TITLE_NS].load(Ordering::Relaxed)),
        since(3 * CLASSES + 1, COST[TITLE_N].load(Ordering::Relaxed)),
        since(3 * CLASSES + 2, COST[OURS_NS].load(Ordering::Relaxed)),
        since(3 * CLASSES + 3, COST[OURS_N].load(Ordering::Relaxed)),
    );
    let wait_ns = since(3 * CLASSES + 4, COST[WAIT_NS].load(Ordering::Relaxed));
    let max_us = COST[MAX_NS].swap(0, Ordering::Relaxed) as f64 / 1000.0;
    let mean = |ns: u64, n: u64| {
        if n == 0 {
            0.0
        } else {
            ns as f64 / n as f64 / 1000.0
        }
    };
    let lengths: Vec<u64> = LENGTHS.iter().map(|l| l.load(Ordering::Relaxed)).collect();
    let t = |i: usize| TOTALS[i].load(Ordering::Relaxed);
    let verdict = if stale_all == 0 {
        "no would-be stale read yet".to_owned()
    } else {
        format!("{stale_all} WOULD-BE STALE READS: STOP the classes that have them")
    };
    tracing::info!(
        "gpu pages shadow (VICTORY_GPUPAGES=shadow, S1-SHADOW of PAGES1: the landing is eager as always, one piece in {} of each class has {} pages trapped hard (PAGE_NOACCESS) and compared at the first access, {} frames; results unchanged): {verdict} ({verified_all} traps verified, {races_all} threads came to a page inside another's window)\
         ; trap cost in the handler per frame (the system's own dispatch of the exception comes on top): title threads {:.0} us in {:.2} faults ({:.1} us each), our threads {:.0} us in {:.2} faults ({:.1} us each), threads held for another's {:.0} us, longest {:.0} us; faults by length under 20/100/500/2000 us/more: {}/{}/{}/{}/{}{text}. Pages trapped {}, handler faults {}, notes lost {}, threads gone {}, table full {}, pages let go after the patience {}, traps found with no sample {}",
        cfg.every,
        cfg.pages,
        cfg.window,
        title_ns as f64 / 1000.0 / frames,
        title_n as f64 / frames,
        mean(title_ns, title_n),
        ours_ns as f64 / 1000.0 / frames,
        ours_n as f64 / frames,
        mean(ours_ns, ours_n),
        wait_ns as f64 / 1000.0 / frames,
        max_us,
        lengths[0],
        lengths[1],
        lengths[2],
        lengths[3],
        lengths[4],
        t(ARMS),
        t(FAULTS),
        t(NOTES_LOST),
        t(GONE),
        t(FULL),
        t(TAKEOVERS),
        t(STRAYS)
    );
    crate::cown::log();
    if stale_all > 0 {
        tracing::warn!(
            "S1-SHADOW: {stale_all} would-be stale reads: a page the title touched was not as the landing wrote it, with nothing through the trap: the PAGES1 stop rule applies to the class (see the first ones logged above)"
        );
    }
}

/// For the tests of other crates (the runtime's hooks): traps one page hard, as a landing of the shadow would.
pub(crate) fn arm_for_test(page: usize) -> bool {
    matches!(
        arm_page(
            page,
            Meta {
                weight: 16,
                class: 0,
                guard: false,
                rearms: 0,
                frame: crate::frame::current(),
            }
        ),
        Armed::Yes
    )
}

/// Whether any page is trapped now.
pub(crate) fn armed() -> bool {
    ARMED_NOW.load(Ordering::Relaxed) > 0
}

/// Whether the page is trapped now.
pub(crate) fn trapped(page: usize) -> bool {
    protection(page & !(PAGE - 1)) == PAGE_NOACCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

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

    fn release_memory(at: usize) {
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A clean slate: nothing trapped, nothing counted.
    fn reset() {
        *TEST_LANDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if let Some(table) = TABLE.get() {
            for slot in table {
                let key = slot.key.load(Ordering::SeqCst);
                let page = key & !(PAGE - 1);
                if key & STATE == ARMED || key & STATE == HIT {
                    lift_rw(page);
                }
                slot.key.store(0, Ordering::SeqCst);
            }
        }
        ARMED_NOW.store(0, Ordering::SeqCst);
        for counters in [
            &BYTES[..],
            &SAMPLES[..],
            &LANDED[..],
            &MERGED[..],
            &UNCHANGED[..],
            &TRIED[..],
            &UNARMABLE[..],
            &SEEN[..],
            &VERIFIED[..],
            &STALE[..],
            &STALE_BYTES[..],
            &SILENT[..],
            &LOST_CHANGED[..],
            &RACES[..],
            &COST[..],
            &LENGTHS[..],
            &TOTALS[..],
        ] {
            for counter in counters {
                counter.store(0, Ordering::SeqCst);
            }
        }
        let head = HEAD.load(Ordering::SeqCst);
        let mut drain = DRAIN.lock().unwrap_or_else(|e| e.into_inner());
        *drain = Some(Drain {
            next: head,
            kinds: HashMap::new(),
            logged: 99,
        });
    }

    fn title(_: usize) -> Kind {
        Kind::Title
    }

    fn bytes_of(class: usize, outcome: usize) -> u64 {
        BYTES[class * OUTCOMES + outcome].load(Ordering::SeqCst)
    }

    fn meta(class: usize, guard: bool) -> Meta {
        Meta {
            weight: 16,
            class,
            guard,
            rearms: 0,
            frame: 0,
        }
    }

    fn read_at(at: usize) -> u8 {
        // SAFETY: inside the allocation of the test.
        unsafe { (at as *const u8).read_volatile() }
    }

    fn fill(at: usize, value: u8) {
        for i in 0..PAGE {
            // SAFETY: inside the allocation of the test, which is readable and writable when this is called.
            unsafe { ((at + i) as *mut u8).write_volatile(value) };
        }
    }

    /// COWN2's byte audit: the copy of what the landing wrote is compared with the page byte for byte at the title's
    /// first access (and at the end of a sample nothing touched); a page that something wrote behind the trap is
    /// reported with the dword; and the shadow ledger follows the events with nothing it does not allow.
    #[test]
    fn the_byte_audit_compares_a_trapped_page_and_the_shadow_ledger_follows_the_events() {
        use crate::cown::{self, Diff, State};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        cown::force(true);
        let at = memory(3);
        let (a, b, c) = (at, at + PAGE, at + 2 * PAGE);
        for (page, value) in [(a, 0x5a), (b, 0x11), (c, 0x33)] {
            fill(page, value);
            assert!(matches!(arm_page(page, meta(0, false)), Armed::Yes));
            assert_eq!(cown::state_of(page), State::Owned);
        }
        // The first read of `a`: the page is as the landing wrote it.
        assert_eq!(
            std::thread::spawn(move || read_at(a + 9)).join().unwrap(),
            0x5a
        );
        assert_eq!(cown::verdicts_of(a), vec![(true, Diff::default())]);
        assert_eq!(cown::state_of(a), State::Clean);
        // A writer the trap does not see (an alias view, here the protection taken off for a moment) changes a dword of
        // `b`: the audit names it, and the title reads what is there.
        assert_eq!(protect(b, PAGE_READWRITE), Some(PAGE_NOACCESS));
        // SAFETY: inside the allocation of the test, readable and writable just now.
        unsafe { ((b + 100) as *mut u8).write_volatile(0x99) };
        assert_eq!(protect(b, PAGE_NOACCESS), Some(PAGE_READWRITE));
        assert_eq!(
            std::thread::spawn(move || read_at(b + 100)).join().unwrap(),
            0x99
        );
        assert_eq!(
            cown::verdicts_of(b),
            vec![(
                true,
                Diff {
                    dwords: 1,
                    first: 100,
                    last: 100
                }
            )]
        );
        assert_eq!(cown::state_of(b), State::Clean);
        // `c`: nobody comes; the next landing over it ends the sample, compared the same way.
        before_range(c, PAGE);
        assert_eq!(cown::verdicts_of(c), vec![(false, Diff::default())]);
        assert_eq!(cown::state_of(c), State::Clean);
        cown::force(false);
        release_memory(at);
    }

    /// A landed page is trapped hard; the title's first read goes through with the bytes the landing wrote, the
    /// verifier finds them as they were, the cost is noted and no trap is left.
    #[test]
    fn a_title_read_of_a_trapped_page_goes_on_with_the_landed_bytes_and_is_verified() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(2);
        fill(at, 0x5a);
        landed_with(
            &EVERY_PIECE,
            0,
            at,
            &[(0, PAGE)],
            PAGE as u64,
            crate::frame::current(),
        );
        assert!(trapped(at), "the whole piece, one page, is NOACCESS");
        let seen = std::thread::spawn(move || read_at(at + 9)).join().unwrap();
        assert_eq!(seen, 0x5a);
        drain_with(&title);
        assert_eq!(bytes_of(0, READ), PAGE as u64);
        assert_eq!(VERIFIED[0].load(Ordering::SeqCst), 1);
        assert_eq!(STALE[0].load(Ordering::SeqCst), 0);
        assert_eq!(COST[TITLE_N].load(Ordering::SeqCst), 1);
        assert_eq!(protection(at), PAGE_READWRITE, "no trap is left");
        assert_eq!(ARMED_NOW.load(Ordering::SeqCst), 0);
        reset();
        release_memory(at);
    }

    /// A write first goes through too (the lazy landing lands first, then the write stands) and is counted apart.
    #[test]
    fn a_title_write_first_stands_and_is_counted_apart() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        landed_with(&EVERY_PIECE, 1, at, &[(0, PAGE)], PAGE as u64, 0);
        assert!(trapped(at));
        std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { ((at + 40) as *mut u8).write_volatile(7) };
        })
        .join()
        .unwrap();
        drain_with(&title);
        assert_eq!(read_at(at + 40), 7);
        assert_eq!((bytes_of(1, WROTE), bytes_of(1, READ)), (PAGE as u64, 0));
        assert_eq!(
            VERIFIED[1].load(Ordering::SeqCst),
            1,
            "the page was as landed when the write came"
        );
        reset();
        release_memory(at);
    }

    /// The verifier sees what the trap did not: a page that changed with no access through the trap (here, its
    /// protection undone and a byte written) is a would-be stale read when the title reads it.
    #[test]
    fn the_verifier_counts_a_page_that_changed_with_nothing_through_the_trap() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        fill(at, 1);
        assert!(arm_for_test(at));
        // A writer the trap does not see: it takes the protection off the way a block opened by the guards does,
        // writes, and the trap is put back by a second arming of the sample's slot (the slot says armed).
        protect(at, PAGE_READWRITE);
        // SAFETY: inside the allocation.
        unsafe { ((at + 300) as *mut u8).write_volatile(9) };
        protect(at, PAGE_NOACCESS);
        assert!(trapped(at));
        let seen = std::thread::spawn(move || read_at(at + 300))
            .join()
            .unwrap();
        assert_eq!(seen, 9);
        drain_with(&title);
        assert_eq!(STALE[0].load(Ordering::SeqCst), 1);
        assert_eq!(STALE_BYTES[0].load(Ordering::SeqCst), 16 * 256);
        assert_eq!(VERIFIED[0].load(Ordering::SeqCst), 0);
        reset();
        release_memory(at);
    }

    /// A touch of one of our threads does not end the sample: the page is trapped again, and the title's read
    /// after it is the one counted.
    #[test]
    fn a_touch_of_ours_traps_the_page_again_and_the_titles_read_after_it_counts() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        landed_with(&EVERY_PIECE, 0, at, &[(0, PAGE)], PAGE as u64, 0);
        let ours_tid = std::thread::spawn(move || {
            read_at(at);
            // SAFETY: a plain read of the thread block.
            unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() as usize }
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
        assert!(trapped(at), "trapped again");
        assert_eq!(COST[OURS_N].load(Ordering::SeqCst), 1);
        assert_eq!(
            bytes_of(0, READ) + bytes_of(0, OURS),
            0,
            "nothing ended yet"
        );
        std::thread::spawn(move || read_at(at)).join().unwrap();
        drain_with(&classify);
        assert_eq!(bytes_of(0, READ), PAGE as u64);
        reset();
        release_memory(at);
    }

    /// The next landing of the page ends an untouched sample, the window ends one after its frames, and a page that is
    /// not as the landing wrote it when such a sample ends is a silent change.
    #[test]
    fn samples_nobody_touches_end_at_the_next_landing_or_the_window_and_a_changed_page_is_silent() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(3);
        landed_with(&EVERY_PIECE, 0, at, &[(0, PAGE)], PAGE as u64, 10);
        landed_with(&EVERY_PIECE, 3, at + PAGE, &[(0, PAGE)], PAGE as u64, 10);
        landed_with(
            &EVERY_PIECE,
            3,
            at + 2 * PAGE,
            &[(0, PAGE)],
            PAGE as u64,
            10,
        );
        // A landing of another page leaves them alone.
        before_range(at + 3 * PAGE, PAGE);
        assert!(trapped(at) && trapped(at + PAGE));
        before(at, &[(0, PAGE)]);
        assert!(!trapped(at));
        assert_eq!(bytes_of(0, OVER), PAGE as u64);
        sweep(17, 8);
        assert!(trapped(at + PAGE), "seven frames: still watched");
        // One page changes behind the trap's back before the window ends.
        protect(at + PAGE, PAGE_READWRITE);
        // SAFETY: inside the allocation.
        unsafe { ((at + PAGE + 5) as *mut u8).write_volatile(3) };
        protect(at + PAGE, PAGE_NOACCESS);
        sweep(18, 8);
        assert!(!trapped(at + PAGE) && !trapped(at + 2 * PAGE));
        assert_eq!(bytes_of(3, WINDOW), 2 * PAGE as u64);
        assert_eq!(SILENT[3].load(Ordering::SeqCst), 1, "one of the two");
        assert_eq!(SILENT[0].load(Ordering::SeqCst), 0);
        assert_eq!(ARMED_NOW.load(Ordering::SeqCst), 0);
        reset();
        release_memory(at);
    }

    /// A trap that the guards of `crate::watch` undid (the protection of the whole block set) is found at the end
    /// of the sample and counted as lost, with whether the page changed; and a fault at a page that is a write
    /// guard now (read-only) is not ours.
    #[test]
    fn a_trap_the_guards_undid_is_lost_and_a_write_guard_is_not_ours() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(2);
        landed_with(&EVERY_PIECE, 0, at, &[(0, PAGE)], PAGE as u64, 0);
        landed_with(&EVERY_PIECE, 0, at + PAGE, &[(0, PAGE)], PAGE as u64, 0);
        // The first is opened (read-write) and written; the second becomes read-only, as a write guard.
        protect(at, PAGE_READWRITE);
        // SAFETY: inside the allocation.
        unsafe { (at as *mut u8).write_volatile(1) };
        protect(at + PAGE, PAGE_READONLY);
        // A write fault there, the slot armed: the page is not our trap any more.
        assert!(!fault(at + PAGE + 8, 0, true));
        assert_eq!(
            protection(at + PAGE),
            PAGE_READONLY,
            "left as the guards set it"
        );
        sweep(100, 8);
        assert_eq!(bytes_of(0, LOST), 2 * PAGE as u64);
        assert_eq!(LOST_CHANGED[0].load(Ordering::SeqCst), 1);
        assert_eq!(protection(at), PAGE_READWRITE);
        reset();
        release_memory(at);
    }

    /// The hooks: an access of ours that lands first, and the kernel's, take the trap off, counted by cause.
    #[test]
    fn readers_that_land_first_and_the_kernel_hooks_take_the_trap_off_by_cause() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(4);
        for i in 0..4 {
            landed_with(&EVERY_PIECE, 2, at + i * PAGE, &[(0, PAGE)], PAGE as u64, 0);
        }
        release(at, 10, Cause::Reader);
        release(at + PAGE, PAGE, Cause::KernelRead);
        release(at + 2 * PAGE + 7, 1, Cause::KernelWrite);
        release(at + 3 * PAGE, PAGE, Cause::Remap);
        assert_eq!(bytes_of(2, READER), PAGE as u64);
        assert_eq!(bytes_of(2, KERNEL), 2 * PAGE as u64);
        assert_eq!(bytes_of(2, REMAP), PAGE as u64);
        assert!((0..4).all(|i| !trapped(at + i * PAGE)));
        reset();
        release_memory(at);
    }

    /// The hole of `PAGE_GUARD`, red: the first access consumes the guard, and a second thread that reads the page
    /// while the first one's landing is under way passes with no fault and reads what the landing has not yet
    /// written. With the hard trap it faults and is held until the landing is done: green.
    #[test]
    fn the_second_reader_sees_the_old_bytes_under_a_guard_and_the_landed_ones_under_the_hard_trap()
    {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        for guard in [true, false] {
            reset();
            let at = memory(1);
            fill(at, 0xAA);
            assert!(matches!(arm_page(at, meta(0, guard)), Armed::Yes));
            let entered = Arc::new(AtomicBool::new(false));
            let go = Arc::new(AtomicBool::new(false));
            let lander: TestLander = {
                let (entered, go) = (entered.clone(), go.clone());
                Arc::new(move |_slot, page, hard| {
                    entered.store(true, Ordering::SeqCst);
                    while !go.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    // The landing: the bytes the card wrote go in, page released first.
                    if hard {
                        protect(page, PAGE_READWRITE);
                    }
                    fill(page, 0xBB);
                    Landed {
                        ours: true,
                        diff: 0,
                        first: 0,
                    }
                })
            };
            *TEST_LANDER.lock().unwrap() = Some(lander);
            // The first thread touches the page and is held in the landing.
            let first = std::thread::spawn(move || read_at(at + 100));
            while !entered.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let second = if guard {
                // The guard went with the first access: the second passes with no fault, now.
                let seen = read_at(at + 200);
                go.store(true, Ordering::SeqCst);
                seen
            } else {
                let reader = std::thread::spawn(move || read_at(at + 200));
                while RACES[0].load(Ordering::SeqCst) == 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(20));
                go.store(true, Ordering::SeqCst);
                reader.join().unwrap()
            };
            assert_eq!(
                first.join().unwrap(),
                0xBB,
                "the thread that raised it reads the landed bytes"
            );
            if guard {
                assert_eq!(
                    second, 0xAA,
                    "red: under PAGE_GUARD the second reader read the old bytes"
                );
                assert_eq!(RACES[0].load(Ordering::SeqCst), 0, "and nothing saw it");
            } else {
                assert_eq!(
                    second, 0xBB,
                    "green: under the hard trap it waited for the landing"
                );
                assert_eq!(RACES[0].load(Ordering::SeqCst), 1);
            }
            reset();
            release_memory(at);
        }
    }

    /// Readers and a writer that come to the page while the first thread's landing is under way are all held for it:
    /// the readers read the landed bytes, and the writer's write lands after them and stands.
    #[test]
    fn readers_and_a_writer_that_come_in_behind_the_first_wait_for_the_landing() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        fill(at, 0xAA);
        assert!(matches!(arm_page(at, meta(0, false)), Armed::Yes));
        let entered = Arc::new(AtomicBool::new(false));
        let go = Arc::new(AtomicBool::new(false));
        let lander: TestLander = {
            let (entered, go) = (entered.clone(), go.clone());
            Arc::new(move |_slot, page, hard| {
                entered.store(true, Ordering::SeqCst);
                while !go.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                if hard {
                    protect(page, PAGE_READWRITE);
                }
                fill(page, 0xBB);
                Landed {
                    ours: true,
                    diff: 0,
                    first: 0,
                }
            })
        };
        *TEST_LANDER.lock().unwrap() = Some(lander);
        let first = std::thread::spawn(move || read_at(at + 10));
        while !entered.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let readers: Vec<_> = (1..=3)
            .map(|i| std::thread::spawn(move || read_at(at + 64 * i)))
            .collect();
        let writer = std::thread::spawn(move || {
            // SAFETY: inside the allocation.
            unsafe { ((at + 4000) as *mut u8).write_volatile(0x77) };
        });
        while RACES[0].load(Ordering::SeqCst) < 4 {
            std::thread::sleep(Duration::from_millis(1));
        }
        go.store(true, Ordering::SeqCst);
        assert_eq!(first.join().unwrap(), 0xBB);
        for reader in readers {
            assert_eq!(reader.join().unwrap(), 0xBB, "held for the landing");
        }
        writer.join().unwrap();
        assert_eq!(
            read_at(at + 4000),
            0x77,
            "the write came after the landing and stands"
        );
        assert_eq!(read_at(at + 3999), 0xBB);
        assert_eq!(TOTALS[TAKEOVERS].load(Ordering::SeqCst), 0);
        reset();
        release_memory(at);
    }

    /// The hook of the kernel's reads, red and green: the kernel's read of a trapped page fails (it does not fault
    /// into the handler); after `kernel_will_read` it works, and the sample ends as the kernel's.
    #[test]
    fn the_kernel_reads_a_trapped_page_only_after_kernel_will_read() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        fill(at, 0x42);
        assert!(arm_for_test(at));
        let kernel_read = || {
            let mut out = [0u8; 16];
            let mut done = 0;
            // SAFETY: our own memory and process; the kernel checks the source page.
            let ok = unsafe {
                ReadProcessMemory(
                    GetCurrentProcess(),
                    (at + 8) as *const _,
                    out.as_mut_ptr().cast(),
                    out.len(),
                    &mut done,
                )
            } != 0;
            (ok, out)
        };
        assert!(
            !kernel_read().0,
            "red: the kernel fails on a trapped page and the handler never sees it"
        );
        assert!(trapped(at));
        crate::watch::will_read(at + 8, 16);
        let (ok, out) = kernel_read();
        assert!(ok, "green: the page was let go first");
        assert_eq!(out, [0x42; 16]);
        assert_eq!(bytes_of(0, KERNEL), 16 * 256);
        reset();
        release_memory(at);
    }

    /// Pieces of a class are sampled one in `every`, and a piece with nothing new is counted and never sampled.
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
        assert_eq!(
            (0..8).filter(|&i| trapped(at + i * PAGE)).count(),
            2,
            "pieces 0 and 4"
        );
        landed_with(&cfg, 0, at + 3 * PAGE, &[(0, PAGE)], 0, 0);
        assert_eq!(UNCHANGED[0].load(Ordering::SeqCst), PAGE as u64);
        assert_eq!((0..8).filter(|&i| trapped(at + i * PAGE)).count(), 2);
        reset();
        release_memory(at);
    }

    /// Only private read-write pages take the trap; anything else is left as it is and counted as not armable.
    #[test]
    fn only_private_read_write_pages_are_trapped() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(2);
        protect(at, PAGE_READONLY);
        landed_with(&EVERY_PIECE, 2, at, &[(0, PAGE)], PAGE as u64, 0);
        assert_eq!(protection(at), PAGE_READONLY, "a write guard is left alone");
        assert_eq!(UNARMABLE[2].load(Ordering::SeqCst), PAGE as u64);
        landed_with(&EVERY_PIECE, 2, at + PAGE, &[(0, PAGE)], PAGE as u64, 0);
        assert!(trapped(at + PAGE));
        reset();
        release_memory(at);
    }

    /// A trap with no sample behind it (a slot let go while the protection was going on) is found by the late
    /// violation and lifted, not left to hold every access.
    #[test]
    fn a_stray_trap_is_lifted_by_the_next_access() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        assert!(arm_for_test(at));
        let slot = find(at).unwrap();
        // The sample ended, the page was left trapped.
        slot.key.store(at | DONE, Ordering::SeqCst);
        slot.stamp.store(now_ms(), Ordering::SeqCst);
        ARMED_NOW.fetch_sub(1, Ordering::SeqCst);
        assert!(trapped(at));
        assert_eq!(read_at(at), 0, "the handler lifts it and the read goes on");
        assert_eq!(TOTALS[STRAYS].load(Ordering::SeqCst), 1);
        assert_eq!(protection(at), PAGE_READWRITE);
        reset();
        release_memory(at);
    }

    /// A thread that waits for another one in the handler longer than the patience lets the page go itself.
    #[test]
    fn a_waiter_lets_the_page_go_when_the_thread_in_the_handler_does_not_come_back() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let at = memory(1);
        assert!(arm_for_test(at));
        let slot = find(at).unwrap();
        // Another thread is "in the handler" and never finishes.
        slot.key.store(at | HIT, Ordering::SeqCst);
        ARMED_NOW.fetch_sub(1, Ordering::SeqCst);
        let began = Instant::now();
        let seen = std::thread::spawn(move || read_at(at)).join().unwrap();
        assert_eq!(seen, 0);
        assert!(began.elapsed() >= Duration::from_millis(PATIENCE_MS));
        assert_eq!(TOTALS[TAKEOVERS].load(Ordering::SeqCst), 1);
        assert_eq!(protection(at), PAGE_READWRITE);
        reset();
        release_memory(at);
    }

    #[test]
    fn the_meta_and_the_pieces_of_the_line_round_trip() {
        let m = Meta {
            weight: 0xF_FFFF,
            class: 5,
            guard: true,
            rearms: 31,
            frame: 0xDEAD_BEEF,
        };
        assert_eq!(Meta::unpack(m.pack()), m);
        let mut row = Row::default();
        assert_eq!(shares(&row), None);
        row.bytes[READ] = 1;
        row.bytes[LOST] = 3;
        let s = shares(&row).unwrap();
        assert_eq!((s[READ], s[LOST]), (0.25, 0.75));
        assert_eq!(Cause::KernelRead.outcome(), Cause::KernelWrite.outcome());
        assert_eq!(Cause::Reader.outcome(), READER);
    }
}

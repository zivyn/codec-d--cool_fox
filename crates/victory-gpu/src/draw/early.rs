//! The pass over the heap's buffer views, begun early and kept up (`VICTORY_HEAP_EARLY=1`, off by default; HEAPPASS1).
//!
//! The first `heap_buffer_pass` of a process runs at the cutscene's first draw and makes, for every buffer view of the title's
//! heap, its host slot (the view and its raw twin) and the host copy the view shows (`HostHeap::mirror`, `buffer_copy`):
//! 56 to 67 thousand views and some 4,300 copies of 1.7 to 1.9 GB, a median of 1.9 s of creations that queue on the card
//! driver's one allocation lock, while the translators of the lists that wait for the pass wait for the same lock (ENTRY2).
//! The later passes of a process cost 15 to 170 ms: the whole difference is creation. The title writes its heap's records
//! during the boot, minutes before that draw (220 of 304 blocks of 4,096 slots are written within 15 s of the start).
//!
//! A helper thread of ours, at below normal priority, walks the heap's buffer slots in steps of at most
//! `VICTORY_HEAP_EARLY_STEP_MS` (2 ms) and `VICTORY_HEAP_EARLY_SLOTS` (256) slots, a rest of `VICTORY_HEAP_EARLY_GAP_MS`
//! (8 ms) between two steps, and does for each what the pass does for it: `mirror(slot, handle, true)` and `buffer_copy`. Both
//! are what a draw does lazily, so the walk only moves the creations ahead; it refreshes nothing and records no range: a copy
//! it makes is a copy with every page "never taken", exactly the state of one a `find` just made, and the first pass (which
//! is not changed, and looks at every slot) finds the slots made (`quick`) and the copies found, and brings them up to date
//! as ever, so the result is the pass's own. The walk keeps the key of the record each slot was walked at (a view is
//! immutable: its generation and index are the whole of it), so a rewritten slot is walked again at the next cycle and a
//! cycle that finds nothing new costs a read of 12 bytes a slot. The delta the title wrote since is all the first pass is left.
//!
//! It stops at the first pass over its heap (and for good after `VICTORY_HEAP_EARLY_SECS`, 240, without one); it rests while the
//! copies alive it added reach `VICTORY_HEAP_EARLY_MB` (3,072) or the card copies it placed reach `VICTORY_HEAP_EARLY_CARD_MB`
//! (2,048), and while the PC has less than `VICTORY_HEAP_EARLY_RAM_MB` (4,096) free, `VICTORY_HEAP_EARLY_COMMIT_MB` (8,192) of
//! commit left, or the card's use is over `VICTORY_HEAP_EARLY_VRAM_PCT` (60) of its budget.
//!
//! `VICTORY_HEAP_EARLY_CHECK=1` makes the walk keep, per slot, what it made, and the first pass compares it with what it
//! finds itself, and says the counts (`heap early: ...`; a `WARN` "heap early differs" if a slot the walk saw at the same record
//! shows another copy or range).
//!
//! `VICTORY_HEAP_PASS_PAR=<n>` (apart from the walk): the first pass's chunks are done on a pool of `n` threads of their own.

use crate::descriptor::host::HostHeap;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

/// Whether the heap's buffer views are made early (`VICTORY_HEAP_EARLY=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_EARLY").is_some_and(|v| v == "1"))
}

/// Whether the first pass compares with the walk (`VICTORY_HEAP_EARLY_CHECK=1`, with the walk on).
fn check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on() && std::env::var_os("VICTORY_HEAP_EARLY_CHECK").is_some_and(|v| v == "1")
    })
}

/// The threads of the first pass's own pool (`VICTORY_HEAP_PASS_PAR=<n>`, 2 to 32; 0: the views' pool, as before).
pub(super) fn pass_par() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| par_of(std::env::var("VICTORY_HEAP_PASS_PAR").ok().as_deref()))
}

fn par_of(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (2..=32).contains(n))
        .unwrap_or(0)
}

/// What the helper is asked to do (the variables above).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    step: Duration,
    gap: Duration,
    slots: usize,
    /// Most bytes of host copies alive that the walk added (all threads' copies count: `shadow::live_bytes`).
    cap: u64,
    ram_free: u64,
    vram_pct: u64,
    /// The commit (pagefile + RAM) that must be left.
    commit_left: u64,
    /// Seconds after which the walk stops for good if no first pass has come.
    secs: u64,
    /// Most bytes of card copies the walk places.
    card_cap: u64,
    /// How long a slot's record must have stayed as it is before the walk makes the slot (the title rewrites most of the
    /// heap's records for a while: 47,000 of 56,000 slots the first pass found had another record than the walk's, and
    /// 21,000 walked slots were no buffer slots by then).
    settle_ms: u64,
}

/// The variables of [`Config`], in the order of [`Config::of`].
const VARS: [&str; 10] = [
    "VICTORY_HEAP_EARLY_STEP_MS",
    "VICTORY_HEAP_EARLY_GAP_MS",
    "VICTORY_HEAP_EARLY_SLOTS",
    "VICTORY_HEAP_EARLY_MB",
    "VICTORY_HEAP_EARLY_RAM_MB",
    "VICTORY_HEAP_EARLY_VRAM_PCT",
    "VICTORY_HEAP_EARLY_COMMIT_MB",
    "VICTORY_HEAP_EARLY_SECS",
    "VICTORY_HEAP_EARLY_CARD_MB",
    "VICTORY_HEAP_EARLY_SETTLE_MS",
];

impl Config {
    fn read() -> Config {
        let texts = VARS.map(|name| std::env::var(name).ok());
        Config::of(texts.each_ref().map(Option::as_deref))
    }

    fn of(v: [Option<&str>; 10]) -> Config {
        let n = |t: Option<&str>, default: u64, lo: u64, hi: u64| {
            t.and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|v| (lo..=hi).contains(v))
                .unwrap_or(default)
        };
        Config {
            step: Duration::from_millis(n(v[0], 2, 1, 50)),
            gap: Duration::from_millis(n(v[1], 8, 0, 1000)),
            slots: n(v[2], 256, 1, 8192) as usize,
            cap: n(v[3], 3072, 1, 65536) << 20,
            ram_free: n(v[4], 4096, 0, 1 << 20) << 20,
            vram_pct: n(v[5], 60, 1, 100),
            commit_left: n(v[6], 8192, 0, 1 << 20) << 20,
            secs: n(v[7], 240, 10, 3600),
            card_cap: n(v[8], 2048, 0, 65536) << 20,
            settle_ms: n(v[9], 3_000, 0, 600_000),
        }
    }
}

/// How many cycles pass before the slots a look found no view or copy for are looked at again.
const RETRY_EVERY: u64 = 8;
/// How many slots that need no look pass between two looks at the clock.
const CLOCK_EVERY: u32 = 64;

/// What the look at a slot made: the key of the record, the copy's number and the range it shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Seen {
    key: u64,
    copy: u64,
    from: u64,
    to: u64,
}

/// How a step of the walk ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ended {
    /// Out of time or of looks: more of the cycle is left.
    More,
    /// The cycle came to its end; the slots it looked at.
    Cycle(u64),
}

/// The walk over a heap's buffer slots: what each was walked at, and where the cycle in hand is.
pub(super) struct Walk {
    heap: usize,
    /// By slot, the key of the record it was walked at (0: not walked).
    keys: Vec<u64>,
    /// With the check, by slot, what its look made.
    seen: Vec<Option<Seen>>,
    check: bool,
    /// The slots of the cycle, and the next to visit.
    slots: Vec<u32>,
    pos: usize,
    cycle: u64,
    cycle_looked: u64,
    /// Slots whose look made nothing, to be looked at again every [`RETRY_EVERY`] cycles.
    retry: Vec<u32>,
    looked: u64,
    skipped: u64,
    /// With a settle time: by slot, a hash of the record seen last and when it was first seen (ms): a record is walked once it
    /// has stayed as it is for `settle_ms`.
    cand: Vec<u32>,
    since: Vec<u32>,
    pub(super) settle_ms: u32,
    pub(super) now_ms: u32,
    /// Slots left for later by the settle time, in all.
    waited: u64,
    /// Records the walk saw that it had not seen before, in all: how fast the title is writing its heap.
    pub(super) fresh: u64,
}

impl Walk {
    pub(super) fn new(heap: usize, check: bool) -> Walk {
        Walk {
            heap,
            keys: Vec::new(),
            seen: Vec::new(),
            check,
            slots: Vec::new(),
            pos: 0,
            cycle: 0,
            cycle_looked: 0,
            retry: Vec::new(),
            looked: 0,
            skipped: 0,
            cand: Vec::new(),
            since: Vec::new(),
            settle_ms: 0,
            now_ms: 0,
            waited: 0,
            fresh: 0,
        }
    }

    /// One step: at most `max_looks` slots looked at and while `out_of_time` says no (asked after each look, and every
    /// [`CLOCK_EVERY`] slots that need none). `snapshot` gives the heap's buffer slots when a cycle begins, `key_of` the key of
    /// the record a slot holds now (0: no view), `deferred` whether a draw's table owns the slot, `look` makes what the
    /// pass makes for it and says (copy, from, to), or nothing.
    pub(super) fn step(
        &mut self,
        max_looks: usize,
        snapshot: &mut dyn FnMut() -> Vec<u32>,
        key_of: &dyn Fn(u32) -> u64,
        deferred: &dyn Fn(u32) -> bool,
        look: &mut dyn FnMut(u32) -> Option<(u64, u64, u64)>,
        out_of_time: &mut dyn FnMut() -> bool,
    ) -> Ended {
        if self.pos >= self.slots.len() {
            self.cycle += 1;
            if self.cycle.is_multiple_of(RETRY_EVERY) {
                for index in std::mem::take(&mut self.retry) {
                    self.forget(index);
                }
            }
            self.slots = snapshot();
            self.pos = 0;
            self.cycle_looked = 0;
        }
        let (mut looks, mut passed) = (0usize, 0u32);
        while let Some(&index) = self.slots.get(self.pos) {
            self.pos += 1;
            let key = key_of(index);
            if key == 0 {
                self.forget(index);
            }
            if key == 0 || self.keys.get(index as usize) == Some(&key) || deferred(index) {
                self.skipped += 1;
                passed += 1;
                if passed.is_multiple_of(CLOCK_EVERY) && out_of_time() {
                    return Ended::More;
                }
                continue;
            }
            if self.settle_ms == 0 {
                self.fresh += 1;
            }
            if self.settle_ms > 0 && !self.settled(index, key) {
                self.waited += 1;
                passed += 1;
                if passed.is_multiple_of(CLOCK_EVERY) && out_of_time() {
                    return Ended::More;
                }
                continue;
            }
            let made = look(index);
            // (Copy 0 says the look left the slot to the pass on purpose: it is kept as walked and is not tried again.)
            let left = matches!(made, Some((0, _, _)));
            let made = if left { None } else { made };
            // (The record may have been rewritten while the slot was made: then it is made from one of the two and the key
            // is not kept, so that the next cycle looks again.)
            let after = key_of(index);
            self.record(index, if after == key { key } else { 0 }, made);
            if made.is_none() && !left {
                self.retry.push(index);
            }
            looks += 1;
            self.looked += 1;
            self.cycle_looked += 1;
            if looks >= max_looks || out_of_time() {
                return Ended::More;
            }
        }
        Ended::Cycle(self.cycle_looked)
    }

    /// Whether the record `key` of slot `index` has been there for the settle time (else it is noted, and the slot waits).
    fn settled(&mut self, index: u32, key: u64) -> bool {
        let i = index as usize;
        if self.cand.len() <= i {
            self.cand.resize(i + 1, 0);
            self.since.resize(i + 1, 0);
        }
        let hash = (key ^ key >> 32) as u32 | 1;
        if self.cand[i] != hash {
            self.fresh += 1;
            self.cand[i] = hash;
            self.since[i] = self.now_ms;
            return false;
        }
        self.now_ms.wrapping_sub(self.since[i]) >= self.settle_ms
    }

    fn record(&mut self, index: u32, key: u64, made: Option<(u64, u64, u64)>) {
        let i = index as usize;
        if self.keys.len() <= i {
            self.keys.resize(i + 1, 0);
        }
        self.keys[i] = key;
        if self.check {
            if self.seen.len() <= i {
                self.seen.resize(i + 1, None);
            }
            self.seen[i] = made.map(|(copy, from, to)| Seen {
                key,
                copy,
                from,
                to,
            });
        }
    }

    fn forget(&mut self, index: u32) {
        let i = index as usize;
        if let Some(k) = self.keys.get_mut(i) {
            *k = 0;
        }
        if let Some(s) = self.seen.get_mut(i) {
            *s = None;
        }
    }
}

/// What the first pass found against what the walk made, by slot of the pass's list.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Diff {
    pub slots: u64,
    /// The walk made what the pass found (or neither made anything).
    pub same: u64,
    /// The walk had not looked at the slot: the pass makes it (the delta).
    pub unwalked: u64,
    /// The title wrote another record into the slot since the walk.
    pub changed: u64,
    /// The walk saw the same record and made another copy or range than the pass finds.
    pub differs: u64,
    /// The walk made something and the pass finds nothing (a draw's table owns the slot now, or its view is gone).
    pub gone: u64,
    /// Slots the walk made that are not in the pass's list.
    pub extra: u64,
}

/// A slot the walk saw at the same record and the pass found another copy or range for.
#[derive(Clone, Copy, Debug)]
pub(super) struct Detail {
    slot: u32,
    key: u64,
    walked: Seen,
    found: (u64, u64, u64),
}

/// The most differing slots [`compare_with`] keeps to say.
const MOST_DETAILS: usize = 12;

/// [`Diff`] of the walk's `seen` against the pass's `slots`: `key_of` the record a slot holds now, `pass` what the pass's
/// look found for it.
#[cfg(test)]
pub(super) fn compare(
    seen: &[Option<Seen>],
    slots: &[u32],
    key_of: impl Fn(u32) -> u64,
    pass: impl Fn(u32) -> Option<(u64, u64, u64)>,
) -> Diff {
    compare_with(seen, slots, key_of, pass, &mut Vec::new())
}

/// [`compare`], with the first [`MOST_DETAILS`] slots that differ in `details`.
pub(super) fn compare_with(
    seen: &[Option<Seen>],
    slots: &[u32],
    key_of: impl Fn(u32) -> u64,
    pass: impl Fn(u32) -> Option<(u64, u64, u64)>,
    details: &mut Vec<Detail>,
) -> Diff {
    let mut diff = Diff {
        slots: slots.len() as u64,
        ..Diff::default()
    };
    let mut visited = vec![false; seen.len()];
    for &slot in slots {
        let walked = seen.get(slot as usize).copied().flatten();
        if let Some(v) = visited.get_mut(slot as usize) {
            *v = true;
        }
        let found = pass(slot);
        match (walked, found) {
            (None, None) => diff.same += 1,
            (None, Some(_)) => diff.unwalked += 1,
            (Some(s), found) if s.key != key_of(slot) => {
                let _ = found;
                diff.changed += 1;
            }
            (Some(_), None) => diff.gone += 1,
            (Some(s), Some(f)) if f == (s.copy, s.from, s.to) => diff.same += 1,
            (Some(s), Some(f)) => {
                diff.differs += 1;
                if details.len() < MOST_DETAILS {
                    details.push(Detail {
                        slot,
                        key: s.key,
                        walked: s,
                        found: f,
                    });
                }
            }
        }
    }
    diff.extra = seen
        .iter()
        .zip(&visited)
        .filter(|(s, v)| s.is_some() && !**v)
        .count() as u64;
    diff
}

/// Set by the first pass over the walked heap, or when the walk gives up: the helper ends.
static STOP: AtomicBool = AtomicBool::new(false);
/// The host heap (its address) the walk is over: a first pass over another one does not stop it.
static TARGET: AtomicUsize = AtomicUsize::new(0);
/// The walk, made by the helper once it knows the heap; the first pass takes it.
static WALK: Mutex<Option<Walk>> = Mutex::new(None);
static BEGAN: OnceLock<Instant> = OnceLock::new();

static LOOKED: AtomicU64 = AtomicU64::new(0);
static STEPS: AtomicU64 = AtomicU64::new(0);
static CYCLES: AtomicU64 = AtomicU64::new(0);
static MADE_BYTES: AtomicU64 = AtomicU64::new(0);
static MAX_STEP_US: AtomicU64 = AtomicU64::new(0);
static PAUSES: AtomicU64 = AtomicU64::new(0);
static BUSY_US: AtomicU64 = AtomicU64::new(0);
static RESIDENT_US: AtomicU64 = AtomicU64::new(0);
static MAX_LOOK_US: AtomicU64 = AtomicU64::new(0);
static LONG_LOOKS: AtomicU64 = AtomicU64::new(0);
/// The records the walk has seen new, in all (`Walk::fresh`).
static FRESH: AtomicU64 = AtomicU64::new(0);
/// The live bytes of host copies when the walk began.
static LIVE_AT_START: AtomicU64 = AtomicU64::new(0);

/// A step whose memory was made resident at this many microseconds a call or more (the card is at its budget) makes the
/// walk rest longer.
const SLOW_RESIDENT_US: u64 = 2000;

/// The helper is started, once, when the title's view heap has its host heap (`Heap::host`); with the switch off nothing.
pub(crate) fn start() {
    if !on() {
        return;
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        if crate::inplace::level() > 0 || crate::inplace::zero_level() > 0 {
            tracing::info!(
                "heap early: not started: VICTORY_INPLACE / VICTORY_ZEROCOPY open title memory in place, which a walk 90 s ahead of the draws must not do"
            );
            return;
        }
        let cfg = Config::read();
        let _ = BEGAN.set(Instant::now());
        tracing::info!(
            step_ms = cfg.step.as_millis() as u64,
            gap_ms = cfg.gap.as_millis() as u64,
            slots = cfg.slots,
            cap_mb = cfg.cap >> 20,
            ram_free_mb = cfg.ram_free >> 20,
            commit_left_mb = cfg.commit_left >> 20,
            card_cap_mb = cfg.card_cap >> 20,
            settle_ms = cfg.settle_ms,
            secs = cfg.secs,
            vram_pct = cfg.vram_pct,
            check = check(),
            "the heap's buffer views are made early, a few slots at a time (VICTORY_HEAP_EARLY=1)"
        );
        if std::thread::Builder::new()
            .name("victory-heap-early".into())
            .spawn(move || run(cfg))
            .is_err()
        {
            tracing::warn!("the thread that makes the heap's buffer views early did not start");
        }
    });
}

/// Why the helper rests now: the PC (free RAM, and the commit the system may still promise: a machine of ours ran out of
/// it with 20 GB of RAM free) or the card (its use past the line the walk has for itself, stricter than the copies' own) is short.
fn pressed(cfg: &Config) -> Option<&'static str> {
    if crate::host::available_physical_ram().is_some_and(|free| free < cfg.ram_free) {
        return Some("RAM");
    }
    if crate::residency::avail_commit_fast().is_some_and(|left| left < cfg.commit_left) {
        return Some("commit");
    }
    let memory = crate::host::host()?.video_memory()?;
    (memory[0] > 0 && memory[1].saturating_mul(100) > memory[0].saturating_mul(cfg.vram_pct))
        .then_some("VRAM")
}

/// What the pass makes for slot `index`, as `heap_buffer_pass` does.
fn look(heap: &crate::descriptor::Heap, host: &HostHeap, index: u32) -> Option<(u64, u64, u64)> {
    let handle = heap.handle(index)?;
    // A buffer under the size the walk is for is the pass's: its copy goes to the card's memory first come, first served
    // under the cap, and the walk (which sees the heap in the order the title wrote it, the small tables and job lists first)
    // would have given the cap to buffers the pass gives it to last (copy 0 says: left to the pass).
    let least = min_bytes();
    if least > 0 && HostHeap::record_buffer_bytes(handle).is_some_and(|bytes| bytes < least) {
        return Some((0, 0, 0));
    }
    let view = host.mirror(index, handle, true)?;
    let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
    Some((shadow.id(), address, address + len))
}

/// The smallest buffer whose copy the walk makes (`VICTORY_HEAP_EARLY_MIN_KB`, 0: every buffer).
fn min_bytes() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        number(
            std::env::var("VICTORY_HEAP_EARLY_MIN_KB").ok().as_deref(),
            0,
            0,
            1 << 20,
        ) << 10
    })
}

/// New records a second, in the heap, from which the title is loading something (`VICTORY_HEAP_EARLY_BURST`, 40,000;
/// 0: never): the walk ends, the first pass is near and the loading's own threads need the card driver's lock.
fn burst() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        number(
            std::env::var("VICTORY_HEAP_EARLY_BURST").ok().as_deref(),
            40_000,
            0,
            1 << 24,
        )
    })
}

/// A number in `lo..=hi` from `text`, else `default`.
fn number(text: Option<&str>, default: u64, lo: u64, hi: u64) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| (lo..=hi).contains(v))
        .unwrap_or(default)
}

/// How many looks took this long (microseconds) or longer, and the first few, said: the walk's looks are not interrupted, so
/// one that stalls on a lock or a creation is told with what it did.
const LONG_LOOK_US: u64 = 20_000;

/// This thread's priority: below normal between looks, normal inside one (a look holds a slot's lock across a creation, and
/// a below-normal holder that is preempted would keep the title's threads that share the lock waiting).
fn priority(normal: bool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    // SAFETY: this thread's own priority.
    unsafe {
        SetThreadPriority(
            GetCurrentThread(),
            if normal {
                THREAD_PRIORITY_NORMAL
            } else {
                THREAD_PRIORITY_BELOW_NORMAL
            },
        )
    };
}

/// How many looks a hold of the heap list's lock and of the walk's lasts at most (and so a MakeResident that the lock waits
/// for: eight looks, not a whole step).
const CHUNK: usize = 8;

fn say(why: &str) {
    tracing::info!(
        why,
        looked = LOOKED.load(Relaxed),
        steps = STEPS.load(Relaxed),
        cycles = CYCLES.load(Relaxed),
        mb = MADE_BYTES.load(Relaxed) >> 20,
        busy_ms = BUSY_US.load(Relaxed) / 1000,
        resident_ms_in_steps = RESIDENT_US.load(Relaxed) / 1000,
        copies_made = crate::shadow::copy_made()[0],
        copies_pc_ms = crate::shadow::copy_made()[1] / 1000,
        copies_card_ms = crate::shadow::copy_made()[2] / 1000,
        max_step_us = MAX_STEP_US.load(Relaxed),
        max_look_us = MAX_LOOK_US.load(Relaxed),
        long_looks = LONG_LOOKS.load(Relaxed),
        fresh = FRESH.load(Relaxed),
        pauses = PAUSES.load(Relaxed),
        card_copies = crate::shadow::early_card()[0],
        host_copies = crate::shadow::early_host()[0],
        host_mb = crate::shadow::early_host()[1] >> 20,
        placed = crate::shadow::placed_stats()[0],
        placed_mb = crate::shadow::placed_stats()[1] >> 20,
        left_in_pc = crate::shadow::placed_stats()[2],
        place_ms = crate::shadow::placed_stats()[3] / 1000,
        live_mb = crate::shadow::live_bytes().saturating_sub(LIVE_AT_START.load(Relaxed)) >> 20,
        at_s = BEGAN.get().map_or(0, |t| t.elapsed().as_secs()),
        "heap early: the walk over the heap's buffer views"
    );
}

/// One hold of the heap list's lock and the walk's: at most [`CHUNK`] looks of the step. `None`: nothing to walk now (no host
/// heap, the first pass came); else how the chunk ended and how many slots it looked at.
fn chunk(at: usize, cfg: &Config, began: Instant) -> Option<(Ended, u64)> {
    crate::descriptor::with_heap(at, |heap| {
        let host = heap.host_made()?;
        let host_at = std::ptr::from_ref(host) as usize;
        let mut guard = WALK.lock().unwrap_or_else(|e| e.into_inner());
        if STOP.load(Acquire) {
            return None;
        }
        TARGET.store(host_at, Relaxed);
        if guard.as_ref().is_none_or(|w| w.heap != host_at) {
            *guard = Some(Walk::new(host_at, check()));
        }
        let walk = guard.as_mut()?;
        walk.settle_ms = cfg.settle_ms as u32;
        walk.now_ms = BEGAN.get().map_or(0, |t| t.elapsed().as_millis() as u32);
        let frame = crate::frame::current();
        let (before, looked) = (crate::shadow::made_here(), walk.looked);
        priority(true);
        let ended = walk.step(
            CHUNK,
            &mut || host.buffer_slots(),
            &|index| heap.handle(index).map_or(0, HostHeap::record_key),
            &|index| host.copied_tabled(index, frame),
            &mut |index| {
                let (began, made_before, resident_before) = (Instant::now(), crate::shadow::made_here(), crate::host::resident_totals());
                let made = look(heap, host, index);
                let us = began.elapsed().as_micros() as u64;
                MAX_LOOK_US.fetch_max(us, Relaxed);
                if us >= LONG_LOOK_US && LONG_LOOKS.fetch_add(1, Relaxed) < 12 {
                    let resident = crate::host::resident_totals();
                    tracing::info!(
                        slot = index,
                        us,
                        made_mb = crate::shadow::made_here().saturating_sub(made_before) >> 20,
                        resident_calls = resident[0] - resident_before[0].min(resident[0]),
                        resident_ms = (resident[1] - resident_before[1].min(resident[1])) / 1000,
                        "heap early: one look took long (made_mb 0 and no resident calls: it waited for a lock or a processor)"
                    );
                }
                made
            },
            &mut || began.elapsed() >= cfg.step || STOP.load(Relaxed),
        );
        priority(false);
        MADE_BYTES.fetch_add(crate::shadow::made_here().saturating_sub(before), Relaxed);
        LOOKED.store(walk.looked, Relaxed);
        FRESH.store(walk.fresh, Relaxed);
        Some((ended, walk.looked - looked))
    })
    .flatten()
}

fn run(cfg: Config) {
    crate::shadow::mark_early_thread();
    priority(false);
    LIVE_AT_START.store(crate::shadow::live_bytes(), Relaxed);
    let (mut said, started) = (Instant::now(), Instant::now());
    let mut rate = (Instant::now(), 0u64);
    let mut over = None;
    let (mut slow, mut seen_calls, mut seen_micros) = (0u32, 0u64, 0u64);
    loop {
        if STOP.load(Acquire) {
            return;
        }
        if crate::descriptor::host::device_removed().is_some() {
            say("stopped: the device went");
            return;
        }
        if started.elapsed() >= Duration::from_secs(cfg.secs) {
            STOP.store(true, Release);
            say(&format!(
                "stopped for good: no first pass within {} s (VICTORY_HEAP_EARLY_SECS)",
                cfg.secs
            ));
            return;
        }
        if said.elapsed() >= Duration::from_secs(10) {
            said = Instant::now();
            say("progress");
        }
        // The title is writing records fast (it is loading the cutscene): the walk's work is over, the first pass is next and
        // its own looks would meet the loading's threads at the driver's lock and the card's memory.
        if rate.0.elapsed() >= Duration::from_secs(1) {
            let fresh = FRESH.load(Relaxed);
            let per_second = fresh.saturating_sub(rate.1);
            rate = (Instant::now(), fresh);
            if burst() > 0 && per_second >= burst() {
                STOP.store(true, Release);
                say(&format!(
                    "stopped for good: {per_second} new records in a second (VICTORY_HEAP_EARLY_BURST): the title is loading, the first pass makes the rest"
                ));
                return;
            }
        }
        // The cap is on the copies ALIVE (those let go and made again are not counted twice), and the card's on what the
        // walk placed there.
        let live = crate::shadow::live_bytes().saturating_sub(LIVE_AT_START.load(Relaxed));
        let why = if live >= cfg.cap {
            Some("the copies alive reach VICTORY_HEAP_EARLY_MB")
        } else if crate::shadow::early_card()[1] >= cfg.card_cap {
            Some("the card copies placed reach VICTORY_HEAP_EARLY_CARD_MB")
        } else {
            None
        };
        if let Some(why) = why {
            if over != Some(why) {
                over = Some(why);
                say(&format!("resting: {why}; the first pass makes the rest"));
            }
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }
        if let Some(what) = pressed(&cfg) {
            if PAUSES.fetch_add(1, Relaxed) % 50 == 0 {
                tracing::info!(
                    what,
                    "heap early: the walk rests while the PC or the card is short"
                );
            }
            std::thread::sleep(Duration::from_millis(200));
            continue;
        }
        let Some(at) = crate::descriptor::lent_heap() else {
            std::thread::sleep(Duration::from_millis(250));
            continue;
        };
        let began = Instant::now();
        let (mut looked_in_step, mut ended) = (0u64, None);
        // (A hold at a time: between two, the first pass, a title thread that writes a heap and a heap's drop may take the locks.)
        while let Some((e, n)) = chunk(at, &cfg, began) {
            looked_in_step += n;
            ended = Some(e);
            if matches!(e, Ended::Cycle(_))
                || looked_in_step >= cfg.slots as u64
                || began.elapsed() >= cfg.step
                || STOP.load(Relaxed)
            {
                break;
            }
        }
        let used = began.elapsed();
        // MakeResident answers of the step (every thread's: a card near its budget answers in milliseconds, and the walk
        // makes room for the others then: its rest grows fourfold, to half a second, until the answers are quick again).
        let [calls, micros, _] = crate::host::resident_totals();
        let (calls_in, micros_in) = (
            calls - seen_calls.min(calls),
            micros - seen_micros.min(micros),
        );
        (seen_calls, seen_micros) = (calls, micros);
        RESIDENT_US.fetch_add(micros_in, Relaxed);
        slow = if calls_in > 0 && micros_in / calls_in >= SLOW_RESIDENT_US {
            (slow * 4).clamp(1, 64)
        } else {
            slow / 2
        };
        STEPS.fetch_add(1, Relaxed);
        BUSY_US.fetch_add(used.as_micros() as u64, Relaxed);
        MAX_STEP_US.fetch_max(used.as_micros() as u64, Relaxed);
        let rest = match ended {
            None => Duration::from_millis(250),
            Some(Ended::More) => cfg.gap * slow.max(1),
            Some(Ended::Cycle(looked)) => {
                CYCLES.fetch_add(1, Relaxed);
                // A cycle that found nothing new: the title is not writing (a loading screen's quiet), look again in a while.
                if looked == 0 {
                    Duration::from_millis(250)
                } else {
                    cfg.gap * slow.max(1)
                }
            }
        };
        std::thread::sleep(rest);
    }
}

/// The first pass over the host heap at `host_at` begins: the walk stops (a first pass over another heap leaves it going),
/// says what it did, and with the check hands over what it made, to be compared with what the pass finds ([`compare`]).
/// Without the check nothing here waits for the walk. `None` when the walk is off, this is not its heap or its first pass, or
/// there is nothing to compare.
pub(super) fn first_pass(host_at: usize) -> Option<Walk> {
    if !on() {
        return None;
    }
    let target = TARGET.load(Acquire);
    if target != 0 && target != host_at {
        static SAID: Once = Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "heap early: a first pass over another heap than the walked one: the walk goes on"
            )
        });
        return None;
    }
    if STOP.swap(true, AcqRel) {
        return None;
    }
    let waited = Instant::now();
    // (With the check: waits for the chunk in hand, eight looks at most; the walk ends its chunk when it sees the stop.)
    let walk = check()
        .then(|| WALK.lock().unwrap_or_else(|e| e.into_inner()).take())
        .flatten();
    tracing::info!(
        wait_us = waited.elapsed().as_micros() as u64,
        "heap early: the first pass has the walk's lock"
    );
    say("the first pass begins");
    walk.filter(|w| w.heap == host_at)
}

/// The first pass has what it found: says the comparison with `walk`.
pub(super) fn compared(walk: &Walk, diff: Diff, remade: u64, details: &[Detail]) {
    for d in details {
        tracing::warn!(
            slot = d.slot,
            key = format_args!("{:#x}", d.key),
            walk_copy = d.walked.copy,
            walk_from = format_args!("{:#x}", d.walked.from),
            walk_to = format_args!("{:#x}", d.walked.to),
            pass_copy = d.found.0,
            pass_from = format_args!("{:#x}", d.found.1),
            pass_to = format_args!("{:#x}", d.found.2),
            same_range = (d.walked.from, d.walked.to) == (d.found.1, d.found.2),
            "heap early differs: a slot at the same record, what the walk made and what the pass made (same range and another copy: an aliased buffer; the pass made the slot again if it showed the walk's)"
        );
    }
    tracing::info!(
        slots = diff.slots,
        same = diff.same,
        unwalked = diff.unwalked,
        changed = diff.changed,
        differs = diff.differs,
        gone = diff.gone,
        extra = diff.extra,
        walked = walk.keys.iter().filter(|&&k| k != 0).count(),
        passed_without_a_look = walk.skipped,
        left_to_settle = walk.waited,
        slots_made_again_by_the_pass = remade,
        "heap early: the first pass against the walk (same: made as the pass finds; unwalked + changed: the pass's own delta)"
    );
    if diff.differs > 0 {
        tracing::warn!(
            differs = diff.differs,
            gone = diff.gone,
            extra = diff.extra,
            unwalked = diff.unwalked,
            changed = diff.changed,
            same = diff.same,
            "heap early differs: slots the walk saw at the same record show another host copy or range in the first pass"
        );
    }
}

impl Walk {
    /// What the walk made, by slot, for the comparison.
    pub(super) fn seen(&self) -> &[Option<Seen>] {
        &self.seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A heap that is a table of record keys by slot (0: no view); a view's buffer is `key / 4`, and its copy is made once.
    struct World {
        keys: Vec<u64>,
        made: HashMap<u64, u64>,
        makes: u64,
    }

    impl World {
        fn new(slots: u32) -> World {
            World {
                keys: (0..slots).map(|i| u64::from(i) + 1).collect(),
                made: HashMap::new(),
                makes: 0,
            }
        }

        /// What a look makes for `slot`: the copy of its buffer (made the first time anything asks), and the range.
        fn look(&mut self, slot: u32) -> Option<(u64, u64, u64)> {
            let key = self.keys[slot as usize];
            if key == 0 {
                return None;
            }
            let buffer = key / 4;
            let makes = &mut self.makes;
            let copy = *self.made.entry(buffer).or_insert_with(|| {
                *makes += 1;
                1000 + buffer
            });
            Some((copy, key * 16, key * 16 + 16))
        }
    }

    fn all_slots(w: &World) -> Vec<u32> {
        (0..w.keys.len() as u32).collect()
    }

    /// Steps until the cycle ends; the slots it looked at and how many steps it took.
    fn cycle(walk: &mut Walk, w: &std::cell::RefCell<World>, max_looks: usize) -> (u64, u32) {
        let mut steps = 0;
        loop {
            steps += 1;
            let keys = w.borrow().keys.clone();
            let slots = all_slots(&w.borrow());
            let ended = walk.step(
                max_looks,
                &mut || slots.clone(),
                &|i| keys[i as usize],
                &|_| false,
                &mut |i| w.borrow_mut().look(i),
                &mut || false,
            );
            if let Ended::Cycle(looked) = ended {
                return (looked, steps);
            }
        }
    }

    /// The first cycle looks at every slot that holds a view; a cycle in which nothing was written looks at none; a slot
    /// the title rewrote (another record) is looked at again, and only it.
    #[test]
    fn only_the_slots_the_title_changed_are_looked_at_again() {
        let w = std::cell::RefCell::new(World::new(1000));
        w.borrow_mut().keys[10] = 0;
        let mut walk = Walk::new(1, true);
        assert_eq!(cycle(&mut walk, &w, usize::MAX).0, 999);
        assert_eq!(walk.looked, 999);
        assert_eq!(cycle(&mut walk, &w, usize::MAX).0, 0);
        assert_eq!(walk.looked, 999);
        {
            let mut w = w.borrow_mut();
            for slot in [3usize, 500, 998] {
                w.keys[slot] += 5000;
            }
            // (A slot that held a view and holds none: forgotten, not looked at.)
            w.keys[7] = 0;
            // (A slot that held none and holds one: looked at.)
            w.keys[10] = 77;
        }
        assert_eq!(cycle(&mut walk, &w, usize::MAX).0, 4);
        assert_eq!(walk.looked, 1003);
        assert!(walk.seen()[7].is_none() && walk.seen()[10].is_some());
        assert_eq!(cycle(&mut walk, &w, usize::MAX).0, 0);
    }

    /// A step looks at no more slots than it is given, and stops when the clock says so, however many slots need none.
    #[test]
    fn a_step_is_bounded_by_its_looks_and_by_the_clock() {
        let w = std::cell::RefCell::new(World::new(1000));
        let mut walk = Walk::new(1, false);
        let (looked, steps) = cycle(&mut walk, &w, 16);
        assert_eq!(looked, 1000);
        assert_eq!(steps, 1000u32.div_ceil(16), "{steps}");
        // The clock: out of time after every fifth question; a look asks once.
        let keys = w.borrow().keys.clone();
        let mut walk = Walk::new(1, false);
        let mut asked = 0u32;
        let mut looks = 0u64;
        let slots = all_slots(&w.borrow());
        let ended = walk.step(
            usize::MAX,
            &mut || slots.clone(),
            &|i| keys[i as usize],
            &|_| false,
            &mut |i| {
                looks += 1;
                w.borrow_mut().look(i)
            },
            &mut || {
                asked += 1;
                asked.is_multiple_of(5)
            },
        );
        assert_eq!((ended, looks), (Ended::More, 5));
        // Slots that need no look are passed with a look at the clock every CLOCK_EVERY: a step over 100,000 of them ends.
        let walked = std::cell::RefCell::new(World::new(100_000));
        let mut walk = Walk::new(1, false);
        assert_eq!(cycle(&mut walk, &walked, usize::MAX).0, 100_000);
        let keys = walked.borrow().keys.clone();
        let slots = all_slots(&walked.borrow());
        let mut asked = 0u32;
        let ended = walk.step(
            usize::MAX,
            &mut || slots.clone(),
            &|i| keys[i as usize],
            &|_| false,
            &mut |_| unreachable!(),
            &mut || {
                asked += 1;
                true
            },
        );
        assert_eq!((ended, asked), (Ended::More, 1));
        assert_eq!(walk.pos, CLOCK_EVERY as usize);
    }

    /// The pass's result is the same with the walk before it as without, whatever the title wrote between, and what is left
    /// for it to make is the delta only.
    #[test]
    fn the_pass_finds_the_same_after_the_walk_and_has_only_the_delta_to_make() {
        let slots = 4000u32;
        let mutate = |w: &mut World, round: u32| {
            for i in (0..slots).step_by(37) {
                if (i + round) % 3 == 0 {
                    w.keys[i as usize] = u64::from(i) + 10_000 * u64::from(round);
                }
            }
            w.keys[round as usize] = 0;
        };
        let pass = |w: &mut World| -> Vec<Option<(u64, u64, u64)>> {
            (0..slots).map(|i| w.look(i)).collect()
        };
        // Without the walk: the title's writes, then the pass.
        let mut plain = World::new(slots);
        for round in 1..=4 {
            mutate(&mut plain, round);
        }
        let expected = pass(&mut plain);
        // With it: the walk runs between the writes, in steps.
        let walking = std::cell::RefCell::new(World::new(slots));
        let mut walk = Walk::new(1, true);
        for round in 1..=4 {
            cycle(&mut walk, &walking, 64);
            mutate(&mut walking.borrow_mut(), round);
        }
        let before = walking.borrow().makes;
        let got = pass(&mut walking.borrow_mut());
        assert_eq!(got, expected);
        let delta = walking.borrow().makes - before;
        assert!(
            delta < plain.makes / 4,
            "the pass made {delta} of the {} copies",
            plain.makes
        );
        // The comparison says the same: nothing differs, and what is not the same is the delta.
        let w = walking.borrow();
        let diff = compare(
            walk.seen(),
            &all_slots(&w),
            |i| w.keys[i as usize],
            |i| got[i as usize],
        );
        assert_eq!(diff.differs, 0);
        assert_eq!(
            diff.same + diff.unwalked + diff.changed + diff.gone,
            u64::from(slots)
        );
        assert!(diff.same > u64::from(slots) / 2, "{diff:?}");
    }

    /// The comparison names each kind: made as the pass finds, not walked, written since, another copy at the same record,
    /// gone, and walked but not in the pass's list.
    #[test]
    fn the_comparison_counts_each_kind() {
        let seen = |key, copy| {
            Some(Seen {
                key,
                copy,
                from: 0,
                to: 16,
            })
        };
        let table = vec![
            seen(1, 10), // slot 0: same
            None,        // slot 1: not walked, the pass finds one
            seen(3, 30), // slot 2: written since
            seen(4, 40), // slot 3: another copy
            seen(5, 50), // slot 4: gone
            None,        // slot 5: neither
            seen(7, 70), // slot 6: not in the list
        ];
        let keys = [1u64, 2, 99, 4, 5, 0];
        let found = |slot: u32| match slot {
            0 => Some((10, 0, 16)),
            1 => Some((20, 0, 16)),
            2 => Some((30, 0, 16)),
            3 => Some((41, 0, 16)),
            _ => None,
        };
        let diff = compare(&table, &[0, 1, 2, 3, 4, 5], |i| keys[i as usize], found);
        assert_eq!(
            diff,
            Diff {
                slots: 6,
                same: 2,
                unwalked: 1,
                changed: 1,
                differs: 1,
                gone: 1,
                extra: 1
            }
        );
    }

    /// A slot a look made nothing for (its buffer not registered yet) is looked at again, every few cycles, not at each.
    #[test]
    fn a_look_that_made_nothing_is_tried_again_every_few_cycles() {
        let mut walk = Walk::new(1, false);
        let keys = [5u64];
        let mut tries = 0u32;
        for _ in 0..(RETRY_EVERY * 3) {
            let ended = walk.step(
                10,
                &mut || vec![0],
                &|i| keys[i as usize],
                &|_| false,
                &mut |_| {
                    tries += 1;
                    None
                },
                &mut || false,
            );
            assert!(matches!(ended, Ended::Cycle(_)));
        }
        // The first cycle looks; every RETRY_EVERY-th forgets it, and the cycle after looks again.
        assert!((2..=5).contains(&tries), "{tries}");
    }

    /// A slot a draw's table owns is not walked, and is asked for again.
    #[test]
    fn a_slot_a_draw_owns_is_left_alone_and_asked_again() {
        let mut walk = Walk::new(1, false);
        let keys = [5u64, 6];
        let mut looks = Vec::new();
        for owned in [true, false] {
            walk.step(
                10,
                &mut || vec![0, 1],
                &|i| keys[i as usize],
                &|i| owned && i == 1,
                &mut |i| {
                    looks.push(i);
                    Some((1, 0, 1))
                },
                &mut || false,
            );
            // (A new cycle each time.)
            walk.pos = walk.slots.len();
        }
        assert_eq!(looks, [0, 1]);
    }

    #[test]
    fn the_switches_read_their_numbers_or_keep_the_default() {
        let defaults = Config {
            step: Duration::from_millis(2),
            gap: Duration::from_millis(8),
            slots: 256,
            cap: 3072 << 20,
            ram_free: 4096 << 20,
            vram_pct: 60,
            commit_left: 8192 << 20,
            secs: 240,
            card_cap: 2048 << 20,
            settle_ms: 3_000,
        };
        assert_eq!(Config::of([None; 10]), defaults);
        let c = Config::of([
            Some("5"),
            Some("0"),
            Some("64"),
            Some("100"),
            Some("0"),
            Some("90"),
            Some("1000"),
            Some("60"),
            Some("0"),
            Some("50"),
        ]);
        assert_eq!(
            (
                c.step,
                c.gap,
                c.slots,
                c.cap,
                c.ram_free,
                c.vram_pct,
                c.commit_left,
                c.secs,
                c.card_cap,
                c.settle_ms
            ),
            (
                Duration::from_millis(5),
                Duration::ZERO,
                64,
                100 << 20,
                0,
                90,
                1000 << 20,
                60,
                0,
                50
            )
        );
        // Out of range or not a number: the default.
        let bad = [
            Some("0"),
            Some("x"),
            Some("0"),
            Some("-1"),
            None,
            Some("101"),
            Some("y"),
            Some("5"),
            Some("-3"),
            Some("z"),
        ];
        assert_eq!(Config::of(bad), defaults);
        assert_eq!(
            (
                par_of(None),
                par_of(Some("1")),
                par_of(Some("4")),
                par_of(Some("33"))
            ),
            (0, 0, 4, 0)
        );
    }

    /// A slot whose record was rewritten while its view was made (the key read after the look is not the one before) is not
    /// kept as walked: the next cycle looks again. One rewritten and put back (A, B, A) between the two reads is the same
    /// record as far as a walk can say, and is kept.
    #[test]
    fn a_record_rewritten_during_its_look_is_walked_again() {
        let mut walk = Walk::new(1, false);
        let reads = std::cell::Cell::new(0u32);
        // Reads of the key: before the look 5, after it 6 (rewritten), then 6 from then on.
        let key_of = |_: u32| {
            reads.set(reads.get() + 1);
            if reads.get() == 1 { 5 } else { 6 }
        };
        let looks = std::cell::Cell::new(0);
        let cycle = |walk: &mut Walk| {
            walk.step(
                10,
                &mut || vec![0],
                &key_of,
                &|_| false,
                &mut |_| {
                    looks.set(looks.get() + 1);
                    Some((1, 0, 1))
                },
                &mut || false,
            )
        };
        cycle(&mut walk);
        assert_eq!(looks.get(), 1);
        // The next cycle finds key 6 against nothing kept: looked at again, and now kept.
        cycle(&mut walk);
        assert_eq!(looks.get(), 2);
        cycle(&mut walk);
        assert_eq!(looks.get(), 2);
    }

    /// With a settle time a slot is made only once its record has stayed as it is for that long: a slot rewritten meanwhile
    /// starts again.
    #[test]
    fn a_slot_is_walked_only_after_its_record_settled() {
        let mut walk = Walk::new(1, false);
        walk.settle_ms = 100;
        let key = std::cell::Cell::new(5u64);
        let looks = std::cell::Cell::new(0);
        let cycle = |walk: &mut Walk, now: u32| {
            walk.now_ms = now;
            walk.step(
                10,
                &mut || vec![0],
                &|_| key.get(),
                &|_| false,
                &mut |_| {
                    looks.set(looks.get() + 1);
                    Some((1, 0, 1))
                },
                &mut || false,
            )
        };
        cycle(&mut walk, 0);
        cycle(&mut walk, 60);
        assert_eq!(looks.get(), 0);
        // Rewritten at 90: the 100 ms begin again from the first time the new record is seen.
        key.set(6);
        cycle(&mut walk, 90);
        cycle(&mut walk, 150);
        assert_eq!(looks.get(), 0);
        cycle(&mut walk, 200);
        assert_eq!(looks.get(), 1);
        cycle(&mut walk, 400);
        assert_eq!(looks.get(), 1);
        assert_eq!(walk.waited, 4);
    }

    /// A look that says copy 0 leaves the slot to the pass: it is kept as walked (not looked at again, not retried).
    #[test]
    fn a_slot_left_to_the_pass_is_not_looked_at_again() {
        let mut walk = Walk::new(1, true);
        let looks = std::cell::Cell::new(0);
        let cycle = |walk: &mut Walk| {
            walk.step(
                10,
                &mut || vec![0],
                &|_| 7,
                &|_| false,
                &mut |_| {
                    looks.set(looks.get() + 1);
                    Some((0, 0, 0))
                },
                &mut || false,
            )
        };
        for _ in 0..(RETRY_EVERY * 2) {
            cycle(&mut walk);
        }
        assert_eq!(looks.get(), 1);
        assert!(walk.seen()[0].is_none() && walk.retry.is_empty());
    }

    /// The records the walk saw new are counted once each, with the settle time and without.
    #[test]
    fn new_records_are_counted_once() {
        for settle in [0u32, 50] {
            let mut walk = Walk::new(1, false);
            walk.settle_ms = settle;
            let key = std::cell::Cell::new(5u64);
            let cycle = |walk: &mut Walk, now: u32| {
                walk.now_ms = now;
                walk.step(
                    10,
                    &mut || vec![0],
                    &|_| key.get(),
                    &|_| false,
                    &mut |_| Some((1, 0, 1)),
                    &mut || false,
                )
            };
            for now in [0, 10, 60, 100, 200] {
                cycle(&mut walk, now);
            }
            assert_eq!(walk.fresh, 1, "settle {settle}");
            key.set(6);
            for now in [300, 400] {
                cycle(&mut walk, now);
            }
            assert_eq!(walk.fresh, 2, "settle {settle}");
        }
    }

    #[test]
    fn numbers_come_from_the_text_in_range() {
        assert_eq!(
            (
                number(None, 5, 1, 9),
                number(Some("7"), 5, 1, 9),
                number(Some("0"), 5, 1, 9),
                number(Some("x"), 5, 1, 9)
            ),
            (5, 7, 5, 5)
        );
    }
}

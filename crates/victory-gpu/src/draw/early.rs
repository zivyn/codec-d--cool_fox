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
//! It stops at the first pass, when the copies it made reach `VICTORY_HEAP_EARLY_MB` (3,072), and rests while the PC has less
//! than `VICTORY_HEAP_EARLY_RAM_MB` (4,096) free or the card's use is over `VICTORY_HEAP_EARLY_VRAM_PCT` (80) of its budget.
//!
//! `VICTORY_HEAP_EARLY_CHECK=1` makes the walk keep, per slot, what it made, and the first pass compares it with what it
//! finds itself, and says the counts (`heap early: ...`; a `WARN` "heap early differs" if a slot the walk saw at the same record
//! shows another copy or range).
//!
//! `VICTORY_HEAP_PASS_PAR=<n>` (apart from the walk): the first pass's chunks are done on a pool of `n` threads of their own.

use crate::descriptor::host::HostHeap;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed},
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
    cap: u64,
    ram_free: u64,
    vram_pct: u64,
}

impl Config {
    fn read() -> Config {
        let var = |name: &str| std::env::var(name).ok();
        Config::of(
            var("VICTORY_HEAP_EARLY_STEP_MS").as_deref(),
            var("VICTORY_HEAP_EARLY_GAP_MS").as_deref(),
            var("VICTORY_HEAP_EARLY_SLOTS").as_deref(),
            var("VICTORY_HEAP_EARLY_MB").as_deref(),
            var("VICTORY_HEAP_EARLY_RAM_MB").as_deref(),
            var("VICTORY_HEAP_EARLY_VRAM_PCT").as_deref(),
        )
    }

    fn of(
        step: Option<&str>,
        gap: Option<&str>,
        slots: Option<&str>,
        cap: Option<&str>,
        ram: Option<&str>,
        vram: Option<&str>,
    ) -> Config {
        let n = |t: Option<&str>, default: u64, lo: u64, hi: u64| {
            t.and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|v| (lo..=hi).contains(v))
                .unwrap_or(default)
        };
        Config {
            step: Duration::from_millis(n(step, 2, 1, 50)),
            gap: Duration::from_millis(n(gap, 8, 0, 1000)),
            slots: n(slots, 256, 1, 8192) as usize,
            cap: n(cap, 3072, 1, 65536) << 20,
            ram_free: n(ram, 4096, 0, 1 << 20) << 20,
            vram_pct: n(vram, 80, 1, 100),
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
            let made = look(index);
            self.record(index, key, made);
            if made.is_none() {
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

/// [`Diff`] of the walk's `seen` against the pass's `slots`: `key_of` the record a slot holds now, `pass` what the pass's
/// look found for it.
pub(super) fn compare(
    seen: &[Option<Seen>],
    slots: &[u32],
    key_of: impl Fn(u32) -> u64,
    pass: impl Fn(u32) -> Option<(u64, u64, u64)>,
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
            (Some(_), Some(_)) => diff.differs += 1,
        }
    }
    diff.extra = seen
        .iter()
        .zip(&visited)
        .filter(|(s, v)| s.is_some() && !**v)
        .count() as u64;
    diff
}

static FIRST_PASS: AtomicBool = AtomicBool::new(false);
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
        let cfg = Config::read();
        let _ = BEGAN.set(Instant::now());
        tracing::info!(
            step_ms = cfg.step.as_millis() as u64,
            gap_ms = cfg.gap.as_millis() as u64,
            slots = cfg.slots,
            cap_mb = cfg.cap >> 20,
            ram_free_mb = cfg.ram_free >> 20,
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

/// Why the helper rests now: the PC or the card is short.
fn pressed(cfg: &Config) -> Option<&'static str> {
    if crate::host::available_physical_ram().is_some_and(|free| free < cfg.ram_free) {
        return Some("RAM");
    }
    let memory = crate::host::host()?.video_memory()?;
    (memory[0] > 0 && memory[1].saturating_mul(100) > memory[0].saturating_mul(cfg.vram_pct))
        .then_some("VRAM")
}

/// What the pass makes for slot `index`, as `heap_buffer_pass` does.
fn look(heap: &crate::descriptor::Heap, host: &HostHeap, index: u32) -> Option<(u64, u64, u64)> {
    let handle = heap.handle(index)?;
    let view = host.mirror(index, handle, true)?;
    let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
    Some((shadow.id(), address, address + len))
}

fn lower_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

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
        pauses = PAUSES.load(Relaxed),
        at_s = BEGAN.get().map_or(0, |t| t.elapsed().as_secs()),
        "heap early: the walk over the heap's buffer views"
    );
}

fn run(cfg: Config) {
    lower_priority();
    let mut said = Instant::now();
    let mut over = false;
    let (mut slow, mut seen_calls, mut seen_micros) = (0u32, 0u64, 0u64);
    loop {
        if FIRST_PASS.load(Acquire) || crate::descriptor::host::device_removed().is_some() {
            return;
        }
        if said.elapsed() >= Duration::from_secs(10) {
            said = Instant::now();
            say("progress");
        }
        if MADE_BYTES.load(Relaxed) >= cfg.cap {
            if !over {
                over = true;
                say(
                    "the copies made reach the cap (VICTORY_HEAP_EARLY_MB): the walk rests; the first pass makes the rest",
                );
            }
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }
        if pressed(&cfg).is_some() {
            PAUSES.fetch_add(1, Relaxed);
            std::thread::sleep(Duration::from_millis(200));
            continue;
        }
        let Some(at) = crate::descriptor::lent_heap() else {
            std::thread::sleep(Duration::from_millis(250));
            continue;
        };
        let began = Instant::now();
        let ended = crate::descriptor::with_heap(at, |heap| {
            let host = heap.host_made()?;
            let mut guard = WALK.lock().unwrap_or_else(|e| e.into_inner());
            if FIRST_PASS.load(Acquire) {
                return None;
            }
            if guard.as_ref().is_none_or(|w| w.heap != at) {
                *guard = Some(Walk::new(at, check()));
            }
            let walk = guard.as_mut()?;
            let frame = crate::frame::current();
            let before = crate::shadow::made_here();
            let ended = walk.step(
                cfg.slots,
                &mut || host.buffer_slots(),
                &|index| heap.handle(index).map_or(0, HostHeap::record_key),
                &|index| host.copied_tabled(index, frame),
                &mut |index| look(heap, host, index),
                &mut || began.elapsed() >= cfg.step,
            );
            MADE_BYTES.fetch_add(crate::shadow::made_here().saturating_sub(before), Relaxed);
            LOOKED.store(walk.looked, Relaxed);
            Some(ended)
        })
        .flatten();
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

/// The first pass over `heap_at` begins: the walk stops, says what it did, and (with the check, and when it was over this
/// heap) hands over what it made, to be compared with what the pass finds ([`compare`]). `None` when the walk is off, this
/// is not the first pass of the process, or there is nothing to compare.
pub(super) fn first_pass(heap_at: usize) -> Option<Walk> {
    if !on() || FIRST_PASS.swap(true, AcqRel) {
        return None;
    }
    // (Waits for the step in hand, a few milliseconds: it holds the lock for as long as it looks.)
    let walk = WALK.lock().unwrap_or_else(|e| e.into_inner()).take();
    say("the first pass begins");
    let walk = walk?;
    if walk.heap != heap_at {
        tracing::info!(
            "heap early: the first pass is over another heap than the one the walk was over"
        );
        return None;
    }
    check().then_some(walk)
}

/// The first pass has what it found: says the comparison with `walk`.
pub(super) fn compared(walk: &Walk, diff: Diff) {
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
        assert_eq!(
            Config::of(None, None, None, None, None, None),
            Config {
                step: Duration::from_millis(2),
                gap: Duration::from_millis(8),
                slots: 256,
                cap: 3072 << 20,
                ram_free: 4096 << 20,
                vram_pct: 80,
            }
        );
        let c = Config::of(
            Some("5"),
            Some("0"),
            Some("64"),
            Some("100"),
            Some("0"),
            Some("90"),
        );
        assert_eq!(
            (c.step, c.gap, c.slots, c.cap, c.ram_free, c.vram_pct),
            (
                Duration::from_millis(5),
                Duration::ZERO,
                64,
                100 << 20,
                0,
                90
            )
        );
        // Out of range or not a number: the default.
        assert_eq!(
            Config::of(
                Some("0"),
                Some("x"),
                Some("0"),
                Some("-1"),
                None,
                Some("101")
            ),
            Config::of(None, None, None, None, None, None)
        );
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
}

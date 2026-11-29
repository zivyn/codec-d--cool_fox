//! A change of title memory that stands: where it stood, and what for.
//!
//! The runtime tells this side before it unmaps title memory (`title_memory_unmapping`) and after it maps (`title_memory_remapped`). Both
//! are made with the readers' lock of title memory held exclusive, by a title thread, and in the dayroom of a played
//! run a few of them stood 0.3 to 2.3 s (the frames of 2,043 and 1,390 ms), every one of those seconds in the
//! `told` phase of the call, which the runtime's own line cannot take apart. This module does:
//!
//! * [`begin`] opens a record on the calling thread, [`mark`] says which step of the call is next, and the record's
//!   drop adds the steps' microseconds up: which step took the call, and a cause for it ([`cause`]): owed landing
//!   (how many units, how many this thread landed, how many it waited another thread's landing for), the guards'
//!   stripes, a table's lock, or none of them (every step short and the call long: the thread was not running).
//! * A thread of ours (`victory-told-watch`, polling every 20 ms) looks at the calls in progress: one that has stood
//!   `VICTORY_TOLD_MS` (100) is said while it stands, with the context that decides what it waits for (units owed,
//!   waits for landings that stand and why, page faults of the process since the call began, free memory), and one
//!   that has stood `VICTORY_TOLD_DUMP_MS` (400) makes `stuck::dump` write the stack of every other thread, which
//!   names the holder. All of it is OFF unless `VICTORY_TOLD_WATCH=1`: no record, no thread, and no dump (the dump at 400 ms
//!   suspends every thread of the process in turn to read its stack, which a player's run must not do by default).
//!
//! Cost: a thread-local, a clock read and an atomic store a step, nine steps a call.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The steps of the telling, in the order of the calls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    /// `land::owed::land_range`.
    Land,
    /// `texback::remapped`: the tickets of the texture read-backs.
    Tickets,
    /// The write watch's asked-ahead runs, and the blocks the quiet stamps are made for.
    Asked,
    /// The descriptor ranges noted.
    Descriptor,
    /// The views of in-place memory forgotten (`VIEWS` write lock).
    Views,
    /// What is in place there let go of (`LOOSE`, `BUFFERS` write locks).
    Freeing,
    /// The guards' stripes taken.
    Guards,
    /// The blocks' sets edited under them.
    Sets,
    /// The blocks opened (`VirtualProtect`) or taken from the sets.
    Open,
}

const STEPS: usize = 9;
const NAMES: [&str; STEPS] = [
    "the owed landing",
    "the texture read-back tickets",
    "the write watch's asked-ahead runs",
    "the descriptor ranges",
    "the in-place views",
    "what is in place (tables' locks)",
    "the guards' stripes",
    "the blocks' sets",
    "opening the blocks",
];

/// Which call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Remapped,
    Unmapping,
}

impl Kind {
    fn name(code: u32) -> &'static str {
        if code == Kind::Unmapping as u32 {
            "unmapping"
        } else {
            "remapped"
        }
    }
}

const NONE: usize = usize::MAX;
const SLOTS: usize = 16;

/// The calls in progress, for the thread that looks at them.
struct Slot {
    /// `stuck::clock_ms` at the begin; 0: free.
    since: AtomicU64,
    step: AtomicU32,
    tid: AtomicU32,
    kind: AtomicU32,
    /// 1: said, 2: its dump made.
    said: AtomicU32,
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        since: AtomicU64::new(0),
        step: AtomicU32::new(0),
        tid: AtomicU32::new(0),
        kind: AtomicU32::new(0),
        said: AtomicU32::new(0),
    }
}; SLOTS];

/// The record of the call this thread is making.
struct Mine {
    slot: Cell<usize>,
    kind: Cell<u32>,
    began: Cell<Option<Instant>>,
    mark: Cell<Option<Instant>>,
    step: Cell<usize>,
    us: [Cell<u64>; STEPS],
    /// Units owed over the pages (and how many this thread landed, and how many it waited for).
    found: Cell<[u32; 3]>,
}

thread_local! {
    static MINE: Mine = const {
        Mine {
            slot: Cell::new(NONE),
            kind: Cell::new(0),
            began: Cell::new(None),
            mark: Cell::new(None),
            step: Cell::new(0),
            us: [const { Cell::new(0) }; STEPS],
            found: Cell::new([0; 3]),
        }
    };
}

/// Since the last line: calls, microseconds in all, calls over the bound, the longest, and the microseconds by step.
static TOTAL: [AtomicU64; 4 + STEPS] = [const { AtomicU64::new(0) }; 4 + STEPS];

/// Whether `VICTORY_TOLD_WATCH` as read turns the watch on: only `1` does (off by default: at `VICTORY_TOLD_DUMP_MS` the
/// watch suspends every thread to dump its stack, which must not happen to a player's run).
fn on_by(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// The watch is on with `VICTORY_TOLD_WATCH=1` (read once; the tests of this module run with it on).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(test) || on_by(std::env::var_os("VICTORY_TOLD_WATCH").as_deref()))
}

fn ms_from_env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// How long a call stands before it is said (ms).
fn over_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| ms_from_env("VICTORY_TOLD_MS", 100))
}

/// How long a call stands before the threads' stacks are written (ms; 0: never).
fn dump_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| ms_from_env("VICTORY_TOLD_DUMP_MS", 400))
}

/// What a call holds: drop it when the call is over.
#[must_use]
pub(crate) struct Told {
    on: bool,
}

/// Opens the record of a telling on this thread (nothing when one is open already, when the table is full, or when
/// `VICTORY_TOLD_WATCH` is not `1`).
pub(crate) fn begin(kind: Kind) -> Told {
    if !enabled() {
        return Told { on: false };
    }
    let opened = MINE
        .try_with(|m| {
            if m.slot.get() != NONE {
                return false;
            }
            let now = crate::stuck::clock_ms();
            let Some(slot) = (0..SLOTS).find(|&i| {
                TABLE[i]
                    .since
                    .compare_exchange(0, now, Relaxed, Relaxed)
                    .is_ok()
            }) else {
                return false;
            };
            // SAFETY: a plain query.
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            TABLE[slot].step.store(Step::Land as u32, Relaxed);
            TABLE[slot].tid.store(tid, Relaxed);
            TABLE[slot].kind.store(kind as u32, Relaxed);
            TABLE[slot].said.store(0, Relaxed);
            let at = Instant::now();
            m.slot.set(slot);
            m.kind.set(kind as u32);
            m.began.set(Some(at));
            m.mark.set(Some(at));
            m.step.set(Step::Land as usize);
            m.found.set([0; 3]);
            for us in &m.us {
                us.set(0);
            }
            true
        })
        .unwrap_or(false);
    if opened {
        start();
    }
    Told { on: opened }
}

/// The telling is at `step` from here on.
pub(crate) fn mark(step: Step) {
    let _ = MINE.try_with(|m| {
        let slot = m.slot.get();
        if slot == NONE {
            return;
        }
        let now = Instant::now();
        if let Some(at) = m.mark.get() {
            let us = &m.us[m.step.get()];
            us.set(us.get() + now.duration_since(at).as_micros() as u64);
        }
        m.mark.set(Some(now));
        m.step.set(step as usize);
        TABLE[slot].step.store(step as u32, Relaxed);
    });
}

/// What a look at the owed units over the pages found, for the record of the call in progress on this thread.
pub(crate) fn found(f: &crate::land::urgent::Found) {
    let _ = MINE.try_with(|m| {
        if m.slot.get() != NONE {
            let [u, h, w] = m.found.get();
            m.found.set([u + f.units, h + f.here, w + f.waited]);
        }
    });
}

impl Drop for Told {
    fn drop(&mut self) {
        if !self.on {
            return;
        }
        let _ = MINE.try_with(|m| {
            let slot = m.slot.get();
            if slot == NONE {
                return;
            }
            mark(Step::Land);
            let total = m
                .began
                .get()
                .map_or(0, |at| at.elapsed().as_micros() as u64);
            let us: [u64; STEPS] = std::array::from_fn(|i| m.us[i].get());
            let found = m.found.get();
            let said = TABLE[slot].said.load(Relaxed);
            // Free before anything is written: a slot is a call in progress.
            TABLE[slot].since.store(0, Relaxed);
            m.slot.set(NONE);
            m.began.set(None);
            m.mark.set(None);
            TOTAL[0].fetch_add(1, Relaxed);
            TOTAL[1].fetch_add(total, Relaxed);
            TOTAL[3].fetch_max(total, Relaxed);
            for (i, step) in us.iter().enumerate() {
                TOTAL[4 + i].fetch_add(*step, Relaxed);
            }
            if total >= over_ms() * 1000 {
                TOTAL[2].fetch_add(1, Relaxed);
                let steps: Vec<String> = us
                    .iter()
                    .enumerate()
                    .filter(|&(_, &us)| us >= 1000)
                    .map(|(i, us)| format!("{} {:.1} ms", NAMES[i], *us as f64 / 1000.0))
                    .collect();
                tracing::warn!(
                    "a change of title memory ({}) took {:.1} ms{}: {}; cause: {}",
                    Kind::name(m.kind.get()),
                    total as f64 / 1000.0,
                    if said != 0 {
                        " (said while it stood)"
                    } else {
                        ""
                    },
                    if steps.is_empty() {
                        "no step over 1 ms".to_string()
                    } else {
                        steps.join(", ")
                    },
                    cause(&us, found, total),
                );
            }
        });
    }
}

/// What a call that took `total` microseconds waited for, by its steps (`us`) and what the landing found
/// (`found`: units owed, landed by this thread, waited for another thread's landing).
pub(crate) fn cause(us: &[u64; STEPS], found: [u32; 3], total: u64) -> String {
    let (top, most) = us
        .iter()
        .copied()
        .enumerate()
        .max_by_key(|&(_, us)| us)
        .unwrap_or((0, 0));
    if most * 2 < total {
        return format!(
            "none: the longest step ({}) is {:.1} of {:.1} ms, so the thread was not running or stood where no step is: a preempted thread, or the memory manager (page faults, the address space's lock)",
            NAMES[top],
            most as f64 / 1000.0,
            total as f64 / 1000.0
        );
    }
    let [units, here, waited] = found;
    match top {
        0 if units != 0 && waited != 0 => {
            format!("waited for another thread's landing of {waited} of {units} owed units")
        }
        0 if units != 0 => {
            format!("landed {here} owed units itself (nothing waited for: the bytes were fetched)")
        }
        0 => "the landing step with nothing owed: the thread was not running".to_string(),
        6 => {
            "waited for the guards' stripes: a thread of ours holds them (the stack dump names it)"
                .to_string()
        }
        4 | 5 => "waited for a table's lock (in-place views, loose windows, buffers)".to_string(),
        i => format!("slow in {}", NAMES[i]),
    }
}

/// The line of the last window, said with the landing's (`land::log`): nothing when no call was made.
pub(crate) fn line() {
    let t: Vec<u64> = TOTAL.iter().map(|t| t.swap(0, Relaxed)).collect();
    if t[0] == 0 {
        return;
    }
    let steps: Vec<String> = (0..STEPS)
        .filter(|&i| t[4 + i] >= 500)
        .map(|i| format!("{} {:.1}", NAMES[i], t[4 + i] as f64 / 1000.0))
        .collect();
    tracing::info!(
        "the title's changes of memory told to this side (VICTORY_TOLD_WATCH), since the last line: {} calls, {:.1} ms in all ({} over {} ms, the longest {:.1} ms); by step, ms: {}",
        t[0],
        t[1] as f64 / 1000.0,
        t[2],
        over_ms(),
        t[3] as f64 / 1000.0,
        if steps.is_empty() {
            "none over 0.5".to_string()
        } else {
            steps.join(", ")
        },
    );
}

/// The thread that looks, started with the first call.
fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-told-watch".into())
            .spawn(|| {
                let looked = std::panic::catch_unwind(watch);
                if looked.is_err() {
                    tracing::warn!(
                        "the thread that looks at the title's changes of memory ended on a panic"
                    );
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread to look at the title's changes of memory");
        }
    });
}

/// What the process has had: page faults, working set, and the PC's free memory.
fn memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (
        u64::from(c.PageFaultCount),
        c.WorkingSetSize as u64,
        m.ullAvailPhys,
    )
}

/// What decides what a call that stands waits for.
fn context(stood_ms: u64, faults_then: u64) -> String {
    let (faults, working, free) = memory();
    let (waits, why, since) = crate::host::waiting();
    let now = crate::stuck::clock_ms();
    let landing = if waits == 0 {
        "no thread waits for a landing".to_string()
    } else {
        format!(
            "{waits} thread(s) wait for landings (the last for {why}, {} ms so far)",
            now.saturating_sub(since)
        )
    };
    format!(
        "{} units owed (VICTORY_LAND_LAZY / VICTORY_LAND_OWN: 0 means land_range has nothing to wait for); {landing}; {} page faults of the process since the call began ({:.0} a second); working set {} MB, free memory {} MB",
        crate::land::owed::owed_now(),
        faults.saturating_sub(faults_then),
        faults.saturating_sub(faults_then) as f64 * 1000.0 / stood_ms.max(1) as f64,
        working >> 20,
        free >> 20,
    )
}

fn watch() {
    // The page faults of the last four seconds, by clock.
    let mut faults: std::collections::VecDeque<(u64, u64)> = std::collections::VecDeque::new();
    loop {
        std::thread::sleep(Duration::from_millis(20));
        let now = crate::stuck::clock_ms();
        faults.push_back((now, memory().0));
        while faults.len() > 200 {
            faults.pop_front();
        }
        for slot in &TABLE {
            let since = slot.since.load(Relaxed);
            if since == 0 {
                continue;
            }
            let stood = now.saturating_sub(since);
            let said = slot.said.load(Relaxed);
            let step = (slot.step.load(Relaxed) as usize).min(STEPS - 1);
            if said == 0 && stood >= over_ms() {
                slot.said.store(1, Relaxed);
                let then = faults
                    .iter()
                    .find(|&&(t, _)| t + 20 >= since)
                    .map_or(0, |&(_, f)| f);
                tracing::warn!(
                    "a change of title memory ({}) has stood {stood} ms, now in {} (thread {}): {}",
                    Kind::name(slot.kind.load(Relaxed)),
                    NAMES[step],
                    slot.tid.load(Relaxed),
                    context(stood, then),
                );
            }
            let dump = dump_ms();
            if said < 2 && dump != 0 && stood >= dump && slot.since.load(Relaxed) == since {
                slot.said.store(2, Relaxed);
                crate::stuck::dump(&format!(
                    "a change of title memory has stood {stood} ms in {}",
                    NAMES[step]
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The watch is off unless `VICTORY_TOLD_WATCH=1`: unset, `0`, empty and anything else leave it off.
    #[test]
    fn the_watch_is_off_by_default_and_on_only_with_one() {
        use std::ffi::OsStr;
        assert!(!on_by(None));
        assert!(!on_by(Some(OsStr::new("0"))));
        assert!(!on_by(Some(OsStr::new(""))));
        assert!(!on_by(Some(OsStr::new("true"))));
        assert!(on_by(Some(OsStr::new("1"))));
    }

    /// The steps add up to the call, a nested begin is nothing, and the slot is free again after.
    #[test]
    fn a_record_adds_its_steps_and_frees_its_slot() {
        let slot_of = || MINE.with(|m| m.slot.get());
        {
            let outer = begin(Kind::Remapped);
            assert!(outer.on);
            let slot = slot_of();
            assert_ne!(slot, NONE);
            assert_ne!(TABLE[slot].since.load(Relaxed), 0);
            let inner = begin(Kind::Unmapping);
            assert!(!inner.on, "a call inside a call is the outer's");
            drop(inner);
            assert_eq!(
                slot_of(),
                slot,
                "the inner one left the outer's record alone"
            );
            mark(Step::Guards);
            std::thread::sleep(Duration::from_millis(15));
            mark(Step::Open);
            let (spent, step) = MINE.with(|m| (m.us[Step::Guards as usize].get(), m.step.get()));
            assert!(
                spent >= 14_000,
                "the 15 ms are in the guards' step: {spent} us"
            );
            assert_eq!(step, Step::Open as usize);
            assert_eq!(TABLE[slot].step.load(Relaxed), Step::Open as u32);
        }
        assert_eq!(slot_of(), NONE);
        // Another thread has its own record, and frees its slot.
        let slot = std::thread::spawn(|| {
            let mine = begin(Kind::Unmapping);
            assert!(mine.on);
            let slot = MINE.with(|m| m.slot.get());
            drop(mine);
            assert_eq!(
                MINE.with(|m| m.slot.get()),
                NONE,
                "the thread has no call open after it"
            );
            slot
        })
        .join()
        .unwrap();
        assert!(slot < SLOTS);
    }

    /// A mark with no record open is nothing.
    #[test]
    fn a_mark_with_no_call_open_is_nothing() {
        mark(Step::Open);
        found(&crate::land::urgent::Found {
            units: 3,
            ..Default::default()
        });
        MINE.with(|m| {
            assert_eq!(m.slot.get(), NONE);
            assert_eq!(m.found.get(), [0; 3]);
        });
    }

    /// The units a look found go to the record of the thread that looked.
    #[test]
    fn what_the_landing_found_goes_to_the_call_in_progress() {
        let _told = begin(Kind::Remapped);
        found(&crate::land::urgent::Found {
            units: 3,
            here: 2,
            waited: 1,
            here_us: 5,
            waited_us: 6,
        });
        found(&crate::land::urgent::Found {
            units: 1,
            here: 1,
            waited: 0,
            here_us: 1,
            waited_us: 0,
        });
        assert_eq!(MINE.with(|m| m.found.get()), [4, 3, 1]);
    }

    /// The cause by the longest step.
    #[test]
    fn the_cause_is_the_step_the_time_is_in() {
        let mut us = [0u64; STEPS];
        us[Step::Land as usize] = 900_000;
        let waited = cause(&us, [4, 3, 1], 1_000_000);
        assert!(
            waited.contains("waited for another thread's landing of 1 of 4"),
            "{waited}"
        );
        let landed = cause(&us, [2, 2, 0], 1_000_000);
        assert!(landed.contains("landed 2 owed units itself"), "{landed}");
        let nothing = cause(&us, [0, 0, 0], 1_000_000);
        assert!(nothing.contains("nothing owed"), "{nothing}");
        let mut us = [0u64; STEPS];
        us[Step::Guards as usize] = 700_000;
        assert!(cause(&us, [0, 0, 0], 1_000_000).contains("guards' stripes"));
        let mut us = [0u64; STEPS];
        us[Step::Views as usize] = 700_000;
        assert!(cause(&us, [0, 0, 0], 1_000_000).contains("table's lock"));
        // Short steps, a long call: not in any of them.
        let us = [100_000u64; STEPS];
        assert!(cause(&us, [0, 0, 0], 2_000_000).starts_with("none"));
    }
}

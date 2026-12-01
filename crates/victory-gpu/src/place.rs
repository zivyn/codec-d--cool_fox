//! Where the threads run on a 6 core / 12 thread machine, and at what priority: `VICTORY_PLACE=<mode>`.
//!
//! The frame is the longer of a few threads: the lane (`victory-submit`), and the one or two of the title's 28 threads
//! that carry most of its work (0.4-0.55 core each, the rest of them under 0.3). Everything else (the list translators,
//! the helpers, the pipeline pool: ~7 cores of work between them) runs for them. On a machine with two logical
//! processors to a core, a thread whose sibling is busy runs at 60-70 % of its speed, and nothing in the system knows
//! which threads the frame waits for. This module tells it, with the system's own soft hints: CPU sets
//! (`SetThreadSelectedCpuSets`, `SetProcessDefaultCpuSets`: the scheduler prefers them and never lets a thread wait for
//! a processor outside them to be free when none of them is), and priorities.
//!
//! A thread (`victory-place`, 2 s a tick, a walk of the process's ~140 threads and two system calls for each thread
//! it touches) does the work, and reads `VICTORY_PLACE` at each tick, so the A/B flips it
//! (`VICTORY_AB=10,VICTORY_PLACE=3`; the A phase is 0):
//!
//! | mode | what |
//! |---|---|
//! | 0 | nothing; what an earlier mode set is put back |
//! | 1 | priorities only: the threads that translate lists are one level below the title's (`VICTORY_LIST_NICE=1` for them), the lane at the highest (`VICTORY_LANE_HIGH=1`) |
//! | 2 | 1 + the lane has a core to itself (both logical processors: the sibling stands idle); every other thread, the title's included, runs on the other cores |
//! | 3 | 2 + the title's critical threads (`VICTORY_PLACE_TITLE`, 2) each get one core's first logical processor; the sibling stays open to the rest, at the lower priority |
//! | 4 | 2 + the title's critical threads each get a whole core, the sibling reserved: the rest runs on what is left (6 logical processors of 12 at two critical threads) |
//! | 5 | 3 + the helpers the lane waits for run at the normal priority and not above it |
//! | 6 | 3 + the threads of ours that do memory-bound or heavy work (the helpers, the list translators, the pipeline pool) are kept off the processors that share a core with a critical title thread: its sibling is left to the title's own other threads and to the light ones (`keep_off`) |
//! | 7 | title first (`placefirst`): no priority is touched. The lane has a core to itself while it is on the path (`VICTORY_SMT_LANE`); the K critical title threads (`VICTORY_PLACE_TITLE`) and the thread that presents share a pool, the first processor of K other cores, whose siblings the heavy threads of ours (helpers, lists, pipelines) never use; the pool shrinks before the heavy threads have fewer than four processors; `VICTORY_SMT_ECO` (live) also marks the list translators and pipeline workers EcoQoS (`ThreadPowerThrottling`). The plan is logged at start-up and at each change; if the system refuses the sets three looks in a row, mode 7 puts everything back and stays off |
//! | 8 | reserve (`reserve`): the lane has a whole core (both logical processors: its own set; nobody else's default set holds either), chosen outside every pin the title's threads have (the title pins its eight job workers to processors 0 to 7: cores 0 to 3), so no hard affinity can bring a title thread onto it; the lane at `HIGHEST` as in modes 1 to 6; nothing else gets a set or a priority; a title thread that is ready and runs nothing for two looks ends it for ten ticks |
//!
//! The title's critical threads are found by how much processor time they ran (a moving average over ticks, so one
//! busy second does not move them), and a thread keeps its place until another is clearly busier (1.5 times) or it falls
//! out of the first `2 x VICTORY_PLACE_TITLE`. The lane's core is the one it was last seen on (a sample taken at each
//! submission it serves) unless that is the first core, where the system's interrupts land: then the last core.
//!
//! No thread is starved: the sets of everything but the lane and the critical threads always hold at least four
//! logical processors (the mode is left off if the machine cannot give that), a thread that is ready and does not run for
//! two ticks in a row among those that were put below the title's (the lists, the helpers of mode 5) ends the lowering for
//! ten ticks, and nothing here takes a lock. A machine with fewer than three cores is left alone.
//!
//! The diagnostics build also writes, every 10 s, what each of the busiest threads is: its ideal processor, its priority,
//! and the logical processors it was seen on (a sample where the lane serves a submission, a list translator takes a
//! recording, the title faults on a guarded block), with the load of the sibling of each (from the system's per processor
//! times). That is the data that says whether the frame's time moves with where the lane and the title's busy threads land.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use crate::placefirst;
use crate::sched::CpuSet;
use crate::threadcpu::census::{self, Kind, Row};
use crate::threadcpu::switches;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessorNumber, GetCurrentThreadId, GetThreadIdealProcessorEx,
    GetThreadPriority, OpenThread, SetProcessDefaultCpuSets, SetThreadInformation,
    SetThreadPriority, SetThreadSelectedCpuSets, THREAD_POWER_THROTTLING_CURRENT_VERSION,
    THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_NORMAL,
    THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    ThreadPowerThrottling,
};

// ---------------------------------------------------------------------------------------------------------------------
// The machine: physical cores and their logical processors.

/// A physical core as the system's table of cores says it (`GetLogicalProcessorInformationEx`, `RelationProcessorCore`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PhysCore {
    /// The logical processors of the core (bit `n` is processor `n` of group 0).
    pub mask: u64,
    /// The core has more than one logical processor (`LTP_PC_SMT`).
    pub smt: bool,
    pub efficiency: u8,
}

fn rd16(buf: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(buf.get(at..at + 2)?.try_into().ok()?))
}

fn rd32(buf: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?))
}

fn rd64(buf: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(buf.get(at..at + 8)?.try_into().ok()?))
}

/// The cores in a buffer of `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` records (x64 layout: relationship and size, then
/// `PROCESSOR_RELATIONSHIP`: flags at 8, efficiency class at 9, group count at 30, the first group's mask at 32 and its
/// group at 40). Records of another kind, of another group than 0, and a record cut short are left out.
pub(crate) fn parse_cores(buf: &[u8]) -> Vec<PhysCore> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const LTP_PC_SMT: u8 = 1;
    let mut cores = Vec::new();
    let mut at = 0usize;
    while let (Some(relation), Some(size)) = (rd32(buf, at), rd32(buf, at + 4)) {
        let size = size as usize;
        if size < 8 || at + size > buf.len() {
            break;
        }
        if relation == RELATION_PROCESSOR_CORE && size >= 48 {
            let record = &buf[at..at + size];
            let groups = rd16(record, 30).unwrap_or(0);
            if let (true, Some(mask), Some(group)) =
                (groups >= 1, rd64(record, 32), rd16(record, 40))
                && group == 0
                && mask != 0
            {
                cores.push(PhysCore {
                    mask,
                    smt: record[8] & LTP_PC_SMT != 0,
                    efficiency: record[9],
                });
            }
        }
        at += size;
    }
    cores
}

/// The system's cores (none when the call is not there or fails).
pub(crate) fn os_cores() -> Vec<PhysCore> {
    use windows_sys::Win32::System::SystemInformation::GetLogicalProcessorInformationEx;
    let mut bytes = 0u32;
    // SAFETY: a size query (the call fails with the size it needs).
    unsafe { GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut bytes) };
    if bytes == 0 {
        return Vec::new();
    }
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8)];
    // SAFETY: the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(0, buffer.as_mut_ptr().cast(), &mut bytes) };
    if ok == 0 {
        return Vec::new();
    }
    let len = (bytes as usize).min(buffer.len() * 8);
    // SAFETY: `len` bytes of the buffer were written by the call.
    let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), len) };
    parse_cores(bytes)
}

/// A physical core and its logical processors, as processor sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Core {
    pub index: u8,
    /// Sorted by logical processor.
    pub sets: Vec<CpuSet>,
}

impl Core {
    pub(crate) fn ids(&self) -> Vec<u32> {
        self.sets.iter().map(|s| s.id).collect()
    }
}

/// The cores, each with its logical processors, by core. When the system's table of cores covers every processor set,
/// a core is one of its masks (and the siblings are the processors in it); otherwise the core index the sets carry.
pub(crate) fn topology(sets: &[CpuSet], cores: &[PhysCore]) -> Vec<Core> {
    let in_mask = |c: &PhysCore, logical: u8| logical < 64 && (c.mask >> logical) & 1 == 1;
    let covered = !cores.is_empty()
        && sets
            .iter()
            .all(|s| cores.iter().any(|c| in_mask(c, s.logical)));
    let mut out: Vec<Core> = Vec::new();
    for s in sets {
        let key = if covered {
            cores
                .iter()
                .position(|c| in_mask(c, s.logical))
                .unwrap_or(0) as u8
        } else {
            s.core
        };
        match out.iter_mut().find(|c| c.index == key) {
            Some(c) => c.sets.push(*s),
            None => out.push(Core {
                index: key,
                sets: vec![*s],
            }),
        }
    }
    out.sort_by_key(|c| c.index);
    for c in &mut out {
        c.sets.sort_by_key(|s| s.logical);
    }
    out
}

/// The core that logical processor `logical` belongs to.
pub(crate) fn core_of(topo: &[Core], logical: u8) -> Option<u8> {
    topo.iter()
        .find(|c| c.sets.iter().any(|s| s.logical == logical))
        .map(|c| c.index)
}

/// The other logical processors of the core of `logical`.
pub(crate) fn siblings(topo: &[Core], logical: u8) -> Vec<u8> {
    topo.iter()
        .find(|c| c.sets.iter().any(|s| s.logical == logical))
        .map(|c| {
            c.sets
                .iter()
                .filter(|s| s.logical != logical)
                .map(|s| s.logical)
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------------------------------
// The plan.

/// What a mode asks of the machine.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct Layout {
    /// The lane's core and its processor sets (empty: nothing is set).
    pub lane: (Option<u8>, Vec<u32>),
    /// For each critical thread, in the order they were given: its core and its sets.
    pub crit: Vec<(u8, Vec<u32>)>,
    /// What every other thread runs on (none: the process has no default).
    pub rest: Option<Vec<u32>>,
}

/// The fewest logical processors the others are left with (on a machine of fewer than eight, half of them).
pub(crate) const LEAST_REST: usize = 4;

/// The layout of `mode` for `want` critical threads. `lane_core` is where the lane was last seen, `hints[i]` where critical
/// thread `i` was placed before (it keeps the core when it still can). `None`: the machine is too small (fewer than three
/// cores, or the others would have fewer than [`LEAST_REST`] logical processors) and nothing is set. Modes 0 and 1 set
/// nothing and are `Some(default)`.
pub(crate) fn layout(
    topo: &[Core],
    mode: u32,
    want: usize,
    lane_core: Option<u8>,
    hints: &[Option<u8>],
) -> Option<Layout> {
    if mode < 2 {
        return Some(Layout::default());
    }
    if topo.len() < 3 {
        return None;
    }
    let first = topo[0].index;
    let last = topo[topo.len() - 1].index;
    let lane = lane_core
        .filter(|c| *c != first && topo.iter().any(|t| t.index == *c))
        .unwrap_or(last);
    let whole = mode == 4;
    let wants = if mode >= 3 { want } else { 0 };
    // The cores the critical threads may have: not the first, not the lane's; whole cores must leave the others two.
    let candidates: Vec<u8> = topo
        .iter()
        .rev()
        .map(|c| c.index)
        .filter(|c| *c != first && *c != lane)
        .collect();
    let room = if whole {
        topo.len().saturating_sub(3)
    } else {
        candidates.len()
    };
    let n = wants.min(room).min(candidates.len());
    let mut taken: Vec<u8> = Vec::new();
    let mut cores: Vec<Option<u8>> = vec![None; n];
    // Hints first, so that a thread that has a core keeps it.
    for (i, slot) in cores.iter_mut().enumerate() {
        if let Some(Some(h)) = hints.get(i)
            && candidates.contains(h)
            && !taken.contains(h)
        {
            *slot = Some(*h);
            taken.push(*h);
        }
    }
    for slot in cores.iter_mut().filter(|s| s.is_none()) {
        let next = candidates.iter().find(|c| !taken.contains(c))?;
        taken.push(*next);
        *slot = Some(*next);
    }
    let core = |index: u8| topo.iter().find(|c| c.index == index);
    let lane_sets = core(lane)?.ids();
    let mut crit = Vec::new();
    let mut crit_first: Vec<u32> = Vec::new();
    for c in cores.into_iter().flatten() {
        let t = core(c)?;
        let sets = if whole { t.ids() } else { vec![t.sets[0].id] };
        crit_first.push(t.sets[0].id);
        crit.push((c, sets));
    }
    let rest: Vec<u32> = topo
        .iter()
        .filter(|c| c.index != lane && !(whole && taken.contains(&c.index)))
        .flat_map(|c| c.sets.iter())
        .map(|s| s.id)
        .filter(|id| whole || !crit_first.contains(id))
        .collect();
    let logical: usize = topo.iter().map(|c| c.sets.len()).sum();
    if rest.len() < LEAST_REST.min(logical / 2) {
        return None;
    }
    Some(Layout {
        lane: (Some(lane), lane_sets),
        crit,
        rest: Some(rest),
    })
}

/// The processors the heavy threads of ours keep to in mode 6: `rest` without `siblings` (the other logical processors of
/// the cores the critical title threads have). `None` when there are no siblings to keep off, or the heavy threads would be
/// left with fewer than [`LEAST_REST`] processors (they would starve: better the sibling shared than a thread without room).
pub(crate) fn keep_off(rest: &[u32], siblings: &[u32]) -> Option<Vec<u32>> {
    if siblings.is_empty() {
        return None;
    }
    let kept: Vec<u32> = rest.iter().copied().filter(|id| !siblings.contains(id)).collect();
    (kept.len() >= LEAST_REST && kept.len() < rest.len()).then_some(kept)
}

/// The title's critical threads for the next tick: those of `prev` that are still among the `2 k` busiest and above
/// `floor` (cores), then the busiest others up to `k`; and a thread more than 1.5 times busier than the weakest member
/// takes its place. `load` is the moving average of each thread's cores.
pub(crate) fn pick_critical(prev: &[u32], load: &[(u32, f64)], k: usize, floor: f64) -> Vec<u32> {
    let mut sorted = load.to_vec();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let of = |tid: u32| sorted.iter().find(|s| s.0 == tid).map_or(0.0, |s| s.1);
    let mut out: Vec<u32> = prev
        .iter()
        .copied()
        .filter(|t| sorted.iter().take(2 * k).any(|s| s.0 == *t) && of(*t) >= floor)
        .collect();
    out.truncate(k);
    for (tid, cores) in &sorted {
        if out.len() >= k {
            break;
        }
        if *cores >= floor && !out.contains(tid) {
            out.push(*tid);
        }
    }
    if out.len() == k
        && let Some(best) = sorted.iter().find(|s| !out.contains(&s.0) && s.1 >= floor)
        && let Some(weakest) = out.iter().copied().min_by(|a, b| of(*a).total_cmp(&of(*b)))
        && best.1 > 1.5 * of(weakest)
    {
        let at = out.iter().position(|t| *t == weakest).unwrap_or(0);
        out[at] = best.0;
    }
    out
}

/// A thread that is ready for a processor and has run nothing is starved when it has been for [`STARVED_LOOKS`] looks in a
/// row.
#[derive(Default)]
pub(crate) struct Starve {
    waiting: HashMap<u32, u32>,
}

pub(crate) const STARVED_LOOKS: u32 = 2;

impl Starve {
    /// One look at a thread: whether the system says it is ready, and the ms of processor time it ran since the look before.
    /// True when it is starved.
    pub(crate) fn look(&mut self, tid: u32, ready: bool, ran_ms: f64) -> bool {
        if ready && ran_ms < 0.5 {
            let n = self.waiting.entry(tid).or_insert(0);
            *n += 1;
            *n >= STARVED_LOOKS
        } else {
            self.waiting.remove(&tid);
            false
        }
    }
}

/// What a thread is to the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Lane,
    Title,
    /// Translates the title's lists: nothing waits for it.
    Lists,
    /// Compiles pipelines in the background.
    Pipelines,
    /// Does work that the lane waits for.
    Helper,
    Other,
}

/// The class of a thread by the group the census put it in.
pub(crate) fn class_of(group: &str, kind: Kind) -> Class {
    const HELPERS: &[&str] = &[
        "victory-wide",
        "victory-land",
        "victory-under",
        "victory-records",
        "victory-relay",
        "victory-late-wait",
        "victory-heap-sync",
        "victory-aside",
        "victory-views",
        "victory-ask-aside",
        "victory-front",
        "victory-prefetch",
        "victory-card-awake",
    ];
    match (kind, group) {
        (Kind::Title, _) => Class::Title,
        (Kind::Ours, "victory-submit") => Class::Lane,
        (Kind::Ours, "victory-list") => Class::Lists,
        (Kind::Ours, "victory-pipelines") => Class::Pipelines,
        (Kind::Ours, g) if HELPERS.contains(&g) => Class::Helper,
        _ => Class::Other,
    }
}

/// The mode that puts the title first ([`crate::placefirst`]).
pub(crate) const TITLE_FIRST: u32 = 7;
/// The mode that reserves a whole core for the lane, outside the title's pins ([`crate::reserve`]).
pub(crate) const RESERVE: u32 = 8;

/// `VICTORY_PLACE`'s value: a whole number, 0 when it is not one.
pub(crate) fn parse_mode(text: Option<&str>) -> u32 {
    text.and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
        .min(RESERVE)
}

/// The mode now (the A/B may flip it).
fn mode_live() -> u32 {
    crate::ab::live_value!("VICTORY_PLACE", u32, |t: Option<&str>| parse_mode(t))
}

// ---------------------------------------------------------------------------------------------------------------------
// What the other threads ask: the mode the placer has applied, and whether the lists go below.

static MODE: AtomicU32 = AtomicU32::new(0);
static NICE: AtomicU32 = AtomicU32::new(0);

/// The mode the placer has applied (0: none, or the placer is not running).
pub(crate) fn mode() -> u32 {
    MODE.load(Relaxed)
}

/// Levels below the title's that the list translators should run at on account of `VICTORY_PLACE` (0 or 1).
pub(crate) fn list_nice() -> u32 {
    NICE.load(Relaxed)
}

// ---------------------------------------------------------------------------------------------------------------------
// Where threads were seen: a count of logical processors for each thread that calls [`note_cpu`].

const CPUS: usize = 32;
const SLOTS: usize = 128;

struct Hist {
    tid: AtomicU32,
    last: AtomicU32,
    seen: [AtomicU32; CPUS],
}

impl Hist {
    const fn new() -> Self {
        Self {
            tid: AtomicU32::new(0),
            last: AtomicU32::new(u32::MAX),
            seen: [const { AtomicU32::new(0) }; CPUS],
        }
    }
}

/// The table of the threads that were seen: a slot to each, taken once and kept (a thread that says where it is
/// finds its slot in its own thread-local). It is a type so that a test can have a table of its own: the process's
/// table is shared by every test that has a thread in it, and fills up (a thread keeps its slot for good) when many
/// of them have run.
struct Table {
    hists: [Hist; SLOTS],
    next: AtomicUsize,
}

impl Table {
    const fn new() -> Self {
        Self {
            hists: [const { Hist::new() }; SLOTS],
            next: AtomicUsize::new(0),
        }
    }

    /// The calling thread says which logical processor it is on; `mine` is its own thread-local, 0: not yet, 255: no
    /// slot left, otherwise slot + 1.
    fn note(&self, mine: &Cell<u8>) {
        let slot = match mine.get() {
            255 => return,
            0 => {
                let n = self.next.fetch_add(1, Relaxed);
                if n >= SLOTS || n >= 254 {
                    mine.set(255);
                    return;
                }
                // SAFETY: a plain query.
                self.hists[n]
                    .tid
                    .store(unsafe { GetCurrentThreadId() }, Relaxed);
                mine.set(n as u8 + 1);
                n
            }
            s => usize::from(s) - 1,
        };
        // SAFETY: a plain query.
        let cpu = unsafe { GetCurrentProcessorNumber() };
        let h = &self.hists[slot];
        h.seen[(cpu as usize).min(CPUS - 1)].fetch_add(1, Relaxed);
        h.last.store(cpu, Relaxed);
    }

    fn of(&self, tid: u32) -> Option<&Hist> {
        let used = self.next.load(Relaxed).min(SLOTS);
        self.hists[..used]
            .iter()
            .rev()
            .find(|h| h.tid.load(Relaxed) == tid)
    }

    /// The samples of thread `tid` since the last time, and where it was last seen.
    fn take(&self, tid: u32) -> Option<([u32; CPUS], Option<u32>)> {
        let h = self.of(tid)?;
        let mut out = [0u32; CPUS];
        for (o, s) in out.iter_mut().zip(&h.seen) {
            *o = s.swap(0, Relaxed);
        }
        let last = h.last.load(Relaxed);
        Some((out, (last != u32::MAX).then_some(last)))
    }
}

static TABLE: Table = Table::new();

thread_local! {
    static SLOT: Cell<u8> = const { Cell::new(0) };
}

/// The calling thread says which logical processor it is on (a thread-local, a query of the processor number and two
/// relaxed stores: at the places where the lane serves a submission, a list translator takes a recording, the title
/// faults on a guarded block).
pub(crate) fn note_cpu() {
    SLOT.with(|s| TABLE.note(s));
}

fn hist_of(tid: u32) -> Option<&'static Hist> {
    TABLE.of(tid)
}

/// The samples of thread `tid` since the last time, and where it was last seen.
fn take_hist(tid: u32) -> Option<([u32; CPUS], Option<u32>)> {
    TABLE.take(tid)
}

/// The thread that calls the title's `Present` (0: none yet): its job-graph waits are the title's frame, so mode 7 gives
/// it the pool of the critical threads (it runs little, and has to run at once when its wait ends).
static PRESENT_TID: AtomicU32 = AtomicU32::new(0);

/// The calling thread presents the title's frame (a thread id and one compare each frame).
pub(crate) fn note_present() {
    // SAFETY: a plain query.
    let tid = unsafe { GetCurrentThreadId() };
    if PRESENT_TID.load(Relaxed) != tid {
        PRESENT_TID.store(tid, Relaxed);
    }
}

fn present_tid() -> u32 {
    PRESENT_TID.load(Relaxed)
}

/// Where a thread was seen, most often first: `cpu7 62%, cpu6 30%`.
pub(crate) fn hist_text(seen: &[u32], top: usize) -> String {
    let total: u64 = seen.iter().map(|n| u64::from(*n)).sum();
    if total == 0 {
        return "no samples".to_string();
    }
    let mut by: Vec<(usize, u32)> = seen
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, n)| *n > 0)
        .collect();
    by.sort_by_key(|a| std::cmp::Reverse(a.1));
    let parts: Vec<String> = by
        .iter()
        .take(top)
        .map(|(cpu, n)| format!("cpu{cpu} {:.0}%", f64::from(*n) * 100.0 / total as f64))
        .collect();
    format!("{} of {total}", parts.join(", "))
}

/// How busy the siblings of the processors a thread was seen on were, on average over its samples (`busy[cpu]` is the load
/// of a logical processor, 0..1): the chance that the thread ran next to a busy thread, when the processors are as busy as
/// they were over the window.
pub(crate) fn sibling_busy(topo: &[Core], seen: &[u32], busy: &[f64]) -> Option<f64> {
    let mut sum = 0.0;
    let mut total = 0.0;
    for (cpu, n) in seen.iter().enumerate().filter(|(_, n)| **n > 0) {
        let sib = siblings(topo, cpu as u8);
        if sib.is_empty() {
            continue;
        }
        let load = sib
            .iter()
            .map(|s| busy.get(usize::from(*s)).copied().unwrap_or(0.0))
            .sum::<f64>()
            / sib.len() as f64;
        sum += load * f64::from(*n);
        total += f64::from(*n);
    }
    (total > 0.0).then(|| sum / total)
}

/// The busy fraction of each logical processor between two readings of `(idle, total)` times.
pub(crate) fn busy_between(before: &[(u64, u64)], now: &[(u64, u64)]) -> Vec<f64> {
    now.iter()
        .zip(before)
        .map(|(n, b)| {
            let total = n.1.saturating_sub(b.1) as f64;
            if total <= 0.0 {
                0.0
            } else {
                (1.0 - n.0.saturating_sub(b.0) as f64 / total).clamp(0.0, 1.0)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// The system calls.

/// `(idle, kernel + user)` of each logical processor since the boot, 100 ns (`SystemProcessorPerformanceInformation`).
pub(crate) fn cpu_times() -> Option<Vec<(u64, u64)>> {
    const SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION: u32 = 8;
    const RECORD: usize = 48;
    let call = switches::query()?;
    let mut buf = vec![0u8; RECORD * 256];
    let mut needed = 0u32;
    // SAFETY: the buffer is as long as the length given.
    let status = unsafe {
        call(
            SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION,
            buf.as_mut_ptr(),
            buf.len() as u32,
            &mut needed,
        )
    };
    if status < 0 {
        return None;
    }
    let n = (needed as usize).min(buf.len()) / RECORD;
    Some(
        (0..n)
            .map(|i| {
                let at = i * RECORD;
                let idle = rd64(&buf, at).unwrap_or(0);
                let kernel = rd64(&buf, at + 8).unwrap_or(0);
                let user = rd64(&buf, at + 16).unwrap_or(0);
                (idle, kernel + user)
            })
            .collect(),
    )
}

/// A thread of this process opened for what the placer does to it; closed when dropped.
struct Opened(HANDLE);

impl Opened {
    fn new(tid: u32) -> Option<Self> {
        // SAFETY: a thread of this process, opened with the rights named.
        let h = unsafe {
            OpenThread(
                THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_INFORMATION,
                0,
                tid,
            )
        };
        (!h.is_null()).then_some(Self(h))
    }

    fn set_sets(&self, ids: &[u32]) -> bool {
        // SAFETY: a thread handle of ours and a list of the system's own ids (none: the process's default again).
        unsafe { SetThreadSelectedCpuSets(self.0, ids.as_ptr(), ids.len() as u32) != 0 }
    }

    fn set_priority(&self, level: i32) -> bool {
        // SAFETY: a thread handle of ours.
        unsafe { SetThreadPriority(self.0, level) != 0 }
    }

    fn priority(&self) -> i32 {
        // SAFETY: a thread handle of ours.
        unsafe { GetThreadPriority(self.0) }
    }

    fn ideal(&self) -> Option<u8> {
        let mut p = windows_sys::Win32::System::Kernel::PROCESSOR_NUMBER {
            Group: 0,
            Number: 0,
            Reserved: 0,
        };
        // SAFETY: a thread handle of ours and an out structure.
        if unsafe { GetThreadIdealProcessorEx(self.0, &mut p) } != 0 {
            return (p.Group == 0).then_some(p.Number);
        }
        // (The same from the system's own call, `ThreadIdealProcessorEx` = 33, when the first says no.)
        // SAFETY: a thread handle of ours; the call writes one structure of the size given.
        let status = unsafe {
            windows_sys::Wdk::System::Threading::NtQueryInformationThread(
                self.0,
                33,
                (&raw mut p).cast(),
                size_of::<windows_sys::Win32::System::Kernel::PROCESSOR_NUMBER>() as u32,
                std::ptr::null_mut(),
            )
        };
        (status >= 0 && p.Group == 0).then_some(p.Number)
    }
}

impl Drop for Opened {
    fn drop(&mut self) {
        // SAFETY: opened in `new`.
        unsafe { CloseHandle(self.0) };
    }
}

/// What a thread's scheduling is at this moment: its priority and base priority, its affinity mask and its ideal processor
/// (`None`: the thread is gone or says nothing). For the lines that say what the title does with its threads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Attrs {
    pub priority: i32,
    pub base: i32,
    pub affinity: usize,
    pub ideal: Option<u8>,
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

pub(crate) fn thread_attrs(tid: u32) -> Option<Attrs> {
    // SAFETY: a thread of this process, opened for reading.
    let handle = unsafe { OpenThread(THREAD_QUERY_INFORMATION, 0, tid) };
    if handle.is_null() {
        return None;
    }
    let t = Opened(handle);
    let mut info = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: a thread handle of ours; the call writes one structure of the size given.
    let status = unsafe {
        windows_sys::Wdk::System::Threading::NtQueryInformationThread(
            t.0,
            0,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status < 0 {
        return None;
    }
    Some(Attrs {
        priority: t.priority(),
        base: info.base_priority,
        affinity: info.affinity,
        ideal: t.ideal(),
    })
}

fn set_process_default(ids: &[u32]) -> bool {
    // SAFETY: this process, and a list of the system's own ids (none: any processor).
    unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_ptr(), ids.len() as u32) != 0 }
}

/// EcoQoS (`ThreadPowerThrottling`, execution speed) for a thread of ours: on, or the system's own choice again. False when
/// the thread is gone or the system does not take the call.
fn set_eco(tid: u32, on: bool) -> bool {
    // SAFETY: a thread of this process, opened with the right the call needs.
    let handle = unsafe {
        OpenThread(
            THREAD_SET_INFORMATION | THREAD_SET_LIMITED_INFORMATION,
            0,
            tid,
        )
    };
    if handle.is_null() {
        return false;
    }
    let t = Opened(handle);
    let bit = if on {
        THREAD_POWER_THROTTLING_EXECUTION_SPEED
    } else {
        0
    };
    let state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: bit,
        StateMask: bit,
    };
    // SAFETY: a thread handle of ours and the one structure the class takes.
    unsafe {
        SetThreadInformation(
            t.0,
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        ) != 0
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The thread.

fn env_number(name: &str, default: u64, least: u64, most: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
        .clamp(least, most)
}

/// Ticks between the diagnostic lines.
const REPORT_EVERY: u64 = 5;
/// Ticks that the lowering stays off after a starved thread.
const RELIEF_TICKS: u64 = 5;
/// Ticks between two looks at the affinity of the title's threads (mode 8; the title pins its threads at start-up).
const PIN_EVERY: u64 = 5;
/// `VICTORY_RESERVE_TC`: the priority a title thread has to have (`THREAD_PRIORITY_TIME_CRITICAL` in this class) and the
/// processor time it has to use (cores, moving average) to be the thread that is given a processor of its own.
const TC_LEVEL: i32 = 15;
const TC_CORES: f64 = 0.5;

struct Placer {
    topo: Vec<Core>,
    cores: usize,
    /// Cores of the system's table with more than one logical processor, and kinds of core (efficiency classes) in it.
    smt_cores: usize,
    classes: usize,
    want_crit: usize,
    known: HashMap<u32, (String, Kind)>,
    last: HashMap<u32, (u64, u64)>,
    ema: HashMap<u32, f64>,
    /// The critical threads and the core each has now.
    crit: Vec<(u32, Option<u8>)>,
    /// Threads that have a set of their own from here.
    own_sets: HashSet<u32>,
    /// The priority each helper had before mode 5 took it down one level.
    lowered: HashMap<u32, i32>,
    reader: switches::Reader,
    starve: Starve,
    engaged: bool,
    ticks: u64,
    relief_until: u64,
    reliefs: u64,
    at: std::time::Instant,
    cpu_before: Vec<(u64, u64)>,
    refused: bool,
    /// The process has default sets from here.
    sets_on: bool,
    /// Mode 7: the cores the title pool had at the last look (kept while they can be), whether the lane has a core to
    /// itself (`VICTORY_SMT_LANE`: 0 never, 1 while on the path, 2 always) and the thread that presented.
    fast_cores: Vec<u8>,
    lane_own: bool,
    lane_policy: u8,
    pt: u32,
    /// The threads marked EcoQoS (`VICTORY_SMT_ECO`).
    eco: HashSet<u32>,
    /// Looks in a row at which the system refused the sets of mode 7; and mode 7 given up for this run.
    refused7: u32,
    off7: bool,
    /// What the last look of mode 7 said (it says it again only when it changes).
    said7: Option<String>,
    /// Mode 8: the affinity mask of each title thread (looked at again every [`PIN_EVERY`] ticks), the lane's core, and what
    /// the last look said.
    pins: HashMap<u32, u64>,
    pins_at: u64,
    res_core: Option<u8>,
    said8: Option<String>,
    /// Mode 8 with `VICTORY_RESERVE_TC`: the title's TIME_CRITICAL thread that runs a core, and the processor it was given.
    tc: Option<u32>,
    tc_set: Option<u32>,
    /// `VICTORY_TITLE_BOOST`: the title threads raised from normal priority, each with the level it had and the one it was given.
    boosted: HashMap<u32, Raised>,
    boost_said: u32,
    boost_level: i32,
    /// The level asked for that was last said to be capped (or refused) because of the lane's priority; -1: none.
    boost_capped_said: i32,
}

/// A title thread `VICTORY_TITLE_BOOST` raised: the priority it had and the one it was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Raised {
    was: i32,
    level: i32,
}

/// The level `VICTORY_TITLE_BOOST` may raise the title's threads to, whatever was asked: always below the lane's own
/// priority, so that a ready lane never shares a ready queue with a busy title thread (equal priorities round-robin, and
/// a lane that is ready would wait out a quantum). With `VICTORY_LANE_HIGH` the lane is HIGHEST (2), so the most is
/// ABOVE_NORMAL (1); without it the lane runs at normal priority and no raise is below it (0: refused).
fn boost_cap(asked: i32, lane_high: bool) -> i32 {
    let asked = asked.clamp(0, 2);
    if lane_high {
        asked.min(1)
    } else {
        0
    }
}

/// Whether a thread raised to `raised` may be put back: it has to be at the level it was given (the title may have set
/// another priority since; that one stays) and still a title thread (a thread of ours may have taken the tid).
fn put_back_due(current: i32, raised: Raised, still_title: bool) -> bool {
    still_title && current == raised.level
}

/// Puts `tid` back to the priority it had, if [`put_back_due`] says so. Whether the priority was written.
fn put_back(tid: u32, raised: Raised, still_title: bool) -> bool {
    if !still_title {
        return false;
    }
    let Some(t) = Opened::new(tid) else { return false };
    put_back_due(t.priority(), raised, true) && t.set_priority(raised.was)
}

impl Placer {
    fn new() -> Self {
        let sets = crate::sched::system_cpu_sets();
        let phys = os_cores();
        let topo = topology(&sets, &phys);
        let mut classes: Vec<u8> = phys.iter().map(|c| c.efficiency).collect();
        classes.sort_unstable();
        classes.dedup();
        Self {
            cores: topo.len(),
            smt_cores: phys.iter().filter(|c| c.smt).count(),
            classes: classes.len(),
            topo,
            want_crit: env_number("VICTORY_PLACE_TITLE", 2, 0, 4) as usize,
            known: HashMap::new(),
            last: HashMap::new(),
            ema: HashMap::new(),
            crit: Vec::new(),
            own_sets: HashSet::new(),
            lowered: HashMap::new(),
            reader: switches::Reader::default(),
            starve: Starve::default(),
            engaged: false,
            ticks: 0,
            relief_until: 0,
            reliefs: 0,
            at: std::time::Instant::now(),
            cpu_before: cpu_times().unwrap_or_default(),
            refused: false,
            sets_on: false,
            fast_cores: Vec::new(),
            lane_own: true,
            lane_policy: env_number("VICTORY_SMT_LANE", 1, 0, 2) as u8,
            pt: 0,
            eco: HashSet::new(),
            refused7: 0,
            off7: false,
            said7: None,
            pins: HashMap::new(),
            pins_at: 0,
            res_core: None,
            said8: None,
            tc: None,
            tc_set: None,
            boosted: HashMap::new(),
            boost_said: u32::MAX,
            boost_level: 0,
            boost_capped_said: -1,
        }
    }

    /// The machine and the plan mode 7 would make for it before any thread has been seen (the log at start-up).
    fn say_machine(&self) {
        tracing::info!(
            "placement at start (VICTORY_PLACE={} in the environment; the A/B may flip it): {}; {} of the cores have a second logical processor, {} kinds of core; critical title threads wanted {} (VICTORY_PLACE_TITLE); the lane's own core {} (VICTORY_SMT_LANE)",
            // (Not `mode_live`: the A/B may not have started, and the first read of a live value is kept.)
            parse_mode(std::env::var("VICTORY_PLACE").ok().as_deref()),
            placefirst::describe_machine(&self.topo),
            self.smt_cores,
            self.classes,
            self.want_crit,
            ["never", "while on the path", "always"][usize::from(self.lane_policy.min(2))]
        );
        match placefirst::plan(&self.topo, self.want_crit, None, self.lane_policy != 0, &[]) {
            Ok(plan) => tracing::info!(
                "placement at start: title first (VICTORY_PLACE={}) would be: {}",
                TITLE_FIRST,
                placefirst::describe(&self.topo, &plan)
            ),
            Err(why) => tracing::info!(
                "placement at start: title first (VICTORY_PLACE={}) is not possible here ({why}): it would set nothing",
                TITLE_FIRST
            ),
        }
    }

    /// `VICTORY_TITLE_BOOST=<n>` (live in an A/B; 1: one level, 2: two): the title's threads at normal priority run `n`
    /// levels above it, so that on a machine with every processor busy they are not behind the threads of ours that run at
    /// the level above (the helpers at 11, the translators of lists at 10 like the title's render side) when they are
    /// ready. The level is capped below the lane's ([`boost_cap`]: with the lane HIGHEST, 2 is taken as 1, and said once).
    /// The title's workers (12) and its TIME_CRITICAL thread are not touched; a thread the title gives another priority
    /// later is left as the title set it, also when the boost is put back ([`put_back_due`]). Off (0): every thread
    /// raised that is still at the level it was given is put back.
    fn boost_title(&mut self, rows: &[Row]) {
        let asked = crate::ab::live_value!("VICTORY_TITLE_BOOST", i32, |text| text
            .and_then(|t| t.trim().parse::<i32>().ok())
            .map_or(0, |n| n.clamp(0, 2)));
        let level = boost_cap(asked, crate::sched::lane_is_high());
        if level != asked.clamp(0, 2) && self.boost_capped_said != asked {
            self.boost_capped_said = asked;
            tracing::warn!(
                "VICTORY_TITLE_BOOST={asked} is taken as {level}: the lane's priority is {} and a title thread must stay below it",
                if crate::sched::lane_is_high() { "HIGHEST" } else { "normal (VICTORY_LANE_HIGH is off)" }
            );
        }
        if level != self.boost_level {
            // (Another level, or off: what was raised is put back, then raised again by the new level. Only a thread that is
            // still a title thread and still at the level it was given: the others have a priority that is not ours.)
            let titles: HashSet<u32> = rows.iter().filter(|r| r.kind == Kind::Title).map(|r| r.tid).collect();
            let mut kept = 0u32;
            for (tid, raised) in self.boosted.drain() {
                if !put_back(tid, raised, titles.contains(&tid)) {
                    kept += 1;
                }
            }
            if kept != 0 {
                tracing::info!("title boost: {kept} threads were left as they are (not title threads any more, or their priority was changed after the boost)");
            }
            self.boost_level = level;
        }
        if level != 0 {
            for r in rows.iter().filter(|r| r.kind == Kind::Title) {
                if self.boosted.contains_key(&r.tid) {
                    continue;
                }
                let Some(t) = Opened::new(r.tid) else { continue };
                // (Only a thread at normal priority: the title's own choices above and below it stay.)
                if t.priority() == 0 && t.set_priority(level) {
                    self.boosted.insert(r.tid, Raised { was: 0, level });
                }
            }
        }
        let now = self.boosted.len() as u32;
        if now != self.boost_said {
            self.boost_said = now;
            tracing::info!("title boost (VICTORY_TITLE_BOOST={asked}, level {level}): {now} title threads run {level} level(s) above normal");
        }
    }

    /// The EcoQoS the placer set is taken back.
    fn release_eco(&mut self) {
        for tid in self.eco.drain() {
            set_eco(tid, false);
        }
    }

    /// The sets the placer gave are taken back.
    fn clear_sets(&mut self) {
        if self.sets_on {
            set_process_default(&[]);
            self.sets_on = false;
        }
        for tid in self.own_sets.drain() {
            if let Some(t) = Opened::new(tid) {
                t.set_sets(&[]);
            }
        }
        self.crit.clear();
    }

    /// Everything the placer set is put back.
    fn release(&mut self) {
        self.clear_sets();
        self.release_eco();
        for (tid, level) in self.lowered.drain() {
            if let Some(t) = Opened::new(tid) {
                t.set_priority(level);
            }
        }
        self.engaged = false;
        NICE.store(0, Relaxed);
        tracing::info!("placement: everything put back (VICTORY_PLACE=0)");
    }

    fn tick(&mut self) {
        // Mode 7 given up (the system refused its sets) reads as no placement from then on.
        let mode = match mode_live() {
            TITLE_FIRST if self.off7 => 0,
            m => m,
        };
        MODE.store(mode, Relaxed);
        self.ticks += 1;
        let wall_ms = self.at.elapsed().as_secs_f64() * 1e3;
        self.at = std::time::Instant::now();
        let rows = census::snapshot(&mut self.known);
        let mut seen: HashSet<u32> = HashSet::new();
        let mut load: Vec<(u32, f64)> = Vec::new();
        let mut ran: HashMap<u32, f64> = HashMap::new();
        for r in &rows {
            seen.insert(r.tid);
            let now = (r.user, r.kernel);
            let ms = match self.last.insert(r.tid, now) {
                Some(w) => (now.0.saturating_sub(w.0) + now.1.saturating_sub(w.1)) as f64 / 1e4,
                None => 0.0,
            };
            ran.insert(r.tid, ms);
            let cores = if wall_ms > 0.0 { ms / wall_ms } else { 0.0 };
            let e = self.ema.entry(r.tid).or_insert(cores);
            *e = 0.5 * *e + 0.5 * cores;
            if r.kind == Kind::Title {
                load.push((r.tid, *e));
            }
        }
        self.last.retain(|t, _| seen.contains(t));
        self.ema.retain(|t, _| seen.contains(t));
        self.own_sets.retain(|t| seen.contains(t));
        self.lowered.retain(|t, _| seen.contains(t));
        self.eco.retain(|t| seen.contains(t));
        self.boosted.retain(|t, _| seen.contains(t));
        self.boost_title(&rows);

        if mode == 0 {
            if self.engaged {
                self.release();
            }
        } else {
            self.apply(mode, &rows, &load, &ran);
        }
        if self.ticks.is_multiple_of(REPORT_EVERY)
            && cfg!(feature = "diagnostics")
            && std::env::var_os("VICTORY_PLACE_DIAG").is_none_or(|v| v != "0")
        {
            self.report(mode, &rows);
        }
    }

    fn apply(&mut self, mode: u32, rows: &[Row], load: &[(u32, f64)], ran: &HashMap<u32, f64>) {
        self.engaged = true;
        let states: HashMap<u32, switches::Thread> = self
            .reader
            .read()
            .unwrap_or_default()
            .into_iter()
            .map(|t| (t.tid, t))
            .collect();
        // Starved threads end the lowering for a while.
        for r in rows {
            // (Mode 8 holds a core back from everything else: a title thread that waits ready for two looks ends it.)
            if matches!(class_of(&r.group, r.kind), Class::Lists | Class::Pipelines)
                || (mode >= 5 && mode != RESERVE && class_of(&r.group, r.kind) == Class::Helper)
                || (mode == RESERVE
                    && class_of(&r.group, r.kind) == Class::Title
                    && self.ema.get(&r.tid).copied().unwrap_or(0.0) >= 0.02)
            {
                let ready = states.get(&r.tid).is_some_and(|t| t.ready());
                if self
                    .starve
                    .look(r.tid, ready, ran.get(&r.tid).copied().unwrap_or(0.0))
                {
                    self.relief_until = self.ticks + RELIEF_TICKS;
                    self.reliefs += 1;
                }
            }
        }
        let relief = self.ticks < self.relief_until;
        // (Modes 7 and 8 lower no priority: the A/B reads placement alone.)
        NICE.store(
            u32::from(!relief && mode != TITLE_FIRST && mode != RESERVE),
            Relaxed,
        );

        // Priorities of the helpers (mode 5): the normal level, and back.
        for r in rows
            .iter()
            .filter(|r| class_of(&r.group, r.kind) == Class::Helper)
        {
            let lower = mode == 5 && !relief;
            if lower && !self.lowered.contains_key(&r.tid) {
                if let Some(t) = Opened::new(r.tid) {
                    let was = t.priority();
                    if was > THREAD_PRIORITY_NORMAL && t.set_priority(THREAD_PRIORITY_NORMAL) {
                        self.lowered.insert(r.tid, was);
                    }
                }
            } else if !lower
                && let Some(was) = self.lowered.remove(&r.tid)
                && let Some(t) = Opened::new(r.tid)
            {
                t.set_priority(was);
            }
        }

        if mode != TITLE_FIRST && !self.eco.is_empty() {
            self.release_eco();
        }
        if mode < 2 {
            self.clear_sets();
            return;
        }
        if mode == TITLE_FIRST {
            self.apply7(rows, load, relief);
            return;
        }
        if mode == RESERVE {
            self.apply8(rows, relief);
            return;
        }
        // The title's critical threads.
        let prev: Vec<u32> = self.crit.iter().map(|c| c.0).collect();
        let picked = if mode >= 3 {
            pick_critical(&prev, load, self.want_crit, 0.15)
        } else {
            Vec::new()
        };
        let hints: Vec<Option<u8>> = picked
            .iter()
            .map(|t| self.crit.iter().find(|c| c.0 == *t).and_then(|c| c.1))
            .collect();
        let lane = rows
            .iter()
            .find(|r| class_of(&r.group, r.kind) == Class::Lane);
        let lane_core = lane
            .and_then(|r| hist_of(r.tid))
            .map(|h| h.last.load(Relaxed))
            .filter(|c| *c != u32::MAX)
            .and_then(|c| core_of(&self.topo, c as u8));
        let Some(plan) = layout(&self.topo, mode, picked.len(), lane_core, &hints) else {
            if !self.refused {
                self.refused = true;
                tracing::info!(
                    cores = self.cores,
                    "placement: the machine is too small for VICTORY_PLACE={mode}: nothing is set"
                );
            }
            return;
        };
        self.refused = false;
        if let Some(rest) = &plan.rest {
            if set_process_default(rest) {
                self.sets_on = true;
            } else {
                tracing::warn!(error = %std::io::Error::last_os_error(), "placement: the default sets of the process could not be set");
            }
        }
        // Mode 6: the heavy threads of ours stay off the siblings of the critical threads' processors.
        let heavy: Option<Vec<u32>> = if mode >= 6 && !relief {
            let siblings: Vec<u32> = plan
                .crit
                .iter()
                .flat_map(|(core, sets)| {
                    self.topo
                        .iter()
                        .find(|t| t.index == *core)
                        .into_iter()
                        .flat_map(|t| t.ids())
                        .filter(|id| !sets.contains(id))
                        .collect::<Vec<u32>>()
                })
                .collect();
            plan.rest.as_ref().and_then(|rest| keep_off(rest, &siblings))
        } else {
            None
        };
        let mut wanted: HashMap<u32, &[u32]> = HashMap::new();
        if let Some(h) = &heavy {
            for r in rows
                .iter()
                .filter(|r| matches!(class_of(&r.group, r.kind), Class::Helper | Class::Lists | Class::Pipelines))
            {
                wanted.insert(r.tid, h.as_slice());
            }
        }
        if let Some(r) = lane
            && !plan.lane.1.is_empty()
        {
            wanted.insert(r.tid, &plan.lane.1);
        }
        let mut crit = Vec::new();
        for (i, tid) in picked.iter().enumerate() {
            match plan.crit.get(i) {
                Some((core, sets)) => {
                    wanted.insert(*tid, sets);
                    crit.push((*tid, Some(*core)));
                }
                None => crit.push((*tid, None)),
            }
        }
        for (tid, sets) in &wanted {
            match Opened::new(*tid) {
                Some(t) if t.set_sets(sets) => {
                    self.own_sets.insert(*tid);
                }
                _ => {
                    self.own_sets.remove(tid);
                }
            }
        }
        // A thread that had a set of its own and is not in the plan any more goes back to the default.
        let gone: Vec<u32> = self
            .own_sets
            .iter()
            .copied()
            .filter(|t| !wanted.contains_key(t))
            .collect();
        for tid in gone {
            if let Some(t) = Opened::new(tid) {
                t.set_sets(&[]);
            }
            self.own_sets.remove(&tid);
        }
        if crit.iter().map(|c| c.0).collect::<Vec<_>>() != prev
            || crit.iter().zip(&self.crit).any(|(a, b)| a.1 != b.1)
        {
            let text: Vec<String> = crit
                .iter()
                .map(|(t, c)| {
                    format!(
                        "tid {t} core {}",
                        c.map_or("-".to_string(), |c| c.to_string())
                    )
                })
                .collect();
            tracing::info!(
                mode,
                lane_core = plan.lane.0.map_or(-1, i32::from),
                "placement: the lane has core {}; critical title threads: {}; the others have {} logical processors",
                plan.lane.0.map_or("-".to_string(), |c| c.to_string()),
                if text.is_empty() {
                    "none".to_string()
                } else {
                    text.join(", ")
                },
                plan.rest.as_ref().map_or(0, Vec::len)
            );
        }
        self.crit = crit;
    }

    /// Mode 7, title first (see [`placefirst`]): the lane's core while it is on the path, the pool of the critical title
    /// threads (the busiest ones and the thread that presents), the heavy threads of ours off the pool's cores, and
    /// EcoQoS for the threads nothing waits for when `VICTORY_SMT_ECO` is on. No priority is changed.
    fn apply7(&mut self, rows: &[Row], load: &[(u32, f64)], relief: bool) {
        let pt = present_tid();
        let prev: Vec<u32> = self.crit.iter().map(|c| c.0).collect();
        let workers: Vec<(u32, f64)> = load.iter().copied().filter(|l| l.0 != pt).collect();
        let picked = pick_critical(&prev, &workers, self.want_crit, 0.15);
        let lane = rows
            .iter()
            .find(|r| class_of(&r.group, r.kind) == Class::Lane);
        let lane_load = lane
            .and_then(|r| self.ema.get(&r.tid))
            .copied()
            .unwrap_or(0.0);
        self.lane_own = placefirst::lane_keeps_core(self.lane_own, lane_load, self.lane_policy);
        let lane_core = lane
            .and_then(|r| hist_of(r.tid))
            .map(|h| h.last.load(Relaxed))
            .filter(|c| *c != u32::MAX)
            .and_then(|c| core_of(&self.topo, c as u8));
        let plan = match placefirst::plan(
            &self.topo,
            picked.len(),
            lane_core,
            self.lane_own,
            &self.fast_cores,
        ) {
            Ok(plan) => plan,
            Err(why) => {
                if !self.refused {
                    self.refused = true;
                    tracing::info!(
                        cores = self.cores,
                        "placement: title first is not possible here ({why}): nothing is set"
                    );
                }
                self.clear_sets();
                return;
            }
        };
        self.refused = false;
        let mut default_failed = false;
        if set_process_default(&plan.rest) {
            self.sets_on = true;
        } else {
            default_failed = true;
            tracing::warn!(error = %std::io::Error::last_os_error(), "placement: the default sets of the process could not be set");
        }
        let mut crit_tids = picked.clone();
        if pt != 0 && rows.iter().any(|r| r.tid == pt) {
            crit_tids.push(pt);
        }
        let mut wanted: HashMap<u32, &[u32]> = HashMap::new();
        if !relief {
            for r in rows.iter().filter(|r| {
                matches!(
                    class_of(&r.group, r.kind),
                    Class::Helper | Class::Lists | Class::Pipelines
                )
            }) {
                wanted.insert(r.tid, plan.heavy.as_slice());
            }
        }
        if !plan.fast.is_empty() {
            for tid in &crit_tids {
                wanted.insert(*tid, plan.fast.as_slice());
            }
        }
        if let (Some(r), Some((_, ids))) = (lane, &plan.lane) {
            wanted.insert(r.tid, ids.as_slice());
        }
        let (mut tried, mut failed) = (0usize, 0usize);
        for (tid, sets) in &wanted {
            tried += 1;
            match Opened::new(*tid) {
                Some(t) if t.set_sets(sets) => {
                    self.own_sets.insert(*tid);
                }
                _ => {
                    failed += 1;
                    self.own_sets.remove(tid);
                }
            }
        }
        let gone: Vec<u32> = self
            .own_sets
            .iter()
            .copied()
            .filter(|t| !wanted.contains_key(t))
            .collect();
        for tid in gone {
            if let Some(t) = Opened::new(tid) {
                t.set_sets(&[]);
            }
            self.own_sets.remove(&tid);
        }
        // The system refusing the sets: three looks in a row and the placement is as the system has it.
        if default_failed || (tried >= 2 && failed == tried) {
            self.refused7 += 1;
            if self.refused7 >= 3 {
                tracing::warn!(
                    "placement: the system refused the sets of title first {} looks in a row: everything is put back and VICTORY_PLACE=7 stays off for this run",
                    self.refused7
                );
                self.off7 = true;
                self.release();
                return;
            }
        } else {
            self.refused7 = 0;
        }
        // The threads nothing waits for, EcoQoS when asked (live in the A/B).
        let eco_on = crate::ab::live_flag!("VICTORY_SMT_ECO") && !relief;
        for r in rows
            .iter()
            .filter(|r| matches!(class_of(&r.group, r.kind), Class::Lists | Class::Pipelines))
        {
            if eco_on && !self.eco.contains(&r.tid) {
                if set_eco(r.tid, true) {
                    self.eco.insert(r.tid);
                }
            } else if !eco_on && self.eco.remove(&r.tid) {
                set_eco(r.tid, false);
            }
        }
        let summary = format!(
            "{}; critical title threads {:?}, presenting thread {}; EcoQoS on {} threads",
            placefirst::describe(&self.topo, &plan),
            picked,
            pt,
            self.eco.len()
        );
        if self.said7.as_deref() != Some(summary.as_str()) {
            tracing::info!(mode = TITLE_FIRST, "placement (title first): {summary}");
            self.say_pins(&crit_tids, &plan);
            self.said7 = Some(summary);
        }
        self.fast_cores = plan.fast_cores.clone();
        self.pt = pt;
        self.crit = picked.iter().map(|t| (*t, None)).collect();
    }

    /// Mode 8, reserve (see [`crate::reserve`]): the lane has a whole core that no pin of the title reaches; every other
    /// thread has the default set of the process, which leaves that core out. Nothing else gets a set or a priority. A
    /// starved title thread (`relief`) puts the sets back for a few ticks.
    fn apply8(&mut self, rows: &[Row], relief: bool) {
        if relief {
            self.clear_sets();
            return;
        }
        let all = crate::reserve::all_mask(&self.topo);
        if self.pins.is_empty() || self.ticks >= self.pins_at + PIN_EVERY {
            self.pins = rows
                .iter()
                .filter(|r| r.kind == Kind::Title)
                .filter_map(|r| Some((r.tid, thread_attrs(r.tid)?.affinity as u64)))
                .collect();
            // The title's TIME_CRITICAL thread that runs a core: the busiest title thread at that priority.
            self.tc = rows
                .iter()
                .filter(|r| r.kind == Kind::Title)
                .filter(|r| self.ema.get(&r.tid).copied().unwrap_or(0.0) >= TC_CORES)
                .filter(|r| thread_attrs(r.tid).is_some_and(|a| a.priority.max(a.base) >= TC_LEVEL))
                .max_by(|a, b| {
                    let of = |r: &&Row| self.ema.get(&r.tid).copied().unwrap_or(0.0);
                    of(a).total_cmp(&of(b))
                })
                .map(|r| r.tid);
            self.pins_at = self.ticks;
        }
        let pins = crate::reserve::pinned(self.pins.values().copied(), all);
        let Some(plan) = crate::reserve::plan(&self.topo, &pins, self.res_core) else {
            if !self.refused {
                self.refused = true;
                tracing::info!(
                    cores = self.cores,
                    "placement: the machine is too small for VICTORY_PLACE=8: nothing is set"
                );
            }
            self.clear_sets();
            return;
        };
        self.refused = false;
        self.res_core = Some(plan.core);
        // The TIME_CRITICAL thread's processor, when it is asked for and there is such a thread.
        let parked = match self.tc {
            Some(_) if crate::ab::live_flag!("VICTORY_RESERVE_TC") => {
                crate::reserve::park(&self.topo, &pins, &plan, self.tc_set)
            }
            _ => None,
        };
        self.tc_set = parked;
        let rest: Vec<u32> = plan
            .rest
            .iter()
            .copied()
            .filter(|id| Some(*id) != parked)
            .collect();
        if set_process_default(&rest) {
            self.sets_on = true;
        } else {
            tracing::warn!(error = %std::io::Error::last_os_error(), "placement: the default sets of the process could not be set");
        }
        let lane = rows
            .iter()
            .find(|r| class_of(&r.group, r.kind) == Class::Lane);
        let mut wanted: HashSet<u32> = HashSet::new();
        let mut given: Vec<(u32, Vec<u32>)> = Vec::new();
        if let Some(r) = lane {
            given.push((r.tid, plan.lane.clone()));
        }
        if let (Some(tid), Some(id)) = (self.tc, parked) {
            given.push((tid, vec![id]));
        }
        for (tid, ids) in &given {
            match Opened::new(*tid) {
                Some(t) if t.set_sets(ids) => {
                    self.own_sets.insert(*tid);
                    wanted.insert(*tid);
                }
                _ => {
                    self.own_sets.remove(tid);
                }
            }
        }
        // A thread that had a set of its own from another mode, or a lane that is another thread now, goes back to the default.
        let gone: Vec<u32> = self
            .own_sets
            .iter()
            .copied()
            .filter(|t| !wanted.contains(t))
            .collect();
        for tid in gone {
            if let Some(t) = Opened::new(tid) {
                t.set_sets(&[]);
            }
            self.own_sets.remove(&tid);
        }
        self.crit.clear();
        let mut summary = crate::reserve::describe(&self.topo, &plan, &pins);
        if let (Some(tid), Some(id)) = (self.tc, parked) {
            let logical = self
                .topo
                .iter()
                .flat_map(|c| c.sets.iter())
                .find(|s| s.id == id)
                .map_or(0, |s| s.logical);
            summary.push_str(&format!(
                "; the title's TIME_CRITICAL thread {tid} has logical processor {logical} to itself"
            ));
        }
        if self.said8.as_deref() != Some(summary.as_str()) {
            tracing::info!(
                mode = RESERVE,
                lane_core = plan.core,
                "placement (reserve): {summary}"
            );
            self.said8 = Some(summary);
        }
    }

    /// Says, once for each plan, which of the pool's threads the title has pinned to processors outside the pool (its own
    /// affinity then wins over the sets).
    fn say_pins(&self, tids: &[u32], plan: &placefirst::Plan) {
        let pool: u64 = plan
            .fast
            .iter()
            .filter_map(|id| {
                self.topo
                    .iter()
                    .flat_map(|c| c.sets.iter())
                    .find(|s| s.id == *id)
            })
            .fold(0u64, |m, s| m | 1u64 << (s.logical & 63));
        for tid in tids {
            if let Some(a) = thread_attrs(*tid)
                && a.affinity != 0
                && (a.affinity as u64) & pool == 0
            {
                tracing::warn!(
                    tid,
                    affinity = format!("{:#x}", a.affinity),
                    "placement: a critical title thread is pinned by the title to processors outside the pool: its own affinity wins"
                );
            }
        }
    }

    /// The diagnostic lines: the lane, the critical threads, the busiest others, the load of each core's processors.
    fn report(&mut self, mode: u32, rows: &[Row]) {
        let times = cpu_times().unwrap_or_default();
        let busy = busy_between(&self.cpu_before, &times);
        self.cpu_before = times;
        let mut order: Vec<&Row> = rows.iter().collect();
        order.sort_by(|a, b| {
            self.ema
                .get(&b.tid)
                .unwrap_or(&0.0)
                .total_cmp(self.ema.get(&a.tid).unwrap_or(&0.0))
        });
        let mut parts = Vec::new();
        for r in order
            .iter()
            .take(10)
            .filter(|r| self.ema.get(&r.tid).copied().unwrap_or(0.0) >= 0.05)
        {
            let class = class_of(&r.group, r.kind);
            let (ideal, prio) =
                Opened::new(r.tid).map_or((None, None), |t| (t.ideal(), Some(t.priority())));
            let (seen, last) = take_hist(r.tid).unwrap_or(([0; CPUS], None));
            let sib = sibling_busy(&self.topo, &seen, &busy)
                .map_or("-".to_string(), |s| format!("{:.0}%", s * 100.0));
            let critical =
                self.crit.iter().any(|c| c.0 == r.tid) || (self.pt != 0 && self.pt == r.tid);
            // Mode 8: a thread other than the lane that was seen on the lane's core is a leak of the reservation.
            let leak = match self.res_core {
                Some(core) if mode == RESERVE && class != Class::Lane => {
                    crate::reserve::seen_on(&self.topo, core, &seen)
                }
                _ => 0,
            };
            parts.push(format!(
                "{} {} {:?}{} {:.2} core, ideal {}, priority {}, last cpu {}, seen on {}{}, sibling busy {}",
                r.tid,
                if r.name.is_empty() { &r.group } else { &r.name },
                class,
                if critical { " (critical)" } else { "" },
                self.ema.get(&r.tid).copied().unwrap_or(0.0),
                ideal.map_or("-".to_string(), |i| i.to_string()),
                prio.map_or("-".to_string(), |p| p.to_string()),
                last.map_or("-".to_string(), |l| l.to_string()),
                hist_text(&seen, 3),
                if leak > 0 {
                    format!(" (LEAK: {leak} looks on the lane's core)")
                } else {
                    String::new()
                },
                sib
            ));
        }
        let per_core: Vec<String> = self
            .topo
            .iter()
            .map(|c| {
                let loads: Vec<String> = c
                    .sets
                    .iter()
                    .map(|s| {
                        format!(
                            "{:.0}",
                            busy.get(usize::from(s.logical)).copied().unwrap_or(0.0) * 100.0
                        )
                    })
                    .collect();
                format!("core {} {}%", c.index, loads.join("/"))
            })
            .collect();
        // The chance that both processors of a core are busy at once, if they were independent: the cores that have a busy sibling.
        let both: f64 = self
            .topo
            .iter()
            .filter(|c| c.sets.len() == 2)
            .map(|c| {
                c.sets
                    .iter()
                    .map(|s| busy.get(usize::from(s.logical)).copied().unwrap_or(0.0))
                    .product::<f64>()
            })
            .sum();
        tracing::info!(
            "placement (VICTORY_PLACE={mode}, frame {}, {} cores ({} with SMT, {} kinds) of {} logical, lowering ended by a starved thread {} times): by the load of each logical processor over 10 s: {}; cores with both processors busy at once if independent: {:.1}; the busiest threads (moving average of cores): {}",
            crate::frame::current(),
            self.cores,
            self.smt_cores,
            self.classes,
            self.topo.iter().map(|c| c.sets.len()).sum::<usize>(),
            self.reliefs,
            per_core.join(", "),
            both,
            parts.join("; ")
        );
    }
}

/// Starts the thread, once, when it is wanted: in the diagnostics build always (it reads `VICTORY_PLACE` at each tick, and
/// says where the threads are); in the release build when the variable names a mode.
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !cfg!(feature = "diagnostics")
            && parse_mode(std::env::var("VICTORY_PLACE").ok().as_deref()) == 0
        {
            return;
        }
        let every = std::time::Duration::from_millis(env_number(
            "VICTORY_PLACE_EVERY_MS",
            2000,
            250,
            60_000,
        ));
        let spawned = std::thread::Builder::new()
            .name("victory-place".into())
            .spawn(move || {
                let mut placer = Placer::new();
                if placer.topo.is_empty() {
                    tracing::info!(
                        "placement: the system lists no processor sets: nothing to place"
                    );
                    return;
                }
                placer.say_machine();
                loop {
                    std::thread::sleep(every);
                    placer.tick();
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "placement: the thread could not be started");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` record of `RelationProcessorCore` as the x64 system writes it.
    fn record(relation: u32, flags: u8, efficiency: u8, mask: u64, group: u16) -> Vec<u8> {
        let mut r = vec![0u8; 48];
        r[0..4].copy_from_slice(&relation.to_le_bytes());
        r[4..8].copy_from_slice(&48u32.to_le_bytes());
        r[8] = flags;
        r[9] = efficiency;
        r[30..32].copy_from_slice(&1u16.to_le_bytes());
        r[32..40].copy_from_slice(&mask.to_le_bytes());
        r[40..42].copy_from_slice(&group.to_le_bytes());
        r
    }

    /// Twelve logical processors of six cores (processors 2k and 2k+1 are core k), as the cores of the test machine are.
    fn six_cores() -> Vec<CpuSet> {
        (0..12u8)
            .map(|l| CpuSet {
                id: 256 + u32::from(l),
                logical: l,
                core: l / 2,
            })
            .collect()
    }

    fn six_masks() -> Vec<PhysCore> {
        (0..6)
            .map(|k| PhysCore {
                mask: 0b11 << (2 * k),
                smt: true,
                efficiency: 0,
            })
            .collect()
    }

    fn topo6() -> Vec<Core> {
        topology(&six_cores(), &six_masks())
    }

    #[test]
    fn the_system_table_of_cores_gives_masks_smt_and_efficiency() {
        let mut buf = Vec::new();
        for k in 0..6u32 {
            buf.extend(record(0, 1, 0, 0b11 << (2 * k), 0));
        }
        let cores = parse_cores(&buf);
        assert_eq!(cores.len(), 6);
        assert_eq!(
            cores[3],
            PhysCore {
                mask: 0b11 << 6,
                smt: true,
                efficiency: 0
            }
        );
        // A machine without a second thread per core, and one with a slower kind of core.
        let mut plain = record(0, 0, 1, 0b1, 0);
        plain.extend(record(0, 0, 0, 0b10, 0));
        let c = parse_cores(&plain);
        assert_eq!((c[0].smt, c[0].efficiency, c[1].efficiency), (false, 1, 0));
    }

    #[test]
    fn records_of_other_kinds_groups_and_sizes_are_left_out() {
        let mut buf = record(0, 1, 0, 0b11, 0);
        buf.extend(record(3, 0, 0, 0b11, 0)); // a cache, not a core
        buf.extend(record(0, 1, 0, 0b11, 1)); // another group
        buf.extend(record(0, 1, 0, 0, 0)); // an empty mask
        buf.extend(record(0, 1, 0, 0b1100, 0));
        assert_eq!(
            parse_cores(&buf).iter().map(|c| c.mask).collect::<Vec<_>>(),
            vec![0b11, 0b1100]
        );
        // Cut short in the middle of a record: what came before stays, the rest is not read.
        let mut cut = record(0, 1, 0, 0b11, 0);
        cut.extend(&record(0, 1, 0, 0b1100, 0)[..30]);
        assert_eq!(parse_cores(&cut).len(), 1);
        assert!(parse_cores(&[]).is_empty());
        // A record that says it is smaller than its header does not loop.
        let mut zero = record(0, 1, 0, 0b11, 0);
        zero[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(parse_cores(&zero).is_empty());
    }

    #[test]
    fn processors_are_grouped_by_the_masks_with_their_siblings() {
        let t = topo6();
        assert_eq!(t.len(), 6);
        assert_eq!(
            t[2].sets.iter().map(|s| s.logical).collect::<Vec<_>>(),
            vec![4, 5]
        );
        assert_eq!(core_of(&t, 5), Some(2));
        assert_eq!(core_of(&t, 40), None);
        assert_eq!(siblings(&t, 4), vec![5]);
        assert_eq!(siblings(&t, 11), vec![10]);
        assert!(siblings(&t, 40).is_empty());
    }

    #[test]
    fn the_masks_win_over_the_core_index_the_sets_carry_and_the_sets_are_the_fallback() {
        // Sets that say one processor to a core, masks that say two: the masks are the system's table of cores.
        let flat: Vec<CpuSet> = (0..12u8)
            .map(|l| CpuSet {
                id: u32::from(l),
                logical: l,
                core: l,
            })
            .collect();
        let t = topology(&flat, &six_masks());
        assert_eq!(t.len(), 6);
        assert!(t.iter().all(|c| c.sets.len() == 2));
        // No table, or one that leaves a processor out: the sets' own index.
        assert_eq!(topology(&six_cores(), &[]).len(), 6);
        assert_eq!(topology(&flat, &six_masks()[..5]).len(), 12);
        assert!(topology(&[], &six_masks()).is_empty());
        // Processors numbered past the last of a mask are not in it.
        let high = [CpuSet {
            id: 1,
            logical: 70,
            core: 3,
        }];
        assert_eq!(topology(&high, &six_masks())[0].index, 3);
    }

    #[test]
    fn the_machines_own_table_covers_every_processor_once() {
        let sets = crate::sched::system_cpu_sets();
        let t = topology(&sets, &os_cores());
        assert!(!t.is_empty());
        let mut ids: Vec<u32> = t.iter().flat_map(|c| c.sets.iter().map(|s| s.id)).collect();
        ids.sort_unstable();
        let mut all: Vec<u32> = sets.iter().map(|s| s.id).collect();
        all.sort_unstable();
        assert_eq!(ids, all, "each processor set is in one core");
        assert!(t.iter().all(|c| !c.sets.is_empty() && c.sets.len() <= 2));
    }

    fn ids(t: &[Core], cores: &[u8]) -> Vec<u32> {
        t.iter()
            .filter(|c| cores.contains(&c.index))
            .flat_map(|c| c.sets.iter().map(|s| s.id))
            .collect()
    }

    #[test]
    fn modes_below_two_set_nothing_and_a_small_machine_is_left_alone() {
        let t = topo6();
        assert_eq!(layout(&t, 0, 2, None, &[]), Some(Layout::default()));
        assert_eq!(layout(&t, 1, 2, None, &[]), Some(Layout::default()));
        assert_eq!(layout(&t[..2], 3, 2, None, &[]), None);
        assert_eq!(layout(&[], 2, 0, None, &[]), None);
    }

    #[test]
    fn mode_two_gives_the_lane_a_core_and_the_rest_the_others() {
        let t = topo6();
        // Last seen on core 3: stays; both of its processors are the lane's and nobody else's.
        let p = layout(&t, 2, 2, Some(3), &[]).unwrap();
        assert_eq!(p.lane, (Some(3), ids(&t, &[3])));
        assert!(p.crit.is_empty(), "no critical threads below mode 3");
        assert_eq!(p.rest, Some(ids(&t, &[0, 1, 2, 4, 5])));
        // On the first core, or nowhere known: the last core.
        assert_eq!(layout(&t, 2, 0, Some(0), &[]).unwrap().lane.0, Some(5));
        assert_eq!(layout(&t, 2, 0, None, &[]).unwrap().lane.0, Some(5));
        assert_eq!(layout(&t, 2, 0, Some(9), &[]).unwrap().lane.0, Some(5));
    }

    #[test]
    fn mode_three_gives_each_critical_thread_one_processor_and_leaves_the_sibling_open() {
        let t = topo6();
        let p = layout(&t, 3, 2, Some(5), &[]).unwrap();
        assert_eq!(p.lane.0, Some(5));
        assert_eq!(p.crit.len(), 2);
        // Cores 4 and 3, the first processor of each; the sibling of each stays in what the rest runs on.
        assert_eq!(p.crit[0], (4, vec![256 + 8]));
        assert_eq!(p.crit[1], (3, vec![256 + 6]));
        let rest = p.rest.unwrap();
        assert!(
            rest.contains(&(256 + 9)) && rest.contains(&(256 + 7)),
            "the siblings are open to the others"
        );
        assert!(!rest.contains(&(256 + 8)) && !rest.contains(&(256 + 6)));
        assert!(
            !rest.contains(&(256 + 10)) && !rest.contains(&(256 + 11)),
            "the lane's core is its own"
        );
        assert_eq!(rest.len(), 12 - 2 - 2);
    }

    #[test]
    fn mode_four_reserves_whole_cores_and_keeps_the_others_four_processors() {
        let t = topo6();
        let p = layout(&t, 4, 2, Some(5), &[]).unwrap();
        assert_eq!(p.crit[0], (4, ids(&t, &[4])));
        assert_eq!(p.crit[1], (3, ids(&t, &[3])));
        assert_eq!(p.rest, Some(ids(&t, &[0, 1, 2])));
        // Asked for more than the machine has to give: the others keep two cores (four processors) at least.
        let p = layout(&t, 4, 4, Some(5), &[]).unwrap();
        assert_eq!(p.crit.len(), 3);
        assert_eq!(p.rest.unwrap().len(), 4);
        // A machine of three cores leaves one for the lane, and the others have two.
        let three: Vec<Core> = t[..3].to_vec();
        let p = layout(&three, 4, 2, None, &[]).unwrap();
        assert!(p.crit.is_empty());
        assert_eq!(p.rest.unwrap().len(), 4);
    }

    #[test]
    fn a_critical_thread_keeps_its_core_and_nothing_is_given_twice() {
        let t = topo6();
        let p = layout(&t, 3, 2, Some(5), &[Some(2), None]).unwrap();
        assert_eq!((p.crit[0].0, p.crit[1].0), (2, 4));
        // A hint that is the lane's core, the first core, or already taken is not kept.
        let p = layout(&t, 3, 2, Some(5), &[Some(5), Some(0)]).unwrap();
        assert_eq!((p.crit[0].0, p.crit[1].0), (4, 3));
        let p = layout(&t, 3, 2, Some(5), &[Some(1), Some(1)]).unwrap();
        assert_eq!((p.crit[0].0, p.crit[1].0), (1, 4));
        let mut cores: Vec<u8> = p.crit.iter().map(|c| c.0).collect();
        cores.dedup();
        assert_eq!(cores.len(), 2);
    }

    #[test]
    fn the_others_always_have_a_processor_in_every_mode() {
        let t = topo6();
        for mode in 2..=5 {
            for want in 0..=4 {
                let p = layout(&t, mode, want, Some(2), &[]).unwrap();
                let rest = p.rest.unwrap();
                assert!(
                    rest.len() >= LEAST_REST,
                    "mode {mode}, {want} critical: {}",
                    rest.len()
                );
                assert!(
                    p.lane.1.iter().all(|id| !rest.contains(id)),
                    "the lane's processors are not in the rest"
                );
            }
        }
        // Without a second thread to a core: six processors, the lane takes one, the critical ones one each.
        let plain: Vec<CpuSet> = (0..6u8)
            .map(|l| CpuSet {
                id: u32::from(l),
                logical: l,
                core: l,
            })
            .collect();
        let t = topology(&plain, &[]);
        let p = layout(&t, 3, 2, None, &[]).unwrap();
        assert_eq!(p.rest.unwrap().len(), 3);
    }

    #[test]
    fn the_critical_threads_are_the_busiest_and_a_thread_has_to_be_clearly_busier_to_take_a_place()
    {
        let load = [(1, 0.55), (2, 0.45), (3, 0.30), (4, 0.28), (5, 0.05)];
        assert_eq!(pick_critical(&[], &load, 2, 0.15), vec![1, 2]);
        // Members stay while they are among the first four, even when another is busier by a little.
        let load = [(3, 0.50), (1, 0.48), (2, 0.40), (4, 0.20), (5, 0.05)];
        assert_eq!(pick_critical(&[1, 2], &load, 2, 0.15), vec![1, 2]);
        // Clearly busier (over 1.5 times the weakest member): it takes the weakest's place.
        let load = [(3, 0.80), (1, 0.48), (2, 0.40), (4, 0.20)];
        assert_eq!(pick_critical(&[1, 2], &load, 2, 0.15), vec![1, 3]);
        // A member that fell out of the first four, or under the floor, is replaced.
        let load = [(3, 0.50), (4, 0.45), (5, 0.40), (6, 0.35), (1, 0.30)];
        assert_eq!(pick_critical(&[1], &load, 1, 0.15), vec![3]);
        let load = [(1, 0.10), (2, 0.05)];
        assert!(pick_critical(&[1], &load, 2, 0.15).is_empty());
        // Nothing wanted, nothing picked.
        assert!(pick_critical(&[1], &[(1, 0.9)], 0, 0.15).is_empty());
    }

    #[test]
    fn a_thread_that_waits_ready_and_does_not_run_is_starved_after_two_looks() {
        let mut s = Starve::default();
        assert!(!s.look(7, true, 0.0));
        assert!(s.look(7, true, 0.1));
        // It ran in between, or was not ready: the count starts again.
        assert!(!s.look(7, true, 40.0));
        assert!(!s.look(7, true, 0.0));
        assert!(!s.look(7, false, 0.0));
        assert!(!s.look(7, true, 0.0));
        // Threads are counted apart.
        assert!(!s.look(8, true, 0.0));
        assert!(s.look(8, true, 0.0));
    }

    #[test]
    fn threads_are_classed_by_their_group() {
        assert_eq!(class_of("victory-submit", Kind::Ours), Class::Lane);
        assert_eq!(class_of("victory-list", Kind::Ours), Class::Lists);
        assert_eq!(class_of("victory-pipelines", Kind::Ours), Class::Pipelines);
        assert_eq!(class_of("victory-relay", Kind::Ours), Class::Helper);
        assert_eq!(class_of("victory-wide", Kind::Ours), Class::Helper);
        assert_eq!(class_of("title", Kind::Title), Class::Title);
        assert_eq!(class_of("title", Kind::Other), Class::Other);
        assert_eq!(class_of("victory-place", Kind::Ours), Class::Other);
        assert_eq!(class_of("ours (no name)", Kind::Ours), Class::Other);
    }

    #[test]
    fn the_mode_is_a_whole_number_up_to_eight() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("3")), 3);
        assert_eq!(parse_mode(Some(" 4 ")), 4);
        assert_eq!(parse_mode(Some("6")), 6);
        assert_eq!(parse_mode(Some("7")), TITLE_FIRST);
        assert_eq!(parse_mode(Some("8")), RESERVE);
        assert_eq!(parse_mode(Some("9")), RESERVE);
        assert_eq!(parse_mode(Some("lane")), 0);
        assert_eq!(parse_mode(Some("")), 0);
    }

    /// Mode 6 takes the siblings of the critical threads' processors away from the heavy threads, and only when they keep
    /// enough room.
    #[test]
    fn the_heavy_threads_keep_off_the_siblings_and_keep_room() {
        let t = topo6();
        let plan = layout(&t, 6, 2, Some(5), &[]).expect("a plan");
        let siblings: Vec<u32> = plan
            .crit
            .iter()
            .flat_map(|(core, sets)| {
                t.iter()
                    .find(|c| c.index == *core)
                    .unwrap()
                    .ids()
                    .into_iter()
                    .filter(|id| !sets.contains(id))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(siblings.len(), 2, "one sibling for each critical thread");
        let rest = plan.rest.clone().unwrap();
        let heavy = keep_off(&rest, &siblings).expect("room is left");
        assert_eq!(heavy.len(), rest.len() - 2);
        assert!(heavy.iter().all(|id| !siblings.contains(id) && rest.contains(id)));
        // No siblings (a machine without SMT): nothing to keep off.
        assert_eq!(keep_off(&rest, &[]), None);
        // Too little room left: the sibling is shared rather than a thread starved.
        assert_eq!(keep_off(&[1, 2, 3, 4], &[4]), None);
        assert_eq!(keep_off(&[1, 2, 3, 4, 5], &[5]).unwrap(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn where_a_thread_was_seen_and_how_busy_its_siblings_were() {
        let mut seen = [0u32; CPUS];
        seen[4] = 6;
        seen[2] = 3;
        seen[7] = 1;
        assert_eq!(hist_text(&seen, 2), "cpu4 60%, cpu2 30% of 10");
        assert_eq!(hist_text(&[0; CPUS], 2), "no samples");
        let t = topo6();
        // Processor 5 is the sibling of 4, 3 of 2, 6 of 7.
        let mut busy = vec![0.0; 12];
        busy[5] = 1.0;
        busy[3] = 0.5;
        busy[6] = 0.0;
        let s = sibling_busy(&t, &seen, &busy).unwrap();
        assert!(
            (s - (0.6 * 1.0 + 0.3 * 0.5 + 0.1 * 0.0)).abs() < 1e-9,
            "{s}"
        );
        assert_eq!(sibling_busy(&t, &[0; CPUS], &busy), None);
        // Without a sibling there is nothing to say.
        let plain = topology(
            &[CpuSet {
                id: 1,
                logical: 0,
                core: 0,
            }],
            &[],
        );
        assert_eq!(sibling_busy(&plain, &seen, &busy), None);
    }

    #[test]
    fn the_load_of_a_processor_is_what_was_not_idle() {
        let before = [(0u64, 0u64), (100, 1000)];
        let now = [(750u64, 1000u64), (100, 2000)];
        let b = busy_between(&before, &now);
        assert!((b[0] - 0.25).abs() < 1e-9);
        assert!((b[1] - 1.0).abs() < 1e-9);
        // Nothing elapsed, or the counters went back: no load, not a nonsense one.
        assert_eq!(busy_between(&[(5, 5)], &[(5, 5)]), vec![0.0]);
        assert_eq!(busy_between(&[(9, 9)], &[(1, 1)]), vec![0.0]);
    }

    /// What a thread that notes its processor in `table` finds: its samples by its id, taken, and nothing for an id that
    /// is in no slot. (A table of the test's own: the process's has slots for 128 threads in all, and the tests of the
    /// guards, the lane and the list translators have used them up by the time this one runs, in some orders.)
    #[test]
    fn a_thread_that_notes_its_processor_is_found_by_its_id_and_the_samples_are_taken() {
        let table = Box::new(Table::new());
        std::thread::scope(|s| {
            s.spawn(|| {
                let mine = Cell::new(0);
                for _ in 0..5 {
                    table.note(&mine);
                }
                // SAFETY: a plain query.
                let tid = unsafe { GetCurrentThreadId() };
                let (counts, last) = table.take(tid).expect("the thread is in the table");
                assert_eq!(counts.iter().sum::<u32>(), 5);
                assert!(last.is_some());
                // Taken: what comes next starts from nothing.
                let (again, _) = table.take(tid).unwrap();
                assert_eq!(again.iter().sum::<u32>(), 0);
                table.note(&mine);
                assert_eq!(table.take(tid).unwrap().0.iter().sum::<u32>(), 1);
            });
        });
        assert!(table.take(u32::MAX - 1).is_none());
    }

    #[test]
    fn a_thread_that_finds_the_table_full_is_left_out_and_nothing_else_is_hurt() {
        let table = Box::new(Table::new());
        table.next.store(SLOTS, Relaxed);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mine = Cell::new(0);
                table.note(&mine);
                assert_eq!(mine.get(), 255, "no slot left, and it stays so");
                table.note(&mine);
                // SAFETY: a plain query.
                let tid = unsafe { GetCurrentThreadId() };
                assert!(table.take(tid).is_none());
            });
        });
    }

    /// The glue of `note_cpu` with the process's table. Whether this thread gets a slot depends on how many threads the other
    /// tests of the process have had in it (128 slots, never given back), so the test asks the thread which of the two it got
    /// (its own `SLOT`) and checks that one, exactly (FLAKE8: it used to check what `take_hist(tid)` said without knowing,
    /// and a thread with no slot may be told the samples of an earlier thread that had the same id).
    #[test]
    fn the_process_table_takes_a_thread_or_is_full() {
        std::thread::spawn(|| {
            note_cpu();
            // SAFETY: a plain query.
            let tid = unsafe { GetCurrentThreadId() };
            match SLOT.with(|s| s.get()) {
                // Left out: the table was full, as the thread was told. (What `take_hist` would say for its id is the samples
                // of whichever earlier thread had that id: not looked at.)
                255 => assert!(
                    TABLE.next.load(Relaxed) >= SLOTS.min(254),
                    "told the table is full while it has slots"
                ),
                slot => {
                    // In the table: its own slot, found by its id, with its one sample (a later thread cannot have the id
                    // while this one lives, so the newest slot of that id is this one).
                    let slot = usize::from(slot) - 1;
                    let found = hist_of(tid).expect("the thread is in the table");
                    assert!(
                        std::ptr::eq(found, &TABLE.hists[slot]),
                        "found in another thread's slot"
                    );
                    let (counts, last) = take_hist(tid).expect("the thread is in the table");
                    assert_eq!(counts.iter().sum::<u32>(), 1);
                    assert!(last.is_some());
                }
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_thread_is_given_a_set_and_a_priority_by_its_id_and_gets_them_back() {
        use windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL;
        let (to_test, from_test) = std::sync::mpsc::channel::<u32>();
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            // SAFETY: a plain query.
            to_test.send(unsafe { GetCurrentThreadId() }).unwrap();
            let _ = wait.recv();
        });
        let tid = from_test.recv().unwrap();
        let sets = crate::sched::system_cpu_sets();
        assert!(!sets.is_empty());
        let t = Opened::new(tid).expect("a thread of this process opens");
        assert!(t.set_sets(&[sets[0].id]));
        assert!(t.set_sets(&[]));
        let before = t.priority();
        assert!(t.set_priority(THREAD_PRIORITY_BELOW_NORMAL));
        assert_eq!(t.priority(), THREAD_PRIORITY_BELOW_NORMAL);
        assert!(t.set_priority(before));
        // (The ideal processor is a diagnostic: asked for, and whatever the machine says is fine.)
        let _ = t.ideal();
        drop(t);
        assert!(Opened::new(0).is_none());
        done.send(()).unwrap();
        worker.join().unwrap();
    }
    #[test]
    fn ecoqos_is_set_and_taken_back_on_a_thread_of_ours_and_refused_on_none() {
        let (to_test, from_test) = std::sync::mpsc::channel::<u32>();
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            // SAFETY: a plain query.
            to_test.send(unsafe { GetCurrentThreadId() }).unwrap();
            let _ = wait.recv();
        });
        let tid = from_test.recv().unwrap();
        // (Whether the system takes the class depends on its version: both calls say the same.)
        let on = set_eco(tid, true);
        let off = set_eco(tid, false);
        assert_eq!(on, off, "a system that takes the class takes it both ways");
        done.send(()).unwrap();
        worker.join().unwrap();
        assert!(!set_eco(0, true), "no thread, no call");
    }

    #[test]
    fn the_boost_stays_below_the_lane_whatever_is_asked() {
        // The lane HIGHEST: two is taken as one; one stays; off stays off.
        assert_eq!(boost_cap(2, true), 1);
        assert_eq!(boost_cap(1, true), 1);
        assert_eq!(boost_cap(0, true), 0);
        // The lane at normal priority: nothing is below it, so nothing is raised.
        assert_eq!(boost_cap(1, false), 0);
        assert_eq!(boost_cap(2, false), 0);
        // (Out of range is clamped first.)
        assert_eq!(boost_cap(9, true), 1);
        assert_eq!(boost_cap(-3, true), 0);
    }

    #[test]
    fn a_boost_is_put_back_only_to_a_title_thread_still_at_the_level_it_was_given() {
        let raised = Raised { was: 0, level: 1 };
        assert!(put_back_due(1, raised, true));
        // The title changed it after the boost: it stays as the title set it.
        assert!(!put_back_due(-1, raised, true));
        assert!(!put_back_due(0, raised, true));
        assert!(!put_back_due(2, raised, true));
        // The tid is a thread of ours now (not a title thread in the census): never written.
        assert!(!put_back_due(1, raised, false));
    }

    /// The same with real threads: the priority of a thread is written back only when it is still the boosted one.
    #[test]
    fn put_back_writes_only_the_priority_it_gave() {
        use std::sync::mpsc;
        let (tid_tx, tid_rx) = mpsc::channel();
        let (done, stop) = mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            // SAFETY: a plain query.
            tid_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            let _ = stop.recv();
        });
        let tid: u32 = tid_rx.recv().unwrap();
        let t = Opened::new(tid).expect("a thread of this process opens");
        let raised = Raised { was: 0, level: 1 };

        // Raised by us, still ours: put back to what it was.
        assert!(t.set_priority(1));
        assert!(put_back(tid, raised, true));
        assert_eq!(t.priority(), 0);

        // Raised by us, then given another priority: it stays.
        assert!(t.set_priority(1));
        assert!(t.set_priority(-1));
        assert!(!put_back(tid, raised, true));
        assert_eq!(t.priority(), -1, "a priority set after the boost is not clobbered");

        // At the boosted level but no longer a title thread (the tid was reused): nothing is written.
        assert!(t.set_priority(1));
        assert!(!put_back(tid, raised, false));
        assert_eq!(t.priority(), 1);

        done.send(()).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn the_presenting_thread_is_the_last_one_that_said_so() {
        std::thread::spawn(|| {
            note_present();
            // SAFETY: a plain query.
            assert_eq!(present_tid(), unsafe { GetCurrentThreadId() });
            note_present();
            assert_eq!(present_tid(), unsafe { GetCurrentThreadId() });
        })
        .join()
        .unwrap();
        assert_ne!(present_tid(), 0);
    }
}

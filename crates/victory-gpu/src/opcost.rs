//! What the threads that translate lists spend their time on, by operation (`VICTORY_LIST_OPS=1`, diagnostics builds): for
//! each of a few operations the translators do over and over for each draw, how many times a frame and how long all
//! of them took, inclusive (an operation inside another is in both: `bind` holds `tables`, which holds `make_listed`, ...)
//! and with the clock's own cost (some 25-30 ns for the two reads of it) in each. The line is in the log with the one of
//! `VICTORY_THIN`, every five seconds. Wall time of the threads, descheduled time in it.
//!
//! `VICTORY_LIST_OPS=2` adds what the wall time cannot say: how much of it the thread was on a processor and how much it
//! was blocked (a lock, `MakeResident`, a page the system had to bring back, a driver call that waited). One call in
//! sixteen of each operation also reads the thread's cycle counter (`QueryThreadCycleTime`, a system call of some 0.4 us,
//! with its own cost taken off), so the share is a sample, and only means something for an operation that takes several
//! microseconds. The CUT6 cutscene runs read it: the translators spend 2.4 s of thread time a frame in their calls
//! while their processor time is 0.3 s, and the wall time alone cannot say where the rest went.
//!
//! Off, an operation costs one load and one branch.

mod spread;

pub(crate) use spread::{Extra, bump, chunk, lock_waited, wants_lock_waits};

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The operations that are timed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Op {
    /// `descriptor::view_at`: the view a record names.
    ViewAt,
    /// `shadow::lookup`: the copy of a title buffer an address is in.
    Lookup,
    /// `resource::hosted`: the host side of a title texture.
    Hosted,
    /// `HostHeap::keep` and `keep_ref`: what a slot shows is kept.
    Keep,
    /// `HostHeap::make_listed`: a slot made from a record, within a recording.
    MakeListed,
    /// `make_twinned`: a view made in the host's heap (the driver's calls are in it).
    MakeTwinned,
    /// `draw::readable`: what a draw reads is brought up to date.
    Readable,
    /// `State::tables`: the descriptor tables of a draw.
    Tables,
    /// `State::bind`: everything a draw sets.
    Bind,
    /// `host::resident`: new card memory made resident (the call waits for the system, and for the batch it joins).
    Resident,
    /// `shadow::loose`: the copy of a window of title memory outside the buffers (made on a miss).
    Loose,
    /// `resource::texture_at`: the resource of a texture placed in title memory (made on first use).
    PlacedAt,
    /// `texture::staging`: the staging buffer of a texture (a piece of the pool, or an upload buffer).
    Staging,
    /// `host::retire_resource`: a resource a slot let go is handed to the line of retired objects.
    Retire,
    /// `HostHeap::dynamic` and `dynamic_run`: free dynamic slots asked for (the wait for the lock of the slots is in it).
    Dynamic,
    /// `RecordHash::of_table` and `of_named`: the title's descriptor records of a table read and hashed.
    RecordKey,
    /// The driver's `CreateConstantBufferView` / `CreateShaderResourceView` of a view made in the host's heap (in `make_twinned`).
    CreateView,
    /// The driver's `CopyDescriptorsSimple` of one slot made from a descriptor already made (`copy_from`, `copy_to`).
    CopyDesc,
    /// One chunk of a recording's calls translated (`thin::Recording::run`): everything a translator does for it, inclusive.
    Translate,
    /// `State::prepare_for`: a draw's pipeline, `bind`, vertex and index buffers.
    Prepare,
    /// `pipeline::host_pipeline`: the host pipeline of a title pipeline asked for (it may be made then, or waited for).
    Pipeline,
    /// `Shadow::refresh`: a copy of title memory brought up to date for a list.
    Refresh,
    /// `thin::back_list`: a list of ours for a recording (a new one is made in the driver).
    BackList,
    /// `list::summarize`: a closed list's summary.
    Close,
    /// `overlay::fill_entry`: one entry of a table made afresh.
    Fill,
    /// `HostList::scratch_held`: upload memory for a constant buffer's bytes.
    Scratch,
    /// `HostHeap::make_at`: a view made at a slot.
    MakeAt,
    /// `State::early_textures`: the textures picked by index, before anything asks for them.
    EarlyTextures,
    /// `State::memory_ready`: what a shader reads of title memory by address.
    MemoryReady,
    /// `State::root_srv_index`: a root SRV given a slot of the view heap.
    RootSrv,
    /// `shadow::snapshot_shared`: the flat copy of the table of title buffers made (its wait for the mutex is not in it).
    SnapBuild,
    /// `shadow::make_copy`: the copy of a title buffer made (the driver's calls are in it).
    MakeCopy,
    /// `shadow::Making::claim`: a thread waits for another's making of the same copy.
    Claim,
}

const N: usize = 33;
const NAMES: [&str; N] = [
    "view_at",
    "shadow lookup",
    "hosted",
    "keep",
    "make_listed",
    "make_twinned",
    "readable",
    "tables",
    "bind",
    "make_resident",
    "loose",
    "placed_at",
    "staging",
    "retire",
    "dynamic_slots",
    "record_key",
    "create_view",
    "copy_descriptor",
    "translate_chunk",
    "prepare",
    "pipeline_ready",
    "refresh",
    "back_list",
    "close_list",
    "fill_entry",
    "scratch",
    "make_at",
    "early_textures",
    "memory_ready",
    "root_srv",
    "snapshot_build",
    "make_copy",
    "claim_wait",
];

/// One call in this many reads the thread's cycle counter (`VICTORY_LIST_OPS=2`); a power of two.
const SAMPLE: u32 = 16;

/// What `VICTORY_LIST_OPS` says: 0 off, 1 wall time, 2 wall time and the processor share of a sample of calls.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_from(std::env::var("VICTORY_LIST_OPS").ok().as_deref()))
}

fn mode_from(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

fn on() -> bool {
    cfg!(feature = "diagnostics") && mode() > 0
}

fn split() -> bool {
    cfg!(feature = "diagnostics") && mode() >= 2
}

/// Calls and nanoseconds, all threads, since the last line.
static TOTAL: [(AtomicU64, AtomicU64); N] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; N];

/// The sampled calls, all threads, since the last line: how many, their wall nanoseconds, their cycles on a processor.
static TOTAL_CPU: [(AtomicU64, AtomicU64, AtomicU64); N] =
    [const { (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)) }; N];

/// One thread's tallies, not yet in the totals.
struct Local {
    /// Calls and nanoseconds by operation.
    tally: [(u64, u64); N],
    /// The sampled calls: how many, wall nanoseconds, cycles.
    cpu: [(u64, u64, u64); N],
    /// Calls by operation, to take the sample by.
    tick: [u32; N],
    /// Calls added since the tallies were last put in the totals.
    since: u32,
    /// The tails, the waits for counted locks, the longest calls and the chunk in hand (XLATE2).
    spread: spread::Spread,
}

thread_local! {
    static LOCAL: RefCell<Local> = const {
        RefCell::new(Local {
            tally: [(0, 0); N],
            cpu: [(0, 0, 0); N],
            tick: [0; N],
            since: 0,
            spread: spread::Spread::new(),
        })
    };
}

/// Calls to a thread's own tally before it is added to the total.
const FLUSH: u32 = 256;

/// Times an operation until it is dropped: the operation, when it began, and the thread's cycles then if this call is
/// one of the sample, what the thread had waited for counted locks then, and whether the watcher follows it.
pub(crate) struct Timer(Option<(Op, Instant, Option<u64>, u64, bool)>);

#[track_caller]
pub(crate) fn time(op: Op) -> Timer {
    if !on() {
        return Timer(None);
    }
    let cycles = (split() && sampled(op)).then(thread_cycles);
    let followed = spread::tracked(op);
    if followed {
        spread::enter(op, std::panic::Location::caller().line());
    }
    Timer(Some((op, Instant::now(), cycles, spread::lock_wait_now(), followed)))
}

/// Whether this call of `op` on this thread is one of the sample (the first, then every [`SAMPLE`]th).
fn sampled(op: Op) -> bool {
    LOCAL
        .try_with(|local| {
            let mut local = local.borrow_mut();
            let tick = &mut local.tick[op as usize];
            let now = *tick;
            *tick = tick.wrapping_add(1);
            now % SAMPLE == 0
        })
        .unwrap_or(false)
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((op, begun, cycles, lock0, followed)) = self.0.take() {
            let ns = begun.elapsed().as_nanos() as u64;
            let on_cpu = cycles.map(|from| (ns, cycles_between(from, thread_cycles())));
            let lock = spread::lock_wait_now().saturating_sub(lock0);
            if followed {
                spread::leave();
            }
            add(op, ns, on_cpu, lock);
        }
    }
}

/// The cycles this thread has run (0 where there is no counter).
#[cfg(windows)]
fn thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut cycles = 0u64;
    // SAFETY: the pseudo handle of this thread, and an out pointer of the right size.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    cycles
}

#[cfg(not(windows))]
fn thread_cycles() -> u64 {
    0
}

/// The cycles between two reads of [`thread_cycles`], less what a pair of reads costs by itself.
fn cycles_between(from: u64, to: u64) -> u64 {
    to.saturating_sub(from).saturating_sub(read_cost())
}

/// The cycles one read of the counter takes (the median of some back-to-back pairs, once).
fn read_cost() -> u64 {
    static COST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *COST.get_or_init(|| {
        let mut gaps: Vec<u64> = (0..65)
            .map(|_| {
                let a = thread_cycles();
                let b = thread_cycles();
                b.saturating_sub(a)
            })
            .collect();
        gaps.sort_unstable();
        gaps[gaps.len() / 2]
    })
}

/// Thread cycles in a nanosecond (the counter runs at the rate of the timestamp counter), measured once.
fn ghz() -> f64 {
    static GHZ: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *GHZ.get_or_init(|| {
        let (before, began) = (thread_cycles(), Instant::now());
        while began.elapsed() < std::time::Duration::from_millis(3) {
            std::hint::spin_loop();
        }
        let ns = began.elapsed().as_nanos().max(1) as f64;
        (thread_cycles().saturating_sub(before) as f64 / ns).max(0.1)
    })
}

fn add(op: Op, ns: u64, on_cpu: Option<(u64, u64)>, lock: u64) {
    let _ = LOCAL.try_with(|local| {
        let mut local = local.borrow_mut();
        let slot = &mut local.tally[op as usize];
        slot.0 += 1;
        slot.1 += ns;
        local.spread.record(op as usize, ns, lock);
        if let Some((wall, cycles)) = on_cpu {
            let sample = &mut local.cpu[op as usize];
            sample.0 += 1;
            sample.1 += wall;
            sample.2 += cycles;
        }
        local.since += 1;
        if local.since >= FLUSH {
            let local = &mut *local;
            for (total, mine) in TOTAL.iter().zip(&mut local.tally) {
                total.0.fetch_add(mine.0, Relaxed);
                total.1.fetch_add(mine.1, Relaxed);
                *mine = (0, 0);
            }
            for (total, mine) in TOTAL_CPU.iter().zip(&mut local.cpu) {
                total.0.fetch_add(mine.0, Relaxed);
                total.1.fetch_add(mine.1, Relaxed);
                total.2.fetch_add(mine.2, Relaxed);
                *mine = (0, 0, 0);
            }
            local.spread.flush();
            local.since = 0;
        }
    });
}

/// The share of the wall time of a sample that was on a processor, from its wall nanoseconds, its cycles and the
/// cycles in a nanosecond: 0 to 1.
fn on_processor(wall_ns: u64, cycles: u64, ghz: f64) -> f64 {
    if wall_ns == 0 {
        return 0.0;
    }
    (cycles as f64 / ghz / wall_ns as f64).clamp(0.0, 1.0)
}

/// The text of the line: per frame, for each operation that ran, its calls, its time in milliseconds (all threads) and
/// the time of a call; with a sample, the share of that time on a processor and what is left (blocked, in milliseconds
/// a frame).
fn text(
    counts: &[(u64, u64); N],
    sampled: &[(u64, u64, u64); N],
    frames: f64,
    ghz: f64,
) -> Option<String> {
    let parts: Vec<String> = NAMES
        .iter()
        .zip(counts)
        .zip(sampled)
        .filter(|((_, (calls, _)), _)| *calls > 0)
        .map(|((name, &(calls, ns)), &(taken, wall, cycles))| {
            let ms = ns as f64 / 1e6 / frames;
            let base = format!(
                "{name} {:.0} calls {ms:.1} ms ({:.0} ns each",
                calls as f64 / frames,
                ns as f64 / calls as f64
            );
            if taken == 0 {
                return format!("{base})");
            }
            let share = on_processor(wall, cycles, ghz);
            format!(
                "{base}, {:.0}% on a processor of {taken} sampled, ~{:.1} ms blocked)",
                share * 100.0,
                ms * (1.0 - share)
            )
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// For the frame-rate line, with `frames` frames since the last.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut counts = [(0u64, 0u64); N];
    for (total, mine) in TOTAL.iter().zip(&mut counts) {
        *mine = (total.0.swap(0, Relaxed), total.1.swap(0, Relaxed));
    }
    let mut sampled = [(0u64, 0u64, 0u64); N];
    for (total, mine) in TOTAL_CPU.iter().zip(&mut sampled) {
        *mine = (
            total.0.swap(0, Relaxed),
            total.1.swap(0, Relaxed),
            total.2.swap(0, Relaxed),
        );
    }
    let rate = if sampled.iter().any(|s| s.0 > 0) {
        ghz()
    } else {
        1.0
    };
    if let Some(text) = text(&counts, &sampled, frames, rate) {
        tracing::info!(
            "list translation by operation per frame (VICTORY_LIST_OPS; each inside the next is in both, the clock's own 25-30 ns in each): {text}"
        );
    }
    spread::line(frames, &counts);
    if let Some(text) = sites_text(&take_sites(), frames, SITES_SHOWN) {
        tracing::info!(
            "new memory made resident by the line that asked, per frame (VICTORY_LIST_OPS; wall time of the call with its wait in the one-at-a-time batch, all threads; card = the card's own memory, PC = system memory the card reads): {text}"
        );
    }
}

/// Where new memory is: the card's own, the PC's (system memory the card reads), or not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Home {
    Card,
    Pc,
    Unknown,
}

impl Home {
    fn name(self) -> &'static str {
        match self {
            Home::Card => "card",
            Home::Pc => "PC",
            Home::Unknown => "?",
        }
    }
}

/// Where memory made in a heap of `heap_type` lies: a default heap and the card's mapped upload heap are the card's, upload and readback heaps are the
/// PC's, a custom one by the pool it prefers (`pool_l1`: the card's own).
pub(crate) fn home_of(
    heap_type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE,
    pool_l1: bool,
) -> Home {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD,
        D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
    };
    if heap_type == D3D12_HEAP_TYPE_DEFAULT || heap_type == D3D12_HEAP_TYPE_GPU_UPLOAD {
        Home::Card
    } else if heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK {
        Home::Pc
    } else if heap_type == D3D12_HEAP_TYPE_CUSTOM {
        if pool_l1 { Home::Card } else { Home::Pc }
    } else {
        Home::Unknown
    }
}

/// What one line of the code asked to be made resident, in one stretch.
#[derive(Clone, Copy, Debug)]
struct Site {
    at: &'static std::panic::Location<'static>,
    home: Home,
    calls: u64,
    ns: u64,
    longest_ns: u64,
    bytes: u64,
}

/// The sites since the last line (a few dozen at most: a lock and a scan cost less than the call they follow).
static SITES: std::sync::Mutex<Vec<Site>> = std::sync::Mutex::new(Vec::new());

/// Sites kept in a stretch, at most, and the ones a line names.
const SITES_MOST: usize = 64;
const SITES_SHOWN: usize = 8;

/// Whether `resident` calls are told of (`VICTORY_LIST_OPS=1` or `2`, diagnostics builds).
pub(crate) fn sites_on() -> bool {
    on()
}

/// One call that made `bytes` of memory resident in `ns` nanoseconds (its wait in the batch included), asked for at
/// `at`, the memory lying in `home`.
pub(crate) fn resident_at(
    at: &'static std::panic::Location<'static>,
    home: Home,
    bytes: u64,
    ns: u64,
) {
    if !on() {
        return;
    }
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    tally_site(&mut sites, at, home, bytes, ns);
}

fn tally_site(
    sites: &mut Vec<Site>,
    at: &'static std::panic::Location<'static>,
    home: Home,
    bytes: u64,
    ns: u64,
) {
    let same = |s: &Site| s.home == home && s.at.line() == at.line() && s.at.file() == at.file();
    if let Some(site) = sites.iter_mut().find(|s| same(s)) {
        site.calls += 1;
        site.ns += ns;
        site.longest_ns = site.longest_ns.max(ns);
        site.bytes += bytes;
    } else if sites.len() < SITES_MOST {
        sites.push(Site {
            at,
            home,
            calls: 1,
            ns,
            longest_ns: ns,
            bytes,
        });
    }
}

fn take_sites() -> Vec<Site> {
    std::mem::take(&mut *SITES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The text of the sites' line: the `shown` that took the most time, per frame: calls, milliseconds (all threads),
/// the call's mean and longest, and megabytes made.
fn sites_text(sites: &[Site], frames: f64, shown: usize) -> Option<String> {
    if sites.is_empty() || frames <= 0.0 {
        return None;
    }
    let mut order: Vec<&Site> = sites.iter().collect();
    order.sort_by(|a, b| b.ns.cmp(&a.ns).then(a.at.line().cmp(&b.at.line())));
    let total_ns: u64 = sites.iter().map(|s| s.ns).sum();
    let total_calls: u64 = sites.iter().map(|s| s.calls).sum();
    let parts: Vec<String> = order
        .iter()
        .take(shown)
        .map(|s| {
            let file = s.at.file().rsplit(['/', '\\']).next().unwrap_or("?");
            format!(
                "{file}:{} {} {:.1} calls {:.1} ms ({:.2} ms each, longest {:.1} ms, {:.1} MB)",
                s.at.line(),
                s.home.name(),
                s.calls as f64 / frames,
                s.ns as f64 / 1e6 / frames,
                s.ns as f64 / 1e6 / s.calls as f64,
                s.longest_ns as f64 / 1e6,
                s.bytes as f64 / (1 << 20) as f64 / frames
            )
        })
        .collect();
    Some(format!(
        "{:.1} calls {:.1} ms in all: {}",
        total_calls as f64 / frames,
        total_ns as f64 / 1e6 / frames,
        parts.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn here() -> &'static std::panic::Location<'static> {
        std::panic::Location::caller()
    }

    #[test]
    fn a_site_is_a_line_of_code_and_where_the_memory_is() {
        let a = here();
        let b = here();
        assert_ne!(a.line(), b.line());
        let mut sites = Vec::new();
        tally_site(&mut sites, a, Home::Pc, 1 << 20, 4_000_000);
        tally_site(&mut sites, a, Home::Pc, 1 << 20, 6_000_000);
        tally_site(&mut sites, a, Home::Card, 1 << 20, 1_000_000);
        tally_site(&mut sites, b, Home::Pc, 0, 1_000);
        // The same line in two homes is two sites; the same line and home add up.
        assert_eq!(sites.len(), 3);
        let first = sites[0];
        assert_eq!(
            (first.calls, first.ns, first.longest_ns, first.bytes),
            (2, 10_000_000, 6_000_000, 2 << 20)
        );
    }

    #[test]
    fn the_sites_line_names_the_slowest_first_and_per_frame() {
        let a = here();
        let b = here();
        let c = here();
        let mut sites = Vec::new();
        // Over two frames: a, 4 calls of 1 ms; b, 2 calls of 5 ms; c, 1 call of 0.4 ms.
        for _ in 0..4 {
            tally_site(&mut sites, a, Home::Card, 2 << 20, 1_000_000);
        }
        for _ in 0..2 {
            tally_site(&mut sites, b, Home::Pc, 4 << 20, 5_000_000);
        }
        tally_site(&mut sites, c, Home::Unknown, 0, 400_000);
        let said = sites_text(&sites, 2.0, 2).unwrap();
        let file = a.file().rsplit(['/', '\\']).next().unwrap();
        assert!(said.starts_with("3.5 calls 7.2 ms in all: "), "{said}");
        let slow = format!(
            "{file}:{} PC 1.0 calls 5.0 ms (5.00 ms each, longest 5.0 ms, 4.0 MB)",
            b.line()
        );
        let next = format!(
            "{file}:{} card 2.0 calls 2.0 ms (1.00 ms each, longest 1.0 ms, 4.0 MB)",
            a.line()
        );
        assert!(said.contains(&slow), "{said}");
        assert!(said.contains(&next), "{said}");
        // Two shown of three: the slowest first, the smallest left out.
        assert!(said.find(&slow).unwrap() < said.find(&next).unwrap());
        assert!(!said.contains(&format!(":{} ?", c.line())), "{said}");
        assert_eq!(sites_text(&[], 2.0, 8), None);
        assert_eq!(sites_text(&sites, 0.0, 8), None);
    }

    #[test]
    fn one_line_in_every_home_is_three_sites_however_often_it_asks() {
        let mut sites = Vec::new();
        let at = here();
        for i in 0..2 * SITES_MOST {
            let home = [Home::Card, Home::Pc, Home::Unknown][i % 3];
            tally_site(&mut sites, at, home, 0, 1);
        }
        assert_eq!(sites.len(), 3);
        assert_eq!(
            sites.iter().map(|s| s.calls).sum::<u64>(),
            (2 * SITES_MOST) as u64
        );
    }

    #[test]
    fn memory_is_the_cards_in_a_default_or_gpu_upload_heap_or_a_custom_one_that_prefers_the_cards_pool()
     {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(home_of(D3D12_HEAP_TYPE_DEFAULT, false), Home::Card);
        assert_eq!(home_of(D3D12_HEAP_TYPE_UPLOAD, false), Home::Pc);
        assert_eq!(home_of(D3D12_HEAP_TYPE_READBACK, false), Home::Pc);
        assert_eq!(home_of(D3D12_HEAP_TYPE_CUSTOM, false), Home::Pc);
        assert_eq!(home_of(D3D12_HEAP_TYPE_CUSTOM, true), Home::Card);
        assert_eq!(home_of(D3D12_HEAP_TYPE_GPU_UPLOAD, false), Home::Card);
        assert_eq!(home_of(D3D12_HEAP_TYPE(99), false), Home::Unknown);
    }

    #[test]
    fn the_names_are_one_for_each_operation_in_order() {
        assert_eq!(NAMES[Op::ViewAt as usize], "view_at");
        assert_eq!(NAMES[Op::Bind as usize], "bind");
        assert_eq!(NAMES[Op::Resident as usize], "make_resident");
        assert_eq!(NAMES[Op::Loose as usize], "loose");
        assert_eq!(NAMES[Op::PlacedAt as usize], "placed_at");
        assert_eq!(NAMES[Op::Staging as usize], "staging");
        assert_eq!(NAMES[Op::Retire as usize], "retire");
        assert_eq!(NAMES[Op::Dynamic as usize], "dynamic_slots");
        assert_eq!(NAMES[Op::RecordKey as usize], "record_key");
        assert_eq!(NAMES[Op::CreateView as usize], "create_view");
        assert_eq!(NAMES[Op::CopyDesc as usize], "copy_descriptor");
        assert_eq!(NAMES[Op::Translate as usize], "translate_chunk");
        assert_eq!(NAMES[Op::Pipeline as usize], "pipeline_ready");
        assert_eq!(NAMES[Op::Fill as usize], "fill_entry");
        assert_eq!(NAMES[Op::Claim as usize], "claim_wait");
        assert_eq!(Op::Claim as usize + 1, N);
    }

    #[test]
    fn the_line_names_what_ran_per_frame_and_leaves_out_what_did_not() {
        let mut counts = [(0u64, 0u64); N];
        counts[Op::ViewAt as usize] = (40_000, 4_000_000);
        counts[Op::Bind as usize] = (4_000, 40_000_000);
        let said = text(&counts, &[(0, 0, 0); N], 2.0, 1.0).unwrap();
        assert_eq!(
            said,
            "view_at 20000 calls 2.0 ms (100 ns each), bind 2000 calls 20.0 ms (10000 ns each)"
        );
        assert_eq!(text(&[(0, 0); N], &[(0, 0, 0); N], 2.0, 1.0), None);
    }

    #[test]
    fn the_line_says_how_much_of_a_sample_was_on_a_processor() {
        let mut counts = [(0u64, 0u64); N];
        let mut sampled = [(0u64, 0u64, 0u64); N];
        // 4,000 binds in 40 ms over two frames; 250 of them sampled took 5 ms of wall and 5 M cycles at 2 cycles a
        // nanosecond (2.5 ms): half of the wall time on a processor.
        counts[Op::Bind as usize] = (4_000, 40_000_000);
        sampled[Op::Bind as usize] = (250, 5_000_000, 5_000_000);
        let said = text(&counts, &sampled, 2.0, 2.0).unwrap();
        assert_eq!(
            said,
            "bind 2000 calls 20.0 ms (10000 ns each, 50% on a processor of 250 sampled, ~10.0 ms blocked)"
        );
    }

    #[test]
    fn the_share_on_a_processor_is_kept_between_nothing_and_everything() {
        assert_eq!(on_processor(0, 100, 1.0), 0.0);
        assert_eq!(on_processor(1_000, 5_000, 1.0), 1.0);
        assert_eq!(on_processor(1_000, 0, 1.0), 0.0);
        assert!((on_processor(1_000, 500, 1.0) - 0.5).abs() < 1e-12);
        assert!((on_processor(1_000, 1_000, 2.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn the_mode_reads_one_and_two_and_nothing_else() {
        assert_eq!(mode_from(None), 0);
        assert_eq!(mode_from(Some("")), 0);
        assert_eq!(mode_from(Some("0")), 0);
        assert_eq!(mode_from(Some("1")), 1);
        assert_eq!(mode_from(Some(" 2 ")), 2);
        assert_eq!(mode_from(Some("3")), 0);
        assert_eq!(mode_from(Some("yes")), 0);
    }

    #[test]
    fn one_call_in_sixteen_is_sampled_by_operation_and_thread() {
        let picked = std::thread::spawn(|| {
            let ours = (0..4 * SAMPLE).filter(|_| sampled(Op::Keep)).count();
            // Another operation counts by itself: its first call is a sample again.
            (ours, sampled(Op::Bind))
        })
        .join()
        .unwrap();
        assert_eq!(picked, (4, true));
    }

    #[test]
    fn what_a_pair_of_reads_costs_is_taken_off_and_no_more() {
        assert_eq!(cycles_between(1_000, 900), 0);
        let cost = read_cost();
        assert_eq!(cycles_between(0, cost + 7), 7);
        assert_eq!(cycles_between(0, cost), 0);
    }

    #[test]
    fn a_thread_adds_its_tally_to_the_total_every_so_often() {
        let before = TOTAL[Op::Keep as usize].0.load(Relaxed);
        std::thread::spawn(|| {
            for _ in 0..FLUSH {
                add(Op::Keep, 10, None, 0);
            }
        })
        .join()
        .unwrap();
        assert!(TOTAL[Op::Keep as usize].0.load(Relaxed) >= before + u64::from(FLUSH));
        assert!(TOTAL[Op::Keep as usize].1.load(Relaxed) >= 10 * u64::from(FLUSH));
    }

    #[test]
    fn a_sample_goes_to_the_total_with_the_tally() {
        let read = || {
            let t = &TOTAL_CPU[Op::Retire as usize];
            (t.0.load(Relaxed), t.1.load(Relaxed), t.2.load(Relaxed))
        };
        let before = read();
        std::thread::spawn(|| {
            for i in 0..FLUSH {
                add(Op::Retire, 100, (i % 2 == 0).then_some((100, 40)), 0);
            }
        })
        .join()
        .unwrap();
        let after = read();
        assert!(after.0 >= before.0 + u64::from(FLUSH / 2));
        assert!(after.1 >= before.1 + 100 * u64::from(FLUSH / 2));
        assert!(after.2 >= before.2 + 40 * u64::from(FLUSH / 2));
    }
}

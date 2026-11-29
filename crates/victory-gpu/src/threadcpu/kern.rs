//! KERN1: where the machine's kernel and driver time goes while the title runs (`VICTORY_KERN_STATS=1`).
//!
//! SATUR1 found the 12 logical processors 95 % busy in the steady state: the process accounts for ~8.9 cores, other
//! processes for ~0.9, and ~1.5 to 2 cores are charged to nobody we can name (DPCs and interrupts, the System process,
//! the driver's threads, accounting). The census ([`super::census`]) says what our own threads do; this says the rest.
//! It runs on a thread of its own (`victory-kern`, once in five seconds, a few ms of work) so the frame does not wait
//! for it, and it says one line:
//!
//! - **the whole machine** (`NtQuerySystemInformation`, no session and no file): busy cores split into user, DPC,
//!   interrupt and the rest of the kernel (`SystemProcessorPerformanceInformation`: the DPC and interrupt time that
//!   the threads' own times never show), DPCs, interrupts and switches a second (`SystemInterruptInformation`);
//! - **every process** (`SystemProcessInformation`, one call): ours (user and kernel, page faults, hard faults), the
//!   System process (and its threads by the kernel module they start in: `nvlddmkm.sys`, `dxgkrnl.sys`, ...), the
//!   other processes by name, and what is left of the busy cores that no process was charged;
//! - **our threads** by role (the census's walk): the title's, ours by group, the driver's by module, user and
//!   kernel apart, a frame;
//! - **the counters** (PDH, the system's own, read-only): page faults by kind, exceptions, system calls, the card's
//!   memory (adapter and per process: dedicated, shared, local, non-local) and its engines' use by owner
//!   (ours, System, the rest: the paging copies of the memory manager run on the Copy engines);
//! - the cost of the sampler itself.
//!
//! `VICTORY_KERN_CSV=<path>` also appends the numbers as one row per interval (the path must be on G:).
//! `VICTORY_KERN_GPU=0` leaves the card's PDH counters out (they walk the engines and the memory of every process, which the system
//! does under its own locks: read the sampler's cost at the end of the line before trusting a number beside it).

use std::collections::HashMap;
use std::io::Write;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::census::{self, Kind};
use super::switches;

use windows_sys::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY,
    PDH_MORE_DATA, PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData,
    PdhGetFormattedCounterArrayW, PdhGetFormattedCounterValue, PdhOpenQueryW,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};

/// Seconds between two lines.
const EVERY_S: u64 = 5;
/// `PDH_FMT_NOCAP100`: a value above 100 is not cut to 100.
const PDH_FMT_NOCAP100: u32 = 0x8000;
const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
const MB: f64 = 1024.0 * 1024.0;

/// Whether the sampler runs (`VICTORY_KERN_STATS` set, and not `0`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_KERN_STATS").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Starts the sampler thread, once, if the switch is on (the meter's line calls this every time).
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    ONCE.call_once(|| {
        if let Err(e) = std::thread::Builder::new()
            .name("victory-kern".into())
            .spawn(run)
        {
            tracing::warn!(error = %e, "KERN1: no thread for the sampler (said once)");
        }
    });
}

fn run() {
    let mut sampler = Sampler::new();
    loop {
        sampler.tick();
        std::thread::sleep(Duration::from_secs(EVERY_S));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Readers of the system's tables (pure over bytes, so the layouts are tested).

fn u16_at(b: &[u8], at: usize) -> u16 {
    b.get(at..at + 2)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u16::from_le_bytes)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

/// One logical processor's times since the boot (100 ns) and its interrupt count
/// (`SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION`, 48 bytes; `kernel` includes `idle`, `dpc` and `interrupt`).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Cpu {
    pub idle: u64,
    pub kernel: u64,
    pub user: u64,
    pub dpc: u64,
    pub interrupt: u64,
    pub interrupts: u32,
}

pub(crate) fn parse_cpus(buf: &[u8]) -> Vec<Cpu> {
    buf.chunks_exact(48)
        .map(|c| Cpu {
            idle: u64_at(c, 0),
            kernel: u64_at(c, 8),
            user: u64_at(c, 16),
            dpc: u64_at(c, 24),
            interrupt: u64_at(c, 32),
            interrupts: u32_at(c, 40),
        })
        .collect()
}

/// One logical processor's counts since the boot (`SYSTEM_INTERRUPT_INFORMATION`, 24 bytes).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Ints {
    pub switches: u32,
    pub dpcs: u32,
}

pub(crate) fn parse_ints(buf: &[u8]) -> Vec<Ints> {
    buf.chunks_exact(24)
        .map(|c| Ints {
            switches: u32_at(c, 0),
            dpcs: u32_at(c, 4),
        })
        .collect()
}

/// A fixed-size answer of `NtQuerySystemInformation` for every processor.
fn per_cpu(call: switches::Query, class: u32, record: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; record * 256];
    let mut needed = 0u32;
    // SAFETY: the buffer is as long as the length given; the call writes at most that.
    let status = unsafe { call(class, buf.as_mut_ptr(), buf.len() as u32, &mut needed) };
    if status < 0 {
        return None;
    }
    buf.truncate((needed as usize).min(buf.len()));
    Some(buf)
}

/// What the machine did between two readings, in cores (processor time over wall time).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Machine {
    pub busy: f64,
    pub user: f64,
    /// Kernel time that is not idle: includes `dpc` and `interrupt`.
    pub privileged: f64,
    pub dpc: f64,
    pub interrupt: f64,
    pub other_kernel: f64,
    /// The most DPC time any one logical processor spent.
    pub max_dpc: f64,
    pub interrupts_s: f64,
}

pub(crate) fn machine(before: &[Cpu], now: &[Cpu], wall_ms: f64) -> Machine {
    let per = |t: u64| t as f64 / (wall_ms.max(1e-9) * 1e4);
    let mut m = Machine::default();
    let (mut idle, mut kernel, mut user, mut dpc, mut interrupt, mut count) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for (n, b) in now.iter().zip(before) {
        idle += n.idle.saturating_sub(b.idle);
        kernel += n.kernel.saturating_sub(b.kernel);
        user += n.user.saturating_sub(b.user);
        let d = n.dpc.saturating_sub(b.dpc);
        dpc += d;
        interrupt += n.interrupt.saturating_sub(b.interrupt);
        count += u64::from(n.interrupts.wrapping_sub(b.interrupts));
        m.max_dpc = m.max_dpc.max(per(d));
    }
    m.user = per(user);
    m.privileged = per(kernel.saturating_sub(idle));
    m.dpc = per(dpc);
    m.interrupt = per(interrupt);
    m.other_kernel = (m.privileged - m.dpc - m.interrupt).max(0.0);
    m.busy = m.user + m.privileged;
    m.interrupts_s = count as f64 * 1e3 / wall_ms.max(1e-9);
    m
}

/// A process as the system's table says it (`SYSTEM_PROCESS_INFORMATION`, 0x100 bytes, then its threads of 0x50).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Proc {
    pub pid: u32,
    pub name: String,
    pub create: i64,
    pub user: u64,
    pub kernel: u64,
    pub cycles: u64,
    pub faults: u32,
    pub hard_faults: u32,
    /// Where the process's record starts in the table, and how many threads follow it.
    pub at: usize,
    pub threads: u32,
}

const PROCESS_SIZE: usize = 0x100;
const THREAD_SIZE: usize = 0x50;

/// The processes of a table the system filled in. `base` is the address the table was read at (the image names are
/// pointers into it).
pub(crate) fn parse_procs(buf: &[u8], base: usize) -> Vec<Proc> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + PROCESS_SIZE <= buf.len() {
        let next = u32_at(buf, at) as usize;
        let len = usize::from(u16_at(buf, at + 0x38));
        let ptr = u64_at(buf, at + 0x40) as usize;
        let name = ptr
            .checked_sub(base)
            .and_then(|off| buf.get(off..off + len))
            .map(|b| {
                String::from_utf16_lossy(
                    &b.chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect::<Vec<_>>(),
                )
            })
            .unwrap_or_default();
        let pid = u64_at(buf, at + 0x50) as u32;
        out.push(Proc {
            pid,
            name: if name.is_empty() && pid == 0 {
                "Idle".into()
            } else {
                name
            },
            create: u64_at(buf, at + 0x20) as i64,
            user: u64_at(buf, at + 0x28),
            kernel: u64_at(buf, at + 0x30),
            cycles: u64_at(buf, at + 0x18),
            faults: u32_at(buf, at + 0x80),
            hard_faults: u32_at(buf, at + 0x10),
            at,
            threads: u32_at(buf, at + 4),
        });
        if next == 0 {
            break;
        }
        at += next;
    }
    out
}

/// A thread of a process in the table: id, start address, and what it ran (kernel + user, 100 ns).
pub(crate) fn parse_threads(buf: &[u8], p: &Proc) -> Vec<(u32, u64, u64)> {
    (0..p.threads as usize)
        .filter_map(|i| {
            let t = p.at + PROCESS_SIZE + i * THREAD_SIZE;
            (t + THREAD_SIZE <= buf.len()).then(|| {
                (
                    u64_at(buf, t + 0x30) as u32,
                    u64_at(buf, t + 0x20),
                    u64_at(buf, t) + u64_at(buf, t + 8),
                )
            })
        })
        .collect()
}

/// A kernel module: where it is loaded and what it is called.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Module {
    pub base: u64,
    pub size: u64,
    pub name: String,
}

/// The modules of `SystemModuleInformation` (a count, then `RTL_PROCESS_MODULE_INFORMATION` of 0x128 bytes).
pub(crate) fn parse_modules(buf: &[u8]) -> Vec<Module> {
    let count = u32_at(buf, 0) as usize;
    (0..count)
        .filter_map(|i| {
            let m = 8 + i * 0x128;
            let entry = buf.get(m..m + 0x128)?;
            let base = u64_at(entry, 0x10);
            if base == 0 {
                return None;
            }
            let path = &entry[0x28..];
            let from = usize::from(u16_at(entry, 0x26)).min(path.len());
            let name: Vec<u8> = path[from..]
                .iter()
                .copied()
                .take_while(|&c| c != 0)
                .collect();
            Some(Module {
                base,
                size: u64::from(u32_at(entry, 0x18)),
                name: String::from_utf8_lossy(&name).into_owned(),
            })
        })
        .collect()
}

/// The module that holds `address`, `"?"` if none does (no start address, or the list is not there).
pub(crate) fn module_at(modules: &[Module], address: u64) -> &str {
    if address == 0 {
        return "no start address";
    }
    modules
        .iter()
        .find(|m| address >= m.base && address - m.base < m.size)
        .map_or("?", |m| m.name.as_str())
}

/// The table of `class`, grown until it fits (the caller's buffer is kept between calls).
fn table(call: switches::Query, class: u32, buf: &mut Vec<u8>) -> bool {
    if buf.len() < 1 << 20 {
        buf.resize(1 << 20, 0);
    }
    for _ in 0..6 {
        let mut needed = 0u32;
        // SAFETY: the buffer is as long as the length given; the call writes at most that and says what it needs.
        let status = unsafe { call(class, buf.as_mut_ptr(), buf.len() as u32, &mut needed) };
        if status >= 0 {
            buf.truncate((needed as usize).min(buf.len()));
            return true;
        }
        if status != STATUS_INFO_LENGTH_MISMATCH {
            return false;
        }
        let size = (needed as usize + (256 << 10)).max(buf.len() + (256 << 10));
        if size > 64 << 20 {
            return false;
        }
        buf.resize(size, 0);
    }
    false
}

// ---------------------------------------------------------------------------------------------------------------------
// The system's counters (PDH).

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The text of a wide string the counters library owns.
///
/// # Safety
/// `p` is null or points to a NUL-terminated wide string.
unsafe fn from_wide(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated string, as the caller says.
    unsafe {
        let len = (0..).take_while(|&i| *p.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
    }
}

/// The scalar counters: the key of the CSV, the path (English names).
const SCALARS: &[(&str, &str)] = &[
    ("pf", "\\Memory\\Page Faults/sec"),
    ("transition", "\\Memory\\Transition Faults/sec"),
    ("zero", "\\Memory\\Demand Zero Faults/sec"),
    ("cow", "\\Memory\\Write Copies/sec"),
    ("reads", "\\Memory\\Page Reads/sec"),
    ("pages_in", "\\Memory\\Pages Input/sec"),
    ("switches", "\\System\\Context Switches/sec"),
    ("syscalls", "\\System\\System Calls/sec"),
    ("exceptions", "\\System\\Exception Dispatches/sec"),
    ("dpc_pct", "\\Processor Information(_Total)\\% DPC Time"),
    (
        "intr_pct",
        "\\Processor Information(_Total)\\% Interrupt Time",
    ),
    (
        "priv_pct",
        "\\Processor Information(_Total)\\% Privileged Time",
    ),
    ("dpcs", "\\Processor Information(_Total)\\DPCs Queued/sec"),
    ("intrs", "\\Processor Information(_Total)\\Interrupts/sec"),
    ("freq", "\\Processor Information(_Total)\\Actual Frequency"),
];

/// The counters that come as one value for each instance (a process, an adapter, an engine).
const ARRAYS: &[(&str, &str)] = &[
    ("adapter_ded", "\\GPU Adapter Memory(*)\\Dedicated Usage"),
    ("adapter_shared", "\\GPU Adapter Memory(*)\\Shared Usage"),
    ("proc_ded", "\\GPU Process Memory(*)\\Dedicated Usage"),
    ("proc_shared", "\\GPU Process Memory(*)\\Shared Usage"),
    ("proc_local", "\\GPU Process Memory(*)\\Local Usage"),
    ("proc_nonlocal", "\\GPU Process Memory(*)\\Non Local Usage"),
    ("engine", "\\GPU Engine(*)\\Utilization Percentage"),
];

struct Pdh {
    query: PDH_HQUERY,
    scalars: Vec<(&'static str, PDH_HCOUNTER)>,
    arrays: Vec<(&'static str, PDH_HCOUNTER)>,
}

impl Pdh {
    fn open(gpu: bool) -> Option<Self> {
        let mut query: PDH_HQUERY = std::ptr::null_mut();
        // SAFETY: opens a query on the live counters; `query` is written by the call.
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
            return None;
        }
        let mut pdh = Pdh {
            query,
            scalars: Vec::new(),
            arrays: Vec::new(),
        };
        let mut failed = Vec::new();
        for (key, path) in SCALARS {
            match pdh.add(path) {
                Some(h) => pdh.scalars.push((*key, h)),
                None => failed.push(*path),
            }
        }
        for (key, path) in ARRAYS {
            if !gpu && path.starts_with("\\GPU") {
                continue;
            }
            match pdh.add(path) {
                Some(h) => pdh.arrays.push((*key, h)),
                None => failed.push(*path),
            }
        }
        if !failed.is_empty() {
            tracing::warn!(
                "KERN1: counters the system does not have (said once): {}",
                failed.join(", ")
            );
        }
        Some(pdh)
    }

    fn add(&self, path: &str) -> Option<PDH_HCOUNTER> {
        let path = wide(path);
        let mut counter: PDH_HCOUNTER = std::ptr::null_mut();
        // SAFETY: a NUL-terminated path and an out handle; the query is open.
        (unsafe { PdhAddEnglishCounterW(self.query, path.as_ptr(), 0, &mut counter) } == 0)
            .then_some(counter)
    }

    fn collect(&self) -> bool {
        // SAFETY: the query is open.
        unsafe { PdhCollectQueryData(self.query) == 0 }
    }

    fn scalar(&self, key: &str) -> Option<f64> {
        let h = self.scalars.iter().find(|s| s.0 == key)?.1;
        let mut value = PDH_FMT_COUNTERVALUE::default();
        // SAFETY: a counter of the open query and an out value.
        let status = unsafe {
            PdhGetFormattedCounterValue(
                h,
                PDH_FMT_DOUBLE | PDH_FMT_NOCAP100,
                std::ptr::null_mut(),
                &mut value,
            )
        };
        // SAFETY: the format asked for was a double.
        (status == 0 && matches!(value.CStatus, 0 | 1))
            .then(|| unsafe { value.Anonymous.doubleValue })
    }

    fn array(&self, key: &str) -> Vec<(String, f64)> {
        let Some(h) = self.arrays.iter().find(|s| s.0 == key).map(|s| s.1) else {
            return Vec::new();
        };
        let format = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100;
        let (mut size, mut count) = (0u32, 0u32);
        // SAFETY: the first call only asks how large the answer is.
        let status = unsafe {
            PdhGetFormattedCounterArrayW(h, format, &mut size, &mut count, std::ptr::null_mut())
        };
        if status != PDH_MORE_DATA {
            return Vec::new();
        }
        for _ in 0..3 {
            // (A buffer of u64: the items need 8 bytes of alignment.)
            let mut buf = vec![0u64; (size as usize).div_ceil(8) + 1];
            // SAFETY: the buffer is as long as `size` says; the items and their names are written into it.
            let status = unsafe {
                PdhGetFormattedCounterArrayW(
                    h,
                    format,
                    &mut size,
                    &mut count,
                    buf.as_mut_ptr().cast(),
                )
            };
            if status == 0 {
                let items: &[PDH_FMT_COUNTERVALUE_ITEM_W] =
                    // SAFETY: `count` items were written at the start of the buffer.
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(), count as usize) };
                return items
                    .iter()
                    .filter(|it| matches!(it.FmtValue.CStatus, 0 | 1))
                    // SAFETY: the name points into `buf`; the value was asked for as a double.
                    .map(|it| unsafe { (from_wide(it.szName), it.FmtValue.Anonymous.doubleValue) })
                    .collect();
            }
            if status != PDH_MORE_DATA {
                break;
            }
        }
        Vec::new()
    }
}

impl Drop for Pdh {
    fn drop(&mut self) {
        // SAFETY: the query is open and not used again.
        unsafe { PdhCloseQuery(self.query) };
    }
}

/// The process id in the name of a counter's instance (`pid_1234_luid_...`).
pub(crate) fn pid_of(instance: &str) -> Option<u32> {
    instance
        .strip_prefix("pid_")?
        .split('_')
        .next()?
        .parse()
        .ok()
}

/// The engine type in an engine's instance name (`..._eng_3_engtype_Copy` is `Copy`).
pub(crate) fn engtype_of(instance: &str) -> Option<&str> {
    instance.split_once("engtype_").map(|(_, t)| t)
}

/// The adapter part of an instance name (`luid_0x00000000_0x00011360_phys_0`).
pub(crate) fn luid_of(instance: &str) -> Option<&str> {
    let rest = &instance[instance.find("luid_")?..];
    let phys = rest.find("_phys_")? + "_phys_".len();
    let end = rest[phys..].find('_').map_or(rest.len(), |p| phys + p);
    Some(&rest[..end])
}

// ---------------------------------------------------------------------------------------------------------------------
// The sampler.

/// The columns of the CSV, in the order they are put (the same code makes the header and the rows).
#[derive(Default)]
struct Fields(Vec<(&'static str, f64)>);

impl Fields {
    /// Sets a column (the first `put` of a key says where it stands).
    fn put(&mut self, key: &'static str, value: f64) {
        match self.0.iter_mut().find(|f| f.0 == key) {
            Some(f) => f.1 = value,
            None => self.0.push((key, value)),
        }
    }
}

/// The scalar counters' columns of the CSV, by counter.
const PDH_COLUMNS: &[(&str, &str)] = &[
    ("pf", "pdh_pf"),
    ("transition", "pdh_transition"),
    ("zero", "pdh_zero"),
    ("cow", "pdh_cow"),
    ("reads", "pdh_reads"),
    ("pages_in", "pdh_pages_in"),
    ("exceptions", "pdh_exceptions"),
    ("syscalls", "pdh_syscalls"),
    ("switches", "pdh_switches"),
    ("dpcs", "pdh_dpcs"),
    ("intrs", "pdh_intrs"),
    ("freq", "pdh_freq_mhz"),
];

/// The card's columns of the CSV.
const GPU_COLUMNS: &[&str] = &[
    "gpu_adapter_ded_mb",
    "gpu_adapter_shared_mb",
    "gpu_ours_ded_mb",
    "gpu_ours_shared_mb",
    "gpu_ours_local_mb",
    "gpu_ours_nonlocal_mb",
    "gpu_others_ded_mb",
    "gpu_copy_ours_pct",
    "gpu_copy_system_pct",
    "gpu_copy_others_pct",
];

/// What a process had run at the line before.
#[derive(Clone, Copy)]
struct Was {
    user: u64,
    kernel: u64,
    cycles: u64,
    faults: u32,
    hard: u32,
}

struct Sampler {
    pid: u32,
    me: u32,
    call: Option<switches::Query>,
    buf: Vec<u8>,
    at: Option<Instant>,
    frame: u64,
    cpus: Vec<Cpu>,
    ints: Vec<Ints>,
    procs: HashMap<(u32, i64), Was>,
    system_threads: HashMap<u32, u64>,
    rows: HashMap<u32, (u64, u64)>,
    known: HashMap<u32, (String, Kind)>,
    modules: Vec<Module>,
    modules_tries: u32,
    pdh: Option<Pdh>,
    csv: Option<std::fs::File>,
    header_done: bool,
}

impl Sampler {
    fn new() -> Self {
        let gpu = std::env::var_os("VICTORY_KERN_GPU").is_none_or(|v| v != "0");
        let csv = std::env::var_os("VICTORY_KERN_CSV").and_then(|path| {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path);
            if let Err(e) = &file {
                tracing::warn!(error = %e, ?path, "KERN1: the CSV cannot be opened (said once)");
            }
            file.ok()
        });
        let header_done = csv
            .as_ref()
            .is_some_and(|f| f.metadata().is_ok_and(|m| m.len() > 0));
        let pdh = Pdh::open(gpu);
        if pdh.is_none() {
            tracing::warn!("KERN1: no counters library (said once)");
        }
        Sampler {
            // SAFETY: plain queries of the calling thread and process.
            pid: unsafe { GetCurrentProcessId() },
            me: unsafe { GetCurrentThreadId() },
            call: switches::query(),
            buf: Vec::new(),
            at: None,
            frame: 0,
            cpus: Vec::new(),
            ints: Vec::new(),
            procs: HashMap::new(),
            system_threads: HashMap::new(),
            rows: HashMap::new(),
            known: HashMap::new(),
            modules: Vec::new(),
            modules_tries: 0,
            pdh,
            csv,
            header_done,
        }
    }

    /// One reading, and the line since the one before (the first only takes the starting values).
    fn tick(&mut self) {
        let began = Instant::now();
        let Some(call) = self.call else {
            return;
        };
        if self.modules.is_empty() && self.modules_tries < 3 {
            self.modules_tries += 1;
            let mut raw = Vec::new();
            if table(call, 11, &mut raw) {
                self.modules = parse_modules(&raw);
            }
        }
        let cpus = per_cpu(call, 8, 48)
            .map(|b| parse_cpus(&b))
            .unwrap_or_default();
        let ints = per_cpu(call, 23, 24)
            .map(|b| parse_ints(&b))
            .unwrap_or_default();
        let have_table = table(call, 5, &mut self.buf);
        let procs = if have_table {
            parse_procs(&self.buf, self.buf.as_ptr() as usize)
        } else {
            Vec::new()
        };
        let rows = census::snapshot(&mut self.known);
        let frame = crate::frame::current();
        let pdh_began = Instant::now();
        let pdh_ok = self.pdh.as_ref().is_some_and(|p| p.collect());
        let wall = self.at.map(|t| t.elapsed().as_secs_f64() * 1e3);
        let mut fields = Fields::default();
        let mut text = None;
        if let Some(wall) = wall {
            let frames = frame.saturating_sub(self.frame);
            text = Some(self.line(
                &cpus,
                &ints,
                &procs,
                &rows,
                pdh_ok,
                wall,
                frames,
                &mut fields,
            ));
        }
        // What the next line is measured against.
        self.at = Some(Instant::now());
        self.frame = frame;
        self.cpus = cpus;
        self.ints = ints;
        self.rows = rows.iter().map(|r| (r.tid, (r.user, r.kernel))).collect();
        self.known.retain(|tid, _| self.rows.contains_key(tid));
        self.procs = procs
            .iter()
            .map(|p| {
                (
                    (p.pid, p.create),
                    Was {
                        user: p.user,
                        kernel: p.kernel,
                        cycles: p.cycles,
                        faults: p.faults,
                        hard: p.hard_faults,
                    },
                )
            })
            .collect();
        if let Some(mut text) = text {
            let took = began.elapsed().as_secs_f64() * 1e3;
            let pdh_ms = pdh_began.elapsed().as_secs_f64() * 1e3;
            text.push_str(&format!("; this sampler's own call took {took:.1} ms (the counters' collection and reading {pdh_ms:.1})"));
            fields.put("sampler_ms", took);
            tracing::info!("{text}");
            self.write_csv(&fields);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn line(
        &mut self,
        cpus: &[Cpu],
        ints: &[Ints],
        procs: &[Proc],
        rows: &[census::Row],
        pdh_ok: bool,
        wall: f64,
        frames: u64,
        f: &mut Fields,
    ) -> String {
        let n = cpus.len().max(1);
        let secs = wall / 1e3;
        let cores = |ticks: u64| ticks as f64 / (wall.max(1e-9) * 1e4);
        // A frame's ms from cores: `-` before the world has frames.
        let per_frame = |c: f64| {
            if frames > 0 {
                format!("{:.1}", c * wall / frames as f64)
            } else {
                "-".into()
            }
        };
        let m = if self.cpus.len() == cpus.len() {
            machine(&self.cpus, cpus, wall)
        } else {
            Machine::default()
        };
        let (switches, dpcs) = if self.ints.len() == ints.len() {
            ints.iter().zip(&self.ints).fold((0u64, 0u64), |a, (n, b)| {
                (
                    a.0 + u64::from(n.switches.wrapping_sub(b.switches)),
                    a.1 + u64::from(n.dpcs.wrapping_sub(b.dpcs)),
                )
            })
        } else {
            (0, 0)
        };
        f.put("wall_ms", wall);
        f.put("frames", frames as f64);
        f.put("logical", n as f64);
        for (k, v) in [
            ("busy", m.busy),
            ("sys_user", m.user),
            ("sys_priv", m.privileged),
            ("dpc", m.dpc),
            ("interrupt", m.interrupt),
            ("kernel_other", m.other_kernel),
            ("dpc_max_cpu", m.max_dpc),
        ] {
            f.put(k, v);
        }
        f.put("interrupts_s", m.interrupts_s);
        f.put("dpcs_s", dpcs as f64 / secs);
        f.put("switches_s", switches as f64 / secs);

        // Every process: ours, System, the others by name.
        let mut by_name: HashMap<&str, f64> = HashMap::new();
        let (mut ours, mut system, mut charged) = ((0.0, 0.0), (0.0, 0.0), 0.0);
        let (mut ours_cycles, mut ours_ticks, mut ours_faults, mut ours_hard) =
            (0u64, 0u64, 0u32, 0u32);
        let mut system_cycles = 0u64;
        let mut system_threads: Vec<(u32, u64, u64)> = Vec::new();
        for p in procs {
            if p.pid == 0 {
                continue;
            }
            let was = self.procs.get(&(p.pid, p.create)).copied().unwrap_or(Was {
                user: 0,
                kernel: 0,
                cycles: 0,
                faults: 0,
                hard: 0,
            });
            let (du, dk) = (
                p.user.saturating_sub(was.user),
                p.kernel.saturating_sub(was.kernel),
            );
            charged += cores(du + dk);
            if p.pid == self.pid {
                ours = (cores(du), cores(dk));
                ours_cycles = p.cycles.saturating_sub(was.cycles);
                ours_ticks = du + dk;
                ours_faults = p.faults.wrapping_sub(was.faults);
                ours_hard = p.hard_faults.wrapping_sub(was.hard);
            } else if p.pid == 4 {
                system = (cores(du), cores(dk));
                system_cycles = p.cycles.saturating_sub(was.cycles);
                system_threads = parse_threads(&self.buf, p);
            } else {
                *by_name.entry(p.name.as_str()).or_default() += cores(du + dk);
            }
        }
        let others: f64 = by_name.values().sum();
        let mut top: Vec<(&str, f64)> = by_name.into_iter().filter(|(_, c)| *c >= 0.02).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_text: Vec<String> = top
            .iter()
            .take(6)
            .map(|(name, c)| format!("{name} {c:.2}"))
            .collect();
        let clock = if ours_ticks > 0 {
            ours_cycles as f64 / (ours_ticks as f64 * 100.0)
        } else {
            0.0
        };
        f.put("ours_user", ours.0);
        f.put("ours_kernel", ours.1);
        f.put("system_user", system.0);
        f.put("system_kernel", system.1);
        f.put("others", others);
        f.put("charged", charged);
        f.put("uncharged", m.busy - charged);
        f.put("ours_clock_ghz", clock);
        f.put("ours_faults_s", f64::from(ours_faults) / secs);
        f.put("ours_hard_faults_s", f64::from(ours_hard) / secs);

        // The System process's threads by the module they start in.
        let mut by_module: HashMap<&str, f64> = HashMap::new();
        let mut resolved = 0usize;
        for (tid, start, ticks) in &system_threads {
            let was = self.system_threads.get(tid).copied().unwrap_or(*ticks);
            let module = module_at(&self.modules, *start);
            resolved += usize::from(module != "?" && module != "no start address");
            *by_module.entry(module).or_default() += cores(ticks.saturating_sub(was));
        }
        self.system_threads = system_threads.iter().map(|t| (t.0, t.2)).collect();
        let mut modules: Vec<(&str, f64)> =
            by_module.into_iter().filter(|(_, c)| *c >= 0.005).collect();
        modules.sort_by(|a, b| b.1.total_cmp(&a.1));
        let module_text: Vec<String> = modules
            .iter()
            .take(6)
            .map(|(name, c)| format!("{name} {c:.3}"))
            .collect();
        let nv: f64 = modules
            .iter()
            .filter(|m| m.0.to_ascii_lowercase().starts_with("nv"))
            .map(|m| m.1)
            .sum();
        let vid: f64 = modules
            .iter()
            .filter(|m| m.0.eq_ignore_ascii_case("dxgkrnl.sys"))
            .map(|m| m.1)
            .sum();
        f.put("system_nv_threads", nv);
        f.put("system_dxgkrnl_threads", vid);

        // Our threads by role, user and kernel apart.
        let groups = census::groups(rows, &self.rows, wall);
        let (mut role, mut by_role_text) = ([(0.0f64, 0.0f64); 3], Vec::new());
        for g in &groups {
            let i = match g.kind {
                Kind::Title => 0,
                Kind::Ours => 1,
                Kind::Other => 2,
            };
            role[i].0 += g.user_ms;
            role[i].1 += g.kernel_ms;
        }
        for (name, i) in [("title", 0), ("ours", 1), ("driver and system dlls", 2)] {
            by_role_text.push(format!(
                "{name} {}+{} ({}+{} ms a frame user+kernel)",
                fmt2(role[i].0 / wall),
                fmt2(role[i].1 / wall),
                per_frame(role[i].0 / wall),
                per_frame(role[i].1 / wall)
            ));
        }
        let mut by_kernel: Vec<&census::Group> = groups
            .iter()
            .filter(|g| g.kernel_ms / wall >= 0.01)
            .collect();
        by_kernel.sort_by(|a, b| b.kernel_ms.total_cmp(&a.kernel_ms));
        let kernel_text: Vec<String> = by_kernel
            .iter()
            .take(6)
            .map(|g| {
                format!(
                    "{} {:.2} of {:.2} cores ({})",
                    g.name,
                    g.kernel_ms / wall,
                    g.total() / wall,
                    if g.kind == Kind::Other {
                        "driver/system"
                    } else if g.kind == Kind::Title {
                        "title"
                    } else {
                        "ours"
                    }
                )
            })
            .collect();
        for (user, kernel, i) in [
            ("title_user", "title_kernel", 0),
            ("groups_user", "groups_kernel", 1),
            ("drv_user", "drv_kernel", 2),
        ] {
            f.put(user, role[i].0 / wall);
            f.put(kernel, role[i].1 / wall);
        }
        let sampler_cpu = rows.iter().find(|r| r.tid == self.me).map_or(0.0, |r| {
            let was = self.rows.get(&r.tid).copied().unwrap_or((r.user, r.kernel));
            (r.user.saturating_sub(was.0) + r.kernel.saturating_sub(was.1)) as f64 / 1e4
        });
        f.put("sampler_cpu_ms", sampler_cpu);

        // The counters (columns that stay empty when the system has none).
        for (_, column) in PDH_COLUMNS {
            f.put(*column, f64::NAN);
        }
        for column in GPU_COLUMNS {
            f.put(*column, f64::NAN);
        }
        let freq_mhz = self
            .pdh
            .as_ref()
            .filter(|_| pdh_ok)
            .and_then(|p| p.scalar("freq"))
            .unwrap_or(f64::NAN);
        // What the threads' cycle counters say they ran, at the clock the system reports: no tick sampling in it.
        let by_cycles = |cycles: u64| cycles as f64 / (freq_mhz * 1e6 * secs);
        f.put("ours_cores_by_cycles", by_cycles(ours_cycles));
        f.put("system_cores_by_cycles", by_cycles(system_cycles));
        let mut counters = String::new();
        let g = |key: &str, p: &Pdh| p.scalar(key).unwrap_or(f64::NAN);
        if let (Some(p), true) = (self.pdh.as_ref(), pdh_ok) {
            let dpc_pct = g("dpc_pct", p);
            let intr_pct = g("intr_pct", p);
            let priv_pct = g("priv_pct", p);
            counters = format!(
                "; counters (PDH): DPC {:.2} cores, interrupt {:.2}, privileged {:.2}; page faults {:.0}/s (transition {:.0}, demand zero {:.0}, copy on write {:.0}, hard: {:.0} reads and {:.0} pages in a second); exceptions {:.0}/s, system calls {:.0}/s, switches {:.0}/s, DPCs {:.0}/s, interrupts {:.0}/s",
                dpc_pct * n as f64 / 100.0,
                intr_pct * n as f64 / 100.0,
                priv_pct * n as f64 / 100.0,
                g("pf", p),
                g("transition", p),
                g("zero", p),
                g("cow", p),
                g("reads", p),
                g("pages_in", p),
                g("exceptions", p),
                g("syscalls", p),
                g("switches", p),
                g("dpcs", p),
                g("intrs", p)
            );
            for (key, column) in PDH_COLUMNS {
                f.put(*column, g(*key, p));
            }
            counters.push_str(&self.gpu_text(p, procs, f));
        }
        format!(
            "KERN1 over {frames} frames in {wall:.0} ms ({n} logical): machine busy {:.2} cores = user {:.2} + kernel {:.2} (DPC {:.2}, interrupt {:.2}, other kernel {:.2}; the busiest processor's DPC {:.2}), {:.0} DPCs/s, {:.0} interrupts/s, {:.0} switches/s; charged to processes {:.2} cores: ours {:.2} = {:.2} user + {:.2} kernel (by cycle counters at the system's {freq_mhz:.0} MHz: {:.2} cores; the cycles per tick-second say {clock:.2} GHz), System {:.2} = {:.2} + {:.2}, other processes {:.2} (top: {}); NOT charged to any process {:.2}; ours by role (cores user+kernel): {}; the most kernel time by group: {}; System threads by module ({resolved} of {} resolved): {}; our faults {:.0}/s = {:.0} a frame ({:.0}/s hard){counters}",
            m.busy,
            m.user,
            m.privileged,
            m.dpc,
            m.interrupt,
            m.other_kernel,
            m.max_dpc,
            dpcs as f64 / secs,
            m.interrupts_s,
            switches as f64 / secs,
            charged,
            ours.0 + ours.1,
            ours.0,
            ours.1,
            by_cycles(ours_cycles),
            system.0 + system.1,
            system.0,
            system.1,
            others,
            top_text.join(", "),
            m.busy - charged,
            by_role_text.join("; "),
            kernel_text.join(", "),
            system_threads.len(),
            module_text.join(", "),
            f64::from(ours_faults) / secs,
            if frames > 0 {
                f64::from(ours_faults) / frames as f64
            } else {
                0.0
            },
            f64::from(ours_hard) / secs,
        )
    }

    /// The card's memory and engines from the counters, as text (and CSV fields).
    fn gpu_text(&self, p: &Pdh, procs: &[Proc], f: &mut Fields) -> String {
        let adapters = p.array("adapter_ded");
        if adapters.is_empty() {
            return String::new();
        }
        let Some((main, ded)) = adapters
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|a| (a.0.clone(), a.1))
        else {
            return String::new();
        };
        let shared = p
            .array("adapter_shared")
            .iter()
            .find(|a| a.0 == main)
            .map_or(0.0, |a| a.1);
        let mine = |name: &str| luid_of(name).is_some_and(|l| main.contains(l));
        let names: HashMap<u32, &str> = procs.iter().map(|q| (q.pid, q.name.as_str())).collect();
        let of_pid = |key: &str| -> HashMap<u32, f64> {
            let mut m = HashMap::new();
            for (name, v) in p.array(key) {
                if let (true, Some(pid)) = (mine(&name), pid_of(&name)) {
                    *m.entry(pid).or_default() += v;
                }
            }
            m
        };
        let (pded, pshared, plocal, pnonlocal) = (
            of_pid("proc_ded"),
            of_pid("proc_shared"),
            of_pid("proc_local"),
            of_pid("proc_nonlocal"),
        );
        let get = |m: &HashMap<u32, f64>, pid: u32| m.get(&pid).copied().unwrap_or(0.0);
        let pid = self.pid;
        let others_ded: f64 = pded
            .iter()
            .filter(|(k, _)| **k != pid)
            .map(|(_, v)| *v)
            .sum();
        let mut top: Vec<(String, f64)> = Vec::new();
        for (k, v) in &pded {
            if *k != pid && *v >= 50.0 * MB {
                top.push((format!("{}({k})", names.get(k).copied().unwrap_or("?")), *v));
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_text: Vec<String> = top
            .iter()
            .take(4)
            .map(|(n, v)| format!("{n} {:.0}", v / MB))
            .collect();
        // Engines: the use of each type, by owner (ours, System, the rest).
        let mut engines: Vec<(String, [f64; 3])> = Vec::new();
        for (name, v) in p.array("engine") {
            if !mine(&name) {
                continue;
            }
            let (Some(kind), Some(owner)) = (engtype_of(&name), pid_of(&name)) else {
                continue;
            };
            let slot = if owner == pid {
                0
            } else if owner == 4 || owner == 0 {
                1
            } else {
                2
            };
            match engines.iter_mut().find(|e| e.0 == kind) {
                Some(e) => e.1[slot] += v,
                None => {
                    let mut a = [0.0; 3];
                    a[slot] = v;
                    engines.push((kind.to_string(), a));
                }
            }
        }
        engines.sort_by(|a, b| b.1.iter().sum::<f64>().total_cmp(&a.1.iter().sum::<f64>()));
        let engine_text: Vec<String> = engines
            .iter()
            .filter(|e| e.1.iter().sum::<f64>() >= 0.5)
            .take(6)
            .map(|e| format!("{} {:.0}/{:.0}/{:.0}", e.0, e.1[0], e.1[1], e.1[2]))
            .collect();
        let copy = |slot: usize| {
            engines
                .iter()
                .filter(|e| e.0.starts_with("Copy"))
                .map(|e| e.1[slot])
                .sum::<f64>()
        };
        for (k, v) in [
            ("gpu_adapter_ded_mb", ded / MB),
            ("gpu_adapter_shared_mb", shared / MB),
            ("gpu_ours_ded_mb", get(&pded, pid) / MB),
            ("gpu_ours_shared_mb", get(&pshared, pid) / MB),
            ("gpu_ours_local_mb", get(&plocal, pid) / MB),
            ("gpu_ours_nonlocal_mb", get(&pnonlocal, pid) / MB),
            ("gpu_others_ded_mb", others_ded / MB),
            ("gpu_copy_ours_pct", copy(0)),
            ("gpu_copy_system_pct", copy(1)),
            ("gpu_copy_others_pct", copy(2)),
        ] {
            f.put(k, v);
        }
        format!(
            "; the card (PDH, MB): adapter {:.0} dedicated + {:.0} shared; ours {:.0} dedicated ({:.0} local, {:.0} non-local), {:.0} shared; other processes {:.0} dedicated (top: {}); engines in % (ours/System/others): {}",
            ded / MB,
            shared / MB,
            get(&pded, pid) / MB,
            get(&plocal, pid) / MB,
            get(&pnonlocal, pid) / MB,
            get(&pshared, pid) / MB,
            others_ded / MB,
            top_text.join(", "),
            engine_text.join(", ")
        )
    }

    fn write_csv(&mut self, fields: &Fields) {
        let Some(file) = self.csv.as_mut() else {
            return;
        };
        let mut out = String::new();
        if !self.header_done {
            out.push_str("epoch_s,");
            out.push_str(&fields.0.iter().map(|f| f.0).collect::<Vec<_>>().join(","));
            out.push('\n');
            self.header_done = true;
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        out.push_str(&format!("{now:.1},"));
        out.push_str(
            &fields
                .0
                .iter()
                .map(|f| {
                    if f.1.is_finite() {
                        format!("{:.4}", f.1)
                    } else {
                        String::new()
                    }
                })
                .collect::<Vec<_>>()
                .join(","),
        );
        out.push('\n');
        let _ = file.write_all(out.as_bytes()).and_then(|()| file.flush());
    }
}

/// Cores as text with two decimals.
fn fmt2(c: f64) -> String {
    format!("{c:.2}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn the_processors_times_become_cores_with_dpc_and_interrupt_inside_the_kernel() {
        let mut buf = vec![0u8; 96];
        // Processor 0 after 1 s: idle 0.5 s, kernel 1.0 s (idle included), DPC 0.1 s, interrupt 0.05 s, user 0 s.
        put64(&mut buf, 0, 5_000_000);
        put64(&mut buf, 8, 10_000_000);
        put64(&mut buf, 24, 1_000_000);
        put64(&mut buf, 32, 500_000);
        put32(&mut buf, 40, 700);
        // Processor 1: idle all the second, nothing else.
        put64(&mut buf, 48, 10_000_000);
        put64(&mut buf, 48 + 8, 10_000_000);
        let now = parse_cpus(&buf);
        assert_eq!(now.len(), 2);
        assert_eq!(now[0].interrupts, 700);
        let m = machine(&[Cpu::default(); 2], &now, 1000.0);
        assert!((m.privileged - 0.5).abs() < 1e-9, "{m:?}");
        assert!((m.dpc - 0.1).abs() < 1e-9);
        assert!((m.interrupt - 0.05).abs() < 1e-9);
        assert!((m.other_kernel - 0.35).abs() < 1e-9);
        assert!((m.busy - 0.5).abs() < 1e-9);
        assert!((m.max_dpc - 0.1).abs() < 1e-9);
        assert!((m.interrupts_s - 700.0).abs() < 1e-9);
    }

    /// A table of two processes, the second with two threads, and the name of each in the buffer.
    fn table_of_two() -> Vec<u8> {
        let first = PROCESS_SIZE;
        let second = PROCESS_SIZE + 2 * THREAD_SIZE;
        let mut buf = vec![0u8; first + second + 64];
        let base = buf.as_ptr() as usize;
        put32(&mut buf, 0, first as u32);
        put64(&mut buf, 0x50, 0);
        // The second: pid 4, "System" at the end of the buffer.
        let at = first;
        let name_at = first + second;
        for (i, c) in "System".encode_utf16().enumerate() {
            buf[name_at + 2 * i..name_at + 2 * i + 2].copy_from_slice(&c.to_le_bytes());
        }
        put32(&mut buf, at + 4, 2);
        put32(&mut buf, at + 0x10, 9);
        put64(&mut buf, at + 0x18, 12_345);
        put64(&mut buf, at + 0x20, 77);
        put64(&mut buf, at + 0x28, 1000);
        put64(&mut buf, at + 0x30, 2000);
        buf[at + 0x38..at + 0x3A].copy_from_slice(&12u16.to_le_bytes());
        put64(&mut buf, at + 0x40, (base + name_at) as u64);
        put64(&mut buf, at + 0x50, 4);
        put32(&mut buf, at + 0x80, 555);
        for (i, (tid, start, k, u)) in [
            (8u64, 0xfffff800_1000_0000u64, 30u64, 20u64),
            (12, 0xfffff800_2000_0100, 5, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let t = at + PROCESS_SIZE + i * THREAD_SIZE;
            put64(&mut buf, t, k);
            put64(&mut buf, t + 8, u);
            put64(&mut buf, t + 0x20, start);
            put64(&mut buf, t + 0x30, tid);
        }
        buf
    }

    #[test]
    fn the_process_table_gives_names_times_faults_and_threads() {
        let buf = table_of_two();
        let procs = parse_procs(&buf, buf.as_ptr() as usize);
        assert_eq!(procs.len(), 2);
        assert_eq!((procs[0].pid, procs[0].name.as_str()), (0, "Idle"));
        let s = &procs[1];
        assert_eq!(
            (s.pid, s.name.as_str(), s.create, s.user, s.kernel),
            (4, "System", 77, 1000, 2000)
        );
        assert_eq!(
            (s.cycles, s.faults, s.hard_faults, s.threads),
            (12_345, 555, 9, 2)
        );
        let threads = parse_threads(&buf, s);
        assert_eq!(
            threads,
            vec![(8, 0xfffff800_1000_0000, 50), (12, 0xfffff800_2000_0100, 6)]
        );
    }

    #[test]
    fn a_thread_start_is_put_in_the_module_that_holds_it() {
        let mut raw = vec![0u8; 8 + 2 * 0x128];
        put32(&mut raw, 0, 2);
        for (i, (base, size, name)) in [
            (0xfffff800_1000_0000u64, 0x10_0000u32, "nvlddmkm.sys"),
            (0xfffff800_2000_0000, 0x20_0000, "dxgkrnl.sys"),
        ]
        .into_iter()
        .enumerate()
        {
            let m = 8 + i * 0x128;
            put64(&mut raw, m + 0x10, base);
            put32(&mut raw, m + 0x18, size);
            let path = format!("\\SystemRoot\\System32\\drivers\\{name}");
            raw[m + 0x28..m + 0x28 + path.len()].copy_from_slice(path.as_bytes());
            raw[m + 0x26..m + 0x28]
                .copy_from_slice(&((path.len() - name.len()) as u16).to_le_bytes());
        }
        let modules = parse_modules(&raw);
        assert_eq!(modules.len(), 2);
        assert_eq!(
            module_at(&modules, 0xfffff800_1000_0000 + 0x42),
            "nvlddmkm.sys"
        );
        assert_eq!(module_at(&modules, 0xfffff800_2000_0100), "dxgkrnl.sys");
        assert_eq!(module_at(&modules, 0xfffff800_3000_0000), "?");
        assert_eq!(module_at(&modules, 0), "no start address");
    }

    #[test]
    fn counter_instance_names_say_the_process_the_engine_and_the_adapter() {
        let engine = "pid_1234_luid_0x00000000_0x00011360_phys_0_eng_3_engtype_Copy";
        assert_eq!(pid_of(engine), Some(1234));
        assert_eq!(engtype_of(engine), Some("Copy"));
        assert_eq!(luid_of(engine), Some("luid_0x00000000_0x00011360_phys_0"));
        let memory = "pid_7_luid_0x00000000_0x00011360_phys_0";
        assert_eq!(pid_of(memory), Some(7));
        assert_eq!(luid_of(memory), Some("luid_0x00000000_0x00011360_phys_0"));
        assert_eq!(
            luid_of("luid_0x00000000_0x00011360_phys_0"),
            Some("luid_0x00000000_0x00011360_phys_0")
        );
        assert_eq!(pid_of("luid_0x1_0x2_phys_0"), None);
    }

    #[test]
    fn the_csv_header_and_the_rows_have_the_same_columns() {
        let mut f = Fields::default();
        f.put("a", 1.0);
        f.put("b", f64::NAN);
        f.put("a", 2.0);
        assert_eq!(f.0.len(), 2);
        assert_eq!(f.0[0], ("a", 2.0));
    }
}

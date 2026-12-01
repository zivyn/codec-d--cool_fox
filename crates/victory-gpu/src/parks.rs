//! Where the lane parks (PARK1, diagnostics builds): a census of every time the thread that prepares and sends the
//! submissions (`victory-submit`) goes to sleep on something of its own process, by site.
//!
//! The scheduler sampler of the pilot (PLAN3-L13-ETW) saw the lane `Waiting` 48 % of the time, 87.5 % of that with the wait
//! reason `WrAlertByThreadId`, which is what the standard library's `Mutex`, `Condvar`, `RwLock`, `thread::park` and every
//! join are made of. The lane's own stamps (`host::waits`, CRIT) name the places somebody thought of; this one names them
//! all, from the call stack of the wait, without anybody having to think of them.
//!
//! How: the diagnostics build's import table is pointed at the wrappers of `timeline::hooks` (the same ones the timeline
//! uses: `WaitOnAddress`, the SRW locks, the condition variables, `Sleep`, `WaitForSingleObject`), and a wait made by the
//! lane is timed there. The time goes to totals (by wait function, by the phase of the lane that was running, by the length
//! of the park) and, from [`Config::stack_ns`] on, to a table of sites keyed by the stack: how many parks, how long in all,
//! the longest. Nothing is allocated on the lane, no lock is taken, a park shorter than the threshold costs one clock read
//! pair and a few atomic adds.
//!
//! What it does not see: a wait inside a module that is not ours (the driver's own locks, the D3D12 runtime's). That time
//! is the difference between the lane's wall and its CPU and its parks, and the line says so.
//!
//! Lines (every second, and in more detail every 5 s; `VICTORY_PARKS=1`), all of them per frame:
//! - `lane parks per frame (VICTORY_PARKS): <ms> ms in <n> parks, ...`: the second's total, split in what happened inside
//!   the lane's phases (CRIT on) and outside them (idle waiting for a job, or the phases are not stamped), and what the spin
//!   did;
//! - `lane parks, last <s> s: ...`: the same by wait function, by phase and by length of park, with what a spin of N
//!   microseconds would have caught;
//! - `lane park site #<id> ...: <n> parks <ms> ms (longest <ms>) [<function>] in <phase>; stack <module+0xrva,...>`: the
//!   sites, longest total first. The stacks are return addresses (`exe+0x...` for this program, innermost first); the PDB
//!   of the build names them (`bin\park-read.py`).
//!
//! The lever (`VICTORY_PARK_SPIN_US`, live in the A/B): a wait of the lane on an address is first looked at for that many
//! microseconds, spinning, and when the word changes in that time the wait ends without the thread having slept (a futex
//! wait may return at any time, and the callers of std's locks and condition variables look at the word again: so the same
//! results in the same order, the lane only does not pay the sleep and the wake for a park that was about to end). It does
//! not apply to the lane's waits for a job (`idle`).

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Return addresses kept of a stack.
pub(crate) const DEPTH: usize = 20;
/// Places of the table of sites.
const SITES: usize = 1024;
/// Places looked at before a site is given up (and counted as lost).
const PROBES: usize = 32;
/// The lane's phases, and one for what is outside them.
const PHASES: usize = crate::crit::PHASE_COUNT + 1;
/// The most that is spun for, microseconds.
const SPIN_MOST_US: u64 = 2_000;

/// The functions whose waits are timed, by the name the hooks give them; the last takes the rest.
/// (The send records of `crit::sends` count by the same kinds: one list.)
const KIND_NAMES: [&str; 13] = crate::crit::sends::PARK_NAMES;
const KINDS: usize = KIND_NAMES.len();

/// The index of the wait function `name`.
fn kind_of(name: &str) -> usize {
    KIND_NAMES
        .iter()
        .position(|k| *k == name)
        .unwrap_or(KINDS - 1)
}

/// Upper edges of the bins of a park's length, microseconds; one more bin takes the rest.
const EDGES_US: [u64; 10] = [10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000];
const BINS: usize = EDGES_US.len() + 1;

fn bin_of(ns: u64) -> usize {
    EDGES_US
        .iter()
        .position(|&edge| ns < edge * 1_000)
        .unwrap_or(EDGES_US.len())
}

/// What is read once from the environment.
struct Config {
    /// `VICTORY_PARKS=1`: the census is made and said.
    census: bool,
    /// `VICTORY_PARKS_STACK_US` (10): a park this long or longer is kept with its stack.
    stack_ns: u64,
    /// The census, or the spin, was asked for (also by naming the spin switch in `VICTORY_AB`): the wrappers are put in.
    wanted: bool,
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        let census = var("VICTORY_PARKS").is_some_and(|v| v.trim() == "1");
        let stack_us = var("VICTORY_PARKS_STACK_US")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(10);
        let spin = var("VICTORY_PARK_SPIN_US").is_some()
            || var("VICTORY_AB").is_some_and(|v| v.contains("VICTORY_PARK_SPIN_US"));
        Config {
            census,
            stack_ns: stack_us.saturating_mul(1_000),
            // (The records of the sends, `VICTORY_SEND_STAMPS`, say the parks of each send.)
            wanted: census || spin || crate::crit::sends::on(),
        }
    })
}

/// Whether the wrappers of the waits are to be put in (`VICTORY_PARKS=1`, or the spin asked for).
pub(crate) fn wanted() -> bool {
    config().wanted
}

static ARMED: AtomicBool = AtomicBool::new(false);

/// The wrappers are in: the waits of the lane go through [`parked`].
pub(crate) fn set_armed() {
    ARMED.store(true, Release);
}

/// Whether the wrappers are in.
#[inline]
pub(crate) fn armed() -> bool {
    ARMED.load(Relaxed)
}

thread_local! {
    /// This is the lane.
    static LANE: Cell<bool> = const { Cell::new(false) };
    /// The lane is at a wait for a job (it is idle: no spin).
    static IDLE: Cell<bool> = const { Cell::new(false) };
}

/// The calling thread is the lane: its waits are the census's, and the wrappers are put in (once) if they were asked for.
pub(crate) fn this_is_the_lane() {
    LANE.set(true);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::arm_for_parks();
}

/// Whether the calling thread is the lane.
#[inline]
pub(crate) fn lane() -> bool {
    LANE.get()
}

/// The lane is waiting for a job until this is dropped: those waits are not spun.
pub(crate) struct Idle(bool);

pub(crate) fn idle() -> Idle {
    Idle(IDLE.replace(true))
}

impl Drop for Idle {
    fn drop(&mut self) {
        IDLE.set(self.0);
    }
}

// ---------------------------------------------------------------------------------------------------- the counts

/// How many, and how long in all (nanoseconds).
struct Tally {
    count: AtomicU64,
    ns: AtomicU64,
}

impl Tally {
    const fn new() -> Tally {
        Tally {
            count: AtomicU64::new(0),
            ns: AtomicU64::new(0),
        }
    }

    fn add(&self, ns: u64) {
        self.count.fetch_add(1, Relaxed);
        self.ns.fetch_add(ns, Relaxed);
    }

    fn take(&self) -> (u64, u64) {
        (self.count.swap(0, Relaxed), self.ns.swap(0, Relaxed))
    }
}

/// A place in the table of sites: the stack it is for, and what the parks there add up to. It is written by one thread, the
/// lane (the key last, so a reader that sees a key sees its stack).
struct Site {
    key: AtomicU64,
    kind: AtomicUsize,
    phase: AtomicUsize,
    depth: AtomicUsize,
    count: AtomicU64,
    ns: AtomicU64,
    max: AtomicU64,
    frames: [AtomicUsize; DEPTH],
}

impl Site {
    const fn new() -> Site {
        Site {
            key: AtomicU64::new(0),
            kind: AtomicUsize::new(0),
            phase: AtomicUsize::new(0),
            depth: AtomicUsize::new(0),
            count: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            max: AtomicU64::new(0),
            frames: [const { AtomicUsize::new(0) }; DEPTH],
        }
    }

    fn add(&self, ns: u64) {
        self.count.fetch_add(1, Relaxed);
        self.ns.fetch_add(ns, Relaxed);
        self.max.fetch_max(ns, Relaxed);
    }
}

/// A key for a stack: never 0.
fn key_of(kind: usize, frames: &[usize]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ kind as u64;
    for &frame in frames {
        h ^= frame as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    h | 1
}

/// The census: since the last second, and since the last window.
pub(crate) struct Census {
    sec: Tally,
    sec_outside: Tally,
    spun: AtomicU64,
    missed: AtomicU64,
    by_phase: [Tally; PHASES],
    by_kind: [Tally; KINDS],
    by_len: [Tally; BINS],
    /// Parks with a stack that found no place in the table.
    lost: Tally,
    sites: [Site; SITES],
}

/// What a second of the lane parked (see [`Census::take_second`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Second {
    pub(crate) count: u64,
    pub(crate) ns: u64,
    /// Of `ns`, outside the lane's phases.
    pub(crate) outside_ns: u64,
    pub(crate) outside_count: u64,
    /// Waits the spin ended without a sleep, and waits it looked at in vain.
    pub(crate) spun: u64,
    pub(crate) missed: u64,
}

/// A site, as a window read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SiteRow {
    pub(crate) key: u64,
    pub(crate) kind: usize,
    pub(crate) phase: usize,
    pub(crate) count: u64,
    pub(crate) ns: u64,
    pub(crate) max: u64,
    pub(crate) frames: Vec<usize>,
}

/// What the lane parked in a window: `(index, count, ns)` of each by phase, by wait function, the bins of the lengths, the
/// sites by total time, and what found no place.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) phases: Vec<(usize, u64, u64)>,
    pub(crate) kinds: Vec<(usize, u64, u64)>,
    pub(crate) lengths: [(u64, u64); BINS],
    pub(crate) sites: Vec<SiteRow>,
    pub(crate) lost: (u64, u64),
}

impl Census {
    pub(crate) const fn new() -> Census {
        Census {
            sec: Tally::new(),
            sec_outside: Tally::new(),
            spun: AtomicU64::new(0),
            missed: AtomicU64::new(0),
            by_phase: [const { Tally::new() }; PHASES],
            by_kind: [const { Tally::new() }; KINDS],
            by_len: [const { Tally::new() }; BINS],
            lost: Tally::new(),
            sites: [const { Site::new() }; SITES],
        }
    }

    /// The lane parked `ns` in a wait of kind `kind` while in phase `phase` (`PHASES - 1`: none).
    pub(crate) fn record(&self, kind: usize, phase: usize, ns: u64) {
        let phase = phase.min(PHASES - 1);
        self.sec.add(ns);
        if phase == PHASES - 1 {
            self.sec_outside.add(ns);
        }
        self.by_phase[phase].add(ns);
        self.by_kind[kind.min(KINDS - 1)].add(ns);
        self.by_len[bin_of(ns)].add(ns);
    }

    /// The same park, with its stack (innermost first). Only the lane calls this.
    pub(crate) fn site(&self, kind: usize, phase: usize, ns: u64, frames: &[usize]) {
        let frames = &frames[..frames.len().min(DEPTH)];
        let key = key_of(kind, frames);
        let start = (key >> 7) as usize % SITES;
        for probe in 0..PROBES {
            let site = &self.sites[(start + probe) % SITES];
            let seen = site.key.load(Acquire);
            if seen == key {
                site.add(ns);
                return;
            }
            if seen == 0 {
                site.kind.store(kind, Relaxed);
                site.phase.store(phase.min(PHASES - 1), Relaxed);
                site.depth.store(frames.len(), Relaxed);
                for (slot, &frame) in site.frames.iter().zip(frames) {
                    slot.store(frame, Relaxed);
                }
                site.key.store(key, Release);
                site.add(ns);
                return;
            }
        }
        self.lost.add(ns);
    }

    /// What the lane parked since the last call, and zeroes it.
    pub(crate) fn take_second(&self) -> Second {
        let (count, ns) = self.sec.take();
        let (outside_count, outside_ns) = self.sec_outside.take();
        Second {
            count,
            ns,
            outside_ns,
            outside_count,
            spun: self.spun.swap(0, Relaxed),
            missed: self.missed.swap(0, Relaxed),
        }
    }

    /// What the lane parked since the last call (of this, not of [`Census::take_second`]), and zeroes it. The sites stay
    /// where they are: a site has the same key in every window.
    pub(crate) fn take_window(&self) -> Window {
        let list = |tallies: &[Tally]| -> Vec<(usize, u64, u64)> {
            tallies
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let (count, ns) = t.take();
                    (i, count, ns)
                })
                .filter(|&(_, count, _)| count > 0)
                .collect()
        };
        let mut window = Window {
            phases: list(&self.by_phase),
            kinds: list(&self.by_kind),
            ..Window::default()
        };
        for (bin, t) in self.by_len.iter().enumerate() {
            window.lengths[bin] = t.take();
        }
        window.lost = self.lost.take();
        for site in &self.sites {
            let key = site.key.load(Acquire);
            if key == 0 {
                continue;
            }
            let (count, ns, max) = (
                site.count.swap(0, Relaxed),
                site.ns.swap(0, Relaxed),
                site.max.swap(0, Relaxed),
            );
            if count == 0 {
                continue;
            }
            let depth = site.depth.load(Relaxed).min(DEPTH);
            window.sites.push(SiteRow {
                key,
                kind: site.kind.load(Relaxed),
                phase: site.phase.load(Relaxed),
                count,
                ns,
                max,
                frames: site.frames[..depth]
                    .iter()
                    .map(|f| f.load(Relaxed))
                    .collect(),
            });
        }
        window.sites.sort_by_key(|s| std::cmp::Reverse(s.ns));
        window
    }
}

static CENSUS: Census = Census::new();

// ---------------------------------------------------------------------------------------------------- the lane's waits

/// A wait of the lane in `name` (a hook's name for the function) took `ns`: counted, and kept with its stack from
/// [`Config::stack_ns`] on. Nothing if the census was not asked for.
pub(crate) fn note(name: &str, ns: u64) {
    let config = config();
    let stamps = crate::crit::sends::on();
    if !config.census && !stamps {
        return;
    }
    let kind = kind_of(name);
    if stamps {
        crate::crit::sends::park(kind, ns);
    }
    if !config.census {
        return;
    }
    let phase = crate::crit::current_phase().unwrap_or(PHASES - 1);
    CENSUS.record(kind, phase, ns);
    if ns >= config.stack_ns {
        let mut frames = [0usize; DEPTH];
        let n = capture(&mut frames);
        CENSUS.site(kind, phase, ns, &frames[..n]);
    }
}

/// The return addresses of the calling thread's stack, innermost first, the frames of this module's own capture left out.
fn capture(frames: &mut [usize; DEPTH]) -> usize {
    // SAFETY: room for `DEPTH` return addresses, which the call fills.
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            2,
            DEPTH as u32,
            frames.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        )
    };
    usize::from(n).min(DEPTH)
}

/// `call`, a wait of the calling thread; if that is the lane, its time is counted ([`note`]).
pub(crate) fn parked<T>(name: &str, call: impl FnOnce() -> T) -> T {
    if !armed() || !lane() {
        return call();
    }
    let began = Instant::now();
    let result = call();
    let ns = began.elapsed().as_nanos() as u64;
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    // SAFETY: plain queries of this thread's own, which keep what the caller may ask of it.
    unsafe {
        let error = GetLastError();
        note(name, ns);
        SetLastError(error);
    }
    result
}

// ---------------------------------------------------------------------------------------------------- the lever

/// The spin, nanoseconds (`VICTORY_PARK_SPIN_US`; 0: none).
static SPIN_NS: AtomicU64 = AtomicU64::new(0);

/// Once a loop of the lane: follows `VICTORY_PARK_SPIN_US` (live in the A/B: `VICTORY_AB=10,VICTORY_PARK_SPIN_US=50`).
pub(crate) fn lane_sync() {
    fn micros(text: Option<&str>) -> u64 {
        text.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    }
    let us = crate::ab::live_value!("VICTORY_PARK_SPIN_US", u64, micros).min(SPIN_MOST_US);
    SPIN_NS.store(us * 1_000, Relaxed);
}

/// Whether the word of `size` bytes at `at` still holds what the one at `compare` does (`None`: a size that is not a word).
///
/// # Safety
/// `at` is the address a `WaitOnAddress` is called on and `compare` the value it was given: both readable for `size` bytes.
unsafe fn same_word(at: *const c_void, compare: *const c_void, size: usize) -> Option<bool> {
    use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32};
    // SAFETY: as said above; the word is aligned for its size, as `WaitOnAddress` asks, and `compare` is read as given.
    unsafe {
        Some(match size {
            1 => {
                AtomicU8::from_ptr(at as *mut u8).load(Acquire)
                    == compare.cast::<u8>().read_unaligned()
            }
            2 => {
                AtomicU16::from_ptr(at as *mut u16).load(Acquire)
                    == compare.cast::<u16>().read_unaligned()
            }
            4 => {
                AtomicU32::from_ptr(at as *mut u32).load(Acquire)
                    == compare.cast::<u32>().read_unaligned()
            }
            8 => {
                AtomicU64::from_ptr(at as *mut u64).load(Acquire)
                    == compare.cast::<u64>().read_unaligned()
            }
            _ => return None,
        })
    }
}

/// Spins until the word at `at` no longer holds what `compare` does, for `most_ns` at most: whether it changed.
///
/// # Safety
/// As [`same_word`].
pub(crate) unsafe fn changed_within(
    at: *const c_void,
    compare: *const c_void,
    size: usize,
    most_ns: u64,
) -> bool {
    // SAFETY: the caller's.
    match unsafe { same_word(at, compare, size) } {
        None => return false,
        Some(false) => return true,
        Some(true) => {}
    }
    let began = Instant::now();
    loop {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
        // SAFETY: the caller's.
        match unsafe { same_word(at, compare, size) } {
            None => return false,
            Some(false) => return true,
            Some(true) => {}
        }
        if began.elapsed().as_nanos() as u64 >= most_ns {
            return false;
        }
    }
}

/// A `WaitOnAddress(at, compare, size, ms)` of the calling thread, `real` being the call itself: if the thread is the lane,
/// is not idle and the spin is on, the word is looked at, spinning, before the thread sleeps on it. When it changes the wait
/// is over (`TRUE`, as a wake would have made it) and `real` is not called.
pub(crate) fn spun(
    at: *const c_void,
    compare: *const c_void,
    size: usize,
    ms: u32,
    real: impl FnOnce() -> i32,
) -> i32 {
    let ns = SPIN_NS.load(Relaxed);
    if ns == 0 || ms == 0 || !lane() || IDLE.get() {
        return real();
    }
    let most = if ms == u32::MAX {
        ns
    } else {
        ns.min(u64::from(ms) * 1_000_000)
    };
    // SAFETY: the arguments of a call of `WaitOnAddress` that is about to be made.
    if unsafe { changed_within(at, compare, size, most) } {
        CENSUS.spun.fetch_add(1, Relaxed);
        1
    } else {
        CENSUS.missed.fetch_add(1, Relaxed);
        real()
    }
}

// ---------------------------------------------------------------------------------------------------- the lines

/// Where a frame is: the module's name and the offset in it (`exe` for the program itself).
fn frame_text(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW,
    };
    let mut module = std::ptr::null_mut();
    let mut path = [0u16; 260];
    // SAFETY: an address, no name; plain queries into buffers of the sizes given.
    unsafe {
        let flags =
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if GetModuleHandleExW(flags, address as *const u16, &mut module) == 0 {
            return format!("?+{address:#x}");
        }
        if module == GetModuleHandleW(std::ptr::null()) {
            return format!("exe+{:#x}", address - module as usize);
        }
        let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
        let path = String::from_utf16_lossy(&path[..len]);
        let file = path.rsplit('\\').next().unwrap_or("?").to_lowercase();
        format!(
            "{}+{:#x}",
            file.strip_suffix(".dll").unwrap_or(&file),
            address - module as usize
        )
    }
}

fn phase_text(phase: usize) -> &'static str {
    if phase + 1 >= PHASES {
        "outside the phases"
    } else {
        crate::crit::phase_name(phase)
    }
}

/// The lines of one window, per frame (`frames` frames in `secs` seconds); `text` says where a frame is.
pub(crate) fn window_lines(
    w: &Window,
    frames: f64,
    secs: f64,
    text: &dyn Fn(usize) -> String,
) -> Vec<String> {
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let per = |n: u64| n as f64 / frames;
    let (count, ns) = w.kinds.iter().fold((0, 0), |a, k| (a.0 + k.1, a.1 + k.2));
    let mut out = Vec::new();
    let mut kinds = w.kinds.clone();
    kinds.sort_by_key(|k| std::cmp::Reverse(k.2));
    let by_kind: Vec<String> = kinds
        .iter()
        .map(|&(k, n, t)| format!("{} {:.2} ms ({:.1})", KIND_NAMES[k], ms(t), per(n)))
        .collect();
    let mut phases = w.phases.clone();
    phases.sort_by_key(|p| std::cmp::Reverse(p.2));
    let by_phase: Vec<String> = phases
        .iter()
        .filter(|p| ms(p.2) >= 0.02)
        .map(|&(p, n, t)| format!("{} {:.2} ms ({:.1})", phase_text(p), ms(t), per(n)))
        .collect();
    let (mut under_n, mut under_ns) = (0, 0);
    let mut lengths = Vec::new();
    for (bin, &(n, t)) in w.lengths.iter().enumerate() {
        under_n += n;
        under_ns += t;
        let name = match bin {
            0 => format!("under {} us", EDGES_US[0]),
            b if b < EDGES_US.len() => format!("{}-{} us", EDGES_US[b - 1], EDGES_US[b]),
            _ => format!("{} us or more", EDGES_US[EDGES_US.len() - 1]),
        };
        // (The parks a spin of the bin's upper edge would end without a sleep, if they all ended in time.)
        if bin < EDGES_US.len() {
            lengths.push(format!(
                "{name}: {:.1} parks {:.2} ms (a spin of {} us covers {:.1} parks, {:.2} ms)",
                per(n),
                ms(t),
                EDGES_US[bin],
                per(under_n),
                ms(under_ns)
            ));
        } else {
            lengths.push(format!("{name}: {:.1} parks {:.2} ms", per(n), ms(t)));
        }
    }
    out.push(format!(
        "lane parks, last {secs:.1} s ({frames:.0} frames), per frame: {:.2} ms in {:.1} parks; by wait function: {}; by phase of the lane (CRIT on; \
         ms, parks): {}",
        ms(ns),
        per(count),
        by_kind.join(", "),
        by_phase.join(", ")
    ));
    out.push(format!(
        "lane parks by length, per frame: {}",
        lengths.join("; ")
    ));
    let kept: u64 = w.sites.iter().map(|s| s.ns).sum();
    let shown: Vec<&SiteRow> = w
        .sites
        .iter()
        .filter(|s| ms(s.ns) >= 0.02)
        .take(14)
        .collect();
    out.push(format!(
        "lane park sites, per frame: {} sites in all with {:.2} ms of the {:.2} ms (parks shorter than the threshold are in the totals only), {:.2} ms in {:.1} \
         parks found no place; the {} longest follow",
        w.sites.len(),
        ms(kept),
        ms(ns),
        ms(w.lost.1),
        per(w.lost.0),
        shown.len()
    ));
    for s in shown {
        let stack: Vec<String> = s.frames.iter().map(|&f| text(f)).collect();
        out.push(format!(
            "lane park site #{:08x}: {:.1} parks {:.2} ms (longest {:.2} ms) [{}] in {}; stack {}",
            s.key as u32,
            per(s.count),
            ms(s.ns),
            s.max as f64 / 1e6,
            KIND_NAMES[s.kind.min(KINDS - 1)],
            phase_text(s.phase),
            stack.join(","),
        ));
    }
    out
}

/// The second's line, per frame.
pub(crate) fn second_line(s: &Second, frames: f64, spin_us: u64) -> String {
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    format!(
        "lane parks per frame (VICTORY_PARKS): {:.2} ms in {:.1} parks, of which {:.2} ms in {:.1} parks outside the lane's phases (idle for a job, or CRIT is off) and {:.2} ms \
         inside them; spin {} us: {:.1} waits a frame ended by it without a sleep, {:.1} went on to sleep",
        ms(s.ns),
        s.count as f64 / frames,
        ms(s.outside_ns),
        s.outside_count as f64 / frames,
        ms(s.ns.saturating_sub(s.outside_ns)),
        spin_us,
        s.spun as f64 / frames,
        s.missed as f64 / frames,
    )
}

/// The frames and the time of the window being gathered.
static GATHERING: Mutex<Option<(f64, Instant)>> = Mutex::new(None);

/// For the frame-rate line, every second: what the lane parked in the `frames` frames since the last, and every 5 s the sites.
pub(crate) fn line(frames: f64) {
    if !armed() || !config().census || frames <= 0.0 {
        return;
    }
    let second = CENSUS.take_second();
    tracing::info!(
        "{}",
        second_line(&second, frames, SPIN_NS.load(Relaxed) / 1_000)
    );
    let (total, secs) = {
        let mut gathering = GATHERING.lock().unwrap_or_else(|e| e.into_inner());
        let (so_far, since) = gathering.get_or_insert_with(|| (0.0, Instant::now()));
        *so_far += frames;
        if since.elapsed().as_secs_f64() < 5.0 {
            return;
        }
        let taken = (*so_far, since.elapsed().as_secs_f64());
        *gathering = None;
        taken
    };
    let window = CENSUS.take_window();
    for line in window_lines(&window, total, secs, &frame_text) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_function_has_its_place_and_the_rest_share_the_last() {
        assert_eq!(kind_of("WaitOnAddress"), 0);
        assert_eq!(kind_of("_Mtx_lock"), KINDS - 2);
        assert_eq!(kind_of("a function nobody timed"), KINDS - 1);
        for (i, name) in KIND_NAMES.iter().enumerate().take(KINDS - 1) {
            assert_eq!(kind_of(name), i);
        }
    }

    #[test]
    fn a_park_is_binned_by_its_length_in_microseconds() {
        assert_eq!(bin_of(0), 0);
        assert_eq!(bin_of(9_999), 0);
        assert_eq!(bin_of(10_000), 1);
        assert_eq!(bin_of(49_999), 2);
        assert_eq!(bin_of(9_999_999), EDGES_US.len() - 1);
        assert_eq!(bin_of(10_000_000), EDGES_US.len());
        assert_eq!(bin_of(u64::MAX), EDGES_US.len());
    }

    #[test]
    fn a_second_counts_each_park_once_by_phase_kind_and_length_and_is_zeroed_when_taken() {
        static C: Census = Census::new();
        C.record(0, 3, 40_000);
        C.record(0, 3, 60_000);
        C.record(1, PHASES - 1, 5_000);
        C.record(999, 999, 2_000_000);
        let s = C.take_second();
        assert_eq!(
            s,
            Second {
                count: 4,
                ns: 2_105_000,
                outside_ns: 2_005_000,
                outside_count: 2,
                spun: 0,
                missed: 0
            },
            "an out-of-range phase is outside the phases, an out-of-range kind is the last"
        );
        assert_eq!(C.take_second(), Second::default(), "taken is zeroed");
        let w = C.take_window();
        let total: u64 = w.phases.iter().map(|p| p.1).sum();
        assert_eq!(total, 4);
        assert_eq!(w.phases.iter().find(|p| p.0 == 3), Some(&(3, 2, 100_000)));
        assert_eq!(
            w.phases.iter().find(|p| p.0 == PHASES - 1).map(|p| p.1),
            Some(2)
        );
        assert_eq!(w.kinds.iter().find(|k| k.0 == 0), Some(&(0, 2, 100_000)));
        assert_eq!(
            w.kinds.iter().find(|k| k.0 == KINDS - 1).map(|k| k.1),
            Some(1)
        );
        // 5 us, 40 us, 60 us, 2 ms.
        assert_eq!(w.lengths[0], (1, 5_000));
        assert_eq!(w.lengths[2], (1, 40_000));
        assert_eq!(w.lengths[3], (1, 60_000));
        assert_eq!(w.lengths[bin_of(2_000_000)], (1, 2_000_000));
        assert_eq!(
            w.lengths.iter().map(|l| l.0).sum::<u64>(),
            4,
            "every park is in one bin"
        );
    }

    #[test]
    fn a_stack_is_one_site_whatever_the_times_and_two_stacks_are_two() {
        static C: Census = Census::new();
        let a = [0x1000usize, 0x2000, 0x3000];
        let b = [0x1000usize, 0x2000, 0x3008];
        C.site(0, 4, 100, &a);
        C.site(0, 4, 300, &a);
        C.site(0, 5, 50, &b);
        C.site(1, 4, 70, &a);
        let w = C.take_window();
        assert_eq!(
            w.sites.len(),
            3,
            "the same stack of another wait function is another site"
        );
        assert_eq!(w.sites[0].ns, 400, "longest total first");
        assert_eq!(
            (
                w.sites[0].count,
                w.sites[0].max,
                w.sites[0].phase,
                w.sites[0].kind
            ),
            (2, 300, 4, 0)
        );
        assert_eq!(w.sites[0].frames, a.to_vec());
        assert_eq!(w.lost, (0, 0));
        let again = C.take_window();
        assert!(
            again.sites.is_empty(),
            "zeroed: a site with no parks is not a row"
        );
        C.site(0, 4, 5, &a);
        let third = C.take_window();
        assert_eq!(third.sites.len(), 1);
        assert_eq!(
            third.sites[0].key, w.sites[0].key,
            "the same stack has the same number in every window"
        );
    }

    #[test]
    fn a_full_table_loses_the_time_and_not_the_count() {
        static C: Census = Census::new();
        let many = SITES * 3;
        for i in 0..many {
            C.site(0, 0, 10, &[0x10_0000 + i * 16, 0x777]);
        }
        let w = C.take_window();
        let (kept_n, kept_ns): (u64, u64) = w
            .sites
            .iter()
            .fold((0, 0), |a, s| (a.0 + s.count, a.1 + s.ns));
        assert_eq!(
            kept_n + w.lost.0,
            many as u64,
            "every park is in a site or lost"
        );
        assert_eq!(kept_ns + w.lost.1, many as u64 * 10);
        assert!(w.lost.0 > 0, "three tables' worth of stacks do not fit one");
        assert!(w.sites.len() <= SITES);
    }

    #[test]
    fn a_stack_longer_than_the_table_keeps_is_cut_not_refused() {
        static C: Census = Census::new();
        let long: Vec<usize> = (1..=DEPTH + 7).map(|i| i * 8).collect();
        C.site(2, 1, 9, &long);
        let w = C.take_window();
        assert_eq!(w.sites.len(), 1);
        assert_eq!(w.sites[0].frames, long[..DEPTH].to_vec());
    }

    #[test]
    fn the_window_lines_say_the_per_frame_numbers_and_the_sites_in_order() {
        static C: Census = Census::new();
        // 10 frames: 20 parks of 100 us in WaitOnAddress in phase 9, one park of 4 ms in a lock in phase 3.
        for _ in 0..20 {
            C.record(0, 9, 100_000);
            C.site(0, 9, 100_000, &[0xa0, 0xb0]);
        }
        C.record(1, 3, 4_000_000);
        C.site(1, 3, 4_000_000, &[0xc0]);
        let w = C.take_window();
        let lines = window_lines(&w, 10.0, 5.0, &|a| format!("m+{a:#x}"));
        assert!(lines[0].contains("0.60 ms in 2.1 parks"), "{}", lines[0]);
        assert!(
            lines[0].contains("AcquireSRWLockExclusive 0.40 ms (0.1)"),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].contains(&format!("{} 0.40 ms (0.1)", crate::crit::phase_name(3))),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].contains(
                "100-200 us: 2.0 parks 0.20 ms (a spin of 200 us covers 2.0 parks, 0.20 ms)"
            ),
            "{}",
            lines[1]
        );
        assert!(lines[2].contains("2 sites in all"), "{}", lines[2]);
        assert!(
            lines[3].contains("[AcquireSRWLockExclusive]") && lines[3].contains("stack m+0xc0"),
            "{}",
            lines[3]
        );
        assert!(
            lines[4].contains("[WaitOnAddress]") && lines[4].contains("stack m+0xa0,m+0xb0"),
            "{}",
            lines[4]
        );
        assert!(lines[3].contains("longest 4.00 ms"), "{}", lines[3]);
    }

    #[test]
    fn the_seconds_line_splits_inside_and_outside_the_phases() {
        let s = Second {
            count: 50,
            ns: 30_000_000,
            outside_ns: 12_000_000,
            outside_count: 10,
            spun: 5,
            missed: 15,
        };
        let line = second_line(&s, 10.0, 50);
        assert!(line.contains("3.00 ms in 5.0 parks"), "{line}");
        assert!(line.contains("1.20 ms in 1.0 parks outside"), "{line}");
        assert!(line.contains("1.80 ms inside"), "{line}");
        assert!(
            line.contains(
                "spin 50 us: 0.5 waits a frame ended by it without a sleep, 1.5 went on to sleep"
            ),
            "{line}"
        );
    }

    #[test]
    fn a_stack_is_captured_and_a_frame_is_named_by_its_module() {
        let mut frames = [0usize; DEPTH];
        let n = capture(&mut frames);
        assert!(
            n > 1 && frames[0] != 0,
            "a test thread has a stack of more than a frame"
        );
        let text = frame_text(frames[0]);
        assert!(
            text.starts_with("exe+0x"),
            "a caller in this program is `exe+offset`: {text}"
        );
        assert_eq!(frame_text(0x10), "?+0x10", "an address in no module");
    }

    /// A word that changes while the spin looks ends it as true; one that does not, as false after the time; a size that is not
    /// a word, and a word that already differs, at once.
    #[test]
    fn the_spin_ends_when_the_word_changes_and_not_before_the_time_when_it_does_not() {
        use std::sync::atomic::AtomicU32;
        let word = std::sync::Arc::new(AtomicU32::new(7));
        let at = word.as_ptr().cast_const().cast::<c_void>();
        let seven = 7u32;
        let cmp = (&raw const seven).cast::<c_void>();
        // SAFETY: a live word and a live value of 4 bytes.
        unsafe {
            let began = Instant::now();
            assert!(!changed_within(at, cmp, 4, 2_000_000), "nothing changes it");
            assert!(
                began.elapsed().as_micros() >= 1_900,
                "it looked for the time it was given"
            );
            assert!(
                !changed_within(at, cmp, 3, 2_000_000),
                "three bytes are not a word"
            );
            let flipper = {
                let word = word.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    word.store(8, Release);
                })
            };
            assert!(
                changed_within(at, cmp, 4, 5_000_000_000),
                "it changed within the time"
            );
            flipper.join().unwrap();
            let began = Instant::now();
            assert!(
                changed_within(at, cmp, 4, 5_000_000_000),
                "already different"
            );
            assert!(began.elapsed().as_millis() < 1_000, "and not waited for");
        }
    }

    /// The spin is the lane's, and only when it is on and the wait is not idle: otherwise the call goes on to the real wait.
    #[test]
    fn only_the_lane_spins_and_only_when_asked_and_never_at_an_idle_wait() {
        use std::sync::atomic::AtomicU32;
        let word = std::sync::Arc::new(AtomicU32::new(1));
        let at = word.as_ptr().cast_const().cast::<c_void>();
        let one = 1u32;
        let cmp = (&raw const one).cast::<c_void>();
        let (at, cmp) = (at as usize, cmp as usize);
        // (Run on threads of their own: the lane flag and the idle flag are the thread's.)
        let ran = |lane: bool, idle: bool, ns: u64, ms: u32, flips: bool| -> (i32, bool) {
            let word = word.clone();
            word.store(1, SeqCst);
            std::thread::spawn(move || {
                if lane {
                    LANE.set(true);
                }
                let _idle = idle.then(super::idle);
                SPIN_NS.store(ns, SeqCst);
                let flip = flips.then(|| {
                    let word = word.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        word.store(2, Release);
                    })
                });
                let mut called = false;
                let got = spun(at as *const c_void, cmp as *const c_void, 4, ms, || {
                    called = true;
                    99
                });
                SPIN_NS.store(0, SeqCst);
                if let Some(flip) = flip {
                    flip.join().unwrap();
                }
                (got, called)
            })
            .join()
            .unwrap()
        };
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            ran(true, false, 500_000_000, u32::MAX, true),
            (1, false),
            "the lane spins, the word changes: no real wait"
        );
        assert_eq!(
            ran(true, false, 1_000_000, u32::MAX, false),
            (99, true),
            "a spin that finds nothing goes on to the wait"
        );
        assert_eq!(ran(true, false, 0, u32::MAX, true), (99, true), "off");
        assert_eq!(
            ran(false, false, 500_000_000, u32::MAX, true),
            (99, true),
            "not the lane"
        );
        assert_eq!(
            ran(true, true, 500_000_000, u32::MAX, true),
            (99, true),
            "idle for a job"
        );
        assert_eq!(
            ran(true, false, 500_000_000, 0, true),
            (99, true),
            "a wait with no time is a look, not a wait"
        );
        // (A timeout shorter than the spin is the most it spins.)
        let began = Instant::now();
        assert_eq!(ran(true, false, 5_000_000_000, 20, false), (99, true));
        assert!(
            began.elapsed().as_millis() < 1_500,
            "spun for 20 ms, not 5 s"
        );
    }
}

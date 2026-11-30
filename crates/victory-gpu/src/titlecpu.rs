//! What the title asks of the processors, said and (behind a switch) answered another way.
//!
//! The title is a console program; on the console it pins its job threads to cores (8 of them, numbered 0 to 7) and sizes its
//! pools by the number of cores. Its calls reach this machine's own kernel: the 12 logical processors of 6 cores, where
//! processors 2k and 2k+1 share a core. A thread the title pins to console core 5 may land on the sibling of the one that holds
//! another critical thread, and a pinned thread cannot move when our own threads fill its processor. Nothing said which of
//! this the title does, so with `VICTORY_TITLE_STATS` on the imports below are bound to wrappers that say it (the first calls
//! of each kind, with what they ask, and counts), and `VICTORY_TITLE_AFFINITY` answers them differently:
//!
//! - unset or `pass`: as the title asked;
//! - `free`: the title's pinning is not done (`SetThreadAffinityMask` gives the thread all the processors the process has,
//!   `SetThreadIdealProcessor(Ex)` and `SetThreadGroupAffinity` change nothing): the scheduler places the title's threads
//!   with ours, and a thread is never stuck behind a busy processor while another is free;
//! - `spread`: console core `c` is host processor `order[c % n]`, where the order lists each core's first logical processor
//!   before any core's second, and the first core (where the interrupts land) last: eight console cores land on six cores'
//!   first processors and two cores' second, not on four cores.
//! - `reserve` (perf/sched1, with `VICTORY_PLACE=8`): the title is left as it asked but for the last core of the machine,
//!   which the lane is to have to itself: its logical processors are taken out of every mask the title asks for (a mask
//!   that would be left with none gets all the others) and out of the ideal processors it names. A hard affinity beats the
//!   CPU sets of the process, so this is the only way a pin of the title cannot reach the lane's core.
//!
//! Read once, when the title's imports are bound: the A/B is by two processes (not live).

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

type Handle = *mut c_void;

/// What `VICTORY_TITLE_AFFINITY` asks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Pass,
    Free,
    Spread,
    Reserve,
}

pub(crate) fn parse_mode(text: Option<&str>) -> Mode {
    match text.map(str::trim) {
        Some("free") => Mode::Free,
        Some("spread") => Mode::Spread,
        Some("reserve") => Mode::Reserve,
        _ => Mode::Pass,
    }
}

fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| parse_mode(std::env::var("VICTORY_TITLE_AFFINITY").ok().as_deref()))
}

/// The order of the host's logical processors that console cores are given: each core's first logical processor before any
/// core's second, the first core's last in its pass. `cores` is the logical processors of each core, by core.
pub(crate) fn spread_order(cores: &[Vec<u8>]) -> Vec<u8> {
    let most = cores.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::new();
    for pass in 0..most {
        let pick = |c: &Vec<u8>| c.get(pass).copied();
        out.extend(cores.iter().skip(1).filter_map(pick));
        out.extend(cores.first().and_then(pick));
    }
    out
}

/// The host mask of a console mask: bit `c` becomes bit `order[c % order.len()]`. An empty order leaves the mask as it is.
pub(crate) fn map_mask(mask: u64, order: &[u8]) -> u64 {
    if order.is_empty() {
        return mask;
    }
    (0..64)
        .filter(|c| mask >> c & 1 == 1)
        .fold(0u64, |m, c| m | 1u64 << (order[c % order.len()] & 63))
}

/// The host processor of console processor `c`.
pub(crate) fn map_index(c: u32, order: &[u8]) -> u32 {
    if order.is_empty() {
        c
    } else {
        u32::from(order[c as usize % order.len()])
    }
}

fn order() -> &'static [u8] {
    static O: OnceLock<Vec<u8>> = OnceLock::new();
    O.get_or_init(|| {
        let topo =
            crate::place::topology(&crate::sched::system_cpu_sets(), &crate::place::os_cores());
        let cores: Vec<Vec<u8>> = topo
            .iter()
            .map(|c| c.sets.iter().map(|s| s.logical).collect())
            .collect();
        spread_order(&cores)
    })
}

/// What `reserve` leaves of a mask the title asked for: without the processors of the reserved core. A mask with none of
/// them is as asked; one that would be left with no processor of the machine gets every processor but those; bits that
/// are not processors of the machine are kept (the system refuses such a call as it does without the switch).
pub(crate) fn strip(mask: u64, reserved: u64, all: u64) -> u64 {
    if mask & reserved == 0 {
        return mask;
    }
    let left = mask & !reserved;
    if left & all == 0 {
        all & !reserved
    } else {
        left
    }
}

/// The ideal processor `reserve` gives where the title asked for `ideal`: that, unless it is a processor of the reserved
/// core, then the first processor of the machine that is not.
pub(crate) fn ideal_outside(ideal: u32, reserved: u64, all: u64) -> u32 {
    if ideal >= 64 || reserved >> ideal & 1 == 0 {
        return ideal;
    }
    (0..64u32)
        .find(|p| (all & !reserved) >> p & 1 == 1)
        .unwrap_or(ideal)
}

/// The processors of the core `reserve` keeps for the lane (the one `reserve::plan` gives a machine whose threads have no
/// pin: the last), as a mask; 0 when the machine is too small for it (then nothing is taken out of any mask).
fn reserved() -> u64 {
    static R: OnceLock<u64> = OnceLock::new();
    *R.get_or_init(|| {
        let topo =
            crate::place::topology(&crate::sched::system_cpu_sets(), &crate::place::os_cores());
        crate::reserve::plan(&topo, &[], None)
            .map_or(0, |p| crate::reserve::core_mask(&topo, p.core))
    })
}

/// The mask of all the processors this process may use.
fn all_mask() -> usize {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: this process, and two out values.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0
        && process != 0
    {
        process
    } else {
        usize::MAX >> 4
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The imports.

const NAMES: [&str; 14] = [
    "SetThreadAffinityMask",
    "SetThreadIdealProcessor",
    "SetThreadIdealProcessorEx",
    "SetThreadGroupAffinity",
    "SetProcessAffinityMask",
    "GetSystemInfo",
    "GetNativeSystemInfo",
    "GetActiveProcessorCount",
    "GetMaximumProcessorCount",
    "GetLogicalProcessorInformation",
    "GetLogicalProcessorInformationEx",
    "GetCurrentProcessorNumber",
    "SetThreadPriority",
    "GetCurrentProcessorNumberEx",
];

static REAL: [AtomicUsize; NAMES.len()] = [const { AtomicUsize::new(0) }; NAMES.len()];
static CALLS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

/// What is said of a call, once for each distinct text (at most [`MOST_LINES`] lines).
const MOST_LINES: usize = 300;
static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn say(index: usize, what: String) {
    // Said around a call of the title's: its last error (`ERROR_INSUFFICIENT_BUFFER` of the first of two calls) stays.
    crate::titlestat::keeping_last_error(|| say_it(index, what))
}

fn say_it(index: usize, what: String) {
    CALLS[index].fetch_add(1, Relaxed);
    if !crate::titlestat::on() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let said = said.get_or_insert_with(HashSet::new);
    let key = format!("{index}:{what}");
    if said.len() < MOST_LINES && said.insert(key) {
        // SAFETY: a plain query.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        tracing::info!(
            "title processor call (thread {tid}): {}({what}) [VICTORY_TITLE_AFFINITY={:?}]",
            NAMES[index],
            mode()
        );
    }
}

/// How many times each call was made, as a text: the part of the title statistics that says whether the title uses them.
pub(crate) fn calls_text() -> String {
    let parts: Vec<String> = NAMES
        .iter()
        .zip(&CALLS)
        .filter(|(_, n)| n.load(Relaxed) > 0)
        .map(|(name, n)| format!("{name} {}", n.load(Relaxed)))
        .collect();
    let bound = REAL.iter().filter(|r| r.load(Relaxed) != 0).count();
    format!(
        "processor calls of the title so far ({bound} of {} imports bound): {}",
        NAMES.len(),
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        }
    )
}

fn target(h: Handle) -> u32 {
    // SAFETY: a handle of the title's (or the pseudo handle of the calling thread).
    unsafe { windows_sys::Win32::System::Threading::GetThreadId(h) }
}

macro_rules! real {
    ($index:expr, $type:ty) => {
        // SAFETY: the function of that name as the host has it, noted by `import` before the title ran.
        unsafe { std::mem::transmute::<usize, $type>(REAL[$index].load(Relaxed)) }
    };
}

unsafe extern "system" fn set_thread_affinity_mask(h: Handle, mask: usize) -> usize {
    say(0, format!("thread {}, mask {mask:#x}", target(h)));
    let real = real!(0, unsafe extern "system" fn(Handle, usize) -> usize);
    let asked = match mode() {
        Mode::Pass => mask,
        Mode::Free => all_mask(),
        Mode::Spread => map_mask(mask as u64, order()) as usize,
        Mode::Reserve => strip(mask as u64, reserved(), all_mask() as u64) as usize,
    };
    // SAFETY: the caller's own call, with the mask the mode gives.
    unsafe { real(h, asked) }
}

unsafe extern "system" fn set_thread_ideal_processor(h: Handle, ideal: u32) -> u32 {
    say(1, format!("thread {}, ideal {ideal}", target(h)));
    let real = real!(1, unsafe extern "system" fn(Handle, u32) -> u32);
    let asked = match mode() {
        Mode::Pass => ideal,
        // 64 asks for the ideal processor without changing it.
        Mode::Free => 64,
        Mode::Spread => map_index(ideal, order()),
        Mode::Reserve => ideal_outside(ideal, reserved(), all_mask() as u64),
    };
    // SAFETY: the caller's own call.
    unsafe { real(h, asked) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ProcessorNumber {
    group: u16,
    number: u8,
    reserved: u8,
}

unsafe extern "system" fn set_thread_ideal_processor_ex(
    h: Handle,
    ideal: *const ProcessorNumber,
    previous: *mut ProcessorNumber,
) -> i32 {
    // SAFETY: the title's own pointer, as the real call would read it.
    let asked = unsafe { ideal.as_ref().copied() };
    say(
        2,
        format!(
            "thread {}, ideal group {} number {}",
            target(h),
            asked.map_or(0, |a| a.group),
            asked.map_or(0, |a| a.number)
        ),
    );
    let real = real!(
        2,
        unsafe extern "system" fn(Handle, *const ProcessorNumber, *mut ProcessorNumber) -> i32
    );
    match (mode(), asked) {
        (Mode::Free, _) => {
            // Nothing is changed; the title is told it was done (and what was before is left to the system).
            if !previous.is_null() {
                // SAFETY: the title's own out pointer.
                unsafe {
                    previous.write(ProcessorNumber {
                        group: 0,
                        number: 0,
                        reserved: 0,
                    })
                };
            }
            1
        }
        (Mode::Spread, Some(a)) if a.group == 0 => {
            let mapped = ProcessorNumber {
                group: 0,
                number: map_index(u32::from(a.number), order()) as u8,
                reserved: 0,
            };
            // SAFETY: the caller's own call, with the processor the mode gives.
            unsafe { real(h, &mapped, previous) }
        }
        (Mode::Reserve, Some(a)) if a.group == 0 => {
            let mapped = ProcessorNumber {
                group: 0,
                number: ideal_outside(u32::from(a.number), reserved(), all_mask() as u64) as u8,
                reserved: 0,
            };
            // SAFETY: the caller's own call, with the processor the mode gives.
            unsafe { real(h, &mapped, previous) }
        }
        // SAFETY: the caller's own call.
        _ => unsafe { real(h, ideal, previous) },
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

unsafe extern "system" fn set_thread_group_affinity(
    h: Handle,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    // SAFETY: the title's own pointer, as the real call would read it.
    let asked = unsafe { affinity.as_ref().copied() };
    say(
        3,
        format!(
            "thread {}, group {} mask {:#x}",
            target(h),
            asked.map_or(0, |a| a.group),
            asked.map_or(0, |a| a.mask)
        ),
    );
    let real = real!(
        3,
        unsafe extern "system" fn(Handle, *const GroupAffinity, *mut GroupAffinity) -> i32
    );
    match (mode(), asked) {
        (Mode::Free, Some(a)) if a.group == 0 => {
            let all = GroupAffinity {
                mask: all_mask(),
                group: 0,
                reserved: [0; 3],
            };
            // SAFETY: the caller's own call, with all the processors.
            unsafe { real(h, &all, previous) }
        }
        (Mode::Spread, Some(a)) if a.group == 0 => {
            let mapped = GroupAffinity {
                mask: map_mask(a.mask as u64, order()) as usize,
                group: 0,
                reserved: [0; 3],
            };
            // SAFETY: the caller's own call, with the mask the mode gives.
            unsafe { real(h, &mapped, previous) }
        }
        (Mode::Reserve, Some(a)) if a.group == 0 => {
            let mapped = GroupAffinity {
                mask: strip(a.mask as u64, reserved(), all_mask() as u64) as usize,
                group: 0,
                reserved: [0; 3],
            };
            // SAFETY: the caller's own call, with the mask the mode gives.
            unsafe { real(h, &mapped, previous) }
        }
        // SAFETY: the caller's own call.
        _ => unsafe { real(h, affinity, previous) },
    }
}

unsafe extern "system" fn set_process_affinity_mask(h: Handle, mask: usize) -> i32 {
    say(4, format!("mask {mask:#x}"));
    // SAFETY: the caller's own call (the process's mask is not ours to change in any mode: ours are the CPU sets).
    unsafe { real!(4, unsafe extern "system" fn(Handle, usize) -> i32)(h, mask) }
}

macro_rules! said {
    ($name:ident, $index:expr, ($($a:ident: $t:ty),*) -> $r:ty, $text:expr) => {
        unsafe extern "system" fn $name($($a: $t),*) -> $r {
            let result = {
                let real = real!($index, unsafe extern "system" fn($($t),*) -> $r);
                // SAFETY: the caller's own call.
                unsafe { real($($a),*) }
            };
            // The title reads the last error of the call after it (the size of a table asked for with no buffer):
            // what is said, and the text of it, leave it as it was.
            let error = crate::titlestat::last_error();
            #[allow(clippy::redundant_closure_call)]
            say($index, ($text)(result $(, $a)*));
            crate::titlestat::set_last_error(error);
            result
        }
    };
}

said!(get_system_info, 5, (info: *mut c_void) -> (), |_: (), info: *mut c_void| {
    // SAFETY: the SYSTEM_INFO the call just filled in: dwNumberOfProcessors at +32.
    let n = unsafe { info.cast::<u8>().add(32).cast::<u32>().read_unaligned() };
    format!("-> {n} processors")
});
said!(get_native_system_info, 6, (info: *mut c_void) -> (), |_: (), info: *mut c_void| {
    // SAFETY: as above.
    let n = unsafe { info.cast::<u8>().add(32).cast::<u32>().read_unaligned() };
    format!("-> {n} processors")
});
said!(get_active_processor_count, 7, (group: u16) -> u32, |r: u32, g: u16| format!("group {g} -> {r}"));
said!(get_maximum_processor_count, 8, (group: u16) -> u32, |r: u32, g: u16| format!("group {g} -> {r}"));
said!(get_logical_processor_information, 9, (buffer: *mut c_void, length: *mut u32) -> i32, |r: i32, _: *mut c_void, _: *mut u32| format!("-> {r}"));
said!(get_logical_processor_information_ex, 10, (relation: i32, buffer: *mut c_void, length: *mut u32) -> i32, |r: i32, rel: i32, _: *mut c_void, _: *mut u32| format!("relation {rel} -> {r}"));
said!(set_thread_priority, 12, (h: Handle, level: i32) -> i32, |r: i32, h: Handle, level: i32| format!("thread {}, level {level} -> {r}", target(h)));

/// `GetCurrentProcessorNumber` is a handful of instructions that the title may call from every job: counted, never said.
unsafe extern "system" fn get_current_processor_number() -> u32 {
    CALLS[11].fetch_add(1, Relaxed);
    // SAFETY: the caller's own call.
    unsafe { real!(11, unsafe extern "system" fn() -> u32)() }
}

unsafe extern "system" fn get_current_processor_number_ex(number: *mut ProcessorNumber) {
    CALLS[13].fetch_add(1, Relaxed);
    // SAFETY: the caller's own call.
    unsafe { real!(13, unsafe extern "system" fn(*mut ProcessorNumber))(number) }
}

fn wrapper(index: usize) -> usize {
    match index {
        0 => set_thread_affinity_mask as *const () as usize,
        1 => set_thread_ideal_processor as *const () as usize,
        2 => set_thread_ideal_processor_ex as *const () as usize,
        3 => set_thread_group_affinity as *const () as usize,
        4 => set_process_affinity_mask as *const () as usize,
        5 => get_system_info as *const () as usize,
        6 => get_native_system_info as *const () as usize,
        7 => get_active_processor_count as *const () as usize,
        8 => get_maximum_processor_count as *const () as usize,
        9 => get_logical_processor_information as *const () as usize,
        10 => get_logical_processor_information_ex as *const () as usize,
        11 => get_current_processor_number as *const () as usize,
        12 => set_thread_priority as *const () as usize,
        13 => get_current_processor_number_ex as *const () as usize,
        _ => 0,
    }
}

/// Whether anything is to be said or answered another way in this run.
fn wanted() -> bool {
    crate::titlestat::on() || mode() != Mode::Pass
}

/// What the title's import of `name`, which the host has at `address`, is bound to: the address itself, or our wrapper.
pub fn import(name: &str, address: usize) -> usize {
    if !wanted() {
        return address;
    }
    let Some(index) = NAMES.iter().position(|n| *n == name) else {
        return address;
    };
    // The first address the host gave is the function; another import of the same name gets the same wrapper.
    let _ = REAL[index].compare_exchange(0, address, Relaxed, Relaxed);
    wrapper(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn six() -> Vec<Vec<u8>> {
        (0..6u8).map(|k| vec![2 * k, 2 * k + 1]).collect()
    }

    #[test]
    fn the_mode_is_a_word_and_anything_else_is_as_asked() {
        assert_eq!(parse_mode(None), Mode::Pass);
        assert_eq!(parse_mode(Some("free")), Mode::Free);
        assert_eq!(parse_mode(Some(" spread ")), Mode::Spread);
        assert_eq!(parse_mode(Some("reserve")), Mode::Reserve);
        assert_eq!(parse_mode(Some("1")), Mode::Pass);
        assert_eq!(parse_mode(Some("")), Mode::Pass);
    }

    /// Six cores of two: the first processors of cores 1 to 5, then core 0's, then the second processors in the same order.
    #[test]
    fn the_order_gives_every_core_a_processor_before_any_core_a_second() {
        assert_eq!(
            spread_order(&six()),
            vec![2, 4, 6, 8, 10, 0, 3, 5, 7, 9, 11, 1]
        );
        assert_eq!(spread_order(&[]), Vec::<u8>::new());
        // A machine without SMT: one pass.
        let plain: Vec<Vec<u8>> = (0..4u8).map(|k| vec![k]).collect();
        assert_eq!(spread_order(&plain), vec![1, 2, 3, 0]);
        // Cores of different sizes lose nothing.
        let odd = vec![vec![0u8, 1], vec![2u8], vec![3u8, 4]];
        let mut o = spread_order(&odd);
        o.sort_unstable();
        assert_eq!(o, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_console_mask_lands_on_distinct_cores_while_there_are_cores() {
        let order = spread_order(&six());
        // Eight console cores: six first processors, then two second ones (cores 1 and 2's).
        let all8 = map_mask(0xFF, &order);
        assert_eq!(all8.count_ones(), 8);
        let cores: std::collections::HashSet<u8> = (0..12u8)
            .filter(|p| all8 >> p & 1 == 1)
            .map(|p| p / 2)
            .collect();
        assert_eq!(cores.len(), 6, "all six cores are used");
        // Seven worker threads pinned one each to console cores 0..6: six on first processors, one on a second.
        let singles: Vec<u64> = (0..7).map(|c| map_mask(1 << c, &order)).collect();
        assert!(singles.iter().all(|m| m.count_ones() == 1));
        let first_processors = singles
            .iter()
            .filter(|m| (0..6).any(|k| **m == 1u64 << (2 * k)))
            .count();
        assert_eq!(first_processors, 6);
        assert_eq!(map_mask(0, &order), 0);
        assert_eq!(map_mask(0b101, &[]), 0b101, "no order, no change");
        assert_eq!(map_index(3, &order), 8);
        assert_eq!(map_index(13, &order), u32::from(order[1]));
        assert_eq!(map_index(5, &[]), 5);
    }

    /// What the title asks on this machine (eight job workers on processors 0 to 7, the render side on console cores 8 and up,
    /// which the system refuses, a thread on the last core's processors) with the last core reserved.
    #[test]
    fn reserve_takes_the_lanes_core_out_of_every_mask_and_leaves_the_rest() {
        let (all, core5) = (0xfffu64, 0xc00u64);
        // Not touching the core: as asked.
        assert_eq!(strip(0xff, core5, all), 0xff);
        assert_eq!(strip(0x3ff, core5, all), 0x3ff);
        // Touching it: without it.
        assert_eq!(strip(0xfff, core5, all), 0x3ff);
        assert_eq!(strip(0xf00, core5, all), 0x300);
        // Only on it: every other processor, never an empty mask.
        assert_eq!(strip(0xc00, core5, all), 0x3ff);
        assert_eq!(strip(0x400, core5, all), 0x3ff);
        // Bits the machine does not have stay, so the system refuses the call as it does without the switch.
        assert_eq!(strip(0x1f00, core5, all), 0x1300);
        assert_eq!(strip(0x2000, core5, all), 0x2000);
        // No reserved core (a small machine): nothing changes.
        assert_eq!(strip(0xfff, 0, all), 0xfff);
        // Ideal processors: off the core, to the first processor that is not on it.
        assert_eq!(ideal_outside(3, core5, all), 3);
        assert_eq!(ideal_outside(10, core5, all), 0);
        assert_eq!(ideal_outside(11, core5, all), 0);
        assert_eq!(ideal_outside(12, core5, all), 12);
        assert_eq!(ideal_outside(64, core5, all), 64);
        assert_eq!(ideal_outside(10, 0, all), 10);
        // The machine's own table: the core it reserves has processors of the machine, or none on a machine too small.
        assert_eq!(reserved() & !(all_mask() as u64), 0);
    }

    /// `GetLogicalProcessorInformation` and its `Ex` form bound as the title's imports (and said, as with
    /// `VICTORY_TITLE_STATS` on) are transparent: the first call with no buffer says false, `ERROR_INSUFFICIENT_BUFFER`
    /// and the length; the second fills the buffer; both return what the real call returns.
    #[test]
    fn the_two_call_pattern_of_the_processor_tables_is_untouched() {
        use windows_sys::Win32::Foundation::{
            ERROR_INSUFFICIENT_BUFFER, GetLastError, SetLastError,
        };
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformation, GetLogicalProcessorInformationEx,
        };
        crate::titlestat::force_on_for_tests();
        REAL[9].store(
            GetLogicalProcessorInformation as *const () as usize,
            Relaxed,
        );
        REAL[10].store(
            GetLogicalProcessorInformationEx as *const () as usize,
            Relaxed,
        );
        // SAFETY: plain calls with our own buffers.
        unsafe {
            for round in 0..3 {
                // (Said once, then only counted: the error must survive both.)
                let mut len = 0u32;
                SetLastError(0);
                assert_eq!(
                    get_logical_processor_information(std::ptr::null_mut(), &mut len),
                    0,
                    "round {round}"
                );
                assert_eq!(GetLastError(), ERROR_INSUFFICIENT_BUFFER, "round {round}");
                assert!(len > 0);
                let mut buf = vec![0u8; len as usize];
                let mut got = len;
                assert_eq!(
                    get_logical_processor_information(buf.as_mut_ptr().cast(), &mut got),
                    1
                );
                assert!(got > 0 && buf.iter().any(|b| *b != 0));

                let mut len = 0u32;
                SetLastError(0);
                assert_eq!(
                    get_logical_processor_information_ex(0, std::ptr::null_mut(), &mut len),
                    0
                );
                assert_eq!(
                    GetLastError(),
                    ERROR_INSUFFICIENT_BUFFER,
                    "round {round}, Ex"
                );
                assert!(len > 0);
                let mut buf = vec![0u8; len as usize];
                let mut got = len;
                assert_eq!(
                    get_logical_processor_information_ex(0, buf.as_mut_ptr().cast(), &mut got),
                    1
                );
                assert!(got > 0);
            }
        }
    }

    /// Without the switch the title's imports are the host's own; with the table of names, each wrapper exists.
    #[test]
    fn every_name_has_a_wrapper_and_an_unknown_one_none() {
        assert!((0..NAMES.len()).all(|i| wrapper(i) != 0));
        assert_eq!(wrapper(NAMES.len()), 0);
        assert_eq!(import("CreateFileW", 0x1234), 0x1234);
        let text = calls_text();
        assert!(
            text.contains("processor calls of the title so far"),
            "{text}"
        );
    }
}

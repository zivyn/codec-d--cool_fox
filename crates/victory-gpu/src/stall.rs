//! RAMSTALL1 (diagnostics): what the PC's memory does in the seconds the lane stands behind a slow free of retired
//! objects, and a ballast to test whether the free memory is the cause.
//!
//! `VICTORY_STALL_TRACE=1`: a thread says once a second the memory lists of the system (zero, free, standby by
//! priority, modified, and what was taken from the standby list), the faults of the system and of this process, and
//! the calls of ours that hand the system whole blocks of memory or take them back (the 64 MiB upload buffers of the
//! staging, a pool block let go, a `bury` of retired objects: count, ms, longest), with the line `slow call` at once
//! for any of them of 10 ms or more, so that the end of a slow free of the relay and the end of a slow block call
//! can be put on one clock in the log (a lock they share would show as overlapping intervals).
//!
//! `VICTORY_BALLAST_MB=N`: a block of N MiB of private memory is committed and kept warm from the start. The stalls
//! of the dayroom's streaming bursts come with the PC's free memory under 7-9 GB; the ballast takes N MiB of it away
//! at every second of a row. Stalls that rise with it say the free memory is a cause, stalls that do not say the burst
//! of the title's own activity is.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The calls timed.
pub(crate) mod call {
    /// An upload buffer made (`CreateCommittedResource`, the residency call and `Map`).
    pub(crate) const MAKE: usize = 0;
    /// A block of a pool let go (its drop).
    pub(crate) const LET_GO: usize = 1;
    /// A `bury`: the drop of the retired objects up to a submission.
    pub(crate) const BURY: usize = 2;
    pub(crate) const COUNT: usize = 3;
    pub(crate) const NAMES: [&str; COUNT] = [
        "upload buffer made",
        "pool block let go",
        "bury of retired objects",
    ];
}

const ZERO: AtomicU64 = AtomicU64::new(0);
static N: [AtomicU64; call::COUNT] = [ZERO; call::COUNT];
static US: [AtomicU64; call::COUNT] = [ZERO; call::COUNT];
static MAX_US: [AtomicU64; call::COUNT] = [ZERO; call::COUNT];
/// What was done by the calls (MB for blocks, objects for a bury) since the last line.
static WHAT: [AtomicU64; call::COUNT] = [ZERO; call::COUNT];

/// A call this long (ms) is said at once.
const SLOW_MS: u64 = 10;

/// `VICTORY_STALL_TRACE=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STALL_TRACE").is_some_and(|v| v == "1"))
}

/// The moment a timed call begins (`None` with the trace off: the call costs one read).
pub(crate) fn start() -> Option<Instant> {
    on().then(Instant::now)
}

/// A timed call of `which` ended; `what` is its size (MB of a block, objects of a bury).
pub(crate) fn end(which: usize, began: Option<Instant>, what: u64) {
    let Some(began) = began else { return };
    let us = began.elapsed().as_micros() as u64;
    N[which].fetch_add(1, Relaxed);
    US[which].fetch_add(us, Relaxed);
    MAX_US[which].fetch_max(us, Relaxed);
    WHAT[which].fetch_add(what, Relaxed);
    if us >= SLOW_MS * 1000 {
        let free = crate::host::available_physical_ram().map_or(0, |b| b >> 20);
        tracing::info!(
            "stall trace, slow call: {} took {:.1} ms and ended now (thread {}, size {}); the PC has {} MB available",
            call::NAMES[which],
            us as f64 / 1000.0,
            crate::host::thread_id(),
            what,
            free
        );
    }
}

/// `VICTORY_BALLAST_MB`: MiB of private memory held and kept warm (0: none).
fn ballast_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_BALLAST_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
            .min(16 * 1024)
    })
}

/// Starts the thread of the trace and the ballast, once (asked from the once-a-second sweep).
pub(crate) fn ensure_started() {
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if STARTED.load(Relaxed) || !(on() || ballast_mb() > 0) || STARTED.swap(true, Relaxed) {
        return;
    }
    #[cfg(windows)]
    {
        let _ = std::thread::Builder::new()
            .name("victory-stall".into())
            .spawn(run);
    }
}

#[cfg(windows)]
mod sys {
    use std::sync::OnceLock;

    type Query = unsafe extern "system" fn(i32, *mut core::ffi::c_void, u32, *mut u32) -> i32;

    /// `NtQuerySystemInformation`, looked up once in the `ntdll.dll` this process has.
    fn query() -> Option<Query> {
        static F: OnceLock<Option<usize>> = OnceLock::new();
        let at = *F.get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
            let dll: Vec<u16> = "ntdll.dll".encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name; ntdll is in every process.
            let module = unsafe { GetModuleHandleW(dll.as_ptr()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, c"NtQuerySystemInformation".as_ptr().cast()) }
                .map(|f| f as usize)
        });
        // SAFETY: the export has this signature.
        at.map(|a| unsafe { std::mem::transmute::<usize, Query>(a) })
    }

    /// The system's own counts (`SystemPerformanceInformation`), in pages and events, the ones this trace says.
    #[derive(Clone, Copy, Default)]
    pub(super) struct Perf {
        pub(super) available: u32,
        pub(super) faults: u32,
        pub(super) copy_on_write: u32,
        pub(super) transition: u32,
        pub(super) demand_zero: u32,
        pub(super) pages_read: u32,
        pub(super) read_ios: u32,
        pub(super) pagefile_written: u32,
        pub(super) mapped_written: u32,
    }

    pub(super) fn perf() -> Option<Perf> {
        let f = query()?;
        let mut buf = [0u64; 128];
        let mut got = 0u32;
        // SAFETY: a buffer of 1,024 bytes the call fills in.
        let status = unsafe {
            f(
                2,
                buf.as_mut_ptr().cast(),
                std::mem::size_of_val(&buf) as u32,
                &mut got,
            )
        };
        if status < 0 {
            return None;
        }
        // SAFETY: the buffer is ours, initialised, and the slice is as long as it.
        let bytes = unsafe {
            std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), std::mem::size_of_val(&buf))
        };
        let at =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        // (The layout is the system's: three 8-byte counts of transfers then ten 4-byte ones, the available pages at 44.)
        Some(Perf {
            available: at(44),
            faults: at(60),
            copy_on_write: at(64),
            transition: at(68),
            demand_zero: at(76),
            pages_read: at(80),
            read_ios: at(84),
            pagefile_written: at(96),
            mapped_written: at(104),
        })
    }

    /// The memory lists, in pages (`SystemMemoryListInformation`; the process needs `SeProfileSingleProcessPrivilege`).
    #[derive(Clone, Copy, Default)]
    pub(super) struct Lists {
        pub(super) zero: u64,
        pub(super) free: u64,
        pub(super) modified: u64,
        pub(super) standby: [u64; 8],
        pub(super) repurposed: u64,
    }

    pub(super) fn enable_privilege() -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, LUID};
        use windows_sys::Win32::Security::{
            AdjustTokenPrivileges, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
            TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
        };
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
        let name: Vec<u16> = "SeProfileSingleProcessPrivilege"
            .encode_utf16()
            .chain([0])
            .collect();
        let mut luid = LUID {
            LowPart: 0,
            HighPart: 0,
        };
        // SAFETY: a NUL-terminated name and an out value.
        if unsafe { LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) } == 0 {
            return false;
        }
        let mut token: HANDLE = std::ptr::null_mut();
        // SAFETY: our own process and an out handle.
        if unsafe {
            OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &mut token,
            )
        } == 0
        {
            return false;
        }
        let mut privileges = TOKEN_PRIVILEGES::default();
        privileges.PrivilegeCount = 1;
        privileges.Privileges[0].Luid = luid;
        privileges.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        // SAFETY: a token we opened and a filled structure; the last error says whether it was held.
        let ok = unsafe {
            AdjustTokenPrivileges(
                token,
                0,
                &privileges,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ) != 0
                && windows_sys::Win32::Foundation::GetLastError() == 0
        };
        // SAFETY: the handle we opened.
        unsafe { CloseHandle(token) };
        ok
    }

    pub(super) fn lists() -> Option<Lists> {
        let f = query()?;
        let mut buf = [0u64; 32];
        let mut got = 0u32;
        // SAFETY: a buffer of 256 bytes the call fills in (the structure is 176).
        let status = unsafe {
            f(
                80,
                buf.as_mut_ptr().cast(),
                std::mem::size_of_val(&buf) as u32,
                &mut got,
            )
        };
        if status < 0 {
            return None;
        }
        // (ZeroPageCount, FreePageCount, ModifiedPageCount, ModifiedNoWritePageCount, BadPageCount, PageCountByPriority[8],
        // RepurposedPagesByPriority[8], ModifiedPageCountPageFile.)
        let mut standby = [0u64; 8];
        standby.copy_from_slice(&buf[5..13]);
        Some(Lists {
            zero: buf[0],
            free: buf[1],
            modified: buf[2],
            standby,
            repurposed: buf[13..21].iter().sum(),
        })
    }

    /// This process's faults and working set (bytes).
    pub(super) fn process() -> (u32, u64) {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS {
            cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process and a sized structure.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        (c.PageFaultCount, c.WorkingSetSize as u64)
    }
}

/// The ballast: committed, touched and held for the life of the process.
#[cfg(windows)]
struct Ballast {
    base: usize,
    bytes: usize,
}

#[cfg(windows)]
impl Ballast {
    fn make(mb: u64) -> Option<Ballast> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let bytes = (mb as usize) << 20;
        // SAFETY: a fresh private allocation.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if base.is_null() {
            return None;
        }
        let ballast = Ballast {
            base: base as usize,
            bytes,
        };
        // (64 MiB at a time, so the first touch is not one burst of the whole.)
        let step = 64usize << 20;
        let mut at = 0;
        while at < bytes {
            ballast.touch(at, (at + step).min(bytes));
            at += step;
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        Some(ballast)
    }

    /// Writes one byte in each page of a range (the pages stay in the working set).
    fn touch(&self, from: usize, to: usize) {
        let mut at = from;
        while at < to {
            // SAFETY: inside the allocation, which lives as long as the process.
            unsafe { ((self.base + at) as *mut u8).write_volatile(1) };
            at += 4096;
        }
    }
}

#[cfg(windows)]
fn run() {
    let mb = ballast_mb();
    let ballast = (mb > 0).then(|| Ballast::make(mb)).flatten();
    if mb > 0 {
        tracing::info!(
            "stall trace: ballast of {mb} MB private memory {}",
            if ballast.is_some() {
                "committed and touched"
            } else {
                "NOT made"
            }
        );
    }
    if !on() {
        // The ballast alone: kept warm, nothing said.
        while let Some(b) = &ballast {
            std::thread::sleep(std::time::Duration::from_millis(1000));
            b.touch(0, b.bytes);
        }
        return;
    }
    let privileged = sys::enable_privilege();
    if !privileged || sys::lists().is_none() {
        tracing::info!(
            "stall trace: the memory lists are not readable (needs the process to run as an administrator); the system's counts and the calls are said"
        );
    }
    let mut last = Instant::now();
    let mut perf = sys::perf();
    let mut lists = sys::lists();
    let mut process = sys::process();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1000));
        if let Some(b) = &ballast {
            b.touch(0, b.bytes);
        }
        let secs = last.elapsed().as_secs_f64().max(0.001);
        last = Instant::now();
        let mb = |pages: f64| pages * 4096.0 / (1 << 20) as f64;
        let now_perf = sys::perf();
        let now_lists = sys::lists();
        let now_process = sys::process();
        let mut text = String::new();
        if let Some(l) = now_lists {
            let s = |a: usize, b: usize| mb(l.standby[a..b].iter().sum::<u64>() as f64);
            let taken = lists.map_or(0, |p| l.repurposed.saturating_sub(p.repurposed));
            text.push_str(&format!(
                "memory lists: zero {:.0} MB, free {:.0}, standby {:.0} (priority 0-1 {:.0}, 2-4 {:.0}, 5-7 {:.0}), modified {:.0}; taken from the standby list {:.0} MB/s",
                mb(l.zero as f64),
                mb(l.free as f64),
                s(0, 8),
                s(0, 2),
                s(2, 5),
                s(5, 8),
                mb(l.modified as f64),
                mb(taken as f64) / secs,
            ));
        }
        if let (Some(p), Some(q)) = (perf, now_perf) {
            let d = |a: u32, b: u32| f64::from(b.wrapping_sub(a)) / secs;
            if !text.is_empty() {
                text.push_str("; ");
            }
            text.push_str(&format!(
                "system per second: {:.0} faults (transition {:.0}, demand-zero {:.0}, copy-on-write {:.0}), {:.0} pages read from disk in {:.0} reads, {:.0} pages written to the page file, {:.0} mapped; available {:.0} MB",
                d(p.faults, q.faults),
                d(p.transition, q.transition),
                d(p.demand_zero, q.demand_zero),
                d(p.copy_on_write, q.copy_on_write),
                d(p.pages_read, q.pages_read),
                d(p.read_ios, q.read_ios),
                d(p.pagefile_written, q.pagefile_written),
                d(p.mapped_written, q.mapped_written),
                mb(f64::from(q.available)),
            ));
        }
        text.push_str(&format!(
            "; this process {:.0} faults/s, working set {:.0} MB",
            f64::from(now_process.0.wrapping_sub(process.0)) / secs,
            now_process.1 as f64 / (1 << 20) as f64
        ));
        for which in 0..call::COUNT {
            let n = N[which].swap(0, Relaxed);
            let us = US[which].swap(0, Relaxed);
            let max = MAX_US[which].swap(0, Relaxed);
            let what = WHAT[which].swap(0, Relaxed);
            if n > 0 {
                text.push_str(&format!(
                    "; {}: {} in {:.1} ms (longest {:.1} ms, size {})",
                    call::NAMES[which],
                    n,
                    us as f64 / 1000.0,
                    max as f64 / 1000.0,
                    what
                ));
            }
        }
        tracing::info!("stall trace: {text}");
        perf = now_perf;
        lists = now_lists;
        process = now_process;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the trace off a timed call costs nothing and says nothing.
    #[test]
    fn a_call_not_traced_is_not_counted() {
        if on() {
            return;
        }
        assert!(start().is_none());
        end(call::BURY, None, 5);
        assert_eq!(N[call::BURY].load(Relaxed), 0);
    }

    /// The counts of a traced call add up and keep the longest.
    #[test]
    fn a_traced_call_is_counted_with_its_longest() {
        let before = N[call::LET_GO].load(Relaxed);
        end(call::LET_GO, Some(Instant::now()), 3);
        end(call::LET_GO, Some(Instant::now()), 4);
        assert_eq!(N[call::LET_GO].load(Relaxed) - before, 2);
        assert!(WHAT[call::LET_GO].load(Relaxed) >= 7);
    }
}

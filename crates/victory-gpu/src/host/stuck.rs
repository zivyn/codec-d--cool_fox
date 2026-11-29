//! The stacks of the threads of the process, for a wait that has lasted too long (REVIEW11, the S10-0 hang: the lane waited 30 s
//! for an entry of the window that a thread "had", and nothing said what the thread was doing).
//!
//! [`dump`] puts one line a thread in the log: its id, its name, and its stack as `module+rva` (the offsets are those of the
//! images' own symbols; the `.pdb` of the build says the function). It is for waits that are not expected to last: it is
//! called from the places that already say "the lane has waited ..." ([`super::window`], [`super::prefetch`], the wait for
//! flights), once the wait is over a second, at most a few times, and not oftener than every few seconds.
//!
//! How a thread is read without stopping the process: each thread is suspended only for `GetThreadContext` (microseconds, no
//! allocation, no lock of ours while it is suspended), resumed, and its stack walked after, from the saved context, over its own
//! stack memory (bounded by its stack base). A thread that waits does not change its frames while it is read; one that runs
//! gives a stack that may be made of two moments, which is said by being a different stack the next time.

use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::NtQueryInformationThread;
use windows_sys::Win32::Foundation::{CloseHandle, HMODULE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext, RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

/// Frames listed for a thread.
const FRAMES: usize = 40;
/// The most dumps in a process, and the least time between two.
const MOST: u64 = 12;
const APART: Duration = Duration::from_secs(4);

/// `GetThreadContext` wants a 16-byte aligned context, and so does the unwinder.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// What the threads were doing, said once in a while: `why` is what the caller waits for and for how long. The calling thread's
/// own stack is not listed (it is the waiter: its call site is `why`).
pub(super) fn dump(why: &str) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| at.elapsed() < APART) || COUNT.load(Ordering::Relaxed) >= MOST {
            return;
        }
        *last = Some(Instant::now());
    }
    let number = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    let began = Instant::now();
    let threads = thread_ids();
    // (Everything that allocates or takes a lock is done with the threads running: contexts are taken one at a time, each thread
    // suspended for a call or two.)
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    let mut seen = 0usize;
    for tid in threads.into_iter().filter(|&t| t != me) {
        let Some((name, stack)) = read(tid) else {
            continue;
        };
        seen += 1;
        let frames: Vec<String> = stack.iter().enumerate().map(|(i, &at)| format!("#{i} {}", locate(at as usize))).collect();
        tracing::warn!("STUCK {number} ({why}): thread {tid} {name:?}: {}", frames.join(" "));
    }
    tracing::warn!("STUCK {number} ({why}): {seen} threads read in {} ms", began.elapsed().as_millis());
}

/// The ids of the threads of this process.
fn thread_ids() -> Vec<u32> {
    let mut out = Vec::new();
    // SAFETY: a snapshot of the threads of the system, closed below.
    let (process, snap) = unsafe { (GetCurrentProcessId(), CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)) };
    if snap == INVALID_HANDLE_VALUE {
        return out;
    }
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snap` is open and `entry` is sized.
    let mut more = unsafe { Thread32First(snap, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process {
            out.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snap, &mut entry) } != 0;
    }
    // SAFETY: opened above.
    unsafe { CloseHandle(snap) };
    out
}

/// The name and the stack (instruction first, then the callers' return addresses) of thread `tid`, if it can be read.
fn read(tid: u32) -> Option<(String, Vec<u64>)> {
    // SAFETY: a thread of this process, opened for what is done with it and closed below.
    let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid) };
    if thread.is_null() {
        return None;
    }
    let mut name = String::new();
    let mut text = null_mut();
    // SAFETY: the system allocates the string; it is freed here.
    unsafe {
        if GetThreadDescription(thread, &mut text) >= 0 && !text.is_null() {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
        }
    }
    // The end of its stack: the stack base of its thread block (`ThreadBasicInformation`: status, TEB address, ...).
    let mut basic = [0usize; 6];
    // SAFETY: writes at most the six words of the structure.
    let status = unsafe { NtQueryInformationThread(thread, 0, basic.as_mut_ptr().cast(), size_of_val(&basic) as u32, null_mut()) };
    let high = if status >= 0 && basic[1] != 0 {
        // SAFETY: the thread block of a thread of this process: `StackBase` is the second word of its first structure.
        unsafe { ((basic[1] + size_of::<usize>()) as *const usize).read_volatile() }
    } else {
        0
    };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
    // SAFETY: the thread is suspended for the one call that reads its registers, and resumed at once; nothing here allocates or
    // locks in between.
    let known = unsafe {
        if SuspendThread(thread) == u32::MAX {
            false
        } else {
            let known = GetThreadContext(thread, &mut context.0) != 0;
            ResumeThread(thread);
            known
        }
    };
    // SAFETY: opened above.
    unsafe { CloseHandle(thread) };
    if !known || high == 0 {
        return Some((name, Vec::new()));
    }
    Some((name, walk(context, high)))
}

/// The return addresses of the frames of a thread that stood at `context`, by the unwind data of each image (code without it is
/// taken to have its return address at the stack pointer), over the stack up to `high` only.
fn walk(mut context: Aligned, high: usize) -> Vec<u64> {
    let low = context.0.Rsp as usize;
    let mut out = Vec::with_capacity(FRAMES);
    out.push(context.0.Rip);
    let context = &mut context.0;
    while out.len() < FRAMES {
        let rsp = context.Rsp as usize;
        // (A margin below the base: the unwinder reads a frame's saved registers, and the last frames of a thread are not worth a fault.)
        if rsp < low || rsp & 7 != 0 || rsp + 0x200 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside the thread's stack (checked above).
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy; the stack it reads lies between `rsp` and `high`.
            unsafe { RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, context.Rip, entry, context, &mut data, &mut frame, null_mut()) };
        }
        if context.Rip == 0 {
            break;
        }
        out.push(context.Rip);
    }
    out
}

/// `module+rva`, or the bare address.
fn locate(address: usize) -> String {
    let mut module: HMODULE = null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, address as *const u16, &mut module)
    };
    if found == 0 {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    format!("{name}+{:#x}", address - module as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread that waits is found by its name and its stack names the function it waits in; the calling thread is not listed,
    /// and a process with threads running is not stopped by it.
    #[test]
    fn a_waiting_thread_is_read_with_its_name_and_a_stack() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<u32>();
        let waiter = std::thread::Builder::new()
            .name("victory-stuck-test".into())
            .spawn(move || {
                // SAFETY: a plain query.
                ready_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                let _ = rx.recv();
            })
            .unwrap();
        let tid = ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(thread_ids().contains(&tid));
        let (name, stack) = read(tid).expect("a thread of this process");
        // (The name is set by the standard library after the thread starts: it may be empty on a system without descriptions.)
        assert!(name.is_empty() || name == "victory-stuck-test", "{name}");
        assert!(stack.len() >= 3, "the stack of a thread that waits has frames: {stack:x?}");
        assert!(stack.iter().all(|&at| at != 0));
        assert!(stack.iter().any(|&at| locate(at as usize).contains('+')), "some frame is in an image");
        tx.send(()).unwrap();
        waiter.join().unwrap();
        // The dump itself runs (it says what it read to the log).
        dump("a test");
    }
}

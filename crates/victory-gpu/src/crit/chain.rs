//! Who wakes whom in the title's job system (`VICTORY_CRIT`, kinds 10 to 15 of the event file).
//!
//! The present thread of the title stands in imports for 99 % of its own frame (CRIT2-M1: 68-76 ms a frame, 7-8 waits, all on
//! kernel objects from one call site, none of them ended by a fence of ours or a `SetEvent` through the import). That is the
//! title's job graph: what the thread waits for is another title thread's wake. To read the chain the trace needs, for every
//! title thread and not only the present thread:
//!
//! - its long waits (kind 10: the end, how long, on what, the code that called, the thread, its processor cycles then);
//! - its wakes of an object some thread waits on (kind 11: `SetEvent`, `ReleaseSemaphore`, `PulseEvent`, the address and
//!   condition-variable wakes, the Nt forms), the thread, its cycles and the code that called;
//! - the long calls it makes into our memory imports (kind 12), the time that is ours and not the title's;
//! - the numbering of the threads (kind 13: a number, the thread id) and, once, what each object that the present thread
//!   waits for is (a log line: its type, its counts, who created it).
//!
//! A reader (`crit-chain.py`, outside the repository) joins a wait of the present thread to the wake that ended it (the lag
//! between them is the wake's latency), the waker's wait before that wake (which it waited for in turn), and what the waker
//! did between: its processor cycles against the wall time, and the time in our calls.
//!
//! Off, every hook is one load. On, a wait costs a few atomics (the table of what is waited on) and, for a long one, a ring
//! slot and a call of `QueryThreadCycleTime`; a wake that nobody waits for costs the table's lookup.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::math::{self, pack_cycles};

/// Slots of the table of what is being waited on (a handle or an address by its bits).
const TABLE: usize = 1024;

static WHAT: [AtomicU64; TABLE] = [const { AtomicU64::new(0) }; TABLE];
static HOW_MANY: [AtomicU32; TABLE] = [const { AtomicU32::new(0) }; TABLE];

fn slot(what: usize) -> usize {
    // Handles are multiples of 4 and addresses of 4 or 8 or more: mix the bits above.
    let x = (what as u64 >> 2) ^ (what as u64 >> 12) ^ (what as u64 >> 22);
    (x as usize) % TABLE
}

/// A thread begins to wait on `what` (a handle or an address; 0: nothing to say).
pub(super) fn waiting(what: usize) {
    if what == 0 {
        return;
    }
    let s = slot(what);
    WHAT[s].store(what as u64, Relaxed);
    HOW_MANY[s].fetch_add(1, Relaxed);
}

/// It stopped.
pub(super) fn stopped(what: usize) {
    if what == 0 {
        return;
    }
    let s = slot(what);
    let _ = HOW_MANY[s].fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
}

/// Whether some thread is waiting on `what` now.
pub(super) fn is_waited(what: usize) -> bool {
    let s = slot(what);
    WHAT[s].load(Relaxed) == what as u64 && HOW_MANY[s].load(Relaxed) > 0
}

static NEXT: AtomicU32 = AtomicU32::new(1);

thread_local! {
    static INDEX: Cell<u32> = const { Cell::new(0) };
}

/// Whether the calling thread has a number (it is a title thread that waited in one of the title's imports).
pub(super) fn numbered() -> bool {
    INDEX.with(Cell::get) != 0
}

/// The number of the calling thread, from 1, in the order the threads are first seen (kind 13 says which thread it is).
pub(super) fn thread_index() -> u32 {
    let i = INDEX.with(Cell::get);
    if i != 0 {
        return i;
    }
    let i = NEXT.fetch_add(1, Relaxed).min(math::THREADS_MOST - 1);
    INDEX.with(|c| c.set(i));
    let tid = super::thread_id();
    super::EV.push(
        math::EV_THREAD,
        super::ticks(),
        super::title_frame(),
        [u64::from(i), tid, thread_start()],
    );
    i
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    fn NtQueryInformationThread(
        thread: *mut std::ffi::c_void,
        class: i32,
        buffer: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
    fn NtQueryObject(
        handle: *mut std::ffi::c_void,
        class: i32,
        buffer: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
    fn NtQuerySemaphore(
        handle: *mut std::ffi::c_void,
        class: i32,
        buffer: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
    fn NtQueryEvent(
        handle: *mut std::ffi::c_void,
        class: i32,
        buffer: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
}

/// Where the calling thread began (the Win32 start address; 0 when the system does not say).
fn thread_start() -> u64 {
    let mut at = 0usize;
    let mut got = 0u32;
    // SAFETY: the calling thread's pseudo handle, a pointer-sized out buffer. Class 9 is ThreadQuerySetWin32StartAddress.
    let status = unsafe {
        NtQueryInformationThread(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            9,
            (&raw mut at).cast(),
            size_of::<usize>() as u32,
            &mut got,
        )
    };
    if status >= 0 { at as u64 } else { 0 }
}

/// The calling thread's cycles, in the units of the packed fields.
fn cycles() -> u64 {
    super::thread_cycles()
}

/// A long wait of a title thread ended: its length (ticks), what and how it waited, the code that called.
pub(super) fn wait_ended(
    end: u64,
    took: u64,
    class: usize,
    what: usize,
    caller: u64,
    deeper: [u64; 2],
) {
    let us = super::ticks_to_us(took);
    let tidx = thread_index();
    let frame = super::title_frame();
    super::EV.push(
        math::EV_TWAIT,
        end,
        frame,
        [
            pack_cycles(us, tidx, cycles()),
            math::pt_wait_what(class, what),
            caller,
        ],
    );
    super::EV.push(
        math::EV_CALLERS,
        end,
        frame,
        [
            u64::from(tidx) | (math::EV_TWAIT << 16),
            deeper[0],
            deeper[1],
        ],
    );
}

/// A title thread wakes `what`: a moment, if a thread waits on it. `count` is what a semaphore got.
#[inline(never)]
pub(super) fn woke(what: usize, kind: u64, count: u64) {
    if what == 0 || !is_waited(what) {
        return;
    }
    let _keep = super::KeepError::new();
    let (first, deeper) = super::callers();
    let tidx = thread_index();
    let t = super::ticks();
    let frame = super::title_frame();
    super::EV.push(
        math::EV_TWAKE,
        t,
        frame,
        [
            what as u64,
            math::pack_wake(kind, count, tidx, cycles()),
            first,
        ],
    );
    super::EV.push(
        math::EV_CALLERS,
        t,
        frame,
        [
            u64::from(tidx) | (math::EV_TWAKE << 16),
            deeper[0],
            deeper[1],
        ],
    );
    super::own::snapshot(math::EV_TWAKE, t, frame, tidx);
}

/// A title thread was in one of our calls for `ns` (a memory import: `site` says which, `pages` how big).
pub(super) fn ours(site: u64, ns: u64, pages: u64) {
    let tidx = thread_index();
    super::EV.push(
        math::EV_OURS,
        super::ticks(),
        super::title_frame(),
        [pack_cycles(ns / 1000, tidx, cycles()), site, pages],
    );
}

/// What the title made: handle to (kind of object, the code that made it).
static MADE: Mutex<Option<HashMap<usize, (u8, u64, u32, u32)>>> = Mutex::new(None);

/// 0 event, 1 semaphore, 2 event of the extended call (flags told), 3 semaphore of the extended call.
pub(super) fn made(handle: usize, kind: u8, caller: u64, a: u32, b: u32) {
    if handle == 0 {
        return;
    }
    let mut m = MADE.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(HashMap::new)
        .insert(handle, (kind, caller, a, b));
}

/// The first time the present thread waits on an object (`handle`): says what it is, once.
pub(super) fn describe_once(handle: usize) {
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.contains(&handle) {
            return;
        }
        seen.push(handle);
    }
    let kind = type_name(handle);
    let detail = match kind.as_str() {
        "Semaphore" => {
            let mut info = [0i32; 2];
            let mut got = 0u32;
            // SAFETY: a valid out buffer for SEMAPHORE_BASIC_INFORMATION (current count, maximum count).
            let s = unsafe {
                NtQuerySemaphore(handle as *mut _, 0, info.as_mut_ptr().cast(), 8, &mut got)
            };
            if s >= 0 {
                format!(", count now {}, maximum {}", info[0], info[1])
            } else {
                String::new()
            }
        }
        "Event" => {
            let mut info = [0i32; 2];
            let mut got = 0u32;
            // SAFETY: a valid out buffer for EVENT_BASIC_INFORMATION (type: 0 notification, 1 synchronization; state).
            let s =
                unsafe { NtQueryEvent(handle as *mut _, 0, info.as_mut_ptr().cast(), 8, &mut got) };
            if s >= 0 {
                format!(
                    ", {} event, {} now",
                    if info[0] == 0 {
                        "manual-reset"
                    } else {
                        "auto-reset"
                    },
                    if info[1] != 0 { "set" } else { "not set" }
                )
            } else {
                String::new()
            }
        }
        _ => String::new(),
    };
    let made = MADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&handle).copied());
    let by = match made {
        Some((k, caller, a, b)) => {
            let name = [
                "CreateEventW",
                "CreateSemaphoreW",
                "CreateEventExW",
                "CreateSemaphoreExW",
            ][usize::from(k).min(3)];
            format!("made by {name}({a}, {b}) from title code {caller:#x}")
        }
        None => "not made through an import we saw (or made before the trace began)".into(),
    };
    tracing::info!(
        "title object {handle:#x} (the present thread waits on it; VICTORY_CRIT) is a {kind}{detail}; {by}"
    );
}

/// The type name of a kernel object (`Event`, `Semaphore`, `Mutant`, `Thread`, `Timer`...), or what went wrong.
fn type_name(handle: usize) -> String {
    let mut buf = [0u8; 256];
    let mut got = 0u32;
    // SAFETY: ObjectTypeInformation (2) into a buffer of 256 bytes: a UNICODE_STRING whose text follows.
    let s = unsafe {
        NtQueryObject(
            handle as *mut _,
            2,
            buf.as_mut_ptr().cast(),
            buf.len() as u32,
            &mut got,
        )
    };
    if s < 0 {
        return format!("object the system would not name ({s:#x})");
    }
    // UNICODE_STRING { Length: u16, MaximumLength: u16, (pad), Buffer: *u16 } on 64 bits.
    let len = usize::from(u16::from_le_bytes([buf[0], buf[1]])) / 2;
    let at = usize::from_le_bytes(buf[8..16].try_into().unwrap_or([0; 8]));
    if at == 0 || len == 0 || len > 64 {
        return "object".into();
    }
    // SAFETY: the kernel put `len` UTF-16 units there, inside the buffer.
    let units = unsafe { std::slice::from_raw_parts(at as *const u16, len) };
    String::from_utf16_lossy(units)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_says_who_is_waited_on_and_forgets_when_the_waits_end() {
        let h = 0x5a4usize;
        assert!(!is_waited(h));
        waiting(h);
        waiting(h);
        assert!(is_waited(h));
        stopped(h);
        assert!(is_waited(h), "one of two still waits");
        stopped(h);
        assert!(!is_waited(h));
        // A stop with nobody there does not wrap.
        stopped(h);
        assert!(!is_waited(h));
        // Nothing (0) is nothing.
        waiting(0);
        assert!(!is_waited(0));
    }

    #[test]
    fn threads_are_numbered_from_one_and_keep_their_number() {
        let a = std::thread::spawn(thread_index).join().unwrap();
        let b = std::thread::spawn(thread_index).join().unwrap();
        assert!(a >= 1 && b >= 1 && a != b);
        let mine = thread_index();
        assert_eq!(thread_index(), mine);
    }

    #[test]
    fn an_event_and_a_semaphore_are_named_by_the_system() {
        use windows_sys::Win32::System::Threading::{CreateEventW, CreateSemaphoreW};
        // SAFETY: plain objects made here and closed after.
        unsafe {
            let e = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            let s = CreateSemaphoreW(std::ptr::null(), 0, 3, std::ptr::null());
            assert_eq!(type_name(e as usize), "Event");
            assert_eq!(type_name(s as usize), "Semaphore");
            windows_sys::Win32::Foundation::CloseHandle(e);
            windows_sys::Win32::Foundation::CloseHandle(s);
        }
    }
}

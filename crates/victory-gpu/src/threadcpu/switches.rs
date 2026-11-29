//! Context switches of the process's threads: how often each thread was put on a processor, which is how often it
//! was woken from a wait (a wait that ends is one switch in) plus the times it was preempted and came back. The
//! census's processor time says what a group costs; this says how often it waits and wakes, which is what a pool
//! that parks and a title that spins and yields do, and the processor time alone does not (PROF1-P1: the sampler
//! put 69 % of the title's samples at a wait, while the title's kernel time was 15 % of its processor time).
//!
//! Read from the system's table of processes (`NtQuerySystemInformation(SystemProcessInformation)`: one call,
//! every thread of the machine, ~0.6 MB, a millisecond or two, once in five seconds with the census), where each
//! thread also says whether it is running, ready (wants a processor and has none) or waiting.

use std::sync::OnceLock;

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

pub(crate) type Query = unsafe extern "system" fn(u32, *mut u8, u32, *mut u32) -> i32;

pub(crate) fn query() -> Option<Query> {
    static CALL: OnceLock<Option<Query>> = OnceLock::new();
    *CALL.get_or_init(|| {
        // SAFETY: plain lookups in a module every process has; the function has the signature above.
        unsafe {
            let ntdll: HANDLE = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            if ntdll.is_null() {
                return None;
            }
            GetProcAddress(ntdll, c"NtQuerySystemInformation".as_ptr().cast())
                .map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, Query>(f))
        }
    })
}

pub(crate) const SYSTEM_PROCESS_INFORMATION: u32 = 5;
pub(crate) const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
/// The layout of `SYSTEM_PROCESS_INFORMATION` and `SYSTEM_THREAD_INFORMATION` on x64 (checked against a live call).
pub(crate) const PROCESS_THREADS: u32 = 4;
pub(crate) const PROCESS_PID: usize = 0x50;
pub(crate) const PROCESS_FIRST_THREAD: usize = 0x100;
pub(crate) const THREAD_SIZE: usize = 0x50;
pub(crate) const THREAD_ID: usize = 0x30;
pub(crate) const THREAD_SWITCHES: usize = 0x40;
pub(crate) const THREAD_STATE: usize = 0x44;
/// The most the buffer grows to (bytes): a machine with this many threads is not one the census reads.
pub(crate) const MOST_BYTES: usize = 64 << 20;

/// What the system says of a thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Thread {
    pub tid: u32,
    /// Times the thread was switched in, since it began (wraps).
    pub switches: u32,
    /// `KTHREAD_STATE`: 1 ready, 2 running, 3 standby, 5 waiting, 7 deferred ready.
    pub state: u32,
}

impl Thread {
    pub(crate) fn running(&self) -> bool {
        self.state == 2
    }

    /// Wants a processor and has none yet.
    pub(crate) fn ready(&self) -> bool {
        matches!(self.state, 1 | 3 | 7)
    }

    pub(crate) fn waiting(&self) -> bool {
        self.state == 5
    }
}

fn u32_at(buf: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(buf: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(buf.get(at..at + 8)?.try_into().ok()?))
}

/// The threads of process `pid` in a table the system filled in: none if it is not there or the table is cut short.
pub(crate) fn parse(buf: &[u8], pid: u32) -> Option<Vec<Thread>> {
    let mut at = 0usize;
    loop {
        let next = u32_at(buf, at)? as usize;
        if u64_at(buf, at + PROCESS_PID)? == u64::from(pid) {
            let count = u32_at(buf, at + PROCESS_THREADS as usize)? as usize;
            let mut threads = Vec::with_capacity(count);
            for i in 0..count {
                let t = at + PROCESS_FIRST_THREAD + i * THREAD_SIZE;
                threads.push(Thread {
                    tid: u64_at(buf, t + THREAD_ID)? as u32,
                    switches: u32_at(buf, t + THREAD_SWITCHES)?,
                    state: u32_at(buf, t + THREAD_STATE)?,
                });
            }
            return Some(threads);
        }
        if next == 0 {
            return None;
        }
        at += next;
    }
}

/// The buffer the table is read into, kept between calls.
#[derive(Default)]
pub(crate) struct Reader {
    buf: Vec<u8>,
}

impl Reader {
    /// The threads of this process as the system has them now, if it says.
    pub(crate) fn read(&mut self) -> Option<Vec<Thread>> {
        let call = query()?;
        if self.buf.len() < 1 << 20 {
            self.buf.resize(1 << 20, 0);
        }
        for _ in 0..6 {
            let mut needed = 0u32;
            // SAFETY: the buffer is as long as the length given; the call writes at most that and the length it needs.
            let status = unsafe {
                call(
                    SYSTEM_PROCESS_INFORMATION,
                    self.buf.as_mut_ptr(),
                    self.buf.len() as u32,
                    &mut needed,
                )
            };
            if status >= 0 {
                // SAFETY: a plain query.
                let pid = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() };
                return parse(&self.buf, pid);
            }
            if status != STATUS_INFO_LENGTH_MISMATCH {
                return None;
            }
            // (The table grows while it is read: some room over what it says.)
            let size = (needed as usize + (256 << 10)).max(self.buf.len() + (256 << 10));
            if size > MOST_BYTES {
                return None;
            }
            self.buf.resize(size, 0);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(buf: &mut [u8], at: usize, bytes: &[u8]) {
        buf[at..at + bytes.len()].copy_from_slice(bytes);
    }

    /// A table of two processes made by hand: the one asked for is found by its id, its threads are read at their
    /// offsets, and a table cut short or without the process says none.
    #[test]
    fn the_threads_of_the_process_are_read_at_their_offsets() {
        let first = PROCESS_FIRST_THREAD + 2 * THREAD_SIZE;
        let mut buf = vec![0u8; first + PROCESS_FIRST_THREAD + 3 * THREAD_SIZE];
        // Process 4242, two threads, then the next entry.
        put(&mut buf, 0, &(first as u32).to_le_bytes());
        put(&mut buf, PROCESS_THREADS as usize, &2u32.to_le_bytes());
        put(&mut buf, PROCESS_PID, &4242u64.to_le_bytes());
        for (i, (tid, sw, state)) in [(100u32, 7u32, 5u32), (101, 900, 2)]
            .into_iter()
            .enumerate()
        {
            let t = PROCESS_FIRST_THREAD + i * THREAD_SIZE;
            put(&mut buf, t + THREAD_ID, &u64::from(tid).to_le_bytes());
            put(&mut buf, t + THREAD_SWITCHES, &sw.to_le_bytes());
            put(&mut buf, t + THREAD_STATE, &state.to_le_bytes());
        }
        // Process 77, three threads, the last entry.
        put(
            &mut buf,
            first + PROCESS_THREADS as usize,
            &3u32.to_le_bytes(),
        );
        put(&mut buf, first + PROCESS_PID, &77u64.to_le_bytes());
        for i in 0..3usize {
            let t = first + PROCESS_FIRST_THREAD + i * THREAD_SIZE;
            put(&mut buf, t + THREAD_ID, &(200 + i as u64).to_le_bytes());
            put(&mut buf, t + THREAD_SWITCHES, &(i as u32 + 1).to_le_bytes());
            put(&mut buf, t + THREAD_STATE, &1u32.to_le_bytes());
        }
        let ours = parse(&buf, 4242).unwrap();
        assert_eq!(
            ours,
            vec![
                Thread {
                    tid: 100,
                    switches: 7,
                    state: 5
                },
                Thread {
                    tid: 101,
                    switches: 900,
                    state: 2
                }
            ]
        );
        assert!(ours[0].waiting() && !ours[0].running() && ours[1].running() && !ours[1].ready());
        let other = parse(&buf, 77).unwrap();
        assert_eq!(other.len(), 3);
        assert!(other.iter().all(Thread::ready));
        assert_eq!(parse(&buf, 5), None);
        assert_eq!(parse(&buf[..first + 8], 77), None);
        assert_eq!(parse(&[], 77), None);
    }

    /// The live table has this process, with its threads: the one that asks is running, and a thread that is woken
    /// again and again from a wait is switched in each time.
    #[test]
    fn the_live_table_counts_the_switches_of_a_thread_that_waits_and_wakes() {
        use std::sync::mpsc::channel;
        let (to_worker, worker_in) = channel::<()>();
        let (to_main, main_in) = channel::<u32>();
        let worker = std::thread::spawn(move || {
            // SAFETY: a plain query of this thread's own id.
            to_main
                .send(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
                .unwrap();
            while worker_in.recv().is_ok() {
                to_main.send(0).unwrap();
            }
        });
        let tid = main_in.recv().unwrap();
        let mut reader = Reader::default();
        let before = reader.read().expect("the process in the table");
        // SAFETY: a plain query of this thread's own id.
        let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        assert!(
            before.iter().any(|t| t.tid == me && t.running()),
            "{before:?}"
        );
        let then = before
            .iter()
            .find(|t| t.tid == tid)
            .expect("the worker")
            .switches;
        for _ in 0..200 {
            to_worker.send(()).unwrap();
            main_in.recv().unwrap();
        }
        let after = reader.read().unwrap();
        let now = after
            .iter()
            .find(|t| t.tid == tid)
            .expect("the worker")
            .switches;
        // Each message woke the worker from its wait (at least most of them: it may run on without one). The
        // counter of a virtual machine (the CI runners') does not follow the wakes (3 -> 4 in 200 on 4 of 5 runs, and
        // some report none), so there the test asks only that the counter never went backwards;
        // a real PC (no `CI` variable) must see at least half of the wakes.
        let counted = now.wrapping_sub(then);
        assert!(
            counted < 1 << 31,
            "the counter went backwards: {then} -> {now}"
        );
        if std::env::var_os("CI").is_none() {
            assert!(counted >= 100, "{then} -> {now}");
        } else if counted == 0 {
            eprintln!("this machine's switch counter did not move in 200 wakes ({then} -> {now}): no count to check");
        }
        drop(to_worker);
        worker.join().unwrap();
    }
}

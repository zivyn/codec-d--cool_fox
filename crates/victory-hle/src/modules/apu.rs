//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands. With
//! `VICTORY_APU_ASYNC=1` (live in an A/B) a thread of ours decodes them in
//! that order instead, and the title's call returns at once: a dequeue that
//! finds no result waits a few hundred microseconds for one, then says
//! pending, which a title polls for.
//!
//! `VICTORY_APU_FAST=1` (live in an A/B) is that thread without its cost to the title's thread: the command goes
//! into a ring (no allocation, no system call), the thread is woken once for a batch (or finds the batch at its
//! own tick) instead of at every command, and a dequeue that finds no result decodes the next command itself
//! unless the thread has one in hand, so it never says pending for a result that only has to be made. The
//! results stay in the order of the commands, and a command is decoded by one thread at a time.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, fence};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::audio::live::live_flag;
use super::audio::stats::COUNTERS;
use super::audio::voices;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod pitch;
mod ring;

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    options: u32,
    per_stream: u32,
    streams: usize,
    shared: Arc<Shared>,
    /// The thread of `VICTORY_APU_ASYNC` and `VICTORY_APU_FAST`, started by the first command queued to it.
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    started: AtomicBool,
}

/// What a title thread looks at: the results not yet dequeued and the counts.
struct State {
    /// Results not yet dequeued, per stream (commands queued and not dequeued).
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
}

/// What decodes: one decoder and one pitcher per stream. Held by whoever runs a command, one at a time.
struct Decoders {
    streams: Vec<Option<OpusDecoder>>,
    /// The pitch of each stream (`VICTORY_OPUS_PITCH`).
    pitchers: Vec<pitch::Pitcher>,
    /// What each stream hands to the title (`VICTORY_AUDIO_VOICES`).
    meters: Vec<Option<voices::Meter>>,
}

// SAFETY: only used under the mutex that holds it.
unsafe impl Send for Decoders {}

/// The result event, which any thread may set.
struct EventHandle(HANDLE);

// SAFETY: a plain event handle.
unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

/// A command as the title gave it, read when it was queued.
#[derive(Clone, Copy)]
enum Command {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

/// A command waiting for the thread (`VICTORY_APU_ASYNC`, `VICTORY_APU_FAST`).
#[derive(Clone, Copy)]
struct Job {
    id: CommandId,
    command: Command,
}

// SAFETY: the raw pointers of a process command are title addresses (its packet and its output in the connection's
// memory, which is freed only after the thread has been joined).
unsafe impl Send for Job {}

/// Where the commands of a connection are decoded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// In the title's call (the default): the result is there when the call returns.
    Inline,
    /// By the connection's thread, which is woken at every command (`VICTORY_APU_ASYNC`).
    Async,
    /// By the connection's thread, which is woken once for a batch or by its own tick, and by the title's thread
    /// for the result it asks for when the thread has not got to it (`VICTORY_APU_FAST`).
    Fast,
}

fn mode() -> Mode {
    if live_flag!("VICTORY_APU_FAST") {
        Mode::Fast
    } else if live_flag!("VICTORY_APU_ASYNC") {
        Mode::Async
    } else {
        Mode::Inline
    }
}

/// What `VICTORY_APU_FAST` wakes the thread for (read once).
struct Policy {
    /// The thread's rest between looks at its ring when nothing woke it (`VICTORY_APU_FAST_TICK_US`, 2000).
    tick: Duration,
    /// Commands in the ring that wake it (`VICTORY_APU_FAST_BATCH`, 16).
    batch: usize,
}

fn policy() -> &'static Policy {
    static POLICY: std::sync::OnceLock<Policy> = std::sync::OnceLock::new();
    POLICY.get_or_init(|| {
        let number = |name: &str, default: u64, least: u64, most: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
                .clamp(least, most)
        };
        Policy {
            tick: Duration::from_micros(number("VICTORY_APU_FAST_TICK_US", 2000, 50, 50_000)),
            batch: number("VICTORY_APU_FAST_BATCH", 16, 1, 4096) as usize,
        }
    })
}

/// The thread is running, resting until its next tick, or asleep until something wakes it.
const AWAKE: u8 = 0;
const RESTING: u8 = 1;
const ASLEEP: u8 = 2;

/// How long a title's thread waits for a result the connection's thread is making (`VICTORY_APU_FAST`).
const FAST_WAIT: Duration = Duration::from_millis(20);

/// What the connection did, for the line it says every 8192 commands.
#[derive(Default)]
struct Stats {
    enqueued: AtomicU64,
    /// Commands decoded by the connection's thread, and by the title's own (waiting for a result).
    by_thread: AtomicU64,
    by_title: AtomicU64,
    /// Syscall wakes of the thread at a command (a batch, or it was asleep), and by a title thread that waits.
    wakes: AtomicU64,
    kicks: AtomicU64,
    dequeues: AtomicU64,
    /// Dequeues that said pending, that waited, and the time they waited.
    pending: AtomicU64,
    waits: AtomicU64,
    wait_ns: AtomicU64,
    counts: AtomicU64,
}

impl Stats {
    /// Whether the line says anything: only a command run by the thread or by a waiting title thread (the switches
    /// `VICTORY_APU_ASYNC` and `VICTORY_APU_FAST`) has numbers to show; the inline path, which counts commands only, says nothing
    /// (REVIEW51 S3-1: an INFO line every 8192 commands with both off).
    fn worth_saying(&self) -> bool {
        self.by_thread.load(Relaxed) + self.by_title.load(Relaxed) != 0
    }
}

/// What the title's threads and the decoding thread both use.
struct Shared {
    state: Mutex<State>,
    decoders: Mutex<Decoders>,
    options: u32,
    event: EventHandle,
    /// Commands queued to the thread, in the order of the counts: pushed under `state`, taken under `exec`.
    ring: std::sync::OnceLock<ring::Ring<Job>>,
    /// Places the ring needs: every command the streams allow.
    ring_wanted: usize,
    /// Whoever decodes a command holds this while it does: one at a time, so the results keep the order of the
    /// commands, whether the connection's thread or a title's thread decodes.
    exec: Mutex<()>,
    thread: std::sync::OnceLock<std::thread::Thread>,
    /// [`AWAKE`], [`RESTING`] or [`ASLEEP`].
    sleep: AtomicU8,
    closed: AtomicBool,
    /// What a thread that waits for a completion waits on, and how many of them there are.
    gate: Mutex<()>,
    done: Condvar,
    waiters: AtomicU32,
    /// Commands finished (their results are in [`State`] by then).
    completed: AtomicU64,
    /// Commands queued to the thread and not finished yet; a result is in [`State`] before this goes down.
    in_flight: AtomicU32,
    stats: Stats,
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.shared.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long a dequeue that finds no result, with commands still being decoded, waits for one
/// (`VICTORY_APU_ASYNC_WAIT_US`, 300 by default; 0: not at all, the title polls).
fn wait_limit() -> Duration {
    static LIMIT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let us = std::env::var("VICTORY_APU_ASYNC_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(300);
        Duration::from_micros(us.min(20_000))
    })
}

/// The thread's priority: above the title's ordinary threads, as the XMA decoder's is (the hardware it stands
/// for is never starved), `VICTORY_APU_PRIORITY=normal|above|highest|critical` (highest).
#[cfg(windows)]
fn raise_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
        THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
    };
    let level = match std::env::var("VICTORY_APU_PRIORITY").as_deref() {
        Ok("normal") => THREAD_PRIORITY_NORMAL,
        Ok("above") => THREAD_PRIORITY_ABOVE_NORMAL,
        Ok("critical") => THREAD_PRIORITY_TIME_CRITICAL,
        _ => THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: the calling thread's own pseudo handle.
    let done = unsafe { SetThreadPriority(GetCurrentThread(), level) } != 0;
    tracing::info!(level, done, "audio decoder thread priority");
}

#[cfg(not(windows))]
fn raise_priority() {}

impl Shared {
    fn turn(&self) -> std::sync::MutexGuard<'_, ()> {
        self.exec.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The turn if nobody holds it.
    fn try_turn(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        match self.exec.try_lock() {
            Ok(turn) => Some(turn),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// Decodes what the thread still has in hand (before a command that is decoded in the title's thread: the
    /// results keep the order of the commands).
    fn drain(&self) {
        if self.in_flight.load(Acquire) == 0 {
            return;
        }
        let turn = self.turn();
        while self.run_one(&turn, true) {}
    }

    /// Decodes the first command of the ring, if there is one, and says so. The caller holds the turn.
    fn run_one(&self, _turn: &std::sync::MutexGuard<'_, ()>, by_title: bool) -> bool {
        let Some(ring) = self.ring.get() else {
            return false;
        };
        // SAFETY: the turn is held: no other consumer.
        let Some(job) = (unsafe { ring.pop() }) else {
            return false;
        };
        let result = {
            let mut decoders = self.decoders.lock().unwrap_or_else(|e| e.into_inner());
            execute(&mut decoders, self.options, job.id, &job.command)
        };
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .results
            .push_back(result);
        if job.id.options & SIGNAL != 0 && !self.event.0.is_null() {
            // SAFETY: our event, closed after the thread is joined.
            unsafe { SetEvent(self.event.0) };
        }
        self.completed.fetch_add(1, Release);
        self.in_flight.fetch_sub(1, Release);
        self.wake_waiters();
        if by_title {
            self.stats.by_title.fetch_add(1, Relaxed);
        } else {
            self.stats.by_thread.fetch_add(1, Relaxed);
        }
        true
    }

    /// Wakes the threads that wait for a completion (only a system call when there are any).
    fn wake_waiters(&self) {
        fence(SeqCst);
        if self.waiters.load(Relaxed) > 0 {
            drop(self.gate.lock().unwrap_or_else(|e| e.into_inner()));
            self.done.notify_all();
        }
    }

    /// Waits until a command has been finished since `seen` was read, the connection closes, or `left` is up.
    fn wait_for_completion(&self, seen: u64, left: Duration) {
        self.waiters.fetch_add(1, SeqCst);
        let gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        drop(self.done.wait_timeout_while(gate, left, |_| {
            self.completed.load(Acquire) == seen && !self.closed.load(Acquire)
        }));
        self.waiters.fetch_sub(1, Release);
    }

    fn unpark(&self, counter: &AtomicU64) {
        if let Some(thread) = self.thread.get() {
            counter.fetch_add(1, Relaxed);
            thread.unpark();
        }
    }

    /// After a command was queued: wakes the thread if it is time to. A thread that is running or resting till
    /// its tick is left alone until `pending` commands wait (`VICTORY_APU_FAST`: one wake for a batch), one that is
    /// asleep is woken for the first (the start of a burst).
    fn nudge(&self, mode: Mode, pending: usize) {
        fence(SeqCst);
        let wake = match self.sleep.load(SeqCst) {
            AWAKE => false,
            ASLEEP => true,
            _ => mode == Mode::Async || pending >= policy().batch,
        };
        if wake {
            self.rouse(&self.stats.wakes);
        }
    }

    /// A title's thread wants a result now: the thread should not be resting.
    fn kick(&self) {
        self.rouse(&self.stats.kicks);
    }

    /// Wakes the thread if it rests or sleeps; the one thread that finds it so does the system call, and the
    /// ones after it find it awake.
    fn rouse(&self, counter: &AtomicU64) {
        let seen = self.sleep.load(SeqCst);
        if seen != AWAKE
            && self
                .sleep
                .compare_exchange(seen, AWAKE, SeqCst, SeqCst)
                .is_ok()
        {
            self.unpark(counter);
        }
    }

    /// The thread's rest: until its tick, and after a while until it is woken.
    fn rest(&self, empty_looks: u32) {
        let asleep = empty_looks > 20;
        self.sleep
            .store(if asleep { ASLEEP } else { RESTING }, SeqCst);
        fence(SeqCst);
        let nothing = self.ring.get().is_none_or(|ring| ring.is_empty());
        if nothing && !self.closed.load(SeqCst) {
            std::thread::park_timeout(if asleep {
                Duration::from_secs(1)
            } else {
                policy().tick
            });
        }
        self.sleep.store(AWAKE, SeqCst);
    }

    /// The decoding thread: the commands in the order they were queued.
    fn work(self: Arc<Self>) {
        raise_priority();
        let mut empty_looks = 0u32;
        loop {
            if self.closed.load(Acquire) {
                return;
            }
            let ran = {
                let turn = self.turn();
                self.run_one(&turn, false)
            };
            if ran {
                empty_looks = 0;
                continue;
            }
            empty_looks = empty_looks.saturating_add(1);
            self.rest(empty_looks);
        }
    }

    /// Decodes the next command in this thread if the connection's thread is not doing one; `None` when it is,
    /// `Some(false)` when there is none to decode.
    fn help(&self) -> Option<bool> {
        let turn = self.try_turn()?;
        let _own = victory_gpu::syncshim::own_scope(victory_gpu::syncshim::OWN_AUDIO);
        Some(self.run_one(&turn, true))
    }

    /// The line the connection says every 8192 commands.
    fn say(&self) {
        let s = &self.stats;
        if !s.worth_saying() {
            return;
        }
        tracing::info!(
            enqueued = s.enqueued.load(Relaxed),
            by_thread = s.by_thread.load(Relaxed),
            by_title_thread = s.by_title.load(Relaxed),
            wakes = s.wakes.load(Relaxed),
            kicks = s.kicks.load(Relaxed),
            dequeues = s.dequeues.load(Relaxed),
            dequeues_pending = s.pending.load(Relaxed),
            dequeues_that_waited = s.waits.load(Relaxed),
            waited_ms = s.wait_ns.load(Relaxed) / 1_000_000,
            result_counts = s.counts.load(Relaxed),
            "audio decoder: commands (VICTORY_APU_ASYNC, VICTORY_APU_FAST)"
        );
    }
}

impl Connection {
    /// Starts the decoding thread if it is not running; false if it cannot be.
    fn ensure_worker(&self) -> bool {
        if self.started.load(Acquire) {
            return true;
        }
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if worker.is_some() {
            return true;
        }
        let shared = Arc::clone(&self.shared);
        shared
            .ring
            .get_or_init(|| ring::Ring::new(shared.ring_wanted));
        let thread_shared = Arc::clone(&shared);
        match std::thread::Builder::new()
            .name("victory-apu".into())
            .spawn(move || thread_shared.work())
        {
            Ok(handle) => {
                let _ = shared.thread.set(handle.thread().clone());
                *worker = Some(handle);
                self.started.store(true, Release);
                true
            }
            Err(_) => false,
        }
    }
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        options: input.options,
        per_stream: input.commands_per_stream,
        streams,
        shared: Arc::new(Shared {
            state: Mutex::new(State {
                queued: vec![0; streams],
                results: VecDeque::new(),
                commands: 0,
                dequeued: 0,
            }),
            decoders: Mutex::new(Decoders {
                streams: (0..streams).map(|_| None).collect(),
                pitchers: (0..streams).map(|_| pitch::Pitcher::new(1, 1.0)).collect(),
                meters: (0..streams).map(|_| None).collect(),
            }),
            options: input.options,
            event: EventHandle(event),
            ring: std::sync::OnceLock::new(),
            ring_wanted: streams * input.commands_per_stream as usize,
            exec: Mutex::new(()),
            thread: std::sync::OnceLock::new(),
            sleep: AtomicU8::new(AWAKE),
            closed: AtomicBool::new(false),
            gate: Mutex::new(()),
            done: Condvar::new(),
            waiters: AtomicU32::new(0),
            completed: AtomicU64::new(0),
            in_flight: AtomicU32::new(0),
            stats: Stats::default(),
        }),
        worker: Mutex::new(None),
        started: AtomicBool::new(false),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    // The decoding thread writes into the connection's memory: it is gone before that is freed.
    connection.shared.closed.store(true, SeqCst);
    drop(
        connection
            .shared
            .gate
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    connection.shared.done.notify_all();
    if let Some(thread) = connection.shared.thread.get() {
        thread.unpark();
    }
    let worker = connection
        .worker
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(worker) = worker {
        let _ = worker.join();
    }
    if connection.shared.stats.enqueued.load(Relaxed) != 0 {
        connection.shared.say();
    }
    if !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

/// What the command `id` of the title is, read from its memory.
fn parse(command: *const CommandId, kind: u32) -> Option<Command> {
    Some(match kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            let (channels, start_pitch) = (activate.channels, activate.start_pitch);
            Command::Activate {
                channels,
                start_pitch,
            }
        }
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset,
        NOTIFY => Command::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return None,
    })
}

/// Runs one command on the decoders and makes its result.
fn execute(decoders: &mut Decoders, options: u32, id: CommandId, command: &Command) -> ApuResult {
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let stream = id.stream as usize;
    let decoder = &mut decoders.streams[stream];
    match command {
        Command::Activate {
            channels,
            start_pitch,
        } => {
            let (channels, start_pitch) = (*channels, *start_pitch);
            tracing::debug!(stream, channels, "Opus stream activated");
            static ACTIVATED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if ACTIVATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                tracing::info!(start_pitch, "audio decoder: the start pitch of a stream");
            }
            result.error = if decoder.is_some() {
                ALREADY_ACTIVE
            } else if !(1..=2).contains(&channels) {
                E_INVALIDARG
            } else {
                match OpusDecoder::new(48_000, channels as usize) {
                    Ok(d) => {
                        *decoder = Some(d);
                        decoders.pitchers[stream] =
                            pitch::Pitcher::new(channels as usize, start_pitch);
                        decoders.meters[stream] = voices::configured().map(|_| {
                            voices::Meter::new(
                                voices::Kind::Opus,
                                stream as u32,
                                channels as usize,
                                48_000,
                                std::time::Instant::now(),
                            )
                        });
                        S_OK
                    }
                    Err(_) => E_INVALIDARG,
                }
            };
        }
        Command::Deactivate => {
            *decoder = None;
            decoders.meters[stream] = None;
        }
        Command::Reset => {
            if let Some(d) = decoder {
                let _ = d.reset_state();
            }
            decoders.pitchers[stream].reset();
        }
        Command::Notify => {}
        Command::Process(command) => {
            // With `VICTORY_OPUS_PITCH` (live in an A/B) the packet is resampled to
            // the pitch the title asks for; without, the pitch is not applied.
            let pitcher = live_flag!("VICTORY_OPUS_PITCH").then(|| &mut decoders.pitchers[stream]);
            let meter = decoders.meters[stream].as_mut();
            match decoder {
                Some(d) => process(d, options, command, &mut result, pitcher, meter),
                None => result.error = INVALID_STREAM,
            }
        }
    }
    if let (Some(meter), Some(window)) = (&mut decoders.meters[stream], voices::configured()) {
        meter.check(std::time::Instant::now(), window);
    }
    result
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    let _own = victory_gpu::syncshim::own_scope(victory_gpu::syncshim::OWN_AUDIO);
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let connection = unsafe { &*handle };
    // Decoded by a thread of ours, and not in the one that queues it (`VICTORY_APU_ASYNC`, `VICTORY_APU_FAST`;
    // live in an A/B): the console decodes on its own hardware, and a title polls for the results.
    enqueue(connection, command, total, mode())
}

fn enqueue(
    connection: &Connection,
    command: *const CommandId,
    total: *mut u32,
    mode: Mode,
) -> HRESULT {
    // SAFETY: every command starts with an id.
    let id = unsafe { command.read_unaligned() };
    let shared = &*connection.shared;
    let stream = id.stream as usize;
    let ring = if mode != Mode::Inline && connection.ensure_worker() {
        shared.ring.get()
    } else {
        None
    };
    loop {
        if ring.is_none() {
            // What the thread still has in hand comes first.
            shared.drain();
        }
        let mut state = lock(connection);
        if stream >= connection.streams {
            return INVALID_STREAM;
        }
        if state.queued[stream] >= connection.per_stream {
            return QUEUE_FULL;
        }
        let Some(parsed) = parse(command, id.kind) else {
            return INVALID_COMMAND;
        };
        if ring.is_none() && shared.in_flight.load(Acquire) != 0 {
            // (The mode changed while this was queued: again, after the thread is done.)
            drop(state);
            continue;
        }
        let queued_to_thread = ring.map(|ring| {
            // Queued under the state's lock: the order of the results is the order of the counts.
            shared.in_flight.fetch_add(1, Release);
            // SAFETY: the state's lock is held: no other producer.
            let pushed = unsafe {
                ring.push(Job {
                    id,
                    command: parsed,
                })
            };
            (pushed.is_ok(), ring.len())
        });
        if let Some((pushed, pending)) = queued_to_thread {
            if !pushed {
                // (Not possible: the ring holds every command the streams allow.)
                shared.in_flight.fetch_sub(1, Release);
                return QUEUE_FULL;
            }
            state.queued[stream] += 1;
            state.commands = state.commands.wrapping_add(1);
            if !total.is_null() {
                // SAFETY: optional out parameter.
                unsafe { total.write(state.commands) };
            }
            drop(state);
            shared.nudge(mode, pending);
            note_enqueue(shared);
            return S_OK;
        }
        state.queued[stream] += 1;
        state.commands = state.commands.wrapping_add(1);
        if !total.is_null() {
            // SAFETY: optional out parameter.
            unsafe { total.write(state.commands) };
        }
        let result = {
            let mut decoders = shared.decoders.lock().unwrap_or_else(|e| e.into_inner());
            execute(&mut decoders, connection.options, id, &parsed)
        };
        state.results.push_back(result);
        drop(state);
        if id.options & SIGNAL != 0 && !connection.event.is_null() {
            // SAFETY: our event.
            unsafe { SetEvent(connection.event) };
        }
        note_enqueue(shared);
        return S_OK;
    }
}

fn note_enqueue(shared: &Shared) {
    if shared
        .stats
        .enqueued
        .fetch_add(1, Relaxed)
        .wrapping_add(1)
        .is_multiple_of(8192)
    {
        shared.say();
    }
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
    pitcher: Option<&mut pitch::Pitcher>,
    meter: Option<&mut voices::Meter>,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let output = command.output;
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let applied = pitcher.is_some();
    // A packet's room is 46 KB of floats: the thread's own, kept for the
    // next, not made and zeroed for each (`VICTORY_STREAM_REUSE=0`: as
    // before).
    with_pcm(MAX_FRAMES * channels, |pcm| {
        decode_packet(
            decoder, packet, options, command, result, pcm, pitcher, meter,
        )
    });
    // The pitch (the console's rate conversion) is counted, and without
    // `VICTORY_OPUS_PITCH` (not applied) the first few are logged, to see
    // whether a title uses it.
    // The title's unity is a target of 48000.0 (Hz) or 1.0: only a target
    // that is neither is a pitch (this counted every packet before).
    let (ramp, target) = (command.pitch_ramp, command.target_pitch);
    let pitched = !pitch::is_unity(target);
    COUNTERS.opus_packet(result.error != S_OK, pitched);
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if pitched && !applied && LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::info!(ramp, target, "audio decoder: a pitch that is not applied");
    }
}

thread_local! {
    static PCM: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` on `len` floats: the thread's kept ones, or new zeros.
fn with_pcm<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    static REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let reuse =
        *REUSE.get_or_init(|| std::env::var_os("VICTORY_STREAM_REUSE").is_none_or(|v| v != "0"));
    if !reuse {
        return f(&mut vec![0f32; len]);
    }
    let mut kept = PCM.with_borrow_mut(std::mem::take);
    // Only ever longer: a mono packet after a stereo one does not zero the floats again (what a packet leaves
    // past its own length is never read).
    if kept.len() < len {
        kept.resize(len, 0.0);
    }
    let out = f(&mut kept[..len]);
    PCM.with_borrow_mut(|slot| *slot = kept);
    out
}

#[allow(clippy::too_many_arguments)]
fn decode_packet(
    decoder: &mut OpusDecoder,
    packet: &[u8],
    options: u32,
    command: &Process,
    result: &mut ApuResult,
    pcm: &mut [f32],
    pitcher: Option<&mut pitch::Pitcher>,
    meter: Option<&mut voices::Meter>,
) {
    let channels = decoder.channels();
    let (output, output_length) = (command.output, command.output_length);
    let decoded = match decoder.decode(packet, MAX_FRAMES, pcm) {
        Ok(n) => n,
        Err(_) => {
            result.error = BAD_PACKET;
            return;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let room = output_length as usize / (4 * channels);
    let (target, ramp) = (command.target_pitch, command.pitch_ramp);
    // The packet's frames, resampled when the title's pitch is not 1.
    let resampled;
    let mut pitcher = pitcher;
    if let Some(p) = pitcher.as_deref_mut() {
        p.observe(target);
    }
    let (frames, kept) = match pitcher {
        Some(p) if p.needed(target, ramp) => {
            let all = &pcm[first * channels..decoded * channels];
            let limit = (command.frame_count as usize).min(room);
            resampled = p.process(all, target, ramp, limit);
            result.pitch = p.echoed();
            (resampled.len() / channels, &resampled[..])
        }
        other => {
            if let Some(p) = other {
                // At pitch 1 the packet goes through as it is; the stream's
                // state is kept up to date for a later change.
                p.pass(&pcm[first * channels..decoded * channels]);
                result.pitch = p.echoed();
            }
            let frames = (decoded - first)
                .min(command.frame_count as usize)
                .min(room);
            (frames, &pcm[first * channels..(first + frames) * channels])
        }
    };
    if let Some(meter) = meter {
        meter.push_f32(kept);
    }
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    dequeue(unsafe { &*handle }, out)
}

fn dequeue(connection: &Connection, out: *mut ApuResult) -> HRESULT {
    dequeue_with(connection, out, live_flag!("VICTORY_APU_FAST"))
}

/// With `help` (`VICTORY_APU_FAST`) a dequeue that finds no result while commands wait decodes the next in its
/// own thread unless the connection's thread has one in hand (then it waits for that one): it never says pending
/// for a result that only needs deciding, as the inline mode never does. Without, it waits `wait_limit()` for the
/// connection's thread and then says pending.
fn dequeue_with(connection: &Connection, out: *mut ApuResult, help: bool) -> HRESULT {
    let shared = &*connection.shared;
    shared.stats.dequeues.fetch_add(1, Relaxed);
    let limit = if help { FAST_WAIT } else { wait_limit() };
    let began = std::time::Instant::now();
    let mut waited = false;
    loop {
        // Looked at before the results: what completes after it is a change this waits for.
        let seen = (shared.in_flight.load(Acquire) > 0).then(|| shared.completed.load(Acquire));
        {
            let mut state = lock(connection);
            if let Some(result) = state.results.pop_front() {
                let stream = result.id.stream as usize;
                state.queued[stream] -= 1;
                state.dequeued = state.dequeued.wrapping_add(1);
                drop(state);
                if waited {
                    shared
                        .stats
                        .wait_ns
                        .fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                }
                // SAFETY: the title passes room for one result.
                unsafe { out.write_unaligned(result) };
                return S_OK;
            }
        }
        // Commands are being decoded: the one asked for may be done in a moment.
        let Some(seen) = seen else {
            shared.stats.pending.fetch_add(1, Relaxed);
            return PENDING_RESULTS;
        };
        if help && shared.help() == Some(true) {
            continue;
        }
        let Some(left) = limit.checked_sub(began.elapsed()).filter(|d| !d.is_zero()) else {
            shared.stats.pending.fetch_add(1, Relaxed);
            if waited {
                shared
                    .stats
                    .wait_ns
                    .fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
            }
            return PENDING_RESULTS;
        };
        if !waited {
            waited = true;
            shared.stats.waits.fetch_add(1, Relaxed);
        }
        shared.kick();
        shared.wait_for_completion(seen, left);
    }
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let connection = unsafe { &*handle };
    let shared = &*connection.shared;
    shared.stats.counts.fetch_add(1, Relaxed);
    if shared.in_flight.load(Acquire) > 0 && live_flag!("VICTORY_APU_FAST") {
        // A title that waits for a count: the first result is made now if the thread has not got to it.
        if lock(connection).results.is_empty() && shared.help() != Some(true) {
            shared.kick();
        }
    }
    let state = lock(connection);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_inline_path_has_no_line_to_say() {
        // Commands counted and none run by the thread or by a waiting title thread: nothing to say.
        let stats = Stats::default();
        stats.enqueued.fetch_add(8192, Relaxed);
        assert!(!stats.worth_saying());
        stats.by_title.fetch_add(1, Relaxed);
        assert!(stats.worth_saying());
        let stats = Stats::default();
        stats.by_thread.fetch_add(1, Relaxed);
        assert!(stats.worth_saying());
    }

    #[test]
    fn the_kept_float_room_is_the_size_asked_each_time() {
        for len in [MAX_FRAMES, MAX_FRAMES * 2, 960, MAX_FRAMES] {
            let seen = with_pcm(len, |pcm| (pcm.len(), pcm.iter().all(|s| s.is_finite())));
            assert_eq!(seen, (len, true));
            with_pcm(len, |pcm| pcm.fill(0.5));
        }
    }
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn a_meter_counts_the_floats_a_stream_hands_to_the_title() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        let mut decoder = OpusDecoder::new(48_000, 2).unwrap();
        let mut out = vec![0u8; 960 * 2 * 4];
        let command = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: packet.as_ptr(),
            output_length: out.len() as u32,
            output: out.as_mut_ptr(),
        };
        let mut result = ApuResult {
            id: id(PROCESS, 0),
            state: 0,
            state_data: 0,
            usec: 0,
            error: S_OK,
            frames: 0,
            output_length: 0,
            output: std::ptr::null_mut(),
            pitch: 1.0,
            input_length: 0,
            input: std::ptr::null(),
        };
        let mut meter =
            voices::Meter::new(voices::Kind::Opus, 0, 2, 48_000, std::time::Instant::now());
        process(
            &mut decoder,
            0,
            &command,
            &mut result,
            None,
            Some(&mut meter),
        );
        let error = result.error;
        assert_eq!(error, S_OK);
        let report = meter.take(std::time::Instant::now());
        // Every float the title gets was counted, and a tone is no problem.
        assert_eq!(report.samples, 960 * 2);
        assert!(report.peak > 0.3 && report.peak < 0.7, "{report:?}");
        assert_eq!(report.problem(), None, "{report:?}");
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let decoded = unsafe { res.assume_init() };
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// A connection of 4 streams and 8 commands each, and its memory.
    fn connect(options: u32) -> (*mut Connection, *mut u8, HANDLE) {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 4,
            commands_per_stream: 8,
            memory: 0x10_0000,
            frames_per_output: 0,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output.memory.cast(), output.result_event)
    }

    fn packet_of(hz: f32) -> Vec<u8> {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * hz * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        packet[..n].to_vec()
    }

    fn activate_of(id: CommandId) -> Activate {
        Activate {
            id,
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        }
    }

    fn process_of(
        id: CommandId,
        packet_at: *const u8,
        packet_len: usize,
        output: *mut u8,
    ) -> Process {
        Process {
            id,
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: packet_len as u32,
            input: packet_at,
            output_length: 960 * 8,
            output,
        }
    }

    /// The next result, asked for again until it comes (five seconds at most).
    fn polled(handle: *mut Connection) -> ApuResult {
        polled_with(handle, false)
    }

    /// The same, the dequeue deciding what waits for the thread (`help`) or not.
    fn polled_with(handle: *mut Connection, help: bool) -> ApuResult {
        let began = std::time::Instant::now();
        loop {
            let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
            // SAFETY: a live connection.
            if dequeue_with(unsafe { &*handle }, result.as_mut_ptr(), help) == S_OK {
                // SAFETY: written by `dequeue`.
                return unsafe { result.assume_init() };
            }
            assert!(began.elapsed().as_secs() < 5, "no result in five seconds");
            std::thread::yield_now();
        }
    }

    /// What a stream of a connection did with `packets`, one command each: the results (kind, sequence, error,
    /// frames) and the bytes written, the commands queued the way `mode` says.
    fn run(mode: Mode, packets: &[Vec<u8>]) -> (Vec<(u32, u32, i32, u32)>, Vec<u8>) {
        let (handle, base, _) = connect(0);
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let activate = activate_of(CommandId {
            sequence: 0,
            ..id(ACTIVATE, 1)
        });
        let mut total = 0;
        assert_eq!(
            enqueue(connection, (&raw const activate).cast(), &mut total, mode),
            S_OK
        );
        assert_eq!(total, 1);
        for (i, packet) in packets.iter().enumerate() {
            let at = 0x1000 * i;
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base.add(at), packet.len()) };
            let process = process_of(
                CommandId {
                    sequence: 1 + i as u32,
                    ..id(PROCESS, 1)
                },
                base.wrapping_add(at),
                packet.len(),
                base.wrapping_add(0x20000 + 0x2000 * i),
            );
            assert_eq!(
                enqueue(connection, (&raw const process).cast(), &mut total, mode),
                S_OK
            );
            assert_eq!(
                total,
                2 + i as u32,
                "the count is the order of the commands"
            );
        }
        let mut results = Vec::new();
        for _ in 0..=packets.len() {
            let r = polled_with(handle, mode == Mode::Fast);
            let (kind, sequence, error, frames) = (r.id.kind, r.id.sequence, r.error, r.frames);
            results.push((kind, sequence, error, frames));
        }
        let mut bytes = Vec::new();
        for i in 0..packets.len() {
            // SAFETY: the decoder wrote 960 stereo frames there.
            bytes.extend_from_slice(unsafe {
                std::slice::from_raw_parts(base.add(0x20000 + 0x2000 * i), 960 * 8)
            });
        }
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
        assert_eq!(XApuDisconnect(handle), S_OK);
        (results, bytes)
    }

    #[test]
    fn a_thread_decodes_in_the_order_of_the_commands_to_the_bytes_the_title_thread_makes() {
        let packets: Vec<Vec<u8>> = [220.0, 440.0, 880.0, 330.0, 550.0]
            .into_iter()
            .map(packet_of)
            .collect();
        let inline = run(Mode::Inline, &packets);
        let aside = run(Mode::Async, &packets);
        let fast = run(Mode::Fast, &packets);
        assert_eq!(
            fast, aside,
            "the fast mode: the results and the bytes of the other modes"
        );
        assert_eq!(
            aside.0, inline.0,
            "the results, in the order of the commands"
        );
        assert_eq!(aside.0.len(), 6);
        assert_eq!(aside.0[0], (ACTIVATE, 0, S_OK, 0));
        for (i, r) in aside.0[1..].iter().enumerate() {
            assert_eq!(*r, (PROCESS, 1 + i as u32, S_OK, 960));
        }
        assert!(aside.1 == inline.1, "the same PCM, byte for byte");
        assert!(aside.1.iter().any(|&b| b != 0), "something was decoded");
    }

    #[test]
    fn the_result_event_is_set_by_the_thread_when_a_result_is_ready() {
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        let (handle, _, event) = connect(RESULT_EVENT);
        assert!(!event.is_null());
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let activate = activate_of(CommandId {
            options: SIGNAL,
            ..id(ACTIVATE, 0)
        });
        assert_eq!(
            enqueue(
                connection,
                (&raw const activate).cast(),
                std::ptr::null_mut(),
                Mode::Async
            ),
            S_OK
        );
        // SAFETY: our event.
        assert_eq!(unsafe { WaitForSingleObject(event, 5000) }, 0, "signalled");
        let first = polled(handle);
        let (kind, error) = (first.id.kind, first.error);
        assert_eq!((kind, error), (ACTIVATE, S_OK));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn a_connection_closed_with_commands_in_the_air_stops_its_thread_first() {
        let packet = packet_of(440.0);
        for _ in 0..20 {
            let (handle, base, _) = connect(0);
            // SAFETY: just made.
            let connection = unsafe { &*handle };
            let activate = activate_of(id(ACTIVATE, 2));
            assert_eq!(
                enqueue(
                    connection,
                    (&raw const activate).cast(),
                    std::ptr::null_mut(),
                    Mode::Async
                ),
                S_OK
            );
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, packet.len()) };
            // Eight are allowed for a stream: the activation and seven packets.
            for i in 0..7 {
                let process = process_of(
                    id(PROCESS, 2),
                    base,
                    packet.len(),
                    base.wrapping_add(0x20000 + 0x2000 * i),
                );
                assert_eq!(
                    enqueue(
                        connection,
                        (&raw const process).cast(),
                        std::ptr::null_mut(),
                        Mode::Async
                    ),
                    S_OK
                );
            }
            let process = process_of(
                id(PROCESS, 2),
                base,
                packet.len(),
                base.wrapping_add(0x20000),
            );
            assert_eq!(
                enqueue(
                    connection,
                    (&raw const process).cast(),
                    std::ptr::null_mut(),
                    Mode::Async
                ),
                QUEUE_FULL,
                "refused whatever the thread has done by now"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn a_command_decoded_in_the_title_thread_waits_for_those_the_thread_has() {
        for threaded in [Mode::Async, Mode::Fast] {
            a_command_decoded_in_the_title_thread_waits(threaded);
        }
    }

    fn a_command_decoded_in_the_title_thread_waits(threaded: Mode) {
        let packets = [packet_of(300.0), packet_of(600.0)];
        let (handle, base, _) = connect(0);
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let activate = activate_of(id(ACTIVATE, 3));
        assert_eq!(
            enqueue(
                connection,
                (&raw const activate).cast(),
                std::ptr::null_mut(),
                threaded
            ),
            S_OK
        );
        for (i, packet) in packets.iter().enumerate() {
            // SAFETY: inside the connection memory.
            unsafe {
                std::ptr::copy_nonoverlapping(packet.as_ptr(), base.add(0x1000 * i), packet.len())
            };
            let process = process_of(
                CommandId {
                    sequence: 10 + i as u32,
                    ..id(PROCESS, 3)
                },
                base.wrapping_add(0x1000 * i),
                packet.len(),
                base.wrapping_add(0x20000 + 0x2000 * i),
            );
            // The first by the thread, the second (the switch off by then) by this one.
            assert_eq!(
                enqueue(
                    connection,
                    (&raw const process).cast(),
                    std::ptr::null_mut(),
                    if i == 0 { threaded } else { Mode::Inline }
                ),
                S_OK
            );
        }
        let sequences: Vec<u32> = (0..3).map(|_| polled(handle).id.sequence).collect();
        assert_eq!(sequences, [7, 10, 11]);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// Waits until `n` commands have been counted as decoded (the thread counts after it has put the result out),
    /// and says that no more than `n` were, nor any left in flight.
    fn settled(shared: &Shared, n: u64) {
        let began = std::time::Instant::now();
        while shared.stats.by_thread.load(Relaxed) + shared.stats.by_title.load(Relaxed) < n {
            assert!(
                began.elapsed().as_secs() < 10,
                "the count never came to {n}"
            );
            std::thread::yield_now();
        }
        assert_eq!(
            shared.stats.by_thread.load(Relaxed) + shared.stats.by_title.load(Relaxed),
            n,
            "each command decoded once"
        );
        assert_eq!(shared.in_flight.load(Relaxed), 0);
    }

    /// A command that decodes nothing: the queue's own cost.
    fn notify_of(stream: u32, sequence: u32, context: u64) -> CommandId {
        CommandId {
            kind: NOTIFY,
            stream,
            sequence,
            options: 0,
            context,
        }
    }

    #[test]
    fn the_thread_is_woken_once_for_a_batch_and_no_command_is_lost() {
        let (handle, _, _) = connect(0);
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let batch = policy().batch;
        // Four streams of eight commands: 32 commands in the air at most.
        for i in 0..32u32 {
            let command = notify_of(i % 4, i, 0);
            assert_eq!(
                enqueue(
                    connection,
                    (&raw const command).cast(),
                    std::ptr::null_mut(),
                    Mode::Fast
                ),
                S_OK
            );
        }
        let wakes = connection.shared.stats.wakes.load(Relaxed);
        assert!(
            wakes <= (32 / batch) as u64,
            "{wakes} wakes for 32 commands in batches of {batch}"
        );
        // What was not woken for is found at the thread's tick: all of them come, in the order they were queued.
        let sequences: Vec<u32> = (0..32).map(|_| polled(handle).id.sequence).collect();
        assert_eq!(sequences, (0..32).collect::<Vec<u32>>());
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
        settled(&connection.shared, 32);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// A connection whose thread never runs (the ring is made and the thread said started), so that only the
    /// title's threads decode.
    fn without_thread() -> (*mut Connection, *mut u8) {
        let (handle, base, _) = connect(0);
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let shared = &connection.shared;
        shared
            .ring
            .get_or_init(|| ring::Ring::new(shared.ring_wanted));
        connection.started.store(true, Release);
        (handle, base)
    }

    #[test]
    fn a_dequeue_decodes_the_command_it_waits_for_when_the_thread_does_not() {
        let (handle, base) = without_thread();
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let packet = packet_of(500.0);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, packet.len()) };
        let activate = activate_of(CommandId {
            sequence: 1,
            ..id(ACTIVATE, 2)
        });
        let process = process_of(
            CommandId {
                sequence: 2,
                ..id(PROCESS, 2)
            },
            base,
            packet.len(),
            base.wrapping_add(0x20000),
        );
        for command in [
            (&raw const activate).cast::<CommandId>(),
            (&raw const process).cast(),
        ] {
            assert_eq!(
                enqueue(connection, command, std::ptr::null_mut(), Mode::Fast),
                S_OK
            );
        }
        let shared = &connection.shared;
        assert_eq!(shared.in_flight.load(Relaxed), 2);
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        // Without the help the title polls: nothing decodes, the answer is pending.
        assert_eq!(
            dequeue_with(connection, result.as_mut_ptr(), false),
            PENDING_RESULTS
        );
        assert_eq!(shared.stats.by_title.load(Relaxed), 0);
        // With it the title's thread decodes the next command, and only that one.
        assert_eq!(dequeue_with(connection, result.as_mut_ptr(), true), S_OK);
        assert_eq!(shared.stats.by_title.load(Relaxed), 1);
        assert_eq!(shared.in_flight.load(Relaxed), 1);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, sequence, error) = (first.id.kind, first.id.sequence, first.error);
        assert_eq!((kind, sequence, error), (ACTIVATE, 1, S_OK));
        assert_eq!(dequeue_with(connection, result.as_mut_ptr(), true), S_OK);
        // SAFETY: written above.
        let second = unsafe { result.assume_init() };
        let (kind, sequence, error, frames) = (
            second.id.kind,
            second.id.sequence,
            second.error,
            second.frames,
        );
        assert_eq!((kind, sequence, error, frames), (PROCESS, 2, S_OK, 960));
        assert_eq!(shared.stats.by_title.load(Relaxed), 2);
        // Nothing left: pending again, at once.
        assert_eq!(
            dequeue_with(connection, result.as_mut_ptr(), true),
            PENDING_RESULTS
        );
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn a_thread_that_has_a_command_in_hand_is_waited_for_not_overtaken() {
        let (handle, _) = without_thread();
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let shared = &connection.shared;
        let command = notify_of(1, 5, 0);
        assert_eq!(
            enqueue(
                connection,
                (&raw const command).cast(),
                std::ptr::null_mut(),
                Mode::Fast
            ),
            S_OK
        );
        // Another thread has the turn (it is "in the middle of" a command): this one does not decode.
        let turn = shared.turn();
        assert_eq!(shared.help(), None);
        drop(turn);
        assert_eq!(shared.help(), Some(true));
        assert_eq!(shared.help(), Some(false));
        let sequence = polled(handle).id.sequence;
        assert_eq!(sequence, 5);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn a_command_decoded_inline_goes_after_those_still_in_the_ring() {
        let (handle, _) = without_thread();
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let modes = [
            Mode::Fast,
            Mode::Fast,
            Mode::Async,
            Mode::Inline,
            Mode::Inline,
        ];
        for (i, mode) in modes.into_iter().enumerate() {
            let command = notify_of(i as u32 % 2, i as u32, 0);
            let mut total = 0;
            assert_eq!(
                enqueue(connection, (&raw const command).cast(), &mut total, mode),
                S_OK
            );
            assert_eq!(total, i as u32 + 1);
        }
        assert_eq!(connection.shared.in_flight.load(Relaxed), 0);
        let sequences: Vec<u32> = (0..5).map(|_| polled(handle).id.sequence).collect();
        assert_eq!(sequences, [0, 1, 2, 3, 4]);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// Four threads queue to their own streams while one dequeues: every command comes back once, the commands of
    /// a stream in the order they were queued, whichever thread decoded them.
    fn queued_by_four_threads(mode: Mode) {
        const PRODUCERS: u32 = 4;
        const OWN: u32 = 16;
        const EACH: u32 = 6_000;
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: PRODUCERS * OWN,
            commands_per_stream: 4,
            memory: 0x1000,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let address = handle as usize;
        let began = std::time::Instant::now();
        std::thread::scope(|scope| {
            for producer in 0..PRODUCERS {
                scope.spawn(move || {
                    // SAFETY: the connection outlives the scope.
                    let connection = unsafe { &*(address as *const Connection) };
                    let mut last_total = 0u32;
                    for i in 0..EACH {
                        let command = notify_of(producer * OWN + i % OWN, i, u64::from(producer));
                        loop {
                            let mut total = 0;
                            match enqueue(connection, (&raw const command).cast(), &mut total, mode)
                            {
                                S_OK => {
                                    // The count only goes up (other threads queue too).
                                    assert!(total.wrapping_sub(last_total) as i32 > 0);
                                    last_total = total;
                                    break;
                                }
                                QUEUE_FULL => std::thread::yield_now(),
                                other => panic!("enqueue said {other:#x}"),
                            }
                        }
                    }
                });
            }
            // SAFETY: the connection outlives the scope.
            let connection = unsafe { &*(address as *const Connection) };
            let mut next: Vec<u32> = (0..PRODUCERS * OWN).map(|stream| stream % OWN).collect();
            for _ in 0..PRODUCERS * EACH {
                let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
                while dequeue_with(connection, result.as_mut_ptr(), mode == Mode::Fast) != S_OK {
                    assert!(began.elapsed().as_secs() < 60, "results stopped coming");
                    std::thread::yield_now();
                }
                // SAFETY: written by `dequeue_with`.
                let result = unsafe { result.assume_init() };
                let (stream, sequence, context) =
                    (result.id.stream, result.id.sequence, result.id.context);
                assert_eq!(
                    context,
                    u64::from(stream / OWN),
                    "the producer of the stream"
                );
                assert_eq!(
                    sequence, next[stream as usize],
                    "stream {stream} in the order it was queued"
                );
                next[stream as usize] += OWN;
            }
        });
        // SAFETY: just made.
        let shared = &unsafe { &*handle }.shared;
        let total = u64::from(PRODUCERS * EACH);
        assert_eq!(shared.stats.enqueued.load(Relaxed), total);
        settled(shared, total);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn commands_queued_by_four_threads_to_the_thread_come_back_in_order_and_none_is_lost() {
        queued_by_four_threads(Mode::Async);
    }

    #[test]
    fn commands_queued_by_four_threads_in_the_fast_mode_come_back_in_order_and_none_is_lost() {
        queued_by_four_threads(Mode::Fast);
    }

    /// What the title's thread pays for a command and what the work costs (`-- --ignored --nocapture apu_bench`).
    #[test]
    #[ignore = "a measurement"]
    fn apu_bench_what_a_command_costs_the_title_thread() {
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for channels in [1usize, 2] {
            let tone: Vec<f32> = (0..960 * channels)
                .map(|i| {
                    ((i / channels) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5
                })
                .collect();
            let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
            let mut packet = [0u8; 1500];
            let n = encoder.encode(&tone, 960, &mut packet).unwrap();
            // The decoder alone.
            let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
            let mut pcm = vec![0f32; MAX_FRAMES * channels];
            let mut each = Vec::new();
            for round in 0..40 {
                let began = std::time::Instant::now();
                for _ in 0..200 {
                    decoder.decode(&packet[..n], MAX_FRAMES, &mut pcm).unwrap();
                }
                if round >= 4 {
                    each.push(began.elapsed().as_secs_f64() * 1e6 / 200.0);
                }
            }
            let bare = median(each);

            const STREAMS: u32 = 256;
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: STREAMS,
                commands_per_stream: 2,
                memory: 0x10_4000,
                frames_per_output: 0,
                options: 1,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();
            // SAFETY: just made.
            let connection = unsafe { &*handle };
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let mut one = std::mem::MaybeUninit::<ApuResult>::zeroed();
            for stream in 0..STREAMS {
                let activate = Activate {
                    channels: channels as u32,
                    ..activate_of(id(ACTIVATE, stream))
                };
                let command = (&raw const activate).cast();
                let null = std::ptr::null_mut();
                assert_eq!(enqueue(connection, command, null, Mode::Inline), S_OK);
                assert_eq!(dequeue_with(connection, one.as_mut_ptr(), false), S_OK);
            }
            let process = |stream: u32| Process {
                frame_count: 960,
                output_length: (960 * channels * 4) as u32,
                ..process_of(id(PROCESS, stream), base, n, base.wrapping_add(0x20000))
            };
            // 512 commands (two a stream) a round: queued, then all the results taken. Returns the microseconds
            // of the title's calls and of the whole, a command.
            let mut round_of = |mode: Mode, make: &dyn Fn(u32, u32) -> CommandId| {
                let began = std::time::Instant::now();
                let mut queuing = 0.0;
                for stream in 0..STREAMS {
                    for k in 0..2 {
                        let id = make(stream, k);
                        let command = Process {
                            id,
                            ..process(stream)
                        };
                        let command = if id.kind == PROCESS {
                            (&raw const command).cast::<CommandId>()
                        } else {
                            (&raw const id).cast()
                        };
                        let at = std::time::Instant::now();
                        let null = std::ptr::null_mut();
                        assert_eq!(enqueue(connection, command, null, mode), S_OK);
                        queuing += at.elapsed().as_secs_f64();
                    }
                }
                for _ in 0..STREAMS * 2 {
                    while dequeue_with(connection, one.as_mut_ptr(), mode == Mode::Fast) != S_OK {
                        std::thread::yield_now();
                    }
                }
                let per = f64::from(STREAMS * 2);
                (
                    queuing * 1e6 / per,
                    began.elapsed().as_secs_f64() * 1e6 / per,
                )
            };
            let makers: [(&str, &dyn Fn(u32, u32) -> CommandId); 2] = [
                ("a packet", &|stream, _| id(PROCESS, stream)),
                ("a command that decodes nothing", &|stream, k| {
                    notify_of(stream, k, 0)
                }),
            ];
            for (what, make) in makers {
                for mode in [Mode::Inline, Mode::Async, Mode::Fast] {
                    let (mut call, mut whole) = (Vec::new(), Vec::new());
                    for round in 0..24 {
                        let (c, w) = round_of(mode, make);
                        if round >= 4 {
                            call.push(c);
                            whole.push(w);
                        }
                    }
                    println!(
                        "apu_bench channels={channels} {what} mode={mode:?}: the title's call {:.3} us, queue and dequeue {:.3} us (the decoder alone {bare:.2} us)",
                        median(call),
                        median(whole)
                    );
                }
            }
            let s = &connection.shared.stats;
            println!(
                "apu_bench channels={channels}: by the thread {}, by the title's thread {}, wakes {}, kicks {}",
                s.by_thread.load(Relaxed),
                s.by_title.load(Relaxed),
                s.wakes.load(Relaxed),
                s.kicks.load(Relaxed)
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }
}

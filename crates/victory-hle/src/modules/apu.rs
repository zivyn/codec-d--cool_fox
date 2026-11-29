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
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU32, AtomicU64};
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
    /// The thread of `VICTORY_APU_ASYNC`, started by the first command queued to it.
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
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

/// A command waiting for the thread of `VICTORY_APU_ASYNC`.
struct Job {
    id: CommandId,
    command: Command,
}

// SAFETY: the raw pointers of a process command are title addresses (its packet and its output in the connection's
// memory, which is freed only after the thread has been joined).
unsafe impl Send for Job {}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closed: bool,
    /// Commands the thread has finished (their results are in [`State`]).
    completed: u64,
}

/// What the title's threads and the decoding thread both use.
struct Shared {
    state: Mutex<State>,
    decoders: Mutex<Decoders>,
    options: u32,
    event: EventHandle,
    queue: Mutex<Queue>,
    /// A job was queued, or the connection closes.
    wake: Condvar,
    /// A job was completed.
    done: Condvar,
    /// Commands queued to the thread and not completed yet; a result is in [`State`] before this goes down.
    in_flight: AtomicU32,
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

/// Commands decoded by the thread, dequeues that waited for it, and the time they waited (diagnostics line).
static ASYNC_JOBS: AtomicU64 = AtomicU64::new(0);
static ASYNC_WAITS: AtomicU64 = AtomicU64::new(0);
static ASYNC_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static ASYNC_EMPTY: AtomicU64 = AtomicU64::new(0);

impl Shared {
    /// Waits until the thread has no command in hand (before a command that is decoded in the title's thread: the
    /// results keep the order of the commands).
    fn drain(&self) {
        if self.in_flight.load(Acquire) == 0 {
            return;
        }
        let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        drop(
            self.done
                .wait_while(q, |q| !q.closed && self.in_flight.load(Acquire) > 0),
        );
    }

    fn completed(&self) -> u64 {
        self.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed
    }

    /// The decoding thread: the commands in the order they were queued.
    fn work(self: Arc<Self>) {
        loop {
            let job = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if q.closed {
                        return;
                    }
                    if let Some(job) = q.jobs.pop_front() {
                        break job;
                    }
                    q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                }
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
                // SAFETY: our event, closed after this thread is joined.
                unsafe { SetEvent(self.event.0) };
            }
            {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.completed += 1;
                self.in_flight.fetch_sub(1, Release);
            }
            self.done.notify_all();
            let n = ASYNC_JOBS.fetch_add(1, Relaxed) + 1;
            if n.is_multiple_of(8192) {
                tracing::info!(
                    jobs = n,
                    dequeues_that_waited = ASYNC_WAITS.load(Relaxed),
                    waited_ms = ASYNC_WAIT_NS.load(Relaxed) / 1_000_000,
                    left_empty = ASYNC_EMPTY.load(Relaxed),
                    "audio decoder: commands decoded off the title's threads (VICTORY_APU_ASYNC)"
                );
            }
        }
    }
}

impl Connection {
    /// Starts the decoding thread if it is not running; false if it cannot be.
    fn ensure_worker(&self) -> bool {
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if worker.is_some() {
            return true;
        }
        let shared = Arc::clone(&self.shared);
        match std::thread::Builder::new()
            .name("victory-apu".into())
            .spawn(move || shared.work())
        {
            Ok(handle) => {
                *worker = Some(handle);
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
            queue: Mutex::new(Queue::default()),
            wake: Condvar::new(),
            done: Condvar::new(),
            in_flight: AtomicU32::new(0),
        }),
        worker: Mutex::new(None),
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
    {
        let mut q = connection
            .shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        q.closed = true;
    }
    connection.shared.wake.notify_all();
    connection.shared.done.notify_all();
    let worker = connection
        .worker
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(worker) = worker {
        let _ = worker.join();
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
    // Decoded by a thread of ours, and not in the one that queues it (`VICTORY_APU_ASYNC`; live in an A/B):
    // the console decodes on its own hardware, and a title polls for the results.
    let asynchronous = live_flag!("VICTORY_APU_ASYNC");
    enqueue(connection, command, total, asynchronous)
}

fn enqueue(
    connection: &Connection,
    command: *const CommandId,
    total: *mut u32,
    asynchronous: bool,
) -> HRESULT {
    // SAFETY: every command starts with an id.
    let id = unsafe { command.read_unaligned() };
    let shared = &*connection.shared;
    let stream = id.stream as usize;
    let asynchronous = asynchronous && connection.ensure_worker();
    loop {
        if !asynchronous {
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
        if !asynchronous && shared.in_flight.load(Acquire) != 0 {
            // (The mode changed while this was queued: again, after the thread is done.)
            drop(state);
            continue;
        }
        state.queued[stream] += 1;
        state.commands = state.commands.wrapping_add(1);
        if !total.is_null() {
            // SAFETY: optional out parameter.
            unsafe { total.write(state.commands) };
        }
        if asynchronous {
            // Queued under the state's lock: the order of the results is the order of the counts.
            shared.in_flight.fetch_add(1, Release);
            let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.jobs.push_back(Job {
                id,
                command: parsed,
            });
            drop(q);
            drop(state);
            shared.wake.notify_one();
            return S_OK;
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
        return S_OK;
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
    kept.resize(len, 0.0);
    let out = f(&mut kept);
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
    let shared = &*connection.shared;
    let limit = wait_limit();
    let began = std::time::Instant::now();
    let mut waited = false;
    loop {
        // Looked at before the results: what completes after it is a change this waits for.
        let seen = (shared.in_flight.load(Acquire) > 0).then(|| shared.completed());
        {
            let mut state = lock(connection);
            if let Some(result) = state.results.pop_front() {
                let stream = result.id.stream as usize;
                state.queued[stream] -= 1;
                state.dequeued = state.dequeued.wrapping_add(1);
                drop(state);
                if waited {
                    ASYNC_WAIT_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                }
                // SAFETY: the title passes room for one result.
                unsafe { out.write_unaligned(result) };
                return S_OK;
            }
        }
        // Commands are being decoded: the one asked for may be done in a moment.
        let Some(seen) = seen else {
            return PENDING_RESULTS;
        };
        let Some(left) = limit.checked_sub(began.elapsed()).filter(|d| !d.is_zero()) else {
            ASYNC_EMPTY.fetch_add(1, Relaxed);
            if waited {
                ASYNC_WAIT_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
            }
            return PENDING_RESULTS;
        };
        if !waited {
            waited = true;
            ASYNC_WAITS.fetch_add(1, Relaxed);
        }
        let q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        drop(
            shared
                .done
                .wait_timeout_while(q, left, |q| q.completed == seen && !q.closed),
        );
    }
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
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
        let began = std::time::Instant::now();
        loop {
            let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
            // SAFETY: a live connection.
            if dequeue(unsafe { &*handle }, result.as_mut_ptr()) == S_OK {
                // SAFETY: written by `dequeue`.
                return unsafe { result.assume_init() };
            }
            assert!(began.elapsed().as_secs() < 5, "no result in five seconds");
            std::thread::yield_now();
        }
    }

    /// What a stream of a connection did with `packets`, one command each: the results (kind, sequence, error,
    /// frames) and the bytes written, the commands queued the way `asynchronous` says.
    fn run(asynchronous: bool, packets: &[Vec<u8>]) -> (Vec<(u32, u32, i32, u32)>, Vec<u8>) {
        let (handle, base, _) = connect(0);
        // SAFETY: just made.
        let connection = unsafe { &*handle };
        let activate = activate_of(CommandId {
            sequence: 0,
            ..id(ACTIVATE, 1)
        });
        let mut total = 0;
        assert_eq!(
            enqueue(
                connection,
                (&raw const activate).cast(),
                &mut total,
                asynchronous
            ),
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
                enqueue(
                    connection,
                    (&raw const process).cast(),
                    &mut total,
                    asynchronous
                ),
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
            let r = polled(handle);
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
        let inline = run(false, &packets);
        let aside = run(true, &packets);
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
                true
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
                    true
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
                        true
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
                    true
                ),
                QUEUE_FULL,
                "refused whatever the thread has done by now"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn a_command_decoded_in_the_title_thread_waits_for_those_the_thread_has() {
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
                true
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
                    i == 0
                ),
                S_OK
            );
        }
        let sequences: Vec<u32> = (0..3).map(|_| polled(handle).id.sequence).collect();
        assert_eq!(sequences, [7, 10, 11]);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}

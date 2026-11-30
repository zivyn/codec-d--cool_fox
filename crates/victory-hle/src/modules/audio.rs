//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

#[cfg(all(windows, feature = "diagnostics"))]
pub mod capture;
pub mod chain;
pub mod denormal;
pub mod live;
pub mod stats;
pub mod voices;
pub mod wav;
use stats::COUNTERS;

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// The APU heap.

struct Block {
    size: usize,
    apu: u32,
    layout: Layout,
    /// Which allocation this is: never the same for two blocks of the process,
    /// so a device address given out again is told from the block it was.
    generation: u64,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The generation of the last block made.
    generations: u64,
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
    generations: 0,
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize) -> Option<(*mut u8, u32)> {
    let layout = Layout::from_size_align(size.max(1), align.max(16)).ok()?;
    let mut heap = lock(&HEAP);
    let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return None;
    }
    heap.generations += 1;
    let generation = heap.generations;
    heap.blocks.insert(
        ptr as usize,
        Block {
            size,
            apu,
            layout,
            generation,
        },
    );
    heap.by_apu.insert(apu, ptr as usize);
    // The big ones are named in the log: they are the title's audio memory
    // given out of our allocator, which the memory line counts as ours.
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Some((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = lock(&HEAP);
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    heap.give_back(block.apu, block.apu + block.layout.size() as u32);
    drop(heap);
    // SAFETY: allocated by `heap_alloc` with this layout.
    unsafe { std::alloc::dealloc(ptr, block.layout) };
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, _non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

/// Runs `f` on `len` bytes at a device address, with the heap locked so that
/// a block the title frees meanwhile is not written after it is gone, and
/// the generation of the block that holds them; none if one block does not
/// hold them all.
fn heap_locked<R>(apu: u32, len: usize, f: impl FnOnce(&mut [u8], u64) -> R) -> Option<R> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    let offset = (apu - start) as usize;
    if offset + len > block.size {
        return None;
    }
    // SAFETY: inside a live heap block, which the title and the audio
    // hardware share like on the console; the lock holds off its freeing.
    let bytes = unsafe { std::slice::from_raw_parts_mut((host + offset) as *mut u8, len) };
    Some(f(bytes, block.generation))
}

/// Where a device address lies in its heap block: the offset in it and the
/// block's size.
fn heap_span(apu: u32) -> Option<(usize, usize)> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let size = heap.blocks[&host].size;
    let offset = (apu - start) as usize;
    (offset < size).then_some((offset, size))
}

/// The generation of the heap block holding a device address.
fn heap_generation(apu: u32) -> Option<u64> {
    heap_locked(apu, 1, |_, generation| generation)
}

/// What `heap_put` did.
#[derive(Debug, PartialEq, Eq)]
enum Put {
    /// Not in one block of the heap.
    Unmapped,
    /// In the block of this generation; `admit` said no, nothing written.
    Held(u64),
    /// Written to the block of this generation.
    Done(u64),
}

/// Copies `bytes` to a device address if `admit` (asked the generation of the
/// block that holds it) says so.
fn heap_put(apu: u32, bytes: &[u8], admit: impl FnOnce(u64) -> bool) -> Put {
    heap_locked(apu, bytes.len(), |out, generation| {
        if admit(generation) {
            out.copy_from_slice(bytes);
            Put::Done(generation)
        } else {
            Put::Held(generation)
        }
    })
    .unwrap_or(Put::Unmapped)
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    let Some((ptr, address)) = heap_alloc(size as usize, align as usize) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let Some((ptr, apu)) = heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256) else {
            arrays.iter().for_each(|&p| heap_free(p.cast()));
            return E_OUTOFMEMORY;
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.voices = (0..counts[4]).map(|_| Mutex::new(None)).collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go on
// from each other: the title copies it from one to the next. With
// `VICTORY_XMA_CHAIN=1` a context with one keeps what its decoder carries
// there when its input runs out (`chain`, in a layout of ours: the title
// copies it as bytes), instead of flushing it into the output, and a context
// enabled with one so kept goes on from it, so the seam is not decoded from a
// cold state. Only inside the heap block holding the buffer.
// shortcut: a voice that ends on a context with an overlap buffer loses its
// last half frame (5 ms at 48 kHz), which the next context would have added
// to; without `VICTORY_XMA_CHAIN=1` it is flushed as before.

use victory_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

struct Voice {
    decoder: Option<xma::Decoder>,
    pcm: VecDeque<i16>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    trace: Trace,
    /// Counts what the voice writes to its ring (`VICTORY_AUDIO_VOICES`).
    meter: Option<voices::Meter>,
    /// The heap block the ring was in when the voice was enabled.
    ring: chain::RingWatch,
    /// This enabling of this context, for the carry it keeps and takes.
    owner: chain::Owner,
}

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    /// Blocks the title took (command 18), how often, and how often it
    /// found the ring less than full.
    taken: usize,
    takes: u32,
    partial_takes: u32,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
    /// When the title last made room in the ring, until it is full again.
    room_since: Option<Instant>,
    /// How long the ring lasts after the title's last take.
    playout: stats::Playout,
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context, `Some` while enabled. Each has its own lock,
    /// so a command for one voice never waits for others to decode (the
    /// title sends them from its time-critical mixer thread).
    voices: Vec<Mutex<Option<Voice>>>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        voices: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.voices.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let mut slot = lock(&self.voices[index as usize]);
        context.set_field(2, 26, 6, 0);
        tracing::debug!(
            index,
            words = ?(0..10).map(|w| format!("{:08x}", context.get(w))).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, context);
        note_ring(
            context.field(0, 22, 5),
            context.channels(),
            sample_rate(context),
        );
        // Going on from the context before it, if that one kept its carry.
        let owner = chain::Owner::enabled(index);
        let decoder = resume_carry(context, context.channels(), sample_rate(context), owner);
        if decoder.is_some() {
            tracing::debug!(index, "XMA voice goes on from its overlap buffer");
        }
        let ring = context.get(7);
        *slot = Some(Voice {
            decoder,
            owner,
            ring: chain::RingWatch::at(index, ring, heap_generation(ring)),
            pcm: VecDeque::new(),
            skip: context.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            meter: voices::configured().map(|_| {
                voices::Meter::new(
                    voices::Kind::Xma,
                    index,
                    context.channels(),
                    sample_rate(context),
                    Instant::now(),
                )
            }),
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                taken: 0,
                takes: 0,
                partial_takes: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
                room_since: None,
                playout: Default::default(),
            },
        });
        drop(slot);
        COUNTERS.voice_enabled();
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let Some(voice) = lock(&self.voices[index as usize]).take() else {
            return;
        };
        COUNTERS.voice_disabled();
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = t.taken * SAMPLES_PER_BLOCK / context.channels(),
            takes = t.takes,
            partial_takes = t.partial_takes,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            read_bit = context.field(2, 0, 26),
            input_bits = context.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // The decoder writes the same words.
        let mut slot = lock(&self.voices[index as usize]);
        let size = context.field(0, 22, 5).max(1);
        // What the ring held before this take, for the health counters.
        let ready = stats::blocks_ready(
            size,
            context.field(0, 27, 5),
            context.field(9, 0, 5),
            context.field(1, 31, 1) == 1,
        );
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        if let Some(voice) = &mut *slot {
            let t = &mut voice.trace;
            t.taken += blocks as usize;
            t.takes += 1;
            t.partial_takes += u32::from(blocks < size);
            if blocks > 0 && !voice.ended {
                voice.trace.room_since.get_or_insert_with(Instant::now);
                // What the take left covers the title's next takes for a
                // while; the block that refills the ring has to come before.
                let now = Instant::now();
                let left = voice.trace.playout.taken(now, ready, blocks.min(size));
                stats::both(|c| {
                    if left.drained {
                        c.drained();
                    }
                    if left.short {
                        c.short_take();
                    }
                });
                note_take(now);
            } else if blocks == 0 && ready == 0 && !voice.ended {
                // The title looked and found nothing to take.
                stats::both(|c| c.short_take());
            }
            let samples = blocks.min(size) as usize * SAMPLES_PER_BLOCK / context.channels();
            COUNTERS.taken(
                u64::from(blocks.min(size)),
                samples as u64 * 1_000_000 / u64::from(sample_rate(context)),
            );
        }
        drop(slot);
        wake_decoder();
    }

    /// Fills every enabled context's output as far as it has room; the
    /// voices that were enabled and how long it took.
    fn pump(&self) -> (u32, std::time::Duration) {
        let start = Instant::now();
        let mut active = 0;
        for index in 0..self.voices.len() as u32 {
            if let (Some(context), Some(voice)) = (
                self.context(index),
                &mut *lock(&self.voices[index as usize]),
            ) {
                pump(context, voice, Peers::of(self, index));
                if let (Some(meter), Some(window)) = (&mut voice.meter, voices::configured()) {
                    meter.check(Instant::now(), window);
                }
                active += 1;
            }
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
        }
        (active, took)
    }
}

fn pump(context: Context, voice: &mut Voice, peers: Peers) {
    let size = context.field(0, 22, 5);
    if size == 0 {
        return;
    }
    while context.field(1, 31, 1) == 1 {
        // A skipped frame or an input boundary can advance the decoder without
        // producing samples. Publish only complete blocks, except the final
        // padded tail. Limit empty steps so a broken looping voice cannot hold
        // its lock or stall other voices for the whole decoding pass.
        for _ in 0..8 {
            if voice.pcm.len() >= SAMPLES_PER_BLOCK || !decode(context, voice, peers) {
                break;
            }
        }
        if voice.pcm.is_empty() || (voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended) {
            return;
        }
        // The write block is the title's too: taken modulo the ring before
        // the first write, which would otherwise land past the ring's end.
        let write = context.field(0, 27, 5) % size;
        let base = context.get(7);
        let address = base as usize + write as usize * BLOCK_BYTES;
        // The block, made before it is known to have a place: what is not
        // written stays in the voice.
        let mut samples = [0i16; SAMPLES_PER_BLOCK];
        for (sample, queued) in samples.iter_mut().zip(&voice.pcm) {
            *sample = *queued;
        }
        let mut raw = [0u8; BLOCK_BYTES];
        for (pair, sample) in raw.as_chunks_mut::<2>().0.iter_mut().zip(&samples) {
            pair.copy_from_slice(&sample.to_le_bytes());
        }
        // Written with the heap locked: the title frees a ring (and the heap
        // gives its address out again, for scratch of its own) while a
        // decoder that holds a slice of it is still writing.
        let guard = chain::ring_guard();
        let ring = &mut voice.ring;
        match heap_put(address as u32, &raw, |generation| {
            ring.admits(base, generation, guard)
        }) {
            Put::Unmapped => {
                ring.report_unmapped();
                return;
            }
            Put::Held(_) => {
                ring.report(false);
                return;
            }
            Put::Done(_) if ring.stale => {
                ring.report(true);
            }
            Put::Done(_) => {}
        }
        let mut block_peak = 0u16;
        for sample in &samples {
            block_peak = block_peak.max(sample.unsigned_abs());
        }
        voice.pcm.drain(..SAMPLES_PER_BLOCK.min(voice.pcm.len()));
        if let Some(meter) = &mut voice.meter {
            meter.push_i16(&samples);
        }
        voice.trace.peak = voice
            .trace
            .peak
            .max(i16::try_from(block_peak).unwrap_or(i16::MAX));
        COUNTERS.block_out(block_peak);
        if let Some(late) = voice.trace.playout.written(Instant::now()) {
            stats::both(|c| c.underrun(late.as_micros() as u64));
        }
        voice.trace.produced += SAMPLES_PER_BLOCK / context.channels();
        let write = (write + 1) % size;
        context.set_field(0, 27, 5, write);
        // The read block is the title's: taken modulo the ring like the
        // write block and `advance_read`'s. Compared as it is, one at or
        // past the end would never be met, and a stream that loops would
        // keep this voice (and its lock) filling forever.
        if write == context.field(9, 0, 5) % size {
            // Full: nothing more until the title advances its read block.
            context.set_field(1, 31, 1, 0);
            if let Some(since) = voice.trace.room_since.take() {
                stats::both(|c| c.refilled(since.elapsed()));
            }
        }
    }
}

/// The title's mixer took blocks from a ring now: counts the time since its
/// last take (it wakes every 5.3 ms, so a gap of 8 ms or more is a late wake
/// of its thread, which no ring of ours can make up).
fn note_take(now: Instant) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = lock(&LAST);
    let gap = last
        .and_then(|at| now.checked_duration_since(at))
        .filter(|gap| *gap < stats::MIXER_IDLE);
    *last = Some(now);
    drop(last);
    stats::both(|c| c.mixer_tick(gap));
}

/// Says the shape of the first rings of each kind a title sets up (blocks,
/// channels, rate): how long a ring lasts is how long a late refill can be
/// made up by it.
fn note_ring(blocks: u32, channels: usize, rate: u32) {
    static SEEN: Mutex<Vec<(u32, usize, u32)>> = Mutex::new(Vec::new());
    let mut seen = lock(&SEEN);
    if seen.len() >= 16 || seen.contains(&(blocks, channels, rate)) {
        return;
    }
    seen.push((blocks, channels, rate));
    drop(seen);
    let frames = u64::from(blocks) * (SAMPLES_PER_BLOCK / channels.max(1)) as u64;
    tracing::info!(
        blocks,
        channels,
        rate,
        ring_ms = frames * 1000 / u64::from(rate.max(1)),
        "XMA ring of a voice (the first of its kind)"
    );
}

/// A context's sample rate.
fn sample_rate(context: Context) -> u32 {
    const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
    RATES[context.field(1, 27, 2) as usize]
}

/// The other contexts of the array a voice's context is in: what its
/// neighbours' overlap buffers say about the room its own has.
#[derive(Clone, Copy)]
struct Peers<'a> {
    xma: Option<&'a Xma>,
    /// The voice's own context, which is not its own neighbour.
    index: u32,
}

impl<'a> Peers<'a> {
    /// A context that stands alone.
    const NONE: Peers<'static> = Peers {
        xma: None,
        index: u32::MAX,
    };

    fn of(xma: &'a Xma, index: u32) -> Peers<'a> {
        Peers {
            xma: Some(xma),
            index,
        }
    }

    /// The overlap buffers (word 8) of the other enabled contexts. A context
    /// that is being worked on at this moment counts as enabled: refusing a
    /// save we could have made costs a tail, writing over a buffer costs the
    /// title's memory. Nothing here waits for a voice's lock.
    fn buffers(&self) -> Vec<u32> {
        let Some(xma) = self.xma else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for index in 0..xma.voices.len() as u32 {
            if index == self.index {
                continue;
            }
            let Some(context) = xma.context(index) else {
                continue;
            };
            let address = context.get(8);
            if address == 0 {
                continue;
            }
            let enabled = match xma.voices[index as usize].try_lock() {
                Ok(slot) => slot.is_some(),
                Err(std::sync::TryLockError::Poisoned(slot)) => slot.into_inner().is_some(),
                Err(std::sync::TryLockError::WouldBlock) => true,
            };
            if enabled {
                out.push(address);
            }
        }
        out
    }
}

/// How the title's overlap buffers lie, from the context that is about to
/// write into one.
#[derive(Debug, PartialEq, Eq)]
struct Spacing {
    /// Enabled contexts with a buffer of another address than this one's.
    others: usize,
    /// The nearest other buffer after this one's address, and the smallest
    /// distance between two of the distinct addresses in use.
    next: Option<u32>,
    smallest: Option<u32>,
}

fn spacing(address: u32, mut others: Vec<u32>) -> Spacing {
    others.retain(|&other| other != address);
    others.sort_unstable();
    others.dedup();
    let next = others.iter().copied().find(|&other| other > address);
    let mut all = others.clone();
    all.push(address);
    all.sort_unstable();
    Spacing {
        others: others.len(),
        next: next.map(|next| next - address),
        smallest: all.windows(2).map(|w| w[1] - w[0]).min(),
    }
}

/// What `save_carry` did.
#[derive(Debug, PartialEq, Eq)]
enum Saved {
    /// The switch is off: the tail is flushed as it always was.
    Off,
    Kept,
    NotKept(chain::NotKept),
}

/// Keeps what `decoder` carries in the context's overlap buffer, if the
/// switch is on, there is a buffer, one heap block holds all of it and no
/// other enabled context's buffer starts inside it: the title's buffers may
/// be smaller than our layout, and a write would go over the next one.
fn save_carry(
    context: Context,
    decoder: &xma::Decoder,
    owner: chain::Owner,
    peers: Peers,
) -> Saved {
    if !chain::enabled() {
        return Saved::Off;
    }
    let address = context.get(8);
    let channels = decoder.channels();
    let need = chain::bytes(channels);
    let result = if address == 0 {
        Saved::NotKept(chain::NotKept::NoBuffer)
    } else if let Some(near) = neighbour(address, need, peers) {
        if chain::first_neighbour() {
            tracing::warn!(
                index = owner.index,
                address,
                need,
                neighbour = near,
                "XMA overlap buffer: another enabled context's buffer starts {} bytes after this \
                 one, inside the {need} bytes a carry takes: the carry is not kept (the tail is \
                 flushed as without VICTORY_XMA_CHAIN=1)",
                near - address
            );
        }
        Saved::NotKept(chain::NotKept::Neighbour)
    } else {
        let carry = decoder.carry();
        let rate = context.field(1, 27, 2) as u8;
        let written = heap_locked(address, need, |out, _| {
            chain::write(out, &carry, channels, rate, chain::now_ms(), owner);
        });
        if written.is_some() {
            Saved::Kept
        } else {
            Saved::NotKept(chain::NotKept::NoRoom)
        }
    };
    match result {
        Saved::NotKept(why) => chain::not_kept(why),
        Saved::Kept => chain::saved(),
        Saved::Off => {}
    }
    if address != 0 {
        say_spacing(address, need, peers);
    }
    result
}

/// The first other enabled context's overlap buffer that starts inside
/// `[address, address + need)`, past its first byte (the same address is the
/// same buffer: what a voice's contexts share).
fn neighbour(address: u32, need: usize, peers: Peers) -> Option<u32> {
    let end = u64::from(address) + need as u64;
    peers
        .buffers()
        .into_iter()
        .filter(|&other| other > address && u64::from(other) < end)
        .min()
}

/// Says once how the title's overlap buffers lie, the first time several are
/// in use: the size of the buffer is not known, and these are the distances
/// it can be at most.
fn say_spacing(address: u32, need: usize, peers: Peers) {
    if peers.xma.is_none() || chain::spacing_said() {
        return;
    }
    let found = spacing(address, peers.buffers());
    if found.others == 0 {
        // Nothing to compare with yet: the next one says it.
        return;
    }
    chain::set_spacing_said();
    let (offset, block) = heap_span(address).unwrap_or_default();
    tracing::info!(
        address,
        need,
        offset_in_block = offset,
        block_bytes = block,
        other_buffers = found.others,
        next_buffer_after = ?found.next,
        smallest_gap = ?found.smallest,
        "XMA overlap buffers of the title: the buffer in the heap and how close the others are \
         (a carry takes `need` bytes; a gap below it is a neighbour inside the carry)"
    );
}

/// A decoder that goes on from what the context's overlap buffer holds, if a
/// context of the same channels and rate, not this one before it was enabled
/// again, kept it there a moment ago; the buffer is gone on from once.
fn resume_carry(
    context: Context,
    channels: usize,
    rate: u32,
    owner: chain::Owner,
) -> Option<xma::Decoder> {
    let address = context.get(8);
    if !chain::enabled() || address == 0 {
        return None;
    }
    let index = context.field(1, 27, 2) as u8;
    let taken = heap_locked(address, chain::bytes(channels), |bytes, _| {
        chain::take(bytes, channels, index, chain::now_ms(), owner)
    })?;
    chain::ignored(&taken);
    let chain::Taken::Carry(carry) = taken else {
        return None;
    };
    let mut decoder = xma::Decoder::new(channels, rate);
    let resumed = decoder.resume(&carry);
    if resumed {
        chain::resumed();
    }
    resumed.then_some(decoder)
}

/// Takes away the carry kept in the context's overlap buffer.
fn clear_carry(context: Context) {
    let address = context.get(8);
    if address != 0 && chain::enabled() {
        let _ = heap_locked(address, 4, |bytes, _| chain::clear(bytes));
    }
}

/// The frame at bit `at` of an input buffer of `packets` packets (the bit
/// where the buffer's first frame starts, when `at` is before its first
/// packet's header ends), and where that was; none if no heap block holds the
/// buffer, and a frame of none if the buffer has no frame there.
///
/// Read with the heap locked: the title frees a streaming buffer as soon as
/// its stream is done, from its own thread, and a slice that outlived the
/// lock was read after the block went back to the system. The frame is
/// gathered into a buffer of its own (at most 4 KB) under the lock, which
/// costs less than copying the input first, and the decoder works on it
/// after the lock is gone.
fn read_input(address: u32, packets: usize, at: usize) -> Option<(usize, Option<xma::Frame>)> {
    heap_locked(address & !0x7ff, packets * xma::PACKET_BYTES, |data, _| {
        let at = if at < 32 {
            32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize)
        } else {
            at
        };
        (at, xma::read_frame(data, at))
    })
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode.
fn decode(context: Context, voice: &mut Voice, peers: Peers) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // The title can refill either input while the context stays enabled.
        // Flush the previous tail once and leave the ring idle until a valid
        // buffer is published. The decoder resets its overlap when flushed.
        if valid == 0 {
            return false;
        }
        voice.ended = false;
        // The carry kept at the end of this input is not for another context:
        // this one goes on, with the decoder that kept it too.
        clear_carry(context);
        if context.field(2, 26, 5) == INPUT_INVALID {
            context.set_field(2, 26, 6, 0);
        }
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: what the decoder carries goes to the overlap
            // buffer for the context after this one (the decoder keeps it
            // too, should the title refill this one); without a buffer, the
            // overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder
                && save_carry(context, decoder, voice.owner, peers) != Saved::Kept
            {
                let mut tail = Vec::new();
                decoder.flush(&mut tail);
                voice.pcm.extend(tail);
            }
            voice.ended = true;
            voice.trace.room_since = None;
            voice.trace.playout.ended();
            COUNTERS.input_ended();
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    let at = context.field(2, 0, 26) as usize;
    let Some((at, frame)) = read_input(address, packets as usize, at) else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let Some(frame) = frame else {
        // This input is used up.
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let decoder = voice
        .decoder
        .get_or_insert_with(|| xma::Decoder::new(channels, sample_rate(context)));
    let mut pcm = Vec::with_capacity(xma::FRAME_SAMPLES * channels);
    voice.trace.frames += 1;
    let decoded = decoder.decode(&frame.data, frame.bits, &mut pcm);
    COUNTERS.frame(decoded.is_ok());
    if let Err(e) = decoded {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&frame.data[..frame.data.len().min(8)],
                %e,
                "XMA frame did not decode"
            );
        }
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        pcm.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(pcm.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&pcm[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

/// `VICTORY_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, context: Context) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = std::env::var_os("VICTORY_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| context.get(w).to_le_bytes()).collect();
    let input = heap_locked(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
        |bytes, _| bytes.to_vec(),
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(
        dir.join(format!("{n:02}-{index}.xma")),
        input.unwrap_or_default(),
    );
}

/// The decoding thread runs above the title's ordinary threads: the
/// hardware it stands for is never starved, and a title that keeps every
/// core busy (6-9 frames a second here) would otherwise delay the rings
/// past the mixer's next block. `VICTORY_XMA_PRIORITY=normal` leaves it at
/// the default; `critical` raises it as far as it goes.
#[cfg(windows)]
fn raise_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    let level = match std::env::var("VICTORY_XMA_PRIORITY").as_deref() {
        Ok("normal") => THREAD_PRIORITY_NORMAL,
        Ok("critical") => THREAD_PRIORITY_TIME_CRITICAL,
        _ => THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: the calling thread's own pseudo handle.
    let done = unsafe { SetThreadPriority(GetCurrentThread(), level) } != 0;
    tracing::info!(level, done, "XMA decoder thread priority");
}

#[cfg(not(windows))]
fn raise_priority() {}

/// `VICTORY_XMA_MMCSS=1` (live in an A/B): the decoding thread joins the
/// "Pro Audio" task of the multimedia scheduler, which keeps it running
/// ahead of threads of ordinary priority even when every core is busy (the
/// title's own threads sit at the same level as the thread's `highest`).
/// Taken back when the switch goes off.
#[cfg(windows)]
mod mmcss {
    use std::ffi::c_void;

    #[link(name = "avrt")]
    unsafe extern "system" {
        fn AvSetMmThreadCharacteristicsW(task: *const u16, index: *mut u32) -> *mut c_void;
        fn AvSetMmThreadPriority(handle: *mut c_void, priority: i32) -> i32;
        fn AvRevertMmThreadCharacteristics(handle: *mut c_void) -> i32;
    }

    const AVRT_PRIORITY_CRITICAL: i32 = 2;

    /// The calling thread's membership of the task.
    pub struct Task(*mut c_void);

    impl Task {
        pub fn join() -> Option<Task> {
            let name: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
            let mut index = 0u32;
            // SAFETY: a NUL-terminated name and a place for the task index.
            let handle = unsafe { AvSetMmThreadCharacteristicsW(name.as_ptr(), &mut index) };
            if handle.is_null() {
                return None;
            }
            // SAFETY: the handle just returned, for this thread.
            unsafe { AvSetMmThreadPriority(handle, AVRT_PRIORITY_CRITICAL) };
            Some(Task(handle))
        }

        pub fn leave(self) {
            // SAFETY: the handle `join` returned, left once.
            unsafe { AvRevertMmThreadCharacteristics(self.0) };
        }
    }
}

/// Follows `VICTORY_XMA_MMCSS` for the decoding thread: joins or leaves the
/// multimedia scheduler's task when the switch changes.
#[cfg(windows)]
fn follow_mmcss(task: &mut Option<mmcss::Task>) {
    let want = live::live_flag!("VICTORY_XMA_MMCSS");
    if want == task.is_some() {
        return;
    }
    if want {
        *task = mmcss::Task::join();
        tracing::info!(
            done = task.is_some(),
            "XMA decoder thread: multimedia scheduler task Pro Audio joined"
        );
    } else if let Some(task) = task.take() {
        task.leave();
        tracing::info!("XMA decoder thread: multimedia scheduler task left");
    }
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from.
fn wake_decoder() {
    static DECODER: OnceLock<std::thread::Thread> = OnceLock::new();
    DECODER
        .get_or_init(|| {
            std::thread::Builder::new()
                .name("victory XMA decoder".into())
                .spawn(|| {
                    raise_priority();
                    let (mut last, mut window) = (Instant::now(), Instant::now());
                    let mut stats = DecodeStats::new();
                    #[cfg(windows)]
                    let mut task = None;
                    loop {
                        #[cfg(windows)]
                        follow_mmcss(&mut task);
                        let start = Instant::now();
                        let (active, took) = xma().pump();
                        stats::both(|c| c.pass(start - last, start.elapsed()));
                        last = start;
                        stats::tick(&mut window, active as usize);
                        stats.pass(active, took);
                        // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                        std::thread::park_timeout(std::time::Duration::from_millis(2));
                    }
                })
                .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
        })
        .unpark();
}

/// What the XMA decoder thread costs, said every 5 s while voices play
/// (`VICTORY_STREAM_STATS=0`: not said). The console's audio block decodes
/// for nothing; here one thread of ours does, and this is how much of a core.
struct DecodeStats {
    since: Instant,
    busy: std::time::Duration,
    longest: std::time::Duration,
    passes: u32,
    slow: u32,
    voices: u32,
}

impl DecodeStats {
    fn new() -> DecodeStats {
        DecodeStats {
            since: Instant::now(),
            busy: Default::default(),
            longest: Default::default(),
            passes: 0,
            slow: 0,
            voices: 0,
        }
    }

    /// One pass over the voices; says the line when 5 s have passed.
    fn pass(&mut self, active: u32, took: std::time::Duration) {
        self.passes += 1;
        self.busy += took;
        self.longest = self.longest.max(took);
        self.slow += u32::from(took.as_millis() >= 4);
        self.voices = self.voices.max(active);
        let elapsed = self.since.elapsed();
        if elapsed.as_secs() < 5 {
            return;
        }
        let health = stats::HEALTH.take();
        if self.voices > 0 && std::env::var_os("VICTORY_STREAM_STATS").is_none_or(|v| v != "0") {
            // Milliseconds to a tenth.
            let ms = |us: u64| (us as f64 / 100.0).round() / 10.0;
            tracing::info!(
                voices = self.voices,
                cores = format_args!("{:.3}", self.busy.as_secs_f64() / elapsed.as_secs_f64()),
                passes = self.passes,
                longest_ms = format_args!("{:.1}", self.longest.as_secs_f64() * 1e3),
                over_4_ms = self.slow,
                // A ring that ran dry before its refill came (the title had
                // nothing to read), for how long in all and at the worst;
                // takes that emptied a ring, or found it empty or short.
                // Passes that started 8 ms or more after the last, and the
                // longest gap between two.
                pass_stalls = health.pass_stalls,
                pass_gap_max_ms = ms(health.gap_max_us),
                underruns = health.underruns,
                underrun_ms = ms(health.underrun_us),
                underrun_max_ms = ms(health.underrun_max_us),
                drained = health.drained,
                short_takes = health.short_takes,
                // Rings refilled later than one mixer block after the take,
                // and the longest wait.
                refill_late = health.refill_late,
                refill_max_ms = ms(health.refill_max_us),
                // The title's own mixer: takes, and those 8 ms or more
                // after the last one (it wakes every 5.3 ms).
                mixer_takes = health.mixer_ticks,
                mixer_late = health.mixer_late,
                mixer_gap_max_ms = ms(health.mixer_gap_max_us),
                "XMA decoder: last {:.1} s (VICTORY_STREAM_STATS)",
                elapsed.as_secs_f64()
            );
        }
        *self = DecodeStats::new();
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.voices.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: Mutex<u64> = Mutex::new(0);
    if command < 64 && *lock(&SEEN) & 1 << command == 0 {
        *lock(&SEEN) |= 1 << command;
        tracing::info!(command, "first coprocessor command of this kind");
    }
    let mut state = state(this);
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if xma_command(command, word) => {}
        // shortcut: context updates and the other SHAPE units' commands are
        // acknowledged but not carried out; add them when a title sends
        // them (each kind is logged once above, with its first words, and
        // counted in the stats).
        _ => {
            COUNTERS.unknown_command();
            static WORDS: Mutex<u64> = Mutex::new(0);
            let mut seen = lock(&WORDS);
            if command < 64 && *seen & 1 << command == 0 {
                *seen |= 1 << command;
                tracing::info!(
                    command,
                    words = ?(0..4).map(|i| word(i).map(|w| format!("{w:08x}"))).collect::<Vec<_>>(),
                    "coprocessor command not carried out"
                );
            }
        }
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    if notification != 0
        && let Some(word) = heap_unmap(notification)
    {
        // SAFETY: a u32 in a heap block, which the title reads as volatile.
        unsafe { word.cast::<u32>().write_volatile(1) };
    }
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_stats_count_a_window_and_start_the_next() {
        use std::time::Duration;
        let mut stats = DecodeStats::new();
        stats.pass(3, Duration::from_millis(1));
        stats.pass(5, Duration::from_millis(6));
        stats.pass(2, Duration::from_millis(2));
        assert_eq!((stats.passes, stats.slow, stats.voices), (3, 1, 5));
        assert_eq!(stats.busy, Duration::from_millis(9));
        assert_eq!(stats.longest, Duration::from_millis(6));
        // Five seconds on: the window is said and begun again.
        stats.since = Instant::now() - Duration::from_secs(6);
        stats.pass(1, Duration::from_millis(1));
        assert_eq!((stats.passes, stats.slow, stats.voices), (0, 0, 0));
    }

    #[test]
    fn heap_maps_every_byte_of_a_block() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
        assert!(apu != 0 && apu.is_multiple_of(128));
        let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
        assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
        assert!(ApuIsVirtualAddressValid(ptr, 128));
        assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
        ApuFree(ptr);
        assert_eq!(ApuMapVirtualAddress(ptr), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
    }

    /// The context arrays and the heap exist once per process: tests that
    /// allocate from them run one at a time (a concurrent allocation could
    /// take a freed range a test expects back).
    static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn heap_reuses_freed_addresses() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut a, mut b, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
        assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
        ApuFree(a);
        assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
        // The freed range is free again, whichever part `c` took.
        assert!(
            lock(&HEAP)
                .free
                .iter()
                .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
                || apu_c == apu_a
        );
        assert_eq!(
            ApuMapApuAddress(apu_b + 8),
            b.cast::<u8>().wrapping_add(8).cast()
        );
        assert!(ApuMapApuAddress(0).is_null());
        assert_eq!(
            ApuCreateHeap(64 << 20, 0),
            0x8ACA_0001_u32 as i32,
            "too late"
        );
        ApuFree(b);
        ApuFree(c);
    }

    /// Two packets of three silent mono frames each: a fixed one-subframe
    /// layout, no transmitted coefficients.
    fn silent_stream() -> Vec<u8> {
        let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
        let mut put = |at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for packet in 0..2 {
            let base = packet * xma::PACKET_BYTES * 8;
            put(base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(at, 31, 15); // length
                put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
                put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
            }
        }
        data
    }

    /// A read block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
    /// pass ends. It used to fill the ring for good, holding the voice.
    #[test]
    fn xma_read_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last, and read block 6.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 6);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump();
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            context.set_field(1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let (write, writable) = (context.field(0, 27, 5), context.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
        assert_eq!((write, writable), (2, 0));
        assert!(ring[..0x200].iter().all(|&b| b == 0));
        assert!(ring[0x200..].iter().all(|&b| b == 0x55));
    }

    /// A write block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
    /// used to write block 6 first, past the ring's end.
    #[test]
    fn xma_write_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x800, 0x100, 2),
            S_OK
        );
        // SAFETY: the allocation was just made: the ring (four blocks) and a guard
        // area after it, which the pass must not touch.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x800) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last; write block 6, read block 1.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 1);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump();
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            context.set_field(1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let (write, writable) = (context.field(0, 27, 5), context.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
        // nothing past the ring.
        assert_eq!((write, writable), (1, 0));
        assert!(
            ring[0x400..].iter().all(|&b| b == 0x55),
            "written past the ring"
        );
        let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
        assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
        assert!(block(1).iter().all(|&b| b == 0x55));
    }

    #[test]
    fn xma_contexts_decode_into_their_output_rings() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As the title sets one up: two packets, input 0 valid, a ring of
        // four blocks, writable, 48 kHz mono, reading from the first frame.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        let _ = COUNTERS.take();
        submit(ENABLE_XMA, &[1]);
        xma().pump();
        // Full: all four blocks written (silence), the write block wrapped
        // onto the read block, and the ring no longer writable.
        assert_eq!(context.field(0, 27, 5), 0);
        assert_eq!(context.field(1, 31, 1), 0);
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        assert!(ring.iter().all(|&b| b == 0));

        // Read four blocks at a time until the input has run out and the
        // ring keeps room (the decoding thread may fill it too).
        for _ in 0..20 {
            submit(ADVANCE_XMA_READ, &[1, 4]);
            xma().pump();
            if context.field(2, 31, 1) == 1 && context.field(1, 31, 1) == 1 {
                break;
            }
        }
        // Six frames and the flushed tail: 3,328 samples, 26 blocks.
        let produced = |x: &Xma| lock(&x.voices[1]).as_ref().map(|v| v.trace.produced);
        assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
        assert_eq!(context.field(0, 20, 2), 0, "input used up");
        assert_eq!(context.field(2, 26, 5), INPUT_INVALID);

        // A count near `u32::MAX` wraps the read block like any other
        // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
        // used to overflow.
        context.set_field(9, 0, 5, 3);
        submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
        assert_eq!(context.field(9, 0, 5), 2);

        submit(DISABLE_XMA, &[1]);
        assert_eq!(produced(&xma()), None);
        // What the stats saw: one voice, its six frames (all good), the 26
        // blocks (all silent), the title's takes, the refills after them
        // and the input running out once.
        let w = COUNTERS.take();
        assert_eq!((w.enabled, w.disabled), (1, 1));
        assert_eq!((w.frames, w.bad_frames, w.input_ended), (6, 0, 1));
        assert_eq!((w.blocks_out, w.silent_blocks, w.peak), (26, 26, 0));
        assert!(w.blocks_taken >= 8 && w.taken_us >= 8 * 2_666, "{w:?}");
        assert!(w.refills >= 1, "{w:?}");
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// A voice whose ring is fed garbage is named by its meter: the blocks
    /// it writes are counted (stereo interleaved) and judged as noise.
    #[test]
    fn a_meter_on_a_voice_judges_the_blocks_it_writes() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // A ring of four blocks, writable, stereo at 48 kHz.
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        context.set(0, 4 << 22);
        context.set(1, 1 << 31 | 1 << 29 | 3 << 27);
        context.set(7, output_apu);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let garbage: Vec<i16> = (0..4 * SAMPLES_PER_BLOCK)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (((seed >> 40) as i32 - (1 << 23)) >> 9) as i16
            })
            .collect();
        let mut voice = Voice {
            decoder: None,
            pcm: garbage.iter().copied().collect(),
            skip: 0,
            ended: false,
            meter: Some(voices::Meter::new(
                voices::Kind::Xma,
                9,
                context.channels(),
                48_000,
                Instant::now(),
            )),
            ring: Default::default(),
            owner: Default::default(),
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                taken: 0,
                takes: 0,
                partial_takes: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
                room_since: None,
                playout: Default::default(),
            },
        };
        pump(context, &mut voice, Peers::NONE);
        let meter = voice.meter.as_mut().unwrap();
        assert_eq!(meter.channels, 2);
        let report = meter.take(Instant::now());
        assert_eq!(report.samples, 4 * SAMPLES_PER_BLOCK as u64);
        assert_eq!(report.problem(), Some("noise (rough)"), "{report:?}");
        // What was counted is what the title reads from the ring.
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        let written: Vec<i16> = ring
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(written, garbage);
        ApuFree(output);
    }

    /// A loop over the first two frames, which ends after the second
    /// frame's second subframe and starts two subframes into the first.
    /// Each end of the loop is cut in its own frame.
    #[test]
    fn a_loop_skips_subframes_of_its_first_frame() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

        // Frames start at bits 32, 63 and 94 of each packet.
        let (first, second, third) = (32, 63, 94);
        let (end_subframe, skip_subframes) = (1, 2);
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, one loop, input 0 valid; 48 kHz mono.
        context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
        context.set(
            1,
            1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
        );
        context.set(2, first);
        context.set(3, first);
        context.set(4, second);
        context.set(5, input_apu);
        let mut voice = Voice {
            decoder: None,
            pcm: VecDeque::new(),
            skip: 0,
            ended: false,
            meter: None,
            ring: Default::default(),
            owner: Default::default(),
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                taken: 0,
                takes: 0,
                partial_takes: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
                room_since: None,
                playout: Default::default(),
            },
        };
        let mut step = |expect_next: u32| {
            let before = voice.pcm.len();
            assert!(decode(context, &mut voice, Peers::NONE));
            assert_eq!(context.field(2, 0, 26), expect_next);
            voice.pcm.len() - before
        };
        let subframe = xma::SUBFRAME_SAMPLES;
        // Before the loop: the first frame whole.
        assert_eq!(step(second), 4 * subframe);
        // The loop's last frame: its first two subframes, then back.
        assert_eq!(step(first), 2 * subframe, "the loop's last frame");
        assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
        // The loop's first frame again: without its first two subframes.
        assert_eq!(step(second), 2 * subframe, "the loop's first frame");
        // No loops left: both frames whole, and on to the third.
        assert_eq!(step(third), 4 * subframe);
        ApuFree(input);
    }

    fn test_voice(decoder: Option<xma::Decoder>, ring: chain::RingWatch) -> Voice {
        Voice {
            decoder,
            pcm: VecDeque::new(),
            skip: 0,
            ended: false,
            meter: None,
            ring,
            owner: Default::default(),
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                taken: 0,
                takes: 0,
                partial_takes: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
                room_since: None,
                playout: Default::default(),
            },
        }
    }

    /// A tone's worth of overlap, as a stereo decoder carries it.
    fn tone_carry() -> xma::Carry {
        xma::Carry {
            block_len: [512, 256],
            samples: (0..xma::FRAME_SAMPLES)
                .map(|i| (((i / 2) as f32 * 0.07).sin() * 12_000.0) as i16)
                .collect(),
        }
    }

    /// A context whose input has run out keeps its decoder's carry in its
    /// overlap buffer instead of flushing it into the output; the next
    /// context of the voice, given the same buffer, goes on from it, once,
    /// and only if it is of the same channels and rate. A context that
    /// goes on after a refill takes the carry away.
    #[test]
    fn consecutive_contexts_go_on_through_the_overlap_buffer() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut overlap, mut overlap_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut overlap, &mut overlap_apu, 0x800, 0x100, 1),
            S_OK
        );
        let carry = tone_carry();
        let mut seeded = xma::Decoder::new(2, 48_000);
        assert!(seeded.resume(&carry));

        // Stereo, 48 kHz, no input valid, an overlap buffer.
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        context.set(1, 1 << 31 | 1 << 29 | 3 << 27);
        context.set(8, overlap_apu);
        let mut voice = test_voice(Some(seeded), Default::default());
        voice.owner = chain::Owner {
            index: 0,
            generation: 1,
        };
        assert!(!decode(context, &mut voice, Peers::NONE), "no tail to play");
        assert!(voice.ended && voice.pcm.is_empty(), "kept, not flushed");

        let mut next = [0u32; 16];
        let following = Context(next.as_mut_ptr());
        following.set(1, 1 << 29 | 3 << 27);
        following.set(8, overlap_apu);
        // Other channels or another rate do not take it, and leave it.
        let (mut mono_words, mut slow_words) = ([0u32; 16], [0u32; 16]);
        (mono_words[1], mono_words[8]) = (3 << 27, overlap_apu);
        (slow_words[1], slow_words[8]) = (1 << 29, overlap_apu);
        let next = chain::Owner {
            index: 1,
            generation: 2,
        };
        assert!(resume_carry(Context(mono_words.as_mut_ptr()), 1, 48_000, next).is_none());
        assert!(resume_carry(Context(slow_words.as_mut_ptr()), 2, 24_000, next).is_none());
        let decoder = resume_carry(following, 2, 48_000, next).expect("goes on");
        assert_eq!(decoder.carry(), carry, "with what the first one carried");
        assert!(resume_carry(following, 2, 48_000, next).is_none(), "once");

        // A context that goes on after a refill: the carry is not for another.
        let kept = save_carry(
            context,
            voice.decoder.as_ref().unwrap(),
            voice.owner,
            Peers::NONE,
        );
        assert_eq!(kept, Saved::Kept);
        context.set(0, 1 << 20);
        assert!(decode(context, &mut voice, Peers::NONE));
        assert!(!voice.ended);
        assert!(
            resume_carry(following, 2, 48_000, next).is_none(),
            "taken away"
        );
        ApuFree(overlap);
    }

    /// Without room for the carry (no buffer, or one too small for it) the
    /// context flushes its tail as before.
    #[test]
    fn a_context_with_no_room_for_its_carry_flushes_its_tail() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut small, mut small_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut small, &mut small_apu, 0x100, 0x100, 1), S_OK);
        for address in [0, small_apu] {
            let mut seeded = xma::Decoder::new(2, 48_000);
            assert!(seeded.resume(&tone_carry()));
            let mut words = [0u32; 16];
            let context = Context(words.as_mut_ptr());
            context.set(1, 1 << 31 | 1 << 29 | 3 << 27);
            context.set(8, address);
            let mut voice = test_voice(Some(seeded), Default::default());
            assert!(decode(context, &mut voice, Peers::NONE));
            assert_eq!(voice.pcm.len(), xma::FRAME_SAMPLES / 2 * 2);
            assert!(voice.pcm.iter().any(|&s| s != 0));
        }
        ApuFree(small);
    }

    /// A ring that the title freed and the heap gave out again is told from
    /// the block it was enabled on, by its generation; the heap is locked
    /// while a block is written, and a block that is held back is not.
    #[test]
    fn a_ring_in_another_block_than_the_one_enabled_is_found() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut first, mut first_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut first, &mut first_apu, 0x400, 0x100, 2), S_OK);
        let was = heap_generation(first_apu).expect("a block");
        ApuFree(first);
        let (mut again, mut again_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut again, &mut again_apu, 0x400, 0x100, 2), S_OK);
        let now = heap_generation(again_apu).expect("a block");
        assert_ne!(was, now, "never the same block twice");

        // Held back, nothing written; written, said so; not in the heap.
        assert_eq!(heap_put(again_apu, &[7u8; 16], |_| false), Put::Held(now));
        // SAFETY: the block just allocated.
        assert_eq!(unsafe { *again.cast::<u8>() }, 0);
        assert_eq!(
            heap_put(again_apu, &[7u8; 16], |g| g == now),
            Put::Done(now)
        );
        // SAFETY: as above.
        assert_eq!(unsafe { *again.cast::<u8>() }, 7);
        assert_eq!(
            heap_put(again_apu + 0x3f8, &[0u8; 16], |_| true),
            Put::Unmapped
        );
        assert_eq!(heap_put(1, &[0u8; 16], |_| true), Put::Unmapped);

        // A voice enabled on the block that was: its blocks go to the ring
        // (no guard in the test process) and the voice knows it is stale.
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        context.set(0, 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(7, again_apu);
        let mut voice = test_voice(None, chain::RingWatch::at(5, again_apu, Some(was)));
        voice.pcm = std::iter::repeat_n(1000i16, 4 * SAMPLES_PER_BLOCK).collect();
        pump(context, &mut voice, Peers::NONE);
        assert!(voice.ring.stale);
        assert!(voice.pcm.is_empty());
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(again.cast::<u8>(), 0x400) };
        assert!(
            ring.chunks_exact(2)
                .all(|b| i16::from_le_bytes([b[0], b[1]]) == 1000)
        );

        // Enabled on this block: not stale.
        let mut voice = test_voice(None, chain::RingWatch::at(5, again_apu, Some(now)));
        context.set(0, 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        voice.pcm = std::iter::repeat_n(5i16, 4 * SAMPLES_PER_BLOCK).collect();
        pump(context, &mut voice, Peers::NONE);
        assert!(!voice.ring.stale);
        ApuFree(again);
    }

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    /// A heap block of the title's, `size` bytes: the host pointer and the
    /// device address.
    fn block(size: u32) -> (*mut c_void, u32) {
        block_aligned(size, 0x100)
    }

    fn block_aligned(size: u32, align: u32) -> (*mut c_void, u32) {
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, size, align, 1), S_OK);
        (ptr, apu)
    }

    /// `len` bytes of a block, as the title would read them.
    fn peek(ptr: *mut c_void, len: usize) -> Vec<u8> {
        // SAFETY: a live block of at least `len` bytes.
        unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) }.to_vec()
    }

    fn stereo_decoder() -> xma::Decoder {
        let mut decoder = xma::Decoder::new(2, 48_000);
        assert!(decoder.resume(&tone_carry()));
        decoder
    }

    /// A stereo, 48 kHz context whose overlap buffer is at `address`.
    fn context_with_buffer(words: &mut [u32; 16], address: u32) -> Context {
        words[1] = 1 << 29 | 3 << 27;
        words[8] = address;
        Context(words.as_mut_ptr())
    }

    /// The title's overlap buffers may be smaller than the 1,050 bytes of a
    /// stereo carry: a carry is not written when another enabled context's
    /// buffer starts inside it, and written when the neighbour is the same
    /// buffer, beyond it, or not enabled.
    #[test]
    fn a_neighbouring_buffer_inside_the_carry_is_not_written_over() {
        let _serial = lock(&CONTEXT_TESTS);
        let (overlap, apu) = block(0x1000);
        let need = chain::bytes(2) as u32;
        // SAFETY: the block just allocated.
        unsafe { overlap.cast::<u8>().write_bytes(0xa5, 0x1000) };
        let mut words = [[0u32; 16]; 3];
        let array = Xma {
            array: words.as_mut_ptr() as usize,
            voices: (0..3).map(|_| Mutex::new(None)).collect(),
        };
        let own = array.context(0).unwrap();
        own.set(1, 1 << 29 | 3 << 27);
        own.set(8, apu);
        let neighbour = array.context(1).unwrap();
        let owner = chain::Owner::enabled(0);
        let peers = Peers::of(&array, 0);
        let decoder = stereo_decoder();
        let save = || save_carry(own, &decoder, owner, peers);

        // Enabled, with its buffer 0x100 on: inside the carry.
        neighbour.set(8, apu + 0x100);
        *lock(&array.voices[1]) = Some(test_voice(None, Default::default()));
        assert_eq!(save(), Saved::NotKept(chain::NotKept::Neighbour));
        assert!(
            peek(overlap, 0x1000).iter().all(|&b| b == 0xa5),
            "nothing written"
        );
        // One byte inside the carry is inside too.
        neighbour.set(8, apu + need - 1);
        assert_eq!(save(), Saved::NotKept(chain::NotKept::Neighbour));
        // Not enabled: its buffer is not in use.
        *lock(&array.voices[1]) = None;
        neighbour.set(8, apu + 0x100);
        assert_eq!(save(), Saved::Kept);
        assert_eq!(peek(overlap, 4), chain::TAG);
        // Enabled, but the carry ends where its buffer starts, or the buffer
        // is the one the contexts of a voice share, or well before ours.
        *lock(&array.voices[1]) = Some(test_voice(None, Default::default()));
        for other in [apu + need, apu, apu + 0x800, apu.wrapping_sub(0x10)] {
            neighbour.set(8, other);
            assert_eq!(save(), Saved::Kept, "neighbour at {other:#x}");
        }
        // Alone: nothing to look at.
        neighbour.set(8, apu + 4);
        assert_eq!(save_carry(own, &decoder, owner, Peers::NONE), Saved::Kept);
        // No buffer and no room are told apart.
        own.set(8, 0);
        assert_eq!(save(), Saved::NotKept(chain::NotKept::NoBuffer));
        own.set(8, apu + 0xf00);
        neighbour.set(8, 0);
        assert_eq!(save(), Saved::NotKept(chain::NotKept::NoRoom));
        *lock(&array.voices[1]) = None;
        ApuFree(overlap);
    }

    #[test]
    fn the_spacing_of_the_buffers_is_the_distance_to_the_others() {
        let found = spacing(1000, vec![1350, 1130, 1000, 1130]);
        assert_eq!(
            found,
            Spacing {
                others: 2,
                next: Some(130),
                smallest: Some(130)
            }
        );
        let found = spacing(1000, vec![900]);
        assert_eq!(
            found,
            Spacing {
                others: 1,
                next: None,
                smallest: Some(100)
            }
        );
        assert_eq!(spacing(1000, vec![1000]).others, 0);
        assert_eq!(spacing(1000, vec![]).smallest, None);
    }

    /// A title that copies the overlap buffer to another by its own size
    /// hands the next context part of the carry: ignored, not played.
    #[test]
    fn a_partial_copy_of_the_carry_is_not_gone_on_from() {
        let _serial = lock(&CONTEXT_TESTS);
        let (from, from_apu) = block(0x800);
        let (to, to_apu) = block(0x800);
        let (mut a, mut b) = ([0u32; 16], [0u32; 16]);
        let (saver, next) = (
            context_with_buffer(&mut a, from_apu),
            context_with_buffer(&mut b, to_apu),
        );
        let owner = chain::Owner::enabled(0);
        let next_owner = chain::Owner::enabled(1);
        let decoder = stereo_decoder();
        assert_eq!(save_carry(saver, &decoder, owner, Peers::NONE), Saved::Kept);
        let kept = peek(from, chain::bytes(2));
        let copy = |len: usize| {
            // SAFETY: both blocks are 0x800 bytes; the title's own copy.
            unsafe {
                to.cast::<u8>().write_bytes(0, 0x800);
                std::ptr::copy_nonoverlapping(kept.as_ptr(), to.cast(), len);
            }
        };
        for len in [chain::HEADER, 300, kept.len() - 2] {
            copy(len);
            assert!(
                resume_carry(next, 2, 48_000, next_owner).is_none(),
                "{len} of {} bytes",
                kept.len()
            );
            assert_eq!(peek(to, 4), [0u8; 4], "and it is not offered again");
        }
        // The whole of it, copied to another buffer, is gone on from.
        copy(kept.len());
        let decoder = resume_carry(next, 2, 48_000, next_owner).expect("goes on");
        assert_eq!(decoder.carry(), tone_carry());
        ApuFree(from);
        ApuFree(to);
    }

    /// A voice enabled again on the buffer it kept its carry in, within the
    /// 10 s, is a new sound: it does not take the old one's tail, and the
    /// tail is gone for the next. Another context, enabled after, does go
    /// on from it.
    #[test]
    fn a_voice_restarted_on_the_buffer_does_not_resume_the_old_tail() {
        let _serial = lock(&CONTEXT_TESTS);
        let (overlap, apu) = block(0x800);
        let mut words = [0u32; 16];
        let context = context_with_buffer(&mut words, apu);
        let first = chain::Owner::enabled(7);
        let decoder = stereo_decoder();
        assert_eq!(
            save_carry(context, &decoder, first, Peers::NONE),
            Saved::Kept
        );
        // The same context, enabled again.
        let restart = chain::Owner::enabled(7);
        assert!(resume_carry(context, 2, 48_000, restart).is_none());
        assert_eq!(peek(overlap, 4), [0u8; 4], "cleared");
        assert!(resume_carry(context, 2, 48_000, chain::Owner::enabled(8)).is_none());
        // Kept again: another context takes it, a restart of that one cannot.
        assert_eq!(
            save_carry(context, &decoder, first, Peers::NONE),
            Saved::Kept
        );
        let other = chain::Owner::enabled(8);
        assert!(resume_carry(context, 2, 48_000, other).is_some());
        ApuFree(overlap);
    }

    /// Two packets of silence in a heap block, as an input buffer.
    fn input_block() -> (*mut c_void, u32) {
        let (input, apu) = block_aligned(0x1000, 0x800);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        (input, apu)
    }

    /// The input of a stream is read with the heap locked: a title freeing
    /// the buffer while a frame is read waits for the read, and a read after
    /// the free finds no block (the input is used up), never the old memory.
    #[test]
    fn freeing_the_input_during_the_read_waits_for_it() {
        let _serial = lock(&CONTEXT_TESTS);
        let (input, apu) = input_block();
        let read = read_input(apu, 2, 0).expect("in the heap");
        let (first, frame) = (read.0, read.1.expect("a frame"));
        assert_eq!(first, 32);
        assert_eq!(frame.bits, 31);
        let again = read_input(apu, 2, 63).expect("in the heap");
        assert_eq!((again.0, again.1.map(|f| f.start)), (63, Some(63)));
        // Past the buffer's end, or a length it is too short for: not there.
        assert!(read_input(apu, 3, 0).is_none());
        assert!(read_input(1, 2, 0).is_none());

        // The free comes from the title's thread while the frame is read: it
        // starts with the heap locked and the read is not over yet.
        let freed = Arc::new(AtomicBool::new(false));
        let (during, title) = heap_locked(apu & !0x7ff, 2 * xma::PACKET_BYTES, |data, _| {
            let title = {
                let (freed, ptr) = (freed.clone(), input as usize);
                std::thread::spawn(move || {
                    ApuFree(ptr as *mut c_void);
                    freed.store(true, SeqCst);
                })
            };
            std::thread::sleep(std::time::Duration::from_millis(100));
            let waiting = !freed.load(SeqCst);
            ((waiting, xma::read_frame(data, 32).map(|f| f.bits)), title)
        })
        .expect("in the heap");
        assert_eq!(during, (true, Some(31)), "read before the free");
        title.join().unwrap();
        assert!(freed.load(SeqCst));
        assert!(read_input(apu, 2, 0).is_none(), "after it: no block");
    }

    /// A decoder that races the title's frees and allocations of the same
    /// size (the heap hands the address out again at once): every read
    /// either sees a whole input block or none.
    #[test]
    fn reads_of_an_input_that_is_freed_and_given_out_again_see_a_block_or_none() {
        let _serial = lock(&CONTEXT_TESTS);
        let (input, apu) = input_block();
        let stop = Arc::new(AtomicBool::new(false));
        let title = {
            let stop = stop.clone();
            let mut live = input as usize;
            std::thread::spawn(move || {
                let stream = silent_stream();
                while !stop.load(SeqCst) {
                    ApuFree(live as *mut c_void);
                    let (ptr, again) = block_aligned(0x1000, 0x800);
                    assert_eq!(again, apu, "the address comes back at once");
                    // SAFETY: two packets of the 0x1000 allocated.
                    unsafe {
                        std::ptr::copy_nonoverlapping(stream.as_ptr(), ptr.cast(), stream.len())
                    };
                    live = ptr as usize;
                }
                live
            })
        };
        let (mut seen, mut missed) = (0, 0);
        for _ in 0..20_000 {
            match read_input(apu, 2, 0) {
                Some((32, Some(frame))) if frame.bits == 31 => seen += 1,
                // A block the heap just gave out, the title has not written.
                Some((_, None)) | None => missed += 1,
                other => panic!("a torn read: {:?}", other.map(|(at, f)| (at, f.is_some()))),
            }
        }
        stop.store(true, SeqCst);
        let live = title.join().unwrap();
        assert!(seen > 0, "{seen} {missed}");
        ApuFree(live as *mut c_void);
    }

    /// An input that is no longer in the heap is used up: the voice goes on
    /// to the next one instead of decoding what the block was.
    #[test]
    fn an_input_freed_before_the_read_is_used_up() {
        let _serial = lock(&CONTEXT_TESTS);
        let (input, apu) = input_block();
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, input 0 valid; 48 kHz mono.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(5, apu);
        let mut voice = test_voice(None, Default::default());
        assert!(decode(context, &mut voice, Peers::NONE));
        assert_eq!(voice.trace.frames, 1, "the first frame");
        assert_eq!(context.field(0, 20, 1), 1);
        ApuFree(input);
        assert!(decode(context, &mut voice, Peers::NONE));
        assert_eq!(
            voice.trace.frames, 1,
            "nothing decoded from the freed block"
        );
        assert_eq!(context.field(0, 20, 1), 0, "input 0 used up");
    }

    #[test]
    fn full_message_queues_count_drops() {
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 16, 2), S_OK);
        let mask = COMMAND_COMPLETED;
        assert_eq!(
            (m.submit)(
                acp,
                REGISTER_MESSAGES,
                0,
                u32::MAX,
                (&raw const mask).cast(),
                0
            ),
            S_OK
        );
        for id in 1..=4 {
            assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
        }
        assert_eq!((m.message_count)(acp), 2);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
        assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
        assert!((m.pop_message)(acp, &mut message));
        let dropped = message.dropped;
        assert_eq!(dropped, 2);
        (m.release)(acp);
    }

    #[test]
    fn startup_as_fmod_does_it() {
        let _serial = lock(&CONTEXT_TESTS);
        // Context arrays: rate conversion, DMA and XMA.
        let mut request = ShapeContexts {
            counts: [0x200, 0, 0, 0x400, 0x200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(size_of::<ShapeContexts>(), 0x60);
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let arrays = request.arrays;
        assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
        assert!(arrays[1].is_null());
        // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
        unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

        // Connect, register every message but frame starts, then wait for
        // the registration to be acknowledged.
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
        let mask = 0xfe_u32;
        let data = (&raw const mask).cast();
        assert_eq!(
            (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
            S_OK
        );
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message));
        let (kind, dropped) = (message.kind, message.dropped);
        assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
        assert_eq!(
            u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
            1
        );
        assert!(!(m.pop_message)(acp, &mut message));
        assert_eq!((m.disconnect)(acp), S_OK);
        assert_eq!((m.message_count)(acp), 1, "disconnected");
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }
}

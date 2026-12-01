//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::stage::{self, Staged};
use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// The stage the bytes crossed to on the copy queue ([`stage`]), until
    /// the submission has run.
    staged: Option<Staged>,
    /// With `VICTORY_UPLOAD_DIRECT`: the chunks of upload memory the submission's runs were read from, held until it has run
    /// ([`give_back`] lets go of them for good: the last holder makes a chunk spare, [`direct::Pool::release`]).
    chunks: Vec<std::sync::Arc<direct::Chunk>>,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    // (`VICTORY_SEND_SPARE_MB`, `VICTORY_RAM_LEAN`: less; less still while the PC is short of memory, [`crate::ram`].)
    (crate::lean::send_spare_mb(if on_card() { 256 } else { 768 }) << 20).min(CAP.load(std::sync::atomic::Ordering::Relaxed))
}

/// The most kept while the PC is short of memory (`u64::MAX`: as the code says).
static CAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

pub(crate) fn set_send_cap(bytes: u64) {
    CAP.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Lets go of kept memory past `bytes` (the biggest go first, as [`give_back`] does); the bytes let go.
pub(crate) fn trim_send_to(bytes: u64) -> u64 {
    trim_send(bytes, true)
}

/// [`trim_send_to`] that takes its locks only if they are free (the commit rescue).
pub(crate) fn trim_send_nowait(bytes: u64) -> u64 {
    trim_send(bytes, false)
}

fn trim_send(bytes: u64, wait: bool) -> u64 {
    if bytes == u64::MAX {
        return 0;
    }
    let mut gone = 0;
    let mut freed = Vec::new();
    {
        let Some(mut spare) = (if wait { Some(SPARE.lock().unwrap_or_else(|e| e.into_inner())) } else { crate::rescue::try_lock(&SPARE) }) else {
            return 0;
        };
        while spare.iter().map(|m| m.size).sum::<u64>() > bytes && !spare.is_empty() {
            let memory = spare.remove(0);
            gone += memory.size;
            freed.push(memory);
        }
    }
    // Freed outside the lock.
    drop(freed);
    gone + direct::pool().trim_to(bytes, wait)
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
        staged: None,
        chunks: Vec::new(),
    })
}

/// For the memory line: buffers kept for the next submission, their bytes,
/// and the most bytes that are kept.
#[cfg(feature = "diagnostics")]
pub(super) fn spare_kept() -> [u64; 3] {
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    [spare.len() as u64, spare.iter().map(|m| m.size).sum(), kept()]
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    if let Some(staged) = memory.staged.take() {
        staged.give_back();
    }
    for chunk in memory.chunks.drain(..) {
        direct::pool().release(chunk);
    }
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

use super::direct::Run;

/// One copy's sends: ranges copied, and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<Run>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// The bytes are on their way to this stage, which the copies and the
    /// scatters read in place of the memory.
    staged: Option<Staged>,
    /// With `VICTORY_UPLOAD_DIRECT`: the chunks of upload memory the refreshes wrote bytes into that runs are read from.
    chunks: Vec<std::sync::Arc<direct::Chunk>>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// With `VICTORY_LEAN_CARD`: what is moved under this many bytes is moved by the submitting thread alone, as
/// before; more is shared with the threads that write the pairs.
const LEAN_MOVES: u64 = 256 << 10;

/// About this many bytes to a piece of work of the moves.
const MOVE_PIECE: usize = 128 << 10;

/// `moves` (from, to, bytes) cut into pieces of work of about `piece` bytes, long ones cut and short ones together: all the
/// copies in order, and where each piece of work ends in them.
fn pieces(moves: Vec<(usize, usize, usize)>, piece: usize) -> (Vec<(usize, usize, usize)>, Vec<usize>) {
    let mut cuts = Vec::with_capacity(moves.len());
    let mut ends = Vec::new();
    let mut bytes = 0;
    for (src, dst, len) in moves {
        let mut at = 0;
        while at < len {
            let n = (piece - bytes).min(len - at);
            cuts.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= piece {
                ends.push(cuts.len());
                bytes = 0;
            }
        }
    }
    if ends.last() != Some(&cuts.len()) && !cuts.is_empty() {
        ends.push(cuts.len());
    }
    (cuts, ends)
}

/// A piece of work of pairs: the words of the copy's runs `ranges` that are whole words, as pairs of offset and value from
/// `to` on.
struct PairWork {
    /// The copy's CPU side.
    from: usize,
    /// Which copy's ranges (an index of `Copying::held`) and which of them.
    copy: usize,
    ranges: std::ops::Range<usize>,
    to: usize,
}

/// What a submission's take puts into its memory: the pairs (one piece of work each) and the moves cut in pieces, as the
/// numbers of one batch of threads. It owns what the pieces read (the ranges), and the addresses it holds are the
/// copies' CPU sides and the memory of the submission, which the caller keeps until the batch is joined.
struct Copying<'a> {
    held: Vec<std::borrow::Cow<'a, [(usize, usize)]>>,
    work: Vec<PairWork>,
    /// All the moves in order (from, to, bytes), and where each piece of work of them ends in it.
    cuts: Vec<(usize, usize, usize)>,
    ends: Vec<usize>,
}

impl Copying<'_> {
    /// The numbers of the batch: the pairs first, then the pieces of moves.
    fn count(&self) -> usize {
        self.work.len() + self.ends.len()
    }

    /// Number `i` of the batch.
    fn run(&self, i: usize) {
        let pairs = self.work.len();
        if i < pairs {
            return self.pair(i);
        }
        let k = i - pairs;
        let from = if k == 0 { 0 } else { self.ends[k - 1] };
        for &(src, dst, len) in &self.cuts[from..self.ends[k]] {
            // SAFETY: as `crate::shadow::copy_all`: ranges of a copy's mapping and of the memory, which do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
    }

    /// The pairs of piece of work `i`.
    fn pair(&self, i: usize) {
        let w = &self.work[i];
        let mut to = w.to as *mut [u32; 2];
        for &(a, b) in self.held[w.copy][w.ranges.clone()].iter().filter(|r| short(r.0, r.1 - r.0)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which the thread that asked, and waits for the join,
                // alone writes in these ranges) and inside the memory, which has room for every pair, a piece of work's
                // behind the last one's.
                unsafe {
                    let word = ((w.from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    }
}

/// Where each copy's bytes go in the submission's memory: per copy its runs (those of the records first, then one for each
/// range that is not a few words) and where its pairs begin and how many there are; and the memory's size in all.
fn layout(held: &[std::borrow::Cow<'_, [(usize, usize)]>], ring: Vec<Vec<Run>>) -> (Vec<Copy>, u64) {
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(held.len());
    for (ranges, mut runs) in held.iter().zip(ring) {
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            runs.push(Run { at: a, source: 0, from: at, n: b - a });
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    (copies, at)
}

/// What is to be copied, from `layout`: the moves (from, to, bytes: the runs that are read from the copies' CPU sides,
/// `sources[i]` being copy `i`'s) and the pieces of work of pairs; `memory` is the address of the submission's memory.
fn copy_work(
    held: &[std::borrow::Cow<'_, [(usize, usize)]>],
    copies: &[Copy],
    sources: &[usize],
    memory: usize,
) -> (Vec<(usize, usize, usize)>, Vec<PairWork>) {
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<PairWork> = Vec::new();
    for (i, ((ranges, copy), &from)) in held.iter().zip(copies).zip(sources).enumerate() {
        moves.extend(copy.runs.iter().filter(|r| r.source == 0).map(|r| (from + r.at, memory + r.from as usize, r.n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory + copy.pairs.0 as usize;
        for (k, part) in ranges.chunks(RUNS_AT_A_TIME).enumerate() {
            let words: usize = part.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                let first = k * RUNS_AT_A_TIME;
                work.push(PairWork { from, copy: i, ranges: first..first + part.len(), to });
                to += words * 8;
            }
        }
    }
    (moves, work)
}

/// A take whose copying is begun and not joined (`VICTORY_CARD_BEFORE_PIPE`): the caller records the list that sends the
/// bytes meanwhile, and [`Taking::finish`] before the list goes anywhere and before anything may write the copies again.
pub(super) struct Taking<'a> {
    // (Dropped in this order: the join first, then what the pool calls.)
    begun: Option<crate::land::Begun>,
    _call: Box<dyn Fn(usize) + Sync + 'a>,
    _job: Box<Copying<'a>>,
    began: std::time::Instant,
}

impl Taking<'_> {
    /// The copying is done when this returns: every byte of the take is in the submission's memory.
    pub(super) fn finish(mut self) {
        let site = crate::host::waits::at(crate::host::waits::Site::Send);
        let waited = std::time::Instant::now();
        if let Some(begun) = self.begun.take() {
            let joined = begun.finish();
            drop(site);
            let us = |d: std::time::Duration| d.as_micros() as u64;
            super::pipe::finished(joined.by_caller, joined.waited_ns / 1000, us(waited.elapsed()), us(self.began.elapsed()));
        }
    }
}

/// Takes what `dirty` sends up out of the CPU sides. With `pipe` (`VICTORY_CARD_BEFORE_PIPE`), the copying of a take that
/// is more than a few bytes goes to the threads and is given back as a [`Taking`]: the bytes are in the memory only
/// after its `finish`, and the layout (what `Own` says of where each run lies) is the same.
pub(super) fn take<'a>(
    host: &Host,
    dirty: &'a [(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    mut recorded: Vec<Vec<direct::Rec>>,
    pipe: bool,
) -> Option<(Own, Option<Taking<'a>>)> {
    let began = std::time::Instant::now();
    pass(host)?;
    // (Read once: a submission whose bytes cross on the copy queue, or are in the card's memory, reads them as one buffer.)
    let staging = stage::on() && !on_card();
    let from_records = direct::usable(staging || on_card());
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    // What each copy sends from its CPU side (the ranges of its dirty list that no record holds), and the runs that are read
    // from the records of upload memory the refreshes wrote ([`direct`]).
    let mut chunks: Vec<std::sync::Arc<direct::Chunk>> = Vec::new();
    let mut held: Vec<std::borrow::Cow<'a, [(usize, usize)]>> = Vec::with_capacity(dirty.len());
    let mut ring: Vec<Vec<Run>> = Vec::with_capacity(dirty.len());
    let (mut ring_bytes, mut ring_runs) = (0u64, 0u64);
    for (i, (_, ranges)) in dirty.iter().enumerate() {
        let recs = recorded.get_mut(i).filter(|recs| from_records && !recs.is_empty());
        let Some(recs) = recs else {
            held.push(std::borrow::Cow::Borrowed(ranges.as_slice()));
            ring.push(Vec::new());
            continue;
        };
        let (mine, runs) = direct::sources(ranges, recs, &mut chunks, |a, b| short(&(a, b)));
        for run in &runs {
            ring_bytes += run.n as u64;
        }
        ring_runs += runs.len() as u64;
        held.push(std::borrow::Cow::Owned(mine));
        ring.push(runs);
    }
    // The records are let go of: those the submission reads from are held by `chunks`, the others, if they were the last to
    // hold a chunk, make it spare (nothing in the air reads what no one holds).
    for rec in recorded.into_iter().flatten() {
        direct::pool().release(rec.chunk);
    }
    let (copies, at) = layout(&held, ring);
    if at == 0 && ring_runs == 0 {
        return None;
    }
    let memory = memory(host, at.max(16))?;
    let sources: Vec<usize> = dirty.iter().map(|(shadow, _)| shadow.card_data() as usize).collect();
    let (moves, work) = copy_work(&held, &copies, &sources, memory.data);
    let (bytes, runs) = (moves.iter().map(|m| m.2 as u64).sum::<u64>(), moves.len() as u64);
    let site = crate::host::waits::at(crate::host::waits::Site::Send);
    STATS[0].fetch_add(bytes + ring_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(runs + ring_runs, Ordering::Relaxed);
    crate::crit::sends::sent_up(bytes + ring_bytes, runs + ring_runs);
    direct::STATS[2].fetch_add(ring_runs, Ordering::Relaxed);
    direct::STATS[3].fetch_add(ring_bytes, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    let mut taking = None;
    if lean_card() && bytes > LEAN_MOVES {
        // The pairs and the copies in one batch of the threads that write the pairs: a submission sends up some
        // 3 MB (44 MB a frame, 15 submissions), under what went to threads (4 MB), so it was the
        // submitting thread's own, into memory the card reads and the bus is written through.
        let (cuts, ends) = pieces(moves, MOVE_PIECE);
        crate::host::waits::units(work.len(), ends.len(), bytes);
        let job = Box::new(Copying { held, work, cuts, ends });
        if pipe && !staging {
            // Begun here and joined by the caller after it has recorded the list. (The batch calls `run` through the
            // address of the boxed job, which does not move; `Taking` drops the join before the job.)
            let at = &*job as *const Copying<'a> as usize;
            let call: Box<dyn Fn(usize) + Sync + 'a> = Box::new(move |i| {
                // SAFETY: the job is alive until the batch is joined (`Taking`'s fields drop in that order).
                unsafe { (*(at as *const Copying<'a>)).run(i) }
            });
            // SAFETY: `call` and the job live in the returned `Taking`, past the join, and are not moved (boxes).
            let begun = unsafe { crate::land::begin_send(job.count(), &*call) };
            taking = Some(Taking { begun: Some(begun), _call: call, _job: job, began: std::time::Instant::now() });
            super::pipe::begun();
        } else {
            crate::land::each_under(job.count(), &|i| job.run(i));
        }
    } else {
        // (The moves are copied by `copy_all`: on threads of the wide pool if they are many.)
        let job = Copying { held, work, cuts: Vec::new(), ends: Vec::new() };
        crate::host::waits::units(job.work.len(), moves.len(), bytes);
        crate::land::each_under(job.work.len(), &|i| job.pair(i));
        crate::shadow::copy_all(moves);
    }
    drop(site);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    // The bus leg on the copy queue, started now: the sync list is recorded
    // while the bytes cross (read once, so that each submission decides
    // alone: `VICTORY_AB`). Not for memory in the card's own (`on_card`).
    let staged = if staging { stage::stage(&host.device, &memory.buffer, at) } else { None };
    Some((Own { memory, copies, staged, chunks }, taking))
}

/// The move that a copy's buffer is given at the end of the sends, from `state` (what the sends left it in, `None` if they did
/// not touch it): to the state compute shaders read it in if its twin hashes it; with `fold`, from the copy destination it
/// was promoted to and nothing moved out of (which decays to the common state when a call of its own ends, and must not
/// be found in by the lists that follow in the same call) to the common state. A buffer in an explicit state keeps it
/// across calls, as before.
fn leave(
    state: Option<D3D12_RESOURCE_STATES>,
    hashed: bool,
    sent: bool,
    fold: bool,
) -> Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)> {
    let was = state.filter(|_| sent)?;
    if hashed {
        return Some((was, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    }
    (fold && was == D3D12_RESOURCE_STATE_COPY_DEST).then_some((was, D3D12_RESOURCE_STATE_COMMON))
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders. With `fold` (the list goes in the call of the submission's own lists,
    /// `VICTORY_SYNC_FOLD`) a buffer left in the copy destination state it was promoted to, which would decay to the
    /// common state at the end of a call of its own, is moved there ([`leave`]).
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        stamps: Option<usize>,
        fold: bool,
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        // Where the bytes are read from: the stage in video memory (it is in
        // the common state when this list begins and when it ends, as the
        // copy queue needs it), or the submission's upload memory.
        let source = self.staged.as_ref().map_or(&self.memory.buffer, Staged::buffer);
        let source_states = D3D12_RESOURCE_STATE_COPY_SOURCE | read;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        if let Some(staged) = &self.staged {
            // SAFETY: the caller's; a live buffer.
            unsafe {
                list.ResourceBarrier(&[transition(staged.buffer(), D3D12_RESOURCE_STATE_COMMON, source_states)]);
            }
            last.push(transition(staged.buffer(), source_states, D3D12_RESOURCE_STATE_COMMON));
        }
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            crate::drvcall::count(crate::drvcall::K::CopyBuffer, copy.runs.len() as u64);
            for run in &copy.runs {
                let from = match run.source {
                    0 => source,
                    k => self.chunks[k as usize - 1].buffer.as_ref().expect("a chunk of upload memory has its buffer"),
                };
                // SAFETY: the caller's; live buffers (the chunks are held by `self`), ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, run.at as u64, from, run.from, run.n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = if lean_card() { shadow.has_before() } else { shadow.card_sides().is_some_and(|(_, before, _)| before.is_some()) };
            if let Some((was, to)) = leave(state, hashed, !copy.runs.is_empty() || copy.pairs.1 > 0, fold) {
                last.push(transition(&shadow.buffer, was, to));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            // (`VICTORY_CARD_SPANS=1`: the copies are over, the scatter and the barriers follow.)
            host.pass_stamp(list, stamps, 5);
            if !first.is_empty() {
                crate::drvcall::count(crate::drvcall::K::BarrierCall, 1);
                crate::drvcall::count(crate::drvcall::K::Barrier, first.len() as u64);
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                crate::drvcall::count(crate::drvcall::K::BarrierCall, 1);
                crate::drvcall::count(crate::drvcall::K::Barrier, last.len() as u64);
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The drawing queue stands behind the copy of the bytes to their stage,
    /// if they cross on the copy queue. Before the list that reads them.
    pub(super) fn wait(&self, queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
        match &self.staged {
            Some(staged) => staged.wait(queue),
            None => Ok(()),
        }
    }

    /// Whether the bytes cross on the copy queue (the drawing queue stands behind a wait for them).
    #[cfg(feature = "diagnostics")]
    pub(super) fn crosses_on_copy_queue(&self) -> bool {
        self.staged.is_some()
    }

    /// Whether the bytes cross on the copy queue (the call that holds the list that reads them waits for them first).
    pub(super) fn staged(&self) -> bool {
        self.staged.is_some()
    }

    /// The memory (and the stage, and the chunks), to be kept until the submission has run.
    pub(super) fn memory(mut self) -> Memory {
        self.memory.staged = self.staged.take();
        self.memory.chunks = std::mem::take(&mut self.chunks);
        self.memory
    }
}

#[cfg(test)]
mod piece_tests {
    use super::pieces;

    /// The pieces hold every byte of every move once, in order, in works of about the size, the last the rest.
    #[test]
    fn moves_cut_into_pieces_hold_the_same_bytes() {
        let mut seed = 99u64;
        let mut random = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        for _ in 0..500 {
            let moves: Vec<(usize, usize, usize)> = (0..random(40)).map(|i| (1_000_000 * (i + 1), 90_000_000 + 700_000 * i, random(1000))).collect();
            let piece = 1 + random(700);
            let (cuts, ends) = pieces(moves.clone(), piece);
            // The same bytes, once each, in order.
            let mut want = Vec::new();
            for &(s, d, n) in &moves {
                want.extend((0..n).map(|k| (s + k, d + k)));
            }
            let got: Vec<(usize, usize)> = cuts.iter().flat_map(|&(s, d, n)| (0..n).map(move |k| (s + k, d + k))).collect();
            assert_eq!(got, want);
            // Works end in order, cover all, and none but the last is under the size.
            assert!(ends.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(ends.last().copied().unwrap_or(0), cuts.len());
            let mut from = 0;
            for (k, &end) in ends.iter().enumerate() {
                let bytes: usize = cuts[from..end].iter().map(|c| c.2).sum();
                assert!(bytes <= piece && (bytes == piece || k + 1 == ends.len()), "{bytes} of {piece}");
                from = end;
            }
        }
    }
}

#[cfg(test)]
mod leave_tests {
    use super::*;

    const DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const WRITE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const COMMON: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COMMON;

    /// Without the fold the moves are those there always were: a hashed copy goes to the read state, nothing else moves.
    #[test]
    fn the_sends_leave_the_buffers_as_they_did_before_the_fold() {
        for state in [None, Some(DEST), Some(WRITE)] {
            for hashed in [false, true] {
                for sent in [false, true] {
                    let before = state.filter(|_| hashed && sent).map(|was| (was, READ));
                    assert_eq!(leave(state, hashed, sent, false), before);
                }
            }
        }
    }

    /// With the fold a buffer the sends promoted to the copy destination and left there goes to the common state, where a call of
    /// its own would have left it; one in an explicit state, or hashed, or not sent to, is as without the fold.
    #[test]
    fn a_folded_sync_list_puts_the_buffers_it_promoted_back_in_the_common_state() {
        assert_eq!(leave(Some(DEST), false, true, true), Some((DEST, COMMON)));
        assert_eq!(leave(Some(DEST), true, true, true), Some((DEST, READ)));
        assert_eq!(leave(Some(DEST), false, false, true), None);
        assert_eq!(leave(Some(WRITE), false, true, true), None);
        assert_eq!(leave(None, false, true, true), None);
        assert_eq!(leave(Some(WRITE), true, true, true), Some((WRITE, READ)));
    }
}

#[cfg(test)]
mod copying_tests {
    use super::*;
    use std::borrow::Cow;

    struct Random(u64);

    impl Random {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n.max(1)
        }
    }

    /// Copies' CPU sides and, for each, ranges (offsets, in order, apart, whole words): runs of a few words (pairs) and long
    /// ones (moves), as the dirty ranges of a frame are.
    fn scene(random: &mut Random) -> (Vec<Vec<u8>>, Vec<Vec<(usize, usize)>>) {
        let copies = 1 + random.next(4);
        let mut sides = Vec::new();
        let mut ranges = Vec::new();
        for _ in 0..copies {
            let len = 4096 * (1 + random.next(200));
            sides.push((0..len).map(|_| random.next(256) as u8).collect::<Vec<u8>>());
            let mut at = 4 * random.next(64);
            let mut list = Vec::new();
            while at + 8 < len && list.len() < 6000 {
                let n = if random.next(10) < 7 { 4 * (1 + random.next(64)) } else { 4 * (1 + random.next(40_000)) };
                let to = (at + n).min(len);
                if to > at {
                    list.push((at, to));
                }
                at = to + 4 * (1 + random.next(300));
            }
            ranges.push(list);
        }
        (sides, ranges)
    }

    /// What the take puts in the memory, by the model: each long range's bytes where its run says, and each whole-word run as
    /// pairs of offset and value, in order, where the copy's pairs begin.
    fn expected(sides: &[Vec<u8>], held: &[Cow<'_, [(usize, usize)]>], copies: &[Copy], size: usize) -> Vec<u8> {
        let mut memory = vec![0u8; size];
        for ((side, ranges), copy) in sides.iter().zip(held).zip(copies) {
            for run in copy.runs.iter().filter(|r| r.source == 0) {
                memory[run.from as usize..run.from as usize + run.n].copy_from_slice(&side[run.at..run.at + run.n]);
            }
            let mut to = copy.pairs.0 as usize;
            for &(a, b) in ranges.iter().filter(|r| short(r.0, r.1 - r.0)) {
                for offset in (a..b).step_by(4) {
                    memory[to..to + 4].copy_from_slice(&(offset as u32).to_le_bytes());
                    memory[to + 4..to + 8].copy_from_slice(&side[offset..offset + 4]);
                    to += 8;
                }
            }
        }
        memory
    }

    /// The copying begun on the threads and joined after the caller's own work makes the bytes the model says, those the
    /// copying done in place makes, whatever the number of copies, runs and pieces.
    #[test]
    fn the_begun_copying_makes_the_bytes_of_the_one_done_in_place() {
        let mut random = Random(0x5eed_cafe_1234_5678);
        for round in 0..60 {
            let (sides, ranges) = scene(&mut random);
            let held: Vec<Cow<'_, [(usize, usize)]>> = ranges.iter().map(|r| Cow::Borrowed(r.as_slice())).collect();
            let (copies, size) = layout(&held, (0..held.len()).map(|_| Vec::new()).collect());
            let size = size as usize + 64;
            let sources: Vec<usize> = sides.iter().map(|s| s.as_ptr() as usize).collect();
            let want = expected(&sides, &held, &copies, size);
            let piece = [1usize << 10, 8 << 10, MOVE_PIECE][random.next(3)];
            for begun in [false, true] {
                // (Words: the pairs are written as `[u32; 2]`, which the memory of a submission is aligned for.)
                let mut words = vec![0u64; size.div_ceil(8)];
                let base = words.as_mut_ptr() as usize;
                let (moves, work) = copy_work(&held, &copies, &sources, base);
                let (cuts, ends) = pieces(moves, piece);
                let job = Copying { held: held.clone(), work, cuts, ends };
                if begun {
                    let call = |i: usize| job.run(i);
                    // SAFETY: `call` and `job` live past the join.
                    let batch = unsafe { crate::land::begin_send(job.count(), &call) };
                    // (The caller's own work: it writes nowhere the pool does.)
                    std::thread::yield_now();
                    batch.finish();
                } else {
                    (0..job.count()).for_each(|i| job.run(i));
                }
                // SAFETY: `words` holds `size` bytes and nothing writes them any more (the join is over).
                let memory = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
                assert!(memory == want.as_slice(), "round {round} begun {begun}: the bytes differ from the model");
            }
        }
    }

    /// The layout is the same for the same ranges whoever copies (the list that sends the bytes is recorded from it before
    /// the copying is joined): every run lies inside the memory, the runs and pairs of the copies do not overlap.
    #[test]
    fn the_runs_and_pairs_of_the_copies_lie_apart_inside_the_memory() {
        let mut random = Random(0x1234_9876_abcd_ef01);
        for _ in 0..100 {
            let (_, ranges) = scene(&mut random);
            let held: Vec<Cow<'_, [(usize, usize)]>> = ranges.iter().map(|r| Cow::Borrowed(r.as_slice())).collect();
            let (copies, size) = layout(&held, (0..held.len()).map(|_| Vec::new()).collect());
            let mut spans: Vec<(u64, u64)> = Vec::new();
            for copy in &copies {
                spans.extend(copy.runs.iter().map(|r| (r.from, r.from + r.n as u64)));
                spans.push((copy.pairs.0, copy.pairs.0 + u64::from(copy.pairs.1) * 8));
            }
            spans.retain(|s| s.0 != s.1);
            spans.sort_unstable();
            assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "two runs overlap in the memory");
            assert!(spans.last().is_none_or(|s| s.1 <= size));
        }
    }
}

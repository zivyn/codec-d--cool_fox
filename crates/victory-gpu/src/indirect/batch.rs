//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 256;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// Where in a job's place the 64-bit word is that says whether the clamped record runs any work (1) or none (0): after
/// the commands of a folded run's execution, which fill 52 bytes at most, and 8-byte aligned as predication wants.
/// `SOURCE` writes it (`PREDICATE`); `VICTORY_INDIRECT_PREDICATE` makes the execution depend on it.
pub(crate) const PREDICATE: u64 = 56;
/// The operation `SetPredication` is given for that word. D3D12 enables the predication, which leaves out the commands
/// under it, when the word matches the operation: `EQUAL_ZERO` leaves them out while the word is 0 (a record that runs no
/// work), `NOT_EQUAL_ZERO` the other way round (REVIEW53: the execution had `NOT_EQUAL_ZERO` with this word at 1 for "runs
/// work", so it left out every execution that did something and ran the empty ones).
pub(crate) const PREDICATION_OP: D3D12_PREDICATION_OP = D3D12_PREDICATION_OP_EQUAL_ZERO;
/// The bytes of a clamped record's place in the scratch buffer: room for
/// the record (at most 5 words) and the root arguments a folded execution's
/// command sets in front of it (`VICTORY_INDIRECT_FOLD`: up to 11 to 13
/// words; it was 32 bytes, and the dwords of the user data that differ
/// between the objects, with the heap slots of their views, filled it).
pub(crate) const SLOT: u32 = 64;
/// Where the root arguments of folded executions are in the table's memory
/// (`VICTORY_INDIRECT_FOLD`): after the jobs, [`SLOT`] bytes per job, the
/// words the job puts in front of its record in its place.
pub(crate) const PREFIXES: u64 = TABLE;
/// The bytes of the table with those: what is asked of upload memory.
pub(crate) const MEMORY: u64 = TABLE + JOBS as u64 * SLOT as u64;
/// The source buffers a pass can read.
pub(crate) const SOURCES: usize = 4;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// The count, 12 bytes of nothing, then per job: source (bits 0-1), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; the
// words (0-15) put in front of the record there, from `PREFIXES`.
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
// Where a folded job's words are (`PREFIXES`), 64 bytes a job (`SLOT`).
static const uint PREFIXES = 4112;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
// The executions of the group that run no work after the clamp, and all of them (`EMPTY`, `PREDICATE`).
groupshared uint empty_n;
groupshared uint total_n;
// Where in a job's place the word is that says whether its record runs work (`PREDICATE`).
static const uint PREDICATE = 56;
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        empty_n = 0;
        total_n = 0;
    }
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            if (record[0] > 65535u) {
                record[0] = 0;
                record[1] = 0;
                record[2] = 0;
            }
            asked = record[0];
            record[1] = min(record[1], 1u);
            record[2] = min(record[2], 1u);
            cost = record[0] * record[1] * record[2] * 128u;
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    // What the record asks for after the clamp and the budget: a record that runs no work is told in the word
    // after its slot's commands (`PREDICATE`), which `ExecuteIndirect` can be predicated on, and counted in the
    // budget's words 5 and 6 (executions that ran nothing, executions) for the log.
    uint work = 0;
    if (active) {
        if (fits[gi] == 0) {
            record[0] = 0;
            record[1] = 0;
            if (kind > 1) {
                record[2] = 0;
            }
        }
        if (kind <= 1) {
            work = (record[0] != 0 && record[1] != 0) ? 1u : 0u;
        } else {
            work = (record[0] != 0 && record[1] != 0 && record[2] != 0) ? 1u : 0u;
        }
        uint was;
        InterlockedAdd(total_n, job.x >> 16, was);
        if (work == 0) {
            InterlockedAdd(empty_n, job.x >> 16, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && total_n > 0) {
        uint was;
        budget.InterlockedAdd(20, empty_n, was);
        budget.InterlockedAdd(24, total_n, was);
    }
    if (!active) {
        return;
    }
    dst_args.Store2(job.z + PREDICATE, uint2(work, 0));
    // A folded execution's command: the root arguments it sets, then the record.
    uint prefix = job.w & 15u;
    for (uint p = 0; p < prefix; p++) {
        dst_args.Store(job.z + p * 4, jobs.Load(PREFIXES + id.x * 64 + p * 4));
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + prefix * 4 + s * 4, record[s]);
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// How many executions each job is charged for so far.
    times: Vec<u32>,
    /// The job of a record (source, offset, kind).
    known: std::collections::HashMap<(u32, u32, u32), u32>,
    /// Where the jobs it has are counted for the list, if the list packs its batches (`VICTORY_TRIM_PLACES`): the next
    /// batch of the recording begins after them.
    counted: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
}

impl Table {
    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table { at: at as usize, base, sources, ..Table::default() }
    }

    /// This table tells `jobs` how many jobs it has, each time it adds one.
    pub(crate) fn counting(mut self, jobs: std::sync::Arc<std::sync::atomic::AtomicU32>) -> Table {
        self.counted = Some(jobs);
        self
    }

    /// A job was added: `n` jobs now.
    fn counted(&self, n: u32) {
        if let Some(jobs) = &self.counted {
            jobs.store(n, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind);
        let table = self.at as *mut u32;
        let place = |i: u32| u64::from(self.base + i * SLOT);
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word of the table ([`Table::new`]).
            unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, self.times[i as usize])) };
            return Some(place(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        self.counted(i + 1);
        Some(place(i))
    }

    /// As [`Table::place`], for a record that executions folded into one
    /// read (`VICTORY_INDIRECT_FOLD`): always a job of its own, charged for
    /// that one execution, which no other execution shares: the place holds
    /// root arguments in front of the record once the run is made
    /// ([`fold_words`]), so only the run's own command reads it. The places
    /// of a run lie one [`SLOT`] after the other when nothing else added a
    /// job between them.
    pub(crate) fn place_unique(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        let table = self.at as *mut u32;
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        self.counted(i + 1);
        Some(u64::from(self.base + i * SLOT))
    }

    /// How many more jobs fit.
    pub(crate) fn room(&self) -> u32 {
        JOBS - self.times.len() as u32
    }

    /// Where the table is in upload memory and the place of its first
    /// record, for [`fold_words`].
    pub(crate) fn memory(&self) -> (usize, u32) {
        (self.at, self.base)
    }
}

/// Puts `words` in front of the record of the job whose place is `at` in the
/// scratch buffer of the table at `memory` whose first place is `base`: the
/// pass stores them there before the record, which follows them
/// ([`SOURCE`]), as the root arguments of the command a run of executions
/// became. `memory` is [`Table::memory`].
///
/// # Safety
/// The table is live and the pass has not run: it is mapped upload memory
/// of [`MEMORY`] bytes, and `at` is the place of a job it holds
/// ([`Table::place_unique`]); `words` are at most `SLOT / 4` less the
/// words of the record.
pub(crate) unsafe fn fold_words(memory: usize, base: u32, at: u64, words: &[u32]) {
    let i = ((at - u64::from(base)) / u64::from(SLOT)) as usize;
    let table = memory as *mut u32;
    // SAFETY: the caller's: the job and its 32 bytes of words are in the memory.
    unsafe {
        table.add(4 + 4 * i + 3).write_volatile(words.len() as u32);
        let to = table.add(PREFIXES as usize / 4 + i * (SLOT as usize / 4));
        for (w, &word) in words.iter().enumerate() {
            to.add(w).write_volatile(word);
        }
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes), before what reads
/// the clamped records.
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    // (`VICTORY_GPU_CENSUS=1`: stamps before the wait, behind it and behind the pass, `host::gpucensus`.)
    let census = crate::host::gpucensus::mark(crate::host::gpucensus::class::BATCH);
    unsafe {
        crate::host::gpucensus::stamp(l, census, 0);
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        crate::host::gpucensus::stamp(l, census, 1);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        l.ResourceBarrier(&[after]);
        crate::host::gpucensus::stamp(l, census, 2);
    }
}

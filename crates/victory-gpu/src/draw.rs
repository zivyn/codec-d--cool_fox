//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use crate::descriptor::usage::Stage;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
    // The same, by descriptor number straight to the entry (`NO_ENTRY`: none), up to `DENSE_MOST` descriptors; empty
    // when the numbers reach past that (`VICTORY_PLAN_DENSE`: `entry_by` takes this in place of the search).
    dense: Vec<u32>,
    // The descriptors only the program's windows read (`HostShader::bindless`): their views are not made for it
    // (`VICTORY_BINDLESS_HOST=2`).
    skip: Vec<u32>,
    // The program reads this table as an overlay (`victory_shader::emit::USER_TABLE_OVERLAY`, `draw/overlay.rs`).
    overlay: bool,
    // The program reads this table only at the entries it names (`HostShader::sparse`): a table made afresh for a
    // call needs only those made (`VICTORY_SPARSE_TABLES`, `draw/sparse.rs`).
    sparse: bool,
}

impl TablePlan {
    pub(crate) fn new(
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        bindless: &[(u8, u32)],
        user_data: &[victory_shader::emit::UserData],
    ) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                dense: Vec::new(),
                skip: Vec::new(),
                sparse: false,
                overlay: user_data
                    .iter()
                    .any(|w| w.slot == slot && w.root == RootType::Other(victory_shader::emit::USER_TABLE_OVERLAY)),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
            group.dense = dense_of(&group.by_descriptor);
            // A descriptor is skipped when every declaration at it is an SRV that only windows read.
            let mut skip: Vec<u32> = group
                .entries
                .iter()
                .filter(|u| u.kind == ResourceType::Srv && bindless.contains(&(u.slot, u.table_offset_dwords)))
                .map(|u| u.table_offset_dwords / 8)
                .collect();
            skip.sort_unstable();
            skip.dedup();
            skip.retain(|&d| {
                group
                    .entries
                    .iter()
                    .filter(|u| u.table_offset_dwords / 8 == d)
                    .all(|u| u.kind == ResourceType::Srv && bindless.contains(&(u.slot, u.table_offset_dwords)))
            });
            group.skip = skip;
        }
        Self { groups, direct }
    }

    /// The groups of the root slots `slots` (`HostShader::sparse`) read only at the entries they name. Not a group
    /// whose views are picked by an index from root state (`indexed`: the entries a call picks are not in the list).
    pub(crate) fn with_sparse(mut self, slots: &[u8]) -> Self {
        for group in &mut self.groups {
            group.sparse = slots.contains(&group.slot) && group.indexed.is_empty();
        }
        self
    }
}

/// No entry at a descriptor of [`TableGroup::dense`].
const NO_ENTRY: u32 = u32::MAX;

/// The most descriptors a group's dense table spans (a table of descriptors past it keeps the search).
const DENSE_MOST: u32 = 4096;

/// `by_descriptor` (sorted by descriptor number, one item each) laid out by number.
fn dense_of(by_descriptor: &[(u32, usize)]) -> Vec<u32> {
    let Some(&(last, _)) = by_descriptor.last() else {
        return Vec::new();
    };
    if last >= DENSE_MOST {
        return Vec::new();
    }
    let mut dense = vec![NO_ENTRY; last as usize + 1];
    for &(descriptor, entry) in by_descriptor {
        dense[descriptor as usize] = entry as u32;
    }
    dense
}

/// How a table made afresh is made (`VICTORY_REMAKE_NAMED`): 0 every slot of its span (as the title's table has them), 1
/// the tables that reach past the host's slots only the descriptors the program names, 2 every table so. Only for a
/// program that reads the table by those descriptors alone (no index it computes, no overlay).
fn remake_named() -> u8 {
    crate::ab::live_value!("VICTORY_REMAKE_NAMED", u8, |text| match text {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether a group answers `entry` from its dense table (`VICTORY_PLAN_DENSE`, on unless `=0`; the A/B flips it at any
/// instant: both answers are the same entry).
fn plan_dense() -> bool {
    crate::ab::live_value!("VICTORY_PLAN_DENSE", bool, crate::ab::unless_zero)
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    /// [`TableGroup::entry`], by the dense table when `dense` says so and the group has one: one load for the
    /// descriptors of a table that the draw's loops ask about one after another (the search was 1 to 2 % of the
    /// translators' time).
    #[inline]
    fn entry_by(&self, descriptor: u32, dense: bool) -> Option<&UsedResource> {
        if dense && !self.dense.is_empty() {
            return match self.dense.get(descriptor as usize) {
                Some(&at) if at != NO_ENTRY => Some(&self.entries[at as usize]),
                _ => None,
            };
        }
        self.entry(descriptor)
    }

    /// How many of the descriptors below `n` the group names.
    fn named_below(&self, n: u32) -> u32 {
        self.by_descriptor.iter().take_while(|d| d.0 < n).count() as u32
    }

    /// A hash of which descriptors below `n` the group names: a table made for the program that names these only
    /// (`VICTORY_REMAKE_NAMED`) is found again by the key only for a program that names the same.
    fn named_hash(&self, n: u32) -> u64 {
        let mut h = RecordHash::default();
        for &(d, _) in self.by_descriptor.iter().take_while(|d| d.0 < n) {
            h.add([d, 0x5b1d_0002, 0]);
        }
        h.0
    }

    /// The highest slot of the title's heap this group's entries reach.
    fn last_slot(&self, heap: &crate::descriptor::Heap, table: u64) -> Option<u32> {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => Some(i),
            None => self.entries.iter().filter_map(|u| index_at(u.table_offset_dwords)).max(),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

/// The bytes the texture passes of this frame have uploaded (all threads: the shards of a bake's pass add to it too).
static SPENT: AtomicU64 = AtomicU64::new(0);

/// What the loop of the texture pass reads of the pass that sets it up (`State::heap_textures_pass`), the same for
/// every shard of a bake's pass.
#[derive(Clone, Copy)]
struct SlotsCx<'a> {
    frame: u64,
    most: u64,
    span: std::time::Duration,
    bytes_at_most: u64,
    required: bool,
    baking: bool,
    clock: u64,
    upload_backlog: usize,
    onscreen: &'a std::collections::HashSet<u32>,
    aged: &'a std::collections::HashSet<u32>,
    bake_ahead: bool,
    began: std::time::Instant,
    room: bool,
}

/// How the loop of the texture pass ended: whether every slot it was given was served, where it was when it stopped
/// (one past the slot, as `at_now` counted), and whether the host device was gone (the pass then returns false).
struct SlotsEnd {
    served: bool,
    at_now: usize,
    removed: bool,
}

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether the pass ahead of a decoration bake sends the first uploads of the textures it makes to the threads that
/// upload ahead of the lists, and waits for them once at its end (`VICTORY_BAKE_ASYNC=1`, off; live in the A/B).
///
/// The pass ran every upload on the list thread that records the bake draw: the read of title memory, the detile into
/// staging and the copy, one texture after the other (0.3-0.9 ms a megabyte), for as long as `VICTORY_BAKE_TEXTURES_MS`
/// lets it (1,500 ms: the 1.2-1.8 s frames of the opening cutscene, CUT-CHK frames 2563, 2655, 2679 and 2683, which
/// finished some 3,000 of 11,000 due textures each), with the other lists that record a bake draw standing at the
/// same lock. With the switch the list thread makes the host texture and its staging, two threads of ours read,
/// detile and copy on the copy queue while it goes on to the next one, and the bake waits for the uploads it asked
/// for and for no others. The bake sees what it saw: a slot is published only after its copy has run, and what the
/// copy queue cannot take (tabled, not fresh, past its line of bytes) goes into the bake's list as before.
fn bake_async() -> bool {
    crate::ab::live_flag!("VICTORY_BAKE_ASYNC") && crate::texture::ahead::on()
}

/// Whether a slot's first upload goes to the copy queue's threads: the lists' pass does it for a slot shown after its
/// upload (`late`), the pass ahead of a bake with `VICTORY_BAKE_ASYNC` (`bake_ahead`); never a texture draws read
/// through a table (`tabled`), nor one that was not made a moment ago (`fresh`).
fn takes_ahead(late: bool, bake_ahead: bool, tabled: bool, fresh: bool) -> bool {
    (late || bake_ahead) && !tabled && fresh
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `VICTORY_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// `VICTORY_BAKE_ASYNC`: the slots whose first upload went to the copy queue's threads
    /// ([`crate::texture::ahead`]) instead of this list: the upload, the slot, its title record and the key of it.
    /// Published once the upload has run; the pass waits for them at its end, not slot by slot.
    ahead: Vec<(std::sync::Arc<crate::texture::ahead::Job>, u32, u64, u64)>,
    /// `VICTORY_BAKE_CHUNK`: the pass records into the list of the chunk in hand and hands each full one to a thread that
    /// submits it ([`crate::bake_chunks`]); `publish` and `keep` then hold the open chunk's slots only.
    chunks: Option<crate::bake_chunks::Chunker<Box<crate::bake_chunks::ChunkList>>>,
    /// The bytes of staging this pass (or this shard of it, `VICTORY_BAKE_SHARDS`) recorded into its lists.
    bytes: u64,
    /// `VICTORY_BAKE_SHARDS`: what the rounds of the sharded pass did.
    shards: Option<crate::bake_shards::Stats>,
}

/// How long a bake waits for the uploads it sent to the copy queue's threads (`VICTORY_BAKE_ASYNC`). A slot whose
/// upload has not run by then stays on its stand-in, which is what the wait for every upload ahead
/// ([`crate::texture::ahead::drain`], two seconds) does too; a bake that finds them later says so.
const BAKE_AHEAD_WAIT: std::time::Duration = std::time::Duration::from_secs(8);

/// What `State::flush_for_bake` did, in microseconds (BAKE5: the flush is 14 % of a bake's wall, and this says where).
#[derive(Default, Clone, Copy)]
struct FlushParts {
    /// `texture::ahead::drain`: the wait for uploads on the copy queue's threads.
    drain: u64,
    /// The waits for the card's flights (`settle_for_fence`), and how many.
    settle: u64,
    settles: u32,
    /// The views made again, the slots flipped, the look at whether a settle is due, the take of the pending list flips.
    flips: u64,
    /// The pending list flips (items) and how many of them needed an upload of a texture.
    pending_n: u32,
    read_n: u32,
    /// This thread's time for the pending items (all of what follows included).
    pending: u64,
    /// `VICTORY_BAKE_FLUSH_PAR`: this thread's time to plan the groups, its wall time in the groups (they run on the shard
    /// engine's threads and this one), the groups' times summed over threads, the groups, and the time to seal them.
    par_plan: u64,
    par_wall: u64,
    par_sum: u64,
    par_groups: u32,
    par_seal: u64,
    /// `VICTORY_BAKE_DETILE_PAR` in a flush that has no groups of its own: this thread's wall time for the fan-out of the
    /// detiles and what the workers took summed.
    pre_wall: u64,
    pre_sum: u64,
}

/// Where the time of one bake's pass went, in microseconds, and what it did: the line of a slow one.
#[derive(Default)]
struct Parts {
    /// What the flush did.
    flush_parts: FlushParts,
    /// `texture::pre::stats()` and the microseconds the textures' refreshes had taken (`host::PREPARING`) at the bake's start.
    pre_at_start: [u64; 7],
    refresh_at_start: u64,
    /// Waiting for `BAKE_UPLOAD` (another bake's pass).
    locked: u64,
    /// `State::flush_for_bake`: the flights and uploads ahead that the bake's inputs wait for.
    flush: u64,
    /// `State::heap_textures` on the bake's list.
    pass: u64,
    /// The synchronous submission of the bake's list (flights settled, the card's copy), or the settle that stands in for it.
    execute: u64,
    /// The wait for the uploads that went to the copy queue's threads (`VICTORY_BAKE_ASYNC`).
    ahead_wait: u64,
    /// How many slots went there, and how many of them had not run when the wait ended.
    ahead: u64,
    not_there: u64,
    /// `HEAP_TEXTURES` (textures uploaded in all) at the pass's start.
    uploaded_before: u64,
    /// Where the submission's time went (`Host::last_sync_split`: before the plan, the preparation, the call of
    /// `ExecuteCommandLists`, the card with the call in it, the whole call), in microseconds; the staging alive just
    /// before it (the textures' staging objects, the pool's blocks), in MiB.
    split: [u64; 5],
    staged: [u64; 2],
    /// `VICTORY_BAKE_CHUNK`: what the chunks did.
    chunked: Option<crate::bake_chunks::Summary>,
    /// `VICTORY_BAKE_PAR`: microseconds the probe threads spent in the probes (summed), microseconds the pass waited for
    /// them, and the probes asked on more than one thread.
    par: [u64; 3],
    /// `VICTORY_BAKE_SHARDS`: the microseconds this thread spent on other bakes' shards while it waited for the lock, and
    /// what the rounds of this bake's pass did.
    helped: u64,
    shards: Option<crate::bake_shards::Stats>,
}

impl Parts {
    /// A line of the first sixty-four bakes that took 150 ms or more of the list thread, then each sixteenth: the
    /// bake's frame, its total, its parts (they add up to less than the total by the publication), the textures its pass
    /// took (uploaded in all, as `HEAP_TEXTURES` counts, since its start) and how many of them went to the copy queue.
    fn report(&self, frame: u64, total: std::time::Duration, uploaded_now: u64) {
        static SLOW: AtomicU64 = AtomicU64::new(0);
        if total.as_millis() < 150 {
            return;
        }
        let n = SLOW.fetch_add(1, Ordering::Relaxed) + 1;
        if n > 64 && !n.is_multiple_of(16) {
            return;
        }
        let ms = |us: u64| us as f64 / 1e3;
        let chunked = self.chunked.as_ref();
        // The submission's parts: one submission, or the sum of the chunks' (for those, a thread of its own made them
        // while the pass went on; `submit_and_wait_ms` is then the wait at the pass's end).
        let [before, prepare, call, card, whole] = match chunked {
            Some(c) => c.split_ms.map(|v| (v * 1000.0) as u64),
            None => self.split,
        };
        let staged = chunked.map_or(self.staged, |c| [c.peak_staging_live_mb, c.peak_staging_blocks_mb]);
        tracing::info!(
            frame,
            slow_bakes = n,
            total_ms = total.as_secs_f64() * 1e3,
            waited_for_the_lock_ms = ms(self.locked),
            flush_ms = ms(self.flush),
            pass_ms = ms(self.pass),
            submit_and_wait_ms = ms(self.execute),
            before_ms = ms(before),
            prepare_ms = ms(prepare),
            execute_call_ms = ms(call),
            card_ms = ms(card.saturating_sub(call)),
            submit_call_ms = ms(whole),
            staging_live_mb = staged[0],
            staging_blocks_mb = staged[1],
            wait_for_the_copy_queue_ms = ms(self.ahead_wait),
            textures = uploaded_now.saturating_sub(self.uploaded_before),
            on_the_copy_queue = self.ahead,
            not_there_after_the_wait = self.not_there,
            chunks = chunked.map_or(0, |c| c.chunks),
            chunk_mb = chunked.map_or("", |c| c.mb.as_str()),
            chunk_pass_ms = chunked.map_or("", |c| c.pass_ms.as_str()),
            chunk_queued_ms = chunked.map_or("", |c| c.queued_ms.as_str()),
            chunk_submit_ms = chunked.map_or("", |c| c.submit_ms.as_str()),
            ring_wait_ms = chunked.map_or(0.0, |c| c.ring_wait_ms),
            final_wait_ms = chunked.map_or(0.0, |c| c.final_wait_ms),
            peak_chunks_held_mb = chunked.map_or(0, |c| c.peak_held_mb),
            submissions = chunked.map_or(0, |c| c.submissions),
            chunk_lists = chunked.map_or(0, |c| c.lists_made),
            published_early = chunked.map_or(0, |c| c.published_early),
            published_late = chunked.map_or(0, |c| c.published_late),
            chunks_not_waited = chunked.map_or(0, |c| c.unwaited),
            par_probe_busy_ms = ms(self.par[0]),
            par_probe_wall_ms = ms(self.par[1]),
            par_probes = self.par[2],
            "a slow decoration bake: where its time went (VICTORY_BAKE_ASYNC={}, VICTORY_BAKE_CHUNK={}, VICTORY_BAKE_NOWAIT={}, VICTORY_BAKE_PAR={})",
            u8::from(bake_async()),
            crate::bake_chunks::chunk_bytes().map_or(0, |b| b >> 20),
            u8::from(crate::bake_chunks::no_wait()),
            crate::bake_par::threads()
        );
        let f = &self.flush_parts;
        let pre_now = crate::texture::pre::stats();
        let pre = |i: usize| pre_now[i].saturating_sub(self.pre_at_start[i]);
        tracing::info!(
            frame,
            slow_bakes = n,
            flush_ms = ms(self.flush),
            flush_drain_ms = ms(f.drain),
            flush_settle_ms = ms(f.settle),
            flush_settles = f.settles,
            flush_flips_ms = ms(f.flips),
            flush_pending_ms = ms(f.pending),
            flush_pending_items = f.pending_n,
            flush_uploads = f.read_n,
            flush_par_groups = f.par_groups,
            flush_par_plan_ms = ms(f.par_plan),
            flush_par_wall_ms = ms(f.par_wall),
            flush_par_workers_ms = ms(f.par_sum),
            flush_par_seal_ms = ms(f.par_seal),
            flush_detile_wall_ms = ms(f.pre_wall),
            flush_detile_workers_ms = ms(f.pre_sum),
            detile_ahead_workers_ms = ms(pre(0)),
            detile_ahead_textures = pre(1),
            detile_ahead_mb = pre(2) >> 20,
            detile_check_ms = ms(pre(3)),
            detile_check_unchanged = pre(4),
            detile_check_changed = pre(5),
            detile_left_to_submission_already_uploaded = pre(6),
            texture_refresh_all_threads_ms = ms(crate::host::PREPARING[2].load(Ordering::Relaxed).saturating_sub(self.refresh_at_start)),
            "a slow decoration bake: its flush and its detile (VICTORY_BAKE_FLUSH_PAR={}, VICTORY_BAKE_DETILE_PAR={}; the flush is split by what it did, the groups and the detile ahead are what the workers took summed over threads, the check is what the submission spent on the textures a worker had detiled)",
            crate::bake_pre::flush_par(),
            crate::bake_pre::detile_par()
        );
        if let Some(s) = &self.shards {
            let totals = crate::bake_shards::helped_totals();
            tracing::info!(
                frame,
                slow_bakes = n,
                shards_asked = crate::bake_shards::shards(),
                rounds = s.rounds,
                shards_run = s.shards,
                slots = s.slots,
                staged_mb = s.bytes >> 20,
                pass_wall_ms = ms(self.pass),
                rounds_wall_ms = ms(s.wall_us),
                shard_thread_ms = ms(s.sum_us),
                critical_path_ms = ms(s.longest_us),
                thread_time_overlapped_ms = ms(s.saved_us()),
                shards_taken_by_waiters = s.helped,
                waiters_shard_ms = ms(s.helped_us),
                own_wait_used_ms = ms(self.helped),
                plan_ms = ms(s.plan_us),
                seal_ms = ms(s.seal_us),
                shards_by_thread = s.by_text(),
                waiters_all_bakes = format_args!("{}/{:.0}ms/{}polls", totals[0], totals[1] as f64 / 1e3, totals[2]),
                "a slow decoration bake: its shards (VICTORY_BAKE_SHARDS; pass_wall_ms is the pass, shard_thread_ms what the shards took summed over threads)"
            );
        }
    }
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`, on by
/// default through `defaults.rs`; any other value turns it off).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::defaults::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match crate::defaults::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// Whether a dispatch that stores to no buffer leaves the open batch alone (`VICTORY_BATCH_STORES`; off by default).
/// Arguments live in buffers: a dispatch whose program has no store, atomic or scalar-memory write to buffer memory (it
/// writes textures only, or nothing) cannot have changed a record the batch clamped, so the title's wait for it has
/// nothing to wait for on the batch's account and the batch goes on past the wait, where the pass of a new one (two
/// waits of ours, two state changes, a dispatch, the root signature and pipeline set again after it) is saved.
/// Read at each dispatch, so that the A/B can flip it at any instant: a batch is valid in both arms, the switch only
/// decides how soon one is given up.
fn batch_stores() -> bool {
    crate::ab::live_flag!("VICTORY_BATCH_STORES")
}

/// Whether an indirect execution whose record the batched clamp wrote is predicated on the clamp's word that says it runs
/// work (`VICTORY_INDIRECT_PREDICATE`; off by default): one that asks for no group, no vertex or no instance once
/// clamped is then left out by the card's command processor, which has less to do for it than for a command that
/// launches nothing (the title's culling leaves many of its per-object records empty). The word is written by the
/// pass whatever the switch says, so the A/B may flip it at any instant: it is read where an execution is recorded.
pub(crate) fn predicate_on() -> bool {
    crate::ab::live_flag!("VICTORY_INDIRECT_PREDICATE")
}

/// What a recorded dispatch (`stores`: its program can store to buffer memory) does to the batch `open` (`Some(wrote)`
/// when there is one: whether dispatches since it may have written arguments): the batch after it. `mode` is
/// [`batches`], `on` is [`batch_stores`].
fn after_dispatch(mode: u8, on: bool, stores: bool, open: Option<bool>) -> Option<bool> {
    match open {
        None => None,
        Some(_) if on && !stores => open,
        Some(_) if mode == 2 => Some(true),
        Some(_) => None,
    }
}

/// Whether [`after_dispatch`] reads `stores` (and the frame-rate line's count of what left the batch alone): only for an
/// open batch, with the switch on. Otherwise the dispatch's shaders are not looked at.
fn needs_stores(open: Option<bool>, on: bool) -> bool {
    open.is_some() && on
}

/// What a wait of the title (a barrier, a pipeline sync) does to the batch `open`: one that dispatches may have
/// written arguments for is given up, the others stand.
fn after_wait(open: Option<bool>) -> Option<bool> {
    open.filter(|wrote| !wrote)
}

/// Since the last frame-rate line: batches opened, dispatches that left the batch alone because their program stores
/// to no buffer, dispatches that marked it written (or ended it), batches given up at a wait of the title for those.
static BATCH_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// For the frame-rate line: what became of the clamp batches (`VICTORY_BATCH_STORES`).
pub(crate) fn batch_line(frames: f64) {
    let c: Vec<f64> = BATCH_COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().sum::<f64>() == 0.0 {
        return;
    }
    tracing::info!(
        "clamp batches per frame (VICTORY_BATCH_STORES={}): {:.1} opened; with one open, {:.1} dispatches that store to no buffer left it alone, {:.1} that may store marked it written; {:.1} given up at a wait of the title",
        u8::from(batch_stores()),
        c[0],
        c[1],
        c[2],
        c[3],
    );
}

/// What `first_use` is asked about a list's batch: once per recording.
const BATCH_USE: usize = usize::MAX - 0x78;

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The array slice the bound depth view starts at (`crate::shadowdump`).
    #[cfg(feature = "diagnostics")]
    depth_slice: u32,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The dispatches since the title last waited for shader writes, for the draws after them
    /// (`VICTORY_GEOM_LOOK`, `VICTORY_GEOM_BARRIER`: [`crate::geom`]).
    geom: crate::geom::Pending,
    /// The run of executions being made one (`VICTORY_INDIRECT_FOLD`).
    fold: fold::Mode,
    /// The dispatches being made one (`VICTORY_FUSE_RUNS`).
    fuse: fuse::Fuse,
    /// The title's waits for shader writes held for what a command needs
    /// (`VICTORY_PRECISE_BARRIERS`, [`crate::lazy_wait`]).
    lazy: Option<crate::lazy_wait::Lazy>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// With `VICTORY_STATE_FILTER`: what the host list has for each root parameter (graphics, compute) as
    /// `(what, value)`, 0 for nothing known, and for its vertex and index buffers.
    root_shadow: [Vec<(u64, u64)>; 2],
    ia_shadow: IaShadow,
    /// What [`state_filter`] said when this recording first asked: a recording keeps its mode to its end (the shadows
    /// above say what the host list holds only if every call since the start was told to them).
    filter: Option<u8>,
    /// Calls the filter looked at, issued and left out ([`CALLS`]), until the state is dropped.
    calls: [u64; 12],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The base table of each overlaid table group (by the group's address in its plan) in this list
    /// (`draw/overlay.rs`).
    overlays: std::collections::HashMap<usize, overlay::Base, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// What the last [`State::tables`] served as overlays: root parameter, the delta's first slot, the mask.
    overlay_words: Vec<(u8, u32, u32)>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The run of dynamic slots the list hands its tables out of (`VICTORY_DYNAMIC_CHUNK`); the run itself is in
    /// `dynamic`.
    chunk: chunk::Chunk,
    /// The persistent runs this list reads, held until it has run: their slots are given back to the heap's arena with the last
    /// list that holds them (`VICTORY_BINDLESS_RUNS`, `draw/runs.rs`).
    runs: Vec<std::sync::Arc<crate::descriptor::host::PersistRun>>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// The view heap slot the last bind put in the user data of each root
    /// parameter whose SRV is read through the heap
    /// (`victory_shader::emit::USER_ROOT_VIEW_INDEX`), by root parameter.
    view_index: Vec<u32>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// The shader views of table entries this list brought up to date, by the
    /// record (`VICTORY_TABLE_READY`).
    ready: ready::Memo,
}

/// The vertex and index buffers the host list was last given.
#[derive(Default)]
struct IaShadow {
    vertex: Option<(usize, [(u64, u32, u32); 32])>,
    index: Option<(u64, u32, i32)>,
}

/// Whether the host list is told again what it has: 0 always (as before), 1 not, 2 always but counted
/// (`VICTORY_STATE_FILTER`; off by default).
pub(crate) fn state_filter() -> u8 {
    #[cfg(test)]
    {
        let forced = TEST_STATE_FILTER.load(Ordering::Relaxed);
        if forced != u8::MAX {
            return forced;
        }
    }
    crate::ab::live_value!("VICTORY_STATE_FILTER", u8, filter_of)
}

/// What the text of `VICTORY_STATE_FILTER` (none when it is not set) comes to.
fn filter_of(text: Option<&str>) -> u8 {
    match text {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

#[cfg(test)]
static TEST_STATE_FILTER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// A hash of root constants and their number, for the filter (`root_changed`, what 1).
fn constants_hash(values: &[u32]) -> u64 {
    let mut h = values.len() as u64;
    for &v in values {
        h = (h.rotate_left(5) ^ u64::from(v)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h
}

/// Per frame, for the line: root constants, root descriptors, root tables, vertex buffers, index buffers: asked and
/// left out as the host list had them already (filter 1) or would have (2).
static CALLS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// For the frame line: what the filter looked at per frame over `frames`.
pub(crate) fn state_filter_line(frames: f64) {
    let c: Vec<f64> = CALLS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64).collect();
    if c.iter().sum::<f64>() == 0.0 {
        return;
    }
    let mode = state_filter();
    let [batched, calls] = [0, 1].map(|i| crate::descriptor::host::BATCHED[i].swap(0, Ordering::Relaxed) as f64);
    let one = |asked: f64, same: f64| format!("{:.0} ({:.0}% the same again)", asked / frames, if asked > 0.0 { 100.0 * same / asked } else { 0.0 });
    tracing::info!(
        "calls to the host list per frame (VICTORY_STATE_FILTER={mode}: {}): root constants {}, root descriptors {}, root tables {}, vertex buffers {}, index buffers {}; {:.0} descriptors of tables copied in {:.0} calls",
        if mode == 1 { "the same ones are left out" } else { "all are made" },
        one(c[0], c[1]),
        one(c[2], c[3]),
        one(c[4], c[5]),
        one(c[6], c[7]),
        one(c[8], c[9]),
        batched / frames,
        calls / frames,
    );
}

impl Drop for State {
    fn drop(&mut self) {
        for (total, n) in CALLS.iter().zip(&self.calls) {
            if *n > 0 {
                total.fetch_add(*n, Ordering::Relaxed);
            }
        }
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The mode of the filter this recording runs by: [`state_filter`] as it was when it was first asked (the A/B may
    /// flip it between recordings, never inside one).
    fn filter_mode(&mut self) -> u8 {
        *self.filter.get_or_insert_with(state_filter)
    }

    /// Whether the host list is to be given `value` as `what` for root parameter `param`, because it has something else (or
    /// the filter is off): `what` is 1 for constants (`value` a hash of them), 2 a descriptor's address, 3 a table's
    /// handle; `kind` says which count it adds to.
    fn root_changed(&mut self, compute: bool, param: u32, what: u64, value: u64) -> bool {
        let mode = self.filter_mode();
        if mode == 0 {
            return true;
        }
        let shadow = &mut self.root_shadow[usize::from(compute)];
        if shadow.is_empty() {
            shadow.resize(64, (0, 0));
        }
        let Some(have) = shadow.get_mut(param as usize) else {
            return true;
        };
        let same = *have == (what, value);
        *have = (what, value);
        let at = 2 * (what as usize - 1);
        self.calls[at] += 1;
        self.calls[at + 1] += u64::from(same);
        !(same && mode == 1)
    }

    /// Whether the host list is to be given these vertex buffers (it has others, or the filter is off).
    fn vertex_changed(&mut self, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
        let mode = self.filter_mode();
        if mode == 0 {
            return true;
        }
        let mut now = [(0u64, 0u32, 0u32); 32];
        for (n, v) in now.iter_mut().zip(views) {
            *n = (v.BufferLocation, v.SizeInBytes, v.StrideInBytes);
        }
        let same = matches!(&self.ia_shadow.vertex, Some((count, had)) if *count == views.len() && had[..*count] == now[..*count]);
        self.ia_shadow.vertex = Some((views.len(), now));
        self.calls[6] += 1;
        self.calls[7] += u64::from(same);
        !(same && mode == 1)
    }

    /// As [`State::vertex_changed`], for the index buffer.
    fn index_changed(&mut self, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        let mode = self.filter_mode();
        if mode == 0 {
            return true;
        }
        let now = (view.BufferLocation, view.SizeInBytes, view.Format.0);
        let same = self.ia_shadow.index == Some(now);
        self.ia_shadow.index = Some(now);
        self.calls[8] += 1;
        self.calls[9] += u64::from(same);
        !(same && mode == 1)
    }

    /// The user data of a stage, `values` for root parameter `param`: set on the host list, unless the filter knows it
    /// has them, or the call is one after the head of a run, whose commands set what differs (`fold_note`).
    fn set_user_data(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, param: u32, values: &[u32]) {
        let quiet = self.fold_note(compute, param, values);
        // (With the filter: a hash of the dwords and their number says whether the list has them.)
        let set = !quiet && (self.filter_mode() == 0 || self.root_changed(compute, param, 1, constants_hash(values)));
        // SAFETY: an open list; `values` covers the parameter.
        if set {
            unsafe {
                if compute {
                    l.SetComputeRoot32BitConstants(param, values.len() as u32, values.as_ptr().cast(), 0);
                } else {
                    l.SetGraphicsRoot32BitConstants(param, values.len() as u32, values.as_ptr().cast(), 0);
                }
            }
        }
    }

    /// The host list was given `values` for root parameter `param` without [`State::root_changed`] having been asked
    /// (the user data of the call that ended a run, set after it): the filter's record is what the list holds.
    fn root_told(&mut self, compute: bool, param: u32, values: &[u32]) {
        if self.filter_mode() == 0 {
            return;
        }
        let shadow = &mut self.root_shadow[usize::from(compute)];
        if shadow.is_empty() {
            shadow.resize(64, (0, 0));
        }
        if let Some(have) = shadow.get_mut(param as usize) {
            *have = (1, constants_hash(values));
        }
    }

    /// The host list has other root arguments than it was told: its root signature was set, or its heaps.
    fn forget_roots(&mut self) {
        for shadow in &mut self.root_shadow {
            shadow.fill((0, 0));
        }
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() && self.runs.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.chunk.clear();
        self.fresh_tables.clear();
        self.ready.clear();
        self.overlays.clear();
        // (After the submission has run: nothing reads the slots of a run no list holds.)
        self.runs.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// [`heap_round`] from the text of `VICTORY_HEAP_ROUND`: 1 to 1,024 passes, else [`HEAP_ROUND`].
fn round_of(text: Option<&str>) -> u64 {
    text.and_then(|v| v.parse::<u64>().ok()).filter(|n| (1..=1024).contains(n)).unwrap_or(HEAP_ROUND)
}

/// Passes after which every buffer slot of the heap was looked at again, whatever was written (`VICTORY_HEAP_ROUND=<n>`;
/// 16). Each pass looks at the slots the title wrote since the last one and at a sixteenth of the others, a safety net
/// for a view of a released resource, which goes stale without a write, and for a slot written before its memory had a
/// host copy (PROF1-P1: a pass a frame, 20 to 26 ms of looking at slots across the aside thread and the views' pool, 9 to 14 ms of
/// it waited for at the lists' close). A longer round looks at fewer of the others a pass and leaves such a slot
/// stale for longer. Any value covers every slot within that many passes, also when it changes between two passes (the
/// A/B: `VICTORY_AB=..,VICTORY_HEAP_ROUND=64`, the phases without its bit run 16).
fn heap_round() -> u64 {
    crate::ab::live_value!("VICTORY_HEAP_ROUND", u64, round_of)
}

/// The span `[from, to)` that the ranges show of each host copy, by the copy's address (`key`), and how many ranges there
/// were. Slots next to one another mostly show the same copy (a title writes the views of one buffer together), so with
/// `runs` a run of equal keys is joined before the table is asked: once for the run, not once for each slot. The same
/// spans either way (`VICTORY_SPANS_RUN=1`).
fn spans_by_copy<'a, T: Clone + 'a>(
    ranges: impl Iterator<Item = &'a (T, u64, u64)>,
    key: impl Fn(&T) -> usize,
    runs: bool,
) -> (crate::host::ByCopy<(T, u64, u64)>, u32) {
    fn put<T: Clone>(spans: &mut crate::host::ByCopy<(T, u64, u64)>, key: usize, copy: &T, from: u64, to: u64) {
        let span = spans.entry(key).or_insert_with(|| (copy.clone(), from, to));
        span.1 = span.1.min(from);
        span.2 = span.2.max(to);
    }
    let mut spans: crate::host::ByCopy<(T, u64, u64)> = Default::default();
    let mut views = 0u32;
    // The run being joined: its key, the copy, and its span.
    let mut run: Option<(usize, &T, u64, u64)> = None;
    for (copy, from, to) in ranges {
        views += 1;
        let id = key(copy);
        if !runs {
            put(&mut spans, id, copy, *from, *to);
            continue;
        }
        if let Some((at, _, low, high)) = run.as_mut()
            && *at == id
        {
            *low = (*low).min(*from);
            *high = (*high).max(*to);
            continue;
        }
        if let Some((at, held, low, high)) = run.take() {
            put(&mut spans, at, held, low, high);
        }
        run = Some((id, copy, *from, *to));
    }
    if let Some((at, held, low, high)) = run {
        put(&mut spans, at, held, low, high);
    }
    (spans, views)
}

/// Whether the pass joins runs of slots that show one copy before it makes their spans (`VICTORY_SPANS_RUN=1`; off).
fn spans_run() -> bool {
    crate::ab::live_flag!("VICTORY_SPANS_RUN")
}

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
#[derive(Default)]
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>);

/// Descriptor-derived references belong to the heap that produced them.
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self { passes: 0, ranges: HeapRanges(Vec::new()), unwatched: Default::default() }
    }
}

impl<T> HeapRanges<T> {
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        self.0[slot] = range;
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        self.0.iter_mut().skip(part as usize).step_by(parts as usize).for_each(|r| *r = None);
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().flatten()
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges, round_of, spans_by_copy};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        for round in [HEAP_ROUND, 1, 5, 64, 1024] {
            every_slot_in(round);
        }
    }

    fn every_slot_in(round: u64) {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges(Vec::new());
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = round as u32;
        for pass in 1..=round {
            let part = (pass % round) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.0[slot as usize].is_none(), "slot {slot} not forgotten (round {round})");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round of {round}");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// A round is a whole number from 1 to 1,024, else the default.
    #[test]
    fn a_round_is_a_number_in_range_or_the_default() {
        assert_eq!(round_of(None), HEAP_ROUND);
        assert_eq!(round_of(Some("64")), 64);
        assert_eq!(round_of(Some("1")), 1);
        assert_eq!(round_of(Some("1024")), 1024);
        assert_eq!(round_of(Some("1025")), HEAP_ROUND);
        assert_eq!(round_of(Some("0")), HEAP_ROUND);
        assert_eq!(round_of(Some("-3")), HEAP_ROUND);
        assert_eq!(round_of(Some("many")), HEAP_ROUND);
        assert_eq!(HEAP_ROUND, 16);
    }

    /// Joining runs of slots that show one copy makes the same spans, whatever the runs are like: long, short, none, the same
    /// copy again after others, the first and the last slot in a run of their own.
    #[test]
    fn joined_runs_make_the_spans_that_slot_by_slot_makes() {
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..40).map(Arc::new).collect();
        let key = |c: &Arc<u64>| Arc::as_ptr(c) as usize;
        for seed in [1u64, 7, 99, 12345] {
            let mut state = seed;
            let mut next = move |most: u64| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 33) % most
            };
            for length in [0usize, 1, 2, 3, 500, 5000] {
                let mut slots: Vec<(Arc<u64>, u64, u64)> = Vec::new();
                let mut copy = 0usize;
                for _ in 0..length {
                    // Runs of up to 40 slots of one copy, now and then a jump to another.
                    if next(9) == 0 {
                        copy = next(40) as usize;
                    }
                    let from = next(1 << 20);
                    slots.push((copies[copy].clone(), from, from + next(4096) + 1));
                }
                let (alone, views_alone) = spans_by_copy(slots.iter(), key, false);
                let (joined, views_joined) = spans_by_copy(slots.iter(), key, true);
                assert_eq!(views_alone as usize, length);
                assert_eq!(views_joined as usize, length);
                assert_eq!(alone.len(), joined.len());
                for (k, (copy, from, to)) in &alone {
                    let (other, low, high) = joined.get(k).expect("a copy of the one table is in the other");
                    assert!(Arc::ptr_eq(copy, other));
                    assert_eq!((from, to), (low, high), "seed {seed}, {length} slots");
                }
            }
        }
    }

    /// What joining runs saves: the spans of 72,000 slots whose copies come in runs of 1, 4, 16 and 64 slots, slot by slot and
    /// joined, nanoseconds a slot. Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_joined_by_runs_of_slots() {
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let key = |c: &Arc<u64>| Arc::as_ptr(c) as usize;
        for run in [1usize, 4, 16, 64] {
            let slots: Vec<(Arc<u64>, u64, u64)> = (0..72_000usize)
                .map(|slot| {
                    let copy = &copies[(slot / run) * 7919 % 4400];
                    (copy.clone(), slot as u64, slot as u64 + 64)
                })
                .collect();
            let time = |runs: bool| {
                let began = std::time::Instant::now();
                let mut copies = 0;
                for _ in 0..50 {
                    copies += spans_by_copy(std::hint::black_box(slots.iter()), key, runs).0.len();
                }
                (began.elapsed().as_nanos() as f64 / (50.0 * slots.len() as f64), copies)
            };
            let (alone, a) = time(false);
            let (joined, b) = time(true);
            assert_eq!(a, b);
            println!("runs of {run:>2} slots: {alone:.2} ns a slot slot by slot, {joined:.2} ns joined ({:.2}x)", alone / joined);
        }
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges(Vec::new()));
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_HEAP_RECHECK_EVERY=<frames>`: the looks at an uploaded texture
/// picked by index go on at that interval after [`RECHECK_FRAMES`] ran out.
fn recheck_every() -> Option<u64> {
    static EVERY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_HEAP_RECHECK_EVERY").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0)
    })
}

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// MOSAIC4's instrument (diagnostics builds, rate-limited by `crate::mosaic4::late_log_gate`): slot `index`, whose memory
/// `[at, at + len)` a late look found changed, and the other addresses its pages are shown at: the first aliased pages
/// with their other addresses, which says whether the title's writes can go through an alias the notices do not follow.
#[cfg(feature = "diagnostics")]
fn late_finding_aliases(index: u32, at: u64, len: u64, looks: u8, frames_after_upload: u64) {
    if !crate::mosaic4::late_log_gate() {
        return;
    }
    let shown = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
    if !shown.is_empty() {
        crate::mosaic4::LATE_SEEN[1].fetch_add(1, Ordering::Relaxed);
    }
    let aliases = crate::mosaic4::describe(&shown);
    tracing::info!(
        slot = index,
        address = format_args!("{at:#x}"),
        bytes = len,
        looks,
        frames_after_upload,
        pages_shown_elsewhere = shown.len(),
        aliases = %aliases,
        "mosaic4: a late finding, and the other addresses its pages are shown at"
    );
}

/// Whether an upload asks the scan of its source for blankness (MOSAIC4: with the clock on, which follows a blank source
/// closely, and in the diagnostics build, which counts them).
fn scan_blank() -> bool {
    cfg!(feature = "diagnostics")
        || crate::mosaic4::clock_on()
        || crate::mosaic4::watch_upload_on()
        || crate::mosaic4::defer_on()
}

/// The upload of slot `index` (memory `[at, at + len)`) read a source that `blank` says was zeros (or none), or that the
/// MOSAIC score called noise: a SUSPICIOUS source (MOSAIC4). It is noted for the looks (the dense table, the counters),
/// armed on the write watch if `VICTORY_TEX_WATCH_UPLOAD` is on (a CPU fill of its memory is then told at once, within the
/// arms of a pass), and counted. Returns whether the clock follows it (mode 2 also follows a slot on screen).
fn note_suspect(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    write: u64,
    (at, len): (u64, u64),
    frame: u64,
    blank: bool,
) -> bool {
    use crate::mosaic4::SUSPECT;
    let noisy = !blank && crate::mosaic4::noisy_source(at);
    let suspicious = blank || noisy;
    if blank {
        crate::mosaic4::ZERO[0].fetch_add(1, Ordering::Relaxed);
    }
    if noisy {
        SUSPECT[0].fetch_add(1, Ordering::Relaxed);
    }
    if suspicious || crate::mosaic4::clock_on() {
        host.texture_slot_blank(index, write, if suspicious { crate::mosaic4::clock() } else { 0 });
    }
    if suspicious && crate::mosaic4::watch_upload_on() {
        match crate::texwatch::arm_upload(index, at, len, frame) {
            crate::texwatch::Arm::Armed => SUSPECT[3].fetch_add(1, Ordering::Relaxed),
            crate::texwatch::Arm::Later => SUSPECT[4].fetch_add(1, Ordering::Relaxed),
            crate::texwatch::Arm::Not => SUSPECT[5].fetch_add(1, Ordering::Relaxed),
            crate::texwatch::Arm::Already => 0,
        };
    }
    suspicious || (crate::mosaic4::mode() == 2 && crate::lodfeed::seen_within(at, 3))
}

/// `VICTORY_BLANK_DEFER`: a slot never uploaded whose whole memory reads blank is not uploaded yet (true: it waits, due by
/// the clock every `DEFER_GAP_MS`, up to `DEFER_MS`, then it is uploaded as it is).
fn defer_blank(host: &crate::descriptor::host::HostHeap, index: u32, write: u64, address: u64, len: u64) -> bool {
    use crate::descriptor::host::Defer;
    // Only a texture of some size, plainly not filled (all zeros: a flat colour is a picture), and not on screen: a small one
    // is cheap to upload again, and a fade through a texture put off for 2 s would be wrong.
    if len < crate::mosaic4::DEFER_MIN_BYTES || crate::lodfeed::seen_within(address, 3) {
        return false;
    }
    let blank = crate::texture::zero_source(address, len);
    match host.texture_slot_defer(index, write, crate::mosaic4::clock(), blank) {
        Defer::Wait(first) => {
            crate::mosaic4::SUSPECT[6].fetch_add(u64::from(first), Ordering::Relaxed);
            crate::mosaic4::SUSPECT[7].fetch_add(1, Ordering::Relaxed);
            true
        }
        Defer::Filled => {
            crate::mosaic4::SUSPECT[8].fetch_add(1, Ordering::Relaxed);
            false
        }
        Defer::AsIs => {
            crate::mosaic4::SUSPECT[9].fetch_add(1, Ordering::Relaxed);
            false
        }
        Defer::No => false,
    }
}

/// When the first look at a texture just uploaded is due: in `again_in` frames, and with `VICTORY_RECHECK_MS` also at the
/// time the first of `crate::mosaic4::gap_ms` says (mode 1: every texture; mode 2: `suspicious` ones; a look that follows
/// a finding, a frame later, has no time).
fn first_due(again_in: u64, frame: u64, suspicious: bool) -> (u64, u64) {
    let mode = crate::mosaic4::mode();
    let by_clock = again_in == RECHECK_FRAMES[0] && (mode == 1 || (mode == 2 && suspicious));
    let ms = if by_clock { crate::mosaic4::blank_gap_ms(0) } else { None };
    crate::mosaic4::due(Some(again_in), ms, frame, crate::mosaic4::clock())
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    if let Some((_, gpu)) = list.place_constant(address as usize, len as usize) {
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

pub(crate) mod access;
#[cfg(feature = "diagnostics")]
pub(crate) mod bufnan;
pub(crate) mod changed;
pub(crate) mod early;
pub(crate) mod fold;
pub(crate) mod fuse;
pub(crate) mod idle_ahead;
pub(crate) mod known;
pub(crate) mod ready;
pub(crate) mod overlay;
mod runs;
pub(crate) mod sparse;
mod chunk;
mod shard_pass;

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// Every how many frames a copy of memory that is not write-watched is refreshed
/// (`VICTORY_UNWATCHED_FRAMES`; 1: every frame).
fn unwatched_every() -> u64 {
    crate::ab::live_value!("VICTORY_UNWATCHED_FRAMES", u64, unwatched_of)
}

/// [`unwatched_every`] as the text of the variable says (none: 1).
fn unwatched_of(text: Option<&str>) -> u64 {
    text.and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// Whether the refresh of copy `id` over `span` in `frame` is left out because it was refreshed less than `every`
/// frames ago over all of it: `kept` is what the last pass remembered, `next` what this one does. A copy not left
/// out is refreshed and noted. With `every` 1 nothing is asked and nothing is noted, so the pass after a switch to
/// 1 forgets everything, and the first pass after a switch from 1 refreshes every copy.
fn throttled(
    kept: &std::collections::HashMap<u64, (u64, u64, u64)>,
    next: &mut std::collections::HashMap<u64, (u64, u64, u64)>,
    id: u64,
    frame: u64,
    span: (u64, u64),
    every: u64,
) -> bool {
    if let Some(&(last, low, high)) = kept.get(&id)
        && frame >= last
        && frame - last < every
        && low <= span.0
        && span.1 <= high
    {
        next.insert(id, (last, low, high));
        return true;
    }
    next.insert(id, (frame, span.0, span.1));
    false
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    let resident_before = crate::host::resident_totals();
    let copies_before = crate::shadow::copy_made();
    // What the title wrote and a round has not made yet (`VICTORY_BINDLESS_LAZY`) is noted first: the pass looks at
    // the slots written since the last one.
    heap.flush_lazy();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched } = &mut *kept;
    let changed = host.buffer_changes();
    let round = heap_round();
    let all = *passes == 0 || (*passes % round == 0 && !heap_spread());
    // The first pass of the process: the early walk over the heap's buffer views (`VICTORY_HEAP_EARLY`) stops, says what
    // it made, and with the check hands over what it saw.
    let heap_at = std::ptr::from_ref(host) as usize;
    let early_walk = if *passes == 0 { early::first_pass(heap_at) } else { None };
    let slots = if all {
        ranges.0.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % round) as u32, round as u32);
        ranges.forget_part(part, parts);
        let mut slots = host.buffer_slots_of(part, parts);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let handle = heap.handle(index)?;
        let mut view = host.mirror(index, handle, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (mut shadow, mut address, mut len) = crate::descriptor::host::buffer_copy(&view)?;
        // A slot made some time ago (by the early walk, minutes before) may show a copy that is not the one the registry
        // answers with now (a buffer released, another registered at the same place): the pass brings up to date the answer
        // of now, so the slot is made again from its record, once.
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            host.remake(index);
            view = host.mirror(index, handle, true)?;
            (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    let work = |n: usize| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    };
    // (`VICTORY_HEAP_PASS_PAR=<n>`: the first pass's chunks on a pool of n threads of their own.)
    match early::pass_par() {
        par if par > 0 && all => crate::land::each_par(par, parts.len(), &work),
        _ => crate::land::each_view(false, parts.len(), &work),
    }
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    if let Some(walk) = &early_walk {
        // (What the pass found, by slot: the copy, and the range it shows.)
        let found_at = |slot: u32| ranges.0.get(slot as usize).and_then(|r| r.as_ref()).map(|(shadow, from, to)| (shadow.id(), *from, *to));
        let key_of = |slot: u32| heap.handle(slot).map_or(0, crate::descriptor::host::HostHeap::record_key);
        let mut details = Vec::new();
        let diff = early::compare_with(walk.seen(), &slots, key_of, found_at, &mut details);
        early::compared(walk, diff, HEAP_VIEWS_ELSEWHERE.load(Ordering::Relaxed), &details);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let (spans, views) = spans_by_copy(ranges.ranges(), |shadow| std::sync::Arc::as_ptr(shadow) as usize, spans_run());
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    //
    // (May change while the title runs, `VICTORY_AB=..,VICTORY_UNWATCHED_FRAMES=2`: read once for the pass, and what
    // the pass remembers is only when each copy was last refreshed, kept only while the value is above 1: see
    // [`throttled`].)
    let every = unwatched_every();
    let mut found = Vec::with_capacity(spans.len());
    let mut next_unwatched = std::collections::HashMap::new();
    for (shadow, from, to) in spans.values() {
        if every > 1 && shadow.unwatched() && throttled(unwatched, &mut next_unwatched, shadow.id(), frame, (*from, *to), every) {
            continue;
        }
        found.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
    }
    *unwatched = next_unwatched;
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = spans.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            // (Every thread's MakeResident answers while the pass ran: what share of `ms` the card's memory took, which
            // the fluid mode's settings change; HEAPPASS1.)
            copies_made = crate::shadow::copy_made()[0].saturating_sub(copies_before[0]),
            copies_pc_ms = crate::shadow::copy_made()[1].saturating_sub(copies_before[1]) / 1000,
            copies_card_ms = crate::shadow::copy_made()[2].saturating_sub(copies_before[2]) / 1000,
            resident_calls = crate::host::resident_totals()[0] - resident_before[0].min(crate::host::resident_totals()[0]),
            resident_ms = (crate::host::resident_totals()[1] - resident_before[1].min(crate::host::resident_totals()[1])) / 1000,
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    /// A stream of the list begins: the waits are held (`held`) or, if they were and are
    /// not any more, a wait goes out now (whether it does).
    pub(crate) fn lazy_begin(&mut self, held: bool) -> bool {
        match (held, self.lazy.is_some()) {
            (true, false) => {
                self.lazy = Some(crate::lazy_wait::Lazy::new());
                false
            }
            (false, true) => self.lazy.take().is_some_and(|mut lazy| lazy.close()),
            _ => false,
        }
    }

    /// A call of `class` is about to be made (or, for a dispatch, was bound with
    /// `access`): whether a wait goes in front of it.
    pub(crate) fn lazy_op(&mut self, class: crate::list::lazy::Class, access: Option<&crate::host::precise::Access>) -> bool {
        self.lazy.as_mut().is_some_and(|lazy| crate::list::lazy::feed(lazy, class, access))
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// The pipeline the title set last (0: none).
    pub(crate) fn pipeline_handle(&self) -> u64 {
        self.pipeline as u64
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            #[cfg(feature = "diagnostics")]
            {
                self.depth_slice = depth_slice(record.depth_desc().as_ref());
            }
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.forget_roots();
        self.ia_shadow = IaShadow::default();
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{
            USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_ROOT_VIEW_INDEX, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_WINDOW_BASE,
        };
        if kind == victory_shader::emit::USER_TABLE_OVERLAY || kind == victory_shader::emit::USER_TABLE_OVERLAY + 1 {
            // Made by `tables` (`overlay_serve`) just before the dwords of the stage are read: 0 for a table not served.
            return self.overlay_word(slot, kind - victory_shader::emit::USER_TABLE_OVERLAY);
        }
        if kind == USER_WINDOW_BASE {
            // The run of the copies' raw views in the view heap (`descriptor::window`).
            return match self.heaps[0] {
                0 => 0,
                h => crate::descriptor::heap(h as This).host().map_or(0, |host| host.window_base()),
            };
        }
        if kind == USER_ROOT_VIEW_INDEX {
            // Made by `bind` (`root_srv_index`) before it reads the dwords of the stage.
            return self.view_index.get(usize::from(slot)).copied().unwrap_or(0);
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == victory_shader::emit::USER_LOD_WINDOW {
            // 1 in the frames the shaders that note the levels they sample at do (`crate::lodfeed`).
            return crate::lodfeed::window_word();
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let _time = crate::opcost::time(crate::opcost::Op::MemoryReady);
        let heap = match self.heaps[0] {
            0 => None,
            h => {
                let title = crate::descriptor::heap(h as This);
                // (The structures' views the title wrote and a round has not made yet: `VICTORY_BINDLESS_LAZY`.)
                title.flush_lazy();
                title.host()
            }
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        // A shader that picks a view from the heap by an index it computes
        // may take any structure's address: the ones the heap holds.
        if t.host.root_srvs.contains(&victory_shader::emit::SLOT_VIEW_ADDRESSES) {
            addresses.extend(heap.structure_addresses());
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let _time = crate::opcost::time(crate::opcost::Op::Prepare);
        let made = {
            let _time = crate::opcost::time(crate::opcost::Op::Pipeline);
            crate::pipeline::host_pipeline(self.pipeline as This)
        };
        let Some(p) = made else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        self.geom_draw(list);
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                if crate::geom::look() {
                    crate::geom::add(crate::geom::C::EmptySlot, 1);
                }
                continue;
            }
            let Some(shadow) = crate::geom::find(v.address, u64::from(v.size)) else {
                if crate::geom::look() {
                    crate::geom::add(crate::geom::C::NoCopy, 1);
                }
                if crate::geom::hold() {
                    // (`VICTORY_GEOM_HOLD`: not a vertex slot that reads zeros.)
                    crate::geom::add(crate::geom::C::HoldSkipped, 1);
                    return false;
                }
                continue;
            };
            if !Self::geom_view(&mut self.geom, list, &shadow, false, v.address, v.size) {
                return false;
            }
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        if count > 0 && self.vertex_changed(&views[..count]) {
            unsafe { l.IASetVertexBuffers(0, Some(&views[..count])) };
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::geom::find(v.address, u64::from(v.size)) else {
                if crate::geom::look() && v.address != 0 {
                    crate::geom::add(crate::geom::C::NoCopy, 1);
                }
                if crate::geom::hold() && v.address != 0 {
                    crate::geom::add(crate::geom::C::HoldSkipped, 1);
                }
                return false;
            };
            if !Self::geom_view(&mut self.geom, list, &shadow, true, v.address, v.size) {
                return false;
            }
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            if self.index_changed(&view) {
                unsafe { l.IASetIndexBuffer(Some(&view)) };
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            // (A run made one that needs the depth target in another state
            // than a call after its head asks: ends before the move.)
            if !self.fold_depth(state) {
                crate::list::ensure_state(list, self.depth as This, state);
            }
        }
        true
    }

    /// The title's heaps, as the host's, are the list's: bound if the list
    /// has others (or none yet), with the root arguments forgotten then (a
    /// root signature with directly indexed heaps must be set after them).
    fn bind_heaps(&mut self, list: &HostList) {
        let l = &list.list;
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = Vec::with_capacity(2);
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if !heaps.is_empty() {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
            self.forget_roots();
        }
    }

    /// `ClearUnorderedAccessViewUint` or `...Float` (`float`): the view the
    /// title made at `handle` (a descriptor of its own memory: the CPU
    /// handle it gave, whose slot the GPU handle's descriptor is a copy of)
    /// cleared to `values` on the host, through a dynamic slot of the bound
    /// view heap that the list holds until it is reset, and a CPU-only copy
    /// of the same view ([`crate::host::Host::cpu_view`]).
    ///
    /// A texture or a buffer is made readable and written as a dispatch's
    /// unordered access makes it ([`readable`]): a buffer is cleared in its
    /// host copy and goes back to title memory with what shaders wrote.
    /// shortcut: a view that is not an unordered access view, or is of a
    /// structured buffer, is left out (the host refuses such a clear); the
    /// title clears those with its own words on the console.
    pub(crate) fn clear_unordered(
        &mut self,
        list: &HostList,
        handle: u64,
        values: [u32; 4],
        float: bool,
        rects: &[windows::Win32::Foundation::RECT],
    ) {
        let Some(view) = crate::descriptor::view(handle) else {
            once!("an unordered access clear of a slot without a view");
            return;
        };
        if !crate::descriptor::host::is_clearable_uav(&view) {
            once!("an unordered access clear of a non-UAV or structured buffer view");
            return;
        }
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let (Some(heap), Some(host)) = (heap, crate::host::host()) else {
            once!("an unordered access clear without a bound view heap");
            return;
        };
        let Some(visible) = heap.host() else { return };
        let Some(slot) = visible.dynamic(1).or_else(|| {
            crate::host::settle_for_fence();
            visible.dynamic(1)
        }) else {
            once!("an unordered access clear without a free dynamic slot");
            return;
        };
        self.dynamic.push((std::ptr::from_ref(heap) as usize, slot, 1));
        visible.make_at(slot, &view);
        let at = host.cpu_view();
        let Some(resource) = crate::descriptor::host::make_view(&view, at) else {
            once!("an unordered access clear of a view the host cannot make");
            return;
        };
        readable(list, ResourceType::Uav, &view, None);
        self.bind_heaps(list);
        list.keep(&resource);
        let gpu = visible.gpu_handle(slot);
        // SAFETY: an open list; both slots view the live resource, one in
        // the bound heap and one CPU-only.
        unsafe {
            if float {
                let values = values.map(f32::from_bits);
                list.list.ClearUnorderedAccessViewFloat(gpu, at, &resource, &values, rects);
            } else {
                list.list.ClearUnorderedAccessViewUint(gpu, at, &resource, &values, rects);
            }
        }
        // The first ones are said with what they clear (what the title clears is not known
        // otherwise), then each power of two of them.
        static MADE: AtomicU64 = AtomicU64::new(0);
        let made = MADE.fetch_add(1, Ordering::Relaxed) + 1;
        if made <= 8 || made.is_power_of_two() {
            tracing::info!(
                made,
                float,
                rects = rects.len(),
                values = ?values,
                ?view,
                "an unordered access view cleared on the host (VICTORY_CLEAR_UAV=0: not)"
            );
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _time = crate::opcost::time(crate::opcost::Op::Bind);
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty() || fold::indexes_views(s))
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        self.bind_heaps(list);
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            // (The arguments of a root signature that is set are not those of the one before.)
            self.root_shadow[usize::from(compute)].fill((0, 0));
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        // The tables of the immediate samplers (`pipeline::sampler_table`), after the root signature.
        if p.stages.iter().any(|s| !s.sampler_tables.is_empty()) && !self.bind_sampler_tables(list, p, compute) {
            return false;
        }
        for stage in &p.stages {
            let t = stage.translated();
            // A program translated for runs of dispatches takes its user data from a table: what is bound for
            // its stage goes into the dispatch's record, not onto the host list (`fuse`).
            let shaped = fuse::shaped(stage);
            if shaped {
                self.fuse.cur.clear();
            }
            STORES.set(t.stores);
            // What the shader stores, by its code and what this draw gives it (`crate::host::precise`).
            let _precise = crate::host::precise::enter(stage, compute, &|slot, dword| match self.roots_ref(compute).get(usize::from(slot)) {
                Some(Root::Constants(v)) => v.get(dword as usize).copied(),
                _ => None,
            });
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, &t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        if kind == victory_shader::emit::USER_ROOT_VIEW_INDEX {
                            // A root SRV read through the view heap: its slot is a dword of the user data.
                            let Some(index) = self.root_srv_index(list, t, u.slot, compute) else {
                                return false;
                            };
                            values[u.index as usize] = index;
                            continue;
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // (A call after the head of a run made one: its dwords are in
                // the run's commands, and the host list is not told.)
                if shaped {
                    self.fuse.cur.extend_from_slice(values);
                } else {
                    self.set_user_data(l, compute, param, values);
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    // Ours: the table of a run, set when the run is made (`fuse`).
                    if !srv && slot == victory_shader::emit::SLOT_FUSE {
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            if self.root_changed(compute, param, 2, m.directory) {
                                unsafe {
                                    if compute {
                                        l.SetComputeRootShaderResourceView(param, m.directory);
                                    } else {
                                        l.SetGraphicsRootShaderResourceView(param, m.directory);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if self.root_changed(compute, param, 2, gpu) {
                                    // SAFETY: as above.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed view kinds for its
                        // descriptor tables only (already mirrored by `tables`),
                        // so bind the strides buffer without sweeping the heap.
                        match self.heap_strides(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if self.root_changed(compute, param, 2, gpu) {
                                    // SAFETY: as above.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader inspects table view kinds without a view heap set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_VIEW_WINDOWS {
                        // Ours: the window of the buffer view at each slot of the view heap, for a shader that
                        // reads the buffers of its tables through them.
                        match self.heap_windows(list) {
                            // SAFETY: an open list; the table lives as long as the heap the list holds.
                            Some(gpu) => {
                                if self.root_changed(compute, param, 2, gpu) {
                                    // SAFETY: as above.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader reads windows of buffer views from a view heap that has none"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_VIEW_ADDRESSES {
                        // Ours: the title address of the view at each slot
                        // of the view heap, for a shader that takes a
                        // structure's address from a descriptor it picks.
                        match self.heap_view_addresses(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if self.root_changed(compute, param, 2, gpu) {
                                    // SAFETY: as above.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader takes view addresses from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    if self.root_changed(compute, param, 2, gpu) {
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                            }
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_LOD_FEEDBACK {
                    // Ours: where shaders note the levels of detail they sample at (`crate::lodfeed`). Until the
                    // buffer is made no window is open and no shader writes it.
                    if let Some(gpu) = crate::lodfeed::buffer_address()
                        && self.root_changed(compute, param, 2, gpu)
                    {
                        // SAFETY: an open list; the buffer lives as long as the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty. A shader that leaves
                    // only the notes of a diagnostic (a loop cut, a meeting given up, values it
                    // was asked to show) has no title memory by address: a buffer of its own,
                    // for a root view nothing sets is address 0.
                    let faults = match &memory {
                        Some(m) => Some(m.faults),
                        None => crate::memory::notes(list),
                    };
                    if let Some(gpu) = faults {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        if self.root_changed(compute, param, 2, gpu) {
                            unsafe {
                                if compute {
                                    l.SetComputeRootUnorderedAccessView(param, gpu);
                                } else {
                                    l.SetGraphicsRootUnorderedAccessView(param, gpu);
                                }
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, (slot, param), compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        (slot, param): (u8, u32),
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                crate::host::precise::declare(list, s, a, len, Some(crate::host::precise::root(slot)));
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            if self.root_changed(compute, param, 2, gpu) {
                unsafe {
                    if compute {
                        list.list.SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1).or_else(|| {
                    crate::host::settle_for_fence();
                    host.dynamic(1)
                }) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        if self.root_changed(compute, param, 3, handle.ptr) {
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let Some(index) = self.root_srv_slot(list, address, biased) else {
            return false;
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some(host) = heap.and_then(|h| h.host()) else {
            return false;
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        if self.root_changed(compute, param, 3, handle.ptr) {
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// Binds the tables of the immediate samplers of pipeline `p`
    /// (`pipeline::sampler_table`): each root parameter of them points at the slot of its sampler's description in the
    /// region at the end of the sampler heap the list has bound (the title's, else our own). False if that heap has no
    /// such region: the draw is dropped.
    fn bind_sampler_tables(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let len = crate::pipeline::sampler_table::len();
        let title = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.samplers())
            .and_then(|h| h.host());
        let region = match title {
            Some(host) => host.sampler_table(len),
            None => crate::pipeline::sampler_table::fallback(len),
        };
        let Some((start, step)) = region else {
            once!(
                "a pipeline with sampler tables is drawn with a sampler heap that has no room for them: the draw is dropped (VICTORY_SAMPLER_TABLE=0: static samplers)"
            );
            return false;
        };
        for stage in &p.stages {
            for &(param, slot) in &stage.sampler_tables {
                let handle = start + u64::from(slot) * step;
                if self.root_changed(compute, param, 3, handle) {
                    let at = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: handle };
                    // SAFETY: an open list; the slot is in the bound sampler heap.
                    unsafe {
                        if compute {
                            list.list.SetComputeRootDescriptorTable(param, at);
                        } else {
                            list.list.SetGraphicsRootDescriptorTable(param, at);
                        }
                    }
                }
            }
        }
        true
    }

    /// For a shader that reads the title's root SRV of root parameter `slot`
    /// through the view heap (`victory_shader::emit::USER_ROOT_VIEW_INDEX`):
    /// the heap slot of the one-view slot [`State::root_srv_slot`] makes of
    /// what the title set there, the number its user data holds. None if no
    /// slot could be had: the draw is dropped.
    fn root_srv_index(&mut self, list: &HostList, t: &crate::pipeline::Translated, slot: u8, compute: bool) -> Option<u32> {
        let _time = crate::opcost::time(crate::opcost::Op::RootSrv);
        let address = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::View(address)) => Some(address),
            _ => {
                // A slot left unset is a null view, as the table was.
                once!(slot, "a shader reads a root view the title did not set");
                None
            }
        };
        // The shader adds the bytes a raw view begins early by.
        let biased = t
            .host
            .user_data
            .iter()
            .any(|u| u.slot == slot && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS));
        let index = self.root_srv_slot(list, address, biased)?;
        if self.view_index.len() <= usize::from(slot) {
            self.view_index.resize(usize::from(slot) + 1, 0);
        }
        self.view_index[usize::from(slot)] = index;
        Some(index)
    }

    /// The one-view slot of the view heap that holds the raw view of what
    /// the title set as a root SRV (`address`): the host copy of its buffer
    /// from the address to the copy's end, or a null view (no address, no
    /// host copy, or an address not on 16 bytes); its copy is brought up to
    /// date. One slot per address per list, given back with the list's
    /// others. None if no slot could be had or no view heap is bound.
    fn root_srv_slot(&mut self, list: &HostList, address: Option<u64>, biased: bool) -> Option<u32> {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return None;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                // The list's tables grow from nothing (a list's state is made afresh): a first room for them, made here
                // and not between two asks of the heap's lock (FIRSTBIND1: a thread growing this vector with others waiting).
                if self.dynamic.capacity() == 0 {
                    self.dynamic.reserve(16);
                }
                if self.root_srv_slots.capacity() == 0 {
                    self.root_srv_slots.reserve(16);
                }
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1).or_else(|| {
                    crate::host::settle_for_fence();
                    host.dynamic(1)
                }) else {
                    return None;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        Some(index)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let _ = self.heap_textures(list, heap, host, None);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// The GPU address of the bound view heap's table of windows by slot, which the list holds.
    fn heap_windows(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.windows_gpu()?;
        // Tag bit 3 (distinct from `heap_buffers`'s, `heap_strides`'s and `heap_view_addresses`'s).
        if list.first_use(gpu as usize | 8)
            && let Some(buffer) = host.windows_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// The GPU address of the bound view heap's table of view addresses by
    /// slot, which the list holds.
    fn heap_view_addresses(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.view_addresses_gpu()?;
        // Tag bit 2 (distinct from `heap_buffers`'s and `heap_strides`'s).
        if list.first_use(gpu as usize | 4)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`VICTORY_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`VICTORY_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> FlushParts {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let mut parts = FlushParts::default();
        let us = |since: std::time::Instant| since.elapsed().as_micros() as u64;
        let step = std::time::Instant::now();
        let drained = crate::texture::ahead::drain();
        parts.drain = us(step);
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let step = std::time::Instant::now();
            let need_settle = host.needs_gpu_settle_for_bake();
            parts.flips += us(step);
            if need_settle {
                settled = true;
                let step = std::time::Instant::now();
                crate::host::settle_for_fence();
                parts.settle += us(step);
                parts.settles += 1;
            }
            let step = std::time::Instant::now();
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            let again = need_settle && host.needs_gpu_settle_for_bake();
            parts.flips += us(step);
            if !need_settle || !again {
                break;
            }
        }
        let step = std::time::Instant::now();
        let pending = host.take_pending_list_flips();
        parts.flips += us(step);
        parts.pending_n = pending.len() as u32;
        let pending_began = std::time::Instant::now();
        let mut promoted = 0usize;
        // `VICTORY_BAKE_FLUSH_PAR`: the uploads of the items go to shards of their own (needs the chunk ring).
        let flush_par = crate::bake_pre::flush_par();
        let detile_par = crate::bake_pre::detile_par();
        if !pending.is_empty()
            && flush_par > 0
            && let Some(sync) = sync.as_deref_mut()
            && sync.chunks.is_some()
        {
            promoted = Self::flush_pending_par(list, host, sync, pending, flush_par, detile_par, &mut parts);
        } else if !pending.is_empty() {
            // (`VICTORY_BAKE_DETILE_PAR`: the staging buffers the uploads below defer are detiled by workers afterwards.)
            let collecting = (detile_par > 0 && sync.is_some()).then(crate::texture::pre::Collecting::begin);
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            };
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let texture = crate::resource::host_resource(resource);
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            parts.read_n += 1;
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable(list, sampled.kind, &view, None);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
            if let Some(collecting) = collecting {
                let staged = collecting.take();
                drop(collecting);
                let began = std::time::Instant::now();
                let fanned = crate::bake_pre::fan_out(&staged, detile_par, crate::texture::pre::detile_one);
                parts.pre_wall += us(began);
                parts.pre_sum += fanned.sum_us;
                if let Err(payload) = fanned.results {
                    std::panic::resume_unwind(payload);
                }
            }
        }
        parts.pending = us(pending_began);
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
        parts
    }

    /// `VICTORY_BAKE_FLUSH_PAR`: [`State::flush_for_bake`]'s pending list flips with the uploads of the textures that need
    /// one recorded by shards. The checks of each item are the serial loop's, in the same order on this thread; the items
    /// that need an upload (one texture's items always together, in the flush's order) are cut in at most `par` groups by
    /// the planner of the sharded pass, each group is recorded into a list of its own on the shard engine's threads, and the
    /// lists are sealed as chunks in group order, so the card sees the same order whichever thread ran which group. A slot
    /// is published with the chunk of its group, after that chunk's fence, never by a worker. The slots that need no upload
    /// go with the open chunk as before; the items whose upload failed are put back in the order the serial loop would have
    /// put them. Returns how many items were promoted.
    fn flush_pending_par(
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
        pending: Vec<crate::descriptor::host::PendingListFlip>,
        par: usize,
        detile_par: usize,
        parts: &mut FlushParts,
    ) -> usize {
        use crate::bake_shards::{self, Item};
        enum Out {
            /// Nothing to do with it (the slot moved on, or it has no view).
            Gone,
            Restore(crate::descriptor::host::PendingListFlip),
            Plain(u32, u64, u64),
            /// An item that needs an upload: the item, its slot, and its place among the uploads.
            Read(crate::descriptor::host::PendingListFlip, (u32, u64, u64), usize),
        }
        struct Read {
            view: View,
            resource: usize,
            copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
            weight: u64,
        }
        let sampled_baking = crate::texture::BAKING.get();
        let planning = std::time::Instant::now();
        let mut outs: Vec<Out> = Vec::with_capacity(pending.len());
        let mut reads: Vec<Read> = Vec::new();
        for item in pending {
            let (index, handle, key) = (item.index(), item.handle(), item.key());
            if !host.slot_still_at(handle, key) {
                outs.push(Out::Gone);
                continue;
            }
            let Some(view) = crate::descriptor::view(handle) else {
                outs.push(Out::Gone);
                continue;
            };
            if let View::Placed(_, resource, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    outs.push(Out::Restore(item));
                    continue;
                }
            }
            let placed = crate::descriptor::host::placed_texture(&view);
            let mut read = None;
            if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                let this = resource as This;
                let texture = crate::resource::host_resource(this);
                let title_fills = texture.is_some_and(crate::texture::title_written);
                let copy = crate::resource::host_copy(this);
                if title_fills && !crate::texture::ahead::there(this) {
                    let weight = match &view {
                        View::Placed(_, resource, desc) => {
                            crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc)).unwrap_or(1)
                        }
                        _ => 1,
                    };
                    read = Some(Read { view: view.clone(), resource, copy, weight });
                } else if let Some(copy) = copy {
                    sync.keep.push(copy);
                }
            }
            match read {
                Some(read) => {
                    outs.push(Out::Read(item, (index, handle, key), reads.len()));
                    reads.push(read);
                }
                None => outs.push(Out::Plain(index, handle, key)),
            }
        }
        let items: Vec<bake_shards::Item> = reads
            .iter()
            .map(|r| Item { key: (r.resource as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), weight: r.weight })
            .collect();
        let groups = bake_shards::split(&items, par);
        parts.read_n += reads.len() as u32;
        parts.par_plan += planning.elapsed().as_micros() as u64;
        // (What a job takes to the thread that runs it: the list of its group alone, and the views of its textures.)
        struct Job {
            list: *const HostList,
            baking: bool,
            pre: bool,
            reads: Vec<(usize, View, usize)>,
        }
        // SAFETY: `list` is the list of this group alone (the chunker handed it out and takes it back after the round has
        // ended); one thread records into it; the views are plain words.
        unsafe impl Send for Job {}
        impl Job {
            fn go(self) -> Vec<usize> {
                let _restore = shard_pass::Restore::set(self.baking);
                let collecting = self.pre.then(crate::texture::pre::Collecting::begin);
                // SAFETY: see `Job`.
                let list: &HostList = unsafe { &*self.list };
                let sampled = ResourceType::Srv;
                let mut failed = Vec::new();
                for (at, view, resource) in self.reads {
                    let this = resource as This;
                    let was_staged = crate::texture::is_staged(this);
                    let _ = crate::residency::take_staging_deferred();
                    readable(list, sampled, &view, None);
                    let refused = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                    if !was_staged {
                        crate::texture::unstage(this);
                    }
                    if refused {
                        failed.push(at);
                    }
                }
                if let Some(collecting) = collecting {
                    let staged = collecting.take();
                    crate::texture::pre::detile_here(&staged);
                }
                failed
            }
        }
        let mut failed_reads = vec![false; reads.len()];
        let mut group_of = vec![usize::MAX; reads.len()];
        let lists = if groups.is_empty() {
            Vec::new()
        } else {
            let chunks = sync.chunks.as_mut().expect("the caller checked the chunk ring");
            chunks.widen(par);
            chunks.take_shard_lists(groups.len())
        };
        let mut groups = groups;
        if !groups.is_empty() && lists.is_empty() {
            // No list to be had for the groups: the uploads go into the open chunk's list, here, one group's worth in all.
            tracing::warn!("no host list for the flush's shards of a decoration bake: the flush goes in one list (VICTORY_BAKE_FLUSH_PAR)");
            groups = vec![(0..reads.len()).collect()];
        } else if lists.len() < groups.len() {
            groups = bake_shards::split(&items, lists.len());
        }
        let mut jobs = Vec::new();
        for (g, group) in groups.iter().enumerate() {
            let own = if lists.is_empty() { std::ptr::from_ref(list) } else { std::ptr::from_ref(&lists[g].0) };
            for &r in group {
                group_of[r] = g;
            }
            let reads_of: Vec<(usize, View, usize)> = group.iter().map(|&r| (r, reads[r].view.clone(), reads[r].resource)).collect();
            let job = Job { list: own, baking: sampled_baking, pre: detile_par > 0, reads: reads_of };
            jobs.push(move || job.go());
        }
        let began = std::time::Instant::now();
        let ran = bake_shards::run(jobs);
        parts.par_wall += began.elapsed().as_micros() as u64;
        parts.par_groups += ran.len() as u32;
        parts.par_sum += ran.iter().map(|r| r.us).sum::<u64>();
        let sealing = std::time::Instant::now();
        let mut panic = None;
        // A group that panicked: the flush fails, and nothing of it is sealed (the lists are dropped unsent), so no chunk
        // of a failed flush puts slots in the tracker that nobody will publish.
        let failed = ran.iter().any(|r| r.result.is_err());
        let mut lists = lists.into_iter();
        for (g, ran) in ran.into_iter().enumerate() {
            let shard_list = lists.next();
            if failed {
                if let Err(payload) = ran.result {
                    panic.get_or_insert(payload);
                }
                continue;
            }
            match ran.result {
                Ok(failed) => {
                    for at in failed {
                        failed_reads[at] = true;
                    }
                    let mut publish = Vec::new();
                    let mut keep = Vec::new();
                    let mut bytes = 0u64;
                    for &r in &groups[g] {
                        bytes += reads[r].weight;
                        keep.extend(reads[r].copy.clone());
                    }
                    for out in &outs {
                        if let Out::Read(_, slot, r) = out
                            && group_of[*r] == g
                            && !failed_reads[*r]
                        {
                            publish.push(*slot);
                        }
                    }
                    match (shard_list, sync.chunks.as_mut()) {
                        (Some(shard_list), Some(chunks)) => chunks.seal_shard(shard_list, bytes, ran.us, publish, keep),
                        // (The group was recorded into the open chunk's list: its slots go with that chunk.)
                        _ => {
                            sync.publish.extend(publish);
                            sync.keep.extend(keep);
                        }
                    }
                }
                Err(payload) => {
                    panic.get_or_insert(payload);
                }
            }
        }
        // (Lists that no group needed go back to the ring.)
        for extra in lists {
            if let Some(chunks) = sync.chunks.as_mut() {
                chunks.seal_shard(extra, 0, 0, Vec::new(), Vec::new());
            }
        }
        parts.par_seal += sealing.elapsed().as_micros() as u64;
        if let Some(payload) = panic {
            // (A group failed: the flush fails with its message, after the others have finished.)
            std::panic::resume_unwind(payload);
        }
        // What the serial loop does with each item, in the order of the items.
        let mut promoted = 0;
        for out in outs {
            match out {
                Out::Gone => {}
                Out::Restore(item) => host.restore_pending_list_flip(item),
                Out::Plain(index, handle, key) => {
                    sync.publish.push((index, handle, key));
                    promoted += 1;
                }
                Out::Read(item, _, r) => {
                    if failed_reads[r] {
                        host.restore_pending_list_flip(item);
                    } else {
                        promoted += 1;
                    }
                }
            }
        }
        promoted
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        if p.stages.iter().any(|s| {
            let h = s.shader.hash.as_str();
            BAKE_PIXEL_SHADERS.contains(&h) || BAKE_GEOMETRY_SHADERS.contains(&h)
        }) {
            return true;
        }
        self.depth == 0
            && self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h))
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `VICTORY_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let _time = crate::opcost::time(crate::opcost::Op::EarlyTextures);
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let is_bake = bake_ms > 0 && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if first {
            // (`VICTORY_TEX_AHEAD_IDLE`: the helper thread starts with the first frame that draws; nothing without the switch.)
            idle_ahead::start();
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            // (`VICTORY_BAKE_SHARDS`: a translator that waits for the lock takes the shards the holder posts.)
            let helping = crate::bake_shards::shards() >= 2 && crate::bake_chunks::chunk_bytes().is_some();
            let (mut bake_slot, helped) = crate::bake_shards::lock_helping(&BAKE_UPLOAD, helping);
            let locked = began.elapsed();
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new(), ahead: Vec::new(), chunks: None, bytes: 0, shards: None };
                // `VICTORY_BAKE_CHUNK`: the pass records into the lists of a ring, a thread submits each when it holds a
                // chunk; `BAKE_UPLOAD` stays held to the end (see `crate::bake_chunks`).
                sync.chunks = crate::bake_chunks::chunk_bytes().and_then(crate::bake_chunks::begin);
                let bake_list: &HostList = match sync.chunks.as_ref() {
                    // SAFETY: the box of the chunker's first list does not move until the chunker seals it, which
                    // only `heap_textures` does, and this reference is not used after it (the end of this block
                    // uses the chunker).
                    Some(chunks) => unsafe { &*chunks.current_list() },
                    None => bake_list,
                };
                let mut parts = Parts {
                    pre_at_start: crate::texture::pre::stats(),
                    refresh_at_start: crate::host::PREPARING[2].load(Ordering::Relaxed),
                    locked: locked.as_micros() as u64,
                    helped,
                    uploaded_before: HEAP_TEXTURES.load(Ordering::Relaxed),
                    ..Parts::default()
                };
                let flushing = std::time::Instant::now();
                crate::texture::BAKING.set(exact);
                parts.flush_parts = self.flush_for_bake(bake_list, host, Some(&mut sync));
                parts.flush = flushing.elapsed().as_micros() as u64;
                // What the idle helper made ahead and no look found changed is what this bake finds done.
                idle_ahead::bake_began();
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (VICTORY_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    let _ = crate::bake_par::take_stats();
                    let passing = std::time::Instant::now();
                    served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                    parts.pass = passing.elapsed().as_micros() as u64;
                    parts.shards = sync.shards.take();
                    parts.par = crate::bake_par::take_stats();
                    PASS_BUDGET.set(None);
                }
                crate::texture::BAKING.set(false);
                let executing = std::time::Instant::now();
                if let Some(mut chunks) = sync.chunks.take() {
                    // The last chunk is sealed, every chunk has been waited for, and the slots that are left are the
                    // ones whose chunk's fence has just passed. (Those of the earlier chunks were published during the pass.)
                    let ready = chunks.finish(std::mem::take(&mut sync.publish), std::mem::take(&mut sync.keep));
                    for (index, handle, key) in ready {
                        let _ = host.publish_uploaded_slot(index, handle, key);
                    }
                    parts.chunked = Some(chunks.summary());
                    crate::bake_chunks::keep(chunks.into_lists());
                } else if bake_list.has_recorded_work() {
                    bake_list.close();
                    parts.staged = [crate::texture::live_staging_bytes() >> 20, crate::pool::staging_bytes() >> 20];
                    gpu.execute_sync_internal(bake_list);
                    parts.split = crate::host::Host::last_sync_split();
                    bake_list.reset();
                } else if !sync.publish.is_empty() {
                    crate::host::settle_for_fence();
                }
                parts.execute = executing.elapsed().as_micros() as u64;
                for (index, handle, key) in sync.publish {
                    let _ = host.publish_uploaded_slot(index, handle, key);
                }
                // The uploads that went to the copy queue's threads ran beside the list's own work and its
                // submission: the slots of those that have run are published now.
                if !sync.ahead.is_empty() {
                    let waiting = std::time::Instant::now();
                    let jobs: Vec<_> = sync.ahead.iter().map(|(job, ..)| job.clone()).collect();
                    let all = crate::texture::ahead::wait_for(&jobs, BAKE_AHEAD_WAIT);
                    parts.ahead = sync.ahead.len() as u64;
                    for (job, index, handle, key) in sync.ahead {
                        if job.has_run() {
                            let _ = host.publish_uploaded_slot(index, handle, key);
                        } else {
                            parts.not_there += 1;
                        }
                    }
                    parts.ahead_wait = waiting.elapsed().as_micros() as u64;
                    if !all {
                        tracing::warn!(
                            frame,
                            not_there = parts.not_there,
                            waited_ms = parts.ahead_wait / 1000,
                            "a decoration bake gave up waiting for uploads on the copy queue (VICTORY_BAKE_ASYNC=1): their slots stay on their stand-ins"
                        );
                    }
                }
                host.texture_views_remade();
                host.texture_slots_flip();
                drop(sync.keep);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                parts.report(frame, began.elapsed(), HEAP_TEXTURES.load(Ordering::Relaxed));
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = self.heap_textures(list, heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    ///
    /// This is the pass with its time, bytes and slots counted (`crate::texpace`: what a frame's passes took, for the cap of
    /// `VICTORY_TEX_PACE` and the counters of the frame-rate line).
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: Option<&mut BakeSync>,
    ) -> bool {
        let began = std::time::Instant::now();
        let (bytes, slots) = (HEAP_TEXTURE_BYTES.load(Ordering::Relaxed), HEAP_TEXTURES.load(Ordering::Relaxed));
        let served = self.heap_textures_pass(list, heap, host, sync);
        crate::stallmark::step(crate::stallmark::TEXTURE_PASS, began);
        crate::texpace::note_pass(
            crate::frame::current(),
            began.elapsed(),
            HEAP_TEXTURE_BYTES.load(Ordering::Relaxed).saturating_sub(bytes),
            HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(slots),
            served,
        );
        served
    }

    fn heap_textures_pass(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        // The slots the title wrote and a round has not made yet (`VICTORY_BINDLESS_LAZY`) are queued first.
        heap.flush_lazy();
        // RED1: the pass ahead of a decoration bake (the bake keeps what it draws, so a texture it reads
        // must be made now, with levels) has the line of the texture room `VICTORY_BAKE_ROOM_PERCENT`
        // says, not the one the other passes have.
        let _bake_room = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake).then(crate::resource::bake_room);
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::may_make(memory);
        // Tiles taken back from levels the title let go and from cold
        // textures, for the hot ones that wait (`crate::priority`).
        crate::tiles::pass(crate::resource::headroom_lately());
        // The window of the levels the shaders sample at moves along (`crate::lodfeed`).
        crate::lodfeed::tick();
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        let baking = crate::texture::BAKING.get();
        if baking {
            host.texture_slots_bake_written(frame);
        }
        host.texture_slots_short(frame);
        // Slots whose texture's memory was written after they were looked at clean (`VICTORY_TEX_WATCH`, `crate::texwatch`):
        // due now, and brought up to date in this very pass.
        host.texture_slots_watched(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And when the card takes larger levels than at their upload, the
        // textures whose upload left a held level without the card's memory
        // are uploaded again (under the same cap the same levels would be
        // left out again).
        // (Also without room: a texture draws read through a table may be
        // asked for again past the line, and what hot textures lack is
        // counted, `crate::priority`.)
        host.texture_slots_waiting(frame);
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        // `VICTORY_RECHECK_MS`: the looks due by their time and not by their frames come first (a budget of them).
        let clock = if (crate::mosaic4::clock_on() || crate::mosaic4::defer_on() || crate::mosaic4::stable_on()) && !baking && !idle_ahead::active() {
            crate::mosaic4::clock()
        } else {
            0
        };
        let (mut due, census, timed) = host.texture_slots_due_at(frame, clock, if baking { 1 << 16 } else { 4096 });
        // `VICTORY_TEX_AHEAD_IDLE`: a step of the idle helper makes only the slots that are ready (`idle_ahead::ready`).
        if idle_ahead::active() {
            host.texture_slots_ready(&mut due, crate::host::coarse_ms() + 1, idle_ahead::Settings::get().min_age_ms);
        }
        // (Those that are due later after all that are due.)
        let on_time = due.len() - timed;
        // `VICTORY_TEX_PACE`: the backlog the first-picture rule looks at is the slots that need an upload, not every one due
        // (thousands wait only for a look in steady play).
        let upload_backlog = if crate::texpace::on() { host.texture_slots_upload_due(frame) } else { 0 };
        // TEXUP2 (`VICTORY_TEX_ONSCREEN=1`): the slots whose first level dropped (finer levels arrived) and the ones the
        // shaders were seen to sample come first, and their textures are told to be hot (`crate::texprio`).
        let onscreen: std::collections::HashSet<u32> = if crate::texprio::on() && !baking {
            // (Not the looks by the clock, which are first and keep their reserved place.)
            crate::texprio::order(&mut due[timed..], |index| {
                let Some(View::Placed(false, _, desc)) = heap.handle(index).and_then(crate::descriptor::view) else {
                    return (false, false);
                };
                let first = crate::resource::first_mip(&desc);
                let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                (crate::texprio::arrived(index, first), crate::lodfeed::seen_within(start, 3))
            })
        } else {
            std::collections::HashSet::new()
        };
        // `VICTORY_TEX_PACE`: what has been left due for long goes ahead of the rest of what is not on screen, and is given its
        // whole upload (a texture is never held on its small levels, nor behind the others, for ever).
        let aged: std::collections::HashSet<u32> = if crate::texpace::on() && !baking {
            let now = crate::host::now_ms();
            crate::texpace::promote(&mut due, &onscreen, |slot| crate::texpace::aged_now(slot, frame, now))
        } else {
            std::collections::HashSet::new()
        };
        crate::resource::set_entry_backlog(on_time >= 1024);
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            // The ordinary pass, and the backlog's, follow the frame time when `VICTORY_TEXTURE_PACE_MS` says so
            // (`crate::pace`): a share of what they would have, by how slow the frames are.
            None if !required => {
                let (bytes, span) = crate::texpace::scaled(per_frame, span, crate::texpace::share(frame, crate::host::now_ms()));
                // `VICTORY_TEX_PACE`: a cap on what the frame's passes take together, whatever the catch-up would.
                let (bytes, span) = crate::texpace::capped(bytes, span, frame);
                (span, bytes)
            }
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };

        let began = std::time::Instant::now();
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        // Read once for the pass: a bake that sent some of its uploads to the copy queue waits for them, and a switch
        // that changed half way must not leave a slot unpublished.
        let bake_ahead = sync.is_some() && bake_async() && !idle_ahead::active();
        let _in_a_bakes_pass = bake_ahead.then(crate::texture::ahead::bake_pass);
        // What the pass had uploaded when it began.
        let uploaded_before = (HEAP_TEXTURE_BYTES.load(Ordering::Relaxed), HEAP_TEXTURES.load(Ordering::Relaxed));
        // `VICTORY_BAKE_PAR`: a bake's pass asks the kernel about the memory of the next slots on several threads at once
        // (`crate::bake_par`); the loop below reads its slot's answer in its turn, if the view it looks up now is the one the
        // question was asked of.
        let par = if sync.is_some() { crate::bake_par::threads() } else { 0 };
        let cx = SlotsCx {
            frame,
            most,
            span,
            bytes_at_most,
            required,
            baking,
            clock,
            upload_backlog,
            onscreen: &onscreen,
            aged: &aged,
            bake_ahead,
            began,
            room,
        };
        let end = match sync.as_deref_mut() {
            Some(s)
                if baking
                    && !bake_ahead
                    && !idle_ahead::active()
                    && s.chunks.is_some()
                    && crate::bake_shards::shards() >= 1 =>
            {
                Self::texture_slots_sharded(&cx, list, heap, host, s, &due)
            }
            other => Self::texture_slots_loop(&cx, list, heap, host, other, &due, par),
        };
        if end.removed {
            return false;
        }
        served = end.served;
        let at_now = end.at_now;
        // `VICTORY_TEX_PACE`: what the pass left due for the frames after it, and for how long the oldest of it has waited.
        if crate::texpace::on() {
            let from = if served { due.len() } else { at_now.saturating_sub(1).min(due.len()) };
            let up_bytes = HEAP_TEXTURE_BYTES.load(Ordering::Relaxed).saturating_sub(uploaded_before.0);
            let up_slots = HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(uploaded_before.1);
            crate::texpace::note_left(frame, crate::host::now_ms(), &due[from..], up_bytes / up_slots.max(1));
        }
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        served
    }

    /// The loop of the texture pass over the slots in `due` (the slice of them this call makes): the whole pass, or one
    /// shard of a bake's (`VICTORY_BAKE_SHARDS`, `crate::bake_shards`), which runs it over the slots of the textures it
    /// owns, on its own thread, into a list of its own.
    #[allow(clippy::too_many_arguments)]
    fn texture_slots_loop(
        cx: &SlotsCx<'_>,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
        due: &[(u32, u64)],
        par: usize,
    ) -> SlotsEnd {
        let SlotsCx {
            frame,
            most,
            span,
            bytes_at_most,
            required,
            baking,
            clock,
            upload_backlog,
            onscreen,
            aged,
            bake_ahead,
            began,
            room,
        } = *cx;
        let mut room = room;
        let mut served = true;
        let mut at_now = 0usize;
        let mut since_asked = 0u64;
        let mut refused = 0;
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // (The slot the answers begin at, and each slot's address, length and the bytes mapped there.)
        let mut probed_at = 0usize;
        let mut probed: Vec<Option<(usize, usize, u64)>> = Vec::new();
        for (pos, (index, write)) in due.iter().copied().enumerate() {
            at_now = pos + 1;
            // `VICTORY_RECHECK_MS`: the byte budget of uploads stops the uploads, not the looks (a look reads 48 KiB and
            // uploads nothing; a look that finds a change leaves its slot for a pass with bytes to spare). The time of
            // the pass stops both.
            let over = SPENT.load(Ordering::Relaxed) >= bytes_at_most;
            if began.elapsed() > span || (over && clock == 0) {
                served = false;
                break;
            }
            if over {
                served = false;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            let mut found_by_look = false;
            if let Some((at, len, print, looks, uploaded, blank)) = host.texture_slot_checked(index) {
                let (now, parts) = crate::texture::fingerprint_parts(at, len);
                if now == print {
                    changed::baseline(index, parts);
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    // As it was: from here on a write to its memory is told (`VICTORY_TEX_WATCH`), the looks go on as a
                    // backstop. A pass that has armed enough looks again in two frames, at the same look.
                    if crate::texwatch::arm(index, at, len, frame) == crate::texwatch::Arm::Later {
                        host.texture_slot_recheck(index, write, frame + 2, (at, len), print, looks, uploaded);
                        continue;
                    }
                    // `VICTORY_TEX_WATCH_UPLOAD`: a suspicious source that the caps of the pass left unarmed at its upload is
                    // armed at this look (`Already`: nothing to do).
                    if blank != 0 && crate::mosaic4::watch_upload_on() {
                        use crate::mosaic4::SUSPECT;
                        match crate::texwatch::arm_upload(index, at, len, frame) {
                            crate::texwatch::Arm::Armed => {
                                SUSPECT[3].fetch_add(1, Ordering::Relaxed);
                                SUSPECT[10].fetch_add(1, Ordering::Relaxed);
                            }
                            crate::texwatch::Arm::Later => {
                                SUSPECT[4].fetch_add(1, Ordering::Relaxed);
                            }
                            crate::texwatch::Arm::Not => {
                                SUSPECT[5].fetch_add(1, Ordering::Relaxed);
                            }
                            crate::texwatch::Arm::Already => {}
                        }
                    }
                    // MOSAIC1 (`VICTORY_MOSAIC=2`): a source that was as noisy as random bytes at its last upload is
                    // looked at again next frame, until it changes (the title has filled it) or the time is up.
                    if crate::mosaic::level() >= 2 && crate::mosaic::look_again(at, crate::host::now_ms()) {
                        host.texture_slot_recheck(index, write, frame + 1, (at, len), print, looks, uploaded);
                        continue;
                    }
                    // The next look is due in the frames of `RECHECK_FRAMES` or, with `VICTORY_RECHECK_MS`, when the
                    // time of `crate::mosaic4::gap_ms` has passed, whichever is first (which also lets the schedule go
                    // on past the frames' five looks).
                    // (`VICTORY_HEAP_RECHECK_EVERY=<frames>` (diagnostic, off): after the last scheduled look the
                    // memory is still looked at that often, for the whole run. `VICTORY_TEX_RECHECK_LATE=<frames>`: the
                    // same for the slots that were found changed late; with the clock, or when
                    // `VICTORY_RECHECK_LATE_MS` have passed, whichever is first.)
                    let mode = crate::mosaic4::mode();
                    let suspicious = blank != 0 || (mode == 2 && crate::lodfeed::seen_within(at, 3));
                    match crate::mosaic4::next_look(
                        looks,
                        suspicious,
                        || changed::was_late(index),
                        recheck_every(),
                        changed::late_every(),
                        mode,
                        &RECHECK_FRAMES,
                        frame,
                        crate::mosaic4::clock(),
                    ) {
                        Some((due, looks)) => {
                            host.texture_slot_recheck_by(index, write, due, (at, len), print, looks, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                // Past the byte budget the look has seen the change and the upload waits: the slot stays due.
                if over {
                    continue;
                }
                // `VICTORY_UPLOAD_STABLE`: not at the first change seen (the title may be filling the memory still, and a copy
                // made now is a mosaic of its own): another look a short interval on, and the upload when two read the same.
                if !required
                    && !baking
                    && crate::mosaic4::stable_on()
                    && !host.texture_slot_stable(index, write, now, crate::mosaic4::clock()).go()
                {
                    continue;
                }
                // MOSAIC4: a texture uploaded while its memory was blank (zeros) that is filled now: counted, with how long
                // the card showed the blank one.
                if blank != 0 {
                    crate::mosaic4::ZERO[1].fetch_add(1, Ordering::Relaxed);
                    crate::mosaic4::ZERO[2].fetch_add(crate::mosaic4::clock().saturating_sub(blank), Ordering::Relaxed);
                }
                if recheck_soon() {
                    again_in = 1;
                }
                found_by_look = true;
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                // Which look found it, how far behind the picture may have been, which windows differ: counted for every
                // finding (`changed`); the log is for the late ones (the title rewrote the texture in place long after
                // its upload) and a few early ones (it filled the memory after writing the view).
                let look = usize::from(looks);
                let behind = changed::gap(look, frame.saturating_sub(uploaded), &RECHECK_FRAMES);
                // (With `VICTORY_RECHECK_MS`: the look's gap in milliseconds, 0 when the clock is off.)
                let ms_behind = if crate::mosaic4::clock_on() { crate::mosaic4::gap_ms(look).unwrap_or(0) } else { 0 };
                let windows = changed::windows_differing(changed::swap_baseline(index, parts), parts);
                let class_n = changed::count(look, behind, windows);
                if look >= changed::LATE {
                    changed::note_late(index);
                    // MOSAIC4: a late finding (the look is the only thing that found it) says which other addresses show
                    // its pages (the diagnostics build, the first few and then one in 256).
                    #[cfg(feature = "diagnostics")]
                    late_finding_aliases(index, at, len, looks, frame.saturating_sub(uploaded));
                }
                let level = changed::report(look, class_n, changed::report_all());
                if level != changed::Report::Quiet {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    macro_rules! found {
                        ($log:ident, $what:literal) => {
                            tracing::$log!(
                                first_level = first,
                                blocks_shown_elsewhere = elsewhere.len(),
                                slot = index,
                                address = format_args!("{at:#x}"),
                                bytes = len,
                                frames_after_upload = frame.saturating_sub(uploaded),
                                looks,
                                frames_behind_at_most = behind,
                                ms_behind_at_most = ms_behind,
                                windows_changed = windows,
                                changed = n + 1,
                                $what
                            )
                        };
                    }
                    if level == changed::Report::Warn {
                        found!(
                            warn,
                            "a texture picked by index changed long after its upload with nothing to tell of it: uploaded again"
                        );
                    } else {
                        found!(
                            info,
                            "a texture picked by index was filled after its upload with nothing to tell of it, as a title does after writing the view: uploaded again"
                        );
                    }
                }
            }
            // Past the byte budget only the looks go on (`VICTORY_RECHECK_MS`).
            if over {
                continue;
            }
            if par > 1 && pos >= probed_at + probed.len() {
                let end = (pos + crate::bake_par::WINDOW).min(due.len());
                let asked: Vec<Option<(usize, usize)>> = due[pos..end]
                    .iter()
                    .map(|&(slot, _)| match heap.handle(slot).and_then(crate::descriptor::view) {
                        Some(View::Placed(false, resource, desc)) => {
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            let first = crate::resource::first_mip(&desc);
                            let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                            Some((address as usize, len as usize))
                        }
                        _ => None,
                    })
                    .collect();
                probed = crate::bake_par::map(&asked, par, |slot| {
                    slot.map(|(at, len)| (at, len, crate::texture::mapped_bytes(at as *const u8, len)))
                });
                probed_at = pos;
            }
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                if crate::texprio::on() {
                    crate::texprio::note_first(index, first);
                }
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = match probed.get(pos.wrapping_sub(probed_at)) {
                    Some(&Some((at, bytes, mapped))) if at == address as usize && bytes == len as usize => mapped,
                    _ => crate::texture::mapped_bytes(address as *const u8, len as usize),
                };
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    crate::texwatch::disarm(index);
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    // A step of the idle helper leaves a texture that is not all mapped for the ordinary pass.
                    if idle_ahead::active() {
                        continue;
                    }
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
                // `VICTORY_UPLOAD_STABLE`: an upload again that a notice (not a look) asked for waits the same way: the
                // memory is read now, and again a short interval on.
                if partly.is_none()
                    && !required
                    && !baking
                    && !found_by_look
                    && crate::mosaic4::stable_on()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle))
                    && !host
                        .texture_slot_stable(index, write, crate::texture::fingerprint(address, len), crate::mosaic4::clock())
                        .go()
                {
                    continue;
                }
                // `VICTORY_BLANK_DEFER`: a first upload of a source that reads blank (the title has not filled it) waits
                // and is looked at again by the clock; after `DEFER_MS` it is uploaded as it is (black textures exist).
                if partly.is_none()
                    && !required
                    && !baking
                    && crate::mosaic4::defer_on()
                    && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle))
                    && defer_blank(host, index, write, address, len)
                {
                    continue;
                }
                // `VICTORY_TEX_AHEAD_IDLE`: a step makes a texture only from memory seen twice, `SIGHT_GAP_MS` apart, with the
                // same fingerprint and not blank (a source the title has not filled is left, and its age starts over).
                if idle_ahead::active() && !idle_ahead::sight_ok(host, index, write, address, len) {
                    continue;
                }
            }
            // (A step makes placed textures only: the memory of a texture object cannot be looked at.)
            if idle_ahead::active() && there.is_none() {
                continue;
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                break;
            }
            // `VICTORY_BAKE_CHUNK`: a chunk is full: its list goes to the thread that submits it, the pass goes on in
            // the next one, and the slots of the chunks whose submission has been waited for are published now (none
            // before: their copies have not run).
            if let Some(s) = sync.as_deref_mut()
                && s.chunks.as_ref().is_some_and(|c| c.full())
            {
                let ready = s.chunks.as_mut().map(|c| c.rotate(&mut s.publish, &mut s.keep)).unwrap_or_default();
                if idle_ahead::active() {
                    // (A step of the idle helper shows them after its submission has finished: `idle_ahead::step`.)
                    idle_ahead::hold(ready);
                } else {
                    for (index, handle, key) in ready {
                        let _ = host.publish_uploaded_slot(index, handle, key);
                    }
                }
            }
            // The list this slot's upload is recorded into: the chunk in hand, or the one the pass was given.
            let list: &HostList = match sync.as_deref().and_then(|s| s.chunks.as_ref()) {
                // SAFETY: the chunker's list lives in its box until the next `rotate` or `finish`, both called at
                // the top of an iteration, after the last use of this reference.
                Some(chunks) => unsafe { &*chunks.current_list() },
                None => list,
            };
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let sync_bake = sync.is_some();
            // (For the breakdown of the uploads: asked before the slot is made from this view.)
            // (Only for the counters of the causes, which are kept with `changed::tracked`: two locks of the queue a due slot.)
            let tracked = changed::tracked();
            let was_made = tracked && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
            let prior_mapped = if tracked { host.texture_slot_mapped(index) } else { 0 };
            let shows_other = !baking
                && !sync_bake
                && crate::resource::held_only()
                && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let (view, bake_key) = if sync_bake {
                match heap.handle(index).and_then(|handle| host.prepare_bake_slot(index, handle)) {
                    Some((view, key)) => (Some(view), Some(key)),
                    None => (None, None),
                }
            } else {
                let view = heap.handle(index).and_then(|handle| {
                    if shows_other || late { crate::descriptor::view(handle) } else { host.mirror(index, handle, true) }
                });
                (view, None)
            };
            let at_once = || {
                if (late || bake_key.is_some()) && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            // `VICTORY_UPLOAD_LEVELS` (TEXUP2): which levels the host copy holds the bytes of already; none changed: nothing
            // to upload; some: the upload writes those (`crate::texture::levels`).
            let verdict = if tabled { None } else { crate::texture::levels_verdict(resource) };
            let same = !tabled
                && match &verdict {
                    Some(verdict) => verdict.mask == 0,
                    None => crate::texture::unchanged(resource, first),
                };
            if crate::texprio::on()
                && onscreen.contains(&index)
                && let Some(copy) = crate::resource::made_copy(resource)
                && let Some(tiled) = copy.tiled.as_ref()
            {
                // (ROOM2: on screen whether or not this pass has anything to upload for it.)
                tiled.note_seen();
                if !same {
                    tiled.note_sampled();
                }
            }
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if crate::mosaic4::alias_pending() {
                    crate::mosaic4::alias_served(index, false);
                }
                if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else {
                    if shows_other && let Some(handle) = heap.handle(index) {
                        let _ = host.mirror(index, handle, true);
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let Some(handle) = heap.handle(index) {
                            host.texture_slot_show_after(list, index, handle);
                        }
                    } else {
                        at_once();
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let (print, parts, blank) = crate::texture::fingerprint_scan(at, len, scan_blank());
                        changed::baseline(index, parts);
                        let suspicious = note_suspect(host, index, write, (at, len), frame, blank);
                        host.texture_slot_recheck_by(index, write, first_due(again_in, frame, suspicious), (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            // (A bake's pass, `VICTORY_BAKE_ASYNC`, does the same and waits for the uploads at its end.)
            let ahead = if takes_ahead(late, bake_ahead, tabled, texture.is_some_and(crate::pool::fresh)) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                // (The bake's slots are published by the bake, after its wait: not by a flip of the lists' kind.)
                if !sync_bake && let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            // `VICTORY_TEX_PACE`, the first picture: a texture the card holds nothing of yet is given its smallest levels
            // now (while a backlog is due, or half of the frame's budget is gone) and the finer ones in the next frame.
            let mut tail_left = false;
            let verdict = match verdict {
                // (Not the ones on screen, which the player looks at, nor the ones left due for long.)
                Some(v)
                    if !baking
                        && !sync_bake
                        && partly.is_none()
                        && ahead.is_none()
                        && view.is_some()
                        && !onscreen.contains(&index)
                        && !aged.contains(&index) =>
                {
                    match crate::texpace::tail_wanted(upload_backlog, SPENT.load(Ordering::Relaxed), bytes_at_most)
                        .and_then(|tail| crate::texture::tail_verdict(resource, &v, tail))
                    {
                        Some((cut, left)) => {
                            crate::texpace::note_tail(left);
                            tail_left = true;
                            Some(cut)
                        }
                        None => Some(v),
                    }
                }
                other => other,
            };
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                crate::texture::levels::set_pending(
                    verdict.map(|verdict| crate::texture::levels::Pending { resource: resource as usize, verdict }),
                );
                readable(list, sampled.kind, view, None);
                crate::texture::levels::set_pending(None);
                crate::texture::PICKING.set(None);
            }
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                match &ahead {
                    // On the copy queue: published when its copy has run (the bake waits for those at its end).
                    Some(crate::texture::ahead::Taken::New(job) | crate::texture::ahead::Taken::Known(job)) => {
                        sync.ahead.push((job.clone(), index, handle, key));
                    }
                    None => sync.publish.push((index, handle, key)),
                }
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                host.texture_slot_flip(list, index, handle);
            }
            if late && let Some(handle) = heap.handle(index) {
                host.texture_slot_show_after(list, index, handle);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(crate::host::relax::Kind::Diagnostics, move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return SlotsEnd { served: false, at_now, removed: true };
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            if crate::mosaic4::alias_pending() {
                crate::mosaic4::alias_served(index, bytes > 0);
            }
            // What made this upload (the breakdown of TEXUP2's counters).
            let cause = if found_by_look {
                1
            } else if partly.is_some() || prior_mapped > 0 {
                2
            } else if was_made {
                3
            } else {
                0
            };
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && !tail_left && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            if ahead.is_none()
                && let Some(chunks) = sync.as_deref_mut().and_then(|s| s.chunks.as_mut())
            {
                chunks.note(bytes);
            }
            if ahead.is_none()
                && let Some(s) = sync.as_deref_mut()
            {
                s.bytes += bytes;
            }
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::may_make(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            if tracked {
                crate::texture::levels::count_cause(cause, bytes);
            }
            if tail_left {
                // The first picture is up: the slot is due again in the next frame for the finer levels, as one that has no
                // picture yet (the look then finds them without a noted digest and writes them).
                host.texture_slot_tail(index, write, frame + 1);
                continue;
            }
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let (print, parts, blank) = crate::texture::fingerprint_scan(at, len, scan_blank());
                    changed::baseline(index, parts);
                    let suspicious = note_suspect(host, index, write, (at, len), frame, blank);
                    host.texture_slot_recheck_by(index, write, first_due(again_in, frame, suspicious), (at, len), print, 0, frame);
                    idle_ahead::uploaded(index, bytes, blank);
                }
                None => {
                    host.texture_slot_done(index, write, again);
                    idle_ahead::uploaded(index, bytes, false);
                }
            }
        }
        SlotsEnd { served, at_now, removed: false }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// `VICTORY_LUX` (`crate::lux`): before the title's program that moves its lux block runs, the ends of its
    /// range are the wanted value, in the constants the program reads (title memory the title writes again
    /// before the next frame's dispatch).
    fn force_lux(&self, p: &HostPipeline) {
        let Some(value) = crate::lux::forced() else {
            return;
        };
        let Some(stage) = p.stages.first() else {
            return;
        };
        for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Cbv && u.root == RootType::Table) {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                continue;
            };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else {
                continue;
            };
            let needs = crate::lux::NEEDS;
            if size >= needs
                && crate::rawread::committed(crate::rawread::Site::Lux, address as usize, needs as usize)
            {
                once!(value, "VICTORY_LUX: the range of the title's lux block is forced to a value");
                // (The title may unmap them since the check: then nothing is written.)
                crate::lux::force(address, value);
                return;
            }
        }
    }

    /// `VICTORY_EXPOSURE_BIAS` (`crate::exposure`): before the title's exposure pass draws, both limits of its exposure
    /// value are moved by the bias, in the constants its pixel stage reads.
    fn force_exposure(&self, p: &HostPipeline, bias: f32) {
        let Some(stage) = p.stages.iter().find(|s| s.shader.stage == "pixel") else {
            return;
        };
        for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Cbv && u.root == RootType::Table) {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                continue;
            };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else {
                continue;
            };
            let needs = crate::exposure::NEEDS;
            if size >= needs
                && crate::rawread::committed(crate::rawread::Site::Exposure, address as usize, needs as usize)
            {
                if crate::exposure::apply(address, bias) {
                    once!(bias, "VICTORY_EXPOSURE_BIAS: the limits of the title's exposure value are moved by the bias");
                    return;
                }
            }
        }
    }

    /// `VICTORY_EXPOSURE_RATE` (`crate::exposure`): before the title's exposure pass draws, the step of its adaptation
    /// is multiplied by the rate's factor, in the constants its pixel stage reads.
    fn force_exposure_rate(&self, p: &HostPipeline, rate: crate::exposure::Rate) {
        let Some(stage) = p.stages.iter().find(|s| s.shader.stage == "pixel") else {
            return;
        };
        for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Cbv && u.root == RootType::Table) {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                continue;
            };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else {
                continue;
            };
            let needs = crate::exposure::RATE_NEEDS;
            if size >= needs
                && crate::rawread::committed(crate::rawread::Site::ExposureRate, address as usize, needs as usize)
            {
                if crate::exposure::scale_rate(address, rate) {
                    once!(?rate, "VICTORY_EXPOSURE_RATE: the step of the title's exposure adaptation is multiplied by the rate's factor");
                    return;
                }
            }
        }
    }

    /// `VICTORY_EXPOSURE_TRACE` (`crate::exposure`): a line for a draw of a pass of the title's exposure chain, with the
    /// constants that decide its exposure, read from the buffer its pixel stage reads them from.
    fn trace_exposure(&self, p: &HostPipeline, pass: crate::exposure::Pass) {
        let Some(stage) = p.stages.iter().find(|s| s.shader.stage == "pixel") else {
            return;
        };
        for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Cbv && u.root == RootType::Table) {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                continue;
            };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else {
                continue;
            };
            let needs = crate::exposure::TRACE_NEEDS;
            if size >= needs
                && crate::rawread::committed(crate::rawread::Site::ExposureTrace, address as usize, needs as usize)
            {
                let Some(words) = crate::exposure::traced(address) else {
                    return;
                };
                let due = crate::exposure::always(pass) || {
                    let mut last = crate::exposure::last(pass).lock().unwrap_or_else(|e| e.into_inner());
                    crate::exposure::due(&mut last, &words)
                };
                if due {
                    tracing::info!(
                        frame = crate::frame::current(),
                        pass = ?pass,
                        constants = %crate::exposure::describe(&words),
                        "exposure trace: a pass of the title's exposure chain draws"
                    );
                }
                return;
            }
        }
        // A pass with no constants of its own (the reset writes a constant): its draw is the news.
        if pass == crate::exposure::Pass::Reset {
            tracing::info!(frame = crate::frame::current(), pass = ?pass, "exposure trace: a pass of the title's exposure chain draws");
        }
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The title's skinning for the structure builder, if listed
        // (`VICTORY_SKIP_BVH_SKINNING`): nothing reads what it writes while
        // the builder is off.
        if crate::pipeline::is_bvh_skinning_skipped(self.pipeline as This) {
            return;
        }
        // The hit shading while no structures are built (the default; `VICTORY_RT_RESOLVE=1` runs it): no hit to shade.
        if crate::pipeline::is_resolve_idle(self.pipeline as This) {
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if p.stages.first().is_some_and(|s| s.shader.lux) {
            self.force_lux(p);
        }
        // The groups the dispatch runs (counted in threads: whole groups of them), for what its shaders can write.
        let groups = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten()
            .map_or([x, y, z], |size| dispatch_groups([x, y, z], size));
        let _extent = crate::host::precise::extent(groups);
        // A program translated for runs of dispatches (`fuse`): this dispatch is a record of a table, and the run
        // open takes it or is made first, before the host list is given anything of this one.
        let shaped = p.stages.first().is_some_and(fuse::shaped);
        if shaped || self.fuse_open() {
            self.fuse_room(list, p, groups, shaped);
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        // (A member of a run is not a command of the card: the run is noted when it is made, `fuse`.)
        #[cfg(feature = "diagnostics")]
        if !shaped {
            list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z} g {}x{}x{}", groups[0], groups[1], groups[2]), true));
        }
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // The title's waits that are held (`VICTORY_PRECISE_BARRIERS`): one goes in front of this
        // dispatch if it reads or writes what something before the wait wrote.
        let mut wait = false;
        if self.lazy.is_some() {
            let access = self.access(p, true);
            wait = self.lazy_op(crate::list::lazy::Class::Dispatch, Some(&access));
        }
        if shaped {
            // The wait goes after the dispatches of the run, which it is the title's wait for.
            if wait {
                self.fuse_flush(list, fuse::WAIT);
                crate::list::emit_uav_wait(list);
            }
            self.fuse_add(list, p, groups);
        } else {
            if wait {
                crate::list::emit_uav_wait(list);
            }
            fuse::plain();
            // SAFETY: an open list with everything set.
            unsafe { list.list.Dispatch(x, y, z) };
            list.drew();
        }
        self.dispatched(p);
        // What it wrote, scanned for NaN and infinities (`VICTORY_BUFFER_NAN`); that replaces the
        // list's compute root signature and pipeline.
        #[cfg(feature = "diagnostics")]
        if self.buffer_scan(list, p) {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(stage) = p.stages.first()
            && let Some(role) = stage.shader.ambient
            && crate::ambient::wanted()
        {
            let outcome = if crate::pipeline::builder_lights() && !crate::ambient::with_traced() {
                Err(crate::ambient::BUILDER_RUNS)
            } else {
                self.ambient(list, p, role)
            };
            let raised = outcome.is_ok();
            crate::ambient::note(&stage.shader.hash, &stage.shader.container, role, outcome);
            if raised {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`): the size of the image it raised, or why it did
    /// not.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> Result<[u32; 2], &'static str> {
        use crate::ambient::{Role, Views};
        let t = p.stages.first().ok_or("no stage")?.translated();
        let heap = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()
            .ok_or("no host view heap is set")?;
        // Where this program has its images: by shader register, as each
        // variant of the title's programs has them at other places.
        let places = crate::ambient::places(role, &t.used)?;
        let entry = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return Err("its table is not set");
            };
            let resource = match crate::descriptor::view(table + u64::from(offset) * 4) {
                Some(View::Shader(r, _) | View::Unordered(r, ..)) => r,
                _ => return Err("its view is not a shader view"),
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This).ok_or("its resource has no host copy")?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Ok((desc, heap.gpu_handle((start + offset * 4) / 32), resource))
        };
        let (of, image, image_resource) = entry(places.image)?;
        let (seen, depth) = if role == Role::Resolve {
            let (seen, depth, _) = entry(places.depth)?;
            (seen, depth)
        } else {
            (of, image)
        };
        // `VICTORY_AMBIENT_WATCH`: the title's diffuse-light image, looked at from time to time.
        #[cfg(feature = "diagnostics")]
        if role == Role::Resolve {
            crate::ambient::watch_note(image_resource as This);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = image_resource;
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT, or the 16-bit float RGBA that stands in for it with
        // `VICTORY_R11G11B10_AS_F16`: the pass reads and writes the image through a typed view, three channels of it.)
        let format = if role == Role::Resolve { 42 } else { crate::resource::target_format(26) as i32 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || volume != (role == Role::Air) {
            return Err("its image is of another format or dimension");
        }
        if role != Role::Resolve && format != 26 {
            once!("the indirect light stand-in (VICTORY_AMBIENT) runs on 16-bit float images (VICTORY_R11G11B10_AS_F16)");
        }
        if (seen.Width, seen.Height) != (of.Width, of.Height) {
            return Err("its depth is of another size than its image");
        }
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            let slots = stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs).map(|v| v.0);
            for slot in slots.chain(fold::indexed_slots(t)) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool, memo: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // A shader view this list brought up to date for the same record, with nothing changed since, and the
        // host's slot still made from it: not gone through again (`VICTORY_TABLE_READY`).
        self.ready.count(8, 1);
        let memo = memo && u.kind == ResourceType::Srv;
        if memo
            && let Some(key) = host.mirror_known(index, handle)
            && let Some(hit) = self.ready.hit(handle, key, &ready::Now::of(list), true)
        {
            State::ready_depth(hit.depth);
            return;
        }
        // (Before the asks it stamps.)
        let world = crate::shadow::world();
        if let Some(view) = host.mirror(index, handle, true) {
            match memo.then(|| host.mirror_known(index, handle)).flatten() {
                Some(key) => {
                    self.readable_noted(list, u, &view, (handle, key, world), true);
                }
                None => readable(list, u.kind, &view, Some(u)),
            }
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let _time = crate::opcost::time(crate::opcost::Op::Tables);
        let dense = plan_dense();
        let lanes = key_lanes();
        self.overlay_words.clear();
        let mut fresh = [0u64; 4];
        // The groups made afresh only because their table reaches past the host's slots (timed:
        // `descriptor::usage`).
        let mut past = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host().is_some_and(|host| {
                            // (What the title's tables do with its heap is
                            // counted: `descriptor::usage`.)
                            let last = group.last_slot(heap, table);
                            let snapshot = last.is_some_and(|i| i >= host.count());
                            if let Some(last) = last {
                                host.usage().table(last, snapshot);
                            }
                            if snapshot {
                                past[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                            }
                            snapshot
                        })
                    }),
                    _ => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        let memo = ready::on();
        // The rule the list's notes hold by, and whether the textures a table's entries depend on are worked out
        // (`VICTORY_EPOCH_TARGETED`; also for the census).
        let targeted = crate::host::gens::targeted();
        let want = ready::want_deps();
        let timed = crate::descriptor::usage::profile().then(std::time::Instant::now);
        let mut direct = 0u64;
        for &(g, e) in &plan.direct {
            let group = &plan.groups[g];
            if !selected_slot(&fresh, group.slot) {
                direct += 1;
                self.table_entry(list, &group.entries[e], compute, memo);
            }
        }
        if let Some(begun) = timed {
            crate::descriptor::usage::in_place(begun.elapsed().as_nanos() as u64, direct);
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut remade = selected_slot(&past, slot).then(|| host.usage().remake());
            let mut selected: Vec<u32> = group
                .indexed
                .iter()
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The descriptors whose views this program leaves unmade (it reads them through windows): a table
            // made so is not the one a program that reads their views is given.
            let skip: &[u32] = if crate::descriptor::window::level() >= 2 { &group.skip } else { &[] };
            // A table a persistent run serves (`VICTORY_BINDLESS_RUNS`, `draw/runs.rs`).
            let eligible = runs::eligible(group, host, n, &selected, skip, heap.index(table).filter(|first| first + n <= host.count()));
            // A group of a program that reads its table as an overlay: a call that differs from the list's base
            // table of the group in a few entries makes only those (`draw/overlay.rs`).
            let overlaid = group.overlay
                && overlay::on()
                && eligible.is_none()
                && selected.is_empty()
                && group.indexed.is_empty()
                && group.by_descriptor.last().is_some_and(|d| d.0 < 32);
            if overlaid {
                match self.overlay_serve(list, group, heap, host, table, n, skip) {
                    overlay::Served::Base(first) => {
                        made.push((slot, first * 32));
                        continue;
                    }
                    overlay::Served::NoRoom => {
                        made.push((slot, u32::MAX));
                        continue;
                    }
                    overlay::Served::No => {}
                }
            }
            // A group the program reads only at the entries it names: a table made afresh holds only those
            // (`VICTORY_SPARSE_TABLES`), and the entries it is known by are those.
            let named_only = group.sparse && selected.is_empty() && sparse::on();
            // Only the descriptors the program names are made when it reads the table by them alone (`VICTORY_REMAKE_NAMED`):
            // a table made so is not the one a program that names others is given. A group the translator's note made
            // sparse (`VICTORY_SPARSE_TABLES`) is made by that rule instead; the two compose by group.
            let remake_only = !named_only
                && !group.overlay
                && selected.is_empty()
                && group.indexed.is_empty()
                && !overlaid
                && match remake_named() {
                    0 => false,
                    1 => remade.is_some(),
                    _ => true,
                };
            // The table and what its entries hold (record words).
            let key = {
                let records = if named_only {
                    // SAFETY: the named descriptors are among the `n` slots of the table, in title memory.
                    unsafe { RecordHash::of_named(table, &group.by_descriptor) }
                } else {
                    // SAFETY: the `n` descriptor slots of the table, in title memory.
                    unsafe { RecordHash::of_table(table, n, lanes) }
                };
                let mut skipped = RecordHash::default();
                for &d in skip {
                    skipped.add([d, 0x5b1d_0001, 0]);
                }
                // (A table made sparse is not one a program that reads all of it may find.)
                let named = if remake_only { group.named_hash(n) } else { 0 };
                (table, if named_only { n | sparse::KEY } else { n }, records ^ skipped.0 ^ named)
            };
            if let Some(r) = remade.as_mut() {
                r.mark(Stage::Key);
                r.made(n, group.named_below(n));
            }
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), TESTED_DEPTH.get().0);
            // A run made for this table by an earlier list: this list takes it as the table it made (its entries are
            // brought up to date below as those of a table found made before are).
            let mut pkey = None;
            if let Some(e) = &eligible
                && !self.fresh_tables.contains_key(&key)
            {
                let k = runs::key_of(host, table, n, e, key.2, lanes);
                if let Some(first) = self.run_found(e, &k, table) {
                    let stamp = crate::host::gens::TableStamp::NEVER;
                    self.fresh_tables.insert(key, FreshTable { first, based: !e.cbvs.is_empty(), delta: None, stamp, ready: Vec::new() });
                }
                pkey = Some(k);
            }
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once && let Some(&(_, depth)) = known.ready.iter().find(|(r, _)| *r == reader) {
                    if list.gens().table_holds(&known.stamp, targeted) {
                        if targeted {
                            list.gens().table_kept(&known.stamp);
                        }
                        if depth {
                            TESTED_DEPTH.set((reader.3, true));
                        }
                        self.ready.count(7, 1);
                        made.push((slot, self.run_word(list, host, heap, group, table, &key, first, dense)));
                        if let Some(r) = remade.as_mut() {
                            r.mark(Stage::Hit);
                        }
                        continue;
                    }
                    list.gens().table_lost(&known.stamp, targeted);
                }
                let mut deps = crate::host::gens::TableDeps::default();
                self.ready.count(6, 1);
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    // A shader view this list brought up to date for the same record, with nothing changed since
                    // (`VICTORY_TABLE_READY`).
                    if memo
                        && u.kind == ResourceType::Srv
                        && let Some(words) = crate::descriptor::record_at(handle)
                    {
                        let key = State::record_key(words);
                        if let Some(hit) = self.ready.hit(handle, key, &ready::Now::of(list), false) {
                            State::ready_depth(hit.depth);
                            deps.add(hit.deps);
                            continue;
                        }
                        let world = crate::shadow::world();
                        if let Some(view) = crate::descriptor::view(handle) {
                            deps.add(self.readable_noted(list, u, &view, (handle, key, world), false));
                        }
                        continue;
                    }
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view, Some(u));
                        if want {
                            deps.add(ready::view_deps(&view));
                        }
                    }
                }
                for k in selected {
                    if group.entry_by(k, dense).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view, None);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The clocks as they are now: what this changed itself it need not do again. A note that
                    // holds still also covers what this reader read.)
                    let gens = list.gens();
                    if !gens.table_holds(&known.stamp, targeted) {
                        known.stamp = gens.table_stamp(want.then_some(&deps), targeted);
                        known.ready.clear();
                    } else if want {
                        gens.table_extend(&mut known.stamp, &deps);
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, depth));
                    }
                }
                made.push((slot, self.run_word(list, host, heap, group, table, &key, first, dense)));
                if let Some(r) = remade.as_mut() {
                    r.mark(Stage::Hit);
                }
                continue;
            }
            let heap_id = std::ptr::from_ref(heap) as usize;
            // The slots of a run kept for the lists to come, if the table is one (else a run of the list's chunk as before).
            let owned = eligible.as_ref().and_then(|e| crate::descriptor::host::runs().alloc(e.arena, n));
            // The entries the call's delta table makes: left null in the run.
            let delta_ks: &[u32] = match &eligible {
                Some(e) if owned.is_some() => &e.cbvs,
                _ => &[],
            };
            // A run for several tables while the heap has room to spare (`VICTORY_DYNAMIC_CHUNK`).
            let run = if host.dynamic_roomy() { chunk::size() } else { 0 };
            let Some((first, run_taken)) = (if let Some(at) = owned {
                Some((at, None))
            } else {
                self.chunk.take(heap_id, n, run, |k, settle| {
                    if !settle {
                        return host.dynamic_run(k);
                    }
                    host.dynamic(k).or_else(|| {
                        crate::host::settle_for_fence();
                        host.dynamic(k)
                    })
                })
            }) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            if let Some(r) = remade.as_mut() {
                r.mark(Stage::Alloc);
            }
            if crate::list::replay::on() {
                crate::list::replay::table(key.0 ^ u64::from(key.1).rotate_left(48) ^ key.2.rotate_left(17));
            }
            self.ready.count(4, 1);
            self.ready.count(5, u64::from(n));
            self.fresh_tables.insert(
                key,
                FreshTable { first, based: !delta_ks.is_empty(), delta: None, stamp: crate::host::gens::TableStamp::NEVER, ready: Vec::new() },
            );
            if let Some((run_first, slots)) = run_taken {
                self.dynamic.push((heap_id, run_first, slots));
            }
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry_by(k, dense).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays). (With the filter the descriptors the views give are copied
            // together at the end.)
            // (The shared store's views are copied together too: one call of the driver for the table, `VICTORY_BINDLESS`.)
            let filtering = self.filter_mode() == 1 || crate::descriptor::persist::mode() != 0;
            crate::descriptor::host::copies_hold(filtering);
            let fill = overlay::Fill {
                list,
                host,
                heap,
                group,
                table,
                title_first,
                recording,
                list_views,
                skip,
                selected: &selected,
                dense,
            };
            sparse::fresh(compute, n, group.by_descriptor.len(), group.sparse && selected.is_empty());
            #[cfg(feature = "diagnostics")]
            sparse::why(
                group.has_cbv,
                group.last_slot(heap, table).is_some_and(|i| i >= host.count()),
                n,
                group.by_descriptor.len(),
                group.entries.iter().filter(|u| u.kind == ResourceType::Cbv).count(),
            );
            if named_only {
                for &(k, _) in &group.by_descriptor {
                    overlay::fill_entry(&fill, k, first + k);
                }
                sparse::made(group.by_descriptor.len() as u64, u64::from(n));
            } else {
                for k in 0..n {
                    if remake_only && group.entry_by(k, dense).is_none() {
                        continue;
                    }
                    if delta_ks.binary_search(&k).is_ok() {
                        // (The call's delta table holds it.)
                        host.make_null(first + k);
                        continue;
                    }
                    overlay::fill_entry(&fill, k, first + k);
                }
            }
            crate::descriptor::host::copies_flush();
            crate::descriptor::host::copies_hold(false);
            if overlaid {
                self.overlay_register(group, heap, table, first, n, skip.len());
            }
            if let (Some(e), Some(at)) = (&eligible, owned) {
                self.run_made(e, pkey, at, n, table, recording, delta_ks);
            }
            if let Some(r) = remade.as_mut() {
                r.mark(Stage::Fill);
            }
            made.push((slot, self.run_word(list, host, heap, group, table, &key, first, dense)));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let view = crate::descriptor::view(handle);
                        let mut text = describe(view.as_ref());
                        if u.kind == ResourceType::Cbv
                            && let Some(View::Constant(address, size)) = view
                            && cbv_listed(&stage.shader.hash)
                        {
                            text.push_str(&constants_text(address, size));
                        }
                        text
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if let Some(bias) = crate::exposure::bias()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && p.stages.iter().any(|s| s.shader.exposure)
        {
            self.force_exposure(p, bias);
        }
        if let Some(rate) = crate::exposure::rate()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && p.stages.iter().any(|s| s.shader.exposure)
        {
            self.force_exposure_rate(p, rate);
        }
        if crate::exposure::trace()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && let Some(pass) = p.stages.iter().find_map(|s| s.shader.exposure_pass)
        {
            self.trace_exposure(p, pass);
        }
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            list.drew();
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation. From VIctory-NVIDIA (readmet3xt-lab).
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle, || self.composite_facts(p, target as This));
    }

    /// What this state says of the draw that is about to go into the presented texture `target`, for the search of
    /// the interface composite by its shape ([`crate::streamline::composite::classify`]): the target and its
    /// viewport, the pipeline's blend, what its pixel stage reads and the texture it reads, and whether the first
    /// root table has the frontend's canvas projection.
    fn composite_facts(&self, pipeline: &HostPipeline, target: This) -> crate::streamline::composite::Facts {
        use crate::streamline::composite::{Facts, Reads, Tex};
        let tex = |resource: &ID3D12Resource| {
            // SAFETY: a live texture.
            let d = unsafe { resource.GetDesc() };
            Tex {
                width: d.Width,
                height: d.Height,
                format: d.Format.0,
                flat: d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    && d.DepthOrArraySize == 1
                    && d.MipLevels == 1
                    && d.SampleDesc.Count == 1,
            }
        };
        let target = crate::resource::host_resource(target);
        let mut ps = Reads::default();
        let mut source = None;
        let mut source_is_target = false;
        if let Some(stage) = pipeline.stages.iter().find(|stage| stage.shader.stage == "pixel") {
            for u in &stage.translated().used {
                match u.kind {
                    ResourceType::Srv => {
                        ps.srvs += 1;
                        // (The first one: more than one is not the composite anyway.)
                        if source.is_none()
                            && u.root == RootType::Table
                            && let Some(Root::Table(table)) = self.graphics.get(usize::from(u.slot))
                            && let Some(View::Shader(resource, _)) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                            && let Some(texture) = crate::resource::host_resource(resource as This)
                        {
                            source_is_target = target.is_some_and(|t| t.as_raw() == texture.as_raw());
                            source = Some(tex(texture));
                        }
                    }
                    ResourceType::Sampler => ps.samplers += 1,
                    ResourceType::Cbv => ps.cbvs += 1,
                    ResourceType::Uav => ps.uavs += 1,
                    ResourceType::Other(_) => {}
                }
            }
        }
        Facts {
            triangle: true,
            targets: self.targets.len(),
            depth: self.depth != 0,
            target: target.map(tex),
            viewport: match self.viewports.as_slice() {
                [v] => Some([v.TopLeftX, v.TopLeftY, v.Width, v.Height]),
                _ => None,
            },
            blend: pipeline.blend,
            ps,
            source,
            source_is_target,
            canvas_projection: self.canvas_projection_bound(),
        }
    }

    /// Whether the first root table of the graphics state holds the legacy canvas's projection: a 480-byte
    /// constant buffer behind its descriptor at +64 bytes, whose matrix at +64 bytes is exactly [`legacy_canvas`].
    fn canvas_projection_bound(&self) -> bool {
        let Some(Root::Table(table)) = self.roots_ref(false).first() else {
            return false;
        };
        let Some(View::Constant(address, 480)) = table.checked_add(64).and_then(crate::descriptor::view) else {
            return false;
        };
        let mut matrix = [0u8; 64];
        address.checked_add(64).is_some_and(|at| crate::host::read_into(at as *const u8, &mut matrix)) && legacy_canvas(&matrix)
    }

    /// With a 1440p output (`VICTORY_NATIVE_1440P=1`, set by the runner when
    /// it patches the image for it): the frontend's last triangle is drawn
    /// in output pixels, but some screens project it against the legacy
    /// 3840x2160 canvas; for that draw the viewport is the canvas, so that
    /// the projection lands on the 2560x1440 target. The scissor and target
    /// stay 1440p. From DexNom's fork (`State::native_frontend_viewport`,
    /// GPL-3.0-or-later), by way of VIctory-NVIDIA (readmet3xt-lab).
    ///
    /// The draw is known by its shape: no depth, one 2560x1440 viewport, one
    /// 480-byte constant buffer behind the first table's second descriptor
    /// whose matrix is the legacy canvas's projection exactly ([`legacy_canvas`]).
    /// (The fork also named the two shaders by hash; the hashes are not in
    /// this repository: with `VICTORY_INTERFACE_COMPOSITE` set the pipeline
    /// must also be that pair.)
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("VICTORY_NATIVE_1440P").as_deref() == Ok("1")) || self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        let canvas = frontend_viewport(viewport)?;
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !crate::streamline::composite_wanted(|hash| pipeline.stages.iter().any(|stage| stage.shader.hash == hash)) {
            return None;
        }
        if !self.canvas_projection_bound() {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(canvas)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(crate::host::relax::Kind::RectVertices, from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(|| crate::watch::title_memory_reading_of(from, n * 3 * stride));
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            // (The list has these in the slot, not what the filter last told it.)
            self.ia_shadow.vertex = None;
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            list.drew();
            self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// A dispatch with the pipeline `p` was recorded: if its shaders can write buffers, arguments may be others from
    /// here on ([`after_dispatch`]).
    fn dispatched(&mut self, p: &HostPipeline) {
        if crate::geom::active() {
            self.geom.dispatched(self.pipeline);
        }
        let open = self.batch.as_ref().map(|b| b.wrote);
        let on = batch_stores();
        // (Whether the shaders store is looked at only where the answer is read: a batch is open and the switch is on.)
        let stores = needs_stores(open, on) && p.stages.iter().any(|stage| stage.translated().stores);
        let after = after_dispatch(batches(), on, stores, open);
        if open.is_some() {
            BATCH_COUNTS[if on && !stores { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
        match (&mut self.batch, after) {
            (Some(batch), Some(wrote)) => batch.wrote = wrote,
            (batch, _) => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::dispatched`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        #[cfg(feature = "diagnostics")]
        if self.depth_state != DEPTH_READ {
            crate::shadowdump::note_draw(self.depth, self.depth_slice, &self.viewports, &self.scissors);
        }
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title itself waits for earlier work (a barrier, a barrier group, a pipeline sync or a wait of the list):
    /// [`State::synced`], and the dispatches before it are no longer waiting for a wait ([`crate::geom`]).
    pub(crate) fn title_synced(&mut self) {
        self.geom.waited();
        self.synced();
    }

    /// A draw is about to be recorded (`VICTORY_GEOM_LOOK`, `VICTORY_GEOM_BARRIER`): counted when it follows a
    /// dispatch of the list with no wait of the title between, and with the barrier switch on, a wait for every
    /// earlier shader write goes in front of it.
    fn geom_draw(&mut self, list: &HostList) {
        use crate::geom::{C, Verdict};
        if !crate::geom::active() {
            return;
        }
        self.geom.begin(crate::geom::barrier_mode());
        let by = self.geom.by();
        let verdict = self.geom.draw(crate::geom::barrier_on());
        let (first, wait) = match verdict {
            Verdict::Ordered => return,
            Verdict::First { wait } => (true, wait),
            Verdict::Again { wait } => (false, wait),
        };
        crate::geom::add(C::Unsynced, 1);
        if first {
            crate::geom::add(C::Runs, 1);
            if crate::geom::new_pair(by, self.pipeline) {
                tracing::info!(
                    dispatch = %crate::geom::name(by),
                    draw = %crate::geom::name(self.pipeline),
                    "geometry: a draw follows a dispatch with no wait of the title between (VICTORY_GEOM_LOOK, VICTORY_GEOM_BARRIER)"
                );
            }
        }
        if wait {
            crate::geom::add(C::Barriers, 1);
            // SAFETY: an open list; a UAV barrier names no resource.
            unsafe { list.list.ResourceBarrier(&[crate::geom::uav_barrier()]) };
        }
    }

    /// A vertex or index view (`index`) of the draw about to be recorded, on `shadow`: counted (`VICTORY_GEOM_LOOK`),
    /// and with `VICTORY_GEOM_HOLD` a view longer than its copy says the draw is not to be recorded (false), and a
    /// view under a shader write of a submission in the air gets a wait for every earlier shader write first (once
    /// until the next dispatch or wait of the title: [`crate::geom::Pending::covered`]).
    fn geom_view(geom: &mut crate::geom::Pending, list: &HostList, shadow: &crate::shadow::Shadow, index: bool, address: u64, size: u32) -> bool {
        use crate::geom::{self, C, Hold};
        if !geom::look() && !geom::hold() {
            return true;
        }
        let seen = shadow.geom_look(address, u64::from(size));
        if geom::look() {
            geom::view(index, u64::from(size), seen);
        }
        let short = u64::from(size) > shadow.left(address);
        if short {
            geom::add(C::Short, 1);
        }
        if !geom::hold() {
            return true;
        }
        match geom::decide(short, seen.0, geom.covered()) {
            Hold::Draw => true,
            Hold::Wait => {
                geom.cover();
                geom::add(C::HoldWaits, 1);
                // SAFETY: an open list; a UAV barrier names no resource.
                unsafe { list.list.ResourceBarrier(&[geom::uav_barrier()]) };
                true
            }
            Hold::Skip => {
                geom::add(C::HoldSkipped, 1);
                false
            }
        }
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        let open = self.batch.as_ref().map(|b| b.wrote);
        if after_wait(open).is_none() && open.is_some() {
            BATCH_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        BATCH_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// As [`State::batched`], for an execution that is one of a run made one
    /// (`VICTORY_INDIRECT_FOLD`): a job of its own, with a place that
    /// is one [`SLOT`] after the job before it.
    fn batched_unique(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        self.synced();
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place_unique(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place_unique(id, offset, kind)?;
        BATCH_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    ///
    /// The executions of the programs that shade ray-tracing hits that are to run (the structure builder is on, or
    /// `VICTORY_RT_RESOLVE=1`) are counted as run or dropped ([`crate::pipeline::resolve_line`]).
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        shape: (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        let hits = crate::pipeline::is_resolve_running(self.pipeline as This);
        let ran = self.execute_indirect_now(list, shape, arguments, count);
        if hits {
            crate::pipeline::note_resolve(ran);
        }
        ran
    }

    fn execute_indirect_now(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        // (As in `dispatch`: counted and left out; true, so that it is not
        // counted as an execution the host dropped.)
        if crate::pipeline::is_bvh_skinning_skipped(self.pipeline as This) {
            return true;
        }
        // The hit shading while no structures are built (the default; `VICTORY_RT_RESOLVE=1` runs it): counted as run.
        if crate::pipeline::is_resolve_idle(self.pipeline as This) {
            return true;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        #[cfg(feature = "diagnostics")]
        if known::on() {
            known::note(kind, max == 1 && count.is_none(), arguments, len, &args);
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // The call that begins a run of executions made one, or joins it
        // (`VICTORY_INDIRECT_FOLD`, [`fold`]).
        let mut folding = !matches!(self.fold, fold::Mode::Off)
            && self.fold_step(list, p, (kind, stride), max == 1 && count.is_none() && fold::eligible(p, kind));
        // One record without a count: clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            if folding {
                self.batched_unique(list, &args, arguments, kind)
            } else {
                self.batched(list, &args, arguments, kind)
            }
        } else {
            None
        };
        if folding {
            match &batch {
                Some((scratch, at)) => folding = self.fold_placed(list, scratch, *at),
                None => {
                    self.fold_end(list);
                    folding = false;
                }
            }
        }
        if batch.is_some() {
            self.window = None;
        }
        // (Read once for the execution: a record the batch clamped has the clamp's word that tells whether it runs.)
        let predicated = batch.is_some() && predicate_on();
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if folding {
            // It joins the run, or ends it: the host list is told of the
            // run when it is over, not of this call.
            self.fold_after(list, ran);
            if !ran {
                why("prepare failed");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // A program translated for runs of dispatches reads its user data from a table; the card reads this
        // execution's group counts, so the table is that of a dispatch as the title made it (`fuse`).
        if kind == DISPATCH && p.stages.first().is_some_and(fuse::shaped) && !self.fuse_native(list, p) {
            why("the table of a program translated for runs of dispatches could not be made");
            return false;
        }
        // The word the clamp wrote after the record, which is 64-bit aligned in a place of ours; the scratch buffer is
        // readable as arguments, which is the state predication reads a buffer in.
        let predicated = predicated && at.is_multiple_of(8) && max == 1 && counter.is_none();
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            if predicated {
                list.list.SetPredication(&bounded, at + crate::indirect::batch::PREDICATE, crate::indirect::batch::PREDICATION_OP);
            }
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            );
            if predicated {
                // (Every command is predicated while it is set.)
                list.list.SetPredication(None::<&ID3D12Resource>, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
            }
        };
        list.drew();
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.dispatched(p);
        } else {
            self.drew(Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The first array slice a depth view shows (0 for a view of one texture).
#[cfg(feature = "diagnostics")]
fn depth_slice(desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    match desc {
        // SAFETY: the member of the union the dimension names.
        Some(d) if d.ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY => unsafe { d.Anonymous.Texture2DArray.FirstArraySlice },
        _ => 0,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// `first` is the slot of a persistent run whose constant buffers are left to a delta table, and that table (its first
    /// slot and the mask of its entries) once this list made it (`draw/runs.rs`).
    based: bool,
    delta: Option<(u32, u32)>,
    /// The list's clocks ([`crate::host::gens`]) when all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, with the textures they depend on.
    stamp: crate::host::gens::TableStamp,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

impl RecordHash {
    /// A hash of the `n` records of the table at `table` (one every 32 bytes, 12 bytes of each). With `lanes` the
    /// records are hashed apart from one another, four at a time, and added up (the position of a record is in its
    /// hash): the same table gives the same value and tables that differ give different ones, as with the chain, but
    /// the loop is not one long chain of multiplications that waits for each record's before the next (`VICTORY_KEY_LANES`).
    /// The two ways give different numbers: a table is known by whichever one the recording asked.
    ///
    /// # Safety
    /// The `n` records are readable.
    unsafe fn of_table(table: u64, n: u32, lanes: bool) -> u64 {
        let _time = crate::opcost::time(crate::opcost::Op::RecordKey);
        if !lanes {
            let mut h = RecordHash::default();
            for k in 0..n {
                let at = table + u64::from(k) * 32;
                // SAFETY: as the caller says.
                h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
            }
            return h.0;
        }
        // SAFETY: as the caller says.
        let record = |k: u32| unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() };
        RecordHash::lanes(n, record)
    }

    /// A hash of the records of the entries `named` (descriptor numbers, ascending) of the table at `table`: each
    /// record apart, with its entry number mixed in, added up, so that two tables of the same address and size are
    /// told apart by the named entries alone, and a program that names others does not find this one's hash.
    ///
    /// # Safety
    /// The records of the named entries are readable.
    unsafe fn of_named(table: u64, named: &[(u32, usize)]) -> u64 {
        let _time = crate::opcost::time(crate::opcost::Op::RecordKey);
        const POSITION: u64 = 0x9e37_79b9_7f4a_7c15;
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let mut total = 0u64;
        for &(k, _) in named {
            // SAFETY: as the caller says.
            let [a, b, c] = unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() };
            let words = u64::from(a) << 32 | u64::from(b);
            total = total.wrapping_add(fold(
                words ^ u64::from(k).wrapping_mul(POSITION) ^ 0x2d35_8dcc_aa6c_78a5,
                0x8bb8_4b93_962e_acc9 ^ u64::from(c),
            ));
        }
        fold(total ^ (named.len() as u64).wrapping_mul(POSITION) ^ 0x6a09_e667_f3bc_c909, 0x4d5a_2da5_1de1_aa47)
    }

    /// The lane hash of `n` records, `record(k)` the one at `k`.
    fn lanes(n: u32, record: impl Fn(u32) -> [u32; 3]) -> u64 {
        const POSITION: u64 = 0x9e37_79b9_7f4a_7c15;
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let one = |k: u32| {
            let [a, b, c] = record(k);
            let words = u64::from(a) << 32 | u64::from(b);
            fold(words ^ u64::from(k).wrapping_mul(POSITION) ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c))
        };
        let mut sums = [0u64; 4];
        let mut k = 0;
        while k + 4 <= n {
            for (lane, sum) in sums.iter_mut().enumerate() {
                *sum = sum.wrapping_add(one(k + lane as u32));
            }
            k += 4;
        }
        while k < n {
            sums[0] = sums[0].wrapping_add(one(k));
            k += 1;
        }
        let total = sums[0].wrapping_add(sums[1]).wrapping_add(sums[2]).wrapping_add(sums[3]);
        fold(total ^ u64::from(n).wrapping_mul(POSITION) ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47)
    }
}

/// Whether tables are hashed by [`RecordHash::lanes`] (`VICTORY_KEY_LANES`, on unless `=0`; the A/B flips it at any
/// instant: a recording that finds a table under the other way's number makes it again, in slots of its own).
fn key_lanes() -> bool {
    crate::ab::live_value!("VICTORY_KEY_LANES", bool, crate::ab::unless_zero)
}

fn readable(list: &HostList, kind: ResourceType, view: &View, entry: Option<&UsedResource>) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let _time = crate::opcost::time(crate::opcost::Op::Readable);
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            #[cfg(feature = "diagnostics")]
            crate::shadowdump::note_buffer(address, len);
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                crate::host::precise::declare(list, &shadow, address, len, entry.map(crate::host::precise::table));
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            #[cfg(feature = "diagnostics")]
            crate::probe_watch::note(*resource as This);
            #[cfg(feature = "diagnostics")]
            crate::shadowdump::note_uav(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// `VICTORY_CAPTURE_CBV=<16-digit program hashes>`: the programs whose constant buffers
/// the frame listing prints whole (every dword that is not 0), not just the first four floats.
#[cfg(feature = "diagnostics")]
fn cbv_listed(hash: &str) -> bool {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        let set = std::env::var("VICTORY_CAPTURE_CBV").unwrap_or_default();
        set.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect()
    });
    list.iter().any(|h| h == hash)
}

/// The dwords of a constant buffer that are not 0, as ` nonzero [index=value ...]` (a float
/// that is a plain number as it reads, anything else as `#<hex>`; at most 400 of them).
#[cfg(feature = "diagnostics")]
fn constants_text(address: u64, size: u32) -> String {
    use std::fmt::Write;
    let size = size.min(1 << 16) as usize & !3;
    if size == 0 || !crate::rawread::committed(crate::rawread::Site::DiagConstants, address as usize, size) {
        return " nonzero [not committed]".into();
    }
    // (Gone since the check: nothing to list.)
    let Some(words) = crate::rawread::read_array::<u32>(
        crate::rawread::Site::DiagConstants,
        address as usize,
        size / 4,
    ) else {
        return " nonzero [not committed]".into();
    };
    let mut text = String::from(" nonzero [");
    for (i, &w) in words.iter().enumerate().filter(|(_, w)| **w != 0).take(400) {
        let f = f32::from_bits(w);
        let _ = if f.is_finite() && (1e-30..1e30).contains(&f.abs()) { write!(text, "{i}={f} ") } else { write!(text, "{i}=#{w:x} ") };
    }
    text.push(']');
    text
}

/// `VICTORY_CAPTURE_BUFFER_WORDS=<bytes>` (BAND2): a raw buffer the title placed in its memory
/// (dimension 1, no format) of at most that many bytes is listed with its non-zero dwords, as a
/// constant buffer is by `VICTORY_CAPTURE_CBV`. The probe passes of the indirect light read a
/// 2,044-byte block of per-view parameters (the volume's size, its slice distribution) that no
/// census listed; whether it differs between a banded process and a smooth one is the question.
#[cfg(feature = "diagnostics")]
fn placed_words(dimension: u32, format: u32, width: u64, address: u64) -> String {
    let limit = buffer_words_limit();
    if limit == 0 || dimension != 1 || format != 0 || width == 0 || width > limit || address == 0 {
        return String::new();
    }
    constants_text(address, width as u32)
}

/// `VICTORY_CAPTURE_BUFFER_WORDS=<bytes>`: the largest buffer whose words the listing prints (0: none).
#[cfg(feature = "diagnostics")]
fn buffer_words_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_BUFFER_WORDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// EXPO2: the non-zero dwords of a small buffer view (a shader or unordered access view of a buffer of
/// at most `VICTORY_CAPTURE_BUFFER_WORDS` bytes), as the title's memory holds them now. The 16-byte
/// block the title's lighting, luminance and composite passes all read (the lux compression info:
/// the exposure chain's scale) is a buffer view of this kind that no census listed.
#[cfg(feature = "diagnostics")]
fn small_buffer_words(range: Option<(u64, u64)>) -> String {
    match range {
        Some((address, bytes)) if address != 0 && bytes != 0 && bytes <= buffer_words_limit() => {
            constants_text(address, bytes as u32)
        }
        _ => String::new(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This).unwrap_or_else(|| {
            let range = crate::descriptor::host::buffer_range(v);
            format!("buffer {range:?}{}", small_buffer_words(range))
        }),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => {
                let range = crate::descriptor::host::buffer_range(v);
                crate::capture::note_uav_buffer(range);
                format!("uav resource {r:#x} buffer {range:?}{}", small_buffer_words(range))
            }
        },
        Some(View::Placed(u, r, d)) => {
            let width = u64::from(r[4]) | u64::from(r[5]) << 32;
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let base = format!(
                "placed uav={u} dim {} {width}x{} f{} layout {:#x} at {address:#x}",
                r[0], r[6], r[8], r[11]
            );
            format!("{base}{}", placed_words(r[0], r[8], width, address))
        }
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::rawread::committed(crate::rawread::Site::DiagView, *address as usize, 16) =>
        {
            // `VICTORY_CAPTURE_CBV_WORDS=<n>`: the first n words as hex too (IMG1: the
            // jitter and previous-frame constants of the TAA passes differ per process).
            static WORDS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let words = *WORDS.get_or_init(|| {
                std::env::var("VICTORY_CAPTURE_CBV_WORDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
            });
            let n = words.min(*size as usize / 4);
            if n > 4 && crate::rawread::committed(crate::rawread::Site::DiagView, *address as usize, n * 4) {
                if let Some(w) =
                    crate::rawread::read_array::<u32>(crate::rawread::Site::DiagView, *address as usize, n)
                {
                    let hex: Vec<String> = w.iter().map(|x| format!("{x:08x}")).collect();
                    return format!("Constant({address:#x}, {size}) words {}", hex.join(" "));
                }
            }
            // (Gone since the check: no values.)
            let Some(v) = crate::rawread::read_array::<u32>(crate::rawread::Site::DiagView, *address as usize, 4)
            else {
                return format!("Constant({address:#x}, {size}) gone");
            };
            let v = [0, 1, 2, 3].map(|i| f32::from_bits(v[i]));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// The legacy 3840x2160 canvas's viewport for the frontend's draw into a
/// 2560x1440 target: the target's viewport (origin and size exactly the
/// output's) with the canvas's size; `None` for any other viewport.
fn frontend_viewport(viewport: &D3D12_VIEWPORT) -> Option<D3D12_VIEWPORT> {
    if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 2560.0, 1440.0) {
        return None;
    }
    Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
}

/// Whether the 64 bytes are, to the bit, the matrix that projects the legacy
/// 3840x2160 canvas (y down) to clip space.
fn legacy_canvas(matrix: &[u8; 64]) -> bool {
    #[rustfmt::skip]
    let legacy_projection: [f32; 16] = [
        2.0 / 3840.0, 0.0, 0.0, 0.0,
        0.0, -2.0 / 2160.0, 0.0, 0.0,
        0.0, 0.0, -1.0, 0.0,
        -1.0, 1.0, 0.0, 1.0,
    ];
    matrix
        .as_chunks::<4>()
        .0
        .iter()
        .zip(legacy_projection)
        .all(|(word, expected)| f32::from_le_bytes(*word) == expected)
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod frontend_tests {
    use super::{frontend_viewport, legacy_canvas};
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    fn viewport(x: f32, y: f32, w: f32, h: f32) -> D3D12_VIEWPORT {
        D3D12_VIEWPORT { TopLeftX: x, TopLeftY: y, Width: w, Height: h, MinDepth: 0.0, MaxDepth: 1.0 }
    }

    /// The legacy canvas's projection, as the 64 bytes a constant buffer holds.
    fn canvas_matrix() -> [u8; 64] {
        #[rustfmt::skip]
        let words: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        let mut bytes = [0u8; 64];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn the_frontend_is_drawn_on_the_canvas_only_with_the_output_viewport() {
        let canvas = frontend_viewport(&viewport(0.0, 0.0, 2560.0, 1440.0)).expect("the output's viewport");
        assert_eq!((canvas.TopLeftX, canvas.TopLeftY, canvas.Width, canvas.Height), (0.0, 0.0, 3840.0, 2160.0));
        assert_eq!((canvas.MinDepth, canvas.MaxDepth), (0.0, 1.0));
        for other in [
            viewport(0.0, 0.0, 3840.0, 2160.0),
            viewport(0.0, 0.0, 1920.0, 1080.0),
            viewport(10.0, 0.0, 2560.0, 1440.0),
            viewport(0.0, 0.0, 2560.0, 1080.0),
        ] {
            assert!(frontend_viewport(&other).is_none(), "{other:?}");
        }
    }

    #[test]
    fn only_the_exact_legacy_projection_is_the_canvas() {
        let matrix = canvas_matrix();
        assert!(legacy_canvas(&matrix));
        // Any changed word (a 1440p projection, a moved origin, a scale) is not.
        for word in 0..16 {
            let mut other = matrix;
            other[word * 4 + 3] ^= 0x40;
            assert!(!legacy_canvas(&other), "word {word}");
        }
        assert!(!legacy_canvas(&[0; 64]));
        // The output's own projection.
        let mut output = matrix;
        output[..4].copy_from_slice(&(2.0f32 / 2560.0).to_le_bytes());
        assert!(!legacy_canvas(&output));
    }
}

#[cfg(test)]
mod tests {
    /// Which first uploads go to the copy queue's threads: the lists' pass does it for the slots it shows after
    /// their upload, a bake's pass only with `VICTORY_BAKE_ASYNC`, and neither for a texture draws read through a
    /// table or one that was not made a moment ago (the bake then uploads it in its own list, as before).
    #[test]
    fn a_bakes_pass_sends_uploads_ahead_only_with_its_switch() {
        // (late, bake_ahead, tabled, fresh)
        assert!(!super::takes_ahead(false, false, false, true), "a bake's pass without the switch: its own list");
        assert!(super::takes_ahead(false, true, false, true), "a bake's pass with it");
        assert!(super::takes_ahead(true, false, false, true), "the lists' pass, as before");
        assert!(!super::takes_ahead(false, true, true, true), "tabled");
        assert!(!super::takes_ahead(false, true, false, false), "not fresh");
        assert!(!super::takes_ahead(true, false, true, true) && !super::takes_ahead(true, false, false, false));
    }

    /// The bake's published slots: what its own list uploaded (published after the list has run) and what went to the
    /// copy queue (published after its wait, those that have run) are two lists, and a texture goes into one only.
    /// A model of the pass's choice for a run of slots.
    #[test]
    fn a_slot_of_a_bake_is_published_by_one_of_two_ways() {
        let kinds = [(false, true), (true, true), (false, false), (true, false)];
        let (mut own, mut ahead) = (Vec::new(), Vec::new());
        for (slot, (tabled, fresh)) in kinds.into_iter().enumerate() {
            if super::takes_ahead(false, true, tabled, fresh) {
                ahead.push(slot);
            } else {
                own.push(slot);
            }
        }
        assert_eq!((own, ahead), (vec![1, 2, 3], vec![0]));
    }

    /// `VICTORY_UNWATCHED_FRAMES` while the title runs: a copy is refreshed at once after a change of the value, whichever way.
    #[test]
    fn the_refresh_of_unwatched_copies_follows_the_value_at_each_frame() {
        use std::collections::HashMap;
        assert_eq!([None, Some("2"), Some("x")].map(super::unwatched_of), [1, 2, 1]);
        let mut kept = HashMap::new();
        // Value 3: refreshed at 10, left out at 11 and 12, refreshed at 13 (the span is as before).
        let step = |kept: &mut HashMap<u64, (u64, u64, u64)>, frame: u64, span: (u64, u64), every: u64| {
            let mut next = HashMap::new();
            let left_out = every > 1 && super::throttled(kept, &mut next, 7, frame, span, every);
            *kept = next;
            left_out
        };
        assert!(!step(&mut kept, 10, (0, 100), 3));
        assert!(step(&mut kept, 11, (0, 100), 3));
        assert!(step(&mut kept, 12, (10, 90), 3), "inside what was refreshed");
        assert!(!step(&mut kept, 13, (0, 100), 3));
        // A span that grew is refreshed at once.
        assert!(step(&mut kept, 14, (0, 100), 3));
        assert!(!step(&mut kept, 15, (0, 200), 3), "past what was refreshed");
        // Value 1 (the unset variable): everything refreshed, nothing remembered; the first frame back at 3 refreshes again.
        assert!(!step(&mut kept, 16, (0, 200), 1));
        assert!(kept.is_empty());
        assert!(!step(&mut kept, 17, (0, 200), 3), "no stale note from before");
        assert!(step(&mut kept, 18, (0, 200), 3));
        // Going from 3 to 2 at frame 19: the note says 17, two frames ago, so it is refreshed now.
        assert!(!step(&mut kept, 19, (0, 200), 2));
    }

    /// The descriptors of a table a program's windows read alone are the ones its plan leaves unmade: SRVs the
    /// translator listed (`HostShader::bindless`), only where every declaration at the descriptor is one.
    #[test]
    fn a_table_plan_skips_the_srvs_only_windows_read() {
        use victory_shader::native::{ResourceType, RootType, UsedResource};
        let used = |kind, table_offset_dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 3,
        };
        let declared = [
            used(ResourceType::Srv, 0),
            used(ResourceType::Srv, 8),
            used(ResourceType::Uav, 16),
            used(ResourceType::Srv, 24),
            // The same descriptor as the one before, declared as another kind.
            used(ResourceType::Uav, 24),
        ];
        let plan = super::TablePlan::new(&declared, &[], &[(3, 0), (3, 16), (3, 24)], &[]);
        assert_eq!(plan.groups.len(), 1);
        // Descriptor 0 is listed and an SRV; 1 is not listed; 2 is listed but a UAV; 3 has an SRV the window reads
        // and a UAV that is not listed.
        assert_eq!(plan.groups[0].skip, [0]);
        let plan = super::TablePlan::new(&declared, &[], &[], &[]);
        assert!(plan.groups[0].skip.is_empty());
    }

    /// `HostShader::sparse` names root slots: the groups of those slots are sparse, but not one whose views a call
    /// picks by an index from root state.
    #[test]
    fn the_translators_sparse_slots_make_groups_sparse() {
        use victory_shader::native::{ResourceType, RootType, UsedResource};
        use victory_shader::resource::RootIndexedView;
        let used = |kind, table_offset_dwords, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot,
        };
        let declared = [used(ResourceType::Srv, 0, 1), used(ResourceType::Cbv, 8, 1), used(ResourceType::Srv, 0, 2), used(ResourceType::Srv, 0, 4)];
        let plan = super::TablePlan::new(&declared, &[], &[], &[]);
        assert!(plan.groups.iter().all(|g| !g.sparse), "none without the translator's note");
        let plan = super::TablePlan::new(&declared, &[], &[], &[]).with_sparse(&[1, 4, 9]);
        let sparse: Vec<(u8, bool)> = plan.groups.iter().map(|g| (g.slot, g.sparse)).collect();
        assert_eq!(sparse, [(1, true), (2, false), (4, true)]);
        // A group whose entries a call picks by an index is not made sparse, whatever the translator says.
        let indexed = [RootIndexedView { table_slot: 4, constant_slot: 0, constant_dword: 0, byte_offset: 0, shift: 5 }];
        let plan = super::TablePlan::new(&declared, &indexed, &[], &[]).with_sparse(&[1, 4]);
        let sparse: Vec<(u8, bool)> = plan.groups.iter().map(|g| (g.slot, g.sparse)).collect();
        assert_eq!(sparse, [(1, true), (2, false), (4, false)]);
    }

    /// `VICTORY_REMAKE_NAMED`: the descriptors a group names below the table's span are counted and hashed by which they
    /// are, so a table made for one program's names is not found again for a program with other names, whatever order
    /// it declares them in or whatever the table holds.
    #[test]
    fn a_table_made_for_named_descriptors_is_told_from_one_made_for_others() {
        use victory_shader::native::{ResourceType, RootType, UsedResource};
        let used = |table_offset_dwords| UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 3,
        };
        let plan_of = |descriptors: &[u32]| {
            let declared: Vec<UsedResource> = descriptors.iter().map(|d| used(d * 8)).collect();
            super::TablePlan::new(&declared, &[], &[], &[])
        };
        let a = plan_of(&[0, 2, 5]);
        let a_again = plan_of(&[5, 0, 2]);
        let b = plan_of(&[0, 3, 5]);
        let wide = plan_of(&[0, 2, 5, 9]);
        let (a, a_again, b, wide) = (&a.groups[0], &a_again.groups[0], &b.groups[0], &wide.groups[0]);
        assert_eq!(a.named_hash(6), a_again.named_hash(6), "the order they are declared in does not matter");
        assert_ne!(a.named_hash(6), b.named_hash(6), "descriptor 2 against 3");
        assert_ne!(a.named_hash(6), wide.named_hash(10), "one more named");
        assert_eq!(a.named_hash(6), wide.named_hash(6), "descriptor 9 lies past a table of 6");
        assert_eq!((a.named_below(6), wide.named_below(6), wide.named_below(10), wide.named_below(1)), (3, 3, 4, 1));
        // The entries a table made so has are exactly the named ones.
        let made: Vec<u32> = (0..6).filter(|&k| b.entry_by(k, true).is_some()).collect();
        assert_eq!(made, [0, 3, 5]);
        assert_eq!(made, (0..6).filter(|&k| b.entry_by(k, false).is_some()).collect::<Vec<_>>());
    }

    /// `VICTORY_PLAN_DENSE`: the dense table gives the entry the search gives, for every descriptor a group has and
    /// every one it has not, and a group with descriptors far out keeps the search.
    #[test]
    fn the_dense_entry_is_the_entry_the_search_finds() {
        use victory_shader::native::{ResourceType, RootType, UsedResource};
        let used = |kind, table_offset_dwords, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot,
        };
        let kinds = [ResourceType::Srv, ResourceType::Uav, ResourceType::Cbv];
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut dense_groups, mut search_groups) = (0, 0);
        for round in 0..300 {
            let count = 1 + next() % 40;
            // Some rounds reach far out: past the dense table's span.
            let reach = if round % 7 == 0 { 40_000 } else { 200 };
            let declared: Vec<UsedResource> = (0..count)
                .map(|_| used(kinds[(next() % 3) as usize], (next() % reach) as u32 * 8 + (next() % 8) as u32, (next() % 3) as u8))
                .collect();
            let plan = super::TablePlan::new(&declared, &[], &[], &[]);
            for group in &plan.groups {
                let far = group.by_descriptor.last().is_none_or(|l| l.0 >= super::DENSE_MOST);
                assert_eq!(group.dense.is_empty(), far);
                if far {
                    search_groups += 1;
                } else {
                    dense_groups += 1;
                }
                for d in 0..(reach as u32 + 40) {
                    let (a, b) = (group.entry(d), group.entry_by(d, true));
                    assert_eq!(a.map(std::ptr::from_ref), b.map(std::ptr::from_ref), "descriptor {d}");
                    assert_eq!(a.map(std::ptr::from_ref), group.entry_by(d, false).map(std::ptr::from_ref));
                }
            }
        }
        assert!(dense_groups > 100 && search_groups > 10, "{dense_groups} dense, {search_groups} searched");
    }

    /// The entry of a descriptor of a group of 30 declarations among 200 descriptors, by the search and by the dense array
    /// (an ignored test, the `bench_list2` input of the CI).
    #[test]
    #[ignore = "benchmark (build.yml bench_list2)"]
    fn list2_bench_plan_entry() {
        use victory_shader::native::{ResourceType, RootType, UsedResource};
        let declared: Vec<UsedResource> = (0..30u32)
            .map(|i| UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: (i * 7 % 200) * 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 1,
            })
            .collect();
        let plan = super::TablePlan::new(&declared, &[], &[], &[]);
        let group = &plan.groups[0];
        let mut best = [f64::MAX; 2];
        let mut sum = [0usize; 2];
        for _ in 0..9 {
            for (way, dense) in [false, true].into_iter().enumerate() {
                let t = std::time::Instant::now();
                let mut hits = 0usize;
                for round in 0..20_000u32 {
                    for d in 0..200u32 {
                        hits += usize::from(group.entry_by(std::hint::black_box((d + round) % 200), dense).is_some());
                    }
                }
                best[way] = best[way].min(t.elapsed().as_secs_f64() * 1e9 / (20_000.0 * 200.0));
                sum[way] = hits;
            }
        }
        assert_eq!(sum[0], sum[1]);
        println!("list2_bench_plan_entry: ns an ask (hot): search {:.2}, dense {:.2} ({} hits)", best[0], best[1], sum[0]);
    }

    use super::staging_budget_per_frame;

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    /// `VICTORY_SPARSE_TABLES`: a sparse table is known by the records of the entries its program names, with their
    /// entry numbers: a record changed in an entry nobody reads is the same table, one changed in a named entry (or
    /// the same records at other entries) is another.
    #[test]
    fn the_named_hash_ignores_the_entries_nobody_reads() {
        // A table of 12 entries (32 bytes each, 12 bytes of them the record).
        let mut table = vec![[0u32; 8]; 12];
        for (k, e) in table.iter_mut().enumerate() {
            *e = [k as u32 * 3 + 1, k as u32 ^ 0x55, k as u32 * 0x9e37, 7, 7, 7, 7, 7];
        }
        let named = |ks: &[u32]| ks.iter().map(|&k| (k, 0usize)).collect::<Vec<_>>();
        let of = |table: &Vec<[u32; 8]>, ks: &[(u32, usize)]| {
            // SAFETY: the named entries are in `table`.
            unsafe { RecordHash::of_named(table.as_ptr() as u64, ks) }
        };
        let ks = named(&[1, 4, 9]);
        let base = of(&table, &ks);
        // An entry nobody reads, in its record or beyond it: the same table.
        for k in [0usize, 2, 3, 5, 8, 10, 11] {
            let mut other = table.clone();
            other[k][0] ^= 0xdead;
            other[k][2] ^= 1;
            assert_eq!(of(&other, &ks), base, "entry {k}");
        }
        // A named entry, in any of the three words of its record: another.
        let mut seen = std::collections::HashSet::new();
        assert!(seen.insert(base));
        for k in [1usize, 4, 9] {
            for word in 0..3 {
                let mut other = table.clone();
                other[k][word] ^= 0x4000_0001;
                assert!(seen.insert(of(&other, &ks)), "entry {k}, word {word}");
            }
        }
        // The same records at other entries (the entry number counts), and another set of entries.
        let mut moved = table.clone();
        moved.swap(1, 4);
        assert_ne!(of(&moved, &ks), base);
        assert_ne!(of(&table, &named(&[1, 4, 10])), base);
        assert_ne!(of(&table, &named(&[1, 4])), base);
    }

    /// `VICTORY_KEY_LANES`: the table's hash by lanes tells tables apart as the chain does (the numbers differ, what
    /// they decide does not).
    #[test]
    fn the_lane_hash_tells_tables_apart() {
        let of = |records: &[[u32; 3]]| RecordHash::lanes(records.len() as u32, |k| records[k as usize]);
        let mut seen = std::collections::HashSet::new();
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                    // The record's place counts, and so does a count of the same records.
                    assert!(seen.insert(of(&[[0, 0, 0], [a, b, c], [1, 2, 3], [4, 5, 6], [7, 8, 9]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        let zeros: Vec<u64> = (2..200).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
        // Swapped records (a table with two of its views exchanged) are another table, at every place in a run.
        let run: Vec<[u32; 3]> = (0..37u32).map(|i| [i * 7 + 1, i ^ 0x55, i.wrapping_mul(0x9e37_79b9)]).collect();
        let base = of(&run);
        for i in 0..run.len() {
            for j in i + 1..run.len() {
                let mut swapped = run.clone();
                swapped.swap(i, j);
                assert_ne!(of(&swapped), base, "{i} and {j} swapped");
            }
            let mut changed = run.clone();
            changed[i][1] ^= 1;
            assert_ne!(of(&changed), base, "{i} changed");
        }
        assert_eq!(of(&run), of(&run.clone()));
    }

    /// The table's hash reads one record every 32 bytes and 12 bytes of each, by either way.
    #[test]
    fn a_table_is_hashed_from_its_records_in_memory_by_either_way() {
        for n in [0u32, 1, 3, 4, 5, 8, 31, 64, 65, 257] {
            let mut bytes = vec![0xa5u8; n as usize * 32 + 32];
            let records: Vec<[u32; 3]> = (0..n).map(|k| [k + 1, k.wrapping_mul(0x85eb_ca6b), !k]).collect();
            for (k, r) in records.iter().enumerate() {
                for (w, word) in r.iter().enumerate() {
                    bytes[k * 32 + w * 4..k * 32 + w * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
            let at = bytes.as_ptr() as u64;
            // SAFETY: `n` records of 32 bytes in `bytes`.
            let (chain, lanes) = unsafe { (RecordHash::of_table(at, n, false), RecordHash::of_table(at, n, true)) };
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            assert_eq!(chain, h.0, "n {n}");
            assert_eq!(lanes, RecordHash::lanes(n, |k| records[k as usize]), "n {n}");
            // The bytes between the records are not part of it.
            for k in 0..n as usize {
                bytes[k * 32 + 12..k * 32 + 32].fill(0x11);
            }
            // SAFETY: as above.
            let (chain2, lanes2) = unsafe { (RecordHash::of_table(at, n, false), RecordHash::of_table(at, n, true)) };
            assert_eq!((chain, lanes), (chain2, lanes2), "n {n}");
        }
    }

    /// The hash of a table of 128 records, on cold records: the chain against the lanes (an ignored test, the
    /// `bench_list2` input of the CI).
    #[test]
    #[ignore = "benchmark (build.yml bench_list2)"]
    fn list2_bench_table_key() {
        const TABLES: usize = 2048;
        const N: u32 = 128;
        let mut mem = vec![0u8; TABLES * N as usize * 32];
        for (i, b) in mem.iter_mut().enumerate() {
            *b = (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[2];
        }
        let base = mem.as_ptr() as u64;
        // A 64 MiB sweep before each run: the records are not in the cache, as a draw's are not.
        let mut sweep = vec![1u8; 64 << 20];
        let mut best = [f64::MAX; 2];
        let mut check = [0u64; 2];
        for _ in 0..7 {
            for (way, lanes) in [false, true].into_iter().enumerate() {
                sweep.iter_mut().for_each(|b| *b = b.wrapping_add(1));
                std::hint::black_box(&sweep);
                let t = std::time::Instant::now();
                let mut acc = 0u64;
                for t in 0..TABLES {
                    // SAFETY: `N` records of 32 bytes inside `mem`.
                    acc ^= unsafe { RecordHash::of_table(base + (t as u64) * u64::from(N) * 32, N, lanes) };
                }
                best[way] = best[way].min(t.elapsed().as_secs_f64() * 1e9 / TABLES as f64);
                check[way] = acc;
            }
        }
        println!(
            "list2_bench_table_key: {N} records a table, ns a table, cold: chain {:.0} ({:.2} a record), lanes {:.0} ({:.2} a record) {check:x?}",
            best[0],
            best[0] / f64::from(N),
            best[1],
            best[1] / f64::from(N)
        );
    }
}

#[cfg(test)]
mod state_filter_tests {
    use super::*;

    /// The tests set one switch for the whole process, so they run one at a time.
    pub(super) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// What the host list holds for each of 64 root parameters, as the calls that reach it leave it.
    type Model = [Option<(u64, u64)>; 64];

    /// With the filter, the list holds the same after each draw as without it, whatever the draws set and whenever a root
    /// signature is set (which leaves no argument).
    #[test]
    fn the_filter_leaves_the_list_as_every_call_would_after_each_draw() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        TEST_STATE_FILTER.store(1, Ordering::Relaxed);
        let (mut old, mut new): (Model, Model) = ([None; 64], [None; 64]);
        let mut state = State::default();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let (mut issued, mut asked) = (0u32, 0u32);
        for draw in 0..4000 {
            if next() % 23 == 0 {
                // A root signature is set (as `bind` does when it is another).
                old = [None; 64];
                new = [None; 64];
                state.root_shadow[0].fill((0, 0));
            }
            let mut set = [false; 64];
            for _ in 0..1 + next() % 8 {
                let param = (next() % 12) as u32;
                // (One kind of argument to a parameter, as a root signature has.)
                let what = u64::from(param) % 3 + 1;
                // Arguments that are mostly what they were.
                let value = if next() % 4 == 0 { next() % 5 } else { u64::from(param) * 7 + what };
                set[param as usize] = true;
                old[param as usize] = Some((what, value));
                asked += 1;
                if state.root_changed(false, param, what, value) {
                    issued += 1;
                    new[param as usize] = Some((what, value));
                }
            }
            for (param, _) in set.iter().enumerate().filter(|(_, s)| **s) {
                assert_eq!(old[param], new[param], "draw {draw} parameter {param}");
            }
        }
        TEST_STATE_FILTER.store(u8::MAX, Ordering::Relaxed);
        assert!(issued < asked * 3 / 4, "{issued} of {asked}");
        // The counts say what it looked at and left out.
        assert_eq!(u64::from(asked), state.calls[0] + state.calls[2] + state.calls[4]);
    }

    #[test]
    fn counting_only_makes_every_call_and_says_which_were_the_same() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        TEST_STATE_FILTER.store(2, Ordering::Relaxed);
        let mut state = State::default();
        assert!(state.root_changed(true, 3, 1, 9));
        assert!(state.root_changed(true, 3, 1, 9));
        assert!(state.root_changed(true, 3, 1, 10));
        // Graphics and compute have their own.
        assert!(state.root_changed(false, 3, 1, 10));
        TEST_STATE_FILTER.store(u8::MAX, Ordering::Relaxed);
        assert_eq!((state.calls[0], state.calls[1]), (4, 1));
    }

    /// What a dispatch did to the open batch before `VICTORY_BATCH_STORES`: every dispatch marked it written (mode 2) or
    /// ended it.
    fn old_after_dispatch(mode: u8, open: Option<bool>) -> Option<bool> {
        match open {
            Some(_) if mode == 2 => Some(true),
            _ => None,
        }
    }

    #[test]
    fn with_the_switch_off_a_dispatch_does_to_the_batch_what_it_always_did() {
        for mode in 0..=2u8 {
            for stores in [false, true] {
                for open in [None, Some(false), Some(true)] {
                    assert_eq!(
                        after_dispatch(mode, false, stores, open),
                        old_after_dispatch(mode, open),
                        "mode {mode}, stores {stores}, open {open:?}"
                    );
                }
            }
        }
    }

    /// The shaders of a dispatch are looked at only where the answer is read: with the switch off, or no batch open,
    /// the batch ends up as if they had been, whatever they store.
    #[test]
    fn the_shaders_of_a_dispatch_are_looked_at_only_where_the_answer_is_read() {
        assert!(!needs_stores(Some(true), false) && !needs_stores(None, true) && !needs_stores(None, false));
        assert!(needs_stores(Some(false), true) && needs_stores(Some(true), true));
        for mode in 0..=2u8 {
            for on in [false, true] {
                for real in [false, true] {
                    for open in [None, Some(false), Some(true)] {
                        let looked = needs_stores(open, on) && real;
                        assert_eq!(
                            after_dispatch(mode, on, looked, open),
                            after_dispatch(mode, on, real, open),
                            "mode {mode}, on {on}, stores {real}, open {open:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_dispatch_that_can_store_to_buffers_does_the_same_with_the_switch_on() {
        for mode in 0..=2u8 {
            for open in [None, Some(false), Some(true)] {
                assert_eq!(after_dispatch(mode, true, true, open), old_after_dispatch(mode, open), "mode {mode}, open {open:?}");
            }
        }
    }

    #[test]
    fn a_dispatch_that_stores_to_no_buffer_leaves_the_batch_as_it_is_with_the_switch_on() {
        for mode in 0..=2u8 {
            for open in [None, Some(false), Some(true)] {
                assert_eq!(after_dispatch(mode, true, false, open), open, "mode {mode}, open {open:?}");
            }
        }
    }

    /// The title's order of work, by what the batch is after each step: a pass that writes textures, then a wait, then
    /// the draws that read arguments.
    #[test]
    fn a_batch_goes_past_the_wait_for_dispatches_that_write_textures_only() {
        let run = |on: bool, dispatches: &[bool]| {
            // The batch opens at the first execution, and the title's dispatches come before the wait.
            let mut batch = Some(false);
            for &stores in dispatches {
                batch = after_dispatch(2, on, stores, batch);
            }
            after_wait(batch)
        };
        // Off: any dispatch, whatever it writes, and the wait ends the batch.
        assert_eq!(run(false, &[false, false]), None);
        // On: texture passes only: it stands.
        assert_eq!(run(true, &[false, false, false]), Some(false));
        // On: one that can store to a buffer among them: the wait ends it, wherever it is.
        assert_eq!(run(true, &[false, true, false]), None);
        assert_eq!(run(true, &[true]), None);
        // No dispatch: no change either way (a wait alone never ended a batch).
        assert_eq!(run(false, &[]), Some(false));
        assert_eq!(run(true, &[]), Some(false));
        // A wait with no batch open leaves none.
        assert_eq!(after_wait(None), None);
    }

    #[test]
    fn vertex_and_index_buffers_are_left_out_only_when_they_are_the_same() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        TEST_STATE_FILTER.store(1, Ordering::Relaxed);
        let mut state = State::default();
        let view = |loc: u64| D3D12_VERTEX_BUFFER_VIEW { BufferLocation: loc, SizeInBytes: 64, StrideInBytes: 16 };
        let two = [view(0x100), view(0x200)];
        assert!(state.vertex_changed(&two));
        assert!(!state.vertex_changed(&two));
        // Fewer, another, or more: the list is told.
        assert!(state.vertex_changed(&two[..1]));
        assert!(state.vertex_changed(&[view(0x300)]));
        assert!(state.vertex_changed(&two));
        // Something else set on the list (the rectangles' own): told again.
        state.ia_shadow.vertex = None;
        assert!(state.vertex_changed(&two));
        let index = D3D12_INDEX_BUFFER_VIEW { BufferLocation: 0x400, SizeInBytes: 32, Format: DXGI_FORMAT(57) };
        assert!(state.index_changed(&index));
        assert!(!state.index_changed(&index));
        assert!(state.index_changed(&D3D12_INDEX_BUFFER_VIEW { Format: DXGI_FORMAT(42), ..index }));
        // A new host list (a cut) has none.
        state.ia_shadow = IaShadow::default();
        assert!(state.index_changed(&index));
        TEST_STATE_FILTER.store(u8::MAX, Ordering::Relaxed);
    }

    /// The A/B flips the filter between recordings and never inside one: a recording that began with the filter on goes
    /// on by it when the switch goes off (the shadows say what the list holds only if all of its calls were told to
    /// them), and one that began with it off goes on without it when the switch goes on.
    #[test]
    fn a_recording_keeps_the_mode_it_began_with() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        TEST_STATE_FILTER.store(1, Ordering::Relaxed);
        let mut with = State::default();
        let mut without = State::default();
        TEST_STATE_FILTER.store(0, Ordering::Relaxed);
        // `without` first asks now, with the switch off; `with` asks below, with it on.
        assert_eq!(without.filter_mode(), 0);
        TEST_STATE_FILTER.store(1, Ordering::Relaxed);
        assert_eq!(without.filter_mode(), 0, "it keeps it");
        assert_eq!(with.filter_mode(), 1);
        assert!(with.root_changed(false, 3, 1, 77));
        TEST_STATE_FILTER.store(0, Ordering::Relaxed);
        assert!(!with.root_changed(false, 3, 1, 77), "still filtered: it began so");
        assert_eq!(State::default().filter_mode(), 0, "the next recording reads it anew");
        assert_eq!(filter_of(None), 0);
        assert_eq!(filter_of(Some("1")), 1);
        assert_eq!(filter_of(Some("2")), 2);
        assert_eq!(filter_of(Some("3")), 0);
        TEST_STATE_FILTER.store(u8::MAX, Ordering::Relaxed);
    }

    /// A 4x4 title texture of `format` with unordered access, in title memory at `address`.
    fn uav_texture_at(address: u64, format: u32) -> This {
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 4, 1 | 1 << 16, format, 1, 0, 0, 4, 0];
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let mut out = std::ptr::null();
        let made = crate::resource::create_at_address(
            std::ptr::null(),
            address,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, crate::object::S_OK);
        out
    }

    /// A shader-visible view heap of `count` descriptors of the title's.
    fn view_heap(count: u32) -> (This, &'static crate::descriptor::Heap) {
        let desc: [u32; 8] = [0, count, 1, 0, 0, 0, 0, 0];
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let mut heap = std::ptr::null();
        let made = crate::descriptor::create_heap(std::ptr::null(), desc.as_ptr().cast(), &iid, &mut heap);
        assert_eq!(made, crate::object::S_OK);
        (heap, crate::descriptor::heap(heap))
    }

    /// Title memory for a texture, leaked as title memory outlives a test.
    fn title_memory() -> u64 {
        let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
        // SAFETY: a non-zero size.
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }

    /// What the title's clears of unordered access views come to on the host: the texels of a texture
    /// are the values (as integers or as floats), a rectangle leaves the rest, and the views that
    /// cannot be cleared (not unordered access, no view at all) record nothing and take no slot.
    #[test]
    fn a_clear_of_an_unordered_access_view_clears_the_texture_on_the_host() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let null = std::ptr::null();
        let (heap_object, heap) = view_heap(8);
        let handle = |i: u32| heap.handle(i).expect("a slot of the heap");
        let uint = uav_texture_at(title_memory(), DXGI_FORMAT_R32_UINT.0 as u32);
        let float = uav_texture_at(title_memory(), DXGI_FORMAT_R32_FLOAT.0 as u32);
        crate::descriptor::create_uav(null, uint, null, std::ptr::null(), handle(0));
        crate::descriptor::create_uav(null, float, null, std::ptr::null(), handle(1));
        // Slot 2 is a shader view, slot 3 nothing.
        crate::descriptor::create_srv(null, uint, std::ptr::null(), handle(2));

        // What cannot be cleared: no view recorded, no slot taken.
        {
            let list = host.new_list().unwrap();
            let mut state = State::default();
            state.set_heaps(&[heap_object]);
            state.clear_unordered(&list, handle(3), [1, 2, 3, 4], false, &[]);
            state.clear_unordered(&list, handle(2), [1, 2, 3, 4], true, &[]);
            assert!(state.dynamic.is_empty(), "a clear that cannot be made takes no dynamic slot");
            // SAFETY: an open list with nothing recorded in it.
            assert!(unsafe { list.list.Close() }.is_ok());
        }

        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_heaps(&[heap_object]);
        // The whole texture: 42, and one slot kept until the list is reset.
        state.clear_unordered(&list, handle(0), [42, 7, 7, 7], false, &[]);
        assert_eq!(state.dynamic.len(), 1);
        // A float texture: 1.5, only in the left half (two columns of the four).
        let left = windows::Win32::Foundation::RECT { left: 0, top: 0, right: 2, bottom: 4 };
        state.clear_unordered(&list, handle(1), [1.5f32.to_bits(), 0, 0, 0], true, &[left]);
        assert_eq!(state.dynamic.len(), 2);
        let (uint_texture, float_texture) = (
            crate::resource::host_resource(uint).expect("a host texture"),
            crate::resource::host_resource(float).expect("a host texture"),
        );
        let back = host.read_back_buffer(2048).expect("a read-back buffer");
        // SAFETY: an open list; the clears left both textures in the unordered access state; a read-back buffer
        // of 2048 bytes holds two 4x4 footprints of 256-byte rows at 0 and 1024.
        unsafe {
            for (i, (texture, format)) in
                [(uint_texture, DXGI_FORMAT_R32_UINT), (float_texture, DXGI_FORMAT_R32_FLOAT)].into_iter().enumerate()
            {
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 1024 * i as u64,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
        }
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        let mut data = std::ptr::null_mut();
        // SAFETY: a mapped read-back buffer the list that has run wrote; 2048 bytes.
        let words = unsafe {
            back.Map(0, None, Some(&mut data)).expect("a mapping");
            let words = std::slice::from_raw_parts(data.cast::<u32>(), 512).to_vec();
            back.Unmap(0, None);
            words
        };
        let texel = |texture: usize, x: usize, y: usize| words[texture * 256 + y * 64 + x];
        for (x, y) in [(0, 0), (3, 0), (0, 3), (3, 3), (2, 1)] {
            assert_eq!(texel(0, x, y), 42, "the whole integer texture at ({x}, {y})");
        }
        for y in 0..4 {
            for x in 0..4 {
                if x < 2 {
                    assert_eq!(texel(1, x, y), 1.5f32.to_bits(), "the float texture inside the rectangle, at ({x}, {y})");
                } else {
                    assert_ne!(texel(1, x, y), 1.5f32.to_bits(), "the float texture outside it, at ({x}, {y})");
                }
            }
        }
    }

    /// The host's slot of a title slot says it was made from the record there only while it was: the answer of
    /// `VICTORY_TABLE_READY` for a slot read in place.
    #[test]
    fn a_slot_made_from_its_record_says_so_until_the_title_writes_another() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let null = std::ptr::null();
        let (_heap_object, heap) = view_heap(8);
        let host_heap = heap.host().expect("a host heap");
        let handle = |i: u32| heap.handle(i).expect("a slot of the heap");
        let first = uav_texture_at(title_memory(), DXGI_FORMAT_R32_UINT.0 as u32);
        let second = uav_texture_at(title_memory(), DXGI_FORMAT_R32_UINT.0 as u32);
        let key_at = |i: u32| crate::descriptor::record_at(handle(i)).map(State::record_key);
        crate::descriptor::create_srv(null, first, std::ptr::null(), handle(1));
        let old = key_at(1).expect("a record");
        assert!(host_heap.mirror(1, handle(1), true).is_some());
        assert_eq!(host_heap.mirror_known(1, handle(1)), Some(old), "made from the record that is there");
        // The title writes another view there: the slot is not said to be made from it until it is asked for again,
        // and never from the first.
        crate::descriptor::create_srv(null, second, std::ptr::null(), handle(1));
        let new = key_at(1).expect("a record");
        assert_ne!(new, old);
        assert_ne!(host_heap.mirror_known(1, handle(1)), Some(old), "the record changed");
        assert!(host_heap.mirror(1, handle(1), true).is_some());
        assert_eq!(host_heap.mirror_known(1, handle(1)), Some(new));
        // A slot the title never wrote says nothing, nor does one past the heap.
        assert_eq!(host_heap.mirror_known(2, handle(2)), None);
        assert_eq!(host_heap.mirror_known(u32::MAX, handle(2)), None);
    }
}

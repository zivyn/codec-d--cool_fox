//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
#[derive(Default)]
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether the slot may be in the set: false only if it is not (a slot past the set may be).
    fn test(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        self.0.get(slot as usize / 64).is_none_or(|bits| bits.load(Acquire) & (1 << (slot % 64)) != 0)
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: [Mutex<()>; Self::LOCKS],
    /// Who took each lock last (`cost::made_lock`; a diagnostic of `VICTORY_TITLE_OWN`).
    holders: [std::sync::atomic::AtomicU8; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize, sparse: bool) -> Self {
        let keys = super::sparse::words64(count, sparse);
        Made { keys, locks: [const { Mutex::new(()) }; Self::LOCKS], holders: [const { std::sync::atomic::AtomicU8::new(0) }; Self::LOCKS] }
    }

    /// The lock slot `index` is made under. Neighbours have different ones. `site`: who asks, for the counters of how long
    /// it is held; with `VICTORY_SLOT_ASIDE` what a slot stopped showing is retired after the lock is let go.
    fn lock(&self, index: u32, site: super::cost::Site) -> super::cost::MadeGuard<'_> {
        self.lock_as(index, site, slot_aside())
    }

    /// [`Made::lock`] for a caller that read `VICTORY_SLOT_ASIDE` once for the whole call (the live A/B can flip it
    /// between two reads).
    fn lock_as(&self, index: u32, site: super::cost::Site, aside: bool) -> super::cost::MadeGuard<'_> {
        let at = index as usize % Self::LOCKS;
        super::cost::made_lock(&self.locks[at], &self.holders[at], site, aside)
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Host descriptor heaps alive, their bytes in the heap (shader-visible
/// descriptors, write-combined and not in the working set), and the bytes of
/// the per-slot arrays beside them in our memory; for the memory line.
pub(crate) static HEAPS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// One host heap in [`HEAPS`] while it lives.
struct HeapCount(u64, u64);

impl HeapCount {
    fn new(gpu: u64, cpu: u64) -> HeapCount {
        HEAPS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        HEAPS[1].fetch_add(gpu, std::sync::atomic::Ordering::Relaxed);
        HEAPS[2].fetch_add(cpu, std::sync::atomic::Ordering::Relaxed);
        HeapCount(gpu, cpu)
    }
}

impl Drop for HeapCount {
    fn drop(&mut self) {
        HEAPS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        HEAPS[1].fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
        HEAPS[2].fetch_sub(self.1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) struct HostHeap {
    _alive: HeapCount,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// A sampler heap's region of the descriptions of the immediate samplers
    /// (`pipeline::sampler_table`): its first slot and its size (0: none),
    /// and how many of the registry's descriptions it holds.
    region: (u32, u32),
    region_written: Mutex<u32>,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: super::sparse::Pages<ID3D12Resource>,
    /// With `VICTORY_LIST_LIFETIMES=1`: the address of the resource each slot shows, one word a slot, in place of `kept`
    /// (which is then empty): no lock, no COM reference and no retire for a slot written; the process holds one
    /// reference for each resource shown anywhere, and lets it go when a sweep finds no slot showing it
    /// ([`super::lifetimes`]). Fixed when the heap is made.
    showing: Option<std::sync::Arc<super::lifetimes::Shown>>,
    /// With `VICTORY_KEEP_FAST=1`: the address of what each slot of `kept` holds, written under its lock, so that
    /// the draw that shows a slot what it shows already finds that out without taking the lock and touching the
    /// slot's own line (the lock took 3 to 4 % of the list threads' time: nearly every ask is for the same again).
    kept_raw: Box<[std::sync::atomic::AtomicUsize]>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, super::slots::Taken)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// The most dynamic slots taken at once so far (logged as it climbs).
    peak: std::sync::atomic::AtomicU32,
    /// Title slots past `count` that hold a view the title made by a call of
    /// the API (`Create*View`, a copy of descriptors), and the record each was
    /// made from: they are pinned in the dynamic slot of the same index
    /// ([`HostHeap::pin_tail`]), which no table is given while the pin holds.
    /// Taken after `next`'s lock, never before.
    tail: Mutex<std::collections::BTreeMap<u32, u64>>,
    /// How many are in `tail`. **Every change of `tail` is in [`HostHeap::pin_tail`], with `next`'s lock held, and ends
    /// with a store of `tail.len()` here** (a `debug_assert` there checks it): [`HostHeap::release`] reads it with `next`'s
    /// lock held and takes the lock of the pins only when it is not 0, so a pin is either seen (it was made before the
    /// release took `next`) or comes after the slots are given back. A new place that inserts into or removes from `tail`
    /// must hold `next` and store the count, or `release` gives back pinned slots.
    tail_n: std::sync::atomic::AtomicUsize,
    /// Title slots past `count` that wait for a dynamic slot a table holds.
    tail_want: Mutex<Vec<u32>>,
    /// What the title does with its heap (see [`super::usage`]).
    usage: super::usage::Usage,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping; after
    /// them the title address of the view at each slot, two dwords a slot
    /// (`victory_shader::emit::SLOT_VIEW_ADDRESSES`).
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// View heaps, when windows are wanted ([`super::window`]): the window of the buffer view at each title
    /// slot (`victory_shader::emit::SLOT_VIEW_WINDOWS`), four dwords a slot, an upload buffer of
    /// `SLOT_WINDOWS_COUNT` entries, its GPU address and its mapping. Zeros: no window.
    windows: Option<(ID3D12Resource, u64, usize)>,
    /// The copies that have a number in this heap (copy `n` is `window_copies[n - 1]`): held for good, as the
    /// raw view of each in the run of slots below is.
    window_copies: Mutex<Vec<std::sync::Arc<crate::shadow::Shadow>>>,
    /// The first slot of that run (`u32::MAX`: not made yet); copy `n`'s raw view is `n` past it.
    window_run: std::sync::atomic::AtomicU32,
    /// Title slots holding a ray-tracing acceleration structure's view: the
    /// memory they name is made ready for the shaders that pick a view from
    /// the heap and walk what its address says.
    structures: Slots,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// The slots that may be in `textures` ([`TextureQueue::bits`]).
    queued: std::sync::Arc<Slots>,
    /// The slots that may hold a placed texture view in `placed`'s spans (a slot of the spans is always here, one here
    /// may have left them): a write of a view that is no placed texture's looks here, without the lock, before it asks
    /// the spans to forget a slot they never had (`VICTORY_DESC_LEAN`). Set before the slot is noted and cleared after
    /// it was forgotten, both under the slot's own lock (`made`).
    spanned: Slots,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The block of the dynamic slots that persistent runs are given out of (`VICTORY_BINDLESS_RUNS`, `super::runs`):
    /// taken from the end of them on first use (`None`: the heap has none to spare, or is no view heap's).
    arena: std::sync::OnceLock<Option<std::sync::Arc<super::runs::Arena>>>,
    /// The ring of persistent constant buffer descriptors (`VICTORY_BINDLESS_CBV`, `super::ring`): a block of the dynamic
    /// slots just before the runs' arena, taken on first use (`None`: no room to spare, or not a view heap's).
    ring: std::sync::OnceLock<Option<super::ring::Ring>>,
    /// The title slots written by a call of the API whose mirroring was left to a round or a pass
    /// (`VICTORY_BINDLESS_LAZY`, [`super::lazy`]); empty for a sampler heap.
    lazy: super::lazy::Dirty,
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// For view heap slots (`crate::lodfeed`): the start of the placed texture each views, and the level its title
/// view starts at: `(slot, start, first level)`, for those that view one.
pub(crate) fn placed_slots(slots: &[u32]) -> Vec<(u32, u64, u32)> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(slots.len());
    for spans in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let spans = spans.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in slots {
            if let Some(&start) = spans.by_slot.get(&slot) {
                out.push((slot, start, spans.first.get(&slot).map_or(0, |f| f.0)));
            }
        }
    }
    out
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER`; on by default, `=0` turns it off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::defaults::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// A 1x1 gray texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: the buffer's mapping; plain creation and recording,
            // waited for before what it names goes.
            unsafe {
                std::ptr::write_bytes(data, 0x80, 256);
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .ok()?;
                // (A queue of the moment: it waits for what is outstanding, `from` may be one of it, and is not kept.)
                crate::host::resq_catch_up(device, &queue);
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                // (Without an event: this waits.)
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Makes the descriptor of [`neutral`] for a slot of `view` at `at`, if the
/// view is a 2D texture's or an array's; else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let desc = match dimension {
        TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        },
        TEXTURE2D_ARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            },
        },
        _ => {
            null_for(view, at);
            return None;
        }
    };
    let (Some(texture), Some(host)) = (neutral(), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture.clone())
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in before sampling them.
pub(crate) struct PendingListFlip {
    id: u64,
    pub(crate) origin: (usize, u64),
    flip: Flip,
}

impl PendingListFlip {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }
}

static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_LIST_FLIPS: Mutex<Vec<PendingListFlip>> = Mutex::new(Vec::new());
static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_pending_list_flip(id: u64) -> Option<Flip> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = pending.iter().position(|p| p.id == id)?;
    let entry = pending.swap_remove(pos);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some(entry.flip)
}

fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
/// Whether what a slot's lock needs is made before the lock is taken, and what a slot stopped showing is let go after it
/// (`VICTORY_SLOT_ASIDE`; live in `VICTORY_AB`): the host copy of a texture a view names (made, with its memory made
/// resident: a driver call that took 2 ms, with the lock held, behind every other writer of the slot's 511 neighbours'
/// stripe), the view of the placed texture, the walk of a texture's pages, and the release of a resource.
pub(crate) fn slot_aside() -> bool {
    crate::ab::live_flag!("VICTORY_SLOT_ASIDE")
}

/// What making a descriptor from `view` has to have made, made before the slot's lock is taken: the object of a placed
/// texture, the host copy of a texture and its memory resident. Each is made once for a view whoever asks, under no
/// lock of a slot; what the lock then finds is there already. A write from the title's own thread leaves a texture that
/// has no host copy yet to wait for its first use (`for_draw` false: as `HostHeap::mirror` does).
///
/// `alive` says whether the table entry the view came from is still the one it was read from: the view holds the title's
/// resource as a raw pointer, which the title's last release frees (and `descriptor::forget` then bumps the entry's
/// generation, leaving the record's bytes alone). It is asked before each use of the pointer, so that a resource released
/// while this made a host copy of another is not looked at after; the host copy being made is the title's own call.
fn warm(view: &View, for_draw: bool, alive: &dyn Fn() -> bool) -> Warm {
    let began = crate::crit::own::on().then(crate::crit::ticks);
    let placed = if for_draw { placed_texture(view) } else { None };
    let view = placed.as_ref().unwrap_or(view);
    let this = match *view {
        View::Shader(resource, _) | View::Unordered(resource, _, _) => resource as crate::object::This,
        _ => return Warm::Skipped,
    };
    if !alive() || !(for_draw || !crate::resource::host_waits(this)) {
        return Warm::Skipped;
    }
    let made = match view {
        View::Shader(..) => crate::resource::buffer_bytes(this).is_none() && crate::resource::host_copy(this).is_some(),
        _ => crate::resource::host_resource(this).is_some(),
    };
    if !made || !alive() {
        return Warm::Skipped;
    }
    let resident = crate::resource::host_resident(this);
    super::cost::aside_add(super::cost::Aside::Warmed, 1);
    if let Some(began) = began {
        super::cost::aside_add(super::cost::Aside::WarmTicks, crate::crit::ticks().saturating_sub(began));
    }
    if resident { Warm::Resident } else { Warm::Pending }
}

/// What [`warm`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Warm {
    /// Nothing to make (a view of no texture, a texture the title has not used, a view whose entry is gone).
    Skipped,
    /// Made, and its memory is resident.
    Resident,
    /// Made; its memory did not become resident in the wait: the lock must not wait for it again.
    Pending,
}

/// (Tests) what runs in a `mirror_in` between its read of the view before the lock and the lock: the title's thread
/// writing another record, or releasing the resource. Point 0: after the view is read; 1: before the lock is asked for.
#[cfg(test)]
thread_local! {
    static HOOK: std::cell::RefCell<Option<Box<dyn FnMut(u32)>>> = const { std::cell::RefCell::new(None) };
    static STALE_SEEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn test_hook(point: u32) {
    // (Taken out while it runs: it may call `mirror_in` itself.)
    if let Some(mut hook) = HOOK.with(|h| h.borrow_mut().take()) {
        hook(point);
        HOOK.with(|h| *h.borrow_mut() = Some(hook));
    }
}

/// What a deferred flip has that does not depend on the slot: its view, the texture made ahead, and (a texture shown
/// late) whether its memory is gone.
struct Ahead {
    view: Option<View>,
    gone: bool,
    /// Its texture's memory is not resident: the lock does not wait for it again.
    pending: bool,
}

/// The view a deferred flip makes its slot from, under the slot's lock: the one read before the lock if the entry it came
/// from is still the same (a released resource's entry is not, and the old view must not be looked at), else read again.
fn flip_view(f: &Flip, ahead: Option<&Ahead>) -> Option<View> {
    let (i, generation) = (f.key as u32, (f.key >> 32) as u32);
    match ahead.and_then(|a| a.view.clone()) {
        Some(view) if super::entry_is_current(i, generation) => Some(view),
        _ => view_at(i, generation),
    }
}

fn flip_ahead(f: &Flip) -> Ahead {
    let (i, generation) = (f.key as u32, (f.key >> 32) as u32);
    let view = if f.key != 0 && record_key(f.handle) == f.key { view_at(i, generation) } else { None };
    let mut gone = false;
    let mut pending = false;
    if let Some(view) = &view {
        pending = warm(view, true, &|| super::entry_is_current(i, generation)) == Warm::Pending;
        if f.late.is_some()
            && let View::Placed(_, resource, desc) = view
        {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = crate::resource::placed_bytes(resource).unwrap_or(1);
            gone = crate::texture::mapped_bytes(address as *const u8, len as usize) == 0;
        }
        super::cost::aside_add(super::cost::Aside::Hoisted, 1);
    }
    Ahead { view, gone, pending }
}

fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]); with the cap their upload was made
/// under ([`crate::resource::may_retry`]), and the host copy (to say how hot
/// it is and what it lacks, [`crate::priority`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, (u64, u64, std::sync::Weak<crate::resource::HostTexture>)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64, cap: u64, texture: std::sync::Weak<crate::resource::HostTexture>) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, (crate::host::moment(), cap, texture));
}

/// How many placed textures wait for levels (`None`: the list is busy: a dump of a stuck title must not wait for a lock).
pub(crate) fn levels_waiting_now() -> Option<usize> {
    WAITING.try_lock().ok().map(|w| w.len())
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// Every placed slot with where its texture starts and the bytes its span takes at full size, by slot.
    fn snapshot(&self) -> Vec<(u32, u64, u64)> {
        let mut all: Vec<(u32, u64, u64)> = self
            .by_start
            .iter()
            .flat_map(|(&start, span)| span.1.iter().map(move |&slot| (slot, start, span.0.saturating_sub(start))))
            .collect();
        all.sort_unstable();
        all.dedup_by_key(|t| t.0);
        all
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `VICTORY_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// `VICTORY_BAKE_WAKE` (`crate::bakewake`): the bytes of a fill are in title memory `[at, at + len)` (told by
/// `crate::watch::wrote_after_bytes`, from the callers that say it AFTER the bytes): kept for the wake-up of the next pass
/// ([`HostHeap::texture_slots_bake_written`]), which until now was fed by `VICTORY_STREAM_NOTICE=0`'s path alone
/// ([`page_written`]). At its cap the list loses its oldest half, counted. Locks one mutex of its own and calls nothing.
pub(crate) fn bake_noted(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 14;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if len == 0 || end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    let dropped = crate::bakewake::keep(&mut ranges, start, end, MOST);
    if dropped != 0 {
        crate::bakewake::WAKE[crate::bakewake::DROPPED].fetch_add(dropped as u64, Relaxed);
    }
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime wrote (a file read, a landing of what shaders wrote) since a texture pass last took the
/// ranges, as [`REMAPPED`] has them too (`VICTORY_ALIAS_NOTICES`): the pass makes due the slots at the other addresses of
/// the same pages as well ([`HostHeap::texture_slots_remapped`]).
static WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// [`remapped`] for memory the runtime is about to write or has written through the address `at`: with
/// `VICTORY_ALIAS_NOTICES=1` the range is also kept as written, for the pass to expand to the addresses that show the
/// same pages. Called with the runtime's own locks held, as [`remapped`] is: it locks one mutex of its own more, and calls
/// nothing else.
pub(crate) fn written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    remapped(at, len);
    if !crate::mosaic4::alias_on() {
        return;
    }
    // (Not only what lies among the placed textures: it is the pages that matter, and they may be shown there at
    // another address than the one written.)
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    let mut ranges = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // Full (no pass for a while): the oldest half goes, counted; the newest are what the next pass wants.
        ranges.drain(..MOST / 2);
        crate::mosaic4::ALIAS[5].fetch_add((MOST / 2) as u64, Relaxed);
    }
    ranges.push((start, end));
}

/// [`written`] for the END of a write (the kernel's read has finished, a landing's copy is in): a slot made due at the
/// pass after the note in front of the bytes may have seen half of them. Only with `VICTORY_ALIAS_NOTICES=1`.
pub(crate) fn written_end(at: usize, len: usize) {
    if crate::mosaic4::alias_on() {
        written(at, len);
    }
}

/// The ranges `written` the last passes left (the cap on the expansion) and the new ones, for the next pass.
#[cfg(test)]
fn take_written() -> Vec<(u64, u64)> {
    std::mem::take(&mut *WRITTEN.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The moment (`crate::mosaic4::clock`, never 0) from which a look at an uploaded slot is due as well, whichever
    /// of the frame and the moment comes first (`VICTORY_RECHECK_MS`); 0: by the frame alone.
    due_ms: u64,
    /// The moment (`crate::mosaic4::clock`) the slot was uploaded from memory that read as blank (zeros), 0: it did not.
    /// Such a source is followed closely (`crate::mosaic4::blank_gap_ms`) and counted when a look finds it filled.
    blank: u64,
    /// A re-upload held for stability (`VICTORY_UPLOAD_STABLE`): the fingerprint of the last sight of its changing memory
    /// (0: none), the moment of the first sight and of the last.
    stable: (u64, u64, u64),
    /// After a re-upload held for the whole window (`Stable::Limit`) the slot is STREAMING until the first moment, and is
    /// let through at most once every `STREAM_GAP_MS`, the second the moment of the last upload let through.
    streaming: (u64, u64),
    /// The moment a first upload of the slot was put off because its source was blank (`VICTORY_BLANK_DEFER`), 0: it
    /// was not.
    deferred: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

/// The bit of the write number of a slot the roll made due (`VICTORY_RELOOK_ROLL`).
pub(crate) const ROLL_WRITE: u64 = 1 << 62;

/// What [`TextureQueue::stable`] says of a re-upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stable {
    /// No such slot: nothing to hold.
    Unknown,
    /// The first sight of the change (or a second too soon after it): wait for another look.
    First,
    /// The memory differs from the last sight: it is still being filled; wait.
    Moving,
    /// Equal to the last sight, a short interval later: upload.
    Steady,
    /// Still changing at the end of the window: upload as it is.
    Limit,
    /// A streaming slot (it was held for the whole window once): let through, at a bounded cadence.
    Streaming,
    /// A streaming slot, too soon after the last one let through: wait.
    Throttled,
}

impl Stable {
    /// Whether the upload goes on.
    pub(crate) fn go(self) -> bool {
        !matches!(self, Stable::First | Stable::Moving | Stable::Throttled)
    }
}

/// What [`TextureQueue::defer`] says of a first upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Defer {
    /// Not put off (the source is not blank, and was not).
    No,
    /// Put off, to be looked at again by the clock (`true`: the first time).
    Wait(bool),
    /// Was put off and is filled now.
    Filled,
    /// Was put off for the whole wait and is blank still: uploaded as it is.
    AsIs,
}

/// How many entries of the queue of textures one piece of the walk over it takes under the lock (`VICTORY_TEXQ_CHUNK=<n>`;
/// no value is 256; unset or 0: the whole walk under one hold, as before; live in an A/B, read at each walk).
fn texq_chunk() -> usize {
    crate::ab::live_value!("VICTORY_TEXQ_CHUNK", usize, |text| match text.and_then(|t| t.trim().parse::<usize>().ok()) {
        Some(1) => 256,
        Some(n) => n,
        None => 0,
    })
}

/// What a walk of the queue finds ([`TextureQueue::scan`]): the slots due (looked at before, and not), the looks due by
/// the clock, and the census of the queue's entries ([`TextureQueue::census`]'s five numbers).
#[derive(Default)]
pub(crate) struct Scan {
    again: Vec<(u64, u32, u64)>,
    fresh: Vec<(u64, u32, u64)>,
    /// `VICTORY_RELOOK_ROLL`: the slots the roll made due, served behind the slots the title wrote.
    rolled: Vec<(u64, u32, u64)>,
    timed: Vec<(u8, u64, u32, u64)>,
    pub(crate) census: [u64; 5],
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    /// The slots that may be in `slots` (a slot of `slots` is always here, one here may have left it): the writes of
    /// views that are no texture's look here, without the lock, before they ask the queue to forget a slot it never had
    /// (`VICTORY_DESC_LEAN`). A bit is set under the queue's lock before its slot is put in, and cleared under it, by
    /// the write that took the slot out.
    bits: std::sync::Arc<Slots>,
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// Slots whose first upload is put off now (`Waiting::deferred` not 0), for the cap on them.
    deferred_n: usize,
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.bits.put(index);
        let old = self.slots.insert(index, Waiting { due, due_ms: 0, blank: 0, stable: (0, 0, 0), streaming: (0, 0), deferred: 0, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
        self.forget_deferred(old);
    }

    /// An entry that was put off for its first upload left the queue or was replaced: not counted any more.
    fn forget_deferred(&mut self, old: Option<Waiting>) {
        if old.is_some_and(|w| w.deferred != 0) {
            self.deferred_n = self.deferred_n.saturating_sub(1);
        }
    }

    fn remove(&mut self, index: u32) {
        let old = self.slots.remove(&index);
        self.forget_deferred(old);
    }

    /// [`TextureQueue::remove`], and the slot is no longer one that may be in the queue.
    fn remove_noted(&mut self, index: u32) {
        let old = self.slots.remove(&index);
        self.forget_deferred(old);
        self.bits.remove(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.due_timed(frame, 0, max, 0).0
    }

    /// [`TextureQueue::due`] and, in the same walk of the queue, the looks that are due at moment `clock` and not at frame
    /// `frame` (`VICTORY_RECHECK_MS`; clock 0: none), at most `budget` of them, as [`pick_timed`] chooses: with their write
    /// numbers, how many the budget left for a later pass, and how many ms overdue the oldest of those was.
    fn due_timed(&self, frame: u64, clock: u64, max: usize, budget: usize) -> (Vec<(u32, u64)>, Vec<(u32, u64)>, usize, u64) {
        let mut found = Scan::default();
        self.scan(None, usize::MAX, frame, clock, true, &mut found);
        Self::finish(found, max, clock, budget)
    }

    /// Looks at up to `limit` entries of the queue after slot `after` (the first ones if `None`), in slot order: the
    /// slots due at `frame` and the looks due by `clock` go into `found` (`collect`), and every entry is counted for the
    /// census. Returns the slot to go on after when entries may be left, `None` at the end. A walk made in pieces, the
    /// lock let go between them (`VICTORY_TEXQ_CHUNK`), sees each slot as it was when its piece was taken; the entries it
    /// hands out carry their write numbers, which every later call checks ([`TextureQueue::same`]).
    fn scan(&self, after: Option<u32>, limit: usize, frame: u64, clock: u64, collect: bool, found: &mut Scan) -> Option<u32> {
        use std::ops::Bound::{Excluded, Unbounded};
        let range = match after {
            Some(slot) => self.slots.range((Excluded(slot), Unbounded)),
            None => self.slots.range(..),
        };
        let mut seen = 0usize;
        let mut last = None;
        for (&index, w) in range {
            if seen == limit {
                return last;
            }
            seen += 1;
            last = Some(index);
            found.census[0] += 1;
            if w.mapped > 0 {
                found.census[3] += 1;
            } else if w.looks > 0 {
                found.census[2] += 1;
            }
            if w.due <= frame {
                found.census[1] += 1;
                found.census[4] = found.census[4].max(frame.saturating_sub(w.written));
                if collect {
                    let class = if w.looks > 0 || w.mapped > 0 {
                        &mut found.again
                    } else if w.write & ROLL_WRITE != 0 {
                        // `VICTORY_RELOOK_ROLL`: slots made due by the roll, behind every slot the title wrote.
                        &mut found.rolled
                    } else {
                        &mut found.fresh
                    };
                    class.push((w.written, index, w.write));
                }
            } else if collect && clock != 0 && w.due_ms != 0 && w.due_ms <= clock {
                found.timed.push((w.checked.3, w.due_ms, index, w.write));
            }
        }
        None
    }

    /// What a walk found, put in the order to serve it (no lock needed): [`TextureQueue::due_timed`]'s result.
    fn finish(found: Scan, max: usize, clock: u64, budget: usize) -> (Vec<(u32, u64)>, Vec<(u32, u64)>, usize, u64) {
        let Scan { mut again, mut fresh, mut rolled, timed, .. } = found;
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write)| (index, write)).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        rolled.sort_unstable_by_key(|r| r.2);
        for &(_, index, write) in &rolled {
            if order.len() >= max {
                break;
            }
            order.push((index, write));
        }
        order.truncate(max);
        let (timed, left, oldest) = pick_timed(timed, clock, budget);
        (order, timed, left, oldest)
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            let old = self.slots.remove(&index);
            self.forget_deferred(old);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due_ms = 0;
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due_ms = 0;
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.due_ms, w.looks, w.mapped) = (due, 0, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        self.recheck_by(index, write, (due, 0), at, print, looks, uploaded);
    }

    /// [`TextureQueue::recheck`], the look due at frame `due.0` or at moment `due.1` (0: not by a moment), whichever
    /// comes first (`crate::mosaic4::due`).
    #[allow(clippy::too_many_arguments)]
    fn recheck_by(&mut self, index: u32, write: u64, due: (u64, u64), at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.due_ms, w.looks, w.mapped) = (due.0, due.1, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// The looks that [`TextureQueue::due_timed`] takes at `clock` within `budget` (for the tests): with the number left.
    #[cfg(test)]
    fn timed(&self, frame: u64, clock: u64, budget: usize) -> (Vec<(u32, u64)>, usize) {
        let (_, timed, left, _) = self.due_timed(frame, clock, 0, budget);
        (timed, left)
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64, u64)> {
        self.slots.get(&index).filter(|w| w.checked.2 != 0).map(|w| (w.checked.0, w.checked.1, w.checked.2, w.checked.3, w.checked.4, w.blank))
    }

    /// Slot `index` (as handed out with `write`) was uploaded from memory that read as blank at moment `since`; 0: it did
    /// not.
    /// Slot `index`, never uploaded, is about to have its first upload at moment `now`: with `blank` its source reads
    /// blank. A blank one is put off ([`Defer::Wait`], looked at again by the clock) for `window` ms, then uploaded as it
    /// is; one that is not blank is uploaded (`Filled` if it was put off before).
    #[allow(clippy::too_many_arguments)]
    fn defer(&mut self, index: u32, write: u64, now: u64, blank: bool, window: u64, gap: u64, most: usize) -> Defer {
        let deferred_n = self.deferred_n;
        let Some(w) = self.same(index, write) else {
            return Defer::No;
        };
        if !blank {
            if std::mem::take(&mut w.deferred) != 0 {
                self.deferred_n = self.deferred_n.saturating_sub(1);
                return Defer::Filled;
            }
            return Defer::No;
        }
        let first = w.deferred == 0;
        if first {
            // (At most `most` slots are put off at a time: a load has thousands of blank textures.)
            if deferred_n >= most {
                return Defer::No;
            }
            w.deferred = now;
        }
        if now.saturating_sub(w.deferred) >= window {
            w.deferred = 0;
            self.deferred_n = self.deferred_n.saturating_sub(1);
            return Defer::AsIs;
        }
        (w.due, w.due_ms) = (u64::MAX, now + gap);
        if first {
            self.deferred_n += 1;
        }
        Defer::Wait(first)
    }

    /// Slot `index`'s memory reads `print` at moment `now` and the slot is to be uploaded again (`VICTORY_UPLOAD_STABLE`):
    /// the first sight of a change, or one that differs from the last, waits for another look `gap` ms on (by the clock);
    /// one equal to the last, at least `least` ms after it, or the end of `window` ms of change, lets the upload go.
    #[allow(clippy::too_many_arguments)]
    fn stable(&mut self, index: u32, write: u64, print: u64, now: u64, gap: u64, least: u64, window: u64) -> Stable {
        let Some(w) = self.same(index, write) else {
            return Stable::Unknown;
        };
        // A streaming slot (one that was held for the whole window once) goes through at a bounded cadence.
        if w.streaming.0 != 0 {
            if now >= w.streaming.0 {
                w.streaming = (0, 0);
            } else if now.saturating_sub(w.streaming.1) >= crate::mosaic4::STREAM_GAP_MS {
                w.streaming.1 = now;
                w.stable = (0, 0, 0);
                return Stable::Streaming;
            } else {
                (w.due, w.due_ms) = (u64::MAX, w.streaming.1 + crate::mosaic4::STREAM_GAP_MS);
                return Stable::Throttled;
            }
        }
        let (last_print, first, last) = w.stable;
        let (kind, keep) = if last_print == 0 {
            (Stable::First, (print, now, now))
        } else if now.saturating_sub(first) >= window {
            w.streaming = (now + crate::mosaic4::STREAM_MS, now);
            (Stable::Limit, (0, 0, 0))
        } else if last_print == print {
            if now.saturating_sub(last) >= least {
                (Stable::Steady, (0, 0, 0))
            } else {
                (Stable::First, (print, first, last))
            }
        } else {
            (Stable::Moving, (print, first, now))
        };
        w.stable = keep;
        if matches!(kind, Stable::First | Stable::Moving) {
            (w.due, w.due_ms) = (u64::MAX, now + gap);
        }
        kind
    }

    fn set_blank(&mut self, index: u32, write: u64, since: u64) {
        if let Some(w) = self.same(index, write) {
            w.blank = since;
        }
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.changed_with(index, frame, due, false);
    }

    /// [`TextureQueue::changed`]; `rolled` (`VICTORY_RELOOK_ROLL`): the write number carries [`ROLL_WRITE`], which puts
    /// the slot behind every slot the title wrote in the order of the pass (a notice for it later replaces the entry
    /// with an ordinary write).
    fn changed_with(&mut self, index: u32, frame: u64, due: u64, rolled: bool) {
        self.writes += 1;
        let write = if rolled { self.writes | ROLL_WRITE } else { self.writes };
        let old = self.slots.get(&index).copied();
        let due = old.map_or(due, |w| w.due.min(due));
        self.bits.put(index);
        // The timers of the holds (`VICTORY_BLANK_DEFER`, `VICTORY_UPLOAD_STABLE`) and the mark of a suspicious source go on
        // across a notice: a slot that gets a notice every frame is not given a new window each time (its 2 s are absolute).
        let (blank, stable, streaming, deferred) = old.map_or((0, (0, 0, 0), (0, 0), 0), |w| (w.blank, w.stable, w.streaming, w.deferred));
        self.slots.insert(index, Waiting { due, due_ms: 0, blank, stable, streaming, deferred, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// The looks due by their time alone (`(looks so far, due moment, slot, write)` each), at most `budget`, in the order to
/// serve them: the young chains first (the first looks after an upload are where a late fill is caught, and an old chain
/// has been looked at already), the longest overdue first within them. Returns them with their write numbers, how many the
/// budget left, and how many ms overdue the oldest of those was at `clock`. Not a sort of all of them: the ones that are
/// to wait are cut off first.
fn pick_timed(mut found: Vec<(u8, u64, u32, u64)>, clock: u64, budget: usize) -> (Vec<(u32, u64)>, usize, u64) {
    let left = found.len().saturating_sub(budget);
    let mut oldest = 0;
    if left > 0 {
        let nth = budget.saturating_sub(1).min(found.len() - 1);
        found.select_nth_unstable_by_key(nth, |t| (t.0, t.1));
        oldest = found[budget..].iter().map(|t| clock.saturating_sub(t.1)).max().unwrap_or(0);
        found.truncate(budget);
    }
    found.sort_unstable_by_key(|t| (t.0, t.1));
    (found.into_iter().map(|(_, _, index, write)| (index, write)).collect(), left, oldest)
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host.next.lock().unwrap_or_else(|e| e.into_inner()).1.get((index - host.count) as usize);
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// What a host that refuses [`UNCAPPED_VIEWS`] but takes more than
/// [`PORTABLE_VIEWS`] is tried with: the title's heap (1,245,184) and
/// [`DYNAMIC`] slots, with room. NVIDIA (RTX 4060, driver 32.0.15.9186, binding
/// tier 3) takes exactly 1,000,000 and nothing more.
const MID_VIEWS: u32 = 3 << 19;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let (views, raw) = pick_views(|count| view_heap_fits(&host.device, count));
        if raw != 0 {
            victory_shader::emit::set_raw_views(raw);
        }
        // What the device says of its binding tier (tier 3 promises no limit
        // on the views of a heap, but NVIDIA's driver has one) beside what a
        // heap of each size does.
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a feature structure of its size.
        let tier = unsafe {
            host.device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
        }
        .map_or(-1, |()| options.ResourceBindingTier.0);
        tracing::info!(
            views,
            raw_twins = raw != 0,
            binding_tier = tier,
            plus_one_fits = view_heap_fits(&host.device, views + 1),
            plus_one_refusal = %view_heap_refusal(&host.device, views + 1),
            title_heap_refusal = %view_heap_refusal(&host.device, TITLE_VIEWS),
            "host view heaps hold {views} views (resource binding tier {tier}; the title's heap has {TITLE_VIEWS}); view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Whether `device` makes a shader-visible view heap of `count` views.
pub(crate) fn view_heap_fits(device: &ID3D12Device, count: u32) -> bool {
    try_view_heap(device, count).is_ok()
}

/// What `device` says to a shader-visible view heap of `count` views, for the
/// log: "made" or the error it gives (which of "out of memory" and "invalid
/// argument" a driver's limit comes as is what says whether it is a limit of
/// the size or of the memory).
fn view_heap_refusal(device: &ID3D12Device, count: u32) -> String {
    match try_view_heap(device, count) {
        Ok(()) => "made".to_owned(),
        Err(e) => format!("{:#010x}", e.code().0),
    }
}

fn try_view_heap(device: &ID3D12Device, count: u32) -> windows::core::Result<()> {
    // SAFETY: plain heap creation; the heap is released at once.
    let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    };
    made.map(drop)
}

/// The views in the title's own shader-visible heap in the retail game (a
/// little over what NVIDIA's driver takes).
const TITLE_VIEWS: u32 = 1_245_184;

/// The most views a host takes in a heap, to within [`SEARCH_STEP`], that
/// takes `low` and refuses `high` (`fits` says): a host that takes more than
/// [`PORTABLE_VIEWS`] and fewer than [`MID_VIEWS`] gets all its heap, which
/// is that many more of the title's slots shown.
fn most_between(low: u32, high: u32, fits: &impl Fn(u32) -> bool) -> u32 {
    let (mut low, mut high) = (low, high);
    while high - low > SEARCH_STEP {
        let at = low + (high - low) / 2;
        if fits(at) {
            low = at;
        } else {
            high = at;
        }
    }
    low
}

/// How near [`most_between`] gets to the most a host takes.
const SEARCH_STEP: u32 = 4096;

/// The size of every host view heap, and where its raw twins start (0: it has
/// none; they lie past the null slot), for a host where `fits` says what
/// heaps can be made.
pub(crate) fn pick_views(fits: impl Fn(u32) -> bool) -> (u32, u32) {
    let twins = raw_twins() && fits(2 * RAW_TWINS);
    let views = if twins {
        RAW_TWINS
    } else if fits(UNCAPPED_VIEWS) {
        UNCAPPED_VIEWS
    } else if fits(MID_VIEWS) {
        MID_VIEWS
    } else {
        most_between(PORTABLE_VIEWS, MID_VIEWS, &fits)
    };
    (views, if twins { RAW_TWINS } else { 0 })
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 left 737,000 (now
/// [`CAPPED_DYNAMIC`]); a table past them is made afresh in these slots like
/// any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a host heap capped at [`PORTABLE_VIEWS`] (NVIDIA),
/// which come out of the title's slots: 254,976 leave 745,023 of them, where
/// 2^18 left 737,855 and the title wrote view records up to slot 741,277
/// (the title copies records as bytes, and a shader that picks one by an
/// index it computes read a null view past the host's title slots; two runs
/// of the opening, five records). 2.7 % fewer dynamic slots than 2^18; the
/// peak taken is logged (`HostHeap::dynamic`). `VICTORY_DYNAMIC_SLOTS` sets it.
const CAPPED_DYNAMIC: u32 = 254_976;

/// The most title slots past a capped host heap's title slots that are pinned
/// in dynamic slots ([`HostHeap::pin_tail`]). The title makes none there by a
/// call in the opening (its records past the host's are the per-frame tables'
/// ring, copied in as bytes and read through snapshots); this bounds what a
/// title that did would take from the dynamic slots (0.4 % of them).
const TAIL_MAX: usize = 1024;

/// Whether a view the title makes by a call of the API at a slot past the
/// host's title slots is pinned in the dynamic slot of the same index
/// (`VICTORY_TITLE_TAIL=0`: not, the slot reads what a table put there).
fn tail_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TITLE_TAIL").is_none_or(|v| v != "0"))
}

/// What [`HostHeap::pin_tail`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailPin {
    /// Pinned and made from the record.
    Done,
    /// The record holds no view (any more): the slot is free.
    Gone,
    /// A table holds the dynamic slot: try again later.
    Busy,
    /// No dynamic slot of that index, none to spare, or switched off.
    Out,
}

/// How many dynamic slots a heap of `count` title slots whose null slot is
/// `null` (0: none) has. On a capped host heap ([`CAPPED_DYNAMIC`]) the
/// title slots are what is left of it; `VICTORY_DYNAMIC_SLOTS=<n>` sets the
/// number there, up or down (at least 1,024, at most half the heap). Where
/// the host heap has room: [`DYNAMIC`] up to four times as many (`VICTORY_DYNAMIC_SLOTS`
/// sets the most, and a lower one lowers the least too). 2^18 ran out in the
/// title's bigger places (session play-1125-0127: 27,000 to 35,000 tables a
/// frame, up to 3,285 of them refused, with 2,639 indirect draws and
/// dispatches).
fn dynamic_slots(count: u32, null: u32) -> u32 {
    static SET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| std::env::var("VICTORY_DYNAMIC_SLOTS").ok().and_then(|v| v.trim().parse().ok()));
    if null < PORTABLE_VIEWS {
        return set.map_or(CAPPED_DYNAMIC, |n| n.clamp(1 << 10, null / 2));
    }
    let most = set.unwrap_or(DYNAMIC << 2);
    null.saturating_sub(count).min(most).max(DYNAMIC.min(most))
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if let Ok(heap) = &made {
                crate::owners::descriptors(heap);
            }
            made
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        // A sampler heap may end in the region of the immediate samplers' descriptions
        // (`pipeline::sampler_table`); the title slots it shows are `count` from here on.
        let (count, region) = if sampler {
            crate::pipeline::sampler_table::heap_layout(count)
        } else {
            (count, 0)
        };
        if region != 0 {
            tracing::info!(count, region, "host sampler heap with the region of the immediate samplers' tables");
        }
        let (heap, count, size) = if null == 0 {
            match make(count + extra + region) {
                Ok(heap) => (heap, count, count + extra + region),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // The title's slots from here on have no host slot of their own: what
                // the title keeps there is its per-frame tables' ring (a draw's table past
                // them is made afresh in dynamic slots from the title's records, which
                // is what the draw reads), and a view it makes there by a call is
                // pinned in the dynamic slot of its index ([`HostHeap::pin_tail`]).
                // Only a view it makes at or past the null slot reads a null slot (one
                // warning: `HostHeap::mirror`); `descriptor::usage` counts what it does.
                tracing::info!(
                    count,
                    host = null - extra,
                    size,
                    "host view heap of {size} views, the most the device takes: the title's {count} slots are shown up to {};                      tables past that are read through snapshots in dynamic slots, views the title makes there by a call are pinned (VICTORY_TITLE_TAIL=0: not)",
                    null - extra
                );
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * (4 + 8);
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let windows = (!sampler && super::window::table_wanted())
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_WINDOWS_COUNT) * 16;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "windows of buffer views by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let sparse = crate::lean::heap_sparse();
        let lifetimes = super::lifetimes::enabled();
        let queued = std::sync::Arc::new(Slots::new(count as usize));
        let h = HostHeap {
            // The per-slot arrays: a lock and an option of a pointer (24 bytes) per slot kept, 8 per
            // quick slot, one more word each for what is made.
            _alive: HeapCount::new(
                u64::from(size) * u64::from(step),
                u64::from(count + extra) * (if lifetimes { 8 } else { 24 }) + u64::from(count) * 16,
            ),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            region: (count, region),
            region_written: Mutex::new(0),
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize, sparse),
            quick: super::sparse::words64(count as usize, sparse),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept_raw: (0..if keep_fast_possible() && !lifetimes { count + extra } else { 0 })
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect(),
            kept: super::sparse::Pages::new(if lifetimes { 0 } else { (count + extra) as usize }, sparse),
            showing: lifetimes.then(|| super::lifetimes::registry().new_shown((count + extra) as usize)),
            next: Mutex::new((0, super::slots::Taken::new(extra as usize))),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            peak: std::sync::atomic::AtomicU32::new(0),
            tail: Mutex::default(),
            tail_n: std::sync::atomic::AtomicUsize::new(0),
            tail_want: Mutex::default(),
            usage: super::usage::Usage::new(),
            strides,
            windows,
            window_copies: Mutex::new(Vec::new()),
            window_run: std::sync::atomic::AtomicU32::new(u32::MAX),
            structures: Slots::new(count as usize),
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: Mutex::new(TextureQueue { bits: queued.clone(), ..Default::default() }),
            queued,
            spanned: Slots::new(count as usize),
            tabled: super::sparse::words32((if sampler { 0 } else { count }) as usize, sparse),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            arena: std::sync::OnceLock::new(),
            ring: std::sync::OnceLock::new(),
            lazy: super::lazy::Dirty::new(if sampler { 0 } else { count as usize }),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_asked(n, false)
    }

    /// As [`HostHeap::dynamic`] for a run a list may do without (`VICTORY_DYNAMIC_CHUNK`): when there is none, nothing
    /// is said or counted as a table that could not be made.
    pub(crate) fn dynamic_run(&self, n: u32) -> Option<u32> {
        self.dynamic_asked(n, true)
    }

    fn dynamic_asked(&self, n: u32, quiet: bool) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // n - 1 so contiguous runs crossing the cursor are not missed), 64
        // slots a step ([`super::slots::Taken::find_ring`]).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let found = if enough { taken.find_ring(cursor, end, n) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            // (Nothing is said under the lock: the line goes through the stderr lock.)
            drop(guard);
            if !quiet {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                if !quiet {
                    add(C::DynamicRefused, 1);
                }
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken.fill(first, first + n, true);
        let free = self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed) - n as u32;
        *next = ((first + n) % end) as u32;
        // (Under the lock.)
        let used = self.dynamic - free;
        let peak = self.peak.load(std::sync::atomic::Ordering::Relaxed);
        let climbed = used >= peak + 8192;
        if climbed {
            self.peak.store(used, std::sync::atomic::Ordering::Relaxed);
        }
        drop(guard);
        if climbed {
            tracing::info!(used, of = self.dynamic, "dynamic descriptor slots taken at once, a new most");
        }
        Some(self.count + first as u32)
    }

    /// Whether the dynamic slots have room to spare: more than an eighth of them free. A list takes a run of them
    /// for several tables only then (`VICTORY_DYNAMIC_CHUNK`), so the unused end of its runs cannot take the last of
    /// the room from lists that need exact slots.
    pub(crate) fn dynamic_roomy(&self) -> bool {
        self.free.load(std::sync::atomic::Ordering::Relaxed) > self.dynamic / 8
    }

    /// The arena of persistent runs of this heap, made on first asking: the last eighth of the dynamic slots (at most
    /// [`super::runs::ARENA_MOST`]), taken from the tables made as before for as long as the heap lives. `None` for a
    /// sampler heap, or one whose last dynamic slots are taken (a title slot pinned there).
    pub(crate) fn run_arena(&self) -> Option<&std::sync::Arc<super::runs::Arena>> {
        self.arena
            .get_or_init(|| {
                let size = (self.dynamic / 8).min(super::runs::ARENA_MOST);
                let first = self.reserve_end(size)?;
                tracing::info!(first, size, of = self.dynamic, "slots of the host view heap set aside for persistent runs (VICTORY_BINDLESS_RUNS)");
                Some(std::sync::Arc::new(super::runs::Arena::new(first, size)))
            })
            .as_ref()
    }

    /// The ring of constant buffer call slots of this heap (`VICTORY_BINDLESS_CBV`), made on first asking: a quarter of the
    /// dynamic slots (at most [`super::ring::REGION_MOST`]) just below the arena of runs, taken from the tables made as before
    /// for as long as the heap lives. `None` for a sampler heap or one with no room.
    pub(crate) fn ring(&self) -> Option<&super::ring::Ring> {
        self.ring
            .get_or_init(|| {
                let arena = (self.dynamic / 8).min(super::runs::ARENA_MOST);
                let size = (self.dynamic / 4).min(super::ring::REGION_MOST);
                let from = self.dynamic.checked_sub(arena + size)?;
                let first = self.reserve_span(from, size)?;
                tracing::info!(first, size, of = self.dynamic, "slots of the host view heap set aside for the ring of constant buffers (VICTORY_BINDLESS_CBV)");
                Some(super::ring::Ring::new(first, size, super::ring::limit()))
            })
            .as_ref()
    }

    /// The ring's region: slots used, size, bytes of upload memory (`None`: no ring was made; this does not make it).
    pub(crate) fn ring_stats(&self) -> Option<(u32, u32, u64)> {
        self.ring.get()?.as_ref().map(|r| (r.used(), r.size(), r.pool.bytes()))
    }

    /// The slots of the arena that runs hold, and its size (`None`: no arena was made; this does not make it).
    pub(crate) fn run_arena_stats(&self) -> Option<(u32, u32)> {
        self.arena.get()?.as_ref().map(|a| (a.held(), a.size()))
    }

    /// Takes the last `size` dynamic slots for good if they are all free: the first's index.
    fn reserve_end(&self, size: u32) -> Option<u32> {
        if self.sampler || size < 1024 || size > self.dynamic {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let from = (self.dynamic - size) as usize;
        let taken = &mut guard.1;
        if from > taken.len() || taken.any(from, taken.len()) {
            return None;
        }
        let len = taken.len();
        taken.fill(from, len, true);
        self.free.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
        Some(self.count + from as u32)
    }

    /// Takes the dynamic slots `from .. from + size` for good if they are all free: the first's index.
    fn reserve_span(&self, from: u32, size: u32) -> Option<u32> {
        if self.sampler || size < 1024 || from.checked_add(size)? > self.dynamic {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let taken = &mut guard.1;
        let (lo, hi) = (from as usize, (from + size) as usize);
        if hi > taken.len() || taken.any(lo, hi) {
            return None;
        }
        taken.fill(lo, hi, true);
        self.free.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
        Some(self.count + from)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The GPU address of the table of view addresses by title slot, which
    /// lies in the strides' buffer after them.
    pub(crate) fn view_addresses_gpu(&self) -> Option<u64> {
        self.strides_gpu()
            .map(|gpu| gpu + u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4)
    }

    /// The title addresses of the acceleration structures the heap's views
    /// name.
    pub(crate) fn structure_addresses(&self) -> Vec<u64> {
        let Some((_, _, data)) = &self.strides else {
            return Vec::new();
        };
        self.structures
            .all(|_| true)
            .into_iter()
            .map(|slot| {
                // SAFETY: inside the mapping (`write_view_address` only puts
                // slots below `SLOT_STRIDES_COUNT`).
                unsafe {
                    let at = (*data as *const u32).add(view_address_dword(slot));
                    u64::from(at.read_volatile()) | u64::from(at.add(1).read_volatile()) << 32
                }
            })
            .filter(|&address| address != 0)
            .collect()
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (if max == 0 { Vec::new() } else { textures.due(frame, max) }, textures.census(frame))
    }

    /// [`HostHeap::texture_slots_due`] with the looks that are due by the clock `clock` (`crate::mosaic4::clock`; 0:
    /// none) and not by the frame put first, at most the budget of them: the slots due by the frame follow, as
    /// `texture_slots_due` has them. The last is how many the clock's looks are.
    pub(crate) fn texture_slots_due_at(&self, frame: u64, clock: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5], usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let budget = if clock == 0 { 0 } else { crate::mosaic4::budget_now(clock) };
        let chunk = texq_chunk();
        let (census, rest, mut due, left, oldest) = if chunk == 0 {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let census = textures.census(frame);
            if max == 0 {
                return (Vec::new(), census, 0);
            }
            let (rest, due, left, oldest) = textures.due_timed(frame, clock, max, budget);
            drop(textures);
            (census, rest, due, left, oldest)
        } else {
            // In pieces, the lock let go between them, and the census made in the same walk: a title thread's write
            // waits for one piece (some microseconds), not for the walk of the whole queue (`VICTORY_TEXQ_CHUNK`).
            let found = self.scan_textures(frame, clock, max != 0, chunk);
            let census = found.census;
            if max == 0 {
                return (Vec::new(), census, 0);
            }
            let (rest, due, left, oldest) = TextureQueue::finish(found, max, clock, budget);
            (census, rest, due, left, oldest)
        };
        let timed = due.len();
        if timed != 0 || left != 0 {
            crate::mosaic4::LOOKS[0].fetch_add(timed as u64, Relaxed);
            crate::mosaic4::LOOKS[1].fetch_add(left as u64, Relaxed);
            crate::mosaic4::LOOKS[2].fetch_max(oldest, Relaxed);
            crate::mosaic4::LOOKS[3].fetch_add(budget as u64, Relaxed);
        }
        due.extend(rest);
        (due, census, timed)
    }

    /// The walk of the queue of [`HostHeap::texture_slots_due_at`] made in pieces of `chunk` entries: the lock is taken
    /// for one piece at a time, and between pieces the walk waits while a thread is blocked on the lock
    /// ([`super::cost::textures_wanted`], at most 200 us), so the thread that waited gets it and does its short work
    /// before the next piece (a lock let go and taken again at once is taken by the thread that let it go).
    fn scan_textures(&self, frame: u64, clock: u64, collect: bool, chunk: usize) -> Scan {
        use std::time::{Duration, Instant};
        let mut found = Scan::default();
        let mut after = None;
        let (mut pieces, mut longest, mut gave) = (0u64, 0u64, 0u64);
        let began = Instant::now();
        loop {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let held = Instant::now();
            let next = textures.scan(after, chunk, frame, clock, collect, &mut found);
            drop(textures);
            longest = longest.max(held.elapsed().as_nanos() as u64);
            pieces += 1;
            let Some(next) = next else { break };
            after = Some(next);
            if super::cost::textures_wanted() {
                let waited = Instant::now();
                while super::cost::textures_wanted() && waited.elapsed() < Duration::from_micros(200) {
                    std::hint::spin_loop();
                }
                gave += waited.elapsed().as_nanos() as u64;
            }
        }
        super::cost::texq_walk(pieces, began.elapsed().as_nanos() as u64, longest, gave);
        found
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.lock().unwrap_or_else(|e| e.into_inner()).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// [`HostHeap::texture_slot_recheck`] for a look due at frame `due.0` or at moment `due.1`, whichever comes first
    /// (`crate::mosaic4::due`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck_by(
        &self,
        index: u32,
        write: u64,
        due: (u64, u64),
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck_by(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// See [`TextureQueue::defer`]: slot `index` (as handed out with `write`), whose source reads `blank` now, at the
    /// first upload.
    pub(crate) fn texture_slot_defer(&self, index: u32, write: u64, now: u64, blank: bool) -> Defer {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).defer(
            index,
            write,
            now,
            blank,
            crate::mosaic4::DEFER_MS,
            crate::mosaic4::DEFER_GAP_MS,
            crate::mosaic4::DEFER_MOST,
        )
    }

    /// See [`TextureQueue::stable`]; counts what it says.
    pub(crate) fn texture_slot_stable(&self, index: u32, write: u64, print: u64, now: u64) -> Stable {
        use std::sync::atomic::Ordering::Relaxed;
        let kind = self.textures.lock().unwrap_or_else(|e| e.into_inner()).stable(
            index,
            write,
            print,
            now,
            crate::mosaic4::STABLE_GAP_MS,
            crate::mosaic4::STABLE_LEAST_MS,
            crate::mosaic4::STABLE_MS,
        );
        match kind {
            Stable::First => crate::mosaic4::STABLE[0].fetch_add(1, Relaxed),
            Stable::Moving => crate::mosaic4::STABLE[1].fetch_add(1, Relaxed),
            Stable::Steady => crate::mosaic4::STABLE[2].fetch_add(1, Relaxed),
            Stable::Limit => crate::mosaic4::STABLE[3].fetch_add(1, Relaxed),
            Stable::Streaming => crate::mosaic4::STABLE[4].fetch_add(1, Relaxed),
            Stable::Unknown | Stable::Throttled => 0,
        };
        kind
    }

    /// See [`TextureQueue::set_blank`].
    pub(crate) fn texture_slot_blank(&self, index: u32, write: u64, since: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).set_blank(index, write, since);
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        let mut written = std::mem::take(&mut *WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() && written.is_empty() {
            return 0;
        }
        join(&mut ranges);
        // `VICTORY_ALIAS_NOTICES`: what was written through one address was written at the others that show the
        // same pages, where slots may lie (after `join`, with none of the runtime's locks held).
        let aliased = if written.is_empty() || !crate::mosaic4::alias_on() {
            Vec::new()
        } else {
            let began = std::time::Instant::now();
            join(&mut written);
            // Clipped to the views, at most `ALIAS_PAGES` pages a pass, and only what lies in the memory of the placed
            // textures: a saturated length is a range to the end of the address space.
            let views = crate::inplace::views_span().map_or((0, 0), |(a, b)| (a as u64, b as u64));
            let spanned = (SPANNED[0].load(Relaxed), SPANNED[1].load(Relaxed));
            let made = crate::mosaic4::expand(&written, views, spanned, crate::mosaic4::ALIAS_PAGES, |from, to| {
                crate::inplace::shown_elsewhere(from, to)
            });
            if !made.rest.is_empty() {
                crate::mosaic4::ALIAS[4].fetch_add(1, Relaxed);
                WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).extend(made.rest);
            }
            crate::mosaic4::ALIAS[0].fetch_add(made.with_aliases, Relaxed);
            crate::mosaic4::ALIAS[1].fetch_add(made.aliased.len() as u64, Relaxed);
            crate::mosaic4::ALIAS[3].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            made.aliased
        };
        let (mut slots, mut by_alias): (Vec<u32>, Vec<u32>) = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            (
                ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect(),
                aliased.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect(),
            )
        };
        slots.sort_unstable();
        slots.dedup();
        if !by_alias.is_empty() {
            by_alias.sort_unstable();
            by_alias.dedup();
            by_alias.retain(|slot| slots.binary_search(slot).is_err());
            slots.extend(by_alias.iter().copied());
            slots.sort_unstable();
        }
        let before = slots.len();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if crate::bakewake::used() {
            crate::bakewake::TABLED_SKIPPED.fetch_add((before - slots.len()) as u64, Relaxed);
        }
        if !by_alias.is_empty() {
            by_alias.retain(|slot| slots.binary_search(slot).is_ok());
            crate::mosaic4::ALIAS[2].fetch_add(by_alias.len() as u64, Relaxed);
            crate::mosaic4::alias_made_due(&by_alias);
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// `VICTORY_TEX_WATCH` (`crate::texwatch`): makes due, at this very frame, the slots whose uploaded texture's memory was
    /// written since they were looked at clean (a write through any view of its pages, found by the guards and the
    /// journal). The pass then looks at them as at any slot written: the upload compares the whole memory with what the
    /// host copy holds and skips what is the same. Slots tables read are left to their draws. Returns how many it made
    /// due.
    pub(crate) fn texture_slots_watched(&self, frame: u64) -> usize {
        if self.sampler || (crate::texwatch::level() == 0 && !crate::mosaic4::watch_upload_on()) {
            return 0;
        }
        let mut slots = crate::texwatch::poll(frame);
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if slots.is_empty() {
            return 0;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let clock = crate::mosaic4::clock();
        for &slot in &slots {
            // A suspicious source (blank at its upload) told by the watch: counted, and how long it showed the old bytes.
            if let Some(since) = textures.slots.get(&slot).map(|w| w.blank).filter(|&b| b != 0) {
                crate::mosaic4::SUSPECT[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::mosaic4::SUSPECT[2].fetch_add(clock.saturating_sub(since), std::sync::atomic::Ordering::Relaxed);
            }
            textures.changed(slot, frame, frame);
        }
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// `VICTORY_RELOOK_AT_S` (`crate::flat`): makes every slot that holds a placed texture view due from the next frame, as
    /// if the title had written it, so the pass compares the whole memory with what the host copy holds and uploads what
    /// differs. Slots tables read lately are left to their draws, as for any notice. Returns the slots made due.
    pub(crate) fn texture_slots_relook(&self, frame: u64) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.slots_in(0, u64::MAX)
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots
    }

    /// `VICTORY_RELOOK_ROLL` (`crate::flat`): the slots that hold a placed texture view, each with where its texture
    /// starts and the bytes of its span, sorted by slot.
    pub(crate) fn texture_slots_placed(&self) -> Vec<(u32, u64, u64)> {
        if self.sampler {
            return Vec::new();
        }
        self.placed.lock().unwrap_or_else(|e| e.into_inner()).snapshot()
    }

    /// `VICTORY_RELOOK_ROLL`: makes the slots of `batch` (from a snapshot of the placed ones) due from the next frame, as
    /// [`HostHeap::texture_slots_relook`] does for all, but behind the slots the title wrote (`ROLL_WRITE`) and only for a
    /// slot that still holds a placed view of the texture at the snapshot's address (else counted `dead`). Left alone:
    /// slots a table read lately, slots already due (the pass is about to look at those) and slots in the middle of a wait
    /// for their memory (`waiting`). Each slot made due comes back with the path that should have had it if its memory
    /// differs: 0 write watch armed and the follow still on, 1 armed and the follow ended, 2 not armed and followed, 3
    /// neither.
    pub(crate) fn texture_slots_roll(&self, batch: &[(u32, u64, u64)], frame: u64) -> crate::flat::Made {
        let mut out = crate::flat::Made::default();
        if self.sampler {
            return out;
        }
        let alive: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let (alive, dead) = crate::flat::alive_of(batch, |slot, start| placed.by_slot.get(&slot) == Some(&start));
            out.dead = dead;
            alive
        };
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for slot in alive {
            if self.tabled_lately(slot, frame) {
                continue;
            }
            if let Some(w) = textures.slots.get(&slot) {
                if w.due <= frame + 1 {
                    continue;
                }
                if (w.looks > 0 || w.mapped > 0) && w.checked.2 == 0 {
                    out.waiting += 1;
                    continue;
                }
            }
            let followed = textures.checked(slot).is_some();
            let class = u8::from(!followed) + 2 * u8::from(!crate::texwatch::armed(slot));
            textures.changed_with(slot, frame, frame + 1, true);
            out.made.push((slot, class));
        }
        out
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    ///
    /// `VICTORY_BAKE_WAKE` (`crate::bakewake`): the list holds the ranges of every fill notice after its bytes
    /// ([`bake_noted`]), not only those of `VICTORY_STREAM_NOTICE=0`; the slot a notice already made due for the next
    /// frame (the notices' own pass, `texture_slots_remapped`, takes the ranges from the next list and makes them due
    /// at `frame + 1`) is made due now, and one that is due already is told apart and not touched here; the pass runs
    /// this first, before that look resets the slots' state. (The notices' look that follows calls `changed` for the
    /// slots of the same notice again, as it always did: a slot due already stays due, `changed` keeps the earlier due,
    /// and the state it resets is what that look has always reset.) The slots made due NOW are named, to say whether the
    /// pass found their copy changed, once they are compared. `bake`: this is the pass ahead of a bake.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64, bake: bool) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let wake = crate::bakewake::wake_on();
        if wake {
            // (A write of `VICTORY_STREAM_NOTICE=0`'s path is kept for the list too, as before.)
            self.texture_slots_page_written(frame);
        }
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if wake {
            crate::bakewake::WAKE[if bake { crate::bakewake::WAKES_BAKE } else { crate::bakewake::WAKES_OTHER }]
                .fetch_add(1, Relaxed);
            crate::bakewake::WAKE[crate::bakewake::RANGES].fetch_add(ranges.len() as u64, Relaxed);
        }
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        let held = slots.len();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let tabled = held - slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before (out of the queue, or in it after an upload), and with the switch also the slot a notice made due
        // for the next frame (it kept nothing of what it held: `changed` reset it), and one that is due already.
        slots.retain(|slot| {
            textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0 || (wake && w.due <= frame + 1))
        });
        let mut woken = Vec::new();
        let mut already = 0u64;
        let mut made = 0usize;
        for &slot in &slots {
            if wake {
                if textures.slots.get(&slot).is_some_and(|w| w.due <= frame) {
                    // Due and walked at the front with or without the wake-up: told apart, not named (it says nothing of it).
                    already += 1;
                    continue;
                }
                woken.push(slot);
            }
            textures.changed(slot, frame, frame);
            made += 1;
        }
        if wake {
            drop(textures);
            let w = &crate::bakewake::WAKE;
            w[crate::bakewake::HELD].fetch_add(held as u64, Relaxed);
            w[crate::bakewake::TABLED].fetch_add(tabled as u64, Relaxed);
            w[crate::bakewake::REFRESHED].fetch_add(made as u64, Relaxed);
            w[crate::bakewake::ALREADY].fetch_add(already, Relaxed);
            crate::bakewake::woken_begin(&woken);
        }
        made + already as usize
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index, super::cost::Site::MadeFrom);
        self.made.get(index) == Some(key) && self.holds(index)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                crate::tiles::set_hot_want(0);
                return 0;
            }
            // TILE1: the cap on tile mappings is looked at again here (a scene that makes no mapping makes no other look), and just after it
            // let go a pass asks again for the budget of one window, not for all that waited.
            crate::tilecap::tick();
            let (pass_count, pass_bytes) = match crate::tilecap::ramp() {
                Some((count, bytes)) => (count.min(Self::WAITING_A_PASS), bytes.min(crate::priority::UPGRADE_PASS_BYTES)),
                None => (Self::WAITING_A_PASS, crate::priority::UPGRADE_PASS_BYTES),
            };
            // By priority ([`crate::priority`]): the textures draws read
            // through a table lately first, the largest shortfall first;
            // what hot textures lack is what the reclaim works toward. A
            // hot texture may be asked again when the card takes larger
            // levels for it than for everyone.
            let priority = crate::priority::enabled();
            // ROOM2 (`crate::roomprio`): the textures on screen are asked for first, and what they lack is what the
            // reclaim works toward, whether or not a draw reads them through a table.
            let room_prio = crate::roomprio::acting();
            let (mut hot_want, mut gone) = (0u64, Vec::new());
            let mut eligible: Vec<crate::priority::Waiting> = Vec::new();
            for (&start, (since, cap, texture)) in waiting.iter() {
                let (heat, deficit, onscreen, room_for_it) = if priority {
                    let Some(texture) = texture.upgrade() else {
                        gone.push(start);
                        continue;
                    };
                    match texture.tiled.as_ref() {
                        Some(tiled) => {
                            let onscreen = room_prio && tiled.onscreen(crate::roomprio::onscreen_ms());
                            let room_for_it =
                                onscreen && tiled.denied().1.is_some_and(crate::resource::may_grant_onscreen);
                            (tiled.heat(), tiled.deficit(), onscreen, room_for_it)
                        }
                        None => (crate::priority::Heat::Unknown, 0, false, false),
                    }
                } else {
                    (crate::priority::Heat::Unknown, 0, false, false)
                };
                if heat == crate::priority::Heat::Hot || onscreen {
                    hot_want += deficit;
                }
                let may = crate::resource::may_retry(*cap)
                    || (heat == crate::priority::Heat::Hot && crate::resource::may_retry_hot(*cap))
                    || room_for_it;
                if crate::host::long_ago(*since, 1000, 2) && may {
                    eligible.push(crate::priority::Waiting { id: start, heat, deficit, onscreen });
                }
            }
            for start in gone {
                waiting.remove(&start);
            }
            crate::tiles::set_hot_want(hot_want);
            let taken = if priority {
                crate::priority::upgrade_order(&mut eligible);
                crate::priority::upgrade_batch(&eligible, pass_count, pass_bytes)
            } else {
                eligible.len().min(pass_count)
            };
            let starts: Vec<u64> = eligible[..taken].iter().map(|w| w.id).collect();
            for start in &starts {
                waiting.remove(start);
            }
            let again = eligible[..taken].iter().filter(|w| w.onscreen).count() as u64;
            if again > 0 {
                crate::roomprio::STATS[crate::roomprio::ASKED_AGAIN].fetch_add(again, std::sync::atomic::Ordering::Relaxed);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot, super::cost::Site::Remade);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index, super::cost::Site::Gone);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index, super::cost::Site::ShowLater);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let late = Some(crate::frame::current());
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(crate::host::relax::Kind::SlotFlip, move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
            pending.drain(..).partition(|p| p.flip.heap == own);
        *pending = rest;
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let aside = slot_aside();
        let (i, generation) = (key as u32, (key >> 32) as u32);
        let mut pending = Warm::Skipped;
        if aside && let Some(view) = view_at(i, generation) {
            pending = warm(&view, true, &|| super::entry_is_current(i, generation));
        }
        let _nowait = (pending == Warm::Pending).then(crate::resource::no_residency_wait);
        let (published, stale) = {
            let _made = self.made.lock_as(index, super::cost::Site::Publish, aside);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(i, generation) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.put(index);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.keep(index, kept);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        let mut flipped = 0;
        let mut late_flipped = 0;
        let aside = slot_aside();
        for f in ready {
            // With `VICTORY_SLOT_ASIDE` what the slot's state does not decide is looked at before its lock is taken: the
            // view, whether its memory is there (a walk of the pages for a texture shown late), and the texture made ahead.
            // (Not for a flip the lock would skip: the slot shows the record already, or is null and was not shown late.)
            let ahead = (aside
                && self.made.get(f.index).is_some_and(|shown| shown != f.key && (shown != 0 || f.late.is_some())))
            .then(|| flip_ahead(&f));
            let _nowait = ahead.as_ref().is_some_and(|a| a.pending).then(crate::resource::no_residency_wait);
            let _made = self.made.lock_as(f.index, super::cost::Site::Flip, aside);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = flip_view(&f, ahead.as_ref());
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let gone = match &ahead {
                    Some(ahead) => ahead.gone,
                    None => {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                        crate::texture::mapped_bytes(address as *const u8, len as usize) == 0
                    }
                };
                if gone {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot, super::cost::Site::Mirror);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let queues = texture && !read_now;
        // A slot that is to leave the queue and is not in it (a constant buffer, a buffer: most of the title's writes)
        // needs no lock of the queue, which the pass over the due slots holds for as long as it walks them.
        if !queues && super::lean() && !self.queued.test(index) {
            super::cost::count(super::cost::Stage::Lean);
            return;
        }
        let mut textures = super::cost::textures_lock(&self.textures);
        if queues {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove_noted(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all(|slot| slot % parts == part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        let _notes = super::cost::stage(super::cost::Stage::Notes);
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (A slot that is no placed texture's and was none: the spans have nothing to forget, and the lock is not asked.)
        let stale = if placed_view.is_none() && super::lean() && !self.spanned.test(index) {
            super::cost::count(super::cost::Stage::Lean);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            if placed_view.is_some() {
                self.spanned.put(index);
            }
            let mut placed = super::cost::lock(&*self.placed, super::cost::Stage::PlacedWait);
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(slot, _) in &stale {
                textures.remove(slot);
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        self.write_view_address(index, view);
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table.
    #[inline]
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Slot `to` is written with a descriptor: it has no window from now on (one that is written for it
    /// comes after).
    #[inline]
    fn window_clear(&self, to: u32) {
        if let Some((_, _, data)) = &self.windows
            && to < victory_shader::emit::SLOT_WINDOWS_COUNT
            && (self.raw == 0 || to < self.raw)
        {
            // SAFETY: inside the mapping; a shader reads the number while it is written (a single aligned
            // dword: the one it had, or none).
            unsafe { (*data as *mut u32).add(to as usize * 4).write_volatile(0) };
        }
    }

    /// The GPU address of the table of windows by title slot.
    pub(crate) fn windows_gpu(&self) -> Option<u64> {
        self.windows.as_ref().map(|w| w.1)
    }

    /// The table of windows, for the list that binds it to keep.
    pub(crate) fn windows_buffer(&self) -> Option<&ID3D12Resource> {
        self.windows.as_ref().map(|w| &w.0)
    }

    /// The first slot of the run of the copies' raw views (`USER_WINDOW_BASE`); 0 before there is one (no
    /// window names a copy then).
    pub(crate) fn window_base(&self) -> u32 {
        match self.window_run.load(std::sync::atomic::Ordering::Acquire) {
            u32::MAX => 0,
            first => first,
        }
    }

    /// The number of `shadow` among the copies that have a raw view in this heap for windows, made now if it
    /// has none; 0 if no number is left (or another heap has the copies).
    fn window_number(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> u32 {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let number = shadow.copy_number();
        if number != 0 {
            return number;
        }
        // One heap numbers the copies (a copy's number is its own, not a heap's).
        static HEAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let me = std::ptr::from_ref(self) as usize;
        if HEAP.compare_exchange(0, me, AcqRel, Acquire).is_err_and(|other| other != me) {
            return 0;
        }
        let mut copies = self.window_copies.lock().unwrap_or_else(|e| e.into_inner());
        let number = shadow.copy_number();
        if number != 0 {
            return number;
        }
        if copies.len() >= victory_shader::emit::WINDOW_COPIES as usize {
            return 0;
        }
        let mut run = self.window_run.load(Acquire);
        if run == u32::MAX {
            let Some(first) = self.dynamic(victory_shader::emit::WINDOW_COPIES + 1) else {
                return 0;
            };
            self.window_run.store(first, Release);
            run = first;
        }
        let number = copies.len() as u32 + 1;
        // The raw view of the whole copy, for good: reads past its end return zeros.
        self.raw_at(run + number, &shadow.buffer, 0, shadow.width());
        copies.push(shadow.clone());
        shadow.set_copy_number(number);
        if number % 512 == 0 {
            tracing::info!(number, "windows: host copies held for good, with their raw views in the view heap");
        }
        number
    }

    /// Whether the window `noted` can be written for title slot `index`: the slot has an entry, the range fits, and the
    /// copy has a number (made now if it has none). A slot whose view is not made for want of this shows nothing right.
    pub(crate) fn window_ok(&self, index: u32, noted: &super::window::Noted) -> bool {
        let (shadow, start, end) = noted;
        self.windows.is_some()
            && index < victory_shader::emit::SLOT_WINDOWS_COUNT
            && (self.raw == 0 || index < self.raw)
            && start < end
            && *end <= u64::from(u32::MAX)
            && self.window_number(shadow) != 0
    }

    /// Writes the window of title slot `index` for the buffer view that shows bytes `start..end` of the copy
    /// `noted` names ([`super::window::note`]), after the slot's descriptor was written.
    pub(crate) fn write_window(&self, index: u32, noted: Option<super::window::Noted>) {
        let Some((_, _, data)) = &self.windows else {
            return;
        };
        let Some((shadow, start, end)) = noted else {
            return;
        };
        if index >= victory_shader::emit::SLOT_WINDOWS_COUNT || start >= end || end > u64::from(u32::MAX) {
            return;
        }
        let number = self.window_number(&shadow);
        if number == 0 {
            super::window::count(super::window::NO_NUMBER);
            return;
        }
        // SAFETY: inside the mapping; the number last, as `window_clear` writes it first.
        unsafe {
            let at = (*data as *mut u32).add(index as usize * 4);
            at.add(1).write_volatile(start as u32);
            at.add(2).write_volatile((end - start) as u32);
            at.write_volatile(number);
        }
        super::window::count(super::window::WRITTEN);
    }

    /// Writes the title address `view` starts at (0: none) for title slot
    /// `index` into the host's table of view addresses
    /// ([`victory_shader::emit::SLOT_VIEW_ADDRESSES`]), and notes whether
    /// it is an acceleration structure's.
    #[inline]
    fn write_view_address(&self, index: u32, view: Option<&View>) {
        let Some((_, _, data)) = &self.strides else {
            return;
        };
        if index >= victory_shader::emit::SLOT_STRIDES_COUNT {
            return;
        }
        let address = view.and_then(view_address).unwrap_or(0);
        // SAFETY: inside the mapping; as for `write_stride`, shaders read
        // the two dwords while we write (a half-written address is one a
        // shader reads for a slot being written, which it would not use).
        unsafe {
            let at = (*data as *mut u32).add(view_address_dword(index));
            at.write_volatile(address as u32);
            at.add(1).write_volatile((address >> 32) as u32);
        }
        if view.is_some_and(is_structure_view) {
            self.structures.put(index);
        } else {
            self.structures.remove(index);
        }
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        // Pinned title slots ([`HostHeap::pin_tail`]) stay taken.
        // (None pinned, the usual: the lock of the pins is not taken, and nothing is allocated, under this one.)
        let pinned: Vec<usize> = if self.tail_n.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            Vec::new()
        } else {
            self.tail
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .range(self.count + at..self.count + end as u32)
                .map(|(&index, _)| (index - self.count) as usize)
                .collect()
        };
        let taken = &mut guard.1;
        if (at as usize) <= end && end <= taken.len() {
            let given = taken.count(at as usize, end) as u32 - pinned.len() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            taken.fill(at as usize, end, false);
            for slot in pinned {
                taken.set(slot, true);
            }
        }
    }

    /// Makes title slot `index`, at or past `count` (a view the title made by
    /// a call of the API, which no host slot mirrors), a view of the dynamic
    /// slot of that index, which no table is given while it holds: a shader
    /// that picks the view by an index it computes reads it there, not a
    /// table's entry or the null slot. Called again when the record changes;
    /// [`TailPin::Gone`] when it holds no view any more (the slot is given
    /// back), [`TailPin::Busy`] when a table holds the slot now (asked again
    /// with the next [`HostHeap::tail_sync`]), and [`TailPin::Out`] when no
    /// dynamic slot has that index (it lies at or past the null slot), too
    /// many are pinned, or it is switched off.
    pub(crate) fn pin_tail(&self, index: u32, handle: u64) -> TailPin {
        let Some(at) = index.checked_sub(self.count).filter(|&at| !self.sampler && at < self.dynamic && tail_on()) else {
            return TailPin::Out;
        };
        let key = record_key(handle);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let mut tail = self.tail.lock().unwrap_or_else(|e| e.into_inner());
        if key == 0 {
            if tail.remove(&index).is_some() {
                guard.1.set(at as usize, false);
                self.tail_n.store(tail.len(), std::sync::atomic::Ordering::Relaxed);
                debug_assert_eq!(self.tail_n.load(std::sync::atomic::Ordering::Relaxed), tail.len());
                self.free.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
                drop((tail, guard));
                self.make_null(index);
            }
            return TailPin::Gone;
        }
        match tail.get(&index) {
            Some(&made) if made == key => return TailPin::Done,
            Some(_) => {}
            None if tail.len() >= TAIL_MAX => return TailPin::Out,
            None if guard.1.is_taken(at as usize) => return TailPin::Busy,
            None => {
                guard.1.set(at as usize, true);
                self.free.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        tail.insert(index, key);
        self.tail_n.store(tail.len(), std::sync::atomic::Ordering::Relaxed);
        debug_assert_eq!(self.tail_n.load(std::sync::atomic::Ordering::Relaxed), tail.len());
        drop((tail, guard));
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => self.make_at(index, &view),
            None => self.make_null(index),
        }
        TailPin::Done
    }

    /// Looks again at the slots pinned or waiting ([`HostHeap::pin_tail`]):
    /// a record the title changed (as bytes too) is made again, one it
    /// cleared lets go, one that waited for a table's slot is pinned if the
    /// table is done. `start` is the title heap's first record, `step` the
    /// bytes of one. Nothing to do (and nothing taken) while none is pinned
    /// or waiting.
    pub(crate) fn tail_sync(&self, start: u64, step: u64) {
        if self.tail.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.tail_want.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        {
            return;
        }
        let mut todo: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        todo.extend(self.tail.lock().unwrap_or_else(|e| e.into_inner()).keys());
        todo.extend(std::mem::take(&mut *self.tail_want.lock().unwrap_or_else(|e| e.into_inner())));
        for index in todo {
            if self.pin_tail(index, start + u64::from(index) * step) == TailPin::Busy {
                self.tail_want.lock().unwrap_or_else(|e| e.into_inner()).push(index);
            }
        }
    }

    /// How many title slots past `count` are pinned.
    pub(crate) fn tail_pinned(&self) -> usize {
        self.tail.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// What the title does with this heap, counted.
    pub(crate) fn usage(&self) -> &super::usage::Usage {
        &self.usage
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        super::window::clear();
        let kept = make_twinned(view, self.at(index), self.twin(index));
        if kept.is_none() {
            null_for(view, self.at(index));
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        self.write_stride(index, if kept.is_some() { view_stride_word(view) } else { 0 });
        let window = kept.is_some().then(super::window::take).flatten();
        self.keep(index, kept.flatten());
        self.write_window(index, window);
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32, only: bool) -> Option<Listed> {
        let _time = crate::opcost::time(crate::opcost::Op::MakeListed);
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if views.recording != recording {
                views.begin(recording);
            }
            let twins = self.twins.get(index as usize).is_some();
            // Wanted as a window only, where the view is a buffer's with one the host can write for this slot: no view
            // is made, no descriptor copied. Otherwise the view is made as always (a slot left unmade would show
            // whatever it showed before).
            if only && self.windows.is_some() && !views.no_only.contains(&words) {
                if !views.only.contains_key(&words) {
                    match views.make_only(words) {
                        Some(view) => {
                            views.only.insert(words, view);
                        }
                        None => {
                            views.no_only.insert(words);
                        }
                    }
                }
                if let Some(view) = views.only.get(&words)
                    && view.made.window.as_ref().is_some_and(|w| self.window_ok(index, w))
                {
                    let listed = self.listed_from(index, view, twins, views.step);
                    super::window::count(super::window::SKIPPED);
                    return Some(listed);
                }
                super::window::count(super::window::FELL_BACK);
            }
            if let Some(view) = views.made.get(&words) {
                views.counts[0] += 1;
                return Some(self.listed_from(index, view, twins, views.step));
            }
            let view = views.make(words)?;
            let listed = self.listed_from(index, &view, twins, views.step);
            views.made.insert(words, view);
            Some(listed)
        })
    }

    /// Slot `index` made as the view `view` is, by copying its descriptor
    /// (from the thread's heap that begins at `start`, `step` bytes a slot).
    fn listed_from(&self, index: u32, view: &ListView, twins: bool, step: usize) -> Listed {
        let made = &*view.made;
        if made.at == u32::MAX {
            // A window only: the slot keeps the descriptor it has.
            self.write_stride(index, made.stride_word);
            self.write_window(index, made.window.clone());
            return view.listed;
        }
        let slot = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: made.src + i as usize * step };
        self.copy_from(index, slot(made.at));
        if made.twin && twins {
            self.copy_from(self.raw + index, slot(made.at + 1));
            self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.clear_twin(index);
        }
        self.write_stride(index, made.stride_word);
        self.keep_ref(index, &made.kept);
        if made.window.is_some() {
            self.write_window(index, made.window.clone());
        }
        view.listed
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        self.window_clear(to);
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(host) = host() else { return };
        if COPIES.with(|c| {
            let mut c = c.borrow_mut();
            c.0 .then(|| c.1.push((self.cpu(to), from))).is_some()
        }) {
            return;
        }
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.at(index));
            self.put(index);
            self.write_stride(index, 0);
        }
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        use windows::core::Interface;
        let _time = crate::opcost::time(crate::opcost::Op::Keep);
        if let Some(shown) = &self.showing {
            return Self::show(shown, index, resource.as_ref());
        }
        let slot = if resource.is_some() { self.kept.get(index as usize) } else { self.kept.peek(index as usize) };
        let Some(slot) = slot else {
            return;
        };
        let raw = resource.as_ref().map_or(0, |r| r.as_raw() as usize);
        if self.shows_already(index, raw) {
            return;
        }
        let old = {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            // The same again: nothing to retire.
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            self.shown(index, raw);
            std::mem::replace(&mut *slot, resource)
        };
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            super::cost::retire_later(old);
        }
    }

    /// [`HostHeap::keep`] of a resource somebody else holds: it is taken a
    /// hold of (a count the runtime keeps for all threads at once, on a line
    /// of memory they fight over) only if the slot shows another.
    fn keep_ref(&self, index: u32, resource: &Kept) {
        use windows::core::Interface;
        let _time = crate::opcost::time(crate::opcost::Op::Keep);
        if let Some(shown) = &self.showing {
            return Self::show(shown, index, resource.as_ref());
        }
        let slot = if resource.is_some() { self.kept.get(index as usize) } else { self.kept.peek(index as usize) };
        let Some(slot) = slot else {
            return;
        };
        let raw = resource.as_ref().map_or(0, |r| r.as_raw() as usize);
        if self.shows_already(index, raw) {
            return;
        }
        let old = {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            self.shown(index, raw);
            std::mem::replace(&mut *slot, resource.clone())
        };
        if let Some(old) = old {
            super::cost::retire_later(old);
        }
    }

    /// [`HostHeap::keep`] with `VICTORY_LIST_LIFETIMES`: the slot's word is the address of `resource` (or 0), and the
    /// process holds the resource for as long as any slot shows it.
    fn show(shown: &super::lifetimes::Shown, index: u32, resource: Option<&ID3D12Resource>) {
        use windows::core::Interface;
        match resource {
            Some(resource) => super::lifetimes::registry().show(shown, index as usize, resource.as_raw() as usize, resource),
            None => shown.clear(index as usize),
        }
    }

    /// [`HostHeap::keep`] of a buffer the caller holds (no reference of it is made for the slot with
    /// `VICTORY_LIST_LIFETIMES`, which is all the difference).
    fn keep_borrowed(&self, index: u32, resource: &ID3D12Resource) {
        match &self.showing {
            Some(shown) => {
                let _time = crate::opcost::time(crate::opcost::Op::Keep);
                Self::show(shown, index, Some(resource));
            }
            None => self.keep(index, Some(resource.clone())),
        }
    }

    /// Whether slot `index` holds the resource at `raw` (0: none), as the last change under its lock left it: a
    /// slot that is changed at the same time by another thread ends up as one of the two writes made it, as with
    /// the lock. Always false without `VICTORY_KEEP_FAST=1`.
    #[inline]
    fn shows_already(&self, index: u32, raw: usize) -> bool {
        keep_fast() && self.kept_raw.get(index as usize).is_some_and(|r| r.load(std::sync::atomic::Ordering::Relaxed) == raw)
    }

    /// Slot `index` holds the resource at `raw` from now on (under its lock).
    #[inline]
    fn shown(&self, index: u32, raw: usize) {
        if let Some(r) = self.kept_raw.get(index as usize) {
            r.store(raw, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether slot `index` views a host resource.
    fn holds(&self, index: u32) -> bool {
        match &self.showing {
            Some(shown) => shown.raw(index as usize) != 0,
            None => self.kept_in(index).is_some(),
        }
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        if let Some(shown) = &self.showing {
            let raw = shown.raw(index as usize);
            return if raw == 0 { None } else { super::lifetimes::registry().pinned(raw) };
        }
        self.kept.peek(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep_borrowed(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep_borrowed(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// The region of the immediate samplers' descriptions of a sampler heap
    /// (`pipeline::sampler_table`) with the first `len` descriptions of the
    /// registry written: the GPU handle of its first slot and the size of a
    /// slot. None for a heap without the region (or a view heap).
    pub(crate) fn sampler_table(&self, len: u32) -> Option<(u64, u64)> {
        let (base, room) = self.region;
        if !self.sampler || room == 0 || len > room {
            return None;
        }
        let mut written = self.region_written.lock().unwrap_or_else(|e| e.into_inner());
        if *written < len {
            let host = host()?;
            let start = self.cpu + base as usize * self.step as usize;
            if !crate::pipeline::sampler_table::write(&host.device, start, self.step as usize, *written, len) {
                return None;
            }
            *written = len;
        }
        Some((self.gpu_handle(base).ptr, u64::from(self.step)))
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        self.constant_view(index, buffer, None, gpu, size);
    }

    /// [`HostHeap::constant_at`] for a buffer that the caller holds as `held`
    /// (`Some(buffer.clone())`) for all the slots it makes: a slot that already
    /// shows it takes no further hold of it, and the others take one when they
    /// show it, as `constant_at` makes them.
    pub(crate) fn constant_at_held(&self, index: u32, buffer: &ID3D12Resource, held: &Kept, gpu: u64, size: u32) {
        self.constant_view(index, buffer, Some(held), gpu, size);
    }

    fn constant_view(&self, index: u32, buffer: &ID3D12Resource, held: Option<&Kept>, gpu: u64, size: u32) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| desc.SizeInBytes > 0);
        if let Some(twin) = twin {
            // SAFETY: a live buffer that holds the range.
            let first = (gpu - unsafe { buffer.GetGPUVirtualAddress() }) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
        }
        self.twin_made(index, twin.is_some());
        self.write_stride(index, 0);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        match held {
            Some(held) => self.keep_ref(index, if holds { held } else { &None }),
            None if holds => self.keep_borrowed(index, buffer),
            None => self.keep(index, None),
        }
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        if which == 0 {
            self.window_clear(to);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Slots taken by [`HostHeap::copied_before`] for `frame` and left
    /// undone: they come first again, due at `frame` as before.
    pub(crate) fn copied_requeue(&self, frame: u64, slots: Vec<u32>) {
        if !slots.is_empty() {
            self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_front((frame.saturating_sub(COPIED_GRACE), slots));
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_in(index, handle, for_draw, slot_aside())
    }

    /// [`HostHeap::mirror`]; `aside` (`VICTORY_SLOT_ASIDE`): what the slot's lock would hold across driver calls is made
    /// before it is taken ([`warm`]: the host copy of a texture, its memory resident, the object of a placed texture), the
    /// resource the slot stops showing is released after it is let go, and a writer that finds, with the lock, that the
    /// title wrote another record at `handle` since it read this one leaves the slot to the newer writer (whose `mirror`
    /// follows its write) instead of making it from the old.
    pub(crate) fn mirror_in(&self, index: u32, handle: u64, for_draw: bool, aside: bool) -> Option<View> {
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if index >= self.count {
            // A view the title made past the host's title slots lives in the
            // dynamic slot of its index, if there is one.
            match self.pin_tail(index, handle) {
                TailPin::Out => {}
                TailPin::Busy => {
                    self.tail_want.lock().unwrap_or_else(|e| e.into_inner()).push(index);
                    return None;
                }
                TailPin::Done | TailPin::Gone => return None,
            }
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far that no slot shows (it lies at or past
            // the null slot, or the pins are full, or `VICTORY_TITLE_TAIL=0`):
            // a view there reads a table's entry or the null slot.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if tag == VIEW_TAG && HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "a view the title made at a slot past the host heap's title slots and its dynamic ones reads a null slot"
                );
            }
            return None;
        }
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            super::cost::count(super::cost::Stage::Quick);
            return Some(view);
        }
        let mut ahead = None;
        let mut warmed = Warm::Skipped;
        if aside && tag == VIEW_TAG && !self.sampler && self.made.get(index) != Some(key) {
            // (Looked at again under the lock; a view this does not make is no loss: the next writer finds it made.)
            ahead = view_at(i, generation);
            #[cfg(test)]
            test_hook(0);
            if let Some(view) = &ahead {
                warmed = warm(view, for_draw, &|| super::entry_is_current(i, generation));
            }
            #[cfg(test)]
            test_hook(1);
        }
        // (Its memory did not become resident in `warm`'s wait: the lock does not wait for it again.)
        let _nowait = (warmed == Warm::Pending).then(crate::resource::no_residency_wait);
        let held = self.made.lock_as(index, super::cost::Site::Mirror, aside);
        let shown = self.made.get(index).unwrap_or(0);
        // The view read before the lock is the lock's only if its entry is the same: the title may have released the
        // resource it names meanwhile (the record's bytes stay, the entry's generation does not), and the pointer in the
        // view is then no longer one to look at.
        let view = match ahead {
            Some(view) if super::entry_is_current(i, generation) => Some(view),
            _ => (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten(),
        };
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if shown != key {
            if aside && !for_draw && record_key(handle) != key {
                // A newer record was written at `handle` since this was read: its writer makes the slot (a stale writer
                // would put the old view over the new one, and nobody would find it). Only for the title's own writes,
                // which are each followed by the mirror of the next (the hook, or the lazy round): a draw makes the slot
                // from the record it read, as it always did, and uses the view it is given.
                super::cost::aside_add(super::cost::Aside::Stale, 1);
                #[cfg(test)]
                STALE_SEEN.with(|n| n.set(n.get() + 1));
                return Some(view);
            }
            if for_draw && self.lazy.test(index) {
                super::lazy::count(super::lazy::DRAW, 1);
            }
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer(index, Some(&view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            // (A slot that was made from no record has no view to look at: generation 0 is no entry's.)
            if later
                && keep_views()
                && (shown != 0 || !super::lean())
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            super::window::clear();
            let made = super::cost::stage(super::cost::Stage::Make);
            let (kept, copied) = if later { (None, false) } else { self.make_slot(&view, key, index) };
            drop(made);
            let null = super::cost::stage(super::cost::Stage::Null);
            if kept.is_none() && !self.sampler {
                null_for(&view, self.at(index));
            }
            if !copied && (kept.is_some() || !self.sampler) {
                self.put(index);
            }
            drop(null);
            self.twin_made(index, kept.is_some() && twinned(&view));
            let window = kept.is_some().then(super::window::take).flatten();
            let keeping = super::cost::stage(super::cost::Stage::Keep);
            self.keep(index, kept.flatten());
            drop(keeping);
            self.write_window(index, window);
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Slot `index` is to be made from `view`, the view of record `key`: as [`make_twinned`] says, and whether the
    /// descriptor is in the slot already. A view of a texture the host has a copy of is taken from the cache of made
    /// descriptors when it has one for this record, this copy and this first level (`VICTORY_DESC_CACHE`,
    /// [`super::cache`]); otherwise it is made as always (into this thread's staging slot, to be put in the slot),
    /// and the staged descriptor is kept in the cache for the next slot the title writes the view into.
    fn make_slot(&self, view: &View, key: u64, index: u32) -> (Option<Kept>, bool) {
        use crate::resource::{first_shown, host_copy};
        let plain = || make_twinned(view, self.at(index), self.twin(index));
        let View::Shader(resource, _) = *view else {
            return (plain(), false);
        };
        if self.sampler || !super::cache::on() {
            return (plain(), false);
        }
        let Some(cache) = super::cache::get() else {
            return (plain(), false);
        };
        let resource = resource as crate::object::This;
        // (Only a texture that has its host copy: a view of a buffer is not made from here, and one without a copy is
        // made as always, which says why it is not made.)
        let Some(copy) = host_copy(resource) else {
            return (plain(), false);
        };
        // (A texture whose memory is on its way is shown to no slot before it is there: `crate::resource::host_resident`.)
        if !crate::resource::host_resident(resource) {
            return (None, false);
        }
        let level = |texture: crate::object::This| if copy.tiled.is_some() { first_shown(texture).unwrap_or(u32::MAX - 1) } else { u32::MAX };
        let first = level(resource);
        let hit = {
            let _time = super::cost::stage(super::cost::Stage::CacheHit);
            cache.take(key, copy.serial, first, |from| self.copy_cached(index, from))
        };
        if hit {
            return (Some(Some(copy.texture.clone())), true);
        }
        super::cost::count(super::cost::Stage::CacheMiss);
        let kept = plain();
        // The staged descriptor, if the view was made into one and the level did not change while it was.
        if kept.is_some()
            && let Some(from) = staged(false, 0)
            && level(resource) == first
        {
            let _time = super::cost::stage(super::cost::Stage::CacheStore);
            cache.put(key, copy.serial, first, from);
        }
        (kept, false)
    }

    /// Slot `to` is written with the descriptor at `from`, a slot of a heap the card does not see: what
    /// [`HostHeap::put`] does for the one this thread made last, for a descriptor made before.
    fn copy_cached(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        self.window_clear(to);
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of the cache's heap (its entry is locked by the caller).
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// The key of the record the title has at `handle` (its view's generation and index) if host slot `index`
    /// is made from it and stays so: what [`HostHeap::mirror`] asks first, without a lock and without the view.
    /// `None` if it is another, or the slot is not made, or the quick answer is switched off
    /// (`VICTORY_QUICK_MIRROR=0`).
    pub(crate) fn mirror_known(&self, index: u32, handle: u64) -> Option<u64> {
        if index >= self.count || !quick_mirror() {
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        (tag == VIEW_TAG
            && key != 0
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key))
        .then_some(key)
    }

    /// A title thread wrote the record at `handle` into title slot `index` by a call of the API with
    /// `VICTORY_BINDLESS_LAZY` on: the slot is left to the next round or pass ([`super::lazy`]) and the thread goes on,
    /// which is whether this takes it. A slot already made from this very record has nothing to make; a sampler's, and
    /// one past the title slots the host mirrors (pinned in a dynamic slot), are the caller's to mirror at once.
    pub(crate) fn lazily(&self, index: u32, handle: u64) -> bool {
        if self.sampler || index >= self.count {
            return false;
        }
        if self.mirror_known(index, handle).is_some() {
            super::lazy::count(super::lazy::KNOWN, 1);
            return true;
        }
        super::lazy::count(super::lazy::MARKED, 1);
        if !self.lazy.mark(index) {
            super::lazy::count(super::lazy::SAME, 1);
        }
        true
    }

    /// The slots left to the rounds since they were last taken ([`HostHeap::lazily`]): made by the caller with
    /// [`HostHeap::mirror`], or given back with [`HostHeap::lazy_put_back`].
    pub(crate) fn lazy_take(&self) -> Vec<u32> {
        self.lazy.take()
    }

    pub(crate) fn lazy_put_back(&self, slots: &[u32]) {
        self.lazy.put_back(slots);
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(desc)) if is_structure_view(view) => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// Whether `view` is a ray-tracing acceleration structure's.
fn is_structure_view(view: &View) -> bool {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    matches!(view, View::Shader(_, Some(desc)) if desc[1] == STRUCTURE)
}

/// The dword of the strides' buffer where the title address of slot `index`
/// starts: after the `SLOT_STRIDES_COUNT` strides, two dwords a slot.
fn view_address_dword(index: u32) -> usize {
    victory_shader::emit::SLOT_STRIDES_COUNT as usize + index as usize * 2
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let Some(mut shadow) = crate::shadow::find(address, len) else {
        crate::geom::view_missing();
        return None;
    };
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            crate::geom::view_null();
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::geom::view_null();
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    // Wanted as a window only (`VICTORY_BINDLESS_HOST=2`): the bytes its raw twin would show, noted, and
    // nothing made. A view whose twin would not begin on 16 bytes is made.
    if super::window::only()
        && twin.is_some()
        && let Some((first, count, 0)) = twin_window(desc.Format, first, count, stride, raw, width)
    {
        super::window::note(&shadow, first * 4, (first + u64::from(count)) * 4);
        return Some(None);
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            if by == 0 {
                // The window is the twin's bytes.
                super::window::note(&shadow, first * 4, (first + u64::from(count)) * 4);
            }
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let Some(mut shadow) = crate::shadow::find(address, len) else {
        crate::geom::view_missing();
        return None;
    };
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            crate::geom::view_null();
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::geom::view_null();
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Whether `view` can be cleared with `ClearUnorderedAccessViewUint` or
/// `ClearUnorderedAccessViewFloat`: it must be an unordered access view and
/// not a structured buffer (`StructureByteStride == 0`). A descriptor of
/// another kind is invalid for a clear (the debug layer refuses it, WARP
/// fails on it), and so is a structured buffer view.
pub(crate) fn is_clearable_uav(view: &View) -> bool {
    const BUFFER: u32 = 1;
    let buffer_desc = match view {
        View::Unordered(resource, _, desc) => {
            let resource = *resource as crate::object::This;
            if crate::resource::buffer_bytes(resource).is_some() {
                // A buffer's view says how its elements are laid out: none, no clear.
                let Some(words) = desc else {
                    return false;
                };
                Some(words)
            } else if crate::resource::texture_memory(resource).is_some() {
                if desc.is_some_and(|w| w[1] == D3D12_UAV_DIMENSION_BUFFER.0 as u32) {
                    return false;
                }
                None
            } else {
                return false;
            }
        }
        View::Placed(true, resource, desc) => {
            if resource[0] == BUFFER {
                let Ok(words) = <&[u32; 10]>::try_from(&desc[..10]) else {
                    return false;
                };
                Some(words)
            } else {
                if desc[1] == D3D12_UAV_DIMENSION_BUFFER.0 as u32 {
                    return false;
                }
                None
            }
        }
        _ => return false,
    };
    let Some(words) = buffer_desc else {
        return true;
    };
    let desc = uav_desc(words);
    if desc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
        return false;
    }
    // SAFETY: `ViewDimension` is `D3D12_UAV_DIMENSION_BUFFER`.
    unsafe { desc.Anonymous.Buffer }.StructureByteStride == 0
}

/// Makes the host descriptor for `view` at `at` (in any host view heap):
/// the host resource it views, if it can.
pub(crate) fn make_view(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    make(view, at).flatten()
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let _time = crate::opcost::time(crate::opcost::Op::MakeTwinned);
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                // (As in `make_slot`: no slot shows memory the system has not made resident.)
                if !crate::resource::host_resident(resource) {
                    return None;
                }
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    from_base(desc, copy.base);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin)
                    }
                    _ => None,
                };
            };
            if !crate::resource::host_resident(resource) {
                return None;
            }
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                // (The first 32 at info, the rest at debug: FIRSTBIND1; `VICTORY_LOG_EACH=1` for 33 to 512 too.)
                let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 32 || (n < 512 && crate::eventlog::each()) {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin)
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    let lost = base.saturating_sub(t.MostDetailedMip);
    t.MostDetailedMip = t.MostDetailedMip.saturating_sub(base);
    if t.MipLevels != u32::MAX {
        t.MipLevels = t.MipLevels.saturating_sub(lost).max(1);
    }
    t.ResourceMinLODClamp = (t.ResourceMinLODClamp - base as f32).max(0.0);
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host heap holds what the device takes: no more than the limit
    /// it picked, the title's slots when the device takes that many, else
    /// the room left past the dynamic slots; and a device that refuses more
    /// than 1,000,000 views (NVIDIA, tier 3 too) gets a heap that size, with
    /// the null slot last.
    #[test]
    fn view_heap_follows_what_the_device_takes() {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: count,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            };
            made.is_ok()
        };
        let title = 1_245_184u32;
        let Some(heap) = HostHeap::new(false, title) else { return };
        let null = victory_shader::emit::view_heap_limit();
        let size = if heap.raw == 0 { null + 1 } else { 2 * heap.raw };
        assert!(fits(size), "the heap the host made is one the device takes");
        // Views past the heap are the null slot's, never past the device's.
        assert!(heap.count + heap.dynamic <= null, "title and dynamic slots lie before the null slot");
        if fits(title + DYNAMIC) {
            // A device that takes the title's heap shows all of it.
            assert_eq!(heap.count, title);
        } else {
            assert!(null < title + DYNAMIC);
            assert!(!fits(PORTABLE_VIEWS + SEARCH_STEP) || victory_shader::emit::view_heap_limit() > PORTABLE_VIEWS);
            assert_eq!(heap.count + heap.dynamic, null);
            assert!(heap.count < title);
            if null == PORTABLE_VIEWS - 1 && !crate::switch::on("VICTORY_DYNAMIC_SLOTS") {
                // Slot 741,277 is the highest the title wrote past 2^18 dynamic slots.
                assert_eq!(heap.dynamic, CAPPED_DYNAMIC);
                assert!(heap.count >= 745_000);
            }
        }
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// 2D textures and arrays have a neutral stand-in, others a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |dimension| View::Shader(0, Some([98, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            assert!(neutral_for(&view(4), at).is_some());
            assert!(neutral_for(&view(5), at).is_some());
            assert!(neutral_for(&view(9), at).is_none());
            assert!(neutral_for(&view(8), at).is_none());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// `VICTORY_RELOOK_AT_S`: every slot that holds a placed view is found by the whole address range, a texture seen
    /// by two slots gives both, and a slot that left (`forget`) is not there.
    #[test]
    fn the_whole_address_range_names_every_placed_slot() {
        let mut spans = Spans::default();
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.note(3, 0x9_0000, 0x9_0000 + 0x1_0000, true);
        spans.note(4, 0x4000_0000_0000, 0x4000_0000_0000 + 0x1_0000, true);
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        all.dedup();
        assert_eq!(all, [1, 2, 3, 4]);
        spans.forget(3);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [1, 2, 4]);
    }

    /// The forced look makes a slot due by `changed`, which drops what the queue knew of its upload (the fingerprint of
    /// the last look), so the pass takes the whole-memory comparison and not the 48 KiB shortcut; a blank mark stays.
    #[test]
    fn a_slot_made_due_for_the_forced_look_loses_its_look_but_keeps_its_blank_mark() {
        let mut q = TextureQueue::default();
        q.written(8, 3, 0, false);
        let write = q.due(u64::MAX, 10)[0].1;
        q.set_blank(8, write, 5_000);
        q.recheck(8, write, 99, (0x1000, 0x10000), 0xabcd, 2, 3);
        assert!(q.checked(8).is_some());
        assert!(!q.due(10, 10).iter().any(|d| d.0 == 8), "its next look is far off");
        q.changed(8, 10, 11);
        assert!(q.checked(8).is_none(), "no fingerprint to compare by the windows any more");
        assert!(q.due(11, 10).iter().any(|d| d.0 == 8), "due from the next frame");
        assert_eq!(q.slots.get(&8).map(|w| w.blank), Some(5_000));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// The table of view addresses by title slot holds a buffer view's
    /// start and an acceleration structure's location (words 4 and 5 of
    /// its description), nothing for the rest; the slots of structures are
    /// the ones a shader that picks views from the heap has made ready.
    #[test]
    fn view_addresses_are_kept_by_title_slot() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.strides else {
            panic!("view heap should allocate its table of addresses");
        };
        let at = |slot: u32| {
            // SAFETY: inside the mapping of `heap.strides`.
            unsafe {
                let words = (data as *const u32).add(view_address_dword(slot));
                u64::from(words.read_volatile()) | u64::from(words.add(1).read_volatile()) << 32
            }
        };
        // Words as the title wrote them: format 0, dimension 11 (a
        // structure), the location 0xd_5f1c_0000.
        let mut words = [0u32; 10];
        (words[1], words[4], words[5]) = (11, 0x5f1c_0000, 0xd);
        let structure = View::Shader(0, Some(words));
        // A placed buffer view: dimension 1, its memory at 0x1_2345_6700
        // (description dwords 10 and 11).
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut desc = [0u32; 16];
        (desc[1], desc[6], desc[10], desc[11]) = (1, 64, 0x2345_6700, 1);
        let buffer = View::Placed(false, resource, desc);
        heap.write_view_address(1, Some(&structure));
        heap.write_view_address(2, Some(&buffer));
        assert_eq!(
            (at(0), at(1), at(2)),
            (0, 0x0000_000d_5f1c_0000, 0x1_2345_6700)
        );
        assert_eq!(heap.structure_addresses(), [0x0000_000d_5f1c_0000]);
        // Written over, the slot is a buffer's: no structure is left.
        heap.write_view_address(1, Some(&buffer));
        assert_eq!(at(1), 0x1_2345_6700);
        assert!(heap.structure_addresses().is_empty());
        heap.write_view_address(1, None);
        assert_eq!(at(1), 0);
        // Past the table: nothing is written.
        heap.write_view_address(victory_shader::emit::SLOT_STRIDES_COUNT, Some(&structure));
        assert!(heap.structure_addresses().is_empty());
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// Slots made with the buffer held once by the caller (`VICTORY_LEAN_STEPS`)
    /// show it as slots made by `constant_at` do, whether they showed it before
    /// or not, and the device stays.
    #[test]
    fn slots_made_with_one_hold_show_the_buffer() {
        use windows::core::Interface;
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let Some((buffer, _)) = host.upload_buffer(1 << 20) else {
            return;
        };
        // SAFETY: a live upload buffer.
        let at = unsafe { buffer.GetGPUVirtualAddress() };
        heap.constant_at(1, &buffer, at, 480);
        let held = Some(buffer.clone());
        heap.constant_at_held(2, &buffer, &held, at + 512, 480);
        // Again: the slot shows it already.
        heap.constant_at_held(2, &buffer, &held, at + 1024, 480);
        heap.constant_at_held(1, &buffer, &held, at + 1024, 480);
        for index in [1, 2] {
            assert_eq!(heap.kept_in(index).map(|b| b.as_raw()), Some(buffer.as_raw()), "slot {index}");
        }
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        assert_eq!(slot, beside, "copied as it was made");
        heap.null_raw_at(index);
        assert_ne!(bytes(heap.cpu(index)), slot, "another view since");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4));
        assert!(!off_elements(0, 0, true, 4));
        assert!(!off_elements(48, 0, true, 4));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0));
        assert!(!off_elements(32, 456, false, 0));
        assert!(off_elements(100, 456, false, 0));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12));
        assert!(!off_elements(48, 0, false, 12));
        assert!(!off_elements(12, 0, false, 4));
        assert!(off_elements(12, 0, false, 8));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let first = (memory.as_ptr() as u64).next_multiple_of(4096);
        // A view 8 bytes in is off 456-byte elements unless its place in the
        // copy it lies in is a multiple of 456 (then it is at one, and its
        // buffer's copy serves, rightly): where the heap is decides, for one
        // address of 57. Start where it is not, with the view's range and the
        // page after it in one copy.
        let start = (0..14)
            .map(|page| first + page * 4096)
            .find(|&at| {
                let copy = crate::shadow::find(at + 8, 4 * 456);
                copy.as_ref().is_some_and(|c| c.offset(at + 8) % 456 != 0)
                    && copy.zip(crate::shadow::find(at, 4096)).is_some_and(|(a, b)| std::sync::Arc::ptr_eq(&a, &b))
            })
            .expect("a page of the heap off 456-byte elements");
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// A walk of the queue made in pieces of any size finds what the walk under one hold finds, and counts the same
    /// census (`VICTORY_TEXQ_CHUNK`).
    #[test]
    fn a_walk_of_the_texture_queue_in_pieces_finds_what_the_whole_walk_finds() {
        let mut q = TextureQueue::default();
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for i in 0..700u32 {
            let slot = (next() % 5000) as u32 + i % 3;
            q.written(slot, next() % 40, next() % 50, false);
            if i % 5 == 0 {
                q.later(slot, q.writes, 3, 8);
            }
            if i % 7 == 0 {
                q.partly(slot, q.writes, 20, 1 + next() % 100);
            }
        }
        let whole = q.due_timed(30, 0, 400, 0);
        for chunk in [1usize, 2, 7, 64, 256, 699, 700, 701, 100_000] {
            let mut found = Scan::default();
            let (mut after, mut pieces) = (None, 0);
            loop {
                pieces += 1;
                match q.scan(after, chunk, 30, 0, true, &mut found) {
                    Some(n) => after = Some(n),
                    None => break,
                }
            }
            assert!(pieces >= q.slots.len().div_ceil(chunk), "chunk {chunk}: {pieces} pieces");
            assert_eq!(found.census, q.census(30), "chunk {chunk}");
            assert_eq!(TextureQueue::finish(found, 400, 0, 0), whole, "chunk {chunk}");
        }
        // Counting only: nothing collected, the same census.
        let mut found = Scan::default();
        assert_eq!(q.scan(None, usize::MAX, 30, 0, false, &mut found), None);
        assert_eq!(found.census, q.census(30));
        assert!(found.again.is_empty() && found.fresh.is_empty());
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    /// `VICTORY_RELOOK_ROLL`: the slots the roll made due are served after every slot the title wrote, and a notice for one
    /// puts it back among the others.
    #[test]
    fn the_slots_of_the_roll_are_served_behind_the_title_writes() {
        let mut q = TextureQueue::default();
        q.written(10, 1, 0, false);
        q.changed_with(20, 2, 2, true);
        q.written(11, 3, 0, false);
        q.changed_with(21, 4, 4, true);
        q.written(12, 5, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // The title's slots newest / oldest in turns, then the roll's, the earlier one first.
        assert_eq!(order, [12, 10, 11, 20, 21]);
        assert_eq!(q.due(9, 4).len(), 4);
        // The title writes slot 20: an ordinary write now.
        q.written(20, 6, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        assert_eq!(order, [20, 10, 12, 11, 21]);
        // The write numbers of the roll stay unique.
        let w = |q: &TextureQueue, i: u32| q.slots[&i].write;
        assert_ne!(w(&q, 21) & ROLL_WRITE, 0);
        assert_eq!(w(&q, 20) & ROLL_WRITE, 0);
    }

    #[test]
    fn the_snapshot_of_the_placed_slots_names_start_and_bytes_by_slot() {
        let mut spans = Spans::default();
        spans.note(7, 0x10000, 0x30000, true);
        spans.note(3, 0x40000, 0x44000, true);
        spans.note(9, 0x10000, 0x30000, false);
        assert_eq!(spans.snapshot(), [(3, 0x40000, 0x4000), (7, 0x10000, 0x20000), (9, 0x10000, 0x20000)]);
        spans.forget(7);
        assert_eq!(spans.snapshot().len(), 2);
    }

    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// A slot the watch found written (`VICTORY_TEX_WATCH`) is due in the very pass that found it, whether it left the
    /// queue after its last look, or waits for one: the look's fingerprint is not asked of it (a write in a part the
    /// fingerprint does not read is the point), and its upload decides.
    #[test]
    fn a_slot_found_written_by_the_watch_is_due_at_once_and_has_no_look_to_pass() {
        let mut q = TextureQueue::default();
        // Uploaded whole and waiting for a look in 40 frames.
        q.written(7, 1, 0, false);
        let write = q.due(1, 10)[0].1;
        q.recheck(7, write, 41, (0x1000, 0x2000), 99, 2, 1);
        assert!(q.checked(7).is_some());
        assert!(q.due(10, 10).is_empty(), "not due before its look");
        q.changed(7, 10, 10);
        assert_eq!(q.due(10, 10).iter().map(|d| d.0).collect::<Vec<_>>(), [7], "due in this pass");
        assert!(q.checked(7).is_none(), "no fingerprint look stands in the way of the upload");
        // Out of the queue after its last look: due again all the same.
        let (_, write) = q.due(10, 10)[0];
        q.done(7, write);
        assert!(q.due(11, 10).is_empty());
        q.changed(7, 11, 11);
        assert_eq!(q.due(11, 10).len(), 1);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// The set of slots that may be in the queue of textures (`VICTORY_DESC_LEAN`): a slot the queue holds is always in
    /// it, a slot it let go of through the write that took it out is not, a slot past the set may be.
    #[test]
    fn the_queue_of_textures_names_the_slots_it_may_hold() {
        let bits = std::sync::Arc::new(Slots::new(256));
        let mut queue = TextureQueue { bits: bits.clone(), ..Default::default() };
        assert!(!bits.test(7) && !bits.test(9));
        queue.written(7, 1, 0, false);
        queue.changed(9, 2, 2);
        assert!(bits.test(7) && bits.test(9));
        // A pass takes a slot out: the bit may stay (the slot may be in).
        queue.remove(7);
        assert!(bits.test(7));
        // The write that takes it out clears it.
        queue.remove_noted(7);
        assert!(!bits.test(7) && bits.test(9));
        // Written again: in the set again.
        queue.written(7, 3, 0, false);
        assert!(bits.test(7));
        for slot in queue.slots.keys() {
            assert!(bits.test(*slot));
        }
        // A slot past the set, and a queue made without one, may hold anything.
        assert!(bits.test(10_000));
        assert!(Slots::default().test(0));
    }

    /// With `VICTORY_DESC_LEAN` a write of a view that is no texture's leaves the heap as it would without it, and a
    /// slot that is in neither the queue of textures nor the spans does not ask their locks.
    #[test]
    fn a_buffer_view_is_noted_without_the_locks_of_a_slot_that_is_in_neither() {
        use crate::descriptor::TEST_LEAN;
        use std::sync::atomic::Ordering::Relaxed;
        let Some(first) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let at = 0x7fed_0000_0000u64;
        let texture = |address: u64| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let buffer = View::Constant(0x1_0000_0000, 256);
        // The same writes with the switch off and on: a texture view in slots 1 and 2, then a constant buffer view over
        // slot 1 (it leaves the queue and the spans), one in slot 5 (it was in neither), one in slot 2 again.
        let run = |heap: &HostHeap, lean: bool| {
            TEST_LEAN.store(lean, Relaxed);
            let _ = heap.note_buffer(1, Some(&texture(at)), false);
            let _ = heap.note_buffer(2, Some(&texture(at + 0x100_0000)), false);
            assert!(heap.note_buffer(1, Some(&buffer), false).is_empty());
            assert!(heap.note_buffer(5, Some(&buffer), false).is_empty());
            let due: Vec<u32> = heap.texture_slots_due(u64::MAX, 8).0.into_iter().map(|d| d.0).collect();
            let spans = heap.placed.lock().unwrap_or_else(|e| e.into_inner()).slots_in(0, u64::MAX);
            TEST_LEAN.store(false, Relaxed);
            (due, spans)
        };
        let off = run(&first, false);
        let Some(second) = HostHeap::new(false, 8) else {
            return;
        };
        let on = run(&second, true);
        assert_eq!(off, on);
        assert_eq!(on.0, [2]);
        assert_eq!(on.1, [2]);
        // Slot 1 left both, so the sets say so; slot 2 is in both.
        assert!(!second.queued.test(1) && !second.spanned.test(1));
        assert!(second.queued.test(2) && second.spanned.test(2));
        // With both locks held, a write of a constant buffer view over slots in neither is noted all the same.
        TEST_LEAN.store(true, Relaxed);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let textures = second.textures.lock().unwrap_or_else(|e| e.into_inner());
            let placed = second.placed.lock().unwrap_or_else(|e| e.into_inner());
            scope.spawn(|| {
                let _ = second.note_buffer(5, Some(&buffer), false);
                let _ = tx.send(());
            });
            let done = rx.recv_timeout(std::time::Duration::from_secs(20));
            drop(textures);
            drop(placed);
            TEST_LEAN.store(false, Relaxed);
            assert!(done.is_ok(), "a constant buffer view over a slot in neither set waited for a lock");
        });
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let _one = REMAP_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// `VICTORY_BAKE_WAKE` (`crate::bakewake`): a fill notice after its bytes (`written` and `bake_noted`, as
    /// `crate::watch::wrote_after_bytes` calls them under the default `VICTORY_STREAM_NOTICE`) fills the wake-up's list, which was empty
    /// under that notice; the pass's wake-up makes the slot due now, whether the notices' own look has made it due for the
    /// next frame already (it resets the state) or has not, and the counters say what it found. The mode is forced for
    /// this thread alone (`bakewake::ForceWake`): the tests that run beside it do not see it.
    #[test]
    fn a_fill_notice_wakes_the_slot_of_its_texture_for_the_pass() {
        use crate::bakewake::{ALREADY, CHANGED, ForceWake, HELD, REFRESHED, WAKE, WAKES_BAKE, WAKES_OTHER};
        use std::sync::atomic::Ordering::Relaxed;
        let _one = REMAP_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            // The adapter is WARP on the CI runner (the other tests of this file that need the host run there): a runner
            // that has none fails this test, so that a skipped test is seen and not taken for a passed one.
            assert!(std::env::var_os("GITHUB_ACTIONS").is_none(), "no host GPU on the runner: this test cannot run here");
            return;
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // (The notes the setup made are taken first, so that what follows is the notice of the test alone.)
        let _ = heap.texture_slots_remapped(1);
        let _ = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        let count = |i: usize| WAKE[i].load(Relaxed);
        crate::bakewake::woken_begin(&[]);
        // Off: a notice that nobody tells the wake-up of finds nothing, and the wake-up with the switch off finds nothing.
        {
            let _off = ForceWake::new(0);
            written(at as usize, 0x1000);
            assert_eq!(heap.texture_slots_bake_written(50, true), 0);
            let _ = heap.texture_slots_remapped(50);
            for (slot, write) in heap.texture_slots_due(u64::MAX, 8).0 {
                heap.texture_slot_done(slot, write, None);
            }
        }
        let _on = ForceWake::new(1);
        let (wakes, others, refreshed, held, changed) =
            (count(WAKES_BAKE), count(WAKES_OTHER), count(REFRESHED), count(HELD), count(CHANGED));
        // On, the wake-up first: the slot is due at this very frame, not the next, and it is named for the comparison.
        written(at as usize, 0x1000);
        bake_noted(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_bake_written(60, true), 1);
        assert_eq!(slots(60), [1]);
        assert_eq!((count(WAKES_BAKE) - wakes, count(REFRESHED) - refreshed, count(HELD) - held), (1, 1, 1));
        // (It had an upload and its copy differed: counted as changed. Without a copy it would be a first upload.)
        assert_eq!(crate::bakewake::woken_result(1, true, || true), Some(true));
        assert_eq!(count(CHANGED) - changed, 1);
        // The notices' own look first, as the passes ran before: it made the slot due for the next frame, and reset its
        // state; the wake-up then makes it due now and does not lose it.
        let (_, write) = heap.texture_slots_due(60, 8).0[0];
        heap.texture_slot_done(1, write, None);
        written(at as usize, 0x1000);
        bake_noted(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(70), 1);
        assert_eq!(slots(70), []);
        assert_eq!(slots(71), [1]);
        assert_eq!(heap.texture_slots_bake_written(70, false), 1);
        assert_eq!(slots(70), [1]);
        assert_eq!(count(REFRESHED) - refreshed, 2);
        assert_eq!(count(WAKES_OTHER) - others, 1, "a pass that is not a bake's");
        // A slot already due is told apart and not named; the notices' look right after it (the same notice is in its
        // list) does not push it to the next frame: `changed` keeps the earlier due.
        let (already, refreshed) = (count(ALREADY), count(REFRESHED));
        written(at as usize, 0x1000);
        bake_noted(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_bake_written(70, true), 1);
        assert_eq!((count(ALREADY) - already, count(REFRESHED) - refreshed), (1, 0));
        assert_eq!(crate::bakewake::woken_result(1, true, || true), None, "not named: due with or without the wake-up");
        assert_eq!(heap.texture_slots_remapped(70), 1);
        assert_eq!(slots(70), [1], "still due at this frame");
        // A write elsewhere wakes nothing.
        bake_noted((at + 0x10_0000) as usize, 0x1000);
        assert_eq!(heap.texture_slots_bake_written(70, true), 0);
        crate::bakewake::woken_begin(&[]);
    }

    /// The notes of memory the runtime maps or writes are one list for the whole process: the tests that take them
    /// go one at a time.
    use crate::mosaic4::TEST_LOCK as REMAP_TEST;

    /// MOSAIC4 (`VICTORY_ALIAS_NOTICES`), the proof MOSAIC3 asked for: one pagefile section shown at two addresses, a
    /// placed texture at the second, the runtime's kernel writing through the first. Today the slot at the second is
    /// not made due (the notice is by address); with the switch it is, once, and only for the bytes of its texture.
    #[test]
    fn a_kernel_write_through_one_view_makes_the_texture_slot_at_another_view_due() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
            UnmapViewOfFile,
        };
        const SIZE: usize = 1 << 16;
        let _one = REMAP_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let frames = 10;
        let Some(heap) = HostHeap::new(false, 16) else {
            return; // no host GPU
        };
        // SAFETY: a fresh pagefile section mapped twice, both views known to the guards as views of the same pages;
        // the views are unmapped and the handle closed at the end.
        let (section, one, two) = unsafe {
            let _map = crate::watch::title_memory_remapping();
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert!(one != 0 && two != 0);
            crate::inplace::title_memory_view(one, SIZE, section as usize, 0);
            crate::inplace::title_memory_view(two, SIZE, section as usize, 0);
            (section as usize, one, two)
        };
        let view = |address: u64| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        // The notes of memory are kept only for what lies between the lowest and the highest texture memory of the
        // process: two textures at addresses that no one uses put both views inside.
        assert!(heap.note_buffer(5, Some(&view(0x1000_0000)), false).is_empty());
        assert!(heap.note_buffer(6, Some(&view(0x7ff0_0000_0000)), false).is_empty());
        // The texture of slot 7 is at the second view's address, and uploaded: out of the queue.
        assert!(heap.note_buffer(7, Some(&view(two as u64)), false).is_empty());
        // (The notes the views made are taken first, so that what follows is the writes of the test alone.)
        let _ = heap.texture_slots_remapped(frames - 1);
        for (slot, write) in heap.texture_slots_due(u64::MAX, 8).0 {
            heap.texture_slot_done(slot, write, None);
        }
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());
        let aliased = crate::mosaic4::ALIAS[2].load(std::sync::atomic::Ordering::Relaxed);
        // The switch is forced off (whatever the environment says): the notice is by address, and the slot is not due.
        crate::mosaic4::TEST_FORCE[1].store(2, std::sync::atomic::Ordering::SeqCst);
        let writing = crate::watch::kernel_writing(one + 100, 13);
        drop(writing);
        assert_eq!(heap.texture_slots_remapped(frames), 0, "the notice is by address");
        // The switch is on: the slot at the other address is due from the next frame.
        crate::mosaic4::TEST_FORCE[1].store(1, std::sync::atomic::Ordering::SeqCst);
        let writing = crate::watch::kernel_writing(one + 100, 13);
        drop(writing);
        let made = heap.texture_slots_remapped(frames + 1);
        crate::mosaic4::TEST_FORCE[1].store(0, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(made, 1, "the slot at the alias");
        assert_eq!(heap.texture_slots_due(frames + 1, 8).0, []);
        assert_eq!(heap.texture_slots_due(frames + 2, 8).0.into_iter().map(|d| d.0).collect::<Vec<_>>(), [7]);
        assert!(crate::mosaic4::ALIAS[2].load(std::sync::atomic::Ordering::Relaxed) > aliased);
        // A write to bytes of the page past the texture's own does not make it due, and a write through the
        // texture's own address does so with the switch off.
        let (_, write) = heap.texture_slots_due(frames + 2, 8).0[0];
        heap.texture_slot_done(7, write, None);
        crate::mosaic4::TEST_FORCE[1].store(1, std::sync::atomic::Ordering::SeqCst);
        drop(crate::watch::kernel_writing(one + 8192, 100));
        let far = heap.texture_slots_remapped(frames + 3);
        drop(crate::watch::kernel_writing(two + 16, 100));
        let own = heap.texture_slots_remapped(frames + 4);
        crate::mosaic4::TEST_FORCE[1].store(0, std::sync::atomic::Ordering::SeqCst);
        assert_eq!((far, own), (0, 1));
        for view in [one, two] {
            crate::watch::title_memory_remapped(view, SIZE);
            // SAFETY: a view mapped above.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// MOSAIC4 (`VICTORY_RECHECK_MS`): the looks of one slot with a fake clock. `fill_ms` after the upload the title
    /// fills the memory: the look that finds it is the first one made after that. Returns the moments of the looks
    /// (ms after the upload) up to it, or to the end of the schedule.
    fn looks_of_one_slot(frame_ms: u64, clock_on: bool, fill_ms: u64) -> Vec<u64> {
        let frames = [4u64, 12, 40, 120, 400];
        let start = 1_000u64;
        let mut q = TextureQueue::default();
        q.written(1, 0, 0, false);
        let write = q.due(0, 1)[0].1;
        let ms = if clock_on { crate::mosaic4::gap_ms(0) } else { None };
        q.recheck_by(1, write, crate::mosaic4::due(Some(frames[0]), ms, 0, start), (0x1000, 0x1000), 7, 0, 0);
        let mut seen = Vec::new();
        for frame in 1..1_000_000u64 {
            let clock = start + frame * frame_ms;
            let timed = q.timed(frame, if clock_on { clock } else { 0 }, 512).0;
            let Some((_, write)) = timed.into_iter().chain(q.due(frame, 100)).find(|d| d.0 == 1) else {
                continue;
            };
            seen.push(clock - start);
            if clock - start >= fill_ms {
                break;
            }
            // Clean: the next look, as the pass schedules it (the pass's own function).
            let looks = q.checked(1).unwrap().3;
            let blank = q.checked(1).unwrap().5 != 0;
            let mode = u8::from(clock_on);
            let Some((due, looks)) = crate::mosaic4::next_look(looks, blank, || false, None, Some(120), mode, &frames, frame, clock)
            else {
                break;
            };
            q.recheck_by(1, write, due, (0x1000, 0x1000), 7, looks, 0);
        }
        seen
    }

    /// In the opening cutscene a frame takes 240 ms: a fill 14 s after the upload is found 28 s late by looks counted
    /// in frames (the defect), and about a second late by looks that also count time. At 10 ms a frame the looks that
    /// the frames give are the same ones; at 80 ms (the dayroom) they come no later.
    #[test]
    fn the_looks_have_a_clock_that_matters_only_in_slow_frames() {
        let late = |looks: &[u64], fill: u64| looks.last().unwrap() - fill;
        let before = looks_of_one_slot(240, false, 14_000);
        assert!(late(&before, 14_000) > 25_000, "{before:?}");
        let after = looks_of_one_slot(240, true, 14_000);
        assert!(late(&after, 14_000) < 3_000, "{after:?}");
        // Whenever the fill comes in the first half minute, it is found within the longest gap of the table (ten
        // seconds) and a frame.
        for fill in [3_000, 9_000, 14_000, 25_000, 30_000] {
            let on = looks_of_one_slot(240, true, fill);
            assert!(late(&on, fill) <= 10_240, "fill {fill}: {on:?}");
        }
        // 10 ms a frame: the same five looks, and then the clock's own.
        let (off, on) = (looks_of_one_slot(10, false, u64::MAX), looks_of_one_slot(10, true, u64::MAX));
        assert_eq!(off.len(), 5);
        assert_eq!(on.len(), crate::mosaic4::DEFAULT_TABLE_MS.len());
        assert_eq!(&on[..5], &off[..]);
        // 80 ms: no look is later than the frames give.
        let (off, on) = (looks_of_one_slot(80, false, u64::MAX), looks_of_one_slot(80, true, u64::MAX));
        assert!(on.iter().zip(&off).all(|(a, b)| a <= b), "{off:?} against {on:?}");
    }

    /// The looks due by their time alone are taken within a budget, the slots sampled first and then the longest
    /// overdue; a slot due by its frame is not one of them; a flip of the clock to 0 takes none.
    #[test]
    fn the_looks_due_by_time_are_taken_within_a_budget_and_never_those_due_by_frame() {
        let mut q = TextureQueue::default();
        for slot in 1..=6u32 {
            q.written(slot, 0, 0, false);
        }
        let due = q.due(0, 10);
        assert_eq!(due.len(), 6);
        for &(slot, write) in &due {
            // Slot 6 is due by its frame; the others by their time, slot 1 the oldest.
            let (frame, ms) = if slot == 6 { (5, 500) } else { (1_000, 100 * u64::from(slot)) };
            q.recheck_by(slot, write, (frame, ms), (0x1000, 0x1000), 7, 0, 0);
        }
        let (taken, left) = q.timed(5, 10_000, 3);
        assert_eq!((taken.iter().map(|t| t.0).collect::<Vec<_>>(), left), (vec![1, 2, 3], 2));
        let (taken, left) = q.timed(5, 10_000, 100);
        assert_eq!((taken.len(), left), (5, 0));
        assert!(!taken.iter().any(|t| t.0 == 6));
        assert_eq!(q.timed(5, 0, 100), (Vec::new(), 0));
        assert!(q.timed(5, 250, 100).0.iter().map(|t| t.0).eq([1, 2]));
        // A slot found again by a notice has no time.
        q.changed(1, 6, 6);
        assert!(!q.timed(7, 10_000, 100).0.iter().any(|t| t.0 == 1));
    }

    /// With a backlog of old looks overdue, a young chain (the first looks after an upload, where a late fill is caught) is
    /// served in the first pass, new young ones in the pass they become due, and every look is served within a bound of
    /// passes, none twice.
    #[test]
    fn young_looks_are_served_first_and_a_backlog_drains_within_a_bound() {
        let mut q = TextureQueue::default();
        for slot in 1..=3000u32 {
            q.written(slot, 0, 0, false);
        }
        for (slot, write) in q.due(0, 5000) {
            // Old chains (the sixth look), overdue since 100 + slot ms.
            q.recheck_by(slot, write, (u64::MAX, 100 + u64::from(slot)), (0x1000, 0x1000), 7, 5, 0);
        }
        let mut served = std::collections::HashSet::new();
        let (mut clock, mut passes) = (10_000u64, 0u32);
        loop {
            // A young slot comes due in this pass.
            let young = 6000 + passes;
            q.written(young, 0, 0, false);
            let write = q.due(0, 10).iter().find(|d| d.0 == young).unwrap().1;
            q.recheck_by(young, write, (u64::MAX, clock - 50), (0x1000, 0x1000), 7, 0, 0);
            let (taken, left) = q.timed(1, clock, 100);
            assert_eq!(taken[0].0, young, "the young chain is first, behind {left} old looks");
            for &(slot, write) in &taken {
                assert!(served.insert(slot), "slot {slot} served twice");
                // Served: its next look is far.
                q.recheck_by(slot, write, (u64::MAX, clock + 60_000), (0x1000, 0x1000), 7, 5, 0);
            }
            passes += 1;
            clock += 240;
            if left == 0 {
                break;
            }
            assert!(passes < 100, "the backlog does not drain");
        }
        // 3000 old ones and the young ones of every pass: 100 a pass, so 31 or 32 passes, and every slot was served.
        assert!((31..=33).contains(&passes), "{passes}");
        assert!((1..=3000u32).all(|slot| served.contains(&slot)));
    }

    /// `VICTORY_BLANK_DEFER`: a first upload whose source reads blank waits, by the clock, for the title to fill it; after
    /// the window it is uploaded as it is; one that is filled before is uploaded at once; a slot that was never put off is
    /// not touched.
    #[test]
    fn a_blank_first_upload_waits_by_the_clock_and_is_uploaded_as_it_is_after_the_window() {
        let mut q = TextureQueue::default();
        q.written(1, 0, 0, false);
        q.written(2, 0, 0, false);
        let due = q.due(0, 10);
        let write = |slot: u32| due.iter().find(|d| d.0 == slot).unwrap().1;
        // Slot 1: blank at 1000, 1250 ... 2750; at 3000 the 2000 ms are over.
        assert_eq!(q.defer(1, write(1), 1_000, true, 2_000, 250, 256), Defer::Wait(true));
        assert!(q.due(100, 10).iter().all(|d| d.0 != 1), "not due by its frame");
        assert!(q.timed(100, 1_100, 10).0.is_empty(), "not before its time");
        assert_eq!(q.timed(100, 1_250, 10).0.iter().map(|t| t.0).collect::<Vec<_>>(), [1]);
        for now in [1_250, 1_500, 2_750] {
            assert_eq!(q.defer(1, write(1), now, true, 2_000, 250, 256), Defer::Wait(false), "at {now}");
        }
        assert_eq!(q.defer(1, write(1), 3_000, true, 2_000, 250, 256), Defer::AsIs);
        // The wait is over and forgotten: a later blank source starts a new one.
        assert_eq!(q.defer(1, write(1), 3_100, true, 2_000, 250, 256), Defer::Wait(true));
        // Slot 2: put off, then filled.
        assert_eq!(q.defer(2, write(2), 1_000, true, 2_000, 250, 256), Defer::Wait(true));
        assert_eq!(q.defer(2, write(2), 1_500, false, 2_000, 250, 256), Defer::Filled);
        // Not put off before and not blank: nothing; a stale write number: nothing.
        assert_eq!(q.defer(2, write(2), 1_600, false, 2_000, 250, 256), Defer::No);
        assert_eq!(q.defer(2, write(2) + 99, 1_600, true, 2_000, 250, 256), Defer::No);
        // A notice (the slot written again) forgets the wait.
        q.written(1, 5, 5, false);
        let again = q.due(5, 10).iter().find(|d| d.0 == 1).unwrap().1;
        assert_eq!(q.defer(1, again, 3_200, true, 2_000, 250, 256), Defer::Wait(true));
    }

    /// `VICTORY_UPLOAD_STABLE`: a changed memory is uploaded when two sights a short interval apart read the same, or
    /// after the window; a sight that differs from the last, or comes too soon, waits (by the clock).
    #[test]
    fn a_changed_memory_is_uploaded_when_two_sights_apart_read_the_same() {
        let mut q = TextureQueue::default();
        q.written(1, 0, 0, false);
        let write = q.due(0, 1)[0].1;
        let sight = |q: &mut TextureQueue, print: u64, now: u64| q.stable(1, write, print, now, 100, 50, 2_000);
        // First sight at 1000 (print 7): wait, due by the clock at 1100, not by its frame.
        assert_eq!(sight(&mut q, 7, 1_000), Stable::First);
        assert!(q.due(100, 10).is_empty());
        assert!(q.timed(100, 1_050, 10).0.is_empty());
        assert_eq!(q.timed(100, 1_100, 10).0.len(), 1);
        // Still changing (print 9): wait again.
        assert_eq!(sight(&mut q, 9, 1_100), Stable::Moving);
        // Equal to the last sight, but too soon after it: wait.
        assert_eq!(sight(&mut q, 9, 1_120), Stable::First);
        // Equal, a short interval later: go, and the state is forgotten.
        assert_eq!(sight(&mut q, 9, 1_250), Stable::Steady);
        assert!(Stable::Steady.go() && !Stable::First.go() && !Stable::Moving.go());
        assert_eq!(sight(&mut q, 9, 1_300), Stable::First, "a new change starts anew");
        // Changing for the whole window: uploaded as it is.
        let mut now = 1_300;
        let kind = loop {
            now += 100;
            let kind = sight(&mut q, now, now);
            if kind.go() {
                break kind;
            }
            assert!(now < 10_000);
        };
        assert_eq!(kind, Stable::Limit);
        assert!((3_300..=3_400).contains(&now), "{now}");
        // A stale write number or an unknown slot: no hold.
        assert_eq!(q.stable(1, write + 99, 5, 4_000, 100, 50, 2_000), Stable::Unknown);
    }

    /// A notice (`changed`) between two sights does not give the hold a new window: the 2 s are absolute from the first sight, and a slot
    /// that reached the limit streams, at a bounded cadence, for ten seconds.
    #[test]
    fn a_notice_keeps_the_timers_of_the_holds_and_a_slot_that_hit_the_limit_streams() {
        let mut q = TextureQueue::default();
        q.written(1, 0, 0, false);
        let write = |q: &TextureQueue, frame: u64| q.due(frame, 10).iter().find(|d| d.0 == 1).unwrap().1;
        let w = write(&q, 0);
        assert_eq!(q.stable(1, w, 7, 1_000, 100, 50, 2_000), Stable::First);
        // A notice every so often: a new write number each, the window of 2 s from 1000 is not renewed.
        q.changed(1, 3, 3);
        let w = write(&q, 3);
        assert_eq!(q.stable(1, w, 8, 3_100, 100, 50, 2_000), Stable::Limit);
        // Streaming: through at a bounded cadence (250 ms), whatever the notices.
        q.changed(1, 4, 4);
        let w = write(&q, 4);
        assert_eq!(q.stable(1, w, 9, 3_200, 100, 50, 2_000), Stable::Throttled);
        assert!(!Stable::Throttled.go() && Stable::Streaming.go());
        assert!(q.timed(4, 3_300, 10).0.is_empty());
        assert_eq!(q.timed(4, 3_350, 10).0.len(), 1, "due by the clock when the cadence allows");
        assert_eq!(q.stable(1, w, 9, 3_400, 100, 50, 2_000), Stable::Streaming);
        assert_eq!(q.stable(1, w, 9, 3_500, 100, 50, 2_000), Stable::Throttled);
        // Ten seconds on, the hold is as it was.
        assert_eq!(q.stable(1, w, 9, 13_500, 100, 50, 2_000), Stable::First);
    }

    /// The put-off first uploads are capped, give their place back when they end, are removed or filled, and a notice carries
    /// the deferral and its 2 s.
    #[test]
    fn at_most_the_cap_of_slots_are_put_off_and_a_notice_keeps_the_wait() {
        let mut q = TextureQueue::default();
        for slot in 1..=3u32 {
            q.written(slot, 0, 0, false);
        }
        let due = q.due(0, 10);
        let w = |slot: u32| due.iter().find(|d| d.0 == slot).unwrap().1;
        assert_eq!(q.defer(1, w(1), 1_000, true, 2_000, 250, 2), Defer::Wait(true));
        assert_eq!(q.defer(2, w(2), 1_000, true, 2_000, 250, 2), Defer::Wait(true));
        assert_eq!(q.defer(3, w(3), 1_000, true, 2_000, 250, 2), Defer::No, "the cap");
        assert_eq!(q.deferred_n, 2);
        assert_eq!(q.defer(1, w(1), 3_000, true, 2_000, 250, 2), Defer::AsIs);
        assert_eq!(q.defer(3, w(3), 3_000, true, 2_000, 250, 2), Defer::Wait(true));
        q.remove(2);
        assert_eq!(q.deferred_n, 1);
        // A notice: the deferral goes on and its 2 s are those from 3000.
        q.changed(3, 5, 5);
        let again = q.due(5, 10).iter().find(|d| d.0 == 3).unwrap().1;
        assert_eq!(q.defer(3, again, 3_500, true, 2_000, 250, 2), Defer::Wait(false));
        assert_eq!(q.deferred_n, 1);
        assert_eq!(q.defer(3, again, 5_100, true, 2_000, 250, 2), Defer::AsIs);
        assert_eq!(q.deferred_n, 0);
    }

    /// A slot held for lack of room that waits for a look by time only (its frame is never) is brought back by `room`.
    #[test]
    fn a_held_slot_with_a_time_only_look_comes_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        q.written(1, 0, 0, false);
        let write = q.due(0, 1)[0].1;
        q.recheck_by(1, write, (u64::MAX, 500), (0x1000, 0x1000), 7, 5, 0);
        assert_eq!(q.timed(3, 600, 10).0.len(), 1);
        q.hold(1, write, 1_000);
        assert!(q.timed(3, 600, 10).0.is_empty(), "held: no look by time either");
        assert!(q.due(999, 10).is_empty());
        assert_eq!(q.room(7), 1);
        assert_eq!(q.due(7, 10).len(), 1);
        assert!(q.due(6, 10).is_empty());
    }

    /// A write at an address no placed texture lies near (below or above all of them) is still kept as written when the
    /// switch is on: its alias may lie among them. The list that is full loses its oldest half, counted, and keeps the newest.
    #[test]
    fn written_ranges_are_kept_whatever_their_address_and_the_oldest_go_when_full() {
        let _one = REMAP_TEST.lock().unwrap_or_else(|e| e.into_inner());
        crate::mosaic4::TEST_FORCE[1].store(1, std::sync::atomic::Ordering::SeqCst);
        let _ = take_written();
        let _ = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        let far = usize::MAX - 0x40_0000;
        written(far, 0x1000);
        written(0x10, 0x10);
        let kept = take_written();
        let told = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        assert!(kept.contains(&(far as u64, far as u64 + 0x1000)) && kept.contains(&(0x10, 0x20)), "{kept:?}");
        assert!(told.iter().all(|r| r.0 != far as u64 && r.0 != 0x10), "remapped leaves what lies outside the textures: {told:?}");
        // Full: 32,768 ranges, then 10 more.
        let dropped = crate::mosaic4::ALIAS[5].load(std::sync::atomic::Ordering::Relaxed);
        for k in 0..(32_768 + 10) {
            written(far - 0x1000_0000 + k * 0x2000, 0x1000);
        }
        let kept = take_written();
        crate::mosaic4::TEST_FORCE[1].store(0, std::sync::atomic::Ordering::SeqCst);
        assert!(kept.len() <= 32_768);
        // (Other tests may note ranges of real addresses meanwhile: only ours, at the top of the address space.)
        let mine: Vec<_> = kept.iter().filter(|r| r.0 >= (far - 0x1000_0000) as u64).collect();
        assert_eq!(mine.last().unwrap().0, (far - 0x1000_0000 + (32_768 + 9) * 0x2000) as u64, "the newest is kept");
        assert!(crate::mosaic4::ALIAS[5].load(std::sync::atomic::Ordering::Relaxed) >= dropped + 16_384);
    }

    /// Several threads note written ranges while another takes them: none is lost or told twice.
    #[test]
    fn written_ranges_noted_by_several_threads_while_a_pass_takes_them_are_all_taken_once() {
        let _one = REMAP_TEST.lock().unwrap_or_else(|e| e.into_inner());
        crate::mosaic4::TEST_FORCE[1].store(1, std::sync::atomic::Ordering::SeqCst);
        let _ = take_written();
        const THREADS: usize = 4;
        const EACH: usize = 500;
        let base = usize::MAX - (1 << 32);
        let done = std::sync::atomic::AtomicUsize::new(0);
        let mut taken: Vec<(u64, u64)> = Vec::new();
        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let done = &done;
                scope.spawn(move || {
                    for k in 0..EACH {
                        written(base + t * (1 << 28) + k * 0x4000, 0x1000);
                    }
                    done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
            while done.load(std::sync::atomic::Ordering::SeqCst) < THREADS {
                taken.extend(take_written());
                std::thread::yield_now();
            }
        });
        taken.extend(take_written());
        crate::mosaic4::TEST_FORCE[1].store(0, std::sync::atomic::Ordering::SeqCst);
        // (Other tests may note ranges of real addresses meanwhile: only ours, at the top of the address space.)
        taken.retain(|r| r.0 >= base as u64);
        taken.sort_unstable();
        let all = taken.len();
        taken.dedup();
        assert_eq!((all, taken.len()), (THREADS * EACH, THREADS * EACH), "none lost, none twice");
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(|_| true), [0, 63, 64, 130, 199]);
        assert_eq!(set.all(|slot| slot % 2 == 0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    /// Records that wait for a draw come due after the grace frames, an
    /// early round may take those due a frame ahead, and what it leaves is
    /// due again at that frame, before what waited after it.
    #[test]
    fn records_left_undone_come_due_again_first() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        heap.copied_wait(10, vec![1, 2]);
        heap.copied_wait(11, vec![3]);
        assert!(heap.copied_before(10 + COPIED_GRACE - 1).is_empty());
        // A frame ahead: only what was found in frame 10.
        assert_eq!(heap.copied_before(10 + COPIED_GRACE), [1, 2]);
        heap.copied_requeue(10 + COPIED_GRACE, vec![2]);
        // Not due a frame sooner than it was taken for, due then, with the rest.
        assert!(heap.copied_before(10 + COPIED_GRACE - 1).is_empty());
        assert_eq!(heap.copied_before(11 + COPIED_GRACE), [2, 3]);
        assert!(heap.copied_before(u64::MAX).is_empty());
        heap.copied_requeue(5, Vec::new());
        assert!(heap.copied_before(u64::MAX).is_empty());
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    /// A list takes runs of dynamic slots only while more than an eighth of them are free.
    #[test]
    fn dynamic_slots_are_roomy_until_seven_eighths_are_taken() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        assert!(heap.dynamic_roomy());
        let all = heap.dynamic;
        let most = heap.dynamic(all - all / 8 - 1).unwrap();
        assert!(heap.dynamic_roomy(), "an eighth and one are free");
        let more = heap.dynamic(2).unwrap();
        assert!(!heap.dynamic_roomy(), "an eighth less one are free");
        heap.release(more, 2);
        heap.release(most, all - all / 8 - 1);
        assert!(heap.dynamic_roomy());
    }

    /// A view the title makes by a call of the API at a slot past the title
    /// slots the host has (a capped host view heap) is pinned in the dynamic
    /// slot of its index: no table is given the slot, and giving back a range
    /// around it keeps it; a record that goes unpins it; a slot a table holds
    /// waits and is pinned by the next sync.
    #[test]
    fn title_views_past_the_host_slots_are_pinned_in_dynamic_slots() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let step = 32usize;
        // Eight records of a title heap whose first four slots the host has.
        let mut title = vec![0u32; 8 * step / 4];
        let base = title.as_mut_ptr() as u64;
        let at = |slot: usize| base + (slot * step) as u64;
        let put = |slot: usize, on: bool| {
            let at = at(slot) as *mut [u32; 3];
            // SAFETY: inside `title`, whose records are 32 bytes.
            unsafe {
                if on {
                    crate::descriptor::record(at as u64, View::Constant(0x1000 * (slot as u64 + 1), 256));
                } else {
                    at.write_unaligned([0; 3]);
                }
            }
        };
        let free = heap.free.load(std::sync::atomic::Ordering::Relaxed);
        // Slots the host has, and slots past its dynamic ones, are not pinned.
        put(2, true);
        assert_eq!(heap.pin_tail(2, at(2)), TailPin::Out);
        assert_eq!(heap.pin_tail(heap.count + heap.dynamic, at(2)), TailPin::Out);
        // Slot 6 holds a view: pinned in dynamic slot 6 - 4 = 2.
        put(6, true);
        assert_eq!(heap.pin_tail(6, at(6)), TailPin::Done);
        assert_eq!(heap.pin_tail(6, at(6)), TailPin::Done, "the same record: nothing to do again");
        assert_eq!(heap.tail_pinned(), 1);
        assert_eq!(heap.free.load(std::sync::atomic::Ordering::Relaxed), free - 1);
        // A table asking for all the dynamic slots finds that run broken at 6,
        // and one for the first two gets them.
        assert_eq!(heap.dynamic(heap.dynamic), None);
        assert_eq!(heap.dynamic(2), Some(4));
        // Giving back the whole range leaves the pin taken, and the search
        // (which goes on from where it was) steps over it.
        heap.release(4, heap.dynamic);
        assert_eq!(heap.free.load(std::sync::atomic::Ordering::Relaxed), free - 1);
        assert_eq!(heap.dynamic(2), Some(7), "slot 6 is skipped");
        heap.release(7, 2);
        // A record that holds no view any more gives the slot back.
        put(6, false);
        assert_eq!(heap.pin_tail(6, at(6)), TailPin::Gone);
        assert_eq!(heap.tail_pinned(), 0);
        assert_eq!(heap.free.load(std::sync::atomic::Ordering::Relaxed), free);
        // A slot a table holds waits ...
        let table = heap.dynamic(heap.dynamic).unwrap();
        assert_eq!(table, 4);
        put(5, true);
        assert_eq!(heap.pin_tail(5, at(5)), TailPin::Busy);
        // ... and the sync pins it once the table is given back; a record
        // changed by bytes is made again by the same sync.
        heap.tail_want.lock().unwrap().push(5);
        heap.tail_sync(at(0), step as u64);
        assert_eq!(heap.tail_pinned(), 0, "still held by the table");
        assert_eq!(*heap.tail_want.lock().unwrap(), [5u32], "and waiting");
        heap.release(table, heap.dynamic);
        heap.tail_sync(at(0), step as u64);
        assert_eq!(heap.tail_pinned(), 1, "5 pinned");
        assert!(heap.tail_want.lock().unwrap().is_empty());
        assert_eq!(heap.free.load(std::sync::atomic::Ordering::Relaxed), free - 1);
        // Another record in a pinned slot is made again, not pinned twice.
        put(5, true);
        // SAFETY: the second word of the record of slot 5, in `title`.
        unsafe { (at(5) as *mut u32).add(1).write(77) };
        assert_eq!(heap.pin_tail(5, at(5)), TailPin::Done);
        assert_eq!(heap.tail_pinned(), 1);
        assert_eq!(heap.free.load(std::sync::atomic::Ordering::Relaxed), free - 1);
        // No more than TAIL_MAX are pinned.
        assert!(TAIL_MAX <= heap.dynamic as usize);
        assert_eq!(title.len(), 8 * step / 4);
    }

    /// A view the title makes by a call of the API at a title slot far above
    /// 1,000,000 (the title's heap has 1,245,184) is read where its slot is:
    /// on a host that takes the whole heap, in the slot itself; on a capped
    /// one, in the dynamic slot of its index when it has one, which holds the
    /// buffer the record names; and at or past the null slot nowhere (a
    /// shader that picks it reads the null slot: the one warning of a view
    /// lost).
    #[test]
    fn a_view_at_a_title_slot_above_a_million_is_read_where_its_slot_is() {
        let Some(heap) = HostHeap::new(false, TITLE_VIEWS) else {
            return; // no host GPU
        };
        let step = 32usize;
        // A title heap of eight records, of which the one at slot 1,100,000
        // holds a view of memory of the title's.
        let mut records = vec![0u32; 8 * step / 4];
        let base = records.as_mut_ptr() as u64;
        let handle = |s: u32| base + u64::from(s % 8) * step as u64;
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        let null = victory_shader::emit::view_heap_limit();
        for slot in [1_100_000u32, 1_000_001, TITLE_VIEWS - 1] {
            // SAFETY: inside `records`, whose records are 32 bytes.
            unsafe { crate::descriptor::record(handle(slot), View::Constant(at, 256)) };
            heap.mirror(slot, handle(slot), true);
            let shows = heap.kept_in(slot).is_some();
            if slot < heap.count {
                // A host that takes the whole title heap: a slot of its own.
                assert!(shows, "slot {slot} of the host's own");
                assert_eq!(heap.tail_pinned(), 0);
            } else if slot < heap.count + heap.dynamic {
                // Capped: the dynamic slot of the index, which no table is given.
                assert!(shows, "slot {slot} pinned");
                assert!(slot < null);
                assert!(heap.tail.lock().unwrap().contains_key(&slot));
                // A record that goes gives it back.
                // SAFETY: as above.
                unsafe { (handle(slot) as *mut [u32; 3]).write_unaligned([0; 3]) };
                heap.mirror(slot, handle(slot), true);
                assert!(!heap.tail.lock().unwrap().contains_key(&slot));
                assert_eq!(
                    heap.tail_n.load(std::sync::atomic::Ordering::Relaxed),
                    heap.tail.lock().unwrap().len(),
                    "the count of pins follows the pins"
                );
                assert!(heap.kept_in(slot).is_none());
            } else {
                // At or past the null slot: not shown anywhere.
                assert!(!shows, "slot {slot} lost");
                assert_eq!(heap.tail_pinned(), 0);
            }
        }
    }

    /// A host heap for a test, or nothing, said out loud: a test that needs the host adapter says so when there is none
    /// (`SKIP`), and fails when `VICTORY_REQUIRE_HOST=1` (the CI sets it, so a green run means the test ran).
    fn host_heap_for(test: &str) -> Option<HostHeap> {
        let heap = HostHeap::new(false, TITLE_VIEWS);
        if heap.is_none() {
            eprintln!("SKIP {test}: no host adapter");
            assert!(
                std::env::var_os("VICTORY_REQUIRE_HOST").is_none_or(|v| v != "1"),
                "{test}: no host adapter, and VICTORY_REQUIRE_HOST=1"
            );
        }
        heap
    }

    /// Runs `body` in the next `mirror_in` of this thread at `point` (0: just after its read of the view before the
    /// lock; 1: just before it asks for the lock).
    fn between(point: u32, body: impl FnOnce() + 'static) {
        let mut body = Some(body);
        HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |at| {
                if at == point
                    && let Some(body) = body.take()
                {
                    body();
                }
            }));
        });
    }

    /// `VICTORY_SLOT_ASIDE`, a writer of the title's own (`for_draw` false) that read a record and found, with the
    /// lock, that the title wrote another meanwhile does not make the slot from the old one: the newer record's
    /// mirror does.
    #[test]
    fn a_title_writer_that_found_a_newer_record_with_the_lock_leaves_the_slot_to_it() {
        let Some(heap) = host_heap_for("a_title_writer_that_found_a_newer_record") else {
            return;
        };
        let step = 32usize;
        let mut records = vec![0u32; 8 * step / 4];
        let base = records.as_mut_ptr() as u64;
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        let (slot, handle) = (3u32, base + 3 * step as u64);
        // SAFETY: inside `records`, whose records are 32 bytes.
        unsafe { crate::descriptor::record(handle, View::Constant(at, 256)) };
        let old = record_key(handle);
        assert_ne!(old, 0);
        STALE_SEEN.with(|n| n.set(0));
        between(1, move || {
            // SAFETY: as above.
            unsafe { crate::descriptor::record(handle, View::Constant(at + 256, 256)) };
        });
        heap.mirror_in(slot, handle, false, true);
        let new = record_key(handle);
        assert_ne!(new, old);
        assert_eq!(STALE_SEEN.with(std::cell::Cell::get), 1, "the writer left it to the newer record");
        assert_ne!(heap.made.get(slot), Some(old), "the old view was put over the newer record");
        // The newer writer's mirror makes it.
        heap.mirror_in(slot, handle, true, true);
        assert_eq!(heap.made.get(slot), Some(new));
        assert_eq!(heap.mirror_known(slot, handle), Some(new));
    }

    /// The same for a draw (`for_draw`): it makes the slot from the record it read, as it always did, and is given that
    /// view; the check is for the title's writers only (a draw has no later mirror of the record it read).
    #[test]
    fn a_draw_that_found_a_newer_record_with_the_lock_makes_the_slot_from_the_one_it_read() {
        let Some(heap) = host_heap_for("a_draw_that_found_a_newer_record") else {
            return;
        };
        let step = 32usize;
        let mut records = vec![0u32; 8 * step / 4];
        let base = records.as_mut_ptr() as u64;
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        let (slot, handle) = (4u32, base + 4 * step as u64);
        // SAFETY: inside `records`, whose records are 32 bytes.
        unsafe { crate::descriptor::record(handle, View::Constant(at, 256)) };
        let old = record_key(handle);
        STALE_SEEN.with(|n| n.set(0));
        between(1, move || {
            // SAFETY: as above.
            unsafe { crate::descriptor::record(handle, View::Constant(at + 256, 256)) };
        });
        let shown = heap.mirror_in(slot, handle, true, true);
        let new = record_key(handle);
        assert_ne!(new, old);
        assert!(shown.is_some(), "the draw is given the view it read");
        assert_eq!(STALE_SEEN.with(std::cell::Cell::get), 0, "no check for a draw");
        assert_eq!(heap.made.get(slot), Some(old), "made from the record the draw read");
        // The newer record's mirror then makes it.
        heap.mirror_in(slot, handle, true, true);
        assert_eq!(heap.made.get(slot), Some(new));
    }

    /// The title releases a texture between a writer's read of its view and the lock (or while the view is being made
    /// ahead): the record's bytes stay and the table's entry goes. The view read before is not used, neither to make a
    /// host copy ahead nor under the lock (the resource here is no object at all, so any use of it would crash), the
    /// entry is read again and the slot is made null.
    #[test]
    fn a_resource_released_between_the_read_of_its_view_and_the_lock_is_not_looked_at() {
        let Some(heap) = host_heap_for("a_resource_released_between_the_read") else {
            return;
        };
        let step = 32usize;
        let mut records = vec![0u32; 8 * step / 4];
        let base = records.as_mut_ptr() as u64;
        let fake = 0x5eed_0000usize;
        // (Point 0, before the view is made ahead: from point 1 on the pointer would be looked at, as the title's object.)
        for (n, (for_draw, point)) in [(true, 0), (false, 0)].into_iter().enumerate() {
            let (slot, handle) = (10 + n as u32, base + (n as u64) * step as u64);
            // SAFETY: inside `records`, whose records are 32 bytes.
            unsafe { crate::descriptor::record(handle, View::Shader(fake, None)) };
            let key = record_key(handle);
            assert_ne!(key, 0);
            between(point, move || crate::descriptor::forget(fake));
            let shown = heap.mirror_in(slot, handle, for_draw, true);
            // (The record's bytes are as they were: the check of the record does not see the release.)
            assert_eq!(record_key(handle), key);
            assert!(shown.is_none(), "for_draw {for_draw}, point {point}: a view of a released resource");
            assert_eq!(heap.made.get(slot), Some(0), "for_draw {for_draw}, point {point}");
        }
    }

    /// The same for a deferred flip: the view it read before the lock is not the lock's once its entry is gone.
    #[test]
    fn a_flips_view_is_read_again_when_its_entry_went() {
        let mut records = vec![0u32; 8];
        let handle = records.as_mut_ptr() as u64;
        let fake = 0x5eed_1000usize;
        // SAFETY: inside `records`.
        unsafe { crate::descriptor::record(handle, View::Shader(fake, None)) };
        let key = record_key(handle);
        let flip = Flip { after: 0, heap: 0, index: 5, handle, key, late: None };
        let ahead = Ahead { view: view_at(key as u32, (key >> 32) as u32), gone: false, pending: false };
        assert!(ahead.view.is_some());
        assert!(flip_view(&flip, Some(&ahead)).is_some(), "the entry is there");
        crate::descriptor::forget(fake);
        assert!(flip_view(&flip, Some(&ahead)).is_none(), "the entry went: the old view is not used");
        assert!(flip_view(&flip, None).is_none());
    }

    /// Writers of slots that share one lock (every 512th slot), and a reader of the keys they are made from: a slot is
    /// never made from a record nobody wrote there, and ends made from the record its own writer wrote last, with the
    /// lock taken short (`VICTORY_SLOT_ASIDE`) or as before.
    #[test]
    fn writers_and_a_reader_of_slots_that_share_a_lock_never_see_a_key_nobody_wrote() {
        let Some(heap) = host_heap_for("writers_and_a_reader_of_slots") else {
            return;
        };
        // (Across both rounds: the second finds the slots made by the first.)
        let written = Mutex::new(std::collections::BTreeSet::<(u32, u64)>::new());
        for aside in [false, true] {
            let step = 32usize;
            let mut records = vec![0u32; 8 * step / 4];
            let base = records.as_mut_ptr() as u64;
            let memory = vec![0u8; 2 << 20];
            let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
            // Slot 1, 513, 1025, 1537: one lock. One record each.
            let slots: Vec<(u32, u64)> = (0..4u32).map(|t| (1 + 512 * t, base + u64::from(t) * step as u64)).collect();
            let running = std::sync::atomic::AtomicU32::new(slots.len() as u32);
            std::thread::scope(|scope| {
                for (t, &(slot, handle)) in slots.iter().enumerate() {
                    let (heap, written, running) = (&heap, &written, &running);
                    scope.spawn(move || {
                        for n in 0..300u64 {
                            // SAFETY: inside `records`, whose records are 32 bytes; one thread writes each.
                            unsafe { crate::descriptor::record(handle, View::Constant(at + 256 * (t as u64 * 1000 + n % 7), 256)) };
                            written.lock().unwrap().insert((slot, record_key(handle)));
                            heap.mirror_in(slot, handle, true, aside);
                        }
                        running.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    });
                }
                scope.spawn(|| {
                    while running.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                        for &(slot, _) in &slots {
                            let key = heap.made.get(slot).unwrap_or(0);
                            assert!(key == 0 || written.lock().unwrap().contains(&(slot, key)), "slot {slot} made from {key:#x}");
                        }
                    }
                });
            });
            for &(slot, handle) in &slots {
                assert_eq!(heap.made.get(slot), Some(record_key(handle)), "slot {slot} (aside {aside}) ends as its record says");
            }
        }
    }

    /// A host that takes more than 1,000,000 views and fewer than the most
    /// that is asked is given what it takes, to the step of the search.
    #[test]
    fn the_largest_heap_between_the_limits_is_found() {
        // The limit of NVIDIA's driver: nothing past 1,000,000.
        assert_eq!(most_between(PORTABLE_VIEWS, MID_VIEWS, &|n| n <= PORTABLE_VIEWS), PORTABLE_VIEWS);
        // A host that takes 1,100,000: found within a step below it.
        let found = most_between(PORTABLE_VIEWS, MID_VIEWS, &|n| n <= 1_100_000);
        assert!(found <= 1_100_000 && found + SEARCH_STEP > 1_100_000, "{found}");
        // One that takes the title's whole heap and its dynamic slots.
        let found = most_between(PORTABLE_VIEWS, MID_VIEWS, &|n| n <= TITLE_VIEWS + 254_976);
        assert!(found <= TITLE_VIEWS + 254_976 && found + SEARCH_STEP > TITLE_VIEWS + 254_976, "{found}");
        // A host that takes all of it.
        let found = most_between(PORTABLE_VIEWS, MID_VIEWS, &|_| true);
        assert!(found + SEARCH_STEP >= MID_VIEWS, "{found}");
        // A narrow range is not searched.
        assert_eq!(most_between(10, 10 + SEARCH_STEP, &|_| panic!("not asked")), 10);
        // The picks: the most the host takes, whatever it is, with no twins
        // below 2^22 views.
        let capped = |limit: u32| pick_views(move |n| n <= limit);
        assert_eq!(capped(PORTABLE_VIEWS), (PORTABLE_VIEWS, 0));
        let (views, raw) = capped(1_100_000);
        assert_eq!(raw, 0);
        assert!(views > PORTABLE_VIEWS && views <= 1_100_000, "{views}");
        assert_eq!(capped(MID_VIEWS), (MID_VIEWS, 0));
        assert_eq!(capped(UNCAPPED_VIEWS), (UNCAPPED_VIEWS, 0));
    }

    /// The log says what the device answers to a heap: "made", or the error
    /// it gave, as the code (a count no device takes: a refusal).
    #[test]
    fn the_refusal_of_a_view_heap_is_said_as_a_code() {
        let Some(host) = host() else {
            eprintln!("no host device; skipped");
            return;
        };
        assert_eq!(view_heap_refusal(&host.device, 1024), "made");
        assert!(view_heap_fits(&host.device, 1024));
        let said = view_heap_refusal(&host.device, u32::MAX);
        assert_ne!(said, "made");
        assert!(said.starts_with("0x") && said.len() == 10, "{said}");
        assert!(!view_heap_fits(&host.device, u32::MAX));
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(left, 2);
        heap.release(right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn dynamic_slots_populate_and_clear_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.strides else {
            panic!("view heap should allocate strides table");
        };
        let read_stride = |slot: u32| -> u32 {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.strides`.
            unsafe { *(data as *const u32).add(slot as usize) }
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let placed_typed = |uav: bool, dxgi_fmt: u32, elems: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            // [format, dim=1 (buffer), mapping/pad, ..., num_elements @6, stride @7, flags @8]
            let words = if uav {
                [dxgi_fmt, 1, 0, 0, elems, 0, 0, 0, 0, 0]
            } else {
                [dxgi_fmt, 1, 5768, 0, 0, 0, elems, 0, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(uav, resource, desc)
        };

        let s0 = heap.dynamic(4).unwrap();
        // R16G16B16A16_UINT (12): 8 bytes + VIEW_INTEGER
        let u16x4 = placed_typed(true, 12, 64);
        heap.make_at(s0, &u16x4);
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);

        // R16_SINT (59): 2 bytes + VIEW_INTEGER | VIEW_SIGNED
        let s16 = placed_typed(false, 59, 64);
        heap.make_at(s0 + 1, &s16);
        assert_eq!(read_stride(s0 + 1), 2 | VIEW_INTEGER | VIEW_SIGNED);

        // R16G16B16A16_FLOAT (10): 8 bytes, no integer bits
        let f16x4 = placed_typed(true, 10, 64);
        heap.make_at(s0 + 2, &f16x4);
        assert_eq!(read_stride(s0 + 2), 8);

        // Clearing / nulling / raw views overwrite stale bits cleanly.
        heap.make_null(s0);
        assert_eq!(read_stride(s0), 0);
        heap.null_raw_at(s0 + 1);
        assert_eq!(read_stride(s0 + 1), 0);
        heap.null_raw_uav_at(s0 + 2);
        assert_eq!(read_stride(s0 + 2), 0);

        // `make_listed` (both cold creation and cached copy hit) must populate strides.
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, u16x4);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        assert!(heap.make_listed(0x1234, rec, s0, false).is_some());
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);
        heap.make_null(s0 + 3);
        assert_eq!(read_stride(s0 + 3), 0);
        assert!(heap.make_listed(0x1234, rec, s0 + 3, false).is_some());
        assert_eq!(read_stride(s0 + 3), 8 | VIEW_INTEGER);
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read with the list's clocks at this stamp ([`crate::host::gens`]) and
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (crate::host::gens::Stamp, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

thread_local! {
    /// While a table is made (`crate::draw::State::tables`, with `VICTORY_STATE_FILTER`): whether the descriptors of its views
    /// are copied together at its end, and those to copy: where to, where from.
    static COPIES: std::cell::RefCell<(bool, Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)>)> =
        const { std::cell::RefCell::new((false, Vec::new())) };
}

thread_local! {
    /// The destinations and the sources of the copies of a table, as the call takes them ([`copies_flush`]).
    static COPY_LISTS: std::cell::RefCell<(Vec<D3D12_CPU_DESCRIPTOR_HANDLE>, Vec<D3D12_CPU_DESCRIPTOR_HANDLE>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Descriptors copied together, and the calls that did it, since the last frame line.
pub(crate) static BATCHED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The copies of the views of the table that is made now are held back (or no longer are) until [`copies_flush`].
pub(crate) fn copies_hold(on: bool) {
    COPIES.with(|c| c.borrow_mut().0 = on);
}

/// Makes the copies held back, in one call.
pub(crate) fn copies_flush() {
    COPIES.with(|c| {
        let mut c = c.borrow_mut();
        if c.1.is_empty() {
            return;
        }
        if let Some(host) = host() {
            // (The two lists are this thread's, kept from one table to the next.)
            COPY_LISTS.with(|lists| {
                let mut lists = lists.borrow_mut();
                let (to, from) = &mut *lists;
                to.clear();
                from.clear();
                for &(t, f) in &c.1 {
                    to.push(t);
                    from.push(f);
                }
                let n = to.len() as u32;
                // SAFETY: slots of our heap and of a CPU-only heap (this thread's or the shared store's), one descriptor to
                // each range; the sources are held by the entries the table's views were found in.
                unsafe {
                    host.device.CopyDescriptors(n, to.as_ptr(), None, n, from.as_ptr(), None, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                };
                BATCHED[0].fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
                BATCHED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
        }
        c.1.clear();
    });
}

/// Whether a slot's kept resource is looked at without its lock when it is the same again (`VICTORY_KEEP_FAST=1`;
/// off by default; `VICTORY_AB` may flip it).
fn keep_fast() -> bool {
    #[cfg(test)]
    if TEST_KEEP_FAST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_KEEP_FAST")
}

/// Whether a heap keeps the addresses [`keep_fast`] looks at: the switch is on, or the A/B may turn it on while the title
/// runs (they are kept whether it is on or off, so that a phase that turns it on finds them right).
fn keep_fast_possible() -> bool {
    keep_fast() || crate::ab::bit("VICTORY_KEEP_FAST").is_some()
}

#[cfg(test)]
static TEST_KEEP_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What was made for one record: shared by the recording's map and, for a buffer view, [`Over`].
struct ListMade {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    stride_word: u32,
    kept: Kept,
    kind: Option<victory_shader::native::ResourceType>,
    texture: bool,
    /// The window of a buffer view ([`super::window`]); with `at` past the slots, the view is a window only: no
    /// descriptor was made.
    window: Option<super::window::Noted>,
    /// The address of the CPU-only heap `at` is a slot of (a thread's own, or the shared store's).
    src: usize,
    /// What the descriptor was made for, when it is in the shared store (`VICTORY_BINDLESS`).
    valid: Valid,
    /// The slot pair in the shared store, until the last that holds this lets go ([`super::persist`]).
    #[allow(dead_code)]
    lease: Option<super::persist::Lease>,
}

// SAFETY: a view's words, the host resource it shows (free-threaded COM), the shadow of a buffer (an `Arc`), and the slot
// of a heap that is written once, before the entry is published, and only read after.
unsafe impl Send for ListMade {}
// SAFETY: as above.
unsafe impl Sync for ListMade {}

/// What a descriptor of the shared store stands for (`VICTORY_BINDLESS`; the rules of VIEW_CACHE and DESC_CACHE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Valid {
    /// Made in a slot of the thread's own for one recording.
    Local,
    /// A buffer view: the state of the copies of title memory when it was made ([`crate::shadow::stamp`]) and the
    /// addresses its copy was found on.
    Buffer { stamp: u64, lo: u64, hi: u64 },
    /// A view of a texture object: the host copy's serial and the first level it was shown from.
    Texture { serial: u64, first: u32 },
}

/// The first level a view of `resource` is made to show: `u32::MAX` for a texture that is not made level by level.
fn shown_level(copy: &crate::resource::HostTexture, resource: crate::object::This) -> u32 {
    if copy.tiled.is_some() {
        crate::resource::first_shown(resource).unwrap_or(u32::MAX - 1)
    } else {
        u32::MAX
    }
}

impl Valid {
    /// Whether what was made for `view` holds still.
    fn holds(&self, view: &View) -> bool {
        match *self {
            Valid::Local => false,
            Valid::Buffer { stamp, lo, hi } => crate::shadow::still(stamp, lo, hi),
            Valid::Texture { serial, first } => {
                let View::Shader(resource, _) = *view else {
                    return false;
                };
                let resource = resource as crate::object::This;
                crate::resource::host_copy(resource)
                    .is_some_and(|copy| copy.serial == serial && shown_level(&copy, resource) == first)
            }
        }
    }
}

/// The descriptors of the views of lists' tables that all threads and recordings share (`VICTORY_BINDLESS`): a heap of
/// the CPU's they are made in, at stable slots, and the table that says which view is in which ([`super::persist`]).
struct Shared {
    heap: super::persist::CpuHeap,
    table: super::persist::Table<ListMade>,
    next_sweep: std::sync::atomic::AtomicU64,
}

static SHARED_STORE: std::sync::OnceLock<Option<Shared>> = std::sync::OnceLock::new();

/// The shared store, made on first use (`None`: the device would not make its heap).
fn shared() -> Option<&'static Shared> {
    SHARED_STORE.get_or_init(make_shared).as_ref()
}

fn make_shared() -> Option<Shared> {
    use super::persist::{PAIRS, SHARDS};
    let heap = super::persist::CpuHeap::new(SHARDS as u32 * PAIRS * 2)?;
    Some(Shared { heap, table: super::persist::Table::new(SHARDS, PAIRS), next_sweep: Default::default() })
}

/// The store, if it was made (what only looks does not make it).
fn shared_made() -> Option<&'static Shared> {
    SHARED_STORE.get().and_then(Option::as_ref)
}

/// The title freed the views of entries `(entry, generation)` (a resource it released): the descriptors made for them
/// are dropped. A recording that holds one keeps its slot until it lets go.
pub(crate) fn forget_shared(dead: &[(u32, u32)]) {
    // (The runs that hold such an entry look again before they are read: `super::runs::died`.)
    if !dead.is_empty() {
        super::runs::died();
    }
    let Some(store) = shared_made() else { return };
    for &(entry, generation) in dead {
        if store.table.forget(super::persist::key([0, entry, generation])) {
            super::persist::count(super::persist::DIED);
        }
    }
}

/// What one slot of a persistent run stands for (`VICTORY_BINDLESS_RUNS`).
enum RunPart {
    /// The table's record there is no view's: the slot is a null view.
    Null,
    /// A constant buffer the call's delta table supplies: the slot of the run is a null view and is never read.
    Delta,
    /// A view of the shared store: the record, the view it names, what its descriptor was made for and, to compare a run found
    /// with views made again (`VICTORY_BINDLESS_RUNS=2|4`), the entry itself (which holds its slot of the store).
    View { words: [u32; 3], view: View, valid: Valid, held: Option<std::sync::Arc<ListMade>> },
}

/// What a persistent run stands for, by slot.
pub(crate) struct RunParts(Vec<RunPart>);

// SAFETY: records and views are plain words, `Valid` is numbers, and the entries a run compares with are `Arc<ListMade>`s,
// which are shared by all threads for the same reason.
unsafe impl Send for RunParts {}
// SAFETY: as above; nothing in it changes after the run is made.
unsafe impl Sync for RunParts {}

/// A persistent run of this heap.
pub(crate) type PersistRun = super::runs::Run<RunParts>;

/// The runs that can be found again.
pub(crate) fn runs() -> &'static super::runs::Table<RunParts> {
    static RUNS: std::sync::OnceLock<super::runs::Table<RunParts>> = std::sync::OnceLock::new();
    RUNS.get_or_init(super::runs::Table::new)
}

/// What the recording `recording` of this thread made for the `n` slots of the table at `table`, if every one of them is a
/// view of the shared store or no view at all (the entries at `delta` are left to the call's own delta table): the parts a
/// run is made of. `None`: a slot was made some other way (a constant buffer, a texture's unordered access, a placed texture,
/// a window, a view of the thread's own), and no run can stand for the table. With `compare` the entries are kept to be
/// compared with views made again.
pub(crate) fn run_parts(recording: u64, table: u64, n: u32, delta: &[u32], compare: bool) -> Option<RunParts> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording && v.shared != 0)?;
        let mut parts = Vec::with_capacity(n as usize);
        for k in 0..n {
            if delta.binary_search(&k).is_ok() {
                parts.push(RunPart::Delta);
                continue;
            }
            parts.push(match super::record_at(table + u64::from(k) * 32) {
                None => RunPart::Null,
                Some(words) => {
                    let Some(listed) = views.made.get(&words) else {
                        // (A constant buffer, a placed texture or a view that was not made.)
                        super::runs::count(super::runs::MISSING, 1);
                        return None;
                    };
                    let made = &listed.made;
                    if matches!(made.valid, Valid::Local) || made.at == u32::MAX || made.window.is_some() {
                        super::runs::count(super::runs::LOCAL, 1);
                        return None;
                    }
                    RunPart::View {
                        words,
                        view: made.view.clone(),
                        valid: made.valid,
                        held: compare.then(|| made.clone()),
                    }
                }
            });
        }
        Some(RunParts(parts))
    })
}

impl RunParts {
    /// Whether `run`, made of these parts, still stands for the table at `table`: every record of it is the one the run was
    /// made from, no view of it was freed by the title (looked at when something was freed since the run was last found
    /// alive), and every descriptor holds for what it was made for.
    pub(crate) fn holds(&self, table: u64, run: &PersistRun) -> bool {
        let epoch = super::runs::deaths();
        let look = run.seen() != epoch;
        let mut walked = 0;
        for (k, part) in self.0.iter().enumerate() {
            match part {
                RunPart::Delta => {}
                RunPart::Null => {
                    if super::record_at(table + k as u64 * 32).is_some() {
                        return false;
                    }
                }
                RunPart::View { words, view, valid, .. } => {
                    if super::record_at(table + k as u64 * 32) != Some(*words) {
                        return false;
                    }
                    if look {
                        walked += 1;
                        if !super::entry_is_current(words[1], words[2]) {
                            return false;
                        }
                    }
                    if !valid.holds(view) {
                        return false;
                    }
                }
            }
        }
        if look {
            run.saw(epoch);
            super::runs::count(super::runs::WALKED, walked);
        }
        true
    }

    /// Whether every view of the run, made again now, is the descriptor the run was made from and shows what it showed (the
    /// check of `VICTORY_BINDLESS_RUNS=2|4`; true when the parts were not kept to be compared).
    pub(crate) fn same_as_new(&self) -> bool {
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            let Some(views) = views.as_mut() else { return true };
            self.0.iter().all(|part| match part {
                RunPart::View { held: Some(made), .. } => views.same_as_new(made),
                _ => true,
            })
        })
    }
}

struct ListView {
    made: std::sync::Arc<ListMade>,
    /// What is known of it in this recording.
    listed: Listed,
}

impl ListView {
    fn of(made: std::sync::Arc<ListMade>) -> ListView {
        let listed = Listed { kind: made.kind, texture: made.texture, ready: (crate::host::gens::Stamp::NEVER, 0, false), tabled: None };
        ListView { made, listed }
    }
}

/// How a thread keeps buffer views from one recording to the next
/// (`VICTORY_VIEW_CACHE`): by record, with the value of [`crate::shadow::world`] before it was made, which says
/// whether the copy it shows is the one its address is found on still. Bounded: it begins again when its slots or
/// [`Over::FLUSH_MS`] are used up (what it holds holds the host copies it shows, which are let go of when nothing
/// shows them).
struct Over<V> {
    /// By record: the stamp ([`crate::shadow::stamp`]) it was made at, the title addresses its host copy was found
    /// on, and what was made.
    map: std::collections::HashMap<[u32; 3], (u64, (u64, u64), V), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The next slot free of the first [`ListViews::KEEP_SLOTS`] (a view takes two).
    next: u32,
    since: u64,
}

/// What [`Over::find`] says of a record.
enum Found<'a, V> {
    Hit(&'a V),
    /// Made when the copies were others: the slot to make it in again.
    Stale(u32),
    Miss,
}

impl<V> Over<V> {
    /// Milliseconds a view is kept at most.
    const FLUSH_MS: u64 = 500;

    fn new() -> Self {
        Over { map: Default::default(), next: 0, since: 0 }
    }

    fn find(&self, words: &[u32; 3], still: impl Fn(u64, u64, u64) -> bool, slot_of: impl Fn(&V) -> u32) -> Found<'_, V> {
        match self.map.get(words) {
            Some((stamp, (lo, hi), v)) if still(*stamp, *lo, *hi) => Found::Hit(v),
            Some((_, _, v)) => Found::Stale(slot_of(v)),
            None => Found::Miss,
        }
    }

    /// A recording begins at `now` (milliseconds): everything goes if the `slots` are used up or it is old. Whether
    /// it went.
    fn begin(&mut self, now: u64, slots: u32) -> bool {
        if self.map.is_empty() && self.next == 0 {
            self.since = now;
            return false;
        }
        if self.next + 2 <= slots && now.saturating_sub(self.since) < Self::FLUSH_MS {
            return false;
        }
        self.map.clear();
        self.next = 0;
        self.since = now;
        true
    }

    /// Two slots for a view not there yet, of `slots`; none when they are used up.
    fn slots(&mut self, slots: u32) -> Option<u32> {
        let at = self.next;
        (at + 2 <= slots).then(|| {
            self.next += 2;
            at
        })
    }
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
///
/// With `VICTORY_VIEW_CACHE` a buffer view is made once for the next lists too
/// ([`Over`]): the first [`ListViews::KEEP_SLOTS`] slots are theirs, the next
/// [`ListViews::LOCAL_SLOTS`] those of what is made for one recording only,
/// and the last two a view made again to be compared with the one kept
/// (`VICTORY_VIEW_CACHE=2`).
struct ListViews {
    recording: u64,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The records of this recording made as windows only (`VICTORY_BINDLESS_HOST=2`), and the ones that cannot be.
    only: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    no_only: std::collections::HashSet<[u32; 3], std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    over: Over<std::sync::Arc<ListMade>>,
    /// Slots of this recording's own taken so far.
    local: u32,
    /// Since the thread began, for [`view_cache_line`]: found in this recording, kept from before, stale, made (buffer
    /// views, others), compared, differing, begun again; and how much of it [`VIEW_CACHE`] has.
    counts: [u64; 8],
    sent: [u64; 8],
    /// What [`view_cache`] said when this recording began: the whole recording goes by it (the switch may change while
    /// the title runs, `VICTORY_AB`, and the kept views' slots are begun again only by a recording that begins with it).
    mode: u8,
    /// The same for `VICTORY_BINDLESS` ([`super::persist::mode`]): 0 the views are this thread's, 1 they are made once
    /// for all threads and recordings, 2 and each one found is compared with one made again.
    shared: u8,
}

/// [`ListViews::counts`] of all threads, as they are handed over.
static VIEW_CACHE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// What `VICTORY_VIEW_CACHE` says: 0 none (the default), 1 buffer views are kept from one recording to the next, 2 as
/// 1 and each one kept is compared with one made again.
fn view_cache() -> u8 {
    #[cfg(test)]
    {
        let forced = TEST_VIEW_CACHE.load(std::sync::atomic::Ordering::Relaxed);
        if forced != u8::MAX {
            return forced;
        }
    }
    fn mode(text: Option<&str>) -> u8 {
        match text {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    }
    crate::ab::live_value!("VICTORY_VIEW_CACHE", u8, mode)
}

/// The milliseconds [`Over`] counts its age in (a test's own on its thread).
fn view_clock() -> u64 {
    #[cfg(test)]
    if let Some(now) = TEST_VIEW_CLOCK.with(std::cell::Cell::get) {
        return now;
    }
    crate::host::coarse_ms()
}

#[cfg(test)]
thread_local! {
    static TEST_VIEW_CLOCK: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
static TEST_VIEW_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

impl ListViews {
    const KEEP_SLOTS: u32 = 16384;
    const LOCAL_SLOTS: u32 = 8192;
    const SLOTS: u32 = Self::KEEP_SLOTS + Self::LOCAL_SLOTS + 2;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews {
                recording: 0,
                heap,
                step,
                start,
                made: Default::default(),
                only: Default::default(),
                no_only: Default::default(),
                over: Over::new(),
                local: 0,
                counts: [0; 8],
                sent: [0; 8],
                mode: 0,
                shared: 0,
            })
        }
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }

    /// A recording of a list begins on this thread.
    fn begin(&mut self, recording: u64) {
        for ((total, n), sent) in VIEW_CACHE.iter().zip(&self.counts).zip(&mut self.sent) {
            if *n > *sent {
                total.fetch_add(*n - *sent, std::sync::atomic::Ordering::Relaxed);
                *sent = *n;
            }
        }
        self.recording = recording;
        self.made.clear();
        self.only.clear();
        self.no_only.clear();
        self.local = 0;
        self.shared = super::persist::mode();
        // (With the store on it keeps the views: this thread keeps none of its own.)
        self.mode = if self.shared != 0 { 0 } else { view_cache() };
        if self.mode != 0 && self.over.begin(view_clock(), Self::KEEP_SLOTS) {
            self.counts[7] += 1;
        }
        if let Some(store) = shared_made() {
            super::persist::tick(&store.table, view_clock(), &store.next_sweep);
        }
    }

    /// The view the record `words` names, made in this thread's heap (or found there from before), `None` if it is
    /// no view or cannot be made so.
    fn make(&mut self, words: [u32; 3]) -> Option<ListView> {
        let cache = self.mode;
        // (Before anything is looked at: a change after it makes what is made stale at once.)
        let stamp = crate::shadow::stamp();
        let mut again = None;
        let key = super::persist::key(words);
        let store = if self.shared != 0 { shared() } else { None };
        if let Some(store) = store {
            if let Some(found) = store.table.find(key, view_clock()) {
                if found.valid.holds(&found.view) && (self.shared < 2 || self.same_as_new(&found)) {
                    super::persist::count(super::persist::HIT);
                    self.counts[1] += 1;
                    return Some(ListView::of(found));
                }
                // Stale (or not the view made again): it goes, and the view is made in a slot of its own below.
                super::persist::count(super::persist::STALE);
                self.counts[2] += 1;
                store.table.remove_if(key, &found);
            }
        } else if cache != 0 {
            match self.over.find(&words, crate::shadow::still, |m| m.at) {
                Found::Hit(made) => {
                    let made = made.clone();
                    if cache < 2 || self.same_as_new(&made) {
                        self.counts[1] += 1;
                        return Some(ListView::of(made));
                    }
                    again = Some(made.at);
                }
                Found::Stale(at) => again = Some(at),
                Found::Miss => {}
            }
            if again.is_some() {
                self.counts[2] += 1;
            }
        }
        let view = super::view_at(words[1], words[2])?;
        // (A constant buffer's bytes are copied for each draw.)
        if matches!(view, View::Constant(..)) {
            return None;
        }
        let keep = cache != 0 && view_elements(&view).is_some();
        // What the store keeps: a buffer view (as VIEW_CACHE does) and a view of a texture object that has its host
        // copy. (The copy is asked for before the view is made: one made in its place meanwhile has another serial,
        // which is the safe way round.)
        let buffer = view_elements(&view).is_some();
        let copy = match &view {
            View::Shader(resource, _) if store.is_some() && !buffer => {
                let resource = *resource as crate::object::This;
                crate::resource::host_copy(resource).map(|c| (c.serial, shown_level(&c, resource)))
            }
            _ => None,
        };
        let lease = store.filter(|_| buffer || copy.is_some()).and_then(|store| store.table.lease(key));
        let (src, at) = match (&lease, store) {
            (Some(lease), Some(store)) => (store.heap.start(), lease.pair() * 2),
            _ => {
                let at = match again.filter(|_| keep) {
                    Some(at) => at,
                    None => match keep.then(|| self.over.slots(Self::KEEP_SLOTS)).flatten() {
                        Some(at) => at,
                        None => {
                            if self.local + 2 > Self::LOCAL_SLOTS {
                                return None;
                            }
                            let at = Self::KEEP_SLOTS + self.local;
                            self.local += 2;
                            at
                        }
                    },
                };
                (self.start, at)
            }
        };
        let (to, twin_to) = match (&lease, store) {
            (Some(_), Some(store)) => (store.heap.at(at), store.heap.at(at + 1)),
            _ => (self.slot(at), self.slot(at + 1)),
        };
        super::window::clear();
        let kept = make_twinned(&view, to, Some(twin_to))?;
        let valid = lease.is_some().then(|| match copy {
            Some((serial, first)) => {
                // (The first level a texture is shown from may have moved while it was made: not kept then.)
                let now = match &view {
                    View::Shader(resource, _) => {
                        let resource = *resource as crate::object::This;
                        crate::resource::host_copy(resource).map(|c| (c.serial, shown_level(&c, resource)))
                    }
                    _ => None,
                };
                (now == Some((serial, first))).then_some(Valid::Texture { serial, first })
            }
            None => {
                // The addresses its copy was found on: the view's own, and the whole buffer it is of.
                let (mut lo, mut hi) = (u64::MAX, 0u64);
                for (at, len) in [buffer_range(&view), buffer_extent(&view)].into_iter().flatten() {
                    (lo, hi) = (lo.min(at), hi.max(at.saturating_add(len.max(1))));
                }
                if lo >= hi {
                    (lo, hi) = (0, u64::MAX);
                }
                Some(Valid::Buffer { stamp, lo, hi })
            }
        });
        let valid = valid.flatten();
        self.counts[if keep || (store.is_some() && buffer) { 3 } else { 4 }] += 1;
        let texture = is_texture_view(&view);
        super::window::count(if texture { super::window::OTHERS_MADE } else { super::window::BUFFERS_MADE });
        let made = std::sync::Arc::new(ListMade {
            twin: twinned(&view),
            stride_word: view_stride_word(&view),
            kind: crate::draw::view_kind(&view),
            texture,
            view,
            at,
            kept,
            window: super::window::take(),
            src,
            valid: valid.unwrap_or(Valid::Local),
            lease,
        });
        if let (Some(store), Some(_)) = (store, valid) {
            // (If another thread made it first, this one's is this recording's own, and its slot goes back when the
            // recording lets go of it.)
            if store.table.publish(key, &made, view_clock()) {
                super::persist::count(super::persist::MADE);
            }
        }
        // (Only one that lies in the part of the heap that is kept.)
        if keep && at < Self::KEEP_SLOTS {
            // The addresses its copy was found on: the view's own, and the whole buffer it is of.
            let (mut lo, mut hi) = (u64::MAX, 0u64);
            for (at, len) in [buffer_range(&made.view), buffer_extent(&made.view)].into_iter().flatten() {
                (lo, hi) = (lo.min(at), hi.max(at.saturating_add(len.max(1))));
            }
            if lo >= hi {
                (lo, hi) = (0, u64::MAX);
            }
            self.over.map.insert(words, (stamp, (lo, hi), made.clone()));
        }
        Some(ListView::of(made))
    }

    /// The record `words` names as a window only: it is a buffer view with a window (the bytes its raw twin
    /// shows), and nothing is made for it. None: it is not, and the caller makes it.
    fn make_only(&mut self, words: [u32; 3]) -> Option<ListView> {
        let view = super::view_at(words[1], words[2])?;
        if matches!(view, View::Constant(..)) || is_texture_view(&view) {
            return None;
        }
        super::window::clear();
        super::window::set_only(true);
        // (Slots the made view would take; none is written.)
        let scratch = Self::KEEP_SLOTS + Self::LOCAL_SLOTS;
        let made = make_twinned(&view, self.slot(scratch), Some(self.slot(scratch + 1)));
        super::window::set_only(false);
        made?;
        let window = super::window::take()?;
        let made = std::sync::Arc::new(ListMade {
            twin: false,
            stride_word: view_stride_word(&view),
            kind: crate::draw::view_kind(&view),
            texture: false,
            view,
            at: u32::MAX,
            kept: None,
            window: Some(window),
            src: self.start,
            valid: Valid::Local,
            lease: None,
        });
        Some(ListView::of(made))
    }

    /// Whether a view made again now is the descriptor that was kept (and shows what it showed): the one kept is as
    /// it is for what `crate::shadow::world` says, and this says whether that was all.
    fn same_as_new(&mut self, made: &ListMade) -> bool {
        use windows::core::Interface;
        let scratch = Self::KEEP_SLOTS + Self::LOCAL_SLOTS;
        self.counts[5] += 1;
        let shared = made.lease.is_some();
        if shared {
            super::persist::count(super::persist::COMPARED);
        }
        let fresh = make_twinned(&made.view, self.slot(scratch), Some(self.slot(scratch + 1)));
        let step = self.step.min(64);
        let (mut a, mut b) = ([0u8; 64], [0u8; 64]);
        let alike = fresh
            .as_ref()
            .is_some_and(|fresh| fresh.as_ref().map(Interface::as_raw) == made.kept.as_ref().map(Interface::as_raw))
            // (The raw twin is written only for the views that have one.)
            && (0..if made.twin { 2 } else { 1 }).all(|i| {
                crate::host::read_into((made.src + (made.at + i) as usize * self.step) as *const u8, &mut a[..step])
                    && crate::host::read_into(self.slot(scratch + i).ptr as *const u8, &mut b[..step])
                    && a[..step] == b[..step]
            });
        if !alike {
            self.counts[6] += 1;
            if shared {
                super::persist::count(super::persist::DIFFERING);
            }
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                tracing::warn!(
                    view = ?made.view,
                    shared,
                    "a view kept from an earlier list is not the one made now (VICTORY_VIEW_CACHE=2, VICTORY_BINDLESS=2)"
                );
            }
        }
        alike
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views.made.get(&words).or_else(|| views.only.get(&words)).map(|m| m.made.view.clone())
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording) {
            if let Some(made) = views.made.get_mut(&words) {
                made.listed = listed;
            } else if let Some(made) = views.only.get_mut(&words) {
                made.listed = listed;
            }
        }
    });
}

/// With the frame line: what [`ListViews`] did per frame over `frames`.
pub(crate) fn view_cache_line(frames: f64) {
    let [local, kept, stale, buffers, others, checked, differing, flushes] =
        [0, 1, 2, 3, 4, 5, 6, 7].map(|i| VIEW_CACHE[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let asked = kept + stale + buffers;
    if local + asked + others == 0.0 {
        return;
    }
    tracing::info!(
        "views of lists' tables per frame (VICTORY_VIEW_CACHE={}): {:.0} found in the recording, {:.0} buffer views found from \
         earlier recordings ({:.0}% of the {:.0} asked for; {:.0} stale), {:.0} buffer views and {:.0} others made, {:.0} compared with \
         one made again ({:.0} differing), {:.1} times it began again",
        view_cache(),
        local / frames,
        kept / frames,
        if asked > 0.0 { 100.0 * kept / asked } else { 0.0 },
        asked / frames,
        stale / frames,
        buffers / frames,
        others / frames,
        checked / frames,
        differing / frames,
        flushes / frames
    );
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

#[cfg(test)]
mod bake_flip_tests {
    use super::*;

    #[test]
    fn pending_list_flips_promote_once_and_clean_up() {
        let heap = 0xdead_beefusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id: id1,
                origin: (1, 1),
                flip: Flip { after: 0, heap, index: 7, handle: 0, key: 11, late: Some(1) },
            });
            pending.push(PendingListFlip {
                id: id2,
                origin: (2, 1),
                flip: Flip { after: 0, heap, index: 8, handle: 0, key: 12, late: Some(1) },
            });
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        let taken = take_pending_list_flip(id1).expect("id1 should be present");
        assert_eq!(taken.index, 7);
        assert!(take_pending_list_flip(id1).is_none(), "second take must be a no-op");
        remove_pending_list_flip(id2);
        assert!(take_pending_list_flip(id2).is_none(), "removed entry must be gone");
    }

    #[test]
    fn deferred_flip_closure_keeps_pending_entry_alive_until_called_or_dropped() {
        let heap = 0xcafe_babeusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            for (id, idx) in [(id1, 10), (id2, 11)] {
                pending.push(PendingListFlip {
                    id,
                    origin: (3, 1),
                    flip: Flip { after: 0, heap, index: idx, handle: 0, key: 20, late: Some(1) },
                });
            }
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        struct TestGuard(u64);
        impl TestGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for TestGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let make_cb = |id: u64| -> Box<dyn Fn() -> Option<u32> + Send + 'static> {
            let guard = TestGuard(id);
            Box::new(move || take_pending_list_flip(guard.id()).map(|f| f.index))
        };
        let cb1 = make_cb(id1);
        let cb2 = make_cb(id2);
        // Must still be present after make_cb returns (guard moved, not dropped).
        assert_eq!(cb1(), Some(10));
        assert_eq!(cb1(), None);
        drop(cb2);
        assert!(take_pending_list_flip(id2).is_none(), "dropping uncalled closure cleans up entry");
    }
}

#[cfg(test)]
mod view_cache_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn a_view_found_again_is_a_hit_until_the_copies_change() {
        let mut over: Over<u32> = Over::new();
        let words = [1, 2, 3];
        let holds = |now: u64| move |stamp: u64, _: u64, _: u64| stamp == now;
        assert!(matches!(over.find(&words, holds(7), |&at| at), Found::Miss));
        let at = over.slots(8).unwrap();
        over.map.insert(words, (7, (0, u64::MAX), at));
        assert!(matches!(over.find(&words, holds(7), |&at| at), Found::Hit(&0)));
        // Another record is no hit, and the copies being others makes it stale, with its slot to make it in again.
        assert!(matches!(over.find(&[1, 2, 4], holds(7), |&at| at), Found::Miss));
        assert!(matches!(over.find(&words, holds(8), |&at| at), Found::Stale(0)));
        // By range: what changed elsewhere does not make it stale, what changed in its range does.
        over.map.insert(words, (7, (1000, 2000), at));
        let log = crate::changes::ChangeLog::new();
        let stamp = log.stamp();
        over.map.insert(words, (stamp, (1000, 2000), at));
        log.log(5000, 6000);
        let in_range = |stamp: u64, lo: u64, hi: u64| !log.changed_since(stamp, lo, hi);
        assert!(matches!(over.find(&words, in_range, |&at| at), Found::Hit(_)));
        log.log(1500, 1501);
        assert!(matches!(over.find(&words, in_range, |&at| at), Found::Stale(0)));
    }

    #[test]
    fn views_take_two_slots_each_until_they_are_used_up() {
        let mut over: Over<u32> = Over::new();
        let got: Vec<Option<u32>> = (0..4).map(|_| over.slots(6)).collect();
        assert_eq!(got, [Some(0), Some(2), Some(4), None]);
        assert_eq!(over.slots(7), None);
        assert_eq!(over.slots(8), Some(6));
    }

    #[test]
    fn it_begins_again_when_old_or_full_and_not_before() {
        let mut over: Over<u32> = Over::new();
        // Nothing kept: nothing to begin again, the clock starts.
        assert!(!over.begin(1000, 8));
        let at = over.slots(8).unwrap();
        over.map.insert([1, 2, 3], (7, (0, u64::MAX), at));
        assert!(!over.begin(1000 + Over::<u32>::FLUSH_MS - 1, 8));
        assert_eq!(over.map.len(), 1);
        // Old.
        assert!(over.begin(1000 + Over::<u32>::FLUSH_MS, 8));
        assert!(over.map.is_empty());
        assert_eq!(over.slots(8), Some(0));
        // Full (the slots left are fewer than a view's).
        over.map.insert([1, 2, 3], (7, (0, u64::MAX), 0));
        for _ in 0..3 {
            over.slots(8);
        }
        assert!(over.begin(1000 + Over::<u32>::FLUSH_MS + 1, 8));
        assert_eq!(over.next, 0);
    }

    /// On the host GPU: a buffer view kept from the first recording is the one of the second (compared with a view
    /// made again by mode 2), and a change in the copies makes it again.
    #[test]
    fn a_buffer_view_is_kept_from_one_recording_to_the_next() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[10, 1, 0, 0, 64, 0, 0, 0, 0, 0]);
        (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, View::Placed(true, resource, desc));
        let words = [slot_mem[0], slot_mem[1], slot_mem[2]];
        let s = heap.dynamic(4).unwrap();

        let counts = || LIST_VIEWS.with(|v| v.borrow().as_ref().unwrap().counts);
        // The state of the copies and the clock are this test's own: tests on other threads change the real ones.
        crate::shadow::pin_world_for_test(Some(100));
        TEST_VIEW_CLOCK.with(|c| c.set(Some(1000)));
        TEST_VIEW_CACHE.store(2, Relaxed);
        // (Recording numbers of this test alone.)
        let made = heap.make_listed(0xcafe_0001, words, s, false).is_some();
        assert!(heap.make_listed(0xcafe_0001, words, s + 1, false).is_some() == made);
        assert!(heap.make_listed(0xcafe_0002, words, s + 2, false).is_some() == made);
        let c = counts();
        TEST_VIEW_CACHE.store(u8::MAX, Relaxed);
        if !made {
            // The view did not make on this adapter: nothing to keep.
            crate::shadow::pin_world_for_test(None);
            return;
        }
        // One made, one found in its recording, one kept from the one before and compared with one made again.
        assert_eq!((c[0], c[1], c[2], c[3], c[5], c[6]), (1, 1, 0, 1, 1, 0), "{c:?}");

        // The copies are others: made again (in the same slot), not kept.
        TEST_VIEW_CACHE.store(1, Relaxed);
        crate::shadow::pin_world_for_test(Some(101));
        assert!(heap.make_listed(0xcafe_0003, words, s + 3, false).is_some());
        let c = counts();
        TEST_VIEW_CACHE.store(u8::MAX, Relaxed);
        crate::shadow::pin_world_for_test(None);
        assert_eq!((c[1], c[2], c[3], c[7]), (1, 1, 2, 0), "{c:?}");
    }
}

#[cfg(test)]
mod bindless_tests {
    use super::*;

    /// A buffer view of memory the title placed: the record words that name it, and the view.
    fn placed_buffer(addr: u64) -> ([u32; 3], View) {
        let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[10, 1, 0, 0, 64, 0, 0, 0, 0, 0]);
        (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
        let view = View::Placed(true, resource, desc);
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, view.clone());
        ([slot_mem[0], slot_mem[1], slot_mem[2]], view)
    }

    /// What a view of a record is made of in this thread's recordings: made, found (kept from before), stale, compared,
    /// differing.
    fn counts() -> [u64; 8] {
        LIST_VIEWS.with(|v| v.borrow().as_ref().map_or([0; 8], |v| v.counts))
    }

    #[test]
    fn what_a_descriptor_stands_for_holds_while_the_copies_do() {
        let (_, view) = placed_buffer(0x7000_0000);
        crate::shadow::pin_world_for_test(Some(100));
        let buffer = Valid::Buffer { stamp: 100, lo: 0, hi: u64::MAX };
        assert!(buffer.holds(&view));
        crate::shadow::pin_world_for_test(Some(101));
        assert!(!buffer.holds(&view));
        crate::shadow::pin_world_for_test(None);
        // Made for one recording only: never found again. A texture's is of a view of a texture.
        assert!(!Valid::Local.holds(&view));
        assert!(!Valid::Texture { serial: 1, first: u32::MAX }.holds(&view));
    }

    /// On the host GPU: the arena of runs is the end of the dynamic slots, and no table made as before is given a slot of it.
    #[test]
    fn the_arena_of_runs_is_apart_from_the_slots_tables_are_made_in() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some(arena) = heap.run_arena() else {
            return; // too few dynamic slots to spare
        };
        let (first, size) = (arena.first(), arena.size());
        assert!(first >= heap.count() && first + size == heap.count() + heap.dynamic);
        assert!(std::sync::Arc::ptr_eq(arena, heap.run_arena().unwrap()), "made once");
        let run = arena.alloc(6).unwrap();
        assert!((first..first + size).contains(&run));
        // Everything the heap gives is below the arena, in as many pieces as it has room for.
        let mut taken = 0;
        while let Some(at) = heap.dynamic(4096) {
            assert!(at + 4096 <= first, "slot {at} is in the arena that starts at {first}");
            taken += 4096;
        }
        assert!(taken + 4096 + size >= heap.dynamic, "{taken} of {}", heap.dynamic);
        assert_eq!(heap.run_arena_stats(), Some((6, size)));
    }

    /// On the host GPU: the ring's region is a block of dynamic slots just below the arena of runs, nothing the heap gives is in
    /// it, a class grows into it once and a call slot's slices are where the layout says, in memory a thread may write.
    #[test]
    fn the_ring_of_constant_buffers_is_apart_and_its_call_slots_are_made_once() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let (Some(arena), Some(ring)) = (heap.run_arena(), heap.ring()) else {
            return; // too few dynamic slots to spare
        };
        let (first, size) = (ring.first(), ring.size());
        assert!(first >= heap.count() && first + size == arena.first(), "the ring ends where the arena begins");
        assert!(std::ptr::eq(ring, heap.ring().unwrap()), "made once");
        let grown = std::cell::Cell::new(0);
        let take = |sizes: &[u32]| {
            ring.pool
                .take(sizes, |layout, n| {
                    grown.set(grown.get() + 1);
                    super::super::ring::grow(&heap, ring, layout, n)
                })
                .ok()
        };
        let Some(a) = take(&[100, 1000]) else {
            return; // no upload buffer here
        };
        assert!((first..first + size).contains(&a.first()));
        // The slices: the sizes rounded to 256, one after the other, in memory the host can write.
        assert_eq!(a.dst(1) as usize - a.dst(0) as usize, 256);
        // SAFETY: the call slot's own slices of a persistent upload buffer, 256 + 1024 bytes.
        unsafe {
            a.dst(0).write_bytes(0xAB, 100);
            a.dst(1).write_bytes(0xCD, 1000);
        }
        let b = take(&[100, 1000]).unwrap();
        assert_ne!(a.first(), b.first());
        assert_eq!(grown.get(), 1, "the class grew once for both");
        // Everything the heap gives is below the ring.
        let mut taken = 0;
        while let Some(at) = heap.dynamic(4096) {
            assert!(at + 4096 <= first, "slot {at} is in the ring that starts at {first}");
            taken += 4096;
        }
        assert!(taken + 4096 + size + arena.size() >= heap.dynamic, "{taken} of {}", heap.dynamic);
        let (used, total, bytes) = heap.ring_stats().unwrap();
        assert_eq!(total, size);
        assert!(used >= 4 && bytes > 0);
    }

    /// A run holds while the records of its table are the ones it was made from, the copies its descriptors were found on are
    /// the same and no entry of it was freed; the slots of its delta are never looked at.
    #[test]
    fn a_run_holds_while_its_records_and_what_they_were_made_for_do() {
        let (words, view) = placed_buffer(0x7100_0000);
        crate::shadow::pin_world_for_test(Some(100));
        let arena = std::sync::Arc::new(super::super::runs::Arena::new(1000, 64));
        let at = arena.alloc(3).unwrap();
        let parts = RunParts(vec![
            RunPart::View { words, view, valid: Valid::Buffer { stamp: 100, lo: 0, hi: u64::MAX }, held: None },
            RunPart::Null,
            RunPart::Delta,
        ]);
        let run = PersistRun::new(arena, at, 3, Some(parts));
        let parts = run.parts.as_ref().unwrap();
        let mut table = [0u32; 3 * 8];
        table[..3].copy_from_slice(&words);
        let at = |t: &[u32; 24]| t.as_ptr() as u64;
        assert!(parts.holds(at(&table), &run));
        // The delta's slot is the call's own.
        table[2 * 8..2 * 8 + 3].copy_from_slice(&[7, 8, 9]);
        assert!(parts.holds(at(&table), &run));
        // A record where there was none, another record where the view was, a copy changed.
        let mut other = table;
        other[8..11].copy_from_slice(&words);
        assert!(!parts.holds(at(&other), &run));
        let mut other = table;
        other[1] += 1;
        assert!(!parts.holds(at(&other), &run));
        crate::shadow::pin_world_for_test(Some(101));
        assert!(!parts.holds(at(&table), &run));
        crate::shadow::pin_world_for_test(None);
    }

    /// A run looks at its entries again after the title freed one, and not before.
    #[test]
    fn a_run_is_looked_at_again_when_the_title_freed_a_view_of_it() {
        // A view of a resource that is a table entry (not a view the record holds whole).
        let mut slot = [0u32; 8];
        let resource = 0x00de_ad00usize + 1;
        crate::descriptor::record(slot.as_mut_ptr() as u64, View::Shader(resource, None));
        let words = [slot[0], slot[1], slot[2]];
        assert!(crate::descriptor::entry_is_current(words[1], words[2]));
        crate::shadow::pin_world_for_test(Some(100));
        let arena = std::sync::Arc::new(super::super::runs::Arena::new(1000, 64));
        let at = arena.alloc(1).unwrap();
        let parts = RunParts(vec![RunPart::View {
            words,
            view: View::Shader(resource, None),
            valid: Valid::Buffer { stamp: 100, lo: 0, hi: u64::MAX },
            held: None,
        }]);
        let run = PersistRun::new(arena, at, 1, Some(parts));
        let parts = run.parts.as_ref().unwrap();
        let table = slot.as_ptr() as u64;
        assert!(parts.holds(table, &run));
        // Freed: another epoch, so the next find looks, sees the generation moved on, and the run is stale.
        crate::descriptor::forget(resource);
        assert!(!crate::descriptor::entry_is_current(words[1], words[2]));
        assert!(run.seen() < super::super::runs::deaths());
        assert!(!parts.holds(table, &run));
        crate::shadow::pin_world_for_test(None);
    }

    /// On the host GPU: a view is made once for every thread and recording; it is made again when the copies it was found
    /// on change and when the title freed its resource; and a slot a recording holds is not given to another view.
    #[test]
    fn a_view_is_made_once_for_all_threads_and_recordings() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let memory = vec![0u64; 1 << 11];
        let (words, _) = placed_buffer((memory.as_ptr() as u64).next_multiple_of(4096));
        let s = heap.dynamic(8).unwrap();
        crate::shadow::pin_world_for_test(Some(100));
        super::super::persist::TEST_MODE.with(|m| m.set(Some(2)));

        // Recording 1 makes it, recording 2 finds it and compares it with one made again.
        let made = heap.make_listed(0xb1d0_0001, words, s, false).is_some();
        if !made {
            // The view did not make on this adapter: nothing to keep.
            return;
        }
        assert_eq!(counts()[1], 0);
        assert_eq!(counts()[3], 1, "{:?}", counts());
        assert!(heap.make_listed(0xb1d0_0002, words, s + 1, false).is_some());
        let c = counts();
        assert_eq!((c[1], c[3], c[5], c[6]), (1, 1, 1, 0), "{c:?}");

        // Another thread (its own views: nothing of the first's) finds the same descriptor without making one.
        let other = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    crate::shadow::pin_world_for_test(Some(100));
                    super::super::persist::TEST_MODE.with(|m| m.set(Some(1)));
                    assert!(heap.make_listed(0xb1d0_0003, words, s + 2, false).is_some());
                    counts()
                })
                .join()
                .unwrap()
        });
        assert_eq!((other[1], other[3]), (1, 0), "{other:?}");

        // The copies it was found on changed: stale, made again (and a recording that holds the old one keeps its slot).
        crate::shadow::pin_world_for_test(Some(101));
        let before = counts();
        assert!(heap.make_listed(0xb1d0_0004, words, s + 3, false).is_some());
        let c = counts();
        assert_eq!((c[1] - before[1], c[2] - before[2], c[3] - before[3]), (0, 1, 1), "{c:?}");
        assert!(heap.make_listed(0xb1d0_0005, words, s + 4, false).is_some());
        assert_eq!(counts()[1] - before[1], 1);

        // The title freed the resource the view was of: the next recording makes it again.
        let before = counts();
        forget_shared(&[(words[1], words[2])]);
        assert!(heap.make_listed(0xb1d0_0006, words, s + 5, false).is_some());
        let c = counts();
        assert_eq!((c[1] - before[1], c[3] - before[3]), (0, 1), "{c:?}");
        crate::shadow::pin_world_for_test(None);
        super::super::persist::TEST_MODE.with(|m| m.set(None));
    }
}

#[cfg(test)]
mod batched_copy_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    /// The descriptors of a table's views copied together are those copied one by one.
    #[test]
    fn copies_held_and_made_together_are_the_copies_made_one_by_one() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[10, 1, 0, 0, 64, 0, 0, 0, 0, 0]);
        (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, View::Placed(true, resource, desc));
        let words = [slot_mem[0], slot_mem[1], slot_mem[2]];
        let s = heap.dynamic(4).unwrap();
        let recording = 0xbeef_0001;
        if heap.make_listed(recording, words, s, false).is_none() {
            return; // the view does not make on this adapter
        }
        let before = BATCHED[1].load(Relaxed);
        copies_hold(true);
        // (The second ask in the recording copies the descriptor of the first.)
        let held = heap.make_listed(recording, words, s + 1, false).is_some() && heap.make_listed(recording, words, s + 2, false).is_some();
        copies_flush();
        copies_hold(false);
        assert!(held);
        assert!(BATCHED[1].load(Relaxed) > before, "one call for the copies of the two slots");
        let bytes = |i: u32| {
            let mut b = [0u8; 32];
            crate::host::read_into(heap.cpu(i).ptr as *const u8, &mut b).then_some(b)
        };
        if let (Some(a), Some(b), Some(c)) = (bytes(s), bytes(s + 1), bytes(s + 2)) {
            assert_eq!(a, b);
            assert_eq!(a, c);
        }
        // Nothing is left held: the next copy is made at once.
        assert!(COPIES.with(|c| c.borrow().1.is_empty()));
    }
}

#[cfg(test)]
mod keep_fast_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;

    fn buffer() -> Option<ID3D12Resource> {
        Some(host()?.shared_buffer(256)?.0)
    }

    /// A slot that shows the resource already does not take another hold on it, with the lock or without; and a
    /// slot given another lets go of the first (to be retired).
    #[test]
    fn a_slot_that_shows_the_resource_takes_no_other_hold() {
        TEST_KEEP_FAST.store(true, Relaxed);
        let (Some(heap), Some(a), Some(b)) = (HostHeap::new(false, 8), buffer(), buffer()) else {
            return; // no host GPU
        };
        let before = crate::host::references(&a);
        heap.keep_ref(3, &Some(a.clone()));
        let held = crate::host::references(&a);
        assert_eq!(held, before + 1);
        // Again, by reference and by value (the value is the caller's own hold, which goes at the end of the call).
        heap.keep_ref(3, &Some(a.clone()));
        heap.keep(3, Some(a.clone()));
        assert_eq!(crate::host::references(&a), held);
        assert_eq!(heap.kept_in(3).map(|r| r.as_raw()), Some(a.as_raw()));
        assert!(heap.shows_already(3, a.as_raw() as usize));
        assert!(!heap.shows_already(3, b.as_raw() as usize));
        // Another resource: the first is let go of by the slot, and the fast look follows.
        heap.keep_ref(3, &Some(b.clone()));
        assert!(heap.shows_already(3, b.as_raw() as usize));
        assert!(!heap.shows_already(3, a.as_raw() as usize));
        assert_eq!(heap.kept_in(3).map(|r| r.as_raw()), Some(b.as_raw()));
        // Nothing: the slot is empty.
        heap.keep(3, None);
        assert!(heap.shows_already(3, 0));
        assert!(heap.kept_in(3).is_none());
        // A slot nobody wrote shows nothing.
        assert!(heap.shows_already(4, 0));
        assert!(!heap.shows_already(4, a.as_raw() as usize));
    }

    /// `VICTORY_STEP_VIEWS`: slots made by a thread inside a retire scope show what slots made outside one show (the
    /// same buffer, the same hold on it), and what they gave up is not more than they held.
    #[test]
    fn slots_made_in_a_retire_scope_show_what_the_others_show() {
        let (Some(heap), Some(a), Some(b)) = (HostHeap::new(false, 16), buffer(), buffer()) else {
            return; // no host GPU
        };
        // SAFETY: live buffers.
        let (ga, gb) = unsafe { (a.GetGPUVirtualAddress(), b.GetGPUVirtualAddress()) };
        let (held_a, held_b) = (Some(a.clone()), Some(b.clone()));
        for slot in 0..16u32 {
            heap.constant_at_held(slot, &a, &held_a, ga, 256);
        }
        let before = crate::host::references(&a);
        for slot in 0..8u32 {
            heap.constant_at_held(slot, &b, &held_b, gb, 256);
        }
        {
            let _scope = crate::host::retire_scope();
            for slot in 8..16u32 {
                heap.constant_at_held(slot, &b, &held_b, gb, 256);
            }
        }
        for slot in 0..16u32 {
            assert_eq!(heap.kept_in(slot).map(|r| r.as_raw()), Some(b.as_raw()), "slot {slot}");
        }
        // The holds on the first went to the line of retired objects (or were dropped at once, nothing running): none is made.
        assert!(crate::host::references(&a) <= before);
        // And a slot made again with the same buffer in a scope takes no hold and retires nothing.
        let held = crate::host::references(&b);
        {
            let _scope = crate::host::retire_scope();
            heap.constant_at_held(3, &b, &held_b, gb, 256);
        }
        assert_eq!(crate::host::references(&b), held);
    }

    /// Threads that write the same slots with the same two resources: each slot ends as one of the writes left it, and what
    /// is looked at without the lock is what the slot holds.
    #[test]
    fn slots_written_by_threads_agree_with_what_is_looked_at_without_the_lock() {
        TEST_KEEP_FAST.store(true, Relaxed);
        let (Some(heap), Some(a), Some(b)) = (HostHeap::new(false, 8), buffer(), buffer()) else {
            return; // no host GPU
        };
        let ours = [Some(a.clone()), Some(b.clone()), None];
        std::thread::scope(|s| {
            for t in 0..4usize {
                let (heap, ours) = (&heap, &ours);
                s.spawn(move || {
                    for i in 0..4000usize {
                        let slot = ((i * 7 + t) % 8) as u32;
                        let r = &ours[(i + t) % 3];
                        if i % 2 == 0 {
                            heap.keep_ref(slot, r);
                        } else {
                            heap.keep(slot, r.clone());
                        }
                    }
                });
            }
        });
        for slot in 0..8u32 {
            let held = heap.kept_in(slot).map_or(0, |r| r.as_raw() as usize);
            assert!([0, a.as_raw() as usize, b.as_raw() as usize].contains(&held));
            assert!(heap.shows_already(slot, held), "slot {slot}");
        }
    }
}

#[cfg(test)]
mod lifetimes_tests {
    use super::*;
    use crate::descriptor::lifetimes;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use windows::core::Interface;

    fn buffer() -> Option<ID3D12Resource> {
        Some(host()?.shared_buffer(256)?.0)
    }

    /// One test at a time uses the process's registry of shown resources (FLAKY9): a sweep of the registry that another test
    /// makes between this one's `register` and its store of the slot lets go of the resource and takes the hold again
    /// ("one hold for eight slots": the retired hold is still counted), as it may for the title (`Core::show` repairs it).
    static REGISTRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn registry_alone() -> std::sync::MutexGuard<'static, ()> {
        REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A heap made as `VICTORY_LIST_LIFETIMES=1` makes it, and two buffers.
    fn heap_and_buffers() -> Option<(HostHeap, ID3D12Resource, ID3D12Resource)> {
        lifetimes::force_enabled(Some(true));
        let made = (HostHeap::new(false, 8), buffer(), buffer());
        lifetimes::force_enabled(None);
        let (heap, a, b) = (made.0?, made.1?, made.2?);
        assert!(heap.showing.is_some());
        Some((heap, a, b))
    }

    /// The point of it: eight slots that show a buffer take one hold of it between them, by whichever way they are
    /// written, and the hold is the process's, let go of when no slot of any heap shows it.
    #[test]
    fn slots_take_no_hold_of_their_own() {
        let _alone = registry_alone();
        let Some((heap, a, b)) = heap_and_buffers() else {
            return; // no host GPU
        };
        let before = crate::host::references(&a);
        for slot in 0..8 {
            heap.keep_ref(slot, &Some(a.clone()));
        }
        let held = crate::host::references(&a);
        assert_eq!(held, before + 1, "one hold for eight slots");
        heap.keep(3, Some(a.clone()));
        heap.keep_borrowed(4, &a);
        heap.keep_ref(5, &Some(a.clone()));
        assert_eq!(crate::host::references(&a), held);
        assert_eq!(heap.kept_in(3).map(|r| r.as_raw()), Some(a.as_raw()));
        assert!(heap.holds(3) && !heap.holds(9));
        // Another one in some of the slots: the first is still shown by the others.
        for slot in 0..4 {
            heap.keep_ref(slot, &Some(b.clone()));
        }
        lifetimes::registry().sweep();
        assert!(lifetimes::registry().pinned(a.as_raw() as usize).is_some());
        assert_eq!(heap.kept_in(0).map(|r| r.as_raw()), Some(b.as_raw()));
        assert_eq!(heap.kept_in(5).map(|r| r.as_raw()), Some(a.as_raw()));
        // Nothing in the rest: the process lets go of the first.
        for slot in 4..8 {
            heap.keep(slot, None);
        }
        assert!(!heap.holds(6));
        lifetimes::registry().sweep();
        assert!(lifetimes::registry().pinned(a.as_raw() as usize).is_none());
        assert!(lifetimes::registry().pinned(b.as_raw() as usize).is_some());
        // The heap goes: so does the hold on the second.
        drop(heap);
        lifetimes::registry().sweep();
        assert!(lifetimes::registry().pinned(b.as_raw() as usize).is_none());
    }

    /// Threads that write the same slots while a sweep runs over and over: what a slot shows is always held.
    #[test]
    fn slots_written_by_threads_while_the_sweep_runs_stay_held() {
        let _alone = registry_alone();
        let Some((heap, a, b)) = heap_and_buffers() else {
            return; // no host GPU
        };
        let ours = [Some(a.clone()), Some(b.clone()), None];
        let writing = AtomicBool::new(true);
        std::thread::scope(|s| {
            s.spawn(|| {
                while writing.load(SeqCst) {
                    lifetimes::registry().sweep();
                    std::thread::yield_now();
                }
            });
            let writers: Vec<_> = (0..4usize)
                .map(|t| {
                    let (heap, ours) = (&heap, &ours);
                    s.spawn(move || {
                        for i in 0..4000usize {
                            let slot = ((i * 7 + t) % 8) as u32;
                            let r = &ours[(i + t) % 3];
                            if i % 2 == 0 {
                                heap.keep_ref(slot, r);
                            } else {
                                heap.keep(slot, r.clone());
                            }
                        }
                    })
                })
                .collect();
            for w in writers {
                w.join().unwrap();
            }
            writing.store(false, SeqCst);
        });
        for slot in 0..8u32 {
            let shown = heap.showing.as_ref().map_or(0, |w| w.raw(slot as usize));
            assert!([0, a.as_raw() as usize, b.as_raw() as usize].contains(&shown));
            if shown != 0 {
                assert!(lifetimes::registry().pinned(shown).is_some(), "slot {slot} shows what nothing holds");
                assert_eq!(heap.kept_in(slot).map(|r| r.as_raw() as usize), Some(shown));
            }
        }
    }
}

#[cfg(test)]
mod clear_tests {
    use super::*;

    /// A view the title clears must be unordered access and, of a buffer, not structured: the host's
    /// clear of anything else is refused by the debug layer and fails on WARP.
    #[test]
    fn only_unordered_access_views_that_are_not_structured_buffers_are_cleared() {
        const BUFFER: u32 = 1;
        let mut buffer_resource = [0u32; 14];
        buffer_resource[0] = BUFFER;
        buffer_resource[4] = 256;
        let texture_resource: [u32; 14] = [3, 0, 0, 0, 4, 0, 4, 1 | 1 << 16, 28, 1, 0, 0, 4, 0];
        // Format, dimension (1 buffer, 4 2D texture), then the buffer's first element (two words),
        // elements, stride and flags.
        let raw = [39, 1, 0, 0, 16, 0, 0, 0, 1, 0];
        let typed = [42, 1, 0, 0, 16, 0, 0, 0, 0, 0];
        let structured = [0, 1, 0, 0, 16, 16, 0, 0, 0, 0];
        let texture_view = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        let placed = |unordered: bool, resource: [u32; 14], words: [u32; 10]| {
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&words);
            View::Placed(unordered, resource, desc)
        };

        // Not unordered access.
        assert!(!is_clearable_uav(&View::Constant(0x1000, 256)));
        assert!(!is_clearable_uav(&View::Shader(0, Some(raw))));
        assert!(!is_clearable_uav(&View::Sampler([0; 13])));
        assert!(!is_clearable_uav(&View::ConsoleSampler([0; 27])));
        assert!(!is_clearable_uav(&placed(false, buffer_resource, raw)));
        assert!(!is_clearable_uav(&placed(false, texture_resource, texture_view)));
        assert!(!is_clearable_uav(&View::Unordered(0, 0, Some(raw))));
        // Structured, or of a kind the resource is not.
        assert!(!is_clearable_uav(&placed(true, buffer_resource, structured)));
        assert!(!is_clearable_uav(&placed(true, buffer_resource, texture_view)));
        assert!(!is_clearable_uav(&placed(true, texture_resource, raw)));
        // The ones that can be: raw and typed buffers, textures.
        assert!(is_clearable_uav(&placed(true, buffer_resource, raw)));
        assert!(is_clearable_uav(&placed(true, buffer_resource, typed)));
        assert!(is_clearable_uav(&placed(true, texture_resource, texture_view)));

        let buffer = crate::resource::test_buffer(256);
        assert!(!is_clearable_uav(&View::Unordered(buffer as usize, 0, None)));
        assert!(!is_clearable_uav(&View::Unordered(buffer as usize, 0, Some(structured))));
        assert!(!is_clearable_uav(&View::Unordered(buffer as usize, 0, Some(texture_view))));
        assert!(is_clearable_uav(&View::Unordered(buffer as usize, 0, Some(raw))));
        assert!(is_clearable_uav(&View::Unordered(buffer as usize, 0, Some(typed))));
        let release = |o: crate::object::This| crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(o, 0x10)(o);
        assert_eq!(release(buffer), 0);
    }
}

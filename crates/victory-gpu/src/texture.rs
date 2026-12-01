//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;
pub(crate) mod bake7;
pub(crate) mod levels;
pub(crate) mod ranges;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// A buffer of its own, or the block [`Staging::piece`] is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// Made while the pass recorded the upload of a texture picked by index (`PICKING`), whatever [`once`] says of it:
    /// the pass lets go of it when the upload is recorded, so that the one refresh the list's submission makes is the
    /// only look (`bake7`).
    picked: bool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// With `VICTORY_UPLOAD_HELD_ONLY=1` (GPU1): what the last recording of
    /// the upload judged, and the levels it recorded a copy for (a bit a
    /// level; `u32::MAX`: all, as before). The detiling that follows goes by
    /// the same judgement, so a level that was not recorded is not the
    /// title's there either.
    rec_judged: [std::sync::atomic::AtomicU64; 2],
    rec_mask: std::sync::atomic::AtomicU32,
    rec_on: std::sync::atomic::AtomicBool,
    /// With `VICTORY_UPLOAD_RANGES=1` (TEXUP1): the bytes of title memory the levels of `rec_mask` take, what
    /// the texture pass counts against its budget (`staged`).
    rec_bytes: std::sync::atomic::AtomicU64,
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// With `waiting`: the cap on levels' tiles that upload was made under
    /// ([`crate::resource::level_cap`]); it is recorded again when the card
    /// takes more ([`crate::resource::may_retry`]).
    waiting_cap: std::sync::atomic::AtomicU64,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
    /// What a refresh of it took lately, in microseconds: a moving mean, 0 until one was timed (the order the
    /// refreshes of a flush are given to the threads in, `VICTORY_REFRESH_PIECES`).
    refresh_us: std::sync::atomic::AtomicU32,
    /// With `VICTORY_UPLOAD_LEVELS=1` (TEXUP2): what the card holds of the host copy, level by level (the host copy's own
    /// table, shared); whether this recording notes the levels it writes in it; the held levels it leaves as they
    /// are; and the digest of the bytes the refresh detiled, by unit of levels (`levels::units`).
    levels: Arc<levels::Holds>,
    levels_on: std::sync::atomic::AtomicBool,
    untouched: std::sync::atomic::AtomicU32,
    level_digests: Mutex<Vec<(u32, Digest)>>,
    /// BAKEREDO (`crate::bakeclean`): the last detiling of the memory scored as noise (MOSAIC1's test), not as a picture.
    noisy: std::sync::atomic::AtomicBool,
    /// With it: the fingerprint of the memory taken right after that detiling (0: none), and the score (`f32` bits).
    noisy_print: std::sync::atomic::AtomicU64,
    noisy_score: std::sync::atomic::AtomicU32,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// BAKE7 (`VICTORY_BAKE_DIGEST_REUSE=1`): the staging buffer was filled once with no digest taken of the bytes
    /// ([`bake7::skip_first_digest`]); `hash` is still `None`.
    lazy: bool,
}

impl Last {
    /// Nothing was read into the staging buffer yet.
    fn never_read(&self) -> bool {
        self.hash.is_none() && !self.lazy
    }
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: crate::lockstat::Mutex<Option<HashMap<usize, Arc<Staging>>>> =
    crate::lockstat::Mutex::new(crate::lockstat::id::STAGING, None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let first = list.first_use(placed as usize);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`, on by
/// default through `defaults.rs`; any other value turns it off).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::defaults::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut table = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = table.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    // (Let go of after the table: the last reference to a staging buffer frees the system's memory and gives its
    // piece back to the pool, and every list thread that asks for the staging of a texture stands at this lock
    // meanwhile.)
    let mut gone: Vec<Arc<Staging>> = Vec::new();
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
            gone.push(s.clone());
        }
        keep
    });
    drop(table);
    drop(gone);
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// [`let_go_idle`] for the sweep made in slices (`VICTORY_SWEEP_SLICE`), which runs with flights in the air: at most `most`
/// staging buffers go in a call, and each goes through [`crate::host::retire`] (dropped once every submission that may use
/// it has finished and the lag of [`crate::host::bury`] has passed) and not at once. Which go is what [`let_go_idle`]
/// would let go. True when no idle one is left, false when more are (call again).
pub(crate) fn let_go_idle_slice(most: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let (gone, more) = {
        let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else {
            return true;
        };
        if map.is_empty() {
            return true;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
        let keys: Vec<usize> = map
            .iter()
            .filter(|(_, s)| Arc::strong_count(s) == 1 && crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES))
            .map(|(key, _)| *key)
            .take(most.saturating_add(1))
            .collect();
        let more = keys.len() > most;
        let gone: Vec<Arc<Staging>> = keys.into_iter().take(most).filter_map(|key| map.remove(&key)).collect();
        (gone, more)
    };
    let bytes: u64 = gone.iter().map(|s| s.bytes).sum();
    if !gone.is_empty() {
        LET_GO[0].fetch_add(gone.len() as u64, Relaxed);
        LET_GO[1].fetch_add(bytes, Relaxed);
        let went = gone.len();
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
    for staging in gone {
        crate::host::retire(staging);
    }
    !more
}

impl Staging {
    /// The block of staging memory its piece lies in (none: a buffer of its own).
    fn block(&self) -> Option<usize> {
        self._piece.as_ref().map(crate::pool::StagingPiece::block)
    }
}

/// The commit rescue's last tier ([`crate::rescue`]): lets go of the staging buffers no list holds and none used for two
/// frames and a second (at most 256 a call), whatever the blocks they lie in hold; a lock that is busy is skipped. They go
/// through [`crate::host::retire`] as the idle ones do. The bytes of the buffers.
pub(crate) fn let_go_stagings_for_rescue() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let gone: Vec<Arc<Staging>> = {
        let Ok(mut map) = STAGING.try_lock() else {
            return 0;
        };
        let Some(map) = map.as_mut() else {
            return 0;
        };
        let keys: Vec<usize> = map
            .iter()
            .filter(|(_, s)| Arc::strong_count(s) == 1 && crate::host::long_ago(s.used.load(Relaxed), 1_000, 2))
            .map(|(key, _)| *key)
            .take(256)
            .collect();
        keys.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    let bytes: u64 = gone.iter().map(|s| s.bytes).sum();
    for staging in gone {
        crate::host::retire(staging);
    }
    bytes
}

/// `VICTORY_STAGING_DRAIN` ([`crate::pool::drain_on`]): lets go of the staging buffers that lie in `blocks` (blocks of
/// staging being emptied), that no list holds and that no list recorded a use of for `DRAIN_IDLE_MS`, at most
/// `DRAIN_MOST` a call; they go through [`crate::host::retire`] as the idle ones do. The texture makes a staging
/// again, in another block, at its next sample, detiles and uploads it once more: its host copy on the card is as it was
/// and nothing is read from the staging buffer but by the upload that follows its detiling. How many went and their bytes.
pub(crate) fn drain_staging(blocks: &std::collections::BTreeSet<usize>) -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    /// Not used for this long (at least four frames as well).
    const DRAIN_IDLE_MS: u64 = 3_000;
    /// A second's worth: each costs a detiling and an upload when its texture is sampled again.
    const DRAIN_MOST: usize = 64;
    let gone: Vec<Arc<Staging>> = {
        let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else {
            return [0, 0];
        };
        let keys: Vec<usize> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && s.block().is_some_and(|b| blocks.contains(&b))
                    && crate::host::long_ago(s.used.load(Relaxed), DRAIN_IDLE_MS, 4)
            })
            .map(|(key, _)| *key)
            .take(DRAIN_MOST)
            .collect();
        keys.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    let bytes: u64 = gone.iter().map(|s| s.bytes).sum();
    let count = gone.len() as u64;
    if count > 0 {
        crate::host::trail(|| format!("sweep: {count} staging buffers of textures let go ({} KiB) from blocks being emptied", bytes >> 10));
    }
    for staging in gone {
        crate::host::retire(staging);
    }
    [count, bytes]
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// lanes of folded multiplications over 64 bytes at a time. (Not a
/// cryptographic one, which took 0.27 ms a megabyte, four times the detiling
/// it was to spare; nobody makes up textures to collide.)
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        // (The eight words of the block, loaded as words: a byte slice copied into an array by its length was a call of the
        // copy for each of them, which the lane's profile put at 0.4 ms a frame in the digest alone.)
        let words: [u64; 8] = std::array::from_fn(|k| u64::from_le_bytes([block[8 * k], block[8 * k + 1], block[8 * k + 2], block[8 * k + 3], block[8 * k + 4], block[8 * k + 5], block[8 * k + 6], block[8 * k + 7]]));
        for (i, lane) in lanes.iter_mut().enumerate() {
            let (a, b) = (words[2 * i], words[2 * i + 1]);
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(u128);

/// Whether an upload of a texture made level by level records copies only into
/// the levels the title holds (`VICTORY_UPLOAD_HELD_ONLY=1`; off by default).
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_UPLOAD_HELD_ONLY`: each recording of an upload decides
/// for itself, and says which it was in the staging buffer's `rec_*` fields, as a recording before a bake always has;
/// the fill of the buffer after it goes by what the recording said.)
fn held_only_copies() -> bool {
    crate::ab::live_flag!("VICTORY_UPLOAD_HELD_ONLY") || ranges::on()
}

/// Copy commands of uploads recorded, left out for levels the title does not
/// hold, and the bytes of those (what the bus did not carry).
pub(crate) static UPLOAD_COPIES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() { first } else { 0 };
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    // A draw reads the texture through a table (not the pass over textures
    // picked by index, not a bake): it is looked at, which tells its tiles
    // from those of textures nobody reads (`crate::priority`).
    if !baking
        && PICKING.get().is_none()
        && let Some(tiled) = &copy.tiled
    {
        tiled.note_sampled();
    }
    if baking {
        staging.exact.store(true, Relaxed);
        crate::bakeclean::note(resource, first, &staging);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        // A hot texture short of levels the card now takes more of for it
        // (`crate::priority`): upload it again, once a second at most.
        if let Some(tiled) = &copy.tiled
            && !staging.dirty.load(Relaxed)
            && crate::priority::enabled()
            && tiled.retry_short(crate::resource::may_retry_hot, crate::resource::may_grant_onscreen)
        {
            staging.dirty.store(true, Relaxed);
            crate::tiles::STATS[10].fetch_add(1, Relaxed);
        }
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::may_retry(staging.waiting_cap.load(Relaxed)) {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        record_upload(list, resource, texture, &staging, &source, 0);
        staging.uploaded.store(true, Relaxed);
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    if !baking && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    if held_only_copies() && staging.on_demand && !baking {
        // Levels on demand: copies only into the levels the title holds as far
        // as the views and the next texture say; the rest are zeros that the
        // card drops, and 4096 x 4096 level 0 of a texture the title holds
        // from level 3 on was 16 MB read over the bus to be dropped.
        let judged = staging.judgement();
        staging.rec_judged[0].store(judged[0], Relaxed);
        staging.rec_judged[1].store(judged[1], Relaxed);
        let mut mask = staging.levels_by(judged, |from, to| to > from && to <= judged[1]);
        // TEXUP2: the pass looked at this texture and found only some of its held levels changed (or the others
        // untouched by what the card holds): the recording writes those alone, and the step that gives tiles gives
        // them to those alone. A staging buffer that was uploaded before (a table read) is recorded whole.
        let look = if levels::on() && !staging.uploaded.load(Relaxed) { levels::take_pending(resource as usize) } else { None };
        let untouched = match look {
            Some(look) => {
                mask &= look.mask;
                look.held & !look.mask
            }
            None => 0,
        };
        staging.untouched.store(untouched, Relaxed);
        staging.levels_on.store(levels::on(), Relaxed);
        staging.rec_mask.store(mask, Relaxed);
        staging.rec_bytes.store(ranges::bytes_of(&staging.layout, mask, staging.read), Relaxed);
        staging.rec_on.store(true, Relaxed);
    } else {
        staging.rec_mask.store(u32::MAX, Relaxed);
        staging.rec_on.store(false, Relaxed);
        staging.untouched.store(0, Relaxed);
        staging.levels_on.store(false, Relaxed);
        // What this upload writes is not noted level by level: what the card held is no longer known.
        // (No table is noted while the levels are off, so there is nothing to forget.)
        if staging.on_demand && levels::on() {
            levels::clear(&staging.levels);
        }
    }
    record_upload(list, resource, texture, &staging, &staging.buffer, staging.base);
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(crate::host::relax::Kind::UploadNoted, move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(crate::host::relax::Kind::LevelsChanged, move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    if let Some(on_demand) = &on_demand {
        on_demand.track(staging.memory as u64);
    }
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        // Then what the list's copy puts in the host copy is known.
        list.defer_host(crate::host::relax::Kind::HeldNoted, move || noted.note_held());
        return;
    };
    list.defer_texture(staging.clone());
    // RED1: an upload of the pass ahead of a decoration bake gives its levels by the bake's line.
    let bake = crate::resource::in_bake_room();
    list.defer_host(crate::host::relax::Kind::TilesGiven, move || {
        let copying = staging.detiled.load(Relaxed);
        let waiting = on_demand.uploaded_levels(copying, staging.untouched.load(Relaxed), staging.memory as u64, bake);
        // TEXUP2: what the card holds now of the levels this list wrote, for those that have tiles after the step.
        if staging.levels_on.load(Relaxed) {
            let lacking = on_demand.tiled().map_or(copying, |tiled| tiled.without(copying));
            let units = levels::units(&staging.layout, staging.read);
            let digests = staging.level_digests.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let mut table = staging.levels.lock().unwrap_or_else(|e| e.into_inner());
            levels::commit(&mut table, &units, &digests, copying, copying & !lacking);
        }
        staging.waiting_cap.store(waiting.unwrap_or(0), Relaxed);
        staging.waiting.store(if waiting.is_some() { crate::host::moment().max(1) } else { 0 }, Relaxed);
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if let Some(cap) = waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64, cap, on_demand.weak());
        }
    });
}

fn record_upload(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    const COPY_DEST: u32 = 0x400;
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    if crate::pool::on() && !staging.on_demand && !staging.uploaded.load(Relaxed) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[aliasing]) };
    }
    crate::list::ensure_state(list, resource, COPY_DEST);
    let mask = staging.rec_mask.load(Relaxed);
    // The staging/plane upload buffer lives until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        let (mip, _) = staging.part(i);
        let len = u64::from(footprint.Footprint.RowPitch) * u64::from(staging.rows[i]) * u64::from(footprint.Footprint.Depth);
        if mip < 32 && mask & (1 << mip) == 0 {
            UPLOAD_COPIES[1].fetch_add(1, Relaxed);
            UPLOAD_COPIES[2].fetch_add(len, Relaxed);
            continue;
        }
        UPLOAD_COPIES[0].fetch_add(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

fn fill_plane(
    layout: &victory_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
) {
    let _pin = crate::watch::title_memory_reading_of(at, len);
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    if mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len
        && crate::host::read_into(at as *const _, out)
    {
        return;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        if let Err(error) = layout.detile(read, 0, 0, out, pitch, bytes) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(crate::host::relax::Kind::TilesClaimed, move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, judged: [u64; 2]) -> u32 {
        let limit = judged[1];
        self.levels_by(judged, |from, to| {
            to > from && to <= limit && committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        })
    }

    /// [`Staging::held_levels`] with `there` saying whether the bytes `[from,
    /// to)` of the texture's memory are the title's.
    fn levels_by(&self, [first, _limit]: [u64; 2], there: impl Fn(u64, u64) -> bool) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let offsets: Vec<u64> = mips.iter().map(|m| m.offset).collect();
        levels_in(
            &offsets,
            self.layout.slice_size,
            self.layout.first_tail_mip as usize,
            self.layout.alignment,
            first,
            there,
        )
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// Whether the last detiling of its memory read as noise ([`crate::mosaic`]).
    pub(crate) fn noisy(&self) -> bool {
        self.noisy.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The score of the last detiling, and the fingerprint of the memory taken right after it when it read as noise (with
    /// `VICTORY_BAKE_CLEAN_INPUTS`; 0: none). BAKEREDO's baseline: a fill after it is a change.
    pub(crate) fn noisy_score(&self) -> f32 {
        f32::from_bits(self.noisy_score.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub(crate) fn noisy_print(&self) -> u64 {
        self.noisy_print.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        let us = started.elapsed().as_micros() as u64;
        preparing[2].fetch_add(us, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
        self.note_refresh_cost(us);
    }

    /// A refresh took `us` microseconds: the moving mean (three parts of what it was, one of this) follows. Not atomic
    /// as a whole: it only orders work.
    fn note_refresh_cost(&self, us: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let us = us.min(u64::from(u32::MAX)) as u32;
        let was = self.refresh_us.load(Relaxed);
        let now = if was == 0 { us.max(1) } else { ((u64::from(was) * 3 + u64::from(us)) / 4).max(1) as u32 };
        self.refresh_us.store(now, Relaxed);
    }

    /// What a refresh of it is expected to take, in microseconds: what the last ones took, or, before one was timed, its
    /// bytes at about 8 KiB a microsecond.
    pub(crate) fn refresh_cost(&self) -> u64 {
        match self.refresh_us.load(std::sync::atomic::Ordering::Relaxed) {
            0 => (self.read >> 13) as u64 + 1,
            us => u64::from(us),
        }
    }

    fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        !self.on_demand
            && desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && self.footprints.len() == 1
            && self.footprints[0].Offset == 0
            && self.footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && !last.never_read() {
            return 0;
        }
        if !alone && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if !exact && last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            // `VICTORY_UPLOAD_RANGES`: only the levels the title holds.
            let plan = self.ranged_plan();
            let read_bytes = plan.as_ref().map_or(size, |plan| plan.bytes);
            with_read(size, |read| {
                match &plan {
                    Some(plan) => ranges::timed(0, || ranges::read_through(self.memory, read, &plan.ranges)),
                    None => ranges::timed(0, || crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false)),
                }
                self.detile_with(read, plan.as_ref());
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, read_bytes as u64);
            return read_bytes;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        if !alone
            && *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            const HASH_EVERY: u64 = 8;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            if !exact && unwritten && !turn && !hot {
                return 0;
            }
            blind = unwritten;
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now_of(self.memory as usize, size) else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else if exact && bake7::try_first() {
            // BAKE7: the lock if it can be had at once; if not, a read that takes no lock and stands only if the runtime
            // began no change of mapping meanwhile; if that is refused too, the wait, as before.
            match crate::watch::title_memory_reading_now_of(self.memory as usize, size) {
                Some(mapped) => {
                    bake7::tried_lock();
                    mapped
                }
                None => {
                    if let Some(read) = self.refresh_try(last, size, blind) {
                        return read;
                    }
                    let began = std::time::Instant::now();
                    let mapped = waited(2, || crate::watch::title_memory_reading_of(self.memory as usize, size));
                    let us = began.elapsed().as_micros() as u64;
                    bake7::refused_waited(us);
                    bake7::waited(us);
                    mapped
                }
            }
        } else if exact {
            let began = std::time::Instant::now();
            let mapped = waited(2, || crate::watch::title_memory_reading_of(self.memory as usize, size));
            bake7::waited(began.elapsed().as_micros() as u64);
            mapped
        } else {
            waited(2, || crate::watch::title_memory_reading_of(self.memory as usize, size))
        };
        // `VICTORY_UPLOAD_RANGES`: decided with the mapping held still, what is read is the levels the title
        // holds, mapped (a texture with other levels not there is read as cheaply as one with all of them).
        let plan = if through_copy() { None } else { self.ranged_plan() };
        let read_bytes = plan.as_ref().map_or(size, |plan| plan.bytes);
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, read_bytes as u64);
            let changed = with_read(size, |read| {
                let hash = match &plan {
                    Some(plan) => {
                        ranges::timed(0, || ranges::read_through(self.memory, read, &plan.ranges));
                        ranges::timed(1, || ranges::digest_ranges(read, &plan.ranges, plan.held))
                    }
                    None => {
                        ranges::timed(0, || crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false));
                        ranges::timed(1, || digest(read))
                    }
                };
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                let zeros = match &plan {
                    Some(plan) => ranges::all_zero(read, &plan.ranges),
                    None => read.iter().all(|&b| b == 0),
                };
                if zeros {
                    return false;
                }
                self.detile_with(read, plan.as_ref());
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, read_bytes as u64);
            }
            if changed {
                found_blind(last);
            }
            return read_bytes;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                found_blind(last);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        // BAKE7: the first look at a texture a bake picked by index, whose staging buffer goes with its upload, takes no
        // digest: the detiling below is the only read.
        if bake7::skip_first_digest(bake7::digest_reuse(), exact, self.picked, last.never_read()) {
            last.lazy = true;
            bake7::lazy(read_bytes);
            found_blind(last);
            self.detile_with(tiled, plan.as_ref());
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexChanged, read_bytes as u64);
            return read_bytes;
        }
        let hashing = std::time::Instant::now();
        let hash = match &plan {
            Some(plan) => ranges::timed(1, || ranges::digest_ranges(tiled, &plan.ranges, plan.held)),
            None => ranges::timed(1, || digest(tiled)),
        };
        if exact {
            bake7::hashed(read_bytes, hashing.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, read_bytes as u64);
        if std::mem::take(&mut last.lazy) {
            bake7::lazy_again();
        }
        if last.hash == Some(hash) {
            return read_bytes;
        }
        last.hash = Some(hash);
        found_blind(last);
        self.detile_with(tiled, plan.as_ref());
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, read_bytes as u64);
        read_bytes
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        // `VICTORY_UPLOAD_RANGES`: the levels the title holds, which a page missing elsewhere does not fail.
        let plan = self.ranged_plan();
        let read_bytes = plan.as_ref().map_or(size, |plan| plan.bytes);
        let read = with_read(size, |read| {
            let hash = match &plan {
                Some(plan) => {
                    if !ranges::timed(0, || ranges::read_exact(self.memory, read, &plan.ranges)) {
                        return false;
                    }
                    ranges::timed(1, || ranges::digest_ranges(read, &plan.ranges, plan.held))
                }
                None => {
                    if !ranges::timed(0, || crate::host::read_into(self.memory, read)) {
                        return false;
                    }
                    ranges::timed(1, || digest(read))
                }
            };
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile_with(read, plan.as_ref());
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            read_bytes
        } else if last.never_read() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// BAKE7 (`VICTORY_BAKE_TRY_FIRST=1`): a bake's refresh whose try for the readers' lock was refused (the runtime changes
    /// a mapping, or waits to) reads the texture through the kernel instead of waiting, which takes no lock. The bytes
    /// are used only if every page was there and the runtime began no change of mapping while they were read
    /// ([`crate::watch::calm_of`]): then they are what a read under the lock would have found, as of the moment of the
    /// read. Whatever else happened is a refusal: `None`, with nothing hashed, detiled or noted, and the caller waits for
    /// the lock and reads again. (Writes of the title to the pages are not what the lock keeps out, and are met as they
    /// are under it: the write watch was asked before, `last.asked`, and the next look finds a write after.)
    /// A texture read by plan (levels on demand, judged under the lock) is left to the wait. Returns the bytes read.
    fn refresh_try(&self, last: &mut Last, size: usize, blind: bool) -> Option<usize> {
        let refuse = |why| {
            bake7::refused(why);
            None
        };
        if self.by_plan() {
            return refuse(bake7::Refused::Page);
        }
        let Some(calm) = crate::watch::calm_of(self.memory as usize, size) else {
            return refuse(bake7::Refused::Begin);
        };
        let done = with_read(size, |read| {
            if let Err(why) = bake7::read_if_calm(&calm, || crate::host::read_into(self.memory, read)) {
                bake7::refused(why);
                return false;
            }
            // From here on the bytes are in our own buffer, of one mapping, and all there.
            let found_blind = |last: &mut Last| {
                if blind && hot_textures() {
                    last.hot_until = crate::frame::current() + HOT_FRAMES;
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexHot, 1);
                }
            };
            if bake7::skip_first_digest(bake7::digest_reuse(), true, self.picked, last.never_read()) {
                last.lazy = true;
                bake7::lazy(size);
                found_blind(last);
                self.detile(read);
                return true;
            }
            let hashing = std::time::Instant::now();
            let hash = ranges::timed(1, || digest(read));
            bake7::hashed(size, hashing.elapsed().as_micros() as u64);
            if std::mem::take(&mut last.lazy) {
                bake7::lazy_again();
            }
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                found_blind(last);
                self.detile(read);
            }
            true
        });
        if done {
            bake7::tried_read(size);
            Some(size)
        } else {
            None
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if got != 0 {
                last.hash = Some(digest(read));
                self.detile(read);
            }
            got
        });
        last.partial = Some(crate::frame::current());
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.detile_with(tiled, None);
    }

    /// [`Staging::detile`] with what `VICTORY_UPLOAD_RANGES` decided to read (`plan`): the levels held are
    /// its, and `tiled` holds the bytes of those levels' ranges only; the levels the recording of the upload
    /// left out are not touched in the staging buffer (nothing copies them), the others that are not held
    /// are zeros as before.
    fn detile_with(&self, tiled: &[u8], plan: Option<&ranges::Plan>) {
        let started = std::time::Instant::now();
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if let Some(plan) = plan {
            use std::sync::atomic::Ordering::Relaxed;
            self.judged[0].store(plan.judged[0], Relaxed);
            self.judged[1].store(plan.judged[1], Relaxed);
            self.detiled.store(plan.held, Relaxed);
            plan.held
        } else if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let on = self.rec_on.load(Relaxed);
            let judged = if on { [self.rec_judged[0].load(Relaxed), self.rec_judged[1].load(Relaxed)] } else { self.judgement() };
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let held = self.held_levels(judged) & if on { self.rec_mask.load(Relaxed) } else { u32::MAX };
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        let recorded = if plan.is_some() { self.rec_mask.load(std::sync::atomic::Ordering::Relaxed) } else { u32::MAX };
        // TEXUP2: the digest of the bytes about to be detiled, by unit of levels, for the table the upload notes.
        if levels::on() {
            let mut digests = self.level_digests.lock().unwrap_or_else(|e| e.into_inner());
            digests.clear();
            if let Some(plan) = plan
                && self.levels_on.load(std::sync::atomic::Ordering::Relaxed)
            {
                for unit in levels::units(&self.layout, self.read) {
                    if plan.held & unit.mask == unit.mask && !unit.ranges.is_empty() {
                        digests.push((unit.mask, levels::unit_digest(tiled, &unit)));
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if plan.is_none() && tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        let mut skipped = 0u64;
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            if mip < 32 && held & (1 << mip) == 0 {
                // A level no copy of the recording takes: not touched.
                if recorded & (1 << mip) == 0 {
                    skipped += len as u64;
                    continue;
                }
                // SAFETY: the subresource's part of the mapped staging buffer.
                let linear = unsafe { std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len) };
                // Not the title's: zeros, not what lies in that memory.
                linear.fill(0);
                continue;
            }
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                break;
            }
        }
        ranges::STATS[3].fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
        ranges::TIME[2].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        // `VICTORY_FLAT_DETECT`: what this memory is, for the lines about a texture that stays blank.
        if crate::flat::describing()
            && let Some(first) = self.footprints.first()
        {
            crate::flat::describe(
                self.memory as u64,
                crate::flat::Info {
                    format: first.Footprint.Format.0 as u32,
                    width: first.Footprint.Width,
                    height: first.Footprint.Height,
                    levels: self.mips - self.first,
                    first: self.first,
                    held,
                    mapped: self.expected.load(std::sync::atomic::Ordering::Relaxed),
                    tiled: self.on_demand,
                    bytes: self.read as u64,
                },
            );
        }
        if crate::mosaic::level() != 0 || crate::bakeclean::watching() {
            self.score_source(tiled, plan, held);
        }
    }

    /// MOSAIC1 (`crate::mosaic`): scores the bytes of title memory just detiled for noise, and says when a source
    /// turns out to be as noisy as random bytes (the card shows a mosaic of random pixels for as long as it holds
    /// them) and when a later upload of the same memory is a picture.
    fn score_source(&self, tiled: &[u8], plan: Option<&ranges::Plan>, held: u32) {
        use crate::mosaic::Verdict;
        let Some(first) = self.footprints.first() else {
            return;
        };
        let dxgi = first.Footprint.Format.0 as u32;
        let Some(family) = crate::mosaic::family(dxgi) else {
            return;
        };
        let whole;
        let spans: &[(usize, usize)] = match plan {
            Some(plan) => &plan.ranges,
            None => {
                whole = ranges::ranges_of(&self.layout, held, tiled.len());
                &whole
            }
        };
        let at = self.memory as u64;
        let now = crate::host::now_ms();
        let score = crate::mosaic::noise(family, tiled, spans);
        let suspect = score.is_some_and(crate::mosaic::Noise::suspect);
        self.noisy.store(suspect, std::sync::atomic::Ordering::Relaxed);
        if crate::bakeclean::clean_on() {
            // Taken at the detile, not after the bake's submission: a fill in between is a change the wait sees.
            let print = if suspect { fingerprint(at, self.read as u64) } else { 0 };
            self.noisy_print.store(print, std::sync::atomic::Ordering::Relaxed);
        }
        self.noisy_score.store(score.map_or(0, |s| s.score.to_bits()), std::sync::atomic::Ordering::Relaxed);
        let verdict = crate::mosaic::judge(at, now, score);
        // MOSAIC10 (`VICTORY_DS_PROVENANCE`): which DirectStorage request wrote this memory last, if any, and the bakes.
        let provenance = crate::provenance::on().then(|| {
            let seen = crate::provenance::upload(at as usize, self.read, matches!(verdict, Verdict::Noisy(_)));
            crate::provenance::describe(&seen)
        });
        match verdict {
            Verdict::Quiet => {}
            Verdict::Noisy(n) => {
                if crate::mosaic::loud(n) {
                    let score = score.unwrap_or(crate::mosaic::Noise { score: 0.0, pairs: 0 });
                    tracing::warn!(
                        address = format_args!("{at:#x}"),
                        bytes = self.read,
                        format = dxgi,
                        width = first.Footprint.Width,
                        height = first.Footprint.Height,
                        levels = self.mips - self.first,
                        first_level = self.first,
                        held = format_args!("{held:#x}"),
                        mapped = self.expected.load(std::sync::atomic::Ordering::Relaxed),
                        tiled = self.on_demand,
                        score = score.score,
                        pairs = score.pairs,
                        frame = crate::frame::current(),
                        at_ms = now,
                        nth = n,
                        provenance = provenance.as_deref().unwrap_or(""),
                        "mosaic: the source of an upload is as noisy as random bytes (title memory not filled yet, or holding the last occupant's bytes)"
                    );
                }
            }
            Verdict::Cleaned { lasted_ms, was, looks } => {
                crate::bakeclean::cleaned_later(at, now);
                let bakes_during = provenance.as_ref().and_then(|_| crate::provenance::cleaned(at as usize));
                tracing::info!(
                    address = format_args!("{at:#x}"),
                    bytes = self.read,
                    format = dxgi,
                    width = first.Footprint.Width,
                    height = first.Footprint.Height,
                    lasted_ms,
                    was,
                    looks_made_again = looks,
                    frame = crate::frame::current(),
                    at_ms = now,
                    bakes_during = bakes_during.map_or(-1, |n| n as i64),
                    provenance = provenance.as_deref().unwrap_or(""),
                    "mosaic: source cleaned, the memory now reads as a picture"
                );
            }
        }
    }
}

/// The levels (a bit each) of a texture whose mips lie at `offsets` in its
/// memory (the console layout: the block of the smallest levels first, from
/// `tail` on, then the others from the smallest up, level 0 last) that are the
/// title's: from `first` on, and with the bytes `there` says are.
fn levels_in(
    offsets: &[u64],
    slice_size: u64,
    tail: usize,
    alignment: u64,
    first: u64,
    there: impl Fn(u64, u64) -> bool,
) -> u32 {
    let tail = tail.min(offsets.len());
    let mut held = 0u32;
    for (level, &offset) in offsets.iter().enumerate().take(tail) {
        let end = if level == 0 { slice_size } else { offsets[level - 1] };
        if level as u64 >= first && there(offset, end) {
            held |= 1 << level;
        }
    }
    if tail < offsets.len() && there(0, alignment.min(slice_size)) {
        for level in tail..offsets.len() {
            if level as u64 >= first {
                held |= 1 << level;
            }
        }
    }
    held
}

#[cfg(test)]
mod level_tests {
    use super::levels_in;

    /// Six levels, the last two in the first block: 64 KiB for the block,
    /// then levels 3, 2, 1 and 0 from the smallest up.
    const OFFSETS: [u64; 6] = [786_432, 262_144, 131_072, 65_536, 0, 0];
    const SIZE: u64 = 3_145_728;

    fn held(first: u64, limit: u64) -> u32 {
        levels_in(&OFFSETS, SIZE, 4, 65_536, first, |from, to| to > from && to <= limit)
    }

    #[test]
    fn every_level_is_the_titles_when_nothing_cuts_it() {
        assert_eq!(held(0, u64::MAX), 0b11_1111);
    }

    #[test]
    fn levels_above_the_first_viewed_are_not() {
        // A view from level 2 on: level 0 and 1 are not the title's, and
        // are not copied (the 4096 x 4096 one of a texture seen from level 3).
        assert_eq!(held(2, u64::MAX), 0b11_1100);
        assert_eq!(held(6, u64::MAX), 0);
    }

    #[test]
    fn levels_that_reach_the_next_texture_are_not() {
        // The next texture starts at 262,144: level 1 ends at 786,432.
        assert_eq!(held(0, 262_144), 0b11_1100);
        // Not even the block of the small levels.
        assert_eq!(held(0, 1000), 0);
    }

    #[test]
    fn a_partly_mapped_texture_keeps_the_levels_in_the_mapped_prefix() {
        let mapped = 262_144u64;
        let held = levels_in(&OFFSETS, SIZE, 4, 65_536, 0, |from, to| to > from && to <= mapped);
        assert_eq!(held, 0b11_1100);
        // Never a level whose bytes the closure does not give, whatever the first.
        assert_eq!(levels_in(&OFFSETS, SIZE, 4, 65_536, 0, |_, _| false), 0);
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    fingerprint_parts(at, len).0
}

/// [`fingerprint`], and the digests of its windows (start, middle, end; a memory of 48 KiB or less is the start's
/// alone, the others 0), folded to 64 bits: for finding which part of a texture changed.
pub(crate) fn fingerprint_parts(at: u64, len: u64) -> (u64, [u64; 3]) {
    let (print, parts, _) = fingerprint_scan(at, len, false);
    (print, parts)
}

/// Whether at least 99 of every 100 64-bit words of `buf` are zero, or are the same word as the first (MOSAIC4: a memory
/// the title has not filled yet reads as zeros; the sum of `words`, `zero` and `same` over the windows of a fingerprint).
fn census(buf: &[u8], first: &mut Option<u64>, words: &mut u64, zero: &mut u64, same: &mut u64) {
    for chunk in buf.chunks_exact(8) {
        let word = u64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]);
        let first = *first.get_or_insert(word);
        *words += 1;
        *zero += u64::from(word == 0);
        *same += u64::from(word == first);
    }
}

/// Whether the memory is ALL ZEROS (99 % of the 64-bit words of the windows of [`fingerprint_scan`] are zero): not one
/// repeated word, a flat colour. For [`crate::mosaic4::defer_on`]: only a texture the title has plainly not filled yet is put off.
pub(crate) fn zero_source(at: u64, len: u64) -> bool {
    const WINDOW: usize = 16 << 10;
    let len = len as usize;
    let list = if len <= 3 * WINDOW {
        [(0, len), (0, 0), (0, 0)]
    } else {
        [(0, WINDOW), ((len / 2) & !0xfff, WINDOW), (len - WINDOW, WINDOW)]
    };
    let windows: &[(usize, usize)] = &list;
    let mut buf = vec![0u8; if len <= 3 * WINDOW { len } else { WINDOW }];
    let (mut words, mut zero) = (0u64, 0u64);
    for &(from, bytes) in windows.iter().filter(|w| w.1 != 0) {
        buf[..bytes].fill(0);
        crate::host::copy_mapped(buf.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
        for chunk in buf[..bytes].chunks_exact(8) {
            words += 1;
            zero += u64::from(chunk.iter().all(|&b| b == 0));
        }
    }
    words > 0 && zero * 100 >= words * 99
}

/// [`fingerprint_parts`], and with `blank` asked for (it costs a pass over the bytes read, once at an upload, not at a look):
/// whether the memory the windows read was all zeros or one repeated word (99 % of the words), which is what a texture reads
/// as before the title filled it, and what the pages that are not there read as. The three windows of a texture that is
/// not small are the start (where the smallest mips lie), the middle and the end of its memory, and the largest mip,
/// the finest and three quarters of the bytes, lies from a quarter on: the middle and the end windows are in it.
pub(crate) fn fingerprint_scan(at: u64, len: u64, blank: bool) -> (u64, [u64; 3], bool) {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    let mut parts = [0u64; 3];
    let (mut first, mut words, mut zero, mut same) = (None, 0u64, 0u64, 0u64);
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |k: usize, from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            let one = digest(&read[..bytes]).0;
            parts[k] = one as u64 ^ (one >> 64) as u64;
            print = print.rotate_left(37) ^ one;
            if blank {
                census(&read[..bytes], &mut first, &mut words, &mut zero, &mut same);
            }
        };
        if len <= 3 * WINDOW {
            take(0, 0, len);
        } else {
            take(0, 0, WINDOW);
            take(1, (len / 2) & !0xfff, WINDOW);
            take(2, len - WINDOW, WINDOW);
        }
    });
    let folded = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    let blank = blank && words > 0 && (zero * 100 >= words * 99 || same * 100 >= words * 99);
    (u64::from_le_bytes(folded) | 1, parts, blank)
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    // `VICTORY_UPLOAD_RANGES`: a texture with levels on demand was hashed by the levels the title holds
    // (what the views say now; the same bytes and the same levels give the same digest).
    if ranges::on() && crate::resource::host_tiled(resource).is_some() {
        let judged = ranges::judgement_of(memory, layout);
        let levels = ranges::held_of(memory, layout, judged) & (u32::MAX << from.min(31));
        let spans = ranges::ranges_of(layout, levels, size);
        return with_read(size, |read| {
            let mut there = 0;
            for &(a, b) in &spans {
                there += crate::host::read_there(memory.wrapping_add(a), &mut read[a..b]);
            }
            there != 0 && ranges::digest_ranges(read, &spans, levels) == held
        });
    }
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest(read) == held
    })
}

/// Whether the host copy of `resource` holds the bytes of an earlier upload from title memory (something to compare the
/// memory with): `VICTORY_BAKE_WAKE`'s counters tell a slot found changed from a first upload by it.
pub(crate) fn uploaded_before(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some())
}

/// `VICTORY_UPLOAD_LEVELS` (TEXUP2): what the host copy of a texture made level by level holds of the levels the title
/// holds now, against the title's memory: the levels to write (0: none, the upload is left out), as [`levels::look`]
/// says. `None`: not asked (the switch is off, the copy is not made level by level or not made yet, a layout whose
/// levels are not told apart): the pass uploads as it did.
pub(crate) fn levels_verdict(resource: This) -> Option<levels::Verdict> {
    use std::sync::atomic::Ordering::Relaxed;
    if !levels::on() {
        return None;
    }
    let copy = crate::resource::made_copy(resource)?;
    let tiled = copy.tiled.as_ref()?;
    if copy.base != 0 {
        return None;
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    let size = layout.bytes_from(0) as usize;
    let judged = ranges::judgement_of(memory, layout);
    let raw = ranges::held_of(memory, layout, judged);
    if raw == u32::MAX {
        return None;
    }
    let held = raw & tiled.every_level() & !tiled.floor_mask();
    if held == 0 {
        return None;
    }
    let units = levels::units(layout, size);
    let lacking = tiled.without(held);
    // A held level that cannot be read now leaves the reusable buffer with the bytes of an earlier read: no verdict.
    let verdict = with_read(size, |read| {
        if !levels::read_held(&units, held, read, |a, dst| crate::host::read_there(memory.wrapping_add(a), dst)) {
            return None;
        }
        let table = copy.levels.lock().unwrap_or_else(|e| e.into_inner());
        Some(levels::look(&units, read, held, lacking, &table, |level| tiled.with_level(level)))
    })?;
    let stats = &levels::STATS;
    stats[0].fetch_add(1, Relaxed);
    let left = held & !verdict.mask;
    if verdict.mask == 0 {
        stats[1].fetch_add(1, Relaxed);
    } else if left != 0 {
        stats[2].fetch_add(1, Relaxed);
    } else {
        stats[3].fetch_add(1, Relaxed);
    }
    stats[4].fetch_add(u64::from(left.count_ones()), Relaxed);
    stats[5].fetch_add(ranges::bytes_of(layout, left, size), Relaxed);
    if lacking != 0 {
        stats[6].fetch_add(1, Relaxed);
    }
    Some(verdict)
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    // What the pass spends is the bytes the upload reads: with `VICTORY_UPLOAD_RANGES` those of the levels it
    // copies, not the span the layout says.
    let bytes = if ranges::on() && s.on_demand && s.rec_on.load(std::sync::atomic::Ordering::Relaxed) {
        s.rec_bytes.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        s.read as u64
    };
    Some((bytes, !ask || committed(s.memory, s.read)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
/// The staging buffers being made ([`staging`], `VICTORY_LOCK_ASIDE`).
static STAGING_MAKING: crate::claims::Claims = crate::claims::Claims::new();

fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    let _time = crate::opcost::time(crate::opcost::Op::Staging);
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let found = |map: &HashMap<usize, Arc<Staging>>| {
        map.get(&(resource as usize)).filter(|s| s.first <= first.max(copy.base) && s.serial == copy.serial).cloned()
    };
    if crate::claims::aside() {
        // The table is locked for the look and for the put, not for the making (a pool's piece or an upload
        // buffer of the card's: every other texture's staging waited for it).
        loop {
            if let Some(s) = found(STAGING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new)) {
                return Some(s);
            }
            let Some(_claim) = STAGING_MAKING.claim((resource as usize as u64, 0), || {}) else {
                continue;
            };
            if let Some(s) = found(STAGING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new)) {
                return Some(s);
            }
            let s = make_staging(resource, copy, first, on_demand)?;
            STAGING
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .insert(resource as usize, s.clone());
            return Some(s);
        }
    }
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = found(map) {
        return Some(s);
    }
    let s = make_staging(resource, copy, first, on_demand)?;
    map.insert(resource as usize, s.clone());
    Some(s)
}

/// The staging state of a title texture, made and not put in [`STAGING`].
fn make_staging(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
    on_demand: bool,
) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if !crate::resource::detilable(&layout) {
        let d = &layout.desc;
        once!(
            ?desc,
            swizzle = d.swizzle.name(),
            width = d.width,
            height = d.height,
            depth_or_slices = d.depth,
            mips = d.mips,
            samples = d.samples,
            element_bytes = d.element_bytes,
            block = d.block,
            "texture contents in a layout without addresses (or a XOR mode with VICTORY_XOR_UPLOAD=0) not uploaded"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (piece, buffer, base, data) = match crate::pool::staging(host, total) {
        Some((piece, buffer, base, data)) => (Some(piece), buffer, base, data),
        None => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
                || !crate::ram::admit_buffer(total, speculative, BAKING.get())
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(total)?;
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:?} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            (None, buffer, 0, data)
        }
    };
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        base,
        _piece: piece,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        picked: PICKING.get().is_some(),
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        rec_judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        rec_mask: std::sync::atomic::AtomicU32::new(u32::MAX),
        rec_on: std::sync::atomic::AtomicBool::new(false),
        rec_bytes: std::sync::atomic::AtomicU64::new(0),
        waiting: std::sync::atomic::AtomicU64::new(0),
        waiting_cap: std::sync::atomic::AtomicU64::new(0),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
        refresh_us: std::sync::atomic::AtomicU32::new(0),
        levels: copy.levels.clone(),
        levels_on: std::sync::atomic::AtomicBool::new(false),
        untouched: std::sync::atomic::AtomicU32::new(0),
        level_digests: Mutex::default(),
        noisy: std::sync::atomic::AtomicBool::new(false),
        noisy_print: std::sync::atomic::AtomicU64::new(0),
        noisy_score: std::sync::atomic::AtomicU32::new(0),
    });
    Some(s)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| (i * 37 >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// The digest as it was written before the lane's profile looked at it (a byte slice copied into an array for each word):
    /// kept to say the words loaded as words are the same digest.
    fn digest_as_it_was(bytes: &[u8]) -> u128 {
        const K: [u64; 8] = [
            0xa076_1d64_78bd_642f,
            0xe703_7ed1_a0b4_28db,
            0x8ebc_6af0_9c88_c6e3,
            0x5899_65cc_7537_4cc3,
            0x1d8e_4e27_c47d_124f,
            0xeb44_acca_b455_d165,
            0x9e37_79b9_7f4a_7c15,
            0xc2b2_ae3d_27d4_eb4f,
        ];
        let fold = |a: u64, b: u64| {
            let p = u128::from(a) * u128::from(b);
            p as u64 ^ (p >> 64) as u64
        };
        let word = |b: &[u8]| {
            let mut w = [0; 8];
            w[..b.len()].copy_from_slice(b);
            u64::from_le_bytes(w)
        };
        let mut lanes = [K[0], K[1], K[2], K[3]];
        let mut step = |block: &[u8; 64]| {
            for (i, lane) in lanes.iter_mut().enumerate() {
                let a = word(&block[16 * i..16 * i + 8]);
                let b = word(&block[16 * i + 8..16 * i + 16]);
                *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
            }
        };
        let mut blocks = bytes.chunks_exact(64);
        for block in &mut blocks {
            step(block.try_into().unwrap_or(&[0; 64]));
        }
        let rest = blocks.remainder();
        let mut last = [0u8; 64];
        last[..rest.len()].copy_from_slice(rest);
        step(&last);
        let len = bytes.len() as u64;
        let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
        let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
        u128::from(low) << 64 | u128::from(high)
    }

    /// The same digest for every length around the block sizes and for random bytes, as the one it replaces.
    #[test]
    fn the_digest_is_the_one_it_was() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bytes: Vec<u8> = (0..70_000).map(|_| (next() >> 24) as u8).collect();
        for len in (0..300).chain([1000, 4095, 4096, 4097, 65_535, 65_536, 69_999]) {
            for start in [0usize, 1, 7] {
                let part = &bytes[start..(start + len).min(bytes.len())];
                assert_eq!(super::digest(part).0, digest_as_it_was(part), "{len} bytes from {start}");
            }
        }
    }

    /// The digest, as it was and as it is, in ms a megabyte (`cargo test --release -- --ignored refresh_bench_lane14_digest`).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn refresh_bench_lane14_digest() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let bytes: Vec<u8> = (0..(8 << 20)).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as u8 }).collect();
        let mb = bytes.len() as f64 / 1e6;
        let (mut was, mut is) = (Vec::new(), Vec::new());
        for _ in 0..7 {
            let t = std::time::Instant::now();
            for _ in 0..8 {
                std::hint::black_box(digest_as_it_was(std::hint::black_box(&bytes)));
            }
            was.push(t.elapsed().as_secs_f64() * 1e3 / (8.0 * mb));
            let t = std::time::Instant::now();
            for _ in 0..8 {
                std::hint::black_box(super::digest(std::hint::black_box(&bytes)));
            }
            is.push(t.elapsed().as_secs_f64() * 1e3 / (8.0 * mb));
        }
        was.sort_by(f64::total_cmp);
        is.sort_by(f64::total_cmp);
        println!("refresh_bench_lane14_digest: as it was {:.4} ms/MB, now {:.4} ms/MB (medians of 7 rounds of 64 MB; {:+.1} %)", was[3], is[3], 100.0 * (is[3] / was[3] - 1.0));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}

#[cfg(test)]
mod fingerprint_tests {
    use super::{fingerprint, fingerprint_parts, fingerprint_scan};

    /// The scan says a texture is blank (all zeros, or one word repeated, 99 %) and a picture is not; the windows of a
    /// fingerprint are the same either way.
    #[test]
    fn the_scan_tells_a_blank_memory_from_a_filled_one() {
        const LEN: usize = 1 << 20;
        let mut memory = vec![0u8; LEN];
        let at = memory.as_ptr() as u64;
        let (print, parts, blank) = fingerprint_scan(at, LEN as u64, true);
        assert!(blank);
        assert_eq!((print, parts), fingerprint_parts(at, LEN as u64), "the windows do not depend on the scan");
        assert!(!fingerprint_scan(at, LEN as u64, false).2, "not asked: not said");
        // A few bytes written (a header, one block): still blank.
        memory[100] = 7;
        memory[LEN - 3] = 9;
        assert!(fingerprint_scan(at, LEN as u64, true).2);
        // One repeated word.
        let fill = vec![0xABu8; 64 << 10];
        assert!(fingerprint_scan(fill.as_ptr() as u64, fill.len() as u64, true).2);
        // A picture (every word different) is not, and neither is a texture whose middle and end are filled.
        let picture: Vec<u8> = (0..LEN as u32).flat_map(|k| k.wrapping_mul(2654435761).to_le_bytes()).take(LEN).collect();
        assert!(!fingerprint_scan(picture.as_ptr() as u64, LEN as u64, true).2);
        let mut half = vec![0u8; LEN];
        half[LEN / 2..].copy_from_slice(&picture[LEN / 2..]);
        assert!(!fingerprint_scan(half.as_ptr() as u64, LEN as u64, true).2);
        // The windows of the 1 MiB memory that is blank at its start (the small mips) and filled in the finest mip, that
        // lies from a quarter on, differ from the blank one's in the middle and the end windows.
        let blank_parts = fingerprint_parts(vec![0u8; LEN].as_ptr() as u64, LEN as u64).1;
        let filled = fingerprint_parts(half.as_ptr() as u64, LEN as u64).1;
        assert_eq!((filled[0] == blank_parts[0], filled[1] != blank_parts[1], filled[2] != blank_parts[2]), (true, true, true));
    }

    /// MOSAIC4: a texture uploaded while its memory was all zeros (a black face) is found by a look when the title fills it:
    /// the fingerprint of zeros is not the fingerprint of anything filled in a window it reads, whatever the window; a fill
    /// that stays outside the three windows is the blind spot that is documented (MOSAIC3 a3).
    #[test]
    fn a_zero_filled_texture_that_is_filled_later_has_another_fingerprint() {
        const LEN: usize = 1 << 20;
        let mut memory = vec![0u8; LEN];
        let at = memory.as_ptr() as u64;
        let zeros = fingerprint(at, LEN as u64);
        assert!(zeros != 0);
        for (name, offset) in [("start", 100usize), ("middle", (LEN / 2 & !0xfff) + 50), ("end", LEN - 10)] {
            memory[offset] = 1;
            assert_ne!(fingerprint(at, LEN as u64), zeros, "a fill in the {name} window");
            memory[offset] = 0;
            assert_eq!(fingerprint(at, LEN as u64), zeros);
        }
        // Small textures are read whole: any byte.
        let mut small = vec![0u8; 20 << 10];
        let zeros = fingerprint(small.as_ptr() as u64, small.len() as u64);
        let last = small.len() - 1;
        small[last] = 9;
        assert_ne!(fingerprint(small.as_ptr() as u64, small.len() as u64), zeros);
        // The blind spot, between the windows.
        memory[300_000] = 1;
        let untouched = vec![0u8; LEN];
        assert_eq!(fingerprint(at, LEN as u64), fingerprint(untouched.as_ptr() as u64, LEN as u64));
    }

    /// Only zeros are a zero source: a flat colour is not.
    #[test]
    fn a_zero_source_is_zeros_and_not_one_repeated_word() {
        use super::zero_source;
        const LEN: usize = 1 << 20;
        let mut memory = vec![0u8; LEN];
        assert!(zero_source(memory.as_ptr() as u64, LEN as u64));
        memory[100] = 1;
        memory[LEN - 5] = 2;
        assert!(zero_source(memory.as_ptr() as u64, LEN as u64), "a few bytes");
        let flat = vec![0xABu8; LEN];
        assert!(!zero_source(flat.as_ptr() as u64, LEN as u64));
        assert!(fingerprint_scan(flat.as_ptr() as u64, LEN as u64, true).2, "blank for the clock's looks, not for the put-off");
        let small = vec![0u8; 20 << 10];
        assert!(zero_source(small.as_ptr() as u64, small.len() as u64));
        let mut half = vec![0u8; LEN];
        half[LEN / 2..].iter_mut().enumerate().for_each(|(k, b)| *b = (k * 7 + 1) as u8);
        assert!(!zero_source(half.as_ptr() as u64, LEN as u64));
    }

    /// The windows say which part of a texture's memory changed, and the fingerprint is the same number as before.
    #[test]
    fn the_windows_of_a_fingerprint_name_the_part_that_changed() {
        let mut memory = vec![7u8; 200 << 10];
        let (at, len) = (memory.as_ptr() as u64, memory.len() as u64);
        let (print, before) = fingerprint_parts(at, len);
        assert_eq!(print, fingerprint(at, len));
        assert!(before.iter().all(|&part| part != 0));
        let changed = |memory: &[u8]| {
            let (print_now, now) = fingerprint_parts(memory.as_ptr() as u64, memory.len() as u64);
            let mask = (0..3).filter(|&k| now[k] != before[k]).fold(0u8, |m, k| m | 1 << k);
            (print_now != print, mask)
        };
        assert_eq!(changed(&memory), (false, 0));
        memory[5] = 8;
        assert_eq!(changed(&memory), (true, 1));
        memory[5] = 7;
        memory[(len as usize / 2) & !0xfff] = 8;
        assert_eq!(changed(&memory), (true, 2));
        memory[(len as usize / 2) & !0xfff] = 7;
        memory[len as usize - 1] = 8;
        assert_eq!(changed(&memory), (true, 4));
        // A byte between the windows is not seen (the look is a sample).
        memory[len as usize - 1] = 7;
        memory[(len as usize / 4) & !0xfff] = 8;
        assert_eq!(changed(&memory), (false, 0));
        // 48 KiB or less is all start window.
        let small = vec![1u8; 40 << 10];
        let (_, parts) = fingerprint_parts(small.as_ptr() as u64, small.len() as u64);
        assert!(parts[0] != 0 && parts[1] == 0 && parts[2] == 0);
    }
}

#[cfg(test)]
mod bake7_tests {
    use super::*;

    /// A staging buffer filled with no digest taken is not one that was never read: the shortcut of a texture read once, and
    /// the first filling of a texture that was not all there, go by this.
    #[test]
    fn a_buffer_filled_with_no_digest_was_read() {
        let mut last = Last::default();
        assert!(last.never_read());
        last.lazy = true;
        assert!(!last.never_read(), "filled, and the next look is not a first one");
        assert!(last.hash.is_none(), "and no digest is held");
        // The look that follows takes the digest, and the buffer is as any other.
        last.lazy = false;
        last.hash = Some(digest(&[1, 2, 3]));
        assert!(!last.never_read());
        // `forget` starts over.
        assert!(Last::default().never_read());
    }
}

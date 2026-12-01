//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// The same with `VICTORY_STAGING_PACK`: 256 MiB.
const PACK_KEPT: usize = 4;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Empty blocks of staging that may be held past the spare ones for a while
/// ([`staging_hold_ms`]): 2 GiB of them.
const HOLD_MOST: usize = 32;

/// How long an empty block of staging past the spare ones is held before it is
/// let go, in milliseconds (`VICTORY_STAGING_HOLD_MS`; 0, off: at once).
///
/// While the card stands over 85 % of its budget (every scene on a 4060 of 8 GB:
/// 7.75-7.95 of 7.19 GB) only [`SPARE`] empty blocks stay, and a scene entry that
/// sends up 1-2 GB of texture data a frame needs those blocks back within
/// seconds: 9-28 blocks of 64 MiB were let go and made again in every 5 s of
/// the minute of entry (run NAV2-a, the store: 0.6-1.8 GB of fresh upload
/// memory per 5 s, against 0-0.6 GB in a steady scene), each one a driver call
/// and 16,384 first-touch page faults of the 42-64k faults a frame the entry
/// shows (the process's kernel time 123 -> 497 ms a frame). Held, the blocks are
/// there for the next burst. Staging is the PC's memory, not the card's:
/// nothing is held under memory pressure ([`crate::residency::pressured`]) or
/// in the lean levels ([`crate::lean`]), and never more than [`HOLD_MOST`]
/// past the spare ones.
fn staging_hold_ms(strict: bool) -> u64 {
    if strict || crate::lean::level() >= 1 {
        return 0;
    }
    crate::ab::live_value!("VICTORY_STAGING_HOLD_MS", u64, |v| v
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0))
}

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    // VGROW2 (`VICTORY_VRAM_RELIEF`): while the card is pressed (the layer's budget lowered, or its use at the system's) the
    // blocks of textures keep one empty block, not two: the one that goes is 64 MB of the card the system counts against us.
    let pressed = crate::relief::look(memory);
    let textures = crate::relief::spare_limit(pressed, limit);
    SPARES.store(textures, Ordering::Relaxed);
    let tick = now();
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    if let Ok(mut pool) = TEXTURES.try_lock() {
        let before = pool.blocks();
        pool.reclaim(tick, textures, true);
        if pressed {
            let went = before.saturating_sub(pool.blocks());
            crate::relief::STATS[crate::relief::SPARE_FREED].fetch_add(went as u64, Ordering::Relaxed);
        }
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        // (`VICTORY_STAGING_SPARE`, `VICTORY_RAM_LEAN`: fewer.)
        pool.most = crate::lean::staging_spare(STAGING_KEPT);
        if pack_level() >= 1 {
            // (`VICTORY_STAGING_PACK`: empty blocks are given back promptly.)
            pool.most = pool.most.min(PACK_KEPT);
        }
        let critical = crate::residency::critical_commit();
        pool.hold = staging_hold_ms(critical || pressure);
        let staging_limit = if critical {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        pool.reclaim(tick, staging_limit, true);
    }
    if pack2_on() {
        // (`VICTORY_STAGING_PACK2`: the lanes' empty blocks go as the others' do, and fewer are kept at rest.)
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        LANES.sweep(tick, staging_limit);
    }
    if shared_on()
        && let Ok(mut pool) = SHARED.try_lock()
    {
        let kept = shared_kept();
        pool.most = kept;
        let limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            kept
        };
        pool.reclaim(tick, limit, true);
    }
    drain_staging(tick);
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch, and
/// their bytes in all.
struct Ranges {
    map: BTreeMap<u64, u64>,
    free: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges { map: BTreeMap::from([(0, size)]), free: size }
    }

    /// Where the lowest place for `len` bytes at a multiple of `align` is, if
    /// there is one: what [`Ranges::take`] would take, without taking it.
    fn place(&self, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        self.map.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })
    }

    fn fits(&self, len: u64, align: u64) -> bool {
        self.place(len, align).is_some()
    }

    /// The place for `len` bytes at a multiple of `align` in the smallest free range that holds it (the lowest of
    /// equals): what [`Ranges::take_best`] would take, without taking it. Big ranges stay whole for the big pieces.
    fn place_best(&self, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        self.map
            .iter()
            .filter_map(|(&start, &size)| {
                let at = start.next_multiple_of(align);
                (at + len <= start + size).then_some((start, size, at))
            })
            .min_by_key(|&(start, size, at)| (start + size - at, start))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let found = self.place(len, align)?;
        Some(self.carve(found, len))
    }

    /// The same in the smallest range that holds it ([`Ranges::place_best`]).
    fn take_best(&mut self, len: u64, align: u64) -> Option<u64> {
        let found = self.place_best(len, align)?;
        Some(self.carve(found, len))
    }

    fn carve(&mut self, (start, size, at): (u64, u64, u64), len: u64) -> u64 {
        self.map.remove(&start);
        if at > start {
            self.map.insert(start, at - start);
        }
        if at + len < start + size {
            self.map.insert(at + len, start + size - at - len);
        }
        self.free -= len;
        at
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        self.free += len;
        if let Some((&before, &size)) = self.map.range(..start).next_back()
            && before + size == start
        {
            self.map.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.map.remove(&(start + len)) {
            len += size;
        }
        self.map.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.map.get(&0) == Some(&size)
    }

    /// The bytes free in all, and the longest free range.
    fn free(&self) -> u64 {
        self.free
    }

    fn longest(&self) -> u64 {
        self.map.values().copied().max().unwrap_or(0)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
    /// When a look found it empty (ms; 0: not seen empty since a piece was
    /// last taken from it), for [`Pool::hold`].
    empty_at: u64,
    /// When its emptying began (ms; 0: not being emptied): no piece is cut
    /// from it meanwhile ([`Pool::plan_drain`]).
    draining: u64,
    /// No emptying of it is begun before this (ms): it was tried and still
    /// held pieces that stayed.
    cool: u64,
    /// While it is being emptied (`VICTORY_VRAM_RELIEF`): the bytes of it in use when they last fell, and when (ms).
    drain_used: u64,
    drain_moved_at: u64,
    /// How many times in a row it was given up (`VICTORY_VRAM_RELIEF`); 0 once it was emptied.
    fails: u32,
    /// The size class of the pieces it was filled with ([`class_of`]; with [`Pool::classes`]): set when a piece is
    /// cut from it while it is empty.
    class: u8,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
    /// How long (ms) an empty block past `spare` is held before it is let go
    /// (0: it goes at once).
    hold: u64,
    /// A new piece is cut from the fullest block that has room for it
    /// (`VICTORY_POOL_FIT`), not from the first.
    best: bool,
    /// When the pool last had to make a block (ms): the compaction waits
    /// until none was made for [`QUIET_MS`], so that it does not work while
    /// the textures of a world are still arriving.
    grown_at: u64,
    /// The pieces that stand for a texture of ours, by the texture's address:
    /// the block it lies in and its bytes ([`texture`]).
    owners: BTreeMap<usize, (usize, u64)>,
    /// The owners that cannot be made again and so keep the block they lie in from ever being emptied
    /// (`VICTORY_TRIM_PIN`, [`Pool::pin`]); none with the switch off.
    pinned: BTreeSet<usize>,
    /// Where a block let go is handed instead of dropped under the lock (`VICTORY_STAGING_ASIDE`, staging only).
    grave: Option<fn(B, u64)>,
    /// `VICTORY_STAGING_MAX_BLOCKS`: no block is made while this many stand (0: no limit). Set by the caller under the
    /// pool's lock, per ask (a bake is not held to it).
    ceiling: usize,
    /// Set by [`Pool::grow`] when the ceiling refused a block; the caller takes it ([`Pool::take_capped`]).
    capped: bool,
    /// The ceiling's refusals: when the run of refusals began (0: none), when the last refusal was (ms), and the length of
    /// the piece it refused.
    refusing_since: u64,
    refused_at: u64,
    refused_len: u64,
    /// The length of the piece being asked for ([`Pool::take_capped`]).
    asking: u64,
    /// While a run of refusals stands in the way, the number of blocks the valve lets the pool have (0: the ceiling).
    raised_to: usize,
    /// `VICTORY_STAGING_PACK`: a piece goes in the smallest free range that holds it ([`Ranges::take_best`]).
    tight: bool,
    /// `VICTORY_STAGING_PACK=2`: a piece goes first to a block that holds pieces of its size class ([`class_of`]).
    classes: bool,
    /// Bytes of each block of this pool ([`BLOCK`]; a lane of `VICTORY_STAGING_PACK2` has smaller ones, [`LANE_SIZE`]).
    size: u64,
}

/// The size class of a piece: under 512 KiB, under 4 MiB, more. Blocks are filled with one class at a time so that the
/// long-lived small pieces do not pin the blocks the big ones come and go in.
fn class_of(len: u64) -> u8 {
    if len < 512 << 10 {
        0
    } else if len < 4 << 20 {
        1
    } else {
        2
    }
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool::with_size(most, BLOCK)
    }

    /// A pool whose blocks are `size` bytes.
    const fn with_size(most: usize, size: u64) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            retry_growth_at: 0,
            hold: 0,
            best: false,
            grown_at: 0,
            owners: BTreeMap::new(),
            pinned: BTreeSet::new(),
            grave: None,
            ceiling: 0,
            capped: false,
            refusing_since: 0,
            refused_at: 0,
            refused_len: 0,
            asking: 0,
            raised_to: 0,
            tight: false,
            classes: false,
            size,
        }
    }

    /// The texture at `raw` cannot be made again: the block it lies in is not chosen to be emptied, and one being emptied
    /// is given up at once, for a while. `true` if it was not pinned before.
    fn pin(&mut self, raw: usize) -> bool {
        self.owners.contains_key(&raw) && self.pinned.insert(raw)
    }

    /// With `VICTORY_TRIM_PIN` off (the A/B flips it at any instant) the pins found while it was on are forgotten: a block
    /// that held a texture that could not move is then chosen and timed out as it was before the switch.
    fn keep_pins(&mut self, on: bool) {
        if !on && !self.pinned.is_empty() {
            self.pinned.clear();
        }
    }

    /// The blocks that hold a pinned owner ([`Pool::pin`]).
    fn pinned_blocks(&self) -> BTreeSet<usize> {
        self.pinned.iter().filter_map(|raw| self.owners.get(raw)).map(|&(block, _)| block).collect()
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { self.size } else { self.size / 2 } {
            return None;
        }
        self.rested(now);
        let found = self.find_ripe_or_oldest(len, align, ripe);
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                self.grown_at = now;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            self.note_unripe(i, ripe);
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(self.size)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.grown_at = now;
                self.add(memory, ripe.started);
            }
        }
        self.cut(i, start, len)
    }

    /// A place in a block that is ripe if one has room; else, with blocks made ahead, in the one that has been there the
    /// longest.
    fn find_ripe_or_oldest(&mut self, len: u64, align: u64, ripe: Ripe) -> Option<(usize, u64)> {
        let mut found = self.find(len, align, ripe);
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| Some((b.as_ref().filter(|b| b.draining == 0)?.made, i)))
                .collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        found
    }

    /// Says (at each power of two) that a texture was cut from a block that is not ripe.
    fn note_unripe(&self, i: usize, ripe: Ripe) {
        if let Some(block) = self.blocks[i].as_ref()
            && !ripe.is(block)
        {
            let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
            }
        }
    }

    /// [`Pool::take_ripe`] without making a block (the caller makes them with no lock held, [`take_aside`]): a piece
    /// from a block that stands, or `None`.
    fn take_ripe_standing(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> Option<(Piece, B, bool)> {
        if len == 0 || len > if ripe.ahead > 0 { self.size } else { self.size / 2 } {
            return None;
        }
        self.rested(now);
        let (i, start) = self.find_ripe_or_oldest(len, align, ripe)?;
        if ripe.ahead > 0 {
            self.note_unripe(i, ripe);
        }
        self.cut(i, start, len)
    }

    /// Whether a block is to be made ahead (fewer empty ones stand than `ripe` asks) and the pool may grow now.
    fn wants_ahead(&self, now: u64, ripe: Ripe) -> bool {
        ripe.ahead > 0 && now >= self.retry_growth_at && self.empty() < ripe.ahead
    }

    /// A block made with no lock held is added (or its making failed: the pool does not try again for a while).
    fn grown(&mut self, memory: Option<B>, now: u64, started: u64) {
        match memory {
            Some(memory) => {
                self.grown_at = now;
                self.add(memory, started);
            }
            None => self.retry_growth_at = now.saturating_add(500),
        }
    }

    /// Where a piece of `len` bytes is cut from a block that stands and is ripe, if one has room.
    fn find(&mut self, len: u64, align: u64, ripe: Ripe) -> Option<(usize, u64)> {
        let mut found = None;
        let (tight, classes, class) = (self.tight, self.classes, class_of(len));
        if self.best {
            // The block with the least free that still has room: blocks fill
            // up one after the other, and those with a few pieces left in
            // them are the ones that empty.
            let fullest = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| Some((i, b.as_ref()?)))
                .filter(|(_, b)| b.draining == 0 && ripe.is(b) && b.free.fits(len, align))
                // (With the classes: a block of this class that holds pieces, then an empty one, then a block of another
                // class. Without: the fullest, an empty block being the emptiest.)
                .min_by_key(|(i, b)| {
                    let rank = match (classes, b.free.whole(self.size), b.class == class) {
                        (false, ..) | (true, false, true) => 0u8,
                        (true, true, _) => 1,
                        (true, false, false) => 2,
                    };
                    (rank, b.free.free(), *i)
                })
                .map(|(i, _)| i);
            if let Some(i) = fullest {
                found = self
                    .blocks[i]
                    .as_mut()
                    .and_then(|b| if tight { b.free.take_best(len, align) } else { b.free.take(len, align) })
                    .map(|start| (i, start));
            }
        } else {
            for (i, block) in self.blocks.iter_mut().enumerate() {
                if let Some(block) = block
                    && block.draining == 0
                    && ripe.is(block)
                    && let Some(start) = block.free.take(len, align)
                {
                    found = Some((i, start));
                    break;
                }
            }
        }
        found
    }

    /// The piece of `len` bytes at `start` of block `i` (the place is taken from its free ranges already).
    fn cut(&mut self, i: usize, start: u64, len: u64) -> Option<(Piece, B, bool)> {
        let block = self.blocks[i].as_mut()?;
        if block.free.free() + len == self.size {
            // It was empty before this piece.
            block.class = class_of(len);
        }
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        block.empty_at = 0;
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// A piece from a block that stands, never making one (the caller made them aside, [`top_up`]).
    fn take_standing(&mut self, len: u64, align: u64, now: u64) -> Option<(Piece, B, bool)> {
        if len == 0 || len > self.size / 2 {
            return None;
        }
        self.rested(now);
        let (i, start) = self.find(len, align, Ripe::ALL)?;
        self.cut(i, start, len)
    }

    /// Blocks with nothing in them that are not being emptied.
    fn empty(&self) -> usize {
        self.blocks.iter().flatten().filter(|b| b.draining == 0 && b.free.whole(self.size)).count()
    }

    /// Whether the pool may make a block now: not within the pause after a failed one, and not past the ceiling (a refusal
    /// is counted and sets `capped`; the valve may open, [`Pool::patience_over`]).
    fn may_grow(&mut self, now: u64) -> bool {
        if now < self.retry_growth_at {
            return false;
        }
        if self.ceiling > 0 {
            let blocks = self.blocks();
            if blocks < self.ceiling {
                // The burst is over: the valve's room goes with it.
                self.raised_to = 0;
            }
            if blocks >= self.ceiling.max(self.raised_to) && !self.patience_over(now, blocks) {
                self.capped = true;
                return false;
            }
        }
        true
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if !self.may_grow(now) {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    /// A block is wanted and the ceiling stands (`blocks` stand): counts the refusal and the time the ceiling held (the gaps
    /// between the refusals of a run), and says whether the run has lasted [`CAP_PATIENCE_MS`]: then the valve opens and the
    /// pool may have a quarter more blocks than it has now (two at least) (every piece may be held by a texture that is sampled, and a ceiling
    /// under the live pieces would hold the textures behind it for ever; the room follows the demand, not one block in
    /// three seconds), and the run begins again. A run ends when a take of a piece as long as the one refused succeeds
    /// ([`Pool::take_capped`]: the pieces that were given back are enough), or when nothing asked for [`CAP_RUN_MS`].
    fn patience_over(&mut self, now: u64, blocks: usize) -> bool {
        if self.refusing_since != 0 && now.saturating_sub(self.refused_at) > CAP_RUN_MS {
            self.refusing_since = 0;
        }
        if self.refusing_since == 0 {
            self.refusing_since = now.max(1);
        } else {
            CAP_STATS[1].fetch_add(now.saturating_sub(self.refused_at), Ordering::Relaxed);
        }
        self.refused_at = now;
        self.refused_len = self.asking;
        if now.saturating_sub(self.refusing_since) >= CAP_PATIENCE_MS {
            self.refusing_since = now;
            self.raised_to = blocks + blocks.div_ceil(4).max(2);
            CAP_STATS[2].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        CAP_STATS[0].fetch_add(1, Ordering::Relaxed);
        false
    }

    /// [`Pool::take`] under `ceiling` blocks (0: none), and whether the ceiling is why nothing was taken.
    fn take_capped(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ceiling: usize,
        make: impl FnMut() -> Option<B>,
    ) -> (Option<(Piece, B, bool)>, bool) {
        self.ceiling = ceiling;
        self.capped = false;
        self.asking = len;
        let taken = self.take(len, align, now, make);
        let capped = self.ended_ask(len, taken.is_some());
        (taken, capped)
    }

    /// The end of an ask under a ceiling ([`Pool::take_capped`], [`take_capped_aside`]): clears it, ends the run of refusals
    /// when a piece as long as the refused one was taken, and says whether the ceiling is why nothing was.
    fn ended_ask(&mut self, len: u64, taken: bool) -> bool {
        self.ceiling = 0;
        if taken && len >= self.refused_len {
            // Progress for the piece that was refused (or a bigger one): the run is over.
            self.refusing_since = 0;
        }
        std::mem::take(&mut self.capped)
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] =
            Some(Block {
                memory,
                free: Ranges::new(self.size),
                used_to: 0,
                made,
                since: crate::host::now_ms(),
                empty_at: 0,
                draining: 0,
                cool: 0,
                drain_used: 0,
                drain_moved_at: 0,
                fails: 0,
                class: 0,
            });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(self.size);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                let Some(b) = block else { continue };
                if b.draining != 0 && b.free.whole(self.size) {
                    // Emptied: it goes like any empty block past the spare ones.
                    b.draining = 0;
                    b.fails = 0;
                    COMPACTED[2].fetch_add(1, Ordering::Relaxed);
                }
                if !b.free.whole(self.size) {
                    b.empty_at = 0;
                    continue;
                }
                if b.empty_at == 0 {
                    b.empty_at = now.max(1);
                }
                spare += 1;
                // Past the spare ones a block goes when it has been empty for
                // the hold (at once without one, or when far past them).
                if spare > most
                    && (self.hold == 0 || now.saturating_sub(b.empty_at) >= self.hold || spare > most + HOLD_MOST)
                {
                    let gone = block.take().map(|b| b.memory);
                    match (self.grave, gone) {
                        (Some(grave), Some(gone)) => grave(gone, self.size),
                        (_, gone) => {
                            let began = crate::stall::start();
                            drop(gone);
                            crate::stall::end(crate::stall::call::LET_GO, began, self.size >> 20);
                        }
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// The bytes of the blocks that stand.
    fn bytes(&self) -> u64 {
        self.blocks() as u64 * self.size
    }

    /// Lets go of the empty blocks past `keep` now, whatever the hold says (the pieces that rested long enough are made
    /// free first); how many blocks went.
    fn trim(&mut self, now: u64, keep: usize) -> usize {
        let before = self.blocks();
        let hold = std::mem::replace(&mut self.hold, 0);
        self.reclaim(now, keep, true);
        self.hold = hold;
        before - self.blocks()
    }

    /// Chooses blocks to empty, and marks them: no piece is cut from them
    /// from now on, and [`Pool::victims`] names the textures that lie in them.
    /// Returns how many blocks are being emptied.
    ///
    /// The free bytes of the blocks that stay (the empty ones among them) are
    /// the room for what is moved out and for what comes; each block emptied
    /// takes `BLOCK` of that room away, so the most that can go is what lies
    /// over `slack`. The blocks with the fewest bytes in use go first: they
    /// are the cheapest to empty. A block that has been tried for
    /// [`DRAIN_MS`] and still holds pieces is left alone for [`COOL_MS`]
    /// (some texture there cannot be moved).
    fn plan_drain(&mut self, now: u64, slack: u64, most: usize) -> usize {
        self.plan_drain_with(now, slack, most, false)
    }

    /// [`Pool::plan_drain`]; with `relief` (`VICTORY_VRAM_RELIEF`, the textures' blocks only) it also
    /// - gives a block up when the bytes in it in use have not fallen for [`crate::relief::STALL_MS`] (a block that does not
    ///   empty took a minute of one of the four places at a time, and 75 of 106 blocks chosen in 8 minutes of a dayroom run
    ///   were given up for it), and keeps it out of the choice longer each time in a row ([`crate::relief::cool_for`]);
    /// - chooses by failures first, then by the bytes in use: the blocks that never failed are tried before the ones that did;
    /// - says, for the first blocks given up, what was left in them.
    fn plan_drain_with(&mut self, now: u64, slack: u64, most: usize, relief: bool) -> usize {
        // (A block that holds a texture that cannot be made again never empties: no waiting out the minute for it.)
        let stuck = self.pinned_blocks();
        let owned = if relief { self.owned_by_block() } else { BTreeMap::new() };
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let Some(b) = b else { continue };
            let used = self.size - b.free.free();
            if relief && b.draining != 0 && used < b.drain_used {
                b.drain_used = used;
                b.drain_moved_at = now;
            }
            let limit = if relief { DRAIN_MS * 3 } else { DRAIN_MS };
            let timed_out = now.saturating_sub(b.draining) >= limit;
            let no_progress = relief && b.draining != 0 && crate::relief::stalled(now, b.drain_moved_at);
            if b.draining != 0 && (timed_out || no_progress || stuck.contains(&i)) && !b.free.whole(self.size) {
                b.draining = 0;
                if relief {
                    b.fails = b.fails.saturating_add(1);
                    b.cool = now + crate::relief::cool_for(b.fails);
                    let stats = &crate::relief::STATS;
                    let gave_up = stats[crate::relief::GAVE_UP].fetch_add(1, Ordering::Relaxed) + 1;
                    stats[crate::relief::LEFT_BYTES].fetch_add(used, Ordering::Relaxed);
                    if no_progress && !timed_out && !stuck.contains(&i) {
                        stats[crate::relief::STALLED].fetch_add(1, Ordering::Relaxed);
                    }
                    if gave_up <= 24 {
                        let (textures, bytes, pinned) = owned.get(&i).copied().unwrap_or_default();
                        tracing::info!(
                            "pool compaction: block {i} given up (failure {} in a row) with {} MB in use: {textures} textures of the pool ({} MB, {pinned} that cannot be made again), {} MB not a texture's (resting or being let go); {} MB when its bytes in use last fell",
                            b.fails,
                            used >> 20,
                            bytes >> 20,
                            used.saturating_sub(bytes) >> 20,
                            b.drain_used >> 20,
                        );
                    }
                } else {
                    b.cool = now + COOL_MS;
                }
                COMPACTED[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        let draining = self.blocks.iter().flatten().filter(|b| b.draining != 0).count();
        if draining >= most || now.saturating_sub(self.grown_at) < quiet_ms() {
            return draining;
        }
        // The room in the blocks that stay, the empty ones too.
        let room: u64 = self.blocks.iter().flatten().filter(|b| b.draining == 0).map(|b| b.free.free()).sum();
        let live_out: u64 = self.blocks.iter().flatten().filter(|b| b.draining != 0).map(|b| self.size - b.free.free()).sum();
        let mut left = room.saturating_sub(live_out);
        // (The blocks that never failed first, then by the bytes in them; with the switch off every block counts as one that never did.)
        let mut candidates: Vec<(u32, u64, usize)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let b = b.as_ref()?;
                (b.draining == 0 && b.cool <= now && !b.free.whole(self.size) && !stuck.contains(&i))
                    .then_some((if relief { b.fails } else { 0 }, self.size - b.free.free(), i))
            })
            .collect();
        candidates.sort_unstable();
        let mut now_draining = draining;
        for (_, _, i) in candidates {
            // Taking this block out takes its room away and puts its pieces in the rest.
            let after = left.saturating_sub(self.size);
            if now_draining >= most || after < slack || left < self.size {
                break;
            }
            if let Some(b) = self.blocks[i].as_mut() {
                b.draining = now.max(1);
                b.drain_used = self.size - b.free.free();
                b.drain_moved_at = now.max(1);
            }
            COMPACTED[0].fetch_add(1, Ordering::Relaxed);
            left = after;
            now_draining += 1;
        }
        now_draining
    }

    /// The textures the pool holds by the block they lie in: how many, their bytes, and how many of them cannot be made again.
    fn owned_by_block(&self) -> BTreeMap<usize, (u64, u64, u64)> {
        let mut out: BTreeMap<usize, (u64, u64, u64)> = BTreeMap::new();
        for (raw, &(block, len)) in &self.owners {
            let entry = out.entry(block).or_default();
            entry.0 += 1;
            entry.1 += len;
            entry.2 += u64::from(self.pinned.contains(raw));
        }
        out
    }

    /// The blocks being emptied now ([`Pool::plan_drain`]).
    fn draining_blocks(&self) -> BTreeSet<usize> {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().filter(|b| b.draining != 0).map(|_| i))
            .collect()
    }

    /// The addresses of the textures that lie in blocks being emptied
    /// ([`Pool::plan_drain`]).
    fn victims(&self) -> BTreeSet<usize> {
        self.owners
            .iter()
            .filter(|(_, (block, _))| self.blocks.get(*block).and_then(Option::as_ref).is_some_and(|b| b.draining != 0))
            .map(|(&raw, _)| raw)
            .collect()
    }

    /// The pool by how full its blocks are, for the line.
    fn report(&self) -> BlocksReport {
        let mut out = BlocksReport::default();
        for b in self.blocks.iter().flatten() {
            let free = b.free.free();
            out.blocks += 1;
            out.free += free;
            out.longest = out.longest.max(b.free.longest());
            out.draining += u32::from(b.draining != 0);
            let at = if free >= self.size {
                0
            } else if free * 4 >= self.size * 3 {
                1
            } else if free * 2 >= self.size {
                2
            } else if free * 4 >= self.size {
                3
            } else {
                4
            };
            out.by_free[at] += 1;
            out.ranges += b.free.map.len() as u64;
        }
        out
    }
}

/// How long the pool must have made no block before the compaction begins
/// to empty one (ms).
const QUIET_MS: u64 = 10_000;
/// [`QUIET_MS`], or `VICTORY_POOL_QUIET_S` seconds (VRAM3: at world entry the pool makes a block every few
/// seconds for a minute and a half, so with the 10 seconds the compaction begins when the textures' peak is over; a
/// shorter quiet gives back the slack while the card is at its fullest, at the price of remaking textures while more
/// are still coming).
fn quiet_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_POOL_QUIET_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(QUIET_MS, |s| s.saturating_mul(1000))
    })
}
/// How long a block is being emptied before it is given up for a while (ms).
const DRAIN_MS: u64 = 60_000;
/// How long a block that was given up is left alone (ms).
const COOL_MS: u64 = 120_000;

/// What the pool of texture blocks looks like: blocks, the bytes free in
/// them, how many are wholly free, three quarters, a half, a quarter free
/// and less; the free ranges in all and the longest; blocks being emptied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlocksReport {
    pub(crate) blocks: u32,
    pub(crate) free: u64,
    pub(crate) by_free: [u32; 5],
    pub(crate) ranges: u64,
    pub(crate) longest: u64,
    pub(crate) draining: u32,
}

/// Blocks chosen to be emptied, textures moved out of them (made again
/// elsewhere), the bytes of those, blocks that got empty, blocks given up.
pub(crate) static COMPACTED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));

/// The texture blocks being made ([`take_aside`]): one at a time, the key is the pool's.
static BLOCK_MAKING: crate::claims::Claims = crate::claims::Claims::new();

/// The staging blocks being made ([`take_aside`] with `VICTORY_STAGING_ASIDE`).
static STAGING_MAKING: crate::claims::Claims = crate::claims::Claims::new();

/// `VICTORY_STAGING_ASIDE=1` (RAMSTALL1, off): the staging pool's blocks are made with its lock let go, as the texture pool's
/// are with `VICTORY_LOCK_ASIDE`, and the blocks it lets go are dropped by a thread of their own, not under the lock. Read once.
fn staging_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGING_ASIDE").is_some_and(|v| v == "1"))
}

/// Blocks of staging let go, waiting for the thread that drops them.
static GRAVE: (Mutex<Vec<(Upload, u64)>>, std::sync::Condvar) = (Mutex::new(Vec::new()), std::sync::Condvar::new());
static GRAVE_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A block of staging let go: a thread of its own drops it (the release of 64 MiB of write-combined memory takes the
/// system as long as its making), unless there is none.
fn upload_grave(block: Upload, size: u64) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-grave".into()).spawn(|| {
            loop {
                let dead: Vec<(Upload, u64)> = {
                    let mut waiting = GRAVE.0.lock().unwrap_or_else(|e| e.into_inner());
                    while waiting.is_empty() {
                        waiting = GRAVE.1.wait(waiting).unwrap_or_else(|e| e.into_inner());
                    }
                    std::mem::take(&mut *waiting)
                };
                for (block, size) in dead {
                    let began = crate::stall::start();
                    drop(block);
                    crate::stall::end(crate::stall::call::LET_GO, began, size >> 20);
                }
            }
        });
        GRAVE_UP.store(spawned.is_ok(), Ordering::Release);
    });
    if !GRAVE_UP.load(Ordering::Acquire) {
        drop(block);
        return;
    }
    GRAVE.0.lock().unwrap_or_else(|e| e.into_inner()).push((block, size));
    GRAVE.1.notify_one();
}

/// [`Pool::take_ripe`] with the lock of the pool let go while a block is made (`VICTORY_LOCK_ASIDE`): a piece from a
/// block that stands, cut under the lock; when none has room one thread makes a block (the others wait for it, with the
/// pool free for whoever finds room), adds it and the asks look again; a block made ahead (`ripe.ahead`) is made by the
/// asker that found few empty ones, if no other is making one. `None` after a few turns without a piece (or while the
/// pool does not grow after a failure): the caller makes the texture on its own, as it does when the pool is not on.
#[allow(clippy::too_many_arguments)]
fn take_aside<B: Clone>(
    pool: &Mutex<Pool<B>>,
    making: &crate::claims::Claims,
    len: u64,
    align: u64,
    now: impl Fn() -> u64,
    ripe: impl Fn() -> Ripe,
    best: impl Fn() -> bool,
    mut make: impl FnMut() -> Option<B>,
) -> Option<(Piece, B, bool)> {
    const KEY: (u64, u64) = (0, 0);
    for _ in 0..4 {
        let r = ripe();
        let mut guard = locked(pool);
        guard.best = best();
        if let Some(got) = guard.take_ripe_standing(len, align, now(), r) {
            let ahead = guard.wants_ahead(now(), r);
            drop(guard);
            if ahead && let Some(_claim) = making.try_claim(KEY) {
                // (Made beside the asker that cut the piece, and not waited for by the others.)
                if locked(pool).wants_ahead(now(), r) {
                    let memory = make();
                    locked(pool).grown(memory, now(), r.started);
                }
            }
            return Some(got);
        }
        if now() < guard.retry_growth_at {
            return None;
        }
        let mut held = Some(guard);
        let Some(_claim) = making.claim(KEY, || drop(held.take())) else {
            // (The maker is done: look again.)
            continue;
        };
        drop(held);
        // (A block made while this one asked for the claim may hold the piece: another is not made for it.)
        if let Some(got) = locked(pool).take_ripe_standing(len, align, now(), r) {
            return Some(got);
        }
        let memory = make();
        locked(pool).grown(memory, now(), r.started);
    }
    None
}

/// [`Pool::take_capped`] with the lock of the pool let go while a block is made (`VICTORY_STAGING_ASIDE`; [`take_aside`]'s
/// pattern with the cap's ceiling): a piece from a block that stands, cut under the lock; when none has room one thread
/// (the claim `making`) asks whether the pool may grow ([`Pool::may_grow`]: the pause after a failure, the ceiling and its
/// valve), makes the block with no lock held and adds it, and the asks look again (four turns at most). Whoever gives a
/// piece back, or cuts one from another block, waits for the lock only for the microseconds it is held. `set` is called
/// under the lock each time the pool is taken (its packing, its grave), `note` under the lock before an answer is given
/// (the lanes' byte counts), and `waited` gets the microseconds spent waiting for the lock. The second is true when the
/// ceiling is why nothing was taken.
#[allow(clippy::too_many_arguments)]
fn take_capped_aside<B: Clone>(
    pool: &Mutex<Pool<B>>,
    making: &crate::claims::Claims,
    len: u64,
    align: u64,
    now: impl Fn() -> u64,
    ceiling: usize,
    set: impl Fn(&mut Pool<B>),
    note: impl Fn(&Pool<B>),
    waited: Option<&AtomicU64>,
    mut make: impl FnMut() -> Option<B>,
) -> (Option<(Piece, B, bool)>, bool) {
    const KEY: (u64, u64) = (0, 0);
    let take_lock = || {
        let asked = std::time::Instant::now();
        let guard = locked(pool);
        if let Some(waited) = waited {
            waited.fetch_add(asked.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        guard
    };
    for _ in 0..4 {
        let mut guard = take_lock();
        set(&mut *guard);
        // (As `take` has it: a piece of nothing or of more than half a block is not pooled, and no block is made for it.)
        if len == 0 || len > guard.size / 2 {
            return (None, false);
        }
        guard.capped = false;
        guard.asking = len;
        if let Some(got) = guard.take_ripe_standing(len, align, now(), Ripe::ALL) {
            guard.ended_ask(len, true);
            note(&*guard);
            return (Some(got), false);
        }
        if now() < guard.retry_growth_at {
            note(&*guard);
            return (None, false);
        }
        let mut held = Some(guard);
        let Some(_claim) = making.claim(KEY, || drop(held.take())) else {
            // (The maker is done: look again.)
            continue;
        };
        drop(held);
        let mut guard = take_lock();
        set(&mut *guard);
        guard.capped = false;
        guard.asking = len;
        // (A block made while this one asked for the claim may hold the piece: another is not made for it.)
        if let Some(got) = guard.take_ripe_standing(len, align, now(), Ripe::ALL) {
            guard.ended_ask(len, true);
            note(&*guard);
            return (Some(got), false);
        }
        guard.ceiling = ceiling;
        if !guard.may_grow(now()) {
            let capped = guard.ended_ask(len, false);
            note(&*guard);
            return (None, capped);
        }
        guard.ceiling = 0;
        drop(guard);
        let memory = make();
        let mut guard = take_lock();
        guard.grown(memory, now(), 0);
        note(&*guard);
    }
    (None, false)
}

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// Whether the blocks of textures are kept dense (`VICTORY_POOL_COMPACT=1`;
/// off by default): textures are cut from the fullest block with room, and
/// while the card is under pressure the blocks with the fewest bytes in use
/// are emptied, their textures made again in the others
/// ([`Pool::plan_drain`], `resource::compact_pool`).
///
/// Textures that came and went left the blocks half empty: in run ARCH2R-a
/// of 3,328 MB of blocks 1,813 MB were free at the window spot, spread over
/// 52 blocks of 64 MB, and no block empties while one of its pieces lives.
pub(crate) fn compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::defaults::var_os("VICTORY_POOL_COMPACT").is_some_and(|v| v == "1"))
}

/// Whether a piece is cut from the fullest block that has room for it
/// (`VICTORY_POOL_FIT=best`, or the compaction): the blocks that stay
/// half empty then are the ones that were never filled, not every one.
pub(crate) fn fit_best() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| compact_on() || std::env::var_os("VICTORY_POOL_FIT").is_some_and(|v| v == "best"))
}

/// The bytes the blocks of textures may keep free past the empty spare ones
/// ([`SPARE`]) before the compaction empties a block: `VICTORY_POOL_SLACK_MB`,
/// 256 by default (room for the textures that come while it works).
fn slack() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("VICTORY_POOL_SLACK_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256)) << 20
}

/// How many bytes of textures the compaction makes again each second:
/// `VICTORY_POOL_COMPACT_MB`, 48 by default (each is read from title memory
/// and sent up again).
pub(crate) fn compact_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("VICTORY_POOL_COMPACT_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(48)) << 20
}

/// The most blocks being emptied at once.
const DRAIN_AT_ONCE: usize = 4;

/// With the compaction on and the card under pressure (the empty blocks kept
/// are [`SPARE`] or fewer): decides which blocks to empty, and says which
/// textures lie in them, by address. `None`: nothing to do now.
pub(crate) fn compact_step(now: u64) -> Option<BTreeSet<usize>> {
    if !compact_on() || SPARES.load(Ordering::Relaxed) > SPARE {
        return None;
    }
    let mut pool = lock(&TEXTURES);
    pool.keep_pins(crate::host::trim::pin());
    pool.plan_drain_with(now, slack(), DRAIN_AT_ONCE, crate::relief::on());
    let victims = pool.victims();
    (!victims.is_empty()).then_some(victims)
}

/// The textures the compaction found it cannot make again, by why ([`pin_owner`]): written into by the host, aliased,
/// not filled by the title; and how many the pool pins now.
pub(crate) static PINNED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The texture at `raw` cannot be made again and why (`why`: an index of [`PINNED`]): its block is let be
/// (`VICTORY_TRIM_PIN`). Said once for each texture.
pub(crate) fn pin_owner(raw: usize, why: usize) {
    if lock(&TEXTURES).pin(raw) {
        PINNED[why.min(2)].fetch_add(1, Ordering::Relaxed);
    }
}

/// The textures pinned now and the blocks they hold (the census line).
pub(crate) fn pinned_report() -> (usize, usize) {
    let pool = lock(&TEXTURES);
    (pool.pinned.len(), pool.pinned_blocks().len())
}

/// The free bytes of the blocks of textures: in blocks with nothing in them (they go back at once, past the ones kept) and
/// in blocks that hold textures (the relief's line).
pub(crate) fn free_split() -> (u64, u64) {
    let pool = lock(&TEXTURES);
    pool.blocks.iter().flatten().fold((0u64, 0u64), |(whole, part), b| {
        if b.free.whole(BLOCK) { (whole + BLOCK, part) } else { (whole, part + b.free.free()) }
    })
}

/// The blocks of textures by how full they are (the census line).
pub(crate) fn blocks_report() -> BlocksReport {
    lock(&TEXTURES).report()
}

/// Bytes of the pieces textures hold now.
pub(crate) fn held() -> u64 {
    HELD.load(Ordering::Relaxed)
}

/// Bytes of the blocks of textures, and of the blocks of staging buffers (the
/// PC's memory), for the vram line.
pub(crate) fn texture_bytes() -> u64 {
    lock(&TEXTURES).blocks() as u64 * BLOCK
}

pub(crate) fn staging_bytes() -> u64 {
    lock(&STAGING).blocks() as u64 * BLOCK + LANES.bytes()
}

/// The blocks of staging alive, or `None` while the pool is in use (not waited for: `crate::ram`'s thread asks).
pub(crate) fn staging_blocks_now() -> Option<u64> {
    STAGING.try_lock().ok().map(|pool| pool.blocks() as u64 + LANES.bytes() / BLOCK)
}

/// Lets go of the empty blocks of staging past `keep` now (the pieces that rested long enough are made free first),
/// whatever the hold says; the bytes of the blocks let go. For [`crate::ram`], from its own thread: a pool in use is not
/// waited for.
pub(crate) fn trim_staging(keep: usize) -> u64 {
    if keep == usize::MAX {
        return 0;
    }
    let lanes = LANES.trim(now(), keep);
    let Ok(mut pool) = STAGING.try_lock() else {
        return lanes;
    };
    pool.trim(now(), keep) as u64 * BLOCK + lanes
}

/// Whether the blocks of staging are kept dense (`VICTORY_STAGING_DRAIN=1`; off by default, read once): a texture's
/// staging keeps its piece for as long as the texture is sampled (it is the reference an unchanged texture is not
/// uploaded again against), and a few such pieces, each in a block of its own, hold blocks of 64 MiB of the PC's memory
/// (write-combined, resident from the day it was made) that hold 47 MB of pieces between them (LEV41-0 at rest: 8 blocks,
/// 512 MB, 103 pieces). While nothing was made for [`quiet_ms`] the sparsest blocks are chosen as the textures' blocks
/// are ([`Pool::plan_drain`]: nothing is cut from them from then on), and the stagings that lie in them and that nothing
/// uses are let go; the texture makes a new one, in another block, at its next sample (one detiling and one upload of a
/// texture sampled again, the same as a staging that went idle).
pub(crate) fn drain_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_STAGING_DRAIN") {
        Some(v) => v == "1",
        // (RAM4: `VICTORY_RAM_SMALL` turns it on unless the variable says otherwise.)
        None => crate::ram::small() >= 1,
    })
}

/// The room the blocks that stay must keep free past what comes out of the ones being emptied: two blocks.
const DRAIN_SLACK: u64 = 2 * BLOCK;
/// Blocks emptied at once.
const DRAIN_STAGING_AT_ONCE: usize = 2;

/// Blocks of staging chosen to empty, stagings let go from them and their bytes, since the start (the memory line).
pub(crate) static DRAINED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Once a second, with the drain on ([`drain_on`]): chooses the staging blocks to empty and lets go of the stagings in
/// them that nothing uses.
fn drain_staging(now: u64) {
    if !drain_on() {
        return;
    }
    let mut blocks = BTreeSet::new();
    if let Ok(mut pool) = STAGING.try_lock() {
        let before = COMPACTED[0].load(Ordering::Relaxed);
        pool.plan_drain(now, DRAIN_SLACK, DRAIN_STAGING_AT_ONCE);
        DRAINED[0].fetch_add(COMPACTED[0].load(Ordering::Relaxed).saturating_sub(before), Ordering::Relaxed);
        blocks.extend(pool.draining_blocks());
    }
    if pack2_on() {
        LANES.plan_drain(now, &mut blocks);
    }
    if blocks.is_empty() {
        return;
    }
    let [count, bytes] = crate::texture::drain_staging(&blocks);
    DRAINED[1].fetch_add(count, Ordering::Relaxed);
    DRAINED[2].fetch_add(bytes, Ordering::Relaxed);
}

/// For the memory line: the blocks of staging buffers, and of them how many
/// are empty (kept for the next ask).
#[cfg(feature = "diagnostics")]
pub(crate) fn staging_empty() -> [u64; 2] {
    let pool = lock(&STAGING);
    let empty = pool.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count();
    let lanes = LANES.report();
    [pool.blocks() as u64 + lanes.blocks.iter().sum::<u64>(), empty as u64 + lanes.empty.iter().sum::<u64>()]
}

/// For the memory line (RAM5): the staging blocks against what is in them, and what the cap did.
#[cfg(feature = "diagnostics")]
pub(crate) fn line_staging() -> String {
    let (blocks, free, resting) = {
        let pool = lock(&STAGING);
        let free: u64 = pool.blocks.iter().flatten().map(|b| b.free.free()).sum();
        let resting: u64 = pool.resting.iter().map(|(_, p)| p.len).sum();
        (pool.blocks() as u64, free, resting)
    };
    let all = blocks * BLOCK;
    let live = all.saturating_sub(free + resting);
    let pct = |n: u64| if all == 0 { 0.0 } else { n as f64 * 100.0 / all as f64 };
    let main = format!(
        "memory, staging blocks (VICTORY_STAGING_MAX_BLOCKS={}, VICTORY_STAGING_PACK={}): {} blocks {} MB, {:.0} % of it          in pieces in use ({} MB) and {:.0} % resting after they were given back ({} MB); cap: {} blocks refused (the textures          deferred), {} ms held, {} blocks let through after {} ms of refusals",
        staging_cap(),
        pack_level(),
        blocks,
        all >> 20,
        pct(live),
        live >> 20,
        pct(resting),
        resting >> 20,
        CAP_STATS[0].load(Ordering::Relaxed),
        CAP_STATS[1].load(Ordering::Relaxed),
        CAP_STATS[2].load(Ordering::Relaxed),
        CAP_PATIENCE_MS,
    );
    if !pack2_on() {
        return main;
    }
    format!("{main}; {}", line_pack2())
}

/// `VICTORY_STAGING_PACK2` for the memory line: the lanes' blocks, the bytes they hold and how much of that is pieces in
/// use and pieces resting, and what a producer waited.
#[cfg(feature = "diagnostics")]
fn line_pack2() -> String {
    let r = LANES.report();
    let mb = |a: [u64; LANES_N]| a.map(|n| (n >> 20).to_string()).join("/");
    let count = |a: [u64; LANES_N]| a.map(|n| n.to_string()).join("/");
    let (held, in_use, resting): (u64, u64, u64) = (r.held.iter().sum(), r.in_use.iter().sum(), r.resting.iter().sum());
    let pct = |n: u64| if held == 0 { 0.0 } else { n as f64 * 100.0 / held as f64 };
    let stat = |i: usize| PACK2[i].load(Ordering::Relaxed);
    format!(
        "staging PACK2 (VICTORY_STAGING_PACK2=1, lanes of 8/16/32/64 MiB blocks and 8 MiB for the pieces that stay): blocks {} ({}) hold {} MB ({} MB a lane), pieces in use {} MB ({:.0} %) and resting {} MB ({:.0} %), so the blocks are {:.0} % full of pieces and {:.0} % without a piece in use or resting; {} blocks empty ({}); since the start {} pieces cut, {} blocks made in {} ms of the system's calls (a producer waits that when no block has room), {} ms waiting for a lane's lock, {} pieces placed in a lane of larger blocks because the cap held their own, {} blocks let go",
        r.blocks.iter().sum::<u64>(),
        count(r.blocks),
        held >> 20,
        mb(r.held),
        in_use >> 20,
        pct(in_use),
        resting >> 20,
        pct(resting),
        pct(in_use + resting),
        100.0 - pct(in_use + resting),
        r.empty.iter().sum::<u64>(),
        count(r.empty),
        stat(PACK2_CUT),
        stat(PACK2_MADE),
        stat(PACK2_MAKING_US) / 1000,
        stat(PACK2_LOCK_US) / 1000,
        stat(PACK2_SPILLS),
        stat(PACK2_LET_GO),
    )
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), (lock(&STAGING).blocks() as u64 * BLOCK + LANES.bytes()) >> 20]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece, u8);

/// The lane of a piece of the one pool of 64 MiB blocks (`VICTORY_STAGING_PACK2` off).
const NO_LANE: u8 = u8::MAX;

impl StagingPiece {
    /// The block of staging the piece lies in (for [`drain_staging`]): the number of the block in its pool, and with
    /// `VICTORY_STAGING_PACK2` the lane's number (one more) above it.
    pub(crate) fn block(&self) -> usize {
        block_id(self.1, self.0.block)
    }
}

/// A block's number across the lanes ([`StagingPiece::block`]).
fn block_id(lane: u8, block: usize) -> usize {
    if lane == NO_LANE { block } else { ((usize::from(lane) + 1) << 24) | block }
}

impl Drop for StagingPiece {
    fn drop(&mut self) {
        if self.1 == NO_LANE {
            lock(&STAGING).give(self.0, now());
        } else {
            LANES.give(usize::from(self.1), self.0, now());
        }
    }
}

/// The most blocks of staging that stand (`VICTORY_STAGING_MAX_BLOCKS`, blocks of 64 MiB; 0 or unset: no limit; under
/// 4 it is 4: the pieces of a texture are up to 32 MiB). Read once.
pub(crate) fn staging_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        match std::env::var("VICTORY_STAGING_MAX_BLOCKS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            Some(0) | None => 0,
            Some(n) => n.max(4),
        }
    })
}

/// How the staging blocks are packed (`VICTORY_STAGING_PACK`, read once): 0, as before (the first block with room, the
/// lowest place); 1, a piece goes to the fullest block with room for it and in it to the smallest free range that holds
/// it, and 4 empty blocks at most are kept; 2, also by size class ([`class_of`]). With `VICTORY_STAGING_MAX_BLOCKS` set
/// and no value here, 2.
pub(crate) fn pack_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_STAGING_PACK").ok().and_then(|v| v.trim().parse::<u8>().ok()) {
        Some(n) => n.min(2),
        None if staging_cap() > 0 => 2,
        None => 0,
    })
}

/// Blocks of staging refused by the cap, milliseconds the cap held (the time between refusals of a run), and blocks
/// made past it after [`CAP_PATIENCE_MS`] of a run.
pub(crate) static CAP_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Refusals more than this apart are two runs (the frames of the burst last seconds).
const CAP_RUN_MS: u64 = 5000;
/// A run of refusals this long opens the valve: a quarter more blocks than stand (two at least) (every piece may be held by a texture that is
/// sampled).
const CAP_PATIENCE_MS: u64 = 3000;

/// The ceiling for an ask of the staging: the cap of [`staging_cap`] for the passes that can wait (`picking`: the pass
/// that makes the textures shaders pick by index; its slots stay due and are asked again), none for a bake and none for a
/// table-bound draw, which samples the texture at once and would read an empty one.
fn cap_for(cap: usize, baking: bool, picking: bool) -> usize {
    if baking || !picking { 0 } else { cap }
}

/// Why [`staging`] gave no piece.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Unstaged {
    /// Not pooled (the pool is off, the piece is too big, or no block could be made): the caller may make a buffer of its own.
    NotPooled,
    /// `VICTORY_STAGING_MAX_BLOCKS` is reached and no block has room: the caller defers the texture to its next turn
    /// (the pieces given back rest 2.5 s, and the textures that are let go give theirs).
    Capped,
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `Err`: not pooled, or held back by the cap. `long`: the texture is expected to keep it
/// (`VICTORY_STAGING_PACK2` puts the small ones together, [`lane_for`]).
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
    long: bool,
) -> Result<(StagingPiece, ID3D12Resource, u64, *mut u8), Unstaged> {
    if !on() {
        return Err(Unstaged::NotPooled);
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    // `VICTORY_RAM_GOVERN`: the blocks alive, to say whether the PC has room for one more ([`crate::ram`]).
    let pack2 = pack2_on();
    // (`VICTORY_RAM_FLOOR_MB` counts the blocks alive too.)
    let alive = match (crate::ram::on() || crate::ram::floor_on(), pack2) {
        (false, _) => 0,
        (true, false) => lock(&STAGING).blocks() as u64,
        (true, true) => LANES.bytes() / BLOCK,
    };
    // The cap holds the textures; a bake samples its inputs at once and is not held.
    let cap = cap_for(staging_cap(), crate::texture::BAKING.get(), crate::texture::PICKING.get().is_some());
    // `VICTORY_STAGING_ASIDE`: a block is made with the pool's lock let go (a CreateCommittedResource of 64 MiB of
    // write-combined memory and its residency call take tens to hundreds of ms with the PC's memory short, and held every
    // thread that gives a piece back, the retired textures' drops on the relay thread among them, at that lock), and a
    // block the pool lets go is dropped by the grave thread, not under the lock. In the lanes each has its own lock and
    // its own claim.
    let aside = staging_aside();
    let (taken, capped) = if pack2 {
        // `VICTORY_STAGING_PACK2`: lanes by the piece's size, each with blocks of its own size; the cap is in bytes.
        let grave = aside.then_some(upload_grave as fn(Upload, u64));
        let (got, capped) = LANES.take_via(bytes, long, 512, now(), cap as u64 * BLOCK, grave, |size| {
            let began = std::time::Instant::now();
            let block = make_block(host, size, alive);
            PACK2[PACK2_MAKING_US].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            block
        });
        (got.map(|(piece, lane, memory, again)| (piece, lane as u8, memory, again)), capped)
    } else {
        let level = pack_level();
        let set = |pool: &mut Pool<Upload>| {
            pool.best = level >= 1;
            pool.tight = level >= 1;
            pool.classes = level >= 2;
        };
        let (got, capped) = if aside {
            take_capped_aside(
                &STAGING,
                &STAGING_MAKING,
                bytes,
                512,
                now,
                cap,
                |pool| {
                    set(pool);
                    if pool.grave.is_none() {
                        pool.grave = Some(upload_grave);
                    }
                },
                |_| {},
                None,
                || make_block(host, BLOCK, alive),
            )
        } else {
            let mut pool = lock(&STAGING);
            set(&mut *pool);
            pool.take_capped(bytes, 512, now(), cap, || make_block(host, BLOCK, alive))
        };
        (got.map(|(piece, memory, again)| (piece, NO_LANE, memory, again)), capped)
    };
    let Some((piece, lane, memory, again)) = taken else {
        return Err(if capped { Unstaged::Capped } else { Unstaged::NotPooled });
    };
    let owned = StagingPiece(piece, lane);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Ok((owned, memory.0, piece.start, data))
}

/// A block of staging memory of `size` bytes, if the pool may grow now (the speculative passes wait for headroom; a bake and
/// a table-bound draw sample at once and do not).
fn make_block(host: &crate::host::Host, size: u64, alive: u64) -> Option<Upload> {
    // Only gate speculative bindless prefetch on staging-pool growth
    // headroom; table-bound textures and decoration bakes are sampled
    // immediately and would otherwise read uninitialized/reused VRAM.
    let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
    if speculative && !crate::residency::allow_staging_growth(false) {
        return None;
    }
    if !crate::ram::admit_growth(alive, size, speculative, crate::texture::BAKING.get()) {
        return None;
    }
    let (buffer, data) = host.upload_buffer(size)?;
    crate::host::name(&buffer, || "staging of textures (a block)".into());
    Some(Upload(buffer, data))
}

/// Whether the staging is cut from lanes of blocks of different sizes (`VICTORY_STAGING_PACK2=1`; off by default, read once).
///
/// One pool of 64 MiB blocks holds, at the world load's peak, 3.3 GB of blocks for 0.56 GB of pieces (RAM6: 17 %), and at
/// rest 9 blocks (576 MB) for 47 MB of pieces: the textures a sampled texture keeps (110-190 of them, 0.1-1 MB each) lie
/// in a block each, and a block holds 64 MiB of the PC's memory as long as one piece stays in it. With the lanes
/// ([`LANE_SIZE`]) a piece goes to the lane of its size: the small pieces, which are the ones that stay, lie in blocks of
/// 8 or 16 MiB, so that a piece that stays holds 8 or 16 MiB and not 64, and the big pieces, which come and go, lie in
/// blocks of 32 and 64 MiB that no small piece holds. In each lane a piece goes to the fullest block that has room, in the
/// smallest free range that holds it, and empty blocks past one or two are let go once nothing made a block for
/// [`PACK2_BURST_MS`]. The pieces rest as before ([`REST`]). `VICTORY_STAGING_MAX_BLOCKS` holds in bytes across the
/// lanes, and when a lane may not grow the piece takes room in a lane of larger blocks before the texture is deferred.
pub(crate) fn pack2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STAGING_PACK2").is_ok_and(|v| !matches!(v.trim(), "" | "0")))
}

/// The bytes of a block of each lane of `VICTORY_STAGING_PACK2`. A pool cuts a piece of at most half a block, so each
/// lane holds two of its largest pieces in a block, and many more of the smaller ones.
const LANE_SIZE: [u64; LANES_N] = [8 << 20, 16 << 20, 32 << 20, BLOCK, 8 << 20];
/// The lanes: 0 to 3 by the size of the piece, and 4 for the small pieces that are expected to stay ([`lane_for`]).
const LANES_N: usize = 5;
const LONG_LANE: usize = 4;
/// A piece shorter than these goes to lane 0, 1, 2; the others (up to 32 MiB) to lane 3.
const LANE_UNDER: [u64; 3] = [512 << 10, 2 << 20, 8 << 20];
/// Empty blocks a lane keeps while blocks are being made, and after [`PACK2_BURST_MS`] without one.
const LANE_KEPT_BURST: [usize; LANES_N] = [2, 2, 2, 2, 1];
const LANE_KEPT_REST: [usize; LANES_N] = [1, 1, 1, 0, 0];
/// How long after the last block a lane made it is in a burst (ms).
const PACK2_BURST_MS: u64 = 10_000;

/// The lane of a piece of `len` bytes by its size.
fn lane_of(len: u64) -> usize {
    LANE_UNDER.iter().position(|&under| len < under).unwrap_or(3)
}

/// The lane of a piece that `long` says is expected to stay (the staging of a texture a draw samples through a table: it
/// is kept, and checked, from then on) when it is small: in blocks of its own, where the pieces that stay are packed
/// with one another and not spread over the blocks the pieces that come and go lie in (110-190 pieces of 0.1-1 MB
/// stay at the world load's peak, and each pinned a block of 64 MiB).
fn lane_for(len: u64, long: bool) -> usize {
    if long && len < LANE_UNDER[1] { LONG_LANE } else { lane_of(len) }
}

/// What `VICTORY_STAGING_PACK2` did since the start: pieces cut, blocks made, microseconds the makers spent in the
/// system's calls for them (what a producer waits when no block has room), microseconds spent waiting for a lane's
/// lock, pieces that took room in a lane of larger blocks because the cap held their own, blocks let go.
static PACK2: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const PACK2_CUT: usize = 0;
const PACK2_MADE: usize = 1;
const PACK2_MAKING_US: usize = 2;
const PACK2_LOCK_US: usize = 3;
const PACK2_SPILLS: usize = 4;
const PACK2_LET_GO: usize = 5;

/// The staging pools of `VICTORY_STAGING_PACK2`: one [`Pool`] for each lane, each with its own lock, and the bytes of the
/// blocks each holds (for the cap, read without the lock).
struct Lanes<B> {
    pools: [Mutex<Pool<B>>; LANES_N],
    bytes: [AtomicU64; LANES_N],
    /// The block each lane is making with its lock let go (`VICTORY_STAGING_ASIDE`): one claim for each lane, so that a lane
    /// making a block stops no other lane.
    making: [crate::claims::Claims; LANES_N],
}

/// What the lanes hold, for the memory line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
struct LanesReport {
    blocks: [u64; LANES_N],
    empty: [u64; LANES_N],
    /// Bytes of the blocks, of the pieces in use, and of the pieces resting after they were given back.
    held: [u64; LANES_N],
    in_use: [u64; LANES_N],
    resting: [u64; LANES_N],
}

static LANES: Lanes<Upload> = Lanes::new();

impl<B: Clone> Lanes<B> {
    const fn new() -> Lanes<B> {
        Lanes {
            pools: [
                Mutex::new(Pool::with_size(LANE_KEPT_REST[0], LANE_SIZE[0])),
                Mutex::new(Pool::with_size(LANE_KEPT_REST[1], LANE_SIZE[1])),
                Mutex::new(Pool::with_size(LANE_KEPT_REST[2], LANE_SIZE[2])),
                Mutex::new(Pool::with_size(LANE_KEPT_REST[3], LANE_SIZE[3])),
                Mutex::new(Pool::with_size(LANE_KEPT_REST[4], LANE_SIZE[4])),
            ],
            bytes: [const { AtomicU64::new(0) }; LANES_N],
            making: [const { crate::claims::Claims::new() }; LANES_N],
        }
    }

    /// The bytes of the blocks of all the lanes.
    fn bytes(&self) -> u64 {
        self.bytes.iter().map(|b| b.load(Ordering::Relaxed)).sum()
    }

    /// A piece of `len` bytes, the lane it lies in, its memory, and whether that part was used before; `cap` bytes of
    /// blocks at most (0: no limit); `make(size)` makes a block of `size` bytes when the lane has no room. The second is
    /// true when the cap is why nothing was given (the caller defers the texture): before that the piece takes room in a
    /// lane of larger blocks that stand, if one has it. Nothing here waits for room: the ask that finds none makes a
    /// block, as the one pool did, or is refused at once. With `aside` (`VICTORY_STAGING_ASIDE`: the grave blocks that go are
    /// handed to) the lane's lock is let go while the block is made ([`take_capped_aside`]) and the blocks the lane lets go
    /// go to the grave: nothing that gives a piece back to the lane waits for the system's call for a block.
    #[allow(clippy::too_many_arguments)]
    fn take_via(
        &self,
        len: u64,
        long: bool,
        align: u64,
        now: u64,
        cap: u64,
        aside: Option<fn(B, u64)>,
        mut make: impl FnMut(u64) -> Option<B>,
    ) -> (Option<(Piece, usize, B, bool)>, bool) {
        let lane = lane_for(len, long);
        let size = LANE_SIZE[lane];
        // The lane may have what the cap leaves after the others' blocks, one block at least.
        let ceiling = if cap == 0 {
            0
        } else {
            let others: u64 = (0..LANES_N).filter(|&j| j != lane).map(|j| self.bytes[j].load(Ordering::Relaxed)).sum();
            (cap.saturating_sub(others) / size).max(1) as usize
        };
        let asked = std::time::Instant::now();
        let mut make = || {
            let block = make(size);
            if block.is_some() {
                PACK2[PACK2_MADE].fetch_add(1, Ordering::Relaxed);
            }
            block
        };
        let (got, capped) = if let Some(grave) = aside {
            // (The clock runs on while a block is made.)
            take_capped_aside(
                &self.pools[lane],
                &self.making[lane],
                len,
                align,
                || now + asked.elapsed().as_millis() as u64,
                ceiling,
                |pool| {
                    pool.best = true;
                    pool.tight = true;
                    pool.classes = false;
                    if pool.grave.is_none() {
                        pool.grave = Some(grave);
                    }
                },
                |pool| self.bytes[lane].store(pool.bytes(), Ordering::Relaxed),
                Some(&PACK2[PACK2_LOCK_US]),
                make,
            )
        } else {
            let mut pool = locked(&self.pools[lane]);
            PACK2[PACK2_LOCK_US].fetch_add(asked.elapsed().as_micros() as u64, Ordering::Relaxed);
            pool.best = true;
            pool.tight = true;
            pool.classes = false;
            let taken = pool.take_capped(len, align, now, ceiling, make);
            self.bytes[lane].store(pool.bytes(), Ordering::Relaxed);
            taken
        };
        if let Some((piece, memory, again)) = got {
            PACK2[PACK2_CUT].fetch_add(1, Ordering::Relaxed);
            return (Some((piece, lane, memory, again)), false);
        }
        if capped {
            // The cap holds the lane: room in the blocks of the lanes above it, never in a block made for it.
            for j in lane_of(len) + 1..4 {
                let mut pool = locked(&self.pools[j]);
                pool.best = true;
                pool.tight = true;
                pool.classes = false;
                if let Some((piece, memory, again)) = pool.take_standing(len, align, now) {
                    PACK2[PACK2_CUT].fetch_add(1, Ordering::Relaxed);
                    PACK2[PACK2_SPILLS].fetch_add(1, Ordering::Relaxed);
                    return (Some((piece, j, memory, again)), false);
                }
            }
        }
        (None, capped)
    }

    /// [`Lanes::take_via`] with the lane's lock held while a block is made.
    #[cfg(test)]
    fn take(
        &self,
        len: u64,
        long: bool,
        align: u64,
        now: u64,
        cap: u64,
        make: impl FnMut(u64) -> Option<B>,
    ) -> (Option<(Piece, usize, B, bool)>, bool) {
        self.take_via(len, long, align, now, cap, None, make)
    }

    /// A piece given back to its lane; it rests [`REST`] before it is cut again.
    fn give(&self, lane: usize, piece: Piece, now: u64) {
        locked(&self.pools[lane]).give(piece, now);
    }

    /// Once a second: the pieces that rested long enough are free, the empty blocks past the ones kept go (`limit` caps those
    /// kept; fewer at rest), and the bytes are counted again. A lane in use is not waited for.
    fn sweep(&self, now: u64, limit: usize) {
        for (i, lane) in self.pools.iter().enumerate() {
            let Ok(mut pool) = lane.try_lock() else {
                continue;
            };
            let busy = now.saturating_sub(pool.grown_at) < PACK2_BURST_MS;
            pool.most = if busy { LANE_KEPT_BURST[i] } else { LANE_KEPT_REST[i] };
            pool.hold = 0;
            let before = pool.blocks();
            pool.reclaim(now, limit, true);
            PACK2[PACK2_LET_GO].fetch_add(before.saturating_sub(pool.blocks()) as u64, Ordering::Relaxed);
            self.bytes[i].store(pool.bytes(), Ordering::Relaxed);
        }
    }

    /// Lets go of the empty blocks past `keep` in each lane now; the bytes that went. A lane in use is skipped.
    fn trim(&self, now: u64, keep: usize) -> u64 {
        let mut gone = 0;
        for (i, lane) in self.pools.iter().enumerate() {
            let Ok(mut pool) = lane.try_lock() else {
                continue;
            };
            let before = pool.bytes();
            pool.trim(now, keep);
            gone += before - pool.bytes();
            self.bytes[i].store(pool.bytes(), Ordering::Relaxed);
        }
        gone
    }

    /// `VICTORY_STAGING_DRAIN`: chooses the blocks to empty in each lane and adds their numbers ([`block_id`]) to `out`.
    fn plan_drain(&self, now: u64, out: &mut BTreeSet<usize>) {
        for (i, lane) in self.pools.iter().enumerate() {
            let Ok(mut pool) = lane.try_lock() else {
                continue;
            };
            let before = COMPACTED[0].load(Ordering::Relaxed);
            let slack = 2 * pool.size;
            pool.plan_drain(now, slack, DRAIN_STAGING_AT_ONCE);
            DRAINED[0].fetch_add(COMPACTED[0].load(Ordering::Relaxed).saturating_sub(before), Ordering::Relaxed);
            out.extend(pool.draining_blocks().into_iter().map(|b| block_id(i as u8, b)));
        }
    }

    /// The blocks and the pieces in them, lane by lane.
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    fn report(&self) -> LanesReport {
        let mut out = LanesReport::default();
        for (i, lane) in self.pools.iter().enumerate() {
            let pool = locked(lane);
            let free: u64 = pool.blocks.iter().flatten().map(|b| b.free.free()).sum();
            out.blocks[i] = pool.blocks() as u64;
            out.empty[i] = pool.blocks.iter().flatten().filter(|b| b.free.whole(pool.size)).count() as u64;
            out.held[i] = pool.bytes();
            out.resting[i] = pool.resting.iter().map(|(_, p)| p.len).sum();
            out.in_use[i] = pool.bytes().saturating_sub(free + out.resting[i]);
        }
        out
    }
}

/// Blocks made ahead when `VICTORY_SHARED_POOL_AHEAD` is not set: 28 (1.8 GB of the PC's memory; the cutscene bundle's
/// value, integ51). This crate's own tests read it as 0, as before it was a default.
const AHEAD_DEFAULT: usize = if cfg!(test) { 0 } else { 28 };

/// Blocks of the PC's memory that stay empty past the ones in use ([`shared`]); more while `VICTORY_SHARED_POOL_AHEAD`
/// made them before the first ask.
const SHARED_KEPT: usize = 4;

/// Blocks of the PC's memory (custom heaps the CPU writes back, the card reads over the bus) that the copies of title
/// buffers in the PC's memory are cut from ([`shared`]).
static SHARED: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SHARED_KEPT));

/// Bytes of the pieces the copies hold now.
static SHARED_HELD: AtomicU64 = AtomicU64::new(0);

/// Pieces cut since the start, blocks made, and pieces cut from memory used before (zeroed).
static SHARED_COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether the PC's side of a title buffer's copy is cut from a block of memory made once, and not an allocation of
/// its own that is made resident and waited for (`VICTORY_SHARED_POOL`; on unless `=0` since integ51, read once).
///
/// Each copy of a title buffer has a buffer in the PC's memory (`Host::shared_buffer`): a committed resource, then
/// `MakeResident`, then a round trip through the system's mapping queue, one thread at a time through
/// `host::combine`. The first pass over the buffer views of the title's heap makes some 4,300 of them in one frame
/// (1.8 GB; 5,829 `MakeResident` calls and 5.4 s of waiting in 4 threads in a pass of 2.4 s; the same pass took 3.2 to
/// 6.8 s in six other runs, and the title's present waits for it), and the scene entry makes some 13,000 more at 1 to
/// 5 ms each. Cut from a block, a copy costs a placed resource and a mapping (tens of microseconds), and the block's
/// one `MakeResident` and mapping serve its 1,024 pieces of 64 KiB.
pub(crate) fn shared_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::ab::bundle_on(std::env::var_os("VICTORY_SHARED_POOL").as_deref()))
}

/// The largest buffer cut from a block, in bytes: 1 MiB, or `VICTORY_SHARED_POOL_KB` (from 64 KiB to 32 MiB, half a
/// block). Larger ones are allocations of their own as before.
fn shared_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let kib = std::env::var("VICTORY_SHARED_POOL_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1024);
        most_of(kib)
    })
}

/// [`shared_most`] for `kib` KiB asked: from 64 KiB to half a block.
fn most_of(kib: u64) -> u64 {
    kib.clamp(64, BLOCK >> 11) << 10
}

/// How many blocks a thread of ours makes at the first ask, while the title waits at its first screens
/// (`VICTORY_SHARED_POOL_AHEAD`: [`AHEAD_DEFAULT`] since integ51, 0: none, 64 at most; each block is 64 MiB of the PC's
/// memory, kept; the maker makes them only while the PC has room: it stops under memory pressure and at a critical commit).
pub(crate) fn shared_ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("VICTORY_SHARED_POOL_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(AHEAD_DEFAULT)
            .min(64)
    })
}

fn shared_kept() -> usize {
    SHARED_KEPT.max(shared_ahead()).max(shared_ready())
}

/// How many empty blocks, resident and mapped, a thread of ours keeps standing (`VICTORY_SHARED_POOL_READY`, 2; 0:
/// none, and the ask that finds no room makes the block itself under the pool's lock, as before; 8 at most).
///
/// A block is a `CreateHeap`, a synchronous `MakeResident` of 64 MiB (3 to 5 ms a batch with the card at its budget,
/// more for a block) and a round trip through the mapping queue. Made by the ask that found no room, with the pool's
/// lock held, every other ask for a piece and every buffer let go of anywhere waited for it, and `shadow::exact` holds
/// the global `EXACT` across `shared_buffer`, so every thread that needs a view's bytes waited too (REVCUT S2-1). Now
/// the ask never makes a block: it cuts from one that stands, or, when none has room, is an allocation of its own (what
/// the pool was made to avoid, but only until the thread has made the next block), and wakes the thread.
fn shared_ready() -> usize {
    static READY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *READY.get_or_init(|| {
        std::env::var("VICTORY_SHARED_POOL_READY").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2).min(8)
    })
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The ask's way: a piece from a block that stands (never making one, no call to the system with the lock held), and
/// whether fewer than `target` empty blocks stand now, so that the maker is to wake.
fn cut_standing<B: Clone>(pool: &Mutex<Pool<B>>, len: u64, now: u64, target: usize) -> (Option<(Piece, B, bool)>, bool) {
    let mut pool = locked(pool);
    let cut = pool.take_standing(len, PLACE, now);
    let low = pool.empty() < target;
    (cut, low)
}

/// The maker's way: makes blocks until `target` empty ones stand, each made with NO lock held (`make` is the
/// `CreateHeap`, the `MakeResident` and the mapping), and added to the pool only when it returns, so that no piece is
/// cut from a block before it is resident and mapped. Stops when `go_on` says so or `make` fails (then the second
/// is true). How many blocks it made, and whether one failed.
fn top_up<B: Clone>(
    pool: &Mutex<Pool<B>>,
    target: usize,
    mut go_on: impl FnMut() -> bool,
    mut make: impl FnMut() -> Option<B>,
) -> (usize, bool) {
    let mut made = 0;
    loop {
        {
            let mut pool = locked(pool);
            // (A block past what the pool keeps would be let go again at once.)
            pool.most = pool.most.max(target);
            if pool.empty() >= target {
                return (made, false);
            }
        }
        if !go_on() {
            return (made, false);
        }
        let Some(block) = make() else { return (made, true) };
        locked(pool).add(block, 0);
        made += 1;
    }
}

/// Buffers lie at multiples of 64 KiB in a heap.
const PLACE: u64 = 64 << 10;

/// The bytes a buffer of `size` takes of a block.
fn piece_len(size: u64) -> u64 {
    size.max(1).next_multiple_of(PLACE)
}

/// Whether a buffer of `size` is cut from a block when `most` is the largest that is.
fn pooled(size: u64, most: u64) -> bool {
    size <= most
}

/// A block: a custom heap in the PC's memory, resident and mapped when this returns.
fn make_shared_block(device: &ID3D12Device) -> Option<ID3D12Heap> {
    let began = std::time::Instant::now();
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, "no block of memory for the copies of title buffers");
        return None;
    }
    let made = heap.as_ref()?;
    if let Err(e) = crate::host::resident(device, made).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, "a block of memory for the copies of title buffers is not resident");
        return None;
    }
    let n = SHARED_COUNT[1].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_multiple_of(8) {
        tracing::info!(
            "memory for the PC's side of the copies of title buffers (VICTORY_SHARED_POOL): block {n} of {} MiB made in {:.1} ms (by the maker, with no lock held), {} pieces cut so far, {} MB held",
            BLOCK >> 20,
            began.elapsed().as_secs_f64() * 1000.0,
            SHARED_COUNT[0].load(Ordering::Relaxed),
            SHARED_HELD.load(Ordering::Relaxed) >> 20
        );
    }
    heap
}

/// Asks that found no block with room and were made as allocations of their own meanwhile.
static SHARED_BEHIND: AtomicU64 = AtomicU64::new(0);

/// Whether the maker is wanted (fewer empty blocks stand than [`shared_ready`]), and the thread's bed.
static MAKER: (Mutex<bool>, std::sync::Condvar) = (Mutex::new(false), std::sync::Condvar::new());
static MAKER_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Wakes the maker (and starts it at the first call).
fn wake_maker() {
    start_maker();
    if !MAKER_WANTED.swap(true, Ordering::AcqRel) {
        *locked(&MAKER.0) = true;
        MAKER.1.notify_one();
    }
}

/// How many empty blocks the maker stands now: `VICTORY_SHARED_POOL_READY`, one under memory pressure, none while the
/// PC is short of commit.
fn ready_target() -> usize {
    let ready = shared_ready();
    if crate::residency::critical_commit() {
        0
    } else if crate::residency::pressured() {
        ready.min(1)
    } else {
        ready
    }
}

/// Starts the maker, once: one thread, below normal. First the blocks of `VICTORY_SHARED_POOL_AHEAD` (the title sits
/// at its first screens; it stops under pressure), then, while it lives, the blocks the asks wake it for
/// ([`shared_ready`]); both with no lock held across a call to the system.
fn start_maker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let ahead = shared_ahead();
    let ready = shared_ready();
    if ahead == 0 && ready == 0 {
        return;
    }
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-shared-warm".into()).spawn(move || {
            use windows::Win32::System::Threading::*;
            // SAFETY: a plain call on our own thread.
            unsafe {
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            let host = loop {
                if let Some(host) = crate::host::host() {
                    break host;
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            };
            let calm = || !crate::residency::pressured() && !crate::residency::critical_commit();
            if ahead > 0 {
                let (made, _) = top_up(&SHARED, ahead, calm, || make_shared_block(&host.device));
                tracing::info!(made, asked = ahead, "blocks of memory for the copies of title buffers made ahead (VICTORY_SHARED_POOL_AHEAD)");
            }
            if ready == 0 {
                return;
            }
            loop {
                {
                    let mut wanted = locked(&MAKER.0);
                    while !*wanted {
                        wanted = MAKER.1.wait(wanted).unwrap_or_else(|e| e.into_inner());
                    }
                    *wanted = false;
                }
                MAKER_WANTED.store(false, Ordering::Release);
                let (_, failed) = top_up(&SHARED, ready_target(), || !crate::residency::critical_commit(), || make_shared_block(&host.device));
                if failed {
                    // Not again at once (the pool's own back-off for a block that is refused): the asks are
                    // allocations of their own meanwhile.
                    std::thread::sleep(std::time::Duration::from_millis(500));
                }
            }
        });
    });
}

/// A buffer of `size` bytes in the PC's memory (the CPU writes it back, shaders read and write it), cut from a block, and
/// its mapping; `None`: not pooled (the switch is off, it is too large, the PC is short of memory or the host refused),
/// and the caller makes an allocation of its own. A piece is the buffer's: it is given back when the last reference to the
/// buffer goes, and cut again two and a half seconds later, zeroed.
pub(crate) fn shared(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !shared_on() || !pooled(size, shared_most()) || crate::residency::critical_commit() {
        return None;
    }
    start_maker();
    shared_piece(host, size)
}

/// [`shared`] without the switch.
fn shared_piece(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let len = piece_len(size);
    let (piece, heap, again) = if shared_ready() == 0 {
        // (The old way, for the A/B: the block is made under the pool's lock by the ask that found no room.)
        lock(&SHARED).take(len, PLACE, now(), || make_shared_block(&host.device))?
    } else {
        let (cut, low) = cut_standing(&SHARED, len, now(), ready_target());
        if low {
            wake_maker();
        }
        match cut {
            Some(cut) => cut,
            None => {
                // No block with room stands: an allocation of its own (the caller's), not a wait for the block.
                let n = SHARED_BEHIND.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("asks for a piece of a block that found none standing and were made as allocations of their own: {n}");
                }
                return None;
            }
        }
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of it is taken.
    let placed = unsafe { host.device.CreatePlacedResource(&heap, piece.start, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) };
    let buffer = match (placed, made) {
        (Ok(()), Some(buffer)) => buffer,
        (placed, _) => {
            if let Err(e) = placed {
                tracing::warn!(error = %e, size, "no buffer in a block of memory for the copies of title buffers");
            }
            lock(&SHARED).give(piece, now());
            return None;
        }
    };
    let mut data: *mut c_void = std::ptr::null_mut();
    // SAFETY: plain mapping of a buffer in memory the CPU reaches.
    let mapped = unsafe { buffer.Map(0, None, Some(&mut data)) };
    if mapped.is_err() || data.is_null() {
        lock(&SHARED).give(piece, now());
        return None;
    }
    let data = data.cast::<u8>();
    SHARED_COUNT[0].fetch_add(1, Ordering::Relaxed);
    if again {
        // A buffer of its own begins as zeros.
        SHARED_COUNT[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: the buffer's own bytes, which no one else has.
        unsafe { std::ptr::write_bytes(data, 0, size.max(1) as usize) };
    }
    SHARED_HELD.fetch_add(len, Ordering::Relaxed);
    give_back_shared(&buffer, piece);
    Some((buffer, data))
}

/// Makes `buffer` give `piece` back when the last reference to it goes.
fn give_back_shared(buffer: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, raw: 0, shared: true }));
    // SAFETY: a COM object of ours with one reference, which this takes and drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused under a buffer that may be alive.
            std::mem::forget(object);
        }
    }
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// The texture's address, as [`Pool::owners`] has it.
    raw: usize,
    /// A buffer of the PC's memory ([`shared`]): its piece goes back to that pool.
    shared: bool,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if gone.shared {
                SHARED_HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                lock(&SHARED).give(gone.piece, now());
                return left;
            }
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            let mut pool = lock(&TEXTURES);
            pool.owners.remove(&gone.raw);
            pool.pinned.remove(&gone.raw);
            pool.give(gone.piece, now());
        }
        left
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    while recent.front().is_some_and(|r| r.1 + 1000 < now) {
        recent.pop_front();
    }
    recent.push_back((texture.as_raw() as usize, now));
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let raw = texture.as_raw() as usize;
    lock(&TEXTURES).owners.insert(raw, (piece.block, piece.len));
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, raw, shared: false }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most): 64 KiB each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    // A block of texture memory: a heap of 64 MiB, resident and mapped when this returns.
    let mut make = || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        if let Some(h) = &heap {
            // Blocks hold the render targets and the textures made whole.
            crate::vram::prioritize(device, h, BLOCK, crate::vram::Class::High);
        }
        heap
    };
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = if crate::claims::aside() {
        // The block is made with the pool's lock let go (`VICTORY_LOCK_ASIDE`): a CreateHeap and a synchronous
        // MakeResident of 64 MiB, a hundred milliseconds with the card at its budget, held every other thread that
        // made a texture, and every texture let go of, at this lock.
        take_aside(
            &TEXTURES,
            &BLOCK_MAKING,
            info.SizeInBytes,
            info.Alignment.max(1),
            now,
            Ripe::now,
            fit_best,
            &mut make,
        )?
    } else {
        {
            let mut pool = lock(&TEXTURES);
            pool.best = fit_best();
            pool
        }
        .take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), &mut make)?
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

/// The real [`Pool`] of the PC-side pieces ([`shared`]) without a device, for the model of the cutscene set
/// (`host::resq::tests`): the same `cut_standing` (the ask's way: a block that stands, never one made), `top_up` (the
/// maker's way: blocks made with no lock held, added when resident and mapped), `give` and rest as `shared_piece` and
/// the maker thread use.
#[cfg(test)]
pub(crate) mod model {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// Milliseconds a piece given back rests.
    pub(crate) const REST_MS: u64 = REST;

    /// The empty blocks the maker keeps standing (`VICTORY_SHARED_POOL_READY`).
    pub(crate) const READY: usize = 2;

    pub(crate) struct Shared {
        pool: Mutex<Pool<u32>>,
        blocks: AtomicU32,
        wanted: AtomicBool,
        /// The blocks whose making is over (resident and mapped): the numbers a block is called by.
        resident: Mutex<BTreeSet<u32>>,
        behind: AtomicU64,
    }

    /// A piece cut: where it lies, how long it is, whether that memory was used before, whether its block was
    /// resident and mapped when it was cut, and the piece to give back.
    pub(crate) struct Cut {
        pub(crate) block: usize,
        pub(crate) start: u64,
        pub(crate) len: u64,
        pub(crate) again: bool,
        pub(crate) resident: bool,
        piece: Piece,
    }

    impl Shared {
        pub(crate) fn new() -> Shared {
            Shared {
                pool: Mutex::new(Pool::new(SHARED_KEPT)),
                blocks: AtomicU32::new(0),
                wanted: AtomicBool::new(false),
                resident: Mutex::new(BTreeSet::new()),
                behind: AtomicU64::new(0),
            }
        }

        /// As `shared_piece` takes it: from a block that stands, and the maker is woken when fewer than [`READY`]
        /// empty ones stand. `None`: no block has room, the ask is an allocation of its own.
        pub(crate) fn take(&self, size: u64, now: u64) -> Option<Cut> {
            let len = piece_len(size);
            let (cut, low) = cut_standing(&self.pool, len, now, READY);
            if low {
                self.wanted.store(true, Ordering::Release);
            }
            let Some((piece, memory, again)) = cut else {
                self.behind.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let resident = locked(&self.resident).contains(&memory);
            Some(Cut { block: piece.block, start: piece.start, len: piece.len, again, resident, piece })
        }

        pub(crate) fn give(&self, cut: &Cut, now: u64) {
            locked(&self.pool).give(cut.piece, now);
        }

        /// Whether the maker was asked for (and not since): what the thread's bed is.
        pub(crate) fn wanted(&self) -> bool {
            self.wanted.swap(false, Ordering::AcqRel)
        }

        /// One round of the maker: blocks are made until [`READY`] empty ones stand, `making` being the residency
        /// call (it runs with no lock of the pool held). How many it made.
        pub(crate) fn make_round(&self, mut making: impl FnMut()) -> usize {
            top_up(
                &self.pool,
                READY,
                || true,
                || {
                    let id = self.blocks.fetch_add(1, Ordering::Relaxed);
                    making();
                    // Resident and mapped: only now does the pool get to see it.
                    locked(&self.resident).insert(id);
                    Some(id)
                },
            )
            .0
        }

        pub(crate) fn blocks(&self) -> u32 {
            self.blocks.load(Ordering::Relaxed)
        }

        /// Asks that found no block standing.
        pub(crate) fn behind(&self) -> u64 {
            self.behind.load(Ordering::Relaxed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    /// The texture pool with `VICTORY_LOCK_ASIDE` (`take_aside`): a block is made with the pool's lock let go, by one
    /// thread (the others wait for it and cut from it); while it is made a piece is cut from a block that stands, and a
    /// piece given back, at once; a refused block leaves the pool as it was and is not asked again for a while.
    #[test]
    fn a_texture_block_is_made_aside_once_and_the_pool_stays_free_meanwhile() {
        use std::sync::atomic::AtomicUsize;
        static CLAIMS: crate::claims::Claims = crate::claims::Claims::new();
        static MAKING: AtomicUsize = AtomicUsize::new(0);
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let pool: Mutex<Pool<u32>> = Mutex::new(Pool::new(SPARE_KEPT));
        let ripe = || Ripe::ALL;
        let make = || {
            MADE.fetch_add(1, Ordering::SeqCst);
            MAKING.store(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(200));
            MAKING.store(0, Ordering::SeqCst);
            Some(7u32)
        };
        // A first block stands, a piece of it is out (so the pool has something to give back meanwhile).
        let first = take_aside(&pool, &CLAIMS, 4096, 4096, || 0, ripe, || false, || Some(1u32)).expect("a block");
        assert_eq!(first.1, 1);
        // Fill that block so that the next asks find no room in it.
        let rest = take_aside(&pool, &CLAIMS, BLOCK / 2, 4096, || 0, ripe, || false, || panic!("made a block for room there is"))
            .expect("half of the block");
        let rest2 = take_aside(&pool, &CLAIMS, BLOCK / 2 - 4096, 4096, || 0, ripe, || false, || panic!("made a block for room there is"))
            .expect("the rest of the block");
        let pool_ref = &pool;
        std::thread::scope(|s| {
            let askers: Vec<_> = (0..4)
                .map(|_| s.spawn(move || take_aside(pool_ref, &CLAIMS, 8192, 4096, || 0, ripe, || false, make).map(|c| c.1)))
                .collect();
            while MAKING.load(Ordering::SeqCst) == 0 {
                std::thread::yield_now();
            }
            // While the block is made the pool answers: a piece given back is cut again, in a few milliseconds.
            let began = std::time::Instant::now();
            locked(&pool).give(rest2.0, 0);
            let got = take_aside(&pool, &CLAIMS, 4096, 4096, || REST, ripe, || false, || panic!("made a block for room there is"));
            assert!(got.is_some(), "a piece given back could not be cut while a block was made");
            assert!(began.elapsed() < std::time::Duration::from_millis(150), "the pool was held while a block was made");
            assert_eq!(MAKING.load(Ordering::SeqCst), 1, "answered only after the block was made");
            for a in askers {
                // (From the new block, or from the room the piece given back made in the first, which they look at again.)
                assert!(matches!(a.join().unwrap(), Some(1 | 7)));
            }
        });
        assert_eq!(MADE.load(Ordering::SeqCst), 1, "one block, whoever asked");
        drop(rest);
        // A refused block: nothing added, no second call while the pool waits to grow again.
        let pool: Mutex<Pool<u32>> = Mutex::new(Pool::new(SPARE_KEPT));
        let calls = AtomicUsize::new(0);
        let refuse = || {
            calls.fetch_add(1, Ordering::SeqCst);
            None
        };
        for _ in 0..3 {
            assert!(take_aside(&pool, &CLAIMS, 4096, 4096, || 10, ripe, || false, refuse).is_none());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(locked(&pool).blocks(), 0);
        assert!(take_aside(&pool, &CLAIMS, 4096, 4096, || 700, ripe, || false, || Some(2u32)).is_some());
    }

    /// With blocks made ahead (`Ripe::ahead`) the asker that cuts and finds few empty blocks makes the next one aside,
    /// and none is made while another is being made.
    #[test]
    fn a_texture_block_is_made_ahead_by_an_asker_that_finds_few_empty() {
        static CLAIMS: crate::claims::Claims = crate::claims::Claims::new();
        let pool: Mutex<Pool<u32>> = Mutex::new(Pool::new(SPARE_KEPT));
        let ripe = || Ripe { started: 0, finished: 0, ahead: 2 };
        let next = std::cell::Cell::new(0u32);
        let make = || {
            next.set(next.get() + 1);
            Some(next.get())
        };
        let got = take_aside(&pool, &CLAIMS, 4096, 4096, || 0, ripe, || false, make).expect("a piece");
        assert_eq!(got.1, 1);
        // The block it was cut from, one with a piece out, and one made ahead.
        assert_eq!(locked(&pool).blocks(), 2);
        // A claim held by another maker: no block is made ahead, the ask still gets its piece.
        let held = CLAIMS.try_claim((0, 0)).expect("free");
        let again = take_aside(&pool, &CLAIMS, 4096, 4096, || 0, ripe, || false, || panic!("made while another makes")).expect("a piece");
        assert_eq!(again.1, 1);
        drop(held);
    }

    /// The ask never makes a block: with none standing it gets nothing (an allocation of its own) and the maker is
    /// wanted; a block made aside is cut from at once; a refused one leaves the pool as it was.
    #[test]
    fn an_ask_never_makes_a_block_and_the_maker_stands_the_spare_ones() {
        let pool: Mutex<Pool<u32>> = Mutex::new(Pool::new(SHARED_KEPT));
        let (cut, low) = cut_standing(&pool, PLACE, 0, 2);
        assert!(cut.is_none() && low, "no block stands: nothing to cut, the maker is wanted");
        assert_eq!(locked(&pool).blocks(), 0, "the ask made no block");
        // A refused block (the call failed): reported, nothing added, no spare counted.
        assert_eq!(top_up(&pool, 2, || true, || None), (0, true));
        assert_eq!(locked(&pool).blocks(), 0);
        // The maker stops when told to, then makes the two spare blocks.
        assert_eq!(top_up(&pool, 2, || false, || Some(1)), (0, false));
        let next = std::cell::Cell::new(10);
        let make = || {
            next.set(next.get() + 1);
            Some(next.get())
        };
        assert_eq!(top_up(&pool, 2, || true, make), (2, false));
        assert_eq!(locked(&pool).empty(), 2);
        // Nothing more is made while two stand.
        assert_eq!(top_up(&pool, 2, || true, || panic!("made one too many")), (0, false));
        // A cut from one of them leaves one empty: the maker is wanted again, and makes exactly one.
        let (cut, low) = cut_standing(&pool, 3 * PLACE, 0, 2);
        let (piece, memory, again) = cut.expect("a block stands");
        assert!((11..=12).contains(&memory) && !again && piece.len == 3 * PLACE);
        assert!(low);
        assert_eq!(top_up(&pool, 2, || true, make), (1, false));
        assert_eq!(locked(&pool).blocks(), 3);
        // The pool keeps what the maker stands (the room() governor keeps more than that).
        assert!(locked(&pool).most >= 2);
        // A piece that is too large for a block is none of the pool's.
        assert!(cut_standing(&pool, BLOCK, 0, 2).0.is_none());
    }

    /// REVCUT S2-1: a block is made with no lock of the pool held. Three threads cut pieces and give them back while
    /// the maker makes a block; the residency call (`making`) waits until they have cut pieces meanwhile, which they
    /// could not if the pool's lock were held across it (the wait times out and the test fails). No piece comes from
    /// a block before it is resident and mapped.
    #[test]
    fn a_block_is_made_with_no_lock_held_while_asks_cut_and_give_pieces_meanwhile() {
        use std::sync::atomic::AtomicBool;
        let shared = model::Shared::new();
        // Two spare blocks stand (made before any ask).
        assert_eq!(shared.make_round(|| {}), model::READY);
        let clock = AtomicU64::new(T0);
        let cuts = AtomicU64::new(0);
        let cuts_while_making = AtomicU64::new(0);
        let making_now = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        let not_resident = AtomicU64::new(0);
        let mut rounds = 0;
        let mut timed_out = false;
        std::thread::scope(|s| {
            for t in 0..3u64 {
                let (shared, clock, cuts, stop, not_resident) = (&shared, &clock, &cuts, &stop, &not_resident);
                let (making_now, cuts_while_making) = (&making_now, &cuts_while_making);
                s.spawn(move || {
                    // Each holds its last eight pieces: the first block is never empty while it runs.
                    let mut ring: std::collections::VecDeque<model::Cut> = std::collections::VecDeque::new();
                    let mut i = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        let now = clock.fetch_add(25, Ordering::Relaxed);
                        match shared.take(PLACE * (1 + (i + t) % 4), now) {
                            Some(cut) => {
                                if !cut.resident {
                                    not_resident.fetch_add(1, Ordering::Relaxed);
                                }
                                cuts.fetch_add(1, Ordering::Relaxed);
                                if making_now.load(Ordering::Relaxed) {
                                    cuts_while_making.fetch_add(1, Ordering::Relaxed);
                                }
                                ring.push_back(cut);
                            }
                            None => std::thread::yield_now(),
                        }
                        if ring.len() > 8
                            && let Some(old) = ring.pop_front()
                        {
                            shared.give(&old, clock.load(Ordering::Relaxed));
                        }
                        i += 1;
                    }
                    for cut in ring {
                        shared.give(&cut, clock.load(Ordering::Relaxed));
                    }
                });
            }
            // The maker: wakes when asked, makes the next spare block with the cutters running. Until it is asked,
            // the title goes on: large pieces (half a block) use the spare blocks up.
            let began = std::time::Instant::now();
            let mut big = Vec::new();
            while rounds < 3 && began.elapsed() < std::time::Duration::from_secs(60) {
                if !shared.wanted() {
                    match shared.take(BLOCK / 2, clock.fetch_add(25, Ordering::Relaxed)) {
                        Some(cut) => big.push(cut),
                        None => std::thread::yield_now(),
                    }
                    continue;
                }
                let made = shared.make_round(|| {
                    making_now.store(true, Ordering::Relaxed);
                    let before = cuts.load(Ordering::Relaxed);
                    let waited = std::time::Instant::now();
                    while cuts.load(Ordering::Relaxed) < before + 50 {
                        if waited.elapsed() > std::time::Duration::from_secs(10) {
                            timed_out = true;
                            break;
                        }
                        std::thread::yield_now();
                    }
                    making_now.store(false, Ordering::Relaxed);
                });
                rounds += usize::from(made > 0);
                if timed_out {
                    break;
                }
            }
            stop.store(true, Ordering::Relaxed);
            drop(big);
        });
        assert!(!timed_out, "no piece could be cut while a block was being made: a lock was held across the call");
        assert_eq!(rounds, 3, "the maker was woken by the asks and made a block each time");
        assert!(cuts_while_making.load(Ordering::Relaxed) >= 120, "pieces were cut while blocks were being made");
        assert_eq!(not_resident.load(Ordering::Relaxed), 0, "a piece was cut from a block before it was resident and mapped");
        assert!(shared.blocks() >= model::READY as u32 + 3);
    }

    /// `VICTORY_STAGING_ASIDE`: a block the pool lets go is handed to its grave (a thread drops it, not the pool's
    /// lock), once for each block, and the pool counts it gone at once.
    #[test]
    fn a_block_let_go_goes_to_the_grave_and_not_to_a_drop_under_the_lock() {
        static HANDED: AtomicU64 = AtomicU64::new(0);
        fn grave(block: u32, size: u64) {
            assert_eq!(size, BLOCK);
            HANDED.fetch_add(u64::from(block), Ordering::Relaxed);
        }
        let mut pool: Pool<u32> = Pool::new(STAGING_KEPT);
        pool.grave = Some(grave);
        for i in 0..4 {
            pool.add(10 + i, 0);
        }
        assert_eq!(pool.blocks(), 4);
        pool.reclaim(1, 1, true);
        assert_eq!(pool.blocks(), 1);
        // The first block stays; the other three (11, 12, 13) were each handed once.
        assert_eq!(HANDED.load(Ordering::Relaxed), 36);
    }

    /// What the governor trims ([`crate::ram`]): empty blocks past the ones kept go at once even with a hold, the
    /// blocks with a piece in use stay, and a piece that rested long enough frees its block.
    #[test]
    fn a_trim_lets_go_of_empty_blocks_past_the_kept_ones_at_once() {
        let mut pool: Pool<u32> = Pool::new(STAGING_KEPT);
        pool.hold = 60_000;
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        assert_eq!(held.block, 0);
        pool.give(resting, 0);
        for i in 0..6 {
            pool.add(10 + i, 0);
        }
        assert_eq!(pool.blocks(), 7);
        // The hold keeps the empty ones (the same pass without the trim).
        pool.reclaim(1, 2, true);
        assert_eq!(pool.blocks(), 7);
        // The trim lets four of the six empty blocks go at once (two are kept, besides the block of the held piece).
        assert_eq!(pool.trim(1, 2), 4);
        assert_eq!(pool.blocks(), 3);
        // The hold is as it was.
        assert_eq!(pool.hold, 60_000);
        // The resting piece is free after REST, and its block is not empty while the held piece lives in it.
        assert_eq!(pool.trim(REST, 0), 2);
        assert_eq!(pool.blocks(), 1);
        pool.give(held, REST);
        assert_eq!(pool.trim(2 * REST, 0), 1);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    /// With a hold, the empty blocks past the spare ones stay until they have
    /// been empty that long; without one they go at the first look.
    #[test]
    fn empty_blocks_past_the_spare_ones_are_held_for_the_hold() {
        let mut pool: Pool<u32> = Pool::new(STAGING_KEPT);
        pool.hold = 5000;
        for i in 0..6 {
            pool.add(i, 0);
        }
        // First seen empty at 1000.
        pool.reclaim(1000, 2, true);
        assert_eq!(pool.blocks(), 6);
        pool.reclaim(5999, 2, true);
        assert_eq!(pool.blocks(), 6);
        pool.reclaim(6000, 2, true);
        assert_eq!(pool.blocks(), 2);
        // The same without a hold: at the first look.
        let mut plain: Pool<u32> = Pool::new(STAGING_KEPT);
        for i in 0..6 {
            plain.add(i, 0);
        }
        plain.reclaim(1000, 2, true);
        assert_eq!(plain.blocks(), 2);
    }

    /// A block that is used begins its hold again when it is empty again; one in use is never let go.
    #[test]
    fn a_held_block_that_is_used_begins_its_hold_again() {
        let mut pool: Pool<u32> = Pool::new(STAGING_KEPT);
        pool.hold = 5000;
        for i in 0..3 {
            pool.add(i, 0);
        }
        // All three seen empty at 1000: one is the spare one, two are held.
        pool.reclaim(1000, 1, true);
        assert_eq!(pool.blocks(), 3);
        // A piece is taken from the first block (the lowest is used first).
        let (piece, _, _) = pool.take(1024, 512, 4000, || None).unwrap();
        assert_eq!(piece.block, 0);
        // Held since 1000 for 5000 ms: the third goes, the second is the spare one, the first is in use.
        pool.reclaim(7000, 1, true);
        assert_eq!(pool.blocks(), 2);
        // The piece comes back (it rests REST ms): the first block is empty at 9500 and is the first
        // to be counted, so it is the spare one, and the second (empty since 1000) goes.
        pool.give(piece, 7000);
        pool.reclaim(7000 + REST, 1, true);
        assert_eq!(pool.blocks(), 1);
        // A new block is held from its first look.
        pool.add(1, 0);
        pool.reclaim(10_000, 1, true);
        assert_eq!(pool.blocks(), 2);
        pool.reclaim(14_999, 1, true);
        assert_eq!(pool.blocks(), 2);
        pool.reclaim(15_000, 1, true);
        assert_eq!(pool.blocks(), 1);
    }

    /// Far past the spare ones nothing is held: the hold has a cap.
    #[test]
    fn the_hold_has_a_cap() {
        let mut pool: Pool<u32> = Pool::new(STAGING_KEPT);
        pool.hold = 60_000;
        for i in 0..(HOLD_MOST + 10) as u32 {
            pool.add(i, 0);
        }
        pool.reclaim(1000, 2, true);
        assert_eq!(pool.blocks(), 2 + HOLD_MOST);
    }

    /// Under memory pressure nothing is held, whatever the switch says.
    #[test]
    fn the_hold_is_off_under_pressure() {
        assert_eq!(staging_hold_ms(true), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096, false).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096, false).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// What a buffer takes of a block, and which buffers are cut from one.
    #[test]
    fn a_buffer_takes_whole_64_kib_and_the_largest_is_what_was_asked_within_a_half_block() {
        assert_eq!(piece_len(0), PLACE);
        assert_eq!(piece_len(1), PLACE);
        assert_eq!(piece_len(256), PLACE);
        assert_eq!(piece_len(PLACE), PLACE);
        assert_eq!(piece_len(PLACE + 1), 2 * PLACE);
        assert_eq!(piece_len(1 << 20), 1 << 20);
        // 1 MiB unless said; from 64 KiB to half a block.
        assert_eq!(most_of(1024), 1 << 20);
        assert_eq!(most_of(0), 64 << 10);
        assert_eq!(most_of(1), 64 << 10);
        assert_eq!(most_of(u64::MAX), BLOCK / 2);
        assert_eq!(most_of(32 << 10), BLOCK / 2);
        assert!(pooled(1, 1 << 20));
        assert!(pooled(1 << 20, 1 << 20));
        assert!(!pooled((1 << 20) + 1, 1 << 20));
    }

    /// The 64 KiB pieces of a block are 1,024, they do not overlap, are not used again before they rested, and a
    /// block with all of them back is let go past the ones kept.
    #[test]
    fn a_block_holds_1024_pieces_of_64_kib_that_rest_before_they_come_again() {
        let mut pool: Pool<u32> = Pool::new(SHARED_KEPT);
        let made = std::cell::Cell::new(0u32);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken = Vec::new();
        for i in 0..1024u64 {
            let (piece, block, again) = pool.take(PLACE, PLACE, 0, make).unwrap();
            assert_eq!(block, 1, "one block holds them");
            assert_eq!(piece.start, i * PLACE, "the lowest place, one after the other");
            assert!(!again, "fresh memory");
            taken.push(piece);
        }
        assert_eq!(made.get(), 1);
        // The 1,025th is in a block of its own.
        let (extra, block, _) = pool.take(PLACE, PLACE, 0, make).unwrap();
        assert_eq!((block, extra.start), (2, 0));
        assert_eq!(made.get(), 2);
        // Given back: not cut again before REST has passed.
        let gave = taken[5];
        pool.give(gave, 1_000);
        let (next, block, _) = pool.take(PLACE, PLACE, 1_000 + REST - 1, make).unwrap();
        assert_ne!((block, next.start), (1, gave.start), "it has not rested");
        let (again_at, block, again) = pool.take(PLACE, PLACE, 1_000 + REST, make).unwrap();
        assert_eq!((block, again_at.start), (1, gave.start), "rested: the same place");
        assert!(again, "memory used before: to be zeroed");
        // Two pieces of different sizes in a row lie at multiples of 64 KiB, apart.
        let mut small: Pool<u32> = Pool::new(SHARED_KEPT);
        let a = small.take(piece_len(100), PLACE, 0, make).unwrap().0;
        let b = small.take(piece_len(PLACE + 1), PLACE, 0, make).unwrap().0;
        let c = small.take(piece_len(1 << 20), PLACE, 0, make).unwrap().0;
        assert_eq!((a.start, a.len), (0, PLACE));
        assert_eq!((b.start, b.len), (PLACE, 2 * PLACE));
        assert_eq!((c.start, c.len), (3 * PLACE, 1 << 20));
        // A block whose pieces all came back goes when more are empty than are kept.
        let mut pool: Pool<u32> = Pool::new(1);
        let mut pieces = Vec::new();
        for _ in 0..3 {
            pieces.push(pool.take(BLOCK / 2, PLACE, 0, make).unwrap().0);
            pieces.push(pool.take(BLOCK / 2, PLACE, 0, make).unwrap().0);
        }
        assert_eq!(pool.blocks(), 3);
        for piece in pieces {
            pool.give(piece, 0);
        }
        pool.reclaim(REST, 1, true);
        assert_eq!(pool.blocks(), 1, "the empty ones past the one kept are let go");
    }

    /// Real buffers on the host's device: each its own range of its block with its own memory, zeros when memory is
    /// used again, a piece back when the last reference to the buffer goes.
    #[test]
    fn buffers_cut_from_a_block_are_buffers_of_their_own() {
        let Some(host) = crate::host::host() else { return };
        let sizes = [1u64, 4096, 65_536, 70_000, 1 << 20, 256, 100_000];
        // (An ask never makes a block: two stand, as the maker leaves them.)
        top_up(&SHARED, 2, || true, || make_shared_block(&host.device));
        let before = SHARED_HELD.load(Ordering::Relaxed);
        let mut got = Vec::new();
        for (i, &size) in sizes.iter().cycle().take(40).enumerate() {
            let Some((buffer, data)) = shared_piece(host, size) else { return };
            // SAFETY: the buffer's own bytes.
            unsafe { std::ptr::write_bytes(data, (i + 1) as u8, size as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            got.push((buffer, data, size, gpu, (i + 1) as u8));
        }
        for (buffer, data, size, gpu, pattern) in &got {
            // SAFETY: the buffer's own bytes, which stay mapped while it lives.
            assert!((0..*size as usize).all(|i| unsafe { *data.add(i) } == *pattern), "no other buffer wrote here");
            // SAFETY: a plain query.
            let width = unsafe { buffer.GetDesc() }.Width;
            assert_eq!(width, (*size).max(1));
            assert_eq!(gpu % 65_536, 0, "buffers lie at multiples of 64 KiB");
            assert_eq!(crate::host::references(buffer), 1, "what the buffer holds is no reference to it");
        }
        let mut ranges: Vec<(u64, u64)> = got.iter().map(|(_, _, size, gpu, _)| (*gpu, *gpu + piece_len(*size))).collect();
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "no two overlap");
        let held = SHARED_HELD.load(Ordering::Relaxed);
        assert!(held >= before + ranges.iter().map(|r| r.1 - r.0).sum::<u64>() / 2, "the pieces are counted as held");
        let resting = || lock(&SHARED).resting.len();
        let rest_before = resting();
        let one = got.pop().unwrap();
        let other = one.0.clone();
        drop(one);
        assert_eq!(resting(), rest_before, "not given back while a reference stands");
        drop(other);
        assert_eq!(resting(), rest_before + 1);
        drop(got);
        // Memory used before is zeros again.
        lock(&SHARED).rested(u64::MAX);
        let Some((_buffer, data)) = shared_piece(host, 4096) else { return };
        // SAFETY: the buffer's own bytes.
        assert!((0..4096).all(|i| unsafe { *data.add(i) } == 0));
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    const MB: u64 = 1 << 20;
    /// A time long after the pool last made a block.
    const T0: u64 = 100_000;

    /// A pool of `n` empty blocks with `live[i]` bytes taken in block `i` (one piece each, by hand).
    fn pool_with(live: &[u64]) -> Pool<u32> {
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        for (i, &bytes) in live.iter().enumerate() {
            let at = pool.add(i as u32, 0);
            if bytes > 0 {
                pool.blocks[at].as_mut().unwrap().free.take(bytes, 1).unwrap();
            }
        }
        pool
    }

    #[test]
    fn free_bytes_follow_what_is_taken_and_given() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.free(), 1024);
        let a = r.take(100, 64).unwrap();
        let b = r.take(200, 64).unwrap();
        // The bytes between the pieces that alignment left stay free.
        assert_eq!(r.free(), 1024 - 300);
        r.give(a, 100);
        assert_eq!(r.free(), 1024 - 200);
        r.give(b, 200);
        assert_eq!(r.free(), 1024);
        assert!(r.whole(1024));
        assert_eq!(r.longest(), 1024);
    }

    #[test]
    fn a_piece_is_cut_from_the_fullest_block_that_has_room_for_it() {
        let mut pool = pool_with(&[40 * MB, 54 * MB, 0]);
        let make = || None::<u32>;
        // The first block with room is block 0; the fullest with room is block 1.
        pool.best = false;
        let (first, _, _) = pool.take(8 * MB, 1, 0, make).unwrap();
        assert_eq!(first.block, 0);
        pool.best = true;
        let (best, _, _) = pool.take(8 * MB, 1, 0, make).unwrap();
        assert_eq!(best.block, 1);
        // What no fuller block has room for goes to the next fullest, and an empty block comes last.
        let (more, _, _) = pool.take(16 * MB, 1, 0, make).unwrap();
        assert_eq!(more.block, 0);
        let (large, _, _) = pool.take(30 * MB, 1, 0, make).unwrap();
        assert_eq!(large.block, 2);
    }

    #[test]
    fn nothing_is_cut_from_a_block_being_emptied() {
        let mut pool = pool_with(&[10 * MB, 10 * MB]);
        pool.blocks[0].as_mut().unwrap().draining = 5;
        let (piece, _, _) = pool.take(MB, 1, 0, || None::<u32>).unwrap();
        assert_eq!(piece.block, 1);
        pool.best = true;
        let (piece, _, _) = pool.take(MB, 1, 0, || None::<u32>).unwrap();
        assert_eq!(piece.block, 1);
        // With the other one full a new block is made, not block 0 used.
        let rest = pool.blocks[1].as_ref().unwrap().free.free();
        pool.blocks[1].as_mut().unwrap().free.take(rest, 1).unwrap();
        let (piece, _, _) = pool.take(MB, 1, 0, || Some(7)).unwrap();
        assert_eq!(piece.block, 2);
    }

    #[test]
    fn the_sparsest_blocks_are_emptied_while_the_rest_have_room_for_them_and_the_slack() {
        // 8, 8, 40, 40, 40, 40 MB in use: 208 MB free in all.
        let live = [8 * MB, 8 * MB, 40 * MB, 40 * MB, 40 * MB, 40 * MB];
        let mut pool = pool_with(&live);
        for (i, &bytes) in live.iter().enumerate() {
            pool.owners.insert(0x1000 + i, (i, bytes));
        }
        // With 64 MB of slack two blocks go: 208 - 128 = 80 free are left, of them 16 are to be filled
        // with what comes out, and a third block would leave 16.
        assert_eq!(pool.plan_drain(T0, 64 * MB, 4), 2);
        assert!(pool.blocks[0].as_ref().unwrap().draining != 0);
        assert!(pool.blocks[1].as_ref().unwrap().draining != 0);
        assert!(pool.blocks[2].as_ref().unwrap().draining == 0);
        assert_eq!(pool.victims(), BTreeSet::from([0x1000, 0x1001]));
        // Asked again: the same two, and no third.
        assert_eq!(pool.plan_drain(T0 + 1000, 64 * MB, 4), 2);
        // Without slack a third one goes; at most `most` are at it.
        assert_eq!(pool.plan_drain(T0 + 2000, 0, 3), 3);
        assert_eq!(pool.plan_drain(T0 + 2000, 0, 3), 3);
    }

    #[test]
    fn nothing_is_emptied_while_blocks_are_still_being_made() {
        let mut pool = pool_with(&[8 * MB, 8 * MB, 8 * MB, 8 * MB]);
        // A block was made when a texture found no room, a moment ago.
        pool.grown_at = T0 - QUIET_MS + 1;
        assert_eq!(pool.plan_drain(T0, 0, 4), 0);
        assert_eq!(pool.plan_drain(T0 + 1, 0, 4), 3);
    }

    #[test]
    fn nothing_is_emptied_when_little_is_free() {
        // Four blocks 60 MB in use: 16 MB free in all.
        let mut pool = pool_with(&[60 * MB; 4]);
        assert_eq!(pool.plan_drain(T0, 0, 4), 0);
        // Plenty free, but the slack asked for is more than there is to spare.
        let mut pool = pool_with(&[8 * MB, 8 * MB]);
        assert_eq!(pool.plan_drain(T0, 100 * MB, 4), 0);
        // Empty blocks are not emptied.
        let mut pool = pool_with(&[0, 0, 0]);
        assert_eq!(pool.plan_drain(T0, 0, 4), 0);
    }

    #[test]
    fn a_block_that_got_empty_is_done_and_one_that_did_not_is_left_alone_for_a_while() {
        let mut pool = pool_with(&[8 * MB, 8 * MB, 8 * MB, 8 * MB]);
        let before = COMPACTED[3].load(Ordering::Relaxed);
        assert_eq!(pool.plan_drain(T0, 0, 1), 1);
        assert_eq!(pool.blocks[0].as_ref().unwrap().draining, T0);
        // Its piece went (taken out by hand, as the texture's release gives it back): it is done.
        let b = pool.blocks[0].as_mut().unwrap();
        b.free.give(0, 8 * MB);
        pool.reclaim(T0 + 1000, SPARE_KEPT, true);
        assert_eq!(pool.blocks[0].as_ref().unwrap().draining, 0);
        // The next block is at it for too long: given up, and not tried again for a while.
        assert_eq!(pool.plan_drain(T0 + 2000, 0, 1), 1);
        let tried = pool.blocks.iter().position(|b| b.as_ref().is_some_and(|b| b.draining != 0)).unwrap();
        assert_eq!(pool.plan_drain(T0 + 2000 + DRAIN_MS, 0, 1), 1, "another block is tried");
        let now_trying = pool.blocks.iter().position(|b| b.as_ref().is_some_and(|b| b.draining != 0)).unwrap();
        assert_ne!(tried, now_trying);
        assert!(pool.blocks[tried].as_ref().unwrap().cool >= T0 + 2000 + DRAIN_MS + COOL_MS);
        assert!(COMPACTED[3].load(Ordering::Relaxed) > before);
    }

    #[test]
    fn a_staging_block_held_by_a_piece_or_two_is_chosen_while_the_rest_have_room_and_empties_when_they_go() {
        // Two blocks with a texture's staging each, two empty ones: the one with the fewest bytes goes while the
        // blocks that stay keep the room of two blocks.
        let mut pool = pool_with(&[2 * MB, 3 * MB, 0, 0]);
        assert_eq!(pool.plan_drain(T0, DRAIN_SLACK, DRAIN_STAGING_AT_ONCE), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([0]));
        // Nothing is cut from it meanwhile, with or without the fullest-first fit.
        for best in [false, true] {
            pool.best = best;
            let (piece, _, _) = pool.take(MB, 1, T0, || None::<u32>).unwrap();
            assert_ne!(piece.block, 0);
        }
        // Its staging is let go (as the texture's release gives the piece back), rests, and the block is empty and
        // goes like any empty block past the spare ones.
        pool.blocks[0].as_mut().unwrap().free.give(0, 2 * MB);
        pool.most = 0;
        pool.reclaim(T0 + 1000, 0, true);
        assert!(pool.draining_blocks().is_empty());
        assert!(pool.blocks[0].is_none(), "the empty block is let go");
        assert!(pool.blocks[1].is_some(), "the block with a piece in it stays");
        // Few blocks and little room: nothing is chosen (the staging of a PC that has made few blocks).
        let mut small = pool_with(&[2 * MB, 3 * MB]);
        assert_eq!(small.plan_drain(T0, DRAIN_SLACK, DRAIN_STAGING_AT_ONCE), 0);
        assert!(small.draining_blocks().is_empty());
    }

    #[test]
    fn a_block_with_a_texture_that_cannot_move_is_not_chosen_and_one_being_emptied_is_given_up_at_once() {
        let live = [8 * MB; 4];
        let mut pool = pool_with(&live);
        for (i, &bytes) in live.iter().enumerate() {
            pool.owners.insert(0x1000 + i, (i, bytes));
        }
        assert_eq!(pool.plan_drain(T0, 0, 1), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([0]));
        // The texture in it is found not to move (the host wrote into it): said once, and only for an owner.
        assert!(pool.pin(0x1000));
        assert!(!pool.pin(0x1000), "said once");
        assert!(!pool.pin(0x9999), "not a texture of the pool");
        assert_eq!(pool.pinned_blocks(), BTreeSet::from([0]));
        // The next look gives the block up at once (not after the minute) and chooses another one.
        let before = COMPACTED[3].load(Ordering::Relaxed);
        assert_eq!(pool.plan_drain(T0 + 1, 0, 1), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([1]));
        assert!(COMPACTED[3].load(Ordering::Relaxed) > before);
        assert!(pool.blocks[0].as_ref().unwrap().cool >= T0 + 1 + COOL_MS);
        // Long after, with the cool-off over, it is still not chosen while its texture lives: the others go first.
        let later = T0 + 1 + COOL_MS + 1;
        pool.plan_drain(later, 0, 4);
        assert!(!pool.draining_blocks().is_empty());
        assert!(!pool.draining_blocks().contains(&0), "{:?}", pool.draining_blocks());
        // The texture goes (as its release does: the owner and the pin are let go): the block can be chosen again.
        pool.owners.remove(&0x1000);
        pool.pinned.remove(&0x1000);
        assert!(pool.pinned_blocks().is_empty());
        // Without a pin (the switch off) nothing here changes what the pool did.
        let mut plain = pool_with(&live);
        for (i, &bytes) in live.iter().enumerate() {
            plain.owners.insert(0x1000 + i, (i, bytes));
        }
        assert_eq!(plain.plan_drain(T0, 0, 1), 1);
        assert_eq!(plain.plan_drain(T0 + 1, 0, 1), 1);
        assert_eq!(plain.draining_blocks(), BTreeSet::from([0]), "the same block until it times out");
    }

    /// REVIEW52 S2: the switch turned off while pins stood (a live A/B flip) leaves none behind.
    #[test]
    fn pins_found_while_the_switch_was_on_are_forgotten_when_it_goes_off() {
        let live = [8 * MB; 4];
        let mut pool = pool_with(&live);
        for (i, &bytes) in live.iter().enumerate() {
            pool.owners.insert(0x1000 + i, (i, bytes));
        }
        assert_eq!(pool.plan_drain(T0, 0, 1), 1);
        assert!(pool.pin(0x1000));
        // Still on: the pin stands.
        pool.keep_pins(true);
        assert_eq!(pool.pinned_blocks(), BTreeSet::from([0]));
        // Off: forgotten, so the block being emptied is kept at it until it times out, as with the switch never on.
        pool.keep_pins(false);
        assert!(pool.pinned.is_empty() && pool.pinned_blocks().is_empty());
        assert_eq!(pool.plan_drain(T0 + 1, 0, 1), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([0]), "not given up at once");
        // And a pin found later (switch on again) is found again from the compaction.
        assert!(pool.pin(0x1000));
    }

    /// VGROW2: the blocks of a dayroom run after its step: 8 sparse ones that hold something the compaction cannot move,
    /// and the pool rotates through them a minute at a time. With the relief a block whose bytes in use do not fall is
    /// given up at 15 s, one that falls is not, a block that failed is tried after the ones that did not, and stays out longer each
    /// time in a row.
    #[test]
    fn a_block_that_does_not_empty_is_given_up_when_it_stops_falling_and_is_tried_last_the_next_time() {
        let stall = crate::relief::STALL_MS;
        let live = [8 * MB; 4];
        let mut pool = pool_with(&live);
        for (i, &bytes) in live.iter().enumerate() {
            pool.owners.insert(0x1000 + i, (i, bytes));
        }
        assert_eq!(pool.plan_drain_with(T0, 0, 1, true), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([0]));
        // Nothing falls: 15 s less a millisecond later it is still at it, at 15 s it is given up and the next is chosen.
        assert_eq!(pool.plan_drain_with(T0 + stall - 1, 0, 1, true), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([0]));
        let before = crate::relief::STATS[crate::relief::GAVE_UP].load(Ordering::Relaxed);
        assert_eq!(pool.plan_drain_with(T0 + stall, 0, 1, true), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([1]));
        assert!(crate::relief::STATS[crate::relief::GAVE_UP].load(Ordering::Relaxed) > before);
        let first = pool.blocks[0].as_ref().unwrap();
        assert_eq!(first.fails, 1);
        assert_eq!(first.cool, T0 + stall + crate::relief::cool_for(1));
        // The next one's bytes fall (a texture of it went): the 15 s are counted from there.
        let moved = T0 + stall + 10_000;
        pool.blocks[1].as_mut().unwrap().free.give(0, 2 * MB);
        assert_eq!(pool.plan_drain_with(moved, 0, 1, true), 1);
        assert_eq!(pool.plan_drain_with(moved + stall - 1, 0, 1, true), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([1]), "it was moving 15 s ago");
        assert_eq!(pool.plan_drain_with(moved + stall, 0, 1, true), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([2]), "then it was given up too");
        // Without the relief the same blocks keep their place for the whole minute, as they did.
        let mut plain = pool_with(&live);
        for (i, &bytes) in live.iter().enumerate() {
            plain.owners.insert(0x1000 + i, (i, bytes));
        }
        assert_eq!(plain.plan_drain_with(T0, 0, 1, false), 1);
        assert_eq!(plain.plan_drain_with(T0 + stall, 0, 1, false), 1);
        assert_eq!(plain.draining_blocks(), BTreeSet::from([0]));
        assert_eq!(plain.plan_drain_with(T0 + DRAIN_MS, 0, 1, false), 1);
        assert_eq!(plain.draining_blocks(), BTreeSet::from([1]));
    }

    #[test]
    fn blocks_that_never_failed_are_chosen_before_the_ones_that_did_and_the_cool_off_grows() {
        let mut pool = pool_with(&[8 * MB, 8 * MB, 8 * MB, 8 * MB]);
        pool.blocks[0].as_mut().unwrap().fails = 2;
        // Block 0 has the same bytes as the others and the lowest place: with the relief it is last, without it first.
        assert_eq!(pool.plan_drain_with(T0, 0, 1, true), 1);
        assert_eq!(pool.draining_blocks(), BTreeSet::from([1]));
        let mut plain = pool_with(&[8 * MB, 8 * MB, 8 * MB, 8 * MB]);
        plain.blocks[0].as_mut().unwrap().fails = 2;
        assert_eq!(plain.plan_drain_with(T0, 0, 1, false), 1);
        assert_eq!(plain.draining_blocks(), BTreeSet::from([0]));
        // A block that fails again after failing once stays out for two cool-offs; one that was emptied starts over.
        let mut again = pool_with(&[8 * MB, 8 * MB]);
        {
            let b = again.blocks[0].as_mut().unwrap();
            b.fails = 1;
            b.draining = T0;
            b.drain_used = 8 * MB;
            b.drain_moved_at = T0;
        }
        let now = T0 + crate::relief::STALL_MS;
        again.plan_drain_with(now, 0, 1, true);
        let b = again.blocks[0].as_ref().unwrap();
        assert_eq!((b.fails, b.draining), (2, 0));
        assert_eq!(b.cool, now + crate::relief::cool_for(2));
        assert_eq!(crate::relief::cool_for(2), 2 * crate::relief::cool_for(1));
        again.blocks[0].as_mut().unwrap().draining = now;
        again.blocks[0].as_mut().unwrap().free.give(0, 8 * MB);
        again.reclaim(now + 1000, SPARE_KEPT, true);
        assert_eq!(again.blocks[0].as_ref().unwrap().fails, 0, "emptied: starts over");
    }

    /// VGROW2: nothing is cut from a block being emptied by any way a piece is looked for: the ripe blocks, the oldest block
    /// when none is ripe, and a block made for it when the only room is in the one being emptied.
    #[test]
    fn nothing_lands_in_a_block_being_emptied_whether_the_other_blocks_are_ripe_or_not() {
        let mut pool = pool_with(&[10 * MB, 10 * MB]);
        pool.blocks[0].as_mut().unwrap().draining = 5;
        // Block 1 was made after the last submission that finished: not ripe, and the only one that is not being emptied.
        pool.blocks[1].as_mut().unwrap().made = 9;
        let ripe = Ripe { started: 9, finished: 3, ahead: 2 };
        let (piece, _, _) = pool.take_ripe(MB, 1, 1_000, ripe, || None::<u32>).unwrap();
        assert_eq!(piece.block, 1);
        // It fills up: a block is made for the next piece, the one being emptied is not used.
        let rest = pool.blocks[1].as_ref().unwrap().free.free();
        pool.blocks[1].as_mut().unwrap().free.take(rest, 1).unwrap();
        let (piece, _, _) = pool.take_ripe(MB, 1, 2_000, ripe, || Some(7u32)).unwrap();
        assert_eq!(piece.block, 2);
        let (piece, _, _) = pool.take_standing(MB, 1, 2_000).unwrap();
        assert_ne!(piece.block, 0);
        pool.best = true;
        let (piece, _, _) = pool.take_standing(MB, 1, 2_000).unwrap();
        assert_ne!(piece.block, 0);
    }

    /// VGROW2: past the budget the pool keeps one empty block, not two; the ones that held pieces stay.
    #[test]
    fn a_pressed_card_lets_the_second_spare_block_go_at_once() {
        let mut pool = pool_with(&[0, 0, 8 * MB]);
        pool.reclaim(T0, 2, true);
        assert_eq!(pool.blocks(), 3, "two spares kept");
        pool.reclaim(T0, crate::relief::spare_limit(true, 2), true);
        assert_eq!(pool.blocks(), 2, "one spare and the block with a texture in it");
        assert!(pool.blocks[2].is_some());
        // Not pressed: as before.
        let mut calm = pool_with(&[0, 0, 8 * MB]);
        calm.reclaim(T0, crate::relief::spare_limit(false, 2), true);
        assert_eq!(calm.blocks(), 3);
    }

    /// VGROW2, a model of the blocks of CHK-FLIP2 after its step: 35 blocks, 8 sparse ones that hold 4 MB that cannot move
    /// (and 6 that can), 4 sparse ones that empty, 23 nearly full. The compaction moves what can move at 48 MB a second (three times
    /// that with the relief while the card is pressed), four blocks at a time. Without the relief the four blocks that cannot empty hold
    /// their places for a minute, the next four for another, and a block that can empty is reached after two minutes; with it
    /// the same blocks are given up at 15 s each and the first clean block is empty before the minute is over.
    #[test]
    fn the_compaction_reaches_the_blocks_that_can_empty_in_seconds_and_not_after_two_minutes() {
        const STAYS: u64 = 4 * MB;
        /// Seconds until a block that can empty is empty (`None`: not in 400 s), and how many blocks were given up by then.
        fn run(relief: bool) -> (Option<u64>, u64) {
            let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
            for i in 0..35usize {
                let at = pool.add(i as u32, 0);
                let bytes = if i < 12 { 10 * MB } else { 56 * MB };
                pool.blocks[at].as_mut().unwrap().free.take(bytes, 1).unwrap();
                pool.owners.insert(0x1000 + i, (i, bytes));
            }
            let per_second = if relief { 3 * 48 * MB } else { 48 * MB };
            let given_up = || COMPACTED[3].load(Ordering::Relaxed);
            let before = given_up();
            for second in 0..400u64 {
                let now = T0 + second * 1000;
                pool.plan_drain_with(now, 256 * MB, 4, relief);
                // What can move leaves the blocks being emptied (the first 4 MB of blocks 0 to 7 never do).
                let mut budget = per_second;
                for i in pool.draining_blocks() {
                    let b = pool.blocks[i].as_mut().unwrap();
                    let stays = if i < 8 { STAYS } else { 0 };
                    let used = BLOCK - b.free.free();
                    if used > stays {
                        let moved = (used - stays).min(budget);
                        b.free.give(used - moved, moved);
                        budget -= moved;
                    }
                }
                pool.reclaim(now, SPARE_KEPT, true);
                if (8..12).any(|i| pool.blocks[i].as_ref().is_some_and(|b| b.free.whole(BLOCK))) {
                    return (Some(second), given_up() - before);
                }
            }
            (None, given_up() - before)
        }
        let (plain, _) = run(false);
        let (relieved, _) = run(true);
        let plain = plain.expect("a block that can empty is reached in the end");
        let relieved = relieved.expect("and with the relief");
        assert!(plain >= 100, "{plain} s: two minutes for the eight blocks that cannot empty");
        assert!(relieved <= 40, "{relieved} s");
        assert!(relieved * 3 <= plain, "{relieved} s against {plain} s");
    }

    #[test]
    fn the_report_counts_blocks_by_how_free_they_are() {
        let pool = pool_with(&[0, 8 * MB, 24 * MB, 40 * MB, 60 * MB]);
        let r = pool.report();
        assert_eq!(r.blocks, 5);
        assert_eq!(r.by_free, [1, 1, 1, 1, 1]);
        assert_eq!(r.free, 5 * BLOCK - (8 + 24 + 40 + 60) * MB);
        assert_eq!(r.longest, BLOCK);
        assert_eq!(r.draining, 0);
    }
    /// RAM5: a piece goes in the smallest free range that holds it, so the big range stays for the big piece.
    #[test]
    fn the_best_fit_takes_the_smallest_range_that_holds_the_piece() {
        let mut ranges = Ranges { map: BTreeMap::from([(0, 1 << 20), (2 << 20, 512 << 10)]), free: (1 << 20) + (512 << 10) };
        let mut first_fit = Ranges { map: ranges.map.clone(), free: ranges.free };
        assert_eq!(first_fit.take(400 << 10, 512), Some(0), "the lowest place");
        assert_eq!(ranges.take_best(400 << 10, 512), Some(2 << 20), "the range that wastes least");
        assert_eq!(ranges.free(), (1 << 20) + (112 << 10));
        // Too big for the small range: the big one.
        assert_eq!(ranges.take_best(600 << 10, 512), Some(0));
        assert_eq!(ranges.take_best(600 << 10, 512), None, "no range holds it");
        // Aligned: the place is the first multiple inside the range.
        let mut odd = Ranges { map: BTreeMap::from([(100, 4096)]), free: 4096 };
        assert_eq!(odd.take_best(1024, 512), Some(512));
    }

    /// RAM5: with a ceiling no block is made past it; the textures wait until pieces come back (they rest 2.5 s), and a
    /// run of refusals that lasts opens the valve by the demand.
    #[test]
    fn the_ceiling_holds_the_blocks_until_pieces_come_back_or_the_wait_is_long() {
        let mut pool: Pool<u32> = Pool::new(8);
        pool.best = true;
        pool.tight = true;
        let made = std::cell::Cell::new(0u32);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut held = Vec::new();
        // Three pieces of 20 MB fit in a block of 64.
        for _ in 0..6 {
            let (taken, capped) = pool.take_capped(20 * MB, 512, 0, 2, make);
            assert!(!capped);
            held.push(taken.unwrap().0);
        }
        assert_eq!((made.get(), pool.blocks()), (2, 2));
        let (none, capped) = pool.take_capped(20 * MB, 512, 10, 2, make);
        assert!(none.is_none() && capped, "the third block is refused");
        assert_eq!(made.get(), 2, "and not made");
        // Without a ceiling (a bake), it is made; three pieces fill it.
        for _ in 0..3 {
            let (bake, capped) = pool.take_capped(20 * MB, 512, 20, 0, make);
            assert!(bake.is_some() && !capped);
        }
        assert_eq!(made.get(), 3);
        // A piece given back is free after REST, and is cut again without a new block.
        let gave = held[1];
        pool.give(gave, 100);
        let (none, capped) = pool.take_capped(20 * MB, 512, 100 + REST - 1, 3, make);
        assert!(none.is_none() && capped, "it has not rested");
        let (again, capped) = pool.take_capped(20 * MB, 512, 100 + REST, 3, make);
        assert!(!capped);
        assert_eq!(again.unwrap().0.start, gave.start);
        assert_eq!(made.get(), 3);
        // Refusals every 500 ms: the run is not broken by the takes of smaller pieces that succeed, and after 3 s the valve
        // opens by a quarter of the blocks (two at least), at once, not one block for each 3 s.
        let mut at = 5_000;
        let mut tried = 0;
        let through = loop {
            at += 500;
            tried += 1;
            assert!(tried < 20, "never let through");
            let (taken, capped) = pool.take_capped(30 * MB, 512, at, 3, make);
            if let Some(taken) = taken {
                assert!(!capped);
                break taken;
            }
            assert!(capped);
            // A small piece is served in between (the 4 MB left of a block): no progress for the 30 MB one.
            let (small, _) = pool.take_capped(MB, 512, at, 3, make);
            assert!(small.is_some() || tried > 1, "a small piece may find room");
        };
        assert!((6..=8).contains(&tried), "after {tried} tries: 3 s of refusals");
        assert_eq!(made.get(), 4);
        assert_eq!(through.1, 4);
        // The valve gave room for two (3 / 4 rounded up, at least 2): one more block comes without waiting.
        let (second, capped) = pool.take_capped(30 * MB, 512, at + 100, 3, make);
        assert!(second.is_some() && !capped, "the room the valve opened");
        let (third, capped) = pool.take_capped(30 * MB, 512, at + 200, 3, make);
        assert!(third.is_some() && !capped, "the second block of it");
        assert_eq!(made.get(), 5);
        // (The new block holds a second piece of 30 MB; then it is full.)
        let (fourth, capped) = pool.take_capped(30 * MB, 512, at + 300, 3, make);
        assert!(fourth.is_some() && !capped);
        assert_eq!(made.get(), 5);
        let (none, capped) = pool.take_capped(30 * MB, 512, at + 400, 3, make);
        assert!(none.is_none() && capped, "the room is used: held again");
    }

    /// RAM5: a run of refusals that is not served is not broken by a long wait between two of them while pieces stay out
    /// (frames of seconds), and ends by a take of a piece as long as the one refused.
    #[test]
    fn the_run_of_refusals_ends_with_a_take_of_the_refused_size_and_not_with_a_gap_of_seconds() {
        let mut pool: Pool<u32> = Pool::new(8);
        pool.best = true;
        let made = std::cell::Cell::new(0u32);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        for _ in 0..3 {
            pool.take_capped(30 * MB, 512, 0, 2, make).0.unwrap();
        }
        // 3 blocks of 30 MB pieces would need 2: 2 stand, ceiling 2 (the 30 MB ones are 2 a block: 4 pieces fit in 2).
        assert_eq!(pool.blocks(), 2);
        pool.take_capped(30 * MB, 512, 0, 2, make).0.unwrap();
        // Refusals 2.5 s apart (long frames): one run, so the valve opens at the second 3 s mark and not never.
        let (none, capped) = pool.take_capped(30 * MB, 512, 10_000, 2, make);
        assert!(none.is_none() && capped);
        let (none, capped) = pool.take_capped(30 * MB, 512, 12_500, 2, make);
        assert!(none.is_none() && capped, "2.5 s into the run");
        // A small piece is served between (no progress for the 30 MB one): the run stands.
        assert!(pool.take_capped(MB, 512, 13_000, 2, make).0.is_some());
        assert_ne!(pool.refusing_since, 0);
        let (taken, capped) = pool.take_capped(30 * MB, 512, 15_000, 2, make);
        assert!(taken.is_some() && !capped, "5 s of one run: the valve is open");
        assert_eq!(pool.blocks(), 3);
        // A bake takes (a bigger piece, progress): the run is over, and the next refusal begins a new one.
        let (taken, _) = pool.take_capped(31 * MB, 512, 15_100, 0, make);
        assert!(taken.is_some());
        assert_eq!(pool.refusing_since, 0);
    }

    /// RAM5 (review S1b): the cap holds the passes that can wait and no draw that samples at once.
    #[test]
    fn the_cap_is_for_the_pass_of_picked_textures_only() {
        assert_eq!(cap_for(24, false, true), 24, "the pass of the textures picked by index: its slots are asked again");
        assert_eq!(cap_for(24, true, true), 0, "a bake samples its inputs at once");
        assert_eq!(cap_for(24, false, false), 0, "a draw through a table samples the texture at once");
        assert_eq!(cap_for(0, false, true), 0, "no cap");
    }

    /// RAM5: with the classes a big piece goes to the block of big pieces before the one of small ones that is fuller,
    /// and without them to the fullest; neither makes a block while one has room.
    #[test]
    fn the_size_classes_keep_small_pieces_out_of_the_blocks_of_big_ones() {
        fn run(classes: bool) -> usize {
            let mut pool: Pool<u32> = Pool::new(8);
            pool.best = true;
            pool.tight = true;
            pool.classes = classes;
            let made = std::cell::Cell::new(0u32);
            let make = || {
                made.set(made.get() + 1);
                Some(made.get())
            };
            // Block 0: small pieces, then 32 MB (fits beside them); the next 32 MB does not fit: block 1 (class big).
            for _ in 0..8 {
                pool.take(100 << 10, 512, 0, make).unwrap();
            }
            assert_eq!(pool.take(32 * MB, 512, 0, make).unwrap().0.block, 0);
            assert_eq!(pool.take(32 * MB, 512, 0, make).unwrap().0.block, 1);
            assert_eq!(made.get(), 2);
            let big = pool.take(6 * MB, 512, 0, make).unwrap().0;
            assert_eq!(made.get(), 2, "it fits where it goes: no new block");
            big.block
        }
        assert_eq!(run(false), 0, "the fullest block that has room");
        assert_eq!(run(true), 1, "the block of big pieces");
    }

    /// RAMSTAGE1: the lane of a piece is by its size, and a piece fits twice in the blocks of its lane (the pool cuts
    /// pieces of at most half a block).
    #[test]
    fn a_piece_goes_to_the_lane_of_its_size_and_fits_twice_in_its_blocks() {
        let at = |len| lane_of(len);
        assert_eq!([at(512), at((512 << 10) - 512), at(512 << 10), at((2 << 20) - 512), at(2 << 20)], [0, 0, 1, 1, 2]);
        assert_eq!([at((8 << 20) - 512), at(8 << 20), at(32 << 20)], [2, 3, 3]);
        // A small piece that is expected to stay has a lane of its own; a big one does not (it is not what stays).
        assert_eq!([lane_for(100 << 10, true), lane_for((2 << 20) - 512, true), lane_for(2 << 20, true)], [LONG_LANE, LONG_LANE, 2]);
        assert_eq!([lane_for(100 << 10, false), lane_for(32 << 20, true)], [0, 3]);
        for len in [512, 100 << 10, (512 << 10) - 512, 512 << 10, (2 << 20) - 512, 2 << 20, (8 << 20) - 512, 8 << 20, 32 << 20] {
            let lanes = Lanes::<u32>::new();
            let (taken, capped) = lanes.take(len, false, 512, 0, 0, |size| Some(size as u32));
            let (piece, lane, block, _) = taken.expect("a piece");
            assert!(!capped);
            assert_eq!(lane, lane_of(len));
            assert_eq!(block, LANE_SIZE[lane] as u32, "a block of the lane's size was made");
            assert!(piece.start + piece.len <= LANE_SIZE[lane] && len <= LANE_SIZE[lane] / 2);
            assert_eq!(lanes.bytes(), LANE_SIZE[lane], "the cap sees the block");
        }
    }

    /// The numbers of the model below: a piece's size (a mix of many small, some middle, a few big) from a generator.
    fn model_piece(r: u64) -> u64 {
        let more = r >> 12;
        let len = match r % 100 {
            0..=69 => (64 + more % 400) << 10,
            70..=89 => (512 + more % 1400) << 10,
            90..=97 => (2 << 20) + more % (6 << 20),
            _ => (8 << 20) + more % (24 << 20),
        };
        len.next_multiple_of(512).min(32 << 20)
    }

    fn model_next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 20
    }

    /// RAMSTAGE1, a model of the world load: 600 steps of 100 ms, 40 pieces cut in each, most given back after 1-4 steps and
    /// 3 % of the small ones kept for the run (the stagings a sampled texture keeps), the pieces rest 2.5 s. The blocks held
    /// by one pool of 64 MiB blocks packed as RAM5b does (best fit, size classes) and by the lanes: the lanes hold no more at
    /// the most, and a good deal less when only the kept pieces are left (they hold 8 or 16 MiB each, not 64).
    #[test]
    fn the_lanes_hold_fewer_blocks_than_one_pool_for_the_same_pieces() {
        const STEPS: u64 = 600;
        let mut rng = 7u64;
        // The script: for each step the pieces cut (length, steps alive; 0: kept).
        let mut script: Vec<Vec<(u64, u64)>> = Vec::new();
        for _ in 0..STEPS {
            let mut step = Vec::new();
            for _ in 0..40 {
                let r = model_next(&mut rng);
                let len = model_piece(r);
                let keep = len < 512 << 10 && model_next(&mut rng) % 100 < 3;
                step.push((len, if keep { 0 } else { 1 + model_next(&mut rng) % 4 }));
            }
            script.push(step);
        }
        // One pool, 64 MiB blocks.
        let mut one: Pool<u32> = Pool::new(4);
        one.best = true;
        one.tight = true;
        one.classes = true;
        let lanes = Lanes::<u32>::new();
        let (mut one_most, mut lanes_most) = (0u64, 0u64);
        let mut due_one: Vec<Vec<Piece>> = vec![Vec::new(); STEPS as usize + 8];
        let mut due_lanes: Vec<Vec<(usize, Piece)>> = vec![Vec::new(); STEPS as usize + 8];
        let (mut n, mut m) = (0u32, 0u32);
        let mut at = 0;
        for (i, step) in script.iter().enumerate() {
            at = 100 * i as u64;
            for piece in due_one[i].drain(..) {
                one.give(piece, at);
            }
            for (lane, piece) in due_lanes[i].drain(..) {
                lanes.give(lane, piece, at);
            }
            for &(len, life) in step {
                let (piece, _, _) = one
                    .take(len, 512, at, || {
                        n += 1;
                        Some(n)
                    })
                    .expect("a piece");
                let (taken, _) = lanes.take(len, life == 0, 512, at, 0, |_| {
                    m += 1;
                    Some(m)
                });
                let (lane_piece, lane, _, _) = taken.expect("a piece in a lane");
                if life > 0 {
                    due_one[i + life as usize].push(piece);
                    due_lanes[i + life as usize].push((lane, lane_piece));
                }
            }
            if i % 10 == 9 {
                one.reclaim(at, 2, true);
                lanes.sweep(at, 2);
            }
            one_most = one_most.max(one.bytes());
            lanes_most = lanes_most.max(lanes.bytes());
        }
        // The run ends: everything not kept is given back, rests, and the sweep lets the empty blocks go.
        for list in due_one.iter_mut() {
            for piece in list.drain(..) {
                one.give(piece, at);
            }
        }
        for list in due_lanes.iter_mut() {
            for (lane, piece) in list.drain(..) {
                lanes.give(lane, piece, at);
            }
        }
        at += 60_000;
        one.reclaim(at, 2, true);
        lanes.sweep(at, 2);
        let (one_rest, lanes_rest) = (one.bytes(), lanes.bytes());
        eprintln!(
            "one pool: most {} MiB, at rest {} MiB; lanes: most {} MiB, at rest {} MiB",
            one_most >> 20,
            one_rest >> 20,
            lanes_most >> 20,
            lanes_rest >> 20
        );
        assert!(lanes_most <= one_most + BLOCK, "the lanes hold no more at the most: {lanes_most} against {one_most}");
        assert!(lanes_rest < one_rest, "the lanes hold less at rest: {lanes_rest} against {one_rest}");
        // The kept pieces (some 130 MiB) lie together in their own lane: little more than their own bytes is held.
        assert!(lanes_rest <= 256 * MB, "the kept pieces are packed: {lanes_rest} bytes held");
    }

    /// RAMSTAGE1, the cap: in bytes across the lanes; a lane that may not grow takes room in a lane of larger blocks that
    /// stands, and only then is refused (the texture is deferred); nothing waits.
    #[test]
    fn the_cap_is_in_bytes_and_a_refused_lane_takes_room_in_a_larger_one() {
        let lanes = Lanes::<u32>::new();
        let cap = BLOCK;
        let made = std::cell::Cell::new(0u32);
        let make = |_| {
            made.set(made.get() + 1);
            Some(made.get())
        };
        // A piece of 20 MiB: a block of 64 MiB in lane 3, which is the whole cap.
        let (big, capped) = lanes.take(20 * MB, false, 512, 0, cap, make);
        assert!(big.is_some() && !capped);
        assert_eq!(lanes.bytes(), BLOCK);
        // The small lane may make one block (the cap leaves it none, but a lane may always have one); the 8 MiB block fills.
        let mut small = Vec::new();
        for _ in 0..20 {
            let (taken, capped) = lanes.take(400 << 10, false, 512, 0, cap, make);
            assert!(!capped);
            small.push(taken.unwrap());
        }
        assert!(small.iter().all(|(_, lane, _, _)| *lane == 0), "20 x 400 KiB fit the 8 MiB block");
        // The next small piece needs a second block of lane 0: refused by the cap, and placed in lane 3's free 44 MiB.
        let (taken, capped) = lanes.take(400 << 10, false, 512, 10, cap, make);
        let (piece, lane, _, _) = taken.expect("room in the larger lane");
        assert!(!capped);
        assert_eq!(lane, 3);
        assert!(piece.start + piece.len <= BLOCK);
        assert_eq!(made.get(), 2, "no block was made for it");
        assert!(PACK2[PACK2_SPILLS].load(Ordering::Relaxed) >= 1);
        // A piece nothing has room for is refused at once, not waited for: 40 MiB of pieces fill lane 3's free space.
        let (fill, _) = lanes.take(30 * MB, false, 512, 20, cap, make);
        assert_eq!(fill.map(|f| f.1), Some(3));
        let (none, capped) = lanes.take(30 * MB, false, 512, 30, cap, make);
        assert!(none.is_none() && capped, "the cap says no, at once");
        // Without a cap (a bake) a block is made.
        let (bake, capped) = lanes.take(30 * MB, false, 512, 40, 0, make);
        assert!(bake.is_some() && !capped);
    }

    /// RAMSTAGE1: at rest the lanes keep one empty block (none of the largest) and a burst keeps two, and a block with a
    /// piece in it is never let go.
    #[test]
    fn the_empty_blocks_a_lane_keeps_fall_at_rest_and_a_block_with_a_piece_stays() {
        let lanes = Lanes::<u32>::new();
        let n = std::cell::Cell::new(0u32);
        let make = |_| {
            n.set(n.get() + 1);
            Some(n.get())
        };
        let mut kept = None;
        let mut pieces = Vec::new();
        // Six blocks of lane 0 (8 MiB: five pieces of 1.5 MiB are not lane 0; use 4 MiB-ish by 100 KiB x 80 = 8 MiB).
        for i in 0..6 * 80 {
            let (taken, _) = lanes.take(100 << 10, false, 512, 0, 0, make);
            let (piece, lane, _, _) = taken.unwrap();
            assert_eq!(lane, 0);
            if i == 3 {
                kept = Some(piece);
            } else {
                pieces.push(piece);
            }
        }
        assert!(lanes.bytes() >= 6 * LANE_SIZE[0]);
        for piece in pieces {
            lanes.give(0, piece, 100);
        }
        // In a burst (a block was made a moment ago) two empty blocks are kept, and the block that holds the kept piece.
        lanes.sweep(100 + REST, usize::MAX);
        assert_eq!(lanes.bytes(), 3 * LANE_SIZE[0], "the kept piece's block and two empty ones");
        // At rest, after PACK2_BURST_MS without a block, one empty block is kept besides.
        lanes.sweep(100 + REST + PACK2_BURST_MS, usize::MAX);
        assert_eq!(lanes.bytes(), 2 * LANE_SIZE[0]);
        // The piece goes: only the one empty block stays.
        lanes.give(0, kept.unwrap(), 100 + REST + PACK2_BURST_MS);
        lanes.sweep(100 + 2 * REST + PACK2_BURST_MS, usize::MAX);
        assert_eq!(lanes.bytes(), LANE_SIZE[0]);
    }

    /// RAMSTAGE1, producers and fences: four threads cut and give back pieces of all sizes with a clock that moves; no two
    /// live pieces overlap, none lies out of its block, none is cut again before it rested ([`REST`]), and when the run ends
    /// everything is given back and the lanes keep one empty block at most in each.
    #[test]
    fn producers_never_overlap_or_reuse_a_piece_before_it_rested() {
        let lanes = Lanes::<u32>::new();
        // The clock is the same for all four threads in a step (a barrier begins each): a thread that is slow does not ask with
        // a time other threads have gone past, which no caller of the pool does (it reads the time as it asks).
        let barrier = std::sync::Barrier::new(4);
        let blocks = AtomicU32::new(0);
        let bad = AtomicU32::new(0);
        // (lane, block, start, len, free at): live pieces have u64::MAX.
        let books: Mutex<Vec<(usize, u32, u64, u64, u64)>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let (lanes, barrier, blocks, bad, books) = (&lanes, &barrier, &blocks, &bad, &books);
                scope.spawn(move || {
                    let mut rng = 11 + t;
                    let mut held: VecDeque<(usize, u32, Piece, u64)> = VecDeque::new();
                    for step in 0..2500u64 {
                        barrier.wait();
                        let now = 1_000 + step * 40;
                        // The pieces whose time has come are given back (the book first: they rest from now).
                        while held.front().is_some_and(|&(_, _, _, due)| due <= step) {
                            let (lane, block, piece, _) = held.pop_front().unwrap();
                            {
                                let mut books = books.lock().unwrap();
                                let entry = books
                                    .iter_mut()
                                    .find(|e| e.0 == lane && e.1 == block && e.2 == piece.start && e.3 == piece.len)
                                    .expect("a piece that was cut");
                                entry.4 = now + REST;
                            }
                            lanes.give(lane, piece, now);
                        }
                        let len = model_piece(model_next(&mut rng));
                        let (taken, _) = lanes.take(len, step % 3 == 0, 512, now, 0, |_| Some(blocks.fetch_add(1, Ordering::Relaxed)));
                        let (piece, lane, block, _) = taken.expect("a piece");
                        if piece.start + piece.len > LANE_SIZE[lane] || piece.start % 512 != 0 || piece.len < len {
                            bad.fetch_add(1, Ordering::Relaxed);
                        }
                        {
                            let mut books = books.lock().unwrap();
                            books.retain(|e| e.4 > now);
                            let clash = books.iter().any(|e| {
                                e.0 == lane && e.1 == block && e.2 < piece.start + piece.len && piece.start < e.2 + e.3
                            });
                            if clash {
                                bad.fetch_add(1, Ordering::Relaxed);
                            }
                            books.push((lane, block, piece.start, piece.len, u64::MAX));
                        }
                        held.push_back((lane, block, piece, step + 1 + model_next(&mut rng) % 6));
                        held.make_contiguous().sort_by_key(|&(_, _, _, due)| due);
                        if step % 50 == 49 {
                            lanes.sweep(now, 2);
                        }
                    }
                    let now = 1_000 + 2500 * 40;
                    for (lane, _, piece, _) in held {
                        lanes.give(lane, piece, now);
                    }
                });
            }
        });
        assert_eq!(bad.load(Ordering::Relaxed), 0, "overlap, a piece out of its block, or one cut again too soon");
        let now = 1_000 + 2500 * 40 + 2 * REST + PACK2_BURST_MS;
        lanes.sweep(now, 2);
        let report = lanes.report();
        assert_eq!(report.in_use, [0; LANES_N]);
        assert_eq!(report.resting, [0; LANES_N]);
        assert!(report.empty.iter().zip(&report.blocks).all(|(e, b)| e == b && *b <= 1), "{report:?}");
    }

    /// RAM7, `VICTORY_STAGING_PACK2` with `VICTORY_STAGING_ASIDE`: while a lane makes a block (a slow fake make), a piece given
    /// back to that lane is taken at once, the other lanes are not held, and a block another lane lets go goes to the grave;
    /// with the lane's lock held across the make (ASIDE off) the same give waits for the make. Returns how long the gives
    /// waited, and the blocks handed to the grave.
    fn lanes_while_a_block_is_made(aside: bool) -> (std::time::Duration, std::time::Duration, u64, u64) {
        use std::sync::atomic::AtomicBool;
        const MAKE_MS: u64 = 400;
        static GRAVED: AtomicU64 = AtomicU64::new(0);
        static GRAVED_SIZE: AtomicU64 = AtomicU64::new(0);
        fn grave(_: u32, size: u64) {
            GRAVED.fetch_add(1, Ordering::SeqCst);
            GRAVED_SIZE.store(size, Ordering::SeqCst);
        }
        GRAVED.store(0, Ordering::SeqCst);
        let via = aside.then_some(grave as fn(u32, u64));
        let lanes = Lanes::<u32>::new();
        let n = AtomicU32::new(0);
        let fast = |_| Some(n.fetch_add(1, Ordering::Relaxed));
        // Lane 0 (8 MiB blocks): three blocks of 81 pieces of 100 KiB, all in use. Lane 2 (32 MiB blocks): three blocks of
        // eight pieces of 4 MiB, all given back at 100 and rested after REST.
        let mut held = Vec::new();
        for _ in 0..3 * 81 {
            let (taken, _) = lanes.take_via(100 << 10, false, 512, 0, 0, via, fast);
            let (piece, lane, _, _) = taken.unwrap();
            assert_eq!(lane, 0);
            held.push(piece);
        }
        let mut big = Vec::new();
        for _ in 0..3 * 8 {
            let (taken, _) = lanes.take_via(4 << 20, false, 512, 0, 0, via, fast);
            let (piece, lane, _, _) = taken.unwrap();
            assert_eq!(lane, 2);
            big.push(piece);
        }
        for piece in big {
            lanes.give(2, piece, 100);
        }
        assert_eq!(lanes.report().blocks[0..3], [3, 0, 3]);
        let making = AtomicBool::new(false);
        let slow = |_| {
            making.store(true, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(MAKE_MS));
            Some(1000)
        };
        let (mut gave, mut swept) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        std::thread::scope(|scope| {
            // Lane 0 has no room: this ask makes a block (slowly).
            let maker = scope.spawn(|| lanes.take_via(100 << 10, false, 512, 0, 0, via, slow));
            while !making.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            // Pieces of the lane being made are given back, the way the retired textures' drops do on the relay thread.
            let began = std::time::Instant::now();
            for piece in held.drain(..5) {
                lanes.give(0, piece, 200);
            }
            gave = began.elapsed();
            // The other lane is swept: its empty blocks past the ones kept go (to the grave with ASIDE).
            let began = std::time::Instant::now();
            lanes.sweep(100 + REST + PACK2_BURST_MS, usize::MAX);
            swept = began.elapsed();
            let (taken, capped) = maker.join().unwrap();
            // (From the block that was made or from room the sweep freed in the others: either way it has its piece.)
            let (_, lane, _, _) = taken.expect("a piece for the ask that made a block");
            assert!(!capped);
            assert_eq!(lane, 0);
        });
        assert_eq!(lanes.report().blocks[0], 4, "the block that was made stands");
        (gave, swept, GRAVED.load(Ordering::SeqCst), GRAVED_SIZE.load(Ordering::SeqCst))
    }

    #[test]
    fn with_aside_a_drop_never_waits_on_a_block_make_in_any_lane_and_the_blocks_let_go_go_to_the_grave() {
        let ms = std::time::Duration::from_millis;
        let (gave, swept, graved, size) = lanes_while_a_block_is_made(true);
        assert!(gave < ms(150), "five pieces given back to a lane that was making a block waited {gave:?}");
        assert!(swept < ms(150), "the sweep of the other lanes waited {swept:?}");
        // Lane 2 kept one of its three empty blocks (at rest); the two it let go were handed to the grave, whole.
        assert_eq!((graved, size), (2, LANE_SIZE[2]));
        // The control: with the lane's lock held across the make (no ASIDE) the same gives wait for it.
        let (gave, _, graved, _) = lanes_while_a_block_is_made(false);
        assert!(gave >= ms(200), "without ASIDE the gives should have waited for the make: {gave:?}");
        assert_eq!(graved, 0);
    }

    /// RAM7, ASIDE with the single pool and the cap: the pool's lock is let go while a block is made (one block for all the
    /// askers), a piece given back is cut again at once, and the ceiling still refuses a block past it without a make.
    #[test]
    fn the_single_pool_with_aside_is_free_while_a_block_is_made_and_keeps_the_ceiling() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        static CLAIMS: crate::claims::Claims = crate::claims::Claims::new();
        let pool: Mutex<Pool<u32>> = Mutex::new(Pool::new(STAGING_KEPT));
        let made = AtomicUsize::new(0);
        let making = AtomicBool::new(false);
        let set = |p: &mut Pool<u32>| {
            p.best = true;
            p.tight = true;
        };
        let ask = |len: u64, now: u64, ceiling: usize, make: &(dyn Fn() -> Option<u32> + Sync)| {
            take_capped_aside(&pool, &CLAIMS, len, 512, || now, ceiling, set, |_| {}, None, make)
        };
        let fast = || Some(1);
        // One block holds two pieces of half of it, in use.
        let a = ask(BLOCK / 2, 0, 0, &fast).0.expect("a block");
        let b = ask(BLOCK / 2, 0, 0, &fast).0.expect("the other half");
        assert_eq!((a.1, b.1), (1, 1));
        // The ceiling (one block) refuses another and does not call the make.
        let never = || -> Option<u32> { panic!("made a block for room there is, or past the ceiling") };
        let refused = ask(BLOCK / 2, 0, 1, &never);
        assert!(refused.0.is_none() && refused.1, "capped");
        let slow = || {
            made.fetch_add(1, Ordering::SeqCst);
            making.store(true, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(300));
            Some(2)
        };
        std::thread::scope(|scope| {
            let askers: Vec<_> = (0..3).map(|_| scope.spawn(|| ask(BLOCK / 2, 0, 0, &slow))).collect();
            while !making.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            let began = std::time::Instant::now();
            locked(&pool).give(a.0, 0);
            // (The pool answers while the block is made: a piece that rested is cut again.)
            let got = ask(BLOCK / 4, REST, 0, &never);
            assert!(got.0.is_some(), "a piece given back could not be cut while a block was made");
            assert!(began.elapsed() < std::time::Duration::from_millis(150), "the pool was held while a block was made");
            for asker in askers {
                assert!(asker.join().unwrap().0.is_some());
            }
        });
        // The three askers needed two blocks' room at most; the claim made them one at a time, never together.
        assert!(made.load(Ordering::SeqCst) <= 2, "blocks made: {}", made.load(Ordering::SeqCst));
        assert_eq!(locked(&pool).blocks(), 1 + made.load(Ordering::SeqCst));
    }
}

//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

pub(crate) mod cut;
mod current;
use current::Current;
mod overlap;
mod own;
pub(crate) mod patch;
mod prefetch;
mod promote;
mod rearm;
mod small;
pub(crate) mod skipcheck;
mod snap;
mod whole;
pub(crate) mod zero;
#[cfg(test)]
mod refresh1_tests;
#[cfg(test)]
mod stale43_tests;
#[cfg(test)]
mod upload1_tests;
pub(crate) use overlap::{OverlapIndex, overlap_index, overlap_index_if};
pub(crate) use promote::heat_pass;
pub(crate) use own::{CLASSES, OwnClass};

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// The latest asking after which a refresh took the whole copy (0: none has), set after `ranged` is: a range of the
    /// copy that is not in `ranged`'s lock's reach is known to have been taken whole when this is not 0 (perf/refresh1,
    /// `VICTORY_REFRESH_FASTGATE`). Only grows.
    whole: AtomicU64,
    /// How many ranges `pending` holds, kept by whoever changes it under its lock (read without the lock).
    pending_n: std::sync::atomic::AtomicUsize,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// When a copy marked "no" is asked about again ([`rearm`]).
    rearm: rearm::Rearm,
    /// Ranges a look found nothing new in, and still holds
    /// ([`Shadow::nothing_new`]).
    settled: Settled,
    /// Of a buffer in a heap the title's CPU cannot write: the one range
    /// taken whole last, with the tick before it was
    /// ([`Shadow::quiet_skip`]).
    quiet: Mutex<Option<(usize, usize, u64)>>,
    /// Whether the buffer is such ([`Shadow::mark_gpu_only`]).
    gpu_only: std::sync::atomic::AtomicBool,
    /// When [`Shadow::probe`] last said (ms).
    probed: AtomicU64,
    /// The next window of the range [`Shadow::quiet_skip`] compares.
    quiet_window: AtomicU64,
    /// Whether its landings are left out ([`crate::land::quiet`]).
    quiet_landing: crate::land::quiet::Quiet,
    /// With [`keep_remark`]: the last change number of the kept snapshot's
    /// units ([`current::Current::seq`]) when a compare last found what
    /// shaders wrote ([`Shadow::note_found`]).
    found_seq: AtomicU64,
    /// What a refresh of this copy took lately, in microseconds: a moving mean of the last ones
    /// ([`Shadow::note_refresh_cost`]), 0 until one was timed. For the order a flush's refreshes are given to the
    /// threads in (`crate::host`, `VICTORY_WAIT_ORDER`).
    refresh_us: std::sync::atomic::AtomicU32,
    /// Whether a thread of the title was seen to read or write this copy's
    /// buffer while its landing was owed ([`crate::land::owed`]) or by the
    /// probe: its pieces are landed at once from then on.
    title_read: std::sync::atomic::AtomicBool,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 4 KiB units of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Current, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// The pages of title memory noted written since the copy took them
    /// (`VICTORY_PAGE_REFRESH`, [`crate::pagedrive`]).
    ledger: Arc<crate::pagedrive::Ledger>,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// The number the host's view heap gave the copy for the windows of its buffer views
    /// (`VICTORY_BINDLESS_HOST`, `descriptor::window`): 0 none.
    copy_number: std::sync::atomic::AtomicU32,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// With `crate::land::own`: how many landings of this copy's kept pieces our own readers forced.
    own_forced: std::sync::atomic::AtomicU32,
    /// What lists bound of the copy lately ([`crate::heat`], `VICTORY_HEAT=1`).
    heat: crate::heat::Cell,
    /// A pass of the heat thread put this copy's card side there ([`promote`]); its bytes are counted in
    /// [`crate::heat::promoted_bytes`], not in the first-come copies' own.
    promoted: bool,
    /// A pass of the heat thread replaced this copy in the tables: no list recorded from now on binds it. A write declared
    /// to it then is a coherence incident ([`crate::heat::incident`]).
    superseded: std::sync::atomic::AtomicBool,
    /// With `VICTORY_LAND_PATCH` ([`patch`]): whether a refresh of this copy ever took pages a landing wrote (0: never),
    /// and the frame (plus one) a refresh was last asked about it.
    landed_taken: AtomicU64,
    looked: AtomicU64,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// With `VICTORY_UPLOAD_DIRECT` ([`crate::host::direct`]): bytes of `dirty` ranges that were also written into
    /// upload memory when the refresh copied them, disjoint, and equal to the CPU side's bytes where they are.
    /// Locked inside `dirty`'s lock, taken with it.
    direct: Mutex<Vec<crate::host::direct::Rec>>,
    /// How many records `direct` holds (read under `dirty`'s lock, so that a note with none to clip takes no lock).
    direct_n: std::sync::atomic::AtomicU32,
    /// Whether something was put into `dirty` since it was last taken.
    /// Shared with [`CARDED`]'s entry, so that [`card_dirty`] need not take a
    /// strong hold of each of the 950 copies to ask.
    touched: Arc<std::sync::atomic::AtomicBool>,
    /// The copy itself, weakly, set when it is noted in [`CARDED`]: what puts
    /// it in [`TOUCHED`] when `touched` is set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// Title buffers turned down by [`card_limits`]' second number, since the start.
static CARD_CAPPED: AtomicU64 = AtomicU64::new(0);

/// The bytes of those, and the buffers (and bytes) turned down by the line
/// of the card's use ([`CARD_REFUSED`]) from [`big_copy`] on, for the vram
/// line: what stays in the PC's memory.
static CARD_LEFT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn left_in_pc() -> [u64; 4] {
    [
        CARD_CAPPED.load(Ordering::Relaxed),
        CARD_LEFT[0].load(Ordering::Relaxed),
        CARD_REFUSED[0].load(Ordering::Relaxed),
        CARD_REFUSED[1].load(Ordering::Relaxed),
    ]
}

/// The size from which a copy may go past the most bytes of copies
/// ([`within_cap`]): 16 MiB.
const BIG_COPY: u64 = 16 << 20;

/// The size from which copies get the big copies' margin by default.
const MEDIUM_COPY: u64 = 1 << 20;

/// 1 MiB, or what `VICTORY_CARD_MEDIUM_KB` says (GPU1), from 64 KiB to 16 MiB;
/// `0` is [`BIG_COPY`], as before the switch. Copies from that size on get the big copies' margin ([`within_cap`]),
/// their line ([`copy_line`]) and their reserve ([`big_reserve`]).
///
/// On by default since the window-spot run V8 of 2026-11-27 on an 8 GB card:
/// 125.6 to 96.8 ms a frame, the card's working time 95.0 to 64.6 ms, the
/// title buffers' ranges the CPU looks at 147.6 to 14.4 MB, the card's use
/// past its budget 444 to 260 MB. It needs no rule by the card's size: on a
/// card where the cap of copies is never reached (budget over 20 GiB, a cap of
/// a quarter of it) every buffer of 1 MiB or more has its copy anyway, and
/// the reserve it keeps for the first ones is 192 MB.
///
/// At the window spot of run I8 the first 1,239 copies of under 64 KiB took
/// the 512 MB of an 8 GB card before the title buffers of 1 to 16 MiB came
/// (3,072 turned down by the limit): they stay in the PC's memory, the
/// shaders that write them (157 MB of ranges a frame) go over the bus, and
/// the CPU compares the ranges (171 MB a frame, 23 ms finding nothing that
/// differs). All of them together are some 176 MB.
fn big_copy() -> u64 {
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| big_copy_from(std::env::var("VICTORY_CARD_MEDIUM_KB").ok().as_deref()))
}

fn big_copy_from(kib: Option<&str>) -> u64 {
    match kib.and_then(|v| v.trim().parse::<u64>().ok()) {
        None => MEDIUM_COPY,
        Some(0) => BIG_COPY,
        Some(kib) => (kib.max(64) << 10).min(BIG_COPY),
    }
}

/// Whether a copy of `size` bytes may be made when copies hold `held` bytes
/// and at most `most` are allowed ([`card_limits`]). A copy of [`BIG_COPY`]
/// or more may take up to half of `most` beyond it.
///
/// The copies are made first come, first served, and the world's load makes
/// them all within a few seconds: 1,305 of them (1,239 under 64 KiB, which
/// are made in 64 KiB pieces) took the 512 MB of an 8 GB card before the
/// title's upscaler made its 21 MB working buffer. That one stayed in the
/// PC's memory, and the compute passes that read and write it from every
/// thread took 264 of the frame's 390 ms on the card (a pass of the same
/// code and grid takes under a millisecond with the buffer in the card's
/// memory and 60 to 120 with it in the PC's). The big copies are few and
/// each is read by whole passes, so they get a margin the many small ones
/// do not.
fn within_cap(held: u64, size: u64, most: u64) -> bool {
    within_cap_at(held, size, most, big_copy())
}

/// [`within_cap`] with the size `big` from which a copy is a big one.
fn within_cap_at(held: u64, size: u64, most: u64, big: u64) -> bool {
    let allowed = if size >= big {
        most.saturating_add(most / 2)
    } else {
        most
    };
    held.saturating_add(size) <= allowed
}

/// Whether the big copies (a title buffer of [`BIG_COPY`] or more) come
/// first (`VICTORY_CARD_BIG_FIRST=0`: as before): the texture queue keeps
/// [`BIG_RESERVE`] free for them until one is made or turned down, and one
/// is made up to the whole of the card's budget where the others stop at
/// 97 hundredths ([`copy_line`]).
///
/// Run V4d (a warm start: the cache made the textures first): the card held
/// 6,157 MB of a budget of 6,346 when the title's upscaler made its 21 MB
/// working buffer, 97 hundredths were 6,155 MB, and the buffer stayed in the
/// PC's memory: copied whole twice a frame and read over the bus by nine
/// passes, 400 ms a frame against 165 with it on the card. The cap on the
/// copies' bytes was not what turned it down ([`within_cap`] gives big copies
/// half as much again); the line was, and the room kept for the copies was
/// used up by the 1,200 small ones.
fn big_first() -> bool {
    crate::toggled!("VICTORY_CARD_BIG_FIRST")
}

/// The bytes of the card's memory kept for the big copies not made yet.
const BIG_RESERVE: u64 = 64 << 20;

/// The bytes of big copies made, and of big copies turned down, since the
/// start (the reserve is used up by either).
static CARD_BIG: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`BIG_RESERVE`], three times that when the big copies start lower
/// ([`big_copy`]): there are some 100 of 1 to 16 MiB.
fn reserve_at(big: u64) -> u64 {
    if big < BIG_COPY { 3 * BIG_RESERVE } else { BIG_RESERVE }
}

/// What is left of [`BIG_RESERVE`] when `made` bytes of big copies were made
/// and `refused` turned down.
fn big_reserve(made: u64, refused: u64) -> u64 {
    big_reserve_at(made, refused, big_copy())
}

fn big_reserve_at(made: u64, refused: u64, big: u64) -> u64 {
    reserve_at(big).saturating_sub(made.saturating_add(refused))
}

/// The part of the card's budget, in hundredths, a copy of `size` bytes may
/// be made up to: 97 with the room kept for copies (a big one, 100, when
/// they come first), else 80.
fn copy_line(size: u64, room_kept: bool, big_first: bool) -> u64 {
    copy_line_at(size, room_kept, big_first, big_copy())
}

fn copy_line_at(size: u64, room_kept: bool, big_first: bool, big: u64) -> u64 {
    match (room_kept, big_first && size >= big) {
        (true, true) => 100,
        (true, false) => 97,
        (false, _) => 80,
    }
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = crate::defaults::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        // (`VICTORY_PLACE_AUTO`: the budget the layer counts, for the room it keeps for windows before any is made.)
        crate::placeauto::note_budget(vram_budget.unwrap_or(0));
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            card_small_mb = small::limits().most >> 20,
            card_small_below_kb = small::limits().below >> 10,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title memory the host copies alive stand for (the vram line).
pub(crate) fn live_bytes() -> u64 {
    LIVE[1].load(Ordering::Relaxed)
}

/// Bytes of card copies of title buffers alive (the vram line).
pub(crate) fn card_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (on unless `VICTORY_CARD_ROOM_FOR_BUFFERS=0`).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    // (The bytes the small budget holds are not in the cap's: `VICTORY_CARD_SMALL_MB`, `small.rs`. Off, `small::held()` is
    // 0 and the room is what it was.)
    let small_held = small::held();
    let kept = small::kept_room(
        card_limits().1,
        SEEN,
        CARD_BYTES[0]
            .load(Ordering::Relaxed)
            .saturating_sub(small_held),
        CARD_REFUSED[1].load(Ordering::Relaxed),
        small_held,
        small::limits(),
    );
    // (The big ones' too, until one comes: the small ones used up all of the
    // rest before it did.)
    let kept = if big_first() {
        kept + big_reserve(CARD_BIG[0].load(Ordering::Relaxed), CARD_BIG[1].load(Ordering::Relaxed))
    } else {
        kept
    };
    // (`VICTORY_PLACE_AUTO`: what is left of the windows' pool is kept as well, so that the textures do not fill it first.)
    kept + window_reserve()
}

/// The bytes of the windows' pool of `VICTORY_PLACE_AUTO` that no copy holds yet (0 with the switch off).
fn window_reserve() -> u64 {
    if !crate::placeauto::on() {
        return 0;
    }
    crate::placeauto::reserve(
        crate::placeauto::budget(),
        crate::room::distressed(),
        WINDOW_CARD_BYTES
            .load(Ordering::Relaxed)
            .saturating_add(crate::heat::promoted_bytes()),
        crate::placeauto::config(),
    )
}

/// The line of `VICTORY_PLACE_AUTO` for the frame line (nothing with the switch off).
pub(crate) fn place_line() {
    if let Some(text) = crate::placeauto::line(
        small::held(),
        small::limits().most,
        WINDOW_CARD_BYTES.load(Ordering::Relaxed),
        crate::heat::promoted_bytes(),
    ) {
        tracing::info!("{text}");
    }
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<(std::sync::Weak<Shadow>, Arc<std::sync::atomic::AtomicBool>)>> = Mutex::new(Vec::new());

/// The copies whose `touched` went from false to true since it was last
/// taken ([`card_dirty`]): kept whichever way [`card_dirty`] looks for them, so
/// that it may change at any instant (`VICTORY_LEAN_CARD`). A copy is in it
/// once while it is touched, and what takes it out sets `touched` false.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Notes `shadow` (a copy in the card's memory) in [`CARDED`].
fn carded_note(shadow: &Arc<Shadow>) {
    if let Some(card) = &shadow.card {
        let _ = card.me.set(Arc::downgrade(shadow));
        // (Touched before it was noted: it is in the queue as well.)
        if card.touched.load(Ordering::Acquire) {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
        }
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push((Arc::downgrade(shadow), card.touched.clone()));
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
        + crate::heat::promoted_bytes()
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.0.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
        + crate::heat::promoted_bytes();
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    // (Counted out of the budget its size says when it is dropped.)
    if small::budget_of(size, small::limits()) == small::Budget::Small {
        small::counted(size);
    }
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = copy_line(size, card_room_kept_on(), big_first());
    // (And, while the layer's budget is lowered, `crate::room`: nothing new that takes the card past it. The buffer is
    // served from its copy in the PC's memory, which the card reads over the bus.)
    let memory = host.video_memory();
    if let Some([budget, used, ..]) = memory
        && (used + size > budget / 100 * hundredths
            || crate::room::denies(memory, size, crate::room::Kind::CardCopy))
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if size >= big_copy() {
            CARD_BIG[1].fetch_add(size, Ordering::Relaxed);
        }
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    // Small copies count against a budget of their own with `VICTORY_CARD_SMALL_MB` (`small.rs`); off, every copy is of the
    // cap's and `general_held` is what it was.
    let limits = small::limits();
    let budget = small::budget_of(size, limits);
    let is_small = budget == small::Budget::Small;
    let held = CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    let small_held = if is_small {
        small::counted(size)
    } else {
        small::held()
    };
    let general_held = if is_small {
        0
    } else {
        held.saturating_sub(small_held)
    };
    // (Off, the very check that was here before.)
    let admitted = if limits.most == 0 {
        within_cap(held, size, most)
    } else {
        small::admit(size, general_held, small_held, most, big_copy(), limits)
    };
    if !admitted {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        if is_small {
            small::left(size);
        }
        // Said: with no line, a buffer left in the PC's memory by the cap
        // looks like any other (the first 16, then every 64th).
        CARD_LEFT[0].fetch_add(size, Ordering::Relaxed);
        let n = CARD_CAPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_multiple_of(64) {
            let (held_mb, most_mb) = if is_small {
                (small_held >> 20, limits.most >> 20)
            } else {
                (held >> 20, most >> 20)
            };
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the copies made hold {} MB of at most {} MB{}; {} buffers turned down by the limit so far, frame {}",
                size >> 10,
                held_mb,
                most_mb,
                if is_small {
                    " (the small buffers' budget, VICTORY_CARD_SMALL_MB)"
                } else {
                    ""
                },
                n,
                crate::frame::current()
            );
        }
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        if is_small {
            small::left(size);
        }
    } else if size >= big_copy() {
        CARD_BIG[0].fetch_add(size, Ordering::Relaxed);
    } else if is_small {
        // (The first 8, then every 256th.)
        small::made();
        let (n, held_now) = small::stats();
        if n <= 8 || n.is_multiple_of(256) {
            tracing::info!(
                "card copy of a small title buffer ({} KiB) under its own budget: {} copies so far, {} MB held of {} MB (VICTORY_CARD_SMALL_MB), frame {}",
                size >> 10,
                n,
                held_now >> 20,
                limits.most >> 20,
                crate::frame::current()
            );
        }
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// The part of the budget, in hundredths, up to which a window's card side is
/// made: 80, or `VICTORY_CARD_WINDOWS_LINE` (50 to 100). On an 8 GB card the
/// use stands at 97 to 105 hundredths from the world's load on, so with 80
/// no window ever goes (GPU1).
fn window_line_from(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).map_or(80, |n| n.clamp(50, 100))
}

fn window_line() -> u64 {
    static LINE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LINE.get_or_init(|| window_line_from(std::env::var("VICTORY_CARD_WINDOWS_LINE").ok().as_deref()))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    // (`VICTORY_PLACE_AUTO` sizes the pool by the room the card gives, unless `VICTORY_CARD_WINDOWS_MB` says a number.)
    if most == 0 && crate::placeauto::on() {
        return window_room_auto(size);
    }
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * window_line()
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// [`window_room_for`] with `VICTORY_PLACE_AUTO`: a window goes to the card while the pool (a share of the budget the layer
/// counts) has room for it, the card stays under the line of `crate::placeauto` and the governor has not lowered the budget.
fn window_room_auto(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let memory = host.video_memory();
    let [budget, used, ..] = memory?;
    crate::placeauto::note_budget(budget);
    let config = crate::placeauto::config();
    let distressed = crate::room::distressed();
    let held = WINDOW_CARD_BYTES
        .load(Ordering::Relaxed)
        .saturating_add(crate::heat::promoted_bytes());
    if !crate::placeauto::window_admits(budget, used, size, held, distressed, config)
        || crate::room::denies(memory, size, crate::room::Kind::CardCopy)
    {
        crate::placeauto::refused(size);
        return None;
    }
    // (Counted before it is made, so that windows made at once do not pass the pool together.)
    let most = crate::placeauto::budgets(budget, distressed, config).windows;
    let before = WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    if before
        .saturating_add(crate::heat::promoted_bytes())
        .saturating_add(size)
        > most
    {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        crate::placeauto::refused(size);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> (Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, Vec<Vec<crate::host::direct::Rec>>) {
    // (The queue is emptied first, whichever way the copies are looked for: a copy touched from here on is in it.)
    let queue = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let out = dirty_of_with(&mut carded, queue, crate::host::lean_card(), sent_as);
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed) % 256 == 0 {
        // (The copies that are gone: those the look at all of them finds, and lets go of, each time.)
        carded.retain(|(weak, _)| weak.strong_count() > 0);
    }
    out
}

/// [`dirty_of_with`] without the records (the tests of the queue look at the ranges alone; the records are let go).
#[cfg(test)]
fn dirty_of(
    carded: &mut Vec<(std::sync::Weak<Shadow>, Arc<std::sync::atomic::AtomicBool>)>,
    queue: Vec<std::sync::Weak<Shadow>>,
    lean: bool,
    sent_as: u64,
) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    dirty_of_with(carded, queue, lean, sent_as).0
}

/// [`card_dirty`] over `carded` (all the copies in the card's memory) and `queue` (those touched since the last): with
/// `lean` only the queue's are looked at (`VICTORY_LEAN_CARD`: not the 900 copies for each of the 28 submissions a frame,
/// each of whose allocations was held to ask if it lives), else all of them as before, and then
/// the queue is of no use. Either way the copies come in the order they were made.
fn dirty_of_with(
    carded: &mut Vec<(std::sync::Weak<Shadow>, Arc<std::sync::atomic::AtomicBool>)>,
    queue: Vec<std::sync::Weak<Shadow>>,
    lean: bool,
    sent_as: u64,
) -> (Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, Vec<Vec<crate::host::direct::Rec>>) {
    let take = |shadow: &Arc<Shadow>| shadow.card_take(sent_as);
    let mut out = Vec::new();
    if lean {
        let mut taken: Vec<(Arc<Shadow>, Vec<(usize, usize)>, Vec<crate::host::direct::Rec>)> = Vec::new();
        for weak in queue {
            let Some(shadow) = weak.upgrade() else {
                continue;
            };
            let (ranges, records) = take(&shadow);
            if !ranges.is_empty() {
                taken.push((shadow, ranges, records));
            }
        }
        taken.sort_by_key(|(shadow, ..)| shadow.id);
        let (copies, records): (Vec<_>, Vec<_>) = taken.into_iter().map(|(shadow, ranges, records)| ((shadow, ranges), records)).unzip();
        return (copies, records);
    }
    let mut records_out = Vec::new();
    carded.retain(|(weak, touched)| {
        if weak.strong_count() == 0 {
            return false;
        }
        // Not touched: no hold on it (an atomic add and a subtract on a
        // line the lists share), no lock.
        if !touched.load(Ordering::Acquire) {
            return true;
        }
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let (ranges, records) = take(&shadow);
        if !ranges.is_empty() {
            out.push((shadow, ranges));
            records_out.push(records);
        }
        true
    });
    (out, records_out)
}


/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.write().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(|w| w.0.upgrade()).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets of every piece of a copy of `len` bytes of title memory from
/// `start` on, in order: [`Shadow::whole_pieces`].
fn whole_pieces_of(start: usize, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let span = card_span_of(start, 0, len);
    (0..span.pieces).map(|i| card_piece_of(start, len, &span, i)).filter(|p| p.0 < p.1).collect()
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs, whole_pieces_of};

    /// The pieces a copy that was left out of landing brings hold every
    /// byte of it once, each within one 64 KiB block of title memory.
    #[test]
    fn the_whole_copy_is_pieces_that_cover_it_once() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            for len in [1usize, 16, PIECE - 1, PIECE, 5 * PIECE + 4096, 21_045_760] {
                let pieces = whole_pieces_of(start, len);
                let mut at = 0;
                for &(lo, hi) in &pieces {
                    assert_eq!(lo, at, "start {start:#x} len {len}: no gap, no overlap");
                    assert!(hi > lo);
                    assert_eq!((start + lo) / PIECE, (start + hi - 1) / PIECE, "within one block");
                    at = hi;
                }
                assert_eq!(at, len, "start {start:#x} len {len}");
            }
        }
        assert!(whole_pieces_of(PIECE, 0).is_empty());
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (on by default, `VICTORY_RELAY=0` turns it off). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| crate::defaults::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2"))
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The same, for the steps this thread does: the thread of submissions, the thread of stage A and the one that does the
    /// whole stage A of the entry after the next (`VICTORY_STAGE_A_WHOLE`) each prepare a submission of their own at the
    /// same time, and none of them may count its declarations for another's.
    static PREPARED_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
    PREPARED_HERE.with(|n| n.set(number));
}

/// The number the ranges declared by this thread's steps are counted for.
fn prepared_here() -> u64 {
    match PREPARED_HERE.with(std::cell::Cell::get) {
        0 => PREPARED.load(Ordering::Relaxed),
        number => number,
    }
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

/// Whether a copy in the card's memory of a buffer the title's CPU cannot
/// write skips refreshing what nobody told of a write
/// (`VICTORY_QUIET_COPIES=0`: its memory is copied whole at every refresh,
/// 21 MB twice a frame for the FSR4 working buffer).
fn quiet_on() -> bool {
    crate::toggled!("VICTORY_QUIET_COPIES")
}

/// Whether a copy notes the ranges it found nothing new in, and takes them
/// for what they were while nothing touched them
/// (`VICTORY_REFRESH_NOTES=0`: every refresh looks again, as before).
///
/// Of a frame's 9,700 refreshed ranges some 8,800 were found to copy
/// nothing, in each of up to sixteen submissions, each time by the journal's
/// lock, the copy's three and the bits. Memory known by its bits has a stamp
/// per block (`crate::watch::untouched_since`) that every write that opens a
/// block and every asking that notes one written moves, so a range whose
/// stamps stand and whose bits are set is as it was.
fn settled_on() -> bool {
    crate::watch::light() && crate::toggled!("VICTORY_REFRESH_NOTES")
}

/// How many notes a copy keeps (`VICTORY_NOTES`, 2; at most 64).
fn notes_kept() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_NOTES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2usize).clamp(1, 64))
}

/// Whether shaders put on a range void only the notes that overlap it
/// (`VICTORY_NOTES_VOID=range`; else all of the copy's, as before).
///
/// A note says that title memory over its range had nothing new when it was
/// looked at and nothing has touched it since. A look is refused where
/// shaders may be writing ([`Shadow::pending`]), so no note holds a range
/// that is declared; the notes a declaration voids that lie elsewhere in the
/// copy were not at risk from it. The big heap's views declare it whole, and
/// void the copy's notes as before.
fn notes_void_range() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_NOTES_VOID").is_ok_and(|v| v == "range"))
}

/// What a copy knows of the ranges its last looks found nothing new in:
/// [`notes_kept`] of them, each with the [`crate::watch::tick`] taken before
/// the look and the `epoch` then.
#[derive(Default)]
struct Settled {
    /// From, to, tick and epoch of each.
    notes: Mutex<Vec<(usize, usize, u64, u64)>>,
    /// Moved when shaders are put on the copy (a note before it is void).
    epoch: AtomicU64,
}

impl Settled {
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Voids every note.
    fn void(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Voids the notes that overlap `[from, to)`; those that lie elsewhere
    /// stand (they are given the new epoch).
    fn void_range(&self, from: usize, to: usize) {
        let mut notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let old = self.epoch.fetch_add(1, Ordering::SeqCst);
        for note in notes.iter_mut().filter(|n| n.3 == old && (n.1 <= from || n.0 >= to)) {
            note.3 = old + 1;
        }
    }

    /// Whether `[from, to)` lies in a note made in `epoch` that `still`
    /// (given the note's tick) says nothing has touched since.
    fn holds(&self, from: usize, to: usize, epoch: u64, still: impl FnOnce(u64) -> bool) -> bool {
        self.find(from, to, epoch).is_some_and(still)
    }

    /// The tick of a note made in `epoch` that holds `[from, to)`.
    fn find(&self, from: usize, to: usize, epoch: u64) -> Option<u64> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        notes.iter().find(|n| n.3 == epoch && n.0 <= from && to <= n.1).map(|n| n.2)
    }

    /// `[from, to)` was found to hold nothing new by a look made after
    /// `tick` and `epoch` were read. A note of the same range is renewed,
    /// else the older one is replaced.
    fn note(&self, from: usize, to: usize, tick: u64, epoch: u64) {
        self.note_keeping(from, to, tick, epoch, notes_kept());
    }

    /// [`Settled::note`], with room for `keep` notes.
    fn note_keeping(&self, from: usize, to: usize, tick: u64, epoch: u64, keep: usize) {
        let mut notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let at = match notes.iter().position(|n| (n.0, n.1) == (from, to)) {
            Some(at) => at,
            None if notes.len() < keep => {
                notes.push((from, to, tick, epoch));
                return;
            }
            // The oldest look's (the first, if two are).
            None => notes.iter().enumerate().min_by_key(|(_, n)| n.2).map_or(0, |(i, _)| i),
        };
        // (Never over a newer look's: that one stands for more.)
        if notes[at].0 == from && notes[at].1 == to && notes[at].3 == epoch && notes[at].2 > tick {
            return;
        }
        notes[at] = (from, to, tick, epoch);
    }
}

/// A range copied whole this long is cut into pieces of [`WHOLE_PART`] for
/// the threads of [`wide_each`].
const WHOLE_LONG: usize = 4 << 20;
const WHOLE_PART: usize = 2 << 20;

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (on unless `VICTORY_WIDE_BACK=0`).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| crate::defaults::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    /// Each with the number of the [`wide`] call that made it.
    jobs: Mutex<std::collections::VecDeque<(u64, Job)>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_WIDE_SPIN=200`: read at each wait, which keeps nothing.)
fn spin(there: impl Fn() -> bool) {
    fn micros(text: Option<&str>) -> u64 {
        text.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    }
    let most = crate::ab::live_value!("VICTORY_WIDE_SPIN", u64, micros);
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`].
fn wide_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6)
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                crate::threadcpu::register("wide");
                crate::cores::prioritize("victory-wide", crate::cores::Role::Helper);
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some((_, job)) = jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let _wide = crate::timeline::span("work spread over threads");
    drop(queue_jobs_for(jobs, true));
}

/// What is left of a call of [`wide`] to do: the number of jobs, and who is parked for the last of them. The end of a call is
/// a counter (`VICTORY_JOIN_FAST` bit 1: the last job takes the lock only if a thread is parked on it) or the counter changed
/// under the lock (as it was: every job takes the lock).
struct Left {
    n: std::sync::atomic::AtomicUsize,
    lock: Mutex<()>,
    done: std::sync::Condvar,
    /// A thread is parked, or about to park, for the last job.
    waiting: std::sync::atomic::AtomicBool,
}

impl Left {
    fn new(n: usize) -> Left {
        Left {
            n: std::sync::atomic::AtomicUsize::new(n),
            lock: Mutex::new(()),
            done: std::sync::Condvar::new(),
            waiting: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// One job is done.
    fn finished(&self, lean: bool) {
        use std::sync::atomic::Ordering::SeqCst;
        if lean {
            // (Sequentially consistent, with the parker's `waiting` and its look at `n` below: either this sees `waiting` and
            // takes the lock, so the parker is in its wait or has not looked at `n` yet, or the parker's look at `n` sees 0.)
            if self.n.fetch_sub(1, SeqCst) == 1 && self.waiting.load(SeqCst) {
                drop(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
                self.done.notify_all();
            }
        } else {
            let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.n.fetch_sub(1, SeqCst) == 1 {
                self.done.notify_all();
            }
        }
    }

    fn over(&self) -> bool {
        self.n.load(std::sync::atomic::Ordering::SeqCst) == 0
    }
}

/// Jobs given to the kept threads ([`queue_jobs`]) whose end the caller waits for later: when it drops this, or at
/// [`Aside::wait`] before.
pub(crate) struct Aside {
    call: u64,
    left: Arc<Left>,
}

/// Gives `jobs` to the kept threads and returns; they run in the order given, whoever is free first, until the
/// caller waits ([`Aside::wait`], or dropping it), which takes the rest of them on its own thread, and returns
/// when all have run.
fn queue_jobs(jobs: Vec<Job>) -> Aside {
    queue_jobs_for(jobs, false)
}

/// [`queue_jobs`]; `helps`: the caller waits at once, so it runs jobs of its own (one of them, at least) and the kept threads
/// that are woken (`VICTORY_JOIN_FAST` bit 2) are one fewer.
fn queue_jobs_for(jobs: Vec<Job>, helps: bool) -> Aside {
    let workers = workers();
    // The number of this call: the thread that waits takes only the
    // jobs of its own call. A job of another call may want a lock that this
    // thread holds (a copy's `copied`, held across the nested `wide` of
    // `Shadow::take_all`, and wanted by another span of the same copy in the
    // outer `wide_each`), and then nobody ever gets out of it.
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let fast = crate::join1::fast();
    let lean = fast & crate::join1::COMPLETE != 0;
    let total = jobs.len();
    let left = Arc::new(Left::new(total));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back((
                call,
                Box::new(move || {
                    job();
                    left.finished(lean);
                }),
            ));
        }
    }
    let wake_some = fast & crate::join1::WAKE != 0;
    let woken = if wake_some { total.saturating_sub(usize::from(helps)).clamp(1, wide_threads()) } else { wide_threads() };
    if wake_some {
        for _ in 0..woken {
            workers.more.notify_one();
        }
    } else {
        workers.more.notify_all();
    }
    if crate::join1::counting() {
        crate::join1::pooled(total, woken);
    }
    Aside { call, left }
}

impl Aside {
    /// Runs the jobs of this call that no thread has taken, and waits for those that are being run; returns when all
    /// are done (at once if they were).
    pub(crate) fn wait(&self) {
        let workers = workers();
        loop {
            let job = {
                let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                queue
                    .iter()
                    .position(|(of, _)| *of == self.call)
                    .and_then(|i| queue.remove(i))
                    .map(|(_, job)| job)
            };
            match job {
                Some(job) => {
                    workers.there.fetch_sub(1, Ordering::AcqRel);
                    job()
                }
                None => break,
            }
        }
        let left = &self.left;
        if left.over() {
            return;
        }
        // The lane's whole time from here is its wait at the join, whichever way it ends: the spin (`VICTORY_JOIN_FAST` bit 1: looks
        // at the counter for a few microseconds before the park, as `VICTORY_WIDE_SPIN` does for all the waits of the pool) and the
        // park both.
        let began = std::time::Instant::now();
        let spin_us = if crate::join1::fast() & crate::join1::COMPLETE != 0 { crate::join1::spin_us() } else { 0 };
        let mut spun_ns = 0;
        if spin_us > 0 {
            while !left.over() && (began.elapsed().as_micros() as u64) < spin_us {
                for _ in 0..16 {
                    std::hint::spin_loop();
                }
            }
            spun_ns = began.elapsed().as_nanos() as u64;
            if left.over() {
                crate::host::waits::joined(spun_ns);
                if crate::join1::counting() {
                    crate::join1::spun(spun_ns);
                }
                return;
            }
        } else {
            spin(|| left.over());
        }
        let mut parked = false;
        let mut held = left.lock.lock().unwrap_or_else(|e| e.into_inner());
        if !left.over() {
            parked = true;
            left.waiting.store(true, std::sync::atomic::Ordering::SeqCst);
            while !left.over() {
                held = left.done.wait(held).unwrap_or_else(|e| e.into_inner());
            }
        }
        drop(held);
        let ns = began.elapsed().as_nanos() as u64;
        crate::host::waits::joined(ns);
        if crate::join1::counting() {
            if parked {
                crate::join1::waited(ns, spun_ns, crate::host::waits::lane());
            } else {
                crate::join1::spun(ns);
            }
        }
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        self.wait();
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
///
/// (`VICTORY_JOIN_INLINE_US`: a call from a site whose jobs have taken so little, lately, that the call is expected to take
/// less than that, and none of them has been long, is done by the caller, one job after the other.)
#[track_caller]
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    let limit = crate::join1::inline_us();
    if limit == 0 || jobs.len() < 2 {
        wide(jobs);
        return;
    }
    let site = std::panic::Location::caller() as *const _ as usize;
    let items = jobs.len();
    if crate::join1::inline_wanted(site, items, limit) {
        let (mut total, mut longest) = (0u64, 0u64);
        for job in jobs {
            let began = std::time::Instant::now();
            job();
            let ns = began.elapsed().as_nanos() as u64;
            total += ns;
            longest = longest.max(ns);
        }
        crate::join1::inlined(site, items, total, longest);
        return;
    }
    // (Each job timed by itself: what the threads were busy for, and the longest, is what the next call from here is expected
    // to take.)
    let busy = Arc::new((std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)));
    let timed: Vec<Job> = jobs
        .into_iter()
        .map(|job| {
            let busy = busy.clone();
            Box::new(move || {
                let began = std::time::Instant::now();
                job();
                let ns = began.elapsed().as_nanos() as u64;
                busy.0.fetch_add(ns, Ordering::Relaxed);
                busy.1.fetch_max(ns, Ordering::Relaxed);
            }) as Job
        })
        .collect();
    wide(timed);
    crate::join1::learn(site, items, busy.0.load(Ordering::Relaxed), busy.1.load(Ordering::Relaxed));
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
///
/// (`VICTORY_JOIN_INLINE_US`: as [`wide_run`], a call from a site whose numbers have taken so little lately, and none of them
/// long, that all of them are expected to take less than that is done by the caller alone.)
#[track_caller]
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let limit = crate::join1::inline_us();
    let site = if limit > 0 { std::panic::Location::caller() as *const _ as usize } else { 0 };
    each(n, work, limit, site);
}

/// [`wide_each`] for a `n` that is not a count of work but of threads that each drive a whole plan: never done by the caller
/// alone, whatever `VICTORY_JOIN_INLINE_US` says.
pub(crate) fn wide_each_pooled(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    each(n, work, 0, 0);
}

/// Items of a call are timed one by one up to this many (the longest of them is what the inline decision looks at).
const TIMED_ITEMS: usize = 32;

fn each(n: usize, work: impl Fn(usize) + Send + Sync + 'static, limit: u64, site: usize) {
    if limit > 0 && n > 0 && crate::join1::inline_wanted(site, n, limit) {
        let (mut total, mut longest) = (0u64, 0u64);
        if n <= TIMED_ITEMS {
            for i in 0..n {
                let began = std::time::Instant::now();
                work(i);
                let ns = began.elapsed().as_nanos() as u64;
                total += ns;
                longest = longest.max(ns);
            }
        } else {
            let began = std::time::Instant::now();
            for i in 0..n {
                work(i);
            }
            total = began.elapsed().as_nanos() as u64;
            longest = total / n as u64;
        }
        crate::join1::inlined(site, n, total, longest);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let busy = Arc::new((std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let timed_each = limit > 0 && n <= TIMED_ITEMS;
    let jobs = (0..threads)
        .map(|_| {
            let (next, work, busy) = (next.clone(), work.clone(), busy.clone());
            Box::new(move || {
                let began = (limit > 0).then(std::time::Instant::now);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    if timed_each {
                        let item = std::time::Instant::now();
                        work(i);
                        busy.1.fetch_max(item.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    } else {
                        work(i);
                    }
                }
                if let Some(began) = began {
                    busy.0.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
    if limit > 0 {
        let total = busy.0.load(Ordering::Relaxed);
        let longest = if timed_each { busy.1.load(Ordering::Relaxed) } else { total / n.max(1) as u64 };
        crate::join1::learn(site, n, total, longest);
    }
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    let _site = crate::host::waits::at(crate::host::waits::Site::Snapshots);
    crate::host::waits::units(snaps.len(), 0, snaps.iter().map(|s| s.2 as u64).sum());
    wide(copy_jobs(snaps));
}

/// The snapshots [`take_snapshots_aside`] gave to the kept threads and nobody has waited for yet.
static SNAPS_ASIDE: Mutex<Option<Aside>> = Mutex::new(None);

/// [`take_snapshots`] without the wait (on unless `VICTORY_SNAP_ASIDE=0`): the copies are given to the kept threads and the
/// submitting thread goes on with what comes next, to wait for them ([`snapshots_wait`]) before anything that may
/// write the bytes of a declared range or give the lists to the card. The snapshots are the 3.5 ms a frame of the
/// submitting thread's "snapshots" stage (K6: 7.7 times a frame, 16 MB, 0.46 ms each, mostly the wake-ups and the
/// wait for the slowest piece).
///
/// Why the bytes stay as they are meanwhile: a declared range is left alone by every refresh (a refresh of the
/// next submission, begun early or not, leaves what is declared written by a submission in the air), the title's
/// own copies write title memory and not the copy, the placed copies that write a host copy wait for it
/// ([`snapshots_wait`] comes before them), and the card runs the lists only after it. A range some flight landed
/// is not in what was noted (`Shadow::writing` takes the bytes no declared range holds yet).
pub(crate) fn take_snapshots_aside() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    let jobs = copy_jobs(snaps);
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let aside = queue_jobs(jobs);
    // (An earlier one that nobody waited for is waited for here, outside the lock: there is never more than one.)
    let earlier = SNAPS_ASIDE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(aside);
    drop(earlier);
}

/// Waits for the snapshots [`take_snapshots_aside`] gave away, if any: at once if they are done or there are none.
pub(crate) fn snapshots_wait() {
    let aside = SNAPS_ASIDE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let _site = crate::host::waits::at(crate::host::waits::Site::Snapshots);
    drop(aside);
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let refine = keeps();
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    let (found, dirty) = find_pieces_with(scans, refine);
    // Where the shaders wrote (or the title's bytes came in), a kept
    // snapshot is no longer current. Before the range is done with.
    if refine {
        for ((shadow, ..), runs) in work.iter().zip(&dirty) {
            for &(from, to) in runs {
                shadow.changed(from, to);
            }
            // After the changes it noted itself: the merge that follows
            // reads the copy later than this.
            shadow.note_found();
        }
    }
    found
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
#[cfg(test)]
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    find_pieces_with(scans, false).0
}

/// [`find_pieces`]; with `refine`, also for each scan the 4 KiB units
/// within those pieces that differ ([`current::differing_units`]).
#[allow(clippy::type_complexity)]
fn find_pieces_with(
    scans: Vec<(usize, usize, usize, usize, usize)>,
    refine: bool,
) -> (Vec<Vec<(usize, usize)>>, Vec<Vec<(usize, usize)>>) {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let dirtied: Arc<Mutex<Vec<(usize, Vec<(usize, usize)>)>>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let (found, dirtied) = (found.clone(), dirtied.clone());
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut dirty = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if !crate::safecopy::same(now, old) {
                        pieces.push((at, n));
                        if refine {
                            current::differing_units(start + at, now, old, at, &mut dirty);
                        }
                    }
                    at += n;
                }
                if !dirty.is_empty() {
                    dirtied.lock().unwrap_or_else(|e| e.into_inner()).push((which, dirty));
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    let mut dirty = vec![Vec::new(); count];
    for (which, runs) in std::mem::take(&mut *dirtied.lock().unwrap_or_else(|e| e.into_inner())) {
        dirty[which].extend(runs);
    }
    (out, dirty)
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies; bytes declared that a
/// kept snapshot ([`keeps`]) held already.
static BACK_CLASS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    causes_line(frames);
    if keep_remark() {
        let r: Vec<f64> = REMARKED.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "kept snapshots per frame (VICTORY_KEEP_REMARK, on): {:.1} MB of units made current again after {:.0} pieces landed, which the next submission does not take again",
            r[0] / (1 << 20) as f64,
            r[1],
        );
    }
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there); {:.1} MB declared were in kept snapshots          already{}",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
        mb(c[7]),
        if keep_check() {
            format!(
                ", VICTORY_KEEP_CHECK: {:.2} MB in {:.0} units found stale",
                mb(STALE[0].swap(0, Ordering::Relaxed) as f64 / frames),
                STALE[1].swap(0, Ordering::Relaxed) as f64 / frames
            )
        } else {
            String::new()
        },
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, queue_jobs, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Jobs given away run once each by the time the wait returns, however many threads are busy with other
    /// calls of `wide` in between, and a second wait finds nothing to do; dropping the handle waits too.
    #[test]
    fn jobs_given_away_have_all_run_when_the_wait_returns() {
        for n in [1usize, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            let aside = queue_jobs(jobs);
            // Work of the caller's own, with a call of `wide` in it: the call takes only its own jobs.
            let other = Arc::new(AtomicUsize::new(0));
            let again: Vec<Job> = (0..5)
                .map(|_| {
                    let other = other.clone();
                    Box::new(move || {
                        other.fetch_add(1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(again);
            assert_eq!(other.load(Ordering::Relaxed), 5);
            aside.wait();
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
            aside.wait();
            drop(aside);
            assert_eq!(
                ran.load(Ordering::Relaxed),
                n * (n + 1) / 2,
                "{n} jobs, after the drop"
            );
        }
        // Dropped without a wait of its own.
        let ran = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<Job> = (0..40)
            .map(|_| {
                let ran = ran.clone();
                Box::new(move || {
                    ran.fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        drop(queue_jobs(jobs));
        assert_eq!(ran.load(Ordering::Relaxed), 40);
    }

    /// The tests that force a switch of the joins (perf/lane15) take turns.
    static FORCING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Every call ends once all its jobs have run, whichever way the end is made (the counter and the spin, the lesser wake), with
    /// calls from several threads at once, jobs of uneven length, and a call whose jobs are given away and waited for later.
    #[test]
    fn every_call_ends_whichever_way_the_end_is_made() {
        let _one = FORCING.lock().unwrap_or_else(|e| e.into_inner());
        let _unforce = crate::join1::Forcing(crate::join1::Forcing::FAST);
        for fast in 0..=3u64 {
            crate::join1::force_fast(Some(fast));
            std::thread::scope(|scope| {
                for t in 0..4usize {
                    scope.spawn(move || {
                        for round in 0..250usize {
                            let n = 2 + (round + t) % 8;
                            let ran = Arc::new(AtomicUsize::new(0));
                            let jobs: Vec<Job> = (0..n)
                                .map(|i| {
                                    let ran = ran.clone();
                                    Box::new(move || {
                                        if (round + i) % 5 == 0 {
                                            std::thread::sleep(std::time::Duration::from_micros(30));
                                        }
                                        ran.fetch_add(i + 1, Ordering::Relaxed);
                                    }) as Job
                                })
                                .collect();
                            if round % 3 == 0 {
                                let aside = queue_jobs(jobs);
                                std::thread::yield_now();
                                aside.wait();
                            } else {
                                wide(jobs);
                            }
                            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "fast {fast}, {n} jobs");
                        }
                    });
                }
            });
        }
    }

    /// A call from a site whose items took little is done by the thread that calls, all of it; the first is pooled (the site is
    /// not known), a call with many items is expected to take longer than the limit and is pooled; the numbers each run once.
    #[test]
    fn a_small_call_is_done_by_its_caller_once_its_site_is_known() {
        let _one = FORCING.lock().unwrap_or_else(|e| e.into_inner());
        let _unforce = crate::join1::Forcing(crate::join1::Forcing::INLINE);
        crate::join1::force_inline(Some(5_000_000));
        let me = std::thread::current().id();
        let mut inline_last = false;
        for round in 0..30 {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let into = seen.clone();
            super::wide_each(6, move |i| {
                into.lock().unwrap().push((i, std::thread::current().id()));
            });
            let mut got = seen.lock().unwrap().clone();
            got.sort_by_key(|g| g.0);
            assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), (0..6).collect::<Vec<_>>(), "round {round}");
            inline_last = got.iter().all(|g| g.1 == me);
        }
        assert!(inline_last, "the site is known after a call and the six numbers are cheap");
        // Jobs of `wide_run` the same way.
        let ran = Arc::new(AtomicUsize::new(0));
        for _ in 0..30 {
            let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..4)
                .map(|_| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(1, Ordering::Relaxed);
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            super::wide_run(jobs);
        }
        assert_eq!(ran.load(Ordering::Relaxed), 120);
    }

    /// Snapshots copied by jobs given away hold the same bytes as those copied by `wide`, when the wait is over.
    #[test]
    fn copies_given_away_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 999;
        let src: Vec<u8> = (0..len).map(|i| (i * 17 + i / 311) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        let cuts = [0, 7, 100_000, WIDE_JOB + 1, 2 * WIDE_JOB, len];
        let copies: Vec<(usize, usize, usize)> = cuts
            .windows(2)
            .map(|w| (s + w[0], d + w[0], w[1] - w[0]))
            .collect();
        let aside = queue_jobs(copy_jobs(copies));
        aside.wait();
        assert!(src == dst);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans.clone()), wanted);
        // Refined: the 4 KiB units within the pieces found, and nothing
        // else, whatever the way the work was cut.
        let (pieces, dirty) = super::find_pieces_with(scans.clone(), true);
        assert_eq!(pieces, wanted);
        for (i, &(_, _, start, from, to)) in scans.iter().enumerate() {
            let mut want: Vec<(usize, usize)> = Vec::new();
            for &(at, n) in &wanted[i] {
                super::current::differing_units(start + at, &now[at..at + n], &old[at..at + n], at, &mut want);
            }
            let mut got = dirty[i].clone();
            got.sort_unstable();
            // (Runs of different jobs are not joined.)
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for (a, b) in got {
                match joined.last_mut() {
                    Some(last) if last.1 == a => last.1 = b,
                    _ => joined.push((a, b)),
                }
            }
            assert_eq!(joined, want, "scan {i}: {from}..{to}");
        }
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// How [`Shadow::merge_under_writes_with`] takes the locks of a copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Locks {
    /// Waits for them.
    Wait,
    /// Takes them if nobody holds them, else leaves the copy ([`Merged::Busy`]).
    Try,
}

/// What [`Shadow::merge_under_writes_with`] came to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Merged {
    /// Everything of the range that was stale is in (or nothing was).
    Done,
    /// The caller must still settle the flights ([`Shadow::merge_under_writes`] says `true`).
    Settle,
    /// The locks of the copy are held by another thread, and [`Locks::Try`] was asked for.
    Busy,
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: the
/// declared ranges of flights it looked at, their bytes, the pages of them that
/// were stale (the title wrote them since the copy took them), and the ranges
/// that had any.
static UNDER: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// [`UNDER`], taken: ranges, their bytes, stale pages, ranges with any, then
/// the nanoseconds of finding what is stale, of getting the copy's locks, of
/// comparing and putting the pages in, and of noting what goes up.
pub(crate) fn under_stats() -> [u64; 8] {
    std::array::from_fn(|i| UNDER[i].swap(0, Ordering::Relaxed))
}

/// Since the last frame-rate line, of `VICTORY_UNDER_GATE`: the spans of copies (all a submission refreshes of one) and the
/// declared ranges of flights that [`Shadow::under_quiet`] left alone.
static UNDER_GATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`UNDER_GATED`], taken: spans, ranges.
pub(crate) fn under_gated() -> [u64; 2] {
    std::array::from_fn(|i| UNDER_GATED[i].swap(0, Ordering::Relaxed))
}

#[cfg(test)]
thread_local! {
    /// [`UNDER_GATED`] as this thread counted it (tests): spans, ranges.
    static GATED_HERE: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// One more of what [`UNDER_GATED`] counts (0: spans, 1: ranges). In the tests the thread's own count is kept too.
#[inline]
fn count_gated(which: usize) {
    UNDER_GATED[which].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    GATED_HERE.with(|c| {
        let mut all = c.get();
        all[which] += 1;
        c.set(all);
    });
}

/// What this thread counted for [`UNDER_GATED`] since its last call, taken (tests: the process-wide count is moved by every
/// test that gates and taken by the frame line and by other tests, so a test that asserts on it reads this one; the copies
/// are refreshed and merged on the calling thread).
#[cfg(test)]
pub(crate) fn under_gated_here() -> [u64; 2] {
    GATED_HERE.with(|c| c.take())
}

#[cfg(test)]
mod gated_tests {
    use super::*;

    /// FLAKE4: what another thread counts into `UNDER_GATED`, and what it takes of it (the frame line and the tests that print the
    /// process's count do), does not move or lose this thread's count.
    #[test]
    fn the_gated_count_of_a_thread_is_its_own() {
        let _ = under_gated_here();
        count_gated(1);
        count_gated(1);
        count_gated(0);
        std::thread::spawn(|| {
            count_gated(1);
            count_gated(0);
            count_gated(0);
            let _ = under_gated();
            assert_eq!(under_gated_here(), [2, 1], "the other thread's own count");
        })
        .join()
        .unwrap();
        // (The process's count was taken by the other thread, and may be moved by any test: it says nothing here.)
        assert_eq!(under_gated_here(), [1, 2], "the count of this thread is what this thread counted");
        assert_eq!(under_gated_here(), [0, 0], "and it is taken");
    }
}

#[cfg(test)]
thread_local! {
    /// What a test makes [`under_gate`] say on its thread (0: the switch, 1: on, 2: off).
    static GATE_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Makes [`under_gate`] say `on` on this thread (`None`: what the switch says).
#[cfg(test)]
pub(crate) fn under_gate_for_test(on: Option<bool>) {
    GATE_TEST.with(|g| g.set(on.map_or(0, |on| if on { 1 } else { 2 })));
}

/// Whether the title's bytes put in under flights' writes leave alone what the ledger says nobody wrote
/// (`VICTORY_UNDER_GATE=1`; off by default, live in the A/B): a range of a flight's shaders that no page of which was noted
/// written since the copy took it whole is not looked at (no journal, no copy lock, no compare), as a refresh of such a
/// range is not (`Shadow::nothing_new`); and a copy that has no flight's range is told from its count, without its lock.
/// Read once for each span and for each call that puts bytes in.
pub(crate) fn under_gate() -> bool {
    #[cfg(test)]
    match GATE_TEST.with(std::cell::Cell::get) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::ab::live_flag!("VICTORY_UNDER_GATE")
}

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at % 4 == 0 && title.len() % 4 == 0 && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    let put = put_changed_in(at, title, merged);
    if crate::readcensus::on() {
        crate::readcensus::landed(crate::readcensus::LEGACY, at, &[(0, merged.len())], put as u64);
    }
    put
}

fn put_changed_in(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        crate::pagedrive::retire(&self.ledger);
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.start, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if self.promoted {
                crate::heat::promoted_sub(card.size);
            } else if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
                if small::budget_of(card.size, small::limits()) == small::Budget::Small {
                    small::left(card.size);
                }
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the units that may have changed in between are taken again (on by
/// default; `VICTORY_KEEP_SNAPSHOTS=0` takes every declared range afresh
/// for every submission, as before; `=1` also in the crate's tests).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote: after the card ran, the bytes that differ from it are
/// the shaders' (and, in the merge, the only ones put into title memory).
/// Taken anew for every submission it was 221 MB a frame of copying in the
/// world (45 ms of the submitting thread, run E12) for buffers of which
/// 43 MB changed. Kept, a 4 KiB unit of it is taken again only after
/// something changed the copy there ([`current::Current`]): a refresh from
/// title memory ([`Shadow::copy`], [`Shadow::take`]), bytes put into it
/// ([`Shadow::placed_copy`]), or shader writes found after a submission
/// (the units of every declared range that differ from the snapshot,
/// [`find_all`], [`Shadow::copy_back_with`]: the ranges shaders write are
/// declared by unordered-access views and root views of shaders that can
/// store, and by the buffer copies of our own lists).
///
/// What it assumes, and what `VICTORY_KEEP_CHECK=1` looks at: that nothing
/// else writes a copy. A shader that writes a buffer through a view we did
/// not declare as written changes the copy unseen; with a fresh snapshot
/// that write is simply never put back, with a kept one it would be taken
/// for a write of a later submission and put back then. The check compares
/// every unit it would not take with the copy, takes it if they differ
/// (as a fresh snapshot would) and counts those ([`STALE`], on the frame
/// line): zero means the assumption held.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_KEEP_SNAPSHOTS").map_or(!cfg!(test), |v| v == "1"))
}

/// With [`keeps`], the units of a kept snapshot that a landing made equal to
/// the copy are current again (on by default; `VICTORY_KEEP_REMARK=0` turns it
/// off; no stale unit in the pilot's `VICTORY_KEEP_CHECK=1` run).
///
/// The compare after a submission marks every 4 KiB unit it finds different
/// from the copy as not current ([`Shadow::changed`]), so that the next
/// submission that declares it takes the snapshot again: 29.6 MB a frame of
/// the 172 MB compared in the cell, 10 ms of the wide threads and 6 ms of the
/// submitting thread. But the landing that follows ([`Shadow::land_back`])
/// merges into the snapshot every 32 bytes in which the copy differs from it,
/// so that the two are the same there, as the copy was read; where the
/// merge was not stopped by title memory that is not there, the units that lie
/// whole in the piece are current again, unless a refresh wrote the copy
/// after the compare ([`current::Current::recurrent`]). Where the shaders
/// of a later flight wrote the copy after the merge read it, the next compare
/// finds the difference, as it does with a fresh snapshot.
/// `VICTORY_KEEP_CHECK=1` counts what this takes wrong.
fn keep_remark() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| keeps() && std::env::var_os("VICTORY_KEEP_REMARK").is_none_or(|v| v != "0"))
}

/// Since the last frame line, the 4 KiB pages the refreshes took into copies
/// ([`Shadow::copy_stale`]), by cause: never taken before; written since and
/// put there by a landing of ours in the last two frames (the echo of
/// `crate::land`: the title's bytes are the same unless it wrote them too);
/// written since by someone else, in copies of buffers in heaps the title's
/// CPU cannot write (what wrote them is the runtime, DirectStorage or a copy
/// of ours) and in the others (the title's CPU, the kernel into its buffers).
/// Then the bytes and calls of copies placed in title memory
/// ([`Shadow::placed_copy`]).
static CAUSES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The line of [`CAUSES`] for the frame-rate line, and the table of
/// [`Shadow::nothing_new`]'s notes.
pub(crate) fn causes_line(frames: f64) {
    let c: Vec<f64> = CAUSES.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |pages: f64| pages * PAGE as f64 / (1 << 20) as f64;
    tracing::info!(
        "pages the refreshes took into copies per frame, by cause: {:.0} never taken before ({:.1} MB); {:.0} written since by a landing of ours ({:.1} MB); {:.0} written since by others in buffers of default heaps ({:.1} MB) and {:.0} in other buffers ({:.1} MB); copies placed in title memory {:.1} KB in {:.0} (notes kept per copy VICTORY_NOTES={}, voided by range VICTORY_NOTES_VOID={})", c[0],
        mb(c[0]),
        c[1],
        mb(c[1]),
        c[2],
        mb(c[2]),
        c[3],
        mb(c[3]),
        c[4] / 1024.0,
        c[5],
        notes_kept(),
        if notes_void_range() { "range" } else { "all" },
    );
}

/// With [`keep_remark`], since the last frame line: bytes of units made
/// current again, and the pieces landed whole that they were in.
static REMARKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `VICTORY_KEEP_CHECK=1`: [`keeps`] verifies what it does not take.
fn keep_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_CHECK").is_some_and(|v| v == "1"))
}

/// With [`keep_check`], since the last frame line: bytes of kept snapshots
/// found not to hold the copy's bytes, and the units they were in.
static STALE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 1024 unless set (768 ran a 16 GB PC out of
/// memory in 27 s, run 80, beside copies in the card's memory; kept
/// snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    // 1024, unless the variable or `VICTORY_RAM_LEAN` ([`crate::lean`]) says.
    *MOST.get_or_init(|| crate::lean::snapshots_mb(1024) << 20)
}

/// For the memory line: bytes of snapshots kept now, and the most that may be.
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_snapshots() -> [u64; 2] {
    [KEPT_BYTES.load(Ordering::Relaxed), kept_most()]
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    stale_pages_since(base, copied, a, e, written, 0)
}

/// [`stale_pages_in`] leaving out the writes noted up to the asking `since` (the shadow check: a copy made after
/// them took the page after the write, `Ledger::since`).
fn stale_pages_since(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)], since: u64) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at && written[i].1 > since),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod rearm_tests {
    use super::{NOT_WATCHED, PAGE, Shadow};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, ResetWriteWatch, VirtualAlloc, VirtualFree};

    /// A copy marked not watched is asked about again, and when the watch answers it forgets what it took before: a
    /// page the title wrote while the copy was marked, which no journal holds, is taken at the first refresh after, and
    /// the copy goes on by what the watch says (a write after it is seen, and not the whole range is taken).
    #[test]
    fn a_copy_marked_not_watched_is_watched_again_and_loses_no_write_made_meanwhile() {
        let _one = super::narrow_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 8;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let write = |page: usize, byte: u8| {
            // SAFETY: inside the allocation.
            unsafe { ((at + page * PAGE + 5) as *mut u8).write_volatile(byte) }
        };
        let mut side = vec![0u8; N * PAGE];
        let copy = Shadow::unbacked(at as u64, side.as_mut_ptr(), (N * PAGE) as u64, false);
        // Taken once, by the watch.
        write(2, 5);
        copy.update(at, N * PAGE);
        assert!(!copy.unwatched());
        assert_eq!(side[2 * PAGE + 5], 5);
        // The asking has no answer for a while (marked as an asking that failed marks it): whole copies, no probe yet.
        copy.watched.store(NOT_WATCHED, std::sync::atomic::Ordering::Relaxed);
        copy.rearm.mark(crate::host::coarse_ms());
        assert!(copy.unwatched());
        let whole = copy.update(at, N * PAGE);
        assert_eq!(whole, N * PAGE, "a marked copy is taken whole");
        assert!(copy.unwatched(), "and is not asked about before its wait is over");
        // The title writes page 2 and no journal holds it (the kernel's bits are reset, as a lost asking would).
        write(2, 6);
        // SAFETY: the allocation.
        assert_eq!(unsafe { ResetWriteWatch(at as *const _, N * PAGE) }, 0);
        // The wait is over, and the watch answers.
        copy.rearm.due_now();
        copy.update(at, N * PAGE);
        assert!(!copy.unwatched(), "the mark comes off when the asking has an answer");
        assert_eq!(side[2 * PAGE + 5], 6, "a write made while the copy was marked is taken");
        // From here on by what the watch says: one page written, one page taken.
        write(4, 8);
        let taken = copy.update(at, N * PAGE);
        assert_eq!(side[4 * PAGE + 5], 8);
        assert!(taken <= 2 * PAGE, "{taken} bytes taken after one write");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Memory the watch never answers for stays marked, and is asked about again only after the waits (1, 2, 4.. s), not
    /// at every refresh.
    #[test]
    fn memory_that_is_never_watched_stays_marked_and_is_not_asked_about_at_every_refresh() {
        let _one = super::narrow_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        const N: usize = 4;
        // SAFETY: memory of ours, released at the end (no write watch).
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let mut side = vec![0u8; N * PAGE];
        let copy = Shadow::unbacked(at as u64, side.as_mut_ptr(), (N * PAGE) as u64, false);
        for _ in 0..3 {
            assert_eq!(copy.update(at, N * PAGE), N * PAGE);
            assert!(copy.unwatched());
        }
        // The wait is over: asked, no answer, marked again with a longer wait.
        copy.rearm.due_now();
        assert_eq!(copy.update(at, N * PAGE), N * PAGE);
        assert!(copy.unwatched());
        assert!(!copy.rearm.due(crate::host::coarse_ms()));
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod narrow_tests {
    use super::{PAGE, Shadow};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    /// The tests ask ahead, which is the process's one: the lock of every test that asks (`watch::ASKING_TESTS`).
    pub(super) use crate::watch::ASKING_TESTS as ONE_AT_A_TIME;

    /// Refreshing two spans apart, not the range between, loses no write: the
    /// title's write outside them is told by the next refresh that refers to
    /// it, one inside a span after its refresh by the next of that, and the
    /// copy ends as the union's refresh would leave it.
    #[test]
    fn narrow_refreshes_lose_no_write_and_end_as_the_union_does() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 8;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let write = |page: usize, offset: usize, byte: u8| {
            // SAFETY: inside the allocation.
            unsafe { ((at + page * PAGE + offset) as *mut u8).write_volatile(byte) }
        };
        let mut side = vec![0u8; N * PAGE];
        let mut union = vec![0u8; N * PAGE];
        let copy = Shadow::unbacked(at as u64, side.as_mut_ptr(), (N * PAGE) as u64, false);
        let whole = Shadow::unbacked(at as u64, union.as_mut_ptr(), (N * PAGE) as u64, false);
        // Taken once, whole.
        copy.update(at, N * PAGE);
        whole.update(at, N * PAGE);
        // The title writes inside the first span (page 1) and outside both (page 5).
        write(1, 5, 1);
        write(5, 9, 2);
        copy.update(at, 2 * PAGE);
        assert_eq!(side[PAGE + 5], 1);
        assert_eq!(side[5 * PAGE + 9], 0, "nobody referred to it yet");
        // A later submission refers to page 5: it is told, the journal kept it.
        copy.update(at + 4 * PAGE, 3 * PAGE);
        assert_eq!(side[5 * PAGE + 9], 2);
        // A write inside a span after its refresh is seen by the next refresh of it.
        write(1, 7, 3);
        copy.update(at, 2 * PAGE);
        assert_eq!(side[PAGE + 7], 3);
        // The union's refresh, over all, ends the same.
        whole.update(at, N * PAGE);
        assert_eq!(side, union);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Two spans of one copy, each of 1 MiB or more never taken, in one
    /// `wide_each` (what `VICTORY_REFRESH_NARROW` makes of a copy), with the
    /// kept threads busy: the refresh of the first holds the copy's lock
    /// across the nested `wide` of its parts, and that call used to take the
    /// second span's job from the queue and wait for the lock on the same
    /// thread. It ends, and the copy holds the title's bytes.
    #[test]
    fn two_spans_of_one_copy_in_one_wide_each_do_not_lock_each_other() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        assert!(crate::watch::light());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const SPAN: usize = 24 * PAGE;
        const N: usize = 2 * SPAN;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        for page in 0..N / PAGE {
            // SAFETY: inside the allocation.
            unsafe { ((at + page * PAGE + 3) as *mut u8).write_volatile(1 + page as u8) };
        }
        let side = std::sync::Arc::new(std::sync::Mutex::new(vec![0u8; N]));
        let data = side.lock().unwrap().as_mut_ptr() as usize;
        let copy = Shadow::unbacked(at as u64, data as *mut u8, N as u64, false);
        // The kept threads are held (one job each, and one for the thread
        // that makes the call), so the jobs of the `wide_each` are still in
        // the queue when the first span's parts are made.
        let (started, release) = (std::sync::Arc::new(AtomicUsize::new(0)), std::sync::Arc::new(AtomicBool::new(false)));
        let threads = super::wide_threads() + 1;
        {
            let (started, release) = (started.clone(), release.clone());
            std::thread::spawn(move || {
                let jobs = (0..threads)
                    .map(|_| {
                        let (started, release) = (started.clone(), release.clone());
                        Box::new(move || {
                            started.fetch_add(1, Ordering::SeqCst);
                            while !release.load(Ordering::SeqCst) {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                            }
                        }) as super::Job
                    })
                    .collect();
                super::wide(jobs);
            });
        }
        let began = std::time::Instant::now();
        while started.load(Ordering::SeqCst) < threads && began.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let held = started.load(Ordering::SeqCst) == threads;
        let (done, wait) = std::sync::mpsc::channel();
        {
            let copy = copy.clone();
            std::thread::spawn(move || {
                super::wide_each(2, move |i| {
                    copy.update(at + i * SPAN, SPAN);
                });
                let _ = done.send(());
            });
        }
        let finished = held && wait.recv_timeout(std::time::Duration::from_secs(30)).is_ok();
        release.store(true, Ordering::SeqCst);
        assert!(held, "the kept threads did not all start");
        assert!(finished, "the refresh of two spans of one copy did not end: its lock is taken twice by one thread");
        let side = side.lock().unwrap();
        for page in 0..N / PAGE {
            assert_eq!(side[page * PAGE + 3], 1 + page as u8, "page {page}");
        }
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The check counts the stale bytes of whole pages of a range that the
    /// asking found written since the copy took them (what it cannot look at
    /// without the kernel it leaves out: other tests ask ahead too, so that is
    /// not asserted here).
    #[test]
    fn the_check_counts_what_a_refresh_left_stale() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 8;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let mut side = vec![0u8; N * PAGE];
        let copy = Shadow::unbacked(at as u64, side.as_mut_ptr(), (N * PAGE) as u64, false);
        copy.update(at, N * PAGE);
        // SAFETY: inside the allocation.
        unsafe {
            ((at + PAGE + 1) as *mut u8).write_volatile(7);
            ((at + 5 * PAGE + 1) as *mut u8).write_volatile(8);
        }
        crate::watch::ask_ahead(&[(at, at + 2 * PAGE), (at + 4 * PAGE, at + 6 * PAGE)]);
        let (looked, stale) = copy.stale_in(at, at + 2 * PAGE).expect("asked");
        assert_eq!(looked, 2 * PAGE);
        assert!(stale >= PAGE, "page 1 was written since it was taken: {stale}");
        copy.update(at, 2 * PAGE);
        assert_eq!(copy.stale_in(at, at + 2 * PAGE), Some((2 * PAGE, 0)), "refreshed");
        // What is outside the refreshed span is as stale as the title's write made it.
        let (_, outside) = copy.stale_in(at + 4 * PAGE, at + 6 * PAGE).expect("asked");
        assert!(outside >= PAGE, "page 5 was written, nobody refreshed it: {outside}");
        copy.update(at + 4 * PAGE, 2 * PAGE);
        assert_eq!(copy.stale_in(at + 4 * PAGE, at + 6 * PAGE), Some((2 * PAGE, 0)));
        crate::watch::ask_ahead_done();
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
    /// One copy of the model's memory, refreshed in a mode of `VICTORY_PAGE_REFRESH` (the side is where its bytes are).
    struct One {
        side: Vec<u8>,
        copy: std::sync::Arc<Shadow>,
        mode: u8,
        live: bool,
    }

    fn one(at: usize, n: usize, mode: u8) -> One {
        let mut side = vec![0u8; n * PAGE];
        let copy = Shadow::unbacked(at as u64, side.as_mut_ptr(), (n * PAGE) as u64, false);
        One { side, copy, mode, live: true }
    }

    /// `update`, in the copy's mode.
    fn refresh(c: &One, address: usize, len: usize) -> usize {
        crate::pagedrive::force_mode(Some(c.mode));
        let copied = c.copy.update(address, len);
        crate::pagedrive::force_mode(None);
        copied
    }

    /// Three copies of write-watched memory (the walk, the walk with the ledger beside it, the ledger) refreshed in
    /// the same random ranges over many rounds, with the title writing between them, an asking that stands now and
    /// then, and more copies made and retired on the way: each ends as title memory is wherever it was refreshed, the
    /// three answer a look the same way, and the shadow check never finds a page stale by the journal that the ledger
    /// lacks.
    #[test]
    fn a_refresh_driven_by_the_ledger_ends_as_the_walk_does_and_the_check_misses_nothing() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 24;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let write = |page: usize, offset: usize, byte: u8| {
            // SAFETY: inside the allocation.
            unsafe { ((at + page * PAGE + offset) as *mut u8).write_volatile(byte) }
        };
        let title = |from: usize, len: usize| -> Vec<u8> {
            // SAFETY: inside the allocation.
            unsafe { std::slice::from_raw_parts((at + from) as *const u8, len) }.to_vec()
        };
        let missed_before = crate::pagedrive::missed_total();
        let compared_before = crate::pagedrive::compared_total();
        let driven_before = crate::pagedrive::driven_total();
        let mut copies = vec![one(at, N, 0), one(at, N, 1), one(at, N, 2)];
        let mut seed = 0x5eed_1234_abcd_u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 8) as usize
        };
        let mut byte = 0u8;
        for round in 0..400 {
            // The title writes, in pages at random (some more than once between two refreshes).
            for _ in 0..1 + random() % 5 {
                byte = byte.wrapping_add(1).max(1);
                write(random() % N, 5 + random() % 4000, byte);
            }
            let from = random() % N;
            let to = (from + 1 + random() % 6).min(N);
            let (a, len) = (at + from * PAGE, (to - from) * PAGE);
            let asking = random() % 2 == 0;
            if asking {
                crate::watch::ask_once(&[(a, a + len)]);
            }
            for c in copies.iter().filter(|c| c.live) {
                refresh(c, a, len);
            }
            if asking {
                crate::watch::ask_once_end();
            }
            let wanted = title(from * PAGE, len);
            for (i, c) in copies.iter().enumerate().filter(|(_, c)| c.live) {
                assert!(c.side[from * PAGE..to * PAGE] == wanted[..], "round {round}: copy {i} (mode {}) does not hold what the title holds in pages {from}..{to}", c.mode);
            }
            // The looks, with the asking standing: the three copies of one history say the same.
            if round % 3 == 0 {
                let (la, ll) = (at + (random() % N) * PAGE, PAGE * (1 + random() % 3));
                let ll = ll.min(at + N * PAGE - la);
                crate::watch::ask_once(&[(la, la + ll)]);
                let before = crate::watch::covered(la, la + ll);
                let answers: Vec<bool> = copies[..3]
                    .iter()
                    .map(|c| {
                        crate::pagedrive::force_mode(Some(c.mode));
                        let same = c.copy.nothing_new(la, ll);
                        crate::pagedrive::force_mode(None);
                        same
                    })
                    .collect();
                let gates: Vec<bool> = copies[..3]
                    .iter()
                    .map(|c| {
                        crate::pagedrive::force_mode(Some(c.mode));
                        let gate = c.copy.nothing_new_noted(la, ll);
                        crate::pagedrive::force_mode(None);
                        gate
                    })
                    .collect();
                let after = crate::watch::covered(la, la + ll);
                crate::watch::ask_once_end();
                if before && after {
                    assert!(answers[0] == answers[1] && answers[1] == answers[2], "round {round}: looks at {la:#x}+{ll:#x} say {answers:?} in the three modes");
                    // What the gate leaves out the walk finds nothing new in.
                    assert!(!gates[2] || answers[0], "round {round}: the gate leaves out {la:#x}+{ll:#x} where the walk finds something new");
                }
            }
            // More copies made (of everything, never taken), and the older of those retired.
            if round % 40 == 39 {
                copies.push(one(at, N, 2));
                copies.push(one(at, N, 1));
                let old: Vec<usize> = (3..copies.len()).filter(|&i| copies[i].live).collect();
                if old.len() > 4 {
                    let i = old[random() % old.len()];
                    crate::pagedrive::retire(copies[i].copy.ledger());
                    copies[i].live = false;
                }
            }
        }
        // Everything, once more, and every copy is the title's memory.
        crate::watch::ask_once(&[(at, at + N * PAGE)]);
        for c in copies.iter().filter(|c| c.live) {
            refresh(c, at, N * PAGE);
        }
        crate::watch::ask_once_end();
        let wanted = title(0, N * PAGE);
        for (i, c) in copies.iter().enumerate().filter(|(_, c)| c.live) {
            assert!(c.side == wanted, "copy {i} (mode {}) does not end as the title's memory is", c.mode);
        }
        assert_eq!(crate::pagedrive::missed_total(), missed_before, "the journal says pages stale that the ledger does not hold");
        assert!(crate::pagedrive::compared_total() > compared_before, "the shadow check compared nothing");
        assert!(crate::pagedrive::driven_total() > driven_before, "the ledger decided nothing");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A page that two ranges share (one ends in the middle of it, the next begins there): the first range refreshed twice
    /// must not make the ledger forget a write in the half of the page that belongs to the second. The walk takes the
    /// half when the second range is refreshed; the ledger must too (rev2: `copy_stale` settles a page the range holds
    /// only in part with the bound of the range's stamp).
    #[test]
    fn a_page_shared_by_two_ranges_keeps_its_write_for_the_second_after_the_first_is_refreshed_twice() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 3;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let half = PAGE / 2;
        let missed_before = crate::pagedrive::missed_total();
        let copies = vec![one(at, N, 0), one(at, N, 1), one(at, N, 2)];
        let whole = [(at, at + N * PAGE)];
        // Both copies take everything, twice (fresh memory may be told written by the first asking).
        for _ in 0..2 {
            crate::watch::ask_once(&whole);
            for c in &copies {
                refresh(c, at, N * PAGE);
            }
            crate::watch::ask_once_end();
        }
        // The title writes page 1 in the half that belongs to the second range.
        // SAFETY: inside the allocation.
        unsafe { ((at + PAGE + half + 8192) as *mut u8).write_volatile(0x5a) };
        // The first range (page 0 and the first half of page 1) is refreshed twice, each time under an asking.
        for _ in 0..2 {
            crate::watch::ask_once(&whole);
            for c in &copies {
                refresh(c, at, PAGE + half);
            }
            crate::watch::ask_once_end();
        }
        // The second range (the other half of page 1 and page 2).
        crate::watch::ask_once(&whole);
        for c in &copies {
            refresh(c, at + PAGE + half, 2 * PAGE - half);
        }
        crate::watch::ask_once_end();
        for c in &copies {
            assert_eq!(
                c.side[PAGE + half + 8192],
                0x5a,
                "mode {}: the write in the second range's half of the shared page never reached the copy",
                c.mode
            );
        }
        assert_eq!(crate::pagedrive::missed_total(), missed_before, "the shadow check found the ledger forgetting a page the journal holds stale");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same, at random: copies in the three modes refreshed in ranges that begin and end in the middle of pages
    /// (so most pages are shared by two ranges), whole refreshes now and then, the title writing between them: each
    /// ends as title memory is in the bytes it was refreshed in, and again after a final look at everything, and the
    /// shadow check never finds the ledger forgetting a page.
    #[test]
    fn refreshes_in_ranges_that_cut_pages_end_as_the_walk_does_in_the_three_modes() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 12;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let title = |from: usize, len: usize| -> Vec<u8> {
            // SAFETY: inside the allocation.
            unsafe { std::slice::from_raw_parts((at + from) as *const u8, len) }.to_vec()
        };
        let missed_before = crate::pagedrive::missed_total();
        let copies = vec![one(at, N, 0), one(at, N, 1), one(at, N, 2)];
        let mut seed = 0x0dd_ba11_f00d_u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 8) as usize
        };
        let mut byte = 0u8;
        let whole = [(at, at + N * PAGE)];
        // Everything once, as a title's first look.
        crate::watch::ask_once(&whole);
        for c in &copies {
            refresh(c, at, N * PAGE);
        }
        crate::watch::ask_once_end();
        for round in 0..600 {
            for _ in 0..1 + random() % 4 {
                byte = byte.wrapping_add(1).max(1);
                let offset = random() % (N * PAGE);
                // SAFETY: inside the allocation.
                unsafe { ((at + offset) as *mut u8).write_volatile(byte) };
            }
            let (from, len) = if round % 25 == 24 {
                (0, N * PAGE)
            } else {
                let from = random() % (N * PAGE - 1);
                (from, (1 + random() % (4 * PAGE)).min(N * PAGE - from))
            };
            let asking = random() % 3 != 0;
            if asking {
                crate::watch::ask_once(&[((at + from) / PAGE * PAGE, (at + from + len).div_ceil(PAGE) * PAGE)]);
            }
            for c in &copies {
                refresh(c, at + from, len);
            }
            if asking {
                crate::watch::ask_once_end();
            }
            let wanted = title(from, len);
            for c in &copies {
                assert!(c.side[from..from + len] == wanted[..], "round {round}: mode {} does not hold what the title holds in {from:#x}+{len:#x}", c.mode);
            }
        }
        // The ranges that cut pages leave the ends stale, as the walk does: a last look at everything, in two cuts of
        // a page, ends as the title is.
        let cut = N / 2 * PAGE + PAGE / 3;
        crate::watch::ask_once(&whole);
        for c in &copies {
            refresh(c, at, cut);
            refresh(c, at + cut, N * PAGE - cut);
        }
        crate::watch::ask_once_end();
        let wanted = title(0, N * PAGE);
        for c in &copies {
            assert!(c.side == wanted, "mode {} does not end as the title's memory is", c.mode);
        }
        assert_eq!(crate::pagedrive::missed_total(), missed_before, "the journal says pages stale that the ledger does not hold");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A note made before a copy existed (a kernel asking that straddles the range an asking stands for notes the page
    /// under a number above the standing asking's, and the notes are applied to the copies there are) is not a loss when
    /// the copy made after it takes the page: the copy read the title's memory after the write, the journal calls the
    /// page stale only because of the number the copy took it under. The shadow check must not count it (rev2).
    #[test]
    fn a_note_applied_before_the_copy_existed_is_not_counted_as_a_page_the_ledger_missed() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 4;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let inside = 3 * PAGE;
        let mut judged = false;
        // (Other tests' askings may end the one that stands: the premise is checked and the steps are tried again.)
        for attempt in 1..=50u8 {
            crate::watch::ask_once(&[(at, at + inside)]);
            // SAFETY: inside the allocation.
            unsafe { ((at + 2 * PAGE + 9) as *mut u8).write_volatile(attempt) };
            // A range that goes past what the asking stands for: the kernel is asked, the page is noted under a new number.
            let _ = crate::watch::writes(at + 2 * PAGE, at + N * PAGE, false);
            // The notes are in the ledgers there are, which do not hold the copies made after this.
            crate::pagedrive::drain();
            let premise = crate::watch::asked(at, at + inside).is_some_and(|(asked, pages)| {
                pages.iter().any(|&(page, noted)| page == (at + 2 * PAGE) / PAGE && noted > asked)
            });
            if !premise {
                crate::watch::ask_once_end();
                continue;
            }
            let missed_before = crate::pagedrive::missed_total();
            let copies = vec![one(at, N, 1), one(at, N, 2)];
            // (The first look of a copy may be a plain copy of everything: the later ones are the ones the ledgers judge.)
            for _ in 0..3 {
                for c in &copies {
                    refresh(c, at, inside);
                }
            }
            let still = crate::watch::covered(at, at + inside);
            crate::watch::ask_once_end();
            for c in &copies {
                // SAFETY: inside the allocation.
                let wanted = unsafe { ((at + 2 * PAGE + 9) as *const u8).read_volatile() };
                assert_eq!(c.side[2 * PAGE + 9], wanted, "mode {}: the copy does not hold the page's bytes", c.mode);
            }
            if still {
                assert_eq!(crate::pagedrive::missed_total(), missed_before, "the check counts a note older than the copy as a page the ledger missed");
                judged = true;
                break;
            }
        }
        assert!(judged, "the premise (a note above the standing asking's number, before the copy) was never made");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The gate says a range needs no look when the copy's ledger holds nothing and a range that holds it was taken whole;
    /// a write to the range, once the asking has found it, shuts the gate until the next refresh of the range; a range
    /// outside what was taken whole never passes; shadow mode counts what the journal says of each pass.
    #[test]
    fn the_gate_passes_what_the_ledger_holds_nothing_for_and_nothing_else() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 8;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let missed_before = crate::pagedrive::missed_total();
        let c = one(at, N, 2);
        let shadow = one(at, N, 1);
        let look = |c: &One, from: usize, len: usize| {
            crate::pagedrive::force_mode(Some(c.mode));
            let said = c.copy.nothing_new_noted(from, len);
            crate::pagedrive::force_mode(None);
            said
        };
        // Taken whole in the first half only.
        for c in [&c, &shadow] {
            refresh(c, at, N / 2 * PAGE);
        }
        // (Fresh memory may be told written by the first asking: it is taken once more, and the bits are clear.)
        crate::watch::ask_once(&[(at, at + N * PAGE)]);
        for c in [&c, &shadow] {
            refresh(c, at, N / 2 * PAGE);
        }
        crate::watch::ask_once_end();
        // Other tests' askings may end the one that stands: try again until the gate is judged under one that stands.
        let mut judged = false;
        for _ in 0..200 {
            crate::watch::ask_once(&[(at, at + N * PAGE)]);
            let covered = crate::watch::covered(at, at + N * PAGE);
            let (inside, outside) = (look(&c, at, N / 2 * PAGE), look(&c, at + N / 2 * PAGE, PAGE));
            let still = crate::watch::covered(at, at + N * PAGE);
            crate::watch::ask_once_end();
            if covered && still {
                assert!(
                    inside,
                    "nothing was written in the range taken whole (the ledger holds {} pages, {:?} in the range)",
                    c.copy.ledger().len(),
                    c.copy.ledger().dirty_in(at / PAGE, at / PAGE + N / 2)
                );
                assert!(!outside, "the second half was never taken");
                judged = true;
                break;
            }
        }
        assert!(judged, "no asking stood long enough to judge the gate");
        // A write in the first half, found by an asking: the gate is shut for the range until the copy takes it.
        // SAFETY: inside the allocation.
        unsafe { ((at + PAGE + 3) as *mut u8).write_volatile(9) };
        crate::watch::ask_once(&[(at, at + N * PAGE)]);
        crate::pagedrive::drain();
        assert!(c.copy.ledger().len() > 0, "the ledger holds the page the asking found written");
        assert!(!look(&c, at, N / 2 * PAGE));
        // The shadow copy compared its gate with the journal's word on each pass.
        look(&shadow, at, N / 2 * PAGE);
        refresh(&c, at, N / 2 * PAGE);
        refresh(&shadow, at, N / 2 * PAGE);
        crate::watch::ask_once_end();
        assert_eq!(crate::pagedrive::missed_total(), missed_before);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Shadow mode asks the journal after the gate has answered, and a write told in between (a landing's note, an
    /// asking of another thread's over a range that shares the pages) is newer than what the gate was asked about, not a
    /// page the gate left stale: the check must not count it. PR-shadow2 counted 2 spans of 270,000 that way.
    #[test]
    fn a_write_noted_after_the_gate_looked_is_not_counted_as_a_span_the_gate_left_stale() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 4;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let copy = one(at, N, 1);
        let whole = (at, N * PAGE);
        let mut judged = false;
        // (Other tests' askings may end the one that stands: the premise is checked and the steps are tried again.)
        for attempt in 1..=200u32 {
            // Taken whole, with nothing left in the ledger.
            crate::watch::ask_once(&[(at, at + whole.1)]);
            refresh(&copy, whole.0, whole.1);
            refresh(&copy, whole.0, whole.1);
            crate::pagedrive::drain();
            let premise = crate::watch::covered(at, at + whole.1) && copy.copy.ledger().len() == 0 && copy.copy.page_gate(at, at + whole.1);
            if !premise {
                crate::watch::ask_once_end();
                continue;
            }
            let ran = std::rc::Rc::new(std::cell::Cell::new(false));
            let step = ran.clone();
            // Told after the gate has said yes: a write of ours into the second page while the asking stands.
            crate::pagedrive::on_seam(Some(Box::new(move || {
                step.set(true);
                crate::watch::wrote(at + PAGE + 16 + attempt as usize, 8);
            })));
            let missed_before = crate::pagedrive::missed_total();
            crate::pagedrive::force_mode(Some(1));
            let _ = copy.copy.nothing_new_noted(whole.0, whole.1);
            crate::pagedrive::force_mode(None);
            crate::pagedrive::on_seam(None);
            let missed = crate::pagedrive::missed_total();
            crate::watch::ask_once_end();
            if !ran.get() {
                continue;
            }
            assert_eq!(missed, missed_before, "the check counts a write noted after the gate's look as a stale span");
            judged = true;
            break;
        }
        assert!(judged, "the premise (a gate that says yes, then a note) was never made");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Where shaders may write, a refresh leaves the copy alone, in every mode, and the pages the title wrote there
    /// stay stale in the ledger as in the journal, until the flight is done: then the next refresh brings them.
    #[test]
    fn what_the_title_wrote_under_a_flights_range_waits_in_the_ledger_for_the_flight_to_land() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert!(crate::safecopy::on());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 8;
        // SAFETY: memory of ours, released at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), N * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let write = |page: usize, offset: usize, byte: u8| {
            // SAFETY: inside the allocation.
            unsafe { ((at + page * PAGE + offset) as *mut u8).write_volatile(byte) }
        };
        let copies = vec![one(at, N, 0), one(at, N, 1), one(at, N, 2)];
        let missed_before = crate::pagedrive::missed_total();
        for c in &copies {
            refresh(c, at, N * PAGE);
            // Shaders may write the second half.
            c.copy.pending.lock().unwrap().push((at + 4 * PAGE, at + 8 * PAGE));
        }
        write(2, 1, 11);
        write(5, 2, 22);
        crate::watch::ask_once(&[(at, at + N * PAGE)]);
        for c in &copies {
            crate::pagedrive::force_mode(Some(c.mode));
            assert!(c.copy.stale_under_writes(at + 4 * PAGE, 4 * PAGE), "mode {}: the title wrote page 5 under the flight's range", c.mode);
            crate::pagedrive::force_mode(None);
            refresh(c, at, N * PAGE);
            assert_eq!(c.side[2 * PAGE + 1], 11, "mode {}: the page outside the range", c.mode);
            assert_eq!(c.side[5 * PAGE + 2], 0, "mode {}: the page under the flight's range is left alone", c.mode);
        }
        // The flight is done: the page the title wrote under it is taken.
        for c in &copies {
            c.copy.pending.lock().unwrap().clear();
            refresh(c, at, N * PAGE);
            assert_eq!(c.side[5 * PAGE + 2], 22, "mode {}: the page under the range is taken when it is free", c.mode);
        }
        crate::watch::ask_once_end();
        assert_eq!(crate::pagedrive::missed_total(), missed_before);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    let_go_idle_part(None, usize::MAX);
}

/// The keys of `map` after `after` (none: from the first), at most `scan` of them looked at, that `pick` says yes to; and the
/// last key looked at when `scan` ran out before the end (where the next part goes on from), none at the end.
fn part_keys<V>(
    map: &BTreeMap<(u64, u64), V>,
    after: Option<(u64, u64)>,
    scan: usize,
    mut pick: impl FnMut(&V) -> bool,
) -> (Vec<(u64, u64)>, Option<(u64, u64)>) {
    use std::ops::Bound::{Excluded, Unbounded};
    let from = after.map_or(Unbounded, Excluded);
    let (mut looked, mut last) = (0usize, None);
    let picked = map
        .range((from, Unbounded))
        .take(scan)
        .inspect(|(key, _)| {
            looked += 1;
            last = Some(**key);
        })
        .filter(|(_, v)| pick(v))
        .map(|(key, _)| *key)
        .collect();
    (picked, if looked >= scan { last } else { None })
}

/// [`let_go_idle`] for at most `scan` windows, those after `after` (none: from the first) in the table's order, so that the
/// write lock of the table is held for a part of it at a time (`VICTORY_SWEEP_SLICE`). Gives the last window looked at if
/// there may be more after it, none when the end of the table was reached; a call with that window goes on from there. The
/// windows are the same ones the whole look would let go (a window that becomes idle behind the cursor goes at the next
/// round).
pub(crate) fn let_go_idle_part(after: Option<(u64, u64)>, scan: usize) -> Option<(u64, u64)> {
    const IDLE_FRAMES: u64 = 4;
    let next;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return None;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let (idle, last) = part_keys(&*map, after, scan, |s: &Arc<Shadow>| {
            Arc::strong_count(s) == 1
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && crate::host::references(&s.buffer) == 1
        });
        next = last;
        for key in &idle {
            changed(key.0, key.0 + key.1);
        }
        if !idle.is_empty() {
            // Before it looks at who holds them again: a thread that hands out what it remembers ([`LOOSE_FOUND`]) makes it
            // held first, or finds this number moved.
            WINDOWS_CHANGED.fetch_add(1, Ordering::SeqCst);
        }
        let idle: Vec<(u64, u64)> = idle
            .into_iter()
            .filter(|key| map.get(key).is_some_and(|s| Arc::strong_count(s) == 1))
            .collect();
        let gone: Vec<Arc<Shadow>> = idle.into_iter().filter_map(|key| map.remove(&key)).collect();
        if !gone.is_empty() {
            moved(5);
        }
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
    next
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

/// Title memory the title asked for with read-only GPU page protection
/// (`PAGE_GRAPHICS_READONLY` / `PAGE_GRAPHICS_EXECUTE` /
/// `PAGE_GRAPHICS_EXECUTE_READ`, without `PAGE_GRAPHICS_READWRITE` or
/// `PAGE_GRAPHICS_EXECUTE_READWRITE`). Kept sorted and merged as disjoint
/// `[start, end)` intervals.
///
/// On console hardware the GPU MMU forbids shader stores to these pages.
/// A title may still place one large buffer across adjacent regions of
/// different GPU protections (for example a CPU-written constant ring with
/// `PAGE_GRAPHICS_EXECUTE_READ` followed by GPU-written skinning pools with
/// `PAGE_GRAPHICS_READWRITE`) and bind one raw UAV over the whole buffer.
/// Subtracting these read-only intervals from shader UAV write declarations
/// avoids false read-after-write waits on CPU constant fills and skips
/// hashing/comparing pages shaders cannot write.
static GPU_READONLY: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Lowest start and highest end across `GPU_READONLY` (both 0 when empty), for
/// a lock-free fast path on hot shader write declarations.
static GPU_READONLY_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn update_gpu_ro_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    GPU_READONLY_BOUNDS[0].store(lo, Ordering::Relaxed);
    GPU_READONLY_BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// Whether shader UAV write declarations exclude GPU-read-only sub-ranges
/// (`VICTORY_GPU_RO_SKIP=1`; off unless set: not yet measured here; live in the
/// A/B: a declaration is made one way or the other, and what it leaves out the
/// title's pages forbid shaders to write either way). `VICTORY_GPU_RO_CHECK=1`
/// keeps the full ranges declared so the compare pass can verify that no GPU
/// write hits them.
pub(crate) fn gpu_ro_skip() -> bool {
    !gpu_ro_check() && crate::ab::live_flag!("VICTORY_GPU_RO_SKIP")
}

/// Verification mode (`VICTORY_GPU_RO_CHECK=1`, off by default): keeps full
/// UAV ranges declared and warns if any GPU compare pass ever sees a changed
/// piece inside a GPU-read-only region (`CardPlan::check_gpu_ro`).
pub(crate) fn gpu_ro_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_RO_CHECK").is_some_and(|v| v == "1"))
}

/// Bytes of shader UAV write declarations clipped away as GPU-read-only since
/// the last frame-rate line.
pub(crate) static GPU_RO_LEFT: AtomicU64 = AtomicU64::new(0);

/// Records `[at, at + len)` as GPU-read-only title memory.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    let Some(end) = (at as u64).checked_add(len as u64) else {
        return;
    };
    let start = at as u64;
    if len == 0 {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut inserted = false;
    let (mut cur_s, mut cur_e) = (start, end);
    for &(a, b) in all.iter() {
        if b < cur_s {
            merged.push((a, b));
        } else if a > cur_e {
            if !inserted {
                merged.push((cur_s, cur_e));
                inserted = true;
            }
            merged.push((a, b));
        } else {
            cur_s = cur_s.min(a);
            cur_e = cur_e.max(b);
        }
    }
    if !inserted {
        merged.push((cur_s, cur_e));
    }
    *all = merged;
    update_gpu_ro_bounds(&all);
    drop(all);
    zero::bump();
    tracing::info!(
        start = format_args!("{start:#x}"),
        len = format_args!("{len:#x}"),
        "GPU-read-only title memory noted (VICTORY_GPU_RO_SKIP={})",
        u8::from(gpu_ro_skip())
    );
}

/// Removes `[at, at + len)` from GPU-read-only tracking (splitting any larger
/// interval that contains it).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let hi = GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed);
    if hi <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    *all = next;
    update_gpu_ro_bounds(&all);
    drop(all);
    zero::bump();
}

/// Whether anything is noted as GPU-read-only at or after `at` (a cheap look, for the free path to ask the size of
/// an allocation only when it matters).
pub(crate) fn gpu_readonly_after(at: usize) -> bool {
    GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) > at as u64
}

/// Whether `[start, start + len)` overlaps any GPU-read-only region.
pub(crate) fn overlaps_gpu_readonly(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return false;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, _)| a < end)
}

/// Subtracts GPU-read-only regions from `[start, start + len)`.
/// Returns `None` when nothing overlaps (fast path, zero allocation), or
/// `Some(remaining)` with the GPU-writable sub-ranges inside `[start, end)`.
fn writable_subranges(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return None;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

/// Whether `[start, start + len)` lies wholly in title memory the page protection forbids the card to write
/// ([`title_memory_gpu_readonly`]): neither a shader nor a card copy can change it.
pub(crate) fn wholly_gpu_readonly(start: u64, len: u64) -> bool {
    writable_subranges(start, len).is_some_and(|rest| rest.is_empty())
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

/// Since the last frame line: blocks of the refresh check looked at whole while their guard was up and found equal, and those that
/// differed (each said as a stale copy: must be 0).
static STRICT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the frame-rate line: the whole-block looks of `VICTORY_REFRESH_CHECK` (nothing said unless it is on).
pub(crate) fn refresh_check_line(frames: f64) {
    let (equal, stale) = (STRICT[0].swap(0, Ordering::Relaxed), STRICT[1].swap(0, Ordering::Relaxed));
    if !refresh_check_on() && equal + stale == 0 {
        return;
    }
    tracing::info!(
        "the refresh check, whole blocks with their guard up (VICTORY_REFRESH_CHECK), per frame: {:.1} blocks compared in every byte and equal, {:.2} differed (a stale copy: must be 0)",
        equal as f64 / frames,
        stale as f64 / frames
    );
}

/// Whether `VICTORY_REFRESH_CHECK=1` (see [`Shadow::refresh_check`]).
fn refresh_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
}

/// What a landing decided about a 64 KiB block of a copy: the copy's id, the block's last write before the landing's note,
/// the note's own number, whether the copy was told it held the block, whether the kernel's bits were taken off, and the
/// asking the copy held the block by.
type Landing = (u64, (u64, u64, bool, bool, u64));

/// With `VICTORY_REFRESH_CHECK=1`: the last landing that decided about each block ([`Shadow::landed`]), for the log of a
/// stale block ([`Shadow::stale_detail`], STALE41).
static LAST_LANDED: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, Landing>>> = std::sync::LazyLock::new(Default::default);

/// The count behind [`Shadow::refresh_check`] for the block at `at`: how many looks in a row, each under another asking, found
/// the copy different from title memory with no write of the title's numbered above the asking (`after`, asked only of a
/// block that differs). True at the third. An equal block, or one that differs because of a write after the asking (a
/// copy is title memory as of the asking; the write is the next asking's), ends the streak: a block the title rewrites
/// every few ms differs at every look and is not stale.
fn differing_streak(
    map: &mut std::collections::HashMap<usize, (u32, u64)>,
    at: usize,
    same: bool,
    after: impl FnOnce() -> bool,
    now: u64,
) -> bool {
    if same || after() {
        map.remove(&at);
        return false;
    }
    let (times, last) = map.entry(at).or_insert((0, 0));
    if *last != now {
        *times += 1;
        *last = now;
    }
    // (Said once for a streak: the look after the third counts on from 4.)
    *times == 3
}

/// What [`Shadow::stale_by`] found in the whole pages of a range, in pages.
#[derive(Default, Debug)]
pub(crate) struct Stale {
    /// Pages looked at.
    pub(crate) looked: u64,
    /// Never taken (the record said the copy held them).
    pub(crate) never: u64,
    /// Written at or below the bound, after the copy took them: landed lately, and the others.
    pub(crate) landed: u64,
    pub(crate) written: u64,
    /// Of those, pages the copy's ledger does not hold (a note that was lost on the way to it).
    pub(crate) unnoted: u64,
    /// Written after the copy took them, by an asking made after the bound: not the decision's to hold.
    pub(crate) newer: u64,
    /// Written after the copy took them, before its ledger existed: the copy took the page after the write.
    pub(crate) before: u64,
    /// The first stale page, the asking the copy holds it by and the asking that found it written.
    pub(crate) first: Option<(usize, u64, u64)>,
}

impl Stale {
    /// Pages the decision should have held.
    pub(crate) fn stale(&self) -> u64 {
        self.never + self.landed + self.written
    }
}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// Whether the copy is in view memory the guards hold (the kernel refuses to be asked about it): a submission's asking names its
    /// ranges, each as the lists refresh it, only with `VICTORY_GUARD_AHEAD`.
    pub(crate) fn asked_on_guards(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == GUARDED && crate::watch::light()
    }

    /// [`Shadow::asked_ahead`], and with `VICTORY_GUARD_AHEAD` a copy in view memory guarded by our hand too: the asking made for
    /// a submission asks the guards about it, on the thread that asks beside the planning (`watch::ask_into`).
    pub(crate) fn asked_for_submission(&self) -> bool {
        self.asked_ahead() || (self.watched.load(Ordering::Relaxed) == GUARDED && crate::watch::guard_ahead_asks())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The number the view heap gave the copy for windows (0: none yet).
    pub(crate) fn copy_number(&self) -> u32 {
        self.copy_number.load(Ordering::Acquire)
    }

    /// The view heap gave the copy this number for windows.
    pub(crate) fn set_copy_number(&self, number: u32) {
        self.copy_number.store(number, Ordering::Release);
    }

    /// The pages noted written since the copy took them (`crate::pagedrive`).
    pub(crate) fn ledger(&self) -> &crate::pagedrive::Ledger {
        &self.ledger
    }

    /// The copy's record in the dense index of the lane driven by the pages written (`crate::dirtylane`).
    pub(crate) fn dirty_slot(&self) -> u32 {
        self.ledger.slot()
    }

    /// The copy's record says ranges are declared to shaders (`pending` is not empty). Called with `pending`'s lock held
    /// at each place that changes it, so the bit is `pending`'s state whenever the lock is free.
    fn dirty_flight(&self, flying: bool) {
        let slot = self.ledger.slot();
        if flying {
            crate::dirtylane::set(slot, crate::dirtylane::FLIGHT);
        } else {
            crate::dirtylane::clear(slot, crate::dirtylane::FLIGHT);
        }
    }

    /// The copy's record says whether the copy is known write-watched, from `watched` as it is now (read again after the
    /// bit is changed, so that two threads that store at once leave the bit of the last store).
    fn dirty_watched(&self) {
        let slot = self.ledger.slot();
        if slot == crate::dirtylane::NONE {
            return;
        }
        loop {
            let seen = self.watched.load(Ordering::SeqCst);
            if matches!(seen, 1 | GUARDED) {
                crate::dirtylane::clear(slot, crate::dirtylane::UNWATCHED);
            } else {
                crate::dirtylane::set(slot, crate::dirtylane::UNWATCHED);
            }
            if self.watched.load(Ordering::SeqCst) == seen {
                break;
            }
        }
    }

    /// Shaders were declared to write a title buffer that is in place: they write the title's own bytes, which no
    /// flight's rules know of (`VICTORY_ZEROCOPY`: only for a buffer the log shows nothing was ever fetched from).
    /// Counted, and told for the first few.
    fn wrote_in_place(&self) {
        if !self.window {
            crate::inplace::zero_wrote(self.start, self.len);
        }
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Where the card finds the copy and whether it is a window, for the count of what lists bind
    /// ([`crate::host::bus`], `VICTORY_BUS_USE=1`).
    pub(crate) fn bus_class(&self) -> crate::host::bus::Class {
        use crate::host::bus::{Class, Place};
        let place = if self.card.is_some() || self.mapped {
            Place::Card
        } else if self.place.is_some() {
            Place::InPlace
        } else {
            Place::Pc
        };
        Class { window: self.window, place }
    }

    /// A list binds `len` bytes at `address` of the copy (`fresh`: the first time in the list); counted for the heat
    /// ([`crate::heat`], `VICTORY_HEAT=1`).
    pub(crate) fn heat_bind(&self, address: u64, len: u64, fresh: bool) {
        self.heat.bind(address.saturating_sub(self.start), len, fresh);
    }

    /// Shaders of a list are declared to write `len` bytes of the copy; and a copy a pass of the heat thread replaced
    /// being written is told ([`crate::heat::incident`]).
    pub(crate) fn heat_write(&self, len: u64) {
        self.heat.write(len);
        if self.superseded.load(Ordering::Relaxed) {
            crate::heat::incident();
        }
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        // Nothing refreshes it.
        crate::pagedrive::retire(&shadow.ledger);
        crate::inplace::pinned(start, len);
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::default(),
            whole: AtomicU64::new(0),
            pending_n: std::sync::atomic::AtomicUsize::new(0),
            watched: AtomicU8::new(0),
            rearm: rearm::Rearm::default(),
            settled: Settled::default(),
            quiet: Mutex::default(),
            gpu_only: Default::default(),
            probed: AtomicU64::new(0),
            quiet_window: AtomicU64::new(0),
            quiet_landing: Default::default(),
            found_seq: AtomicU64::new(0),
            refresh_us: std::sync::atomic::AtomicU32::new(0),
            title_read: std::sync::atomic::AtomicBool::new(false),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id,
            ledger: crate::pagedrive::ledger_of(start, len, id),
            card: None,
            window: false,
            copy_number: std::sync::atomic::AtomicU32::new(0),
            changes_only: Default::default(),
            mapped: false,
            place: None,
            own_forced: std::sync::atomic::AtomicU32::new(0),
            heat: crate::heat::Cell::new(),
            promoted: false,
            superseded: std::sync::atomic::AtomicBool::new(false),
            landed_taken: AtomicU64::new(0),
            looked: AtomicU64::new(0),
        }
    }

    /// A refresh of this copy took `us` microseconds: the moving mean (three parts of what it was, one of this)
    /// follows. Not atomic as a whole (two refreshes of one copy at once may lose one): it only orders work.
    pub(crate) fn note_refresh_cost(&self, us: u64) {
        let us = us.min(u64::from(u32::MAX)) as u32;
        let was = self.refresh_us.load(Ordering::Relaxed);
        let now = if was == 0 { us.max(1) } else { ((u64::from(was) * 3 + u64::from(us)) / 4).max(1) as u32 };
        self.refresh_us.store(now, Ordering::Relaxed);
    }

    /// What a refresh of this copy took lately, in microseconds (0: not known).
    pub(crate) fn refresh_cost(&self) -> u32 {
        self.refresh_us.load(Ordering::Relaxed)
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            self.wrote_in_place();
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Shaders of `list` may write `[address, address + len)` through an
    /// unordered-access view. Unlike [`Shadow::gpu_writes`] (which also serves
    /// copies the host records itself into a copy's range), this leaves out
    /// the sub-ranges whose title page protection forbids GPU writes
    /// ([`title_memory_gpu_readonly`]) when `VICTORY_GPU_RO_SKIP` is on: on the
    /// console the GPU's MMU does not let a shader store there, so nothing
    /// is found in them afterwards, and nothing waits on them.
    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.place.is_some() {
            self.wrote_in_place();
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        // A range so big that nearly all of it is never written: only the pieces found written are declared
        // (`crate::wide`, `VICTORY_WIDE_PIECES`).
        // (Only of a copy that keeps the shaders' stores: otherwise a refresh would send title bytes over what was left
        // undeclared, `crate::wide::allowed`.)
        if len as usize >= crate::wide::least()
            && self.card.is_some()
            && crate::wide::on()
            && crate::wide::allowed(self)
            && list.defer_wide_writes(self, address as usize, len as usize)
        {
            self.written.store(true, Ordering::Relaxed);
            return;
        }
        self.shader_writes_runs(list, address, len);
    }

    /// [`Shadow::shader_writes`] for the range as it is declared (a run of what `crate::wide` narrowed it to, or all).
    pub(crate) fn shader_writes_runs(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if gpu_ro_skip()
            && let Some(ranges) = writable_subranges(address, len)
        {
            let kept: u64 = ranges.iter().map(|&(a, b)| b - a).sum();
            GPU_RO_LEFT.fetch_add(len - kept, Ordering::Relaxed);
            {
                static LOGGED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
                let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                let set = seen.get_or_insert_with(Default::default);
                if set.len() < 64 && set.insert((address, len)) {
                    let kept_desc: Vec<String> = ranges.iter().map(|&(a, b)| format!("{a:#x}..{b:#x}")).collect();
                    tracing::info!(
                        declared = format_args!("{address:#x}..{:#x}", address + len),
                        clipped_mb = format_args!("{:.1}", (len - kept) as f64 / 1e6),
                        kept = kept_desc.join(", "),
                        "shader UAV write clipped GPU-read-only prefix/sub-range (VICTORY_GPU_RO_SKIP)"
                    );
                }
            }
            for (a, b) in ranges {
                self.gpu_writes(list, a, b - a);
            }
            return;
        }
        self.gpu_writes(list, address, len);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        // No range is known to hold nothing new while shaders may write it.
        if notes_void_range() {
            // (The notes' ranges are title addresses.)
            self.settled.void_range(address, address.saturating_add(len));
        } else {
            self.settled.void();
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, prepared_here());
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.pending_n.store(pending.len(), Ordering::Release);
            self.dirty_flight(true);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        self.pending_n.store(pending.len(), Ordering::Release);
        self.dirty_flight(true);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Only the units not known current ([`Current::plan`]); with
            // the check, those too that are not, taken as a fresh
            // snapshot would.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            kept.0.track(self.start as usize, total);
            let check = keep_check();
            let (mut skipped, mut taken) = (Vec::new(), Vec::new());
            for (from, to) in parts {
                if from < to {
                    taken.extend(kept.0.plan(from, to, check.then_some(&mut skipped)));
                }
            }
            drop(kept);
            let skipped_bytes: usize = skipped.iter().map(|&(from, to)| to - from).sum();
            for (from, to) in skipped {
                // SAFETY: inside the copy's mapping and the snapshot's
                // allocation, `to <= total`; no range holding these bytes
                // is in flight, so only an unseen write changes them.
                let (now, old) = unsafe {
                    (std::slice::from_raw_parts(self.data.add(from), to - from), std::slice::from_raw_parts(snapshot.as_ptr().add(from), to - from))
                };
                if now != old {
                    let mut units = Vec::new();
                    current::differing_units(self.start as usize + from, now, old, from, &mut units);
                    STALE[0].fetch_add(units.iter().map(|&(a, b)| (b - a) as u64).sum(), Ordering::Relaxed);
                    STALE[1].fetch_add(units.len() as u64, Ordering::Relaxed);
                    if STALE[1].load(Ordering::Relaxed) <= 8 {
                        tracing::warn!(
                            "a kept snapshot does not hold the copy at {:#x} ({} bytes in the range): shaders wrote it where no range was declared",
                            self.start as usize + from,
                            to - from
                        );
                    }
                    taken.extend(units);
                }
            }
            BACK_CLASS[7].fetch_add(skipped_bytes as u64, Ordering::Relaxed);
            parts = taken;
        }
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if !crate::safecopy::same(host, &before[at - from..at - from + n]) {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.pending_n.store(pending.len(), Ordering::Release);
        self.dirty_flight(!pending.is_empty());
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        self.kept.lock().unwrap_or_else(|e| e.into_inner()).0.changed(from, to);
    }

    /// With [`keep_remark`]: a compare found what shaders wrote, and noted
    /// the units as changed; the landing that follows reads the copy after
    /// this ([`Shadow::land_back`]).
    fn note_found(&self) {
        if keep_remark() {
            let seq = self.kept.lock().unwrap_or_else(|e| e.into_inner()).0.seq();
            self.found_seq.fetch_max(seq, Ordering::SeqCst);
        }
    }

    /// With [`keep_remark`]: `[from, to)` of the copy was merged into its
    /// snapshot whole (`missing` says it was), so that the two are the same:
    /// the units in it are current again, if nothing changed them after the
    /// compare.
    fn remark(&self, from: usize, to: usize) {
        let since = self.found_seq.load(Ordering::SeqCst);
        let bytes = self.kept.lock().unwrap_or_else(|e| e.into_inner()).0.recurrent(from, to, since);
        REMARKED[0].fetch_add(bytes as u64, Ordering::Relaxed);
        REMARKED[1].fetch_add(1, Ordering::Relaxed);
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        // (With `VICTORY_UNDER_GATE` the count every change of the ranges leaves, under their lock, is read: a submission asks
        // it of each of the 4,500 copies its steps name, once each.)
        if under_gate() {
            return self.pending_n.load(Ordering::Acquire) != 0;
        }
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether `[from, to)` of the copy needs nothing put in it under flights' writes, from the copy's ledger alone
    /// (`VICTORY_UNDER_GATE`): the driven mode (`VICTORY_PAGE_REFRESH=2`), the memory watched, the asking that stands covers the
    /// range, a range that holds it was taken whole, no page of it noted written after that, and nothing owed there by a
    /// flight that has not landed. Then no page of it is stale in the sense of [`Shadow::merge_under_writes_with`] (the
    /// pages it takes are those the ledger holds newer than the copy's), and the call would have found nothing to put in.
    /// `false` leaves everything to that call.
    pub(crate) fn under_quiet(&self, from: usize, to: usize) -> bool {
        if self.place.is_some() || crate::pagedrive::mode() != 2 {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return true;
        }
        let quiet = (self.gate_by_ledger(from, to) && !crate::land::owed::owed_in(from, to - from)) || skipcheck::broken_gate();
        // (CHECK1, `VICTORY_REFRESH_CHECK=1`: a range the gate leaves alone is asked of the journal, which does not share the
        // ledger's facts; if it says a page was written the merge runs as without the gate. `broken_gate`: a test's wrong gate.)
        if quiet && skipcheck::on() && self.gate_omits(from, to) {
            return false;
        }
        quiet
    }

    /// What [`Shadow::under_quiet`] stops at for `[from, to)` (inside the copy), in words: the first condition that fails, or "quiet".
    #[cfg(test)]
    pub(crate) fn under_why(&self, from: usize, to: usize) -> String {
        if self.place.is_some() {
            return "the copy is in place".into();
        }
        if crate::pagedrive::mode() != 2 {
            return "not the driven mode".into();
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return "not watched".into();
        }
        if !crate::watch::covered(from, to) {
            return "not covered by the asking".into();
        }
        crate::pagedrive::drain();
        let ranged = self.ranged(from, to);
        if ranged == 0 {
            return "not taken whole".into();
        }
        if self.ledger.any_after(from / PAGE, to.div_ceil(PAGE), ranged) {
            return format!(
                "a page noted after the whole take: taken whole at {ranged}, the ledger holds {:?}, copied {:?}, asked so far {}",
                self.ledger.dirty_in(from / PAGE, to.div_ceil(PAGE)),
                self.copied.lock().unwrap_or_else(|e| e.into_inner()),
                crate::watch::asked_so_far()
            );
        }
        if crate::land::owed::owed_in(from, to - from) {
            return "owed by a flight".into();
        }
        "quiet".into()
    }

    /// [`Shadow::under_quiet`] of the span a submission refreshes of the copy, counted.
    pub(crate) fn under_quiet_span(&self, from: usize, to: usize) -> bool {
        let quiet = self.under_quiet(from, to);
        if quiet {
            count_gated(0);
        }
        quiet
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let mode = crate::pagedrive::mode();
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked_with(a, e, mode != 2) {
            Some((_, written)) => !self.stale_by_mode(mode, base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        self.merge_under_writes_with(address, len, runs_left, Locks::Wait) == Merged::Settle
    }

    /// [`Shadow::merge_under_writes`], with the copy's locks (`merging`, `before`) taken as `locks` says. With
    /// [`Locks::Try`] a copy whose locks another thread holds (a landing of it, which holds `merging` shared) is
    /// left as it is from that range on, [`Merged::Busy`]: what was done before stays done, and a call again, or one
    /// that waits, does the rest (the pages it finds stale are the same, and those taken are noted).
    pub(crate) fn merge_under_writes_with(&self, address: usize, len: usize, runs_left: &mut usize, locks: Locks) -> Merged {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return Merged::Done;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return Merged::Done;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return Merged::Settle;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        let mode = crate::pagedrive::mode();
        // (Read once: a range the ledger says nobody wrote is not looked at, `VICTORY_UNDER_GATE`.)
        let gate = mode == 2 && under_gate();
        for (a, e) in busy {
            if gate && self.under_quiet(a, e) {
                UNDER[0].fetch_add(1, Ordering::Relaxed);
                UNDER[1].fetch_add((e - a) as u64, Ordering::Relaxed);
                count_gated(1);
                continue;
            }
            // What is owed there is landed before the lock is taken alone.
            crate::land::owed::land_range(a, e - a);
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let detecting = std::time::Instant::now();
            let Some((now, written)) = crate::watch::writes_with(a, e, true, mode != 2) else {
                note_stale(1);
                return Merged::Settle;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                self.stale_by_mode(mode, base, &copied, a, e, &written)
            };
            UNDER[4].fetch_add(detecting.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if stale.is_empty() {
                UNDER[0].fetch_add(1, Ordering::Relaxed);
                UNDER[1].fetch_add((e - a) as u64, Ordering::Relaxed);
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let locking = std::time::Instant::now();
            // (What is owed in the range is landed outside the locks, as `copy_stale` does: see `try_hold_for_keeping`.)
            let mut tries = 0u8;
            let (merging, mut before) = loop {
                let Some(held) = self.merge_locks(locks) else {
                    // Not counted: the range is looked at again by the call that follows.
                    return Merged::Busy;
                };
                tries += 1;
                if tries > 3 || !crate::land::owed::owed_in(a, e - a) {
                    break held;
                }
                drop(held);
                crate::land::owed::land_range(a, e - a);
            };
            UNDER[0].fetch_add(1, Ordering::Relaxed);
            UNDER[1].fetch_add((e - a) as u64, Ordering::Relaxed);
            UNDER[2].fetch_add(stale.len() as u64, Ordering::Relaxed);
            UNDER[3].fetch_add(1, Ordering::Relaxed);
            let locked = locking.elapsed().as_nanos() as u64;
            UNDER[5].fetch_add(locked, Ordering::Relaxed);
            // (Under a microsecond is the locks taken at once.)
            if locked > 1_000 {
                crate::host::waits::note(crate::host::waits::Wait::CopyLocks, locked);
            }
            let merged = std::time::Instant::now();
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return Merged::Settle;
            }
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                let _site = crate::host::waits::at(crate::host::waits::Site::Stale);
                crate::host::waits::units(stale.len(), 0, 0);
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            *runs_left = left.into_inner().max(0) as usize;
            UNDER[6].fetch_add(merged.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let putting = std::time::Instant::now();
            let mut taken = Vec::new();
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                MERGED[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                self.card_changed_runs(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                let mut settles: Vec<(usize, u64)> = Vec::new();
                for page in taken {
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                        settles.push((page, now));
                    }
                }
                if mode > 0 {
                    self.ledger.settle(&settles);
                }
            }
            UNDER[7].fetch_add(putting.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if over.into_inner() {
                note_stale(2);
                return Merged::Settle;
            }
        }
        Merged::Done
    }

    /// The locks [`Shadow::merge_under_writes_with`] puts title bytes in under: `merging` alone and then `before`
    /// (in that order, as everything that takes both). With [`Locks::Try`], `None` if either is held by another thread:
    /// nothing is kept then.
    fn merge_locks(&self, locks: Locks) -> Option<(std::sync::RwLockWriteGuard<'_, ()>, std::sync::MutexGuard<'_, Option<Vec<u8>>>)> {
        use std::sync::TryLockError::{Poisoned, WouldBlock};
        match locks {
            Locks::Wait => {
                let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
                let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                Some((merging, before))
            }
            Locks::Try => {
                let merging = match self.merging.try_write() {
                    Ok(guard) => guard,
                    Err(Poisoned(e)) => e.into_inner(),
                    Err(WouldBlock) => return None,
                };
                let before = match self.before.try_lock() {
                    Ok(guard) => guard,
                    Err(Poisoned(e)) => e.into_inner(),
                    // (`merging` is let go as it goes out of scope.)
                    Err(WouldBlock) => return None,
                };
                Some((merging, before))
            }
        }
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let runs = if crate::host::words_under() { word_runs(lo, title, held) } else { changed_runs(title, held) };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// The pages of `[a, e)` that the copy took before and the title wrote since, as `copied` (from page `base`) and the
    /// journal's `written` say (`mode` 0 and 1) or the ledger says (`mode` 2: `written` is not walked); in mode 1 the
    /// ledger's answer is compared with the journal's (`crate::pagedrive`).
    fn stale_by_mode(&self, mode: u8, base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
        if mode == 2 {
            return stale_pages_in(base, copied, a, e, &crate::pagedrive::written(&self.ledger, a, e));
        }
        let stale = stale_pages_in(base, copied, a, e, written);
        if mode == 1 {
            let stale = stale_pages_since(base, copied, a, e, written, self.ledger.since());
            let held = stale_pages_in(base, copied, a, e, &crate::pagedrive::written(&self.ledger, a, e));
            crate::pagedrive::compare_under(&stale, &held, (a, e));
        }
        stale
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        self.note_looked();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        self.probe(from, to);
        // (`VICTORY_REFRESH_WHOLE`: the whole pages the range touches; the split around the ranges shaders write is of that.)
        let (from, to) = self.widened(from, to);
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        #[cfg(feature = "diagnostics")]
        {
            let began = std::time::Instant::now();
            let same = self.nothing_new_look(address, len);
            crate::copystat::add(crate::copystat::C::LooksNs, began.elapsed().as_nanos() as u64);
            same
        }
        #[cfg(not(feature = "diagnostics"))]
        self.nothing_new_look(address, len)
    }

    fn nothing_new_look(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        self.note_looked();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        let memo = settled_on();
        // Read ahead of the look: whatever touches the range after this is
        // stamped above `tick`, and whatever puts shaders on it bumps `epoch`.
        let (tick, epoch) = (crate::watch::tick(), self.settled.epoch());
        if memo {
            match self.settled.find(from, to, epoch) {
                Some(noted) if crate::watch::untouched_since(from, to, noted) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        add(C::NoteHits, 1);
                        add(C::Checked, (to - from) as u64);
                        add(C::Unchanged, (to - from) as u64);
                    }
                    return true;
                }
                #[cfg(feature = "diagnostics")]
                Some(_) => crate::copystat::add(crate::copystat::C::NoteTouched, 1),
                #[cfg(feature = "diagnostics")]
                None => crate::copystat::add(crate::copystat::C::NoteNone, 1),
                #[cfg(not(feature = "diagnostics"))]
                _ => {}
            }
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from) {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let ranged = self.ranged(from, to);
        // (Read once: the switch may change while the title runs.)
        let same = match crate::pagedrive::mode() {
            2 => crate::pagedrive::nothing_new(&self.ledger, from, to, start / PAGE, &copied, ranged),
            1 => {
                let same = crate::watch::nothing_new(from, to, start / PAGE, &copied, ranged);
                crate::pagedrive::check_look(&self.ledger, from, to, start / PAGE, &copied, ranged);
                same
            }
            _ => crate::watch::nothing_new(from, to, start / PAGE, &copied, ranged),
        };
        drop(copied);
        if same && memo {
            if crate::watch::untouched_since(from, to, tick) {
                self.settled.note(from, to, tick, epoch);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::NoteMade, 1);
            } else {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::NoteUnknown, 1);
            }
        }
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// [`Shadow::nothing_new`] where only what an earlier look noted is
    /// asked: no lock but its own, none of the journal's.
    pub(crate) fn nothing_new_noted(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to || self.place.is_some() {
            return false;
        }
        // The commonest answer of the driven mode from the copy's own atomics (`VICTORY_REFRESH_FASTGATE`).
        if crate::refresh1::fast_gate_on() && crate::pagedrive::mode() == 2 && self.fast_gate(from, to) {
            crate::pagedrive::gate_hit();
            return true;
        }
        let held = settled_on()
            && matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            && self.settled.holds(from, to, self.settled.epoch(), |tick| crate::watch::untouched_since(from, to, tick));
        #[cfg(feature = "diagnostics")]
        if held {
            crate::copystat::add(crate::copystat::C::NoteHits, 1);
        }
        if held {
            return true;
        }
        // The ledger knows it too (`VICTORY_PAGE_REFRESH`): a copy that holds no page noted since it took the range.
        match crate::pagedrive::mode() {
            0 => false,
            1 => {
                // Shadow: the answer stays the memo's; the journal says whether the gate would have been wrong. The copy's
                // lock is held over both answers (no refresh of it settles a page, takes one or moves `ranged` between
                // them) and the journal is read FIRST, as `pagedrive::check_look` does: a note made after that reaches
                // the ledger the gate reads next and shuts it, so only a page the ledger lacked when the journal had it
                // is a miss. (PR-shadow2 read the journal after the gate: a write told in between, newer than what the
                // gate was asked about, was counted as a stale span: 2 of 270,000.)
                let (gate, stale, report) = {
                    let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    let ranged = self.ranged(from, to);
                    let since = self.ledger.since();
                    let asked = crate::watch::asked_so_far();
                    let stale = crate::watch::journal_stale(from, to, start / PAGE, &copied, ranged, since);
                    crate::pagedrive::seam();
                    let gate = self.gate_by_ledger(from, to);
                    let report = (gate && stale).then(|| self.gate_miss_report(from, to, &copied, (ranged, since, asked)));
                    (gate, stale, report)
                };
                // (The flights' ranges are looked at with no lock of the copy's held.)
                if gate && !self.flight_in(from, to) {
                    if let Some(report) = report {
                        crate::pagedrive::gate_missed(&report);
                    }
                    crate::pagedrive::gate_checked(stale);
                }
                false
            }
            _ => {
                let gate = self.page_gate(from, to);
                if gate {
                    crate::pagedrive::gate_hit();
                }
                gate
            }
        }
    }

    /// [`Shadow::page_gate`] for the copy that holds no page at all in its ledger, was taken whole once, and has no range
    /// declared to shaders, which is what most of the thousands of copies a frame looks at are: the copy's own atomics and
    /// the one look at the coverage, none of the locks of the copy (`ranged`, `pending`, the ledger's). Whenever it says
    /// yes `page_gate` says yes: the ledger holding nothing means no page of the range is noted after any asking, `whole`
    /// not 0 means a range that holds this one was taken whole (`ranged` is not 0), and no declared range means no flight
    /// touches it. The coverage is read first, the notes queued drained after it and the ledger last, as in
    /// [`Shadow::gate_by_ledger`].
    fn fast_gate(&self, from: usize, to: usize) -> bool {
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            || self.whole.load(Ordering::Acquire) == 0
            || self.pending_n.load(Ordering::Acquire) != 0
        {
            return false;
        }
        if !crate::watch::covered(from, to) {
            return false;
        }
        crate::pagedrive::drain();
        self.ledger.len() == 0
    }

    /// Whether `[from, to)` (inside the copy) needs no look at all, from the copy's ledger alone: the memory is watched,
    /// the copy holds no page of the range noted written after a range that holds it was taken whole, no flight's
    /// declared range touches it, and the asking that stands covers it (one atomic and three short locks, none of the
    /// copy's `copied`, and no walk of anything: `VICTORY_PAGE_REFRESH` stage 3).
    fn page_gate(&self, from: usize, to: usize) -> bool {
        self.gate_by_ledger(from, to) && !self.flight_in(from, to)
    }

    /// The first four conditions of [`Shadow::page_gate`]: watched, covered, taken whole, and no page of the range
    /// noted after that. The coverage comes first, then the notes, then the ledger: a note and the coverage that
    /// vouches for it come in one step (an asking notes its pages and publishes that it stands), so a coverage seen
    /// first has all its notes queued before the drain below, and a coverage that comes after is not seen at all
    /// (rev2: the other order saw an empty ledger, then a coverage whose notes had come in between).
    fn gate_by_ledger(&self, from: usize, to: usize) -> bool {
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        if !crate::watch::covered(from, to) {
            return false;
        }
        crate::pagedrive::drain();
        let ranged = self.ranged(from, to);
        ranged != 0 && !self.ledger.any_after(from / PAGE, to.div_ceil(PAGE), ranged)
    }

    /// For `VICTORY_GEOM_LOOK` ([`crate::geom`]): what this copy says of the geometry read at `[address, address +
    /// len)`: a flight's declared shader write touches it, the copy is marked GPU-only (its refreshes skip what
    /// nobody told of a write), the copy is in the card's memory (and not the PC's).
    pub(crate) fn geom_look(&self, address: u64, len: u64) -> (bool, bool, bool) {
        let from = address.max(self.start) as usize;
        let to = address.saturating_add(len).min(self.start + self.len) as usize;
        let flight = from < to && self.flight_in(from, to);
        (flight, self.gpu_only.load(Ordering::Acquire), self.card.is_some())
    }

    /// Whether a flight's declared range (shaders write it) touches `[from, to)`.
    fn flight_in(&self, from: usize, to: usize) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// What the log says of a span the gate would have left stale (shadow mode): the copy, the span, the numbers that
    /// decided, the pages the journal calls stale with what the ledger and the copy hold of each, and what the gate says
    /// when asked again now. The copy's lock is held by the caller.
    fn gate_miss_report(&self, from: usize, to: usize, copied: &[u64], (ranged, since, asked): (u64, u64, u64)) -> String {
        let base = self.start as usize / PAGE;
        let (published, covers, ahead) = crate::watch::coverage(from, to);
        let slots = *self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        let mut text = format!(
            "copy #{} {:#x}+{:#x} (watched {}, card {}, place {}), span {:#x}..{:#x} (pages {first}..{last});              taken whole under asking {ranged} (slots {:?}), ledger since {since}, asking numbers reached {asked} when the journal was read and {} now,              standing asking {ahead}, covered by bits {published} / by an asking {covers}; the ledger holds {} pages, {} of them in the span",
            self.id,
            self.start,
            self.len,
            self.watched.load(Ordering::Relaxed),
            self.card.is_some(),
            self.place.is_some(),
            from,
            to,
            slots,
            crate::watch::asked_so_far(),
            self.ledger.len(),
            self.ledger.dirty_in(first, last).len(),
        );
        for (page, written, taken) in crate::watch::journal_stale_pages(from, to, base, copied, ranged, since, 4) {
            let (lo, hi) = ((page * PAGE).max(self.start as usize), ((page + 1) * PAGE).min((self.start + self.len) as usize));
            text += &format!(
                "; page {page} ({:#x}): the journal says written by asking {written}, the copy holds it by {taken} (copied {}),                  the ledger holds {:?}{}{}{}{}, shown at {} views",
                page * PAGE,
                copied.get(page - base).copied().unwrap_or(0),
                self.ledger.noted(page),
                if written > asked { ", NOTED AFTER THE LOOK" } else { "" },
                if lo < from || hi > to { ", cut by the span" } else { "" },
                if lo > page * PAGE || hi < (page + 1) * PAGE { ", cut by the copy" } else { "" },
                if crate::watch::landed_lately(page * PAGE, PAGE, 2) { ", landed on lately" } else { "" },
                crate::inplace::pages_of(page * PAGE).len(),
            );
        }
        crate::pagedrive::drain();
        text += &format!("; asked again now: the gate says {}", self.gate_by_ledger(from, to));
        text
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// The write watch answers again for a copy that was marked not watched: what it took before is forgotten, every
    /// range is taken whole once more at its next refresh, and the mark comes off ([`rearm`]).
    fn rearm_now(&self) {
        // (The record first: no span is skipped by what is forgotten below.)
        crate::dirtylane::set(self.ledger.slot(), crate::dirtylane::UNWATCHED);
        {
            // (Under `copied`'s lock, which `ranged` is locked inside of: a refresh that holds it finishes first.)
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            rearm::forget_taken(&mut copied);
            *self.ranged.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
            crate::dirtylane::publish_ranged(self.ledger.slot(), &Default::default());
            self.whole.store(0, Ordering::Release);
        }
        self.settled.void();
        *self.quiet.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.watched.store(0, Ordering::Relaxed);
        self.dirty_watched();
        let now = crate::host::coarse_ms();
        self.rearm.rearmed(now);
        if self.len >= (1 << 20) {
            tracing::info!(
                start = format_args!("{:#x}", self.start),
                len = self.len,
                "a copy of title memory is write-watched again: its ranges are taken whole once and then by what the watch says"
            );
        }
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        // (`VICTORY_BUFFER_WHOLE`: a buffer the list names is taken whole from title memory
        // at every refresh, whatever the watch and the notes say of it)
        if buffer_listed(&BUFFER_WHOLE, self.start, self.len) {
            return self.copy(from, to);
        }
        // A copy marked not watched is asked about again once in a while ([`rearm`]): an asking has no answer for reasons
        // that pass as well as for memory that is never watched.
        let probing = self.watched.load(Ordering::Relaxed) == NOT_WATCHED
            && self.place.is_none()
            && rearm::on()
            && self.rearm.due(crate::host::coarse_ms());
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED || probing {
            // (Read once: the switch may change while the title runs.)
            let mode = crate::pagedrive::mode();
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let asked = crate::watch::writes_with(from, to, true, mode != 2);
            #[cfg(feature = "diagnostics")]
            crate::rpool1::asking(asking.elapsed().as_nanos() as u64);
            if let Some((now, written)) = asked {
                if probing {
                    self.rearm_now();
                }
                // (`VICTORY_RPOOL` scratch: what the refresh builds is the thread's, kept from one refresh to the next.)
                let mut scratch = crate::rpool1::take(crate::rpool1::mask() & crate::rpool1::SCRATCH != 0);
                // Driven: the pages are the ledger's, not a walk of the journal's entries in the range.
                let written = if mode == 2 {
                    match scratch.as_mut() {
                        Some(sc) => {
                            let mut buffer = std::mem::take(&mut sc.written);
                            crate::pagedrive::written_into(&self.ledger, from, to, &mut buffer);
                            buffer
                        }
                        None => crate::pagedrive::written(&self.ledger, from, to),
                    }
                } else {
                    written
                };
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                self.dirty_watched();
                let copied = self.copy_stale(from, to, now, &written, mode, scratch.as_deref_mut());
                if let Some(sc) = scratch.as_mut() {
                    sc.written = written;
                }
                crate::rpool1::give(scratch);
                self.refresh_check(from, to, now);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            let before = self.watched.swap(NOT_WATCHED, Ordering::Relaxed);
            self.dirty_watched();
            if self.place.is_none() {
                let wait = self.rearm.mark(crate::host::coarse_ms());
                if before != NOT_WATCHED && self.len >= (1 << 20) {
                    tracing::warn!(
                        start = format_args!("{:#x}", self.start),
                        len = self.len,
                        retry_ms = wait,
                        "a copy of title memory has no answer from the write watch: its ranges are taken whole until it has one"
                    );
                }
            }
        }
        if self.quiet_skip(from, to) {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        self.whole_check(from, to);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let tick = crate::watch::tick();
        if crate::echo::on() && self.quiet_able(from, to) && !crate::host::upcheck::on() {
            self.copy_differing(from, to);
        } else {
            self.copy(from, to);
        }
        if self.quiet_able(from, to) {
            *self.quiet.lock().unwrap_or_else(|e| e.into_inner()) = Some((from, to, tick));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// The buffer is in a heap the title's CPU cannot write (default, no CPU
    /// pages): what it holds in title memory is what its copy's CPU side
    /// holds, as shaders on the card and their landing keep it, until
    /// someone tells of a write there (`crate::watch::quiet_touched`).
    pub(crate) fn mark_gpu_only(&self) {
        crate::watch::quiet_mark(self.start as usize, (self.start + self.len) as usize);
        self.gpu_only.store(true, Ordering::Release);
    }

    /// Whether the title was seen to read this copy's buffer.
    pub(crate) fn title_read(&self) -> bool {
        self.title_read.load(Ordering::Relaxed) || {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            crate::readprobe::on() && crate::readprobe::touched_in(start, end).is_some() && {
                self.title_read.store(true, Ordering::Relaxed);
                true
            }
        }
    }

    /// The title touched the copy while a landing of it was owed.
    pub(crate) fn note_title_read(&self) {
        self.title_read.store(true, Ordering::Relaxed);
    }

    /// Whether a landing of this copy's pieces may be left owed
    /// ([`crate::land::owed`]): a copy in the card's memory of a buffer in a
    /// default heap that the title was not seen to read.
    pub(crate) fn lazy_landing(&self) -> bool {
        self.unwatched_landing() && !self.title_read()
    }

    /// For the tests of the owed set: the lock of landings, held alone.
    #[cfg(test)]
    pub(crate) fn hold_merging(&self) -> std::sync::RwLockWriteGuard<'_, ()> {
        self.merging.write().unwrap_or_else(|e| e.into_inner())
    }

    /// For the tests of the title's bytes put in under shader writes: the lock of the snapshot, held.
    #[cfg(test)]
    pub(crate) fn hold_before(&self) -> std::sync::MutexGuard<'_, Option<Vec<u8>>> {
        self.before.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The shared lock of landings, taken by a thread that may be in the way
    /// of one that holds it alone (the thread of a handler lands what a copy
    /// owes while holding what it holds): for a little while, then not at all.
    fn merging_patient(&self) -> Option<std::sync::RwLockReadGuard<'_, ()>> {
        let began = std::time::Instant::now();
        loop {
            match self.merging.try_read() {
                Ok(guard) => return Some(guard),
                Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    if began.elapsed() > std::time::Duration::from_millis(250) {
                        tracing::warn!(start = format_args!("{:#x}", self.start), "a landing owed went on without the copy's lock (its holder waits for it)");
                        return None;
                    }
                    std::thread::yield_now();
                }
            }
        }
    }

    /// Whether what a landing puts into this copy's title memory may be taken
    /// off the kernel's write watch ([`crate::land::unwatch_on`]): a copy in
    /// the card's memory of a buffer in a heap the title's CPU cannot write.
    pub(crate) fn unwatched_landing(&self) -> bool {
        self.card.is_some() && self.gpu_only.load(Ordering::Acquire)
    }

    /// What to do with the landing of what shaders wrote to this copy, now
    /// ([`crate::land::quiet`]; called once per copy and landing, by the
    /// thread that lands).
    pub(crate) fn landing_verdict(&self) -> crate::land::quiet::Verdict {
        use crate::land::quiet;
        let may = self.card.is_some() && self.gpu_only.load(Ordering::Acquire) && self.len >= quiet::min_bytes() && quiet_on();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        if may && crate::readprobe::on() {
            // A thread of the title touched a page of it: it lands again.
            crate::readprobe::drain();
            if let Some(page) = crate::readprobe::touched_in(start, end)
                && self.quiet_landing.wake()
            {
                tracing::warn!(
                    start = format_args!("{start:#x}"),
                    page = format_args!("{page:#x}"),
                    "a buffer left out of landing was touched by the title's CPU: it lands whole once and as before (VICTORY_READ_PROBE)"
                );
            }
            crate::readprobe::arm(start, end);
        }
        let eligible = may && quiet::on();
        self.quiet_landing.landing(eligible, crate::watch::tick, |since| crate::watch::quiet_since(start, end, since))
    }

    /// The offsets of every piece of the copy (cut as the compare cuts
    /// them): what a landing brings of a copy that was left out.
    pub(crate) fn whole_pieces(&self) -> Vec<(usize, usize)> {
        whole_pieces_of(self.start as usize, self.len as usize)
    }

    /// Of the whole pages of `[from, to)` (pages of 64 KiB): how many bytes were looked at and how many of
    /// them were written since the copy took them, by what the submission's asking
    /// found (`None`: the kernel would have to be asked). For the check of
    /// [`crate::host`]'s narrowed refreshes, after they are done and before the
    /// asking stands no more.
    pub(crate) fn stale_in(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to || self.place.is_some() {
            return Some((0, 0));
        }
        let (_, written) = crate::watch::asked(from, to)?;
        let base = start / PAGE;
        let ranged = self.ranged(from, to);
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let (mut looked, mut stale) = (0, 0);
        let (first, last) = (from.div_ceil(PAGE), to / PAGE);
        for page in first..last {
            let taken = copied.get(page - base).copied().unwrap_or(0).max(ranged);
            let write = written.binary_search_by_key(&page, |w| w.0).map_or(0, |i| written[i].1);
            looked += PAGE;
            if taken == 0 || write > taken {
                stale += PAGE;
            }
        }
        Some((looked, stale))
    }

    /// [`Shadow::stale_in`] for the look at what the lane left out (`dirtylane::check_left_out`), with the rule of the lane's own
    /// audit (`copy_stale`'s `journal_says`): only a write numbered at or below `bound` counts (the asking whose notes the lane's
    /// decision had in the ledgers, `watch::asking_bound` read before the drain), and not one made before the copy's ledger
    /// existed (`Ledger::since`: the copy took the page after it). A write found by an asking made after the decision (the title
    /// writes all the time; another thread's asking, the prefetch's, a landing's note finds it, and the journal says it at once)
    /// is for the next submission, as it is for the walk, and is counted apart (`newer`). `None`: the kernel would have to be
    /// asked.
    pub(crate) fn stale_by(&self, from: usize, to: usize, bound: u64) -> Option<Stale> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        let mut found = Stale::default();
        if from >= to || self.place.is_some() {
            return Some(found);
        }
        let (_, written) = crate::watch::asked(from, to)?;
        let base = start / PAGE;
        let since = self.ledger.since();
        let ranged = self.ranged(from, to);
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last) = (from.div_ceil(PAGE), to / PAGE);
        for page in first..last {
            let taken = copied.get(page - base).copied().unwrap_or(0).max(ranged);
            let write = written.binary_search_by_key(&page, |w| w.0).map_or(0, |i| written[i].1);
            found.looked += 1;
            let stale = if taken == 0 {
                found.never += 1;
                true
            } else if write <= taken {
                false
            } else if write > bound {
                found.newer += 1;
                false
            } else if write <= since {
                found.before += 1;
                false
            } else {
                if crate::watch::landed_lately(page * PAGE, PAGE, 2) {
                    found.landed += 1;
                } else {
                    found.written += 1;
                }
                if self.ledger.noted(page).is_none() {
                    found.unnoted += 1;
                }
                true
            };
            if stale {
                found.first.get_or_insert((page, taken, write));
            }
        }
        Some(found)
    }

    /// `VICTORY_BUFFER_PROBE=<hex address>,...`: for a buffer the list names, once in a while, what
    /// title memory holds, what this copy's CPU side holds, and how the copy is kept, in a line:
    /// the dwords that are not zero (the whole buffer and its first sixteen) on each side. The
    /// copy is what the card's is made from; a title memory that holds a header the copy does
    /// not is a copy that was not brought up to date.
    fn probe(&self, from: usize, to: usize) {
        if !buffer_listed(&BUFFER_PROBE, self.start, self.len) {
            return;
        }
        let now = crate::host::now_ms();
        let last = self.probed.load(Ordering::Relaxed);
        if now < last.saturating_add(2000) || self.probed.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        let n = (self.len as usize).min(8 << 20) & !3;
        let mut title = vec![0u8; n];
        let readable = crate::host::read_into(self.start as *const u8, &mut title);
        // SAFETY: the copy's mapping is `len` bytes (rounded up).
        let held = unsafe { std::slice::from_raw_parts(self.data.cast_const(), n) };
        let look = ProbeLook::of(&title, held);
        let pending: Vec<(usize, usize)> = self.pending.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let start = self.start as usize;
        // Which of the pages that differ lie where shaders are writing (the refresh leaves those
        // to the landing) and which not.
        let in_flight = look.differ_at.iter().filter(|&&p| pending.iter().any(|&(a, e)| a < start + p + 4096 && e > start + p)).count();
        let (tn, tf, cn, cf, differ) = (look.title_nonzero, look.title_first, look.copy_nonzero, look.copy_first, look.pages_differ);
        tracing::info!(
            start = format_args!("{:#x}", self.start),
            len = self.len,
            // (the list names an address: every buffer that holds it is probed, so one address can
            // print the lines of several buffers that overlap)
            starts_at_listed = buffer_starts_at(&BUFFER_PROBE, self.start),
            readable,
            title_nonzero = tn,
            copy_nonzero = cn,
            pages_differ = differ,
            // (the range this refresh is asked for, as offsets: pages that differ outside it are
            // pages no submission of this moment brings up to date)
            asked = format_args!("{:#x}..{:#x}", from - start, to - start),
            differ_at = ?look.differ_at.iter().map(|p| format!("{p:#x}")).collect::<Vec<_>>(),
            differ_in_flight = in_flight,
            title_at = ?look.title_at,
            copy_at = ?look.copy_at,
            gpu_only = self.gpu_only.load(Ordering::Relaxed),
            watched = self.watched.load(Ordering::Relaxed),
            on_card = self.card.is_some(),
            in_place = self.place.is_some(),
            pending = self.pending.lock().unwrap_or_else(|e| e.into_inner()).len(),
            title_first = ?tf,
            copy_first = ?cf,
            "buffer probe (VICTORY_BUFFER_PROBE)"
        );
    }

    /// Whether a refresh of `[from, to)` of memory that is not watched may
    /// take whole copies for noted ([`Shadow::quiet_skip`]).
    fn quiet_able(&self, from: usize, to: usize) -> bool {
        self.card.is_some() && to - from >= WHOLE_LONG && self.gpu_only.load(Ordering::Acquire) && quiet_on()
    }

    /// Whether a whole copy of `[from, to)` is left out: the last was taken
    /// of a range that holds it, nothing was told written there since, and a
    /// window of the range (the next of its 256 KiB pieces each time) is
    /// the same in title memory and in the copy. A window that differs
    /// (what no announcement told of) forgets the note and the range is
    /// taken whole. Such a copy took 42 MB and 11 ms a frame to be what it
    /// was already (run V3b: no page differed in any copy of it).
    fn quiet_skip(&self, from: usize, to: usize) -> bool {
        if !self.quiet_able(from, to) {
            return false;
        }
        let Some((a, b, tick)) = *self.quiet.lock().unwrap_or_else(|e| e.into_inner()) else {
            crate::echo::skip_refused(0);
            return false;
        };
        if a > from || to > b {
            crate::echo::skip_refused(1);
            return false;
        }
        if !crate::watch::quiet_since(from, to, tick) {
            crate::echo::skip_refused(2);
            return false;
        }
        const WINDOW: usize = 256 << 10;
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let windows = (to - from).div_ceil(WINDOW);
        let at = from + (self.quiet_window.fetch_add(1, Ordering::Relaxed) as usize % windows) * WINDOW;
        let n = WINDOW.min(to - at);
        let same = TITLE.with_borrow_mut(|title| {
            title.resize(n, 0);
            // SAFETY: inside the copy's mapping (`update` cut the range).
            let held = unsafe { std::slice::from_raw_parts(self.data.add(at - self.start as usize).cast_const(), n) };
            crate::host::read_into(at as *const u8, title) && title[..] == *held
        });
        crate::echo::skip_refused(if same { 4 } else { 3 });
        if !same {
            *self.quiet.lock().unwrap_or_else(|e| e.into_inner()) = None;
            static SAID: AtomicU64 = AtomicU64::new(0);
            let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if said.is_power_of_two() {
                tracing::warn!(
                    said,
                    copy = self.id,
                    at = format_args!("{at:#x}"),
                    "a buffer that no CPU of the title writes differs from its copy where nothing told of a write: taken whole"
                );
            }
        }
        same
    }

    /// Diagnostic (`VICTORY_WHOLE_CHECK=1`; off by default): before a long
    /// range of memory that is not watched is copied whole, title memory
    /// is compared with what the copy holds, and the 4 KiB pages that
    /// differ are counted and said (the first 32 times, then at powers of
    /// two) with whether shaders were ever declared to write the copy. A
    /// range whose pages never differ when `written` is false is a range
    /// the title and the runtime do not change between its refreshes
    /// (the FSR4 working buffer, 21 MB, was copied whole twice a frame:
    /// run P2-3). Not for copies with shader ranges pending (their gaps are
    /// refreshed one by one).
    #[cfg(feature = "diagnostics")]
    fn whole_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static SAID: AtomicU64 = AtomicU64::new(0);
        if to - from < WHOLE_LONG || !*ON.get_or_init(|| crate::switch::on("VICTORY_WHOLE_CHECK")) {
            return;
        }
        let start = self.start as usize;
        let mut title = vec![0u8; 1 << 20];
        let (mut differing, mut checked, mut at) = (0u64, 0u64, from);
        while at < to {
            let n = title.len().min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: inside the copy's mapping (`update` cut the range).
                let held = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                differing += title[..n].chunks(4096).zip(held.chunks(4096)).filter(|(a, b)| a != b).count() as u64;
                checked += n as u64;
            }
            at += n;
        }
        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if said <= 32 || said.is_power_of_two() {
            tracing::info!(
                said,
                copy = self.id,
                title = format_args!("{from:#x}+{:#x}", to - from),
                checked_mb = checked >> 20,
                differing_pages = differing,
                shaders_declared = self.written.load(Ordering::Relaxed),
                on_the_card = self.card.is_some(),
                "a range of memory that is not watched, about to be copied whole (VICTORY_WHOLE_CHECK=1)"
            );
        }
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize, now: u64) {
        if refresh_check_on() {
            self.look_for_stale(from, to, now);
        }
    }

    /// The look of [`Shadow::refresh_check`] (the switch is the caller's); the blocks it found stale for the third time.
    fn look_for_stale(&self, from: usize, to: usize, now: u64) -> usize {
        let mut found = 0;
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, (u32, u64)>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            // A block whose guard is up, the journal at or below `now` for it and all its views, before and after the look: nothing
            // of the title's has written it since the asking (a store opens the guard first), so the copy must equal title memory
            // in every byte, and the first byte that differs is said at once (no streak of three, no sample of 256 bytes).
            if Self::guard_up(at, now) {
                let end = ((at / PAGE + 1) * PAGE).min(to);
                match self.first_difference(at, end, now) {
                    Some(differ) => {
                        found += 1;
                        STRICT[1].fetch_add(1, Ordering::Relaxed);
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{differ:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                asking = now,
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                detail = %self.stale_detail(at),
                                "a host copy of title memory is stale after its refresh, at the first byte that differs, with the guard of its block up and no asking since: the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1, whole block)"
                            );
                        }
                    }
                    None => {
                        STRICT[0].fetch_add(1, Ordering::Relaxed);
                    }
                }
                // The next 64 KiB block.
                at = (at / PAGE + 1) * PAGE;
                continue;
            }
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if differing_streak(map, at, copy == &title[..n], || Self::written_after(at, now), now) {
                    found += 1;
                    let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                    if said <= 64 || said.is_power_of_two() {
                        tracing::warn!(
                            said,
                            copy = self.id,
                            copy_start = format_args!("{start:#x}"),
                            copy_bytes = self.len,
                            address = format_args!("{at:#x}"),
                            refreshed = format_args!("{from:#x}..{to:#x}"),
                            asking = now,
                            on_the_card = self.card.is_some(),
                            window = self.window,
                            title_head = format_args!("{:02x?}", &title[..n.min(16)]),
                            copy_head = format_args!("{:02x?}", &copy[..n.min(16)]),
                            detail = %self.stale_detail(at),
                            "a host copy of title memory is stale after its refresh, three times in a row (under three askings), with no write of the title's noted after the asking:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                        );
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
        found
    }

    /// Whether the guard of the 64 KiB block at `at` is up (an asking noted it and guarded it again, `watch::block_published`) and
    /// the journal has no number above `now` for it or any other view of its page: no store of the title's
    /// reached the block since the asking `now`, through any view. The counterpart of [`Shadow::written_after`] for a block that
    /// can be said to be quiet; a block in memory the guards do not hold is never quiet by this.
    fn guard_up(at: usize, now: u64) -> bool {
        use crate::watch::{block_published, journal_written};
        let page = at / PAGE;
        // (A store through any view of the page opens the guard of all of them before it executes: the block's own bit says it.)
        block_published(page) && journal_written(page) <= now && crate::inplace::pages_of(page * PAGE).iter().all(|&view| journal_written(view / PAGE) <= now)
    }

    /// The address of the first byte of `[at, end)` (inside one block) where the copy differs from title memory, if the block's
    /// guard was up before the bytes were compared and is up after (so no store came between), else `None`; also `None` for bytes
    /// that cannot be read. Counted for the frame line.
    fn first_difference(&self, at: usize, end: usize, now: u64) -> Option<usize> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let n = end - at;
        // SAFETY: `[at, end)` lies inside the buffer (`update`), so these bytes are inside the copy's mapping.
        let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - self.start as usize).cast_const(), n) };
        let differ = TITLE.with(|title| {
            let mut title = title.borrow_mut();
            title.resize(n, 0);
            if !crate::host::read_into(at as *const u8, &mut title[..n]) {
                return None;
            }
            (copy != &title[..n]).then(|| at + copy.iter().zip(title.iter()).position(|(a, b)| a != b).unwrap_or(0))
        });
        match differ {
            // (Read after the bytes: a store that the bytes show has opened the guard.)
            Some(_) if !Self::guard_up(at, now) => None,
            other => other,
        }
    }

    /// Whether the title wrote the 64 KiB block at `at` (or a page that shows the same memory) after the asking `now` that a
    /// refresh was made under: what that refresh leaves to the next one ([`Shadow::refresh_check`]). Two signs, both read
    /// AFTER the title's bytes were (a store through a guarded view opens the guard of all the views of its page BEFORE it
    /// executes, so a store the bytes show has left one of them):
    /// - the guard of the view block (the copy's own address; a store through any other view of its page unpublishes it
    ///   too) is open or has something put in beside it: nothing has asked about it since (an asking notes and guards
    ///   again; the number of a store is the number of the asking that finds it);
    /// - the journal has a number above `now` for it: an asking found it since.
    ///
    /// A block that is neither (guard up, journal at or below `now`) was not written through any view the runtime knows.
    fn written_after(at: usize, now: u64) -> bool {
        use crate::watch::{block_published, journal_written};
        let page = at / PAGE;
        let views = crate::inplace::pages_of(page * PAGE);
        (!views.is_empty() && !block_published(page))
            || journal_written(page) > now
            || views.iter().any(|&view| journal_written(view / PAGE) > now)
    }

    /// For the log of a stale block ([`Shadow::refresh_check`]; STALE41): what each record says of the 64 KiB block at
    /// `at`: the asking the copy holds it by, the journal's last write and the ledger's note, whether its guard is up,
    /// the other views of its page with the same, and the last landing that told this copy it held the block (its
    /// numbers: the block's last write before, the landing's own, whether the copy was told, whether the kernel's bits
    /// were taken off).
    fn stale_detail(&self, at: usize) -> String {
        let page = at / PAGE;
        let base = self.start as usize / PAGE;
        let held = self.copied.lock().unwrap_or_else(|e| e.into_inner()).get(page.wrapping_sub(base)).copied();
        let mut text = format!(
            "block {page:#x}: the copy holds it by asking {held:?}, the journal says written by asking {}, the ledger holds {:?} (since {}), asking numbers reached {}, guard up {}, landed on in the last 2 frames {} and the last 60 {}; shown at {} other views",
            crate::watch::journal_written(page),
            self.ledger.noted(page),
            self.ledger.since(),
            crate::watch::asked_so_far(),
            crate::watch::block_published(page),
            crate::watch::landed_lately(page * PAGE, PAGE, 2),
            crate::watch::landed_lately(page * PAGE, PAGE, 60),
            crate::inplace::pages_of(page * PAGE).len(),
        );
        for other in crate::inplace::pages_of(page * PAGE) {
            text += &format!(
                "; view {other:#x}: written by asking {}, guard up {}",
                crate::watch::journal_written(other / PAGE),
                crate::watch::block_published(other / PAGE)
            );
        }
        match LAST_LANDED.lock().unwrap_or_else(|e| e.into_inner()).get(&page) {
            Some((copy, last)) => {
                text += &format!(
                    "; the last landing noted here: copy #{copy}, the block's write before it {}, its own number {}, told held {}, kernel bits taken off {}, the copy held it by {} then",
                    last.0, last.1, last.2, last.3, last.4
                )
            }
            None => text += "; no landing noted here",
        }
        text
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        mode: u8,
        scratch: Option<&mut crate::rpool1::Scratch>,
    ) -> usize {
        // (`VICTORY_RPOOL` scratch: the lists this builds are the thread's, kept; without it they are this call's own.)
        let lean = scratch.is_some();
        let mut own = crate::rpool1::Scratch::default();
        let crate::rpool1::Scratch { settles, again_at, runs, .. } = scratch.unwrap_or(&mut own);
        let base = self.start as usize / PAGE;
        // What is owed over the range is landed before the stamps are held, and looked at again once they are: the
        // pieces a landing keeps are guarded only while nobody holds them (`try_hold_for_keeping`), so a guard that
        // is not there now is not there while this thread reads title memory under them, where touching one would
        // land the piece from inside the lock.
        // (A few times only: a unit that another thread is landing and this one may not wait for stays owed.)
        let mut tries = 0u8;
        let mut copied = loop {
            let held = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            tries += 1;
            if tries > 3 || !crate::land::owed::owed_in(from, to - from) {
                break held;
            }
            drop(held);
            crate::land::owed::land_range(from, to - from);
        };
        // The pages the ledger holds in the range (the shadow check, `VICTORY_PAGE_REFRESH=1`), and the entries a page
        // taken removes (`settles`, with the copy's lock held).
        let held = if mode == 1 { crate::pagedrive::written(&self.ledger, from, to) } else { Vec::new() };
        let mut redundant = 0u64;
        let mut writes = written.iter().peekable();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        let mut run = None::<(usize, bool)>;
        // (Pages taken before and written since: in the order of their runs: `again_at`.)
        // (Shadow check: the pages the journal says to take again, but not for the notes made before the ledger existed.)
        let mut journal: Vec<usize> = Vec::new();
        let since = self.ledger.since();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let last = (to - 1) / PAGE;
        // What the dense index (`VICTORY_DIRTY_LANE`, shadow) says of this refresh, and, when it says nothing is to be
        // taken, what the journal says of it: the two must agree with what the walk finds (`crate::dirtylane`).
        let index = crate::dirtylane::entry(self.ledger.slot(), from, to);
        // (Only a write numbered at or below this refresh's asking counts: a note made since is queued for the ledgers and is
        // for the next submission, as the walk takes it.)
        let journal_says = index == Some(crate::dirtylane::Why::Skip)
            && crate::watch::journal_stale_pages(from, to, base, &copied, ranged, since, 64).iter().any(|&(_, written, _)| written <= now);
        // Pages taken, by cause ([`CAUSES`]).
        let mut cause = [0u64; 4];
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            let whole = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                if whole {
                    *at = now;
                    if mode > 0 && write != 0 {
                        settles.push((page, now));
                    }
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                    if mode == 1 && write > since {
                        journal.push(page);
                    }
                }
                cause[if !again {
                    0
                } else if crate::watch::landed_lately(page * PAGE, PAGE, 2) {
                    1
                } else {
                    2 + usize::from(!self.gpu_only.load(Ordering::Relaxed))
                }] += 1;
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else {
                if mode > 0 && write != 0 {
                    // Current: an entry of the ledger that is not newer than the copy goes. A page the range holds
                    // only in part is current in its own half and no more: `ranged` vouches for the bytes of
                    // `[from, to)`, not for the half that another range holds (rev2: the write there was lost), so it
                    // goes by the page's own stamp, as the copy branch above leaves it.
                    let bound = if whole { taken } else { *at };
                    settles.push((page, bound));
                    if held.binary_search_by_key(&page, |&(p, _)| p).is_ok_and(|i| held[i].1 <= bound) {
                        redundant += 1;
                    }
                }
                if let Some((first, known)) = run.take() {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                }
            }
        }
        if mode > 0 {
            if mode == 1 {
                crate::pagedrive::compare_refresh(&journal, &held, (from, to));
                crate::pagedrive::extra(redundant);
            }
            self.ledger.settle(settles.as_slice());
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        for (counted, n) in CAUSES.iter().zip(cause) {
            if n > 0 {
                counted.fetch_add(n, Ordering::Relaxed);
            }
        }
        if cause[1] > 0 {
            self.learn_landed();
        }
        // (With the scratch: a refresh that took no page it held before has no parts to ask the journal for, and `by_parts` of
        // none is the runs it was given: the journal's lock is not taken to say so.)
        let split;
        let runs: &[(usize, usize, bool)] = if lean && again_at.is_empty() {
            runs.as_slice()
        } else {
            split = by_parts(std::mem::take(runs), again_at.as_slice(), &crate::watch::parts_written(again_at.as_slice()));
            &split
        };
        if crate::refresh4::stats_on() {
            crate::refresh4::taken((start, end), (from, to), runs);
        }
        #[cfg(feature = "diagnostics")]
        let taking = std::time::Instant::now();
        let bytes = self.take_all(runs);
        #[cfg(feature = "diagnostics")]
        crate::rpool1::taking(taking.elapsed().as_nanos() as u64);
        crate::dirtylane::took(self.ledger.id(), self.ledger.slot(), (from, to), index, &cause, journal_says);
        // (A piece of a span cut for the threads, `VICTORY_REFRESH_PIECES`, leaves it to the note of its span: `cut`.)
        if crate::watch::light() && !cut::noted(from, to, now) {
            // All of the range is in the copy as of this asking.
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
            crate::dirtylane::publish_ranged(self.ledger.slot(), &ranged);
            if from <= start && to >= end {
                self.whole.fetch_max(now, Ordering::Release);
            }
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: &[(usize, usize, bool)]) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for &(from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for &(from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let _counted = crate::propcount::taking(self, from, to);
        let Some(card) = self.card.as_ref().filter(|_| self.keeps_stores()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let runs = if whole { vec![(0, n)] } else { dword_runs(at, held, title, 0) };
                for &(a, len) in &runs {
                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                    self.changed(at - start + a, at - start + a + len);
                }
                self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// [`Shadow::copy`] of a long range of a copy in a heap the title's CPU cannot write: only the 4 KiB blocks that
    /// differ from the CPU side are stored and noted for the card (`VICTORY_QUIET_COMPARE`, [`crate::echo`]).
    fn copy_differing(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        let held = self.data as usize;
        let parts = (to - from).div_ceil(crate::echo::PART);
        let found = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let sink = found.clone();
        wide_each(parts, move |i| {
            let (lo, hi) = (from + i * crate::echo::PART, (from + (i + 1) * crate::echo::PART).min(to));
            let mut runs = Vec::new();
            // SAFETY: inside the copy's mapping, which nothing else reads or writes there (no shader's range holds it
            // and the parts of a refresh lie apart).
            unsafe {
                crate::echo::take_differing(
                    &|address, buffer| crate::host::read_into(address as *const u8, buffer),
                    &|address, dst, n| crate::host::copy_mapped(dst, address as *const u8, n, false),
                    (held + (lo - start)) as *mut u8,
                    lo,
                    hi,
                    lo - start,
                    &mut runs,
                );
            }
            sink.lock().unwrap_or_else(|e| e.into_inner()).extend(runs);
        });
        let mut runs = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
        // (The parts finish in any order.)
        runs.sort_unstable();
        let runs = joined(runs);
        for &(a, b) in &runs {
            self.changed(a, b);
        }
        crate::echo::note(to - from, runs.iter().map(|r| r.1 - r.0).sum());
        self.card_changed_runs(runs.into_iter());
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else if to - from >= WHOLE_LONG && crate::toggled!("VICTORY_WIDE_WHOLE") {
            // A long range, on several threads: 21 MB of memory that is not
            // watched, copied whole twice a frame on one thread, were 11 ms
            // of a frame's 50 of refreshes (run P2-3).
            let (dst, src) = (at as usize, from);
            let parts = (to - from).div_ceil(WHOLE_PART);
            wide_each(parts, move |i| {
                let (lo, hi) = (i * WHOLE_PART, ((i + 1) * WHOLE_PART).min(to - from));
                crate::host::copy_mapped((dst + lo) as *mut u8, (src + lo) as *const u8, hi - lo, false);
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_copied(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Whether what shaders store in the copy and nobody declared stays: only the dwords the title changes go up
    /// ([`Shadow::keep_stores`], a window's copy, `VICTORY_SEND_CHANGED`). `crate::wide` narrows only these.
    pub(crate) fn keeps_stores(&self) -> bool {
        self.changes_only.load(Ordering::Relaxed) || send_changed()
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        self.card_noted(runs, None);
    }

    /// The CPU side's bytes at offsets `[from, to)` were just written by a copy of title memory: they go to the card's
    /// side before the next submission, and with `VICTORY_UPLOAD_DIRECT` they are also written into upload memory now,
    /// from the CPU side's bytes (still hot), for that submission to copy from ([`crate::host::direct`]).
    fn card_copied(&self, from: usize, to: usize) {
        use crate::host::direct;
        let n = to.saturating_sub(from);
        if self.card.is_some() && (direct::LEAST..=direct::MOST).contains(&n) && direct::on() {
            if let Some((chunk, at)) = direct::pool().alloc(n) {
                // SAFETY: `[from, to)` is inside the mapping of the CPU side and was written by this thread (the
                // parts of a refresh lie apart), and the segment was cut for this write alone.
                unsafe { chunk.write(at, self.data.add(from), n) };
                direct::STATS[0].fetch_add(n as u64, Ordering::Relaxed);
                direct::STATS[1].fetch_add(1, Ordering::Relaxed);
                self.card_noted(std::iter::once((from, to)), Some(direct::Rec { from, to, chunk, at }));
                return;
            }
        }
        self.card_changed(from, to);
    }

    /// Each of `runs` is noted as changed on the CPU side (and goes to the card's side before the next submission):
    /// what the records hold of them goes ([`crate::host::direct::clip`]), and `rec`, if any, is the record of the one
    /// range, which these bytes are.
    fn card_noted(&self, runs: impl Iterator<Item = (usize, usize)>, rec: Option<crate::host::direct::Rec>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        // (The records' lock is taken inside the dirty lock, and only if there is something to clip or to add.)
        let mut records = (rec.is_some() || card.direct_n.load(Ordering::Acquire) > 0)
            .then(|| card.direct.lock().unwrap_or_else(|e| e.into_inner()));
        for (from, to) in runs {
            if let Some(records) = records.as_mut() {
                crate::host::direct::clip(records, from, to);
            }
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        if let Some(records) = records.as_mut() {
            if let Some(rec) = rec
                && records.len() < crate::host::direct::RECORDS
            {
                records.push(rec);
            }
            card.direct_n.store(records.len() as u32, Ordering::Release);
        }
        drop(records);
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// The CPU side's bytes at `[from, to)` were written without being noted for the card (`placed_copy`): what the
    /// records hold of them is not theirs any more ([`crate::host::direct`]).
    fn card_unrecord(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        let _dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        if card.direct_n.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut records = card.direct.lock().unwrap_or_else(|e| e.into_inner());
        crate::host::direct::clip(&mut records, from, to);
        card.direct_n.store(records.len() as u32, Ordering::Release);
    }

    /// What a copy in the card's memory hands over to the submission that sends it up, if it was touched: its dirty ranges,
    /// joined and noted as sent with `sent_as` (with [`relay`]), and with them, under the same lock, the records of upload
    /// memory that lie in them ([`crate::host::direct`]).
    pub(crate) fn card_take(&self, sent_as: u64) -> (Vec<(usize, usize)>, Vec<crate::host::direct::Rec>) {
        let fetched = RELAY_FETCHED.load(Ordering::Acquire);
        self.card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = joined(std::mem::take(&mut *dirty));
                let records = std::mem::take(&mut *c.direct.lock().unwrap_or_else(|e| e.into_inner()));
                c.direct_n.store(0, Ordering::Release);
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                (ranges, records)
            })
            .unwrap_or_default()
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        // What is owed there is landed before the lock is taken alone.
        crate::land::owed::land_range(address, bytes.len());
        CAUSES[4].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        CAUSES[5].fetch_add(1, Ordering::Relaxed);
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
            self.card_unrecord(from, to);
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Whether a copy in the card's memory has its twin (the bytes from before), as
    /// `card_sides` says, without a hold on it (a COM count shared with the threads that use it).
    pub(crate) fn has_before(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.before.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: none(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                direct: Mutex::default(),
                direct_n: Default::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        // SAFETY: the caller's.
        unsafe { self.land_card_with(pieces, fetched_after, notes, false) }
    }

    /// [`Shadow::land_card`]; `patient`: the lock is waited for only a while
    /// ([`Shadow::merging_patient`]).
    ///
    /// # Safety
    /// [`Shadow::land_card`]'s.
    pub(crate) unsafe fn land_card_with(
        &self,
        pieces: &[(usize, usize, usize)],
        fetched_after: u64,
        notes: &mut crate::land::Notes,
        patient: bool,
    ) -> u64 {
        // SAFETY: the caller's.
        unsafe { self.land_card_skipping(pieces, fetched_after, &[], notes, patient) }
    }

    /// [`Shadow::land_card_with`], leaving out `extra` too (offsets of the copy: bytes title bytes hold that the pieces
    /// do not know of, noted when a piece was kept on the card, `crate::land::own`).
    ///
    /// What of the pieces another landing still owes is landed first, before the copy's lock is taken: the guard of
    /// such memory would fault on the first write otherwise, and tell the handler that a thread of the title touched it.
    ///
    /// # Safety
    /// [`Shadow::land_card`]'s.
    pub(crate) unsafe fn land_card_skipping(
        &self,
        pieces: &[(usize, usize, usize)],
        fetched_after: u64,
        extra: &[(usize, usize)],
        notes: &mut crate::land::Notes,
        patient: bool,
    ) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        for &(lo, hi, _) in pieces {
            if lo < hi {
                crate::land::owed::land_range(self.start as usize + lo, hi - lo);
            }
        }
        let waiting = std::time::Instant::now();
        let _merging = if patient { self.merging_patient() } else { Some(self.merging.read().unwrap_or_else(|e| e.into_inner())) };
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip.extend(extra.iter().copied().filter(|&(a, b)| a < to && b > from));
            skip
        };
        let mut put = 0;
        let ahead = crate::safecopy::ahead();
        for (k, &(lo, hi, now)) in pieces.iter().enumerate() {
            // The piece after this one, and the first one of the run, begin with their bytes on the way: the
            // merge is a stream of three (the card's bytes, the copy's, title memory), each cold at its start.
            if ahead {
                let head = |&(lo, hi, now): &(usize, usize, usize)| {
                    let n = hi.saturating_sub(lo);
                    crate::land::prefetch(now as *const u8, n);
                    crate::land::prefetch(self.data.wrapping_add(lo), n);
                    crate::land::prefetch((self.start as usize).wrapping_add(lo) as *const u8, n);
                };
                if k == 0 {
                    head(&pieces[0]);
                }
                if let Some(next) = pieces.get(k + 1) {
                    head(next);
                }
            }
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
                crate::propcount::landed(self, lo, hi, merged);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        let missing = notes.missing;
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        let put =
            unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) };
        // Merged all of it: the snapshot holds what the copy held when it was
        // read. A page that was not there is not (its blocks stay as they were).
        if keep_remark() && notes.missing == missing {
            self.remark(at, at + n);
        }
        put
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    ///
    /// `clean`: the block is of write-watched memory whose kernel bits were
    /// clear before the landing and are reset after it
    /// ([`crate::land::unwatch_on`]): nothing of the title's is unnoted there
    /// (as the bits say of view memory), whatever [`crate::watch::block_published`]
    /// says.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64, clean: bool) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && (clean || crate::watch::block_published(block));
        if refresh_check_on() {
            // (STALE41: what the landing decided, for the log of a stale block: [`Shadow::stale_detail`].)
            LAST_LANDED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(block, (self.id, (before, now, held, clean, *at)));
        }
        if held {
            *at = (*at).max(now);
            self.ledger.settle(&[(block, *at)]);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: buffer,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            direct: Mutex::default(),
            direct_n: Default::default(),
                touched: Default::default(),
                me: Default::default(),
            size: len as u64,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| (*b as u32 * 5 + round) % 3 != 0) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
    /// In a heap the title's CPU cannot write ([`Shadow::mark_gpu_only`]).
    gpu_only: bool,
    /// In a heap the title's CPU writes (upload) and shaders cannot (no unordered access): the card has nothing to
    /// add to the title's own bytes (`VICTORY_ZEROCOPY=2`, [`mark_cpu_written`]).
    cpu_written: bool,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: crate::lockstat::RwLock<BTreeMap<(u64, usize), Entry>> =
    crate::lockstat::RwLock::new(crate::lockstat::id::BUFFERS, BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// How often a window outside buffers ([`LOOSE`]) or a copy of a view's own bytes ([`EXACT`]) came or went. Bumped
/// under the map's lock, after the change.
static WINDOWS_CHANGED: AtomicU64 = AtomicU64::new(0);

/// What moved [`world`], per frame for the line: buffers registered, unregistered, taken out in place, copies made
/// (two kinds of ask), windows let go of, taken out in place, made, copies of a view's own bytes.
static WORLD_BY: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// A window or a copy of a view's own bytes came or went (`source` an index of [`WORLD_BY`]).
fn moved(source: usize) {
    WORLD_BY[source].fetch_add(1, Ordering::Relaxed);
    WINDOWS_CHANGED.fetch_add(1, Ordering::SeqCst);
}

/// [`buffers`], for the count of what moved [`world`].
fn buffers_for(source: usize) -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    WORLD_BY[source].fetch_add(1, Ordering::Relaxed);
    buffers()
}

/// For the frame line: how often and by what [`world`] moved per frame over `frames`.
pub(crate) fn world_line(frames: f64) {
    let c: Vec<f64> = WORLD_BY.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().sum::<f64>() == 0.0 {
        return;
    }
    tracing::info!(
        "what moved the state of the copies of title memory per frame ({:.2} in all): buffers registered {:.2}, unregistered {:.2}, taken out in place {:.2}, copies of buffers made {:.2} ({:.2} on a second ask), windows let go of {:.2}, windows taken out in place {:.2}, windows made {:.2}, copies of views' own bytes made or let go {:.2}, copies replaced by heat (VICTORY_HEAT) {:.2}",
        c.iter().sum::<f64>(),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        c[9]
    );
}

/// A number that grows whenever the copy a title address range is found on can be another one: a buffer came, went or
/// got its copy ([`BUFFERS`]), a window or a copy of a view's own bytes came or went. What was made from the answer
/// of [`find`] while it had a value is as good as then while it has it still
/// (`crate::descriptor::host` `VICTORY_VIEW_CACHE`). Read it before the ask it stamps.
pub(crate) fn world() -> u64 {
    #[cfg(test)]
    if let Some(pinned) = PINNED_WORLD.with(std::cell::Cell::get) {
        return pinned;
    }
    BUFFERS_CHANGED.load(Ordering::SeqCst) + WINDOWS_CHANGED.load(Ordering::SeqCst)
}

/// The changes of what asks about title memory are answered by, with the range of each (`crate::changes`).
static CHANGES: crate::changes::ChangeLog = crate::changes::ChangeLog::new();

/// Whether caches keep what they made while nothing changed in the address range it depends on, not while nothing changed
/// at all (`VICTORY_RANGE_VALID=1`; off by default).
fn range_valid() -> bool {
    #[cfg(test)]
    if TEST_RANGE_VALID.load(Ordering::Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_RANGE_VALID")
}

#[cfg(test)]
static TEST_RANGE_VALID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The top bit of a stamp: it was made by the log of changes (`VICTORY_RANGE_VALID=1`), not by the counts. The switch may
/// change while the title runs (`VICTORY_AB`): what was stamped one way is never said to hold by the other (the numbers
/// of the two are unrelated), it is made again.
const RANGE_STAMP: u64 = 1 << 63;

/// Whether `stamp` was made the way `range` says.
fn stamped_so(stamp: u64, range: bool) -> bool {
    (stamp & RANGE_STAMP != 0) == range
}

/// A change of what is answered for addresses `[lo, hi)` (buffers and windows that came or went, copies of a view's own
/// bytes): logged under the lock that makes it.
fn changed(lo: u64, hi: u64) {
    CHANGES.log(lo, hi);
}

/// What a cache stamps what it makes from the answers of [`find`] with: read before the ask.
pub(crate) fn stamp() -> u64 {
    if range_valid() { CHANGES.stamp() | RANGE_STAMP } else { world() }
}

/// Whether what was made from answers found on addresses `[lo, hi)` when [`stamp`] was `stamp` holds still: nothing
/// changed (with `VICTORY_RANGE_VALID=1`: nothing in that range).
pub(crate) fn still(stamp: u64, lo: u64, hi: u64) -> bool {
    let range = range_valid();
    stamped_so(stamp, range)
        && if range { !CHANGES.changed_since(stamp & !RANGE_STAMP, lo, hi) } else { world() == stamp }
}

#[cfg(test)]
thread_local! {
    /// What [`world`] says on this thread, for a test that must not see what tests on other threads change.
    static PINNED_WORLD: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// [`world`] is `world` on this thread from now on (`None`: it is the real one again).
#[cfg(test)]
pub(crate) fn pin_world_for_test(world: Option<u64>) {
    PINNED_WORLD.with(|p| p.set(world));
}

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// Whether a thread remembers more answers, and those of windows outside buffers too (`VICTORY_ASK_CACHE=1`; off by
/// default): the list threads ask 40,000 times a frame for the copies of a few thousand ranges, and the answer to most is
/// one lock and a search of a map away (6 to 10 % of their time).
fn ask_cache() -> bool {
    #[cfg(test)]
    if TEST_ASK_CACHE.load(Ordering::Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_ASK_CACHE")
}

#[cfg(test)]
static TEST_ASK_CACHE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many answers of [`BUFFERS`] a thread remembers.
fn found_most() -> usize {
    if ask_cache() { 8 * FOUND_MOST } else { FOUND_MOST }
}

thread_local! {
    /// The answers of [`loose`] for the windows it names by the ask alone.
    static LOOSE_FOUND: std::cell::RefCell<Option<crate::asked::Asked<Shadow>>> = const { std::cell::RefCell::new(None) };
}

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 40) as usize % found_most()
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.saturating_add(len.max(1));
    let (shadow, stamp) = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        if (*a, *n) != (address, len) || !found_still(*at, address, end) {
            return None;
        }
        shadow.upgrade().map(|s| (s, *at))
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    found_still(stamp, address, end).then_some(shadow)
}

/// What [`FOUND`] stamps its answers with: the count of changes of [`BUFFERS`], or with `VICTORY_RANGE_VALID=1` of the log.
fn found_stamp() -> u64 {
    if range_valid() { CHANGES.stamp() | RANGE_STAMP } else { BUFFERS_CHANGED.load(Ordering::SeqCst) }
}

/// Whether an answer of [`FOUND`] for the ask `[lo, hi)` stamped with `stamp` holds still.
fn found_still(stamp: u64, lo: u64, hi: u64) -> bool {
    let range = range_valid();
    stamped_so(stamp, range)
        && if range {
            !CHANGES.changed_since(stamp & !RANGE_STAMP, lo, hi)
        } else {
            BUFFERS_CHANGED.load(Ordering::SeqCst) == stamp
        }
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.len() != found_most() {
            f.clear();
            f.resize_with(found_most(), || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

/// Whether an ask that finds a copy made already is answered from a flat copy of the table of buffers, without its lock
/// (`VICTORY_BUFFER_SNAP`, on unless `=0`; the A/B flips it at any instant: both answers are the walk of the table's).
fn buffer_snap() -> bool {
    crate::ab::live_value!("VICTORY_BUFFER_SNAP", bool, crate::ab::unless_zero)
}

type BufferSnap = snap::Snap<Shadow>;

/// The snapshot all threads share until the table changes.
static SNAP_SHARED: Mutex<Option<Arc<BufferSnap>>> = Mutex::new(None);

thread_local! {
    /// The snapshot this thread looks at (a hold on the one in [`SNAP_SHARED`] when it was taken).
    static SNAP_MINE: std::cell::RefCell<Option<Arc<BufferSnap>>> = const { std::cell::RefCell::new(None) };
}

/// Whether the table of buffers is as it was at the count `stamp`.
fn snap_still(stamp: u64) -> bool {
    BUFFERS_CHANGED.load(Ordering::SeqCst) == stamp
}

/// The snapshot of the table as of now or later, made once for all threads.
fn snapshot_shared(now: u64) -> Arc<BufferSnap> {
    let mut shared = SNAP_SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = shared.as_ref()
        && s.stamp() >= now
    {
        return s.clone();
    }
    // (The count before the table is read: a change meanwhile leaves a snapshot that is said to be old.)
    let stamp = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let fresh = {
        let map = buffers_read();
        Arc::new(BufferSnap::build(stamp, map.iter().map(|(key, entry)| (key.0, entry.end))))
    };
    *shared = Some(fresh.clone());
    fresh
}

/// The copy of the buffer that holds `[address, end)`, if the snapshot knows it ([`lookup`]'s answer, as the walk of the
/// table gives it).
fn by_snapshot(address: u64, end: u64) -> Option<Arc<Shadow>> {
    let now = BUFFERS_CHANGED.load(Ordering::SeqCst);
    SNAP_MINE.with(|mine| {
        if let Some(s) = mine.borrow().as_ref()
            && s.stamp() == now
        {
            return s.answer(address, end, snap_still);
        }
        let fresh = snapshot_shared(now);
        let answer = fresh.answer(address, end, snap_still);
        *mine.borrow_mut() = Some(fresh);
        answer
    })
}

/// The table, held for reading, answered the ask with the copy of the buffer `[start, buffer_end)`: this thread's
/// snapshot keeps a hold on it if it is the snapshot of the table as it is.
fn snapshot_learns(address: u64, end: u64, start: u64, buffer_end: u64, copy: &Arc<Shadow>) {
    SNAP_MINE.with(|mine| {
        if let Some(s) = mine.borrow().as_ref()
            && snap_still(s.stamp())
        {
            s.resolve(address, end, start, buffer_end, copy);
        }
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64, gpu_only: bool) {
    let mut map = buffers_for(0);
    map.insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
            gpu_only,
            cpu_written: false,
        },
    );
    changed(start, start + len);
}

/// The buffer registered at (`start`, `resource`) lies in a heap the title's CPU writes and no shader can write
/// (an upload heap, no unordered access): the class `VICTORY_ZEROCOPY=2` gives to the title's own memory.
pub(crate) fn mark_cpu_written(resource: usize, start: u64) {
    if crate::inplace::zero_level() < 2 {
        return;
    }
    // (Before any copy is made: nothing asks before the resource is handed out.)
    let mut map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(&(start, resource)) {
        entry.cpu_written = true;
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers_for(1);
    if let Some(entry) = map.remove(&(start, resource)) {
        changed(start, entry.end);
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        for key in &keys {
            changed(key.0, key.0 + key.1);
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
        if !gone.is_empty() {
            moved(6);
        }
    }
    {
        // The cells of memory the title declares read-only to the GPU.
        let cells = zero::let_go(at, end);
        if !cells.is_empty() {
            moved(6);
            changed(at, end);
        }
        gone.extend(cells);
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers_for(2);
        for (key, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                changed(key.0, entry.end);
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans.extend(zero::spans());
    spans
}

/// For the 10-second line of `VICTORY_ZEROCOPY` (`crate::inplace`): what is being watched before a range is given to
/// the card.
pub(crate) fn zero_report() -> String {
    zero::report()
}

/// A send up of `ranges` (offsets in `shadow`'s bytes) is about to be made: `VICTORY_ZEROCOPY` counts the bytes that
/// go into ranges the title declares read-only to the GPU, to give to the card only those the title keeps writing.
pub(crate) fn zero_observe(shadow: &Shadow, ranges: &[(usize, usize)]) {
    if crate::inplace::zero_level() > 0 && !shadow.in_place() {
        zero::observe(shadow.start, ranges);
    }
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// What the copy of a title buffer is, in a few words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_copy(address: u64, len: u64) -> String {
    match peek(address, len) {
        None => "no copy".into(),
        Some(shadow) => format!(
            "copy card={} gpu_only={} quiet_landing_on={}",
            shadow.card.is_some(),
            shadow.gpu_only.load(Ordering::Acquire),
            crate::land::quiet::on()
        ),
    }
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let _time = crate::opcost::time(crate::opcost::Op::Lookup);
    // Memory the title declares read-only to the GPU: the title's own bytes, in place (`VICTORY_ZEROCOPY`), before
    // any copy (a copy of it is what is no longer made).
    if crate::inplace::zero_level() > 0
        && let Some(cell) = zero::serve(address, len)
    {
        return Some(cell);
    }
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    let snapped = buffer_snap();
    if snapped && let Some(shadow) = by_snapshot(address, end) {
        return Some(shadow);
    }
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((key, Entry { shadow: Some(shadow), end: reaches, .. })) => {
                if snapped {
                    // (The map is held: nothing changes while the snapshot of this count learns the copy.)
                    snapshot_learns(address, end, key.0, *reaches, shadow);
                }
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, found_stamp(), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    }
    let mut map = buffers_for(3);
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_some() {
        return entry.shadow.clone();
    }
    let (end_of, blen, gpu_only, cpu_written) = (entry.end, entry.end - key.0, entry.gpu_only, entry.cpu_written);
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = blen.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    if !big && let Some(placed) = crate::inplace::place_for(key.0, blen, false) {
        entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, blen, false)));
        return entry.shadow.clone();
    }
    // A buffer in a heap the title's CPU writes and no shader can write (`VICTORY_ZEROCOPY=2`): its own bytes, in
    // place, whatever its size (bigger ones are the card's copies today, filled up over the bus at every change).
    if (cpu_written && zero::wants_buffer(blen) || zero::listed(blen)) && let Some(placed) = crate::inplace::place_zero(key.0, blen, false) {
        entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, blen, false)));
        return entry.shadow.clone();
    }
    if !made_aside() {
        let shadow = make_copy(key.0, blen, size, gpu_only)?;
        entry.shadow = Some(shadow);
        return entry.shadow.clone();
    }
    // The copy's buffers are made with the map free (`made_aside`): the map is
    // taken for writing here, and a thread that holds it while the system makes
    // memory (a MakeResident of 3 to 5 ms with the card at its budget, twice a
    // buffer) keeps every ask of every thread, the title's own included, waiting.
    // Whoever asks for the same buffer meanwhile waits for it.
    let mut held = Some(map);
    let Some(_claim) = MAKING.claim(key, || drop(held.take())) else {
        return lookup(address, len, any);
    };
    drop(held);
    let made = make_copy(key.0, blen, size, gpu_only);
    let mut map = buffers_for(4);
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() && entry.end == end_of {
        entry.shadow = made;
    }
    // (A copy that lost its place, if the buffer was registered anew, is let go
    // here and takes its bytes out of the counts.)
    entry.shadow.clone()
}

/// Whether a title buffer's copy is made with the buffer map free
/// (`VICTORY_MAKE_ASIDE=0`: under its lock, as before).
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_MAKE_ASIDE=0`: read once for the buffer asked for. A
/// thread that makes the copy under the lock while another is making one aside makes a second copy of the same
/// bytes: the one that comes second finds the place taken and is let go of, as a copy that lost its place is.)
fn made_aside() -> bool {
    crate::ab::live_value!("VICTORY_MAKE_ASIDE", bool, crate::ab::unless_zero)
}

/// A list of title addresses in an environment variable (hex, comma apart): the buffers that hold
/// one are the ones it names.
struct BufferList {
    name: &'static str,
    at: std::sync::OnceLock<Vec<u64>>,
}

/// `VICTORY_BUFFER_PROBE` ([`Shadow::probe`]).
static BUFFER_PROBE: BufferList = BufferList { name: "VICTORY_BUFFER_PROBE", at: std::sync::OnceLock::new() };
/// `VICTORY_BUFFER_WHOLE`: the buffers that are taken whole from title memory at every refresh
/// (an experiment: what a copy that the watch and the notes keep from being brought up to date
/// would hold otherwise).
static BUFFER_WHOLE: BufferList = BufferList { name: "VICTORY_BUFFER_WHOLE", at: std::sync::OnceLock::new() };

fn buffer_listed(list: &BufferList, start: u64, len: u64) -> bool {
    let at = list.at.get_or_init(|| {
        std::env::var(list.name)
            .map(|v| v.split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect())
            .unwrap_or_default()
    });
    at.iter().any(|&a| a >= start && a < start + len)
}

/// Whether the list names exactly this buffer's first address (the others it lists only hold one).
fn buffer_starts_at(list: &BufferList, start: u64) -> bool {
    list.at.get().is_some_and(|at| at.contains(&start))
}

/// What a buffer probe sees ([`Shadow::probe`]): title memory against the copy's CPU side.
#[derive(Debug, PartialEq)]
struct ProbeLook {
    title_nonzero: usize,
    copy_nonzero: usize,
    /// The first dwords of each.
    title_first: Vec<u32>,
    copy_first: Vec<u32>,
    /// The first dwords that are not zero (dword number, value), few of them.
    title_at: Vec<(usize, u32)>,
    copy_at: Vec<(usize, u32)>,
    /// Pages of 4 KiB that differ, and where (offsets from the buffer's start) the first of them.
    pages_differ: usize,
    differ_at: Vec<usize>,
}

impl ProbeLook {
    /// How many places each list names.
    const SHOWN: usize = 8;

    fn of(title: &[u8], held: &[u8]) -> ProbeLook {
        let dwords = |b: &[u8]| {
            let all = || b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            let first: Vec<u32> = all().take(16).collect();
            let nonzero = all().filter(|&d| d != 0).count();
            let at: Vec<(usize, u32)> = all().enumerate().filter(|&(_, d)| d != 0).take(Self::SHOWN).collect();
            (nonzero, first, at)
        };
        let ((title_nonzero, title_first, title_at), (copy_nonzero, copy_first, copy_at)) = (dwords(title), dwords(held));
        let mut differ = title.chunks(4096).zip(held.chunks(4096)).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i * 4096);
        let differ_at: Vec<usize> = differ.by_ref().take(Self::SHOWN).collect();
        let pages_differ = differ_at.len() + differ.count();
        ProbeLook { title_nonzero, copy_nonzero, title_first, copy_first, title_at, copy_at, pages_differ, differ_at }
    }
}

/// The buffers whose copies are being made ([`made_aside`]).
static MAKING: Making = Making::new();

/// Who is making what: a buffer's copy is made by one thread at a time.
struct Making {
    keys: Mutex<Vec<(u64, usize)>>,
    done: std::sync::Condvar,
}

/// A buffer's claim on its copy's making, given back when it is dropped
/// however the making ended.
struct Claim<'a>(&'a Making, (u64, usize));

impl Making {
    const fn new() -> Making {
        Making { keys: Mutex::new(Vec::new()), done: std::sync::Condvar::new() }
    }

    /// The claim on `key`, if nobody is making it. If somebody is, `release`
    /// runs (what the maker might need is given up), this waits until the
    /// maker is done, and the answer is `None`: the copy is there to be found,
    /// or the asker makes it.
    fn claim(&self, key: (u64, usize), release: impl FnOnce()) -> Option<Claim<'_>> {
        let mut keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
        if keys.contains(&key) {
            release();
            while keys.contains(&key) {
                keys = self.done.wait(keys).unwrap_or_else(|e| e.into_inner());
            }
            return None;
        }
        keys.push(key);
        Some(Claim(self, key))
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0.keys.lock().unwrap_or_else(|e| e.into_inner()).retain(|k| *k != self.1);
        self.0.done.notify_all();
    }
}

/// A copy of a buffer in a heap the title's CPU cannot write, with a copy on
/// the card, is one whose whole refreshes are skipped until a write is
/// announced ([`Shadow::mark_gpu_only`]).
fn keep_quiet(shadow: &Shadow, gpu_only: bool) {
    if gpu_only && shadow.card.is_some() {
        shadow.mark_gpu_only();
    }
}

/// The copy of the title buffer at `start` (`len` bytes, `size` of them
/// rounded up to 64 KiB in the PC's memory), in the PC's memory and, when
/// [`card_for`] gives one, in the card's.
fn make_copy(start: u64, len: u64, size: u64, gpu_only: bool) -> Option<Arc<Shadow>> {
    let (buffer, data) = host()?.shared_buffer(size)?;
    crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", start));
    // A big one, with `cards`: shaders get a buffer in the card's own
    // memory, and the one just made is the CPU's side.
    let (buffer, card) = match card_for(size) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", start));
            // (A count a second: ~700 lines a process otherwise, FIRSTBIND1; `VICTORY_LOG_EACH=1` for a line each.)
            static ON_CARD: crate::eventlog::Tally =
                crate::eventlog::Tally::new("buffers' host copies put in the card's memory since the last of these lines");
            if crate::eventlog::each() {
                tracing::info!(
                    start = format_args!("{:#x}", start),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
            } else {
                tracing::debug!(
                    start = format_args!("{:#x}", start),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                ON_CARD.count();
            }
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                direct: Mutex::default(),
                direct_n: Default::default(),
                touched: Default::default(),
                me: Default::default(),
                size,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", start),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", start),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.card = card;
    keep_quiet(&shadow, gpu_only);
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded_note(&shadow);
    }
    Some(shadow)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        // (`VICTORY_RAM_LEAN=2` asks for 1 MiB where nothing else is said.)
        grid(kb.or_else(crate::lean::window_kb))
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_WINDOW_TAILS") {
        Some(v) => v == "1",
        None => crate::lean::window_tails(),
    })
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    by_address_in(start, len, Placement::Auto).map(|(shadow, _)| shadow)
}

/// Where a copy by address's card side is to be made ([`by_address_in`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Placement {
    /// On the card while it has room and the layer's own share is not used up, else in the PC's memory.
    Auto,
    /// On the card whatever the budget says (the caller keeps its own: `crate::bvhres`); in the PC's
    /// memory only if the card cannot make it.
    Card,
    /// In the PC's memory, read over the bus: the cold tier.
    Host,
}

/// [`by_address`] with a placement, and whether the card side came out in the card's own memory.
pub(crate) fn by_address_in(start: u64, len: u64, placement: Placement) -> Option<(Arc<Shadow>, bool)> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    // `VICTORY_MEMORY_CARD_OVER=1`: the card's budget is not asked (the
    // layer keeps below it so that the system does not move its resources
    // about; a card that is over it already, as the title's own copies can
    // leave an 8 GiB one, then has every copy by address in the PC's memory,
    // read over the bus with every step of every ray).
    static OVER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let over = *OVER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_CARD_OVER").is_some_and(|v| v == "1"));
    let video = host.video_memory();
    let room = match placement {
        Placement::Card => true,
        Placement::Host => false,
        Placement::Auto => over || video.is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97),
    };
    let (staging, data) = host.shared_buffer(len)?;
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len)
    } else {
        None
    };
    let in_card = on_card.is_some();
    if on_card.is_none() && placement != Placement::Host {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                len,
                room,
                on_card_mb = USED.load(Ordering::Relaxed) >> 20,
                most_mb = most >> 20,
                budget_used_mb = ?video.map(|[budget, used, ..]| (budget >> 20, used >> 20)),
                "title memory by address: a copy is in the PC's memory, not on the card: the shaders read it over the bus (`VICTORY_MEMORY_CARD_OVER=1` leaves out the card's budget, `VICTORY_MEMORY_CARD_MB` the most)"
            );
        }
    }
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        direct: Mutex::default(),
        direct_n: Default::default(),
        touched: Default::default(),
                me: Default::default(),
        size: len,
    });
    let shadow = Arc::new(shadow);
    carded_note(&shadow);
    Some((shadow, in_card))
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: crate::lockstat::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> =
    crate::lockstat::RwLock::new(crate::lockstat::id::LOOSE, BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let _time = crate::opcost::time(crate::opcost::Op::Loose);
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !(any && fine() && !unsized_ask) {
        // (The number is read before the lock: see `crate::asked`.)
        let stamp = stamp();
        let asked = ask_cache();
        let (lo, hi) = (named.0, named.0.saturating_add(named.1));
        if asked
            && let Some(shadow) =
                LOOSE_FOUND.with(|f| f.borrow().as_ref().and_then(|f| f.get(named.0, named.1, |st| still(st, lo, hi))))
        {
            note(&shadow);
            return Some(shadow);
        }
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&named) {
            note(shadow);
            if asked {
                LOOSE_FOUND.with(|f| {
                    f.borrow_mut()
                        .get_or_insert_with(|| crate::asked::Asked::new(4096))
                        .put(named.0, named.1, stamp, shadow)
                });
            }
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        moved(7);
        changed(start, start + len);
        return Some(shadow);
    }
    // Made with the table's lock held, or (`VICTORY_LOCK_ASIDE=1`) with it let go: the card's memory is made here, a
    // millisecond or more with the card at its budget, and every thread that asks for any window waited for it.
    if crate::claims::aside() {
        let mut held = Some(map);
        let Some(_claim) = LOOSE_MAKING.claim((start, len), || drop(held.take())) else {
            // (The maker is done: the window is there to be found.)
            return loose(address, end, unsized_ask, any);
        };
        drop(held);
        let made = make_loose(start, len);
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&(start, len)) {
            // (Put there by the other way of making one while this was made: the one made here is let go.)
            note(shadow);
            return Some(shadow.clone());
        }
        let shadow = made?;
        note(&shadow);
        map.insert((start, len), shadow.clone());
        moved(7);
        changed(start, start + len);
        return Some(shadow);
    }
    let shadow = make_loose(start, len)?;
    note(&shadow);
    map.insert((start, len), shadow.clone());
    moved(7);
    changed(start, start + len);
    Some(shadow)
}

/// The windows being made ([`loose`], `VICTORY_LOCK_ASIDE`).
static LOOSE_MAKING: crate::claims::Claims = crate::claims::Claims::new();

/// A window `[start, start + len)` of title memory outside buffers, made but not put in [`LOOSE`].
fn make_loose(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some(Arc::new(shadow));
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                direct: Mutex::default(),
                direct_n: Default::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded_note(&shadow);
    }
    Some(shadow)
}

/// The askings so far, and the copies of single buffer views' own bytes ([`exact`]), by (start, bytes), each with the
/// asking that last took it.
type ExactState = (u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>);

/// [`ExactState`], locked.
static EXACT: crate::lockstat::Mutex<ExactState> =
    crate::lockstat::Mutex::new(crate::lockstat::id::EXACT, (0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    if crate::claims::aside() {
        // The copy is made with the table free (`VICTORY_LOCK_ASIDE`): the one table every recording thread asks
        // through for a view off its buffer's elements stood for a whole resident-and-mapped (a MakeResident of
        // 3 to 5 ms with the card at its budget, a hundred with it past) of every other thread's copy.
        return crate::claims::find_or_make(
            &EXACT_MAKING,
            (address, len),
            || EXACT.lock().unwrap_or_else(|e| e.into_inner()),
            |state: &mut ExactState| {
                let (tick, map) = state;
                *tick += 1;
                let now = *tick;
                let (shadow, used) = map.get_mut(&(address, len))?;
                *used = now;
                shadow.used.store(crate::host::moment(), Ordering::Relaxed);
                Some(shadow.clone())
            },
            || exact_made(address, len),
            |state: &mut ExactState, shadow| {
                let (tick, map) = state;
                exact_put(map, address, len, shadow, *tick)
            },
        );
    }
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    exact_evict(map, now);
    let shadow = exact_made(address, len)?;
    Some(exact_insert(map, address, len, shadow, now))
}

/// The copies of views' own bytes being made ([`exact`], `VICTORY_LOCK_ASIDE`).
static EXACT_MAKING: crate::claims::Claims = crate::claims::Claims::new();

/// The buffer and the copy of the bytes `[address, address + len)` ([`exact`]): the slow part, with its own wait.
fn exact_made(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Arc::new(Shadow::new(buffer, data, gpu, address, len)))
}

/// Copies kept before the idle ones are looked for, and the askings an idle one stays for ([`exact`]).
const EXACT_MANY: usize = 256;
const EXACT_LATELY: u64 = 512;

/// Of the copies of [`exact`], the ones held by the map alone (no list), whose buffer is shown by no slot, and not asked
/// for lately are let go once there are many.
fn exact_evict(map: &mut BTreeMap<(u64, u64), (Arc<Shadow>, u64)>, now: u64) {
    if map.len() >= EXACT_MANY {
        let before = map.len();
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + EXACT_LATELY > now
        });
        if map.len() != before {
            moved(8);
            // (Which went is not looked at: all views' own copies are of memory in no buffer or window.)
            changed(0, u64::MAX);
        }
    }
}

/// `shadow` is the copy of `[address, address + len)`, put in the map of [`exact`] and counted.
fn exact_insert(
    map: &mut BTreeMap<(u64, u64), (Arc<Shadow>, u64)>,
    address: u64,
    len: u64,
    shadow: Arc<Shadow>,
    now: u64,
) -> Arc<Shadow> {
    map.insert((address, len), (shadow.clone(), now));
    moved(8);
    changed(address, address.saturating_add(len));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    shadow
}

/// [`exact_evict`] and [`exact_insert`], for a copy made with the map free.
fn exact_put(
    map: &mut BTreeMap<(u64, u64), (Arc<Shadow>, u64)>,
    address: u64,
    len: u64,
    shadow: Arc<Shadow>,
    now: u64,
) -> Arc<Shadow> {
    exact_evict(map, now);
    exact_insert(map, address, len, shadow, now)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        BIG_COPY, WINDOW, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of, within_cap_at,
    };

    /// Copies fill the limit first come, first served, but a big one still fits in the margin
    /// half the limit again gives, and nothing wraps at the extremes.
    #[test]
    fn big_copies_fit_past_the_limit_small_ones_do_not() {
        const MIB: u64 = 1 << 20;
        let most = 512 * MIB;
        assert!(within_cap_at(500 * MIB, 12 * MIB, most, BIG_COPY));
        assert!(!within_cap_at(500 * MIB, 13 * MIB, most, BIG_COPY));
        assert!(!within_cap_at(512 * MIB, 64 << 10, most, BIG_COPY));
        // A big copy: up to 768 MiB in all.
        assert!(within_cap_at(515 * MIB, 21 * MIB, most, BIG_COPY));
        assert!(within_cap_at(747 * MIB, 21 * MIB, most, BIG_COPY));
        assert!(!within_cap_at(748 * MIB, 21 * MIB, most, BIG_COPY));
        // Just under big: no margin.
        assert!(!within_cap_at(515 * MIB, 16 * MIB - 1, most, BIG_COPY));
        assert!(within_cap_at(0, u64::MAX, u64::MAX, BIG_COPY));
    }

    #[test]
    fn a_big_copy_goes_up_to_the_whole_budget_and_has_room_kept() {
        use super::{BIG_RESERVE, big_reserve_at, copy_line_at};
        const MIB: u64 = 1 << 20;
        // Run V4d: 6,157 MB in use of 6,346, a copy of 20,608 KiB.
        let (budget, used, size) = (6346 * MIB, 6157 * MIB, 20608 << 10);
        let fits = |line: u64| used + size <= budget / 100 * line;
        assert!(!fits(copy_line_at(size, true, false, BIG_COPY)));
        assert!(fits(copy_line_at(size, true, true, BIG_COPY)));
        // The small ones keep their line, and without room kept all do.
        assert_eq!(copy_line_at(64 << 10, true, true, BIG_COPY), 97);
        assert_eq!(copy_line_at(BIG_COPY - 1, true, true, BIG_COPY), 97);
        assert_eq!(copy_line_at(BIG_COPY, true, true, BIG_COPY), 100);
        assert_eq!(copy_line_at(BIG_COPY, false, true, BIG_COPY), 80);
        // Room kept until a big copy is made or turned down.
        // GPU1: the threshold moves down to 1 MiB, never above 16 MiB, never under 64 KiB.
        use super::big_copy_from;
        // On by default at 1 MiB; 0 is the old threshold.
        assert_eq!(big_copy_from(None), MIB);
        assert_eq!(big_copy_from(Some("0")), BIG_COPY);
        assert_eq!(big_copy_from(Some("1024")), MIB);
        assert_eq!(big_copy_from(Some("1")), 64 << 10);
        assert_eq!(big_copy_from(Some("999999")), BIG_COPY);
        assert_eq!(big_copy_from(Some("x")), MIB);
        use super::window_line_from;
        assert_eq!(window_line_from(None), 80);
        assert_eq!(window_line_from(Some("100")), 100);
        assert_eq!(window_line_from(Some("250")), 100);
        assert_eq!(window_line_from(Some("10")), 50);
        assert_eq!(big_reserve_at(0, 0, BIG_COPY), BIG_RESERVE);
        assert_eq!(big_reserve_at(21 * MIB, 0, BIG_COPY), BIG_RESERVE - 21 * MIB);
        assert_eq!(big_reserve_at(40 * MIB, 40 * MIB, BIG_COPY), 0);
    }

    /// The default (V8, 8 GB card: 125.6 to 96.8 ms a frame): from 1 MiB on a
    /// copy has the big copies' margin, line and a reserve of three times 64 MB.
    #[test]
    fn copies_of_one_mib_and_more_are_big_by_default() {
        use super::{BIG_RESERVE, MEDIUM_COPY, big_reserve_at, copy_line_at};
        const MIB: u64 = 1 << 20;
        let most = 512 * MIB;
        // A buffer of 2,752 KiB after the small ones filled the cap: in the margin.
        assert!(within_cap_at(556 * MIB, 2752 << 10, most, MEDIUM_COPY));
        assert!(!within_cap_at(556 * MIB, 2752 << 10, most, BIG_COPY));
        // Not one of 960 KiB, nor a small one.
        assert!(!within_cap_at(556 * MIB, 960 << 10, most, MEDIUM_COPY));
        // Up to 768 MiB in all.
        assert!(!within_cap_at(767 * MIB, 2 * MIB, most, MEDIUM_COPY));
        assert_eq!(copy_line_at(MIB, true, true, MEDIUM_COPY), 100);
        assert_eq!(copy_line_at(MIB - 1, true, true, MEDIUM_COPY), 97);
        assert_eq!(big_reserve_at(0, 0, MEDIUM_COPY), 3 * BIG_RESERVE);
        assert_eq!(big_reserve_at(100 * MIB, 0, MEDIUM_COPY), 92 * MIB);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod settled_tests {
    use super::Settled;

    #[test]
    fn a_range_is_known_while_nothing_touches_it() {
        let s = Settled::default();
        assert!(!s.holds(10, 20, s.epoch(), |_| true), "nothing noted yet");
        s.note(0, 100, 7, s.epoch());
        // The note's own tick is what the look is held against.
        assert!(s.holds(10, 20, s.epoch(), |tick| tick == 7));
        assert!(s.holds(0, 100, s.epoch(), |_| true));
        // Touched since (the caller's answer), or not inside the note.
        assert!(!s.holds(10, 20, s.epoch(), |_| false));
        assert!(!s.holds(90, 101, s.epoch(), |_| true));
        assert!(!s.holds(0, 100, s.epoch() + 1, |_| true));
    }

    #[test]
    fn shaders_on_the_copy_void_every_note() {
        let s = Settled::default();
        s.note(0, 100, 7, s.epoch());
        s.note(200, 300, 8, s.epoch());
        s.void();
        assert!(!s.holds(10, 20, s.epoch(), |_| true));
        assert!(!s.holds(210, 220, s.epoch(), |_| true));
        // A look begun before it (its epoch is the old one) is no note after it.
        s.note(0, 100, 9, s.epoch() - 1);
        assert!(!s.holds(10, 20, s.epoch(), |_| true));
        s.note(0, 100, 10, s.epoch());
        assert!(s.holds(10, 20, s.epoch(), |_| true));
    }

    /// With room for more, none of them goes until the room is used, then the
    /// oldest.
    #[test]
    fn more_ranges_are_kept_when_there_is_room() {
        let s = Settled::default();
        let e = s.epoch();
        for i in 0..4 {
            s.note_keeping(i * 100, i * 100 + 10, 5 + i as u64, e, 4);
        }
        for i in 0..4 {
            assert!(s.holds(i * 100, i * 100 + 10, e, |_| true), "{i}");
        }
        s.note_keeping(900, 910, 20, e, 4);
        assert!(!s.holds(0, 10, e, |_| true), "the oldest went");
        assert!(s.holds(100, 110, e, |_| true) && s.holds(900, 910, e, |_| true));
    }

    /// A declaration over one range voids the notes that overlap it, and not
    /// the others; a look begun before it is no note after it.
    #[test]
    fn shaders_on_a_range_void_only_the_notes_that_overlap_it() {
        let s = Settled::default();
        let e = s.epoch();
        s.note_keeping(0, 100, 1, e, 8);
        s.note_keeping(100, 200, 2, e, 8);
        s.note_keeping(250, 300, 3, e, 8);
        s.void_range(150, 180);
        let e = s.epoch();
        assert!(s.holds(10, 20, e, |_| true), "before it, kept");
        assert!(!s.holds(110, 120, e, |_| true), "overlapped, void");
        assert!(s.holds(260, 270, e, |_| true), "after it, kept");
        // The edges touch, and do not overlap.
        s.void_range(200, 250);
        assert!(s.holds(260, 270, s.epoch(), |_| true) && s.holds(10, 20, s.epoch(), |_| true));
        // A look that read the epoch before the declaration, noted after it.
        s.note_keeping(120, 140, 9, s.epoch() - 1, 8);
        assert!(!s.holds(120, 140, s.epoch(), |_| true));
    }

    #[test]
    fn two_ranges_are_kept_and_the_older_goes_first() {
        let s = Settled::default();
        let e = s.epoch();
        s.note(0, 10, 5, e);
        s.note(20, 30, 6, e);
        s.note(40, 50, 7, e);
        assert!(!s.holds(0, 10, e, |_| true), "the oldest was replaced");
        assert!(s.holds(20, 30, e, |_| true));
        assert!(s.holds(40, 50, e, |_| true));
        // The same range is renewed in place, and a look from before the
        // newest does not take its place.
        s.note(20, 30, 9, e);
        s.note(20, 30, 8, e);
        assert!(s.holds(20, 30, e, |tick| tick == 9));
        assert!(s.holds(40, 50, e, |_| true));
    }
}

#[cfg(test)]
mod quiet_tests {
    use super::{BufferList, Shadow, buffer_listed};

    const LEN: usize = 5 << 20;
    const WINDOW: usize = 256 << 10;

    #[test]
    fn a_buffer_no_cpu_writes_is_taken_whole_once_and_then_as_it_is_told() {
        let mut title: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
        let mut held = vec![0u8; LEN];
        let start = title.as_ptr() as usize;
        let shadow = Shadow::unbacked(start as u64, held.as_mut_ptr(), LEN as u64, true);
        shadow.mark_gpu_only();
        // The first refresh takes it whole.
        assert_eq!(shadow.update(start, LEN), LEN);
        assert_eq!(held, title);
        // A change nobody told of, outside the window looked at, is not
        // seen: the refresh is left out and the copy is as it was.
        title[3 << 20] ^= 0xff;
        assert_eq!(shadow.update(start, LEN), 0);
        assert_ne!(held[3 << 20], title[3 << 20]);
        // Told (as the runtime, a file read, a copy of ours or an unmapping
        // does), it is taken whole again.
        crate::watch::writing(start + (3 << 20), 8);
        assert_eq!(shadow.update(start, LEN), LEN);
        assert_eq!(held, title);
        // Left out again; and a change in the next window looked at is found
        // by the compare, though nobody told, and the range is taken whole.
        title[WINDOW + 100] ^= 0xff;
        assert_eq!(shadow.update(start, LEN), LEN);
        assert_eq!(held, title);
        assert_eq!(shadow.update(start, LEN), 0);
    }

    #[test]
    fn a_buffer_the_titles_cpu_may_write_is_taken_whole_every_time() {
        let mut title: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8).collect();
        let mut held = vec![0u8; LEN];
        let start = title.as_ptr() as usize;
        let shadow = Shadow::unbacked(start as u64, held.as_mut_ptr(), LEN as u64, true);
        assert_eq!(shadow.update(start, LEN), LEN);
        title[3 << 20] ^= 0xff;
        assert_eq!(shadow.update(start, LEN), LEN);
        assert_eq!(held, title);
    }

    #[test]
    fn a_buffer_list_names_the_buffers_that_hold_one_of_its_addresses() {
        let list = BufferList { name: "VICTORY_NO_SUCH_LIST", at: std::sync::OnceLock::from(vec![0x1_0000, 0x9957a2f00]) };
        assert!(buffer_listed(&list, 0x9957a2f00, 1_434_624));
        assert!(buffer_listed(&list, 0x9957a0000, 0x10000 * 40));
        assert!(!buffer_listed(&list, 0x9957a2f01, 1_434_624));
        assert!(!buffer_listed(&list, 0x2_0000, 0x1000));
        let none = BufferList { name: "VICTORY_NO_SUCH_LIST", at: std::sync::OnceLock::new() };
        assert!(!buffer_listed(&none, 0x1_0000, 0x1000));
    }

    /// Two buffers that overlap each hold the listed address, and each prints its own line (the
    /// probe of one address showed two "phases": a 1.4 MB table and the 4 MiB buffer around its
    /// start); only one starts at it.
    #[test]
    fn a_listed_address_in_two_overlapping_buffers_is_told_apart_by_where_each_starts() {
        let list = BufferList { name: "VICTORY_NO_SUCH_LIST", at: std::sync::OnceLock::from(vec![0x9957a2f00]) };
        assert!(buffer_listed(&list, 0x9957a2f00, 1_434_624));
        assert!(buffer_listed(&list, 0x995400000, 4 << 20));
        assert!(!super::buffer_starts_at(&list, 0x995400000));
        assert!(super::buffer_starts_at(&list, 0x9957a2f00));
    }

    /// The probe names the pages that differ and the dwords that are not zero, and counts the
    /// pages it does not name.
    #[test]
    fn the_probe_names_where_title_memory_and_the_copy_differ() {
        let mut title = vec![0u8; 20 * 4096];
        title[..4].copy_from_slice(&89663u32.to_le_bytes());
        let end = title.len();
        title[end - 8..end - 4].copy_from_slice(&89663u32.to_le_bytes());
        let mut held = title.clone();
        let same = super::ProbeLook::of(&title, &held);
        assert_eq!((same.title_nonzero, same.copy_nonzero, same.pages_differ), (2, 2, 0));
        assert_eq!(same.title_at, vec![(0, 89663), (20 * 1024 - 2, 89663)]);
        assert!(same.differ_at.is_empty());
        // Pages 0, 3 and every even page from 10 on differ (named, up to eight; the rest are counted).
        held[3 * 4096 + 12] = 1;
        for page in (10..20).step_by(2) {
            held[page * 4096] = 7;
        }
        held[1..4].fill(0);
        let look = super::ProbeLook::of(&title, &held);
        assert_eq!(look.pages_differ, 1 + 1 + 5, "pages 0, 3, 10, 12, 14, 16, 18");
        assert_eq!(look.differ_at, vec![0, 3 * 4096, 10 * 4096, 12 * 4096, 14 * 4096, 16 * 4096, 18 * 4096]);
        assert_eq!(look.copy_nonzero, 2 + 1 + 5);
    }

    /// What `make_copy` does with a buffer `register` said is in a heap the
    /// title's CPU cannot write (kept apart from the making of the copy, which
    /// moved out of the map's lock): the copy skips its whole refreshes.
    #[test]
    fn a_copy_made_for_a_gpu_only_buffer_skips_its_refreshes() {
        let mut title: Vec<u8> = (0..LEN).map(|i| (i % 239) as u8).collect();
        let mut held = vec![0u8; LEN];
        let start = title.as_ptr() as usize;
        let quiet = Shadow::unbacked(start as u64, held.as_mut_ptr(), LEN as u64, true);
        super::keep_quiet(&quiet, true);
        assert_eq!(quiet.update(start, LEN), LEN);
        title[3 << 20] ^= 0xff;
        assert_eq!(quiet.update(start, LEN), 0, "left out: the skip path is reached");
        // Not marked, or without a copy on the card: never skipped.
        let mut held2 = vec![0u8; LEN];
        let open = Shadow::unbacked(start as u64, held2.as_mut_ptr(), LEN as u64, true);
        super::keep_quiet(&open, false);
        assert_eq!(open.update(start, LEN), LEN);
        title[1 << 20] ^= 1;
        assert_eq!(open.update(start, LEN), LEN);
        let mut held3 = vec![0u8; LEN];
        let bare = Shadow::unbacked(start as u64, held3.as_mut_ptr(), LEN as u64, false);
        super::keep_quiet(&bare, true);
        assert_eq!(bare.update(start, LEN), LEN);
        title[1 << 20] ^= 1;
        assert_eq!(bare.update(start, LEN), LEN);
    }

    /// A whole copy that takes only what differs (`VICTORY_QUIET_COMPARE`): the copy ends up holding title memory,
    /// and only the blocks that changed since the last are noted for the card.
    #[test]
    fn a_whole_copy_by_comparing_notes_only_the_blocks_that_differ() {
        let mut title: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8 | 1).collect();
        let mut held = vec![0u8; LEN];
        let start = title.as_ptr() as usize;
        let copy = Shadow::unbacked(start as u64, held.as_mut_ptr(), LEN as u64, true);
        assert_eq!(copy.copy_differing(start, start + LEN), LEN);
        assert_eq!(held, title);
        assert_eq!(copy.take_dirty(), vec![(0, LEN)], "the first time all of it differs");
        // The same title memory: nothing goes up.
        assert_eq!(copy.copy_differing(start, start + LEN), LEN);
        assert!(copy.take_dirty().is_empty());
        title[5 * 4096 + 7] ^= 1;
        title[(3 << 20) + 100] ^= 1;
        title[LEN - 1] ^= 1;
        copy.copy_differing(start, start + LEN);
        assert_eq!(held, title);
        assert_eq!(copy.take_dirty(), vec![(5 * 4096, 6 * 4096), (3 << 20, (3 << 20) + 4096), (LEN - 4096, LEN)]);
    }
}

#[cfg(test)]
mod making_tests {
    use super::Making;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn a_buffer_is_made_by_one_thread_and_the_others_wait_for_it() {
        let making = Arc::new(Making::new());
        let claim = making.claim((1, 1), || unreachable!("nobody is making it")).expect("free");
        let released = Arc::new(AtomicUsize::new(0));
        let waiter = {
            let (making, released) = (making.clone(), released.clone());
            std::thread::spawn(move || {
                let began = Instant::now();
                let got = making.claim((1, 1), || {
                    released.fetch_add(1, Ordering::SeqCst);
                });
                (got.is_none(), began.elapsed())
            })
        };
        // The waiter has let go of what it held, and still waits.
        let until = Instant::now() + Duration::from_secs(5);
        while released.load(Ordering::SeqCst) == 0 && Instant::now() < until {
            std::thread::yield_now();
        }
        assert_eq!(released.load(Ordering::SeqCst), 1);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!waiter.is_finished(), "waits while the copy is being made");
        drop(claim);
        let (none, waited) = waiter.join().unwrap();
        assert!(none, "an asker that waited does not make it again");
        assert!(waited >= Duration::from_millis(50));
        // Done: the next asker may make it (a copy that failed is tried again).
        assert!(making.claim((1, 1), || unreachable!()).is_some());
    }

    #[test]
    fn other_buffers_are_made_at_the_same_time() {
        let making = Making::new();
        let a = making.claim((1, 1), || unreachable!()).expect("a");
        // Same address, another resource; another address.
        let b = making.claim((1, 2), || unreachable!()).expect("b");
        let c = making.claim((2, 1), || unreachable!()).expect("c");
        drop(b);
        // A claim that ends any way (a failed making drops it too) frees the key.
        assert!(making.claim((1, 2), || unreachable!()).is_some());
        drop((a, c));
        assert!(making.keys.lock().unwrap().is_empty());
    }

    #[test]
    fn many_askers_of_the_same_buffer_make_it_once() {
        let making = Arc::new(Making::new());
        let made = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (making, made, done) = (making.clone(), made.clone(), done.clone());
                std::thread::spawn(move || {
                    // As `lookup` does: the one that claims makes, the others ask again
                    // and find it.
                    loop {
                        if done.load(Ordering::SeqCst) == 1 {
                            return;
                        }
                        if let Some(claim) = making.claim((7, 7), || {}) {
                            // (Looked at again under the claim, as `lookup` looks at the map.)
                            if done.load(Ordering::SeqCst) == 0 {
                                made.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(Duration::from_millis(20));
                                done.store(1, Ordering::SeqCst);
                            }
                            drop(claim);
                            return;
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(made.load(Ordering::SeqCst), 1);
    }
}

#[cfg(test)]
mod ask_cache_tests {
    use super::*;

    /// Threads that ask for the copy of the same memory outside buffers with `VICTORY_ASK_CACHE` on get one copy, each
    /// time, whatever is remembered.
    #[test]
    fn threads_asking_again_and_again_get_the_one_window() {
        TEST_ASK_CACHE.store(true, Ordering::Relaxed);
        let memory = vec![0u8; 64 << 10];
        let at = (memory.as_ptr() as u64).next_multiple_of(4096);
        let Some(first) = find(at, 256) else {
            return; // no host GPU
        };
        // What each ask gets with nothing remembered: held, so that no window goes.
        let expected: Vec<Arc<Shadow>> = (0..8u64).map(|k| find(at + k * 256, 256).expect("a window")).collect();
        assert!(Arc::ptr_eq(&first, &expected[0]));
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let expected = &expected;
                s.spawn(move || {
                    for i in 0..2000u64 {
                        let k = ((i + t) % 8) as usize;
                        let again = find(at + k as u64 * 256, 256).expect("the window is there");
                        assert!(Arc::ptr_eq(&expected[k], &again));
                    }
                });
            }
        });
    }
}

#[cfg(test)]
mod range_valid_tests {
    use super::*;

    /// The tests that turn range validity on take turns.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// With `VICTORY_RANGE_VALID` a buffer that comes or goes changes what is stamped for its own addresses and for no others.
    #[test]
    fn a_buffer_changes_the_stamps_of_its_addresses_only() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_RANGE_VALID.store(true, Ordering::Relaxed);
        // Addresses no title memory has (tests on other threads log changes of their own memory at any time, and a log that
        // has seen too many since a stamp cannot tell: the part about the range outside is tried again then).
        let (a, len) = (0x7f10_0000_0000u64, 4096u64);
        let (inside, outside) = ((a + 100, a + 200), (a + (64 << 20), a + (64 << 20) + 100));
        let mut told = false;
        for _ in 0..16 {
            let at_start = stamp();
            register(0x5eed_0001, a, len, false);
            // A change inside always shows.
            assert!(!still(at_start, inside.0, inside.1), "a buffer registered over the range");
            let registered = stamp();
            unregister(0x5eed_0001, a);
            assert!(!still(registered, inside.0, inside.1), "a buffer unregistered from it");
            if still(at_start, outside.0, outside.1) {
                told = true;
                break;
            }
        }
        TEST_RANGE_VALID.store(false, Ordering::Relaxed);
        assert!(told, "a range nobody changed was said to be changed 16 times");
    }

    /// `VICTORY_RANGE_VALID` may change while the title runs (`VICTORY_AB`): what was stamped one way is never said to
    /// hold by the other, even where the two numbers happen to be the same; by its own way it holds.
    #[test]
    fn a_stamp_made_the_other_way_never_holds() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        pin_world_for_test(Some(7));
        let (lo, hi) = (0x7f20_0000_0000u64, 0x7f20_0000_1000u64);
        TEST_RANGE_VALID.store(false, Ordering::Relaxed);
        let counted = stamp();
        assert!(still(counted, lo, hi), "the count is as it was");
        TEST_RANGE_VALID.store(true, Ordering::Relaxed);
        let ranged = stamp();
        let by_log_number = still(counted, lo, hi);
        TEST_RANGE_VALID.store(false, Ordering::Relaxed);
        // (The count the log had, as a count: the same number, the other way.)
        pin_world_for_test(Some(ranged & !RANGE_STAMP));
        let by_count_number = still(ranged, lo, hi);
        assert!(still(stamp(), lo, hi), "a stamp of the way that is on holds while nothing moved");
        pin_world_for_test(None);
        assert!(ranged & RANGE_STAMP != 0 && counted & RANGE_STAMP == 0);
        assert!(!by_log_number, "a count taken for a log number");
        assert!(!by_count_number, "a log number taken for a count");
        assert!(stamped_so(ranged, true) && !stamped_so(ranged, false) && stamped_so(counted, false));
    }
    /// Threads that ask for windows again and again while another changes things all over (but not there): the one window each
    /// time, with the asks remembered by range.
    #[test]
    fn asks_remembered_by_range_give_the_one_window_while_others_change() {
        let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_RANGE_VALID.store(true, Ordering::Relaxed);
        TEST_ASK_CACHE.store(true, Ordering::Relaxed);
        let memory = vec![0u8; 64 << 10];
        let at = (memory.as_ptr() as u64).next_multiple_of(4096);
        let Some(first) = find(at, 256) else {
            TEST_RANGE_VALID.store(false, Ordering::Relaxed);
            return; // no host GPU
        };
        let expected: Vec<Arc<Shadow>> = (0..8u64).map(|k| find(at + k * 256, 256).expect("a window")).collect();
        assert!(Arc::ptr_eq(&first, &expected[0]));
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut i = 0u64;
                while !stop.load(Ordering::SeqCst) {
                    // Buffers that come and go far from the window.
                    register(0x5eed_1000 + i as usize % 4, 0x7f30_0000_0000 + i % 4 * 0x10_0000, 4096, false);
                    unregister(0x5eed_1000 + i as usize % 4, 0x7f30_0000_0000 + i % 4 * 0x10_0000);
                    i += 1;
                    std::thread::yield_now();
                }
            });
            let workers: Vec<_> = (0..4u64)
                .map(|t| {
                    let expected = &expected;
                    s.spawn(move || {
                        for i in 0..2000u64 {
                            let k = ((i + t) % 8) as usize;
                            let again = find(at + k as u64 * 256, 256).expect("the window is there");
                            assert!(Arc::ptr_eq(&expected[k], &again));
                        }
                    })
                })
                .collect();
            for w in workers {
                w.join().unwrap();
            }
            stop.store(true, Ordering::SeqCst);
        });
        TEST_RANGE_VALID.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod dirty_tests {
    use super::*;

    /// A copy in the card's memory with nothing behind it, known to the queue.
    fn carded(start: u64, memory: &mut [u8]) -> Arc<Shadow> {
        let shadow = Shadow::unbacked(start, memory.as_mut_ptr(), memory.len() as u64, true);
        let card = shadow.card.as_ref().unwrap();
        let _ = card.me.set(Arc::downgrade(&shadow));
        shadow
    }

    /// What the queue holds for these, taken out of the global one (other tests' stay).
    fn queued(of: &[Arc<Shadow>]) -> Vec<std::sync::Weak<Shadow>> {
        let mut all = TOUCHED.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, others): (Vec<_>, Vec<_>) =
            std::mem::take(&mut *all).into_iter().partition(|w| of.iter().any(|s| std::ptr::eq(w.as_ptr(), Arc::as_ptr(s))));
        *all = others;
        mine
    }

    /// The copies found through the queue are those the look at all of them finds, with the same
    /// ranges and in the same order, whatever was touched, however often, between the looks.
    #[test]
    fn the_queue_finds_the_copies_a_look_at_all_of_them_finds() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        let mut memory = vec![0u8; 40 * 4096];
        let (mut found, mut none) = (0, 0);
        for round in 0..300 {
            // Two sets alike: one looked at by the queue, one at all of them.
            let (a, b): (Vec<_>, Vec<_>) = {
                let mut halves = memory.chunks_mut(20 * 4096);
                let (ha, hb) = (halves.next().unwrap(), halves.next().unwrap());
                let make = |half: &mut [u8]| -> Vec<Arc<Shadow>> {
                    half.chunks_mut(4096).enumerate().map(|(i, c)| carded(0x10_0000 * (i as u64 + 1), c)).collect()
                };
                (make(ha), make(hb))
            };
            let mut carded_b: Vec<_> = b.iter().map(|s| (Arc::downgrade(s), s.card.as_ref().unwrap().touched.clone())).collect();
            let mut carded_a: Vec<_> = a.iter().map(|s| (Arc::downgrade(s), s.card.as_ref().unwrap().touched.clone())).collect();
            for look in 0..4 {
                for _ in 0..random(30) {
                    let i = random(a.len());
                    let from = random(3000);
                    let to = from + random(400);
                    for set in [&a, &b] {
                        set[i].card_changed(from, to);
                    }
                }
                let queue = queued(&a);
                // Each copy is in the queue once, whatever the touches.
                assert!(queue.iter().all(|w| queue.iter().filter(|x| x.ptr_eq(w)).count() == 1), "round {round} look {look}");
                queued(&b);
                let by_queue = dirty_of(&mut carded_a, queue, true, 7);
                let by_all = dirty_of(&mut carded_b, Vec::new(), false, 7);
                let names = |found: &[(Arc<Shadow>, Vec<(usize, usize)>)], set: &[Arc<Shadow>]| -> Vec<(usize, Vec<(usize, usize)>)> {
                    found.iter().map(|(s, r)| (set.iter().position(|x| Arc::ptr_eq(x, s)).unwrap(), r.clone())).collect()
                };
                assert_eq!(names(&by_queue, &a), names(&by_all, &b), "round {round} look {look}");
                found += by_all.len();
                none += usize::from(by_all.is_empty());
                // What was taken is taken: nothing is dirty, nothing touched.
                assert!(a.iter().chain(&b).all(|s| s.card_dirty_now().is_empty() && !s.card.as_ref().unwrap().touched.load(Ordering::Relaxed)));
            }
        }
        assert!(found > 1000 && none > 10, "{found} found, {none} looks of nothing");
    }

    /// A look at all of them, which empties the queue first, leaves none of what was touched behind for a look
    /// by the queue after a flip.
    #[test]
    fn what_is_touched_after_a_look_at_all_of_them_is_in_the_queue() {
        let mut memory = vec![0u8; 4096];
        let copy = carded(0x40_0000, &mut memory);
        copy.card_changed(10, 20);
        let queue = queued(std::slice::from_ref(&copy));
        assert_eq!(queue.len(), 1, "the touch put it in once");
        // Touched again while it is touched: still once.
        copy.card_changed(30, 40);
        assert!(queued(std::slice::from_ref(&copy)).is_empty());
        let mut all = vec![(Arc::downgrade(&copy), copy.card.as_ref().unwrap().touched.clone())];
        let by_all = dirty_of(&mut all, Vec::new(), false, 1);
        assert_eq!(by_all[0].1, [(10, 20), (30, 40)]);
        // The next touch puts it in again.
        copy.card_changed(50, 60);
        assert_eq!(queued(std::slice::from_ref(&copy)).len(), 1);
    }
}

#[cfg(test)]
mod gpu_readonly_tests {
    use super::{
        overlaps_gpu_readonly, title_memory_gpu_readonly, title_memory_gpu_writable,
        writable_subranges,
    };

    /// Simulates a single placed buffer spanning a GPU-read-only CPU constant
    /// ring followed by GPU-read-write pools: subtracting GPU-read-only pages
    /// keeps only the writable suffix.
    #[test]
    fn clips_gpu_readonly_prefix_and_keeps_writable_suffix() {
        let base = 0x7e10_0000_0000usize;
        let ro_len = 0x0100_0000usize; // 16 MiB GPU-read-only constant ring
        let rw_len = 0x09e0_0000usize; // ~158 MiB GPU-writable pools
        let total = (ro_len + rw_len) as u64;

        title_memory_gpu_readonly(base, ro_len);
        title_memory_gpu_writable(base + ro_len, rw_len);

        assert_eq!(
            writable_subranges(base as u64, total),
            Some(vec![((base + ro_len) as u64, base as u64 + total)])
        );
        assert!(overlaps_gpu_readonly(base as u64, 0x1000));
        assert!(overlaps_gpu_readonly((base + ro_len - 0x1000) as u64, 0x2000));
        assert!(!overlaps_gpu_readonly((base + ro_len) as u64, 0x1000));
        assert_eq!(writable_subranges((base + ro_len) as u64, rw_len as u64), None);

        title_memory_gpu_writable(base, ro_len + rw_len);
        assert_eq!(writable_subranges(base as u64, total), None);
    }

    /// Middle holes split into two writable ranges, wholly read-only ranges
    /// return an empty list, and disjoint ranges take the fast `None` path.
    #[test]
    fn splits_middle_hole_suffix_and_whole_ro() {
        let base = 0x7e20_0000_0000usize;
        title_memory_gpu_readonly(base + 0x2_0000, 0x3_0000);

        // Wholly inside RO.
        assert_eq!(writable_subranges((base + 0x2_0000) as u64, 0x3_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));

        // Middle RO hole splits into two writable halves.
        assert_eq!(
            writable_subranges(base as u64, 0x8_0000),
            Some(vec![
                (base as u64, (base + 0x2_0000) as u64),
                ((base + 0x5_0000) as u64, (base + 0x8_0000) as u64),
            ])
        );

        // Suffix RO leaves prefix only.
        assert_eq!(
            writable_subranges(base as u64, 0x4_0000),
            Some(vec![(base as u64, (base + 0x2_0000) as u64)])
        );

        // Disjoint ranges before and after take the fast None path.
        assert_eq!(writable_subranges(base as u64, 0x2_0000), None);
        assert_eq!(writable_subranges((base + 0x5_0000) as u64, 0x3_0000), None);

        title_memory_gpu_writable(base + 0x2_0000, 0x3_0000);
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x3_0000));
    }

    /// Adjacent/overlapping read-only intervals merge, and marking a sub-range
    /// writable splits or clears them cleanly.
    #[test]
    fn merges_and_splits_gpu_readonly_intervals() {
        let base = 0x7e30_0000_0000usize;
        title_memory_gpu_readonly(base, 0x2_0000);
        title_memory_gpu_readonly(base + 0x2_0000, 0x2_0000); // adjacent
        title_memory_gpu_readonly(base + 0x3_0000, 0x3_0000); // overlapping -> [0..0x6_0000)

        assert_eq!(writable_subranges(base as u64, 0x6_0000), Some(vec![]));

        // Carve out [0x2_0000..0x4_0000) as writable.
        title_memory_gpu_writable(base + 0x2_0000, 0x2_0000);
        assert_eq!(
            writable_subranges(base as u64, 0x6_0000),
            Some(vec![((base + 0x2_0000) as u64, (base + 0x4_0000) as u64)])
        );
        assert!(overlaps_gpu_readonly(base as u64, 0x1_0000));
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x2_0000));
        assert!(overlaps_gpu_readonly((base + 0x5_0000) as u64, 0x1_0000));

        // Clean up both halves.
        title_memory_gpu_writable(base, 0x6_0000);
        assert!(!overlaps_gpu_readonly(base as u64, 0x6_0000));
    }
}

#[cfg(test)]
mod part_tests {
    use super::*;

    /// The look at the windows in parts of any size, each from where the last stopped, picks the keys the look at the whole
    /// table picks, each once, and ends with no cursor.
    #[test]
    fn a_look_in_parts_picks_what_a_look_at_the_whole_does() {
        let map: BTreeMap<(u64, u64), bool> = (0..257u64).map(|i| ((i * 4096, 4096 * (1 + i % 3)), i % 5 == 0 || i % 13 == 0)).collect();
        let (whole, end) = part_keys(&map, None, usize::MAX, |v| *v);
        assert_eq!(end, None);
        assert_eq!(whole.len(), map.values().filter(|v| **v).count());
        for scan in [1usize, 2, 3, 7, 8, 64, 256, 257, 258, 1000] {
            let (mut got, mut after, mut calls) = (Vec::new(), None, 0);
            loop {
                let (picked, next) = part_keys(&map, after, scan, |v| *v);
                got.extend(picked);
                calls += 1;
                match next {
                    Some(key) => after = Some(key),
                    None => break,
                }
                assert!(calls <= 300, "no end at scan {scan}");
            }
            assert_eq!(got, whole, "scan {scan}");
            // (A table of 257 in parts of 257 ends one call later: the part was full, the next finds the end.)
            assert_eq!(calls, 257usize.div_ceil(scan) + usize::from(257 % scan == 0), "scan {scan}");
        }
        assert_eq!(part_keys(&BTreeMap::<(u64, u64), bool>::new(), None, 8, |v| *v), (Vec::new(), None));
    }

    /// A window made after the cursor passed is looked at in the same round, one made before it at the next.
    #[test]
    fn a_window_made_behind_the_cursor_waits_for_the_next_round() {
        let mut map: BTreeMap<(u64, u64), bool> = (0..10u64).map(|i| ((i * 100, 100), false)).collect();
        let (_, next) = part_keys(&map, None, 5, |v| *v);
        assert_eq!(next, Some((400, 100)));
        map.insert((50, 10), true);
        map.insert((950, 10), true);
        let (picked, next) = part_keys(&map, next, 8, |v| *v);
        assert_eq!(picked, [(950, 10)]);
        assert_eq!(next, None);
        let (picked, _) = part_keys(&map, None, usize::MAX, |v| *v);
        assert_eq!(picked, [(50, 10), (950, 10)]);
    }
}

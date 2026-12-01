//! The PC's free memory, read often, and what the host does about it before the system pages
//! (`VICTORY_RAM_GOVERN=1`; off by default, live in the A/B).
//!
//! CRIT-D1 (a run of 20 minutes indoors, 40 GiB PC, the title at 24 GB private) stalled for
//! 0.4-4 s at a time when the free memory fell to 0.7-1.6 GiB: `host memory pressure` lines and
//! `slow host submission` lines of 262-401 ms (one list making blocks of upload memory, 16,384
//! first-touch faults each, while the system paged) were its marks. What took the memory was
//! not steady: the staging blocks of textures (`pool.rs`, 64 MiB of write-combined upload
//! memory each, resident from the moment they are made) swung from 0.6 GiB to 4.7 GiB and back
//! within seconds, in bursts of a scene's textures, while the pieces in them held 0.3-1.9 GiB
//! (pieces rest 2.5 s after they are given back, and a block with one piece in it stays). The
//! admission that was there looked at the commit left (the pressure state, once a second, enters
//! at 2 GiB free and was entered after the burst had gone through it).
//!
//! What this does, from a thread that reads the memory four times a second (and from the
//! texture passes, which read it every 32 ms for the commit):
//!
//! - A level: `Plenty`, `Soft` (the free memory is under 10 % of the PC's, 4 GiB of 40), `Tight`
//!   (the old pressure state: 2 GiB free or 4 GiB of commit left) and `Critical` (1 GiB free, 1.5
//!   GiB of commit, or the system's own low-memory signal, which Windows gives at
//!   about 64 MiB free on a PC of this size, so it is the last line and not the first).
//! - Admission of new staging memory by what the PC has free ([`admit_growth`]): a block of
//!   staging is made only while the free memory after it stays over a reserve (3 GiB for
//!   textures nobody asked for yet, 1.5 GiB for those a draw waits for; a bake never waits).
//!   Eight blocks (512 MiB) are always allowed so that the textures go on. What is refused is
//!   asked again on a later frame, as when the commit is short.
//! - Trimming what is kept for reuse, by level ([`caps`]): empty blocks of staging, scratch chunks
//!   no list holds, memory the submissions send up with. The caps stay while the level does, so
//!   what is let go is not kept again.
//!
//! Nothing here runs while the free memory is plenty, and none of it is on a frame's path then:
//! the thread sleeps, and the admission is one load.
//!
//! `VICTORY_RAM_IDLE=1` (RAM3; off by default, read once) is the other half, for a PC that has the memory: what is kept
//! for reuse is let go of when nothing was made for a while, whatever the PC has free. At rest in the dayroom
//! (LEV41-0, 22.0 GB private, 9 GB free of 40) the host held 448 MB of memory the submissions send up with, 156 MB of
//! scratch chunks no list held and 2 empty blocks of staging beside 6 that hold 47 MB of pieces: 0.5-0.7 GB that
//! nothing used for minutes (`upload buffers made` did not move from the first minute on). Past `idle_after_ms`
//! without a buffer made the caps of [`IDLE_CAPS`] apply (and the empties are let go), and the first buffer made
//! takes them off again, so a burst finds what it finds today. The thread runs for this switch too.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Blocks of staging that are always allowed, whatever the PC has free.
pub(crate) const FREE_BLOCKS: u64 = 8;

/// `VICTORY_RAM_FLOOR_MB` (RAMSTALL1; off, 0): the free physical memory, in bytes, that a new block of staging must leave
/// (after the first `VICTORY_RAM_FLOOR_BLOCKS` blocks, 24). The PC's own stalls of 100 ms or more of the dayroom's
/// streaming bursts came with 6-9 GB free (47 % of the windows with a block made or let go under 7 GB, 21 % at 7-9,
/// 9 % over 12), a level the governor's reserve (1.5-5 GB) never reaches. A growth the floor refuses is the deferral
/// of the texture's upload as the governor's own refusals are. Read once.
pub(crate) fn floor_bytes() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_RAM_FLOOR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(32 * 1024) * MIB
    })
}

/// Whether the floor is on.
pub(crate) fn floor_on() -> bool {
    floor_bytes() > 0
}

/// Blocks of staging the floor lets be made whatever the PC has free (`VICTORY_RAM_FLOOR_BLOCKS`, 24: RAM5's cap).
fn floor_blocks() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_RAM_FLOOR_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(24))
}

/// Whether the governor runs (`VICTORY_RAM_GOVERN=1`, or `VICTORY_RAM_SMALL=2`).
pub(crate) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_RAM_GOVERN") || small() >= 2
}

/// Whether what is kept for reuse is let go of while nothing is made (`VICTORY_RAM_IDLE=1`, or `VICTORY_RAM_SMALL`; read
/// once). `VICTORY_RAM_IDLE=0` keeps it off whatever the bundle says.
pub(crate) fn idle_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_RAM_IDLE") {
        Some(v) => v == "1",
        None => small() >= 1,
    })
}

/// RAM4: `VICTORY_RAM_SMALL`, the memory switches for a PC that has little of it, in one place (read once).
///
/// - `0` (unset): none of this; each switch is its own.
/// - `1`: what lets go of memory nobody uses and costs the picture nothing: the pool of prelude pairs (`VICTORY_PRELUDE_POOL`),
///   the trim of idle host lists (`VICTORY_LIST_TRIM`), the idle trim (`VICTORY_RAM_IDLE`) and the drain of sparse staging
///   blocks (`VICTORY_STAGING_DRAIN`), and the pools let go sooner while the PC is short of memory ([`pressure`]).
/// - `2`: also what needs the picture checked: `VICTORY_LAZY_LIST`, the governor (`VICTORY_RAM_GOVERN`) and the caps and
///   finer windows of `VICTORY_RAM_LEAN=2`.
/// - `auto`: `1` on a PC of 32 GiB of memory or less ([`crate::residency::limited_host_ram`], which `VICTORY_RAM_TOTAL_GB`
///   can set), else `0`. This is what the default becomes once the pilot rows say the bundle costs no frame time.
///
/// A switch of the bundle that is set on its own wins when it says `0` (only `VICTORY_RAM_IDLE`, `VICTORY_STAGING_DRAIN` and
/// `VICTORY_RAM_LEAN` can be told apart from the bundle that way; for the others use `VICTORY_RAM_SMALL=0` and name the
/// ones that are wanted). The A/B of the pools' own switches means nothing while the bundle is on.
pub(crate) fn small() -> u8 {
    static TIER: OnceLock<u8> = OnceLock::new();
    *TIER.get_or_init(|| {
        let value = crate::defaults::var("VICTORY_RAM_SMALL").ok();
        small_of(value.as_deref(), crate::residency::limited_host_ram)
    })
}

/// The tier a value of `VICTORY_RAM_SMALL` asks for (`limited`: whether the PC has 32 GiB or less, asked only for `auto`).
fn small_of(value: Option<&str>, limited: impl FnOnce() -> bool) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        Some("auto") => u8::from(limited()),
        _ => 0,
    }
}

/// How short the PC is of memory now, 0 (plenty) to 3 (critical); always 0 while the governor does not run.
pub(crate) fn pressure() -> u8 {
    LEVEL.load(Relaxed)
}

/// `VICTORY_UPLOAD_FLUSH=<MiB>` (MEMOWN1; off by default, read once; 0 or unset is off): after blocks of staging were let go and
/// the host has made nothing for a while, one upload buffer of that many MiB is made and dropped at once. RAM1's probe
/// saw a big make of upload memory make the driver let go of write-combined memory it held for buffers already freed
/// (a 256 MiB buffer made and dropped: 117 MB in 3 allocations gone). The memory map of the dayroom holds 59 allocations
/// of 64 MB with none of our buffers in them at rest, after 332 blocks of staging were made and let go; if they are
/// what the driver keeps of those, this gives them back (the line `memory map, who holds` names them before and after).
/// A probe: the buffer is a transient commit of its own size, made only while the PC has that much and 3 GiB more free.
pub(crate) fn flush_mib() -> u64 {
    static MIB_: OnceLock<u64> = OnceLock::new();
    *MIB_.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_FLUSH").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(2048)
    })
}

/// When to flush: fed the blocks of staging alive, the upload buffers made and the time, once a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Flush {
    blocks: u64,
    /// When the blocks fell last, with nothing flushed since (0 for no fall waiting).
    fell: u64,
    made: u64,
    /// When the last upload buffer was made, as seen.
    busy: u64,
    last: u64,
}

/// The pool's blocks must have fallen this long ago, and no upload buffer made for this long, before a flush.
const FLUSH_AFTER_MS: u64 = 5_000;
/// At most one flush in this time.
const FLUSH_EVERY_MS: u64 = 30_000;

impl Flush {
    /// Whether a flush is due at `now`: the blocks of staging (`None`: the pool was busy, nothing is known) fell since the
    /// last flush at least [`FLUSH_AFTER_MS`] ago, `made` upload buffers have not moved for as long, and the last flush was
    /// [`FLUSH_EVERY_MS`] ago or more.
    pub(crate) fn feed(&mut self, now: u64, blocks: Option<u64>, made: u64) -> bool {
        if made != self.made {
            self.made = made;
            self.busy = now;
        }
        if let Some(blocks) = blocks {
            if blocks < self.blocks {
                self.fell = now.max(1);
            }
            self.blocks = blocks;
        }
        let due = self.fell != 0
            && now.saturating_sub(self.fell) >= FLUSH_AFTER_MS
            && now.saturating_sub(self.busy) >= FLUSH_AFTER_MS
            && (self.last == 0 || now.saturating_sub(self.last) >= FLUSH_EVERY_MS);
        if due {
            self.fell = 0;
            self.last = now.max(1);
        }
        due
    }
}

/// Flushes made, refused for want of memory, and the MiB made and dropped (the memory line).
static FLUSHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Makes the upload buffer of `mib` MiB and drops it at once, if the PC has `mib` and 3 GiB more free.
fn flush_upload(mib: u64) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let Some(host) = crate::host::host() else { return };
    if crate::residency::read_memory().is_none_or(|(avail, _, _)| avail < (mib << 20) + 3 * GIB) {
        FLUSHES[1].fetch_add(1, Relaxed);
        return;
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: mib << 20,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of an upload buffer, dropped below without a mapping.
    let result = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut made,
        )
    };
    drop(made);
    match result {
        Ok(()) => {
            FLUSHES[0].fetch_add(1, Relaxed);
            FLUSHES[2].fetch_add(mib, Relaxed);
            tracing::info!(mib, "upload memory flush: a buffer made and dropped");
        }
        Err(e) => {
            FLUSHES[1].fetch_add(1, Relaxed);
            tracing::warn!(error = %e, mib, "upload memory flush: no buffer");
        }
    }
}

/// How long no upload buffer is made before the caches count as idle, in milliseconds (`VICTORY_RAM_IDLE_S`, 20).
fn idle_after_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_RAM_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(20_000, |s| s.saturating_mul(1000))
    })
}

/// What is kept for reuse while the caches are idle: scratch chunks no list holds and memory the submissions send up
/// with, 128 MB each (one of the 100 MB buffers the sends are made in stays: a buffer made again costs 25,000
/// first-touch faults), and one empty block of staging.
pub(crate) const IDLE_CAPS: Caps = Caps {
    scratch: 128 * MIB,
    send: 128 * MIB,
    staging_blocks: 1,
};

/// The caps a level and the idle state ask for together: the smaller of each.
pub(crate) fn both(level: Caps, idle: Caps) -> Caps {
    Caps {
        scratch: level.scratch.min(idle.scratch),
        send: level.send.min(idle.send),
        staging_blocks: level.staging_blocks.min(idle.staging_blocks),
    }
}

/// Whether nothing was made for long enough: fed the count of upload buffers made and the time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Quiet {
    made: u64,
    since: u64,
}

impl Quiet {
    /// Whether no buffer was made in the last `after` milliseconds, as of `now` with `made` made so far.
    pub(crate) fn feed(&mut self, now: u64, made: u64, after: u64) -> bool {
        if made != self.made {
            self.made = made;
            self.since = now;
        }
        now.saturating_sub(self.since) >= after
    }
}

/// How short the PC is of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    Plenty = 0,
    Soft = 1,
    Tight = 2,
    Critical = 3,
}

impl Level {
    #[cfg(any(test, all(windows, feature = "diagnostics")))]
    fn of(n: u8) -> Level {
        match n {
            0 => Level::Plenty,
            1 => Level::Soft,
            2 => Level::Tight,
            _ => Level::Critical,
        }
    }
}

/// The free physical memory at which each level begins, for a PC with `total` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    /// At or under this: `Soft`.
    pub(crate) soft: u64,
    /// At or under this: `Tight` (the pressure state of [`crate::residency`]).
    pub(crate) enter: u64,
    /// Under this: `Critical`.
    pub(crate) critical: u64,
}

/// Commit left at or under which the level is `Tight` and `Soft`, and under which it is `Critical`.
const COMMIT_TIGHT: u64 = 4 * GIB;
const COMMIT_SOFT: u64 = 6 * GIB;
const COMMIT_CRITICAL: u64 = 1536 * MIB;
/// What a level asks over its bound before it is left: a level that flaps trims at each flap.
const LEAVE: u64 = 512 * MIB;

pub(crate) fn bounds(total: u64, legacy: bool) -> Bounds {
    let (enter, _) = crate::residency::physical_bounds(total, legacy);
    // 4 GiB on 40, 5 on a PC of 32 or less (3 + 2), 6.4 on 64.
    let soft = (enter + 2 * GIB).max(total / 10).min(8 * GIB);
    Bounds {
        soft,
        enter,
        critical: GIB,
    }
}

/// Whether a level whose bound is `bound` holds for `value`: at or under it, or, when it held a moment ago, under it
/// and `LEAVE` more.
fn holds(was: bool, value: u64, bound: u64) -> bool {
    if was {
        value < bound.saturating_add(LEAVE)
    } else {
        value <= bound
    }
}

/// The level for `avail` bytes of free memory and `commit` left, given the one before (`os_low`: Windows says it is
/// short).
pub(crate) fn level_of(was: Level, avail: u64, commit: u64, os_low: bool, b: Bounds) -> Level {
    if os_low || avail < b.critical || commit < COMMIT_CRITICAL {
        Level::Critical
    } else if holds(was >= Level::Tight, avail, b.enter)
        || holds(was >= Level::Tight, commit, COMMIT_TIGHT)
    {
        Level::Tight
    } else if holds(was >= Level::Soft, avail, b.soft)
        || holds(was >= Level::Soft, commit, COMMIT_SOFT)
    {
        Level::Soft
    } else {
        Level::Plenty
    }
}

/// What may be kept for reuse at a level, in bytes: scratch chunks no list holds, memory the submissions send up with,
/// and empty blocks of staging (`u64::MAX`: as the code says it). `Plenty` keeps what the code keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Caps {
    pub(crate) scratch: u64,
    pub(crate) send: u64,
    pub(crate) staging_blocks: usize,
}

pub(crate) fn caps(level: Level) -> Caps {
    match level {
        Level::Plenty => Caps {
            scratch: u64::MAX,
            send: u64::MAX,
            staging_blocks: usize::MAX,
        },
        Level::Soft => Caps {
            scratch: 256 * MIB,
            send: 128 * MIB,
            staging_blocks: 2,
        },
        Level::Tight => Caps {
            scratch: 64 * MIB,
            send: 32 * MIB,
            staging_blocks: 1,
        },
        Level::Critical => Caps {
            scratch: 0,
            send: 0,
            staging_blocks: 0,
        },
    }
}

/// The free memory a new block of staging must leave: 3 GiB (at 40: the pressure bound and one more) for what nobody
/// waits for, 1.5 GiB for what a draw does.
pub(crate) fn reserve(b: Bounds, speculative: bool) -> u64 {
    if speculative {
        b.enter + GIB
    } else {
        b.critical + GIB / 2
    }
}

/// Whether `bytes` more memory leave `avail` (less what was admitted since it was read) over `reserve`.
fn admits(avail: u64, taken: u64, bytes: u64, reserve: u64) -> bool {
    avail.saturating_sub(taken).saturating_sub(bytes) >= reserve
}

/// Bytes admitted since the memory was last read: the free memory read does not show them yet.
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// Called when the free memory is read anew.
pub(crate) fn sampled() {
    TAKEN.store(0, Relaxed);
}

static LEVEL: AtomicU8 = AtomicU8::new(0);

/// The level now (`Plenty` while the governor is off).
#[cfg(any(test, all(windows, feature = "diagnostics")))]
pub(crate) fn level() -> Level {
    Level::of(LEVEL.load(Relaxed))
}

fn the_bounds() -> Bounds {
    static B: OnceLock<Bounds> = OnceLock::new();
    *B.get_or_init(|| {
        let total = crate::residency::read_memory().map_or(40 * GIB, |(_, _, total)| total);
        bounds(total, crate::residency::legacy_bounds())
    })
}

/// Counters for the memory line: blocks of staging and buffers refused (speculative, asked for), the blocks that went in
/// spite of the reserve (the free ones), trims and the bytes they let go, and the seconds at each level.
static REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static FORCED: AtomicU64 = AtomicU64::new(0);
static TRIMS: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicU64 = AtomicU64::new(0);
static OS_SIGNALS: AtomicU64 = AtomicU64::new(0);
static AT_LEVEL_MS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LOWEST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);
/// `VICTORY_RAM_IDLE`: milliseconds spent idle, trims made while idle and the bytes they let go.
static IDLE_MS: AtomicU64 = AtomicU64::new(0);
static IDLE_TRIMS: AtomicU64 = AtomicU64::new(0);
static IDLE_TRIMMED: AtomicU64 = AtomicU64::new(0);

/// Whether the system said the memory is low at the last look.
static OS_LOW: AtomicBool = AtomicBool::new(false);

/// May the staging make a block of `bytes` of upload memory? `blocks` of staging are alive; `speculative`: nobody waits
/// for the texture it is for (bindless prefetch); `baking`: a bake samples its inputs at once and cannot wait (always).
/// Always true with the governor off.
pub(crate) fn admit_growth(blocks: u64, bytes: u64, speculative: bool, baking: bool) -> bool {
    let floor = floor_bytes();
    if baking || !(on() || floor > 0) {
        return true;
    }
    let Some(avail) = crate::residency::avail_phys_fast() else {
        return true;
    };
    // (`VICTORY_RAM_FLOOR_MB`: the free memory a block must leave is at least the floor, the governor on or not.)
    let reserve = if on() { reserve(the_bounds(), speculative).max(floor) } else { floor };
    if admits(avail, TAKEN.load(Relaxed), bytes, reserve) {
        TAKEN.fetch_add(bytes, Relaxed);
        return true;
    }
    if blocks < FREE_BLOCKS.max(if floor > 0 { floor_blocks() } else { 0 }) {
        FORCED.fetch_add(1, Relaxed);
        TAKEN.fetch_add(bytes, Relaxed);
        return true;
    }
    REFUSED[usize::from(!speculative)].fetch_add(1, Relaxed);
    false
}

/// The same for a buffer of its own that a staging upload makes when the pool does not serve it (one of more than half
/// a block, or a block refused): with few blocks alive it goes in, as a block does.
pub(crate) fn admit_buffer(bytes: u64, speculative: bool, baking: bool) -> bool {
    if baking || !(on() || floor_on()) {
        return true;
    }
    admit_growth(
        crate::pool::staging_bytes() / (64 * MIB),
        bytes,
        speculative,
        baking,
    )
}

/// Starts the thread, once, when the governor is on (asked from the once-a-second sweep, so a switch the A/B turns on
/// later starts it too).
pub(crate) fn ensure_started() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    // (OOM1: the switch is read here, on a thread that may allocate, and never on the heap's own failure path.)
    crate::rescue::init();
    if STARTED.load(Relaxed)
        || !(on() || idle_on() || flush_mib() > 0 || crate::host::pools::wants_tick() || crate::rescue::enabled())
        || STARTED.swap(true, Relaxed)
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("victory-ram".into())
        .spawn(run);
}

/// How often the memory is read, in milliseconds.
const TICK_MS: u32 = 250;

/// The system's low-memory notification, if it could be made: its handle.
fn notification() -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        CreateMemoryResourceNotification, LowMemoryResourceNotification,
    };
    // SAFETY: a plain call; a null handle is its failure.
    let handle = unsafe { CreateMemoryResourceNotification(LowMemoryResourceNotification) };
    (!handle.is_null()).then_some(handle as usize)
}

/// Whether the notification is signaled now.
fn signaled(handle: usize) -> bool {
    use windows_sys::Win32::System::Memory::QueryMemoryResourceNotification;
    let mut state = 0i32;
    // SAFETY: the handle is ours and open; the state a plain integer.
    let ok = unsafe { QueryMemoryResourceNotification(handle as _, &mut state) };
    ok != 0 && state != 0
}

fn run() {
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let handle = notification();
    let mut level = Level::Plenty;
    let mut applied = caps(Level::Plenty);
    let mut last_trim = 0u64;
    let mut stamp = crate::host::now_ms();
    let mut quiet = Quiet::default();
    let mut idle = false;
    let mut idle_trim = 0u64;
    let mut flush = Flush::default();
    // OOM1: the level the commit rescue watches while the governor is off, and what it keeps from one look to the next.
    let mut watch = crate::rescue::Watch::default();
    let mut watched = Level::Plenty;
    loop {
        // While the system says low memory its event stays signaled, and a wait on it would return at once: it is
        // waited on only while it is not, so that the first signal is met when it comes.
        let low = handle.is_some_and(signaled);
        if low {
            std::thread::sleep(std::time::Duration::from_millis(u64::from(TICK_MS)));
        } else if let Some(handle) = handle {
            // SAFETY: the handle is ours and open.
            unsafe { WaitForSingleObject(handle as _, TICK_MS) };
        } else {
            std::thread::sleep(std::time::Duration::from_millis(u64::from(TICK_MS)));
        }
        let now = crate::host::now_ms();
        let tick = now.saturating_sub(stamp);
        AT_LEVEL_MS[level as usize].fetch_add(tick, Relaxed);
        stamp = now;
        let was_idle = idle;
        idle = idle_on() && quiet.feed(now, crate::host::MADE[0].load(Relaxed), idle_after_ms());
        if idle {
            IDLE_MS.fetch_add(tick, Relaxed);
        }
        // (PRELUDE1: the pools of command lists let go of what nobody took for a while, once a second at most.)
        crate::host::pools::tick(now);
        if flush_mib() > 0 && flush.feed(now, crate::pool::staging_blocks_now(), crate::host::MADE[0].load(Relaxed)) {
            flush_upload(flush_mib());
        }
        if !on() {
            // Turned off in the A/B: what was capped is let go of its caps.
            if level != Level::Plenty {
                level = Level::Plenty;
                LEVEL.store(0, Relaxed);
            }
            // OOM1 (`VICTORY_COMMIT_RESCUE`): the PC's memory level is read all the same, and what the host keeps is let go
            // of in advance, and the title's watchdog held, while it is at tight or worse.
            if crate::rescue::enabled()
                && let Some((avail, commit, _)) = crate::residency::read_memory()
            {
                let low = low || handle.is_some_and(signaled);
                watched = level_of(watched, avail, commit, low, the_bounds());
                LEVEL.store(watched as u8, Relaxed);
                watch.look(now, watched as u8, false);
            } else if watched != Level::Plenty {
                watched = Level::Plenty;
                LEVEL.store(0, Relaxed);
                watch.look(now, 0, false);
            }
            applied = apply(wanted(watched, idle), applied);
            idle_step(idle, was_idle, now, &mut idle_trim);
            continue;
        }
        let low = low || handle.is_some_and(signaled);
        if low && !OS_LOW.swap(true, Relaxed) {
            OS_SIGNALS.fetch_add(1, Relaxed);
            tracing::warn!(
                "the system says the PC's memory is low: trimming what is kept for reuse"
            );
        } else if !low {
            OS_LOW.store(false, Relaxed);
        }
        let Some((avail, commit, _)) = crate::residency::read_memory() else {
            continue;
        };
        crate::residency::store_sample(avail, commit);
        sampled();
        LOWEST_FREE.fetch_min(avail, Relaxed);
        let was = level;
        level = level_of(level, avail, commit, low, the_bounds());
        LEVEL.store(level as u8, Relaxed);
        if level != was {
            tracing::info!(
                level = ?level,
                was = ?was,
                physical_free_mib = avail >> 20,
                available_commit_mib = commit >> 20,
                os_low = low,
                "host memory level changed"
            );
        }
        // OOM1: the title's watchdog is held while the level is tight or worse (the governor trims by itself).
        watch.look(now, level as u8, true);
        // The pressure state the old code keeps (and its log lines) follows at this pace too.
        crate::residency::refresh();
        applied = apply(wanted(level, idle), applied);
        // While the level holds, what came back since is let go once a second.
        if level >= Level::Soft && (level > was || now.saturating_sub(last_trim) >= 1000) {
            last_trim = now;
            trim(caps(level));
        }
        idle_step(idle, was_idle, now, &mut idle_trim);
    }
}

/// The caps for the level, and the idle ones too while the caches are idle.
fn wanted(level: Level, idle: bool) -> Caps {
    if idle { both(caps(level), IDLE_CAPS) } else { caps(level) }
}

/// While the caches are idle: at once when they became so and every 5 seconds after, lets go of what is kept past the idle
/// caps (the empties of staging come back by themselves while the pool's own cap stays what it was).
fn idle_step(idle: bool, was_idle: bool, now: u64, last: &mut u64) {
    if idle && (!was_idle || now.saturating_sub(*last) >= 5000) {
        *last = now;
        let bytes = trim(IDLE_CAPS);
        IDLE_TRIMS.fetch_add(1, Relaxed);
        IDLE_TRIMMED.fetch_add(bytes, Relaxed);
    }
}

/// Sets the caps the kept things read.
fn apply(now: Caps, was: Caps) -> Caps {
    if now != was {
        crate::host::set_spare_cap(now.scratch);
        crate::host::set_send_cap(now.send);
    }
    now
}

/// The commit rescue's first tier ([`crate::rescue`]): everything kept for reuse that a lock that is free lets go of: scratch
/// chunks no list holds, memory the submissions send up with and the empty blocks of staging. The bytes.
pub(crate) fn let_go_pools() -> u64 {
    let_go_pools_to(caps(Level::Critical))
}

/// The same, down to `caps` instead of to nothing (the rescue's trim in advance at `Tight`: what the level keeps stays).
pub(crate) fn let_go_pools_to(caps: Caps) -> u64 {
    crate::host::trim_spare_nowait(caps.scratch)
        + crate::host::trim_send_nowait(caps.send)
        + crate::pool::trim_staging(caps.staging_blocks)
}

/// The commit rescue's last tier: the staging pieces textures keep as the reference of an unchanged texture, and the blocks
/// that empties. A texture that is sampled again is detiled and uploaded once more.
pub(crate) fn let_go_caches() -> u64 {
    let pieces = crate::texture::let_go_stagings_for_rescue();
    pieces + crate::pool::trim_staging(0)
}

/// Lets go of what is kept past the caps now.
fn trim(caps: Caps) -> u64 {
    let mut bytes = crate::host::trim_spare_to(caps.scratch);
    bytes += crate::host::trim_send_to(caps.send);
    bytes += crate::pool::trim_staging(caps.staging_blocks);
    // (What the idle trim lets go is counted apart, by its caller.)
    if bytes > 0 && caps != IDLE_CAPS {
        TRIMS.fetch_add(1, Relaxed);
        TRIMMED.fetch_add(bytes, Relaxed);
    }
    bytes
}

/// For the memory line.
#[cfg(feature = "diagnostics")]
pub(crate) fn line() -> String {
    let at: Vec<u64> = AT_LEVEL_MS
        .iter()
        .map(|ms| ms.load(Relaxed) / 1000)
        .collect();
    let lowest = LOWEST_FREE.load(Relaxed);
    format!(
        "memory, governor (VICTORY_RAM_GOVERN={}): level {:?}; seconds at plenty {}, soft {}, tight {}, critical {}; \
         the system's low-memory signal seen {} times; blocks and buffers of staging refused: {} nobody waits for, \
         {} a draw waits for, let through as one of the {} free ones {}; trims {} let go {} MB; lowest free memory \
         seen {} MB",
        u8::from(on()),
        level(),
        at[0],
        at[1],
        at[2],
        at[3],
        OS_SIGNALS.load(Relaxed),
        REFUSED[0].load(Relaxed),
        REFUSED[1].load(Relaxed),
        FREE_BLOCKS,
        FORCED.load(Relaxed),
        TRIMS.load(Relaxed),
        TRIMMED.load(Relaxed) >> 20,
        if lowest == u64::MAX { 0 } else { lowest >> 20 },
    )
}

/// For the memory line (OOM1): what the commit rescue did.
#[cfg(feature = "diagnostics")]
pub(crate) fn line_rescue() -> String {
    crate::rescue::line()
}

/// For the memory line (RAM3): what the two switches let go, and what the staging is now: blocks alive against the bytes of
/// staging buffers alive (the gap is what the drain is for).
#[cfg(feature = "diagnostics")]
pub(crate) fn line_ram3() -> String {
    let [drained_blocks, drained, drained_bytes] = [0, 1, 2].map(|i| crate::pool::DRAINED[i].load(Relaxed));
    format!(
        "memory, ram3 (VICTORY_RAM_IDLE={}, VICTORY_STAGING_DRAIN={}): idle {} s, {} idle trims let go {} MB; staging          drain: {} blocks chosen, {} staging buffers let go ({} MB of pieces); staging now {} MB of blocks beside {} MB          of staging buffers alive; upload flush (VICTORY_UPLOAD_FLUSH={} MiB): {} made and dropped ({} MiB), {} refused",
        u8::from(idle_on()),
        u8::from(crate::pool::drain_on()),
        IDLE_MS.load(Relaxed) / 1000,
        IDLE_TRIMS.load(Relaxed),
        IDLE_TRIMMED.load(Relaxed) >> 20,
        drained_blocks,
        drained,
        drained_bytes >> 20,
        crate::pool::staging_bytes() >> 20,
        crate::texture::live_staging_bytes() >> 20,
        flush_mib(),
        FLUSHES[0].load(Relaxed),
        FLUSHES[2].load(Relaxed),
        FLUSHES[1].load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const B40: Bounds = Bounds {
        soft: 4 * GIB,
        enter: 2 * GIB,
        critical: GIB,
    };

    #[test]
    fn the_small_pc_bundle_reads_its_tier() {
        assert_eq!(small_of(None, || panic!("not asked")), 0);
        assert_eq!(small_of(Some("0"), || panic!("not asked")), 0);
        assert_eq!(small_of(Some("1"), || panic!("not asked")), 1);
        assert_eq!(small_of(Some(" 2 "), || panic!("not asked")), 2);
        assert_eq!(small_of(Some("yes"), || panic!("not asked")), 0);
        // `auto` is the first tier on a PC of 32 GiB or less, none on a bigger one.
        assert_eq!(small_of(Some("auto"), || true), 1);
        assert_eq!(small_of(Some("auto"), || false), 0);
    }

    #[test]
    fn the_bounds_follow_the_size_of_the_pc() {
        assert_eq!(bounds(40 * GIB, false), B40);
        // 3 GiB to enter on a PC of 32 or less, two more for soft; the tenth of a big one wins past 50.
        assert_eq!(
            bounds(32 * GIB, false),
            Bounds {
                soft: 5 * GIB,
                enter: 3 * GIB,
                critical: GIB
            }
        );
        assert_eq!(bounds(16 * GIB, false).soft, 5 * GIB);
        assert_eq!(bounds(64 * GIB, false).soft, 64 * GIB / 10);
        assert_eq!(bounds(512 * GIB, false).soft, 8 * GIB);
        // The legacy switch gives every PC the old entry.
        assert_eq!(bounds(40 * GIB, true).enter, 3 * GIB);
        for total in (8..=256).map(|g| g * GIB) {
            let b = bounds(total, false);
            assert!(b.critical < b.enter && b.enter < b.soft, "{total}");
        }
    }

    #[test]
    fn the_level_follows_the_free_memory_with_its_hysteresis() {
        let big = 20 * GIB;
        let mut was = Level::Plenty;
        let mut seen = Vec::new();
        // The free memory of the burst of CRIT-D1 at 02:50 (MiB): 4,486, 1,949, 2,606, 1,020, 2,653, 3,161, 700, 2,096, 3,762, 4,040.
        for mib in [
            4486u64, 1949, 2606, 1020, 2653, 3161, 700, 2096, 3762, 4040, 4700, 9000,
        ] {
            was = level_of(was, mib * MIB, big, false, B40);
            seen.push(was);
        }
        use Level::*;
        // 4.4 GiB; 1.9; 2.5 (past 2 GiB and the 512 MiB it takes to leave); 1,020 MiB (under 1 GiB); 2.6; 3.1; 0.7; 2.1; 3.7; 3.9; 4.6 (past 4 GiB and 512 MiB); 9.
        assert_eq!(
            seen,
            [
                Plenty, Tight, Soft, Critical, Soft, Soft, Critical, Tight, Soft, Soft, Plenty,
                Plenty
            ]
        );
    }

    #[test]
    fn commit_and_the_systems_signal_count_too() {
        let big = 20 * GIB;
        assert_eq!(
            level_of(Level::Plenty, big, 4 * GIB, false, B40),
            Level::Tight
        );
        assert_eq!(
            level_of(Level::Plenty, big, 5 * GIB, false, B40),
            Level::Soft
        );
        assert_eq!(
            level_of(Level::Plenty, big, 3 * GIB, false, B40),
            Level::Tight
        );
        assert_eq!(
            level_of(Level::Plenty, big, 6 * GIB, false, B40),
            Level::Soft
        );
        assert_eq!(
            level_of(Level::Plenty, big, 7 * GIB, false, B40),
            Level::Plenty
        );
        assert_eq!(
            level_of(Level::Plenty, big, GIB, false, B40),
            Level::Critical
        );
        assert_eq!(
            level_of(Level::Plenty, big, 20 * GIB, true, B40),
            Level::Critical
        );
        assert_eq!(
            level_of(Level::Plenty, GIB - 1, 20 * GIB, false, B40),
            Level::Critical
        );
        // Plenty of everything: plenty.
        assert_eq!(
            level_of(Level::Critical, 10 * GIB, 20 * GIB, false, B40),
            Level::Plenty
        );
    }

    #[test]
    fn the_caps_only_shrink_with_the_level() {
        let all = [Level::Plenty, Level::Soft, Level::Tight, Level::Critical].map(caps);
        for pair in all.windows(2) {
            assert!(pair[1].scratch < pair[0].scratch);
            assert!(pair[1].send < pair[0].send);
            assert!(pair[1].staging_blocks < pair[0].staging_blocks);
        }
        assert_eq!(
            all[3],
            Caps {
                scratch: 0,
                send: 0,
                staging_blocks: 0
            }
        );
    }

    #[test]
    fn a_block_is_admitted_while_the_free_memory_after_it_stays_over_the_reserve() {
        let b = B40;
        assert_eq!(reserve(b, true), 3 * GIB);
        assert_eq!(reserve(b, false), 3 * GIB / 2);
        // 4.4 GiB free: one block of 64 MiB leaves 4.3, over 3.
        assert!(admits(4400 * MIB, 0, 64 * MIB, reserve(b, true)));
        // What was admitted since the memory was read counts: 20 blocks of 64 MiB take 1,280 MiB, and the 4.4 GiB is 3.2.
        assert!(admits(
            4400 * MIB,
            19 * 64 * MIB,
            64 * MIB,
            reserve(b, true)
        ));
        assert!(!admits(
            4400 * MIB,
            20 * 64 * MIB,
            64 * MIB,
            reserve(b, true)
        ));
        // A texture a draw waits for has the lower reserve.
        assert!(admits(2400 * MIB, 0, 64 * MIB, reserve(b, false)));
        assert!(!admits(2400 * MIB, 0, 64 * MIB, reserve(b, true)));
        // Nothing free: nothing, and no wrap.
        assert!(!admits(0, 0, 64 * MIB, reserve(b, false)));
        assert!(!admits(10 * MIB, 100 * MIB, 64 * MIB, MIB));
    }

    #[test]
    fn the_staging_of_the_burst_is_held_to_what_the_pc_had() {
        // CRIT-D1, 02:49:51: 1,020 MiB free with 71 blocks (4,544 MiB) of staging alive. With the reserve of 3 GiB
        // nothing more is made past the free blocks; at 02:49:44, 2,453 MiB free and 29 blocks, none either; at
        // 02:49:21, 4,486 MiB free and 10 blocks, the 18 that fit under 3 GiB.
        let b = B40;
        let blocks_made = |free: u64, alive: u64| {
            let (mut taken, mut made) = (0, 0);
            while admits(free * MIB, taken, 64 * MIB, reserve(b, true))
                || alive + made < FREE_BLOCKS
            {
                taken += 64 * MIB;
                made += 1;
                if made > 200 {
                    break;
                }
            }
            made
        };
        assert_eq!(blocks_made(1020, 71), 0);
        assert_eq!(blocks_made(2453, 29), 0);
        assert_eq!(blocks_made(4486, 10), 22);
        // A pool smaller than the free ones is let grow to them whatever the PC has.
        assert_eq!(blocks_made(500, 3), 5);
    }

    #[test]
    fn the_notification_can_be_made_and_asked() {
        let handle = notification().expect("a low-memory notification");
        // Whatever the state of this PC, asking does not fail.
        let _ = signaled(handle);
        let _ = signaled(handle);
    }

    #[test]
    fn nothing_is_admitted_or_trimmed_with_the_governor_off() {
        // (The A/B and the variable are unset here.)
        assert!(admit_growth(1000, GIB, true, false));
        assert!(admit_buffer(GIB, false, false));
        assert_eq!(level(), Level::Plenty);
    }

    #[test]
    fn the_caches_are_idle_when_no_buffer_was_made_for_the_time() {
        let mut q = Quiet::default();
        // Buffers made up to 5 s; asked after 20 s of none.
        assert!(!q.feed(1_000, 10, 20_000));
        assert!(!q.feed(5_000, 12, 20_000));
        assert!(!q.feed(24_999, 12, 20_000));
        assert!(q.feed(25_000, 12, 20_000));
        assert!(q.feed(90_000, 12, 20_000));
        // One made: busy again, and 20 s from then.
        assert!(!q.feed(90_250, 13, 20_000));
        assert!(!q.feed(110_000, 13, 20_000));
        assert!(q.feed(110_250, 13, 20_000));
    }

    #[test]
    fn a_flush_is_due_once_after_the_blocks_fell_and_the_host_was_quiet() {
        let mut f = Flush::default();
        // Eight blocks and buffers being made: nothing falls, nothing is due.
        assert!(!f.feed(1_000, Some(8), 10));
        assert!(!f.feed(2_000, Some(8), 12));
        // Blocks go at 3 s: due 5 s later, if nothing was made since.
        assert!(!f.feed(3_000, Some(6), 12));
        assert!(!f.feed(7_999, Some(6), 12));
        assert!(f.feed(8_000, Some(6), 12));
        // Once: the fall was answered.
        assert!(!f.feed(8_250, Some(6), 12));
        assert!(!f.feed(60_000, Some(6), 12));
    }

    #[test]
    fn a_flush_waits_for_a_busy_host_and_for_the_time_since_the_last_one() {
        let mut f = Flush::default();
        assert!(!f.feed(1_000, Some(8), 1));
        // A fall at 2 s while buffers are still being made at 6 s: due 5 s after the last make.
        assert!(!f.feed(2_000, Some(7), 1));
        assert!(!f.feed(6_000, Some(7), 2));
        assert!(!f.feed(10_999, Some(7), 2));
        assert!(f.feed(11_000, Some(7), 2));
        // A new fall right after is not answered until 30 s from the flush.
        assert!(!f.feed(12_000, Some(6), 2));
        assert!(!f.feed(20_000, Some(6), 2));
        assert!(!f.feed(40_999, Some(6), 2));
        assert!(f.feed(41_000, Some(6), 2));
        // A pool in use (`None`) says nothing: no fall is invented, none is lost.
        assert!(!f.feed(80_000, None, 2));
        assert!(!f.feed(80_250, Some(6), 2));
    }

    #[test]
    fn idle_and_level_caps_together_are_the_smaller_of_each() {
        // Plenty keeps what the code keeps: the idle caps rule.
        assert_eq!(both(caps(Level::Plenty), IDLE_CAPS), IDLE_CAPS);
        // Tight and Critical are under the idle caps already.
        assert_eq!(both(caps(Level::Tight), IDLE_CAPS), Caps { scratch: 64 * MIB, send: 32 * MIB, staging_blocks: 1 });
        assert_eq!(both(caps(Level::Critical), IDLE_CAPS), caps(Level::Critical));
        // Soft: the level's staging cap (2) and scratch (256) give way to the idle ones; its send cap (128) too.
        assert_eq!(both(caps(Level::Soft), IDLE_CAPS), IDLE_CAPS);
        // Not idle: the level's own.
        assert_eq!(wanted(Level::Soft, false), caps(Level::Soft));
        assert_eq!(wanted(Level::Soft, true), IDLE_CAPS);
    }
}

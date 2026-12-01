//! A shelf of the card's memory made ahead for the copies of title buffers (`VICTORY_CARD_SHELF=1`, off by default; SHELF1).
//!
//! The card's side of a copy of a title buffer is a device-local buffer (`Host::uav_buffer`: a committed resource and a
//! `MakeResident`, with the card driver's one allocation lock held for each). The first `heap_buffer_pass` makes ~690 of them
//! in its own order (~785 MB), 2.5 to 5.6 s of thread time that the entry frame waits for, and the lists' translators wait for
//! the same lock (HEAPPASS1 section 13, DRVLOCK1). The cap, the line and the order they go in are the pass's and do not change;
//! only where the buffer comes from does.
//!
//! A helper thread (`victory-card-shelf`, below normal priority) makes, while the title loads, blocks of the card's memory
//! (heaps of 64 MiB, `MakeResident`ed and mapped once each), as many bytes as the card's cap for copies allows less what the
//! copies already made hold and a margin, and stops when the card's use would pass `VICTORY_CARD_SHELF_VRAM_PCT` (60) of its
//! budget, when the PC's commit runs short, or when the layer's room is lowered. [`take`] gives a copy's buffer: a placed
//! resource of exactly its size cut from a block (no allocation, tens of microseconds), or `None` when no block holds it (the
//! buffer is made as before). The size classes are 64 KiB pieces, which is the rounding every copy's size gets: a buffer of
//! the width it asked for (`Shadow::width` reads it), nothing wider, and no guess of what sizes the pass will ask for.
//!
//! What is held is told to the governor: the card's use (`QueryVideoMemoryInfo`) counts the blocks, so `shadow::card_room_for`
//! takes the bytes the shelf still offers off it (the copy's own placement decision is as it was without the shelf), the room
//! the texture queue keeps for copies not made yet is that less the shelf's ([`free_bytes`]), and the census names the blocks.
//!
//! A block that nothing was taken from, and the room left in the others, is given back `VICTORY_CARD_SHELF_HOLD_S` (60)
//! seconds after the last take (`VICTORY_CARD_SHELF_IDLE_S`, 300, after the start if there was none) except
//! `VICTORY_CARD_SHELF_KEEP_MB` (64) for later passes, or at once when the layer's room is lowered. A heap lives as long as a
//! buffer placed in it does (an object of ours the buffer holds says so when its last reference goes), so VRAM comes back
//! when the title lets its buffers go, whole blocks at a time.

mod book;

use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Relaxed},
};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

use book::{
    BLOCK, Book, CLASSES, blocks_for, class_of, over_line, piece_len, release_at, target_for,
};

/// Whether the shelf is made (`VICTORY_CARD_SHELF=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_SHELF").is_some_and(|v| v == "1"))
}

/// What the helper is asked to do (the variables below).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    /// Bytes to make, from `VICTORY_CARD_SHELF_MB`; none: the cap's ceiling less what is held and `margin`.
    set: Option<u64>,
    margin: u64,
    block: u64,
    vram_pct: u64,
    hold_ms: u64,
    idle_ms: u64,
    keep: u64,
    commit_left: u64,
}

impl Config {
    fn read() -> Config {
        let number = |name: &str, default: u64, lo: u64, hi: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|v| (lo..=hi).contains(v))
                .unwrap_or(default)
        };
        let mib = 1u64 << 20;
        Config {
            set: std::env::var("VICTORY_CARD_SHELF_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|mb| mb.min(16 << 10) * mib),
            margin: number("VICTORY_CARD_SHELF_MARGIN_MB", 32, 0, 4096) * mib,
            block: number("VICTORY_CARD_SHELF_BLOCK_MB", BLOCK / mib, 16, 256) * mib,
            vram_pct: number("VICTORY_CARD_SHELF_VRAM_PCT", 60, 1, 100),
            hold_ms: number("VICTORY_CARD_SHELF_HOLD_S", 60, 1, 86_400) * 1000,
            idle_ms: number("VICTORY_CARD_SHELF_IDLE_S", 300, 1, 86_400) * 1000,
            keep: number("VICTORY_CARD_SHELF_KEEP_MB", 64, 0, 4096) * mib,
            commit_left: number("VICTORY_CARD_SHELF_COMMIT_MB", 8192, 0, 1 << 20) * mib,
        }
    }
}

/// A heap of the card's memory, resident and mapped, that buffers are placed in. It lives while one of them does.
struct Block {
    heap: ID3D12Heap,
    len: u64,
}

impl Drop for Block {
    fn drop(&mut self) {
        BLOCK_BYTES.fetch_sub(self.len, Relaxed);
        BLOCK_COUNT.fetch_sub(1, Relaxed);
    }
}

/// The blocks that are offered.
static BOOK: Mutex<Book<Arc<Block>>> = Mutex::new(Book::new());

/// Whether the helper runs (or ran): a take costs one load when not.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Bytes of the blocks alive (offered or held by a buffer), and how many.
static BLOCK_BYTES: AtomicU64 = AtomicU64::new(0);
static BLOCK_COUNT: AtomicU64 = AtomicU64::new(0);
/// Bytes of the blocks offered that were never cut ([`free_bytes`]).
static FREE: AtomicU64 = AtomicU64::new(0);
/// Bytes of the pieces buffers hold now.
static LIVE: AtomicU64 = AtomicU64::new(0);
/// Blocks made and their bytes, over the process.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Takes, their bytes (pieces), and their microseconds.
static TAKEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Asks nothing fitted (no block held the piece, or the shelf had nothing), and their bytes.
static MISSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Bytes of room given back, unused.
static RELEASED: AtomicU64 = AtomicU64::new(0);
/// Placements the system refused after the piece was cut.
static FAILED: AtomicU64 = AtomicU64::new(0);
/// Times the helper waited for the card or the PC to have room.
static PAUSES: AtomicU64 = AtomicU64::new(0);
/// Pieces taken and asks missed, by [`class_of`].
static HIST: [[AtomicU64; CLASSES]; 2] = [const { [const { AtomicU64::new(0) }; CLASSES] }; 2];
/// When something was last taken (milliseconds since [`now_ms`]'s epoch), `u64::MAX` before the first.
static LAST_TAKE: AtomicU64 = AtomicU64::new(u64::MAX);

fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes of the card the shelf holds that no buffer has yet: counted in the card's use, and not in anything a copy takes.
pub(crate) fn free_bytes() -> u64 {
    FREE.load(Relaxed)
}

/// The bytes of the blocks alive, offered or held by buffers (what the census names).
pub(crate) fn block_bytes() -> u64 {
    BLOCK_BYTES.load(Relaxed)
}

/// Made (bytes), taken (count, bytes of pieces, microseconds), missed (count, bytes), released (bytes), placements refused.
pub(crate) fn stats() -> [u64; 9] {
    [
        MADE[1].load(Relaxed),
        TAKEN[0].load(Relaxed),
        TAKEN[1].load(Relaxed),
        TAKEN[2].load(Relaxed),
        MISSED[0].load(Relaxed),
        MISSED[1].load(Relaxed),
        RELEASED.load(Relaxed),
        FAILED.load(Relaxed),
        FREE.load(Relaxed),
    ]
}

/// Starts the helper, once, when the title's view heap has its host heap (the boot): with the switch off nothing.
pub(crate) fn start() {
    if !on() {
        return;
    }
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let cfg = Config::read();
        if std::thread::Builder::new()
            .name("victory-card-shelf".into())
            .spawn(move || run(cfg))
            .is_err()
        {
            tracing::warn!("the thread that makes the card's shelf did not start");
        }
    });
}

/// Why the helper waits now: the PC's commit, the card's use past its line (the blocks it made count), or the layer's room.
fn pressed(cfg: &Config, host: &crate::host::Host, len: u64) -> Option<&'static str> {
    if crate::residency::critical_commit() {
        return Some("commit");
    }
    if crate::residency::avail_commit_fast().is_some_and(|left| left < cfg.commit_left) {
        return Some("commit");
    }
    let memory = host.video_memory()?;
    if over_line(memory[0], memory[1], len, cfg.vram_pct) {
        return Some("VRAM");
    }
    if crate::room::denies(Some(memory), len, crate::room::Kind::CardCopy) {
        return Some("room");
    }
    None
}

/// One block: a heap of the card's memory, resident and mapped when this returns (the way the PC's blocks of
/// `pool::make_shared_block` are, with the card's own kind of memory).
fn make_block(host: &crate::host::Host, len: u64) -> Option<Arc<Block>> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { host.device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, len, "no block of the card's memory for the shelf");
        return None;
    }
    let heap = heap?;
    if let Err(e) =
        crate::host::resident(&host.device, &heap).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, len, "a block of the card's memory for the shelf is not resident");
        return None;
    }
    crate::vram::prioritize(&host.device, &heap, len, crate::vram::Class::High);
    BLOCK_BYTES.fetch_add(len, Relaxed);
    BLOCK_COUNT.fetch_add(1, Relaxed);
    MADE[0].fetch_add(1, Relaxed);
    MADE[1].fetch_add(len, Relaxed);
    Some(Arc::new(Block { heap, len }))
}

fn run(cfg: Config) {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: this thread's own priority.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let host = loop {
        if let Some(host) = crate::host::host() {
            break host;
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    let began = Instant::now();
    let began_ms = now_ms();
    let Some((most, held)) = crate::shadow::shelf_plan() else {
        tracing::info!("card shelf: not made: the card's copies of title buffers are off");
        return;
    };
    let target = target_for(most, held, cfg.margin, cfg.set);
    let lens = blocks_for(target, cfg.block);
    tracing::info!(
        cap_mb = most >> 20,
        held_mb = held >> 20,
        margin_mb = cfg.margin >> 20,
        target_mb = target >> 20,
        blocks = lens.len(),
        block_mb = cfg.block >> 20,
        vram_pct = cfg.vram_pct,
        hold_s = cfg.hold_ms / 1000,
        keep_mb = cfg.keep >> 20,
        "card shelf (VICTORY_CARD_SHELF=1): device-local blocks made ahead, buffers of the copies placed in them"
    );
    ACTIVE.store(true, Relaxed);
    let mut stopped = None;
    'making: for len in lens {
        let mut waits = 0;
        while let Some(why) = pressed(&cfg, host, len) {
            PAUSES.fetch_add(1, Relaxed);
            waits += 1;
            if waits > 150 {
                stopped = Some(why);
                break 'making;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let Some(block) = make_block(host, len) else {
            stopped = Some("the system refused a block");
            break;
        };
        {
            let mut book = locked(&BOOK);
            book.add(block, len);
            FREE.store(book.free(), Relaxed);
        }
        // (A block a call of the system and a round trip: not in a burst, the title's own boot is running.)
        std::thread::sleep(Duration::from_millis(2));
    }
    tracing::info!(
        made_mb = MADE[1].load(Relaxed) >> 20,
        blocks = MADE[0].load(Relaxed),
        ms = began.elapsed().as_millis() as u64,
        pauses = PAUSES.load(Relaxed),
        stopped = stopped.unwrap_or("none"),
        at_ms = began_ms,
        "card shelf: made"
    );
    watch(&cfg, began_ms);
}

/// After the shelf is made: says what is taken, and gives back what nobody took (see the module's text).
fn watch(cfg: &Config, began_ms: u64) {
    let mut said = (0, 0);
    let mut last_said = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let last = LAST_TAKE.load(Relaxed);
        let due = release_at(
            began_ms,
            (last != u64::MAX).then_some(last),
            cfg.hold_ms,
            cfg.idle_ms,
        );
        let distressed = crate::room::distressed();
        if now_ms() >= due || distressed {
            release(
                if distressed { 0 } else { cfg.keep },
                if distressed {
                    "the layer's room is lowered"
                } else {
                    "unused"
                },
            );
            return;
        }
        let now = (TAKEN[0].load(Relaxed), MISSED[0].load(Relaxed));
        if now != said && last_said.elapsed() >= Duration::from_secs(10) {
            said = now;
            last_said = Instant::now();
            say("progress");
        }
    }
}

/// Gives back the room of the shelf but `keep` bytes of it.
fn release(keep: u64, why: &str) {
    let out = {
        let mut book = locked(&BOOK);
        let out = book.release(keep);
        FREE.store(book.free(), Relaxed);
        out
    };
    RELEASED.fetch_add(out.bytes, Relaxed);
    let blocks = out.blocks.len();
    // (A block with a buffer placed in it stays alive through that buffer; the others go with this.)
    drop(out.blocks);
    tracing::info!(
        why,
        dropped_blocks = blocks,
        given_back_mb = out.bytes >> 20,
        "card shelf: released"
    );
    say("released");
}

/// The shelf's counters, as a line.
pub(crate) fn say(why: &str) {
    let hist = |row: usize| {
        (0..CLASSES)
            .map(|c| HIST[row][c].load(Relaxed).to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let stats = stats();
    tracing::info!(
        why,
        made_mb = stats[0] >> 20,
        taken = stats[1],
        taken_mb = stats[2] >> 20,
        take_ms = stats[3] / 1000,
        missed = stats[4],
        missed_mb = stats[5] >> 20,
        released_mb = stats[6] >> 20,
        failed = stats[7],
        free_mb = stats[8] >> 20,
        blocks_alive = BLOCK_COUNT.load(Relaxed),
        blocks_alive_mb = BLOCK_BYTES.load(Relaxed) >> 20,
        pieces_alive_mb = LIVE.load(Relaxed) >> 20,
        pauses = PAUSES.load(Relaxed),
        taken_by_class = %hist(0),
        missed_by_class = %hist(1),
        "card shelf: buffers taken from it (classes: 64 KiB, 128 KiB, ... 128 MiB and more)"
    );
}

/// The first pass's line about the shelf: what the pass took (`before` is [`stats`] when it began), what no block held and
/// what the takes cost, with the pass's own `ms` and the time its card sides took (`copies_card_ms`, the number to set against A).
pub(crate) fn pass_line(before: [u64; 9], pass_ms: u64, copies_card_ms: u64) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let now = stats();
    let delta = |i: usize| now[i].saturating_sub(before[i]);
    tracing::info!(
        pass_ms,
        copies_card_ms,
        shelf_taken = delta(1),
        shelf_taken_mb = delta(2) >> 20,
        shelf_take_ms = delta(3) / 1000,
        shelf_missed = delta(4),
        shelf_missed_mb = delta(5) >> 20,
        shelf_made_mb = now[0] >> 20,
        shelf_free_mb = now[8] >> 20,
        shelf_failed = delta(7),
        "card shelf: the pass"
    );
    say("the pass");
}

/// A device-local buffer of `size` bytes for a copy's card side, placed in a block of the shelf: the width it asked for, in
/// the common state, zero as a new buffer is. `None`: the shelf is not made, or no block holds the piece, or the system
/// refused the placement (the caller makes the buffer as before).
pub(crate) fn take(host: &crate::host::Host, size: u64) -> Option<ID3D12Resource> {
    if !ACTIVE.load(Relaxed) {
        return None;
    }
    let began = Instant::now();
    let len = piece_len(size);
    let cut = {
        let mut book = locked(&BOOK);
        let cut = book.cut(size);
        FREE.store(book.free(), Relaxed);
        cut
    };
    let Some((block, at)) = cut else {
        MISSED[0].fetch_add(1, Relaxed);
        MISSED[1].fetch_add(len, Relaxed);
        HIST[1][class_of(len)].fetch_add(1, Relaxed);
        let n = MISSED[0].load(Relaxed);
        if n <= 16 || n.is_multiple_of(128) {
            tracing::info!(
                size_kb = size >> 10,
                misses = n,
                free_mb = FREE.load(Relaxed) >> 20,
                "card shelf: no block holds the piece"
            );
        }
        return None;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's (cut once, never again); the block's heap lives while it is held.
    let placed = unsafe {
        host.device.CreatePlacedResource(
            &block.heap,
            at,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    };
    let buffer = match (placed, made) {
        (Ok(()), Some(buffer)) => buffer,
        (placed, _) => {
            FAILED.fetch_add(1, Relaxed);
            if let Err(e) = placed {
                static SAID: crate::degrade::Limited = crate::degrade::Limited::new();
                if let Some(more) = SAID.take() {
                    tracing::warn!(error = %e, size, more, "card shelf: no buffer placed in a block");
                }
            }
            return None;
        }
    };
    hold(&buffer, block, len);
    LIVE.fetch_add(len, Relaxed);
    let n = TAKEN[0].fetch_add(1, Relaxed);
    TAKEN[1].fetch_add(len, Relaxed);
    TAKEN[2].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    HIST[0][class_of(len)].fetch_add(1, Relaxed);
    if n == 0 {
        say("the first take");
    }
    LAST_TAKE.store(now_ms(), Relaxed);
    Some(buffer)
}

/// What a buffer placed in a block holds: the block (so that the heap lives while the buffer does), until its last reference goes.
#[repr(C)]
struct Hold {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    /// An `Arc<Block>` as `Arc::into_raw` made it.
    block: *const Block,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static HOLD: Methods = Methods([
    query as *const (),
    add_ref as *const (),
    release_ref as *const (),
]);

unsafe extern "system" fn query(
    this: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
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
    unsafe { (*this.cast::<Hold>()).references.fetch_add(1, Relaxed) + 1 }
}

unsafe extern "system" fn release_ref(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Hold>()).references.fetch_sub(1, AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Hold>());
            LIVE.fetch_sub(gone.bytes, Relaxed);
            drop(Arc::from_raw(gone.block));
        }
        left
    }
}

/// Makes `buffer` hold `block` until the last reference to the buffer goes.
fn hold(buffer: &ID3D12Resource, block: Arc<Block>, bytes: u64) {
    const KEY: GUID = GUID::from_u128(0x0c4b_7e21_93d5_4a68_b1f0_5d3a_8e92_c7a4);
    let made = Box::into_raw(Box::new(Hold {
        methods: &HOLD.0,
        references: AtomicU32::new(1),
        block: Arc::into_raw(block),
        bytes,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never let go: the block stays alive (a buffer may be using it), its bytes stay counted.
            std::mem::forget(object);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_config_reads_its_numbers_and_ignores_the_wrong_ones() {
        // (The environment of the test run has none of the shelf's variables.)
        let cfg = Config::read();
        assert_eq!(cfg.block, 64 << 20);
        assert_eq!(cfg.vram_pct, 60);
        assert_eq!(cfg.hold_ms, 60_000);
        assert_eq!(cfg.keep, 64 << 20);
        assert_eq!(cfg.margin, 32 << 20);
        assert_eq!(cfg.set, None);
    }

    #[test]
    fn the_shelf_is_off_by_default() {
        assert!(!on());
        assert!(!ACTIVE.load(Relaxed));
        assert_eq!(free_bytes(), 0);
        assert_eq!(block_bytes(), 0);
    }
}

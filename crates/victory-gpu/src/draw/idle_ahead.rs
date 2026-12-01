//! `VICTORY_TEX_AHEAD_IDLE=1` (off): the textures of the next scripted cut are made while the lane is idle, not at the cut.
//!
//! At each scripted cut of the opening cutscene the title's decoration bake (`State::early_textures`) makes the textures
//! the new shots need on one translator thread, with the lane standing at lists not translated yet and the other
//! translators at the bake's lock (`tasks/cut11.md`: 63 % of the frames over 500 ms after the entry). The title writes
//! the views of those textures, and maps and fills their memory, before it first binds them; the ordinary pass makes
//! only 12 ms of them a frame (`VICTORY_EARLY_TEXTURES_MS`), so a backlog of two to five thousand slots is due when the
//! cut comes. `VICTORY_TEX_AHEAD_IDLE` has a helper thread make the ready ones in small steps in between.
//!
//! A step is the bake's own code path on the bake's own list (`BAKE_UPLOAD`, taken with `try_lock`: never behind a bake
//! and a bake never behind more than one step): `State::heap_textures` with a `BakeSync` and the chunk ring of
//! `VICTORY_BAKE_CHUNK` (required: a step without it would be one submission waited for with the submission lock held;
//! `VICTORY_BAKE_NOWAIT` is used when it is on), a pass budget of `VICTORY_TEX_AHEAD_STEP_MS` and
//! `VICTORY_TEX_AHEAD_STEP_MB`, and the ordinary pass's rules of room and RAM (`required` is off). The pass is told it is a
//! step of the helper ([`active`]), which changes these things:
//! - only the slots that are ready are due ([`ready`]): not uploaded yet, not read as blank, not looked at within
//!   [`SIGHT_GAP_MS`], and left alone by the title (its view not written, the memory under it not mapped, unmapped or
//!   written: `Waiting::since_ms`) for `VICTORY_TEX_AHEAD_MIN_AGE_MS` (1,500);
//! - a texture is made only from memory that was seen twice, [`SIGHT_GAP_MS`] apart, with the same fingerprint and not blank
//!   ([`sight`]): zeros and a fingerprint that moves start the slot's age over. A texture whose memory is only partly
//!   mapped, and a texture object, are left to the ordinary pass;
//! - the looks that are due by the clock (`VICTORY_RECHECK_MS`) and the copy queue's threads (`VICTORY_BAKE_ASYNC`) are
//!   not used;
//! - the slots are not published when their chunk is on the queue (the lane runs, and a slot's descriptor must not be
//!   written while a list that indexes it may be on the card: the three losses of `show_after`): they are held
//!   ([`hold`]) and shown by the flips of `show_after` when the submissions begun by the end of the step have finished
//!   (`HostHeap::texture_slot_flip_after`);
//! - the slots made are noted ([`uploaded`]), and a slot made again later by any pass, whatever found the title had changed
//!   it, is a waste there, so that the veto of the pilot can trip.
//! What a made texture does afterwards is the ordinary pass's: the first look at 4 frames and the schedule of MOSAIC4
//! (`crate::mosaic4`), the blank ladder for a source of zeros, the write watch.
//!
//! The step runs only while the lane stood idle for at least `VICTORY_TEX_AHEAD_LANE_IDLE_PCT` (50) of the last tick AND
//! fewer than `VICTORY_TEX_AHEAD_TRANSLATORS` (2) translators are at work ([`gate`]), when at least `VICTORY_TEX_AHEAD_MIN_READY`
//! ready slots are mapped whole (checked before the bake's list is taken; a tick that finds none, or a step that makes
//! nothing, makes the helper rest 80 ms, then twice as long to 1.28 s), and stops above a line of the card's memory
//! (`VICTORY_TEX_AHEAD_VRAM_PCT`, 92 of its budget), a line of live staging (`VICTORY_TEX_AHEAD_STAGING_MB`, 768), when the RAM
//! governor presses or commit is critical, and when more than `VICTORY_TEX_AHEAD_OUTSTANDING_MB` (1,536) of what it made is
//! waiting for a bake ([`check`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `VICTORY_TEX_AHEAD_IDLE=1`, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_AHEAD_IDLE").is_some_and(|v| v == "1"))
}

/// The moment the queue notes for a slot written now (0 when the switch is off: the rule is not used then).
pub(crate) fn stamp() -> u64 {
    if on() {
        crate::host::coarse_ms() + 1
    } else {
        0
    }
}

/// The numbers of the switch (each from its variable, read once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    /// Ms a slot must have been left alone by the title.
    pub min_age_ms: u64,
    /// The time and the bytes of one step's pass.
    pub step_ms: u64,
    pub step_bytes: u64,
    /// The share of the card's budget in use above which no step is made, in percent.
    pub vram_pct: u64,
    /// Live staging above which no step is made.
    pub staging_bytes: u64,
    /// What was made and no bake has taken stock of yet, above which no step is made.
    pub outstanding_bytes: u64,
    /// The share of the last tick the lane stood idle, in percent, from which it is idle.
    pub lane_idle_pct: u64,
    /// Fewer translators than this at work is also idle enough.
    pub translators_below: usize,
    /// Fewest ready slots worth a step.
    pub min_ready: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            min_age_ms: 1_500,
            step_ms: 8,
            step_bytes: 16 << 20,
            vram_pct: 92,
            staging_bytes: 768 << 20,
            outstanding_bytes: 1_536 << 20,
            lane_idle_pct: 50,
            translators_below: 2,
            min_ready: 4,
        }
    }
}

impl Settings {
    /// The defaults with what `get` says (the text of a variable by its name) put over them: a number, or the default.
    pub(crate) fn from(get: impl Fn(&str) -> Option<String>) -> Settings {
        let d = Settings::default();
        let n = |name: &str, default: u64| {
            get(name)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        Settings {
            min_age_ms: n("VICTORY_TEX_AHEAD_MIN_AGE_MS", d.min_age_ms),
            step_ms: n("VICTORY_TEX_AHEAD_STEP_MS", d.step_ms).max(1),
            step_bytes: n("VICTORY_TEX_AHEAD_STEP_MB", d.step_bytes >> 20).max(1) << 20,
            vram_pct: n("VICTORY_TEX_AHEAD_VRAM_PCT", d.vram_pct).min(100),
            staging_bytes: n("VICTORY_TEX_AHEAD_STAGING_MB", d.staging_bytes >> 20) << 20,
            outstanding_bytes: n(
                "VICTORY_TEX_AHEAD_OUTSTANDING_MB",
                d.outstanding_bytes >> 20,
            ) << 20,
            lane_idle_pct: n("VICTORY_TEX_AHEAD_LANE_IDLE_PCT", d.lane_idle_pct).min(100),
            translators_below: n("VICTORY_TEX_AHEAD_TRANSLATORS", d.translators_below as u64)
                as usize,
            min_ready: n("VICTORY_TEX_AHEAD_MIN_READY", d.min_ready as u64).max(1) as usize,
        }
    }

    /// The settings of the process, read once.
    pub(crate) fn get() -> Settings {
        static S: OnceLock<Settings> = OnceLock::new();
        *S.get_or_init(|| Settings::from(|name| std::env::var(name).ok()))
    }
}

/// What the queue knows of a slot that decides whether it is made ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    /// Ms since the title last wrote its view or touched the memory under it (0: not known).
    pub age_ms: u64,
    /// Uploaded whole or in part already: a look or the memory's mapping is what it waits for, not a first upload.
    pub uploaded: bool,
    /// Uploaded from memory that read as zeros: followed by the blank ladder (`crate::mosaic4`), not made again here.
    pub blank: bool,
    /// The helper looked at its memory less than [`SIGHT_GAP_MS`] ago and waits for the next sight.
    pub resting: bool,
}

/// Ms between two sights of a slot's memory: the same fingerprint twice, this far apart, is what "the title has stopped
/// filling it" means for the helper (the least gap `VICTORY_UPLOAD_STABLE` also asks for).
pub(crate) const SIGHT_GAP_MS: u64 = 100;

/// Whether a slot is ready for a sight, and then for the upload: a first upload (nothing made of it yet and no look
/// pending), its source not known to be blank, not looked at within [`SIGHT_GAP_MS`], and the title has left it alone for
/// `min_age_ms`. A slot whose age is not known is not ready.
pub(crate) fn ready(c: Candidate, min_age_ms: u64) -> bool {
    !c.uploaded && !c.blank && !c.resting && c.age_ms != 0 && c.age_ms >= min_age_ms
}

/// What the helper makes of a sight of a slot's memory (`seen`: the fingerprint and moment of the last sight, (0, 0) none;
/// `print` the fingerprint now; `blank`: the source reads as zeros). Returns whether to upload, the new `seen`, and whether
/// the slot's age starts over (the title is at it: zeros, or a fingerprint that moved).
///
/// A first upload is only made from a source that was seen twice, [`SIGHT_GAP_MS`] or more apart, with the same fingerprint
/// and not blank: the readiness by age alone cannot tell a texture the title has not filled from one it has (a write into
/// mapped memory is not noted unless the write watch is armed), and a blank source is a texture the title has not made yet.
/// (The fingerprint is three windows of the memory: a fill outside them is not seen, as for every look of the ordinary pass.)
pub(crate) fn sight(
    seen: (u64, u64),
    print: u64,
    blank: bool,
    now: u64,
) -> (bool, (u64, u64), bool) {
    if blank {
        return (false, (0, 0), true);
    }
    if seen.0 == 0 {
        return (false, (print, now), false);
    }
    if seen.0 != print {
        return (false, (print, now), true);
    }
    (now.saturating_sub(seen.1) >= SIGHT_GAP_MS, seen, false)
}

/// The sight of the memory at `address` (`len` bytes, all mapped) for slot `index` handed out with `write`.
pub(crate) fn sight_ok(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    write: u64,
    address: u64,
    len: u64,
) -> bool {
    let blank = crate::texture::zero_source(address, len);
    let print = if blank {
        0
    } else {
        crate::texture::fingerprint(address, len)
    };
    let go = host.texture_slot_sight(
        index,
        write,
        print.max(1),
        blank,
        crate::host::coarse_ms() + 1,
    );
    if blank {
        STAT[SEEN_BLANK].fetch_add(1, Relaxed);
    } else if !go {
        STAT[SEEN_WAIT].fetch_add(1, Relaxed);
    }
    go
}

/// What the card, the PC's memory and the helper's own work say at the moment of a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Gauge {
    /// The card's budget and use, in bytes (0 budget: unknown).
    pub vram_budget: u64,
    pub vram_used: u64,
    /// Bytes of staging alive now.
    pub staging_live: u64,
    /// Bytes made ahead that no bake has taken stock of yet.
    pub outstanding: u64,
    /// The RAM governor presses, or commit is critical.
    pub ram_pressed: bool,
}

/// Why no step is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    Vram,
    Staging,
    Outstanding,
    Ram,
}

/// `None`: a step may be made. Else the first line it is past, counting the step's own bytes.
pub(crate) fn check(s: &Settings, g: &Gauge) -> Option<Stop> {
    if g.ram_pressed {
        return Some(Stop::Ram);
    }
    if g.vram_budget == 0
        || g.vram_used.saturating_add(s.step_bytes) > g.vram_budget / 100 * s.vram_pct
    {
        return Some(Stop::Vram);
    }
    if g.staging_live.saturating_add(s.step_bytes) > s.staging_bytes {
        return Some(Stop::Staging);
    }
    if g.outstanding.saturating_add(s.step_bytes) > s.outstanding_bytes {
        return Some(Stop::Outstanding);
    }
    None
}

/// Whether the lane and the translators are free enough for a step: the lane stood idle `lane_idle_pct` of the last tick or
/// more AND fewer than `translators_below` translators are at work.
pub(crate) fn gate(s: &Settings, lane_idle_pct_now: u64, translating: usize) -> bool {
    lane_idle_pct_now >= s.lane_idle_pct && translating < s.translators_below
}

/// Nanoseconds the lane stood idle for the title (`queue::behind`), since the start.
static LANE_IDLE_NS: AtomicU64 = AtomicU64::new(0);

/// The lane stood idle `ns` (nothing in the line, or lists not translated yet).
pub(crate) fn lane_idle(ns: u64) {
    if on() {
        LANE_IDLE_NS.fetch_add(ns, Relaxed);
    }
}

/// What the helper counts, since the start.
pub(crate) static STAT: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
const MADE: usize = 0;
const MADE_BYTES: usize = 1;
const STEPS: usize = 2;
const FOUND: usize = 3;
const FOUND_BYTES: usize = 4;
const WASTED: usize = 5;
const WASTED_BYTES: usize = 6;
const BLANK: usize = 7;
const STOPS: usize = 8;
const BUSY: usize = 9;
const AGED: usize = 10;
const LONGEST_US: usize = 11;
const SEEN_BLANK: usize = 12;
const SEEN_WAIT: usize = 13;
const EMPTY: usize = 14;

/// A slot made by a step (or made again later): when, how many bytes, and whether a bake has taken stock of it.
#[derive(Clone, Copy)]
struct Made {
    at: u64,
    bytes: u64,
    credited: bool,
}

/// The slots a step made, by slot. An entry stays after a bake credited it, so that a later upload of the same slot (the
/// title changed the texture after the step, by whatever notice or look found it) is counted as the waste it is.
static MADE_SLOTS: Mutex<Option<HashMap<u32, Made>>> = Mutex::new(None);
static MADE_LEN: AtomicUsize = AtomicUsize::new(0);
/// The bytes of the entries no bake has taken stock of.
static OUTSTANDING: AtomicU64 = AtomicU64::new(0);
/// The most slots kept.
const MOST_SLOTS: usize = 1 << 17;
/// Ms after which an entry is let go of.
const AGE_OUT_MS: u64 = 180_000;

thread_local! {
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The slots of a step's chunks that are on the queue, `(slot, record, key)`: shown after the step's submission has
    /// finished, not when their chunk is sent.
    static HELD: std::cell::RefCell<Vec<(u32, u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The calling thread is in a step of the helper.
pub(crate) fn active() -> bool {
    ACTIVE.with(|a| a.get())
}

struct InStep;
impl InStep {
    fn enter() -> InStep {
        ACTIVE.with(|a| a.set(true));
        InStep
    }
}
impl Drop for InStep {
    fn drop(&mut self) {
        ACTIVE.with(|a| a.set(false));
        HELD.with(|h| h.borrow_mut().clear());
    }
}

/// A step's pass has slots whose chunk is on the queue: they are kept for [`take_held`], not published (the lane runs, and
/// the lists on the card read a slot by index while its descriptor is written: `show_after`).
pub(crate) fn hold(slots: Vec<(u32, u64, u64)>) {
    HELD.with(|h| h.borrow_mut().extend(slots));
}

fn take_held() -> Vec<(u32, u64, u64)> {
    HELD.with(|h| std::mem::take(&mut *h.borrow_mut()))
}

/// Whether some slots made ahead are kept in the book.
pub(crate) fn tracking() -> bool {
    MADE_LEN.load(Relaxed) > 0
}

/// A texture was made (uploaded) for slot `index`, `bytes` of it, `blank` if its source read as zeros afterwards. By a step
/// it is noted; by any pass, if the slot was made by a step before, that one is wasted: the title changed the texture after
/// the step and it is made again (found by a look, a notice of memory written or mapped, the write watch: they all end
/// here).
pub(crate) fn uploaded(index: u32, bytes: u64, blank: bool) {
    let step = active();
    if !step && !tracking() {
        return;
    }
    if step {
        STAT[MADE].fetch_add(1, Relaxed);
        STAT[MADE_BYTES].fetch_add(bytes, Relaxed);
        if blank {
            STAT[BLANK].fetch_add(1, Relaxed);
        }
    }
    let mut slots = MADE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let map = slots.get_or_insert_with(HashMap::new);
    let old = if step {
        map.get(&index).copied()
    } else {
        map.remove(&index)
    };
    if let Some(old) = old {
        STAT[WASTED].fetch_add(1, Relaxed);
        STAT[WASTED_BYTES].fetch_add(old.bytes, Relaxed);
        if !old.credited {
            OUTSTANDING.fetch_sub(old.bytes.min(OUTSTANDING.load(Relaxed)), Relaxed);
        }
    }
    if step && (old.is_some() || map.len() < MOST_SLOTS) {
        map.insert(
            index,
            Made {
                at: crate::host::coarse_ms(),
                bytes,
                credited: false,
            },
        );
        OUTSTANDING.fetch_add(bytes, Relaxed);
    }
    MADE_LEN.store(map.len(), Relaxed);
}

/// A bake begins: what was made ahead and no bake has taken stock of is what it found done (an upper bound: not every
/// texture is one the bake draws). The entries stay, credited, so that a later change of the texture is a waste.
pub(crate) fn bake_began() {
    if !tracking() {
        return;
    }
    let mut slots = MADE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = slots.as_mut() {
        let (mut n, mut bytes) = (0u64, 0u64);
        for made in map.values_mut().filter(|m| !m.credited) {
            made.credited = true;
            n += 1;
            bytes += made.bytes;
        }
        STAT[FOUND].fetch_add(n, Relaxed);
        STAT[FOUND_BYTES].fetch_add(bytes, Relaxed);
    }
    OUTSTANDING.store(0, Relaxed);
}

/// Lets go of what is older than [`AGE_OUT_MS`].
fn age_out(now: u64) {
    if !tracking() {
        return;
    }
    let mut slots = MADE_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = slots.as_mut() {
        let before = map.len();
        let mut gone = 0u64;
        map.retain(|_, v| {
            let keep = now.saturating_sub(v.at) < AGE_OUT_MS;
            if !keep && !v.credited {
                gone += v.bytes;
            }
            keep
        });
        STAT[AGED].fetch_add((before - map.len()) as u64, Relaxed);
        OUTSTANDING.fetch_sub(gone.min(OUTSTANDING.load(Relaxed)), Relaxed);
        MADE_LEN.store(map.len(), Relaxed);
    }
}

/// Starts the helper thread (once; only with the switch on).
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-tex-ahead".into()).spawn(run) {
            tracing::warn!(error = %e, "the idle texture helper (VICTORY_TEX_AHEAD_IDLE) could not start a thread");
        }
    });
}

fn lane_idle_ns() -> u64 {
    LANE_IDLE_NS.load(Relaxed)
}

/// What the helper's thread does: a tick every [`TICK_MS`], a step when the gate and the lines allow it, a line a second.
fn run() {
    use std::time::{Duration, Instant};
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: a call on the pseudo handle of this thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    const TICK_MS: u64 = 40;
    let s = Settings::get();
    let state = super::State::default();
    let mut last = (Instant::now(), lane_idle_ns());
    let mut line = (Instant::now(), [0u64; 15]);
    // After a tick that found nothing to make the helper rests longer and longer (to 1.28 s), and starts over when it makes.
    let (mut rest_until, mut rest_ms) = (Instant::now(), 0u64);
    tracing::info!(
        min_age_ms = s.min_age_ms,
        step_ms = s.step_ms,
        step_mb = s.step_bytes >> 20,
        vram_pct = s.vram_pct,
        staging_mb = s.staging_bytes >> 20,
        outstanding_mb = s.outstanding_bytes >> 20,
        lane_idle_pct = s.lane_idle_pct,
        translators_below = s.translators_below,
        "the idle texture helper runs (VICTORY_TEX_AHEAD_IDLE=1): ready textures are made in small steps while the lane is idle"
    );
    loop {
        std::thread::sleep(Duration::from_millis(TICK_MS));
        let now = Instant::now();
        let wall = now.duration_since(last.0).as_nanos().max(1) as u64;
        let idle = lane_idle_ns();
        let pct = (idle.saturating_sub(last.1).saturating_mul(100) / wall).min(100);
        last = (now, idle);
        age_out(crate::host::coarse_ms());
        if now >= rest_until && gate(&s, pct, crate::list::thin::translating()) {
            match attempt(&state, &s) {
                Outcome::Made => rest_ms = 0,
                Outcome::Empty => {
                    STAT[EMPTY].fetch_add(1, Relaxed);
                    rest_ms = (rest_ms * 2).clamp(80, 1_280);
                    rest_until = now + Duration::from_millis(rest_ms);
                }
                Outcome::Stopped | Outcome::Busy => {}
            }
        }
        if now.duration_since(line.0) >= Duration::from_secs(1) {
            let cur: [u64; 15] = std::array::from_fn(|i| STAT[i].load(Relaxed));
            let d = |i: usize| cur[i].saturating_sub(line.1[i]);
            if d(STEPS) + d(FOUND) + d(WASTED) + d(STOPS) + d(BUSY) > 0 {
                tracing::info!(
                    steps = d(STEPS),
                    made = d(MADE),
                    made_mb = d(MADE_BYTES) >> 20,
                    found_done_at_a_bake = d(FOUND),
                    found_mb = d(FOUND_BYTES) >> 20,
                    wasted_changed_after = d(WASTED),
                    wasted_mb = d(WASTED_BYTES) >> 20,
                    made_from_blank = d(BLANK),
                    stopped_by_a_line = d(STOPS),
                    skipped_bake_busy = d(BUSY),
                    sights_blank = d(SEEN_BLANK),
                    sights_waiting = d(SEEN_WAIT),
                    ticks_with_nothing_ready = d(EMPTY),
                    totals_made = cur[MADE],
                    totals_made_mb = cur[MADE_BYTES] >> 20,
                    totals_found = cur[FOUND],
                    totals_found_mb = cur[FOUND_BYTES] >> 20,
                    totals_wasted = cur[WASTED],
                    totals_wasted_mb = cur[WASTED_BYTES] >> 20,
                    totals_aged_out = cur[AGED],
                    waiting_for_a_bake_mb = OUTSTANDING.load(Relaxed) >> 20,
                    longest_step_ms = cur[LONGEST_US] / 1000,
                    "textures made ahead of the bakes while the lane was idle (VICTORY_TEX_AHEAD_IDLE), the last second and since the start"
                );
            }
            line = (now, cur);
        }
    }
}

/// The gauge of this moment.
fn gauge() -> Gauge {
    let memory = crate::host::host().and_then(|h| h.video_memory());
    Gauge {
        vram_budget: memory.map_or(0, |m| m[0]),
        vram_used: memory.map_or(0, |m| m[1]),
        staging_live: crate::texture::live_staging_bytes(),
        outstanding: OUTSTANDING.load(Relaxed),
        ram_pressed: crate::residency::pressured() || crate::residency::critical_commit(),
    }
}

/// What a tick came to.
enum Outcome {
    /// A line is passed, the switch it needs is off, or no heap: nothing was tried.
    Stopped,
    /// A bake or another step holds the list.
    Busy,
    /// Too few ready slots that are all mapped, or a step that made nothing.
    Empty,
    Made,
}

/// How many ready slots a tick looks at to see whether they are mapped.
const PROBE: usize = 256;

/// Whether the slot's texture is a placed one whose memory is all mapped now (a step makes no other).
fn fully_mapped(heap: &crate::descriptor::Heap, index: u32) -> bool {
    use crate::descriptor::View;
    let Some(View::Placed(false, resource, desc)) =
        heap.handle(index).and_then(crate::descriptor::view)
    else {
        return false;
    };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let first = crate::resource::first_mip(&desc);
    let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
    crate::texture::mapped_bytes(address as *const u8, len as usize) >= len
}

/// One tick's try: nothing when too few ready slots are all mapped or a line is passed, else a step. Without
/// `VICTORY_BAKE_CHUNK` there is none: a step would be one submission waited for with the submission lock held.
fn attempt(state: &super::State, s: &Settings) -> Outcome {
    if crate::bake_chunks::chunk_bytes().is_none() {
        return Outcome::Stopped;
    }
    let result = crate::descriptor::hold_view_heap(|heap, host| {
        let now = crate::host::coarse_ms() + 1;
        let frame = crate::frame::current();
        let ready = host.texture_slots_ready_list(frame, now, s.min_age_ms, PROBE);
        // (Counted only if mapped whole: a step leaves the others to the ordinary pass, and an empty step would take the
        // bake's list for nothing.)
        if ready
            .iter()
            .filter(|&&index| fully_mapped(heap, index))
            .count()
            < s.min_ready
        {
            return Outcome::Empty;
        }
        if check(s, &gauge()).is_some() {
            STAT[STOPS].fetch_add(1, Relaxed);
            return Outcome::Stopped;
        }
        let before = STAT[MADE].load(Relaxed);
        if !step(state, heap, host, s) {
            STAT[BUSY].fetch_add(1, Relaxed);
            return Outcome::Busy;
        }
        if STAT[MADE].load(Relaxed) > before {
            Outcome::Made
        } else {
            Outcome::Empty
        }
    });
    result.unwrap_or(Outcome::Stopped)
}

/// One step: the bake's pass over the ready slots, on the bake's list, within the step's time and bytes. `false`: a bake
/// (or another step) holds the list; nothing was done.
fn step(
    state: &super::State,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    s: &Settings,
) -> bool {
    let began = std::time::Instant::now();
    let Ok(mut slot) = super::BAKE_UPLOAD.try_lock() else {
        return false;
    };
    let Some(gpu) = crate::host::host() else {
        return true;
    };
    if slot.is_none() {
        match gpu.new_list() {
            Ok(list) => *slot = Some(super::BakeList(list)),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for the idle texture helper");
                return true;
            }
        }
    }
    let Some(super::BakeList(bake_list)) = slot.as_ref() else {
        return true;
    };
    let mut sync = super::BakeSync {
        publish: Vec::new(),
        keep: Vec::new(),
        ahead: Vec::new(),
        chunks: None,
        bytes: 0,
        shards: None,
    };
    // The chunk ring of `VICTORY_BAKE_CHUNK`, with `VICTORY_BAKE_NOWAIT`'s publication, when they are on: the same path.
    sync.chunks = crate::bake_chunks::chunk_bytes().and_then(crate::bake_chunks::begin);
    let list: &super::HostList = match sync.chunks.as_ref() {
        // SAFETY: as in `State::early_textures`: the chunker's first list does not move until it is sealed by
        // `heap_textures`, and this reference is not used after the pass.
        Some(chunks) => unsafe { &*chunks.current_list() },
        None => bake_list,
    };
    let _in_step = InStep::enter();
    super::PASS_BUDGET.set(Some((s.step_ms, s.step_bytes, false)));
    let _ = state.heap_textures(list, heap, host, Some(&mut sync));
    super::PASS_BUDGET.set(None);
    // The slots are not published as their chunk goes on the queue (the lane runs: a slot's descriptor must not be written
    // while a list that indexes it may be on the card): they are shown when the submissions begun by now have finished
    // (`HostHeap::texture_slot_flip_after`, the flips of `show_after`).
    let mut shown = take_held();
    if let Some(mut chunks) = sync.chunks.take() {
        shown.extend(chunks.finish(
            std::mem::take(&mut sync.publish),
            std::mem::take(&mut sync.keep),
        ));
        crate::bake_chunks::keep(chunks.into_lists());
    } else if bake_list.has_recorded_work() {
        bake_list.close();
        gpu.execute_sync_internal(bake_list);
        bake_list.reset();
    } else if !sync.publish.is_empty() {
        crate::host::settle_for_fence();
    }
    shown.append(&mut sync.publish);
    let after = crate::host::submissions().0;
    for (index, handle, key) in shown {
        host.texture_slot_flip_after(index, handle, key, after);
    }
    host.texture_views_remade();
    host.texture_slots_flip();
    drop(sync.keep);
    STAT[STEPS].fetch_add(1, Relaxed);
    STAT[LONGEST_US].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh(age_ms: u64) -> Candidate {
        Candidate {
            age_ms,
            uploaded: false,
            blank: false,
            resting: false,
        }
    }

    #[test]
    fn a_slot_is_ready_when_the_title_has_left_it_alone_long_enough() {
        let s = Settings::default();
        assert!(
            !ready(fresh(0), s.min_age_ms),
            "an age that is not known is not ready"
        );
        assert!(!ready(fresh(1_499), s.min_age_ms));
        assert!(ready(fresh(1_500), s.min_age_ms));
        assert!(ready(fresh(60_000), s.min_age_ms));
    }

    #[test]
    fn a_slot_made_blank_or_resting_is_not_ready_however_old() {
        let old = fresh(9_000);
        assert!(ready(old, 1_500));
        assert!(!ready(
            Candidate {
                uploaded: true,
                ..old
            },
            1_500
        ));
        assert!(!ready(Candidate { blank: true, ..old }, 1_500));
        assert!(
            !ready(
                Candidate {
                    resting: true,
                    ..old
                },
                1_500
            ),
            "looked at less than the gap ago"
        );
    }

    #[test]
    fn a_slot_the_title_writes_again_is_ready_again_only_after_the_age() {
        // (The queue stamps a rewritten slot with the moment of the write: its age starts over.)
        let min = 1_500;
        let (written, now) = (10_000u64, 10_400u64);
        assert!(!ready(fresh(now - written), min));
        assert!(ready(fresh(now + 1_200 - written), min));
    }

    #[test]
    fn a_source_is_made_only_after_two_equal_sights_a_gap_apart_and_zeros_are_never_made() {
        let gap = SIGHT_GAP_MS;
        // The first sight only notes it.
        let (go, seen, touch) = sight((0, 0), 77, false, 1_000);
        assert_eq!((go, seen, touch), (false, (77, 1_000), false));
        // The same print too soon: wait, and keep the first moment.
        let (go, seen2, touch) = sight(seen, 77, false, 1_000 + gap - 1);
        assert_eq!((go, seen2, touch), (false, (77, 1_000), false));
        // The same print the gap after: go.
        let (go, seen3, touch) = sight(seen, 77, false, 1_000 + gap);
        assert_eq!((go, seen3, touch), (true, (77, 1_000), false));
        // A print that moved: the age starts over and the sight begins again.
        let (go, seen4, touch) = sight(seen, 78, false, 1_000 + 5 * gap);
        assert_eq!((go, seen4, touch), (false, (78, 1_000 + 5 * gap), true));
        // Zeros: never, the age starts over and nothing is remembered, however many sights.
        let (go, seen5, touch) = sight(seen, 0, true, 1_000 + 9 * gap);
        assert_eq!((go, seen5, touch), (false, (0, 0), true));
        let (go, _, _) = sight(seen5, 0, true, 1_000 + 30 * gap);
        assert!(!go);
    }

    fn room() -> Gauge {
        Gauge {
            vram_budget: 7_200 << 20,
            vram_used: 5_000 << 20,
            staging_live: 100 << 20,
            outstanding: 0,
            ram_pressed: false,
        }
    }

    #[test]
    fn a_step_is_made_when_every_line_has_room() {
        assert_eq!(check(&Settings::default(), &room()), None);
    }

    #[test]
    fn the_card_line_stops_a_step_counting_the_steps_own_bytes() {
        let s = Settings::default();
        // 92 % of 7,200 MB is 6,624 MB (by hundredths of the budget); the step makes up to 16 MB.
        let line = 7_200u64 << 20;
        let line = line / 100 * s.vram_pct;
        let mut g = room();
        g.vram_used = line - s.step_bytes;
        assert_eq!(check(&s, &g), None);
        g.vram_used = line - s.step_bytes + 1;
        assert_eq!(check(&s, &g), Some(Stop::Vram));
        // The card the system does not tell of is a stop.
        g.vram_budget = 0;
        assert_eq!(check(&s, &g), Some(Stop::Vram));
    }

    #[test]
    fn staging_the_ram_governor_and_the_made_but_unclaimed_bytes_stop_a_step() {
        let s = Settings::default();
        let mut g = room();
        g.staging_live = s.staging_bytes;
        assert_eq!(check(&s, &g), Some(Stop::Staging));
        let mut g = room();
        g.outstanding = s.outstanding_bytes - s.step_bytes + 1;
        assert_eq!(check(&s, &g), Some(Stop::Outstanding));
        g.outstanding = s.outstanding_bytes - s.step_bytes;
        assert_eq!(check(&s, &g), None);
        let mut g = room();
        g.ram_pressed = true;
        assert_eq!(
            check(&s, &g),
            Some(Stop::Ram),
            "the governor wins over a card with room"
        );
    }

    #[test]
    fn the_gate_wants_an_idle_lane_and_few_translators() {
        let s = Settings::default();
        assert!(gate(&s, 50, 1));
        assert!(
            !gate(&s, 49, 1),
            "a busy lane is not idle however few translators work"
        );
        assert!(
            !gate(&s, 100, 2),
            "translators at work are not free however idle the lane"
        );
        assert!(!gate(&s, 0, 6));
    }

    #[test]
    fn the_settings_read_numbers_and_ignore_the_rest() {
        let s = Settings::from(|name| match name {
            "VICTORY_TEX_AHEAD_MIN_AGE_MS" => Some("800".into()),
            "VICTORY_TEX_AHEAD_STEP_MB" => Some("4".into()),
            "VICTORY_TEX_AHEAD_VRAM_PCT" => Some("250".into()),
            "VICTORY_TEX_AHEAD_STEP_MS" => Some("many".into()),
            _ => None,
        });
        assert_eq!(s.min_age_ms, 800);
        assert_eq!(s.step_bytes, 4 << 20);
        assert_eq!(s.vram_pct, 100, "a percent is at most 100");
        assert_eq!(s.step_ms, Settings::default().step_ms);
        assert_eq!(Settings::from(|_| None), Settings::default());
    }

    /// The book of the made slots is process-wide: one test follows it through.
    #[test]
    fn a_slot_made_again_after_a_step_is_a_waste_whoever_found_it_changed_and_a_bake_credits_once()
    {
        let value = |i: usize| STAT[i].load(Relaxed);
        let (found0, wasted0, made0) = (value(FOUND), value(WASTED), value(MADE));
        OUTSTANDING.store(0, Relaxed);
        *MADE_SLOTS.lock().unwrap() = None;
        MADE_LEN.store(0, Relaxed);
        {
            let _step = InStep::enter();
            for index in 100..110 {
                uploaded(index, 2 << 20, false);
            }
        }
        assert!(tracking());
        assert!(!active());
        assert_eq!(OUTSTANDING.load(Relaxed), 20 << 20);
        assert_eq!(value(MADE) - made0, 10);
        // A pass that is no step makes slot 101 again (a look, a notice, the write watch found it changed): one waste, and
        // the slot leaves the book (it is the ordinary pass's now). A slot nobody made ahead is no waste.
        uploaded(101, 2 << 20, false);
        uploaded(777, 2 << 20, false);
        assert_eq!(value(WASTED) - wasted0, 1);
        assert_eq!(OUTSTANDING.load(Relaxed), 18 << 20);
        // The bake credits the nine that are left, once; the entries stay.
        bake_began();
        assert_eq!(value(FOUND) - found0, 9);
        assert_eq!(OUTSTANDING.load(Relaxed), 0);
        bake_began();
        assert_eq!(value(FOUND) - found0, 9, "a second bake finds nothing new");
        assert!(tracking(), "a credited slot is still followed");
        // The title changes a credited slot after the bake: made again, a waste that the veto sees.
        uploaded(105, 2 << 20, false);
        assert_eq!(value(WASTED) - wasted0, 2);
        assert_eq!(
            OUTSTANDING.load(Relaxed),
            0,
            "a credited entry's bytes were not outstanding"
        );
        // A step that makes a slot again (a notice made it ready again) is a waste too, and its new entry is outstanding.
        {
            let _step = InStep::enter();
            uploaded(106, 3 << 20, false);
        }
        assert_eq!(value(WASTED) - wasted0, 3);
        assert_eq!(OUTSTANDING.load(Relaxed), 3 << 20);
    }

    #[test]
    fn slots_of_a_steps_chunks_are_held_until_the_step_shows_them() {
        let _step = InStep::enter();
        hold(vec![(1, 10, 11), (2, 20, 21)]);
        hold(vec![(3, 30, 31)]);
        assert_eq!(take_held(), vec![(1, 10, 11), (2, 20, 21), (3, 30, 31)]);
        assert!(take_held().is_empty());
    }
}

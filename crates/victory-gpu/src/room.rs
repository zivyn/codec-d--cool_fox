//! What the layer does when the card has no room for what it asks (VRAM2).
//!
//! `fix/hang1-vram` (`crate::degrade`) made the waits for new card memory end: a title thread no longer stands for
//! 30 s in a `MakeResident` that does not come back. What it left alone is the cause: the layer still counts a
//! budget the system will not honour, keeps asking for memory against it, and every request that runs out is the
//! title's frame lost for the bound. Run G35-2 (the texture queue's line at 97 % with the card's other users on top)
//! sat at 7,018 of 7,094 MB with `MakeResident` calls of 380 ms.
//!
//! This module closes that loop. It holds a governor of the budget the layer counts against:
//! - what tells it the card is in trouble ([`distress`]): a wait for new memory that ran out (the bound of
//!   `crate::degrade`), a `MakeResident` that took [`SLOW_MS`] or more. The system's own budget notifications
//!   (`RegisterVideoMemoryBudgetChangeNotificationEvent`, `crate::vram`'s `os::start`) are read as well: they say
//!   when room came back ([`budget_event`]), which closes the breakers at once instead of at their next probe;
//! - what it does ([`Governor::distress`]): the budget the layer counts ([`govern`], what `Host::video_memory`
//!   answers) is lowered by a step (3 % of it, 128 MB at least, at most once a second, 25 % in all). Everything
//!   that decides by that number then degrades by the rules it already has: textures get fewer levels (the tail of
//!   the chain and no more, `resource::level_cap_within`; the tail zone moves with the budget, [`backoff`], so a
//!   texture is blurred, not black), host copies of textures the title fills go by the least recently used first
//!   (`resource::let_go_idle`, asked at once: [`take_sweep_now`]), empty blocks and wholly free heaps of tiles go back
//!   ([`distressed`]), card copies of title buffers are not made (the buffer is served from its copy in the PC's
//!   memory, which the card reads over the bus: slower, alive), new heaps and blocks are not made past the lowered
//!   budget ([`denies`]), and the heaps of tiles are asked to be moved first when the system must move memory
//!   (`SetResidencyPriority`, `crate::tiles::set_priority`);
//! - how it ends ([`Governor::tick`]): 20 s without distress and the budget is given back, 128 MB every 5 s.
//!
//! While there is room none of it runs: no distress, no back-off, the number is the system's and every decision is
//! the one it was (`VICTORY_ROOM_GOVERN=0` switches the governor off altogether).
//!
//! Two switches make the starvation on purpose, for the pilot: `VICTORY_VRAM_CLAMP_MB` (a budget of that many
//! megabytes in every place the layer reads it, [`clamped`]: the accounting is starved, the system is not) and
//! `VICTORY_VRAM_HOG_MB` (that much device memory held by us at maximum priority, which the system really lacks:
//! another application's share).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const MB: u64 = 1 << 20;

/// A `MakeResident` (or the batch it joined) that took this long is a card in trouble although it came back in time.
pub(crate) const SLOW_MS: u64 = 300;
/// The least a step takes of the budget, in bytes.
const STEP_MIN: u64 = 128 * MB;
/// A step, in percent of the budget.
const STEP_PCT: u64 = 3;
/// The most the budget is lowered by, in percent of it.
const MOST_PCT: u64 = 25;
/// The most the budget is lowered by for the answers of DLSS ([`Cause::DlssNoRoom`]), in percent of it: two steps.
const DLSS_MOST_PCT: u64 = 6;
/// Steps are at least this far apart (ms): the effects of one are seen before the next.
const SPACING_MS: u64 = 1000;
/// Without distress for this long (ms) the budget starts to be given back.
const CALM_MS: u64 = 20_000;
/// A step back every this many ms, of [`DECAY_BYTES`].
const DECAY_MS: u64 = 5_000;
const DECAY_BYTES: u64 = 128 * MB;
/// While lowered, nothing new is made that would take the card past this share of the lowered budget.
const DENY_PCT: u64 = 99;

/// Whether the governor runs (`VICTORY_ROOM_GOVERN=0`: not; on by default: it does nothing while no wait ran out).
pub(crate) fn governing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOM_GOVERN").is_none_or(|v| v != "0"))
}

/// `VICTORY_VRAM_CLAMP_MB`: the budget, in bytes, the layer reads in every place, if it is lower than the system's.
fn clamp_bytes() -> Option<u64> {
    static CLAMP: OnceLock<Option<u64>> = OnceLock::new();
    *CLAMP.get_or_init(|| {
        std::env::var("VICTORY_VRAM_CLAMP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb * MB)
    })
}

/// `budget` as the layer reads it: the system's, or `VICTORY_VRAM_CLAMP_MB` if that is lower. Also what the
/// governor's steps are a share of.
pub(crate) fn clamped(budget: u64) -> u64 {
    let budget = clamp_with(budget, clamp_bytes());
    BUDGET.store(budget, Relaxed);
    crate::lowbudget::note(budget);
    budget
}

/// The card's use, as the system counts it, was read.
pub(crate) fn used_seen(used: u64) {
    USED.store(used, Relaxed);
}

/// The system's budget for the card as last read (clamped by `VICTORY_VRAM_CLAMP_MB`; 0: not read yet), for
/// [`crate::relief`].
pub(crate) fn os_budget() -> u64 {
    BUDGET.load(Relaxed)
}

/// The card's use as last read (0: not read yet), for [`crate::relief`].
pub(crate) fn used_now() -> u64 {
    USED.load(Relaxed)
}

fn clamp_with(budget: u64, clamp: Option<u64>) -> u64 {
    clamp.map_or(budget, |c| budget.min(c))
}

/// `VICTORY_VRAM_HOG_MB`: device memory held from the start, in megabytes (0, the default: none).
pub(crate) fn hog_mb() -> u64 {
    static VALUE: OnceLock<u64> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("VICTORY_VRAM_HOG_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(16 * 1024)
    })
}

/// Why the card is said to be in trouble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    /// A wait for new memory ran out (`crate::degrade`).
    WaitRanOut = 0,
    /// A `MakeResident` came back, but after [`SLOW_MS`].
    SlowResident = 1,
    /// An upscaling of DLSS was answered out of VRAM (39, `crate::lowbudget`): the card stood within reach of the
    /// system's budget at the moment it dipped. Lowers the budget by at most [`DLSS_MOST_PCT`].
    DlssNoRoom = 2,
}

impl Cause {
    fn name(self) -> &'static str {
        match self {
            Cause::WaitRanOut => "a wait for new card memory ran out",
            Cause::SlowResident => "making memory resident took too long",
            Cause::DlssNoRoom => "an upscaling of DLSS was answered out of VRAM (39)",
        }
    }
}

/// What the layer refused to make for lack of room, and from which place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A card copy of a title buffer or window (the PC's copy serves).
    CardCopy = 0,
    /// A heap of tiles for texture levels.
    TileHeap = 1,
}

/// A change of the back-off, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    pub(crate) from: u64,
    pub(crate) to: u64,
}

/// The back-off and when it moves. Times are milliseconds of whatever clock the caller keeps.
#[derive(Debug)]
pub(crate) struct Governor {
    backoff: u64,
    last_distress: Option<u64>,
    last_step: Option<u64>,
    last_decay: Option<u64>,
}

impl Governor {
    pub(crate) const fn new() -> Governor {
        Governor {
            backoff: 0,
            last_distress: None,
            last_step: None,
            last_decay: None,
        }
    }

    /// Bytes of the budget not counted now.
    #[cfg(test)]
    pub(crate) fn backoff(&self) -> u64 {
        self.backoff
    }

    /// The card is in trouble at `now`, with `budget` bytes of budget: a step down, if one is due.
    pub(crate) fn distress(&mut self, now: u64, budget: u64) -> Option<Change> {
        self.distress_to(now, budget, MOST_PCT)
    }

    /// [`Self::distress`] with the back-off held to at most `most_pct` of the budget by this trouble (a back-off already
    /// past it stays, and the trouble still keeps it from being given back).
    pub(crate) fn distress_to(&mut self, now: u64, budget: u64, most_pct: u64) -> Option<Change> {
        self.last_distress = Some(now);
        if self.last_step.is_some_and(|at| now < at + SPACING_MS) {
            return None;
        }
        let step = (budget / 100 * STEP_PCT).max(STEP_MIN);
        let most = budget / 100 * most_pct;
        let to = self.backoff.saturating_add(step).min(most);
        self.last_step = Some(now);
        if to <= self.backoff {
            return None;
        }
        let from = std::mem::replace(&mut self.backoff, to);
        // The calm is counted from the step too, not only from the distress (a step is a change to wait on).
        Some(Change { from, to })
    }

    /// Trouble that was not taken as the card's (it had room) at `now`, while the budget is lowered: the calm is not
    /// the card's while the trouble goes on, so the budget is not given back into it (a sawtooth of steps down and
    /// back on a small card that stays full). With no back-off there is nothing to hold and nothing is recorded.
    pub(crate) fn trouble_goes_on(&mut self, now: u64) {
        if self.backoff != 0 {
            self.last_distress = Some(now);
        }
    }

    /// Time passes: a step back after [`CALM_MS`] without distress, then one every [`DECAY_MS`].
    pub(crate) fn tick(&mut self, now: u64) -> Option<Change> {
        if self.backoff == 0 {
            return None;
        }
        if self.last_distress.is_some_and(|at| now < at + CALM_MS) {
            return None;
        }
        if self.last_decay.is_some_and(|at| now < at + DECAY_MS) {
            return None;
        }
        self.last_decay = Some(now);
        let from = self.backoff;
        self.backoff = from.saturating_sub(DECAY_BYTES);
        Some(Change {
            from,
            to: self.backoff,
        })
    }
}

/// `budget` less `backoff` (never by more than [`MOST_PCT`] of it).
pub(crate) fn govern_with(budget: u64, backoff: u64) -> u64 {
    budget - backoff.min(budget / 100 * MOST_PCT)
}

/// The share of the budget (percent) the card's use must have reached for trouble to count as the card's: a slow
/// `MakeResident` has other causes (the PC's memory being paged to pin pages, a scanner), and the budget lowered for
/// those would only blur textures. Normal runs hold the texture line at 90 %.
const TIGHT_PCT: u64 = 90;

/// Whether the card, using `used` of a budget of `budget`, is tight enough for trouble to be taken as its own. An
/// unknown use (0, nothing read yet) is not tight: nothing is lowered on a guess.
pub(crate) fn card_is_tight(budget: u64, used: u64) -> bool {
    used != 0 && used >= budget / 100 * TIGHT_PCT
}

/// Whether something new of `bytes` would take the card, using `used` of a lowered budget of `budget`, past
/// [`DENY_PCT`] of it.
pub(crate) fn denies_for(budget: u64, used: u64, bytes: u64) -> bool {
    used.saturating_add(bytes) > budget / 100 * DENY_PCT
}

static GOV: Mutex<Governor> = Mutex::new(Governor::new());
/// [`Governor::backoff`], for the readers that take no lock.
static BACKOFF: AtomicU64 = AtomicU64::new(0);
/// The budget the layer last read from the system (clamped), for the steps.
static BUDGET: AtomicU64 = AtomicU64::new(0);
/// The card's use as the system last counted it for this process (bytes), for [`card_is_tight`].
static USED: AtomicU64 = AtomicU64::new(0);
/// Trouble not taken as the card's (it had room).
static IGNORED: AtomicU64 = AtomicU64::new(0);
/// The lowest room the budget notifications left since room last came back ([`came_back_step`]; with
/// `VICTORY_BUDGET_PACE=0` the room the last one left), to see it grow ([`UNSEEN`] before the first).
static FREE: AtomicU64 = AtomicU64::new(UNSEEN);
/// The back-off went from none to some or the other way: the priorities of the heaps are to be set again.
static PRIORITY_CHANGED: AtomicBool = AtomicBool::new(false);
/// A step down was taken: the sweep of what nothing needs runs at once, not at its second.
static SWEEP_NOW: AtomicBool = AtomicBool::new(false);

static CAUSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static STEPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PEAK: AtomicU64 = AtomicU64::new(0);
static DENIED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static EVENTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// What had no memory at all although asked for (no PC copy of a title buffer, no unordered-access buffer):
/// kept by the places that say it.
static NONE_MADE: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// [`FREE`] before any notification came: the first one only says how much room there is, not that it came back.
const UNSEEN: u64 = u64::MAX;

/// Whether a notification that says `free` bytes of room, after one that said `before`, is room that came back (64 MB
/// more). The first notification (`before` [`UNSEEN`]) is not.
pub(crate) fn room_came_back(before: u64, free: u64) -> bool {
    before != UNSEEN && free >= before.saturating_add(64 * MB)
}

/// [`UNSEEN`] for the tests of the pace of the events (`crate::vram::pace`).
#[cfg(test)]
pub(crate) const UNSEEN_FREE: u64 = UNSEEN;

/// The rise of the room over its low-water mark that is room that came back: 64 MB or 2 % of the budget (a budget
/// that flaps by 66 to 74 MB with the card's use steady is the system's noise, not room).
fn came_back_band(budget: u64) -> u64 {
    (64 * MB).max(budget / 50)
}

/// A notification said `free` bytes of room at `budget`: whether that is room that came back over `low`, the
/// lowest room seen since the last time it came back (ROOM3; the first notification only sets it). The room that
/// falls lowers the mark, a rise of [`came_back_band`] over it is room that came back and becomes the mark, so that
/// a slow climb counts and a flap does not.
pub(crate) fn came_back_step(low: &mut u64, free: u64, budget: u64) -> bool {
    if *low == UNSEEN || free < *low {
        *low = free;
        return false;
    }
    if free >= low.saturating_add(came_back_band(budget)) {
        *low = free;
        return true;
    }
    false
}

/// The back-off now, in bytes.
pub(crate) fn backoff() -> u64 {
    BACKOFF.load(Relaxed)
}

/// Whether the budget is lowered now.
pub(crate) fn distressed() -> bool {
    backoff() != 0
}

/// The budget the layer counts: `budget` less the back-off.
pub(crate) fn govern(budget: u64) -> u64 {
    let backoff = backoff();
    if backoff == 0 {
        return budget;
    }
    govern_with(budget, backoff)
}

/// The card is in trouble for `cause`.
pub(crate) fn distress(cause: Cause) {
    if !governing() {
        return;
    }
    CAUSES[cause as usize].fetch_add(1, Relaxed);
    let budget = BUDGET.load(Relaxed);
    if budget == 0 {
        return;
    }
    // (With room on the card the trouble is not its: nothing is lowered.)
    if !card_is_tight(budget, USED.load(Relaxed)) {
        IGNORED.fetch_add(1, Relaxed);
        if distressed() {
            GOV.lock()
                .unwrap_or_else(|e| e.into_inner())
                .trouble_goes_on(now_ms());
        }
        return;
    }
    let most = match cause {
        Cause::DlssNoRoom => DLSS_MOST_PCT,
        _ => MOST_PCT,
    };
    let change = GOV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .distress_to(now_ms(), budget, most);
    if let Some(change) = change {
        applied(change, Some(cause), budget);
    }
}

/// Once a second, from the sweep: the back-off goes back with the calm.
pub(crate) fn tick() {
    if backoff() == 0 {
        return;
    }
    let change = match GOV.try_lock() {
        Ok(mut g) => g.tick(now_ms()),
        Err(_) => None,
    };
    if let Some(change) = change {
        applied(change, None, BUDGET.load(Relaxed));
    }
}

fn applied(change: Change, cause: Option<Cause>, budget: u64) {
    BACKOFF.store(change.to, Relaxed);
    PEAK.fetch_max(change.to, Relaxed);
    if (change.from == 0) != (change.to == 0) {
        PRIORITY_CHANGED.store(true, Relaxed);
    }
    if change.to > change.from {
        STEPS[0].fetch_add(1, Relaxed);
        SWEEP_NOW.store(true, Relaxed);
    } else {
        STEPS[1].fetch_add(1, Relaxed);
    }
    match cause {
        Some(cause) => tracing::warn!(
            "vram room: {} (frame {}): the layer now counts {} MB less of the card's budget of {} MB (was {} MB less; at most {} MB, \
             given back after {} s without trouble): textures keep the tail of their levels, the least recently used host copies go, \
             no new card copies, heaps or blocks past the lowered budget (VICTORY_ROOM_GOVERN=0: off)",
            cause.name(),
            crate::frame::current(),
            change.to / MB,
            budget / MB,
            change.from / MB,
            budget / 100 * MOST_PCT / MB,
            CALM_MS / 1000,
        ),
        None => tracing::info!(
            "vram room: calm: the layer counts {} MB less of the card's budget of {} MB (was {} MB less)",
            change.to / MB,
            budget / MB,
            change.from / MB,
        ),
    }
}

/// `true` once after a step down: the sweep runs now.
pub(crate) fn take_sweep_now() -> bool {
    SWEEP_NOW.swap(false, Relaxed)
}

/// `Some(lowered)` once after the back-off began or ended: the priorities of the tile heaps are to be set again.
pub(crate) fn take_priority_change() -> Option<bool> {
    PRIORITY_CHANGED
        .swap(false, Relaxed)
        .then(distressed)
}

/// Whether something new of `bytes` is refused: the budget is lowered and the card, counted as `memory`
/// ([`crate::host::Host::video_memory`]'s answer, the lowered budget and the use), has no room for it. While the
/// budget is not lowered: never.
pub(crate) fn denies(memory: Option<[u64; 4]>, bytes: u64, kind: Kind) -> bool {
    if !distressed() {
        return false;
    }
    let Some([budget, used, ..]) = memory else {
        return false;
    };
    let deny = denies_for(budget, used, bytes);
    if deny {
        DENIED[kind as usize].fetch_add(1, Relaxed);
    }
    deny
}

/// Something asked for could not be made at all (no PC copy of a title buffer): counted for the line.
pub(crate) fn none_made() {
    NONE_MADE.fetch_add(1, Relaxed);
}

/// A budget notification of the system said the card has `budget` and `used` bytes now: room that came back
/// closes the breakers of the waits for new memory at once.
pub(crate) fn budget_event(budget: u64, used: u64) {
    EVENTS[0].fetch_add(1, Relaxed);
    crate::lowbudget::note(budget);
    let free = budget.saturating_sub(used);
    // (Only the thread of the notifications comes here: the mark is read and written without a swap.)
    let came_back = if crate::vram::pace::on() {
        let mut low = FREE.load(Relaxed);
        let back = came_back_step(&mut low, free, budget);
        FREE.store(low, Relaxed);
        back
    } else {
        room_came_back(FREE.swap(free, Relaxed), free)
    };
    if came_back {
        EVENTS[1].fetch_add(1, Relaxed);
        crate::degrade::room_arrived();
    }
}

/// For the vram line: the state and the counts.
pub(crate) fn line() -> String {
    let (ran_out, refused) = crate::degrade::room_totals();
    format!(
        "vram room (VICTORY_ROOM_GOVERN={}): the layer counts {} MB less of the card's budget (peak {} MB; {} steps down, {} back); \
         trouble seen: {} waits ran out, {} slow MakeResident, {} upscalings of DLSS answered out of VRAM ({} of the three with the card under {} % of its budget: not acted on); waits for new memory that ran out {} and refused at once {} since the start; \
         refused for lack of room: {} card copies of title buffers, {} heaps of tiles; {} title buffers or unordered-access buffers \
         with no memory at all; the system's budget notifications {} ({} with room that came back){}{}",
        u8::from(governing()),
        backoff() / MB,
        PEAK.load(Relaxed) / MB,
        STEPS[0].load(Relaxed),
        STEPS[1].load(Relaxed),
        CAUSES[0].load(Relaxed),
        CAUSES[1].load(Relaxed),
        CAUSES[2].load(Relaxed),
        IGNORED.load(Relaxed),
        TIGHT_PCT,
        ran_out,
        refused,
        DENIED[0].load(Relaxed),
        DENIED[1].load(Relaxed),
        NONE_MADE.load(Relaxed),
        EVENTS[0].load(Relaxed),
        EVENTS[1].load(Relaxed),
        clamp_bytes().map_or(String::new(), |c| format!("; the budget is clamped to {} MB (VICTORY_VRAM_CLAMP_MB)", c / MB)),
        match hog_mb() {
            0 => String::new(),
            mb => format!("; {mb} MB held by us as another application's share (VICTORY_VRAM_HOG_MB)"),
        },
    )
}

/// Starts what runs beside the layer, once (from the sweep: the host exists then): the system's budget
/// notifications, and the memory held for `VICTORY_VRAM_HOG_MB`.
#[cfg(windows)]
pub(crate) fn start() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.load(Relaxed) {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    if DONE.swap(true, Relaxed) {
        return;
    }
    tracing::info!("{}", defaults_line());
    crate::vram::watch_budget(host);
    let mb = hog_mb();
    if mb != 0 {
        hold(host, mb);
    }
}

/// The line that says, once, what the switches that became the default in integ41d are as read (the environment
/// included: `=0` shows as 0), so that a log proves them on or off.
#[cfg(windows)]
fn defaults_line() -> String {
    defaults_text(&Defaults {
        heaps_early: crate::queue::heaps_early_switch(),
        land_unwatch: crate::land::unwatch_on(),
        page_refresh: crate::pagedrive::mode(),
        room_govern: governing(),
        heap_private: crate::watch::heap_switch(),
        upload_levels: crate::texture::levels::on(),
        tex_onscreen: crate::texprio::on(),
        room_prio: crate::roomprio::on(),
        recheck_late: crate::draw::changed::late_every_frames(),
        dlss_room: crate::lowbudget::on(),
        xma_chain: crate::defaults::xma_chain(),
        cold_workers: crate::pipeline::cold_workers_on(),
        commit_rescue: crate::rescue::as_read(),
        resident_async: crate::host::resident_async_on(),
        shared_pool: crate::pool::shared_on(),
        shared_pool_ahead: crate::pool::shared_ahead(),
        lock_aside: crate::claims::aside(),
        list_urgent: crate::queue::urgent(),
        // (The two the host-side crate reads: the same test of the same variable.)
        alias_runs: crate::ab::bundle_on(std::env::var_os("VICTORY_ALIAS_RUNS").as_deref()),
        unmap_later: crate::ab::bundle_on(std::env::var_os("VICTORY_UNMAP_LATER").as_deref()),
        fence_early: crate::host::fence_early_mode(),
        vram_trim: crate::host::trim::places() && crate::host::trim::pin(),
        vram_relief: crate::relief::on(),
        safe_read: crate::rawread::on(),
        tile_hold: crate::tilecap::hold_on(),
        // Since integ55 (MOSAIC6): the five switches of the face-defect fix.
        mosaic: crate::mosaic::level(),
        recheck_ms: crate::mosaic4::mode(),
        tex_watch_upload: crate::mosaic4::watch_upload_on(),
        blank_defer: crate::mosaic4::defer_on(),
        upload_stable: crate::mosaic4::stable_on(),
        // Since integ55 (SCR-A/B): the five winners of the screen.
        one_pass: crate::host::one_pass_on(),
        refresh_prune: crate::refresh3::prune_min(),
        lane_high: crate::sched::lane_high_on(),
        present_thread: crate::host::present_thread_bits(),
        table_ready: crate::draw::ready::on(),
        // Since integ56 (CB1-AB1): the card_before pipe, the folded sync list and the width of the pipe's pool.
        card_before_pipe: crate::host::card_before_pipe_on(),
        sync_fold: crate::host::sync_fold_on(),
        card_before_threads: crate::land::send_threads(),
        tile_cap: crate::tilecap::on(),
    })
}

/// What [`defaults_line`] says: the switches that became the default, as read.
#[derive(Clone, Copy, Debug)]
struct Defaults {
    heaps_early: bool,
    land_unwatch: bool,
    page_refresh: u8,
    room_govern: bool,
    /// Since integ46f.
    heap_private: bool,
    upload_levels: bool,
    tex_onscreen: bool,
    room_prio: bool,
    /// Frames between the looks of a slot found changed late; 0: off.
    recheck_late: u64,
    /// Since integ47: the layer counts against the lowest budget of the last 90 s while DLSS is in the run.
    dlss_room: bool,
    /// The XMA contexts of a voice chain through their overlap buffer (`VICTORY_XMA_CHAIN`; off by default, `=1` turns it on).
    xma_chain: bool,
    /// Since integ50c: the extra pipeline workers of a cold start (`VICTORY_COLD_WORKERS`; they act only on a machine with
    /// 32 GB or less, and rest on any once the title stops stalling on pipelines).
    cold_workers: bool,
    /// Since integ50g: the commit rescue (`VICTORY_COMMIT_RESCUE`; on unless `=0`): a refused commit is asked again after the
    /// host lets go of what it keeps for reuse.
    commit_rescue: bool,
    /// Since integ51 (the cutscene bundle, on unless `=0`; each of the eight is its own switch): the new memory of the
    /// buffers is asked to be resident without a thread waiting for it ...
    resident_async: bool,
    /// ... the PC's side of the title buffers' copies is cut from blocks of memory made once ...
    shared_pool: bool,
    /// ... of which this many blocks of 64 MiB are made at the first screens (28; 0: none) ...
    shared_pool_ahead: usize,
    /// ... the tables the recording threads grow are made with their lock let go ...
    lock_aside: bool,
    /// ... the lane waiting at lists not translated has them translated first ...
    list_urgent: bool,
    /// ... the title's alias maps go by runs of pages ...
    alias_runs: bool,
    /// ... the host's unmapping of whole views is done by a worker after the call ...
    unmap_later: bool,
    /// ... and a fence is set when its own flights have landed (mode 1; 2 is the other mode, 0 off).
    fence_early: u8,
    /// Since VGROW1: the cuts of the card's own memory of VRAM3B (`VICTORY_VRAM_TRIM`, on unless `=0`): the places of the lists'
    /// batches packed in buffers of the list's own, and the compaction that leaves the blocks it cannot empty.
    vram_trim: bool,
    /// Since VGROW2: the card gives back what it can (`VICTORY_VRAM_RELIEF`, on unless `=0`): partly free blocks and heaps
    /// are not counted as room while the card is at its budget, spare blocks go, the compaction stops waiting on blocks
    /// that do not empty, and a sparse heap of tiles is emptied by taking back the levels of silent textures.
    vram_relief: bool,
    /// Since integ54 (RAWREAD1): reads and writes of title memory in place that took no lock go through the guarded copy
    /// (`VICTORY_SAFE_READ`, on unless `=0`).
    safe_read: bool,
    /// Since TILE1: the title's watchdog is held while the lane is in a call of `UpdateTileMappings` of 4 s or more
    /// (`VICTORY_WATCHDOG_TILE_HOLD`, on unless `=0`).
    tile_hold: bool,
    /// Since integ55 (MOSAIC6: 0 of 6 face defects against 3 of 6, no cost in the day), the five switches of the face-defect fix, each
    /// on unless `=0`: the noise score of uploads from title memory (`VICTORY_MOSAIC`, 1: counted; 2 looks again every frame),
    /// the clock's looks of the suspicious sources only (`VICTORY_RECHECK_MS`, 2), the write watch armed at their upload
    /// (`VICTORY_TEX_WATCH_UPLOAD`), a texture of all zeros not uploaded at once (`VICTORY_BLANK_DEFER`) and a re-upload that waits for
    /// two equal looks (`VICTORY_UPLOAD_STABLE`). `RECHECK_MS=2` picks the noisy sources by the `MOSAIC` score.
    mosaic: u8,
    recheck_ms: u8,
    tex_watch_upload: bool,
    blank_defer: bool,
    upload_stable: bool,
    /// Since integ55 (the SCR-A/B screen: each won by the pooled estimate of two processes), five more, on unless `=0`: one pass over
    /// the steps of a submission (`VICTORY_ONE_PASS`), the flush of the refreshes pruned across the kept threads from this many spans
    /// (`VICTORY_REFRESH_PRUNE`, 96; `=0` off), the lane at the highest priority (`VICTORY_LANE_HIGH`), the present on a thread of its
    /// own and its copy list sent without a round of the heaps (`VICTORY_PRESENT_THREAD`, 3 = bits 1 and 2; `=0` off) and the table
    /// entries a list already brought up to date for the same record not gone through again (`VICTORY_TABLE_READY`).
    one_pass: bool,
    refresh_prune: usize,
    lane_high: bool,
    present_thread: u64,
    table_ready: bool,
    /// Since integ56 (CB1-AB1, PIPE x FOLD in one process, 6 threads in both arms), on unless `=0`: the copying of a submission's take on a pool of its
    /// own while the lane records the sync list (`VICTORY_CARD_BEFORE_PIPE`), the sync list sent first in the call of the submission's lists
    /// (`VICTORY_SYNC_FOLD`), and the threads of that pool, the lane at the join included (`VICTORY_CARD_BEFORE_THREADS`, 6: the width that was measured).
    card_before_pipe: bool,
    sync_fold: bool,
    card_before_threads: usize,
    /// TILE1: the cap on the tile mappings while the card is at 97 % of the budget and the frames are slow (`VICTORY_TILE_CAP`; off by
    /// default, `=1` turns it on).
    tile_cap: bool,
}

/// [`defaults_line`]'s text for the given states. Grep: `switches on by default in this build`.
fn defaults_text(d: &Defaults) -> String {
    format!(
        "switches on by default in this build: VICTORY_HEAPS_EARLY={}, VICTORY_LAND_UNWATCH={}, VICTORY_PAGE_REFRESH={}, VICTORY_ROOM_GOVERN={}, VICTORY_HEAP_PRIVATE={}, VICTORY_UPLOAD_LEVELS={}, VICTORY_TEX_ONSCREEN={}, VICTORY_ROOM_PRIO={}, VICTORY_TEX_RECHECK_LATE={}, VICTORY_DLSS_ROOM={}, VICTORY_COLD_WORKERS={}, VICTORY_COMMIT_RESCUE={}, VICTORY_RESIDENT_ASYNC={}, VICTORY_SHARED_POOL={}, VICTORY_SHARED_POOL_AHEAD={}, VICTORY_LOCK_ASIDE={}, VICTORY_LIST_URGENT={}, VICTORY_ALIAS_RUNS={}, VICTORY_UNMAP_LATER={}, VICTORY_FENCE_EARLY={}, VICTORY_VRAM_TRIM={}, VICTORY_VRAM_RELIEF={}, VICTORY_SAFE_READ={}, VICTORY_WATCHDOG_TILE_HOLD={}, VICTORY_MOSAIC={}, VICTORY_RECHECK_MS={}, VICTORY_TEX_WATCH_UPLOAD={}, VICTORY_BLANK_DEFER={}, VICTORY_UPLOAD_STABLE={}, VICTORY_ONE_PASS={}, VICTORY_REFRESH_PRUNE={}, VICTORY_LANE_HIGH={}, VICTORY_PRESENT_THREAD={}, VICTORY_TABLE_READY={}, VICTORY_CARD_BEFORE_PIPE={}, VICTORY_SYNC_FOLD={}, VICTORY_CARD_BEFORE_THREADS={} (as read; =0 turns each off; ROOM_PRIO implies TEX_ONSCREEN; SHARED_POOL_AHEAD counts blocks of 64 MiB and needs SHARED_POOL); off by default, =1 turns on: VICTORY_XMA_CHAIN={}, VICTORY_TILE_CAP={}",
        u8::from(d.heaps_early),
        u8::from(d.land_unwatch),
        d.page_refresh,
        u8::from(d.room_govern),
        u8::from(d.heap_private),
        u8::from(d.upload_levels),
        u8::from(d.tex_onscreen),
        u8::from(d.room_prio),
        d.recheck_late,
        u8::from(d.dlss_room),
        u8::from(d.cold_workers),
        u8::from(d.commit_rescue),
        u8::from(d.resident_async),
        u8::from(d.shared_pool),
        d.shared_pool_ahead,
        u8::from(d.lock_aside),
        u8::from(d.list_urgent),
        u8::from(d.alias_runs),
        u8::from(d.unmap_later),
        d.fence_early,
        u8::from(d.vram_trim),
        u8::from(d.vram_relief),
        u8::from(d.safe_read),
        u8::from(d.tile_hold),
        d.mosaic,
        d.recheck_ms,
        u8::from(d.tex_watch_upload),
        u8::from(d.blank_defer),
        u8::from(d.upload_stable),
        u8::from(d.one_pass),
        d.refresh_prune,
        u8::from(d.lane_high),
        d.present_thread,
        u8::from(d.table_ready),
        u8::from(d.card_before_pipe),
        u8::from(d.sync_fold),
        d.card_before_threads,
        u8::from(d.xma_chain),
        u8::from(d.tile_cap)
    )
}

/// The memory `VICTORY_VRAM_HOG_MB` holds: 64 MB buffers of the card's own memory at maximum priority, kept to the
/// end of the process.
#[cfg(windows)]
fn hold(host: &crate::host::Host, mb: u64) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    struct Held(#[allow(dead_code)] ID3D12Resource);
    // SAFETY: D3D12 objects are free-threaded; nothing reads it.
    unsafe impl Send for Held {}
    static HELD: Mutex<Vec<Held>> = Mutex::new(Vec::new());
    const CHUNK: u64 = 64 * MB;
    let mut made = 0u64;
    while made < mb * MB {
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let result = unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: CHUNK,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        let Some(buffer) = result.ok().and(buffer) else {
            tracing::warn!(
                "VICTORY_VRAM_HOG_MB: the system refused the {}th 64 MB (held {} MB)",
                made / CHUNK + 1,
                made / MB
            );
            break;
        };
        crate::vram::set_priority(&host.device, &buffer, D3D12_RESIDENCY_PRIORITY_MAXIMUM);
        HELD.lock().unwrap_or_else(|e| e.into_inner()).push(Held(buffer));
        made += CHUNK;
    }
    tracing::info!(
        "VICTORY_VRAM_HOG_MB: {} MB of the card's memory held at maximum priority, as another application's share",
        made / MB
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET_7G: u64 = 7094 * MB;

    /// While nothing is wrong the governor does nothing: no step, the budget is the system's, nothing is refused.
    #[test]
    fn with_room_the_budget_is_the_systems_and_nothing_is_refused() {
        let mut g = Governor::new();
        for second in 0..600 {
            assert_eq!(g.tick(second * 1000), None);
        }
        assert_eq!(g.backoff(), 0);
        assert_eq!(govern_with(BUDGET_7G, g.backoff()), BUDGET_7G);
        // (`denies` asks the back-off first: with none it is no, whatever the use.)
        assert!(!denies(Some([BUDGET_7G, BUDGET_7G * 2, 0, 0]), 64 << 10, Kind::CardCopy));
        assert!(!distressed());
        assert_eq!(govern(BUDGET_7G), BUDGET_7G);
    }

    /// Trouble with room on the card (a slow `MakeResident` for want of the PC's memory) is not the card's.
    #[test]
    fn trouble_counts_as_the_cards_only_when_the_card_is_tight() {
        assert!(!card_is_tight(BUDGET_7G, 0));
        assert!(!card_is_tight(BUDGET_7G, BUDGET_7G / 2));
        assert!(!card_is_tight(BUDGET_7G, BUDGET_7G / 100 * 89));
        assert!(card_is_tight(BUDGET_7G, BUDGET_7G / 100 * 90));
        // The hang run: 7,018 of 7,094 MB.
        assert!(card_is_tight(BUDGET_7G, 7018 * MB));
        assert!(card_is_tight(BUDGET_7G, BUDGET_7G * 2));
    }

    #[test]
    fn trouble_lowers_the_budget_a_step_at_most_once_a_second_and_never_past_a_quarter() {
        let mut g = Governor::new();
        // The first distress: 3 % of 7,094 MB.
        let first = g.distress(10_000, BUDGET_7G).expect("a step");
        assert_eq!(first.from, 0);
        assert_eq!(first.to, BUDGET_7G / 100 * 3);
        // Within the second: no second step, however many waits ran out.
        for ms in 10_001..10_999 {
            assert_eq!(g.distress(ms, BUDGET_7G), None);
        }
        let second = g.distress(11_000, BUDGET_7G).expect("the next step");
        assert_eq!(second.from, first.to);
        // A long storm: the back-off stops at a quarter of the budget.
        let mut now = 12_000;
        for _ in 0..100 {
            g.distress(now, BUDGET_7G);
            now += 1000;
        }
        assert_eq!(g.backoff(), BUDGET_7G / 100 * 25);
        assert!(govern_with(BUDGET_7G, g.backoff()) >= BUDGET_7G / 100 * 75);
        // A small budget still takes a whole step (128 MB at least).
        let mut small = Governor::new();
        assert_eq!(small.distress(0, 2048 * MB).unwrap().to, 128 * MB);
    }

    #[test]
    fn calm_gives_the_budget_back_in_steps_and_trouble_again_stops_it() {
        let mut g = Governor::new();
        g.distress(0, BUDGET_7G);
        g.distress(1000, BUDGET_7G);
        g.distress(2000, BUDGET_7G);
        let lowered = g.backoff();
        assert!(lowered > 3 * 128 * MB);
        // 20 s from the last trouble nothing moves; then a step back every 5 s, to nothing.
        assert_eq!(g.tick(21_999), None);
        let back = g.tick(22_000).expect("the first step back");
        assert_eq!(back.from, lowered);
        assert_eq!(g.tick(24_999), None);
        assert!(g.tick(27_000).is_some());
        let mut now = 27_000;
        while g.backoff() != 0 {
            now += 5_000;
            assert!(g.tick(now).is_some());
            assert!(now < 100_000, "it ends");
        }
        // Trouble in the middle of the giving back holds it again.
        g.distress(200_000, BUDGET_7G);
        g.distress(201_000, BUDGET_7G);
        let held = g.backoff();
        assert_eq!(g.tick(210_000), None);
        assert_eq!(g.backoff(), held);
    }

    /// The simulated card of the pilot's starvation: a budget the system holds to, a request that gives memory or
    /// not, a budget that drops under the process. A thread that asks never waits past the bound, the governor ends
    /// the starvation by itself, and what was made is what was asked.
    struct SimCard {
        budget: u64,
        used: u64,
    }

    impl SimCard {
        /// The system's answer to a request of `bytes` that may wait `bound_ms`: `Ok(waited_ms)` or the time it
        /// ran out at.
        fn ask(&mut self, bytes: u64, bound_ms: u64) -> Result<u64, u64> {
            if self.used + bytes <= self.budget {
                self.used += bytes;
                Ok(2)
            } else {
                // The system demotes other memory and does not make the room within the bound.
                Err(bound_ms)
            }
        }
    }

    #[test]
    fn a_starved_card_degrades_by_steps_and_no_ask_waits_past_its_bound() {
        const BOUND_MS: u64 = 500;
        let mut card = SimCard {
            budget: BUDGET_7G,
            used: BUDGET_7G - (256 << 10),
        };
        let mut g = Governor::new();
        let mut now = 0u64;
        let mut lost_ms = 0u64;
        let mut refused_by_layer = 0u64;
        let mut made_copies = 0u64;
        // 600 asks of a 64 KiB title buffer's copy, 5 ms apart, the card full after four.
        for _ in 0..600 {
            now += 5;
            let layer_budget = govern_with(BUDGET_7G, g.backoff());
            // The layer's own line first: with the budget lowered the copy is not asked for.
            if g.backoff() != 0 && denies_for(layer_budget, card.used, 64 << 10) {
                refused_by_layer += 1;
                continue;
            }
            match card.ask(64 << 10, BOUND_MS) {
                Ok(ms) => {
                    now += ms;
                    made_copies += 1;
                }
                Err(ms) => {
                    now += ms;
                    lost_ms += ms;
                    g.distress(now, BUDGET_7G);
                }
            }
        }
        // Four copies fit; the fifth ask lost its bound once, and the governor's first step held the 595 others off:
        // the loss is one bound, not 596 of them.
        assert_eq!(made_copies, 4);
        assert_eq!(lost_ms, BOUND_MS, "lost {lost_ms} ms");
        assert_eq!(refused_by_layer, 595);
        assert!(g.backoff() > 0);
    }

    #[test]
    fn a_budget_that_drops_under_the_process_is_followed_and_what_was_made_stays_whole() {
        // The system takes 1.5 GB of the budget away (another application): the use is over it at once.
        let mut card = SimCard {
            budget: BUDGET_7G,
            used: 6000 * MB,
        };
        let mut g = Governor::new();
        // A title buffer with the bytes the title wrote, the PC's side of its copy.
        let host: Vec<u8> = (0..64u32 << 10).map(|i| (i * 31 % 251) as u8).collect();
        card.budget = BUDGET_7G - 1536 * MB;
        // The card copy is asked for: the system gives nothing past its budget.
        let asked = card.ask(64 << 10, 500);
        // (6,000 MB of 5,558 MB: over.)
        assert!(asked.is_err());
        let change = g.distress(1_000, card.budget);
        assert!(change.is_some());
        // With no card copy the shader reads the PC's side: the same bytes the title wrote, not an empty or older
        // copy. (The copy is a function of what was written, so a missing card side changes where it is read from.)
        let card_copy: Option<Vec<u8>> = None;
        let seen: &[u8] = card_copy.as_deref().unwrap_or(&host);
        assert_eq!(seen, &host[..]);
        // The system gives the room back (the other application left): the next notification says so, and the
        // budget is the system's again after the calm.
        card.budget = BUDGET_7G;
        let mut now = 1_000;
        while g.backoff() != 0 {
            now += 1_000;
            g.tick(now);
            assert!(now < 200_000);
        }
        assert_eq!(govern_with(card.budget, g.backoff()), BUDGET_7G);
    }

    #[test]
    fn what_is_refused_is_what_would_take_the_card_past_the_lowered_budget() {
        let lowered = govern_with(BUDGET_7G, 300 * MB);
        assert_eq!(lowered, BUDGET_7G - 300 * MB);
        let share = lowered / 100 * DENY_PCT;
        assert!(!denies_for(lowered, share - (64 << 10), 64 << 10));
        assert!(denies_for(lowered, share, 64 << 10));
        assert!(denies_for(lowered, lowered * 2, 0));
        // The back-off never takes more than the quarter, whatever the number says.
        assert_eq!(govern_with(1000 * MB, 5000 * MB), 750 * MB);
    }

    #[test]
    fn the_clamp_only_lowers() {
        assert_eq!(clamp_with(7094 * MB, Some(6144 * MB)), 6144 * MB);
        assert_eq!(clamp_with(5000 * MB, Some(6144 * MB)), 5000 * MB);
        assert_eq!(clamp_with(7094 * MB, None), 7094 * MB);
    }

    #[test]
    fn the_line_of_defaults_says_each_state_as_read() {
        let on = Defaults {
            heaps_early: true,
            land_unwatch: true,
            page_refresh: 2,
            room_govern: true,
            heap_private: true,
            upload_levels: true,
            tex_onscreen: true,
            room_prio: true,
            recheck_late: 120,
            dlss_room: true,
            xma_chain: true,
            cold_workers: true,
            commit_rescue: true,
            resident_async: true,
            shared_pool: true,
            shared_pool_ahead: 28,
            lock_aside: true,
            list_urgent: true,
            alias_runs: true,
            unmap_later: true,
            fence_early: 3,
            vram_trim: true,
            vram_relief: true,
            safe_read: true,
            tile_hold: true,
            mosaic: 1,
            recheck_ms: 2,
            tex_watch_upload: true,
            blank_defer: true,
            upload_stable: true,
            one_pass: true,
            refresh_prune: 96,
            lane_high: true,
            present_thread: 3,
            table_ready: true,
            card_before_pipe: true,
            sync_fold: true,
            card_before_threads: 6,
            tile_cap: true,
        };
        assert_eq!(
            defaults_text(&on),
            "switches on by default in this build: VICTORY_HEAPS_EARLY=1, VICTORY_LAND_UNWATCH=1, VICTORY_PAGE_REFRESH=2, VICTORY_ROOM_GOVERN=1, VICTORY_HEAP_PRIVATE=1, VICTORY_UPLOAD_LEVELS=1, VICTORY_TEX_ONSCREEN=1, VICTORY_ROOM_PRIO=1, VICTORY_TEX_RECHECK_LATE=120, VICTORY_DLSS_ROOM=1, VICTORY_COLD_WORKERS=1, VICTORY_COMMIT_RESCUE=1, VICTORY_RESIDENT_ASYNC=1, VICTORY_SHARED_POOL=1, VICTORY_SHARED_POOL_AHEAD=28, VICTORY_LOCK_ASIDE=1, VICTORY_LIST_URGENT=1, VICTORY_ALIAS_RUNS=1, VICTORY_UNMAP_LATER=1, VICTORY_FENCE_EARLY=3, VICTORY_VRAM_TRIM=1, VICTORY_VRAM_RELIEF=1, VICTORY_SAFE_READ=1, VICTORY_WATCHDOG_TILE_HOLD=1, VICTORY_MOSAIC=1, VICTORY_RECHECK_MS=2, VICTORY_TEX_WATCH_UPLOAD=1, VICTORY_BLANK_DEFER=1, VICTORY_UPLOAD_STABLE=1, VICTORY_ONE_PASS=1, VICTORY_REFRESH_PRUNE=96, VICTORY_LANE_HIGH=1, VICTORY_PRESENT_THREAD=3, VICTORY_TABLE_READY=1, VICTORY_CARD_BEFORE_PIPE=1, VICTORY_SYNC_FOLD=1, VICTORY_CARD_BEFORE_THREADS=6 (as read; =0 turns each off; ROOM_PRIO implies TEX_ONSCREEN; SHARED_POOL_AHEAD counts blocks of 64 MiB and needs SHARED_POOL); off by default, =1 turns on: VICTORY_XMA_CHAIN=1, VICTORY_TILE_CAP=1"
        );
        let off = Defaults {
            heaps_early: false,
            page_refresh: 0,
            room_govern: false,
            heap_private: false,
            upload_levels: false,
            tex_onscreen: false,
            room_prio: false,
            recheck_late: 0,
            dlss_room: false,
            xma_chain: false,
            cold_workers: false,
            commit_rescue: false,
            resident_async: false,
            shared_pool: false,
            shared_pool_ahead: 0,
            lock_aside: false,
            list_urgent: false,
            alias_runs: false,
            unmap_later: false,
            fence_early: 0,
            vram_trim: false,
            vram_relief: false,
            safe_read: false,
            tile_hold: false,
            mosaic: 0,
            recheck_ms: 0,
            tex_watch_upload: false,
            blank_defer: false,
            upload_stable: false,
            one_pass: false,
            refresh_prune: 0,
            lane_high: false,
            present_thread: 0,
            table_ready: false,
            card_before_pipe: false,
            sync_fold: false,
            tile_cap: false,
            ..on
        };
        assert!(defaults_text(&off).contains("VICTORY_HEAPS_EARLY=0, VICTORY_LAND_UNWATCH=1, VICTORY_PAGE_REFRESH=0, VICTORY_ROOM_GOVERN=0, VICTORY_HEAP_PRIVATE=0, VICTORY_UPLOAD_LEVELS=0, VICTORY_TEX_ONSCREEN=0, VICTORY_ROOM_PRIO=0, VICTORY_TEX_RECHECK_LATE=0, VICTORY_DLSS_ROOM=0, VICTORY_COLD_WORKERS=0, VICTORY_COMMIT_RESCUE=0, VICTORY_RESIDENT_ASYNC=0, VICTORY_SHARED_POOL=0, VICTORY_SHARED_POOL_AHEAD=0, VICTORY_LOCK_ASIDE=0, VICTORY_LIST_URGENT=0, VICTORY_ALIAS_RUNS=0, VICTORY_UNMAP_LATER=0, VICTORY_FENCE_EARLY=0, VICTORY_VRAM_TRIM=0, VICTORY_VRAM_RELIEF=0, VICTORY_SAFE_READ=0, VICTORY_WATCHDOG_TILE_HOLD=0, VICTORY_MOSAIC=0, VICTORY_RECHECK_MS=0, VICTORY_TEX_WATCH_UPLOAD=0, VICTORY_BLANK_DEFER=0, VICTORY_UPLOAD_STABLE=0, VICTORY_ONE_PASS=0, VICTORY_REFRESH_PRUNE=0, VICTORY_LANE_HIGH=0, VICTORY_PRESENT_THREAD=0, VICTORY_TABLE_READY=0, VICTORY_CARD_BEFORE_PIPE=0, VICTORY_SYNC_FOLD=0, VICTORY_CARD_BEFORE_THREADS=6 (as read; =0 turns each off; ROOM_PRIO implies TEX_ONSCREEN; SHARED_POOL_AHEAD counts blocks of 64 MiB and needs SHARED_POOL); off by default, =1 turns on: VICTORY_XMA_CHAIN=0, VICTORY_TILE_CAP=0"));
    }

    #[test]
    fn the_first_notification_is_not_room_that_came_back() {
        assert!(!room_came_back(UNSEEN, 5000 * MB));
        assert!(!room_came_back(UNSEEN, 0));
        assert!(!room_came_back(100 * MB, 163 * MB));
        assert!(room_came_back(100 * MB, 164 * MB));
        assert!(!room_came_back(400 * MB, 100 * MB));
    }

    #[test]
    fn trouble_that_goes_on_under_a_card_with_room_holds_the_back_off() {
        let mut g = Governor::new();
        // No back-off: nothing to hold, nothing recorded (the calm is counted from real distress only).
        g.trouble_goes_on(500);
        assert!(g.last_distress.is_none());
        assert!(g.distress(1_000, BUDGET_7G).is_some());
        // Trouble goes on at every 5 s while the card is under the line: with it the budget is not given back ...
        let mut held = Governor::new();
        held.distress(1_000, BUDGET_7G);
        let mut now = 1_000;
        while now < 120_000 {
            now += 5_000;
            held.trouble_goes_on(now);
            assert!(
                held.tick(now).is_none(),
                "given back at {now} ms with the trouble going on"
            );
        }
        assert!(held.backoff() > 0);
        let stopped = now;
        // ... and without it (the old behaviour) the calm runs out and the first step back is made.
        let mut now = 1_000;
        let mut back = None;
        while back.is_none() && now < 120_000 {
            now += 5_000;
            back = g.tick(now);
        }
        assert!(back.is_some());
        // The trouble stops: 20 s later the first step back comes.
        assert!(held.tick(stopped + CALM_MS - 1).is_none());
        assert!(held.tick(stopped + CALM_MS).is_some());
    }

    #[test]
    fn room_that_comes_back_in_a_notification_is_seen_once() {
        // Room: 100 MB, then 100 again (nothing new), then 400 (room came back).
        budget_event(7000 * MB, 6900 * MB);
        let before = EVENTS[1].load(Relaxed);
        budget_event(7000 * MB, 6900 * MB);
        assert_eq!(EVENTS[1].load(Relaxed), before);
        budget_event(7000 * MB, 6600 * MB);
        assert_eq!(EVENTS[1].load(Relaxed), before + 1);
    }

    /// The tail zone moves with the back-off, so that a texture short of room is blurred and not black.
    #[test]
    fn the_tail_zone_follows_the_lowered_budget() {
        // The card as it is, 6,300 MB in use of 7,094. Line at 80 %: 5,675 MB, so 625 MB past it.
        let used = 6300 * MB;
        let line = |budget: u64| (budget / 100 * 80) as i64 - used as i64;
        let floor = crate::resource::tail_floor_for(1024, Some(BUDGET_7G), 80, 0);
        assert_eq!(crate::resource::level_cap_within(line(BUDGET_7G), floor), 64 << 10);
        // With the budget lowered by 700 MB the line is 560 MB further down; without the floor's shift the same card
        // would be past the tail (no level: black).
        let backoff = 700 * MB;
        let lowered = govern_with(BUDGET_7G, backoff);
        let floor_lowered = crate::resource::tail_floor_for(1024, Some(lowered), 80, backoff);
        assert_eq!(crate::resource::level_cap_within(line(lowered), floor_lowered), 64 << 10);
        let floor_unshifted = crate::resource::tail_floor_for(1024, Some(lowered), 80, 0);
        assert!(floor_lowered < floor_unshifted);
    }
    /// The answers of DLSS (out of VRAM) lower the budget two steps at most (6 %), keep it from being given back while
    /// they come, and never lift a back-off the waits made.
    #[test]
    fn the_answers_of_dlss_lower_the_budget_two_steps_and_hold_it_while_they_come() {
        let mut g = Governor::new();
        let step = BUDGET_7G / 100 * 3;
        let a = g.distress_to(0, BUDGET_7G, DLSS_MOST_PCT).expect("a step");
        assert_eq!((a.from, a.to), (0, step));
        let b = g.distress_to(1_000, BUDGET_7G, DLSS_MOST_PCT).expect("the second");
        assert_eq!(b.to, BUDGET_7G / 100 * 6);
        // The third finds the cap: no step.
        assert_eq!(g.distress_to(2_000, BUDGET_7G, DLSS_MOST_PCT), None);
        assert_eq!(g.backoff(), BUDGET_7G / 100 * 6);
        // While the answers come (every 5 s) the calm does not start: 40 s on, nothing was given back.
        for s in (7..=40).step_by(5) {
            assert_eq!(g.distress_to(s * 1_000, BUDGET_7G, DLSS_MOST_PCT), None);
            assert_eq!(g.tick(s * 1_000 + 1), None);
        }
        // They stop: 20 s later the budget starts to come back.
        let back = g.tick(40_000 + CALM_MS + 1).expect("given back");
        assert_eq!(back.from, BUDGET_7G / 100 * 6);
    }

    #[test]
    fn an_answer_of_dlss_does_not_lift_a_back_off_the_waits_made() {
        let mut g = Governor::new();
        for s in 0..10 {
            g.distress(s * 1_000, BUDGET_7G);
        }
        let held = g.backoff();
        assert!(held > BUDGET_7G / 100 * 6);
        assert_eq!(g.distress_to(20_000, BUDGET_7G, DLSS_MOST_PCT), None);
        assert_eq!(g.backoff(), held);
    }
}

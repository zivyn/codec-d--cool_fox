//! TILE1: the churn of tile mappings is capped while the card is full and the frames are slow, and a mapping call that does not come
//! back is not taken for the title's hang.
//!
//! CRASH53 (two of some 96 long rows, G53-2 and LEV49-CHK-1): the lane (`victory-submit`) stood in the kernel inside
//! `ID3D12CommandQueue::UpdateTileMappings` (`NtGdiDdDDIUpdateGpuVirtualAddress`) for more than 30 s, with the card at 98 % of the
//! system's budget, frames of 120 ms to 1.2 s and the System process paging for some 80 s before. Everything queues behind the lane,
//! and the title's own watchdog (30 s without a frame heartbeat) ends the process on purpose. Normal calls take 0.08 ms. The cause is
//! the video memory manager, which we cannot cancel; what we can do is give it less to do while it is thrashing, and not let the
//! title's watchdog take a stall that may end for a hang that does not.
//!
//! Two parts, each on its own switch:
//!
//! * The cap (`VICTORY_TILE_CAP=1`; OFF by default until a pilot has shown it prevents the stall and costs nothing). The card is *pressed* when its use is at [`Limits::engage_pct`] (97) of the
//!   system's budget (the number [`crate::room`] reads, as `crate::relief` does) and the title's frames are slow (the average frame
//!   over half a second is [`Limits::slow_ms`] or more: 100 ms). It lets go below `engage_pct - 2` at once, or when the frames recover after [`Limits::min_engaged_ms`] (4 s); the textures that waited are then asked again in
//!   passes of one window's budget for [`Limits::ramp_ms`] (5 s). The state is looked at again every 250 ms by [`tick`] (the texture pass), so a scene that needs no
//!   mapping lets go too. A measure with no frame begun is not slow (a load, a pause). An empty window admits one level of any size for a texture on screen.
//!   While engaged the mapping steps of uploads ([`crate::tiles::Tiled`]'s `give_locked`) are admitted by a budget a window: calls,
//!   tiles and runs (a window is a title frame, or [`Limits::window_ms`] if the frame is longer). A level that does not fit is
//!   *deferred*: it is left without tiles exactly as when the card has no room (blurred, never black, `Tiled::first_shown`), and the
//!   upload is recorded again by the machinery that already asks again for levels that are waiting (a texture that waits for the cap
//!   is asked again when the cap lets go, [`RETRY_BIT`], or, on screen, by the priority of `crate::roomprio`). Priority: textures on
//!   screen (`crate::roomprio`, `Tiled::onscreen`) have the whole budget, the others [`Limits::off_pct`] percent of it and levels of
//!   at most [`Limits::call_tiles`] tiles; the packed tail of a texture (a tile or two, without which a view shows nothing) is always
//!   admitted. Not capped: what takes tiles back (it frees the card), and the card's own writes (`card_wrote`: a write into a level
//!   without tiles is lost, so those are never deferred).
//! * The hold (`VICTORY_WATCHDOG_TILE_HOLD`, on unless `=0`; the 60 s bound is of this hold only: another hold alive then keeps the watchdog paused). Every mapping call is noted in a few slots of atomics ([`Flight`]).
//!   The thread that looks for a stuck title ([`crate::stuck`], every 250 ms) takes a hold on the title's watchdog
//!   (`victory_game::watchdog`, the one the pipeline waits and the frame recorder take) once a call has lasted
//!   [`HoldRule::after`] (4 s), and gives it back when the call returns, or when the hold has lasted [`HoldRule::max`] (60 s: the
//!   watchdog then counts again from a ping, and a call that is really dead still ends the process some 30 s after). It also makes
//!   the dump of the threads ([`crate::stuck::dump`]) when it takes the hold, with the line of [`report`].
//!
//! The decisions are pure ([`Core::observe`], [`Core::admit`], [`Hold::step`], [`Flight`]) and take the clock as an argument.

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

const MB: u64 = 1 << 20;

/// What [`on`] says for the text of `VICTORY_TILE_CAP` (`None`: not set): the cap is off unless the variable says `1`, `on` or `true`
/// (in an executable and in this crate's own tests alike: no evidence yet that it prevents the stall, and it acts on a default path).
pub(crate) fn on_for(value: Option<&OsStr>) -> bool {
    let text = value.map(|v| v.to_string_lossy());
    matches!(text.as_deref().map(str::trim), Some("1" | "on" | "true"))
}

/// What [`hold_on`] says for the text of `VICTORY_WATCHDOG_TILE_HOLD`: on unless `=0`.
pub(crate) fn hold_on_for(value: Option<&OsStr>) -> bool {
    value.map(|v| v.to_string_lossy()).as_deref().map(str::trim) != Some("0")
}

/// Whether the cap is on (`VICTORY_TILE_CAP=1`; off by default; read once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_for(std::env::var_os("VICTORY_TILE_CAP").as_deref()))
}

/// Whether the hold on the title's watchdog is on (`VICTORY_WATCHDOG_TILE_HOLD`, on unless `=0`; read once).
pub(crate) fn hold_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hold_on_for(std::env::var_os("VICTORY_WATCHDOG_TILE_HOLD").as_deref()))
}

fn number(name: &str, default: u64, least: u64, most: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(default, |n| n.clamp(least, most))
}

/// The numbers of the cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    /// The card is pressed from this share of the system's budget (percent), and lets go two below.
    pub(crate) engage_pct: u64,
    /// The frames are slow when the average over half a second is this long (ms) or more.
    pub(crate) slow_ms: u64,
    /// A window of the budget is a title frame, or this long (ms) if the frame is longer.
    pub(crate) window_ms: u64,
    /// The budget of a window, for a texture on screen: calls of `UpdateTileMappings`, tiles, runs (ranges of a heap).
    pub(crate) calls: u32,
    pub(crate) tiles: u32,
    pub(crate) runs: u32,
    /// The share of that budget the textures that are not on screen have (percent).
    pub(crate) off_pct: u64,
    /// The most tiles one call gives a texture that is not on screen.
    pub(crate) call_tiles: u32,
    /// Engaged, the cap stays so this long (ms) whatever the frames say (the card under the lower share lets it go at once): the frames
    /// that get fast because of it must not let it go at the next look.
    pub(crate) min_engaged_ms: u64,
    /// After it let go, one pass asks again for the budget of one window only, for this long (ms).
    pub(crate) ramp_ms: u64,
}

impl Limits {
    pub(crate) const DEFAULT: Limits = Limits {
        engage_pct: 97,
        slow_ms: 100,
        window_ms: 250,
        calls: 32,
        tiles: 512,
        runs: 128,
        off_pct: 25,
        call_tiles: 128,
        min_engaged_ms: 4_000,
        ramp_ms: 5_000,
    };

    pub(crate) fn from_env() -> Limits {
        let d = Limits::DEFAULT;
        Limits {
            engage_pct: number("VICTORY_TILE_CAP_PCT", d.engage_pct, 60, 100),
            slow_ms: number("VICTORY_TILE_CAP_SLOW_MS", d.slow_ms, 10, 5000),
            window_ms: number("VICTORY_TILE_CAP_WINDOW_MS", d.window_ms, 50, 5000),
            calls: number("VICTORY_TILE_CAP_CALLS", u64::from(d.calls), 1, 4096) as u32,
            tiles: number("VICTORY_TILE_CAP_TILES", u64::from(d.tiles), 16, 65536) as u32,
            runs: number("VICTORY_TILE_CAP_RUNS", u64::from(d.runs), 1, 65536) as u32,
            off_pct: number("VICTORY_TILE_CAP_OFF_PCT", d.off_pct, 0, 100),
            call_tiles: number(
                "VICTORY_TILE_CAP_CALL_TILES",
                u64::from(d.call_tiles),
                1,
                1024,
            ) as u32,
            min_engaged_ms: number("VICTORY_TILE_CAP_MIN_MS", d.min_engaged_ms, 0, 60_000),
            ramp_ms: number("VICTORY_TILE_CAP_RAMP_MS", d.ramp_ms, 0, 60_000),
        }
    }

    fn release_pct(&self) -> u64 {
        self.engage_pct.saturating_sub(2)
    }

    /// What a texture that is not on screen may spend of a window: calls, tiles, runs. At least one call of the biggest size it may ask.
    fn off(&self) -> (u32, u32, u32) {
        let share = |n: u32| ((u64::from(n) * self.off_pct) / 100) as u32;
        (
            share(self.calls).max(1),
            share(self.tiles).max(self.call_tiles),
            share(self.runs).max(1),
        )
    }
}

/// The limits of the process.
fn limits() -> &'static Limits {
    static L: std::sync::OnceLock<Limits> = std::sync::OnceLock::new();
    L.get_or_init(Limits::from_env)
}

/// Whether a card that uses `used` of `budget` bytes is at `pct` percent or more of it (`budget` 0: not known, never).
pub(crate) fn at_percent(used: u64, budget: u64, pct: u64) -> bool {
    budget != 0 && u128::from(used) * 100 >= u128::from(budget) * u128::from(pct)
}

/// Why a level was left for later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Admit,
    /// The calls, the tiles or the runs of the window are spent (for the share this texture has of them).
    Spent,
    /// A texture that is not on screen, and the level is larger than the most one call gives such a texture
    /// ([`Limits::call_tiles`]).
    Large,
}

/// What a step asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    pub(crate) tiles: u32,
    /// The packed tail: always admitted (and counted).
    pub(crate) always: bool,
}

/// What the cap has seen: the measure of the frames, whether it is engaged, and the window being spent.
#[derive(Debug, Default)]
pub(crate) struct Core {
    engaged: bool,
    /// When it engaged and when it let go last (ms; 0: never), for the dwell and the ramp.
    engaged_at: u64,
    released_at: u64,
    /// The measure of the frames: when it began (ms), the title's frame count then, and what it said last.
    m_at: u64,
    m_frame: u64,
    slow: bool,
    /// When the state was last looked at (ms).
    last_look: u64,
    /// The window: when it began (ms), the frame count then, what is spent.
    w_at: u64,
    w_frame: u64,
    calls: u32,
    tiles: u32,
    runs: u32,
}

/// The shortest stretch the frames are measured over (ms), and the longest one is believed (ms): a measure that stood longer without a
/// look, or that a title with no frame left open, is a load or a pause, which says nothing of the frames.
const MEASURE_MS: u64 = 500;
const MEASURE_MAX_MS: u64 = 3_000;
/// The state is looked at again when the last look is this old (ms), by [`tick`] (a scene that needs no mapping makes no step).
pub(crate) const LOOK_MS: u64 = 250;

impl Core {
    /// The cap's state for the card as it is now: `used` and `budget` as [`crate::room`] has them, the title's frame count and the
    /// clock. Returns whether it is engaged, and whether it changed.
    ///
    /// Slow frames: the average over a measure of at least [`MEASURE_MS`] that saw one frame begun or more is [`Limits::slow_ms`]
    /// or more. A measure that has seen none stays open and keeps the last verdict, until a frame begins or [`MEASURE_MAX_MS`] has
    /// passed (then it is not slow: the title is loading or paused, and there is nothing to calm). Engaged, it stays so for
    /// [`Limits::min_engaged_ms`] against the frames (the card under the lower share lets it go at once).
    pub(crate) fn observe(
        &mut self,
        l: &Limits,
        now: u64,
        frame: u64,
        used: u64,
        budget: u64,
    ) -> (bool, bool) {
        self.last_look = now.max(1);
        let elapsed = now.saturating_sub(self.m_at);
        if self.m_at == 0 || elapsed > MEASURE_MAX_MS {
            (self.m_at, self.m_frame, self.slow) = (now.max(1), frame, false);
        } else if elapsed >= MEASURE_MS {
            let frames = frame.saturating_sub(self.m_frame);
            if frames >= 1 {
                self.slow = elapsed / frames >= l.slow_ms;
                (self.m_at, self.m_frame) = (now, frame);
            }
        }
        let was = self.engaged;
        self.engaged = if was {
            at_percent(used, budget, l.release_pct())
                && (self.slow || now.saturating_sub(self.engaged_at) < l.min_engaged_ms)
        } else {
            at_percent(used, budget, l.engage_pct) && self.slow
        };
        if self.engaged && !was {
            // A new engagement spends a new window.
            (
                self.engaged_at,
                self.w_at,
                self.w_frame,
                self.calls,
                self.tiles,
                self.runs,
            ) = (now.max(1), now, frame, 0, 0, 0);
        } else if was && !self.engaged {
            self.released_at = now.max(1);
        }
        (self.engaged, self.engaged != was)
    }

    /// Whether the state is due a look at `now`.
    pub(crate) fn due(&self, now: u64) -> bool {
        now.saturating_sub(self.last_look) >= LOOK_MS
    }

    /// While the cap has just let go, the most one pass asks again for (textures, bytes of shortfall): the budget of one window, not
    /// all the textures that waited at once. `None`: no ramp.
    pub(crate) fn ramp(&self, l: &Limits, now: u64) -> Option<(usize, u64)> {
        let ramping = !self.engaged
            && self.released_at != 0
            && now.saturating_sub(self.released_at) < l.ramp_ms;
        ramping.then(|| (l.calls as usize, u64::from(l.tiles) * (64 << 10)))
    }

    /// Whether the step `req` of a texture (`onscreen`: it is on screen) is admitted at `now`, in the window of the frame `frame`. Not
    /// engaged: always. The spending is [`Core::spent`], after the call was made. An empty window admits one level whatever its size
    /// for a texture on screen (a level of more tiles than the window has is never refused for good).
    pub(crate) fn admit(
        &mut self,
        l: &Limits,
        now: u64,
        frame: u64,
        req: Request,
        onscreen: impl FnOnce() -> bool,
    ) -> Verdict {
        if !self.engaged {
            return Verdict::Admit;
        }
        if frame != self.w_frame || now.saturating_sub(self.w_at) >= l.window_ms {
            (self.w_at, self.w_frame, self.calls, self.tiles, self.runs) = (now, frame, 0, 0, 0);
        }
        if req.always {
            return Verdict::Admit;
        }
        let on_screen = onscreen();
        if !on_screen && req.tiles > l.call_tiles {
            return Verdict::Large;
        }
        let (calls, tiles, runs) = if on_screen {
            (l.calls, l.tiles, l.runs)
        } else {
            l.off()
        };
        let empty = self.calls == 0 && self.tiles == 0;
        if (on_screen && empty)
            || (self.calls < calls
                && self.tiles.saturating_add(req.tiles) <= tiles
                && self.runs < runs)
        {
            Verdict::Admit
        } else {
            Verdict::Spent
        }
    }

    /// A call that gave `tiles` tiles on `runs` runs was made in the window.
    pub(crate) fn spent(&mut self, tiles: u32, runs: u32) {
        self.calls = self.calls.saturating_add(1);
        self.tiles = self.tiles.saturating_add(tiles);
        self.runs = self.runs.saturating_add(runs);
    }

    /// What the window has spent: calls, tiles, runs.
    #[cfg(test)]
    pub(crate) fn window(&self) -> (u32, u32, u32) {
        (self.calls, self.tiles, self.runs)
    }
}

// Counters, for the line and the pilot.
pub(crate) const LOOKS: usize = 0;
pub(crate) const ENGAGED_LOOKS: usize = 1;
pub(crate) const ENGAGEMENTS: usize = 2;
pub(crate) const ENGAGED_MS: usize = 3;
pub(crate) const ADMITTED_CALLS: usize = 4;
pub(crate) const ADMITTED_TILES: usize = 5;
pub(crate) const DEFERRED_CALLS: usize = 6;
pub(crate) const DEFERRED_TILES: usize = 7;
pub(crate) const DEFERRED_ONSCREEN: usize = 8;
pub(crate) const DEFERRED_LARGE: usize = 9;
pub(crate) const GATE_NS: usize = 10;
pub(crate) const RUNS_MAX: usize = 11;
pub(crate) const CALLS_OVER_10MS: usize = 12;
pub(crate) const CALLS_OVER_100MS: usize = 13;
pub(crate) const CALL_LONGEST_US: usize = 14;
pub(crate) const HOLDS: usize = 15;
pub(crate) const HOLDS_CAPPED: usize = 16;
pub(crate) const HOLD_MS: usize = 17;
/// The lowest and the highest share of the budget (per mille) the card stood at when a step looked: while engaged, and while not.
pub(crate) const MIN_PERMILLE_ENGAGED: usize = 18;
pub(crate) const MAX_PERMILLE_FREE: usize = 19;
/// Levels admitted while engaged for a texture not on screen, and the calls the unmap made.
pub(crate) const ADMITTED_OFFSCREEN: usize = 20;
pub(crate) const UNMAPS: usize = 21;
/// Holds not taken for want of the title's watchdog (another build of the title).
pub(crate) const HOLDS_UNARMED: usize = 22;
pub(crate) static STATS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

/// The card's use as per mille of the system's budget (0: not known).
fn permille(used: u64, budget: u64) -> u64 {
    if budget == 0 {
        0
    } else {
        used / (budget / 1000).max(1)
    }
}

/// What the gate looks at: the clock, the title's frame count, the card's use and the system's budget.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Env {
    pub(crate) now: u64,
    pub(crate) frame: u64,
    pub(crate) used: u64,
    pub(crate) budget: u64,
}

impl Env {
    fn current() -> Env {
        Env {
            now: crate::host::now_ms(),
            frame: crate::frame::current(),
            used: crate::room::used_now(),
            budget: crate::room::os_budget(),
        }
    }
}

/// The state of the cap and what reads it without a lock. One for the process ([`GATE`]); tests make their own.
pub(crate) struct Gate {
    core: Mutex<Option<Core>>,
    engaged: AtomicBool,
    since: AtomicU64,
    last_look: AtomicU64,
}

impl Gate {
    pub(crate) const fn new() -> Gate {
        Gate {
            core: Mutex::new(None),
            engaged: AtomicBool::new(false),
            since: AtomicU64::new(0),
            last_look: AtomicU64::new(0),
        }
    }

    /// Whether it is engaged, as the last look said.
    pub(crate) fn engaged(&self) -> bool {
        self.engaged.load(Relaxed)
    }

    /// A look at the state if the last is [`LOOK_MS`] old or more: the cap lets go in a scene that makes no step, too.
    pub(crate) fn tick(&self, l: &Limits, env: &Env) {
        if env.now.saturating_sub(self.last_look.load(Relaxed)) < LOOK_MS {
            return;
        }
        let mut guard = self.core.lock().unwrap_or_else(|e| e.into_inner());
        let core = guard.get_or_insert_with(Core::default);
        if core.due(env.now) {
            let (engaged, changed) = core.observe(l, env.now, env.frame, env.used, env.budget);
            self.looked(env, engaged, changed);
        }
    }

    /// Whether a level that waited for the cap may be asked for again: it has let go.
    pub(crate) fn released(&self, l: &Limits, env: &Env) -> bool {
        self.tick(l, env);
        !self.engaged()
    }

    /// [`Core::ramp`].
    pub(crate) fn ramp(&self, l: &Limits, env: &Env) -> Option<(usize, u64)> {
        self.tick(l, env);
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|c| c.ramp(l, env.now))
    }

    /// What a look changed: the flag, the log, the counters.
    fn looked(&self, env: &Env, engaged: bool, changed: bool) {
        self.last_look.store(env.now.max(1), Relaxed);
        if !changed {
            return;
        }
        self.engaged.store(engaged, Relaxed);
        if engaged {
            STATS[ENGAGEMENTS].fetch_add(1, Relaxed);
            self.since.store(env.now.max(1), Relaxed);
            tracing::info!(
                used_mb = env.used / MB,
                budget_mb = env.budget / MB,
                frame = env.frame,
                "the tile cap engages (VICTORY_TILE_CAP): the card stands at {} per mille of the system's budget and the frames are slow",
                permille(env.used, env.budget)
            );
        } else {
            let since = self.since.swap(0, Relaxed);
            STATS[ENGAGED_MS].fetch_add(env.now.saturating_sub(since), Relaxed);
            tracing::info!(
                used_mb = env.used / MB,
                budget_mb = env.budget / MB,
                "the tile cap lets go"
            );
        }
    }

    /// Whether a level of `tiles` tiles may be given now (see [`admit`]).
    pub(crate) fn admit(
        &self,
        l: &Limits,
        env: &Env,
        tiles: u32,
        always: bool,
        onscreen: impl FnOnce() -> bool,
    ) -> bool {
        let began = std::time::Instant::now();
        let mut guard = self.core.lock().unwrap_or_else(|e| e.into_inner());
        let core = guard.get_or_insert_with(Core::default);
        let (engaged, changed) = core.observe(l, env.now, env.frame, env.used, env.budget);
        self.looked(env, engaged, changed);
        STATS[LOOKS].fetch_add(1, Relaxed);
        let level = permille(env.used, env.budget);
        if engaged {
            STATS[ENGAGED_LOOKS].fetch_add(1, Relaxed);
            let low = &STATS[MIN_PERMILLE_ENGAGED];
            let was = low.load(Relaxed);
            if was == 0 || level < was {
                low.store(level, Relaxed);
            }
        } else {
            STATS[MAX_PERMILLE_FREE].fetch_max(level, Relaxed);
        }
        let mut seen_onscreen = false;
        let verdict = core.admit(l, env.now, env.frame, Request { tiles, always }, || {
            seen_onscreen = onscreen();
            seen_onscreen
        });
        drop(guard);
        if engaged {
            match verdict {
                Verdict::Admit => {
                    STATS[ADMITTED_CALLS].fetch_add(1, Relaxed);
                    STATS[ADMITTED_TILES].fetch_add(u64::from(tiles), Relaxed);
                    if !seen_onscreen && !always {
                        STATS[ADMITTED_OFFSCREEN].fetch_add(1, Relaxed);
                    }
                }
                Verdict::Spent | Verdict::Large => {
                    STATS[DEFERRED_CALLS].fetch_add(1, Relaxed);
                    STATS[DEFERRED_TILES].fetch_add(u64::from(tiles), Relaxed);
                    if seen_onscreen {
                        STATS[DEFERRED_ONSCREEN].fetch_add(1, Relaxed);
                    }
                    if verdict == Verdict::Large {
                        STATS[DEFERRED_LARGE].fetch_add(1, Relaxed);
                    }
                    DEFERRED.with(|d| d.set(d.get().saturating_add(1)));
                }
            }
        }
        STATS[GATE_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        verdict == Verdict::Admit
    }

    /// A call that gave `tiles` tiles on `runs` runs was made.
    pub(crate) fn spent(&self, tiles: u32, runs: u32) {
        if self.engaged() {
            if let Some(core) = self.core.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                core.spent(tiles, runs);
            }
        }
    }

    /// Ms engaged in all, counting the engagement in progress.
    pub(crate) fn engaged_ms(&self, now: u64) -> u64 {
        let since = self.since.load(Relaxed);
        STATS[ENGAGED_MS].load(Relaxed)
            + if since != 0 {
                now.saturating_sub(since)
            } else {
                0
            }
    }
}

/// The gate of the process.
static GATE: Gate = Gate::new();

/// Whether the cap is engaged now (as the last look said; a raw read, for the places that run for every texture).
pub(crate) fn engaged() -> bool {
    GATE.engaged()
}

/// A look at the state, if it is due (once a texture pass, the line of the log).
pub(crate) fn tick() {
    if on() {
        GATE.tick(limits(), &Env::current());
    }
}

/// [`Core::ramp`] for the process: what one pass may ask again for just after the cap let go.
pub(crate) fn ramp() -> Option<(usize, u64)> {
    if on() {
        GATE.ramp(limits(), &Env::current())
    } else {
        None
    }
}

/// In the cap a texture left waiting returns, the top bit: the levels were left for the cap, not for want of room; it is asked
/// again when [`retry_ok`], whatever the card's room says. The other bits are the cap of the upload, as before.
pub(crate) const RETRY_BIT: u64 = 1 << 63;

/// `cap` (the most a level may take, `u64::MAX`: no limit) with [`RETRY_BIT`] set.
pub(crate) fn for_retry(cap: u64) -> u64 {
    cap.min(RETRY_BIT - 1) | RETRY_BIT
}

/// What an upload that left levels without tiles says of the cap it waits under (`waits`): `for_retry` if the cap deferred any.
pub(crate) fn waiting_cap(waits: u64, deferred: bool) -> u64 {
    if deferred { for_retry(waits) } else { waits }
}

/// Whether a texture that waits under `cap` may be asked again, by the gate `gate` (the cap of the old rule has `RETRY_BIT` clear:
/// not this function's).
pub(crate) fn retry_released(gate: &Gate, l: &Limits, env: &Env, cap: u64) -> bool {
    cap & RETRY_BIT == 0 || gate.released(l, env)
}

/// [`retry_released`] for the process (`resource::may_retry`): the cap is looked at again if the last look is old, since a scene that
/// needs no mapping makes no step to look.
pub(crate) fn retry_ok(cap: u64) -> bool {
    cap & RETRY_BIT == 0 || !on() || GATE.released(limits(), &Env::current())
}

thread_local! {
    /// The levels the cap left for later on this thread since [`take_deferred`].
    static DEFERRED: Cell<u32> = const { Cell::new(0) };
}

/// The levels left for later by the cap on this thread since the last call; begins a count again.
pub(crate) fn take_deferred() -> u32 {
    DEFERRED.with(|d| d.replace(0))
}

/// Whether a level of `tiles` tiles may be given now. `always`: the packed tail. `onscreen`: whether the texture is on screen (asked
/// only while engaged). Nothing is spent here: [`spent`] says what the call took.
pub(crate) fn admit(tiles: u32, always: bool, onscreen: impl FnOnce() -> bool) -> bool {
    if !on() {
        return true;
    }
    GATE.admit(limits(), &Env::current(), tiles, always, onscreen)
}

/// A call of `UpdateTileMappings` on `runs` runs was made and took `micros`: the counters of long calls and of the most runs
/// in one. Every call is counted here, a give through [`spent`] and an unmap alone (it gives memory back, so it is not charged
/// to the window). Made by `tilebatch::issue`, once a call.
pub(crate) fn long(runs: u32, micros: u64) {
    STATS[RUNS_MAX].fetch_max(u64::from(runs), Relaxed);
    STATS[CALL_LONGEST_US].fetch_max(micros, Relaxed);
    if micros >= 10_000 {
        STATS[CALLS_OVER_10MS].fetch_add(1, Relaxed);
    }
    if micros >= 100_000 {
        STATS[CALLS_OVER_100MS].fetch_add(1, Relaxed);
    }
}

/// A call that gave `tiles` tiles on `runs` runs was made (and took `micros`).
pub(crate) fn spent(tiles: u32, runs: u32, micros: u64) {
    long(runs, micros);
    if on() {
        GATE.spent(tiles, runs);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The calls in flight, for the hold and the dump.

/// How many calls are noted at once (more are made, and not noted).
const SLOTS: usize = 8;

#[derive(Default)]
struct Slot {
    /// Taken by a call that is writing its fields or in progress.
    busy: AtomicBool,
    /// When the call began (ms of the clock of the caller; never 0 while in progress, 0: not in progress).
    began: AtomicU64,
    seq: AtomicU64,
    tiles: AtomicU32,
    runs: AtomicU32,
}

/// What [`Flight::oldest`] says of a call in progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    pub(crate) seq: u64,
    pub(crate) age_ms: u64,
    pub(crate) tiles: u32,
    pub(crate) runs: u32,
}

/// The calls of `UpdateTileMappings` in progress, and the last one that ended. No lock: a few atomics a call.
pub(crate) struct Flight {
    slots: [Slot; SLOTS],
    seq: AtomicU64,
    /// The last call that ended: tiles, runs, microseconds, and how many have ended.
    last: [AtomicU64; 4],
}

/// The call is in progress for as long as this lives.
#[must_use = "the call is in progress while this lives"]
pub(crate) struct Ticket<'a> {
    flight: &'a Flight,
    slot: Option<usize>,
    began: u64,
    tiles: u32,
    runs: u32,
    clock: fn() -> u64,
}

impl Flight {
    pub(crate) const fn new() -> Flight {
        Flight {
            slots: [const {
                Slot {
                    busy: AtomicBool::new(false),
                    began: AtomicU64::new(0),
                    seq: AtomicU64::new(0),
                    tiles: AtomicU32::new(0),
                    runs: AtomicU32::new(0),
                }
            }; SLOTS],
            seq: AtomicU64::new(0),
            last: [const { AtomicU64::new(0) }; 4],
        }
    }

    /// A call of `tiles` tiles on `runs` runs begins at `now` (a clock that is never 0; `clock` reads it again at the end).
    pub(crate) fn enter_at(
        &self,
        now: u64,
        clock: fn() -> u64,
        tiles: u32,
        runs: u32,
    ) -> Ticket<'_> {
        let seq = self.seq.fetch_add(1, Relaxed) + 1;
        let began = now.max(1);
        let mut taken = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot
                .busy
                .compare_exchange(false, true, std::sync::atomic::Ordering::Acquire, Relaxed)
                .is_ok()
            {
                slot.seq.store(seq, Relaxed);
                slot.tiles.store(tiles, Relaxed);
                slot.runs.store(runs, Relaxed);
                slot.began
                    .store(began, std::sync::atomic::Ordering::Release);
                taken = Some(i);
                break;
            }
        }
        Ticket {
            flight: self,
            slot: taken,
            began,
            tiles,
            runs,
            clock,
        }
    }

    /// The call that has been in progress the longest at `now`.
    pub(crate) fn oldest(&self, now: u64) -> Option<Call> {
        let mut best: Option<Call> = None;
        for slot in &self.slots {
            let began = slot.began.load(std::sync::atomic::Ordering::Acquire);
            if began == 0 {
                continue;
            }
            let call = Call {
                seq: slot.seq.load(Relaxed),
                age_ms: now.saturating_sub(began),
                tiles: slot.tiles.load(Relaxed),
                runs: slot.runs.load(Relaxed),
            };
            // (A slot read while it is being freed and taken again may mix two calls: the age is of the one, the numbers of the other.
            // It is a line for a person.)
            if best.is_none_or(|b| call.age_ms > b.age_ms) {
                best = Some(call);
            }
        }
        best
    }

    /// Calls in progress.
    pub(crate) fn in_flight(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.began.load(Relaxed) != 0)
            .count()
    }

    /// The last call that ended: tiles, runs, milliseconds; and the calls that have ended.
    pub(crate) fn last(&self) -> (u64, u64, u64, u64) {
        (
            self.last[0].load(Relaxed),
            self.last[1].load(Relaxed),
            self.last[2].load(Relaxed),
            self.last[3].load(Relaxed),
        )
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let ms = (self.clock)().saturating_sub(self.began);
        let last = &self.flight.last;
        last[0].store(u64::from(self.tiles), Relaxed);
        last[1].store(u64::from(self.runs), Relaxed);
        last[2].store(ms, Relaxed);
        last[3].fetch_add(1, Relaxed);
        if let Some(i) = self.slot {
            let slot = &self.flight.slots[i];
            slot.began.store(0, std::sync::atomic::Ordering::Release);
            slot.busy.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The calls of the process.
pub(crate) static FLIGHT: Flight = Flight::new();

// (A call begins in `tilebatch::issue`, the only caller of `UpdateTileMappings`, on the clock of [`crate::stuck`].)

// ---------------------------------------------------------------------------------------------------------------------------------
// The hold on the title's watchdog.

/// When the hold is taken and when it is given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HoldRule {
    /// A call that has lasted this long (ms) is held for.
    pub(crate) after: u64,
    /// A hold lasts this long (ms) at most.
    pub(crate) max: u64,
}

impl HoldRule {
    pub(crate) const DEFAULT: HoldRule = HoldRule {
        after: 4_000,
        max: 60_000,
    };

    pub(crate) fn from_env() -> HoldRule {
        let d = HoldRule::DEFAULT;
        HoldRule {
            after: number("VICTORY_WATCHDOG_TILE_HOLD_S", d.after / 1000, 1, 600) * 1000,
            max: number("VICTORY_WATCHDOG_TILE_HOLD_MAX_S", d.max / 1000, 1, 3600) * 1000,
        }
    }
}

/// What the hold does at a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Nothing,
    /// Take the hold (and dump the threads): the call has lasted this long.
    Take(Call),
    /// Give it back: the call returned (`capped` false) or the hold lasted [`HoldRule::max`].
    Drop {
        capped: bool,
    },
}

/// The rules of the hold: which call it is held for.
#[derive(Debug, Default)]
pub(crate) struct Hold {
    /// The call held for, and its age when the hold was taken.
    held: Option<(u64, u64)>,
    /// The last call whose hold hit the cap: not held for again.
    capped: u64,
}

impl Hold {
    pub(crate) fn held(&self) -> bool {
        self.held.is_some()
    }

    /// One look: `call` is the oldest call in progress, if any.
    pub(crate) fn step(&mut self, rule: &HoldRule, call: Option<Call>) -> Step {
        match (self.held, call) {
            (Some((seq, age_then)), Some(c)) if c.seq == seq => {
                if c.age_ms.saturating_sub(age_then) >= rule.max {
                    self.held = None;
                    self.capped = seq;
                    Step::Drop { capped: true }
                } else {
                    Step::Nothing
                }
            }
            (Some(_), _) => {
                // The call returned (or another is the oldest now): what was held for is over.
                self.held = None;
                Step::Drop { capped: false }
            }
            (None, Some(c)) if c.age_ms >= rule.after && c.seq != self.capped => {
                self.held = Some((c.seq, c.age_ms));
                Step::Take(c)
            }
            (None, _) => Step::Nothing,
        }
    }
}

/// The hold of the process: the rules, and the hold on the title's watchdog while one is taken. Looked at by the thread of
/// [`crate::stuck`].
pub(crate) struct Watcher {
    rule: HoldRule,
    hold: Hold,
    guard: Option<victory_game::watchdog::Hold>,
    /// When the hold was taken (ms of the stuck clock).
    taken: u64,
}

impl Watcher {
    pub(crate) fn new(rule: HoldRule) -> Watcher {
        Watcher {
            rule,
            hold: Hold::default(),
            guard: None,
            taken: 0,
        }
    }

    /// One look at `now` (the clock of [`crate::stuck`]): `dump` is asked for the stacks when the hold is taken.
    pub(crate) fn look(&mut self, now: u64, dump: &mut dyn FnMut(&str)) {
        let call = FLIGHT.oldest(now);
        match self.hold.step(&self.rule, call) {
            Step::Nothing => {}
            Step::Take(c) => {
                self.taken = now;
                if victory_game::watchdog::armed() {
                    self.guard = Some(victory_game::watchdog::hold(
                        "the lane is in a tile mapping call",
                    ));
                    STATS[HOLDS].fetch_add(1, Relaxed);
                    tracing::warn!(
                        tiles = c.tiles,
                        runs = c.runs,
                        seconds = c.age_ms / 1000,
                        "a call of UpdateTileMappings has not returned: the title's watchdog is held for it (VICTORY_WATCHDOG_TILE_HOLD)"
                    );
                } else {
                    STATS[HOLDS_UNARMED].fetch_add(1, Relaxed);
                    tracing::warn!(
                        tiles = c.tiles,
                        runs = c.runs,
                        seconds = c.age_ms / 1000,
                        "a call of UpdateTileMappings has not returned: the title's watchdog was not found, nothing is held"
                    );
                }
                dump(&format!(
                    "UpdateTileMappings has not returned for {} s",
                    c.age_ms / 1000
                ));
            }
            Step::Drop { capped } => {
                let held = self.guard.take().is_some();
                let held_ms = now.saturating_sub(self.taken);
                if !held {
                    return;
                }
                STATS[HOLD_MS].fetch_add(held_ms, Relaxed);
                if capped {
                    STATS[HOLDS_CAPPED].fetch_add(1, Relaxed);
                    tracing::warn!(
                        held_s = held_ms / 1000,
                        "the call of UpdateTileMappings did not return within the hold: the title's watchdog counts again"
                    );
                } else {
                    tracing::info!(
                        held_s = held_ms / 1000,
                        "the call of UpdateTileMappings returned: the title's watchdog is let go"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// What is said.

/// The line of the dump of the threads (STUCK): the call in progress, the card, the cap, what waits. Reads atomics, and takes the locks
/// of others only to try them (the lane may hold them: this must not wait for it).
pub(crate) fn report() -> String {
    let now = crate::stuck::clock_ms();
    let call = match FLIGHT.oldest(now) {
        Some(c) => format!(
            "in call #{}: {} tiles on {} runs for {} ms ({} in flight)",
            c.seq,
            c.tiles,
            c.runs,
            c.age_ms,
            FLIGHT.in_flight()
        ),
        None => "no call in progress".to_string(),
    };
    let (lt, lr, lms, done) = FLIGHT.last();
    let (used, budget) = (crate::room::used_now(), crate::room::os_budget());
    let s = |i: usize| STATS[i].load(Relaxed);
    let waiting =
        crate::descriptor::host::levels_waiting_now().map_or("?".to_string(), |n| n.to_string());
    let retiring = crate::tiles::retiring_now().map_or("?".to_string(), |n| n.to_string());
    format!(
        "tile mapping: {call}; last call {lt} tiles on {lr} runs took {lms} ms ({done} calls ended, longest {} us); card {} of {} MB ({} per mille of the \
         system's budget, budget lowered {}); cap {} ({}), {} levels deferred, engaged {} times, {} admitted; pages pending: {waiting} textures waiting for levels, \
         {retiring} retiring levels, tiles given to textures {} MB; title watchdog held {} times ({} s, {} at the cap)",
        s(CALL_LONGEST_US),
        used / MB,
        budget / MB,
        permille(used, budget),
        crate::room::distressed(),
        if on() { "on" } else { "off" },
        if engaged() { "engaged" } else { "not engaged" },
        s(DEFERRED_CALLS),
        s(ENGAGEMENTS),
        s(ADMITTED_CALLS),
        crate::tiles::given_total() >> 20,
        s(HOLDS),
        s(HOLD_MS) / 1000,
        s(HOLDS_CAPPED),
    )
}

/// The line of the log, every few seconds: what the pilot reads to see that the cap engaged only near the budget and cost nothing
/// otherwise.
pub(crate) fn line() -> String {
    let s = |i: usize| STATS[i].load(Relaxed);
    let lows = s(MIN_PERMILLE_ENGAGED);
    let looks = s(LOOKS).max(1);
    tick();
    let engaged_ms = GATE.engaged_ms(crate::host::now_ms());
    let per_s = |n: u64| {
        if engaged_ms == 0 {
            0
        } else {
            n * 1000 / engaged_ms
        }
    };
    format!(
        "tile cap (VICTORY_TILE_CAP, {}; engages at {} % of the budget with frames of {} ms or more): {} steps looked, {} while engaged; engaged {} times, {} ms in all, now {}; \
         engaged only from {} per mille of the budget (lowest seen; 0: never), the card stood at {} per mille at most while it was not; admitted {} levels ({} MB, {} of \
         textures not on screen; {} calls/s and {} tiles/s of engaged time), deferred {} ({} MB; {} for their size, {} of textures on screen); the gate took {} ns a step; UpdateTileMappings: {} calls of 10 ms or more, {} of \
         100 ms or more, longest {} us, most runs in one call {}; title watchdog held for it {} times ({} s, {} capped, {} not armed)",
        if on() { "on" } else { "off" },
        limits().engage_pct,
        limits().slow_ms,
        looks,
        s(ENGAGED_LOOKS),
        s(ENGAGEMENTS),
        engaged_ms,
        if engaged() { "engaged" } else { "not" },
        lows,
        s(MAX_PERMILLE_FREE),
        s(ADMITTED_CALLS),
        (s(ADMITTED_TILES) * 64) >> 10,
        s(ADMITTED_OFFSCREEN),
        per_s(s(ADMITTED_CALLS)),
        per_s(s(ADMITTED_TILES)),
        s(DEFERRED_CALLS),
        (s(DEFERRED_TILES) * 64) >> 10,
        s(DEFERRED_LARGE),
        s(DEFERRED_ONSCREEN),
        s(GATE_NS) / looks,
        s(CALLS_OVER_10MS),
        s(CALLS_OVER_100MS),
        s(CALL_LONGEST_US),
        s(RUNS_MAX),
        s(HOLDS),
        s(HOLD_MS) / 1000,
        s(HOLDS_CAPPED),
        s(HOLDS_UNARMED),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: Limits = Limits::DEFAULT;
    const BUDGET: u64 = 7189 * MB;

    fn full() -> u64 {
        BUDGET * 98 / 100
    }

    fn req(tiles: u32) -> Request {
        Request {
            tiles,
            always: false,
        }
    }

    /// A core that has seen slow frames at 98 %: engaged. Returns it with the clock and the frame it stands at.
    fn engaged() -> (Core, u64, u64) {
        let mut c = Core::default();
        // The first look begins the measure; half a second later 3 frames in 700 ms: 233 ms a frame.
        assert_eq!(c.observe(&L, 1000, 100, full(), BUDGET), (false, false));
        assert_eq!(c.observe(&L, 1700, 103, full(), BUDGET), (true, true));
        (c, 1700, 103)
    }

    #[test]
    fn the_cap_is_off_unless_asked_and_the_hold_is_on_unless_refused() {
        assert!(!on_for(None));
        assert!(!on_for(Some(OsStr::new("0"))));
        assert!(on_for(Some(OsStr::new("1"))));
        assert!(on_for(Some(OsStr::new(" on "))));
        assert!(!on());
        assert!(hold_on_for(None));
        assert!(!hold_on_for(Some(OsStr::new("0"))));
        assert!(hold_on_for(Some(OsStr::new("1"))));
    }

    #[test]
    fn the_defaults_are_what_the_doc_says() {
        let l = Limits::DEFAULT;
        assert_eq!(
            (l.engage_pct, l.release_pct(), l.slow_ms, l.window_ms),
            (97, 95, 100, 250)
        );
        assert_eq!((l.calls, l.tiles, l.runs), (32, 512, 128));
        assert_eq!(l.off(), (8, 128, 32));
        assert_eq!(
            (l.min_engaged_ms, l.ramp_ms, l.call_tiles),
            (4_000, 5_000, 128)
        );
        assert_eq!(
            HoldRule::DEFAULT,
            HoldRule {
                after: 4000,
                max: 60_000
            }
        );
    }

    #[test]
    fn a_percent_is_of_the_budget_and_an_unknown_budget_is_never_reached() {
        assert!(at_percent(97, 100, 97));
        assert!(!at_percent(96, 100, 97));
        assert!(!at_percent(1 << 40, 0, 97));
        assert!(at_percent(u64::MAX, u64::MAX, 100));
    }

    #[test]
    fn it_engages_only_with_the_card_near_the_budget_and_the_frames_slow() {
        // Slow frames, card at 90 %: no.
        let mut c = Core::default();
        c.observe(&L, 1000, 0, BUDGET * 90 / 100, BUDGET);
        assert_eq!(
            c.observe(&L, 1700, 3, BUDGET * 90 / 100, BUDGET),
            (false, false)
        );
        // Card at 98 %, frames of 33 ms: no.
        let mut c = Core::default();
        c.observe(&L, 1000, 0, full(), BUDGET);
        assert_eq!(c.observe(&L, 1700, 21, full(), BUDGET), (false, false));
        // Card just under 97 %, slow frames: no. At 97 %: yes.
        let mut c = Core::default();
        c.observe(&L, 1000, 0, BUDGET * 969 / 1000, BUDGET);
        assert!(!c.observe(&L, 1700, 3, BUDGET * 969 / 1000, BUDGET).0);
        assert!(c.observe(&L, 1800, 3, BUDGET * 97 / 100 + MB, BUDGET).0);
        // A budget that is not known: no.
        let mut c = Core::default();
        c.observe(&L, 1000, 0, full(), 0);
        assert!(!c.observe(&L, 1700, 3, full(), 0).0);
    }

    #[test]
    fn it_lets_go_two_points_lower_at_once_and_when_the_frames_recover_only_after_the_dwell() {
        let (mut c, now, frame) = engaged();
        // 96 %: still engaged (hysteresis).
        assert_eq!(
            c.observe(&L, now + 10, frame, BUDGET * 96 / 100, BUDGET),
            (true, false)
        );
        // 94.9 %: lets go at once, whatever the dwell.
        assert_eq!(
            c.observe(&L, now + 20, frame, BUDGET * 949 / 1000, BUDGET),
            (false, true)
        );
        // Again at 98 % with the same slow measure: engaged at once (the measure is not stale).
        assert_eq!(c.observe(&L, now + 30, frame, full(), BUDGET), (true, true));
        // The frames recover (20 frames in 600 ms): it stays for the dwell ...
        assert_eq!(
            c.observe(&L, now + 630, frame + 20, full(), BUDGET),
            (true, false)
        );
        assert_eq!(
            c.observe(&L, now + 1_300, frame + 60, full(), BUDGET),
            (true, false)
        );
        // ... and lets go at the first look after it (the card is still at 98 %).
        assert_eq!(
            c.observe(&L, now + 4_100, frame + 160, full(), BUDGET),
            (false, true)
        );
    }

    #[test]
    fn an_engagement_lasts_the_dwell_whatever_the_frames_do_with_the_card_at_the_line() {
        let (mut c, mut now, mut frame) = engaged();
        let began = now;
        let mut ended = None;
        // The frames get fast at once (the cap works) and stay so: it lets go, but not before the dwell.
        for _ in 0..40 {
            now += 500;
            frame += 20;
            if !c.observe(&L, now, frame, full(), BUDGET).0 {
                ended = Some(now);
                break;
            }
        }
        let ended = ended.expect("it never let go");
        assert!(
            ended - began >= L.min_engaged_ms,
            "let go after {} ms",
            ended - began
        );
        assert!(
            ended - began <= L.min_engaged_ms + 1_000,
            "let go after {} ms",
            ended - began
        );
    }

    #[test]
    fn it_lets_go_when_nothing_asks_for_a_mapping_by_a_look_of_its_own() {
        let g = Gate::new();
        let env = |now: u64, frame: u64, used: u64| Env {
            now,
            frame,
            used,
            budget: BUDGET,
        };
        // Engages by the steps of a load.
        assert!(g.admit(&L, &env(1_000, 100, full()), 4, false, || true));
        assert!(g.admit(&L, &env(1_700, 103, full()), 4, false, || true));
        assert!(g.engaged());
        // A texture waits for the cap (the top bit); it is not released while the cap stands.
        let waits = crate::tilecap::waiting_cap(1 << 20, true);
        assert!(!retry_released(&g, &L, &env(1_800, 103, full()), waits));
        // The frames get fast and nothing asks for a mapping any more: no step, no `admit`. A look is due every 250 ms.
        assert!(
            !retry_released(&g, &L, &env(2_300, 143, full()), waits),
            "the dwell"
        );
        assert!(g.engaged());
        // After the dwell the next look lets it go, with no step in between.
        assert!(retry_released(&g, &L, &env(5_800, 250, full()), waits));
        assert!(!g.engaged());
        // A cap of the old rule never waits for this.
        assert!(retry_released(&g, &L, &env(5_900, 250, full()), 1 << 20));
        // Just after, one pass asks again for the budget of one window; later for all.
        assert_eq!(g.ramp(&L, &env(6_000, 250, full())), Some((32, 32 * MB)));
        assert_eq!(g.ramp(&L, &env(11_000, 300, full())), None);
    }

    #[test]
    fn a_look_that_is_not_due_does_not_change_the_state() {
        let g = Gate::new();
        let env = |now: u64, frame: u64, used: u64| Env {
            now,
            frame,
            used,
            budget: BUDGET,
        };
        g.admit(&L, &env(1_000, 100, full()), 4, false, || true);
        g.admit(&L, &env(1_700, 103, full()), 4, false, || true);
        assert!(g.engaged());
        // The card is far under at 1,800 ms but the last look was 100 ms ago: not looked at yet.
        g.tick(&L, &env(1_800, 103, BUDGET / 2));
        assert!(g.engaged());
        g.tick(&L, &env(2_000, 103, BUDGET / 2));
        assert!(!g.engaged());
    }

    #[test]
    fn a_measure_after_a_long_silence_says_nothing_of_the_frames() {
        let (mut c, now, frame) = engaged();
        // Nobody looked for a minute; the title did one frame in it (a load).
        assert_eq!(
            c.observe(&L, now + 60_000, frame + 1, full(), BUDGET),
            (false, true)
        );
    }

    #[test]
    fn a_measure_with_no_frame_begun_is_not_slow_and_a_pause_is_not_slow_either() {
        // A load: no frame in 600 ms, in 1.4 s: the measure stays open, nothing is engaged.
        let mut c = Core::default();
        c.observe(&L, 1000, 50, full(), BUDGET);
        assert_eq!(c.observe(&L, 1600, 50, full(), BUDGET), (false, false));
        assert_eq!(c.observe(&L, 2400, 50, full(), BUDGET), (false, false));
        // A frame at 2.9 s after the measure began: slow, the title does begin frames, one in 1.9 s.
        assert!(c.observe(&L, 2900, 51, full(), BUDGET).0);
        // A pause of 4 s with no look, then a frame: the measure is too old to say anything.
        let mut c = Core::default();
        c.observe(&L, 1000, 50, full(), BUDGET);
        assert_eq!(c.observe(&L, 5000, 51, full(), BUDGET), (false, false));
        // A title that is engaged and stops beginning frames for a second keeps the verdict, and does not engage anew by it.
        let (mut c, now, frame) = engaged();
        assert_eq!(
            c.observe(&L, now + 700, frame, full(), BUDGET),
            (true, false)
        );
    }

    #[test]
    fn a_level_larger_than_the_window_is_admitted_alone_in_an_empty_window() {
        let (mut c, now, frame) = engaged();
        // 1,024 tiles (an 8192 square level of 4-bit blocks) against a window of 512: admitted, being the first.
        assert_eq!(c.admit(&L, now, frame, req(1024), || true), Verdict::Admit);
        c.spent(1024, 1);
        // Nothing else in this window, not even one tile.
        assert_eq!(c.admit(&L, now, frame, req(1), || true), Verdict::Spent);
        assert_eq!(c.admit(&L, now, frame, req(1024), || true), Verdict::Spent);
        // The next window takes one again.
        assert_eq!(
            c.admit(&L, now, frame + 1, req(1024), || true),
            Verdict::Admit
        );
        // A texture not on screen never gets a level over its call size.
        assert_eq!(
            c.admit(&L, now, frame + 2, req(1024), || false),
            Verdict::Large
        );
        // Even with a small budget in the variable, one level a window on screen.
        let small = Limits { tiles: 16, ..L };
        let (mut c, now, frame) = engaged();
        assert_eq!(
            c.admit(&small, now, frame, req(256), || true),
            Verdict::Admit
        );
        c.spent(256, 2);
        assert_eq!(c.admit(&small, now, frame, req(4), || true), Verdict::Spent);
    }

    #[test]
    fn nothing_is_refused_while_not_engaged() {
        let mut c = Core::default();
        for i in 0..1000 {
            assert_eq!(
                c.admit(&L, 10, 5, req(256), || false),
                Verdict::Admit,
                "{i}"
            );
            c.spent(256, 40);
        }
        assert_eq!(c.window(), (1000, 256_000, 40_000));
    }

    #[test]
    fn a_window_spends_its_calls_and_the_next_frame_has_a_new_one() {
        let (mut c, now, frame) = engaged();
        // On screen: 32 calls.
        for i in 0..32 {
            assert_eq!(
                c.admit(&L, now, frame, req(4), || true),
                Verdict::Admit,
                "{i}"
            );
            c.spent(4, 1);
        }
        assert_eq!(c.admit(&L, now, frame, req(4), || true), Verdict::Spent);
        // The same frame, 100 ms later: still the window.
        assert_eq!(
            c.admit(&L, now + 100, frame, req(4), || true),
            Verdict::Spent
        );
        // 250 ms after it began, a frame that has not changed: a new window.
        assert_eq!(
            c.admit(&L, now + 250, frame, req(4), || true),
            Verdict::Admit
        );
        c.spent(4, 1);
        assert_eq!(c.window(), (1, 4, 1));
        // A new frame, a new window.
        for _ in 0..31 {
            c.spent(4, 1);
        }
        assert_eq!(
            c.admit(&L, now + 260, frame, req(4), || true),
            Verdict::Spent
        );
        assert_eq!(
            c.admit(&L, now + 260, frame + 1, req(4), || true),
            Verdict::Admit
        );
        assert_eq!(c.window(), (0, 0, 0));
    }

    #[test]
    fn tiles_and_runs_are_spent_too() {
        let (mut c, now, frame) = engaged();
        // 512 tiles: two levels of 256 and no third.
        assert_eq!(c.admit(&L, now, frame, req(256), || true), Verdict::Admit);
        c.spent(256, 3);
        assert_eq!(c.admit(&L, now, frame, req(256), || true), Verdict::Admit);
        c.spent(256, 3);
        assert_eq!(c.admit(&L, now, frame, req(1), || true), Verdict::Spent);
        // Runs: 128 of them.
        let (mut c, now, frame) = engaged();
        assert_eq!(c.admit(&L, now, frame, req(2), || true), Verdict::Admit);
        c.spent(2, 128);
        assert_eq!(c.admit(&L, now, frame, req(2), || true), Verdict::Spent);
    }

    #[test]
    fn a_texture_on_screen_has_the_whole_budget_and_the_others_a_quarter_of_it_and_no_large_levels()
    {
        let (mut c, now, frame) = engaged();
        // Off screen: 8 calls.
        for i in 0..8 {
            assert_eq!(
                c.admit(&L, now, frame, req(4), || false),
                Verdict::Admit,
                "{i}"
            );
            c.spent(4, 1);
        }
        assert_eq!(c.admit(&L, now, frame, req(4), || false), Verdict::Spent);
        // On screen, in the same window: still has room.
        assert_eq!(c.admit(&L, now, frame, req(4), || true), Verdict::Admit);
        // Off screen, a level larger than a call may give it, in a window with nothing spent.
        let (mut c, now, frame) = engaged();
        assert_eq!(c.admit(&L, now, frame, req(129), || false), Verdict::Large);
        assert_eq!(c.admit(&L, now, frame, req(128), || false), Verdict::Admit);
        // On screen: the level of 256 tiles is given.
        assert_eq!(c.admit(&L, now, frame, req(256), || true), Verdict::Admit);
        // The tiles the off-screen share holds: 128 of 512.
        c.spent(128, 1);
        assert_eq!(c.admit(&L, now, frame, req(1), || false), Verdict::Spent);
    }

    #[test]
    fn the_packed_tail_is_always_admitted() {
        let (mut c, now, frame) = engaged();
        for _ in 0..100 {
            assert_eq!(
                c.admit(
                    &L,
                    now,
                    frame,
                    Request {
                        tiles: 1,
                        always: true
                    },
                    || false
                ),
                Verdict::Admit
            );
            c.spent(1, 1);
        }
    }

    #[test]
    fn the_window_makes_a_stalled_title_a_few_calls_a_quarter_second_not_none() {
        let (mut c, mut now, frame) = engaged();
        let mut admitted = 0;
        // Ten seconds with no frame begun: every 250 ms a new window.
        for _ in 0..40 {
            for _ in 0..100 {
                if c.admit(&L, now, frame, req(4), || false) == Verdict::Admit {
                    c.spent(4, 1);
                    admitted += 1;
                }
            }
            now += 250;
        }
        assert_eq!(admitted, 40 * 8);
    }

    #[test]
    fn the_retry_bit_keeps_the_cap_and_never_loses_an_unlimited_one() {
        assert_eq!(for_retry(1 << 20) & !RETRY_BIT, 1 << 20);
        assert!(for_retry(1 << 20) & RETRY_BIT != 0);
        assert!(for_retry(u64::MAX) & RETRY_BIT != 0);
        assert_eq!(for_retry(0), RETRY_BIT);
    }

    fn clock_now() -> u64 {
        5_000
    }

    #[test]
    fn the_calls_in_flight_say_the_oldest_and_what_it_gave() {
        let f = Flight::new();
        assert_eq!(f.oldest(100), None);
        let a = f.enter_at(1_000, clock_now, 64, 3);
        let b = f.enter_at(2_500, clock_now, 4, 1);
        let old = f.oldest(6_000).unwrap();
        assert_eq!(
            (old.age_ms, old.tiles, old.runs, old.seq),
            (5_000, 64, 3, 1)
        );
        assert_eq!(f.in_flight(), 2);
        drop(a);
        let old = f.oldest(6_000).unwrap();
        assert_eq!((old.age_ms, old.tiles, old.seq), (3_500, 4, 2));
        // The last one that ended: 64 tiles, 3 runs, 5000 - 1000 ms on the clock given.
        assert_eq!(f.last(), (64, 3, 4_000, 1));
        drop(b);
        assert_eq!(f.oldest(6_000), None);
        assert_eq!(f.in_flight(), 0);
    }

    #[test]
    fn more_calls_than_slots_are_made_and_not_noted() {
        let f = Flight::new();
        let tickets: Vec<_> = (0..SLOTS + 3)
            .map(|i| f.enter_at(1 + i as u64, clock_now, 1, 1))
            .collect();
        assert_eq!(f.in_flight(), SLOTS);
        drop(tickets);
        assert_eq!(f.in_flight(), 0);
        assert_eq!(f.last().3, SLOTS as u64 + 3);
    }

    fn call(seq: u64, age_ms: u64) -> Option<Call> {
        Some(Call {
            seq,
            age_ms,
            tiles: 8,
            runs: 2,
        })
    }

    #[test]
    fn the_hold_is_taken_after_four_seconds_and_given_back_when_the_call_returns() {
        let rule = HoldRule::DEFAULT;
        let mut h = Hold::default();
        assert_eq!(h.step(&rule, None), Step::Nothing);
        assert_eq!(h.step(&rule, call(1, 3_999)), Step::Nothing);
        assert!(matches!(h.step(&rule, call(1, 4_000)), Step::Take(c) if c.seq == 1));
        assert!(h.held());
        assert_eq!(h.step(&rule, call(1, 20_000)), Step::Nothing);
        assert_eq!(h.step(&rule, call(1, 33_000)), Step::Nothing);
        // Returned: given back.
        assert_eq!(h.step(&rule, None), Step::Drop { capped: false });
        assert!(!h.held());
        // A short call later is not held.
        assert_eq!(h.step(&rule, call(2, 100)), Step::Nothing);
    }

    #[test]
    fn the_hold_ends_at_the_cap_and_is_not_taken_again_for_the_same_call() {
        let rule = HoldRule::DEFAULT;
        let mut h = Hold::default();
        assert!(matches!(h.step(&rule, call(7, 4_000)), Step::Take(_)));
        assert_eq!(h.step(&rule, call(7, 63_999)), Step::Nothing);
        assert_eq!(h.step(&rule, call(7, 64_000)), Step::Drop { capped: true });
        // The same call, later: not held again (a dead call ends the process).
        assert_eq!(h.step(&rule, call(7, 70_000)), Step::Nothing);
        assert_eq!(h.step(&rule, call(7, 200_000)), Step::Nothing);
        // Another call that stands is held anew.
        assert!(matches!(h.step(&rule, call(8, 4_500)), Step::Take(c) if c.seq == 8));
    }

    #[test]
    fn a_hold_for_one_call_ends_when_a_younger_one_is_the_oldest() {
        let rule = HoldRule::DEFAULT;
        let mut h = Hold::default();
        assert!(matches!(h.step(&rule, call(3, 5_000)), Step::Take(_)));
        assert_eq!(h.step(&rule, call(4, 10)), Step::Drop { capped: false });
        assert!(!h.held());
    }

    #[test]
    fn the_hold_follows_a_fake_clock_through_the_flight() {
        // The whole path of the watch, on a clock of the test's: a call is noted at 1,000, looked at every 250 ms.
        let f = Flight::new();
        let rule = HoldRule::DEFAULT;
        let mut h = Hold::default();
        let mut taken_at = None;
        let mut dropped_at = None;
        let ticket = f.enter_at(1_000, clock_now, 512, 40);
        let mut ticket = Some(ticket);
        let mut now = 1_000;
        while now < 100_000 {
            now += 250;
            if now == 41_000 {
                ticket = None;
            }
            match h.step(&rule, f.oldest(now)) {
                Step::Take(c) => {
                    assert_eq!((c.tiles, c.runs), (512, 40));
                    taken_at = Some(now);
                }
                Step::Drop { capped } => {
                    assert!(!capped);
                    dropped_at = Some(now);
                }
                Step::Nothing => {}
            }
        }
        drop(ticket);
        assert_eq!(taken_at, Some(5_000));
        assert_eq!(dropped_at, Some(41_000));
    }

    #[test]
    fn a_cap_that_is_off_admits_everything_and_defers_nothing() {
        // (The tests read the switch as off unless `VICTORY_TILE_CAP=1`.)
        if on() {
            return;
        }
        assert_eq!(take_deferred(), 0);
        assert!(admit(256, false, || panic!("not asked while off")));
        assert!(admit(1, true, || panic!("not asked while off")));
        assert_eq!(take_deferred(), 0);
        assert!(!super::engaged());
        assert!(retry_ok(RETRY_BIT));
    }

    #[test]
    fn the_line_and_the_report_say_what_they_say_with_nothing_in_flight() {
        let line = line();
        assert!(line.starts_with("tile cap (VICTORY_TILE_CAP, "), "{line}");
        let report = report();
        assert!(
            report.contains("no call in progress") || report.contains("in call #"),
            "{report}"
        );
        assert!(report.contains("pages pending"), "{report}");
    }

    static CLOCK: AtomicU64 = AtomicU64::new(10);

    fn ticking_clock() -> u64 {
        CLOCK.fetch_add(1, Relaxed)
    }

    #[test]
    fn calls_entering_and_leaving_on_many_threads_never_hide_or_invent_the_oldest() {
        let f = Flight::new();
        let long = f.enter_at(1, ticking_clock, 777, 9);
        let stop = AtomicBool::new(false);
        let bad = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for t in 0..4u32 {
                let (f, stop) = (&f, &stop);
                scope.spawn(move || {
                    let mut n = 0u64;
                    while !stop.load(Relaxed) && n < 50_000 {
                        let call = f.enter_at(CLOCK.fetch_add(1, Relaxed), ticking_clock, t + 1, 1);
                        std::hint::spin_loop();
                        drop(call);
                        n += 1;
                    }
                });
            }
            scope.spawn(|| {
                for _ in 0..50_000 {
                    // The call that began first is the oldest at every look, whatever comes and goes beside it.
                    match f.oldest(CLOCK.load(Relaxed) + 1_000_000) {
                        Some(c) if c.seq == 1 && c.tiles == 777 && c.runs == 9 => {}
                        _ => {
                            bad.fetch_add(1, Relaxed);
                        }
                    }
                }
                stop.store(true, Relaxed);
            });
        });
        assert_eq!(bad.load(Relaxed), 0);
        assert_eq!(f.in_flight(), 1);
        drop(long);
        assert_eq!(f.in_flight(), 0);
        assert!(f.oldest(CLOCK.load(Relaxed)).is_none());
    }

    #[test]
    fn a_hold_that_finds_no_watchdog_is_not_counted_as_held() {
        // (The keeper is not armed in these tests.)
        assert!(!victory_game::watchdog::armed());
        let before = (
            STATS[HOLDS].load(Relaxed),
            STATS[HOLDS_UNARMED].load(Relaxed),
        );
        let mut watcher = Watcher::new(HoldRule {
            after: 1,
            max: 60_000,
        });
        let call = FLIGHT.enter_at(1, ticking_clock, 3, 1);
        let mut dumped = Vec::new();
        watcher.look(crate::stuck::clock_ms() + 5_000, &mut |why: &str| {
            dumped.push(why.to_string())
        });
        assert_eq!(dumped.len(), 1, "{dumped:?}");
        drop(call);
        watcher.look(crate::stuck::clock_ms() + 5_100, &mut |_: &str| {});
        assert_eq!(STATS[HOLDS].load(Relaxed), before.0, "counted as held");
        assert!(STATS[HOLDS_UNARMED].load(Relaxed) > before.1);
    }
}

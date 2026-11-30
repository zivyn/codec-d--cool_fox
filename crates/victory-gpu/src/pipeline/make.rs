//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.
//!
//! A wait is only made where it can end in the pipeline: behind hundreds of
//! others, or with every worker busy for seconds, it cannot, and the frame
//! used to spend the whole budget, frame after frame (seven minutes of 500 ms
//! frames in the prologue), to drop the draw anyway. Now a thread waits for a
//! pipeline only if the time workers have been taking per pipeline says it
//! will be made within what is left of the budget ([`until_made`]); and the
//! pipelines the frame being recorded asks for are made before the ones
//! asked for in frames before it (`Queue::recent`).
//! `VICTORY_PIPELINE_PRIORITY=0`: as before. A dispatch is not dropped that
//! way at all ([`compute_budget`]): what it computes may be done once and kept
//! by the title, and it waits for its pipeline. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::budget;
use super::cold;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// A compute program: what it computes may be done once and kept (a
    /// head's blend shape mappings, mip levels, colour tables), so a dispatch
    /// of it is not dropped for want of a host pipeline ([`compute_budget`]).
    compute: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
    /// The frame (plus one) of the last request that put it in `Queue::recent`,
    /// and its place there.
    touched: AtomicU64,
    seq: AtomicU64,
    /// When a worker began making it, in microseconds since [`epoch`] plus one.
    making_at: AtomicU64,
    /// Whether a worker took it from the lanes of what draws have asked for
    /// (a draw is dropped for it now), not from the early ones.
    taken_asked: AtomicBool,
    /// A per-material ray-tracing resolve (`CS_RaytracingResolve`) that is made in the
    /// background (`VICTORY_RESOLVE_ASYNC`): a dispatch of it never waits, it is dropped
    /// while the pipeline is being made. There are about a thousand of these programs
    /// and the driver takes seconds for each.
    background: bool,
    /// Taken by a worker from the resolves' own lane ([`Queue::resolves`]).
    as_resolve: AtomicBool,
    /// The last title frame (plus one) a draw or dispatch asked for it and found it not made
    /// ([`newest_asked`]; 0: none yet).
    asked_frame: AtomicU64,
    /// Whether the log has said that a frame went on without it ([`proceeded`]).
    said_proceeded: AtomicBool,
    /// Queued in [`Queue::prelude`] at the title's creation of it ([`cold::prelude_wanted`]), and never asked for since:
    /// it is not counted in [`WAITING`] (the batch the user is told about is what draws ask for) until a draw asks.
    uncounted: AtomicBool,
    /// It was queued by the prelude (kept, for counting how many of those a draw asked for later).
    prelude: AtomicBool,
    /// Taken by a worker from the prelude's lane ([`Queue::prelude_now`]).
    as_prelude: AtomicBool,
    /// No earlier run drew or dispatched with a pipeline of this key ([`super::library::wanted_early`] when the title
    /// created it): the library does not hold it, so making it is a compile and not a load ([`expected_for_draw`]).
    unseen: bool,
}

/// Whether the ray-tracing resolves are made in the background (on; `VICTORY_RESOLVE_ASYNC=0` turns it off,
/// and so does `VICTORY_COLD_START=0`). They are made at all only with `VICTORY_RT_RESOLVE=1` and no structure
/// builder ([`resolve_runs`]): without structures every ray misses and a dispatch of one writes nothing, so a
/// dispatch dropped while its pipeline is made is what it is when they are left out, and there is nothing to
/// lose by not waiting.
///
/// The ~1,000 programs that shade the hits of the title's rays (`CS_RaytracingResolve`) are
/// 60 KB each and cost the driver seconds apiece: on a cold cache the title's first world
/// frame binds some 175 of them, and the thread that translates the list waited for each
/// dispatch's pipeline (120 s at most each, [`compute_budget`]). Here a dispatch of one never
/// waits: it is dropped while the pipeline is being made, as it is when they are left out
/// (`VICTORY_RT_RESOLVE=0`), and shows again the frame after the pipeline is made. They have
/// a lane of their own in the queue ([`Queue::resolves`]) that keeps a share of the workers
/// for the pipelines everything else asks for, and they are made only while the host has
/// memory for them ([`ram_room`]).
///
/// With the structure builder (`VICTORY_BVH_BUILDER=1`) the hits shade what the builder made
/// and the picture needs them in the frame that asks: they are waited for as every compute
/// program is.
///
/// Ported from `trustno1-coder/VIctory-NVIDIA` #402 (Kikoarl, from `fxceless/victory-fork`
/// 52dfd12, GPL-3.0-or-later).
fn resolve_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        resolve_async_for(
            cold::forced_by("VICTORY_RESOLVE_ASYNC").unwrap_or_else(cold::enabled),
            std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"),
        )
    })
}

fn resolve_async_for(switch: bool, builder: bool) -> bool {
    switch && !builder
}

/// Dispatches dropped because their resolve was still being made, since the start.
static NOT_WAITED: AtomicU64 = AtomicU64::new(0);

/// Whether a compute container is one of the ray-tracing resolves (`victory warm` tells them from
/// the book's containers, without a pipeline).
pub(super) fn is_resolve(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RaytracingResolve";
    container.windows(NAME.len()).any(|w| w == NAME)
}

fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

/// Whether `shaders` hold one of the title's programs that shade ray-tracing hits.
pub(super) fn shaders_are_resolve(shaders: &[Arc<Shader>]) -> bool {
    named(shaders, b"CS_RaytracingResolve")
}

/// Whether the programs that shade ray-tracing hits (the ~1,000 `CS_RaytracingResolve` pipelines, 60 KB and
/// seconds of driver compile each: 13 to 15 minutes of a cold start) run: with the structure builder
/// (`VICTORY_BVH_BUILDER=1`), whose structures the hits are real in; without it only when
/// `VICTORY_RT_RESOLVE=1` says so (`choice`: [`cold::forced`] of the variable). Without structures every ray
/// misses, the programs find no hit to shade and write nothing, so the default follows the builder: off
/// while it is off (`tasks/rtcost1.md`; they ran by default from integ17 to integ35).
pub(super) fn hits_run(builder: bool, choice: Option<bool>) -> bool {
    builder || choice == Some(true)
}

/// [`hits_run`] without the builder, as `VICTORY_RT_RESOLVE`'s text says it (a `VICTORY_AB` phase's value too).
pub(super) fn resolve_runs(text: Option<&str>) -> bool {
    hits_run(false, cold::forced(text))
}

/// Which of the title's ray-tracing passes are left out, as `(the shading of
/// hits, the activation of probe rays)`, by what the switches say.
///
/// The hits are left out unless the builder is on or `VICTORY_RT_RESOLVE=1` ([`hits_run`]): that
/// saves their compile time, and with no structures built changes nothing the picture reads. The one that
/// activates probe rays runs unless `VICTORY_ACTIVATE_RAYS=0` (the tiles of the screen
/// probes are then never marked and keep what they held, in blocks of the
/// picture's tiles, and runs with it left out showed the white-out), builder or not.
fn passes_left_out(
    builder: bool,
    rt_resolve: Option<&str>,
    activate_rays: Option<&str>,
) -> (bool, bool) {
    let hits = !hits_run(builder, cold::forced(rt_resolve));
    let activation = activate_rays == Some("0");
    (hits, activation)
}

/// Whether this run's switches leave the ray-tracing hit shading out (no host pipeline is made for it).
pub(super) fn hits_left_out() -> bool {
    left_out_passes().0
}

/// Whether `VICTORY_AB` names `VICTORY_RT_RESOLVE` (diagnostics builds): the hit shading is then flipped
/// at the dispatch, so its pipelines are made in both arms.
fn ab_flips_the_hits() -> bool {
    crate::ab::bit("VICTORY_RT_RESOLVE").is_some()
}

/// `(hits, activation)` as [`passes_left_out`] says for this run's switches.
fn left_out_passes() -> (bool, bool) {
    static LEFT_OUT: OnceLock<(bool, bool)> = OnceLock::new();
    *LEFT_OUT.get_or_init(|| {
        let var = |name| std::env::var(name).ok();
        let rt_resolve = if ab_flips_the_hits() { Some("1".to_owned()) } else { var("VICTORY_RT_RESOLVE") };
        passes_left_out(
            std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"),
            rt_resolve.as_deref(),
            var("VICTORY_ACTIVATE_RAYS").as_deref(),
        )
    })
}

/// Shader hashes whose pipelines are left out in every build
/// (`VICTORY_LEAVE_OUT=<16 hex digits>[,..]`, off when unset). From the
/// VIctory-NVIDIA fork (trustno1-coder), which leaves out the decal heap's
/// relocation program (translatable for 32-lane hosts through host waves that
/// meet by spinning: 11.85 ms of the card a frame in its first gameplay area)
/// and the heat-haze pass. The hashes are not in the repository.
fn leave_out_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("VICTORY_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

/// Which programs this run leaves out, as text (what `victory warm --compute` keeps with the
/// compute programs it has written down, to write them down again when it changes).
pub(super) fn left_out_signature() -> String {
    let (hits, activation) = left_out_passes();
    let named = leave_out_hashes();
    if named.is_empty() {
        format!("hit shading left out: {hits}, probe ray activation left out: {activation}")
    } else {
        format!("hit shading left out: {hits}, probe ray activation left out: {activation}, named: {}", named.join(","))
    }
}

pub(super) fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    let (hits, activation) = left_out_passes();
    if !leave_out_hashes().is_empty() && shaders.iter().any(|s| leave_out_hashes().contains(&s.hash)) {
        return Some("named in VICTORY_LEAVE_OUT, left out");
    }
    if hits && named(shaders, b"CS_RaytracingResolve") {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    if activation && named(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some("ray activation shader without BVH, left out");
    }
    None
}

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        matches!(
            s.hash.as_str(),
            "970c4fbb3b017c0e"
                | "068c90badc86f1fd"
                | "e4a7e088c7780ce8"
                | "ebe4e53f031f5249"
                | "2cc4c197ee29e291"
                | "369cbe906ea72764"
        ) || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
    })
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// What identifies a title pipeline across runs: its shaders and state.
pub(super) fn key_of(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let key = key_of(&shaders, graphics.as_deref());
        let unseen = never_drawn(&key);
        let scene_input = scene_input(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input;
        let left_out = left_out(&shaders);
        let background = resolve_async() && named(&shaders, b"CS_RaytracingResolve");
        Pending {
            compute: shaders.iter().any(|s| s.stage == "compute"),
            background,
            screen,
            scene_input,
            left_out,
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            key,
            used: AtomicBool::new(false),
            touched: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            making_at: AtomicU64::new(0),
            taken_asked: AtomicBool::new(false),
            as_resolve: AtomicBool::new(false),
            asked_frame: AtomicU64::new(0),
            said_proceeded: AtomicBool::new(false),
            uncounted: AtomicBool::new(false),
            prelude: AtomicBool::new(false),
            as_prelude: AtomicBool::new(false),
            unseen,
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let began = Instant::now();
            self.making_at.store(began.duration_since(epoch()).as_micros() as u64 + 1, Ordering::Relaxed);
            super::library::take_compiled();
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
            let compiled = super::library::take_compiled();
            if self.as_prelude.load(Ordering::Relaxed) {
                // (Not what a draw waits for, and not a batch: the average and the batch say what the title's
                // own asks cost.)
                PRELUDE_US.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            } else {
                note_made(began.elapsed(), self.background, compiled);
            }
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some(p.left_out.map_or_else(|| "being made".into(), |why| format!("not made: {why}"))),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// What a thread recording a dispatch waits for its pipeline at most, whatever
/// the frame has spent: a dispatch dropped is a result lost, and the title
/// does not always redo it (a black head after a cold start: the one dispatch
/// that maps the blend shapes of the head was dropped behind the budget and
/// never came back). The frame
/// that waits asks for nothing more, and what it asked for is made first
/// (`Queue::recent`), so the wait is the pipelines' own making, not the queue
/// of the world's. `VICTORY_COMPUTE_WAIT_MS` (120 s; 0: as the draws, dropped past
/// the frame's budget). The title's watchdog is held meanwhile. That is the limit of one wait: all the waits of a
/// title frame together are cut to the frame's window ([`budget`], `VICTORY_FRAME_BUDGET_MS`, 5 s), past which the
/// dispatch is dropped as the draws are.
fn compute_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_COMPUTE_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(120_000);
        Duration::from_millis(millis)
    })
}

/// Whether `p` is a pipeline whose dispatches wait for it ([`compute_budget`]).
fn waited_for(p: &Pending) -> bool {
    p.compute && !compute_budget().is_zero()
}


/// Whether a wait is skipped that cannot end in the pipeline, and the frame's
/// own requests go first (`VICTORY_PIPELINE_PRIORITY=0`: as before).
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_PIPELINE_PRIORITY=0`: a wait decides for itself whether to
/// give up, and a touch moves a queued pipeline up only if it is on: a pipeline moved before the switch went off keeps
/// its place, one asked for after it is made in the order it came in.)
fn prioritised() -> bool {
    crate::ab::live_value!("VICTORY_PIPELINE_PRIORITY", bool, crate::ab::unless_zero)
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// What making a pipeline has taken lately, in microseconds (a moving average
/// of the last eight or so; 0 before the first), the workers that are not
/// screen-only, and how many of them are making one now.
static AVERAGE_US: AtomicU64 = AtomicU64::new(0);
/// The same of the pipelines the library did not hold, which the driver compiled (0 before the first): a compile takes
/// seconds where a load takes milliseconds, and the average above is mostly loads (a run's 2,300 of 2,500 pipelines).
static COMPILE_US: AtomicU64 = AtomicU64::new(0);
/// Draws dropped at once because their pipeline had to be compiled and compiles take longer than what was left of the
/// frame's wait ([`expected_for_draw`], `VICTORY_PIPELINE_WAIT_FRESH`).
static FRESH_SKIPS: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);

fn note_made(took: Duration, background: bool, compiled: bool) {
    // (A resolve made in the background is not what a draw waits for: its seconds would tell
    // every wait that the pipelines take too long to be worth it.)
    if !background {
        let old = AVERAGE_US.load(Ordering::Relaxed);
        AVERAGE_US.store(averaged(old, took.as_micros() as u64), Ordering::Relaxed);
        if compiled {
            let old = COMPILE_US.load(Ordering::Relaxed);
            COMPILE_US.store(averaged(old, took.as_micros() as u64), Ordering::Relaxed);
        }
    }
    let us = took.as_micros() as u64;
    BATCH_WORK_US.fetch_add(us, Ordering::Relaxed);
    BATCH_MADE.fetch_add(1, Ordering::Relaxed);
    BATCH_LONGEST_US.fetch_max(us, Ordering::Relaxed);
}

/// What a batch of pipelines (from the queue's first one to its running dry) has
/// cost, for the line that says how parallel it was: when it began (ms since
/// [`epoch`] plus one), the time the workers spent in it, how many they made, the longest.
static BATCH_AT_MS: AtomicU64 = AtomicU64::new(0);
static BATCH_WORK_US: AtomicU64 = AtomicU64::new(0);
static BATCH_MADE: AtomicU64 = AtomicU64::new(0);
static BATCH_LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// A pipeline new to the queue: counted, and a batch begins if it is the first.
fn queued_new() {
    let before = WAITING.fetch_add(1, Ordering::Relaxed);
    if before == 0 {
        BATCH_WORK_US.store(0, Ordering::Relaxed);
        BATCH_MADE.store(0, Ordering::Relaxed);
        BATCH_LONGEST_US.store(0, Ordering::Relaxed);
        BATCH_AT_MS.store(now_ms(), Ordering::Relaxed);
    }
    PEAK.fetch_max(before + 1, Ordering::Relaxed);
}

/// How parallel a batch was: the workers' time in it over the time it took.
fn parallelism(work_us: u64, wall_ms: u64) -> f64 {
    work_us as f64 / 1000.0 / wall_ms.max(1) as f64
}

fn averaged(old: u64, us: u64) -> u64 {
    if old == 0 { us.max(1) } else { (old - old / 8 + us / 8).max(1) }
}

/// How long until a pipeline is made, for one that took `average` to make
/// on average: `ahead` pipelines are to be taken by workers before it, `idle`
/// of the `workers` have nothing to do; or, one a worker has been at for
/// `making`, what is left of the average (nothing past it: it may be close).
/// Zero when nothing is known.
fn until_made(average: Duration, making: Option<Duration>, ahead: u64, idle: u64, workers: u64) -> Duration {
    if average.is_zero() {
        return Duration::ZERO;
    }
    if let Some(elapsed) = making {
        return average.saturating_sub(elapsed);
    }
    if ahead < idle {
        return average;
    }
    // A worker takes the next one each time one finishes, `workers` of them
    // in an average.
    average + average.mul_f64((ahead - idle + 1) as f64 / workers.max(1) as f64)
}

/// [`until_made`] for `p` as the queue is now.
fn expected(p: &Pending) -> Duration {
    let average = Duration::from_micros(AVERAGE_US.load(Ordering::Relaxed));
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    let making = match p.queue_state.load(Ordering::Relaxed) {
        MAKING => {
            let at = p.making_at.load(Ordering::Relaxed);
            let now = Instant::now().duration_since(epoch()).as_micros() as u64 + 1;
            Some(Duration::from_micros(if at == 0 { 0 } else { now.saturating_sub(at) }))
        }
        _ => None,
    };
    let ahead = p.seq.load(Ordering::Relaxed).saturating_sub(RECENT_FRONT.load(Ordering::Relaxed));
    until_made(average, making, ahead, workers.saturating_sub(busy), workers)
}

/// Whether a draw does not wait for a pipeline the library does not hold, when the compiles of this run
/// take longer than the wait has left (`VICTORY_PIPELINE_WAIT_FRESH=1`; off).
///
/// The average [`expected`] goes by is over every pipeline a worker made, and nine in ten are loaded
/// from the library in 25 ms: after a compile of 2.7 s it reads 360 ms and falls back at once, so a
/// draw whose pipeline is new waited its whole half second, and the one after it, frame after frame,
/// to drop the draw anyway (CRIT-D1: 25 of the 31 logged waits that ended without a pipeline were
/// the full 500 ms, 81 of them and 47 s by the end of the world's loading; the lane stood idle at a
/// gate and the title at its present for each, 0.2-0.5 s frames, every few seconds in each new
/// area). The draw is dropped now and drawn in the frame after the pipeline is made, which is when
/// it would have been drawn after the futile wait too.
fn fresh_wait() -> bool {
    crate::ab::live_flag!("VICTORY_PIPELINE_WAIT_FRESH")
}

/// Whether no earlier run drew or dispatched with the pipeline of `key`, nor has this one yet: the library has not
/// been given it to hold.
fn never_drawn(key: &str) -> bool {
    !super::library::wanted_early(key)
}

/// What a wait for a pipeline that has to be compiled expects, given `own`, what [`until_made`] says of it by the
/// average of all, the average of the compiles `compile` (zero: none yet) and, if a worker is at it, for how long: not
/// less than a compile takes, less what it has taken. A pipeline the library holds is only loaded, and `own` stands.
fn until_compiled(own: Duration, compile: Duration, making: Option<Duration>) -> Duration {
    own.max(compile.saturating_sub(making.unwrap_or_default()))
}

/// [`expected`] for a draw's wait: [`until_compiled`] if the switch is on and no earlier run drew with this pipeline.
fn expected_for_draw(p: &Pending) -> Duration {
    let own = expected(p);
    if !fresh_wait() || !p.unseen {
        return own;
    }
    let making = (p.queue_state.load(Ordering::Relaxed) == MAKING).then(|| {
        let at = p.making_at.load(Ordering::Relaxed);
        let now = Instant::now().duration_since(epoch()).as_micros() as u64 + 1;
        Duration::from_micros(if at == 0 { 0 } else { now.saturating_sub(at) })
    });
    until_compiled(
        own,
        Duration::from_micros(COMPILE_US.load(Ordering::Relaxed)),
        making,
    )
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// While a batch of pipelines is being made, what the user is told (the window's caption, the panel's line):
/// how many of the known ones are ready and how long the rest will take; `None` when little is queued.
pub(crate) fn progress() -> Option<String> {
    cold::shown(WAITING.load(Ordering::Relaxed))
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    ready_with(p, crate::frame::current(), &WINDOW, budget::limit())
}

/// What the title frames have waited for pipelines, as one window ([`budget`]).
static WINDOW: budget::Window = budget::Window::new();

/// Says, every few seconds, that the title has not begun a frame for that long and what of ours is waiting for
/// pipelines then: when the title's own watchdog ends the run, the log says whether pipelines were the stall
/// (started with the first wait for one).
fn watch_stall() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-stall".into()).spawn(|| {
            let (mut frame, mut since, mut said) = (crate::frame::current(), Instant::now(), Duration::ZERO);
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let now = crate::frame::current();
                if now != frame {
                    (frame, since, said) = (now, Instant::now(), Duration::ZERO);
                    continue;
                }
                let stood = since.elapsed();
                if stood >= STALL_SAYS && stood >= said + STALL_SAYS {
                    said = stood;
                    tracing::warn!(
                        frame,
                        seconds = stood.as_secs(),
                        pipelines_queued = WAITING.load(Ordering::Relaxed),
                        threads_waiting_for_a_dispatch_pipeline = COMPUTE_WAITERS.load(Ordering::Relaxed),
                        proceeded_without = PROCEEDED.load(Ordering::Relaxed),
                        "the title has not begun a frame for this long (its own watchdog ends it at 30 s without a heartbeat)"
                    );
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread to report a stalled frame");
        }
    });
}

/// How long the title may stand without a frame before the stall is said, and again.
const STALL_SAYS: Duration = Duration::from_secs(8);

/// [`ready`] for title frame `frame`, with the frame's window given: `frame_limit` is how long it lasts (`None`: no window, each kind of
/// pipeline has its own limit only).
fn ready_with<'a>(
    p: &'a Arc<Pending>,
    frame: u64,
    window: &budget::Window,
    frame_limit: Option<Duration>,
) -> Option<&'a HostPipeline> {
    if p.left_out.is_some() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        if p.prelude.load(Ordering::Relaxed) {
            // (Made before the first draw wanted it, or still to be made: the gain of the prelude and what it missed.)
            let counter = if p.made.get().is_some() {
                &PRELUDE_HIT
            } else {
                &PRELUDE_LATE
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
    if p.made.get().is_none() {
        watch_stall();
        if !p.background {
            // (The title is stalled on pipelines: [`cold::title_stalled`].)
            LAST_UNMADE_MS.store(now_ms(), Ordering::Relaxed);
        }
        start(p, REQUESTED);
        p.asked_frame.store(frame + 1, Ordering::Relaxed);
        if p.background {
            // Made in the background: this dispatch is dropped, whatever the frame has waited.
            // (It is not in the lane of the frame's own requests either: that one has no
            // limit of workers.) A resolve a worker made inline (no workers) is returned below.
            if p.made.get().is_none() {
                let n = NOT_WAITED.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        n,
                        being_made = WAITING.load(Ordering::Relaxed),
                        "ray-tracing resolves dropped while their pipeline is being made, not waited for (VICTORY_RESOLVE_ASYNC)"
                    );
                }
            }
        } else {
            touch(p, frame);
            let began = Instant::now();
            // What is left of the frame's window, for all waits and threads together: past it the frame goes
            // on without the pipeline, whatever the limit of its kind.
            let rest = frame_limit.map(|limit| window.rest(frame, began, limit));
            if waited_for(p) {
                wait_for_compute(p, budget::capped(compute_budget(), rest), rest.is_some());
            } else {
                wait(p, frame, rest);
            }
            if let Some(rest) = rest
                && p.made.get().is_none()
            {
                proceeded(p, frame, began.elapsed(), rest);
            }
        }
    }
    p.made.get()?.as_ref()
}

/// Frames that went on without a pipeline a draw or dispatch asked for, since the start (the wait ended with the
/// pipeline not made, after a wait that mattered or with the frame's window over), and what they waited, in ms.
static PROCEEDED: AtomicU64 = AtomicU64::new(0);
static PROCEEDED_MS: AtomicU64 = AtomicU64::new(0);

/// How long a wait that ends without its pipeline is worth a line: the shorter ones are the half second a frame the
/// draws always had, which `VICTORY_PIPELINE_WAIT_MS` says.
const WORTH_SAYING: Duration = Duration::from_millis(100);

/// A draw or dispatch of frame `frame` goes on without its pipeline, which is not made: after `waited` here, with
/// `rest` of the frame's window left when it began (zero: the window was over, nothing was waited). Logged once for
/// each pipeline (the first 300, then at each power of two), counted for all.
fn proceeded(p: &Pending, frame: u64, waited: Duration, rest: Duration) {
    if waited < WORTH_SAYING && !rest.is_zero() {
        return;
    }
    let n = PROCEEDED.fetch_add(1, Ordering::Relaxed) + 1;
    PROCEEDED_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
    if p.said_proceeded.swap(true, Ordering::Relaxed) || (n > 300 && !n.is_power_of_two()) {
        return;
    }
    let kind = if p.compute {
        "dispatch"
    } else if p.screen {
        "pass over the screen"
    } else {
        "draw"
    };
    tracing::info!(
        frame,
        ms = waited.as_millis() as u64,
        window_over = rest.is_zero(),
        kind,
        shaders = %hashes(p),
        n,
        "frame proceeded without pipeline: the draw or dispatch is dropped, the pipeline stays queued (the frame's wait budget, VICTORY_FRAME_BUDGET=0: off)"
    );
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    // The title's thread makes it, for as long as it takes.
    let _hold = p.made.get().is_none().then(|| {
        victory_game::watchdog::hold("host pipeline made on a title thread")
    });
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    if p.left_out.is_some() {
        return;
    }
    if !p.shaders.is_empty() && (p.scene_input || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    } else if prelude_takes(p) {
        prelude(p);
    }
}

/// Whether the cold prelude is on for this process: `VICTORY_COLD_PRELUDE=1` on a cache with no early list
/// ([`cold::prelude_wanted`]).
fn prelude_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let forced = cold::forced_by("VICTORY_COLD_PRELUDE");
        // (The early list is read only if the switch is on: nothing else is asked of the cache here.)
        let on =
            forced == Some(true) && cold::prelude_wanted(forced, super::library::first_launch());
        if forced == Some(true) {
            tracing::info!(
                on,
                cap_kb = prelude_cap() / 1024,
                "cold prelude (VICTORY_COLD_PRELUDE=1: only on a cache with no early list)"
            );
        }
        on
    })
}

/// The size a compute container may be to be made by the prelude (`VICTORY_COLD_PRELUDE_KB`).
fn prelude_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| cold::prelude_cap(std::env::var("VICTORY_COLD_PRELUDE_KB").ok().as_deref()))
}

/// Whether the prelude makes `p` before any draw asks: a compute program alone, small, that this start does not
/// leave out.
fn prelude_takes(p: &Pending) -> bool {
    prelude_on()
        && p.left_out.is_none()
        && !p.background
        && !p.scene_input
        && cold::prelude_takes(
            p.shaders.iter().filter(|s| s.stage == "compute").count(),
            p.shaders.iter().filter(|s| s.stage != "compute").count(),
            p.shaders.first().map_or(0, |s| s.container.len()),
            prelude_cap(),
        )
}

/// Pipelines the prelude queued, made, and what a draw asked for of them (first ask: found made, or not yet), and
/// the worker time they took, in microseconds.
static PRELUDE_QUEUED: AtomicU64 = AtomicU64::new(0);
static PRELUDE_MADE: AtomicU64 = AtomicU64::new(0);
static PRELUDE_HIT: AtomicU64 = AtomicU64::new(0);
static PRELUDE_LATE: AtomicU64 = AtomicU64::new(0);
static PRELUDE_US: AtomicU64 = AtomicU64::new(0);

/// Queues `p` in the prelude's lane (at the title's creation of it). Nothing happens when there are no workers.
fn prelude(p: &Arc<Pending>) {
    if !workers() {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.push_prelude(p) {
        PRELUDE_QUEUED.fetch_add(1, Ordering::Relaxed);
        AVAILABLE.notify_one();
    }
}

/// Whether there is memory for one more prelude compile (the title's own use comes first).
fn prelude_ram_ok() -> bool {
    ram_room(
        crate::host::available_physical_ram(),
        cold::PRELUDE_FREE_FLOOR,
    )
}

/// Whether a pipeline is asked for when the title binds it, not when the
/// thread that translates its list reaches the draw: while the start is cold
/// ([`cold::cold`]; `VICTORY_PIPELINE_AHEAD=1` always, `=0` never).
///
/// A cold cache cannot start anything early (nothing says what the title will
/// draw with), and the title's first world frame binds hundreds of compute
/// programs of 60 KB and more, 4 s of driver compile each. The threads that
/// translate a list wait for each dispatch's pipeline (`wait_for_compute`)
/// before they read the next call, so the next program was only asked for when
/// the one before it was made: of the 8 workers one worked, 175 programs in 13
/// minutes (run I18-cold: 16 of its 21 minutes were that single frame). The title
/// writes the whole list down before any of it is translated, so what it binds is
/// known long before the dispatch is reached: [`ahead`] queues it at the bind.
fn ahead_on() -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    cold::asks_at_the_bind(*FORCED.get_or_init(|| cold::forced_by("VICTORY_PIPELINE_AHEAD")), cold::cold())
}

/// Pipelines [`ahead`] queued.
static AHEADS: AtomicU64 = AtomicU64::new(0);

/// Whether a bind asks for `p`: the switch is on, and it is not queued yet, left out, or empty.
fn asks_ahead(on: bool, p: &Pending) -> bool {
    on && p.queue_state.load(Ordering::Relaxed) < REQUESTED && p.left_out.is_none() && !p.shaders.is_empty()
}

/// Asks for `p` without waiting for it, from the title's own thread at the
/// bind (`VICTORY_PIPELINE_AHEAD`): it goes into the lane of the requested ones,
/// behind what draws have asked for already and ahead of the early ones. Nothing
/// happens when it is queued or made, when it is left out, or when there are no
/// workers: the title's thread never makes one itself here.
pub(crate) fn ahead(p: &Arc<Pending>) {
    if !asks_ahead(ahead_on(), p) || !workers() {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, REQUESTED) {
        if new {
            queued_new();
        }
        AHEADS.fetch_add(1, Ordering::Relaxed);
        AVAILABLE.notify_all();
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for the compute pipeline `p` for `limit` at most, on its own: not out
/// of the frame's budget, which the first thread to wait would take all of
/// (and the others, recording dispatches of their own, would drop them).
fn wait_for_compute(p: &Pending, limit: Duration, windowed: bool) {
    // A wait that cannot end in the pipeline within the frame's window is not made: the pipelines workers have
    // ahead of this one take longer than what is left, and the title would stand there to drop the dispatch anyway.
    if windowed && (limit.is_zero() || (prioritised() && expected(p) > limit)) {
        return;
    }
    let started = Instant::now();
    let _hold = victory_game::watchdog::hold("waiting for a compute pipeline");
    let _waiting = Waiting::begin();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = limit.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed();
    if waited > Duration::from_secs(1) || p.made.get().is_none() {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 300 {
            tracing::info!(
                ms = waited.as_millis() as u64,
                made = p.made.get().is_some(),
                shaders = ?p.shaders,
                "a dispatch waited for its pipeline (VICTORY_COMPUTE_WAIT_MS=0: dropped past the frame's budget)"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::PipelineWaitUs, waited.as_micros() as u64);
        crate::copystat::add(crate::copystat::C::PipelineComputeUs, waited.as_micros() as u64);
        crate::copystat::add(crate::copystat::C::PipelineWaits, 1);
        if p.made.get().is_none() {
            crate::copystat::add(crate::copystat::C::PipelineFutile, 1);
        }
    }
}

/// How much of its budget a frame's waits for the pipelines of world draws are
/// given, in parts of a thousand, and when (ms since [`epoch`]) that last
/// changed (`VICTORY_PIPELINE_WAIT_ADAPT=1`; off).
///
/// A wait that ends with the pipeline made says the next may too; one that ends
/// at the budget with nothing made says the pipeline needs more than the budget,
/// and the frame waited all that time to drop its draw anyway. Each such wait
/// halves the budget (down to `VICTORY_PIPELINE_WAIT_FLOOR_MS`, 100), each made
/// pipeline doubles it, and four quiet seconds give it back whole. In the store's
/// entry a thread waited the whole half second of 50 frames in a row (5.0 s of
/// waiting in each 5.4 s, 25 s in all: the frames were as long as the budget),
/// for the 20 to 30 pipelines that took 2 to 31 s each to make; the draws they
/// were dropped for came when the pipelines did, whatever the frames spent.
/// Dropped draws are drawn again every frame (the passes over the screen and the
/// dispatches, whose results the title may keep, do not take part), so a shorter
/// frame shows a pipeline sooner in time and later in frames: the title's own
/// clock runs on frames.
static ADAPT: Mutex<(u32, u64)> = Mutex::new((FULL_PERMILLE, 0));
const FULL_PERMILLE: u32 = 1000;
const RECOVER_MS: u64 = 4000;

/// Whether the budget follows how the waits end (`VICTORY_PIPELINE_WAIT_ADAPT=1`;
/// off). May change at any instant (`VICTORY_AB`): it is read once per wait.
fn adapt() -> bool {
    crate::ab::live_flag!("VICTORY_PIPELINE_WAIT_ADAPT")
}

/// The least a wait is given when the budget has gone down
/// (`VICTORY_PIPELINE_WAIT_FLOOR_MS`, 100).
fn adapt_floor() -> Duration {
    static FLOOR: OnceLock<Duration> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let ms = std::env::var("VICTORY_PIPELINE_WAIT_FLOOR_MS").ok().and_then(|v| v.trim().parse().ok());
        Duration::from_millis(ms.unwrap_or(100))
    })
}

fn now_ms() -> u64 {
    Instant::now().duration_since(epoch()).as_millis() as u64 + 1
}

/// What the budget is worth now: a share left alone for [`RECOVER_MS`] is whole again.
fn permille_at(state: (u32, u64), now_ms: u64) -> u32 {
    if now_ms.saturating_sub(state.1) >= RECOVER_MS { FULL_PERMILLE } else { state.0 }
}

pub(super) fn permille_now() -> u32 {
    permille_at(*ADAPT.lock().unwrap_or_else(|e| e.into_inner()), now_ms())
}

/// The budget after a wait ended: doubled (to whole) with the pipeline made,
/// halved (to `floor`, in parts of a thousand) without.
fn permille_after(permille: u32, made: bool, floor: u32) -> u32 {
    if made { permille.saturating_mul(2).min(FULL_PERMILLE) } else { (permille / 2).max(floor) }
}

/// `budget` at `permille`, but not under `floor` (nor over `budget`).
fn scaled(budget: Duration, permille: u32, floor: Duration) -> Duration {
    (budget * permille / FULL_PERMILLE).max(floor.min(budget))
}

/// Notes how a wait ended.
fn note_wait(made: bool, full: Duration) {
    let floor = adapt_floor().as_millis() * u128::from(FULL_PERMILLE) / full.as_millis().max(1);
    let floor = floor.min(u128::from(FULL_PERMILLE)) as u32;
    let now = now_ms();
    let mut state = ADAPT.lock().unwrap_or_else(|e| e.into_inner());
    let was = permille_at(*state, now);
    *state = (permille_after(was, made, floor), now);
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64, rest: Option<Duration>) {
    let screen = p.screen && screens_first();
    let full = if screen { screen_budget() } else { wait_budget() };
    if full.is_zero() {
        return;
    }
    // (`VICTORY_PIPELINE_WAIT_ADAPT`, off: world draws only; the passes over
    // the screen and the dispatches keep what they wait.) Read once.
    let adapted = !screen && adapt();
    let budget = if adapted { scaled(full, permille_now(), adapt_floor()) } else { full };
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen too.
    static SPENT: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let spent_of = &SPENT[usize::from(screen)];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget::capped(budget.saturating_sub(spent.1), rest);
        // Not worth a thread's time: the draw is dropped now, and drawn in
        // a later frame, when the pipeline is made.
        if !screen && !left.is_zero() && prioritised() {
            let own = expected(p);
            if own > left || expected_for_draw(p) > left {
                if own <= left {
                    FRESH_SKIPS.fetch_add(1, Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::PipelineSkips, 1);
                return;
            }
        }
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let _hold = victory_game::watchdog::hold("waiting for a host pipeline");
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    let made = p.made.get().is_some();
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::PipelineWaits, 1);
        if !made {
            crate::copystat::add(crate::copystat::C::PipelineFutile, 1);
        }
    }
    // A wait the budget gave its due says whether the next ones are worth it.
    if adapted && left >= adapt_floor().min(full) {
        note_wait(made, full);
    }
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made,
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// Threads that wait for a compute pipeline now: while one does, a title thread
/// is stopped on it and the machine is the pipelines' ([`extra_workers`]).
static COMPUTE_WAITERS: AtomicU64 = AtomicU64::new(0);

/// A wait for a compute pipeline, as long as it lasts, counted in `counter`.
struct Waiting(&'static AtomicU64);

impl Waiting {
    fn begin() -> Waiting {
        let first = COMPUTE_WAITERS.fetch_add(1, Ordering::Relaxed) == 0;
        if first {
            // The workers that sleep until somebody waits are woken. (Under the
            // queue's lock: one about to sleep has looked at the count already.)
            drop(QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
            AVAILABLE.notify_all();
        }
        Waiting(&COMPUTE_WAITERS)
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// What a worker is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    /// Takes whatever is next.
    General,
    /// One of the passes over the screen's two.
    Screen,
    /// One more than the general ones: it works only while a thread waits for a
    /// compute pipeline ([`extra_may_take`]).
    Extra,
}

/// Whether the title's threads leave the logical processors to the pipelines
/// while one waits for its compute pipeline, or the start is cold and the queue is deeper than the general
/// workers (on; `VICTORY_PIPELINE_WIDE=0` none, [`cold`]): the general workers are two thirds of the processors so that
/// the title's frames keep theirs (a worker on the sibling of a busy thread slows
/// it even at the lowest priority), but a title that is stopped on a compile has
/// no frame to keep them for, and the last third was idle for the whole of a cold
/// start's first world frame.
fn wide_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cold::extra_workers_wanted(cold::forced_by("VICTORY_PIPELINE_WIDE")))
}

/// How many workers beyond the `general` ones the switch adds: as many as
/// the processors have (at most 16, the most a default makes) beyond them,
/// none with the number of workers asked for by name or in a machine short of
/// memory (each compile holds hundreds of MB).
fn extra_workers(
    wide: bool,
    asked: Option<usize>,
    processors: usize,
    general: usize,
    limited_ram: bool,
    cold_workers: bool,
) -> usize {
    // (A machine with little memory has them only for a cold start, and each takes a compile only with memory to
    // spare: [`has_ram`].)
    if !wide || asked.is_some() || (limited_ram && !cold_workers) {
        return 0;
    }
    processors.min(16).saturating_sub(general)
}

/// Whether the extra workers also exist on a machine with little memory and rest while the title does not stall
/// (`VICTORY_COLD_WORKERS`, [`cold::cold_workers_wanted`]).
pub(super) fn cold_workers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cold::cold_workers_wanted(cold::forced_by("VICTORY_COLD_WORKERS")))
}

/// Whether this machine has little memory (the workers were counted for it, [`workers`]).
static LIMITED_RAM: AtomicBool = AtomicBool::new(false);

/// When (ms since [`epoch`], plus one; 0: never) a draw or dispatch last asked for a pipeline that was not made:
/// the title is stalled on pipelines for [`cold::STALL_HOLD_MS`] after.
static LAST_UNMADE_MS: AtomicU64 = AtomicU64::new(0);

/// Whether an extra worker takes the next pipeline: while a thread waits for a compute pipeline, or the start
/// is cold and more pipelines are queued than the general workers can take ([`cold::extra_may_take`]).
fn extra_may_take(waiters: u64) -> bool {
    let (cold, queued, general) = (cold::cold(), WAITING.load(Ordering::Relaxed), WORKERS.load(Ordering::Relaxed));
    if !cold_workers() {
        return cold::extra_may_take(waiters, cold, queued, general);
    }
    let stalled = cold::title_stalled(waiters, LAST_UNMADE_MS.load(Ordering::Relaxed), now_ms());
    cold::extra_may_take_scaled(waiters, cold, queued, general, stalled, LIMITED_RAM.load(Ordering::Relaxed))
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            (worker_count(None, std::thread::available_parallelism().map_or(2, |n| n.get())) / 4).max(1)
        }
    })
}

/// How many workers may make ray-tracing resolves at once: all but a quarter of the `workers`,
/// which stay free for the pipelines everything else asks for (`VICTORY_RESOLVE_WORKERS=<n>`:
/// that many, `0`: every worker).
fn resolve_limit_for(workers: usize, asked: Option<usize>) -> usize {
    match asked {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => (workers - workers / 4).max(1),
    }
}

fn resolve_limit() -> usize {
    static ASKED: OnceLock<Option<usize>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| std::env::var("VICTORY_RESOLVE_WORKERS").ok().and_then(|v| v.trim().parse().ok()));
    resolve_limit_for(WORKERS.load(Ordering::Relaxed) as usize, asked)
}

/// Whether the host has the memory for one more compile started in the background (by an extra
/// worker, or for a ray-tracing resolve): each holds hundreds of MB while the driver works on
/// it, and the title's own use of memory comes first. `available` is the free physical memory,
/// `None` when it is not known (then there is room).
fn ram_room(available: Option<u64>, floor: u64) -> bool {
    available.is_none_or(|bytes| bytes >= floor)
}

/// The free physical memory below which no compile starts in the background
/// (`VICTORY_PIPELINE_RAM_FREE_MB`, 1536; 0: no limit).
fn ram_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let mb = std::env::var("VICTORY_PIPELINE_RAM_FREE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(1536) << 20
    })
}

/// The floor an extra worker or a resolve starts a compile above: [`ram_floor`], and on a machine with little memory
/// (where the extras exist for the cold start only) 3 GB, unless the variable names it.
fn start_floor(floor: u64, named: bool, limited: bool) -> u64 {
    const LIMITED_FLOOR: u64 = 3072 << 20;
    if floor == 0 || named || !limited { floor } else { floor.max(LIMITED_FLOOR) }
}

fn has_ram() -> bool {
    let named = std::env::var_os("VICTORY_PIPELINE_RAM_FREE_MB").is_some();
    let floor = start_floor(ram_floor(), named, LIMITED_RAM.load(Ordering::Relaxed) && cold_workers());
    floor == 0 || ram_room(crate::host::available_physical_ram(), floor)
}

/// Whether a worker takes, of the requested pipelines, one a draw of this frame or the one before
/// asked for before the older requests (on; `VICTORY_PIPELINE_NOW_FIRST=0` turns it off, and so does
/// `VICTORY_COLD_START=0`). It changes the order only: the same pipelines are made.
///
/// In the order asked alone, a cold library had the world's requests waiting 10 to 175 s behind
/// requests of scenes the title had already left, and the frame on screen got none of its own
/// until those were made. Passes over the screen, early and slow ones are not touched. (The
/// lane of the frame's own requests, `Queue::recent`, does it for the frame that asked last;
/// this reaches the one before it and the lane of the resolves.)
///
/// Ported from `trustno1-coder/VIctory-NVIDIA` #1125 (101Leafy).
fn now_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cold::forced_by("VICTORY_PIPELINE_NOW_FIRST").unwrap_or_else(cold::enabled))
}

/// The first of `list` still waiting that was asked for in a title frame from `since` on (as
/// the frame plus one, like [`Pending::asked_frame`]), taken out of it; `None` when there is
/// none, or `on` is not set.
fn newest_asked_since(list: &mut VecDeque<Arc<Pending>>, on: bool, since: u64) -> Option<Arc<Pending>> {
    if !on {
        return None;
    }
    let at = list
        .iter()
        .position(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED && p.asked_frame.load(Ordering::Relaxed) >= since)?;
    list.remove(at)
}

fn newest_asked(list: &mut VecDeque<Arc<Pending>>, on: bool) -> Option<Arc<Pending>> {
    // (Frame plus one: the frame before this one is `current`, and 0 is nobody's.)
    newest_asked_since(list, on, crate::frame::current().max(1))
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
    /// What draws of frame `recent_frame` asked for and is not made, in the
    /// order they asked: before `requested`, which has them too and those
    /// of frames before, whose draws may be done with them.
    recent: VecDeque<Arc<Pending>>,
    recent_frame: u64,
    /// How many were ever put in `recent`.
    next_seq: u64,
    /// Requested ray-tracing resolves ([`Pending::background`]), and how many are being made
    /// ([`resolve_limit`]). They are hundreds at once and take seconds each: in the one lane
    /// of the requested pipelines every other pipeline a draw asked for stood behind them.
    resolves: VecDeque<Arc<Pending>>,
    resolves_now: usize,
    /// The cold prelude's compute programs ([`cold::prelude_wanted`]): after everything else, while a worker may
    /// take them ([`Queue::prelude_room`]), until the title has asked for enough pipelines ([`Queue::demanded`]).
    prelude: VecDeque<Arc<Pending>>,
    prelude_now: usize,
    /// How many prelude pipelines workers may be making at once now: 0 while nothing may start (the memory is short,
    /// or the window is over, or none is queued); set by [`next`] before it looks.
    prelude_room: usize,
    /// The window is over: no more are queued, those queued are let go.
    prelude_closed: bool,
    /// How many pipelines were ever asked for (queued as requested, once each).
    demanded: u64,
}

/// The place in `Queue::recent` of its first entry (see [`Pending::seq`]).
static RECENT_FRONT: AtomicU64 = AtomicU64::new(0);

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
            recent: VecDeque::new(),
            recent_frame: 0,
            next_seq: 0,
            resolves: VecDeque::new(),
            resolves_now: 0,
            prelude: VecDeque::new(),
            prelude_now: 0,
            prelude_room: 0,
            prelude_closed: false,
            demanded: 0,
        }
    }

    /// Queues `p` for the prelude, unless its window is over or it is queued already. Whether it was.
    fn push_prelude(&mut self, p: &Arc<Pending>) -> bool {
        if self.prelude_closed || p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED {
            return false;
        }
        p.queue_state.store(EARLY, Ordering::Relaxed);
        p.uncounted.store(true, Ordering::Relaxed);
        p.prelude.store(true, Ordering::Relaxed);
        self.prelude.push_back(p.clone());
        true
    }

    /// The prelude's window is over: those still queued are let go (a draw that asks for one queues it as it does
    /// any other, and then it is counted), and no more are taken.
    fn close_prelude(&mut self) {
        if std::mem::replace(&mut self.prelude_closed, true) {
            return;
        }
        let left = self.prelude.len();
        self.prelude.clear();
        self.prelude_room = 0;
        if PRELUDE_QUEUED.load(Ordering::Relaxed) > 0 {
            tracing::info!(
                queued = PRELUDE_QUEUED.load(Ordering::Relaxed),
                made = PRELUDE_MADE.load(Ordering::Relaxed),
                left_unmade = left,
                worker_seconds = PRELUDE_US.load(Ordering::Relaxed) / 1_000_000,
                asked = self.demanded,
                "cold prelude over: the title is asking for the world's pipelines"
            );
        }
    }

    /// Notes that a draw of `frame` asked for `p`, queued as requested.
    fn touch(&mut self, p: &Arc<Pending>, frame: u64) {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED || frame < self.recent_frame {
            return;
        }
        if frame > self.recent_frame {
            self.recent.clear();
            self.recent_frame = frame;
        }
        p.seq.store(self.next_seq, Ordering::Relaxed);
        self.next_seq += 1;
        self.recent.push_back(p.clone());
        self.publish();
    }

    fn publish(&self) {
        RECENT_FRONT.store(self.next_seq - self.recent.len() as u64, Ordering::Relaxed);
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.demanded += 1;
            if cold::prelude_window_over(self.demanded) {
                self.close_prelude();
            }
        }
        // (A prelude pipeline a draw asks for now is a queued pipeline as any other: it begins to count.)
        let counts = prev == NOT_QUEUED || p.uncounted.swap(false, Ordering::Relaxed);
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED && p.background {
            self.resolves.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(counts)
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        self.pop_with(screens_only, slow_limit, resolve_limit())
    }

    /// The next to make: the passes over the screen, what the frame asked for, what draws asked
    /// for before, then the resolves (while fewer than `resolve_limit` are being made), then
    /// the early ones and the slow ones.
    fn pop_with(&mut self, screens_only: bool, slow_limit: usize, resolve_limit: usize) -> Option<Arc<Pending>> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>, state| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == state)
        };
        let mut p = self.screen.pop_front();
        // Whether it comes from a lane of what draws have asked for.
        let mut asked = true;
        if p.is_none() && !screens_only {
            p = unclaimed(&mut self.recent, REQUESTED);
            self.publish();
            p = p.or_else(|| newest_asked(&mut self.requested, now_first()));
            p = p.or_else(|| unclaimed(&mut self.requested, REQUESTED));
            if p.is_none() {
                // (Not asked for as a frame's draw is: nothing waits for it, so it keeps
                // the lowest priority whatever `VICTORY_PIPELINE_BOOST` says.)
                asked = false;
                if self.resolves_now < resolve_limit {
                    p = newest_asked(&mut self.resolves, now_first());
                    p = p.or_else(|| unclaimed(&mut self.resolves, REQUESTED));
                    if let Some(p) = &p {
                        p.as_resolve.store(true, Ordering::Relaxed);
                        self.resolves_now += 1;
                    }
                }
            }
            if p.is_none() {
                asked = false;
                p = unclaimed(&mut self.early, EARLY);
            }
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow, EARLY);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
            // The last: what nothing asked for and no early list names (the first start of a cache).
            if p.is_none() && self.prelude_now < self.prelude_room {
                p = unclaimed(&mut self.prelude, EARLY);
                if let Some(p) = &p {
                    p.as_prelude.store(true, Ordering::Relaxed);
                    self.prelude_now += 1;
                }
            }
        }
        let p = p?;
        p.taken_asked.store(asked, Ordering::Relaxed);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            queued_new();
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Notes that a draw of `frame` asked for `p`, which is queued: the frame's
/// requests are made before the ones of frames before.
fn touch(p: &Arc<Pending>, frame: u64) {
    if !prioritised()
        || p.touched.load(Ordering::Relaxed) == frame + 1
        || p.queue_state.load(Ordering::Relaxed) != REQUESTED
        || (p.screen && screens_first())
    {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.touched.swap(frame + 1, Ordering::Relaxed) != frame + 1 {
        queue.touch(p, frame);
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(role: Role) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        // (Asked only where it matters: by an extra worker, or with resolves waiting.)
        let room = (role != Role::Extra && queue.resolves.is_empty()) || has_ram();
        // (The memory is asked only while the prelude has something queued.)
        queue.prelude_room =
            if role == Role::General && !queue.prelude.is_empty() && prelude_ram_ok() {
                cold::prelude_limit(WORKERS.load(Ordering::Relaxed) as usize)
            } else {
                0
            };
        if (role != Role::Extra || (extra_may_take(COMPUTE_WAITERS.load(Ordering::Relaxed)) && room))
            && let Some(p) = queue.pop_with(role == Role::Screen, slow_limit(), if room { resolve_limit() } else { 0 })
        {
            return p;
        }
        // (A timeout: a resolve held back for want of memory is looked at again.)
        queue = AVAILABLE.wait_timeout(queue, Duration::from_secs(2)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    worker_count_for(asked, processors, false)
}

fn worker_count_for(asked: Option<usize>, processors: usize, limited_ram: bool) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let asked = std::env::var("VICTORY_PIPELINE_WORKERS").ok().and_then(|v| v.trim().parse().ok());
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let limited_ram = crate::residency::limited_host_ram();
        let workers = worker_count_for(asked, processors, limited_ram);
        let extra = extra_workers(wide_on(), asked, processors, workers, limited_ram, cold_workers());
        LIMITED_RAM.store(limited_ram, Ordering::Relaxed);
        tracing::info!(workers, extra, processors, limited_ram, "pipeline workers");
        WORKERS.store(workers as u64, Ordering::Relaxed);
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        for i in 0..workers + extra + screens {
            let role = if i < workers {
                Role::General
            } else if i < workers + extra {
                Role::Extra
            } else {
                Role::Screen
            };
            let screens_only = role == Role::Screen;
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .spawn(move || {
                    // Below the title's own threads (loading, recording),
                    // and the streaming one, which is below normal itself
                    // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
                    let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
                    let mut level = Level::Base;
                    set_priority(lowest, level);
                    loop {
                        let p = next(role);
                        if !screens_only {
                            BUSY.fetch_add(1, Ordering::Relaxed);
                        }
                        // One a draw is dropped for goes at normal priority
                        // (`VICTORY_PIPELINE_BOOST`).
                        let wanted = level_for(!screens_only, p.taken_asked.load(Ordering::Relaxed), boost());
                        if wanted != level {
                            set_priority(lowest, wanted);
                            level = wanted;
                        }
                        if level == Level::Boosted {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::PipelineBoosted, 1);
                        }
                        p.make();
                        if !screens_only {
                            BUSY.fetch_sub(1, Ordering::Relaxed);
                        }
                        if p.as_prelude.load(Ordering::Relaxed) {
                            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                            queue.prelude_now -= 1;
                            PRELUDE_MADE.fetch_add(1, Ordering::Relaxed);
                            AVAILABLE.notify_all();
                        }
                        if p.was_slow.load(Ordering::Relaxed) {
                            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                            queue.slow_now -= 1;
                            AVAILABLE.notify_all();
                        }
                        if p.as_resolve.load(Ordering::Relaxed) {
                            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                            queue.resolves_now -= 1;
                            AVAILABLE.notify_all();
                        }
                        if p.uncounted.swap(false, Ordering::Relaxed) {
                            // (Made by the prelude and never asked for: it was not in the queue the user is told of.)
                            super::library::save(false);
                            continue;
                        }
                        let left = WAITING.fetch_sub(1, Ordering::Relaxed) - 1;
                        if left == 0 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                        cold::note_progress(now_ms(), left);
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The priority a worker runs a pipeline at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Level {
    /// Its own: below the title's threads (or below normal, for the
    /// passes over the screen).
    Base,
    /// Normal, level with the title's threads.
    Boosted,
}

/// What a worker runs a pipeline at: normal when `boost` is on and a draw is
/// dropped for the pipeline now (taken from a lane of what draws asked for), a
/// worker that is not one of the passes over the screen's. Those pipelines
/// are the ones frames wait for, up to half a second each, while the process
/// uses every core: made at the lowest priority a compile that takes a few
/// hundred ms alone took seconds (the store's entry: 120 first binds in 90 s,
/// 21 of them 2 to 31 s from first bind to made, and 25 s in which a thread
/// waited the whole budget of every frame). Early pipelines, made for the
/// next scene while the title plays, stay at the lowest.
fn level_for(general_worker: bool, taken_asked: bool, boost: bool) -> Level {
    if general_worker && taken_asked && boost { Level::Boosted } else { Level::Base }
}

/// Whether pipelines draws wait for are made at normal priority
/// (`VICTORY_PIPELINE_BOOST=1`; off). May change at any instant
/// (`VICTORY_AB`): each pipeline is taken at the level the switch says then.
fn boost() -> bool {
    crate::ab::live_flag!("VICTORY_PIPELINE_BOOST")
}

fn set_priority(lowest: bool, level: Level) {
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let priority = match (level, lowest) {
            (Level::Boosted, _) => THREAD_PRIORITY_NORMAL,
            (Level::Base, true) => THREAD_PRIORITY_LOWEST,
            (Level::Base, false) => THREAD_PRIORITY_BELOW_NORMAL,
        };
        let _ = SetThreadPriority(GetCurrentThread(), priority);
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    let peak = PEAK.swap(0, Ordering::Relaxed);
    if peak >= 10 {
        let wall_ms = now_ms().saturating_sub(BATCH_AT_MS.load(Ordering::Relaxed));
        let work_us = BATCH_WORK_US.load(Ordering::Relaxed);
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            asked_at_the_bind = AHEADS.load(Ordering::Relaxed),
            resolves_dropped = NOT_WAITED.load(Ordering::Relaxed),
            frames_proceeded_without = PROCEEDED.load(Ordering::Relaxed),
            proceeded_wait_ms = PROCEEDED_MS.load(Ordering::Relaxed),
            skipped_for_compiles = FRESH_SKIPS.load(Ordering::Relaxed),
            prelude_made = PRELUDE_MADE.load(Ordering::Relaxed),
            prelude_found_made = PRELUDE_HIT.load(Ordering::Relaxed),
            prelude_asked_before_made = PRELUDE_LATE.load(Ordering::Relaxed),
            "host pipelines all made"
        );
        tracing::info!(
            pipelines = BATCH_MADE.load(Ordering::Relaxed),
            peak_queued = peak,
            wall_ms,
            work_ms = work_us / 1000,
            longest_ms = BATCH_LONGEST_US.load(Ordering::Relaxed) / 1000,
            workers_busy_on_average = (parallelism(work_us, wall_ms) * 10.0).round() / 10.0,
            "the batch of host pipelines: how parallel it was"
        );
        // Where the workers' time went since the start (the batch's is a part of it): the driver's compiles, the
        // translations (read from the shader cache or made), the library's loads; the shader cache's hits and misses.
        let (hits, misses) = crate::shader_cache::counts();
        tracing::info!(
            driver_cpu_s = super::library::DRIVER_US.load(Ordering::Relaxed) / 1_000_000,
            translate_cpu_s = super::library::TRANSLATE_US.load(Ordering::Relaxed) / 1_000_000,
            library_load_cpu_s = super::library::LOAD_US.load(Ordering::Relaxed) / 1_000_000,
            shader_cache_hits = hits,
            shader_cache_misses = misses,
            "where the pipeline workers' time has gone since the start"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ray_tracing_passes_follow_the_builder_and_their_switches() {
        // (hits left out, activation left out)
        // Default, without the builder: the hit shading follows it (off), the activation runs.
        assert_eq!(passes_left_out(false, None, None), (true, false));
        assert_eq!(passes_left_out(false, Some(""), None), (true, false));
        // `VICTORY_RT_RESOLVE=1` keeps the hit shading for an A/B; `0` is the default said aloud.
        assert_eq!(passes_left_out(false, Some("1"), Some("1")), (false, false));
        assert_eq!(passes_left_out(false, Some("0"), None), (true, false));
        // The activation has its own switch, `0` takes it out.
        assert_eq!(passes_left_out(false, None, Some("0")), (true, true));
        assert_eq!(passes_left_out(false, Some("1"), Some("0")), (false, true));
        // The builder: the hits always run (the structures are real), whatever `VICTORY_RT_RESOLVE` says,
        // and only the activation has a switch that takes it out.
        assert_eq!(passes_left_out(true, None, None), (false, false));
        assert_eq!(passes_left_out(true, Some("0"), Some("1")), (false, false));
        assert_eq!(passes_left_out(true, None, Some("0")), (false, true));
    }

    #[test]
    fn the_hit_shading_follows_the_builder_and_an_explicit_switch_overrides_it_without_one() {
        assert!(!hits_run(false, None));
        assert!(hits_run(true, None));
        assert!(hits_run(true, Some(false)));
        assert!(hits_run(false, Some(true)));
        assert!(!hits_run(false, Some(false)));
        // The text of the variable (and of an A/B phase's value): unset is the default, so it is off.
        assert!(!resolve_runs(None));
        assert!(!resolve_runs(Some("0")));
        assert!(resolve_runs(Some("1")));
        assert!(resolve_runs(Some("on")));
    }

    #[test]
    fn resolves_queue_behind_draws_and_leave_workers_free() {
        let of = |background| {
            let mut p = Pending::new(Vec::new(), None);
            p.background = background;
            Arc::new(p)
        };
        let (r1, r2, r3, draw1, draw2) = (of(true), of(true), of(true), of(false), of(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&r1, REQUESTED), Some(true));
        assert_eq!(queue.push(&r2, REQUESTED), Some(true));
        assert_eq!(queue.push(&r3, REQUESTED), Some(true));
        assert_eq!(queue.push(&draw1, REQUESTED), Some(true));

        // Regular draw pipelines jump ahead of queued resolves.
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, 2).unwrap(), &draw1));
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, 2).unwrap(), &r1));
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, 2).unwrap(), &r2));
        assert!(r1.as_resolve.load(Ordering::Relaxed));
        assert!(r2.as_resolve.load(Ordering::Relaxed));
        assert_eq!(queue.resolves_now, 2);
        // They keep the lowest priority: nothing waits for them.
        assert!(!r1.taken_asked.load(Ordering::Relaxed));
        assert!(draw1.taken_asked.load(Ordering::Relaxed));

        // Once the limit is reached, r3 waits so the workers stay free for the draws.
        assert!(queue.pop_with(false, 1, 2).is_none());
        assert_eq!(queue.push(&draw2, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, 2).unwrap(), &draw2));

        // One resolve made frees a place for r3.
        queue.resolves_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, 2).unwrap(), &r3));
    }

    #[test]
    fn the_frames_own_requests_go_first_only_with_the_switch() {
        let asked = |frame| {
            let p = Pending::new(Vec::new(), None);
            p.asked_frame.store(frame, Ordering::Relaxed);
            Arc::new(p)
        };
        let (old, never, recent, newer) = (asked(3), asked(0), asked(9), asked(10));
        let mut list = VecDeque::new();
        for p in [&old, &never, &recent, &newer] {
            p.queue_state.store(REQUESTED, Ordering::Relaxed);
            list.push_back(p.clone());
        }
        // Off: nothing is chosen, the caller takes the oldest.
        assert!(newest_asked_since(&mut list, false, 9).is_none());
        assert_eq!(list.len(), 4);
        // On, with `since` 9 (a request of that frame, plus one, or later): the first such, in turn.
        assert!(Arc::ptr_eq(&newest_asked_since(&mut list, true, 9).unwrap(), &recent));
        assert!(Arc::ptr_eq(&newest_asked_since(&mut list, true, 9).unwrap(), &newer));
        // None asked lately: the oldest is left to the caller.
        assert!(newest_asked_since(&mut list, true, 9).is_none());
        assert_eq!(list.len(), 2);
        // One taken by another lane already is not offered.
        old.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(newest_asked_since(&mut list, true, 1).is_none());
    }

    #[test]
    fn the_resolves_take_all_but_a_quarter_of_the_workers_unless_asked() {
        assert_eq!(resolve_limit_for(16, None), 12);
        assert_eq!(resolve_limit_for(8, None), 6);
        assert_eq!(resolve_limit_for(1, None), 1);
        assert_eq!(resolve_limit_for(0, None), 1);
        assert_eq!(resolve_limit_for(8, Some(3)), 3);
        assert_eq!(resolve_limit_for(8, Some(0)), usize::MAX);
    }

    #[test]
    fn resolves_in_the_background_follow_the_switch_and_leave_the_builder_alone() {
        assert!(resolve_async_for(true, false));
        assert!(!resolve_async_for(false, false));
        // With the structure builder the hits shade what it made: they are waited for.
        assert!(!resolve_async_for(true, true));
    }

    #[test]
    fn a_resolve_in_the_background_is_dropped_without_waiting() {
        let mut p = Pending::new(Vec::new(), None);
        p.background = true;
        // A worker has it already, so `ready` cannot make it inline.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);
        let before = NOT_WAITED.load(Ordering::Relaxed);
        let began = Instant::now();
        assert!(ready(&p).is_none());
        assert!(began.elapsed() < Duration::from_secs(1), "a dispatch waited for its resolve");
        assert!(p.made.get().is_none());
        assert_eq!(NOT_WAITED.load(Ordering::Relaxed), before + 1);
    }

    #[test]
    fn background_compiles_need_free_memory_but_an_unknown_amount_is_no_reason_to_stop() {
        let floor = 1536 << 20;
        assert!(ram_room(Some(4 << 30), floor));
        assert!(ram_room(Some(floor), floor));
        assert!(!ram_room(Some(floor - 1), floor));
        assert!(ram_room(None, floor));
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
        assert_eq!(worker_count_for(None, 8, true), 6);
        assert_eq!(worker_count_for(None, 16, true), 8);
        assert_eq!(worker_count_for(None, 24, true), 8);
        assert_eq!(worker_count_for(Some(12), 8, true), 12);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn the_prelude_is_taken_last_and_only_where_there_is_room() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (a, b, c, early, asked) = (new(), new(), new(), new(), new());
        let mut queue = Queue::new();
        assert!(queue.push_prelude(&a) && queue.push_prelude(&b) && queue.push_prelude(&c));
        // Queued once, and not counted for the batch the user is told about.
        assert!(!queue.push_prelude(&a));
        assert!(a.uncounted.load(Ordering::Relaxed) && a.prelude.load(Ordering::Relaxed));
        assert_eq!(a.queue_state.load(Ordering::Relaxed), EARLY);
        // No room (memory short, or nobody said): nothing.
        assert!(queue.pop(false, 1).is_none());
        queue.prelude_room = 2;
        queue.push(&early, EARLY);
        queue.push(&asked, REQUESTED);
        // What a draw asked for, then the early list's, then the prelude's, two at a time.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &early));
        let first = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&first, &a) && first.as_prelude.load(Ordering::Relaxed));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &b));
        assert_eq!(queue.prelude_now, 2);
        assert!(queue.pop(false, 1).is_none());
        // One is made: the next may start. The passes over the screen's workers never take it.
        queue.prelude_now -= 1;
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &c));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn a_draw_that_asks_for_a_prelude_pipeline_queues_it_like_any_other() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (a, b) = (new(), new());
        let mut queue = Queue::new();
        queue.prelude_room = 4;
        queue.push_prelude(&a);
        queue.push_prelude(&b);
        // New to the batch of what is asked for (it counts from here), at the front of the queue.
        assert_eq!(queue.push(&a, REQUESTED), Some(true));
        assert!(!a.uncounted.load(Ordering::Relaxed));
        assert_eq!(queue.push(&a, REQUESTED), None);
        let first = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&first, &a) && !first.as_prelude.load(Ordering::Relaxed));
        // Its entry in the prelude's lane is passed over, not made twice.
        let second = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&second, &b) && second.as_prelude.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        // One a worker has taken from the lane stays out of the count whatever a draw does after.
        assert_eq!(queue.push(&b, REQUESTED), None);
        assert!(b.uncounted.load(Ordering::Relaxed));
    }

    #[test]
    fn the_prelude_ends_for_good_when_the_title_asks_for_the_worlds_pipelines() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();
        queue.prelude_room = 8;
        let (left, late) = (new(), new());
        queue.push_prelude(&left);
        for _ in 0..cold::PRELUDE_WINDOW - 1 {
            queue.push(&new(), REQUESTED);
        }
        assert!(!queue.prelude_closed && queue.prelude.len() == 1);
        // The 96th ask: the window is over, what is queued is let go and nothing more is taken.
        queue.push(&new(), REQUESTED);
        assert!(queue.prelude_closed && queue.prelude.is_empty() && queue.prelude_room == 0);
        assert!(!queue.push_prelude(&late));
        while queue.pop(false, 1).is_some() {}
        assert_eq!(queue.prelude_now, 0);
        assert_eq!(left.queue_state.load(Ordering::Relaxed), EARLY);
        // One let go is queued as any other when a draw does ask (and counts then).
        queue.prelude_room = 8;
        assert_eq!(queue.push(&left, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &left));
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    /// What the frame asks for goes before the queue of earlier requests, in
    /// the order it asked, and a request of an older frame does not go back.
    #[test]
    fn the_frames_requests_go_before_earlier_ones() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (old, a, b, c) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&old, &a, &b, &c] {
            assert_eq!(queue.push(p, REQUESTED), Some(true));
        }
        queue.touch(&b, 7);
        queue.touch(&a, 7);
        assert_eq!(b.seq.load(Ordering::Relaxed) + 1, a.seq.load(Ordering::Relaxed));
        queue.touch(&c, 6);
        assert_eq!(queue.recent.len(), 2);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &b));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &a));
        // The rest in the order they were queued; the two taken are skipped
        // where they sit in `requested`.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &old));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &c));
        assert!(queue.pop(false, 1).is_none());
        // One a worker has taken is not listed again.
        queue.touch(&old, 8);
        assert_eq!(queue.recent.len(), 0);
    }

    #[test]
    fn a_new_frame_replaces_the_recent_list() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (a, b) = (new(), new());
        let mut queue = Queue::new();
        queue.push(&a, REQUESTED);
        queue.push(&b, REQUESTED);
        queue.touch(&a, 3);
        queue.touch(&b, 4);
        assert_eq!(queue.recent.len(), 1);
        assert!(Arc::ptr_eq(&queue.recent[0], &b));
    }

    /// CRIT-D1: the average over everything a worker made is mostly loads (25 ms), after a compile of 2.7 s it reads
    /// ~360 ms and a draw whose pipeline is new waited its whole half second to drop the draw anyway. The compiles'
    /// own average says it will not be made in time; a pipeline the library holds is judged by the average of all.
    #[test]
    fn a_pipeline_the_library_does_not_hold_is_not_waited_for_when_compiles_are_long() {
        let ms = Duration::from_millis;
        let budget = ms(500);
        // The averages as the workers keep them: 2,300 loads of 25 ms and then one compile of 2.7 s.
        let after_one_compile = averaged(ms(25).as_micros() as u64, ms(2700).as_micros() as u64);
        let all = Duration::from_micros(after_one_compile);
        let compile = Duration::from_micros(averaged(0, ms(2700).as_micros() as u64));
        assert!(all > ms(300) && all < budget, "the average of all reads {all:?}");
        // Idle workers, nothing ahead: the old rule waits the whole budget for it.
        let own = until_made(all, None, 0, 8, 8);
        assert!(own <= budget);
        // A compile is known to take more than the budget: no wait.
        assert!(until_compiled(own, compile, None) > budget);
        // No compile seen yet in this run: as before.
        assert_eq!(until_compiled(own, Duration::ZERO, None), own);
        // One a worker has been at for 2.4 s of the 2.7 usual is close to done: wait for it.
        assert!(until_compiled(own, compile, Some(ms(2400))) <= budget);
        // And past the usual it may end any moment.
        assert!(until_compiled(own, compile, Some(ms(5000))) <= budget);
        // A compile that is short (the driver's own cache): waited for as before.
        assert!(until_compiled(own, ms(120), None) <= budget);
        // What the queue says is kept when it is the longer.
        assert_eq!(until_compiled(ms(4000), compile, None), ms(4000));
    }

    #[test]
    fn a_pipeline_is_new_until_a_draw_has_asked_for_its_key() {
        let key = "hitch1-never-drawn-key";
        assert!(never_drawn(key));
        super::super::library::note_used(key);
        assert!(!never_drawn(key));
        assert!(never_drawn("hitch1-another-key"));
    }

    /// A thread waits only for a pipeline the workers will have made within
    /// what is left of the frame's budget.
    #[test]
    fn waits_are_for_pipelines_that_can_be_made_in_time() {
        let ms = Duration::from_millis;
        let budget = ms(500);
        // Nothing known yet: wait, as before.
        assert!(until_made(Duration::ZERO, None, 500, 0, 8) <= budget);
        // Cheap pipelines (cached ones) and a free worker: wait.
        assert!(until_made(ms(20), None, 3, 8, 8) <= budget);
        // A compile flood, 2.7 s each, hundreds ahead of it: never.
        assert!(until_made(ms(2700), None, 300, 0, 8) > budget);
        // Even first in line with every worker busy, a 2.7 s pipeline is not.
        assert!(until_made(ms(2700), None, 0, 0, 8) > budget);
        // Cheap but far back: 400 ahead at 8 workers of 20 ms is 1 s.
        assert!(until_made(ms(20), None, 400, 0, 8) > budget);
        // One a worker is at: wait only when it is close to done.
        assert!(until_made(ms(2700), Some(ms(100)), 0, 0, 8) > budget);
        assert!(until_made(ms(2700), Some(ms(2400)), 0, 0, 8) <= budget);
        // Past the average, it may end any moment.
        assert!(until_made(ms(2700), Some(ms(5000)), 0, 0, 8) <= budget);
        // Idle workers take the first of the line at once, no more.
        assert_eq!(until_made(ms(100), None, 3, 4, 8), ms(100));
        assert!(until_made(ms(100), None, 4, 4, 8) > ms(100));
    }

    /// Only a pipeline a draw is dropped for, on a worker that is not one of the passes over the
    /// screen's, with the switch on, is made at normal priority.
    #[test]
    fn only_pipelines_taken_from_the_asked_lanes_are_boosted() {
        assert_eq!(level_for(true, true, true), Level::Boosted);
        assert_eq!(level_for(true, true, false), Level::Base);
        assert_eq!(level_for(true, false, true), Level::Base);
        assert_eq!(level_for(false, true, true), Level::Base);
        assert_eq!(level_for(false, false, false), Level::Base);
    }

    /// A pipeline of the early or slow lane is not taken as asked; one of the lanes of what
    /// the frame asked for is, and the answer is the one of the take that made it.
    #[test]
    fn the_lane_a_pipeline_came_from_is_noted_when_it_is_taken() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (early, asked, slow) = (new(), new(), new());
        let mut queue = Queue::new();
        queue.push_as(&early, EARLY, false);
        queue.push_as(&slow, EARLY, true);
        queue.push_as(&asked, REQUESTED, false);
        let first = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&first, &asked));
        assert!(first.taken_asked.load(Ordering::Relaxed));
        let second = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&second, &early));
        assert!(!second.taken_asked.load(Ordering::Relaxed));
        let third = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&third, &slow));
        assert!(!third.taken_asked.load(Ordering::Relaxed));
        // One promoted while it waited in the early lane is taken from the lane of the asked.
        let (late, other) = (new(), new());
        queue.push_as(&late, EARLY, false);
        queue.push_as(&other, EARLY, false);
        queue.push_as(&late, REQUESTED, false);
        let taken = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&taken, &late));
        assert!(taken.taken_asked.load(Ordering::Relaxed));
        let taken = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&taken, &other));
        assert!(!taken.taken_asked.load(Ordering::Relaxed));
    }

    /// The budget of a frame's wait halves with each wait that ends without the pipeline, doubles
    /// with each that ends with it, stops at its floor and is whole again after quiet seconds.
    #[test]
    fn the_budget_of_the_wait_follows_how_the_waits_end() {
        let ms = Duration::from_millis;
        let (full, floor) = (ms(500), ms(100));
        let floor_permille = 200;
        let mut permille = FULL_PERMILLE;
        let mut budgets = Vec::new();
        for made in [false, false, false, false, true, true, true] {
            budgets.push(scaled(full, permille, floor));
            permille = permille_after(permille, made, floor_permille);
        }
        assert_eq!(budgets, [500, 250, 125, 100, 100, 200, 400].map(ms));
        assert_eq!(permille, FULL_PERMILLE);
        // Never over whole, never under the floor, whatever the share says.
        assert_eq!(permille_after(900, true, floor_permille), FULL_PERMILLE);
        assert_eq!(permille_after(250, false, floor_permille), 200);
        assert_eq!(scaled(full, 10, floor), floor);
        assert_eq!(scaled(ms(50), 500, floor), ms(50));
        // Four quiet seconds: whole again.
        assert_eq!(permille_at((200, 1000), 1000 + RECOVER_MS - 1), 200);
        assert_eq!(permille_at((200, 1000), 1000 + RECOVER_MS), FULL_PERMILLE);
    }

    #[test]
    fn the_average_follows_what_making_takes() {
        let mut average = averaged(0, 80_000);
        assert_eq!(average, 80_000);
        for _ in 0..40 {
            average = averaged(average, 8_000);
        }
        assert!((8_000..10_000).contains(&average));
    }

    fn of_stage(stage: &'static str, code: &[u8]) -> Arc<Pending> {
        Arc::new(Pending::new(vec![super::super::shader(stage, code)], None))
    }

    /// Only compute programs are the ones whose dispatches wait for them.
    #[test]
    fn compute_programs_are_the_ones_waited_for() {
        let cs = of_stage("compute", b"cs for the policy");
        let vs = of_stage("vertex", b"vs for the policy");
        let ps = of_stage("pixel", b"ps for the policy");
        assert!(cs.compute && !vs.compute && !ps.compute);
        assert!(waited_for(&cs));
        assert!(!waited_for(&vs));
        assert!(!waited_for(&Pending::new(Vec::new(), None)));
    }

    /// A dispatch waits for as long as its pipeline takes, past the frame's
    /// budget, and several threads each wait for their own.
    #[test]
    fn a_dispatch_waits_for_its_pipeline_past_the_frames_budget() {
        let finishes = |p: &Arc<Pending>, after: Duration| {
            let p = p.clone();
            std::thread::spawn(move || {
                std::thread::sleep(after);
                p.made.get_or_init(|| None);
                let _held = DONE.0.lock().unwrap_or_else(|e| e.into_inner());
                DONE.1.notify_all();
            })
        };
        let (a, b) = (of_stage("compute", b"cs waited a"), of_stage("compute", b"cs waited b"));
        let (fa, fb) = (finishes(&a, Duration::from_millis(700)), finishes(&b, Duration::from_millis(900)));
        let started = Instant::now();
        let waiters: Vec<_> = [a.clone(), b.clone()]
            .into_iter()
            .map(|p| std::thread::spawn(move || wait_for_compute(&p, Duration::from_secs(30), false)))
            .collect();
        for w in waiters {
            w.join().unwrap();
        }
        assert!(a.made.get().is_some() && b.made.get().is_some());
        assert!(started.elapsed() >= Duration::from_millis(850), "{:?}", started.elapsed());
        fa.join().unwrap();
        fb.join().unwrap();
    }

    /// The wait is bounded: a pipeline that never comes is dropped at the end of it.
    #[test]
    fn the_wait_for_a_dispatch_is_bounded() {
        let p = of_stage("compute", b"cs that never comes");
        let started = Instant::now();
        wait_for_compute(&p, Duration::from_millis(150), false);
        assert!(p.made.get().is_none());
        assert!(started.elapsed() >= Duration::from_millis(150));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// A pipeline a worker is making and does not finish (a driver compile, or the translation of a big program, that
    /// takes longer than the title will stand for): `after` is when its worker ends, `None` never.
    fn stuck(stage: &'static str, code: &[u8], after: Option<Duration>) -> Arc<Pending> {
        let p = of_stage(stage, code);
        // A worker has it, so `ready` does not make it inline.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        if let Some(after) = after {
            let p = p.clone();
            std::thread::spawn(move || {
                std::thread::sleep(after);
                p.made.get_or_init(|| None);
                let _held = DONE.0.lock().unwrap_or_else(|e| e.into_inner());
                DONE.1.notify_all();
            });
        }
        p
    }

    /// The point of the frame's window: a frame with dispatches whose compiles take a minute each does not stand for
    /// a minute each (a dispatch waited for its pipeline up to 120 s, one after the other); it waits for the window
    /// once, all of them together, and goes on without them.
    #[test]
    fn slow_compiles_hold_a_frame_for_its_window_and_no_longer() {
        let window = budget::Window::new();
        let limit = Duration::from_millis(400);
        let minute = Some(Duration::from_secs(60));
        let frame = 9_100_001;
        let before = PROCEEDED.load(Ordering::Relaxed);
        let first = stuck("compute", b"cs slow compile one", minute);
        let began = Instant::now();
        assert!(ready_with(&first, frame, &window, Some(limit)).is_none());
        let first_took = began.elapsed();
        assert!(first_took >= Duration::from_millis(350), "waited for the window: {first_took:?}");
        assert!(first_took < Duration::from_secs(3), "held the frame past its window: {first_took:?}");
        assert!(first.made.get().is_none());
        assert!(first.said_proceeded.load(Ordering::Relaxed));
        // The rest of the frame's dispatches find the window over: dropped at once.
        let began = Instant::now();
        for n in 0..8u8 {
            let p = stuck("compute", &[b'd', b's', n], minute);
            assert!(ready_with(&p, frame, &window, Some(limit)).is_none());
            assert!(p.made.get().is_none());
        }
        assert!(began.elapsed() < Duration::from_millis(300), "the dispatches after the window waited: {:?}", began.elapsed());
        assert!(PROCEEDED.load(Ordering::Relaxed) >= before + 9);
        // The next frame has a window of its own.
        let next = stuck("compute", b"cs slow compile next frame", minute);
        let began = Instant::now();
        assert!(ready_with(&next, frame + 1, &window, Some(limit)).is_none());
        assert!(began.elapsed() >= Duration::from_millis(350));
    }

    /// Several threads waiting at once spend the window once (it is wall time), not each the whole of it.
    #[test]
    fn threads_that_wait_together_share_the_window() {
        static SHARED: budget::Window = budget::Window::new();
        let limit = Duration::from_millis(500);
        let began = Instant::now();
        let threads: Vec<_> = (0..6u8)
            .map(|n| {
                let p = stuck("compute", &[b'e', b's', n], Some(Duration::from_secs(60)));
                std::thread::spawn(move || ready_with(&p, 9_100_002, &SHARED, Some(limit)).is_none())
            })
            .collect();
        for t in threads {
            assert!(t.join().unwrap());
        }
        assert!(began.elapsed() < Duration::from_millis(1500), "waited one after the other: {:?}", began.elapsed());
    }

    /// The window caps the kinds that had a limit of their own as well: draws (half a second a frame) and passes
    /// over the screen (ten seconds).
    #[test]
    fn the_window_caps_the_draws_and_the_passes_over_the_screen_too() {
        let window = budget::Window::new();
        let mut screen = Pending::new(vec![super::super::shader("pixel", b"ps pass over the screen")], None);
        screen.screen = true;
        let screen = Arc::new(screen);
        screen.queue_state.store(MAKING, Ordering::Relaxed);
        let began = Instant::now();
        assert!(ready_with(&screen, 9_100_003, &window, Some(Duration::from_millis(150))).is_none());
        assert!(began.elapsed() < Duration::from_secs(3), "{:?}", began.elapsed());
        assert!(screen.said_proceeded.load(Ordering::Relaxed));

        let draw = stuck("pixel", b"ps world draw", None);
        let began = Instant::now();
        assert!(ready_with(&draw, 9_100_004, &budget::Window::new(), Some(Duration::from_millis(100))).is_none());
        assert!(began.elapsed() < Duration::from_millis(450), "{:?}", began.elapsed());
    }

    /// A pipeline made inside the window is used, and nothing is said.
    #[test]
    fn a_compile_that_ends_inside_the_window_is_waited_for_and_not_called_a_drop() {
        let window = budget::Window::new();
        let p = stuck("compute", b"cs quick compile", Some(Duration::from_millis(100)));
        let before = PROCEEDED.load(Ordering::Relaxed);
        let began = Instant::now();
        let _ = ready_with(&p, 9_100_005, &window, Some(Duration::from_secs(5)));
        assert!(p.made.get().is_some(), "not waited for");
        assert!(began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
        assert!(!p.said_proceeded.load(Ordering::Relaxed));
        assert!(PROCEEDED.load(Ordering::Relaxed) >= before);
    }

    /// With no window (the switch off) a dispatch has its own limit only, as before; with a window that is over it
    /// does not wait at all, whatever its kind allows.
    #[test]
    fn without_a_window_the_kinds_keep_their_own_limits() {
        let p = stuck("compute", b"cs no window", None);
        let began = Instant::now();
        wait_for_compute(&p, budget::capped(Duration::from_millis(150), None), false);
        assert!(began.elapsed() >= Duration::from_millis(150));
        let began = Instant::now();
        wait_for_compute(&p, budget::capped(Duration::from_secs(120), Some(Duration::ZERO)), true);
        assert!(began.elapsed() < Duration::from_millis(100));
    }

    /// No serial chain: a frame whose window is over still asks for every pipeline it meets, so that all of
    /// them are in the workers' queue by the end of that frame and none is asked for only when the one before it
    /// was made; and none of them is waited for.
    #[test]
    fn a_frame_asks_for_all_it_meets_and_waits_for_none_past_its_window() {
        let window = budget::Window::new();
        let frame = 9_100_010;
        // The first wait opens the window and uses all of it.
        let first = stuck("compute", b"cs chain first", Some(Duration::from_secs(60)));
        assert!(ready_with(&first, frame, &window, Some(Duration::from_millis(120))).is_none());
        // The window is over: the rest are dropped at once, each after being asked for.
        let rest: Vec<_> = (0..12u8)
            .map(|n| if n % 2 == 0 { of_stage("compute", &[b'c', b'h', n]) } else { of_stage("pixel", &[b'c', b'h', n]) })
            .collect();
        let began = Instant::now();
        for p in &rest {
            assert!(!p.made.get().is_some_and(|m| m.is_some()));
            let _ = ready_with(p, frame, &window, Some(Duration::from_millis(120)));
        }
        assert!(began.elapsed() < Duration::from_millis(400), "waited past the window: {:?}", began.elapsed());
        for p in &rest {
            assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED, "a pipeline of the frame was not asked for");
        }
    }

    /// With every worker busy a pipeline the frame asks for is behind what is queued: the time it takes to be
    /// made is more than a wait is given, so a draw is dropped at once to be drawn again (`wait`), and one a worker
    /// has nearly made is waited for.
    #[test]
    fn a_deep_queue_is_not_worth_waiting_for() {
        // 200 ahead of it at 400 ms each on 8 workers: ten seconds.
        let wait = until_made(Duration::from_millis(400), None, 200, 0, 8);
        assert!(wait > Duration::from_secs(5), "{wait:?}");
        assert!(wait > wait_budget());
        // (One a worker has been at for a second is nearly made: it is waited for.)
        assert!(until_made(Duration::from_millis(400), Some(Duration::from_millis(300)), 0, 0, 8) < wait_budget());
    }

    /// A pipeline asked for at the bind is queued as requested, once, without being made
    /// by the caller, and goes behind what draws have asked for this frame.
    #[test]
    fn a_bind_asks_for_the_pipeline_once_and_behind_the_frames_requests() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (bound, asked) = (new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.push(&bound, REQUESTED), Some(true));
        assert_eq!(queue.push(&asked, REQUESTED), Some(true));
        // Nothing more happens for a second bind, or one of a pipeline a draw asked for.
        assert_eq!(queue.push(&bound, REQUESTED), None);
        queue.touch(&asked, 5);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &bound));
        assert!(queue.pop(false, 1).is_none());
        // One a bind has queued is not queued again when a draw asks for it later
        // (it only moves up, `touch`), and is not made twice.
        assert_eq!(queue.push(&bound, REQUESTED), None);
    }

    /// The bind asks for nothing when the switch is off (the default), for a pipeline left out, or one
    /// with nothing to make; and never makes one on the title's thread.
    #[test]
    fn a_bind_asks_only_for_what_the_workers_can_make() {
        let cs = of_stage("compute", b"cs asked at the bind");
        assert!(asks_ahead(true, &cs));
        assert!(!asks_ahead(false, &cs));
        // Nothing is made on the title's thread, whatever the switch says: a bind that does not ask does nothing.
        assert!(!asks_ahead(false, &cs));
        assert_eq!(cs.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(cs.made.get().is_none());
        let mut out = Pending::new(vec![super::super::shader("compute", b"cs left out at the bind")], None);
        out.left_out = Some("test");
        assert!(!asks_ahead(true, &out));
        assert!(!asks_ahead(true, &Pending::new(Vec::new(), None)));
        cs.queue_state.store(REQUESTED, Ordering::Relaxed);
        assert!(!asks_ahead(true, &cs));
    }

    /// The workers beyond the general ones are as many as there are processors, up to 16, only
    /// with the switch, and none when the number of workers was named or memory is short.
    #[test]
    fn the_extra_workers_fill_the_processors_when_asked() {
        assert_eq!(extra_workers(true, None, 12, 8, false, true), 4);
        assert_eq!(extra_workers(true, None, 12, 8, false, false), 4);
        assert_eq!(extra_workers(true, None, 24, 16, false, true), 0);
        assert_eq!(extra_workers(true, None, 32, 16, false, true), 0);
        assert_eq!(extra_workers(true, None, 2, 2, false, true), 0);
        assert_eq!(extra_workers(false, None, 12, 8, false, true), 0);
        assert_eq!(extra_workers(true, Some(8), 12, 8, false, true), 0);
        // Little memory: none, as before, unless the cold start's workers are on (`VICTORY_COLD_WORKERS`): then as many
        // as the processors beyond the general ones (an 8-processor box with 31 GB: 6 general, 2 extra).
        assert_eq!(extra_workers(true, None, 12, 8, true, false), 0);
        assert_eq!(extra_workers(true, None, 8, 6, true, true), 2);
        assert_eq!(extra_workers(true, None, 12, 8, true, true), 4);
        assert_eq!(extra_workers(true, Some(6), 8, 6, true, true), 0);
        // They are woken by a thread that waits for a compute pipeline, or by a cold start with a deep queue
        // (`cold::tests`), and sleep without either.
        assert!(!cold::extra_may_take(0, false, 0, 8));
        assert!(cold::extra_may_take(1, false, 0, 8));
        assert!(cold::extra_may_take(0, true, 9, 8));
        // (Other tests wait for compute pipelines meanwhile: only the guard's own count is exact.)
        static COUNT: AtomicU64 = AtomicU64::new(0);
        COUNT.fetch_add(1, Ordering::Relaxed);
        let guard = Waiting(&COUNT);
        assert_eq!(COUNT.load(Ordering::Relaxed), 1);
        drop(guard);
        assert_eq!(COUNT.load(Ordering::Relaxed), 0);
        let held = Waiting::begin();
        assert!(COMPUTE_WAITERS.load(Ordering::Relaxed) >= 1);
        drop(held);
    }

    /// A machine with little memory starts a background compile only above 3 GB free (the extras are new there), unless
    /// the variable names a floor or none; the others keep the floor they had.
    #[test]
    fn a_small_machine_starts_background_compiles_only_with_memory_to_spare() {
        let mb = |n: u64| n << 20;
        assert_eq!(start_floor(mb(1536), false, false), mb(1536));
        assert_eq!(start_floor(mb(1536), false, true), mb(3072));
        assert_eq!(start_floor(mb(4096), false, true), mb(4096));
        assert_eq!(start_floor(mb(1536), true, true), mb(1536));
        assert_eq!(start_floor(0, false, true), 0);
        assert!(!ram_room(Some(mb(2000)), start_floor(mb(1536), false, true)));
        assert!(ram_room(Some(mb(3500)), start_floor(mb(1536), false, true)));
    }

    #[test]
    fn the_parallelism_of_a_batch_is_the_work_over_the_wall() {
        assert_eq!(parallelism(8_000_000, 1000), 8.0);
        assert_eq!(parallelism(4_000_000, 0), 4000.0);
        assert!(parallelism(0, 100) == 0.0);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn pipelines_left_out_are_not_called_being_made() {
        let mut p = Pending::new(Vec::new(), None);
        assert_eq!(missing(&p).as_deref(), Some("being made"));
        p.left_out = Some("shades ray-tracing hits without BVH, left out");
        assert!(missing(&p).unwrap().starts_with("not made: shades"));
    }
}

//! The sweep made in slices (`VICTORY_SWEEP_SLICE`, live in the A/B, off by default).
//!
//! `sweep()` lets go of what nothing names any more (host copies of windows of title memory, staging buffers, host copies
//! of textures the title fills, blocks of the pools, the pipeline library's mapped file). It ran in one piece, once a second
//! and only at a moment with nothing in the air; with the present sent ahead there is none, so a submission settled every
//! flight every 1.5 s to make one (the lane stands for the card to finish, then does the whole sweep with the card idle:
//! 70-150 ms of the lane every 1.5 s, LANE6 and SPIKE1; and the pacer of frame generation resets on a frame over 100 ms).
//!
//! What the sweep lets go of does not need the card idle. What it takes is held by nothing but its table: a copy of a window
//! by `Arc::strong_count == 1` and the buffer's own COM count of one (no list not yet reset names it, no slot views it), a
//! staging buffer by `strong_count == 1`, a host texture by the same and by its slots; everything that goes is handed to
//! [`crate::host::retire`] (dropped when every submission that may use it has finished, and `VICTORY_BURY_LAG` submissions
//! after), and the staging buffers, which were dropped at once, go the same way here; a block of a pool goes when all its
//! pieces have rested ([`crate::pool`]: the time a piece waits before it is used again). A flight that can still use a
//! thing holds it through its list, so the tests look for whatever a flight holds, not for an idle card.
//!
//! This path does the same work in steps, a bit at a time, as fences complete, with no settle:
//!
//! - seven steps in the order of the sweep: memory (the in-place census, the OS memory status), pool (spare chunks, the
//!   pools of textures and staging), library, shadow (windows of title memory), texture (staging), resource (host copies of
//!   textures), compaction;
//! - the three that look at a table in its whole (shadow, texture, resource) look at a part of it at each call, with a
//!   cursor, and the staging buffers let go in a call are bounded;
//! - the time is paced by a bucket of microseconds: [`BUDGET_US`] (`VICTORY_SWEEP_SLICE_US`, 1500) a frame of [`FRAME_US`],
//!   the lane takes a step while the bucket is not empty, and the step's time is taken from it (a step that overshoots is
//!   paid back by the frames after it: the average is held, not each step). The pace grows with the age of the round, up
//!   to four times at six seconds, so that a round that does not fit finishes: memory is let go at most a few seconds
//!   later than a sweep every second would, and the pace goes back at the next round;
//! - a round begins [`ROUND_MS`] after the last one began, as the sweep's own gate did, and the next waits for it to end.

use super::*;

/// The steps of a round, in the order of `sweep()`.
pub(super) const STEPS: usize = 7;

/// A round begins this long after the last round began (the sweep's own once a second).
pub(super) const ROUND_MS: u64 = 1000;

/// The time of a frame the budget is paid per (the title's frames are 80-100 ms at the window spot).
pub(super) const FRAME_US: u64 = 90_000;

/// Microseconds of work a frame, at the start of a round.
pub(super) const BUDGET_US: u64 = 1500;

/// The pace is multiplied by one plus the round's age in these milliseconds, up to [`GROW_MOST`].
const GROW_MS: u64 = 2000;
const GROW_MOST: u64 = 4;

/// A round with no call for this long (in microseconds) is dropped, not continued.
const STALE_US: u64 = 3 * ROUND_MS * 1000;

/// A step gets this many calls in a round at most: with garbage made as fast as a call lets it go, the round goes on.
pub(super) const CALLS_MOST: u64 = 64;

/// What the sweep takes a look at in one call.
pub(super) const SHADOW_SCAN: usize = 512;
pub(super) const STAGING_MOST: usize = 32;
pub(super) const TEXTURES_LOOKED: usize = 2048;

/// The names of the steps, for the line and the tests.
pub(super) const NAMES: [&str; STEPS] = [
    "memory", "pool", "library", "shadow", "texture", "resource", "compact",
];

/// Whether the sweep is made in slices (`VICTORY_SWEEP_SLICE=1`; off by default).
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_SWEEP_SLICE")
}

/// Microseconds of work a frame (`VICTORY_SWEEP_SLICE_US`, 1500; at least 100).
fn budget_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| budget_of(std::env::var("VICTORY_SWEEP_SLICE_US").ok().as_deref()))
}

/// [`budget_us`] as the text of the variable says.
pub(super) fn budget_of(text: Option<&str>) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(BUDGET_US)
        .max(100)
}

/// What a step does: one call of it, and how long that took (microseconds).
pub(super) trait Parts {
    /// Runs a bit of `step` (0..[`STEPS`]); true when the step is over for this round.
    fn run(&mut self, step: usize) -> bool;
    /// The microseconds the last [`Parts::run`] took.
    fn took_us(&mut self) -> u64;
}

/// The totals of the rounds, for the line.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Totals {
    pub rounds: u64,
    pub calls: u64,
    pub work_us: u64,
    pub longest_us: u64,
    /// The microseconds of each step, and the calls of each.
    pub step_us: [u64; STEPS],
    pub step_calls: [u64; STEPS],
    /// Rounds that ended; their wall time, and the longest.
    pub ended: u64,
    pub wall_ms: u64,
    pub wall_most_ms: u64,
    /// Steps given up for [`CALLS_MOST`].
    pub cut: u64,
}

/// Where the rounds are, and the bucket that paces them.
#[derive(Debug)]
pub(super) struct Slicer {
    /// The step the round is at; [`STEPS`] between rounds.
    step: usize,
    /// Calls of the step the round is at.
    calls: u64,
    /// When the round in progress (or the last) began, in milliseconds.
    began_ms: u64,
    /// The bucket, in microseconds (negative: a step ran over and is being paid back), and when it was last filled.
    tokens: i64,
    filled_us: u64,
    /// When the last call was (a round left half done while the switch was off is not taken up again).
    seen_us: u64,
    pub totals: Totals,
}

impl Slicer {
    pub(super) const fn new() -> Slicer {
        Slicer {
            step: STEPS,
            calls: 0,
            began_ms: 0,
            tokens: 0,
            filled_us: 0,
            seen_us: 0,
            totals: Totals {
                rounds: 0,
                calls: 0,
                work_us: 0,
                longest_us: 0,
                step_us: [0; STEPS],
                step_calls: [0; STEPS],
                ended: 0,
                wall_ms: 0,
                wall_most_ms: 0,
                cut: 0,
            },
        }
    }

    /// Whether a round is in progress.
    pub(super) fn busy(&self) -> bool {
        self.step < STEPS
    }

    /// How many times the pace is raised at `age_ms` of a round.
    fn grow(age_ms: u64) -> u64 {
        (1 + age_ms / GROW_MS).min(GROW_MOST)
    }

    /// What the bucket takes in between two calls, and its size.
    fn fill(&mut self, now_us: u64, budget: u64, age_ms: u64) {
        let grow = Self::grow(age_ms);
        let cap = (budget * grow * 3 / 2) as i64;
        if self.filled_us == 0 {
            // (The first call: a full bucket.)
            self.tokens = cap;
        } else {
            let gap = now_us.saturating_sub(self.filled_us).min(2 * FRAME_US);
            self.tokens = (self.tokens + (gap * budget * grow / FRAME_US) as i64).min(cap);
        }
        self.filled_us = now_us.max(1);
    }

    /// One call, at `now_us` microseconds on a clock of the caller's: begins a round if one is due, and runs steps of it while
    /// the bucket holds something. Gives the microseconds of work it made.
    pub(super) fn step(&mut self, parts: &mut impl Parts, now_us: u64, budget: u64) -> u64 {
        let now_ms = now_us / 1000;
        if self.busy() && now_us.saturating_sub(self.seen_us) > STALE_US {
            // (The switch was off: the round it left goes, and the next begins when it is due.)
            self.step = STEPS;
        }
        self.seen_us = now_us;
        if !self.busy() {
            if self.began_ms != 0 && now_ms < self.began_ms + ROUND_MS {
                return 0;
            }
            self.step = 0;
            self.calls = 0;
            self.began_ms = now_ms.max(1);
            self.totals.rounds += 1;
        }
        let age_ms = now_ms.saturating_sub(self.began_ms);
        self.fill(now_us, budget, age_ms);
        let mut spent = 0;
        while self.busy() && self.tokens > 0 {
            let done = parts.run(self.step);
            let took = parts.took_us();
            self.tokens -= took as i64;
            spent += took;
            self.calls += 1;
            let t = &mut self.totals;
            t.calls += 1;
            t.work_us += took;
            t.longest_us = t.longest_us.max(took);
            t.step_us[self.step] += took;
            t.step_calls[self.step] += 1;
            if done {
                self.step += 1;
                self.calls = 0;
            } else if self.calls >= CALLS_MOST {
                t.cut += 1;
                self.step += 1;
                self.calls = 0;
            }
        }
        if !self.busy() {
            let wall = now_ms.saturating_sub(self.began_ms);
            let t = &mut self.totals;
            t.ended += 1;
            t.wall_ms += wall;
            t.wall_most_ms = t.wall_most_ms.max(wall);
        }
        spent
    }

    /// The line of the totals (said every twenty rounds that end).
    pub(super) fn line(&self) -> String {
        let t = &self.totals;
        let ended = t.ended.max(1);
        let mut text = format!(
            "sweep in slices: {} rounds ({} ended, {:.0} ms a round on the clock, longest {} ms), {} calls, {:.2} ms of work a round, longest call {:.2} ms, {} steps cut;",
            t.rounds,
            t.ended,
            t.wall_ms as f64 / ended as f64,
            t.wall_most_ms,
            t.calls,
            t.work_us as f64 / 1000.0 / ended as f64,
            t.longest_us as f64 / 1000.0,
            t.cut
        );
        for (i, name) in NAMES.iter().enumerate() {
            text.push_str(&format!(
                " {name} {:.2} ms in {} calls",
                t.step_us[i] as f64 / 1000.0 / ended as f64,
                t.step_calls[i]
            ));
        }
        text
    }
}

/// The real parts: what `sweep()` calls, a bit at a time.
#[cfg(windows)]
pub(super) struct Real {
    /// Where the look at the windows of title memory stopped.
    shadow_after: Option<(u64, u64)>,
    took: u64,
}

#[cfg(windows)]
impl Real {
    pub(super) const fn new() -> Real {
        Real {
            shadow_after: None,
            took: 0,
        }
    }
}

/// What one step of a round does, one call each: the calls `sweep()` makes, as a table of operations so that a test can see
/// the order of them (the sliced path once left out `heat::poke` and `sweep_dead`, which `sweep()` calls between its parts).
pub(super) trait World {
    fn census(&mut self);
    /// What `sweep()` does for the room governor right before the pool: the back-off gives back with the calm, and the
    /// heaps of tiles get their priority again when it began or ended (`crate::room`).
    fn room(&mut self);
    fn pool(&mut self);
    fn library(&mut self);
    /// A part of the windows of title memory, after the cursor; true when the end of the table was reached.
    fn shadow_part(&mut self) -> bool;
    /// What `sweep()` does right after the windows (starts the heat thread if it is on).
    fn heat_poke(&mut self);
    fn staging_part(&mut self) -> bool;
    fn resource_part(&mut self) -> bool;
    /// The dead textures' host copies (`VICTORY_TEXTURE_DEAD_SWEEP`), which `sweep()` calls before the compaction.
    fn sweep_dead(&mut self);
    fn compact(&mut self);
}

/// One call of `step` (0..[`STEPS`]) of a round on `world`; true when the step is over.
pub(super) fn run_step(world: &mut impl World, step: usize) -> bool {
    match step {
        0 => {
            world.census();
            true
        }
        1 => {
            world.room();
            world.pool();
            true
        }
        2 => {
            world.library();
            true
        }
        3 => {
            let done = world.shadow_part();
            if done {
                world.heat_poke();
            }
            done
        }
        4 => world.staging_part(),
        5 => world.resource_part(),
        _ => {
            world.sweep_dead();
            world.compact();
            true
        }
    }
}

#[cfg(windows)]
impl World for Real {
    fn census(&mut self) {
        #[cfg(feature = "diagnostics")]
        crate::book::check();
        crate::residency::refresh();
    }

    fn room(&mut self) {
        crate::room::tick();
        if let Some(lowered) = crate::room::take_priority_change() {
            crate::tiles::set_priority(lowered);
        }
    }

    fn pool(&mut self) {
        if crate::residency::pressured() {
            trim_spare_chunks();
        }
        crate::pool::room(host().and_then(|h| h.video_memory()));
    }

    fn library(&mut self) {
        crate::pipeline::trim_library();
    }

    fn shadow_part(&mut self) -> bool {
        self.shadow_after = crate::shadow::let_go_idle_part(self.shadow_after, SHADOW_SCAN);
        self.shadow_after.is_none()
    }

    fn heat_poke(&mut self) {
        crate::heat::poke();
    }

    fn staging_part(&mut self) -> bool {
        crate::texture::let_go_idle_slice(STAGING_MOST)
    }

    fn resource_part(&mut self) -> bool {
        crate::resource::let_go_idle_slice(TEXTURES_LOOKED)
    }

    fn sweep_dead(&mut self) {
        crate::resource::sweep_dead();
    }

    fn compact(&mut self) {
        crate::resource::compact_pool();
    }
}

#[cfg(windows)]
impl Parts for Real {
    fn run(&mut self, step: usize) -> bool {
        use crate::crit::p;
        let began = std::time::Instant::now();
        let _phase = crate::crit::phase(
            [
                p::SWEEP_MEMORY,
                p::SWEEP_POOL,
                p::SWEEP_LIBRARY,
                p::SWEEP_SHADOW,
                p::SWEEP_TEXTURE,
                p::SWEEP_RESOURCE,
                p::SWEEP_RESOURCE,
            ][step],
        );
        let done = run_step(self, step);
        self.took = began.elapsed().as_micros() as u64;
        done
    }

    fn took_us(&mut self) -> u64 {
        self.took
    }
}

/// The place `sweep()` was: a call of the sweep in slices by the thread that submits, before the submission starts.
#[cfg(windows)]
pub(super) fn step() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    // The system's budget notifications and the memory `VICTORY_VRAM_HOG_MB` holds, once (as `sweep()` starts them).
    crate::room::start();
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_some_and(|v| v == "0")) {
        return;
    }
    static STATE: Mutex<(Slicer, Real)> = Mutex::new((Slicer::new(), Real::new()));
    // (A thread that finds it taken has no part in it: the round goes on in the call that holds it.)
    let Ok(mut state) = STATE.try_lock() else {
        return;
    };
    let (slicer, parts) = &mut *state;
    let ended = slicer.totals.ended;
    slicer.step(parts, now_us(), budget_us());
    if slicer.totals.ended != ended && slicer.totals.ended % 20 == 0 {
        tracing::info!("{}", slicer.line());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parts that cost what a table says, `left[step]` calls of `cost[step]` microseconds each in a round.
    struct Fake {
        cost: [u64; STEPS],
        calls: [u64; STEPS],
        left: [u64; STEPS],
        took: u64,
        order: Vec<usize>,
    }

    impl Fake {
        fn new(cost: [u64; STEPS], calls: [u64; STEPS]) -> Fake {
            Fake {
                cost,
                calls,
                left: calls,
                took: 0,
                order: Vec::new(),
            }
        }
    }

    impl Parts for Fake {
        fn run(&mut self, step: usize) -> bool {
            self.order.push(step);
            self.took = self.cost[step];
            self.left[step] = self.left[step].saturating_sub(1);
            if self.left[step] == 0 {
                self.left[step] = self.calls[step];
                true
            } else {
                false
            }
        }

        fn took_us(&mut self) -> u64 {
            self.took
        }
    }

    /// What a world was asked, in order.
    #[derive(Default)]
    struct Seen {
        calls: Vec<&'static str>,
        shadow_parts: u32,
    }

    impl World for Seen {
        fn census(&mut self) {
            self.calls.push("census");
        }
        fn room(&mut self) {
            self.calls.push("room");
        }
        fn pool(&mut self) {
            self.calls.push("pool");
        }
        fn library(&mut self) {
            self.calls.push("library");
        }
        fn shadow_part(&mut self) -> bool {
            self.calls.push("shadow");
            self.shadow_parts += 1;
            self.shadow_parts % 3 == 0
        }
        fn heat_poke(&mut self) {
            self.calls.push("heat_poke");
        }
        fn staging_part(&mut self) -> bool {
            self.calls.push("staging");
            true
        }
        fn resource_part(&mut self) -> bool {
            self.calls.push("resource");
            true
        }
        fn sweep_dead(&mut self) {
            self.calls.push("sweep_dead");
        }
        fn compact(&mut self) {
            self.calls.push("compact");
        }
    }

    /// A round of the sliced sweep makes every call `host::sweep` makes, in its order: the heat thread is started once the
    /// windows are done (not between the parts of them), and the dead textures' host copies are let go before the
    /// compaction.
    #[test]
    fn a_round_makes_the_calls_of_the_whole_sweep_in_its_order() {
        let mut world = Seen::default();
        let mut slicer = Slicer::new();
        // (The slicer drives `run_step` as `Real` does.)
        struct Driven<'a>(&'a mut Seen);
        impl Parts for Driven<'_> {
            fn run(&mut self, step: usize) -> bool {
                run_step(self.0, step)
            }
            fn took_us(&mut self) -> u64 {
                10
            }
        }
        let mut now = 5_000_000;
        while slicer.totals.ended == 0 {
            slicer.step(&mut Driven(&mut world), now, 1500);
            now += 1_000;
            assert!(now < 6_000_000, "the round never ended");
        }
        assert_eq!(
            world.calls,
            [
                "census",
                "room",
                "pool",
                "library",
                "shadow",
                "shadow",
                "shadow",
                "heat_poke",
                "staging",
                "resource",
                "sweep_dead",
                "compact"
            ]
        );
    }

    #[test]
    fn the_variable_says_the_budget_and_never_less_than_a_hundred_microseconds() {
        assert_eq!(budget_of(None), 1500);
        assert_eq!(budget_of(Some("2000")), 2000);
        assert_eq!(budget_of(Some(" 800 ")), 800);
        assert_eq!(budget_of(Some("5")), 100);
        assert_eq!(budget_of(Some("lots")), 1500);
        assert_eq!(budget_of(Some("")), 1500);
    }

    #[test]
    fn a_round_goes_through_the_steps_in_the_order_of_the_sweep() {
        let mut parts = Fake::new([10; STEPS], [1, 1, 1, 3, 2, 4, 1]);
        let mut slicer = Slicer::new();
        let mut now = 5_000_000;
        while parts.order.len() < 13 {
            slicer.step(&mut parts, now, 1500);
            now += 1_000;
        }
        // (Each step to its end before the next begins.)
        assert_eq!(parts.order, [0, 1, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5, 6]);
        assert_eq!(slicer.totals.rounds, 1);
        assert_eq!(slicer.totals.ended, 1);
    }

    #[test]
    fn a_round_begins_a_second_after_the_last_began_and_not_before() {
        let mut parts = Fake::new([10; STEPS], [1; STEPS]);
        let mut slicer = Slicer::new();
        let start = 10_000_000u64;
        for k in 0..5000u64 {
            slicer.step(&mut parts, start + k * 1000, 1500);
        }
        // 5 s of calls every millisecond: one round a second (the first at the first call).
        assert_eq!(slicer.totals.rounds, 5);
        assert_eq!(slicer.totals.ended, 5);
        assert_eq!(slicer.totals.calls, 5 * STEPS as u64);
    }

    #[test]
    fn the_work_of_a_frame_is_held_to_the_budget_and_an_overshoot_is_paid_back() {
        // A step of 6 ms (four times the budget) in a round of one: the next steps wait until the debt is paid.
        let mut parts = Fake::new([300, 300, 300, 6000, 300, 300, 300], [1; STEPS]);
        let mut slicer = Slicer::new();
        let mut now = 20_000_000u64;
        let mut spent = 0;
        let frames = 40u64;
        for _ in 0..frames {
            // Ten calls a frame, 9 ms apart (a submission each).
            for _ in 0..10 {
                spent += slicer.step(&mut parts, now, 1500);
                now += 9_000;
            }
        }
        // The round ends (the step of 6 ms is paid for) and the average a frame is the budget at most, plus one overshoot.
        assert!(slicer.totals.ended >= 1);
        assert!(spent <= frames * 1500 + 6000, "{spent}");
        assert!(slicer.totals.longest_us == 6000);
    }

    #[test]
    fn a_frame_never_takes_more_than_a_call_after_the_bucket_is_empty() {
        // Steps of 400 microseconds each, many: per frame (90 ms) the budget is 1500: three or four calls, not more.
        let mut parts = Fake::new([400; STEPS], [50; STEPS]);
        let mut slicer = Slicer::new();
        let mut now = 30_000_000u64;
        let mut per_frame = Vec::new();
        for _ in 0..30 {
            let mut spent = 0;
            for _ in 0..9 {
                spent += slicer.step(&mut parts, now, 1500);
                now += 10_000;
            }
            per_frame.push(spent);
        }
        // After the first frame (a full bucket of 2250 to start) the work of a frame is the budget +- one call.
        for &s in &per_frame[3..20] {
            assert!((1100..=1900).contains(&s), "{per_frame:?}");
        }
    }

    #[test]
    fn a_round_that_does_not_fit_is_hurried_and_ends() {
        // 120 calls of 500 microseconds (60 ms of work) at 1.5 ms a frame needs 40 frames (3.6 s) before the pace grows.
        let mut parts = Fake::new([500; STEPS], [17, 17, 17, 17, 17, 17, 17]);
        let mut slicer = Slicer::new();
        let mut now = 40_000_000u64;
        let mut first_end = None;
        for _ in 0..8000 {
            slicer.step(&mut parts, now, 1500);
            now += 1_000;
            if first_end.is_none() && slicer.totals.ended == 1 {
                first_end = Some(now);
            }
        }
        let wall = slicer.totals.wall_most_ms;
        // Without growth the round would take 119 calls * 500 us / 1500 us * 90 ms = 3.6 s; with it, well under that.
        assert!(slicer.totals.ended >= 2, "{:?}", slicer.totals);
        assert!(wall < 3600, "{wall}");
    }

    #[test]
    fn a_round_left_half_done_while_the_switch_was_off_is_not_taken_up_again() {
        let mut parts = Fake::new([2000; STEPS], [3; STEPS]);
        let mut slicer = Slicer::new();
        slicer.step(&mut parts, 80_000_000, 1500);
        assert!(slicer.busy());
        // Ten seconds on: the round begins again (a new one, as one is due) and the old one's steps are not run.
        let before = parts.order.len();
        slicer.step(&mut parts, 90_000_000, 1500);
        assert_eq!(slicer.totals.rounds, 2);
        assert_eq!(parts.order[before], 0);
    }

    #[test]
    fn a_step_that_never_finishes_is_cut_after_its_calls() {
        struct Endless {
            took: u64,
            ran: Vec<usize>,
        }
        impl Parts for Endless {
            fn run(&mut self, step: usize) -> bool {
                self.ran.push(step);
                self.took = 1;
                step != 3
            }
            fn took_us(&mut self) -> u64 {
                self.took
            }
        }
        let mut parts = Endless {
            took: 0,
            ran: Vec::new(),
        };
        let mut slicer = Slicer::new();
        slicer.step(&mut parts, 50_000_000, 1500);
        assert_eq!(slicer.totals.ended, 1);
        assert_eq!(slicer.totals.cut, 1);
        assert_eq!(
            parts.ran.iter().filter(|&&s| s == 3).count() as u64,
            CALLS_MOST
        );
        // The steps after it still ran.
        assert_eq!(parts.ran.last(), Some(&6));
    }

    /// A model of what the sweep lets go of with flights in the air, and of the line of retirements that waits for them as
    /// `host::retire` and `host::bury` do (an object is retired with the number of the newest submission begun, and dropped
    /// when every submission up to that number, and `LAG` more, has finished; `finished` is the newest below which all are
    /// done). The sliced sweep runs through the real [`Slicer`]; its shadow step retires the objects the title let go of (a
    /// flight may still use them: a slot's old resource, a view), a few a call, while flights begin and complete in random
    /// orders. No object may be dropped while a flight that used it is in the air, and what the title lets go of must not pile
    /// up.
    #[test]
    fn nothing_goes_while_a_flight_can_use_it_whatever_order_the_fences_complete_in() {
        use std::collections::BTreeSet;
        const LAG: u64 = 4;
        struct World {
            /// Objects the title let go of and the sweep has not yet: id -> the flights that used them (some may be done).
            dead: std::collections::BTreeMap<u32, Vec<u64>>,
            /// Retired: (the submission count they wait for, id).
            retired: Vec<(u64, u32)>,
            /// Dropped by the burial, with the flights that used them.
            dropped: Vec<(u32, Vec<u64>)>,
            users: std::collections::BTreeMap<u32, Vec<u64>>,
            air: BTreeSet<u64>,
            started: u64,
            finished: u64,
            cursor: u32,
            took: u64,
        }
        impl World {
            fn bury(&mut self) {
                let up_to = self.finished.saturating_sub(LAG);
                let mut keep = Vec::new();
                for (at, id) in std::mem::take(&mut self.retired) {
                    if at <= up_to {
                        let used = self.users.remove(&id).unwrap_or_default();
                        self.dropped.push((id, used));
                    } else {
                        keep.push((at, id));
                    }
                }
                self.retired = keep;
            }
        }
        impl Parts for World {
            fn run(&mut self, step: usize) -> bool {
                self.took = 50;
                if step != 3 {
                    return true;
                }
                // The shadow step: 8 dead objects a call after the cursor go to the retirements.
                let ids: Vec<u32> = self
                    .dead
                    .range(self.cursor..)
                    .take(8)
                    .map(|(id, _)| *id)
                    .collect();
                for id in &ids {
                    self.dead.remove(id);
                    self.retired.push((self.started, *id));
                    self.cursor = *id + 1;
                }
                if ids.len() < 8 {
                    self.cursor = 0;
                    true
                } else {
                    false
                }
            }
            fn took_us(&mut self) -> u64 {
                self.took
            }
        }
        // A small deterministic generator (no crate for it here): xorshift.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for case in 0..200u64 {
            let mut w = World {
                dead: Default::default(),
                retired: Vec::new(),
                dropped: Vec::new(),
                users: Default::default(),
                air: BTreeSet::new(),
                started: 0,
                finished: 0,
                cursor: 0,
                took: 0,
            };
            let mut slicer = Slicer::new();
            let mut now = 60_000_000u64 + case;
            let mut next_id = 0u32;
            let (mut peak_dead, mut peak_retired, mut total_dropped) = (0usize, 0usize, 0usize);
            for _ in 0..3000u64 {
                // The title lets go of objects a few at a time (the rate of a busy world: 600 a second here).
                for _ in 0..rand(8) {
                    // Each was used by the flights in the air now (and by none begun after it was let go of).
                    let used: Vec<u64> = w.air.iter().copied().filter(|_| rand(2) == 0).collect();
                    w.users.insert(next_id, used.clone());
                    w.dead.insert(next_id, used);
                    next_id += 1;
                }
                // A flight begins.
                if rand(4) == 0 && w.air.len() < 6 {
                    w.started += 1;
                    w.air.insert(w.started);
                }
                // A flight completes, any of those in the air: the newest below which all are done moves up only when the
                // oldest is done.
                if rand(3) == 0 && !w.air.is_empty() {
                    let at = rand(w.air.len() as u64) as usize;
                    let f = *w.air.iter().nth(at).unwrap();
                    w.air.remove(&f);
                    w.finished = w.air.iter().next().map_or(w.started, |first| first - 1);
                    w.bury();
                }
                slicer.step(&mut w, now, 1500);
                now += 7_000;
                peak_dead = peak_dead.max(w.dead.len());
                peak_retired = peak_retired.max(w.retired.len());
                // The property: nothing dropped was used by a flight that is still in the air.
                for (id, used) in w.dropped.drain(..) {
                    total_dropped += 1;
                    assert!(
                        !used.iter().any(|f| w.air.contains(f)),
                        "case {case}: object {id} dropped under flights {used:?} (in the air: {:?})",
                        w.air
                    );
                }
            }
            // The world let go of ~4 objects a call (7 ms): a round a second sees ~570 of them; they do not pile up beyond a
            // few rounds, and what was retired is dropped (the queue holds what waits for the lag).
            assert!(
                peak_dead < 3000,
                "case {case}: {peak_dead} dead waited for the sweep"
            );
            assert!(
                peak_retired < 1500,
                "case {case}: {peak_retired} retired waited for the flights"
            );
            assert!(
                total_dropped + w.retired.len() + w.dead.len() == next_id as usize,
                "case {case}: every object is somewhere"
            );
            assert!(
                total_dropped > (next_id as usize) * 8 / 10,
                "case {case}: {total_dropped} of {next_id} dropped"
            );
        }
    }

    #[test]
    fn the_line_names_every_step_with_its_work() {
        let mut parts = Fake::new([100; STEPS], [2; STEPS]);
        let mut slicer = Slicer::new();
        let mut now = 70_000_000u64;
        for _ in 0..200 {
            slicer.step(&mut parts, now, 1500);
            now += 20_000;
        }
        let line = slicer.line();
        for name in NAMES {
            assert!(line.contains(name), "{line}");
        }
        assert!(line.starts_with("sweep in slices: "), "{line}");
    }

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        // (Read once; the test environment does not set it.)
        if std::env::var_os("VICTORY_SWEEP_SLICE").is_none() {
            assert!(!on());
        }
    }
}

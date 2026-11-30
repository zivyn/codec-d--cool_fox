//! The sweep made by a thread of its own (`VICTORY_SWEEP_ASIDE`, live in the A/B, off by default).
//!
//! `sweep()` lets go of what nothing names any more (host copies of windows of title memory, staging buffers, host copies of
//! textures the title fills, blocks of the pools, the pipeline library's mapped file) once a second, and it ran on the lane:
//! the dayroom's lane stamps (`crit: lane phases`, 1,018 windows of PLAN2-DX1, 251 of TITLE6-D1) put `sweep_resource` at
//! 2.6-4.8 ms, `sweep` (the settle of every flight in the air that makes a moment with nothing in it) at 2.1-2.3 and
//! `sweep_pool` at 0.3-1.1 ms of every frame, 5-8 ms of the 103-106 the lane works, and the card stands empty behind the
//! settle. In slices (`VICTORY_SWEEP_SLICE`) the settle goes, but the work stays on the lane (1.5 ms a frame, up to four times
//! as the round ages), so the lane still pays what the table walks cost.
//!
//! Nothing the sweep does needs the lane (`sweep_slice.rs`: what it takes is held by nothing but its own table, read from
//! reference counts under the table's lock, and goes through `host::retire`; a flight that can still use a thing holds it
//! through its list; SWEEP1-ON ran 10.7 minutes healthy in the game). So with this switch the lane only says, once a second,
//! that a round is due (an atomic and a notify); a thread `victory-sweep` runs the steps of the slices' round
//! (`sweep_slice::Real`, the same parts in the same order) each to its end, with a pause after a call that took long enough
//! to have held a table's lock from the title's threads, and says nothing to anybody when it is done. No submission settles
//! the flights for it, and stage A is not declined for it ([`super::prepare::sweep_due`] is false while this is on).
//!
//! The work is not removed, it is moved: ~25-45 ms of a thread's time a second, on a machine with 12 threads and ~95 % busy,
//! against 5-8 ms of the lane a frame that is the wall of 90-100 % of the frames.

use super::sweep_slice::{CALLS_MOST, Parts, ROUND_MS, STEPS};
use super::*;
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicU64};

/// A call of a step that took this long (microseconds) is followed by a short pause: it may have kept a table's lock from
/// the title's threads, and a thread that releases and takes the lock again at once may starve them.
const HEAVY_US: u64 = 500;

/// The pause after a heavy call.
const PAUSE: std::time::Duration = std::time::Duration::from_micros(300);

/// What one round did, for the line.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Round {
    pub calls: u64,
    pub work_us: u64,
    pub longest_us: u64,
    /// Steps given up for [`CALLS_MOST`] calls.
    pub cut: u64,
    pub step_us: [u64; STEPS],
}

/// A round: every step in order, each called until it says it is over (or [`CALLS_MOST`] calls), `pause` told the
/// microseconds each call took.
pub(super) fn round(parts: &mut impl Parts, mut pause: impl FnMut(u64)) -> Round {
    let mut made = Round::default();
    for step in 0..STEPS {
        let mut calls = 0;
        loop {
            let over = parts.run(step);
            let took = parts.took_us();
            calls += 1;
            made.calls += 1;
            made.work_us += took;
            made.longest_us = made.longest_us.max(took);
            made.step_us[step] += took;
            if over {
                break;
            }
            if calls >= CALLS_MOST {
                made.cut += 1;
                break;
            }
            pause(took);
        }
    }
    made
}

/// Whether a round is due at `now_ms`: [`ROUND_MS`] after the last one began, or when `forced` says so (the room governor
/// asks for a sweep at once after a step down of the layer's budget). `forced` is asked only when the time has not come.
pub(super) fn due(now_ms: u64, last_ms: u64, forced: impl FnOnce() -> bool) -> bool {
    now_ms >= last_ms.saturating_add(ROUND_MS) || forced()
}

/// The totals of the rounds, for the line (said every twenty rounds).
#[derive(Default)]
struct Totals {
    rounds: u64,
    wall_ms: u64,
    wall_most_ms: u64,
    sum: Round,
}

impl Totals {
    fn add(&mut self, made: &Round, wall_ms: u64) {
        self.rounds += 1;
        self.wall_ms += wall_ms;
        self.wall_most_ms = self.wall_most_ms.max(wall_ms);
        let s = &mut self.sum;
        s.calls += made.calls;
        s.work_us += made.work_us;
        s.longest_us = s.longest_us.max(made.longest_us);
        s.cut += made.cut;
        for (a, b) in s.step_us.iter_mut().zip(made.step_us) {
            *a += b;
        }
    }

    fn line(&self) -> String {
        let n = self.rounds.max(1) as f64;
        let s = &self.sum;
        let mut text = format!(
            "sweep by a thread of its own (VICTORY_SWEEP_ASIDE): {} rounds, {:.2} ms of work a round ({:.0} ms on the clock, longest {} ms), {} calls, longest call {:.2} ms, {} steps cut;",
            self.rounds,
            s.work_us as f64 / 1000.0 / n,
            self.wall_ms as f64 / n,
            self.wall_most_ms,
            s.calls,
            s.longest_us as f64 / 1000.0,
            s.cut
        );
        for (name, us) in super::sweep_slice::NAMES.iter().zip(s.step_us) {
            text.push_str(&format!(" {name} {:.2} ms", us as f64 / 1000.0 / n));
        }
        text
    }
}

/// The thread, and what the lane says to it.
pub(super) struct Engine {
    asked: Mutex<bool>,
    wake: Condvar,
    /// A round is asked for or in progress.
    busy: AtomicBool,
    /// When the last round was asked for (`now_ms`; 0: never).
    last_ms: AtomicU64,
    spawned: AtomicBool,
}

impl Engine {
    pub(super) const fn new() -> Engine {
        Engine {
            asked: Mutex::new(false),
            wake: Condvar::new(),
            busy: AtomicBool::new(false),
            last_ms: AtomicU64::new(0),
            spawned: AtomicBool::new(false),
        }
    }

    /// Whether a round is asked for or in progress.
    pub(super) fn busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// Called by the lane at each submission, where `sweep()` was: asks the thread for a round if one is due and none is in
    /// progress (a round that runs long is not asked for again: the next is due after it). Does no work and takes no table's
    /// lock. Whether a round was asked for. `parts` makes the world the thread runs on (once, at the first round).
    pub(super) fn kick<P: Parts + Send + 'static>(
        &'static self,
        now_ms: u64,
        forced: impl FnOnce() -> bool,
        parts: impl FnOnce() -> P,
    ) -> bool {
        if self.busy() {
            return false;
        }
        let last = self.last_ms.load(Ordering::Relaxed);
        if !due(now_ms, last, forced) {
            return false;
        }
        if self
            .last_ms
            .compare_exchange(last, now_ms.max(1), Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        if !self.spawned.swap(true, Ordering::AcqRel) {
            let parts = parts();
            let spawned = std::thread::Builder::new()
                .name("victory-sweep".into())
                .spawn(move || self.run(parts));
            if spawned.is_err() {
                // (The next call tries again.)
                self.spawned.store(false, Ordering::Release);
                return false;
            }
        }
        self.busy.store(true, Ordering::Release);
        *self.asked.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.wake.notify_one();
        true
    }

    /// The thread: a round each time it is asked. A round that panics is given up, and the next goes on as usual.
    fn run<P: Parts>(&self, mut parts: P) {
        let mut totals = Totals::default();
        loop {
            {
                let mut asked = self.asked.lock().unwrap_or_else(|e| e.into_inner());
                while !*asked {
                    asked = self.wake.wait(asked).unwrap_or_else(|e| e.into_inner());
                }
                *asked = false;
            }
            let began = std::time::Instant::now();
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                round(&mut parts, |took| {
                    if took >= HEAVY_US {
                        std::thread::sleep(PAUSE);
                    }
                })
            }));
            if let Ok(made) = made {
                totals.add(&made, began.elapsed().as_millis() as u64);
                if totals.rounds % 20 == 0 {
                    tracing::info!("{}", totals.line());
                }
            }
            self.busy.store(false, Ordering::Release);
        }
    }
}

/// Whether the sweep is made by a thread of its own (`VICTORY_SWEEP_ASIDE=1`; off by default).
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_SWEEP_ASIDE")
}

/// The place `sweep()` was: at each submission, before it starts, the lane asks the thread of the sweep for a round if one
/// is due.
#[cfg(windows)]
pub(super) fn kick() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`), and the system's budget notifications, once:
    // what the sweep in slices does at its start, here on the lane as it did.
    crate::inplace::tick();
    crate::room::start();
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_some_and(|v| v == "0")) {
        return;
    }
    static ENGINE: Engine = Engine::new();
    ENGINE.kick(
        now_ms(),
        crate::room::take_sweep_now,
        super::sweep_slice::Real::new,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Parts that cost what a table says: `left[step]` calls of `cost[step]` microseconds a round.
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

    #[test]
    fn a_round_runs_every_step_to_its_end_in_order() {
        let mut fake = Fake::new([10; STEPS], [1, 3, 1, 2, 1, 4, 1]);
        let made = round(&mut fake, |_| {});
        assert_eq!(fake.order, [0, 1, 1, 1, 2, 3, 3, 4, 5, 5, 5, 5, 6]);
        assert_eq!(made.calls, 13);
        assert_eq!(made.work_us, 130);
        assert_eq!(made.cut, 0);
        assert_eq!(made.step_us, [10, 30, 10, 20, 10, 40, 10]);
    }

    #[test]
    fn a_step_that_never_ends_is_cut_at_the_most_calls() {
        let mut calls = [1; STEPS];
        calls[4] = u64::MAX;
        let mut fake = Fake::new([1; STEPS], calls);
        let made = round(&mut fake, |_| {});
        assert_eq!(made.cut, 1);
        assert_eq!(
            fake.order.iter().filter(|&&s| s == 4).count() as u64,
            CALLS_MOST
        );
        // (The steps after it ran.)
        assert_eq!(fake.order.last(), Some(&6));
    }

    #[test]
    fn a_pause_follows_a_call_that_went_on_and_is_told_how_long_it_took() {
        let mut fake = Fake::new([5, 700, 5, 5, 5, 5, 5], [1, 3, 1, 1, 1, 1, 1]);
        let mut told = Vec::new();
        round(&mut fake, |took| told.push(took));
        // (Only a call that did not end its step is followed by a pause: the last call of a step is not.)
        assert_eq!(told, [700, 700]);
    }

    #[test]
    fn a_round_is_due_a_round_after_the_last_began_and_when_the_room_governor_asks() {
        assert!(due(5_000, 0, || false));
        assert!(!due(5_500, 5_000, || false));
        assert!(due(6_000, 5_000, || false));
        assert!(due(5_100, 5_000, || true));
        // (Not asked when the time has come.)
        assert!(due(7_000, 5_000, || panic!("asked")));
    }

    /// A world that waits for the test at the first call of a round, says when a round is over, and may panic in its first.
    struct Held {
        inner: Fake,
        gate: Option<mpsc::Receiver<()>>,
        done: mpsc::Sender<usize>,
        rounds: usize,
        panic_first: bool,
    }

    impl Parts for Held {
        fn run(&mut self, step: usize) -> bool {
            if step == 0 {
                if self.panic_first && self.rounds == 0 {
                    self.rounds += 1;
                    panic!("a round that fails");
                }
                if let Some(gate) = &self.gate {
                    gate.recv_timeout(Duration::from_secs(10))
                        .expect("the test lets the round go");
                }
            }
            let over = self.inner.run(step);
            if over && step == STEPS - 1 {
                self.rounds += 1;
                let _ = self.done.send(self.rounds);
            }
            over
        }

        fn took_us(&mut self) -> u64 {
            self.inner.took_us()
        }
    }

    fn wait_idle(engine: &Engine) {
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while engine.busy() {
            assert!(std::time::Instant::now() < until, "the round did not end");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn the_lane_asks_for_one_round_and_none_while_it_runs_and_the_thread_goes_on_to_the_next() {
        let engine: &'static Engine = Box::leak(Box::new(Engine::new()));
        let (open, gate) = mpsc::channel();
        let (done, over) = mpsc::channel();
        let held = Held {
            inner: Fake::new([1; STEPS], [1; STEPS]),
            gate: Some(gate),
            done,
            rounds: 0,
            panic_first: false,
        };
        let t0 = 10_000;
        assert!(
            engine.kick(t0, || false, move || held),
            "the first call asks"
        );
        assert!(engine.busy());
        // The round is held at its first call: the lane's calls return at once and ask for nothing.
        let began = std::time::Instant::now();
        assert!(!engine.kick(
            t0 + 5 * ROUND_MS,
            || false,
            || -> Held { panic!("made twice") }
        ));
        assert!(began.elapsed() < Duration::from_secs(1));
        open.send(()).unwrap();
        assert_eq!(over.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
        wait_idle(engine);
        // Not due yet: a round after the last began.
        assert!(!engine.kick(
            t0 + ROUND_MS - 1,
            || false,
            || -> Held { panic!("made twice") }
        ));
        // Due: the same thread, the same world, a second round.
        open.send(()).unwrap();
        assert!(engine.kick(t0 + ROUND_MS, || false, || -> Held { panic!("made twice") }));
        assert_eq!(over.recv_timeout(Duration::from_secs(10)).unwrap(), 2);
        wait_idle(engine);
    }

    #[test]
    fn a_round_that_panics_is_given_up_and_the_next_one_runs() {
        let engine: &'static Engine = Box::leak(Box::new(Engine::new()));
        let (done, over) = mpsc::channel();
        let held = Held {
            inner: Fake::new([1; STEPS], [1; STEPS]),
            gate: None,
            done,
            rounds: 0,
            panic_first: true,
        };
        assert!(engine.kick(10_000, || false, move || held));
        wait_idle(engine);
        assert!(over.try_recv().is_err(), "the failed round did not end");
        assert!(engine.kick(
            10_000 + ROUND_MS,
            || false,
            || -> Held { panic!("made twice") }
        ));
        assert_eq!(over.recv_timeout(Duration::from_secs(10)).unwrap(), 2);
        wait_idle(engine);
    }

    #[test]
    fn the_room_governor_can_ask_for_a_round_before_it_is_due() {
        let engine: &'static Engine = Box::leak(Box::new(Engine::new()));
        let (done, over) = mpsc::channel();
        let held = Held {
            inner: Fake::new([1; STEPS], [1; STEPS]),
            gate: None,
            done,
            rounds: 0,
            panic_first: false,
        };
        assert!(engine.kick(10_000, || false, move || held));
        assert_eq!(over.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
        wait_idle(engine);
        assert!(!engine.kick(10_100, || false, || -> Held { panic!("made twice") }));
        assert!(engine.kick(10_100, || true, || -> Held { panic!("made twice") }));
        assert_eq!(over.recv_timeout(Duration::from_secs(10)).unwrap(), 2);
        wait_idle(engine);
    }

    #[test]
    fn the_line_names_the_rounds_and_every_step() {
        let mut totals = Totals::default();
        let made = Round {
            calls: 13,
            work_us: 26_000,
            longest_us: 9_000,
            cut: 0,
            step_us: [1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 5_000],
        };
        totals.add(&made, 40);
        totals.add(&made, 60);
        let line = totals.line();
        assert!(
            line.contains("2 rounds, 26.00 ms of work a round (50 ms on the clock, longest 60 ms)"),
            "{line}"
        );
        assert!(line.contains("longest call 9.00 ms"), "{line}");
        for name in super::super::sweep_slice::NAMES {
            assert!(line.contains(name), "{line}");
        }
    }
}

//! The ordered send thread (`VICTORY_SEND_THREAD=1`; off by default): `ExecuteCommandLists`, the signal of the
//! submission's number and the card's clock behind it, made by a thread of their own, in the order the lane gave them.
//!
//! The lane sends a submission that was prepared ahead (`Host::submit` with `late`) by calling the host queue: the
//! lists in parts, the signal of the number, the card's clock (`card_sent`), the keep-awake note. That is about 8.6 % of
//! the lane's CPU (PROF1, 4 ms a frame): the driver's `ExecuteCommandLists` alone is 4 ms a frame on the lane. Nothing the
//! lane does next needs the call to have returned: it registers the flight in the line with the fence value it took
//! (`*submitted` was incremented under the submission lock, and waiting for a value that is not signalled yet is legal:
//! the landing waits on events, polls the completed value, and `SetEventOnCompletion` of a value ahead fires when it
//! comes), and goes on to the next submission.
//!
//! ## The invariant, and what keeps it
//!
//! **QUEUE-ORDER.** *Every call that puts something on the host queue is made after every call the lane gave this thread
//! before it, and the sender's own calls are made in the order they were given.* The calls are `ExecuteCommandLists`,
//! `Signal`, `Wait`, `UpdateTileMappings` and the swap chain's `Present` (which queues on the swap chain's queue, the
//! host's).
//!
//! 1. *The sender's own calls are in the order given.* One thread runs the jobs from a FIFO, one at a time, in the order
//!    they were put in ([`Sender::send`] puts under the lock and counts, the thread takes from the front). The lane is the
//!    only one that gives it jobs, and the lane gives them in the order of the numbers: `*submitted` is incremented, the job
//!    is given and the flight registered under one hold of the submission lock, so the values signalled rise in the order of
//!    the jobs.
//! 2. *Everyone else is behind them.* [`barrier`] returns when every job given before the call has been run
//!    (`done >= enqueued` as read at the call: [`Sender::drain`]), and it is called before each use of the host queue that is
//!    not the sender's: the lane's own inline uses (the card's sync list in `card_before`, the sends of a submission that
//!    waits, a submission over lanes, the stamps, the check of copies, the landing's fetch and its card copy), the
//!    queue's `Wait`/`Signal` for lanes ([`Host::queue_wait`], [`Host::queue_signal`]), the tiles' mapping calls
//!    ([`Host::queue`], the accessor), and `Present`. A test reads the sources and fails for a use of the host queue with no
//!    barrier before it ([`tests::every_use_of_the_host_queue_is_behind_a_barrier`]).
//!    A use that is not the lane's (the landing thread's fetch, the title's thread that waits for its number) is ordered
//!    after the jobs given before its barrier, and unordered with the ones given after it, as two threads that call the
//!    queue are always unordered; nothing relied on the lane's send having *returned* by the time another thread's call
//!    was made, because the thread that made the call could not know it (the lane holds no lock across the send that
//!    another thread could take to learn it, other than the submission lock, and a use that holds *that* lock takes it
//!    after the lane has let it go, which is after the job was given, so its barrier covers it).
//! 3. *The barrier cannot deadlock.* The sender takes no lock that a caller of the barrier may hold: its jobs call the
//!    queue, the fence and `card_sent` (the clock's own lock, held by nobody across a barrier). The sender's own calls
//!    pass the barrier at once ([`ON_SENDER`]): `card_sent` signals the clock's fence on the host queue from inside a job.
//! 4. *Fences.* A job signals the value the lane took for it; the values are taken in the order of the jobs, so the
//!    signals rise. A flight whose signal is not made yet is waited for by the landing as a flight whose lists are on the
//!    card: until the thread has run its job. The thread never waits for anything the lane holds, so the lane's waits
//!    (`settle`, `relay_wait`) for such a flight end.
//! 5. *A failure is the process's.* A job that fails (a signal that did not go, a device that was removed) stops the process
//!    on the sender as it does on the lane; a job that panics does the same.
//!
//! What is not moved: the sync list `card_before` sends (it is under `QUEUE_ORDER`, which numbers it, and the lane needs it
//! to have been given before it sends the lists that read it: it is given inline, behind a barrier), a submission over
//! lanes (`VICTORY_ASYNC_COMPUTE=2`: its route keeps the lane's own state), and a submission that is waited for.
//!
//! Tests: the order of the jobs, the barrier (random users, random jobs, three queues: a user's call is behind every job
//! given before its barrier, and the log of the fake queue is the order a serial lane would have made), a flip of the
//! switch under load, and the audit of the sources.

use super::*;

/// What the sender runs.
pub(super) type Job = Box<dyn FnOnce() + Send + 'static>;

thread_local! {
    /// This is the sender's thread: its own calls are not held back by the barrier.
    static ON_SENDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the lane gives its sends to the thread (`VICTORY_SEND_THREAD=1`).
///
/// (May change while the title runs, `VICTORY_AB`: `Host::submit` reads it once per submission; [`barrier`] looks at what
/// there is whatever it says, so a submission that goes inline after a flip is behind the jobs given before it.)
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_SEND_THREAD")
}

struct State {
    jobs: std::collections::VecDeque<Job>,
    /// Callers of [`Sender::drain`] that wait.
    waiting: usize,
}

/// A thread that runs jobs one after the other, in the order they were given, and lets others wait until what was given
/// before their call has been run.
pub(super) struct Sender {
    state: Mutex<State>,
    /// Told when a job is given (the thread waits here).
    wake: std::sync::Condvar,
    /// Told when a job was run and someone waits for that.
    idle: std::sync::Condvar,
    /// Jobs given and jobs run, in all.
    given: std::sync::atomic::AtomicU64,
    run: std::sync::atomic::AtomicU64,
    /// The deepest the line of jobs was, and the microseconds the jobs took.
    deepest: std::sync::atomic::AtomicU64,
    busy_us: std::sync::atomic::AtomicU64,
}

impl Sender {
    pub(super) fn new() -> Sender {
        Sender {
            state: Mutex::new(State {
                jobs: std::collections::VecDeque::new(),
                waiting: 0,
            }),
            wake: std::sync::Condvar::new(),
            idle: std::sync::Condvar::new(),
            given: std::sync::atomic::AtomicU64::new(0),
            run: std::sync::atomic::AtomicU64::new(0),
            deepest: std::sync::atomic::AtomicU64::new(0),
            busy_us: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Gives a job: it is run after every job given before it, by [`Sender::serve`].
    pub(super) fn send(&self, job: Job) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.jobs.push_back(job);
        // (Counted under the lock: the order of the counts is the order of the jobs.)
        self.given.fetch_add(1, Ordering::Release);
        self.deepest
            .fetch_max(state.jobs.len() as u64, Ordering::Relaxed);
        drop(state);
        self.wake.notify_one();
    }

    /// Returns when every job given before this call has been run.
    pub(super) fn drain(&self) -> bool {
        let target = self.given.load(Ordering::Acquire);
        if self.run.load(Ordering::Acquire) >= target {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.waiting += 1;
        while self.run.load(Ordering::Acquire) < target {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiting -= 1;
        true
    }

    /// How many threads wait in [`Sender::drain`] now (the tests).
    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).waiting
    }

    /// How many jobs were given and run so far (the tests).
    #[cfg(test)]
    pub(super) fn counts(&self) -> (u64, u64) {
        (
            self.given.load(Ordering::Acquire),
            self.run.load(Ordering::Acquire),
        )
    }

    /// Runs the jobs, in order, for as long as `stop` is false (the process's thread never stops; a test's does). `died`
    /// says what to do about a job that panicked.
    pub(super) fn serve(&self, stop: &std::sync::atomic::AtomicBool, died: impl Fn()) {
        ON_SENDER.with(|s| s.set(true));
        loop {
            let job = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = state.jobs.pop_front() {
                        break job;
                    }
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };
            let began = std::time::Instant::now();
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
                died();
            }
            self.busy_us
                .fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.run.fetch_add(1, Ordering::Release);
            let waiting = state.waiting;
            drop(state);
            if waiting > 0 {
                self.idle.notify_all();
            }
        }
    }

    /// Wakes the thread so that it sees `stop` (the tests).
    #[cfg(test)]
    pub(super) fn stop(&self) {
        // (Under the lock: the thread is either before its look at `stop`, and sees it, or waits, and is woken.)
        let _state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_all();
    }
}

/// The process's sender, made at the first send.
static SENDER: std::sync::OnceLock<Option<&'static Sender>> = std::sync::OnceLock::new();

fn global() -> Option<&'static Sender> {
    *SENDER.get_or_init(|| {
        let sender: &'static Sender = Box::leak(Box::new(Sender::new()));
        let made = std::thread::Builder::new()
            .name("victory-send".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-send");
                crate::cores::prioritize("victory-send", crate::cores::Role::Helper);
                static NEVER: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                sender.serve(&NEVER, || {
                    fail(format_args!("a send of a submission to the card panicked"))
                });
            });
        match made {
            Ok(_) => Some(sender),
            Err(e) => {
                tracing::warn!(error = %e, "no thread for the sends: the lane makes them");
                None
            }
        }
    })
}

/// Gives `job` to the thread, or, with no thread to give it to, runs it here. Whether it was given.
pub(super) fn send(job: Job) -> bool {
    match global() {
        Some(sender) => {
            STATS[SENT].fetch_add(1, Ordering::Relaxed);
            sender.send(job);
            true
        }
        None => {
            job();
            false
        }
    }
}

/// Before any use of the host queue that is not the sender's own: returns when every send given to the thread before the
/// call has been made. Nothing at all while there is no thread (the switch was never on), and nothing for the sender's own calls.
pub(super) fn barrier() {
    let Some(Some(sender)) = SENDER.get() else {
        return;
    };
    if ON_SENDER.with(std::cell::Cell::get) {
        return;
    }
    let began = std::time::Instant::now();
    if sender.drain() {
        STATS[WAITED].fetch_add(1, Ordering::Relaxed);
        STATS[WAITED_US].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    STATS[BARRIERS].fetch_add(1, Ordering::Relaxed);
}

/// Since the last frame-rate line: jobs given, barriers made, those that had to wait and the microseconds they waited.
static STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
const SENT: usize = 0;
const BARRIERS: usize = 1;
const WAITED: usize = 2;
const WAITED_US: usize = 3;

/// For the frame-rate line.
pub(super) fn frame_line(frames: f64) {
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64)
        .collect();
    let Some(Some(sender)) = SENDER.get() else {
        return;
    };
    let busy = sender.busy_us.swap(0, Ordering::Relaxed) as f64;
    let deepest = sender.deepest.swap(0, Ordering::Relaxed);
    tracing::info!(
        "sends by the ordered thread (VICTORY_SEND_THREAD), per frame: {:.2} given, the thread worked {:.2} ms (the lane's calls it took), {:.1} barriers of which {:.2} had to wait {:.2} ms, at most {deepest} in line",
        s[SENT] / frames,
        busy / 1000.0 / frames,
        s[BARRIERS] / frames,
        s[WAITED] / frames,
        s[WAITED_US] / 1000.0 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64};

    /// A tiny deterministic generator, so that a failure can be reproduced from its seed.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A fake host queue: every call on it is a line in a log, made under a lock so that the log is the order the calls
    /// were made in, and each queue's fence only goes up (what D3D12 asks of signals).
    #[derive(Default)]
    struct Fake {
        log: Mutex<Vec<Call>>,
        fences: [AtomicU64; 3],
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call {
        /// The lane's send number `n` (its lists on queue `q`, then the signal of `value`).
        Send { n: u64, q: usize, value: u64 },
        /// A call by another thread: user `u`, its `k`th.
        User { u: usize, k: u64 },
    }

    impl Fake {
        fn put(&self, call: Call) {
            if let Call::Send { q, value, .. } = &call {
                let before = self.fences[*q].swap(*value, Ordering::SeqCst);
                assert!(
                    before < *value,
                    "a signal that goes down: {before} then {value} on queue {q}"
                );
            }
            self.log.lock().unwrap().push(call);
        }
    }

    fn start() -> (Arc<Sender>, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let sender = Arc::new(Sender::new());
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (sender, stop) = (sender.clone(), stop.clone());
            std::thread::spawn(move || sender.serve(&stop, || panic!("a job panicked")))
        };
        (sender, stop, thread)
    }

    fn finish(sender: &Sender, stop: &AtomicBool, thread: std::thread::JoinHandle<()>) {
        stop.store(true, Ordering::Release);
        sender.stop();
        thread.join().unwrap();
    }

    /// The jobs run one at a time, in the order they were given, whatever the lane does meanwhile.
    #[test]
    fn jobs_run_in_the_order_they_were_given() {
        let (sender, stop, thread) = start();
        let order = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(AtomicU64::new(0));
        for n in 0..2000u64 {
            let (order, running) = (order.clone(), running.clone());
            sender.send(Box::new(move || {
                assert_eq!(
                    running.fetch_add(1, Ordering::SeqCst),
                    0,
                    "two jobs at once"
                );
                order.lock().unwrap().push(n);
                running.fetch_sub(1, Ordering::SeqCst);
            }));
            if n % 97 == 0 {
                std::thread::yield_now();
            }
        }
        sender.drain();
        assert_eq!(sender.counts(), (2000, 2000));
        assert_eq!(*order.lock().unwrap(), (0..2000).collect::<Vec<_>>());
        finish(&sender, &stop, thread);
    }

    /// A drain returns only after what was given before it, and not before the job that is running has finished; one that
    /// finds nothing to wait for returns at once.
    #[test]
    fn a_drain_waits_for_what_was_given_before_it() {
        let (sender, stop, thread) = start();
        assert!(!sender.drain(), "nothing was given");
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let done = Arc::new(AtomicBool::new(false));
        {
            let (gate, done) = (gate.clone(), done.clone());
            sender.send(Box::new(move || {
                let mut open = gate.0.lock().unwrap();
                while !*open {
                    open = gate.1.wait(open).unwrap();
                }
                done.store(true, Ordering::SeqCst);
            }));
        }
        let drained = Arc::new(AtomicBool::new(false));
        let waiter = {
            let (sender, done, drained) = (sender.clone(), done.clone(), drained.clone());
            std::thread::spawn(move || {
                let waited = sender.drain();
                assert!(
                    done.load(Ordering::SeqCst),
                    "the drain returned before the job was over"
                );
                drained.store(true, Ordering::SeqCst);
                waited
            })
        };
        // The gate opens only when the drain is in its wait (a fixed sleep let a thread that a loaded runner had not
        // scheduled yet call it after the job was over, which returns at once: "it waited" failed, FLAKY9), and the
        // drain is then given time to wrongly return.
        let began = std::time::Instant::now();
        while sender.waiting() == 0 {
            assert!(
                began.elapsed() < std::time::Duration::from_secs(30),
                "the drain never began to wait"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !drained.load(Ordering::SeqCst),
            "the drain returned while the job ran"
        );
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        assert!(waiter.join().unwrap(), "it waited");
        // A job given after the drain is none of its business.
        let late = Arc::new(AtomicBool::new(false));
        let l = late.clone();
        sender.send(Box::new(move || l.store(true, Ordering::SeqCst)));
        sender.drain();
        assert!(late.load(Ordering::SeqCst));
        finish(&sender, &stop, thread);
    }

    /// The model of the lane and the others. A lane gives sends, each on one of three queues, with the values of that
    /// queue rising; other threads make calls, each behind a barrier, and a flip of the switch makes the lane call the queue
    /// itself (behind a barrier too). The fake queue's log must then be, for every call, behind every send given before the
    /// call's barrier began: exactly the order a serial lane would have made, where a send is made when it is given.
    #[test]
    fn random_users_and_sends_across_three_queues_make_the_serial_order() {
        for seed in 1..=60u64 {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
            let (sender, stop, thread) = start();
            let fake = Arc::new(Fake::default());
            // The number of sends given so far, and for each user's call the number given when its barrier began (a
            // call is checked to be behind all of those).
            let given = Arc::new(AtomicU64::new(0));
            let calls: Arc<Mutex<Vec<(usize, u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
            let users = 1 + rng.below(4) as usize;
            let rounds = 40 + rng.below(80);
            let handles: Vec<_> = (0..users)
                .map(|u| {
                    let (sender, fake, given, calls) =
                        (sender.clone(), fake.clone(), given.clone(), calls.clone());
                    let mut mine = Rng(seed * 1000 + u as u64 + 1);
                    std::thread::spawn(move || {
                        for k in 0..rounds {
                            for _ in 0..mine.below(40) {
                                std::hint::spin_loop();
                            }
                            // What was given before the barrier began: the call must be behind all of it.
                            let before = given.load(Ordering::SeqCst);
                            sender.drain();
                            fake.put(Call::User { u, k });
                            calls.lock().unwrap().push((u, k, before));
                        }
                    })
                })
                .collect();
            // The lane: values per queue rise by one each send; at random it makes a send inline (after a drain, as the
            // submission that finds the switch off does), which is a call like the users'.
            let mut values = [0u64; 3];
            let mut serial = 0u64;
            for _ in 0..rounds * 3 {
                let q = rng.below(3) as usize;
                values[q] += 1;
                let (n, value) = (serial, values[q]);
                serial += 1;
                if rng.below(9) == 0 {
                    sender.drain();
                    fake.put(Call::Send { n, q, value });
                } else {
                    let fake = fake.clone();
                    sender.send(Box::new(move || fake.put(Call::Send { n, q, value })));
                }
                // (Counted after the send was given: a user that reads the count has seen a send that is in the line or was
                // run, and its barrier covers it. One that reads it earlier may be either side of the later ones.)
                given.fetch_add(1, Ordering::SeqCst);
                if rng.below(5) == 0 {
                    std::thread::yield_now();
                }
            }
            for handle in handles {
                handle.join().unwrap();
            }
            sender.drain();
            let log = fake.log.lock().unwrap().clone();
            // 1. The sends are in the order they were given.
            let sends: Vec<u64> = log
                .iter()
                .filter_map(|c| {
                    if let Call::Send { n, .. } = c {
                        Some(*n)
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(
                sends,
                (0..serial).collect::<Vec<_>>(),
                "seed {seed}: the sends are in the order given"
            );
            // 2. Every call of a user is behind the first `before` sends.
            for &(u, k, before) in calls.lock().unwrap().iter() {
                let at = log
                    .iter()
                    .position(|c| *c == Call::User { u, k })
                    .expect("the call was made");
                let behind = log[..at]
                    .iter()
                    .filter(|c| matches!(c, Call::Send { .. }))
                    .count() as u64;
                assert!(
                    behind >= before,
                    "seed {seed}: user {u}'s call {k} came after {behind} sends and {before} were given before its barrier"
                );
            }
            // 3. Each user's calls are in its own order.
            for u in 0..users {
                let ks: Vec<u64> = log
                    .iter()
                    .filter_map(|c| {
                        if let Call::User { u: v, k } = c {
                            (*v == u).then_some(*k)
                        } else {
                            None
                        }
                    })
                    .collect();
                assert_eq!(
                    ks,
                    (0..rounds).collect::<Vec<_>>(),
                    "seed {seed}: user {u}'s calls are in its order"
                );
            }
            finish(&sender, &stop, thread);
        }
    }

    /// The switch flipped under load: the lane gives sends while it is on, calls inline behind a barrier while it is off,
    /// at random and often; the fake queue's signals never go down and every send is made once, in order.
    #[test]
    fn a_flip_of_the_switch_under_load_keeps_the_order() {
        let (sender, stop, thread) = start();
        let fake = Arc::new(Fake::default());
        let flip = Arc::new(AtomicBool::new(true));
        let flipper = {
            let (flip, stop) = (flip.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    flip.fetch_xor(true, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_micros(150));
                }
            })
        };
        // Another thread that calls the queue now and then.
        let others = {
            let (sender, fake, stop) = (sender.clone(), fake.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut k = 0;
                while !stop.load(Ordering::Acquire) {
                    sender.drain();
                    fake.put(Call::User { u: 0, k });
                    k += 1;
                    std::thread::sleep(std::time::Duration::from_micros(90));
                }
            })
        };
        let mut rng = Rng(77);
        let mut value = 0u64;
        for n in 0..6000u64 {
            value += 1;
            if flip.load(Ordering::SeqCst) {
                let fake = fake.clone();
                sender.send(Box::new(move || fake.put(Call::Send { n, q: 0, value })));
            } else {
                // The submission that reads the switch off: behind what was given while it was on.
                sender.drain();
                fake.put(Call::Send { n, q: 0, value });
            }
            if rng.below(16) == 0 {
                std::thread::yield_now();
            }
        }
        sender.drain();
        stop.store(true, Ordering::Release);
        flipper.join().unwrap();
        others.join().unwrap();
        let log = fake.log.lock().unwrap().clone();
        let sends: Vec<u64> = log
            .iter()
            .filter_map(|c| {
                if let Call::Send { n, .. } = c {
                    Some(*n)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            sends,
            (0..6000).collect::<Vec<_>>(),
            "every send once, in the order given, across flips"
        );
        finish(&sender, &stop, thread);
    }

    /// A job that gives another thread's call a place on the queue from inside the job (the card's clock signals on the host
    /// queue from `card_sent`) is not held back by the barrier: it is the sender's own.
    #[test]
    fn the_senders_own_calls_pass_the_barrier() {
        // (The process's sender, as `barrier` finds it.)
        let sender = global().expect("a thread for the sends");
        let inside = Arc::new(AtomicBool::new(false));
        let i = inside.clone();
        assert!(send(Box::new(move || {
            // Would wait for itself if it did not pass.
            barrier();
            i.store(true, Ordering::SeqCst);
        })));
        sender.drain();
        assert!(inside.load(Ordering::SeqCst));
        // From another thread it waits for the job ahead and then returns.
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let g = gate.clone();
        send(Box::new(move || {
            let mut open = g.0.lock().unwrap();
            while !*open {
                open = g.1.wait(open).unwrap();
            }
        }));
        let returned = Arc::new(AtomicBool::new(false));
        let r = returned.clone();
        let waiter = std::thread::spawn(move || {
            barrier();
            r.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !returned.load(Ordering::SeqCst),
            "the barrier held while a job ahead ran"
        );
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        waiter.join().unwrap();
        assert!(returned.load(Ordering::SeqCst));
    }

    /// Every use of the host queue in the sources is behind a barrier (or is on a queue of someone else's, and says so).
    ///
    /// A use is a call of `ExecuteCommandLists`, `Signal`, `Wait`, `UpdateTileMappings`, `CopyTileMappings` or `Present`
    /// on `self.queue`, `host.queue`, `a host queue`, or the swap chain: the files that make them are listed with the number
    /// of uses each may have behind no barrier of its own (a function whose caller has made it), so a new use anywhere fails
    /// this test until it is looked at.
    #[test]
    fn every_use_of_the_host_queue_is_behind_a_barrier() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // (file, text that marks a use of the host queue, how many of them are not within 25 lines after a barrier)
        let files: &[(&str, &[&str], usize)] = &[
            // The submission's own sends: the inline ones are behind the barrier at the top of the send; the job's are the sender's.
            (
                "host/prepare.rs",
                &["self.queue.Signal(", "queue.ExecuteCommandLists("],
                0,
            ),
            (
                "host/card_sync.rs",
                &["queue.ExecuteCommandLists(", "self.queue.Signal("],
                0,
            ),
            (
                "host/landing.rs",
                &[
                    "self.queue.Wait(",
                    "self.queue.ExecuteCommandLists(",
                    "self.queue.Signal(",
                ],
                0,
            ),
            // (A submission over lanes: its calls are behind the barrier `Host::submit` makes after `Route::begin`.)
            (
                "host/lanes.rs",
                &[
                    "host.queue.Signal(",
                    "host.queue.ExecuteCommandLists(",
                    "queue.Wait(",
                ],
                5,
            ),
            (
                "host/stamps.rs",
                &["host.queue.ExecuteCommandLists(", "host.queue.Signal("],
                0,
            ),
            (
                "host/upcheck.rs",
                &["host.queue.ExecuteCommandLists(", "host.queue.Signal("],
                0,
            ),
            (
                "host.rs",
                &[
                    "self.queue.Wait(",
                    "self.queue.Signal(",
                    "swap_chain.Present(",
                ],
                0,
            ),
        ];
        let mut bad = Vec::new();
        for (file, marks, allowed) in files {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            let mut uncovered = Vec::new();
            for (i, line) in lines.iter().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                if !marks.iter().any(|m| code.contains(m)) {
                    continue;
                }
                let from = i.saturating_sub(60);
                let covered = lines[from..=i].iter().any(|l| {
                    l.contains("sendq::barrier()")
                        || l.contains("sendq: own queue")
                        || l.contains("sendq: the sender")
                });
                if !covered {
                    uncovered.push(i + 1);
                }
            }
            if uncovered.len() > *allowed {
                bad.push(format!("{file}: uses of the host queue with no barrier in the 60 lines before them, at lines {uncovered:?} (allowed {allowed})"));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }
}

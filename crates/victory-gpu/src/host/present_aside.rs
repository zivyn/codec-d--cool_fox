//! The swap chain's Present, with Streamline's markers after it, on a thread of its own (`VICTORY_PRESENT_ASIDE=1`; off
//! unless set; live in the A/B).
//!
//! The lane's last job of a frame copies the picture into the back buffer and calls `Present(0, 0)`. With frame
//! generation the call is 2 ms of the lane's wall a frame (the longest 19 ms: Streamline's pacing), and the title's own
//! `Present` of the next frame returns only when the lane has finished this job (CRIT1): every ms of it is a ms of the
//! frame while the lane is the longest of the stages. Nothing that follows needs the call to have returned: the lane's
//! next work is the next frame's submissions, and the next thing that touches the swap chain is the next present, which
//! waits here for this one to be over ([`join`]) before it reads the back buffer's index, and so does a resize and the
//! release of the presenter.
//!
//! What stays on the lane, as before: the copy list and its send (the call is ordered behind them on the queue by the
//! time it is made, as it was), and Streamline's markers, constants and tags before the call (they read the state the
//! submissions before it left). What moves: the call, the time it took, and the markers and the state read after it.
//! One job at a time, in the order they were given: a job handed over waits for the one before it.

use std::sync::{Condvar, Mutex};

/// What the thread does.
pub(crate) type Job = Box<dyn FnOnce() + Send + 'static>;

/// Something that is not [`Send`] and is handed to the thread all the same: a swap chain of ours, which D3D12 and DXGI
/// make free-threaded, and Streamline's token of the frame, a handle only the thread that made the call uses.
pub(super) struct Later<F>(pub(super) F);

// SAFETY: the pieces are COM objects of the free-threaded kinds (the swap chain) and plain handles for a frame; the
// job is run by one thread, after the one that made it is done with them (the lane takes them up again only through
// [`join`]).
unsafe impl<F> Send for Later<F> {}

impl<F: FnOnce()> Later<F> {
    // (A method, so that a closure takes the whole of it, which is `Send`, and not a field of it.)
    pub(super) fn call(self) {
        (self.0)();
    }
}

#[derive(Default)]
struct State {
    /// Given and not begun.
    job: Option<Job>,
    /// When it was given (for the lag the thread's start of it had).
    given_at: Option<std::time::Instant>,
    /// Being run.
    running: bool,
    /// Whether the thread was started.
    started: bool,
}

/// The thread and what it is given.
pub(crate) struct Aside {
    state: Mutex<State>,
    /// A job was given.
    given: Condvar,
    /// A job is over.
    over: Condvar,
    /// Jobs done, microseconds the callers of [`Aside::join`] and [`Aside::run`] stood waiting for the one before, and
    /// microseconds between a job being given and the thread beginning it.
    stats: [std::sync::atomic::AtomicU64; 3],
}

impl Aside {
    pub(crate) const fn new() -> Self {
        Aside {
            state: Mutex::new(State { job: None, given_at: None, running: false, started: false }),
            given: Condvar::new(),
            over: Condvar::new(),
            stats: [const { std::sync::atomic::AtomicU64::new(0) }; 3],
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Holds the state once nothing is given or running; the time spent waiting for that is counted.
    fn idle(&self) -> std::sync::MutexGuard<'_, State> {
        let mut state = self.lock();
        if state.job.is_none() && !state.running {
            return state;
        }
        let began = std::time::Instant::now();
        while state.job.is_some() || state.running {
            state = self.over.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        self.stats[1].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        state
    }

    /// Waits until nothing is given or running.
    pub(crate) fn join(&self) {
        drop(self.idle());
    }

    /// [`Aside::join`] for at most `limit`: `false` when a job is still given or running by then (HANG41: a `Present` that does not
    /// come back, in Streamline's proxy or the display's, must not hold the lane, and through it the title, for good).
    pub(super) fn join_within(&self, limit: std::time::Duration) -> bool {
        let mut state = self.lock();
        if state.job.is_none() && !state.running {
            return true;
        }
        let began = std::time::Instant::now();
        while state.job.is_some() || state.running {
            let Some(left) = limit.checked_sub(began.elapsed()).filter(|l| !l.is_zero()) else {
                self.stats[1].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                return false;
            };
            state = self.over.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        self.stats[1].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Gives `job` to the thread, after the one before it is over; the thread is started by the first. `Err`: the thread
    /// could not be made, and the job is given back to be done by the caller.
    pub(crate) fn run(&'static self, name: &str, job: Job) -> Result<(), Job> {
        let mut state = self.idle();
        if !state.started {
            let this: &'static Aside = self;
            let made = std::thread::Builder::new().name(name.into()).spawn(move || this.serve());
            if made.is_err() {
                return Err(job);
            }
            state.started = true;
        }
        state.job = Some(job);
        state.given_at = Some(std::time::Instant::now());
        drop(state);
        self.given.notify_one();
        Ok(())
    }

    fn serve(&self) {
        crate::cores::prioritize("victory-present", crate::cores::Role::Helper);
        loop {
            let job = {
                let mut state = self.lock();
                loop {
                    if let Some(job) = state.job.take() {
                        state.running = true;
                        if let Some(at) = state.given_at.take() {
                            self.stats[2].fetch_add(at.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        break job;
                    }
                    state = self.given.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };
            // (A job that panics is lost; the thread and the ones after it are not.)
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            self.stats[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.lock().running = false;
            self.over.notify_all();
        }
    }

    /// Since the last call: jobs done, microseconds callers waited for one, and microseconds jobs waited to be begun.
    pub(super) fn take_stats(&self) -> [u64; 3] {
        [0, 1, 2].map(|i| self.stats[i].swap(0, std::sync::atomic::Ordering::Relaxed))
    }
}

/// The host's.
pub(super) static PRESENT: Aside = Aside::new();

/// A call of `Present` returned an error (made by either thread): said once, with the device's reason if it was removed or reset
/// (`DXGI_ERROR_DEVICE_REMOVED` 0x887A0005, `DEVICE_RESET` 0x887A0007, `DEVICE_HUNG` 0x887A0006).
pub(super) fn failed(frame: u64, result: windows::core::HRESULT, swap_chain: &windows::Win32::Graphics::Dxgi::IDXGISwapChain3) {
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let lost = matches!(result.0 as u32, 0x887A_0005 | 0x887A_0006 | 0x887A_0007);
    // SAFETY: a plain query of the device the swap chain's queue belongs to.
    let reason = lost
        .then(|| unsafe { swap_chain.GetDevice::<ID3D12Device>().ok().map(|d| d.GetDeviceRemovedReason()) })
        .flatten();
    tracing::warn!(
        frame,
        hresult = format_args!("{:#x}", result.0 as u32),
        device_lost = lost,
        reason = ?reason,
        "the swap chain's Present failed (on the thread victory-present when VICTORY_PRESENT_THREAD or VICTORY_PRESENT_ASIDE is on)"
    );
}

/// What `VICTORY_PRESENT_THREAD` is when nothing sets it: 3 since integ55 (SCR-A/B: the one steadiest winner, the frame's end
/// 0.82 +-0.27 ms sooner), as before (0) in this crate's own tests. `=0` turns it off.
const UNSET: u64 = if cfg!(test) { 0 } else { 3 };

/// `VICTORY_PRESENT_THREAD` (PRESENT3; a number, live in the A/B; 3 unless set since integ55): bit 1, the swap chain's call and what follows it are made
/// by the thread `victory-present` (what `VICTORY_PRESENT_ASIDE` does); bit 2, the present's own copy list is sent
/// without asking the heap-sync thread for a round of the heaps' records first ([`skip_round`]).
pub(super) fn thread_bits(text: Option<&str>) -> u64 {
    text.map(str::trim).and_then(|t| t.parse::<u64>().ok()).unwrap_or(UNSET) & 3
}

fn bits() -> u64 {
    crate::ab::live_value!("VICTORY_PRESENT_THREAD", u64, thread_bits)
}

/// The value in force, for the line that says what is on by default.
pub(crate) fn thread_value() -> u64 {
    bits()
}

/// Whether a present's call is made by the thread of its own: `VICTORY_PRESENT_THREAD` bit 1, `VICTORY_PRESENT_ASIDE=1`, or
/// the bounded present ([`bounded`]).
pub(super) fn on() -> bool {
    bits() & 1 != 0 || crate::ab::live_flag!("VICTORY_PRESENT_ASIDE") || bounded()
}

/// Whether the copy list of a present is sent without a round of the heaps' records (`VICTORY_PRESENT_THREAD` bit 2): the list
/// copies one texture into the swap chain's buffer (or composes two, with views of its own), it reads no descriptor the
/// title copied into a placed heap, and every list before it in the line waited for the round of its own.
pub(super) fn skip_round() -> bool {
    bits() & 2 != 0
}

/// What `VICTORY_PRESENT_BOUND` says (HANG41).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bound {
    /// `0`: the call is made by the lane as it was, whatever happens.
    Never,
    /// Unset or `auto`: as before until Streamline says a worker timed out (or a present was rescued); from then on the call is made by
    /// the thread of its own and the lane does not wait for it for good.
    Auto,
    /// `1`: always.
    Always,
}

impl Bound {
    pub(super) fn of(text: Option<&str>) -> Bound {
        match text.map(str::trim) {
            Some("0") => Bound::Never,
            Some("1") => Bound::Always,
            _ => Bound::Auto,
        }
    }
}

fn bound_mode() -> Bound {
    static MODE: std::sync::OnceLock<Bound> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| Bound::of(std::env::var("VICTORY_PRESENT_BOUND").ok().as_deref()))
}

/// Streamline's workers timed out, or a present was rescued: the call of the present goes to the thread of its own from the next one on.
static ESCALATED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Looks at whether trouble was seen (`troubles`: the timeouts Streamline said), once a present. Says so when the call moves.
pub(super) fn escalate_if(troubles: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if troubles > 0 && bound_mode() == Bound::Auto && !ESCALATED.load(Relaxed) && !ESCALATED.swap(true, Relaxed) {
        tracing::warn!(
            troubles,
            "the swap chain's Present is made by a thread of its own from now on, and the lane does not wait for it for good (VICTORY_PRESENT_BOUND)"
        );
    }
}

/// Whether the call of a present is made by a thread of its own, and the lane waits for the one before it for a bounded time.
pub(super) fn bounded() -> bool {
    match bound_mode() {
        Bound::Never => false,
        Bound::Always => true,
        Bound::Auto => ESCALATED.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// How long the lane waits for the call of the present before to come back before it leaves this frame's present out
/// (`VICTORY_PRESENT_BOUND_S`, 3).
pub(super) fn bound_wait() -> std::time::Duration {
    static SECONDS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let seconds = *SECONDS.get_or_init(|| {
        std::env::var("VICTORY_PRESENT_BOUND_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(3)
    });
    std::time::Duration::from_secs(seconds.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An aside of its own for a test (the host's is one for the whole process).
    fn own() -> &'static Aside {
        Box::leak(Box::new(Aside::new()))
    }

    #[test]
    fn jobs_run_in_the_order_they_were_given_and_join_waits_for_the_last() {
        let aside = own();
        let log = Arc::new(Mutex::new(Vec::new()));
        for n in 0..50 {
            let log = log.clone();
            let ok = aside.run(
                "victory-present-test",
                Box::new(move || {
                    // (Longer for some, so that an order kept only by luck would show.)
                    if n % 7 == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    log.lock().unwrap().push(n);
                }),
            );
            assert!(ok.is_ok());
        }
        aside.join();
        assert_eq!(*log.lock().unwrap(), (0..50).collect::<Vec<_>>());
        assert_eq!(aside.take_stats()[0], 50);
    }

    #[test]
    fn a_job_given_waits_for_the_one_before_it() {
        let aside = own();
        let running = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        for _ in 0..20 {
            let (running, most) = (running.clone(), most.clone());
            aside
                .run(
                    "victory-present-test",
                    Box::new(move || {
                        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_micros(300));
                        running.fetch_sub(1, Ordering::SeqCst);
                    }),
                )
                .ok()
                .unwrap();
        }
        aside.join();
        assert_eq!(most.load(Ordering::SeqCst), 1, "never two at once");
        assert_eq!(running.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn join_with_nothing_given_returns_at_once_and_counts_no_wait() {
        let aside = own();
        aside.join();
        assert_eq!(aside.take_stats(), [0, 0, 0]);
        aside.run("victory-present-test", Box::new(|| {})).ok().unwrap();
        aside.join();
        aside.join();
        assert_eq!(aside.take_stats()[0], 1);
    }

    #[test]
    fn what_a_job_did_is_seen_by_the_caller_after_join() {
        let aside = own();
        let cell = Arc::new(AtomicUsize::new(0));
        let seen = cell.clone();
        aside
            .run(
                "victory-present-test",
                Box::new(move || {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    seen.store(42, Ordering::Release);
                }),
            )
            .ok()
            .unwrap();
        aside.join();
        assert_eq!(cell.load(Ordering::Acquire), 42);
        // And the time the caller stood here is counted.
        assert!(aside.take_stats()[1] >= 10_000);
    }

    #[test]
    fn a_job_that_panics_does_not_stop_the_ones_after_it() {
        let aside = own();
        aside.run("victory-present-test", Box::new(|| panic!("a present that went wrong"))).ok().unwrap();
        let done = Arc::new(AtomicUsize::new(0));
        let seen = done.clone();
        aside
            .run("victory-present-test", Box::new(move || seen.store(1, Ordering::SeqCst)))
            .ok()
            .unwrap();
        aside.join();
        assert_eq!(done.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_join_within_gives_up_on_a_call_that_does_not_come_back_and_takes_it_when_it_does() {
        let aside = own();
        let release = Arc::new(AtomicUsize::new(0));
        let hold = release.clone();
        aside
            .run(
                "victory-present-test",
                Box::new(move || {
                    // A Present that does not come back (until the test lets it).
                    while hold.load(Ordering::SeqCst) == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }),
            )
            .ok()
            .unwrap();
        let began = std::time::Instant::now();
        assert!(!aside.join_within(std::time::Duration::from_millis(120)));
        assert!(began.elapsed() >= std::time::Duration::from_millis(120));
        assert!(!aside.join_within(std::time::Duration::from_millis(10)));
        release.store(1, Ordering::SeqCst);
        assert!(aside.join_within(std::time::Duration::from_secs(5)));
        // And the next job is given at once.
        assert!(aside.run("victory-present-test", Box::new(|| {})).is_ok());
        assert!(aside.join_within(std::time::Duration::from_secs(5)));
        // Nothing given: idle at once.
        let idle = own();
        let began = std::time::Instant::now();
        assert!(idle.join_within(std::time::Duration::from_secs(5)));
        assert!(began.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn the_thread_switch_reads_two_bits_and_nothing_else() {
        assert_eq!([None, Some("0"), Some("1"), Some(" 2 "), Some("3"), Some("7"), Some("x")].map(thread_bits), [0, 0, 1, 2, 3, 3, 0]);
    }

    /// Every call ends before the next begins, and each begins after it was given, however the jobs are given (a few at a time
    /// from several threads, as the lane and a resize or a release of the presenter do, each waiting through `join`).
    #[test]
    fn calls_never_overlap_and_a_join_sees_every_call_given_before_it() {
        let aside = own();
        let running = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        for round in 0..20 {
            for _ in 0..3 {
                let (running, overlap, done) = (running.clone(), overlap.clone(), done.clone());
                aside
                    .run(
                        "victory-present-test",
                        Box::new(move || {
                            if running.fetch_add(1, Ordering::SeqCst) != 0 {
                                overlap.fetch_add(1, Ordering::SeqCst);
                            }
                            std::thread::sleep(std::time::Duration::from_micros(100));
                            running.fetch_sub(1, Ordering::SeqCst);
                            done.fetch_add(1, Ordering::SeqCst);
                        }),
                    )
                    .ok()
                    .unwrap();
            }
            aside.join();
            assert_eq!(done.load(Ordering::SeqCst), 3 * (round + 1), "a join returns when every call given before it is over");
        }
        assert_eq!(overlap.load(Ordering::SeqCst), 0);
        // The lag between a call being given and begun is counted (and the calls).
        let [calls, _, lag] = aside.take_stats();
        assert_eq!(calls, 60);
        assert!(lag < 60 * 5_000_000, "{lag}");
    }

    #[test]
    fn the_bound_switch_reads_zero_one_and_anything_else_as_auto() {
        assert_eq!(Bound::of(None), Bound::Auto);
        assert_eq!(Bound::of(Some("auto")), Bound::Auto);
        assert_eq!(Bound::of(Some(" 1 ")), Bound::Always);
        assert_eq!(Bound::of(Some("0")), Bound::Never);
    }

    #[test]
    fn a_wrapped_job_that_is_not_send_is_run_whole() {
        // A raw pointer stands for the swap chain: not Send, wrapped, called through the method.
        let value = Box::new(7usize);
        let at: *const usize = &*value;
        let out = Arc::new(AtomicUsize::new(0));
        let seen = out.clone();
        let later = Later(move || {
            // SAFETY: `value` outlives the job (joined below).
            seen.store(unsafe { *at }, Ordering::SeqCst);
        });
        let aside = own();
        aside.run("victory-present-test", Box::new(move || later.call())).ok().unwrap();
        aside.join();
        assert_eq!(out.load(Ordering::SeqCst), 7);
        drop(value);
    }
}

//! The steps of a list that call the host queue, made by the lane at its take when a thread of stage A did the rest of the entry
//! (`VICTORY_STAGE_A_TILES_AT_TAKE`, on unless `=0`; STAGE10).
//!
//! ## What the step is and why a thread of stage A could not do it
//!
//! A list that uploads a texture whose levels are given on demand (`crate::tiles`) carries two kinds of step that call the host
//! queue: `TilesGiven` (the upload's levels get tiles: `UpdateTileMappings`) and `TilesClaimed` (the levels a list's shaders write
//! get tiles). A call on a queue is ordered by the time it is made against the `ExecuteCommandLists` calls the lane makes for the
//! submissions before: made while the lane is still sending the submission before, the tiles of a level would be mapped under
//! lists that sample it (they read what the tiles' last owner left, not zeros). `relax::Class::Unproven` said so, and every entry
//! with such a step was refused by `victory-front` and by the window (`gave back: Host: tiles given to a texture (host queue)`,
//! S8-0), whatever else was in it.
//!
//! ## What is done now
//!
//! The step's closure is made in two parts (`HostList::defer_host_ordered`): what it *reads* (the levels the detile held, the
//! texture, the cap) is captured when the step runs, as before and where it ran before; the call on the queue and what is noted
//! after it is a [`Job`]. On the lane, and wherever nothing holds ([`hold`]), the step runs the job at once, which is what it did.
//! On a thread of stage A the job is held; the stage's result (`front::Front`) carries the jobs in the order the steps ran, and the
//! lane runs them at its take of the entry ([`run`], from `Host::submit`), before the entry's lists are sent: after every send
//! given for the entries before it (the queue accessor passes `sendq::barrier`, so even with the send thread on the call is
//! behind them), in the order of the line, as when the lane does the stage itself.
//!
//! What the jobs do not need of the thread: nothing the steps after them make is read by them (a list's tile steps come after the
//! texture's refresh in the list's order and read only what that refresh left, which the capture took), and what they note
//! (`Staging::waiting`, the descriptors made due again) is read by the title's next recording and the texture pass, which see
//! it a few milliseconds later than before at the most (the upload the lane sends is what they wait for).
//!
//! A held job whose entry is never taken is dropped with its [`Front`] (the list is reset without being submitted: the claim of
//! levels a `TilesClaimed` step stood for is given up by its own drop, as for a list reset unsent). An entry done again
//! (`Host::redo_stage`) holds new jobs and drops the old.

use super::*;

/// What a held step does when the lane takes the entry.
pub(crate) type Job = Box<dyn FnOnce() + Send + 'static>;

/// Whether the steps that call the host queue for tiles may be done by a thread of stage A, their calls left to the lane
/// (`VICTORY_STAGE_A_TILES_AT_TAKE`, on unless `=0`; live in the A/B).
pub(super) fn on() -> bool {
    crate::ab::live_value!("VICTORY_STAGE_A_TILES_AT_TAKE", bool, crate::ab::unless_zero)
}

thread_local! {
    /// The jobs this thread holds while it does the steps of an entry (none: it runs them as they come).
    static HELD: std::cell::RefCell<Option<Vec<Job>>> = const { std::cell::RefCell::new(None) };
}

/// What the closure of an ordered step calls with the part that calls the queue: held when this thread is doing the stage of an
/// entry for the lane ([`hold`]), run at once everywhere else.
pub(crate) fn run_or_hold(job: Job) {
    let now = HELD.with(|held| {
        let mut held = held.borrow_mut();
        let out = match held.as_mut() {
            Some(jobs) => {
                jobs.push(job);
                STATS[HELD_JOBS].fetch_add(1, Ordering::Relaxed);
                None
            }
            None => Some(job),
        };
        out
    });
    if let Some(job) = now {
        job();
    }
}

/// While it lives, the ordered steps this thread makes are held (a stage A of an entry for the lane, `Host::front_with`).
pub(super) struct Holding(());

/// Begins holding the ordered steps of this thread.
pub(super) fn hold() -> Holding {
    HELD.with(|held| *held.borrow_mut() = Some(Vec::new()));
    Holding(())
}

impl Holding {
    /// The jobs held, in the order the steps ran.
    pub(super) fn finish(self) -> Vec<Job> {
        HELD.with(|held| held.borrow_mut().take()).unwrap_or_default()
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        // (A stage that panics leaves nothing held on the thread.)
        HELD.with(|held| held.borrow_mut().take());
    }
}

/// The lane makes the held calls of an entry it takes, in order, before it sends the entry's lists.
pub(super) fn run(jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let n = jobs.len();
    for job in jobs {
        job();
    }
    STATS[RUN_JOBS].fetch_add(n as u64, Ordering::Relaxed);
    STATS[RUN_US].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Since the last frame line: calls held by threads of stage A, calls the lane made at its take, the microseconds that took.
static STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
const HELD_JOBS: usize = 0;
const RUN_JOBS: usize = 1;
const RUN_US: usize = 2;

/// For the frame-rate line.
pub(super) fn frame_line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64).collect();
    if s.iter().all(|&n| n == 0.0) {
        return;
    }
    tracing::info!(
        "stage A, the steps that call the host queue (VICTORY_STAGE_A_TILES_AT_TAKE={}), per frame: {:.2} calls held by a thread of stage A, {:.2} made by the lane at its take ({:.2} ms)",
        u8::from(on()),
        s[HELD_JOBS] / frames,
        s[RUN_JOBS] / frames,
        s[RUN_US] / 1000.0 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    fn job(log: &Arc<Mutex<Vec<usize>>>, n: usize) -> Job {
        let log = log.clone();
        Box::new(move || log.lock().unwrap().push(n))
    }

    /// Where nothing holds, a step runs its call at once; where a thread holds, the calls wait and come out in the order the steps
    /// ran, to be made by whoever takes them.
    #[test]
    fn a_call_runs_at_once_unless_the_thread_holds_it_and_comes_out_in_order() {
        let log = Arc::new(Mutex::new(Vec::new()));
        run_or_hold(job(&log, 1));
        assert_eq!(*log.lock().unwrap(), vec![1], "nothing holds: made at once");
        let holding = hold();
        run_or_hold(job(&log, 2));
        run_or_hold(job(&log, 3));
        run_or_hold(job(&log, 4));
        assert_eq!(*log.lock().unwrap(), vec![1], "held: not made");
        let jobs = holding.finish();
        assert_eq!(jobs.len(), 3);
        run(jobs);
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4], "made by the lane, in the order the steps ran");
        run_or_hold(job(&log, 5));
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4, 5], "after the hold ended it runs at once again");
    }

    /// What one thread holds is its own: another thread's steps run at once, and a hold that is dropped (a stage that panicked)
    /// leaves nothing behind.
    #[test]
    fn a_hold_is_the_threads_own_and_ends_with_it() {
        let ran = Arc::new(AtomicUsize::new(0));
        let holding = hold();
        let other = {
            let ran = ran.clone();
            std::thread::spawn(move || {
                run_or_hold(Box::new(move || {
                    ran.fetch_add(1, Ordering::SeqCst);
                }));
            })
        };
        other.join().unwrap();
        assert_eq!(ran.load(Ordering::SeqCst), 1, "another thread does not hold");
        drop(holding);
        let ran2 = ran.clone();
        run_or_hold(Box::new(move || {
            ran2.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(ran.load(Ordering::SeqCst), 2, "a dropped hold holds nothing");
    }

    /// The calls of an entry that was never taken are never made (the list is reset unsent).
    #[test]
    fn jobs_that_are_dropped_are_not_made() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let holding = hold();
        run_or_hold(job(&log, 1));
        let jobs = holding.finish();
        drop(jobs);
        assert!(log.lock().unwrap().is_empty());
    }
}

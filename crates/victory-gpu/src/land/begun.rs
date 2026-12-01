//! A batch of a pool of kept threads that is begun now and joined later (`VICTORY_CARD_BEFORE_PIPE`).
//!
//! [`Pool::each`] hands the numbers of a batch to the pool's threads and to the caller, and returns when every one has been
//! called: the caller is a worker until the end. `card_before` takes the bytes of a submission out of the copies' CPU
//! sides into upload memory that way (`send::take`), and then records the list that sends them: the lane stood at the
//! join for the time of the copying (3.5 ms a frame in the dayroom, 0.3 of it a wait: it did most of the copying itself)
//! and recorded the list after it. A begun batch lets the lane record while the pool copies, and join the end of the
//! copying after the recording: what the lane did of the copying itself is the rest that no thread has taken by then.
//!
//! It is its own pool (`victory-send`, [`begin_send`]): a batch of another caller (the relay's landing, the title's bytes
//! put in under flights' writes) would otherwise wait for this one's turn for the time of the recording, or this one for
//! theirs. A batch here is never held to a turn.

use super::*;

/// The threads of the pool of [`begin_send`], the caller of the join included (`VICTORY_CARD_BEFORE_THREADS`, 6: the width CB1-AB1 measured).
pub(crate) fn send_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_CARD_BEFORE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        asked.unwrap_or(6usize).clamp(1, 16)
    })
}

/// A batch begun by [`begin_send`] or [`Pool::begin`] and not joined yet. Joined by [`Begun::finish`], or by its drop
/// (which does not call the numbers nobody has taken: only a thread that is unwinding drops it unfinished).
#[must_use = "a begun batch is joined by `finish`"]
pub(crate) struct Begun {
    pool: &'static Pool,
    /// The batch's number in the pool; 0: none was made (one number, or a pool of one thread: `finish` calls them all).
    id: u64,
    work: Work,
    count: usize,
    done: bool,
}

/// What a joined batch cost the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Joined {
    /// Numbers the caller called itself at the join (what no other thread had taken).
    pub(crate) by_caller: usize,
    /// Nanoseconds the caller waited for threads still inside a number, after it ran out of numbers to call.
    pub(crate) waited_ns: u64,
}

/// [`Pool::begin`] on the threads kept for the sends of `card_before`.
///
/// # Safety
/// `f` must outlive the returned [`Begun`] (until `finish` returns or the value is dropped), and must not be moved:
/// the pool's threads call it through a pointer.
pub(crate) unsafe fn begin_send(count: usize, f: &(dyn Fn(usize) + Sync)) -> Begun {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    let pool: &'static Pool = POOL.get_or_init(|| Pool::new("victory-send", send_threads()));
    // SAFETY: the caller's.
    unsafe { pool.begin(count, f) }
}

impl Pool {
    /// The first half of [`Pool::each_with`] without a turn: the batch is at the pool and its threads are woken; the caller
    /// goes on.
    ///
    /// # Safety
    /// As [`begin_send`].
    unsafe fn begin(&'static self, count: usize, f: &(dyn Fn(usize) + Sync)) -> Begun {
        // SAFETY: the lifetime is left out only until `finish` (or the drop) returns, which is not before no helper is
        // inside `f` and none can enter; the caller keeps `f` alive until then.
        let work = Work(unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize) + Sync + '_),
                *const (dyn Fn(usize) + Sync + 'static),
            >(f)
        });
        if count < 2 || self.threads < 2 {
            return Begun {
                pool: self,
                id: 0,
                work,
                count,
                done: false,
            };
        }
        let id = {
            let mut state = self.state();
            state.made += 1;
            let id = state.made;
            state.batches.push(Batch {
                id,
                work,
                next: 0,
                count,
                running: 0,
                panicked: false,
            });
            id
        };
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        Begun {
            pool: self,
            id,
            work,
            count,
            done: false,
        }
    }
}

impl Begun {
    /// Calls the numbers no thread has taken, waits for the threads inside one, and returns what that cost.
    pub(crate) fn finish(mut self) -> Joined {
        self.join(true)
    }

    fn join(&mut self, run: bool) -> Joined {
        let mut joined = Joined::default();
        if std::mem::replace(&mut self.done, true) {
            return joined;
        }
        // SAFETY: the pointer is the caller's `f`, alive until this returns.
        let f = unsafe { &*self.work.0 };
        if self.id == 0 {
            if run {
                (0..self.count).for_each(f);
                joined.by_caller = self.count;
            }
            return joined;
        }
        let (pool, id) = (self.pool, self.id);
        let mut called = 0usize;
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            while run {
                let Some(i) = take_of(&mut pool.state(), id) else {
                    break;
                };
                f(i);
                called += 1;
            }
        }));
        joined.by_caller = called;
        let mut state = pool.state();
        // (After a panic here, or a drop that does not run them: nothing more is begun.)
        batch_of(&mut state, id).next = self.count;
        if batch_of(&mut state, id).running > 0 {
            let waiting = std::time::Instant::now();
            while batch_of(&mut state, id).running > 0 {
                state = pool.idle.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            joined.waited_ns = waiting.elapsed().as_nanos() as u64;
            crate::host::waits::joined(joined.waited_ns);
        }
        let at = state
            .batches
            .iter()
            .position(|b| b.id == id)
            .expect("the batch is kept until its caller is done");
        let panicked = state.batches.remove(at).panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of the sends panicked");
        joined
    }
}

impl Drop for Begun {
    fn drop(&mut self) {
        // A value dropped without its `finish` is a bug of the caller's: it is joined all the same (no pool thread may be
        // inside `f` when the caller lets go of it), the numbers called as `finish` would, unless this thread unwinds
        // (nothing more is begun then).
        if !self.done {
            self.join(!std::thread::panicking());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    /// Every number is called exactly once, whoever calls it, and none is called after `finish` returns.
    #[test]
    fn every_number_is_called_once_and_none_after_the_join() {
        for count in [0usize, 1, 2, 3, 7, 64, 500] {
            let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            let f = |i: usize| {
                hits[i].fetch_add(1, Ordering::SeqCst);
            };
            // SAFETY: `f` and `hits` live past the join.
            let begun = unsafe { begin_send(count, &f) };
            let joined = begun.finish();
            assert!(joined.by_caller <= count);
            assert!(
                hits.iter().all(|h| h.load(Ordering::SeqCst) == 1),
                "count {count}"
            );
            let after: Vec<usize> = hits.iter().map(|h| h.load(Ordering::SeqCst)).collect();
            std::thread::sleep(std::time::Duration::from_millis(2));
            assert_eq!(
                after,
                hits.iter()
                    .map(|h| h.load(Ordering::SeqCst))
                    .collect::<Vec<_>>(),
                "a number was called after the join"
            );
        }
    }

    /// `begin` returns before the work is done: the caller can do its own work while the pool does the batch, and the
    /// join comes after it (a number that waits for what the caller does between the two cannot be called by the caller
    /// before it has done it).
    #[test]
    fn the_caller_works_between_the_begin_and_the_join() {
        if send_threads() < 2 {
            return;
        }
        let go = AtomicBool::new(false);
        let ran = AtomicUsize::new(0);
        // Number 0 stands until the caller has done its part; 1.. are free. Only a pool thread can run number 0 before the
        // caller's part is done, and if none does (all busy), the caller's own `finish` runs it after: the flag is set.
        let f = |i: usize| {
            if i == 0 {
                let began = std::time::Instant::now();
                while !go.load(Ordering::SeqCst)
                    && began.elapsed() < std::time::Duration::from_secs(10)
                {
                    std::thread::yield_now();
                }
                assert!(
                    go.load(Ordering::SeqCst),
                    "number 0 was called before the caller's own work was done, by the caller"
                );
            }
            ran.fetch_add(1, Ordering::SeqCst);
        };
        // SAFETY: `f` and what it borrows live past the join.
        let begun = unsafe { begin_send(8, &f) };
        // (The caller's own work.)
        std::thread::sleep(std::time::Duration::from_millis(5));
        go.store(true, Ordering::SeqCst);
        begun.finish();
        assert_eq!(ran.load(Ordering::SeqCst), 8);
    }

    /// A begun batch that is dropped is joined all the same: nothing is left inside the closure when it goes.
    #[test]
    fn a_batch_dropped_without_its_join_is_joined() {
        let ran = AtomicUsize::new(0);
        {
            let f = |_: usize| {
                std::thread::sleep(std::time::Duration::from_millis(1));
                ran.fetch_add(1, Ordering::SeqCst);
            };
            // SAFETY: `f` lives past the drop.
            let _begun = unsafe { begin_send(16, &f) };
        }
        assert_eq!(ran.load(Ordering::SeqCst), 16);
    }

    /// The join is not another batch's turn: two batches of two callers are at the pool at once.
    #[test]
    fn two_callers_begin_batches_at_once() {
        let a = AtomicUsize::new(0);
        let b = AtomicUsize::new(0);
        let fa = |_: usize| {
            a.fetch_add(1, Ordering::SeqCst);
        };
        let fb = |_: usize| {
            b.fetch_add(1, Ordering::SeqCst);
        };
        // SAFETY: both live past the joins.
        let (x, y) = unsafe { (begin_send(40, &fa), begin_send(40, &fb)) };
        y.finish();
        x.finish();
        assert_eq!(
            (a.load(Ordering::SeqCst), b.load(Ordering::SeqCst)),
            (40, 40)
        );
    }
}

//! `VICTORY_BAKE_SHARDS=<n>` (off): the pass ahead of a decoration bake split in shards that the translators standing at
//! `BAKE_UPLOAD` take, one texture's work (the read of its memory, the staging, the detile, the host texture, the copy)
//! on the thread that runs its shard.
//!
//! Today (cut11 section 2, bake3 section 0.2) one translator holds `BAKE_UPLOAD` and runs ONE pass over every texture
//! that is due (`pass_ms`, 0.9 ms a MB, 700-5,000 textures, one thread) while three to seven others stand at the mutex
//! (`waited_for_the_lock_ms`, 14 % of the bake). With the switch the pass is cut in ROUNDS of about one chunk of bytes
//! (`VICTORY_BAKE_CHUNK`, which the switch needs); each round's slots are split in at most `n` SHARDS; the thread that holds
//! the lock posts the shards on a board and runs the ones nobody takes, and a translator that is waiting for the lock
//! takes the others (it helps the holder instead of standing still). Every shard records into a list of its own
//! ([`crate::bake_chunks::Chunker::take_shard_lists`]); the holder waits for the round, then seals the lists as chunks in
//! SHARD order and goes on to the next round while the thread that submits runs the last.
//!
//! What this keeps, and where it is checked:
//! - **Output**: all the slots of one texture are in one shard, in the order the pass had them (the key is the texture
//!   the slot's view makes, [`Item::key`]); textures do not read each other, so each texture is made from the same bytes
//!   in the same order as in the serial pass. A shard's thread-locals (`BAKING`, the texture room, the pick) are set
//!   on the thread that runs it ([`crate::draw`]'s shard job). Tests: `the_output_is_the_serial_output_for_one_to_eight_shards`.
//! - **Submission order**: [`split`] is a pure function of the keys and the weights; the lists are sealed in shard order
//!   (the order of the first slot of each shard's first texture is not what decides: the shard index is), whichever thread
//!   ran which shard, so the card sees the same order every time for the same `n`. Test: `the_order_of_the_shards_does_not_depend_on_the_threads`.
//! - **Publication**: a slot is published only after the fence of the chunk that holds its copy, never per texture and
//!   never by a helper (REVIEW67: the bake draw picks slots by index, so a ready flag per texture is unsafe). Shards only
//!   RECORD; the pass thread seals and publishes, with [`crate::bake_chunks::Tracker`] as before.
//! - **A shard that panics** is the panic of the pass: every other shard finishes first (nothing still runs on borrowed
//!   data), and [`run`] gives the first panic (lowest shard) back to the caller, which raises it. A helper thread
//!   survives it. Test: `a_shard_that_panics_is_the_callers_panic_after_the_others_ran`.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

/// The most shards a bake's pass is cut in.
pub(crate) const MAX_SHARDS: usize = 8;

/// The bytes of a round when the chunk size is not known (tests).
pub(crate) const ROUND_SLOTS: usize = 2048;

/// The shards that the text of `VICTORY_BAKE_SHARDS` asks for: 0 (off) for no text, `0` and a text that is not a number;
/// 4 for `on`; else the number, 1 to [`MAX_SHARDS`] (1 runs the sharded path with one shard: the serial pass through the
/// machinery, to compare).
pub(crate) fn shards_of(text: Option<&str>) -> usize {
    let Some(text) = text else {
        return 0;
    };
    let text = text.trim();
    if text.eq_ignore_ascii_case("on") {
        return 4;
    }
    text.parse::<usize>().map_or(0, |n| n.min(MAX_SHARDS))
}

/// [`shards_of`] the variable, read once.
pub(crate) fn shards() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| shards_of(std::env::var("VICTORY_BAKE_SHARDS").ok().as_deref()))
}

/// The threads of the pool that takes shards when no translator stands at the lock (`VICTORY_BAKE_SHARD_POOL=<n>`, 0:
/// none, the default; at most [`MAX_SHARDS`]), read once. At the cuts the translators that stand at `BAKE_UPLOAD` are few
/// (cut11: the lock waits are 14 % of the bake wall, so on average well under one translator waits while a bake runs),
/// so the shards would mostly be run by the holder alone; these threads sleep until a round is posted.
pub(crate) fn pool_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_BAKE_SHARD_POOL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(0, |n| n.min(MAX_SHARDS))
    })
}

/// Threads that take shards of posted rounds until [`Pool::stop`] (the real one is never stopped).
pub(crate) struct Pool {
    stop: Arc<std::sync::atomic::AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    /// `n` threads named `<name>-<i>`, asleep until a round is posted.
    pub(crate) fn start(n: usize, name: &str) -> Pool {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let threads = (0..n)
            .filter_map(|i| {
                let stop = stop.clone();
                std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || {
                        while !stop.load(Ordering::Acquire) {
                            if help_one() {
                                continue;
                            }
                            let board = BOARD.lock().unwrap_or_else(|e| e.into_inner());
                            let _ = WAKE.wait_timeout(board, Duration::from_millis(5));
                        }
                    })
                    .ok()
            })
            .collect();
        Pool { stop, threads }
    }

    /// Stops the threads and waits for them.
    #[cfg(test)]
    pub(crate) fn stop(self) {
        self.stop.store(true, Ordering::Release);
        WAKE.notify_all();
        for t in self.threads {
            let _ = t.join();
        }
    }
}

/// Starts the pool of `VICTORY_BAKE_SHARD_POOL` threads, once (nothing when it is 0).
pub(crate) fn ensure_pool() {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = pool_threads();
        (n > 0).then(|| Pool::start(n, "victory-bake-shard"))
    });
}

/// What the planner knows of one slot: the texture its view makes (slots with one key are cut in one shard) and the bytes
/// it will probably stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub(crate) key: u64,
    pub(crate) weight: u64,
}

/// Where the round that begins at `start` ends: after the slot that brings the weights to `bytes`, or after `max_slots`
/// slots; at least one slot. `items.len()` when the rest is less.
pub(crate) fn round_end(items: &[Item], start: usize, bytes: u64, max_slots: usize) -> usize {
    let mut sum = 0u64;
    let mut end = start;
    while end < items.len() && end - start < max_slots.max(1) {
        sum = sum.saturating_add(items[end].weight);
        end += 1;
        if sum >= bytes {
            break;
        }
    }
    end
}

/// Cuts `items` in at most `n` shards: the textures (groups of one key) in the order of their first slot, each to the shard
/// that has the least weight so far (the lowest index on a tie); a shard's slots are in the original order. Returns the
/// positions in `items` of each non-empty shard. A pure function: the same items give the same shards.
pub(crate) fn split(items: &[Item], n: usize) -> Vec<Vec<usize>> {
    let n = n.clamp(1, MAX_SHARDS);
    // The textures in the order of their first slot, and what each weighs (a weight of 0 counts as 1, so a run of empty
    // slots is spread).
    let mut order: Vec<u64> = Vec::new();
    let mut weight: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
    for item in items {
        match weight.entry(item.key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(item.weight.max(1));
                order.push(item.key);
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                *o.get_mut() = o.get().saturating_add(item.weight.max(1));
            }
        }
    }
    let mut load = vec![0u64; n];
    let mut shard_of: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for key in order {
        let to = (0..n).min_by_key(|&s| (load[s], s)).unwrap_or(0);
        load[to] = load[to].saturating_add(weight[&key]);
        shard_of.insert(key, to);
    }
    let mut shards: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (at, item) in items.iter().enumerate() {
        shards[shard_of[&item.key]].push(at);
    }
    shards.retain(|s| !s.is_empty());
    shards
}

/// What one job did and where.
pub(crate) struct Ran<R> {
    /// Its result, or the payload of its panic.
    pub(crate) result: std::thread::Result<R>,
    /// The name of the thread that ran it.
    pub(crate) by: String,
    /// The microseconds it took.
    pub(crate) us: u64,
    /// It ran on a thread that was not the caller's (a translator that was standing at the lock).
    pub(crate) helper: bool,
}

/// The jobs of one round on the board.
struct Round {
    jobs: Vec<Mutex<Option<Box<dyn FnOnce() + Send + 'static>>>>,
    /// The next job to take.
    next: AtomicUsize,
    /// Jobs that have not finished.
    left: AtomicUsize,
    done: Mutex<()>,
    cv: Condvar,
    /// The jobs that a thread has taken and not finished: the job's number and the thread's name (for the wait's voice).
    out: Mutex<Vec<(usize, String)>>,
}

impl Round {
    /// Takes the next job nobody has and runs it. False: there was none.
    fn run_next(&self) -> bool {
        if self.next.load(Ordering::Acquire) >= self.jobs.len() {
            return false;
        }
        let at = self.next.fetch_add(1, Ordering::AcqRel);
        let Some(job) = self.jobs.get(at) else {
            return false;
        };
        let job = job.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(job) = job {
            self.out
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((at, name_of(&std::thread::current())));
            // (The job catches its own panic and says it in its result.)
            job();
            self.out
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(job, _)| *job != at);
        }
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _held = self.done.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
        true
    }

    /// Waits until every job has finished.
    fn wait(&self) {
        let began = Instant::now();
        let mut said = Duration::ZERO;
        let mut held = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while self.left.load(Ordering::Acquire) != 0 {
            held = self
                .cv
                .wait_timeout(held, Duration::from_millis(20))
                .unwrap_or_else(|e| e.into_inner())
                .0;
            // A job a helper took cannot be taken back (it borrows the holder's stack), so the holder waits for it; after two
            // seconds it says, once a second, which jobs are out and which thread has each, so a stall has a name.
            let waited = began.elapsed();
            if waited >= Duration::from_secs(2) && waited >= said + Duration::from_secs(1) {
                said = waited;
                let out = self.out.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let untaken = self.jobs.len().saturating_sub(self.next.load(Ordering::Acquire).min(self.jobs.len()));
                tracing::warn!(
                    waited_ms = waited.as_millis() as u64,
                    jobs = self.jobs.len(),
                    jobs_left = self.left.load(Ordering::Acquire),
                    jobs_nobody_took = untaken,
                    jobs_out = out.iter().map(|(job, by)| format!("{job}:{by}")).collect::<Vec<_>>().join("/"),
                    "a bake round has waited for its shard jobs (VICTORY_BAKE_SHARDS / VICTORY_BAKE_FLUSH_PAR): a thread that took a job has not finished it"
                );
            }
        }
    }
}

/// The rounds that have jobs nobody took.
static BOARD: Mutex<Vec<Arc<Round>>> = Mutex::new(Vec::new());
/// Wakes the translators that stand at the lock when a round is posted.
static WAKE: Condvar = Condvar::new();

/// Over all bakes: shards taken by a thread that was waiting for the lock, the microseconds they ran, and the polls of
/// the waiters that found nothing to take.
static HELPED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// `[shards helped, microseconds helped, empty polls]` since the start.
pub(crate) fn helped_totals() -> [u64; 3] {
    [0, 1, 2].map(|i| HELPED[i].load(Ordering::Relaxed))
}

/// Takes one job of a posted round and runs it. False: the board has none.
pub(crate) fn help_one() -> bool {
    let round = {
        let board = BOARD.lock().unwrap_or_else(|e| e.into_inner());
        board
            .iter()
            .find(|r| r.next.load(Ordering::Acquire) < r.jobs.len())
            .cloned()
    };
    round.is_some_and(|round| round.run_next())
}

/// Locks `mutex`; while it is held by another thread, takes the jobs the holder has posted ([`run`]) instead of standing
/// still. Returns the guard and the microseconds this thread spent on jobs while it waited. With `help` false it is
/// `mutex.lock()` (a poisoned mutex is used as it is, as the bake's lock always was).
pub(crate) fn lock_helping<T>(mutex: &Mutex<T>, help: bool) -> (MutexGuard<'_, T>, u64) {
    if !help {
        return (mutex.lock().unwrap_or_else(|e| e.into_inner()), 0);
    }
    let mut helped = 0u64;
    loop {
        match mutex.try_lock() {
            Ok(guard) => return (guard, helped),
            Err(TryLockError::Poisoned(e)) => return (e.into_inner(), helped),
            Err(TryLockError::WouldBlock) => {}
        }
        let began = Instant::now();
        if help_one() {
            let us = began.elapsed().as_micros() as u64;
            helped += us;
            HELPED[0].fetch_add(1, Ordering::Relaxed);
            HELPED[1].fetch_add(us, Ordering::Relaxed);
            continue;
        }
        HELPED[2].fetch_add(1, Ordering::Relaxed);
        // Nothing posted: sleep until a round is, or a little while (the lock may be free then).
        let board = BOARD.lock().unwrap_or_else(|e| e.into_inner());
        let _ = WAKE.wait_timeout(board, Duration::from_micros(300));
    }
}

fn name_of(thread: &std::thread::Thread) -> String {
    thread
        .name()
        .map_or_else(|| format!("{:?}", thread.id()), str::to_owned)
}

/// Erases the lifetime of a job. (The caller must not return before the job has run: [`run`] waits for every job.)
///
/// # Safety
/// The job and everything it borrows must be alive until it has run or been dropped.
unsafe fn extend<'a>(job: Box<dyn FnOnce() + Send + 'a>) -> Box<dyn FnOnce() + Send + 'static> {
    // SAFETY: only the lifetime of the trait object changes; `run` upholds the contract.
    unsafe {
        std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Box<dyn FnOnce() + Send + 'static>>(
            job,
        )
    }
}

/// Runs `jobs` (the shards of a round): posts them on the board, runs the ones nobody takes on this thread, and returns
/// when every job has finished, with each job's result in the order of the jobs. A job that panics does not stop the
/// others and does not kill the thread that ran it: its payload is in its [`Ran`].
pub(crate) fn run<'a, R, F>(jobs: Vec<F>) -> Vec<Ran<R>>
where
    R: Send + 'a,
    F: FnOnce() -> R + Send + 'a,
{
    let n = jobs.len();
    if n == 0 {
        return Vec::new();
    }
    let owner = std::thread::current().id();
    let results: Vec<Mutex<Option<Ran<R>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let mut erased = Vec::with_capacity(n);
    for (i, job) in jobs.into_iter().enumerate() {
        let slot = &results[i];
        let wrapped = Box::new(move || {
            let began = Instant::now();
            let result = catch_unwind(AssertUnwindSafe(job));
            let me = std::thread::current();
            let ran = Ran {
                result,
                by: name_of(&me),
                us: began.elapsed().as_micros() as u64,
                helper: me.id() != owner,
            };
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(ran);
        });
        // SAFETY: `results` and everything the job borrows outlive this function's wait below, which returns only when
        // every job has run (a job that was never taken is run by this thread).
        erased.push(Mutex::new(Some(unsafe { extend(wrapped) })));
    }
    let round = Arc::new(Round {
        jobs: erased,
        next: AtomicUsize::new(0),
        left: AtomicUsize::new(n),
        done: Mutex::new(()),
        cv: Condvar::new(),
        out: Mutex::new(Vec::new()),
    });
    if n > 1 {
        ensure_pool();
        BOARD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(round.clone());
        WAKE.notify_all();
    }
    // This thread takes what nobody else does, then waits for the jobs that others took.
    while round.run_next() {}
    round.wait();
    if n > 1 {
        BOARD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|r| !Arc::ptr_eq(r, &round));
    }
    results
        .into_iter()
        .map(|slot| {
            let ran = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            ran.expect("a job of a round has a result when the round is over")
        })
        .collect()
}

/// What a bake's rounds did, for its line.
#[derive(Default, Debug)]
pub(crate) struct Stats {
    pub(crate) rounds: u32,
    pub(crate) shards: u32,
    pub(crate) slots: u64,
    pub(crate) bytes: u64,
    /// The pass thread's time in the rounds (planning, the shards it ran or waited for, sealing).
    pub(crate) wall_us: u64,
    /// The shards' own times, summed over every thread.
    pub(crate) sum_us: u64,
    /// The longest shard of each round, summed: the least the rounds could take with a thread for each shard.
    pub(crate) longest_us: u64,
    /// Shards that a thread waiting for the lock took, and their microseconds.
    pub(crate) helped: u32,
    pub(crate) helped_us: u64,
    /// By thread name: shards taken and microseconds run.
    pub(crate) by: BTreeMap<String, (u32, u64)>,
    /// The planning (the views' lookups, the split) and the sealing, in microseconds.
    pub(crate) plan_us: u64,
    pub(crate) seal_us: u64,
}

impl Stats {
    /// One round: its wall time on the pass thread and what each shard did.
    pub(crate) fn add<R>(&mut self, wall_us: u64, ran: &[Ran<R>]) {
        self.rounds += 1;
        self.wall_us += wall_us;
        self.shards += ran.len() as u32;
        self.longest_us += ran.iter().map(|r| r.us).max().unwrap_or(0);
        for r in ran {
            self.sum_us += r.us;
            if r.helper {
                self.helped += 1;
                self.helped_us += r.us;
            }
            let by = self.by.entry(r.by.clone()).or_default();
            by.0 += 1;
            by.1 += r.us;
        }
    }

    /// `name:shards:ms` of every thread that took one, `/`-joined (the first eight).
    pub(crate) fn by_text(&self) -> String {
        self.by
            .iter()
            .take(8)
            .map(|(name, (n, us))| format!("{name}:{n}:{:.0}", *us as f64 / 1e3))
            .collect::<Vec<_>>()
            .join("/")
    }

    /// The thread time the rounds overlapped: what the shards took summed, less what the pass thread waited.
    pub(crate) fn saved_us(&self) -> u64 {
        self.sum_us.saturating_sub(self.wall_us)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (no dependency).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn items_of(rng: &mut Rng, count: usize, textures: u64) -> Vec<Item> {
        (0..count)
            .map(|_| Item {
                key: rng.below(textures),
                weight: rng.below(5000),
            })
            .collect()
    }

    #[test]
    fn the_switch_reads_its_text() {
        assert_eq!(shards_of(None), 0);
        assert_eq!(shards_of(Some("")), 0);
        assert_eq!(shards_of(Some("0")), 0);
        assert_eq!(shards_of(Some("x")), 0);
        assert_eq!(shards_of(Some("1")), 1);
        assert_eq!(shards_of(Some(" 3 ")), 3);
        assert_eq!(shards_of(Some("on")), 4);
        assert_eq!(shards_of(Some("ON")), 4);
        assert_eq!(shards_of(Some("64")), MAX_SHARDS);
    }

    #[test]
    fn a_round_ends_at_the_bytes_or_the_count_and_the_rounds_cover_every_slot_once() {
        let mut rng = Rng(7);
        for episode in 0..300 {
            let (count, textures) = (1 + rng.below(400) as usize, 1 + rng.below(60));
            let items = items_of(&mut rng, count, textures);
            let bytes = 1 + rng.below(200_000);
            let max = 1 + rng.below(50) as usize;
            let mut at = 0;
            let mut covered = Vec::new();
            while at < items.len() {
                let end = round_end(&items, at, bytes, max);
                assert!(end > at, "episode {episode}: a round of no slot");
                assert!(end - at <= max);
                // A round stops at the line: without its last slot it was below it (or it is one slot).
                let before: u64 = items[at..end - 1].iter().map(|i| i.weight).sum();
                assert!(end - at == 1 || end - at == max || before < bytes || end == items.len());
                covered.extend(at..end);
                at = end;
            }
            assert_eq!(covered, (0..items.len()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_texture_is_in_one_shard_and_its_slots_keep_their_order_and_the_split_is_a_pure_function() {
        let mut rng = Rng(11);
        for episode in 0..300 {
            let (count, textures) = (rng.below(300) as usize, 1 + rng.below(80));
            let items = items_of(&mut rng, count, textures);
            for n in 1..=8 {
                let shards = split(&items, n);
                assert!(shards.len() <= n);
                assert_eq!(
                    shards,
                    split(&items, n),
                    "episode {episode}: the same items, other shards"
                );
                let mut seen = vec![false; items.len()];
                let mut owner: std::collections::HashMap<u64, usize> = Default::default();
                for (s, shard) in shards.iter().enumerate() {
                    assert!(!shard.is_empty());
                    assert!(
                        shard.windows(2).all(|w| w[0] < w[1]),
                        "a shard's slots are in the pass's order"
                    );
                    for &at in shard {
                        assert!(
                            !std::mem::replace(&mut seen[at], true),
                            "a slot in two shards"
                        );
                        let key = items[at].key;
                        assert_eq!(
                            *owner.entry(key).or_insert(s),
                            s,
                            "a texture cut in two shards"
                        );
                    }
                }
                assert!(seen.iter().all(|s| *s), "a slot in no shard");
            }
        }
    }

    #[test]
    fn the_shards_are_about_as_heavy_as_each_other_when_there_are_many_textures() {
        let mut rng = Rng(5);
        let items: Vec<Item> = (0..2000)
            .map(|i| Item {
                key: i,
                weight: 1 + rng.below(100_000),
            })
            .collect();
        let total: u64 = items.iter().map(|i| i.weight).sum();
        let shards = split(&items, 4);
        assert_eq!(shards.len(), 4);
        for shard in &shards {
            let load: u64 = shard.iter().map(|&at| items[at].weight).sum();
            assert!(
                load > total / 4 * 9 / 10 && load < total / 4 * 11 / 10,
                "{load} of {total}"
            );
        }
    }

    /// The "make" of the synthetic textures: a deterministic transform of the texture's number and the slot's, standing
    /// for read + detile + decode, that costs a little and differs a little in time by slot.
    fn make(texture: u64, slot: usize) -> Vec<u8> {
        let mut x = texture.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (slot as u64);
        (0..64)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    /// What a pass makes of `items`: for every slot, its bytes. The serial way.
    fn serial(items: &[Item]) -> Vec<Vec<u8>> {
        items
            .iter()
            .enumerate()
            .map(|(slot, item)| make(item.key, slot))
            .collect()
    }

    /// The sharded way: rounds, shards, `run`; each shard's output is a list of (slot, bytes) that the caller seals in
    /// shard order. Returns the slot -> bytes table and the submission order (the slots in the order they were sealed).
    fn sharded(
        items: &[Item],
        n: usize,
        round_bytes: u64,
        jitter: u64,
    ) -> (Vec<Vec<u8>>, Vec<usize>) {
        let mut out = vec![Vec::new(); items.len()];
        let mut order = Vec::new();
        let mut at = 0;
        let mut seed = jitter;
        while at < items.len() {
            let end = round_end(items, at, round_bytes, ROUND_SLOTS);
            let shards = split(&items[at..end], n);
            let mut naps = Vec::new();
            for _ in &shards {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                naps.push(if jitter > 0 { (seed >> 33) % 3 } else { 0 });
            }
            let jobs: Vec<_> = shards
                .iter()
                .zip(naps)
                .map(|(shard, nap)| {
                    move || {
                        std::thread::sleep(Duration::from_millis(nap));
                        shard
                            .iter()
                            .map(|&pos| (at + pos, make(items[at + pos].key, at + pos)))
                            .collect::<Vec<_>>()
                    }
                })
                .collect();
            for ran in run(jobs) {
                for (slot, bytes) in ran.result.expect("a shard") {
                    order.push(slot);
                    out[slot] = bytes;
                }
            }
            at = end;
        }
        (out, order)
    }

    #[test]
    fn the_output_is_the_serial_output_for_one_to_eight_shards() {
        let mut rng = Rng(99);
        for episode in 0..40 {
            let (count, textures) = (1 + rng.below(300) as usize, 1 + rng.below(40));
            let items = items_of(&mut rng, count, textures);
            let want = serial(&items);
            for n in 1..=8 {
                let bytes = 1 + rng.below(400_000);
                let (got, order) = sharded(&items, n, bytes, 1 + episode);
                assert_eq!(got, want, "episode {episode}, {n} shards: other bytes");
                // Every slot was sealed once.
                let mut sorted = order.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..items.len()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn the_order_of_the_shards_does_not_depend_on_the_threads() {
        let mut rng = Rng(3);
        let items = items_of(&mut rng, 250, 30);
        for n in 1..=8 {
            let (_, first) = sharded(&items, n, 300_000, 0);
            for jitter in 1..6 {
                let (_, again) = sharded(&items, n, 300_000, jitter);
                assert_eq!(
                    again, first,
                    "{n} shards: the submission order moved with the timing of the threads"
                );
            }
        }
    }

    #[test]
    fn a_waiter_at_the_lock_takes_shards_and_the_output_is_the_same() {
        let lock = Arc::new(Mutex::new(()));
        let held = lock.lock().unwrap();
        let taken = Arc::new(AtomicUsize::new(0));
        let helpers: Vec<_> = (0..3)
            .map(|i| {
                let (lock, taken) = (lock.clone(), taken.clone());
                std::thread::Builder::new()
                    .name(format!("waiter-{i}"))
                    .spawn(move || {
                        let (guard, helped_us) = lock_helping(&lock, true);
                        if helped_us > 0 {
                            taken.fetch_add(1, Ordering::SeqCst);
                        }
                        drop(guard);
                    })
                    .unwrap()
            })
            .collect();
        let mut rng = Rng(21);
        let items = items_of(&mut rng, 200, 25);
        let want = serial(&items);
        let mut stats = Stats::default();
        let mut got = vec![Vec::new(); items.len()];
        let mut at = 0;
        while at < items.len() {
            let end = round_end(&items, at, 200_000, ROUND_SLOTS);
            let shards = split(&items[at..end], 4);
            let jobs: Vec<_> = shards
                .iter()
                .map(|shard| {
                    let items = &items;
                    move || {
                        std::thread::sleep(Duration::from_millis(4));
                        shard
                            .iter()
                            .map(|&p| (at + p, make(items[at + p].key, at + p)))
                            .collect::<Vec<_>>()
                    }
                })
                .collect();
            let began = Instant::now();
            let ran = run(jobs);
            stats.add(began.elapsed().as_micros() as u64, &ran);
            for r in ran {
                for (slot, bytes) in r.result.unwrap() {
                    got[slot] = bytes;
                }
            }
            at = end;
        }
        drop(held);
        for h in helpers {
            h.join().unwrap();
        }
        assert_eq!(got, want);
        assert!(stats.helped > 0, "no waiter took a shard: {stats:?}");
        assert!(
            stats.by.keys().any(|name| name.starts_with("waiter-")),
            "{stats:?}"
        );
        assert!(stats.sum_us >= stats.helped_us);
        assert!(taken.load(Ordering::SeqCst) > 0);
        // The shards ran side by side: the thread time is more than the wall time of the rounds.
        assert!(stats.saved_us() > 0, "{stats:?}");
        assert!(!stats.by_text().is_empty());
    }

    #[test]
    fn the_threads_of_the_pool_take_shards_when_nobody_waits_at_the_lock() {
        let pool = Pool::start(3, "test-shard-pool");
        let mut rng = Rng(77);
        let (count, textures) = (150usize, 20u64);
        let items = items_of(&mut rng, count, textures);
        let want = serial(&items);
        let mut stats = Stats::default();
        let mut got = vec![Vec::new(); items.len()];
        let mut at = 0;
        while at < items.len() {
            let end = round_end(&items, at, 150_000, ROUND_SLOTS);
            let shards = split(&items[at..end], 4);
            let jobs: Vec<_> = shards
                .iter()
                .map(|shard| {
                    let items = &items;
                    move || {
                        std::thread::sleep(Duration::from_millis(4));
                        shard
                            .iter()
                            .map(|&p| (at + p, make(items[at + p].key, at + p)))
                            .collect::<Vec<_>>()
                    }
                })
                .collect();
            let began = Instant::now();
            let ran = run(jobs);
            stats.add(began.elapsed().as_micros() as u64, &ran);
            for r in ran {
                for (slot, bytes) in r.result.unwrap() {
                    got[slot] = bytes;
                }
            }
            at = end;
        }
        pool.stop();
        assert_eq!(got, want);
        assert!(stats.helped > 0, "{stats:?}");
        assert!(
            stats
                .by
                .keys()
                .any(|name| name.starts_with("test-shard-pool-")),
            "{stats:?}"
        );
    }

    #[test]
    fn lock_helping_without_help_is_a_plain_lock_and_a_poisoned_lock_is_used_as_it_is() {
        let lock = Arc::new(Mutex::new(5u32));
        {
            let (guard, helped) = lock_helping(&lock, false);
            assert_eq!((*guard, helped), (5, 0));
        }
        let poisoned = lock.clone();
        let _ = std::thread::spawn(move || {
            let _g = poisoned.lock().unwrap();
            panic!("a bake that panicked under the lock");
        })
        .join();
        assert!(lock.lock().is_err());
        let (guard, _) = lock_helping(&lock, true);
        assert_eq!(*guard, 5);
        drop(guard);
        let (guard, _) = lock_helping(&lock, false);
        assert_eq!(*guard, 5);
    }

    #[test]
    fn a_shard_that_panics_is_the_callers_panic_after_the_others_ran() {
        let lock = Arc::new(Mutex::new(()));
        let held = lock.lock().unwrap();
        let helper = {
            let lock = lock.clone();
            std::thread::Builder::new()
                .name("survivor".into())
                .spawn(move || {
                    let (guard, _) = lock_helping(&lock, true);
                    drop(guard);
                    // It is alive after a panicking shard ran on it: it takes the next round too.
                    let (guard, _) = lock_helping(&lock, true);
                    drop(guard);
                })
                .unwrap()
        };
        let ran_others = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<Box<dyn FnOnce() -> u32 + Send>> = (0..6u32)
            .map(|i| {
                let ran_others = ran_others.clone();
                Box::new(move || {
                    std::thread::sleep(Duration::from_millis(5));
                    if i == 2 {
                        panic!("shard {i} fails");
                    }
                    ran_others.fetch_add(1, Ordering::SeqCst);
                    i
                }) as Box<dyn FnOnce() -> u32 + Send>
            })
            .collect();
        let ran = run(jobs);
        assert_eq!(ran.len(), 6);
        // Every other shard finished before `run` returned (nothing runs on borrowed data afterwards).
        assert_eq!(ran_others.load(Ordering::SeqCst), 5);
        let mut first_panic = None;
        for (i, r) in ran.iter().enumerate() {
            match &r.result {
                Ok(v) => assert_eq!(*v as usize, i),
                Err(payload) => {
                    first_panic.get_or_insert((i, payload.downcast_ref::<String>().cloned()));
                }
            }
        }
        // The caller raises the lowest shard's panic.
        assert_eq!(first_panic, Some((2, Some("shard 2 fails".to_string()))));
        // A second round afterwards still works, with the helper that may have run the panicking shard.
        let again = run((0..4u32)
            .map(|i| Box::new(move || i * 2) as Box<dyn FnOnce() -> u32 + Send>)
            .collect());
        assert_eq!(
            again
                .iter()
                .map(|r| *r.result.as_ref().unwrap())
                .collect::<Vec<_>>(),
            vec![0, 2, 4, 6]
        );
        drop(held);
        helper
            .join()
            .expect("the waiter survived the panicking shard");
    }

    #[test]
    fn jobs_may_borrow_the_callers_data_and_a_single_job_runs_on_the_caller() {
        let data = vec![1u64, 2, 3];
        let ran = run(vec![|| data.iter().sum::<u64>()]);
        assert_eq!(ran.len(), 1);
        assert!(!ran[0].helper);
        assert_eq!(*ran[0].result.as_ref().unwrap(), 6);
        assert!(run(Vec::<fn() -> u8>::new()).is_empty());
    }

    #[test]
    fn the_stats_add_up() {
        let mk = |by: &str, us: u64, helper: bool| Ran {
            result: Ok(()),
            by: by.to_string(),
            us,
            helper,
        };
        let mut s = Stats::default();
        s.add(
            100,
            &[mk("a", 90, false), mk("b", 80, true), mk("b", 10, true)],
        );
        s.add(50, &[mk("a", 45, false)]);
        assert_eq!((s.rounds, s.shards), (2, 4));
        assert_eq!(s.sum_us, 225);
        assert_eq!(s.longest_us, 135);
        assert_eq!((s.helped, s.helped_us), (2, 90));
        assert_eq!(s.saved_us(), 75);
        assert_eq!(s.by["b"], (2, 90));
        assert_eq!(s.by_text(), "a:2:0/b:2:0");
    }
}

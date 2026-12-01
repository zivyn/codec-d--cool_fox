//! What shaders wrote goes into title memory on a few threads
//! (`VICTORY_LAND`, on by default; `=0` merges piece by piece on the thread
//! that lands flights, as before).
//!
//! The relay's thread (`crate::host::relay`) was 58-60 ms of a 104 ms frame
//! landing (run record-1): some 1,500 pieces of 64 KiB, 98 MB, fetched from
//! copies in the card's memory, and each of them searched from both ends,
//! cleared room for, read from title memory, copied, merged and compared
//! again while it was put, one after the other; a lock and a protection
//! call to open the guard of each, and the kernel's fault on the first
//! write to each 4 KiB page of memory just made writable again.
//!
//! Here a piece is merged in one pass ([`crate::safecopy::merge`]): what
//! the card holds is compared with what it held 32 bytes at a time, title
//! memory is read only where they differ, just before the dwords that
//! change are stored. The pieces of a landing are cut into jobs for a few
//! threads kept for it ([`Pool`]).
//!
//! What stays in order: pieces in the same 64 KiB of title memory are in
//! one job, in the order they were given (two copies may hold the same
//! title memory); a landing's copies in the card's memory come before its
//! other copies; a landing is done, whole, before the title is told
//! anything and before the next one starts (`Host::relay_land`).
//!
//! With `VICTORY_LAND_BESIDE` (on by default) title memory that is a view of
//! the title's physical pages is written through a view of our own of the
//! same pages ([`crate::inplace::beside`]). The guards (`crate::watch`) are
//! read-only title views: they stay as they are, no protection changes, and
//! [`crate::watch::landed_beside`] notes the blocks written afterwards, so
//! that the next refresh takes them as before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// The unit pieces are cut in (of title memory), and the guards' blocks.
pub(crate) const BLOCK: usize = 64 << 10;
/// The unit title memory is there or not in.
const PAGE: usize = 4096;
/// About this many bytes to a job.
const JOB: usize = 256 << 10;

/// See the file.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LAND").is_none_or(|v| v != "0") && crate::safecopy::on() && crate::shadow::exact_back()
    })
}

thread_local! {
    /// Whether the landing this thread is at is one the title waits behind
    /// ([`tail`]).
    static TAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The thread is landing the last flights of a burst: nothing is behind them
/// and the title is to be told something when they are in (what the relay
/// finds when the card has run the frame's last flight and the title's next
/// frame waits for it). Until the guard is dropped [`each`] puts its work on
/// more threads, if `VICTORY_LAND_TAIL_THREADS` asks for them.
pub(crate) struct TailGuard(bool);

/// Whether the thread is at a landing the title waits behind.
pub(crate) fn in_tail() -> bool {
    TAIL.get()
}

pub(crate) fn tail(on: bool) -> TailGuard {
    TailGuard(TAIL.replace(on))
}

impl Drop for TailGuard {
    fn drop(&mut self) {
        TAIL.set(self.0);
    }
}

/// How many threads land a landing the title waits behind, the relay's own
/// counted (`VICTORY_LAND_TAIL_THREADS`; 0, the default: the same as any
/// landing). Those beyond [`threads`] sleep until such a landing comes: at that
/// moment the title's threads wait for the landing and the cores are idle.
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_LAND_TAIL_THREADS=6`: a batch decides for itself where it
/// goes; the wide pool is made with the threads of the phase that first needs it, which is the one that names them.)
fn tail_threads() -> usize {
    crate::ab::live_value!("VICTORY_LAND_TAIL_THREADS", usize, tail_of)
}

/// The threads of [`tail_threads`] as the text of the variable says (none: 0, at most 16).
fn tail_of(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse().ok()).unwrap_or(0usize).min(16)
}

/// Whether a batch of `count` jobs goes to the wide pool: it is the title's
/// tail, there are threads to add, and the batch is big enough for them (a
/// small one is done before they are awake).
fn goes_wide(tail: bool, tail_threads: usize, threads: usize, count: usize) -> bool {
    tail && tail_threads > threads && count >= 2 * tail_threads
}

/// How many threads land, the relay's own counted (`VICTORY_LAND_THREADS`).
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_LAND_THREADS").ok().and_then(|v| v.trim().parse().ok());
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 4).clamp(1, 4)).clamp(1, 16)
    })
}

/// Whether views of the title's pages are written through one of ours.
fn beside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

/// Whether what a piece puts into write-watched memory the title's CPU
/// cannot write (a default heap) is taken off the watch again
/// (`VICTORY_LAND_UNWATCH`, on by default since integ41d; `=0` turns it off).
///
/// A piece put through the title's own address sets the kernel's dirty bits
/// of the pages it writes, and the next asking about them tells them
/// written: the refresh then reads each from title memory and compares it
/// with the copy that was just given the same bytes (the echo: 59 MB of the
/// 82 MB a frame the refreshes took in the cell of integ9). Where the 64 KiB
/// block had no dirty bit before the piece (a title write that was not asked
/// about yet would be lost with them), the pages the piece wrote are reset
/// after it, and told to the journal as a landing is beside the guards
/// ([`Notes::flush`]): the copies of the same memory take them again, the
/// copy landed through knows it holds them ([`crate::shadow::Shadow::landed`]),
/// and a write of the title's after the reset sets its bit again.
///
/// What makes it safe to tell the copy it holds the pages (the refresh then takes nothing of them): the bits were clean
/// before the piece, the reset is made inside the journal's hold ([`crate::watch::landed_beside_resetting`]), and the
/// copy's CPU side is compared with title memory, page by page, after the reset ([`Notes::flush`]): a write of the title's
/// before the reset is in the bytes compared and the copy is not told it holds the page, one after it sets the bit again.
/// Live in the A/B (`VICTORY_AB=10,VICTORY_LAND_UNWATCH`: the A phase is off).
pub(crate) fn unwatch_on() -> bool {
    crate::ab::live_flag_on!("VICTORY_LAND_UNWATCH")
}

/// Since the last frame-rate line, in bytes of 4 KiB pages: landed into clean write-watched blocks and then found equal
/// to the copy's CPU side (the copy is told it holds them: the refresh does not read them), and found different (a
/// write of the title's before the reset: left to the refresh).
pub(crate) static OWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the pages a landing put beside the guards are taken into the other copies over them by the thread that
/// landed them, while they are in the cache (`VICTORY_LAND_PATCH`: 0 off, the default; 1 on; 2 only counted:
/// everything is looked at and nothing is taken or stamped). Live in the A/B. See [`crate::shadow::patch`].
pub(crate) fn patch_mode() -> u8 {
    fn of(text: Option<&str>) -> u8 {
        match text.map(str::trim) {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    }
    crate::ab::live_value!("VICTORY_LAND_PATCH", u8, of)
}

/// Whether pieces an earlier fetch holds as they are now are left out
/// ([`Had`]; `VICTORY_LAND_SKIP=1`, off by default: counted either way).
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_SKIP").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line; microseconds first.
pub(crate) mod stat {
    /// Which pieces to fetch; their list recorded and sent.
    pub(crate) const GATHER: usize = 0;
    /// Looking for what shaders wrote to copies in the PC's memory, the part
    /// done while the fetch was on its way.
    pub(crate) const SCAN_BESIDE: usize = 1;
    /// The same, with nothing else to wait for.
    pub(crate) const SCAN: usize = 2;
    /// Merging what was fetched: until the last job is done, and the jobs'
    /// time on all threads.
    pub(crate) const CARD: usize = 3;
    pub(crate) const CARD_ALL: usize = 4;
    /// Merging what the scan found.
    pub(crate) const BACK: usize = 5;
    pub(crate) const BACK_ALL: usize = 6;
    /// In the jobs: waiting for the lock against the title's bytes going in.
    pub(crate) const LOCK: usize = 7;
    /// In the jobs: guards opened before a write, or noted after one.
    pub(crate) const NOTES: usize = 8;
    /// The flights' ranges done with; reading back, resets; what the title
    /// is told; the rest (the line's account).
    pub(crate) const DONE: usize = 9;
    pub(crate) const READ_BACKS: usize = 10;
    pub(crate) const TOLD: usize = 11;
    pub(crate) const REST: usize = 12;
    /// Counts: pieces merged, those with a new byte, their 4 KiB pages,
    /// those with a new byte, blocks of 32 bytes with a new byte, dwords put.
    pub(crate) const PIECES: usize = 13;
    pub(crate) const NEW_PIECES: usize = 14;
    pub(crate) const PAGES: usize = 15;
    pub(crate) const NEW_PAGES: usize = 16;
    pub(crate) const NEW_BLOCKS: usize = 17;
    pub(crate) const DWORDS: usize = 18;
    /// Pieces put through a view of ours, through the title's; pages where
    /// title memory was not there.
    pub(crate) const BESIDE: usize = 19;
    pub(crate) const DIRECT: usize = 20;
    pub(crate) const MISSING: usize = 21;
    /// Bytes asked for twice in a landing (fetched once); pieces and bytes
    /// an earlier fetch held already.
    pub(crate) const TWICE: usize = 22;
    pub(crate) const HAD: usize = 23;
    pub(crate) const HAD_BYTES: usize = 24;
    /// Jobs.
    pub(crate) const JOBS: usize = 25;
    /// Pieces and bytes of copies left out ([`super::quiet`]).
    pub(crate) const QUIET_PIECES: usize = 26;
    pub(crate) const QUIET_BYTES: usize = 27;
    /// Direct pieces ([`unwatch_on`]): put where the kernel's write watch was
    /// clean and reset after; where it was not clean (the title wrote, or
    /// the memory is not write-watched).
    pub(crate) const UNWATCHED: usize = 28;
    pub(crate) const UNWATCH_DIRTY: usize = 29;
    pub(crate) const UNWATCH_NOT_WATCHED: usize = 30;
    /// Landings with nothing behind them that hold a signal for the title
    /// ([`tail`]): how many, their microseconds, those of their copies in the
    /// card's memory and in the PC's, and the batches that went to the wide
    /// pool.
    pub(crate) const TAIL_N: usize = 31;
    pub(crate) const TAIL_US: usize = 32;
    pub(crate) const TAIL_CARD_US: usize = 33;
    pub(crate) const TAIL_PC_US: usize = 34;
    pub(crate) const TAIL_WIDE: usize = 35;
    /// Of the bytes the tail's landings fetch: those in copies the title was
    /// seen to read (a read of an owed unit, or the probe's), those in copies
    /// it was not, and the microseconds of the merge those took (the merge's
    /// time shared by bytes).
    pub(crate) const TAIL_READ_BYTES: usize = 36;
    pub(crate) const TAIL_UNREAD_BYTES: usize = 37;
    pub(crate) const TAIL_UNREAD_US: usize = 38;
    /// In the jobs' pieces: microseconds in the pass that looks for the pages that differ (pieces put through the
    /// title's own address) and in the loop over the pages that merges them.
    pub(crate) const DIFFER_US: usize = 39;
    pub(crate) const KERNEL_US: usize = 40;
    /// Of [`NOTES`]: the guards opened and the pages noted before a piece put through the title's own address
    /// (`watch::landing`), and the note at the end of a job of what was put beside the guards (`Notes::flush_with`).
    pub(crate) const NOTES_OPEN: usize = 41;
    pub(crate) const NOTES_FLUSH: usize = 42;
    pub(crate) const COUNT: usize = 43;
}

mod begun;
pub(crate) use begun::{Begun, begin_send, send_threads};
pub(crate) mod owed;
pub(crate) mod own;
pub(crate) mod quiet;
pub(crate) mod urgent;

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(crate) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(crate) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// For the frame-rate line: where landing went, per frame.
pub(crate) fn log(frames: f64) {
    if crate::propcount::on() {
        let peek: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        crate::propcount::line(frames, &peek);
    }
    own::line(frames);
    urgent::line();
    crate::watch::told::line();
    crate::shadow::patch::line(frames);
    crate::shadow::prop::line(frames);
    let t: Vec<f64> = TAKEN.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if t[0] > 0.0 {
        tracing::info!(
            "blocks landed in beside the guards per frame: {:.0}, {:.0} of them held by the copy they were landed through, which takes \
             them no more (VICTORY_LAND_TAKEN={})",
            t[0],
            t[1],
            u8::from(taken()),
        );
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s[stat::PIECES] == 0.0 && s[stat::REST] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "landing per frame (VICTORY_LAND={}, {} threads): which pieces to fetch {:.2} ms, then the fetches (the relay's line); \
         looking through copies in the PC's memory {:.2} ms beside them and {:.2} ms more; merging what was fetched {:.2} ms \
         ({:.2} ms on all threads, {:.0} jobs), merging the others {:.2} ms ({:.2} on all threads); of the threads' time \
         {:.2} ms waiting for the title's bytes going in, {:.2} ms opening or noting guards; then ranges done with {:.2} ms, \
         read-backs and lists {:.2}, the title told {:.2}, the rest {:.2}",
        u8::from(on()),
        threads(),
        ms(stat::GATHER),
        ms(stat::SCAN_BESIDE),
        ms(stat::SCAN),
        ms(stat::CARD),
        ms(stat::CARD_ALL),
        s[stat::JOBS],
        ms(stat::BACK),
        ms(stat::BACK_ALL),
        ms(stat::LOCK),
        ms(stat::NOTES),
        ms(stat::DONE),
        ms(stat::READ_BACKS),
        ms(stat::TOLD),
        ms(stat::REST),
    );
    tracing::info!(
        "landed per frame: {:.0} pieces, {:.0} with a new byte; of their {:.0} pages of 4 KiB {:.0} with a new byte ({:.1} MB), \
         {:.1} MB in blocks of 32 bytes with one, {:.2} MB put as dwords; {:.0} pieces through a view of ours \
         (VICTORY_LAND_BESIDE={}), {:.0} through the title's; {:.0} pages not there; asked for twice in a landing {:.1} MB; \
         held already by an earlier fetch {:.0} pieces {:.1} MB (VICTORY_LAND_SKIP={})",
        s[stat::PIECES],
        s[stat::NEW_PIECES],
        s[stat::PAGES],
        s[stat::NEW_PAGES],
        mb(s[stat::NEW_PAGES] * PAGE as f64),
        mb(s[stat::NEW_BLOCKS] * 32.0),
        mb(s[stat::DWORDS] * 4.0),
        s[stat::BESIDE],
        u8::from(beside_on()),
        s[stat::DIRECT],
        s[stat::MISSING],
        mb(s[stat::TWICE]),
        s[stat::HAD],
        mb(s[stat::HAD_BYTES]),
        u8::from(skip_on()),
    );
    if s[stat::KERNEL_US] > 0.0 || s[stat::DIFFER_US] > 0.0 {
        tracing::info!(
            "inside the merging jobs per frame, on all threads: {:.2} ms looking for the pages that differ (pieces through the title's \
             address), {:.2} ms in the loop over the pages that merges them (VICTORY_LAND_AHEAD={}: the merge asks for its bytes ahead), \
             of the {:.2} ms in all; of the guards' time {:.2} ms is the opening before a piece put through the title's address \
             and {:.2} ms the note at the end of a job of what was put beside the guards",
            ms(stat::DIFFER_US),
            ms(stat::KERNEL_US),
            u8::from(crate::safecopy::ahead()),
            ms(stat::CARD_ALL),
            ms(stat::NOTES_OPEN),
            ms(stat::NOTES_FLUSH),
        );
    }
    if unwatch_on() {
        tracing::info!(
            "direct pieces per frame (VICTORY_LAND_UNWATCH=1): {:.0} put where the kernel's write watch of their block was clean and taken off it after, {:.0} where it held a write of the title's, {:.0} where the memory is not write-watched (views of pages, guarded)",
            s[stat::UNWATCHED],
            s[stat::UNWATCH_DIRTY],
            s[stat::UNWATCH_NOT_WATCHED],
        );
    }
    if s[stat::TAIL_N] > 0.0 {
        tracing::info!(
            "landing tail per frame (VICTORY_LAND_TAIL_THREADS={}): {:.1} landings with nothing behind them and a signal for the title, {:.2} ms each: copies in the card's memory {:.2}, in the PC's {:.2}; {:.1} batches of jobs on the wide pool",
            tail_threads(),
            s[stat::TAIL_N],
            ms(stat::TAIL_US) / s[stat::TAIL_N],
            ms(stat::TAIL_CARD_US) / s[stat::TAIL_N],
            ms(stat::TAIL_PC_US) / s[stat::TAIL_N],
            s[stat::TAIL_WIDE],
        );
        let (seen, unseen) = (s[stat::TAIL_READ_BYTES], s[stat::TAIL_UNREAD_BYTES]);
        tracing::info!(
            "bytes the tail's landings fetch, per frame: {:.1} MB in copies the title was seen to read, {:.1} MB in copies it was not (what lazy landing can leave owed): {:.2} ms of their merge (VICTORY_LAND_LAZY={})",
            mb(seen),
            mb(unseen),
            ms(stat::TAIL_UNREAD_US),
            u8::from(owed::on()),
        );
    }
    if owed::on() {
        use std::sync::atomic::Ordering::Relaxed;
        let o: Vec<f64> = owed::STATS.iter().map(|o| o.swap(0, Relaxed) as f64 / frames).collect();
        tracing::info!(
            "lazy landing per frame (VICTORY_LAND_LAZY=1): {:.1} units owed ({:.1} MB), {:.1} not armed and landed at once; the title or another thread touched {:.2} of them ({:.2} ms landing them in the handler), {:.2} waits for another thread's landing; {:.1} landed by the relay after the title was told ({:.2} ms); verifier (VICTORY_OWED_CHECK={}): {:.1} MB compared, {:.1} dwords differ",
            o[owed::UNITS_N],
            mb(o[owed::BYTES]),
            o[owed::UNARMED],
            o[owed::TOUCHES],
            o[owed::TOUCH_US] / 1000.0,
            o[owed::WAITS],
            o[owed::BACKGROUND_N],
            o[owed::BACKGROUND_US] / 1000.0,
            u8::from(owed::check_on()),
            mb(o[owed::CHECKED]),
            o[owed::DIFFERING],
        );
    }
    crate::readprobe::log();
    crate::readcensus::log(frames);
    if quiet::on() || s[stat::QUIET_PIECES] > 0.0 {
        tracing::info!(
            "left out of landing per frame (VICTORY_LAND_QUIET={}: copies of {} KiB or more in heaps the title's CPU cannot reach, nothing told written there): {:.0} pieces {:.1} MB, not fetched and not merged",
            u8::from(quiet::on()),
            quiet::min_bytes() >> 10,
            s[stat::QUIET_PIECES],
            mb(s[stat::QUIET_BYTES]),
        );
    }
}

/// Threads kept for landing, and the work they are at.
struct Pool {
    state: Mutex<State>,
    more: Condvar,
    idle: Condvar,
    /// One batch at a time.
    turn: Mutex<()>,
    threads: usize,
}

struct State {
    /// The batches being done, oldest first.
    batches: Vec<Batch>,
    /// How many batches were made.
    made: u64,
}

/// What a call of [`Pool::each`] has the threads at.
struct Batch {
    id: u64,
    /// What to do with each number below `count`.
    work: Work,
    next: usize,
    count: usize,
    /// Helpers inside a call.
    running: usize,
    panicked: bool,
}

#[derive(Clone, Copy)]
struct Work(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure may be called from any thread (`Sync`), and
// `Pool::each` keeps it alive until no helper is inside a call.
unsafe impl Send for Work {}

/// Whether callers of a pool may have batches at it at the same time (`VICTORY_POOL_CONCURRENT=1`). Off: one batch at a
/// time, a caller whose turn it is not waits for the batch of the one before (the lane behind the relay's landing).
/// On: each caller's batch is done by its own thread and by whichever helpers are free, the oldest batch's numbers
/// first; the work each does is the same, only which thread does which number and when changes.
fn concurrent() -> bool {
    crate::ab::live_flag!("VICTORY_POOL_CONCURRENT")
}

impl Pool {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn new(name: &'static str, threads: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State { batches: Vec::new(), made: 0 }),
            more: Condvar::new(),
            idle: Condvar::new(),
            turn: Mutex::new(()),
            threads,
        }));
        for i in 1..threads {
            // (A helper that is not there is only missed.)
            let _ = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                if name == "victory-land" {
                    crate::cores::keep_helper_on_fast_cores(name);
                } else {
                    crate::cores::keep_many_on_fast_cores(name);
                }
                crate::cores::prioritize(name, crate::cores::Role::Helper);
                crate::threadcpu::register(match name {
                    "victory-land" => "land",
                    "victory-land-tail" => "land-tail",
                    "victory-under" => "under",
                    _ => "pool",
                });
                pool.help()
            });
        }
        pool
    }

    fn help(&self) {
        let mut state = self.state();
        loop {
            let Some((id, work, i)) = take(&mut state) else {
                state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            batch_of(&mut state, id).running += 1;
            drop(state);
            let working = crate::timeline::span("a landing's job");
            // SAFETY: counted in `running`, so `each` has not returned.
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(i) }));
            working.end();
            state = self.state();
            let batch = batch_of(&mut state, id);
            batch.running -= 1;
            batch.panicked |= ran.is_err();
            if batch.running == 0 {
                self.idle.notify_all();
            }
        }
    }

    /// Calls `f` with every number below `count`, on the pool's threads and
    /// this one, and returns when every call has.
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        self.each_with(concurrent(), count, f);
    }

    /// [`Pool::each`], with batches of several callers at the pool at once or one at a time.
    fn each_with(&self, at_once: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _spread = crate::timeline::span("landing: spread over threads");
        // (The lane's wait for its turn is counted: another batch is at the pool, the relay's landing mostly.)
        let _turn = (!at_once).then(|| {
            crate::host::waits::acquire(
                crate::host::waits::Wait::PoolTurn,
                crate::host::waits::Who::Kept,
                || self.turn.try_lock().ok(),
                || self.turn.lock().unwrap_or_else(|e| e.into_inner()),
            )
        });
        // SAFETY: the lifetime is left out only until this call returns, and
        // it does not before no helper is inside `f` and none can enter.
        let work = Work(unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f) });
        let id = {
            let mut state = self.state();
            state.made += 1;
            let id = state.made;
            state.batches.push(Batch { id, work, next: 0, count, running: 0, panicked: false });
            id
        };
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let Some(i) = take_of(&mut self.state(), id) else { break };
                f(i);
            }
        }));
        let mut state = self.state();
        // (After a panic here: nothing more is begun.)
        {
            let batch = batch_of(&mut state, id);
            batch.next = batch.count;
        }
        if batch_of(&mut state, id).running > 0 {
            let waiting = std::time::Instant::now();
            while batch_of(&mut state, id).running > 0 {
                state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            crate::host::waits::joined(waiting.elapsed().as_nanos() as u64);
        }
        let at = state.batches.iter().position(|b| b.id == id).expect("the batch is kept until its caller is done");
        let panicked = state.batches.remove(at).panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of landing panicked");
    }
}

/// The batch `id`, which is kept while a helper is inside it or its caller is.
fn batch_of(state: &mut State, id: u64) -> &mut Batch {
    state.batches.iter_mut().find(|b| b.id == id).expect("a batch is kept while a helper is inside it")
}

/// The next number of the oldest batch that has one, if there is one: the batch, what to call, and the number.
fn take(state: &mut State) -> Option<(u64, Work, usize)> {
    let batch = state.batches.iter_mut().find(|b| b.next < b.count)?;
    batch.next += 1;
    Some((batch.id, batch.work, batch.next - 1))
}

/// The next number of batch `id`, if it has one.
fn take_of(state: &mut State, id: u64) -> Option<usize> {
    let batch = batch_of(state, id);
    if batch.next >= batch.count {
        return None;
    }
    batch.next += 1;
    Some(batch.next - 1)
}

/// [`Pool::each`] on the threads kept for landing, or for the landing the
/// title waits behind ([`tail`]).
pub(crate) fn each(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    static WIDE: OnceLock<&'static Pool> = OnceLock::new();
    // Read once: the pool is made with the number that made the batch go to it, whatever the switch says by then.
    let wide = tail_threads();
    if goes_wide(TAIL.get(), wide, threads(), count) {
        crate::land::count(stat::TAIL_WIDE, 1);
        WIDE.get_or_init(|| Pool::new("victory-land-tail", wide)).each(count, f);
        return;
    }
    POOL.get_or_init(|| Pool::new("victory-land", threads())).each(count, f);
}


/// [`Pool::each`] on threads kept for the title's bytes under flights' writes
/// (`VICTORY_UNDER_THREADS`, 6 with this one).
pub(crate) fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    let _joining = crate::host::waits::joining(crate::host::waits::Wait::JoinUnder);
    POOL.get_or_init(|| {
        let threads = std::env::var("VICTORY_UNDER_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6usize);
        Pool::new("victory-under", threads.clamp(1, 16))
    })
    .each(count, f);
}

/// Calls `f` with every number below `count`, on this thread and on threads
/// kept for making descriptors (`VICTORY_VIEW_THREADS`, 4 with this one, 6 for records; 1:
/// on this one alone). Those for `records`, the heaps' records copied as
/// bytes, are others than those for the views picked by index: submissions
/// wait for the first, lists for the second, and each kept the other waiting.
pub(crate) fn each_view(records: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOLS: [OnceLock<&'static Pool>; 2] = [const { OnceLock::new() }; 2];
    POOLS[usize::from(records)]
        .get_or_init(|| {
            let threads = std::env::var("VICTORY_VIEW_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if records { 6usize } else { 4 });
            Pool::new(if records { "victory-records" } else { "victory-views" }, threads.clamp(1, 16))
        })
        .each(count, f);
}

/// A piece to land: the copy's number, the title address, its bytes.
pub(crate) type Piece = (u64, usize, usize);

/// `pieces` in the order they are landed: by the 64 KiB block of title
/// memory they lie in, those in one block in the order given (each is
/// within one block). Where one copy alone has pieces in a block, those
/// that overlap or touch are one piece: a landing's flights declare parts
/// of the same memory, and what overlapped came down and was merged twice.
/// Each with the number of the piece given that it begins with.
pub(crate) fn ordered(pieces: &[Piece]) -> Vec<(usize, usize, usize)> {
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| pieces[i].1 / BLOCK);
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(order.len());
    for group in order.chunk_by(|&a, &b| pieces[a].1 / BLOCK == pieces[b].1 / BLOCK) {
        let alone = group.len() > 1 && group.iter().all(|&i| pieces[i].0 == pieces[group[0]].0);
        if !alone {
            out.extend(group.iter().map(|&i| (i, pieces[i].1, pieces[i].2)));
            continue;
        }
        let mut sorted = group.to_vec();
        sorted.sort_by_key(|&i| pieces[i].1);
        let begun = out.len();
        for i in sorted {
            let (_, at, len) = pieces[i];
            match out[begun..].last_mut() {
                Some(last) if at <= last.1 + last.2 => {
                    let end = (last.1 + last.2).max(at + len);
                    count(stat::TWICE, (last.2 + len - (end - last.1)) as u64);
                    last.2 = end - last.1;
                }
                _ => out.push((i, at, len)),
            }
        }
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs: runs of
/// about [`JOB`] bytes that end where a block ends.
pub(crate) fn jobs(pieces: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &(at, len)) in pieces.iter().enumerate() {
        let new_block = i == 0 || pieces[i - 1].0 / BLOCK != at / BLOCK;
        if bytes >= JOB && new_block {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += len;
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// What earlier fetches brought, for as long as a flight they ran behind
/// has not landed: per fetch, the value the host's fence had been given
/// behind the last flight sent before it, and by copy (its number) and
/// piece the offsets it brought.
///
/// A fetch on the drawing queue runs behind everything sent before it, so
/// it brings what those flights' shaders wrote too, and the merge of it put
/// that into title memory. Their own landings flag the same pieces and
/// fetched them again, to find every byte merged. A piece that a fetch held
/// whole, behind the flight that flags it, has nothing more of that flight.
/// (Bytes left out of that merge, the title's that went up behind the
/// fetch, went up behind that flight too, and stand over what it wrote.)
#[derive(Default)]
pub(crate) struct Had(Vec<(u64, std::collections::HashMap<(u64, usize), (usize, usize)>)>);

impl Had {
    /// Flights from the one behind which `fence` is signalled on are landed
    /// next: what is of no use to them is dropped.
    pub(crate) fn landing(&mut self, fence: u64) {
        self.0.retain(|had| had.0 >= fence);
    }

    /// A fetch that ran behind every flight up to `fence` brought (copy,
    /// title address, bytes) `pieces`. They are merged before the next ask.
    pub(crate) fn fetched(&mut self, fence: u64, pieces: impl Iterator<Item = Piece>) {
        let mut all = std::collections::HashMap::new();
        for (copy, at, len) in pieces {
            // (Two parts of a block that do not touch: the longer one.)
            let had = all.entry((copy, at / BLOCK)).or_insert((at, at + len));
            if len > had.1 - had.0 {
                *had = (at, at + len);
            }
        }
        self.0.push((fence, all));
    }

    /// Whether a fetch behind the flight of `fence` brought all of the
    /// piece.
    pub(crate) fn holds(&self, fence: u64, (copy, at, len): Piece) -> bool {
        self.0.iter().any(|(behind, all)| {
            *behind >= fence && all.get(&(copy, at / BLOCK)).is_some_and(|had| had.0 <= at && at + len <= had.1)
        })
    }
}

/// Whether a piece is put through a view of ours while the runtime changes
/// a mapping too (`VICTORY_LAND_ANYTIME=0`: through the title's address, as
/// before).
///
/// While the world streams a change is under way nearly all the time (pages
/// are mapped in groups, eight threads side by side: 28 of 1,620 pieces a
/// frame went through a view of ours in run textures-4, 630 in run n03). Put
/// through the title's address a piece opens the guards of its blocks, 5,000
/// changes of protection a frame, which wait for the address-space lock the
/// mapping wants as well, and every refresh guards them again: the frame went
/// from 105 to 140 ms. The record names a run of a section only while it is
/// mapped there (it is taken out before a view goes and put in when one is
/// there), so the change is one of other memory, or one the title makes of
/// memory its shaders are writing at that moment, which it may not (its
/// fences are signalled after the landing).
fn anytime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// What a job wrote beside the guards, to be noted ([`Notes::flush`]).
#[derive(Default)]
pub(crate) struct Notes {
    /// Pages of 4 KiB, by number.
    pages: Vec<usize>,
    /// Per piece, from the first such page to the last: address, bytes.
    spans: Vec<(usize, usize)>,
    /// Per piece put beside the guards, all of it: its 64 KiB block and the
    /// copy it was landed through (which the job holds until the flush).
    landed: Vec<(usize, *const crate::shadow::Shadow)>,
    /// Pages of 4 KiB, over all the pieces of the job, where title memory
    /// could not be read or written (the pieces' bytes were not all put).
    pub(crate) missing: u64,
    /// Pages of 4 KiB, by number, of pieces put into write-watched memory
    /// that were clean ([`unwatch_on`]): their dirty bits are reset at the
    /// flush, before they are noted.
    reset: Vec<usize>,
    /// The 64 KiB blocks of those pieces.
    clean: Vec<usize>,
    /// What the job's pieces count, added to the totals at the flush: each total is a cache line the landing
    /// threads would write by turns, a dozen times a piece.
    tally: Tally,
}

/// The counts of the pieces a job lands ([`Notes::flush`] adds them to [`STATS`]).
#[derive(Default)]
struct Tally {
    pieces: u64,
    beside: u64,
    direct: u64,
    new_pieces: u64,
    pages: u64,
    new_pages: u64,
    blocks: u64,
    dwords: u64,
    missing: u64,
    put_pieces: u64,
    differ_us: u64,
    kernel_us: u64,
}

impl Tally {
    fn flush(&mut self) {
        let t = std::mem::take(self);
        for (which, n) in [
            (stat::PIECES, t.pieces),
            (stat::BESIDE, t.beside),
            (stat::DIRECT, t.direct),
            (stat::NEW_PIECES, t.new_pieces),
            (stat::PAGES, t.pages),
            (stat::NEW_PAGES, t.new_pages),
            (stat::NEW_BLOCKS, t.blocks),
            (stat::DWORDS, t.dwords),
            (stat::MISSING, t.missing),
            (stat::DIFFER_US, t.differ_us),
            (stat::KERNEL_US, t.kernel_us),
        ] {
            if n > 0 {
                count(which, n);
            }
        }
        if t.put_pieces > 0 {
            crate::shadow::PUT[0].fetch_add(t.put_pieces, Ordering::Relaxed);
            crate::shadow::PUT[2].fetch_add(t.dwords * 4, Ordering::Relaxed);
        }
    }
}

// SAFETY: the pointers are used by the job that has the notes, in `flush`.
unsafe impl Send for Notes {}

/// Whether a copy a landing went through is noted as up to date with it
/// (`VICTORY_LAND_TAKEN=0`: it is not, and the next refresh copies the 64
/// KiB again and sends them up to the card, as before).
///
/// What a landing puts into title memory the copy holds already: the card
/// wrote it there, and a copy in the card's memory was given it on the CPU's
/// side by the same merge. But the block counted as written, for that copy
/// as for every other one, so the next refresh copied the whole block, sent
/// it up and had the card hash it again: some 900 blocks a frame landed
/// beside the guards, of the 103 MB a frame that went up (run record-1).
///
/// Why it may be left out ([`crate::shadow::Shadow::landed`]): the copy held
/// title memory's bytes of the block before the landing, if it had taken it
/// after the block's last noted write and no write was to be noted (the
/// block's bit, `crate::watch::block_published`), and the landing put the
/// same bytes into both. Only where one copy alone landed in the block.
fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: blocks landed in beside the guards, and
/// those of them the copy was noted as up to date with.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Notes {
    /// At the end of a job: what it wrote beside the guards is noted.
    pub(crate) fn flush(&mut self) {
        self.flush_with(true, 0);
    }

    /// [`Notes::flush`] of the landing of a kept piece (`own::lander`): the pages are noted for every copy, and no copy
    /// is told that it holds them. That landing runs on the thread of whoever touched the piece, which may hold a lock
    /// of the copy (its pages' stamps, `Shadow::landed`): the copy takes the pages again, as it does when it is not told.
    pub(crate) fn flush_owed(&mut self) {
        self.flush_with(false, 0);
    }

    /// [`Notes::flush`], and the other copies over what was written are brought up to date as
    /// [`patch_mode`] says. Only for the threads that land (never the one a guard's fault brought here).
    pub(crate) fn flush_patching(&mut self) {
        let propagate = crate::shadow::prop::mode_bits();
        self.flush_with(true, patch_mode() | propagate);
    }

    /// [`Notes::flush`] with the copy told it holds the pages if `ack`, and the patch in `mode` (see [`patch_mode`]);
    /// with [`crate::shadow::prop::MODE_BIT`] among its bits, the twins of the copy told it holds a block are given the
    /// block's bytes on the card ([`crate::shadow::prop`]).
    pub(crate) fn flush_with(&mut self, ack: bool, mode: u8) {
        let (here, there) = (mode & crate::shadow::prop::MODE_BIT != 0, mode & crate::shadow::prop::ALIAS_BIT != 0);
        let propagate = here || there;
        let mode = mode & !(crate::shadow::prop::MODE_BIT | crate::shadow::prop::ALIAS_BIT);
        self.tally.flush();
        if self.pages.is_empty() {
            return;
        }
        let noting = std::time::Instant::now();
        // The kernel's bits of what we wrote are taken off in the journal's hold, with the note: a write of the title's
        // after this sets them again.
        self.reset.sort_unstable();
        self.reset.dedup();
        let reset = std::mem::take(&mut self.reset);
        // (With the propagation to the other views of the pages asked for: the other views noted, and the number of each one's
        // last write before.)
        let mut alias_notes: Vec<(usize, usize, u64)> = Vec::new();
        let (now, blocks) = if there {
            crate::watch::landed_beside_resetting_with(&self.pages, &self.spans, &reset, Some(&mut alias_notes))
        } else {
            crate::watch::landed_beside_resetting(&self.pages, &self.spans, &reset)
        };
        TAKEN[0].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        // The copies told they hold a block: not patched.
        let mut told: Vec<*const crate::shadow::Shadow> = Vec::new();
        // The blocks they were told they hold, for the copies on the card that are given them: (block, before, copy, clean).
        let mut held_blocks: Vec<(usize, u64, *const crate::shadow::Shadow, bool)> = Vec::new();
        if ack && taken() {
            const PER_BLOCK: usize = BLOCK / PAGE;
            for &(block, before) in &blocks {
                let mut through = self.landed.iter().filter(|l| l.0 == block).map(|l| l.1);
                let Some(copy) = through.next() else {
                    continue;
                };
                if !copy.is_null() && through.all(|other| other == copy) {
                    // SAFETY: the job holds its copies until this is done.
                    let copy_ref = unsafe { &*copy };
                    let clean = self.clean.contains(&block);
                    // Pages put where the kernel's bits were clean, and taken off them: told to hold them only if
                    // title memory is what the copy holds now. A write of the title's between ours and the reset is in
                    // title memory and not in the copy; one after the reset has set its bit.
                    let equal = !clean || {
                        let first = reset.partition_point(|&p| p < block * PER_BLOCK);
                        let last = reset.partition_point(|&p| p < (block + 1) * PER_BLOCK);
                        let pages = &reset[first..last];
                        let equal = copy_ref.holds_title_pages(pages);
                        OWN[usize::from(!equal)].fetch_add((pages.len() * PAGE) as u64, Ordering::Relaxed);
                        equal
                    };
                    if equal {
                        let held = copy_ref.landed(block, before, now, clean);
                        TAKEN[1].fetch_add(u64::from(held), Ordering::Relaxed);
                        if held && mode != 0 {
                            told.push(copy);
                        }
                        if held && propagate {
                            held_blocks.push((block, before, copy, clean));
                        }
                    }
                }
            }
        }
        if propagate && !held_blocks.is_empty() {
            crate::shadow::prop::propagate(&held_blocks, now, &alias_notes, here, there);
        }
        if mode != 0 {
            self.patch(mode, now, &blocks, &told);
        }
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
        self.clean.clear();
        let noted = spent(stat::NOTES, noting);
        count(stat::NOTES_FLUSH, (noted - noting).as_micros() as u64);
    }

    /// The other copies over the blocks this job noted take the pages (see [`crate::shadow::patch`]).
    fn patch(&self, mode: u8, now: u64, blocks: &[(usize, u64)], told: &[*const crate::shadow::Shadow]) {
        use crate::shadow::patch::{self as p, Patched};
        let patching = std::time::Instant::now();
        let index = p::index();
        let per_page = BLOCK / PAGE;
        let mut done: Vec<usize> = Vec::with_capacity(blocks.len());
        for &(block, before) in blocks {
            // (A block can come twice: the second `before` is the first note's number.)
            if done.contains(&block) {
                continue;
            }
            done.push(block);
            p::add(p::BLOCKS, 1);
            let pages: Vec<usize> = self.pages.iter().copied().filter(|page| page / per_page == block).collect();
            let clean = self.clean.contains(&block);
            let others = index.others_over(0, (block * BLOCK) as u64, ((block + 1) * BLOCK) as u64);
            for copy in others {
                if told.contains(&std::sync::Arc::as_ptr(&copy)) {
                    continue;
                }
                p::add(p::OVER, 1);
                match copy.patch_landed(block, &pages, before, now, clean, mode == 2) {
                    Patched::Done(n, bytes) if mode == 2 => {
                        p::add(p::WOULD, 1);
                        p::add(p::WOULD_PAGES, n);
                        p::add(p::WOULD_BYTES, bytes);
                    }
                    Patched::Done(n, bytes) => {
                        p::add(p::PATCHED, 1);
                        p::add(p::PAGES, n);
                        p::add(p::BYTES, bytes);
                    }
                    Patched::NotLearned => p::add(p::NOT_LEARNED, 1),
                    Patched::Ineligible => p::add(p::INELIGIBLE, 1),
                    Patched::Busy => p::add(p::BUSY, 1),
                    Patched::NotHeld => p::add(p::NOT_HELD, 1),
                }
            }
        }
        p::add(p::US, patching.elapsed().as_micros() as u64);
    }
}

/// Lands one piece: `parts` (offsets from and to) of the bytes at `now`,
/// which the card wrote, go into title memory from `title` on and into
/// `held` ([`crate::safecopy::merge`] says how, and what `take` is). The
/// piece lies in one 64 KiB block of title memory. Returns the bytes put.
///
/// # Safety
/// `now` and `held` are ours from 0 to the last part's end, and nothing but
/// the card writes `now` there, nothing but this call `held`.
pub(crate) unsafe fn piece(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    // SAFETY: the caller's; the copy, if there is one, is held by the job.
    let unwatch = unwatch_on() && !copy.is_null() && unsafe { (*copy).unwatched_landing() };
    // (`VICTORY_READ_CENSUS`: what it watches of these pages ends, and a few of the pages put are watched.)
    let census = crate::readcensus::on();
    if census {
        crate::readcensus::before(title, parts);
    }
    // SAFETY: the caller's.
    let put = unsafe { piece_at(title, now, held, parts, take, notes, beside_on(), unwatch, copy) };
    if census {
        // SAFETY: the caller's: the copy, if there is one, is held by the job.
        let class = if copy.is_null() { crate::readcensus::LEGACY } else { unsafe { (*copy).census_class() } };
        crate::readcensus::landed(class, title, parts, put);
    }
    put
}

/// [`piece`], and whether a view of ours is looked for.
///
/// # Safety
/// [`piece`]'s.
unsafe fn piece_at(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    beside: bool,
    unwatch: bool,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    let Some(end) = parts.last().map(|p| p.1) else {
        return 0;
    };
    // From here until the piece is put the runtime changes no mapping: our
    // view's address stays where the title sees `title`. Not waited for: if
    // a change is under way, what the record of the views says now does
    // ([`anytime`]), or the title's own address.
    let reading = beside.then(|| crate::watch::title_memory_reading_beside_now_of(title, end)).flatten();
    let beside = if reading.is_some() || beside && anytime() { crate::inplace::beside(title, end) } else { None };
    notes.tally.pieces += 1;
    if beside.is_some() {
        notes.tally.beside += 1;
    } else {
        notes.tally.direct += 1;
    }
    // The pages that differ, before any is written: none, and the guard
    // stays; else it is opened once for the piece.
    let mut differing = [true; BLOCK / PAGE + 1];
    let base = title / PAGE;
    // Put where the kernel's write watch of the 64 KiB block was clean, to be
    // taken off it again ([`unwatch_on`]).
    let mut unwatched = false;
    if beside.is_none() {
        drop(reading);
        differing.fill(false);
        let looking = std::time::Instant::now();
        for_pages(title, parts, |from, n| {
            // SAFETY: the caller's.
            if unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
                differing[(title + from) / PAGE - base] = true;
            }
        });
        notes.tally.differ_us += looking.elapsed().as_micros() as u64;
        let Some(first) = differing.iter().position(|&d| d) else {
            for_pages(title, parts, |_, _| notes.tally.pages += 1);
            return 0;
        };
        let last = differing.iter().rposition(|&d| d).unwrap_or(first);
        let (from, to) = (((base + first) * PAGE).max(title), ((base + last + 1) * PAGE).min(title + end));
        // Looked at before anything is written: a bit that is set now is a
        // write of the title's that nobody asked about, and stays.
        if unwatch {
            match crate::watch::kernel_block_clean(title / BLOCK) {
                Some(true) => {
                    unwatched = true;
                    count(stat::UNWATCHED, 1);
                }
                Some(false) => count(stat::UNWATCH_DIRTY, 1),
                None => count(stat::UNWATCH_NOT_WATCHED, 1),
            }
        }
        let opening = std::time::Instant::now();
        crate::watch::landing(from, to - from);
        let opened = spent(stat::NOTES, opening);
        count(stat::NOTES_OPEN, (opened - opening).as_micros() as u64);
    }
    let into = beside.unwrap_or(title);
    let since = crate::watch::changes();
    let (mut pages, mut new_pages, mut blocks, mut dwords, mut missing) = (0, 0u64, 0, 0, 0);
    let mut span: Option<(usize, usize)> = None;
    let kernel = crate::safecopy::kernel();
    let looping = std::time::Instant::now();
    for_pages(title, parts, |from, n| {
        pages += 1;
        if !differing[(title + from) / PAGE - base] {
            return;
        }
        // SAFETY: the caller's; title memory, by an address that shows it
        // (`beside`) or the title's own.
        let merge = |take| unsafe {
            crate::safecopy::merge_with(kernel, into.wrapping_add(from) as *mut u8, now.add(from), held.add(from), n, take)
        };
        let mut done = merge(take && beside.is_some());
        if !done.there && beside.is_none() {
            // Away only while the runtime changes a mapping beside it: the
            // rest of it when that is done. What is still not there then is
            // taken as the caller says.
            let mut put = done.dwords;
            let again = crate::watch::again_after_change(since, || {
                done = merge(false);
                put += done.dwords;
                done.there
            });
            if !again && take {
                done = merge(true);
                put += done.dwords;
            }
            done.dwords = put;
            // (What was new to the first try was new.)
            done.new = done.new.max(1);
        }
        blocks += done.new;
        dwords += done.dwords;
        missing += u64::from(!done.there);
        if done.new > 0 {
            new_pages += 1;
            if beside.is_some() || unwatched {
                let page = (title + from) / PAGE;
                if unwatched && done.there {
                    notes.reset.push(page);
                }
                // (Two parts in one page.)
                if notes.pages.last() != Some(&page) {
                    notes.pages.push(page);
                }
                let s = span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            }
        }
    });
    notes.tally.kernel_us += looping.elapsed().as_micros() as u64;
    if let Some((from, to)) = span {
        notes.spans.push((from, to - from));
        // Not through a copy that is not to be noted, if that is asked: the
        // block then has two.
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.landed.push((title / BLOCK, through));
        if unwatched {
            notes.clean.push(title / BLOCK);
        }
    }
    let tally = &mut notes.tally;
    tally.new_pieces += u64::from(new_pages > 0);
    tally.pages += pages;
    tally.new_pages += new_pages;
    tally.blocks += blocks;
    tally.dwords += dwords;
    tally.missing += missing;
    tally.put_pieces += u64::from(dwords > 0);
    notes.missing += missing;
    // The copy is done: the slots at this memory (and, with `VICTORY_ALIAS_NOTICES`, at the other addresses of its pages)
    // are told again, for a pass that took the note made before it (`watch::landing`).
    if beside.is_none() && new_pages > 0 {
        crate::descriptor::host::written_end(title, end);
    }
    dwords * 4
}

/// Asks for the first `len` bytes (at most 1 KiB) at `at` to be brought toward the cache, a line at a time, for
/// the piece that is landed next: its three streams begin cold, and the work before its first byte (the piece
/// before it) is longer than the memory takes. Never faults, whatever `at` is.
pub(crate) fn prefetch(at: *const u8, len: usize) {
    let mut i = 0;
    while i < len.min(1024) {
        // SAFETY: a prefetch is a hint; it does not fault, and changes no register or memory.
        unsafe {
            std::arch::asm!("prefetcht1 byte ptr [{}]", in(reg) at.wrapping_add(i), options(nostack, preserves_flags, readonly));
        }
        i += 64;
    }
}

/// `parts` of a piece that begins at `title`, cut where 4 KiB pages of title
/// memory end: offset and bytes.
fn for_pages(title: usize, parts: &[(usize, usize)], mut f: impl FnMut(usize, usize)) {
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (PAGE - (title + at) % PAGE).min(to - at);
            f(at, n);
            at += n;
        }
    }
}

#[cfg(test)]
mod tests;

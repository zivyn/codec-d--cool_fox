//! The write watch asked ahead of the submission that reads the answer (`VICTORY_ASK_AHEAD=1`, live in the A/B).
//!
//! A submission's asking is the same ~80-90 MiB of ranges (the host copies of the buffers its lists refresh) fourteen
//! times a frame: 190 kernel calls over 1,270 MB a frame, 5.5 to 6 ms of all threads' time, 1.4 % of the pages it walks
//! found written (run CRIT2-M1), and the lane's submission waits for its own while it holds every range. The calls cost
//! about 23 microseconds each and 1.8 a MiB of range, so two things are bought by calling less often, and the lane's own
//! share by not calling at all.
//!
//! What it does. The title puts a submission in the line (`queue::behind`), and the line takes a ticket then
//! ([`stamp`]): every write the title made for that submission came before the ticket. A thread of ours
//! (`victory-ask-ahead`) asks, every few milliseconds while something is in the line, about the ranges the submissions
//! asked about lately (the hot set, [`remember`]), in the runs those askings made, one run at a time with the range held
//! as any asking does, notes what it finds in the journal as any asking does, and notes the run with the ticket it took
//! just before the kernel call ([`Runs`]). A submission that asks about its ranges ([`split`]) finds a run that holds a
//! range and was asked after the submission's ticket: the answer is in the journal, so that range is not asked again, and
//! is held as an asking that stands as every range of the asking is.
//!
//! Why nothing is lost.
//!
//! 1. The kernel keeps a bit for each page written since it was last asked about, and asking about a range resets
//!    them; the journal keeps what the asking found, for ever, with the asking's number. A write is therefore found by
//!    the first asking that begins after it, by whoever makes that asking, and a copy that read the page before that
//!    asking's number takes it again. That is how every asking works here, and several threads ask at once already (the
//!    thread of stage A, the one beside the planning, `VICTORY_ASK_EARLY`).
//! 2. What a submission must see are the writes the title made before it put the submission in the line. A run asked
//!    after the ticket of the submission began its kernel call after those writes (the ticket is taken by a locked
//!    instruction after them and the run's before the call, so the call finds them in the bits or the title wrote them
//!    before the bits were reset and noted), so it has them all, and noted them before it was recorded.
//! 3. What the title writes after the run's call is found by the next asking, with a higher number than any copy's
//!    that read it before. The submission's own number is taken after the run was recorded
//!    ([`super::ask_into`]), so a copy it refreshes is not told to take again what the run found.
//! 4. A submission that stands behind a wait of its queue (a fence, a memory value) may be run on a write the title
//!    made after the call that put it in the line: it takes no ticket (the line gives it 0, and a group that has one) and
//!    asks for itself. So does one that asks again after flights landed.
//! 5. A run is forgotten when title memory in it changes hands (unmapped, remapped, freed, allocated: [`invalidate`]),
//!    and a run whose kernel call came before such a change is not recorded.
//! 6. Where a run does not hold a range, or none is recorded, the submission asks as it did: this changes nothing for it
//!    but the kernel calls it does not make.

use super::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};

/// Whether submissions are stamped and the thread asks (`VICTORY_ASK_AHEAD=1`).
///
/// (May change while the title runs, `VICTORY_AB`: a submission is stamped as it comes into the line, or not; the thread
/// asks while it is on and rests while it is off; what was recorded stays true either way, and a submission uses it only
/// if it was stamped.)
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if tests::FORCED.load(Relaxed) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_ASK_AHEAD")
}

/// The most the thread waits between two askings: `VICTORY_ASK_AHEAD_MS=<ms>`, 6 if it is not set or not a number
/// (read once; the ticket of a submission that came in between is older than the next asking).
fn period() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| std::env::var("VICTORY_ASK_AHEAD_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&ms| ms > 0).unwrap_or(6));
    std::time::Duration::from_millis(ms)
}

/// Tickets: what a submission was in the line after, and what a run was asked after, in one order. 0 is "none".
static TICKET: AtomicU64 = AtomicU64::new(0);

/// A ticket, taken with a locked instruction: every write the calling thread made before it is made before any ticket
/// taken after it by another thread.
pub(crate) fn ticket() -> u64 {
    TICKET.fetch_add(1, SeqCst) + 1
}

/// The ticket of a submission that comes into the line now, 0 (none: it asks for itself) with the switch off. Wakes the
/// thread.
pub(crate) fn stamp() -> u64 {
    if !on() {
        return 0;
    }
    STATS[STAMPED].fetch_add(1, Relaxed);
    *WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
    WAKE.1.notify_one();
    start();
    ticket()
}

/// What two stamps of submissions that go together are: the later, unless one has none.
pub(crate) fn join(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 { 0 } else { a.max(b) }
}

/// A submission could not be stamped, because a wait of its queue stands before it.
pub(crate) fn poisoned() {
    STATS[POISONED].fetch_add(1, Relaxed);
}

/// The runs asked, by the first page, each with the page past its last and the ticket taken before its kernel call; no
/// two overlap.
#[derive(Default)]
struct Table(BTreeMap<usize, (usize, u64)>);

impl Table {
    /// Records that pages `[first, last)` were asked about after ticket `begin`: what it overlaps is older.
    fn record(&mut self, first: usize, last: usize, begin: u64) {
        self.forget(first, last);
        self.0.insert(first, (last, begin));
        while self.0.len() > MOST_RUNS {
            let oldest = self.0.iter().min_by_key(|e| (e.1).1).map(|e| *e.0);
            match oldest {
                Some(a) => {
                    self.0.remove(&a);
                }
                None => break,
            }
        }
    }

    /// Forgets the runs that overlap pages `[first, last)`.
    fn forget(&mut self, first: usize, last: usize) {
        // (No two runs overlap, so those that do are side by side, and the walk from the right ends at the first that does not.)
        let overlapped: Vec<usize> = self.0.range(..last).rev().take_while(|e| (e.1).0 > first).map(|e| *e.0).collect();
        for a in overlapped {
            self.0.remove(&a);
        }
    }

    /// The run that holds pages `[first, last)` and was asked after `since`, as its pages.
    fn holding(&self, first: usize, last: usize, since: u64) -> Option<(usize, usize)> {
        let run = self.0.range(..=first).next_back()?;
        let (a, (past, begin)) = (*run.0, *run.1);
        (last <= past && (begin > since || broken())).then_some((a, past))
    }
}

/// Tests: a run is taken for one asked after any ticket (the way it would be wrong), to see that the tests say so.
fn broken() -> bool {
    #[cfg(test)]
    {
        tests::BREAK.load(Relaxed)
    }
    #[cfg(not(test))]
    {
        false
    }
}

static RUNS: Mutex<Table> = Mutex::new(Table(BTreeMap::new()));
/// How many runs there are (a look without the lock), and how many times memory changed hands.
static HELD: AtomicUsize = AtomicUsize::new(0);
static GEN: AtomicU64 = AtomicU64::new(0);
/// The most runs kept.
const MOST_RUNS: usize = 1024;

fn runs() -> std::sync::MutexGuard<'static, Table> {
    RUNS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records that pages `[first, last)` were asked about after ticket `begin`, if no memory changed hands since `epoch`.
fn record(first: usize, last: usize, begin: u64, epoch: u64) {
    let mut runs = runs();
    if GEN.load(SeqCst) != epoch {
        return;
    }
    runs.record(first, last, begin);
    HELD.store(runs.0.len(), Relaxed);
}

/// Memory of `[at, at + len)` (0: all of it) changed hands: what was asked about there before says nothing of it.
pub(crate) fn invalidate(at: usize, len: usize) {
    GEN.fetch_add(1, SeqCst);
    if HELD.load(Relaxed) == 0 {
        return;
    }
    let mut runs = runs();
    if len == 0 {
        runs.0.clear();
    } else {
        runs.forget(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    }
    HELD.store(runs.0.len(), Relaxed);
}

/// Of `pieces` (page ranges), takes out those a run asked after `since` holds, and returns them; the runs they lie in are
/// added to `seen`. With `since` 0, or no run, none.
pub(super) fn split(pieces: &mut Vec<(usize, usize)>, since: u64, seen: &mut Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if since == 0 || pieces.is_empty() {
        return Vec::new();
    }
    STATS[ASKS].fetch_add(1, Relaxed);
    STATS[PIECES].fetch_add(pieces.len() as u64, Relaxed);
    if HELD.load(Relaxed) == 0 {
        return Vec::new();
    }
    let covered = runs().take_held(pieces, since, seen);
    STATS[COVERED].fetch_add(covered.len() as u64, Relaxed);
    covered
}

impl Table {
    /// [`split`] on this table.
    fn take_held(&self, pieces: &mut Vec<(usize, usize)>, since: u64, seen: &mut Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        let mut covered = Vec::new();
        pieces.retain(|&(first, last)| match self.holding(first, last, since) {
            Some(run) => {
                covered.push((first, last));
                if seen.last() != Some(&run) {
                    seen.push(run);
                }
                false
            }
            None => true,
        });
        covered
    }
}

/// The pages that pieces (page ranges, sorted) cover, each counted once.
pub(super) fn union_len(pieces: &[(usize, usize)]) -> usize {
    let (mut total, mut upto) = (0, 0);
    for &(first, last) in pieces {
        let first = first.max(upto);
        if last > first {
            total += last - first;
            upto = last;
        }
    }
    total
}

/// A submission's own asking walked `walked` pages for pieces that cover `wanted`.
pub(super) fn count_walk(wanted: usize, walked: usize) {
    STATS[WANTED].fetch_add(wanted as u64, Relaxed);
    STATS[WALKED].fetch_add(walked as u64, Relaxed);
}

/// The ranges asked about lately, as the runs of the kernel's askings (and the runs a submission found asked), with
/// when.
static HOT: Mutex<VecDeque<(std::time::Instant, Vec<(usize, usize)>)>> = Mutex::new(VecDeque::new());
/// How many askings' runs the hot set holds, and how long a run stays in it.
const HOT_ASKINGS: usize = 16;
const HOT_FOR: std::time::Duration = std::time::Duration::from_millis(600);

/// A submission's asking was made (or found made) in `runs` (page ranges the kernel took): the thread asks about them.
pub(super) fn remember(runs: &[(usize, usize)]) {
    if runs.is_empty() || !on() {
        return;
    }
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    hot.push_back((std::time::Instant::now(), runs.to_vec()));
    while hot.len() > HOT_ASKINGS {
        hot.pop_front();
    }
}

/// The union of the hot set's runs, in order, each with the pieces it is made of when it joined some.
fn hot_runs() -> Vec<(usize, usize, Vec<(usize, usize)>)> {
    let mut pieces: Vec<(usize, usize)> = {
        let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
        while hot.front().is_some_and(|(at, _)| at.elapsed() > HOT_FOR) {
            hot.pop_front();
        }
        hot.iter().flat_map(|(_, runs)| runs.iter().copied()).collect()
    };
    pieces.sort_unstable();
    pieces.dedup();
    let gap = ask_gap();
    let mut out: Vec<(usize, usize, Vec<(usize, usize)>)> = Vec::new();
    for (first, last) in pieces {
        match out.last_mut() {
            Some((a, b, parts)) if first <= *b + gap && last.max(*b) - *a <= AHEAD_MAX => {
                *b = (*b).max(last);
                if !parts.iter().any(|&(x, y)| x <= first && last <= y) {
                    parts.push((first, last));
                }
            }
            _ => out.push((first, last, vec![(first, last)])),
        }
    }
    out
}

/// Since the last frame line: stamped submissions, those that could not be (a wait stood before them), askings with a
/// stamp, their pieces, the pieces a run held, passes of the thread, runs it asked, kernel calls, those refused,
/// microseconds, pages found written, the passes that had nothing to do, and the pages the submissions' own kernel calls
/// walked and the pages of the pieces they were for (the difference is what the gaps between pieces cost).
static STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
const STAMPED: usize = 0;
const POISONED: usize = 1;
const ASKS: usize = 2;
const PIECES: usize = 3;
const COVERED: usize = 4;
const PASSES: usize = 5;
const RUNS_ASKED: usize = 6;
const CALLS: usize = 7;
const REFUSED: usize = 8;
const MICROS: usize = 9;
const FOUND: usize = 10;
const IDLE: usize = 11;
const WANTED: usize = 12;
const WALKED: usize = 13;

/// One run of the pass: asked with the range held, noted, recorded; if the kernel refuses it, the pieces it was made of
/// one by one.
fn ask_run(first: usize, last: usize, parts: &[(usize, usize)]) {
    let began = std::time::Instant::now();
    let _held = Asking::hold(first, last);
    let epoch = GEN.load(SeqCst);
    let begin = ticket();
    STATS[CALLS].fetch_add(1, Relaxed);
    match kernel_written(first, last) {
        Some(pages) => {
            STATS[FOUND].fetch_add(pages.len() as u64, Relaxed);
            {
                let mut j = journal_mut();
                let now = next_asking();
                for (page, parts) in pages {
                    j.note(page, parts, now);
                }
            }
            record(first, last, begin, epoch);
            STATS[MICROS].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
        None => {
            STATS[REFUSED].fetch_add(1, Relaxed);
            drop(_held);
            if parts.len() > 1 {
                for &(a, b) in parts {
                    ask_run(a, b, &[]);
                }
            }
        }
    }
}

/// One pass: every run of the hot set asked about once.
fn pass() {
    let runs = hot_runs();
    if runs.is_empty() {
        STATS[IDLE].fetch_add(1, Relaxed);
        return;
    }
    STATS[PASSES].fetch_add(1, Relaxed);
    for (first, last, parts) in runs {
        STATS[RUNS_ASKED].fetch_add(1, Relaxed);
        ask_run(first, last, &parts);
    }
}

/// Told that a submission came into the line, and the thread.
static WAKE: (Mutex<bool>, std::sync::Condvar) = (Mutex::new(false), std::sync::Condvar::new());
static ALIVE: AtomicBool = AtomicBool::new(false);

fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-ask-ahead".into()).spawn(|| {
            crate::cores::keep_helper_on_fast_cores("victory-ask-ahead");
            crate::cores::prioritize("victory-ask-ahead", crate::cores::Role::Helper);
            loop {
                {
                    let mut wanted = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*wanted {
                        wanted = WAKE.1.wait(wanted).unwrap_or_else(|e| e.into_inner());
                    }
                    *wanted = false;
                }
                // (What comes into the line while the thread rests is asked after it, in the next pass.)
                std::thread::sleep(period());
                if !on() {
                    continue;
                }
                let _ = std::panic::catch_unwind(pass);
            }
        });
        match made {
            Ok(_) => ALIVE.store(true, Release),
            Err(e) => tracing::warn!(error = %e, "no thread to ask the write watch ahead: the submissions ask for themselves"),
        }
    });
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    if !on() && s[STAMPED] == 0.0 && s[ASKS] == 0.0 && s[WALKED] == 0.0 {
        return;
    }
    // (A page of ours is 64 KiB.)
    let mb = |pages: f64| pages * (PAGE >> 10) as f64 / 1024.0;
    tracing::info!(
        "the write watch asked ahead per frame (VICTORY_ASK_AHEAD, every {} ms): {:.1} submissions stamped, {:.1} could not be (a wait stood before them); \
         their askings {:.1}, {:.0} pieces, {:.0} of them held by a run asked after the stamp ({:.0} %); the thread: {:.1} passes ({:.1} with nothing to do), {:.1} runs \
         in {:.1} kernel calls ({:.1} refused), {:.2} ms, {:.0} pages found written; the submissions' own askings walked {:.0} MB for pieces of {:.0} MB (the rest is gaps, VICTORY_ASK_GAP_MB)",
        period().as_millis(),
        s[STAMPED] / frames,
        s[POISONED] / frames,
        s[ASKS] / frames,
        s[PIECES] / frames,
        s[COVERED] / frames,
        100.0 * s[COVERED] / s[PIECES].max(1.0),
        s[PASSES] / frames,
        s[IDLE] / frames,
        s[RUNS_ASKED] / frames,
        s[CALLS] / frames,
        s[REFUSED] / frames,
        s[MICROS] / 1000.0 / frames,
        s[FOUND] / frames,
        mb(s[WALKED]) / frames,
        mb(s[WANTED]) / frames,
    );
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bench;

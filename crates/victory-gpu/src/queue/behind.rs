//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// What stands between an entry and its going ([`Work::gate`]).
pub(super) enum Gate<A> {
    /// Nothing: it goes when the line is looked at.
    Go,
    /// It goes if the ask is met ([`Work::met_now`]); if it is not, this is why.
    Met(A, &'static str),
    /// Something else is needed: this.
    No(&'static str),
}

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// What it is, for the counts of why stage A was not offered the first of the line ([`no_next`]).
    fn kind(&self) -> &'static str {
        "an entry"
    }
    /// What it takes for it to go by itself the next time the line is looked at, whatever else is done first, and without
    /// anything the submission behind it on its queue depends on beyond its going (a signal; a wait that is met now). Asked
    /// of what stands before a submission on its queue ([`Lane::look_ahead`], `VICTORY_STAGE_A_LOOKAHEAD`).
    fn gate(&self) -> Gate<Self::Ask> {
        Gate::No("an entry of its queue stands before it")
    }
    /// [`Work::met`] for the look ahead: without a wait for the card, which the lane's own look may make.
    fn met_now(ask: &Self::Ask) -> bool {
        Self::met(ask)
    }
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// What the lane is idle for while this stands first in the line and is not free to go (the lane's waits, the idle kinds).
    fn idle_wait(&self) -> crate::host::waits::Wait {
        crate::host::waits::Wait::IdleGate
    }
    /// The lane is idle at this, not free to go: whatever it waits for may be done first (`VICTORY_LIST_URGENT`).
    fn hurry(&self) {}
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// What it was taking along stops: nothing more of its queue is in the line.
    fn none_left(&self) {}
    /// Asked as it comes into the line: the number of a round of the heaps'
    /// records that began after it will have seen what the title wrote
    /// before its call (0: none was asked).
    fn round(&self) -> u64 {
        0
    }
    /// Asked as a submission comes into the line (the title's call has been made, and every write it made for it):
    /// the ticket the write watch asked ahead is compared with (`VICTORY_ASK_AHEAD`; 0: none, it asks for itself).
    fn stamp(&self) -> u64 {
        0
    }
    /// Whether it makes what stands behind it in its queue wait for something that is not the line's own order, which
    /// the title's threads may do after its call (a fence, a memory value): a submission behind it takes no stamp.
    fn waits(&self) -> bool {
        false
    }
    /// What the entry that is done after the one being done now is, as the
    /// addresses of its host lists in the order they run, if it is a
    /// submission whose lists are known ([`pipeline_prepare`]).
    fn peek(&self) -> Option<Vec<usize>> {
        None
    }
    /// Where the parts of a submission that stands for several begin in what [`Work::peek`] says (none for one).
    fn parts(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Called with the queue it is the line's entry of, just before it is done
    /// (or, joined, just before the submission that took it along).
    fn seen(&self, _queue: usize) {}
    /// Whether it goes before older entries of other queues once it is free to go (`VICTORY_FENCE_FAST`, `bits`): 1 for
    /// the cheap ones that move a queue on (a signal, a wait), 2 for the entries of the queue the title runs beside the
    /// graphics queue. Never before an older entry of its own queue: only the first of each queue is asked.
    fn early(&self, _queue: usize, _bits: u64) -> u8 {
        0
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
}

struct Entry<W> {
    number: u64,
    queue: usize,
    /// What [`Work::round`] said when it came in.
    round: u64,
    /// What [`Work::stamp`] said when it came in (0: none), and for a group, with what it took along ([`join`]).
    stamp: u64,
    /// Runs counted for it that came into it ahead of its turn ([`Lane::prefold_with`]): they are not entries any more.
    along: usize,
    /// It took along what it could ahead of its turn and is prepared as it is: nothing more is taken into it.
    prepared: bool,
    what: W,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// The queue of an entry [`Lane::prefold_with`] has taken out of the line for a moment, to take along what it can: it
    /// holds its queue as the one being done does (a thread that gives that queue something meanwhile puts it in the line).
    held: Option<usize>,
    /// The number of the entry [`Lane::prefold_with`] named last, for [`Lane::deeper_entry`].
    named: Option<u64>,
    /// Whether that entry was named past an older submission or present that is held (`VICTORY_STAGE_A_PICK`): the entry
    /// after it is not the one the lane does after it, so nothing is named after it.
    named_past: bool,
    /// An entry named past an older one that is held, until the lane does it: no other submission or present is done
    /// before it (`step`), whatever the older one is freed by meanwhile. Its stage A has its number already.
    pinned: Option<u64>,
}

thread_local! {
    /// On our thread, while it does an entry: the stamp it came into the line with, and what it took along (0: none).
    static STAMP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// On our thread, while it does an entry: the round of the heaps' records
    /// asked for it (and for what was taken along with it), 0 if none.
    static ROUND: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// On our thread, while it does an entry (a thread of the title that submits by itself is not the thread of the line).
    static DOING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// On our thread, while it does an entry: the host lists of the entry
    /// that comes next of its queue, as addresses, if it is a submission.
    static AHEAD: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
}

/// The host lists of the submission that comes next after the one being
/// prepared (taken: asked once), as addresses valid until our thread has
/// done with the entry it is at: nothing but our thread takes an entry out
/// of the line or changes what it holds.
pub(super) fn take_ahead() -> Option<Vec<usize>> {
    AHEAD.with(|a| a.borrow_mut().take())
}

/// Puts back what [`take_ahead`] took (a submission prepared in two halves
/// gives it to the second).
pub(super) fn restore_ahead(ahead: Option<Vec<usize>>) {
    AHEAD.with(|a| *a.borrow_mut() = ahead);
}

/// Whether the refreshes of the submission that comes next are begun, by a
/// thread of ours, while the one being prepared is sent
/// (`VICTORY_PIPELINE_PREPARE=1`; off by default): see `crate::host`.
pub(super) fn pipeline_prepare() -> bool {
    #[cfg(test)]
    if FORCE_PIPELINE.load(Relaxed) {
        return true;
    }
    // (May change while the title runs, `VICTORY_AB`: what it asks of the item at hand is read once, and the refreshes
    // begun stay joined, `crate::host::prefetch::join`.) Stage A is the same thread, begun earlier.
    let asked = crate::ab::live_flag!("VICTORY_PIPELINE_PREPARE");
    asked || stage_a()
}

/// Whether the next submission's refreshes are offered before the steps of the one being prepared, for the copies it
/// does nothing to (`VICTORY_STAGE_A=1`; off by default; it takes the refreshes of [`pipeline_prepare`] with it):
/// see `crate::host::prefetch`.
pub(super) fn stage_a() -> bool {
    #[cfg(test)]
    if FORCE_STAGE_A.load(Relaxed) {
        return true;
    }
    // (May change while the title runs, `VICTORY_AB`: read once for an item at hand, and what was offered stays joined.)
    crate::ab::live_flag!("VICTORY_STAGE_A")
}

/// Whether the next submission's whole preparing before its lists go to the card is done by a thread of ours while the
/// one before is sent (`VICTORY_STAGE_A_STEPS=1`, with [`stage_a`]; off by default): see `crate::host::front`.
pub(super) fn stage_front() -> bool {
    crate::ab::live_flag!("VICTORY_STAGE_A_STEPS")
}

/// While our thread does an entry: the first of the line, if it is a submission of the same queue, takes along what
/// it can (as it would when its turn came) and is named: its number, its host lists and where its parts begin.
/// Nothing more is taken into it after this ([`Lane::prefold_with`]).
pub(super) fn prefold() -> Option<(u64, Vec<usize>, Vec<usize>)> {
    if !DOING.get() {
        no_next("asked off the thread of the line");
        return None;
    }
    LANE.prefold_with(lookahead())
}

/// Whether the submission that is done next is named past what stands before it in the line (`VICTORY_STAGE_A_LOOKAHEAD=1`,
/// with `VICTORY_STAGE_A_STEPS`; off by default): the oldest submission of the line, whatever queue it is of, and not only
/// the first of the line when that is of the queue being done ([`Lane::prefold_with`]). Read once for each naming; what was
/// named stays what the lane does next whatever the switch says after (the lane's choice does not read it).
pub(super) fn lookahead() -> bool {
    crate::ab::live_flag!("VICTORY_STAGE_A_LOOKAHEAD")
}

/// Whether, when the oldest submission of the line is held (a wait that is not met, lists not translated), the one named is the
/// submission the lane does next instead, pinned (`VICTORY_STAGE_A_PICK=1`, with the look ahead; off by default). Read once for
/// each naming.
pub(super) fn pick() -> bool {
    lookahead() && crate::ab::live_flag!("VICTORY_STAGE_A_PICK")
}

/// Why nothing is named when a present stands before the submission in the line: on its own queue (the lane would stand at
/// the present job, which waits for frame pacing and the card), or on another queue.
const PRESENT_OWN: &str = "a submission stands behind a present of its queue";
const PRESENT_BEFORE: &str = "a present of another queue stands before the submission in the line";
/// Why nothing is named when the lists of the submission at hand are not translated yet.
const NOT_TRANSLATED: &str = "the first of the line is a submission whose lists are not translated yet";

/// Since the last frame-rate line: times the oldest submission was held and another queue had one the lane would do next
/// (what `VICTORY_STAGE_A_PICK` would have named, counted when it is off).
static POSSIBLE: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions named by [`prefold`]: in all, those that were not the first of the line,
/// those that were of another queue than the one being done, and those with signals or met waits of their own queue before them.
static NAMED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    /// On our thread, while it does a present: the submission it offers to stage A is named from the present's own submission
    /// to the host (the copy to the back buffer), after the present has its number.
    static IN_PRESENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn named(at: usize, other_queue: bool, own: bool, past: bool) {
    NAMED[0].fetch_add(1, Relaxed);
    NAMED[1].fetch_add(u64::from(at > 0), Relaxed);
    NAMED[2].fetch_add(u64::from(other_queue), Relaxed);
    NAMED[3].fetch_add(u64::from(own), Relaxed);
    NAMED[4].fetch_add(u64::from(IN_PRESENT.get()), Relaxed);
    NAMED[5].fetch_add(u64::from(past), Relaxed);
}

/// What [`named`] counted since the last call: named, past other entries, of another queue, past entries of its own queue,
/// named while the lane was at a present, named past an older submission or present that is held (pinned), and (counted when
/// the pick is off) the times the oldest submission was held and the pick would have named another.
pub(super) fn named_taken() -> [u64; 7] {
    let mut out: [u64; 7] = [0; 7];
    for (i, n) in NAMED.iter().enumerate() {
        out[i] = n.swap(0, Relaxed);
    }
    out[6] = POSSIBLE.swap(0, Relaxed);
    out
}

/// Since the last frame-rate line: why [`prefold`] named no submission, by reason.
static NO_NEXT: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

fn no_next(why: &'static str) {
    let mut all = NO_NEXT.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|w| w.0 == why) {
        Some(w) => w.1 += 1,
        None => all.push((why, 1)),
    }
}

/// The reasons [`prefold`] named no submission since the last call, and how many times each.
pub(super) fn no_next_taken() -> Vec<(&'static str, u64)> {
    std::mem::take(&mut *NO_NEXT.lock().unwrap_or_else(|e| e.into_inner()))
}

/// While our thread does an entry and [`prefold`] named the first of the line: the host lists of the entry after it of
/// the same queue, if that is a submission whose lists are known (`VICTORY_STAGE_A_DEEP`), for the refreshes of its
/// copies to begin while the first of the line is prepared. It is not taken along or marked: it stays as it is.
pub(super) fn deeper() -> Option<Vec<usize>> {
    if !DOING.get() {
        return None;
    }
    LANE.deeper()
}

/// [`deeper`] with the entry's number (`VICTORY_STAGE_A_FRONT2`: what was done for it is told by its number).
pub(super) fn deeper_entry() -> Option<(u64, Vec<usize>)> {
    if !DOING.get() {
        return None;
    }
    LANE.deeper_entry_with(lookahead())
}

/// While our thread does an entry and [`prefold`] named a submission with the look ahead: the one after it, named, taken
/// along into and marked prepared ([`Lane::prefold_after`]).
pub(super) fn prefold_after() -> Option<(u64, Vec<usize>, Vec<usize>)> {
    if !DOING.get() {
        return None;
    }
    LANE.prefold_after()
}

/// Tests: stage A's question answers yes.
#[cfg(test)]
static FORCE_STAGE_A: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests: the pipeline's questions answer yes.
#[cfg(test)]
static FORCE_PIPELINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The round of the heaps' records asked for ahead for what our thread does
/// now ([`Work::round`]); 0 if none, or if not on our thread.
pub(super) fn round() -> u64 {
    ROUND.get()
}

/// The stamp ([`Work::stamp`]) of what our thread does now, 0 if none, or if not on our thread.
pub(super) fn stamp() -> u64 {
    STAMP.get()
}

/// Whether a round of the heaps' records is asked for as a submission comes
/// into the line (`VICTORY_HEAPS_EARLY`; on by default since integ41d, `=0` turns it off): it is made while
/// the thread prepares what is before it, and the submission's own preparing
/// waits for it at its end as for one begun then. Not for one that waited
/// for flights ([`crate::host`] begins another after the wait).
pub(super) fn heaps_early() -> bool {
    // (With `VICTORY_HEAP_FENCE` the round is asked for here too: the card's queue waits for it, and the sooner it is asked
    // the sooner it ends.)
    heaps_early_switch() || crate::descriptor::fence_on()
}

/// The state of `VICTORY_HEAPS_EARLY` itself (on unless `=0`), for the line that says what is on by default.
pub(super) fn heaps_early_switch() -> bool {
    crate::ab::live_flag_on!("VICTORY_HEAPS_EARLY")
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                held: None,
                named: None,
                named_past: false,
                pinned: None,
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        let round = what.round();
        let stamp = if what.runs() {
            // (A fence or a memory value the queue waits for may be signalled by the title after its call: what it wrote
            // then is what the submission behind it reads.)
            // (An entry that waits stays in the line until it is met: it is never the one being done.)
            let stamp = what.stamp();
            if stamp != 0 && state.items.iter().any(|e| e.queue == queue && e.what.waits()) {
                crate::watch::preask::poisoned();
                0
            } else {
                stamp
            }
        } else {
            0
        };
        state.items.push_back(Entry { number, queue, round, stamp, along: 0, prepared: false, what });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.held == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        self.drain_with(|| crate::degrade::begin(crate::degrade::Site::Drain));
    }

    /// [`Lane::drain`] with the start of its bounded wait given. `true`: the wait ran out or was refused.
    fn drain_with(&self, begin: impl FnOnce() -> crate::degrade::Start) -> bool {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() && state.held.is_none() {
            return false;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        // Bounded (`crate::degrade`): a lane that is stuck inside a call of the card's or the system's would hold the
        // title's thread here for as long as it stands, and the title ends itself after 30 s without a frame.
        crate::degrade::wait_while_with(begin, &self.moved, state, |s| s.served < ticket).1
    }

    /// Waits until at most `most` presents are in the line, as long as the bound allows (`crate::degrade`): a lane
    /// that does not move leaves the present to go on with more in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        self.wait_presents_with(most, || crate::degrade::begin(crate::degrade::Site::PresentLine));
    }

    /// [`Lane::wait_presents`] with the start of its bounded wait given. `true`: the wait ran out or was refused.
    fn wait_presents_with(&self, most: usize, begin: impl FnOnce() -> crate::degrade::Start) -> bool {
        let state = self.lock();
        crate::degrade::wait_while_with(begin, &self.moved, state, |s| s.presents > most).1
    }

    /// Waits until at most `most` presents are in the line, as long as it takes (the way without the line is next).
    #[cfg(feature = "diagnostics")]
    pub(super) fn wait_presents_all(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something, as long as the bound allows
    /// (`crate::degrade`).
    pub(super) fn wait_runs(&self, most: usize) {
        let state = self.lock();
        let _ = crate::degrade::wait_while(crate::degrade::Site::RunsLine, &self.moved, state, |s| s.runs > most && s.served < s.asked);
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if state.items.is_empty() {
                        let began = Instant::now();
                        // (Waiting for a job is not spun at: `VICTORY_PARK_SPIN_US`.)
                        #[cfg(feature = "diagnostics")]
                        let _idle = crate::parks::idle();
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                        let idle_ns = began.elapsed().as_nanos() as u64;
                        crate::host::waits::idle(crate::host::waits::Wait::IdleTitle, idle_ns);
                        super::ahead::idle(idle_ns);
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours (what it stands at is counted: the lists not translated, a fence, a value).
                        let stands = state.items.front().map_or(crate::host::waits::Wait::IdleGate, |e| e.what.idle_wait());
                        if stands == crate::host::waits::Wait::IdleTranslate && urgent() {
                            if let Some(first) = state.items.front() {
                                first.what.hurry();
                            }
                        }
                        let began = Instant::now();
                        #[cfg(feature = "diagnostics")]
                        let _idle = crate::parks::idle();
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        let idle_ns = began.elapsed().as_nanos() as u64;
                        crate::host::waits::idle(stands, idle_ns);
                        super::ahead::idle(idle_ns);
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            crate::sched::lane_sync();
            crate::lane7::lane_sync();
            #[cfg(feature = "diagnostics")]
            crate::parks::lane_sync();
            self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let (number, queue, round, stamp, runs) = (entry.number, entry.queue, entry.round, entry.stamp, usize::from(entry.what.runs()));
        let parts = entry.what.unfold();
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, round, stamp, along: 0, prepared: false, what });
        }
    }

    /// What follows `entry` in its queue, if that can go with it: taken along, as
    /// [`Work::take_along`] says. How many submissions that was.
    /// Looking from place `from` of the line on (the entry is out of it: what stands there is what stood behind it).
    fn gather(&self, entry: &mut Entry<W>, from: usize, limit: u64) -> usize {
        let mut added = 0;
        while entry.what.runs() {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().enumerate().skip(from).find(|(_, e)| e.queue == entry.queue && e.number < limit);
                let at = at.map(|(at, _)| at);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                entry.what.none_left();
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                let mut state = self.lock();
                if free {
                    Self::unfold(&mut state, at, next);
                    continue;
                }
                state.items.insert(at, next);
                break;
            }
            // (One that took others along ahead of its turn is not taken along itself: its count would be lost.)
            if next.along > 0 || next.prepared {
                self.lock().items.insert(at, next);
                break;
            }
            let Entry { number, queue, round, stamp, along, prepared, what } = next;
            let submission = what.runs();
            match entry.what.take_along(what) {
                Ok(run) => {
                    added += usize::from(run);
                    entry.round = entry.round.max(round);
                    if submission {
                        entry.stamp = crate::watch::preask::join(entry.stamp, stamp);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, round, stamp, along, prepared, what });
                    break;
                }
            }
        }
        added
    }

    /// While the entry being done is, the submission that is done next takes along what it can, as it will when its turn
    /// comes (what comes in by then is not taken: it is marked `prepared`), so that what it is is known: its number, the
    /// host lists it will run (as [`Work::peek`] says) and where its parts begin. It stays at its place.
    ///
    /// Without `look` that is the first of the line, if it is a submission of the queue being done. With it (`VICTORY_STAGE_A_LOOKAHEAD`)
    /// it is [`Lane::look_ahead`]: the oldest submission of the line, past waits, signals and presents of other queues, and
    /// past signals and waits that are met on its own.
    fn prefold_with(&self, look: bool) -> Option<(u64, Vec<usize>, Vec<usize>)> {
        self.prefold_picking(look, look && pick())
    }

    /// [`Lane::prefold_with`]; with `pick` the submission the lane does next when the oldest is held, pinned
    /// ([`Lane::look_ahead_with`]).
    fn prefold_picking(&self, look: bool, pick: bool) -> Option<(u64, Vec<usize>, Vec<usize>)> {
        let mut past = false;
        let (mut entry, at, limit) = loop {
            // (Before the lane's lock: it asks the host.)
            let looked = if look {
                match self.look_ahead_with(pick) {
                    Ok((at, older)) => {
                        past = older;
                        Some(at)
                    }
                    Err(why) => {
                        if !pick && self.look_ahead_with(true).is_ok() {
                            POSSIBLE.fetch_add(1, Relaxed);
                        }
                        no_next(why);
                        return None;
                    }
                }
            } else {
                None
            };
            let mut state = self.lock();
            let queue = state.running?;
            let at = if let Some(at) = looked {
                at
            } else {
                let Some(first) = state.items.front() else {
                    no_next("the line is empty");
                    return None;
                };
                if first.queue != queue {
                    no_next("the first of the line is of another queue");
                    return None;
                }
                0
            };
            let first = &state.items[at];
            if first.what.folded() {
                // A submission whose lists were translated since it came in stands for its parts until someone unfolds it
                // ([`Lane::gather`] does when an entry begins; the title's threads put in entries all the while this
                // one is prepared): unfolded here, as it would be when its turn comes, or it would never be known.
                let ask = first.what.ask();
                drop(state);
                if !ask.is_none_or(|ask| W::met(&ask)) {
                    no_next("the first of the line is a submission whose lists are not translated yet");
                    return None;
                }
                let mut state = self.lock();
                let entry = state.items.remove(at)?;
                Self::unfold(&mut state, at, entry);
                continue;
            }
            if !first.what.runs() {
                no_next(first.what.kind());
                return None;
            }
            if first.what.peek().is_none() {
                no_next("the first of the line is a submission whose lists are not known");
                return None;
            }
            let entry = state.items.remove(at)?;
            state.held = Some(entry.queue);
            state.named = Some(entry.number);
            state.named_past = past;
            break (entry, at, state.next);
        };
        // (The queue stays `running`, or `held`: a thread that gives it something meanwhile puts it in the line.)
        if !entry.prepared {
            // (What stands before it on its queue stays where it is, and goes first: it is not taken along.)
            entry.along += self.gather(&mut entry, at, limit);
            entry.prepared = true;
        }
        let found = entry.what.peek().map(|lists| (entry.number, lists, entry.what.parts()));
        let mut state = self.lock();
        let queue = entry.queue;
        // (Before it, `at` entries stand, so the counts are of what stands before it.)
        let own = state.items.iter().take(at).any(|e| e.queue == queue);
        // Past an older submission that is held: the lane does this one first, whatever frees the older one before.
        if found.is_some() && past {
            state.pinned = Some(entry.number);
        }
        state.items.insert(at, entry);
        state.held = None;
        let other_queue = state.running.is_some_and(|running| running != queue);
        drop(state);
        if found.is_some() {
            named(at, other_queue, own, past);
        }
        found
    }

    /// While the entry [`Lane::prefold_with`] named last (E1, with the look ahead) is prepared and stands at its place: names
    /// the submission the lane does right after it (E2), takes along what follows it, marks it prepared and says what it is
    /// (its number, the host lists it will run and where its parts begin), exactly as [`Lane::prefold_with`] would name it were
    /// E1 out of the line: E2 is the next submission of the line after E1, and what stands before it on its own queue, but for
    /// E1, is a signal or a wait that is met now (a present, a submission that is not known, a wait that is not met name
    /// nothing: the lane would not do E2 next, or its lists would not be known). Nothing between E1 and E2 is a submission
    /// (E2 is the first that is), so no other submission goes in between; and E2 is prepared, so nothing more is taken into
    /// it and the lists named are the lists it runs (`VICTORY_STAGE_A_WHOLE` does their steps before it is done).
    pub(super) fn prefold_after(&self) -> Option<(u64, Vec<usize>, Vec<usize>)> {
        let (mut entry, at, limit) = loop {
            let (at, gates) = {
                let state = self.lock();
                let Some(named) = state.named else {
                    return None;
                };
                let Some(first) = state.items.iter().position(|e| e.prepared && e.number == named) else {
                    return None;
                };
                if state.named_past {
                    // (Named past an older entry that is held: what the lane does after it is not the next in the line.)
                    drop(state);
                    no_next("the submission named is past an older one that is held");
                    return None;
                }
                let Some(after) = state.items.iter().skip(first + 1).position(|e| e.what.runs()) else {
                    drop(state);
                    no_next("no submission stands after the one named");
                    return None;
                };
                let at = first + 1 + after;
                let queue = state.items[at].queue;
                let mut gates = Vec::new();
                let mut held_back = None;
                for (i, before) in state.items.iter().enumerate().take(at) {
                    if i == first {
                        continue;
                    }
                    if before.queue != queue {
                        // (A present of another queue between E1 and E2: see `look_ahead`.)
                        if i > first && before.what.shows() {
                            held_back = Some(PRESENT_BEFORE);
                            break;
                        }
                        continue;
                    }
                    match before.what.gate() {
                        Gate::Go => {}
                        Gate::Met(ask, why) => gates.push((ask, why)),
                        Gate::No(why) => {
                            held_back = Some(why);
                            break;
                        }
                    }
                }
                if let Some(why) = held_back {
                    drop(state);
                    no_next(why);
                    return None;
                }
                (at, gates)
            };
            // (Without the lane's lock: the answer may be the host's, as in `look_ahead`. Nothing but this thread takes an entry
            // out of the line and what comes in goes to the end, so the entry is where it was.)
            if let Some((_, why)) = gates.iter().find(|(ask, _)| !W::met_now(ask)) {
                no_next(why);
                return None;
            }
            let state = self.lock();
            let first = &state.items[at];
            if first.what.folded() {
                // (A submission whose lists were translated since: unfolded here, as when its turn comes.)
                let ask = first.what.ask();
                drop(state);
                if !ask.is_none_or(|ask| W::met(&ask)) {
                    no_next("the submission after the one named is one whose lists are not translated yet");
                    return None;
                }
                let mut state = self.lock();
                let entry = state.items.remove(at)?;
                Self::unfold(&mut state, at, entry);
                continue;
            }
            if !first.what.runs() || first.what.peek().is_none() {
                let why = if first.what.runs() { "the submission after the one named has lists that are not known" } else { first.what.kind() };
                drop(state);
                no_next(why);
                return None;
            }
            let mut state = state;
            let entry = state.items.remove(at)?;
            state.held = Some(entry.queue);
            break (entry, at, state.next);
        };
        if !entry.prepared {
            entry.along += self.gather(&mut entry, at, limit);
            entry.prepared = true;
        }
        let found = entry.what.peek().map(|lists| (entry.number, lists, entry.what.parts()));
        let mut state = self.lock();
        state.items.insert(at, entry);
        state.held = None;
        found
    }

    /// The place in the line of the submission that is done after the one being done now, if that can be known: the oldest
    /// entry of the line that is a submission (the lane takes the oldest of the first entries of its queues that is free to
    /// go, so no other submission can go before it, nor can an entry that is not one change that: a submission stands
    /// behind the first of its queue and is younger), when everything that stands before it **on its own queue** is a
    /// signal or a wait that is met now (such an entry goes first, by itself, and the submission after it; one that is not
    /// met would hold its queue for the time the card or the CPU takes, and any younger submission of another queue would go
    /// first in the meantime: the order cannot be told). The entries of other queues before it are waits that are not met
    /// and signals: none of them is a submission; **a present of any queue before it names nothing** (the present's own
    /// submission to the host takes the next number and the stage A that was done: `look_ahead_with`). If not, why. The place
    /// does not change while our thread is at an entry: nothing but it takes an entry out of the line, and what comes in goes
    /// to the end.
    fn look_ahead(&self) -> Result<usize, &'static str> {
        self.look_ahead_with(false).map(|(at, _)| at)
    }

    /// [`Lane::look_ahead`]; with `pick` (`VICTORY_STAGE_A_PICK`) the submission the lane does next *given what is met now*
    /// when the oldest submission stands behind something that holds its queue (a wait that is not met, lists not translated
    /// yet): the oldest submission of a queue that is clear, which is what [`Lane::step`] does while the older one is held
    /// (it takes the oldest of the first entries that are free to go). That is only so while the older one stays held, which
    /// the card or the CPU may end at any time, so the second answer says whether the one named is **past an older
    /// submission** and has to be pinned ([`State::pinned`]): the lane then does it first whatever else becomes free.
    /// A present before it, of any queue, names nothing in either mode.
    fn look_ahead_with(&self, pick: bool) -> Result<(usize, bool), &'static str> {
        enum Seen<A> {
            Go,
            Met(A, &'static str),
            No(&'static str),
            Present,
            Run(Option<A>),
        }
        // What the line holds, oldest first, as the lane's lock shows it (what is asked of the host comes after).
        let (line, own_after) = {
            let state = self.lock();
            if !state.items.iter().any(|e| e.what.runs()) {
                return Err(if state.items.is_empty() { "the line is empty" } else { "no submission is in the line" });
            }
            let line: Vec<(usize, Seen<W::Ask>)> = state
                .items
                .iter()
                .map(|e| {
                    let seen = if e.what.shows() {
                        Seen::Present
                    } else if e.what.runs() {
                        Seen::Run(if e.what.folded() { e.what.ask() } else { None })
                    } else {
                        match e.what.gate() {
                            Gate::Go => Seen::Go,
                            Gate::Met(ask, why) => Seen::Met(ask, why),
                            Gate::No(why) => Seen::No(why),
                        }
                    };
                    (e.queue, seen)
                })
                .collect();
            // (For the reason a present is counted under: whether a submission of its own queue stands behind it.)
            let own_after: Vec<bool> = (0..line.len())
                .map(|i| state.items.iter().skip(i + 1).any(|e| e.queue == state.items[i].queue && e.what.runs()))
                .collect();
            (line, own_after)
        };
        // (Without the lane's lock: the answer may be the host's, as in `step`.)
        let mut held: Vec<(usize, &'static str)> = Vec::new();
        let mut older = false;
        let mut first_held: Option<&'static str> = None;
        for (at, (queue, seen)) in line.iter().enumerate() {
            if let Some(&(_, why)) = held.iter().find(|h| h.0 == *queue) {
                // Behind something that holds its queue: a submission or a present here is an older one that is held (it may
                // go before the one named once what holds it is met, so without a pin nothing is named).
                if matches!(seen, Seen::Run(_) | Seen::Present) {
                    older = true;
                    if !pick {
                        return Err(why);
                    }
                }
                continue;
            }
            match seen {
                Seen::Go => {}
                Seen::Met(ask, why) => {
                    if !W::met_now(ask) {
                        first_held.get_or_insert(*why);
                        held.push((*queue, *why));
                    }
                }
                Seen::No(why) => {
                    first_held.get_or_insert(*why);
                    held.push((*queue, *why));
                }
                Seen::Present => {
                    return Err(if own_after[at] { PRESENT_OWN } else { PRESENT_BEFORE });
                }
                Seen::Run(Some(ask)) if !W::met(ask) => {
                    // Lists not translated yet: held until they are, and the submission's place is not known.
                    first_held.get_or_insert(NOT_TRANSLATED);
                    held.push((*queue, NOT_TRANSLATED));
                    older = true;
                    if !pick {
                        return Err(NOT_TRANSLATED);
                    }
                }
                Seen::Run(_) => return Ok((at, older)),
            }
        }
        Err(first_held.unwrap_or("no submission is in the line"))
    }

    /// While the entry being done is, and the first of the line is the one [`Lane::prefold_with`] named (a submission of the
    /// same queue, marked `prepared`): what the next entry of that queue after it is, as the addresses of its host lists
    /// in the order they run, if it is a submission whose lists are known. Nothing is taken or marked.
    pub(super) fn deeper(&self) -> Option<Vec<usize>> {
        self.deeper_entry().map(|entry| entry.1)
    }

    /// [`Lane::deeper`] with the number of the entry.
    pub(super) fn deeper_entry(&self) -> Option<(u64, Vec<usize>)> {
        self.deeper_entry_with(false)
    }

    /// [`Lane::deeper_entry`]; with `look` also when the entry named is not the first of the line ([`Lane::prefold_with`]).
    pub(super) fn deeper_entry_with(&self, look: bool) -> Option<(u64, Vec<usize>)> {
        let state = self.lock();
        let queue = state.running?;
        let first = state.items.front()?;
        if first.prepared && first.queue == queue {
            let next = state.items.iter().skip(1).find(|e| e.queue == queue)?;
            if next.what.folded() || !next.what.runs() {
                return None;
            }
            return next.what.peek().map(|lists| (next.number, lists));
        }
        // The one named past other entries ([`Lane::prefold_with`]): the entry after it is the next submission of the line
        // (the lane does the oldest that is free to go; whichever queue it is of).
        if !look {
            return None;
        }
        if state.named_past {
            return None;
        }
        let at = state.items.iter().position(|e| e.prepared && Some(e.number) == state.named)?;
        let next = state.items.iter().skip(at + 1).find(|e| e.what.runs())?;
        if next.what.folded() {
            return None;
        }
        next.what.peek().map(|lists| (next.number, lists))
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        self.step_with(limit, fast())
    }

    fn step_with(&self, limit: u64, bits: u64) -> bool {
        let mut phase = crate::crit::phase(crate::crit::p::STEP);
        // Each queue's first entry, oldest first, and whether the pin holds it back.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool, bool, u8)> = Vec::new();
        // (`VICTORY_FENCE_FAST`: which of the first entries of the queues go before older ones of other queues.)
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        // Whether an entry is pinned (named past an older one that is held) and waits for its turn.
        let mut pinned = false;
        {
            let mut state = self.lock();
            if let Some(number) = state.pinned {
                // (The pinned one is done, or was taken out of the line some other way: nothing is pinned.)
                if state.items.iter().any(|e| e.number == number) {
                    pinned = true;
                } else {
                    state.pinned = None;
                }
            }
            let only = state.pinned;
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    // What calls the host (a submission, a present) other than the pinned one waits for it.
                    let held = only.is_some_and(|n| e.number != n && ((e.what.runs() && !e.what.folded()) || e.what.shows()));
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows(), held, e.what.early(e.queue, bits)));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let free = |(number, _, ask, shows, held, _): &(u64, usize, Option<W::Ask>, bool, bool, u8)| {
            !held
                && match ask {
                    Some(ask) => W::met(ask),
                    // A present comes behind everything given before it.
                    None => !shows || *number == first || !super::forces(),
                }
        };
        // The oldest first of the entries that go ahead of older ones (`VICTORY_FENCE_FAST`), then the oldest.
        let ahead = if bits != 0 && heads.iter().any(|h| h.5 != 0) { heads.iter().find(|h| h.5 != 0 && free(*h)) } else { None };
        let ready = ahead.or_else(|| heads.iter().find(|h| free(*h)));
        if let Some(head) = ahead {
            if head.0 != first {
                FAST[usize::from(head.5)].fetch_add(1, Relaxed);
            }
        }
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                if folded {
                    return false;
                }
                // (A pinned entry is done first, by a look that comes with it, and what is held back for it is not forced.)
                if pinned {
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    return false;
                }
                (first, true)
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            if state.pinned == Some(entry.number) {
                state.pinned = None;
            }
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()) + entry.along);
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let mut state = self.lock();
            state.running = None;
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            Self::unfold(&mut state, at, entry);
            drop(state);
            self.moved.notify_all();
            return true;
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.) Not for what
        // was taken along ahead of its turn, and is being prepared as it is
        // (`VICTORY_STAGE_A`).
        if !forced && !entry.prepared {
            runs += self.gather(&mut entry, 0, limit);
        }
        ROUND.set(entry.round);
        STAMP.set(entry.stamp);
        let ahead = if pipeline_prepare() {
            // (Its place does not change before our thread is done with this
            // one; only titles' threads add to the end.)
            // (With the look ahead: the submission stage A will be offered, which is not always the next of this queue.)
            let named = if lookahead() {
                self.look_ahead_with(pick()).ok().and_then(|(at, _)| self.lock().items.get(at).and_then(|e| e.what.peek()))
            } else {
                None
            };
            named.or_else(|| self.lock().items.iter().find(|e| e.queue == entry.queue).and_then(|e| e.what.peek()))
        } else {
            None
        };
        AHEAD.with(|a| *a.borrow_mut() = ahead);
        DOING.set(true);
        entry.what.seen(entry.queue);
        let stamped = crate::crit::lane_job();
        phase.next(crate::crit::p::JOB);
        entry.what.go(forced);
        phase.next(crate::crit::p::STEP);
        crate::crit::lane_job_end(stamped);
        DOING.set(false);
        AHEAD.with(|a| a.borrow_mut().take());
        ROUND.set(0);
        STAMP.set(0);
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(usize, u64)>),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
        // When the title's call put it in the line.
        Instant,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn idle_wait(&self) -> crate::host::waits::Wait {
        match self {
            Job::Lists(..) => crate::host::waits::Wait::IdleTranslate,
            _ => crate::host::waits::Wait::IdleGate,
        }
    }

    fn hurry(&self) {
        if let Job::Lists(_, recordings) = self {
            crate::list::thin::hurry(recordings);
        }
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => {
                crate::fence::completed(fence as This) >= value
                    || (fast() & FAST_WAIT != 0 && crate::host::precise::signalled(fence, value))
            }
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn gate(&self) -> Gate<Ask> {
        match self {
            &Job::Wait(fence, value) => {
                Gate::Met(Ask::Wait(fence, value), "a submission stands behind a wait for a fence that is not met")
            }
            Job::Value(wait) => {
                Gate::Met(Ask::Value(*wait), "a submission stands behind a wait for a memory value that is not met")
            }
            Job::Signal(..) => Gate::Go,
            Job::Present(..) => Gate::No("a submission stands behind a present of its queue"),
            Job::Run(..) | Job::Joined(..) | Job::Lists(..) => Gate::No("a submission stands behind a submission"),
        }
    }

    fn met_now(ask: &Ask) -> bool {
        match ask {
            // (The lane's own look, `met`, may wait for the card for a value: `late_met`. This one does not, and a "no" is
            // only "not now".)
            Ask::Value(wait) => wait.met() || crate::host::late_met_known(wait) == Some(true),
            _ => Self::met(ask),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Job::Wait(..) => "the first of the line is a wait for a fence",
            Job::Value(..) => "the first of the line is a wait for a memory value",
            Job::Signal(..) => "the first of the line is a signal",
            Job::Present(..) => "the first of the line is a present",
            Job::Run(..) | Job::Joined(..) | Job::Lists(..) => "the first of the line is a submission",
        }
    }

    fn round(&self) -> u64 {
        if self.runs() && heaps_early() { crate::descriptor::ask_round() } else { 0 }
    }

    fn stamp(&self) -> u64 {
        if self.runs() { crate::watch::preask::stamp() } else { 0 }
    }

    fn waits(&self) -> bool {
        matches!(self, Job::Wait(..) | Job::Value(..))
    }

    fn none_left(&self) {
        stopped(STOP_EMPTY);
    }

    fn peek(&self) -> Option<Vec<usize>> {
        match self {
            Job::Run(_, lists, order) | Job::Joined(_, lists, order, ..) => {
                Some(order.iter().map(|&i| std::ptr::from_ref(lists[i].host()) as usize).collect())
            }
            _ => None,
        }
    }

    fn parts(&self) -> Vec<usize> {
        match self {
            Job::Joined(_, _, _, parts, _) => parts.clone(),
            _ => Vec::new(),
        }
    }

    fn seen(&self, queue: usize) {
        match self {
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value {
                    FAST[0].fetch_add(1, Relaxed);
                }
                super::timelines::wait(queue, fence, value)
            }
            Job::Value(wait) => super::timelines::value_wait(queue, wait),
            &Job::Signal(fence, value) => super::timelines::signal(queue, fence, value),
            _ => {}
        }
    }

    fn early(&self, queue: usize, bits: u64) -> u8 {
        if bits & FAST_COMPUTE != 0 && !self.shows() && !matches!(self, Job::Value(..)) && is_compute(queue) {
            return 2;
        }
        if bits & FAST_CHEAP != 0 && matches!(self, Job::Signal(..) | Job::Wait(..)) {
            return 1;
        }
        0
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        let most = ramp_parts(most);
        if most < 2 {
            stopped(STOP_PARTS);
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => (1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                // (Counted by cause; with VICTORY_JOIN_WAITS a write along that covers the place meets it.)
                if !met && !crate::host::precise::value_wait(wait, hosts()) {
                    stopped(STOP_VALUE);
                    return Err(next);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value
                    && !signals.iter().any(|&(f, v)| f == fence && v >= value)
                    && !crate::host::precise::fence_wait(fence, value)
                {
                    stopped(STOP_FENCE);
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                let why = if count >= most {
                    Some(STOP_PARTS)
                } else if lists.1.len() + runs.len() > most_lists {
                    Some(STOP_LISTS)
                } else {
                    use crate::host::NoJoin;
                    let refusal = crate::host::join_refusal(hosts(), &runs);
                    if let Some(no) = refusal {
                        crate::host::precise::refused(no, hosts(), &runs);
                    }
                    refusal.map(|no| match no {
                        NoJoin::CopyOrRun => STOP_STEP,
                        NoJoin::Written => STOP_WRITTEN,
                        NoJoin::WideOnly => STOP_WIDE,
                    })
                };
                if let Some(why) = why {
                    stopped(why);
                    return Err(next);
                }
            }
            Job::Present(..) => {
                stopped(STOP_PRESENT);
                return Err(next);
            }
            Job::Joined(..) | Job::Lists(..) => {
                stopped(STOP_OTHER);
                return Err(next);
            }
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                ramp_grow();
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                match crate::host::host() {
                    Some(host) => {
                        let plan = super::timelines::begin(host, queue, &value_writes(&lists, &order));
                        host.execute_late(lists, order);
                        super::timelines::end(host, plan);
                    }
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                ramp_grow();
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                match crate::host::host() {
                    Some(host) => {
                        let plan = super::timelines::begin(host, queue, &value_writes(&lists, &order));
                        host.execute_parts(lists, order, &parts);
                        super::timelines::end(host, plan);
                    }
                    None => drop(lists),
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    super::timelines::signal(queue, fence, value);
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, overlay, shown, called) => {
                ramp_reset();
                IN_PRESENT.set(true);
                crate::crit::lane_present(shown.frame, false);
                STATS[LAG].fetch_add(called.elapsed().as_micros() as u64, Relaxed);
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    crate::host::waits::timed(crate::host::waits::Wait::Present, || {
                        super::show_planes(&texture.texture, state, over, shown)
                    });
                }
                // (A frame of the lane is over: what it waited for in it goes to the percentiles.)
                IN_PRESENT.set(false);
                crate::host::waits::frame_done();
                super::ahead::frame_over();
                crate::crit::lane_present(shown.frame, true);
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// `VICTORY_FENCE_FAST` (a number; live in the A/B): bit 1, a queue's wait for a fence is met when the signal that sets it
/// stands in the line of the flights in the air (the host runs both of the title's queues on one queue, in the line's
/// order, so what the queue is given next runs after the work the signal stands behind: `host::precise::signalled`),
/// not only when the landing of that work has set the fence; bit 2, a signal or a wait of a queue that is free to go
/// goes before older entries of other queues (it costs nothing and moves its queue on); bit 4, the first entry of the
/// compute queue that is free to go goes before older entries of other queues. Each queue keeps its own order, and an
/// entry whose ask is not met waits as ever.
const FAST_WAIT: u64 = 1;
const FAST_CHEAP: u64 = 2;
const FAST_COMPUTE: u64 = 4;

fn fast() -> u64 {
    fn of(text: Option<&str>) -> u64 {
        text.map(str::trim).and_then(|t| t.parse::<u64>().ok()).unwrap_or(0) & 7
    }
    crate::ab::live_value!("VICTORY_FENCE_FAST", u64, of)
}

/// What `VICTORY_FENCE_FAST` did since the last line: waits done that the fence's value did not meet (the order of the
/// host's queue did, or a present forced them), and the cheap and the compute entries that went before an older entry
/// of another queue (indices 1 and 2 are what [`Work::early`] says).
static FAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether `queue` is the title's compute queue.
fn is_compute(queue: usize) -> bool {
    super::timelines::is_compute(queue)
}

/// Since the last frame-rate line: what ended a submission's taking of the ones behind it along (each submission
/// that was prepared with others in reach ends in one of these): see the constants.
static STOPS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// A wait for a memory value that is not met, and not known to be met by the lists taken along or the flights.
const STOP_VALUE: usize = 0;
/// A wait for a fence that nothing taken along signals.
const STOP_FENCE: usize = 1;
/// The most parts (`VICTORY_JOIN_PARTS`, or the ramp's) were taken.
const STOP_PARTS: usize = 2;
/// The most lists (`VICTORY_JOIN_LISTS`) would be passed.
const STOP_LISTS: usize = 3;
/// The next part copies title memory or has a step of ours.
const STOP_STEP: usize = 4;
/// The next part reads memory that the lists taken along write.
const STOP_WRITTEN: usize = 5;
/// The next part reads memory only a range of 4 MiB or more, declared writable by the lists taken along, covers
/// (what `VICTORY_JOIN_WIDE_MB` would join; counted in diagnostics builds).
const STOP_WIDE: usize = 6;
/// A present.
const STOP_PRESENT: usize = 7;
/// A call whose lists are not translated yet, or parts taken along already.
const STOP_OTHER: usize = 8;
/// Nothing more of the queue was in the line.
const STOP_EMPTY: usize = 9;

fn stopped(why: usize) {
    STOPS[why].fetch_add(1, Relaxed);
}

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Submissions that took fewer parts along than they might have
/// ([`ramp_parts`]).
const RAMPED: usize = 11;
/// Microseconds from the title's present call to the moment our thread did
/// it: how far behind the title the line is (the title may be one frame ahead,
/// `VICTORY_SUBMIT_FRAMES`).
const LAG: usize = 12;

/// How many parts the next submission of the line may take along
/// (`VICTORY_JOIN_RAMP=1`; off by default): after a present only its own,
/// then twice as many for each submission done, up to [`crate::host::joins`]
/// (`VICTORY_JOIN_RAMP_FIRST=<n>`: the first's).
///
/// Why: after the frame's last submission the card stood idle 30 ms (a
/// profile of the window spot: 131.7 to 162.1 ms) while the thread prepared
/// one submission of the next frame's first parts, joined from what was in
/// the line, for 35 ms. Joined parts are all sent when the last of them is
/// prepared; with the card idle, the first part sent alone puts it to work
/// 30 ms sooner, and the rest is prepared while it runs. Later in the frame
/// the card has work in the air and the joins are whole.
static RAMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

fn ramp_first() -> Option<usize> {
    // 0: no ramp. (May change while the title runs, `VICTORY_AB`: `RAMP` is set again at each present, and a value left
    // from before only lets a submission take what the ramp would, up to `most`.)
    fn first(text: Option<&str>) -> usize {
        if text.is_some_and(|v| v == "1") { number("VICTORY_JOIN_RAMP_FIRST").unwrap_or(1).max(1) } else { 0 }
    }
    match crate::ab::live_value!("VICTORY_JOIN_RAMP", usize, first) {
        0 => None,
        n => Some(n),
    }
}

/// The parts a submission may take with a ramp at `ramp`, of `most`.
fn ramped(ramp: usize, most: usize) -> usize {
    ramp.min(most)
}

/// The ramp after a submission went.
fn ramp_next(ramp: usize) -> usize {
    ramp.saturating_mul(2)
}

/// `most` parts, or fewer while the ramp is on and low.
fn ramp_parts(most: usize) -> usize {
    if ramp_first().is_none() {
        return most;
    }
    let ramp = ramped(RAMP.load(Relaxed), most);
    if ramp < most {
        STATS[RAMPED].fetch_add(1, Relaxed);
    }
    ramp
}

/// A present went: the next submissions begin the ramp again.
fn ramp_reset() {
    if let Some(first) = ramp_first() {
        RAMP.store(first, Relaxed);
    }
}

/// A submission went: the next may take twice as many.
fn ramp_grow() {
    if ramp_first().is_some() {
        RAMP.store(ramp_next(RAMP.load(Relaxed)), Relaxed);
    }
}

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_SUBMIT_FRAMES=2`: a bound that a present compares the
/// line with when it comes and while it waits; nothing is kept by it, so the next present meets the new one, and
/// a line that holds more than the new bound is waited down by the presents that follow.)
fn frames_most() -> usize {
    crate::ab::live_value!("VICTORY_SUBMIT_FRAMES", usize, frames_of)
}

/// [`frames_most`] as the text of the variable says (none: 1).
fn frames_of(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse().ok()).unwrap_or(1)
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents_all(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            crate::threadcpu::register("submit");
            crate::host::waits::this_is_the_lane();
            crate::sched::this_is_the_lane();
            crate::lane7::adopt_this_thread();
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                // The thread that looks for a title that stops beginning frames (HANG41: the stacks of every thread, and a way out of a
                // Present that does not come back).
                crate::stuck::start();
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Whether the lane, idle at lists not translated yet, has the translation of those that no thread has taken yet go first
/// (`VICTORY_LIST_URGENT`, on unless `=0` since integ51).
pub(super) fn urgent() -> bool {
    crate::ab::live_flag_bundle!("VICTORY_LIST_URGENT")
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    let blocked_from = crate::crit::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
    crate::crit::blocked(crate::crit::DRAIN, blocked_from);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let _stamp = crate::crit::submit();
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue, [Job::Lists(queue, recordings)]);
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let blocked_from = crate::crit::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        crate::crit::blocked(crate::crit::ROOM, blocked_from);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    let frame = shown.frame;
    crate::crit::title_present(frame);
    LANE.push(this as usize, [Job::Present(texture, overlay, shown, Instant::now())]);
    let began = Instant::now();
    let waiting_from = crate::crit::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    // (`VICTORY_SUBMIT_AHEAD`: one more present while the lane has stood idle for the title, `ahead`.)
    LANE.wait_presents(frames_most() + super::ahead::extra());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    crate::crit::title_present_ret(frame, if waiting_from == 0 { 0 } else { crate::crit::ticks().saturating_sub(waiting_from) });
}

/// The values the lists' bottom-of-pipe writes put in memory, as (address,
/// value), for the title's value waits (`VICTORY_ASYNC_COMPUTE`).
fn value_writes(lists: &[crate::list::Detached], order: &[usize]) -> Vec<(usize, u64)> {
    if !super::timelines::on() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &i in order {
        out.extend(lists[i].host().value_writes());
    }
    out
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    super::timelines::line(frames);
    crate::host::lanes::line(frames);
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS); {:.1} attempts to join were cut short to fewer parts by the ramp after a present (VICTORY_JOIN_RAMP)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames,
        s[RAMPED] / frames
    );
    crate::host::waits::report(frames, ms(BUSY));
    super::ahead::line(frames);
    let t: Vec<f64> = STOPS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "what ended the joining of parts, per frame (VICTORY_JOIN_PARTS, VICTORY_JOIN_WIDE_MB): a wait for a value not met {:.1}, a wait for a fence          nothing along signals {:.1}, the most parts {:.1}, the most lists {:.1}, a copy or a step of ours in the next part {:.1}, the next part reads          what the parts along write {:.1} (of them {:.1} only because of a range of 4 MiB or more declared writable), a present {:.1}, a call not          translated yet or parts along {:.1}, nothing more in the line {:.1}",
        t[STOP_VALUE],
        t[STOP_FENCE],
        t[STOP_PARTS],
        t[STOP_LISTS],
        t[STOP_STEP],
        t[STOP_WRITTEN] + t[STOP_WIDE],
        t[STOP_WIDE],
        t[STOP_PRESENT],
        t[STOP_OTHER],
        t[STOP_EMPTY]
    );
    if s[PRESENTS] > 0.0 {
        tracing::info!(
            "the line behind the title, per present: {:.1} ms from the title's present call to the present done by our thread              (VICTORY_SUBMIT_FRAMES lets the title be that many frames ahead)",
            s[LAG] / 1000.0 / s[PRESENTS]
        );
    }
    let f: Vec<u64> = FAST.iter().map(|c| c.swap(0, Relaxed)).collect();
    if fast() != 0 || f.iter().any(|&n| n != 0) {
        tracing::info!(
            "the line's fence lever, per frame (VICTORY_FENCE_FAST={}): {:.2} waits done that the fence's value did not meet (the              signal stood in the line of the flights in the air, or a present forced them), {:.2} signals or waits and {:.2} entries              of the compute queue that went before an older entry of another queue",
            fast(),
            f[0] as f64 / frames,
            f[1] as f64 / frames,
            f[2] as f64 / frames
        );
    }
    crate::host::precise::line(frames);
    crate::lazy_wait::line(frames);
    if let Some([splits, before, lists]) = crate::host::take_blocked_splits() {
        tracing::info!(
            "joined submissions that waited for flights, per frame (VICTORY_SPLIT_BLOCKED): {:.2} with parts in front of the wait \
             ({:.1} lists in those parts of {:.1} in all; with =1 they are prepared and sent before the wait, with =2 only counted)",
            splits as f64 / frames,
            before as f64 / frames,
            lists as f64 / frames
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// `VICTORY_HEAPS_EARLY` is on unless its variable is `0` (it won its screen: LEV41-SCR, integ41d).
    #[test]
    fn the_heaps_round_ahead_is_on_by_default_and_off_with_zero() {
        use std::ffi::OsStr;
        assert!(crate::ab::on_unless_zero(None));
        assert!(crate::ab::on_unless_zero(Some(OsStr::new("1"))));
        assert!(!crate::ab::on_unless_zero(Some(OsStr::new("0"))));
        // (The tests run with the variable unset and no A/B list: the switch reads its default.)
        if std::env::var_os("VICTORY_HEAPS_EARLY").is_none() && std::env::var_os("VICTORY_HEAP_FENCE").is_none() {
            assert!(heaps_early());
        }
    }

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// A present whose call is made by the presenter thread (`VICTORY_PRESENT_THREAD`): the lane logs `lane <name>` and
        /// hands the call over; the thread logs `call <name>` once the gate (if any) is open.
        Aside(&'static str, Log, &'static crate::host::present_aside::Aside, Option<Arc<(Mutex<bool>, Condvar)>>),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
        /// A submission that was given a round of the heaps' records as it
        /// came in; takes others of its kind along.
        Round(&'static str, u64, Log),
        /// A submission that says what it is to the one before it in its
        /// queue ([`Work::peek`]) and logs what the one before it saw.
        Peek(&'static str, Log),
        /// A submission that came in with a ticket (kept in the cell) and logs the stamp it is done with; takes others
        /// of its kind and plain ones along.
        Stamped(&'static str, Log, Arc<std::sync::atomic::AtomicU64>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..) | T::Aside(..))
        }
        fn gate(&self) -> Gate<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Gate::Met((fence, value), "a test wait is not met"),
                T::Signal(..) => Gate::Go,
                T::Present(..) | T::Aside(..) => Gate::No("a test present"),
                _ => Gate::No("a test submission"),
            }
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Round(..) | T::Peek(..) | T::Stamped(..))
        }
        fn waits(&self) -> bool {
            matches!(self, T::Wait(..))
        }
        fn stamp(&self) -> u64 {
            match self {
                T::Stamped(_, _, cell) => {
                    let ticket = crate::watch::preask::ticket();
                    cell.store(ticket, std::sync::atomic::Ordering::SeqCst);
                    ticket
                }
                _ => 0,
            }
        }
        fn kind(&self) -> &'static str {
            match self {
                T::Wait(..) => "a test wait",
                _ => "a test entry",
            }
        }
        fn peek(&self) -> Option<Vec<usize>> {
            match self {
                T::Peek(name, _) => Some(vec![name.len(), name.as_bytes()[0] as usize]),
                T::Group(names, ..) => Some(names.iter().map(|n| n.len()).collect()),
                _ => None,
            }
        }
        fn round(&self) -> u64 {
            match self {
                &T::Round(_, round, _) => round,
                _ => 0,
            }
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            if let T::Round(..) = self {
                return if matches!(next, T::Round(..)) { Ok(true) } else { Err(next) };
            }
            if let T::Stamped(..) = self {
                return if matches!(next, T::Stamped(..) | T::Run(..)) { Ok(true) } else { Err(next) };
            }
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn early(&self, queue: usize, bits: u64) -> u8 {
            // (Queue 9 stands for the compute queue.)
            if bits & FAST_COMPUTE != 0 && queue == 9 && !self.shows() {
                return 2;
            }
            if bits & FAST_CHEAP != 0 && matches!(self, T::Signal(..) | T::Wait(..)) {
                return 1;
            }
            0
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Aside(name, log, aside, hold) => {
                    log.lock().unwrap().push(format!("lane {name}"));
                    // (As the host does: the call is given after the one before it is over, which `run` waits for.)
                    aside
                        .run(
                            "victory-present-test",
                            Box::new(move || {
                                if let Some(hold) = hold {
                                    let mut open = hold.0.lock().unwrap();
                                    while !*open {
                                        open = hold.1.wait(open).unwrap();
                                    }
                                }
                                log.lock().unwrap().push(format!("call {name}"));
                            }),
                        )
                        .ok()
                        .unwrap();
                }
                T::Round(name, _, log) => log.lock().unwrap().push(format!("{name} round {}", round())),
                T::Stamped(name, log, _) => log.lock().unwrap().push(format!("{name} stamp {}", stamp())),
                T::Peek(name, log) => {
                    let next = take_ahead();
                    log.lock().unwrap().push(format!("{name} saw {next:?}"));
                    // Asked once: it is gone.
                    assert!(take_ahead().is_none());
                }
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    fn look_bits(lane: &Lane<T>, bits: u64) {
        let limit = lane.lock().next;
        while lane.step_with(limit, bits) {}
    }

    /// `VICTORY_FENCE_FAST` bit 2: a signal or a wait that is first in its queue and free to go goes before older entries of
    /// other queues; never before an older entry of its own queue, and a wait that is not met stays where it is. Off, the
    /// oldest goes first as before.
    #[test]
    fn the_cheap_entries_of_a_queue_go_before_older_ones_of_other_queues_and_never_before_their_own() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, f) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("a1", &log), run("a2", &log)]);
        lane.push(2, [T::Signal(f, 1, log.clone())]);
        look_bits(&lane, 0);
        assert_eq!(*log.lock().unwrap(), ["a1", "a2", "signal 1"]);
        let (log, f) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("a1", &log), run("a2", &log)]);
        lane.push(2, [T::Signal(f, 1, log.clone())]);
        look_bits(&lane, FAST_CHEAP);
        assert_eq!(*log.lock().unwrap(), ["signal 1", "a1", "a2"]);
        // Behind an older entry of its own queue it stays, and a wait that is not met holds its queue.
        let (log, f) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("a1", &log)]);
        lane.push(2, [run("b1", &log), T::Signal(f, 1, log.clone())]);
        lane.push(3, [T::Wait(f, 1), run("c1", &log)]);
        look_bits(&lane, FAST_CHEAP);
        assert_eq!(*log.lock().unwrap(), ["a1", "b1", "signal 1", "c1"]);
        assert_eq!(value(f), 1);
        // The title's calls come in while it goes: a queue that has the oldest entry still goes in its own order.
        let (log, f) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(3, [T::Wait(f, 1), run("c1", &log)]);
        look_bits(&lane, FAST_CHEAP | FAST_COMPUTE);
        assert!(log.lock().unwrap().is_empty(), "the wait is not met: nothing of its queue goes");
        lane.push(2, [T::Signal(f, 1, log.clone())]);
        look_bits(&lane, FAST_CHEAP);
        assert_eq!(*log.lock().unwrap(), ["signal 1", "c1"]);
    }

    /// `VICTORY_FENCE_FAST` bit 4: the compute queue's first entry that is free to go goes before older entries of the
    /// graphics queue, in its own order; off, the oldest first.
    #[test]
    fn the_compute_queue_goes_before_older_entries_of_the_graphics_queue_in_its_own_order() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        for (bits, expected) in [(0, ["a1", "a2", "c1", "c2"]), (FAST_COMPUTE, ["c1", "c2", "a1", "a2"])] {
            let log = Log::default();
            let lane = Lane::new();
            lane.push(1, [run("a1", &log), run("a2", &log)]);
            lane.push(9, [run("c1", &log), run("c2", &log)]);
            look_bits(&lane, bits);
            assert_eq!(*log.lock().unwrap(), expected, "bits {bits}");
        }
        // A present of the graphics queue still comes behind what was given before it.
        let log = Log::default();
        let lane = Lane::new();
        lane.push(1, [run("a1", &log), T::Present("shown", log.clone())]);
        lane.push(9, [run("c1", &log)]);
        look_bits(&lane, FAST_COMPUTE);
        let log = log.lock().unwrap();
        assert!(log.iter().position(|e| e == "a1") < log.iter().position(|e| e == "shown"), "{log:?}");
        assert_eq!(log.len(), 3);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// After a present a submission takes one part (or the first's), then two,
    /// four, up to what joins allow; a ramp not begun lets all be joined.
    #[test]
    fn the_ramp_after_a_present_doubles_up_to_the_joins() {
        let (mut ramp, most) = (1usize, 8usize);
        let mut sent = Vec::new();
        for _ in 0..6 {
            sent.push(ramped(ramp, most));
            ramp = ramp_next(ramp);
        }
        assert_eq!(sent, [1, 2, 4, 8, 8, 8]);
        assert_eq!(ramped(usize::MAX, 8), 8);
        assert_eq!(ramp_next(usize::MAX), usize::MAX);
        // A first of 3 goes 3, 6, then all that are allowed.
        let (mut ramp, mut sent) = (3usize, Vec::new());
        for _ in 0..3 {
            sent.push(ramped(ramp, 8));
            ramp = ramp_next(ramp);
        }
        assert_eq!(sent, [3, 6, 8]);
    }

    /// A submission is done with the round of the heaps' records asked for the
    /// last of what it took along (they are in the order of the line, so the
    /// latest ask is the one that began after all of them), and the round is
    /// forgotten when it is done.
    #[test]
    fn a_submission_is_done_with_the_round_asked_for_what_it_took_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        lane.push(1, [T::Round("a", 5, log.clone()), T::Round("b", 9, log.clone())]);
        look(&lane);
        lane.push(2, [T::Round("c", 3, log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a round 9", "c round 3"]);
        assert_eq!(round(), 0);
    }

    /// A submission is done with the ticket it came into the line with (`VICTORY_ASK_AHEAD`): the latest of the ones it
    /// took along, none if one of them has none, and none for one that came in behind a wait of its queue (what the title
    /// signals after its call is what it reads).
    #[test]
    fn a_submission_is_done_with_the_ticket_it_came_in_with_and_a_wait_before_it_takes_it_away() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let cell = || Arc::new(std::sync::atomic::AtomicU64::new(0));
        let f = fence();
        let (a, b, c, d, e) = (cell(), cell(), cell(), cell(), cell());
        lane.push(1, [T::Stamped("a", log.clone(), a.clone()), T::Stamped("b", log.clone(), b.clone())]);
        lane.push(2, [T::Wait(f, 1), T::Stamped("c", log.clone(), c.clone())]);
        lane.push(3, [T::Stamped("d", log.clone(), d.clone()), T::Run("plain", log.clone())]);
        lane.push(4, [T::Stamped("e", log.clone(), e.clone())]);
        crate::fence::set(f as This, 1);
        look(&lane);
        let said = log.lock().unwrap().clone();
        let seen = |name: &str| -> u64 {
            said.iter()
                .find_map(|l| l.strip_prefix(name).and_then(|r| r.strip_prefix(" stamp ")).map(|n| n.parse().unwrap()))
                .unwrap_or_else(|| panic!("{name} was not done: {said:?}"))
        };
        let load = |cell: &Arc<std::sync::atomic::AtomicU64>| cell.load(std::sync::atomic::Ordering::SeqCst);
        assert!(load(&a) != 0 && load(&a) < load(&b), "tickets grow along the line");
        assert_eq!(seen("a"), load(&b), "a group has the latest ticket");
        assert!(load(&c) != 0);
        assert_eq!(seen("c"), 0, "behind a wait: none");
        assert_eq!(seen("d"), 0, "a group with a submission that has none: none");
        assert_eq!(seen("e"), load(&e));
        assert!(load(&e) > load(&d));
        assert_eq!(stamp(), 0);
    }

    /// What a submission is told of the one that comes next is the next of ITS
    /// queue, whatever other queues hold, nothing of what is not a submission
    /// it can name, and it is told once.
    #[test]
    fn a_submission_sees_the_next_of_its_own_queue_and_only_once() {
        FORCE_PIPELINE.store(true, Relaxed);
        let lane = Lane::new();
        let log: Log = Default::default();
        lane.push(1, [T::Peek("a", log.clone()), T::Peek("bb", log.clone()), T::Run("plain", log.clone())]);
        lane.push(2, [T::Peek("cc", log.clone())]);
        look(&lane);
        // `a` sees `bb`, the next of queue 1 (not `cc`, which queue 2 holds);
        // `bb` is followed by a submission that names nothing; `cc` is last.
        assert_eq!(
            *log.lock().unwrap(),
            [format!("a saw {:?}", Some(vec![2usize, b'b' as usize])), "bb saw None".to_string(), "plain".into(), "cc saw None".into()]
        );
        // A split submission: the first half gives what it was told to the
        // second.
        restore_ahead(Some(vec![7]));
        let held = take_ahead();
        assert!(take_ahead().is_none());
        restore_ahead(held);
        assert_eq!(take_ahead(), Some(vec![7]));
    }

    /// While one entry is done, the first of the line takes along what it can ahead of its turn and says what it holds;
    /// when its turn comes nothing more is taken into it (what a wait that is met since would have let it take stays),
    /// and the counts come out even.
    #[test]
    fn the_first_of_the_line_takes_along_ahead_of_its_turn_and_no_more_after() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), part("b"), T::Wait(f, 1), part("c")]);
        // Nothing is being done: nothing is prefolded.
        assert!(lane.prefold_with(false).is_none());
        lane.lock().running = Some(1);
        // (The entry of the test's own is not in the line: `a` stands for it.)
        let (number, lists, parts) = lane.prefold_with(false).expect("a submission of the queue being done is first");
        assert_eq!(number, 0);
        assert_eq!(lists, vec![1, 1], "a and b");
        assert!(parts.is_empty());
        // Asked again, it is the same, and takes nothing more.
        let again = lane.prefold_with(false).unwrap();
        assert_eq!(again.1, vec![1, 1]);
        lane.lock().running = None;
        // The wait is met by now: without the mark `a+b` would take it, and `c` too.
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a+b".to_string(), "c".to_string()]);
        let state = lane.lock();
        assert_eq!((state.runs, state.items.len()), (0, 0), "the counts come out even");
    }

    /// A first of the line that is not a submission names nothing, and the count says what it was.
    #[test]
    fn a_first_of_the_line_that_is_not_a_submission_is_counted_by_what_it_is() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        lane.push(1, [T::Wait(f, 9), T::Peek("a", log.clone())]);
        lane.lock().running = Some(1);
        no_next_taken();
        assert!(lane.prefold_with(false).is_none());
        let counted = no_next_taken();
        assert!(counted.iter().any(|(why, n)| *why == "a test wait" && *n >= 1), "{counted:?}");
    }

    /// While one entry is done and the first of the line is named, the entry after it of the same queue is named too if it
    /// is a submission whose lists are known: from another queue, a wait or a present it is not; nothing is taken or marked.
    #[test]
    fn the_entry_after_the_first_of_the_line_is_named_and_nothing_is_taken() {
        let lane = Lane::new();
        let log: Log = Default::default();
        lane.push(1, [T::Peek("a", log.clone()), T::Peek("bb", log.clone()), T::Run("plain", log.clone())]);
        lane.push(2, [T::Peek("cc", log.clone())]);
        // Nothing is being done: nothing is named.
        assert!(lane.deeper().is_none());
        lane.lock().running = Some(1);
        // The first of the line is not the one named yet (not prefolded).
        assert!(lane.deeper().is_none());
        let (_, lists, _) = lane.prefold_with(false).expect("a submission of the queue being done is first");
        assert_eq!(lists, vec![1, b'a' as usize]);
        // `bb` is the next of queue 1 (queue 2's `cc` does not count), and asking again changes nothing.
        let bb = Some(vec![2usize, b'b' as usize]);
        assert_eq!(lane.deeper(), bb);
        assert_eq!(lane.deeper(), bb);
        {
            let state = lane.lock();
            assert_eq!(state.items.len(), 4, "nothing was taken");
            assert!(state.items[0].prepared && !state.items[1].prepared, "only the first of the line is marked");
        }
        // The entry after the first is a wait: not a submission, nothing is named.
        let other = Lane::new();
        let f = fence();
        other.push(1, [T::Peek("a", log.clone()), T::Wait(f, 9), T::Peek("c", log.clone())]);
        other.lock().running = Some(1);
        other.prefold_with(false).expect("first");
        assert!(other.deeper().is_none());
        // Another queue running: the first of the line is not its entry.
        other.lock().running = Some(2);
        assert!(other.deeper().is_none());
    }

    /// With the look ahead the submission done next is the oldest of the line, of whatever queue (the first of the line is
    /// another queue's here: the old way names nothing), and what stands before it on another queue, a wait that is not
    /// met or a present, is not in its way.
    #[test]
    fn the_next_submission_is_named_past_the_entries_of_other_queues() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        // Queue 3 stands at a wait that is not met, queue 2 has a submission, queue 1 is being done and has another behind.
        lane.push(3, [T::Wait(f, 9)]);
        lane.push(2, [T::Peek("cc", log.clone())]);
        lane.push(1, [T::Peek("a", log.clone())]);
        lane.lock().running = Some(1);
        assert!(lane.prefold_with(false).is_none(), "the first of the line is of another queue");
        let (number, lists, parts) = lane.prefold_with(true).expect("queue 2's submission is the oldest");
        assert_eq!((number, lists, parts), (1, vec![2, b'c' as usize], Vec::new()));
        {
            let state = lane.lock();
            assert_eq!(state.items.len(), 3, "nothing was taken out of the line");
            let marked: Vec<bool> = state.items.iter().map(|e| e.prepared).collect();
            assert_eq!(marked, [false, true, false], "only the one named is marked, at its place");
            assert!(state.held.is_none() && state.pinned.is_none() && !state.named_past);
        }
        // Asked again it is the same one.
        assert_eq!(lane.prefold_with(true).unwrap().0, 1);
    }

    /// A present before the submission, of whatever queue, names nothing: the present's own submission to the host takes the
    /// next number and what stage A did, so it would stop the process, and it is the present's submission that offers the
    /// one after it. A present behind it names it. (Before, only a present of its own queue held it back.)
    #[test]
    fn a_present_of_any_queue_before_the_submission_names_nothing() {
        let log: Log = Default::default();
        let f = fence();
        for (before, other_queue, why) in [(1usize, true, PRESENT_BEFORE), (2, false, PRESENT_OWN)] {
            let lane = Lane::new();
            lane.push(before, [T::Present("present", log.clone())]);
            lane.push(2, [T::Peek("a", log.clone())]);
            lane.lock().running = Some(3);
            assert!(lane.prefold_with(true).is_none(), "{other_queue}");
            assert_eq!(lane.look_ahead(), Err(why));
            assert!(lane.lock().items.iter().all(|e| !e.prepared), "nothing was marked");
        }
        // Behind it: named.
        let lane = Lane::new();
        lane.push(2, [T::Peek("a", log.clone())]);
        lane.push(1, [T::Present("present", log.clone())]);
        lane.lock().running = Some(3);
        assert_eq!(lane.prefold_with(true).map(|n| n.0), Some(0));
        // A present that stands behind a wait that is not met on its own queue may be done before the submission once the
        // wait is met: not named without the pin, named and pinned with it.
        let lane = Lane::new();
        lane.push(1, [T::Wait(f, 9), T::Present("present", log.clone())]);
        lane.push(2, [T::Peek("a", log.clone())]);
        lane.lock().running = Some(3);
        assert!(lane.prefold_picking(true, false).is_none());
        assert_eq!(lane.look_ahead(), Err("a test wait is not met"));
        let (_, _, _) = lane.prefold_picking(true, true).expect("with the pin");
        assert_eq!(lane.lock().pinned, Some(2));
    }

    /// With the pick the submission named is the one the lane does next while the older one is held, pinned: nothing else
    /// that calls the host goes before it, the older one included once what held it is met. Without it nothing is named,
    /// and the count says the pick would have.
    #[test]
    fn the_submission_the_lane_does_next_is_named_and_pinned_while_the_oldest_is_held() {
        let log: Log = Default::default();
        let f = fence();
        let build = |f: usize| {
            let lane = Lane::new();
            lane.push(1, [T::Wait(f, 9), T::Peek("e", log.clone())]);
            lane.push(2, [T::Signal(fence(), 1, log.clone()), T::Peek("xx", log.clone())]);
            lane.lock().running = Some(3);
            lane
        };
        let lane = build(f);
        assert!(lane.prefold_picking(true, false).is_none(), "the oldest is held");
        assert_eq!(lane.look_ahead(), Err("a test wait is not met"));
        assert_eq!(lane.look_ahead_with(true), Ok((3, true)), "the pick would have named the other queue's");
        let lane = build(f);
        let (number, lists, _) = lane.prefold_picking(true, true).expect("queue 2 is clear");
        assert_eq!((number, lists), (3, vec![2, b'x' as usize]));
        {
            let state = lane.lock();
            assert_eq!((state.pinned, state.named_past), (Some(3), true));
            assert_eq!(state.items.len(), 4, "nothing was taken out");
        }
        // The entry after it is not told: the lane does the older one next if what holds it is met.
        assert!(lane.prefold_after().is_none());
        assert!(lane.deeper_entry_with(true).is_none());
        // What held the older one is met before the lane looks: the named goes first all the same, and the pin is gone.
        crate::fence::set(f as This, 9);
        lane.lock().running = None;
        look(&lane);
        let done: Vec<String> = log.lock().unwrap().iter().filter_map(|l| l.split(' ').next().map(String::from)).collect();
        assert_eq!(done, ["signal", "xx", "e"], "{done:?}");
        assert!(lane.lock().pinned.is_none() && lane.lock().items.is_empty());
        // With the older one not met the lane does the same, and never forces it for a present that comes later.
        log.lock().unwrap().clear();
        let lane = build(fence());
        lane.prefold_picking(true, true).expect("queue 2 is clear");
        lane.push(3, [T::Present("present", log.clone())]);
        lane.lock().running = None;
        look(&lane);
        assert_eq!(log.lock().unwrap().iter().filter(|l| l.starts_with("xx")).count(), 1);
        assert!(lane.lock().pinned.is_none());
    }

    /// Random lines of three queues with presents, waits that are met and not, and signals: what is named (the oldest
    /// submission, or with the pick the one the lane does next while the oldest is held) is the first submission the lane
    /// does, nothing that calls the host is done between the naming and its turn (so what stage A prepared at the naming,
    /// which depends on what the submissions before it did and nothing else, is what the serial lane prepares at its turn),
    /// each queue's submissions go in their order, and the whole log is the old lane's when the fences do not move after the
    /// naming (when they do, the older one may be freed first: the old lane does it first, the pinned lane does not).
    #[test]
    fn what_is_named_past_the_held_equals_the_serial_lane_whatever_the_line_and_the_fences_do() {
        const NAMES: [&str; 12] = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11"];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |most: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % most
        };
        // (queue, kind, a, b): kind 0 submission `NAMES[a]`, 1 wait for value a, 2 signal a, 3 present.
        let (mut picked_past, mut named_first, mut declined, mut same_log, mut reordered) = (0, 0, 0, 0, 0);
        for round in 0..700 {
            let mut program: Vec<(usize, u8, usize)> = Vec::new();
            let (mut made, mut signals) = (0, 0);
            for _ in 0..5 + next(8) {
                let queue = 1 + next(3) as usize;
                program.push(match next(9) {
                    0..=3 if made < NAMES.len() => {
                        made += 1;
                        (queue, 0, made - 1)
                    }
                    4 | 5 => (queue, 1, next(5) as usize),
                    6 | 7 => {
                        signals += 1;
                        (queue, 2, signals)
                    }
                    8 if next(3) == 0 => (queue, 3, 0),
                    _ => (queue, 1, next(3) as usize),
                });
            }
            let start = next(3);
            let build = |log: &Log| {
                let lane = Lane::new();
                let (f, g) = (fence(), fence());
                crate::fence::set(f as This, start);
                for &(queue, kind, a) in &program {
                    lane.push(
                        queue,
                        [match kind {
                            0 => T::Peek(NAMES[a], log.clone()),
                            1 => T::Wait(f, a as u64),
                            2 => T::Signal(g, a as u64, log.clone()),
                            _ => T::Present("present", log.clone()),
                        }],
                    );
                }
                (lane, f)
            };
            let (old_log, new_log): (Log, Log) = Default::default();
            let (old, old_f) = build(&old_log);
            let (lane, f) = build(&new_log);
            let running = 1 + next(3) as usize;
            lane.lock().running = Some(running);
            let Some((number, lists, _)) = lane.prefold_picking(true, true) else {
                declined += 1;
                continue;
            };
            let named = lane
                .lock()
                .items
                .iter()
                .find_map(|e| match &e.what {
                    T::Peek(name, _) if e.number == number => Some(*name),
                    _ => None,
                })
                .expect("a submission");
            assert_eq!(lists, vec![named.len(), named.as_bytes()[0] as usize]);
            let (pinned, past) = {
                let state = lane.lock();
                (state.pinned, state.named_past)
            };
            assert_eq!(pinned.is_some(), past, "round {round}");
            picked_past += usize::from(past);
            named_first += usize::from(!past);
            // Time goes by while the lane is at the one being done: the fence may move (for both lanes alike).
            let moved = next(2) == 0;
            if moved {
                let by = next(6);
                crate::fence::set(f as This, value(f) + by);
                crate::fence::set(old_f as This, value(old_f) + by);
            }
            lane.lock().running = None;
            look(&lane);
            old.lock().running = None;
            look(&old);
            // (What a submission saw of the next is a hint that tests of the pipeline may turn on for all: its name is enough.)
            let norm = |log: &Log| -> Vec<String> {
                log.lock().unwrap().iter().map(|l| if l.starts_with('r') { l.split(' ').next().unwrap().to_string() } else { l.clone() }).collect()
            };
            let new_done = norm(&new_log);
            let old_done = norm(&old_log);
            let first_run = new_done.iter().position(|l| l.starts_with('r'));
            let first_run = first_run.unwrap_or_else(|| panic!("round {round}: no submission was done: {new_done:?}"));
            assert_eq!(new_done[first_run], named, "round {round}: {named} was named, {new_done:?}");
            assert!(
                new_done[..first_run].iter().all(|l| l.starts_with("signal")),
                "round {round}: something that calls the host went between the naming and its turn: {new_done:?}"
            );
            assert!(lane.lock().pinned.is_none(), "round {round}: the pin is let go");
            // The same entries were done, each queue's submissions in the same order, the signals too.
            let queue_of = |name: &str| program.iter().find(|&&(_, kind, a)| kind == 0 && NAMES[a] == name).map(|p| p.0);
            let subs = |log: &[String], queue: usize| -> Vec<String> {
                log.iter()
                    .filter(|l| l.starts_with('r'))
                    .cloned()
                    .filter(|n| queue_of(n) == Some(queue))
                    .collect()
            };
            for queue in 1..=3 {
                assert_eq!(subs(&new_done, queue), subs(&old_done, queue), "round {round} queue {queue}: {new_done:?} / {old_done:?}");
            }
            let mut a = new_done.clone();
            let mut b = old_done.clone();
            a.sort();
            b.sort();
            assert_eq!(a, b, "round {round}: the same things were done");
            if new_done == old_done {
                same_log += 1;
            } else {
                // (Only when the pin kept the named before an older one that the fence freed meanwhile.)
                assert!(moved && past, "round {round}: the order differs without the fence moving or a pin: {new_done:?} / {old_done:?}");
                reordered += 1;
            }
        }
        assert!(picked_past > 10 && named_first > 30 && declined > 30 && same_log > 50, "{picked_past} {named_first} {declined} {same_log} {reordered}");
    }

    /// What stands before the submission on its own queue goes first and is not taken along into it: signals and waits that
    /// are met let it be named; one that is not met, a present, or a submission that is not known, name nothing, and the
    /// count says why.
    #[test]
    fn what_stands_before_the_named_on_its_queue_goes_first_and_must_not_hold_it() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let (f, g) = (fence(), fence());
        crate::fence::set(f as This, 1);
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [T::Signal(g, 1, log.clone()), T::Wait(f, 1), part("a"), T::Signal(g, 2, log.clone()), part("b")]);
        lane.lock().running = Some(2);
        let (number, lists, _) = lane.prefold_with(true).expect("a signal and a wait that is met do not hold it");
        assert_eq!(number, 2);
        assert_eq!(lists, vec![1, 1], "a and b: what stands behind it is taken along, from its own place on");
        lane.lock().running = None;
        look(&lane);
        assert_eq!(
            *log.lock().unwrap(),
            ["signal 1".to_string(), "a+b".to_string()],
            "the signal before it went first, by itself, and was not made one of its signals"
        );
        assert_eq!(value(g), 2, "the signal behind it went with it");
        assert_eq!(lane.lock().items.len(), 0);
        // Not met, a present, or a submission that is no more than a submission, before it.
        for (before, why) in [
            (T::Wait(f, 9), "a test wait is not met"),
            (T::Present("present", log.clone()), PRESENT_OWN),
            (T::Run("plain", log.clone()), "the first of the line is a submission whose lists are not known"),
        ] {
            let lane = Lane::new();
            lane.push(1, [before, T::Peek("a", log.clone())]);
            lane.lock().running = Some(2);
            assert_eq!(lane.look_ahead(), if why.contains("lists") { Ok(0) } else { Err(why) });
            assert!(lane.prefold_with(true).is_none(), "{why}");
            assert_eq!(lane.lock().items.len(), 2);
        }
    }

    /// A queue that is given something while its submission is out of the line to take others along keeps its order: what
    /// it is given goes in the line behind it.
    #[test]
    fn a_queue_whose_submission_is_out_of_the_line_for_a_moment_is_still_the_queues() {
        let lane = Lane::new();
        let log: Log = Default::default();
        lane.lock().held = Some(2);
        lane.push_behind(2, false, T::Signal(fence(), 1, log.clone()), || panic!("the queue holds a submission"));
        assert_eq!(lane.lock().items.len(), 1);
        let mut now = false;
        lane.push_behind(3, false, T::Signal(fence(), 1, log.clone()), || now = true);
        assert!(now, "another queue holds nothing");
    }

    /// The entry after the one named past others is the next submission of the line, whatever its queue.
    #[test]
    fn the_entry_after_the_one_named_past_others_is_the_next_submission() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        lane.push(3, [T::Wait(f, 9)]);
        lane.push(2, [T::Peek("cc", log.clone())]);
        lane.push(1, [T::Peek("a", log.clone())]);
        lane.push(2, [T::Peek("ddd", log.clone())]);
        lane.lock().running = Some(1);
        assert!(lane.deeper_entry_with(true).is_none(), "nothing is named yet");
        let (number, ..) = lane.prefold_with(true).unwrap();
        assert_eq!(number, 1);
        assert!(lane.deeper_entry().is_none(), "the old way names the entry after the first of the line only");
        assert_eq!(lane.deeper_entry_with(true), Some((2, vec![1, b'a' as usize])), "queue 1's, the next in the line");
        assert_eq!(lane.lock().items.len(), 4, "nothing was taken");
    }

    /// Whatever the lines are, a submission named is the first of all the submissions the lane does, with the waits that
    /// are met by now and the fences that moved while it waited.
    #[test]
    fn the_submission_named_is_done_first_whatever_the_line_and_the_fences_do() {
        const NAMES: [&str; 12] = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11"];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |most: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % most
        };
        let (mut named_past, mut named_at_first, mut declined) = (0, 0, 0);
        for round in 0..600 {
            let lane = Lane::new();
            let log: Log = Default::default();
            // (`f` is waited for and only goes up, as a fence does; the signals are on a fence of their own.)
            let (f, g) = (fence(), fence());
            crate::fence::set(f as This, next(3));
            let mut fence_value = 0;
            let mut made = 0;
            for _ in 0..4 + next(7) {
                let queue = 1 + next(3) as usize;
                let job = match next(8) {
                    0..=3 if made < NAMES.len() => {
                        made += 1;
                        T::Peek(NAMES[made - 1], log.clone())
                    }
                    4 => T::Wait(f, next(5)),
                    5 | 6 => {
                        fence_value += 1;
                        T::Signal(g, fence_value, log.clone())
                    }
                    7 if next(3) == 0 => T::Present("present", log.clone()),
                    _ => T::Wait(f, next(3)),
                };
                lane.push(queue, [job]);
            }
            lane.lock().running = Some(1 + next(3) as usize);
            let Some((number, lists, _)) = lane.prefold_with(true) else {
                declined += 1;
                continue;
            };
            // Peek runs are the only submissions named; its name is the entry's.
            let ours = lane
                .lock()
                .items
                .iter()
                .find_map(|e| match &e.what {
                    T::Peek(name, _) if e.number == number => Some(*name),
                    _ => None,
                })
                .expect("a submission");
            assert_eq!(lists, vec![ours.len(), ours.as_bytes()[0] as usize]);
            let at = lane.lock().items.iter().position(|e| e.number == number).unwrap();
            named_past += usize::from(at > 0);
            named_at_first += usize::from(at == 0);
            // Time goes by: what the CPU or the card does to the fence while the lane is at the one being done.
            if next(2) == 0 {
                crate::fence::set(f as This, value(f) + next(6));
            }
            lane.lock().running = None;
            look(&lane);
            let done = log.lock().unwrap().iter().find(|l| l.starts_with('r')).cloned();
            let done = done.unwrap_or_else(|| panic!("round {round}: no submission was done"));
            assert_eq!(done.split(' ').next(), Some(ours), "round {round}: {ours} was named, {done} was done first");
        }
        assert!(named_past > 20 && named_at_first > 20 && declined > 20, "{named_past} {named_at_first} {declined}");
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// The bound of presents (`VICTORY_SUBMIT_FRAMES`) is read at each present: a larger one lets the title go on at once,
    /// a smaller one holds it until the line is down to it, and nothing else is kept between two presents.
    #[test]
    fn a_bound_of_presents_that_changes_is_met_by_the_next_present() {
        assert_eq!([None, Some("0"), Some(" 2 "), Some("x")].map(frames_of), [1, 0, 2, 1]);
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push(1, [T::Present("present 1", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        // Two presents in the line behind a submission that stands: a bound of 2 lets this return at once.
        lane.wait_presents(2);
        assert!(log.lock().unwrap().is_empty());
        // The bound goes down to 1 while the line is full: the present that comes waits until the first is sent.
        let waiter = std::thread::spawn(move || lane.wait_presents(1));
        std::thread::sleep(Duration::from_millis(20));
        assert!(!waiter.is_finished(), "held while two presents are in the line");
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        waiter.join().unwrap();
        // And 0 until the line is empty of presents.
        lane.wait_presents(0);
        assert_eq!(*log.lock().unwrap(), ["slow", "present 1", "present 2"]);
        assert_eq!(lane.lock().presents, 0);
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }

    /// PRESENT3: with the call of the present on the presenter thread (`VICTORY_PRESENT_THREAD`), the title's gate still
    /// means "the lane finished the submission of the frame before": it opens when the lane has handed the call over, while
    /// the call itself stands; the lane goes on to the next frame's lists; and the next call is made only after this one
    /// has come back.
    #[test]
    fn the_gate_opens_when_the_lane_has_handed_the_call_over_not_when_it_returns() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let aside: &'static crate::host::present_aside::Aside = Box::leak(Box::new(crate::host::present_aside::Aside::new()));
        let log: Log = Default::default();
        let hold = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Run("lists 1", log.clone())]);
        lane.push(1, [T::Aside("present 1", log.clone(), aside, Some(hold.clone()))]);
        // The gate of the title's present 1 (no present in the line): the lane is done with the frame.
        lane.wait_presents(0);
        assert_eq!(*log.lock().unwrap(), ["lists 1", "lane present 1"], "the call has not returned and the gate is open");
        // The next frame's lists are done while the call stands.
        lane.push(1, [T::Run("lists 2", log.clone())]);
        lane.wait_runs(0);
        assert_eq!(*log.lock().unwrap(), ["lists 1", "lane present 1", "lists 2"]);
        // Present 2 is the lane's, and it waits to hand its call over until call 1 is back (so lists 3 wait behind it).
        lane.push(1, [T::Aside("present 2", log.clone(), aside, None)]);
        lane.push(1, [T::Run("lists 3", log.clone())]);
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(log.lock().unwrap().len(), 4, "the lane stands at the hand-over of call 2, behind call 1: {:?}", log.lock().unwrap());
        *hold.0.lock().unwrap() = true;
        hold.1.notify_all();
        lane.wait_presents(0);
        lane.wait_runs(0);
        aside.join();
        let log = log.lock().unwrap();
        assert_eq!(log[..5], ["lists 1", "lane present 1", "lists 2", "lane present 2", "call present 1"]);
        // (Once call 2 is given it runs beside the lane: lists 3 and call 2 may come in either order.)
        let mut last = log[5..].to_vec();
        last.sort();
        assert_eq!(last, ["call present 2", "lists 3"]);
    }

    /// Whatever the calls' lengths: each call is made after the lane handed it over (which is after the frame's lists), and
    /// before the next call; the gate of a bound of 1 never lets the title more than a frame ahead of the lane.
    #[test]
    fn calls_are_made_after_their_lists_and_in_the_order_of_the_frames() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let aside: &'static crate::host::present_aside::Aside = Box::leak(Box::new(crate::host::present_aside::Aside::new()));
        let log: Log = Default::default();
        let names: Vec<(&'static str, &'static str)> = (0..40)
            .map(|i| {
                (
                    &*Box::leak(format!("lists {i}").into_boxed_str()),
                    &*Box::leak(format!("present {i}").into_boxed_str()),
                )
            })
            .collect();
        for &(lists, present) in &names {
            lane.push(1, [T::Run(lists, log.clone())]);
            lane.push(1, [T::Aside(present, log.clone(), aside, None)]);
            // (The title's gate.)
            lane.wait_presents(1);
        }
        lane.wait_presents(0);
        aside.join();
        let log = log.lock().unwrap();
        let at = |what: String| log.iter().position(|l| *l == what).unwrap_or_else(|| panic!("{what} is not in {log:?}"));
        assert_eq!(log.len(), 40 * 3);
        for i in 0..40 {
            let (lists, handed, call) = (at(format!("lists {i}")), at(format!("lane present {i}")), at(format!("call present {i}")));
            assert!(lists < handed && handed < call, "frame {i}: lists, hand-over, call: {lists} {handed} {call}");
            if i > 0 {
                assert!(at(format!("call present {}", i - 1)) < call, "calls in the order of the frames");
            }
        }
    }

    /// HANG1, a lane that is stuck inside a call that does not come back (the card's or the system's, with the card at
    /// its budget): the title's thread that waits for it (a present, a drain before a synchronous submission) is not
    /// held for as long as the lane stands. It comes back "degraded" within the bound, and the ones that follow at
    /// once; when the lane moves again the waits are as they were.
    #[test]
    fn a_lane_that_is_stuck_does_not_hold_the_title_past_the_bound() {
        static GATE: crate::degrade::Gate = crate::degrade::Gate::new();
        let bound = Duration::from_millis(150);
        let start = || crate::degrade::begin_with(&GATE, Some(bound), "test lane", "the thread goes on");
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        // The submission stands (stuck) and two presents are behind it.
        lane.push(1, [T::Slow("stuck", log.clone(), gate.clone())]);
        lane.push(1, [T::Present("present 1", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        let began = Instant::now();
        assert!(lane.wait_presents_with(1, start), "the lane did not move: degraded");
        let first = began.elapsed();
        assert!(first >= bound && first < bound * 20, "within the bound: {first:?}");
        // The drain of a synchronous submission, and the next present: refused at once, no wait.
        let began = Instant::now();
        assert!(lane.drain_with(start));
        assert!(lane.wait_presents_with(0, start));
        assert!(began.elapsed() < bound, "refused at once: {:?}", began.elapsed());
        assert!(log.lock().unwrap().is_empty(), "nothing was done: it was only not waited for");
        // The lane moves again: everything is done in order, and a wait that is made now is waited for as always.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["stuck", "present 1", "present 2"]);
        assert_eq!(GATE.totals().0, 1, "one wait ran out; the others were refused");
    }

    /// The submission named after the one named first (`VICTORY_STAGE_A_WHOLE` does its steps before the lane gets to it) is the
    /// one the lane does right after it, with exactly the lists it was named with: at random, lines of waits (met and not),
    /// signals, presents and submissions over three queues, the lane doing any of them; where it names one, running the line
    /// does the first named and then the second, with no submission between, and the second has the lists it was given.
    #[test]
    fn the_submission_named_after_the_named_is_the_one_the_lane_does_next() {
        struct Rng(u64);
        impl Rng {
            fn below(&mut self, n: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 % n
            }
        }
        let (mut named_two, mut named_none) = (0, 0);
        for seed in 1..=400u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let lane = Lane::new();
            let log: Log = Default::default();
            let (met, unmet, sink) = (fence(), fence(), fence());
            crate::fence::set(met as This, 5);
            let mut names: Vec<(u64, &'static str)> = Vec::new();
            let mut value = 0;
            for i in 0..(3 + rng.below(12)) {
                let queue = 1 + rng.below(3) as usize;
                let name: &'static str = Box::leak(format!("s{i}").into_boxed_str());
                let what = match rng.below(9) {
                    0 => T::Wait(met, 1 + rng.below(5)),
                    1 => T::Wait(unmet, 9),
                    2 => {
                        value += 1;
                        T::Signal(sink, value, log.clone())
                    }
                    3 => T::Present(Box::leak(format!("p{i}").into_boxed_str()), log.clone()),
                    _ => T::Group(vec![name], log.clone(), Vec::new()),
                };
                let is_submission = matches!(what, T::Group(..));
                lane.push(queue, [what]);
                if is_submission {
                    names.push((lane.lock().items.back().unwrap().number, name));
                }
            }
            lane.lock().running = Some(1 + rng.below(3) as usize);
            let name_of = |number: u64| names.iter().find(|(n, _)| *n == number).map(|(_, name)| *name);
            let Some((first, ..)) = lane.prefold_with(true) else {
                named_none += 1;
                continue;
            };
            let before: Vec<(u64, bool)> = lane.lock().items.iter().map(|e| (e.number, e.prepared)).collect();
            let Some((second, lists, _)) = lane.prefold_after() else {
                // Nothing named: nothing marked, nothing taken.
                let after: Vec<(u64, bool)> = lane.lock().items.iter().map(|e| (e.number, e.prepared)).collect();
                assert_eq!(before, after, "seed {seed}: a naming that finds nothing changes nothing");
                assert!(lane.lock().held.is_none());
                continue;
            };
            named_two += 1;
            assert_ne!(first, second, "seed {seed}");
            {
                let state = lane.lock();
                assert!(state.held.is_none(), "seed {seed}");
                let marked: Vec<u64> = state.items.iter().filter(|e| e.prepared).map(|e| e.number).collect();
                assert!(marked.contains(&first) && marked.contains(&second), "seed {seed}: both are marked: {marked:?}");
                assert_eq!(marked.len(), 2, "seed {seed}: only those two");
            }
            // (The lists it was named with are what a Group of its names says: one per name, in order.)
            let second_name = name_of(second).expect("a submission");
            assert!(lists.len() >= 1 && lists[0] == second_name.len(), "seed {seed}: the lists named");
            // Asked again nothing moves: the second is still the one named after the first.
            assert_eq!(lane.prefold_after().map(|f| f.0), Some(second), "seed {seed}");
            // The lane does the line: the first submission it does is the first named, the next the second.
            lane.lock().running = None;
            look(&lane);
            let submissions: Vec<String> =
                log.lock().unwrap().iter().filter(|l| l.starts_with('s') && !l.starts_with("signal")).cloned().collect();
            let first_name = name_of(first).expect("a submission");
            assert!(submissions.len() >= 2, "seed {seed}: {submissions:?}");
            assert!(submissions[0].starts_with(first_name), "seed {seed}: {submissions:?} but {first_name} was named first");
            assert!(submissions[1].starts_with(second_name), "seed {seed}: {submissions:?} but {second_name} was named second");
        }
        assert!(named_two > 15, "the line gave two names {named_two} times of 400 ({named_none} without even one)");
    }

    /// The submission after the one named: not named past a present, a wait that is not met or a submission on its own queue
    /// that the lane would do first, and named, taken along into and marked, when what stands before it is a signal or a met wait.
    #[test]
    fn the_submission_after_the_named_is_named_only_when_the_lane_does_it_next() {
        let log: Log = Default::default();
        let (f, g) = (fence(), fence());
        crate::fence::set(f as This, 1);
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        // Queue 1: the named takes three along and is full; the next of the queue takes the one after it along.
        let lane = Lane::new();
        lane.push(1, [part("a"), part("bb"), part("cc"), part("dd"), part("ee")]);
        lane.lock().running = Some(2);
        assert!(lane.prefold_after().is_none(), "nothing was named first");
        let (n1, lists1, _) = lane.prefold_with(true).expect("the first");
        assert_eq!(lists1, vec![1, 2, 2]);
        let (n2, lists, parts) = lane.prefold_after().expect("the second");
        assert!(n2 > n1);
        assert_eq!((lists, parts), (vec![2, 2], Vec::new()), "what follows it is taken along");
        assert_eq!(lane.lock().items.iter().filter(|e| e.prepared).count(), 2);
        // Another queue's submission behind a signal and a wait that is met is named; the wait and the signal go first.
        let lane = Lane::new();
        lane.push(1, [part("a")]);
        lane.push(3, [T::Signal(g, 1, log.clone()), T::Wait(f, 1), part("zzz")]);
        lane.lock().running = Some(2);
        lane.prefold_with(true).expect("the first");
        let (_, lists, _) = lane.prefold_after().expect("the second, past a signal and a wait that is met");
        assert_eq!(lists, vec![3]);
        // A present of the second's queue in front of it: not named.
        let lane = Lane::new();
        lane.push(1, [part("a"), T::Present("present", log.clone()), part("bb")]);
        lane.lock().running = Some(2);
        lane.prefold_with(true).expect("the first");
        no_next_taken();
        assert!(lane.prefold_after().is_none());
        assert!(no_next_taken().iter().any(|(why, _)| *why == "a test present"));
        // A wait that is not met on the second's queue, even one in front of the first, holds it.
        let lane = Lane::new();
        let unmet = fence();
        lane.push(3, [T::Wait(unmet, 9)]);
        lane.push(1, [part("a")]);
        lane.push(3, [part("bb")]);
        lane.lock().running = Some(2);
        lane.prefold_with(true).expect("the first: its own queue has nothing before it");
        assert!(lane.prefold_after().is_none(), "queue 3 stands at a wait that is not met");
        crate::fence::set(unmet as This, 9);
        assert!(lane.prefold_after().is_some(), "met now");
    }
}

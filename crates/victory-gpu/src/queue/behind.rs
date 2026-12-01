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
use super::clane::{self, Foot, Pending, Reach, Role, Verdict};
use super::prio;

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
    /// Whether `queue` is the title's compute queue, which a split line gives a lane of its own
    /// (`VICTORY_COMPUTE_LANE`, [`clane`]).
    fn compute_queue(_queue: usize) -> bool {
        false
    }
    /// The title memory it writes and reads, for the compute lane's gate: or that that is not known.
    fn foot(&self) -> Foot {
        Foot::nothing()
    }
    /// Whether it may go before entries that touch `older`: it reads nothing they write, writes nothing they write and
    /// writes nothing they read. The compute lane's gate lets it go before them if it does.
    fn apart(&self, _older: &Reach) -> bool {
        true
    }
    /// What it is for the path a title thread's fence wait stands behind (`VICTORY_FENCE_PRIO`, [`prio`]); `now` is a
    /// [`crate::fence::poll_ms`] reading.
    fn path_kind(&self, _now: u32) -> prio::Kind {
        prio::Kind::Other
    }
    /// How far along it is, for the STUCK dump's account of what a fence wait stands behind.
    fn stage(&self) -> prio::Stage {
        prio::Stage::Other
    }
    /// The signal it is, if it is one: the fence (its address) and the value.
    fn signal_of(&self) -> Option<(usize, u64)> {
        None
    }
    /// For a submission whose lists are being translated: where each recording is (atomics only), for the STUCK dump.
    fn lists_at(&self) -> Option<crate::list::thin::ListsAt> {
        None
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
    /// What it writes, for the compute lane's gate, once that asked.
    foot: Foot,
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
    /// With the compute lane ([`clane`]): the queue and the number of the entry that thread is doing, and, for the thread
    /// of the other queues, what the entry it is doing writes (`Unknown` from the moment it is taken until its group is
    /// known): the compute lane's gate reads it.
    running_c: Option<(usize, u64)>,
    running_foot: Option<(u64, Foot)>,
    /// The first present the graphics lane stands at with nothing else free while the compute queue has older entries: the
    /// compute lane forces what it stands at, as one lane would at a present.
    force_c: Option<u64>,
    /// [`State::asked`] and [`State::served`] of the compute lane.
    asked_c: u64,
    served_c: u64,
    /// Entries the graphics lane has done (or put back): what the compute lane's gate was last refused at, as the number of
    /// the submission and this count, so that a look that finds the same is not made again.
    epoch: u64,
    refused: Option<(u64, u64)>,
    /// Entries a lane thread has taken out of the line and is unfolding without the lane's lock (`VICTORY_UNFOLD_UNLOCKED`,
    /// [`Lane::unfold_in`]): their number and queue. They are not in `items` meanwhile, so everything that looks at the line
    /// to decide what may go, or whether the line is idle, reads this too: a queue with one of them is busy, the other lane
    /// does not go past the oldest of them, and a drain waits for them.
    unfolding: Vec<(u64, usize)>,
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
    // (Not with the compute lane: its entries are not in the first-of-the-line's reach of stage A.)
    (asked || stage_a()) && !clane::on()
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
    crate::ab::live_flag!("VICTORY_STAGE_A") && !clane::on()
}

/// Whether the next submission's whole preparing before its lists go to the card is done by a thread of ours while the
/// one before is sent (`VICTORY_STAGE_A_STEPS=1`, with [`stage_a`]; off by default): see `crate::host::front`.
pub(super) fn stage_front() -> bool {
    crate::ab::live_flag!("VICTORY_STAGE_A_STEPS") && !clane::on()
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
    /// Something for the compute lane to look at.
    work_c: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
    /// The line is split between two lanes ([`clane`]): the compute queue's entries are done by the thread of
    /// [`Role::Compute`], the others by [`Role::Main`].
    split: std::sync::atomic::AtomicBool,
    /// The compute lane's submissions are held behind older entries of the graphics lane they conflict with.
    gate: std::sync::atomic::AtomicBool,
    /// Steps in a row that took an entry of the path of a fence a title thread waits for before an older entry
    /// (`VICTORY_FENCE_PRIO`): after [`PRIO_MAX_JUMPS`] the oldest goes.
    prio_jumps: std::sync::atomic::AtomicU32,
    /// The number (plus one; 0: none) of the entry the lane has taken out to unfold and when that began (ms of [`clock_ms`]):
    /// read by the STUCK dump without the lane's lock, which the lane holds for as long as an unfold takes unless
    /// `VICTORY_UNFOLD_UNLOCKED` is on.
    unfolding_now: AtomicU64,
    unfolding_since: AtomicU64,
    /// Tests: 1 `VICTORY_UNFOLD_UNLOCKED` on for this lane, 2 off, 0 as the variable says.
    #[cfg(test)]
    unlocked_forced: std::sync::atomic::AtomicU8,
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
                running_c: None,
                running_foot: None,
                force_c: None,
                asked_c: 0,
                served_c: 0,
                epoch: 0,
                refused: None,
                unfolding: Vec::new(),
            }),
            work: Condvar::new(),
            work_c: Condvar::new(),
            moved: Condvar::new(),
            split: std::sync::atomic::AtomicBool::new(false),
            gate: std::sync::atomic::AtomicBool::new(false),
            prio_jumps: std::sync::atomic::AtomicU32::new(0),
            unfolding_now: AtomicU64::new(0),
            unfolding_since: AtomicU64::new(0),
            #[cfg(test)]
            unlocked_forced: std::sync::atomic::AtomicU8::new(0),
        }
    }

    /// Whether this unfold is made without the lane's lock (`VICTORY_UNFOLD_UNLOCKED`, off; live in the A/B). Read once for
    /// each unfold: either way leaves the line as the other would.
    fn unlocked(&self) -> bool {
        #[cfg(test)]
        match self.unlocked_forced.load(Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        unfold_unlocked()
    }

    /// Splits the line between the lanes (before any entry is put in it); `gate`: the compute lane's submissions are
    /// held behind older entries of the graphics lane they conflict with.
    pub(super) fn split(&self, on: bool, gate: bool) {
        self.split.store(on, Relaxed);
        self.gate.store(on && gate, Relaxed);
    }

    /// Whether `queue`'s entries are the compute lane's.
    fn is_compute(&self, queue: usize) -> bool {
        self.split.load(Relaxed) && W::compute_queue(queue)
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
        state.items.push_back(Entry { number, queue, round, stamp, along: 0, prepared: false, foot: Foot::Unset, what });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what);
        }
        let compute = self.is_compute(queue);
        if compute {
            state.asked_c += 1;
        } else {
            state.asked += 1;
        }
        drop(state);
        if compute {
            self.work_c.notify_one();
        } else {
            self.work.notify_one();
        }
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        let busy = state.running == Some(queue)
            || state.held == Some(queue)
            || state.running_c.is_some_and(|(q, _)| q == queue)
            || state.unfolding.iter().any(|&(_, q)| q == queue)
            || state.items.iter().any(|e| e.queue == queue);
        if always || busy {
            Self::put(&mut state, queue, what);
        } else {
            now();
        }
        let compute = self.is_compute(queue);
        if compute {
            state.asked_c += 1;
        } else {
            state.asked += 1;
        }
        drop(state);
        if compute {
            self.work_c.notify_one();
        } else {
            self.work.notify_one();
        }
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = match self.state.try_lock() {
            Ok(state) => state,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                // (The translators call this when a recording ends: how often they found the lane's lock held, and for how long, is
                // what `VICTORY_UNFOLD_UNLOCKED` is for.)
                let began = Instant::now();
                let state = self.lock();
                UNFOLD[UNF_WAKE_HELD].fetch_add(1, Relaxed);
                UNFOLD[UNF_WAKE_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                state
            }
        };
        UNFOLD[UNF_WAKES].fetch_add(1, Relaxed);
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        let split = self.split.load(Relaxed);
        if split {
            state.asked_c += 1;
        }
        drop(state);
        self.work.notify_one();
        if split {
            self.work_c.notify_one();
        }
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
        if state.items.is_empty()
            && state.running.is_none()
            && state.held.is_none()
            && state.running_c.is_none()
            && state.unfolding.is_empty()
        {
            return false;
        }
        state.asked += 1;
        let ticket = state.asked;
        let split = self.split.load(Relaxed);
        let ticket_c = if split {
            state.asked_c += 1;
            state.asked_c
        } else {
            0
        };
        self.work.notify_one();
        if split {
            self.work_c.notify_one();
        }
        // Bounded (`crate::degrade`): a lane that is stuck inside a call of the card's or the system's would hold the
        // title's thread here for as long as it stands, and the title ends itself after 30 s without a frame.
        crate::degrade::wait_while_with(begin, &self.moved, state, |s| s.served < ticket || (split && s.served_c < ticket_c)).1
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
        let split = self.split.load(Relaxed);
        let _ = crate::degrade::wait_while(crate::degrade::Site::RunsLine, &self.moved, state, |s| {
            s.runs > most && (s.served < s.asked || (split && s.served_c < s.asked_c))
        });
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        self.serve_as(Role::All)
    }

    /// Whether everything asked of the lane has been looked at.
    fn looked_at(state: &State<W>, compute: bool) -> bool {
        if compute { state.asked_c == state.served_c } else { state.asked == state.served }
    }

    /// [`Lane::serve`] for one lane of a split line.
    fn serve_as(&self, role: Role) -> ! {
        let compute = role == Role::Compute;
        let split = self.split.load(Relaxed);
        let cv = if compute { &self.work_c } else { &self.work };
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while Self::looked_at(&state, compute) {
                    // (What is this lane's: with one lane, all of it.)
                    let ours = |e: &Entry<W>| !split || W::compute_queue(e.queue) == compute;
                    if !state.items.iter().any(ours) {
                        let began = Instant::now();
                        // (Waiting for a job is not spun at: `VICTORY_PARK_SPIN_US`.)
                        #[cfg(feature = "diagnostics")]
                        let _idle = crate::parks::idle();
                        state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
                        if !compute {
                            let idle_ns = began.elapsed().as_nanos() as u64;
                            crate::host::waits::idle(crate::host::waits::Wait::IdleTitle, idle_ns);
                            super::ahead::idle(idle_ns);
                            crate::draw::idle_ahead::lane_idle(idle_ns);
                        }
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours (what it stands at is counted: the lists not translated, a fence, a value).
                        let first = state.items.iter().find(|e| ours(e));
                        let stands = first.map_or(crate::host::waits::Wait::IdleGate, |e| e.what.idle_wait());
                        if !compute && stands == crate::host::waits::Wait::IdleTranslate && urgent() {
                            if let Some(first) = first {
                                first.what.hurry();
                            }
                        }
                        // (`VICTORY_FRONT_PREFILL`: while it stands at a list that is not translated yet, the lane takes the
                        // first ranges that lists being recorded will refresh, a few milliseconds at a time; the line is
                        // looked at again after each.)
                        if !compute && stands == crate::host::waits::Wait::IdleTranslate && crate::prefill::pending() {
                            drop(state);
                            let went = Instant::now();
                            crate::prefill::run();
                            // (Idle at lists all the same: the stall's length reads the same with the switch on or off.)
                            crate::host::waits::idle(stands, went.elapsed().as_nanos() as u64);
                            state = self.lock();
                            continue;
                        }
                        // (CUT10, TGATE1's census: what the lane stands at and what stands behind it, for the line of stands.)
                        #[cfg(any(test, feature = "diagnostics"))]
                        let census = if !compute && stands == crate::host::waits::Wait::IdleGate {
                            first.map(|e| {
                                let others = || state.items.iter().filter(|b| ours(*b) && b.number != e.number);
                                let untranslated = others()
                                    .filter(|b| b.what.idle_wait() == crate::host::waits::Wait::IdleTranslate)
                                    .count() as u64;
                                let submissions = others().filter(|b| b.what.runs()).count() as u64;
                                (e.number, e.what.kind(), W::compute_queue(e.queue), [others().count() as u64, untranslated, submissions])
                            })
                        } else {
                            None
                        };
                        let began = Instant::now();
                        #[cfg(feature = "diagnostics")]
                        let _idle = crate::parks::idle();
                        let (back, out) =
                            cv.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if !compute {
                            let idle_ns = began.elapsed().as_nanos() as u64;
                            crate::host::waits::idle(stands, idle_ns);
                            super::ahead::idle(idle_ns);
                            #[cfg(any(test, feature = "diagnostics"))]
                            {
                                if let Some((key, kind, on_compute, behind)) = census {
                                    crate::lanestall::stand(key, kind, on_compute, idle_ns, out.timed_out(), behind);
                                }
                            }
                            crate::draw::idle_ahead::lane_idle(idle_ns);
                        }
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (if compute { state.asked_c } else { state.asked }, state.next)
            };
            if !compute {
                crate::sched::lane_sync();
                crate::lane7::lane_sync();
                #[cfg(feature = "diagnostics")]
                crate::parks::lane_sync();
            }
            self.look_role(limit, role);
            let mut state = self.lock();
            if compute {
                state.served_c = state.served_c.max(asked);
            } else {
                state.served = state.served.max(asked);
            }
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// [`Lane::look`] for one lane of a split line.
    fn look_role(&self, limit: u64, role: Role) {
        while self.step_role(limit, fast(), role) {}
    }

    /// The parts of `entry`, which stands for them, in place `at`, made with the lane's lock held (`state` is its guard).
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let (number, queue, round, stamp, runs) = (entry.number, entry.queue, entry.round, entry.stamp, usize::from(entry.what.runs()));
        let parts = entry.what.unfold();
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, round, stamp, along: 0, prepared: false, foot: Foot::Unset, what });
        }
    }

    /// [`Lane::unfold`] for an entry that is out of the line (`at` is where it stood), given the lane's guard and giving it
    /// back. With `VICTORY_UNFOLD_UNLOCKED` the lock is not held while [`Work::unfold`] runs, which makes the lists of ours in
    /// the driver and can wait there for the card (PRIO1-DIAG: seven translators parked on this lock, at the end of a
    /// recording, while the lane stood in `CreateCommandList`); it is taken again only to put the parts in.
    ///
    /// What keeps the line's order while the entry is in neither place (`State::unfolding` says so, and the caller's own
    /// marks stay: `running`, `held`):
    /// - the parts go where the entry stood, by number: before the first entry with a larger one (the line is in the order
    ///   of the numbers, and the parts share the entry's), whatever came in or went meanwhile; what comes in gets a larger
    ///   number and goes behind them;
    /// - no thread puts a submission of its queue past it (`push_behind` finds the queue busy), the other lane of a split line
    ///   does not take an entry past its number (`step_role`), and a drain does not find the line empty;
    /// - the counts of runs are changed together with the parts, under the lock.
    ///
    /// `done`: the lane whose entry this was (`State::running` or `running_c` is cleared together with the parts going in:
    /// the queue is busy until then).
    fn unfold_in<'a>(
        &'a self,
        mut state: MutexGuard<'a, State<W>>,
        at: usize,
        entry: Entry<W>,
        done: Option<Role>,
    ) -> MutexGuard<'a, State<W>> {
        let began = Instant::now();
        self.unfolding_since.store(clock_ms(), Relaxed);
        self.unfolding_now.store(entry.number + 1, Relaxed);
        if !self.unlocked() {
            if let Some(role) = done {
                Self::not_running(&mut state, role);
            }
            Self::unfold(&mut state, at, entry);
            self.unfolding_now.store(0, Relaxed);
            unfold_counted(began.elapsed(), false, Duration::ZERO);
            return state;
        }
        let (number, queue, round, stamp, runs) = (entry.number, entry.queue, entry.round, entry.stamp, usize::from(entry.what.runs()));
        state.unfolding.push((number, queue));
        drop(state);
        let parts = entry.what.unfold();
        let took = began.elapsed();
        let relock = Instant::now();
        let mut state = self.lock();
        let waited = relock.elapsed();
        if let Some(i) = state.unfolding.iter().position(|&u| u == (number, queue)) {
            state.unfolding.swap_remove(i);
        }
        self.unfolding_now.store(0, Relaxed);
        if let Some(role) = done {
            Self::not_running(&mut state, role);
        }
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        let at = state.items.iter().position(|e| e.number > number).unwrap_or(state.items.len());
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, round, stamp, along: 0, prepared: false, foot: Foot::Unset, what });
        }
        if self.split.load(Relaxed) {
            // (The other lane did not go past this entry meanwhile: it looks again. And a refusal of the compute lane's gate, made
            // while this entry was out of the line and its footprint was not known, is stale: it was kept for the epoch it
            // was made in, which moves only when the graphics lane finishes an entry.)
            state.epoch += 1;
            state.asked += 1;
            state.asked_c += 1;
            self.work.notify_one();
            self.work_c.notify_one();
        }
        unfold_counted(took, true, waited);
        state
    }

    /// What follows `entry` in its queue, if that can go with it: taken along, as
    /// [`Work::take_along`] says. How many submissions that was.
    /// Looking from place `from` of the line on (the entry is out of it: what stands there is what stood behind it).
    ///
    /// `check` (the compute lane's gate): whether the entry with that number may be taken along; one that may not stays
    /// where it is, and nothing more is taken.
    fn gather(&self, entry: &mut Entry<W>, from: usize, limit: u64, check: Option<&dyn Fn(u64, &W) -> bool>) -> usize {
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
                    drop(self.unfold_in(state, at, next, None));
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
            let Entry { number, queue, round, stamp, along, prepared, foot, what } = next;
            let submission = what.runs();
            if submission && check.is_some_and(|ok| !ok(number, &what)) {
                self.lock().items.insert(at, Entry { number, queue, round, stamp, along, prepared, foot, what });
                break;
            }
            match entry.what.take_along(what) {
                Ok(run) => {
                    added += usize::from(run);
                    entry.round = entry.round.max(round);
                    if submission {
                        entry.stamp = crate::watch::preask::join(entry.stamp, stamp);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, round, stamp, along, prepared, foot, what });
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
                drop(self.unfold_in(state, at, entry, None));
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
            entry.along += self.gather(&mut entry, at, limit, None);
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
                drop(self.unfold_in(state, at, entry, None));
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
            entry.along += self.gather(&mut entry, at, limit, None);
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
    /// run. Whether there was one. Only one thread calls this (two with the compute lane: one for each [`Role`]).
    fn step(&self, limit: u64) -> bool {
        self.step_with(limit, fast())
    }

    fn step_with(&self, limit: u64, bits: u64) -> bool {
        self.step_role(limit, bits, Role::All)
    }

    /// What the graphics lane has pending before `limit`, for the compute lane's gate: the entry it is doing and the
    /// entries in the line (not the compute queue's), with what each writes (asked once for each entry).
    fn pending(&self, limit: u64) -> Pending {
        let mut state = self.lock();
        let State { items, running_foot, .. } = &mut *state;
        let mut entries = Vec::new();
        if let Some((number, foot)) = running_foot.as_ref() {
            entries.push((*number, foot.arc()));
        }
        for e in items.iter_mut().take_while(|e| e.number < limit) {
            if W::compute_queue(e.queue) {
                continue;
            }
            if matches!(e.foot, Foot::Unset) {
                let made = Instant::now();
                e.foot = if e.what.folded() { Foot::Unknown } else { e.what.foot() };
                clane::foot_made(made.elapsed().as_micros() as u64);
            }
            entries.push((e.number, e.foot.arc()));
        }
        Pending { entries }
    }

    /// The lane `role` is does its next entry. `Role::All`: the one lane of a line that is not split.
    fn step_role(&self, limit: u64, bits: u64, role: Role) -> bool {
        let mut limit = limit;
        let split = self.split.load(Relaxed);
        let role = if split { role } else { Role::All };
        let mut phase = crate::crit::phase(crate::crit::p::STEP);
        // Each queue's first entry, oldest first, and whether the pin holds it back.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool, bool, u8, bool)> = Vec::new();
        // (`VICTORY_FENCE_PRIO`: what a fence wait of the title stands behind; the last field of a head says it is on it.)
        let mut path = prio::Path::default();
        // (`VICTORY_FENCE_FAST`: which of the first entries of the queues go before older ones of other queues.)
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        // Whether an entry is pinned (named past an older one that is held) and waits for its turn.
        let mut pinned = false;
        // (Split line: the oldest entry of the compute queue and the one its lane is doing, which a present of the other
        // lane comes behind.)
        let mut first_c: Option<u64> = None;
        let doing_c: Option<u64>;
        {
            let mut state = self.lock();
            if let Some(oldest) = state.unfolding.iter().map(|&(number, _)| number).min() {
                // (The other lane is unfolding an entry without the lock, `VICTORY_UNFOLD_UNLOCKED`: it is not in the line, so
                // nothing is done past its number, or it would be done before an entry that stood before it. The lane that
                // unfolds asks this one to look again when its parts are in.)
                limit = limit.min(oldest);
            }
            if let Some(number) = state.pinned {
                // (The pinned one is done, or was taken out of the line some other way: nothing is pinned.)
                if state.items.iter().any(|e| e.number == number) {
                    pinned = true;
                } else {
                    state.pinned = None;
                }
            }
            let only = state.pinned;
            doing_c = state.running_c.map(|(_, number)| number);
            if bits & FAST_PRIO != 0 && crate::fence::polling_active() {
                path = self.path_of(&state, limit, crate::fence::poll_ms());
            }
            for e in state.items.iter().take_while(|e| e.number < limit) {
                let of_compute = split && W::compute_queue(e.queue);
                if of_compute && first_c.is_none() {
                    first_c = Some(e.number);
                }
                let mine = match role {
                    Role::All => true,
                    Role::Main => !of_compute,
                    Role::Compute => of_compute,
                };
                if mine && !heads.iter().any(|h| h.1 == e.queue) {
                    // What calls the host (a submission, a present) other than the pinned one waits for it.
                    let held = only.is_some_and(|n| e.number != n && ((e.what.runs() && !e.what.folded()) || e.what.shows()));
                    heads.push((
                        e.number,
                        e.queue,
                        e.what.ask(),
                        e.what.shows(),
                        held,
                        e.what.early(e.queue, bits),
                        // (On the path, and of the kinds `VICTORY_FENCE_FAST` bits 2, 4 and 8 already move ahead of older entries:
                        // signals, waits, the compute queue's entries, lists not translated yet that only unfold.)
                        path.has(e.queue, e.number)
                            && (e.what.early(e.queue, FAST_CHEAP | FAST_COMPUTE | FAST_VALUE) != 0 || e.what.folded()),
                    ));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        // (A present of the graphics lane comes behind what the compute queue was given before it too.)
        let first_all =
            if role == Role::Main { [Some(first), first_c, doing_c].into_iter().flatten().min().unwrap_or(first) } else { first };
        // (The compute lane asks for a value without waiting for the card: a wait for it is met when it is known.)
        let met = |ask: &W::Ask| if role == Role::Compute { W::met_now(ask) } else { W::met(ask) };
        // (`now`: without a wait for the card, for the entries that go ahead of older ones.)
        let free = |(number, _, ask, shows, held, _, _): &(u64, usize, Option<W::Ask>, bool, bool, u8, bool), now: bool| {
            !held
                && match ask {
                    Some(ask) => {
                        if now {
                            W::met_now(ask)
                        } else {
                            met(ask)
                        }
                    }
                    // A present comes behind everything given before it.
                    None => !shows || *number == first_all || !super::forces(),
                }
        };
        // The oldest first of the entries that go ahead of older ones (`VICTORY_FENCE_FAST`), then the oldest.
        let ahead =
            if bits != 0 && heads.iter().any(|h| h.5 != 0) { heads.iter().find(|h| h.5 != 0 && free(*h, true)) } else { None };
        // (`VICTORY_FENCE_PRIO`: before any of those, the oldest first entry that is on the path of the fence the title waits for
        // and is free to go without a wait for the card; never a present.)
        let mut on_path = if path.is_empty() { None } else { heads.iter().find(|h| h.6 && !h.3 && free(*h, true)) };
        if let Some(head) = on_path
            && head.0 != first
        {
            // (Not over an older present, and not more than a few steps in a row: what stands before it goes then.)
            if heads.iter().any(|o| o.3 && o.0 < head.0) || self.prio_jumps.load(Relaxed) >= PRIO_MAX_JUMPS {
                on_path = None;
            }
        }
        match on_path {
            Some(head) if head.0 != first => {
                self.prio_jumps.fetch_add(1, Relaxed);
            }
            _ => {
                if self.prio_jumps.load(Relaxed) != 0 {
                    self.prio_jumps.store(0, Relaxed);
                }
            }
        }
        let ready = on_path.or(ahead).or_else(|| heads.iter().find(|h| free(*h, false)));
        if let Some(head) = on_path {
            if head.0 != first {
                PRIO[PRIO_AHEAD].fetch_add(1, Relaxed);
            }
        } else if let Some(head) = ahead {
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
                let mut state = self.lock();
                if role == Role::Compute {
                    // The graphics lane stands at a present that waits for this queue's older entries, with nothing else of
                    // its own free: what holds them is not kept across the present.
                    match state.force_c {
                        Some(present) if first < present => (first, true),
                        _ => return false,
                    }
                } else {
                    let present = state.items.iter().filter(|e| e.number < limit && e.what.shows()).map(|e| e.number).min();
                    let Some(present) = present.filter(|_| super::forces()) else {
                        return false;
                    };
                    if first_all < first {
                        // The oldest of all is the compute queue's (or is being done): its lane is asked to force it.
                        state.force_c = Some(present);
                        state.asked_c += 1;
                        drop(state);
                        self.work_c.notify_one();
                        return false;
                    }
                    (first, true)
                }
            }
        };
        if forced && role == Role::Compute {
            clane::forced();
        }
        let gated = role == Role::Compute && self.gate.load(Relaxed) && !forced;
        let mut epoch = 0;
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            epoch = state.epoch;
            if gated && state.refused == Some((number, epoch)) {
                // (The graphics lane has done nothing since the gate refused it: nothing to look at again.)
                return false;
            }
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            if role == Role::Compute {
                state.running_c = Some((entry.queue, entry.number));
                if forced {
                    state.force_c = None;
                }
            } else {
                state.running = Some(entry.queue);
                if entry.what.shows() {
                    // (The present goes: what it asked of the compute lane is over.)
                    state.force_c = None;
                }
                if split && self.gate.load(Relaxed) {
                    // (Not known until what it takes along is.)
                    state.running_foot = Some((entry.number, Foot::Unknown));
                }
            }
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
            let state = self.lock();
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            drop(self.unfold_in(state, at, entry, Some(role)));
            self.moved.notify_all();
            return true;
        }
        // The compute lane's gate: a submission goes before older entries of the graphics lane only if they have nothing it
        // touches (`VICTORY_COMPUTE_LANE=1`); otherwise it is back where it was, and looked at again when one of them is done.
        let mut pending: Option<Pending> = None;
        if gated && entry.what.runs() {
            let looked = Instant::now();
            let pend = self.pending(limit);
            let verdict = pend.verdict(entry.number, |older| entry.what.apart(older));
            clane::gate_said(verdict, looked.elapsed().as_micros() as u64);
            match verdict {
                Verdict::Alone | Verdict::Apart => {
                    if verdict == Verdict::Apart {
                        clane::went_ahead();
                    }
                    pending = Some(pend);
                }
                Verdict::Conflict | Verdict::Unknown => {
                    let mut state = self.lock();
                    state.running_c = None;
                    state.refused = Some((entry.number, epoch));
                    let at = state.items.iter().position(|e| e.number >= entry.number).unwrap_or(state.items.len());
                    state.items.insert(at, entry);
                    return false;
                }
            }
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.) Not for what
        // was taken along ahead of its turn, and is being prepared as it is
        // (`VICTORY_STAGE_A`).
        let mut added = 0;
        if !forced && !entry.prepared {
            let ok = |n: u64, what: &W| -> bool {
                pending
                    .as_ref()
                    .is_none_or(|pend| matches!(pend.verdict(n, |older| what.apart(older)), Verdict::Alone | Verdict::Apart))
            };
            let check: Option<&dyn Fn(u64, &W) -> bool> = if pending.is_some() { Some(&ok) } else { None };
            added = self.gather(&mut entry, 0, limit, check);
            runs += added;
        }
        if role != Role::Compute
            && split
            && self.gate.load(Relaxed)
            && self.lock().items.iter().any(|e| W::compute_queue(e.queue) && e.what.runs())
        {
            // What this group touches, for the compute lane's gate (not asked for when that lane has nothing waiting: it
            // reads it as not known, and looks again when this entry is done).
            let foot = match &entry.foot {
                Foot::Known(_) if added == 0 => entry.foot.clone(),
                _ if entry.what.runs() => {
                    let made = Instant::now();
                    let foot = entry.what.foot();
                    clane::foot_made(made.elapsed().as_micros() as u64);
                    foot
                }
                _ => Foot::nothing(),
            };
            self.lock().running_foot = Some((entry.number, foot));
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
        // (The critical-path trace's lane is one thread: the compute lane has its own count, `clane::line`.)
        let stamped = if role == Role::Compute { (0, 0) } else { crate::crit::lane_job() };
        phase.next(crate::crit::p::JOB);
        #[cfg(any(test, feature = "diagnostics"))]
        let (job_name, job_began) = (entry.what.kind(), Instant::now());
        entry.what.go(forced);
        // (CUT10: the lane-stall line names the longest job of a long frame.)
        #[cfg(any(test, feature = "diagnostics"))]
        {
            if role != Role::Compute {
                crate::lanestall::job(job_name, job_began.elapsed().as_nanos() as u64);
            }
        }
        phase.next(crate::crit::p::STEP);
        crate::crit::lane_job_end(stamped);
        DOING.set(false);
        AHEAD.with(|a| a.borrow_mut().take());
        ROUND.set(0);
        STAMP.set(0);
        {
            let mut state = self.lock();
            Self::not_running(&mut state, role);
            state.presents -= usize::from(shows);
            state.runs -= runs;
            if role != Role::Compute {
                state.epoch += 1;
            }
            if split {
                // The other lane may stand at what this one did: a fence it signalled, a value it wrote, a submission it sent.
                if role == Role::Compute {
                    if state.items.iter().any(|e| !W::compute_queue(e.queue)) {
                        state.asked += 1;
                        self.work.notify_one();
                    }
                } else if state.items.iter().any(|e| W::compute_queue(e.queue)) {
                    state.asked_c += 1;
                    self.work_c.notify_one();
                }
            }
        }
        self.moved.notify_all();
        true
    }

    /// The entry `role` was doing is done (or was put back).
    fn not_running(state: &mut State<W>, role: Role) {
        if role == Role::Compute {
            state.running_c = None;
        } else {
            state.running = None;
            state.running_foot = None;
        }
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

    fn path_kind(&self, now: u32) -> prio::Kind {
        match self {
            &Job::Signal(fence, value) => prio::Kind::Signal { polled: crate::fence::polled_pending(fence as This, value, now) },
            Job::Wait(..) => prio::Kind::Wait,
            Job::Value(..) => prio::Kind::Value,
            Job::Lists(..) => prio::Kind::Lists,
            Job::Present(..) => prio::Kind::Present,
            Job::Run(..) | Job::Joined(..) => prio::Kind::Other,
        }
    }

    fn stage(&self) -> prio::Stage {
        match self {
            Job::Signal(..) => prio::Stage::Signal,
            // (What the fence or the memory holds now, nothing that takes a lock: the STUCK dump reads this.)
            &Job::Wait(fence, value) => prio::Stage::Wait { met: crate::fence::completed(fence as This) >= value },
            // (Not read: the memory value is read through the landing, which can wait; the STUCK dump reads atomics only.)
            Job::Value(_) => prio::Stage::Value,
            Job::Lists(_, recordings) => {
                prio::Stage::Lists { done: recordings.iter().filter(|r| r.done()).count(), total: recordings.len() }
            }
            Job::Run(..) | Job::Joined(..) => prio::Stage::Run,
            Job::Present(..) => prio::Stage::Present,
        }
    }

    fn signal_of(&self) -> Option<(usize, u64)> {
        match self {
            &Job::Signal(fence, value) => Some((fence, value)),
            _ => None,
        }
    }

    fn lists_at(&self) -> Option<crate::list::thin::ListsAt> {
        match self {
            Job::Lists(_, recordings) => Some(crate::list::thin::ListsAt::of(recordings)),
            _ => None,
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
        if !self.shows() && is_compute(queue) {
            // (A wait for a memory value goes ahead only when it is known to be met, `Work::met_now`: with bit 8.)
            let wanted = if matches!(self, Job::Value(..)) { FAST_VALUE } else { FAST_COMPUTE };
            if bits & wanted != 0 {
                return 2;
            }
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

    fn compute_queue(queue: usize) -> bool {
        is_compute(queue)
    }

    fn foot(&self) -> Foot {
        match self {
            Job::Run(_, lists, order) | Job::Joined(_, lists, order, ..) => {
                let hosts: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
                match (crate::host::clane_written(&hosts), crate::host::clane_read(&hosts)) {
                    (Some(writes), Some(reads)) => Foot::of(writes, reads),
                    _ => Foot::Unknown,
                }
            }
            Job::Lists(..) => Foot::Unknown,
            _ => Foot::nothing(),
        }
    }

    fn apart(&self, older: &Reach) -> bool {
        match self {
            Job::Run(_, lists, order) | Job::Joined(_, lists, order, ..) => {
                let hosts: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
                match (crate::host::clane_written(&hosts), crate::host::clane_read(&hosts)) {
                    (Some(writes), Some(reads)) => older.apart_from(&reads, &writes),
                    _ => false,
                }
            }
            // (What is not a submission touches nothing; one whose lists are not known is not asked.)
            Job::Lists(..) => false,
            _ => true,
        }
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let (kinds_runs, kinds_signals, kinds_waits) = match &self {
            Job::Run(..) => (1, 0, 0),
            Job::Joined(_, _, _, parts, signals) => (1 + parts.len() as u64, signals.len() as u64, 0),
            Job::Signal(..) => (0, 1, 0),
            Job::Wait(..) | Job::Value(..) => (0, 0, 1),
            _ => (0, 0, 0),
        };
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
                        // (With the compute lane: one submission at a time from preparing to sending.)
                        let _turn = clane::turn();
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
                        let _turn = clane::turn();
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
        let us = began.elapsed().as_micros() as u64;
        if clane::worked_here() {
            clane::did(kinds_runs, kinds_signals, kinds_waits, us);
        } else {
            STATS[BUSY].fetch_add(us, Relaxed);
        }
    }
}

static LANE: Lane<Job> = Lane::new();

/// `VICTORY_FENCE_FAST` (a number; live in the A/B): bit 1, a queue's wait for a fence is met when the signal that sets it
/// stands in the line of the flights in the air (the host runs both of the title's queues on one queue, in the line's
/// order, so what the queue is given next runs after the work the signal stands behind: `host::precise::signalled`),
/// not only when the landing of that work has set the fence; bit 2, a signal or a wait of a queue that is free to go
/// goes before older entries of other queues (it costs nothing and moves its queue on); bit 4, the first entry of the
/// compute queue that is free to go goes before older entries of other queues; bit 8, a wait of the compute queue for a memory
/// value that is known to be met goes before them too (its submission was held behind the older entries of the graphics
/// queue by that wait alone: it is not a candidate of bit 4). Each queue keeps its own order, and an
/// entry whose ask is not met waits as ever.
const FAST_WAIT: u64 = 1;
const FAST_CHEAP: u64 = 2;
const FAST_COMPUTE: u64 = 4;
/// Bit 8: a wait of the compute queue for a memory value goes ahead of older entries of other queues when it is known to be
/// met (the graphics submission that writes the value has been sent: `late_met_known`), as the entries of bit 4 do.
const FAST_VALUE: u64 = 8;
/// Not a bit of `VICTORY_FENCE_FAST`: `VICTORY_FENCE_PRIO` is on (the steps of the lane read it with the bits).
const FAST_PRIO: u64 = 16;
/// Steps in a row that may take an entry of the path before an older one (`VICTORY_FENCE_PRIO`); then the oldest goes.
const PRIO_MAX_JUMPS: u32 = 4;

fn fast() -> u64 {
    fn of(text: Option<&str>) -> u64 {
        text.map(str::trim).and_then(|t| t.parse::<u64>().ok()).unwrap_or(0) & 15
    }
    crate::ab::live_value!("VICTORY_FENCE_FAST", u64, of) | if prio_on() { FAST_PRIO } else { 0 }
}

/// `VICTORY_FENCE_PRIO` (off; live in the A/B): while a title thread waits for a fence, the entries that fence's signal
/// stands behind go first ([`prio`]): their lists are translated first, and their first entries that are free to go go
/// before older entries of other queues. PRIOFENCE1.
pub(super) fn prio_on() -> bool {
    crate::ab::live_flag!("VICTORY_FENCE_PRIO")
}

/// What `VICTORY_FENCE_PRIO` did since the last line: entries that went before an older one, looks at the line for the path,
/// looks that found a path, submissions' lists moved to the front of the translators' queue.
static PRIO: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const PRIO_AHEAD: usize = 0;
const PRIO_SCANS: usize = 1;
const PRIO_PATHS: usize = 2;
const PRIO_LISTS: usize = 3;

/// The line's entries as the path sees them, in `out`. A signal is marked as polled only if it is the oldest one above the
/// value of its fence: the title waits for the lowest pending value first, and the signals of later waits queued behind it are
/// not the path of this one (`VICTORY_FENCE_PRIO`).
fn path_nodes<W: Work>(items: &VecDeque<Entry<W>>, limit: u64, now: u32, out: &mut Vec<prio::Node>) {
    out.clear();
    let mut seen: Vec<usize> = Vec::new();
    for e in items.iter().take_while(|e| e.number < limit) {
        let mut kind = e.what.path_kind(now);
        if kind == (prio::Kind::Signal { polled: true }) {
            let fence = e.what.signal_of().map_or(0, |(fence, _)| fence);
            if seen.contains(&fence) {
                kind = prio::Kind::Signal { polled: false };
            } else {
                seen.push(fence);
            }
        }
        out.push(prio::Node { number: e.number, queue: e.queue, kind });
    }
}

/// What a lane's last path was made from: the lane, the limit, the numbers of the line (the next entry's, how many entries,
/// the oldest's), the time in 8 ms steps (the marks of a wait go out within tens of ms) and the last pass of a wait (which
/// moves every ms while one goes on).
type PathKey = (usize, u64, u64, usize, u64, u32, u32);

thread_local! {
    /// The path the lane's thread made last, with its key and the buffer it was made in.
    static PATH_CACHE: std::cell::RefCell<(PathKey, prio::Path, Vec<prio::Node>)> =
        const { std::cell::RefCell::new(((0, 0, 0, 0, 0, 0, 0), prio::Path::none(), Vec::new())) };
}

impl<W: Work> Lane<W> {
    /// The path of the fence a title thread waits for, for the entries before `limit`: made again only when the line or the
    /// clock's 8 ms step changed since this thread made it last (no per-step list of the whole line).
    fn path_of(&self, state: &State<W>, limit: u64, now: u32) -> prio::Path {
        let key: PathKey = (
            std::ptr::from_ref(self) as usize,
            limit,
            state.next,
            state.items.len(),
            state.items.front().map_or(0, |e| e.number),
            now / 8,
            crate::fence::last_poll_ms(),
        );
        PATH_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.0 != key {
                let (_, path, nodes) = &mut *cache;
                path_nodes(&state.items, limit, now, nodes);
                *path = if prio::worth(nodes) { prio::path(nodes) } else { prio::Path::none() };
                cache.0 = key;
            }
            cache.1.clone()
        })
    }

    /// The lists of the submissions on the path of the fence a title thread waits for go to the front of the translators'
    /// queue, the oldest first (`VICTORY_FENCE_PRIO`; asked by the waiting thread every few ms of its wait). The line's lock is
    /// tried, not waited for: a lane that is busy is looked at next time. How many entries were asked to go first.
    fn hurry_path(&self) -> usize {
        let Ok(state) = self.state.try_lock() else { return 0 };
        let now = crate::fence::poll_ms();
        PRIO[PRIO_SCANS].fetch_add(1, Relaxed);
        let mut nodes = Vec::new();
        path_nodes(&state.items, u64::MAX, now, &mut nodes);
        if !prio::worth(&nodes) {
            return 0;
        }
        let path = prio::path(&nodes);
        PRIO[PRIO_PATHS].fetch_add(1, Relaxed);
        let mut asked = 0;
        // (Newest first: each goes to the front, so the oldest ends in front.)
        for e in state.items.iter().rev().filter(|e| e.what.folded() && path.has(e.queue, e.number)) {
            e.what.hurry();
            asked += 1;
        }
        PRIO[PRIO_LISTS].fetch_add(asked as u64, Relaxed);
        asked
    }

    /// What the line says of the signals that set `cell`'s fence, for the STUCK dump: where each stands and how far along what
    /// stands before it in its queue is. The line's lock is tried, not waited for (the lane may be inside a long step), and
    /// held only to count: nothing is read from title memory, nothing allocates or formats under it.
    fn account_of(&self, cell: &crate::fence::Cell) -> String {
        /// What was seen of one signal, counted under the lock and said after it.
        struct Seen {
            number: u64,
            queue: usize,
            value: u64,
            place: usize,
            lists: usize,
            lists_done: usize,
            recordings: usize,
            recordings_done: usize,
            waits: usize,
            waits_open: usize,
            values: usize,
            runs: usize,
            presents: usize,
            first_open: Option<(u64, &'static str)>,
            /// Where the recordings of the entry that is `first_open`, if it is lists not translated yet, are.
            holder: Option<crate::list::thin::ListsAt>,
            behind: usize,
        }
        let mut seen: Vec<Seen> = Vec::new();
        let (len, running, running_c);
        // The first entry of the line, if it is lists not translated yet: its number, queue and where its recordings are.
        let head: Option<(u64, usize, crate::list::thin::ListsAt)>;
        // Entries a lane thread has out of the line to unfold (`VICTORY_UNFOLD_UNLOCKED`): at most one a lane (no allocation under
        // the line's lock).
        let mut out = [(0u64, 0usize); 2];
        let mut out_n = 0;
        {
            let state = match self.state.try_lock() {
                Ok(state) => state,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    return format!(
                    "the line is locked at the moment (the lane is in a step): not read{}",
                    match self.unfolding_now.load(Relaxed) {
                        0 => String::new(),
                        n => format!(
                            "; the lane has been unfolding entry {} (it makes the lists of ours in the driver, with the lock held) for {} ms",
                            n - 1,
                            clock_ms().saturating_sub(self.unfolding_since.load(Relaxed))
                        ),
                    }
                );
                }
            };
            for &u in state.unfolding.iter().take(out.len()) {
                out[out_n] = u;
                out_n += 1;
            }
            head = state.items.front().and_then(|e| e.what.lists_at().map(|l| (e.number, e.queue, l)));
            let value = cell.value.load(std::sync::atomic::Ordering::Acquire);
            for (at, e) in state.items.iter().enumerate() {
                let Some((fence, v)) = e.what.signal_of() else { continue };
                if !std::ptr::eq(crate::fence::cell_of(fence as This), cell) || v <= value {
                    continue;
                }
                let mut one = Seen {
                    number: e.number,
                    queue: e.queue,
                    value: v,
                    place: at + 1,
                    lists: 0,
                    lists_done: 0,
                    recordings: 0,
                    recordings_done: 0,
                    waits: 0,
                    waits_open: 0,
                    values: 0,
                    runs: 0,
                    presents: 0,
                    first_open: None,
                    holder: None,
                    behind: 0,
                };
                for before in state.items.iter().take(at) {
                    if before.queue != e.queue {
                        one.behind += 1;
                        continue;
                    }
                    let open = match before.what.stage() {
                        prio::Stage::Lists { done, total } => {
                            one.lists += 1;
                            one.recordings += total;
                            one.recordings_done += done;
                            one.lists_done += usize::from(done == total);
                            (done < total).then_some("lists not translated yet")
                        }
                        prio::Stage::Wait { met } => {
                            one.waits += 1;
                            one.waits_open += usize::from(!met);
                            (!met).then_some("a wait for a fence")
                        }
                        prio::Stage::Value => {
                            one.values += 1;
                            None
                        }
                        prio::Stage::Run => {
                            one.runs += 1;
                            None
                        }
                        prio::Stage::Present => {
                            one.presents += 1;
                            None
                        }
                        prio::Stage::Signal | prio::Stage::Other => None,
                    };
                    if one.first_open.is_none() {
                        one.first_open = open.map(|what| (before.number, what));
                        if open.is_some() {
                            one.holder = before.what.lists_at();
                        }
                    }
                }
                seen.push(one);
            }
            len = state.items.len();
            running = state.running;
            running_c = state.running_c.map(|(q, _)| q);
        }
        let value = cell.value.load(std::sync::atomic::Ordering::Acquire);
        let doing = |q: Option<usize>| q.map_or("none".to_string(), |q| format!("{q:#x}"));
        let running = format!(
            "the lane is doing an entry of queue {} (the compute lane: {})",
            doing(running),
            doing(running_c)
        );
        if seen.is_empty() {
            let why = match cell.last_signal() {
                Some(l) if l > value => format!(
                    "the title handed us the signal of {l}: it was taken out of the line, so it is being done or was sent and waits for the card or its landing"
                ),
                _ => "the title has not handed us a signal above the value: it waits for a signal it has not made yet".to_string(),
            };
            return format!("no signal above its value is in the line ({why}); {running}; {len} entries in the line{}", self.extra_of(&out[..out_n], head));
        }
        let said: Vec<String> = seen
            .iter()
            .map(|o| {
                let holds = o.first_open.map_or("nothing of its queue holds it".to_string(), |(n, what)| {
                    let at = o.holder.map_or(String::new(), |l| format!(": {}", l.say()));
                    format!("the oldest thing that holds it is {what} (entry {n}){at}")
                });
                format!(
                    "signal of value {} (entry {} of queue {:#x}, place {} of {len} in the line) stands behind {} submissions not begun ({} of them translated, {} of {} recordings done), {} waits for fences ({} not met), {} waits for memory values (not read), {} submissions translated and queued, {} presents of its queue; {} entries of other queues are older; {holds}",
                    o.value, o.number, o.queue, o.place, o.lists, o.lists_done, o.recordings_done, o.recordings, o.waits, o.waits_open, o.values, o.runs, o.presents, o.behind
                )
            })
            .collect();
        format!("{}; {running}{}", said.join("; "), self.extra_of(&out[..out_n], head))
    }

    /// What the dump adds to each fence: the entries a lane thread has out of the line to unfold, and the first entry of the
    /// line if it is lists not translated yet, with where each of its recordings is.
    fn extra_of(&self, out: &[(u64, usize)], head: Option<(u64, usize, crate::list::thin::ListsAt)>) -> String {
        let mut text = String::new();
        for &(number, queue) in out {
            text += &format!(
                "; entry {number} of queue {queue:#x} is out of the line, the lane is unfolding it without the lock (VICTORY_UNFOLD_UNLOCKED) and has for {} ms",
                clock_ms().saturating_sub(self.unfolding_since.load(Relaxed))
            );
        }
        if let Some((number, queue, lists)) = head {
            text += &format!("; the first entry of the line (entry {number}, queue {queue:#x}): {}", lists.say());
        }
        text
    }
}

/// A title thread waits for a fence: the entries its signal stands behind go first (`VICTORY_FENCE_PRIO`). Asked as the wait
/// begins and every few ms of it.
pub(super) fn prio_scan() {
    LANE.hurry_path();
}

/// What the STUCK dump says of the fences the title's threads waited for in the last seconds, and of what their signals stand
/// behind in the line.
pub(super) fn polled_report() -> String {
    let polled = crate::fence::pollers(10_000_000);
    if polled.is_empty() {
        return "no title thread was seen waiting for a fence in the last 10 s".to_string();
    }
    polled
        .iter()
        .map(|p| {
            format!(
                "thread {} has waited for it for {} ms (its last pass {} ms ago): {}; {}",
                p.thread,
                p.began_ago_us / 1000,
                p.last_ago_us / 1000,
                p.cell.describe(),
                LANE.account_of(p.cell)
            )
        })
        .collect::<Vec<_>>()
        .join(" | ")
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

/// `VICTORY_UNFOLD_UNLOCKED` (off; live in the A/B): the lane's lock is not held while a folded entry's lists of ours are made
/// ([`Lane::unfold_in`]). UNFOLD1.
pub(super) fn unfold_unlocked() -> bool {
    crate::ab::live_flag!("VICTORY_UNFOLD_UNLOCKED")
}

/// Since the last frame-rate line: entries unfolded, the nanoseconds [`Work::unfold`] took, the longest, how many of them were
/// made without the lane's lock, the nanoseconds the lane waited to take the lock again, the calls of [`Lane::wake`] (a
/// translator's recording ended), those that found the lock held and the nanoseconds they waited for it.
static UNFOLD: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const UNF_CALLS: usize = 0;
const UNF_NS: usize = 1;
const UNF_MAX_NS: usize = 2;
const UNF_UNLOCKED: usize = 3;
const UNF_RELOCK_NS: usize = 4;
const UNF_WAKES: usize = 5;
const UNF_WAKE_HELD: usize = 6;
const UNF_WAKE_NS: usize = 7;

fn unfold_counted(took: Duration, unlocked: bool, relock: Duration) {
    let ns = took.as_nanos() as u64;
    UNFOLD[UNF_CALLS].fetch_add(1, Relaxed);
    UNFOLD[UNF_NS].fetch_add(ns, Relaxed);
    UNFOLD[UNF_MAX_NS].fetch_max(ns, Relaxed);
    if unlocked {
        UNFOLD[UNF_UNLOCKED].fetch_add(1, Relaxed);
        UNFOLD[UNF_RELOCK_NS].fetch_add(relock.as_nanos() as u64, Relaxed);
    }
}

/// Milliseconds since the first call (for what the dump says without the lane's lock).
fn clock_ms() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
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
        // The compute queue's own lane (`VICTORY_COMPUTE_LANE`, [`clane`]): its thread is there before anything is in the line.
        if clane::mode() != 0 {
            if super::timelines::mode_of(std::env::var("VICTORY_ASYNC_COMPUTE").ok().as_deref()) != 0 {
                tracing::warn!("VICTORY_COMPUTE_LANE is not used with VICTORY_ASYNC_COMPUTE (the lists of the compute queue are of another type there): one lane");
            } else {
                LANE.split(true, clane::mode() == 1);
                let compute = || {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
                    // SAFETY: this thread's own priority.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                    crate::cores::keep_helper_on_fast_cores("victory-clane");
                    crate::threadcpu::register("clane");
                    clane::this_is_the_compute_lane();
                    OURS.set(true);
                    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve_as(Role::Compute)));
                    if ended.is_err() {
                        crate::host::fail(format_args!("the thread that prepares and sends the compute queue's submissions panicked"));
                    }
                };
                match std::thread::Builder::new().name("victory-clane".into()).spawn(compute) {
                    Ok(_) => {
                        clane::set_on();
                        tracing::info!(
                            mode = clane::mode(),
                            "the compute queue's submissions are prepared and sent by a thread of their own, one submission at a time with the graphics queue's (VICTORY_COMPUTE_LANE)"
                        );
                    }
                    Err(e) => {
                        LANE.split(false, false);
                        tracing::warn!(error = %e, "no thread for the compute queue's lane: one lane");
                    }
                }
            }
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
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                LANE.serve_as(if clane::on() { Role::Main } else { Role::All })
            }));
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
    clane::line(frames);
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
    let u: Vec<u64> = UNFOLD.iter().map(|c| c.swap(0, Relaxed)).collect();
    if u[UNF_CALLS] != 0 || u[UNF_WAKES] != 0 {
        let ms = |ns: u64| ns as f64 / 1e6;
        tracing::info!(
            "the lane's unfold of lists (VICTORY_UNFOLD_UNLOCKED={}), in this window: {} entries unfolded in {:.1} ms (the longest {:.1} ms), {} of them without the lane's lock (the lane waited {:.1} ms to take it again); the translators told the line {} times, {} found the lane's lock held and waited {:.1} ms in all",
            u8::from(unfold_unlocked()),
            u[UNF_CALLS],
            ms(u[UNF_NS]),
            ms(u[UNF_MAX_NS]),
            u[UNF_UNLOCKED],
            ms(u[UNF_RELOCK_NS]),
            u[UNF_WAKES],
            u[UNF_WAKE_HELD],
            ms(u[UNF_WAKE_NS])
        );
    }
    crate::reaper::line(frames);
    let p: Vec<u64> = PRIO.iter().map(|c| c.swap(0, Relaxed)).collect();
    if prio_on() || p.iter().any(|&n| n != 0) {
        tracing::info!(
            "the line's fence priority, per frame (VICTORY_FENCE_PRIO={}): {:.2} entries of the path of a fence the title waits for went before an older entry, {:.1} looks at the line for the path and {:.2} of them found one, {:.2} submissions' lists asked to be translated first",
            u8::from(prio_on()),
            p[PRIO_AHEAD] as f64 / frames,
            p[PRIO_SCANS] as f64 / frames,
            p[PRIO_PATHS] as f64 / frames,
            p[PRIO_LISTS] as f64 / frames
        );
    }
    let f: Vec<u64> = FAST.iter().map(|c| c.swap(0, Relaxed)).collect();
    if fast() & 15 != 0 || f.iter().any(|&n| n != 0) {
        tracing::info!(
            "the line's fence lever, per frame (VICTORY_FENCE_FAST={}): {:.2} waits done that the fence's value did not meet (the              signal stood in the line of the flights in the air, or a present forced them), {:.2} signals or waits and {:.2} entries              of the compute queue that went before an older entry of another queue",
            fast() & 15,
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
        /// A submission that writes and reads title memory (ranges), and checks, when it goes, that the fences it stands
        /// behind have the values it needs.
        Writes(&'static str, Log, Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<(usize, u64)>),
        /// A submission whose lists are not known (the compute lane's gate holds back what it may touch).
        Unknown(&'static str, Log),
        /// A submission that stands for others, which take its place once it is free to go ([`Work::folded`]): its parts are
        /// plain submissions named so. `Hold` (if any) is what the unfold does first: it says it has begun and waits for the
        /// gate to open, as the unfold does while the driver makes a list.
        Fold(Vec<&'static str>, Log, Option<Hold>),
    }

    /// What an unfold of a test waits for: a flag it sets when it has begun, and the gate it waits at.
    #[derive(Clone)]
    struct Hold(Arc<std::sync::atomic::AtomicBool>, Arc<(Mutex<bool>, Condvar)>);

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
            matches!(
                self,
                T::Run(..) | T::Slow(..) | T::Group(..) | T::Round(..) | T::Peek(..) | T::Stamped(..) | T::Writes(..) | T::Unknown(..) | T::Fold(..)
            )
        }
        fn folded(&self) -> bool {
            matches!(self, T::Fold(..))
        }
        fn unfold(self) -> Vec<T> {
            let T::Fold(names, log, hold) = self else {
                return vec![self];
            };
            if let Some(Hold(began, gate)) = hold {
                began.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut open = gate.0.lock().unwrap();
                while !*open {
                    open = gate.1.wait(open).unwrap();
                }
            }
            names.into_iter().map(|name| T::Run(name, log.clone())).collect()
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
        fn compute_queue(queue: usize) -> bool {
            // (Queue 9 stands for the compute queue.)
            queue == 9
        }
        fn path_kind(&self, now: u32) -> prio::Kind {
            match self {
                &T::Signal(fence, value, _) => prio::Kind::Signal { polled: crate::fence::polled_pending(fence as This, value, now) },
                T::Wait(..) => prio::Kind::Wait,
                T::Present(..) | T::Aside(..) => prio::Kind::Present,
                _ => prio::Kind::Other,
            }
        }
        fn stage(&self) -> prio::Stage {
            match self {
                T::Signal(..) => prio::Stage::Signal,
                &T::Wait(fence, value) => prio::Stage::Wait { met: crate::fence::completed(fence as This) >= value },
                T::Present(..) | T::Aside(..) => prio::Stage::Present,
                _ => prio::Stage::Run,
            }
        }
        fn signal_of(&self) -> Option<(usize, u64)> {
            match self {
                &T::Signal(fence, value, _) => Some((fence, value)),
                _ => None,
            }
        }
        fn foot(&self) -> Foot {
            match self {
                T::Writes(_, _, writes, reads, _) => Foot::of(writes.clone(), reads.clone()),
                T::Unknown(..) => Foot::Unknown,
                _ => Foot::nothing(),
            }
        }
        fn apart(&self, older: &Reach) -> bool {
            match self {
                T::Writes(_, _, writes, reads, _) => {
                    let (mut writes, mut reads) = (writes.clone(), reads.clone());
                    clane::merge(&mut writes);
                    clane::merge(&mut reads);
                    older.apart_from(&reads, &writes)
                }
                T::Unknown(..) => false,
                _ => true,
            }
        }
        fn early(&self, queue: usize, bits: u64) -> u8 {
            // (Queue 9 stands for the compute queue; a wait stands for a wait for a memory value.)
            if queue == 9 && !self.shows() {
                let wanted = if matches!(self, T::Wait(..)) { FAST_VALUE } else { FAST_COMPUTE };
                if bits & wanted != 0 {
                    return 2;
                }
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
                T::Run(name, log) | T::Present(name, log) | T::Unknown(name, log) => log.lock().unwrap().push(name.into()),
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
                T::Writes(name, log, _, _, needs) => {
                    for (fence, value) in needs {
                        assert!(crate::fence::completed(fence as This) >= value, "{name} went before its fence had the value {value}");
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Round(name, _, log) => log.lock().unwrap().push(format!("{name} round {}", round())),
                T::Stamped(name, log, _) => log.lock().unwrap().push(format!("{name} stamp {}", stamp())),
                T::Peek(name, log) => {
                    let next = take_ahead();
                    log.lock().unwrap().push(format!("{name} saw {next:?}"));
                    // Asked once: it is gone.
                    assert!(take_ahead().is_none());
                }
                T::Fold(..) => unreachable!("a folded entry is unfolded, never done"),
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

    /// A title thread has waited on `fence` for a few ms and is still at it: the fence is marked as waited for.
    fn wait_on(fence: usize) {
        crate::fence::poll_begins(crate::fence::cell_of(fence as This));
        std::thread::sleep(std::time::Duration::from_millis(3));
        crate::fence::poll_pass(false);
    }

    fn look_bits(lane: &Lane<T>, bits: u64) {
        let limit = lane.lock().next;
        while lane.step_with(limit, bits) {}
    }

    /// `VICTORY_FENCE_PRIO`: a title thread waits for the fence the compute queue's signal sets. The lane does what that signal
    /// stands behind (the compute queue's entries and the graphics entries older than its wait) before the graphics entries the
    /// title called after the wait, which the oldest-first order does first; each queue keeps its own order.
    #[test]
    fn the_entries_a_polled_signal_stands_behind_go_before_newer_entries_of_other_queues() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let build = |log: &Log, f: usize, fs: usize| {
            let lane = Lane::new();
            lane.push(1, [run("g1", log)]);
            // (Queue 9 is the compute queue: a wait the graphics queue's first entry meets, then its run and its signal.)
            lane.push(9, [T::Wait(f, 1)]);
            lane.push(1, [run("g2", log)]);
            lane.push(9, [run("c1", log), T::Signal(fs, 1, log.clone())]);
            lane
        };
        // The order of the line, as ever, without the lever (and with it, when no title thread waits for the fence).
        let (log, f, fs) = (Log::default(), fence(), fence());
        crate::fence::set(f as This, 1);
        let lane = build(&log, f, fs);
        look_bits(&lane, 0);
        assert_eq!(*log.lock().unwrap(), ["g1", "g2", "c1", "signal 1"]);
        let (log, f, fs) = (Log::default(), fence(), fence());
        crate::fence::set(f as This, 1);
        let lane = build(&log, f, fs);
        look_bits(&lane, FAST_PRIO);
        assert_eq!(*log.lock().unwrap(), ["g1", "g2", "c1", "signal 1"], "nobody waits for the fence: no path");
        // A title thread waits for it: its signal's path first, then g2.
        let (log, f, fs) = (Log::default(), fence(), fence());
        crate::fence::set(f as This, 1);
        let lane = build(&log, f, fs);
        wait_on(fs);
        look_bits(&lane, FAST_PRIO);
        // (g1 is a submission of the graphics queue: it is not one of the kinds that go ahead, nor does it have to; the compute
        // queue's entries, which the path puts first, go before it.)
        assert_eq!(*log.lock().unwrap(), ["c1", "signal 1", "g1", "g2"]);
        assert_eq!(value(fs), 1);
    }

    /// The lever never moves an entry before an older one of its own queue: a wait that is not met holds its queue (and what
    /// is behind the signal), whatever the title thread waits for.
    #[test]
    fn the_lever_keeps_each_queue_in_its_order_and_a_wait_that_is_not_met_holds_its_queue() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, f, fs) = (Log::default(), fence(), fence());
        let lane = Lane::new();
        lane.push(1, [run("g1", &log)]);
        lane.push(9, [T::Wait(f, 1), run("c1", &log), T::Signal(fs, 1, log.clone())]);
        lane.push(1, [run("g2", &log)]);
        wait_on(fs);
        look_bits(&lane, FAST_PRIO);
        // (The wait is not met: the compute queue stands still, the graphics queue goes on.)
        assert_eq!(*log.lock().unwrap(), ["g1", "g2"]);
        assert_eq!(value(fs), 0);
        crate::fence::set(f as This, 1);
        look_bits(&lane, FAST_PRIO);
        assert_eq!(*log.lock().unwrap(), ["g1", "g2", "c1", "signal 1"]);
        assert_eq!(value(fs), 1);
    }

    /// A present is never moved ahead by the lever, and the queue behind it stays behind it.
    #[test]
    fn the_lever_does_not_move_a_present_and_the_queue_behind_it_stays_behind() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, fs) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("g1", &log), T::Present("p1", log.clone()), run("g2", &log)]);
        lane.push(9, [run("c1", &log), T::Signal(fs, 1, log.clone())]);
        wait_on(fs);
        look_bits(&lane, FAST_PRIO);
        let order = log.lock().unwrap().clone();
        let at = |name: &str| order.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} not done: {order:?}"));
        assert!(at("c1") < at("signal 1"));
        assert!(at("g1") < at("p1") && at("p1") < at("g2"), "{order:?}");
        // (The compute queue's path goes first.)
        assert_eq!(order[0], "c1", "{order:?}");
    }

    /// Only the oldest signal above the value of a fence is the one the title waits for: the signals of later waits queued behind
    /// it are not on the path, so what stands before them does not jump.
    #[test]
    fn only_the_oldest_pending_signal_of_a_polled_fence_starts_the_path() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, fs) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("g1", &log)]);
        lane.push(9, [run("c1", &log), T::Signal(fs, 1, log.clone()), run("c2", &log), T::Signal(fs, 2, log.clone())]);
        wait_on(fs);
        {
            let state = lane.lock();
            let mut nodes = Vec::new();
            path_nodes(&state.items, u64::MAX, crate::fence::poll_ms(), &mut nodes);
            let polled: Vec<bool> =
                nodes.iter().filter_map(|n| if let prio::Kind::Signal { polled } = n.kind { Some(polled) } else { None }).collect();
            assert_eq!(polled, [true, false]);
        }
        look_bits(&lane, FAST_PRIO);
        // (The path moves on as the signals are set: the second becomes the oldest pending one, within the bound of jumps.)
        assert_eq!(*log.lock().unwrap(), ["c1", "signal 1", "c2", "signal 2", "g1"]);
    }

    /// A wait that has just begun is not one the lever acts on (most are over in a few passes): the order is the line's.
    #[test]
    fn a_wait_that_has_just_begun_does_not_change_the_order() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, fs) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("g1", &log)]);
        lane.push(9, [run("c1", &log), T::Signal(fs, 1, log.clone())]);
        crate::fence::poll_begins(crate::fence::cell_of(fs as This));
        look_bits(&lane, FAST_PRIO);
        assert_eq!(*log.lock().unwrap(), ["g1", "c1", "signal 1"]);
    }

    /// An entry that is not a present of its own queue never goes before an older present of another queue.
    #[test]
    fn the_path_does_not_go_before_an_older_present() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, fs) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [T::Present("p1", log.clone())]);
        lane.push(9, [run("c1", &log), T::Signal(fs, 1, log.clone())]);
        wait_on(fs);
        look_bits(&lane, FAST_PRIO);
        assert_eq!(*log.lock().unwrap(), ["p1", "c1", "signal 1"]);
    }

    /// The jumps in a row are bounded: after a few entries of the path went before an older one, the older one goes.
    #[test]
    fn the_older_entry_goes_after_a_few_jumps_in_a_row() {
        let run = |name, log: &Log| T::Run(name, log.clone());
        let (log, fs) = (Log::default(), fence());
        let lane = Lane::new();
        lane.push(1, [run("g1", &log)]);
        lane.push(9, [run("c1", &log), run("c2", &log), run("c3", &log), run("c4", &log), run("c5", &log), run("c6", &log)]);
        lane.push(9, [T::Signal(fs, 1, log.clone())]);
        wait_on(fs);
        look_bits(&lane, FAST_PRIO);
        assert_eq!(*log.lock().unwrap(), ["c1", "c2", "c3", "c4", "g1", "c5", "c6", "signal 1"]);
    }

    /// The account of a fence wait that the STUCK dump gives: the signal's place in the line, what stands before it in its
    /// queue and how far along that is; and when no signal is in the line, why.
    #[test]
    fn the_account_of_a_polled_fence_names_its_signal_and_what_stands_before_it() {
        let (log, f, fs) = (Log::default(), fence(), fence());
        let lane = Lane::new();
        lane.push(1, [T::Run("g1", log.clone())]);
        lane.push(9, [T::Wait(f, 1), T::Run("c1", log.clone()), T::Signal(fs, 3, log.clone())]);
        let cell = crate::fence::cell_of(fs as This);
        let account = lane.account_of(cell);
        assert!(account.contains("signal of value 3"), "{account}");
        assert!(account.contains("place 4 of 4"), "{account}");
        assert!(account.contains("1 submissions translated and queued") && account.contains("1 waits for fences (1 not met)"), "{account}");
        assert!(account.contains("a wait for a fence"), "{account}");
        assert!(account.contains("1 entries of other queues are older"), "{account}");
        // No signal in the line: why.
        let lane = Lane::<T>::new();
        let account = lane.account_of(cell);
        assert!(account.contains("has not handed us a signal"), "{account}");
        crate::fence::note_signaller(fs as This, 2, 7);
        let account = lane.account_of(cell);
        assert!(account.contains("handed us the signal of 7"), "{account}");
        // The dump line itself names the thread's fence, however short its wait is.
        crate::fence::poll_begins(cell);
        let line = polled_report();
        assert!(line.contains("has waited for it") && line.contains("fence at 0x"), "{line}");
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

    /// `VICTORY_FENCE_FAST` bit 8: a wait of the compute queue (for a memory value) that is known to be met goes before older
    /// entries of the graphics queue, so the submission behind it is the compute queue's first entry, which bit 4 takes ahead.
    #[test]
    fn a_wait_of_the_compute_queue_that_is_met_goes_ahead_with_bit_eight() {
        for (bits, expected) in [(FAST_COMPUTE, ["g1", "c1"]), (FAST_COMPUTE | FAST_VALUE, ["c1", "g1"])] {
            let (log, f) = (Log::default(), fence());
            crate::fence::set(f as This, 1);
            let lane = Lane::new();
            lane.push(1, [T::Run("g1", log.clone())]);
            lane.push(9, [T::Wait(f, 1), T::Run("c1", log.clone())]);
            look_bits(&lane, bits);
            assert_eq!(*log.lock().unwrap(), expected, "bits {bits}");
        }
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

    /// A split line (the compute queue is queue 9 in these tests), with or without the gate.
    fn split_lane(gate: bool) -> Lane<T> {
        let lane = Lane::new();
        lane.split(true, gate);
        lane
    }

    /// The entries `role` does, looking once at what is in the line now.
    fn lane_does(lane: &Lane<T>, role: Role) -> usize {
        let limit = lane.lock().next;
        let mut done = 0;
        while lane.step_role(limit, 0, role) {
            done += 1;
        }
        done
    }

    fn writes(name: &'static str, log: &Log, writes: &[(usize, usize)], reads: &[(usize, usize)]) -> T {
        T::Writes(name, log.clone(), writes.to_vec(), reads.to_vec(), Vec::new())
    }

    /// `VICTORY_COMPUTE_LANE`: each lane of a split line does only its own queues, whoever came first; a line that is not split
    /// does the oldest first as before.
    #[test]
    fn each_lane_of_a_split_line_does_only_its_own_queues() {
        let fill = |lane: &Lane<T>, log: &Log| {
            lane.push(1, [T::Run("g1", log.clone())]);
            lane.push(9, [T::Run("c1", log.clone())]);
            lane.push(1, [T::Run("g2", log.clone())]);
            lane.push(9, [T::Run("c2", log.clone())]);
        };
        let (log, lane) = (Log::default(), split_lane(false));
        fill(&lane, &log);
        assert_eq!(lane_does(&lane, Role::Compute), 2);
        assert_eq!(*log.lock().unwrap(), ["c1", "c2"]);
        assert_eq!(lane_does(&lane, Role::Main), 2);
        assert_eq!(*log.lock().unwrap(), ["c1", "c2", "g1", "g2"]);
        {
            let state = lane.lock();
            assert_eq!((state.runs, state.items.len()), (0, 0));
        }
        // The other way round.
        let (log, lane) = (Log::default(), split_lane(false));
        fill(&lane, &log);
        assert_eq!(lane_does(&lane, Role::Main), 2);
        assert_eq!(lane_does(&lane, Role::Compute), 2);
        assert_eq!(*log.lock().unwrap(), ["g1", "g2", "c1", "c2"]);
        // Not split: one lane, the oldest first.
        let (log, lane) = (Log::default(), Lane::new());
        fill(&lane, &log);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["g1", "c1", "g2", "c2"]);
    }

    /// The compute queue stands at the graphics queue's fence and the graphics queue at the compute queue's: each lane goes on when
    /// the other has signalled, in its queue's order, and the values are the ones the title gave.
    #[test]
    fn the_lanes_of_a_split_line_wait_for_each_others_fences_and_keep_their_queues_order() {
        let (log, f, h) = (Log::default(), fence(), fence());
        let lane = split_lane(false);
        lane.push(9, [T::Wait(f, 1), T::Run("c1", log.clone())]);
        lane.push_behind(9, false, T::Signal(h, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [T::Run("g1", log.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [T::Wait(h, 1), T::Run("g2", log.clone())]);
        assert_eq!(lane_does(&lane, Role::Compute), 0, "the wait is not met");
        assert_eq!(lane_does(&lane, Role::Main), 2, "g1 and its signal; then the graphics queue stands at the compute queue's fence");
        assert_eq!((value(f), value(h)), (1, 0));
        assert_eq!(lane_does(&lane, Role::Compute), 3, "the wait, c1 and the signal");
        assert_eq!(value(h), 1);
        assert_eq!(lane_does(&lane, Role::Main), 2, "the wait and g2");
        assert_eq!(*log.lock().unwrap(), ["g1", "signal 1", "c1", "signal 1", "g2"]);
    }

    /// A present comes behind everything given before it, the compute queue's too; when nothing else is free and a wait of the
    /// compute queue is not met, the compute lane forces it for the present, as one lane would.
    #[test]
    fn a_present_of_a_split_line_stands_at_the_compute_queues_older_entries_and_forces_them() {
        let (log, f) = (Log::default(), fence());
        let lane = split_lane(false);
        lane.push(1, [T::Run("g1", log.clone())]);
        lane.push(9, [T::Run("c1", log.clone())]);
        lane.push(1, [T::Present("shown", log.clone())]);
        assert_eq!(lane_does(&lane, Role::Main), 1, "the present stands at c1");
        assert_eq!(lane_does(&lane, Role::Compute), 1);
        assert_eq!(lane_does(&lane, Role::Main), 1);
        assert_eq!(*log.lock().unwrap(), ["g1", "c1", "shown"]);
        // The compute queue's wait is never met: the present forces it.
        let (log, lane) = (Log::default(), split_lane(false));
        lane.push(9, [T::Wait(f, 77), T::Run("c1", log.clone())]);
        lane.push(1, [T::Run("g1", log.clone())]);
        lane.push(1, [T::Present("shown", log.clone())]);
        assert_eq!(lane_does(&lane, Role::Main), 1, "g1; the present asks for the compute queue to be forced");
        assert_eq!(lane.lock().force_c, Some(3));
        assert_eq!(lane_does(&lane, Role::Compute), 2, "the wait, forced, and c1");
        assert!(lane.lock().force_c.is_none());
        assert_eq!(lane_does(&lane, Role::Main), 1);
        assert_eq!(*log.lock().unwrap(), ["g1", "c1", "shown"]);
        assert_eq!(FORCED_HERE.with(|f| f.get()), 1);
        // With one lane that has the compute queue's entry as its oldest, the same wait is forced by the same rule.
        let (log, lane) = (Log::default(), Lane::new());
        lane.push(9, [T::Wait(f, 77), T::Run("c1", log.clone())]);
        lane.push(1, [T::Present("shown", log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["c1", "shown"]);
    }

    /// The gate: a compute submission goes before older graphics entries only if it reads nothing they write and writes
    /// nothing they write; one that does, and one behind an entry that is not known, waits for them.
    #[test]
    fn the_gate_holds_a_compute_submission_behind_the_older_graphics_entries_it_touches() {
        // It reads what an older submission writes: held until that is done.
        let (log, lane) = (Log::default(), split_lane(true));
        lane.push(1, [writes("g1", &log, &[(0, 100)], &[])]);
        lane.push(9, [writes("c1", &log, &[], &[(50, 60)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 0);
        assert_eq!(lane.lock().running_c, None, "put back where it was");
        assert_eq!(lane_does(&lane, Role::Main), 1);
        assert_eq!(lane_does(&lane, Role::Compute), 1);
        assert_eq!(*log.lock().unwrap(), ["g1", "c1"]);
        // It writes what an older submission writes, or what it reads.
        for (older_writes, older_reads) in [(vec![(0, 100)], vec![]), (vec![], vec![(0, 100)])] {
            let (log, lane) = (Log::default(), split_lane(true));
            lane.push(1, [writes("g1", &log, &older_writes, &older_reads)]);
            lane.push(9, [writes("c1", &log, &[(90, 95)], &[])]);
            assert_eq!(lane_does(&lane, Role::Compute), 0);
            assert_eq!(lane_does(&lane, Role::Main), 1);
            assert_eq!(lane_does(&lane, Role::Compute), 1);
        }
        // Reading what an older submission reads is no conflict.
        let (log, lane) = (Log::default(), split_lane(true));
        lane.push(1, [writes("g1", &log, &[(300, 400)], &[(0, 100)])]);
        lane.push(9, [writes("c1", &log, &[], &[(50, 60)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 1);
        // It touches nothing they write: it goes first, and the gate's second look finds it still first of its queue.
        let (log, lane) = (Log::default(), split_lane(true));
        lane.push(1, [writes("g1", &log, &[(0, 100)], &[])]);
        lane.push(9, [writes("c1", &log, &[(500, 510)], &[(200, 300)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 1);
        assert_eq!(lane_does(&lane, Role::Main), 1);
        assert_eq!(*log.lock().unwrap(), ["c1", "g1"]);
        // What is younger than it does not hold it.
        let (log, lane) = (Log::default(), split_lane(true));
        lane.push(9, [writes("c1", &log, &[], &[(50, 60)])]);
        lane.push(1, [writes("g1", &log, &[(0, 100)], &[])]);
        assert_eq!(lane_does(&lane, Role::Compute), 1);
        // An older entry that is not known holds it, whatever it is.
        let (log, lane) = (Log::default(), split_lane(true));
        lane.push(1, [T::Unknown("g1", log.clone())]);
        lane.push(9, [writes("c1", &log, &[], &[(500, 510)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 0);
        assert_eq!(lane_does(&lane, Role::Main), 1);
        assert_eq!(lane_does(&lane, Role::Compute), 1);
        // The entry the graphics lane is doing counts as pending (its writes are known when what it took along is).
        let (log, lane) = (Log::default(), split_lane(true));
        lane.lock().next = 5;
        {
            let mut state = lane.lock();
            state.running = Some(1);
            state.running_foot = Some((3, Foot::of(vec![(0, 100)], vec![])));
        }
        lane.push(9, [writes("c1", &log, &[], &[(50, 60)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 0);
        lane.lock().running_foot = Some((3, Foot::Unknown));
        lane.push(9, [writes("c2", &log, &[], &[(500, 510)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 0, "not known yet: held");
        {
            // (What the graphics lane's step would have done: it is done, and the gate is looked at again.)
            let mut state = lane.lock();
            state.running = None;
            state.running_foot = None;
            state.epoch += 1;
        }
        assert_eq!(lane_does(&lane, Role::Compute), 2);
        // Without the gate it goes at once.
        let (log, lane) = (Log::default(), split_lane(false));
        lane.push(1, [writes("g1", &log, &[(0, 100)], &[])]);
        lane.push(9, [writes("c1", &log, &[], &[(50, 60)])]);
        assert_eq!(lane_does(&lane, Role::Compute), 1);
    }

    /// Whatever the order the title's calls and the two lanes' steps come in: each queue's entries are done in its order,
    /// signals take the values the title gave them in order, an entry behind a wait goes only when the fence has the value, a
    /// present comes after everything given before it on both queues, and with the gate a submission never goes before an older
    /// one of the other lane that writes what it reads or writes. Nothing is lost or done twice, and the line ends empty.
    #[test]
    fn two_lanes_keep_the_queues_order_the_waits_the_presents_and_the_gate_whatever_the_interleaving() {
        struct Random(u64);
        impl Random {
            fn next(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as usize % n.max(1)
            }
        }
        let leak = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        for gate in [false, true] {
            for seed in 1..=150u64 {
                let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                let (log, lane) = (Log::default(), split_lane(gate));
                // The graphics queue's fence takes 1, 2, ...; the compute queue's 1001, 1002, ... (told apart in the log).
                let (fa, fc) = (fence(), fence());
                let (mut va, mut vc) = (0u64, 1000u64);
                // What each queue was given, in order (names in the log), what each submission touches, and the waits
                // that stand before the next submission of a queue.
                let mut queues: [Vec<String>; 2] = [Vec::new(), Vec::new()];
                let mut touches: Vec<(String, bool, Vec<(usize, usize)>, Vec<(usize, usize)>)> = Vec::new();
                let mut presents: Vec<String> = Vec::new();
                let mut needs: [Vec<(usize, u64)>; 2] = [Vec::new(), Vec::new()];
                let mut id = 0u64;
                let block = |random: &mut Random| -> Vec<(usize, usize)> {
                    let b = random.next(8) * 100;
                    if random.next(3) == 0 { Vec::new() } else { vec![(b, b + 100)] }
                };
                for _ in 0..140 {
                    match random.next(11) {
                        0 | 1 => {
                            // A graphics submission on queue 1 or 2.
                            id += 1;
                            let name = leak(format!("r{id}"));
                            let (w, r) = (block(&mut random), block(&mut random));
                            touches.push((name.to_string(), false, w.clone(), r.clone()));
                            queues[0].push(name.to_string());
                            lane.push(1, [T::Writes(name, log.clone(), w, r, std::mem::take(&mut needs[0]))]);
                        }
                        2 | 3 => {
                            // A compute submission, behind a wait for a graphics value the title has already signalled.
                            if va > 0 && random.next(2) == 0 {
                                let v = 1 + random.next(va as usize) as u64;
                                lane.push(9, [T::Wait(fa, v)]);
                                needs[1].push((fa, v));
                            }
                            id += 1;
                            let name = leak(format!("r{id}"));
                            let (w, r) = (block(&mut random), block(&mut random));
                            touches.push((name.to_string(), true, w.clone(), r.clone()));
                            queues[1].push(name.to_string());
                            lane.push(9, [T::Writes(name, log.clone(), w, r, std::mem::take(&mut needs[1]))]);
                        }
                        4 => {
                            va += 1;
                            let value = va;
                            queues[0].push(format!("signal {value}"));
                            let now_log = log.clone();
                            lane.push_behind(1, false, T::Signal(fa, value, log.clone()), || {
                                now_log.lock().unwrap().push(format!("signal {value}"));
                                crate::fence::set(fa as This, value);
                            });
                        }
                        5 => {
                            vc += 1;
                            let value = vc;
                            queues[1].push(format!("signal {value}"));
                            let now_log = log.clone();
                            lane.push_behind(9, false, T::Signal(fc, value, log.clone()), || {
                                now_log.lock().unwrap().push(format!("signal {value}"));
                                crate::fence::set(fc as This, value);
                            });
                        }
                        6 => {
                            // The graphics queue waits for a compute value the title has already signalled.
                            if vc > 1000 {
                                let v = 1001 + random.next((vc - 1000) as usize) as u64;
                                lane.push_behind(1, crate::fence::completed(fc as This) < v, T::Wait(fc, v), || {});
                                needs[0].push((fc, v));
                            }
                        }
                        7 => {
                            id += 1;
                            let name = leak(format!("p{id}"));
                            presents.push(name.to_string());
                            queues[0].push(name.to_string());
                            lane.push(1, [T::Present(name, log.clone())]);
                        }
                        8 => {
                            lane_does(&lane, Role::Main);
                        }
                        _ => {
                            lane_does(&lane, Role::Compute);
                        }
                    }
                    if random.next(3) == 0 {
                        lane_does(&lane, if random.next(2) == 0 { Role::Main } else { Role::Compute });
                    }
                }
                // Everything the title gave goes: the lanes look in turns until neither moves (a present forces what stands).
                for _ in 0..1000 {
                    let moved = lane_does(&lane, Role::Main) + lane_does(&lane, Role::Compute);
                    if moved == 0 {
                        break;
                    }
                }
                let state = lane.lock();
                assert!(state.items.is_empty() && state.running.is_none() && state.running_c.is_none(), "seed {seed}: the line did not end empty");
                assert_eq!((state.presents, state.runs), (0, 0), "seed {seed}");
                drop(state);
                let log = log.lock().unwrap().clone();
                let at = |name: &str| log.iter().position(|l| l == name);
                // Each queue's entries are done once and in its order.
                for (q, names) in queues.iter().enumerate() {
                    let mut last = None;
                    for name in names {
                        let place = at(name).unwrap_or_else(|| panic!("seed {seed} gate {gate}: {name} was not done; log {log:?}"));
                        assert_eq!(log.iter().filter(|l| *l == name).count(), 1, "seed {seed}: {name} twice");
                        assert!(last.is_none_or(|l| l < place), "seed {seed} gate {gate}: queue {q} out of order at {name}: {log:?}");
                        last = Some(place);
                    }
                }
                // A present comes after everything given before it, on both queues (ids are in the title's order).
                for present in &presents {
                    let number: u64 = present[1..].parse().unwrap();
                    let place = at(present).unwrap();
                    for (name, ..) in &touches {
                        if name[1..].parse::<u64>().unwrap() < number {
                            assert!(at(name).unwrap() < place, "seed {seed} gate {gate}: {name} after the present {present}: {log:?}");
                        }
                    }
                }
                // The gate: no compute submission before an older graphics one it conflicts with.
                if gate {
                    for (c, is_compute, cw, cr) in &touches {
                        if !is_compute {
                            continue;
                        }
                        let cn: u64 = c[1..].parse().unwrap();
                        for (g, g_compute, gw, gr) in &touches {
                            if *g_compute || g[1..].parse::<u64>().unwrap() >= cn {
                                continue;
                            }
                            let touching = |a: &[(usize, usize)], b: &[(usize, usize)]| a.iter().any(|x| b.iter().any(|y| x.0 < y.1 && y.0 < x.1));
                            if touching(gw, cr) || touching(gw, cw) || touching(gr, cw) {
                                assert!(at(g).unwrap() < at(c).unwrap(), "seed {seed}: {c} went before the older {g} that it touches: {log:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// A lane that is served by a thread of its own, with `VICTORY_UNFOLD_UNLOCKED` on (`on`) or off for it.
    fn served(on: bool) -> &'static Lane<T> {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        lane.unlocked_forced.store(if on { 1 } else { 2 }, Relaxed);
        std::thread::spawn(|| lane.serve());
        lane
    }

    fn hold() -> (Hold, Arc<std::sync::atomic::AtomicBool>, Arc<(Mutex<bool>, Condvar)>) {
        let began = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        (Hold(began.clone(), gate.clone()), began, gate)
    }

    fn open(gate: &Arc<(Mutex<bool>, Condvar)>) {
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
    }

    fn until(what: &str, mut done: impl FnMut() -> bool) {
        let began = Instant::now();
        while !done() {
            assert!(began.elapsed() < Duration::from_secs(20), "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// `VICTORY_UNFOLD_UNLOCKED`: the lane does what it does with the lock held, in the same order, and leaves the counts of
    /// the line as it did: the parts of an entry go where it stood, whatever comes in meanwhile goes behind them, in a line
    /// of any shape (a folded entry first of its queue, behind another of its queue that takes it along, in front of presents,
    /// signals and the entries of other queues).
    #[test]
    fn an_unfold_without_the_lock_leaves_the_line_as_one_with_it_does() {
        let one = |on: bool, seed: u64| {
            let (log, f) = (Log::default(), fence());
            let lane = Lane::new();
            lane.unlocked_forced.store(if on { 1 } else { 2 }, Relaxed);
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = move |n: u64| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng % n
            };
            const NAMES: [&str; 12] = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "n10", "n11"];
            let mut name = 0;
            let mut fresh = || {
                name += 1;
                NAMES[name % 12]
            };
            let mut value = 0;
            for _ in 0..(3 + next(8)) {
                let queue = 1 + next(2) as usize;
                let job = match next(6) {
                    0 | 1 => T::Fold((0..1 + next(3)).map(|_| fresh()).collect(), log.clone(), None),
                    2 => T::Run(fresh(), log.clone()),
                    3 => T::Group(vec![fresh()], log.clone(), Vec::new()),
                    4 => {
                        value += 1;
                        T::Signal(f, value, log.clone())
                    }
                    _ => T::Present(fresh(), log.clone()),
                };
                lane.push(queue, [job]);
            }
            look(&lane);
            let state = lane.lock();
            assert!(state.unfolding.is_empty() && state.running.is_none(), "seed {seed}");
            let counts = (state.presents, state.runs, state.items.len());
            drop(state);
            let said = log.lock().unwrap().clone();
            (said, counts)
        };
        for seed in 1..=200 {
            let (locked, a) = one(false, seed);
            let (unlocked, b) = one(true, seed);
            assert_eq!(locked, unlocked, "seed {seed}");
            assert_eq!((a, b), ((0, 0, 0), (0, 0, 0)), "seed {seed}");
        }
        // The parts of an entry that the one before it in its queue takes along (the unfold in `gather`) and of one that stands
        // among entries of other queues.
        for on in [false, true] {
            let log = Log::default();
            let lane = Lane::new();
            lane.unlocked_forced.store(if on { 1 } else { 2 }, Relaxed);
            lane.push(1, [T::Group(vec!["g"], log.clone(), Vec::new())]);
            lane.push(2, [T::Run("b1", log.clone())]);
            lane.push(1, [T::Fold(vec!["a1", "a2"], log.clone(), None)]);
            lane.push(2, [T::Fold(vec!["b2", "b3"], log.clone(), None)]);
            lane.push(1, [T::Run("a3", log.clone())]);
            look(&lane);
            assert_eq!(*log.lock().unwrap(), ["g", "b1", "a1", "a2", "b2", "b3", "a3"], "unlocked {on}");
        }
    }

    /// With the lock let go, a translator that finishes a recording (it tells the line, [`Lane::wake`]) does not wait for the
    /// lane's unfold, the title's calls come in behind the entry that is being unfolded, and a queue with an entry out of the line
    /// is busy: nothing of it is done on the spot, past it. With the lock held (the control) the translator waits.
    #[test]
    fn the_translators_do_not_wait_for_a_slow_unfold_and_the_title_cannot_go_past_it() {
        // The control: held, the line's lock is the unfold's.
        let lane = served(false);
        let (hold_it, began, gate) = hold();
        let log = Log::default();
        lane.push(1, [T::Fold(vec!["a1", "a2"], log.clone(), Some(hold_it))]);
        until("the unfold began", || began.load(std::sync::atomic::Ordering::SeqCst));
        let told = std::thread::spawn(move || lane.wake());
        std::thread::sleep(Duration::from_millis(100));
        assert!(!told.is_finished(), "with the lock held a translator's call waits for the unfold");
        open(&gate);
        told.join().unwrap();
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["a1", "a2"]);

        // Without the lock.
        let lane = served(true);
        let (hold_it, began, gate) = hold();
        let (log, f) = (Log::default(), fence());
        lane.push(1, [T::Fold(vec!["a1", "a2"], log.clone(), Some(hold_it))]);
        lane.push(1, [T::Run("a3", log.clone())]);
        until("the unfold began", || began.load(std::sync::atomic::Ordering::SeqCst));
        // (Many translators tell the line at once.)
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..8 {
            let tx = tx.clone();
            std::thread::spawn(move || {
                lane.wake();
                tx.send(()).unwrap();
            });
        }
        for _ in 0..8 {
            rx.recv_timeout(Duration::from_secs(5)).expect("a translator's call waited for the unfold");
        }
        {
            let state = lane.lock();
            assert_eq!(state.unfolding, [(0, 1)], "the entry is marked as being unfolded");
            assert_eq!(state.items.len(), 1, "and it is not in the line");
            assert_eq!(state.running, Some(1), "its queue is the one being done");
        }
        // The title's calls: a signal behind the submission that is being unfolded is put in the line, not done on the spot
        // (`now` would panic), and a submission goes behind it.
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("done past an entry that is being unfolded"));
        lane.push(1, [T::Run("a4", log.clone())]);
        // A queue that has nothing in the line or being done goes on the spot, as before.
        let mut done = false;
        lane.push_behind(2, false, T::Signal(f, 5, log.clone()), || done = true);
        assert!(done);
        assert_eq!(lane.lock().unfolding.len(), 1);
        open(&gate);
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["a1", "a2", "a3", "signal 1", "a4"]);
        let state = lane.lock();
        assert_eq!((state.runs, state.presents, state.items.len(), state.unfolding.len()), (0, 0, 0, 0));
    }

    /// A drain does not find the line empty while an entry is out of it to be unfolded.
    #[test]
    fn a_drain_waits_for_an_entry_that_is_out_of_the_line() {
        let lane = Lane::<T>::new();
        let refused = || crate::degrade::Start::Refused;
        // Nothing in the line, nothing out: there is nothing to wait for.
        assert!(!lane.drain_with(refused));
        lane.lock().unfolding.push((7, 1));
        assert!(lane.drain_with(refused), "it stands and waits");
        lane.lock().unfolding.clear();
        assert!(!lane.drain_with(refused));
    }

    /// With two lanes, the other lane does not go past an entry that is out of the line to be unfolded (it was, with the lock
    /// held, in the line, and the other lane's entries that go past it were held by its number all the same); when its parts
    /// are in, it looks again.
    #[test]
    fn the_other_lane_does_not_go_past_an_entry_that_is_being_unfolded() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        lane.split(true, false);
        lane.unlocked_forced.store(1, Relaxed);
        let (hold_it, began, gate) = hold();
        let log = Log::default();
        lane.push(1, [T::Fold(vec!["a1", "a2"], log.clone(), Some(hold_it))]);
        lane.push(9, [T::Run("c1", log.clone())]);
        let limit = lane.lock().next;
        let main = std::thread::spawn(move || lane.look_role(limit, Role::Main));
        until("the unfold began", || began.load(std::sync::atomic::Ordering::SeqCst));
        // (The compute lane looks while the graphics lane is in the driver: it must not do c1, which stands behind the entry.)
        assert!(!lane.step_role(limit, 0, Role::Compute));
        assert!(log.lock().unwrap().is_empty());
        open(&gate);
        main.join().unwrap();
        // The parts are in, and the compute lane was asked to look again.
        {
            let state = lane.lock();
            assert!(state.unfolding.is_empty());
            assert!(state.asked_c > state.served_c, "the compute lane is asked to look again");
            assert!(state.epoch > 0, "and a refusal of its gate made while the entry was out is stale");
        }
        assert_eq!(lane_does(lane, Role::Compute), 1);
        assert_eq!(*log.lock().unwrap(), ["a1", "a2", "c1"]);
    }
}

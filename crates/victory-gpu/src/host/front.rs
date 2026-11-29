//! The whole preparing of the next submission, begun while this one is sent
//! (`VICTORY_STAGE_A=1` with `VICTORY_STAGE_A_STEPS=1`; off by default): stage A of
//! a two-stage prepare.
//!
//! A submission's preparing is two stages. Stage A reads title memory and writes host
//! copies and title memory: the write watch asked, the title's bytes under flights'
//! writes, the copies refreshed, the steps (title buffer copies, fills, places,
//! declarations of what shaders write). Stage B is what the card sees: the snapshots,
//! the declarations, `card_before` (the take, the list that brings the card's copies up
//! to date), the heaps' records, the send, the flight in the line, the landing. The
//! thread of submissions did both for one submission before it began the next. Here the
//! thread `victory-front` does stage A of the next submission from the moment the one
//! before has taken what goes up to the card (and has put its places into the copies),
//! while the thread of submissions sends it; the thread of submissions then goes on with
//! the next at its snapshots ([`Host::submit`] takes what was done, [`take`]).
//!
//! What makes it safe, each a test or an argument:
//!
//! 1. **Order of the writes into title memory and the take.** The steps of the next
//!    submission write title memory and mark host copies for the next take
//!    (`Step::Copy`, `send_copied`). They begin only after the take of the one before
//!    (the offer is made from `card_before`'s callback, or after the places are in the
//!    copies when it has some), so no copy of the one before's sends holds a byte of
//!    the next one's. The take of the next submission is its own, later.
//! 2. **It is the next submission and nothing else.** The entry offered is the first
//!    of the whole line and is a submission of the queue being done; it has taken along
//!    what it can ([`crate::queue::prefold_next`]) and nothing more is taken into it
//!    (`prepared` in the line's entry), so the lists the thread prepared are the ones the thread of
//!    submissions runs, in the same order and parts ([`take`] looks, and stops the
//!    process if they are not: nothing done by the steps can be taken back). The line's
//!    order is the order of the steps: no submission of another queue goes between.
//! 3. **No waiting, no sweep, nothing of the lane's.** Anything that would make the
//!    thread of submissions wait (flights that write what is read, title bytes under
//!    flights' writes that cannot be put in beside them), plan steps for the card
//!    (`card_steps`), cut the submission (`cut_for`), sweep or take the submission lock
//!    declines the offer before any step is done: the thread of submissions does the
//!    whole stage A then, as before. The thread does not hold the lock of submissions,
//!    gives nothing to the queue, signals nothing and takes no `QUEUE_ORDER`: fences,
//!    signals and the order of the queue are the thread of submissions' alone.
//! 4. **What the title's steps would do on the other thread.** A step of ours that runs
//!    closures (`Step::Run`, `Step::Host`, `Step::Plane`) touches state of other
//!    threads' (descriptors, the heaps' round): such a submission is declined. What is
//!    left is refreshes, title buffer copies, fills, places, declarations and texture
//!    refreshes, which are what the thread of submissions did.
//! 5. **Flights.** What the one before declared written is in the line (`PendingFlight`,
//!    `VICTORY_PENDING_FLIGHT=1`, which this needs) before the offer, so what the
//!    thread asks of flights ([`late_blocked`], [`stale_under_flights`], `air`) includes
//!    it, and so are the destinations of the copies it does on the card
//!    (`Line::pending_copies`: until it is a flight in the line, the thread would refresh
//!    another host copy of them from title memory the copy has not reached yet);
//!    flights only land from then on (what is written only shrinks), and the thread
//!    of submissions finds the same or less when it takes what was done.
//! 6. **Numbers.** The thread takes the submission's number (`STARTED`) before its
//!    steps; threads that would take one between (a submission that is waited for,
//!    `Host::execute`) wait until it is taken ([`lock_quiet`]: decided under the submission
//!    lock, which is where the thread of submissions takes and offers), so numbers stay in
//!    the order of the lists.
//! 7. **A submission that is cut is not offered.** While the first half of a submission cut in two is
//!    sent, the line's first entry is not the next one (the second half is on the stack): nothing is
//!    offered then ([`split_pending`]), or the lists the thread prepared would not be those that come next.
//!
//! 8. **What more it may do (`VICTORY_STAGE_A_RELAX`, [`relax`]).** Point 4 is the default: steps that run closures
//!    decline the submission. Each kind of `Host` step says what it is ([`relax::Kind`]) and what it does to what
//!    others read; the ones that only note something for later (with the submission's number, which the thread takes
//!    before its steps), read title memory into the list's own scratch, or fill a movie plane, are let through by a
//!    bit each; the ones that call the host queue or write what the send of the submission before reads, and
//!    `Step::Run`, never are. Bits 8 and 16 make the thread wait, at most 150 ms in all and before any step, for the flights
//!    the submission reads from or whose declared bytes it must refresh, where the thread of submissions would have
//!    planned the reads for the card or waited: a wait that is not over gives the submission back, as before. Every
//!    decline names what it needs ([`Declined`]), and the frame line counts by need and by kind of step.
//! 9. **The entry after the next (`VICTORY_STAGE_A_DEEP`).** With the next submission's number taken the thread offers
//!    the refreshes of the entry after it (named by the lane when it offered the next: [`crate::queue::deeper_next`])
//!    to the thread of the refreshes, for the copies the next submission does nothing to (`prefetch::offer_deep`).
//!    The lane joins this thread first and the other second, before it takes anything of the next submission.
//! 10. **The card's steps (`VICTORY_STAGE_A_PLAN`, [`plan`]).** A submission that reads what flights write is not declined
//!     when the plan for the card can be made: the thread plans it ([`Host::plan_ahead`]) from the line with the
//!     submission being sent in it, as the thread of submissions would after the send, asks, refreshes and does the steps
//!     that are left (the fills of upload memory among them: the list's own memory), and hands the plan over with what it
//!     did: the thread of submissions sends the plan's list in front of the submission's, as when it plans. The plan is
//!     committed (the descriptor slots made) only at the point of no return, after the line's generation was looked at
//!     again; before that, giving the submission back leaves no trace.
//!
//! 11. **The asking beside the planning (`VICTORY_STAGE_A_ASK_ASIDE`).** The plan for the card (7 ms a frame, in the few
//!     submissions that have one) and the asking of the write watch (3.6 ms a frame) do not depend on each other: with the
//!     plan about to be made, the asking of the submission's own lists is offered to a thread of its own
//!     ([`askaside::begin_front`], as the thread of submissions does for its own) and joined where the asking used to be; what
//!     the plan's list adds is asked after the join (`watch::ask_more`), and a wait for flights in between (they land title
//!     memory) makes the whole asking be made again, as on the thread of submissions.
//! 12. **A second thread for the entry after the next (`VICTORY_STAGE_A_FRONT2`, [`front2`]).** With the number taken, the
//!     asking and the refreshes of the spans of the entry after the next that this submission leaves alone, by copy and by
//!     range, and that nothing in the air writes, are done by a thread of their own beside the steps here, and left as a
//!     certificate: when that entry's turn comes this thread takes the spans that still stand as done (neither asked nor
//!     refreshed again). Ownership of every copy and range across the three stages, and what each condition rests on, is in
//!     [`front2`].
//! 13. **The look ahead (`VICTORY_STAGE_A_LOOKAHEAD`, [`crate::queue::prefold_next`]).** The title interleaves queues, so the
//!     first of the line is mostly an entry of another queue (22 of 26 asks that were not made, ALL-ARCH2R-a). With the switch
//!     the submission offered is the oldest submission of the whole line (and no other submission can be done before it:
//!     the lane does the oldest of the first entries of its queues that is free to go, and what stands before it on its own
//!     queue is a signal or a wait that is met now, which goes first by itself, and is not taken along into it), not only the
//!     first of the line when it is of the queue being done. Points 1 to 12 hold unchanged for it: the lists stay in the same
//!     order, `prepared` stops anything being taken into it, `take` compares. A wait that is not met (for a fence or a memory
//!     value) or a present before it on its queue still names nothing: the lane would stand at it for as long as the card
//!     or the CPU takes, and a younger submission of another queue would go first; and a wait that a signal ahead is to
//!     meet is not met by it when the signal goes (the fence is set behind the flights in the air, `late_signal`), so the
//!     order cannot be told either. What stands before it in the line on other queues is waits and signals only (it is
//!     the oldest submission): nothing there writes the memory its lists read, so it is no hazard to the work. **A present of
//!     any queue before it names nothing** (STAGE7): the present's own submission to the host (`Host::present_planes`, the copy
//!     to the back buffer, [`Host::execute_own`]) goes through [`Host::submit`], takes the next number and calls [`take`] with
//!     its own list, so a submission numbered before it would be given the numbers out of the lane's order (`bury` and
//!     `FINISHED` free what is retired by number) and the present would stop the process at [`take`]; that submission
//!     offers the one after it when it is done, from its own `card_before` (counted: "named while the lane did a present").
//!     **`VICTORY_STAGE_A_PICK`** names the submission the lane does next when the oldest is held by a wait that is not met:
//!     see [`crate::queue::pick`].
//! 14. **The sweep (`VICTORY_STAGE_A_SWEEP_DUE`).** The lane settles every flight in the air once in 1.5 s (`prepare::sweep_due`);
//!     a submission it settles for is not prepared beside the send ([`sweep_only_when_due`]). Before, every submission was
//!     declined for it whenever it came (`late_free_present()` alone), so stage A was never done in the game.
//!
//! What is not done on the thread: the snapshots, the declarations of picked ranges, the
//! take (they are stage B), and the submissions that wait for flights unless a bit says wait or the plan is made.

use super::*;

/// Whether stage A of the next submission is done by the thread
/// ([`crate::queue::stage_front`]; it needs the flights' pending registration, and the one asking).
///
/// (May change while the title runs, `VICTORY_AB`: [`offer`] reads it once; [`join`] and [`take`] look at what
/// there is whatever it says.)
pub(super) fn on() -> bool {
    why_off().is_none()
}

/// What keeps [`on`] from being true now, if anything (the first of the conditions that does not hold).
fn why_off() -> Option<&'static str> {
    // (Not with the compute lane on a queue of its own, `lanes`: the thread would prepare the card's steps before it is
    // known which queue they are for.)
    if lanes::lists_compute() {
        Some("the compute lane is on a queue of its own (VICTORY_ASYNC_COMPUTE=2)")
    } else if !prefetch::on() {
        Some("the refreshes begun early are off (VICTORY_PIPELINE_PREPARE, VICTORY_STAGE_A, the relay)")
    } else if !crate::queue::stage_front() {
        Some("the switch (VICTORY_STAGE_A, VICTORY_STAGE_A_STEPS) or the submit line (VICTORY_THIN) is off")
    } else if !pending_flights() {
        Some("VICTORY_PENDING_FLIGHT is not 1")
    } else if !crate::watch::once() {
        Some("VICTORY_ASK_ONCE=0")
    } else {
        None
    }
}

/// Whether stage A declines a submission for the lane's own sweep ([`prepare::sweep_due`]) only when the sweep is due, and the
/// lane leaves a due sweep to the next submission when stage A prepared this one (`VICTORY_STAGE_A_SWEEP_DUE`, on unless
/// it is `0`; live in the in-process A/B as `VICTORY_AB=10,VICTORY_STAGE_A_SWEEP_DUE=0`, whose arm B is the old rule: arm A, the variable unset, is on).
///
/// The old rule declined every submission while the present is sent ahead (the default with the relay): the sweep it stands
/// for comes once in 1.5 s. Stage A asked for ~0.1 submissions a frame and every one of them was given back for it
/// (`ALL-ARCH2R-a`, `L6-SCR-b`: "0.17 the present's own sweep"), so no stage A had ever been done in the game.
pub(super) fn sweep_only_when_due() -> bool {
    crate::ab::live_value!("VICTORY_STAGE_A_SWEEP_DUE", bool, crate::ab::unless_zero)
}

/// What decides, without the entry or the thread, that the thread would give any submission back now (checked by [`offer`]; the
/// thread decides the same again, as the line may have moved).
fn cheap_decline() -> Option<&'static str> {
    if late_free_present() && (!sweep_only_when_due() || prepare::sweep_due()) {
        Some("the present's own sweep")
    } else if !late() || !relay_exact() {
        Some("the relay is not on as this needs")
    } else if !refresh_front() {
        Some("refreshes are not made ahead of the steps")
    } else if split_blocked() != 0 {
        Some("submissions are cut where they wait")
    } else if upcheck::on() {
        Some("the check of copies runs between submissions")
    } else if !flying() {
        Some("nothing in the air: the thread of submissions sweeps")
    } else {
        None
    }
}

/// Since the last frame-rate line: why [`offer`] asked for nothing, by reason.
static NOT_OFFERED: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

fn not_offered(why: &'static str) {
    let mut all = NOT_OFFERED.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|w| w.0 == why) {
        Some(w) => w.1 += 1,
        None => all.push((why, 1)),
    }
}

/// What was done: the lists it was done for (addresses, in order), where their parts begin, the number the
/// submission got, and the title buffer copies placed in the copies' references (done after the take).
pub(super) struct Front {
    lists: Vec<usize>,
    parts: Vec<usize>,
    /// The number the line gave the entry it was done for (not the submission number): a pooled host list's address is reused
    /// by a later submission, an entry is not.
    entry: u64,
    number: u64,
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// The steps given to the card, planned and committed on the thread (`VICTORY_STAGE_A_PLAN`), and the generation of
    /// the line they were planned against: the list that does them goes in front of the submission's.
    taken: Option<card_steps::Taken>,
    generation: u64,
    /// The generation of the line when the steps looked at what flights write (every entry, planned or not): an entry parked and
    /// taken after submissions that went first is judged against it ([`plan::parked_stands`], REVIEW11 S1).
    read_at: u64,
    /// It stood parked and the lane took it from there (set by [`take_parked`]).
    parked: bool,
    /// The calls on the host queue the entry's steps would have made (tiles given to textures), held by the thread that did the
    /// stage and made by the lane at its take, in the order the steps ran ([`ordered`]).
    ordered: Vec<ordered::Job>,
    /// The lane used it (its number is a flight's now); else the number is given up when this is dropped.
    spent: bool,
}

impl Drop for Front {
    /// Work that is dropped unsent (let go of parked work, replaced, never taken) gives its number up: the mark of finished
    /// numbers ([`watermark`]) would stand below it for good.
    fn drop(&mut self) {
        if !self.spent {
            abandon_number(self.number);
        }
    }
}

/// What the thread is asked: the lists (addresses, in order) and where their parts begin, and with
/// `VICTORY_STAGE_A_DEEP` the lists of the entry after this one, if it is a submission of the same queue
/// whose lists are known.
struct Asked {
    /// The number the line gave the entry, and the lists and parts it has now.
    entry: u64,
    lists: Vec<usize>,
    parts: Vec<usize>,
    /// The entry after it (its number and lists), named when `VICTORY_STAGE_A_DEEP` or `VICTORY_STAGE_A_FRONT2` is on.
    deeper: Option<(u64, Vec<usize>)>,
    /// Where the parts of that entry begin, when it was named marked prepared (`VICTORY_STAGE_A_WHOLE`): the second thread
    /// may do all of its stage A.
    deeper_parts: Option<Vec<usize>>,
    /// What the second thread did for this entry while the one before was prepared (`VICTORY_STAGE_A_FRONT2`).
    cert: Option<front2::Cert>,
}

/// An asking begun beside the planning (`VICTORY_STAGE_A_ASK_ASIDE`) that is not used: whichever way the thread leaves
/// before the place where it is joined (a decline, a panic), it waits for it and ends it, so that no asking is left standing.
#[derive(Default)]
struct AsideAsking(Option<askaside::Offered>);

impl Drop for AsideAsking {
    fn drop(&mut self) {
        if let Some(offered) = self.0.take() {
            offered.join();
            crate::watch::ask_once_end();
        }
    }
}

static GATE: prefetch::Gate<Asked> = prefetch::Gate::new();

/// What the thread did, for [`take`].
static DONE: Mutex<Option<Front>> = Mutex::new(None);

/// Whether anything was ever offered: from then on [`join`] looks at the gate whatever the switch says.
static OFFERED_EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Threads that are not the thread of submissions wait here while stage A of a submission is asked for and not
/// taken ([`lock_quiet`]).
struct Hold {
    held: Mutex<bool>,
    changed: std::sync::Condvar,
    /// Threads waiting in [`Hold::wait`]: the window of stage A starts nothing new while one waits, so that the hold ends.
    waiting: std::sync::atomic::AtomicUsize,
}

impl Hold {
    const fn new() -> Hold {
        Hold { held: Mutex::new(false), changed: std::sync::Condvar::new(), waiting: std::sync::atomic::AtomicUsize::new(0) }
    }

    fn set(&self, held: bool) {
        *self.held.lock().unwrap_or_else(|e| e.into_inner()) = held;
        self.changed.notify_all();
    }

    /// Waits until it is not held, at most `most`. Whether it was held at all.
    fn wait(&self, most: std::time::Duration) -> bool {
        let began = std::time::Instant::now();
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let waited = *held;
        if waited {
            self.waiting.fetch_add(1, Ordering::AcqRel);
        }
        while *held {
            let left = most.saturating_sub(began.elapsed());
            if left.is_zero() {
                break;
            }
            held = self.changed.wait_timeout(held, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        if waited {
            self.waiting.fetch_sub(1, Ordering::AcqRel);
        }
        waited
    }
}

static HOLD: Hold = Hold::new();

/// Whether a thread that makes a number of its own waits for the entries that have their number to be taken
/// ([`lock_quiet`]): the window of stage A then starts no entry.
pub(super) fn waiting_for_a_number() -> bool {
    HOLD.waiting.load(Ordering::Acquire) > 0
}

impl Hold {
    /// Whether stage A of a submission is asked for and not taken.
    fn is_held(&self) -> bool {
        *self.held.lock().unwrap_or_else(|e| e.into_inner())
    }
}

thread_local! {
    /// On the thread of submissions: how many halves of cut submissions are being sent (the second half waits on the stack).
    static SPLITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While it lives, the thread of submissions sends the first half of a submission that was cut (`Host::execute_parts`):
/// [`offer`] asks for nothing, as the line's first entry is not the submission that comes next after this half (the
/// second half is), and the thread's work for another would be stopped for by [`take`] after its steps were done.
pub(super) struct SplitPending(());

pub(super) fn split_pending() -> SplitPending {
    SPLITS.with(|s| s.set(s.get() + 1));
    SplitPending(())
}

impl Drop for SplitPending {
    fn drop(&mut self) {
        SPLITS.with(|s| s.set(s.get().saturating_sub(1)));
    }
}

/// Whether the half of a cut submission is being sent on this thread.
fn split_pending_here() -> bool {
    SPLITS.with(|s| s.get() > 0)
}

thread_local! {
    /// This is the thread of submissions (it asked for stage A of a submission).
    static LANE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Since the last frame-rate line: offers, submissions done, those declined (and why), the microseconds the thread
/// worked, the thread of submissions waited at [`join`], and the submissions it took the work of.
static STATS: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const OFFERS: usize = 0;
const DONE_OK: usize = 1;
const DECLINED: usize = 2;
const WORKED: usize = 3;
const WAITED: usize = 4;
const TAKEN: usize = 5;
/// Waits for flights on the thread (`VICTORY_STAGE_A_RELAX` bits 8 and 16): done, given up on, the microseconds
/// waited, and the offers that had steps the bits let through (counted done or not).
const WAITS_OK: usize = 6;
const WAITS_GAVE_UP: usize = 7;
const WAITS_US: usize = 8;
const RELAXED: usize = 9;
/// Offers given to the thread with the entry after the next named (`VICTORY_STAGE_A_DEEP`), and those that named none.
const DEEP_ASKED: usize = 10;
const DEEP_NONE: usize = 11;
static WHY: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
/// Declined offers by what they would have needed of `VICTORY_STAGE_A_RELAX` (bits) and by kind of step.
static NEEDS: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());
static KINDS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Why the thread gave a submission back before any step was done, and what of `VICTORY_STAGE_A_RELAX` it would have
/// needed besides (what was found out before the decision: not all of it is always looked at).
pub(super) struct Declined {
    why: String,
    need: u32,
    kinds: Vec<&'static str>,
}

impl Declined {
    /// Why, for the counts of the thread that asked.
    pub(super) fn why(&self) -> &str {
        &self.why
    }
}

impl From<&'static str> for Declined {
    fn from(why: &'static str) -> Declined {
        Declined { why: why.to_string(), need: 0, kinds: Vec::new() }
    }
}

fn declined(why: Declined) {
    STATS[DECLINED].fetch_add(1, Ordering::Relaxed);
    {
        let mut all = WHY.lock().unwrap_or_else(|e| e.into_inner());
        match all.iter_mut().find(|w| w.0 == why.why) {
            Some(w) => w.1 += 1,
            None => all.push((why.why, 1)),
        }
    }
    if why.need != 0 {
        let mut all = NEEDS.lock().unwrap_or_else(|e| e.into_inner());
        match all.iter_mut().find(|n| n.0 == why.need) {
            Some(n) => n.1 += 1,
            None => all.push((why.need, 1)),
        }
    }
    if !why.kinds.is_empty() {
        let mut all = KINDS.lock().unwrap_or_else(|e| e.into_inner());
        for kind in why.kinds {
            match all.iter_mut().find(|k| k.0 == kind) {
                Some(k) => k.1 += 1,
                None => all.push((kind, 1)),
            }
        }
    }
}

/// Whether what `front` was prepared for is the lists at `runs` (addresses), in order, with the same parts.
fn same(front: &Front, runs: &[usize], parts: &[usize]) -> bool {
    same_lists(&front.lists, &front.parts, runs, parts)
}

/// [`same`] for the lists and parts themselves.
pub(super) fn same_lists(prepared: &[usize], prepared_parts: &[usize], runs: &[usize], parts: &[usize]) -> bool {
    prepared_parts == parts && prepared == runs
}

/// After the submission being prepared has taken what goes up to the card and put its places into the copies:
/// asks the thread to do stage A of the submission that comes next. Whether it was asked (the thread of submissions
/// then takes it at its turn: [`take`]).
pub(super) fn offer() -> bool {
    if let Some(why) = why_off() {
        not_offered(why);
        return false;
    }
    if split_pending_here() {
        not_offered("the first half of a cut submission is being sent");
        return false;
    }
    // What the thread would only find out after it woke, the refreshes of the entry would be made by it (the lane waits for them
    // at its join), and the entry given back: decided here, before anything is named or asked, so that the offer costs nothing
    // and the refreshes begin as they do without stage A (the caller offers them to the thread of the refreshes).
    if let Some(why) = cheap_decline() {
        not_offered(why);
        return false;
    }
    // The window of stage A (`VICTORY_STAGE_A_DEPTH`) names the next entries one after the other, the first is the one offered.
    let window_on = window::on();
    let chain: Vec<(u64, Vec<usize>, Vec<usize>)> = if window_on { crate::queue::prefold_chain(window::depth()) } else { crate::queue::prefold_next().into_iter().collect() };
    let Some((entry, lists, parts)) = chain.first().cloned() else {
        // (Why is counted by the line: `crate::queue::no_next_taken`.)
        not_offered("no submission is next in the line");
        return false;
    };
    if lists.is_empty() {
        not_offered("the next submission holds no lists");
        return false;
    }
    // A step that no bit lets through (tiles given to a texture, a closure): the thread would give the entry back for it.
    {
        // SAFETY: as in `Host::front_with`: the entry is named and prepared, and the lists do not move until the lane takes it.
        let mut seen = relax::Seen::default();
        for &at in &lists {
            seen.steps(unsafe { &*(at as *const HostList) }.deferred().copies.iter());
        }
        if let Some(why) = seen.hard {
            not_offered(why);
            return false;
        }
    }
    // Done whole already, by the second thread, beside the submission before it (`VICTORY_STAGE_A_WHOLE`): nothing is asked of
    // this thread; the lane takes what was done when its turn comes ([`take`]).
    // (Or by a thread of the window, `VICTORY_STAGE_A_DEPTH`, which names the entries after it too.)
    // (With the depth flipped down while entries of the window stand numbered, the thread that has the entry still does it: given to
    // this thread it would be done twice, beside the one that has it.)
    // (Or prepared already and parked because the lane did another submission first: nobody does its steps a second time.)
    let done_already = if window_on {
        match window::offer(&chain) {
            window::Offer::Pool => true,
            // (The window holds work for this entry number under other lists: `victory-front` would take the number for that
            // slot, HANG11. The lane prepares it.)
            window::Offer::Lane => {
                not_offered("the window holds this entry for other lists");
                return false;
            }
            window::Offer::Front => parked_has(entry, &lists, &parts),
        }
    } else {
        window::holds(entry, &lists, &parts) || parked_has(entry, &lists, &parts) || whole::named(entry, &lists, &parts)
    };
    if done_already {
        OFFERED_EVER.store(true, Ordering::Release);
        LANE.with(|l| l.set(true));
        HOLD.set(true);
        STATS[OFFERS].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    // (The entry after the next, named now: when the thread runs, the line may have moved on. With `VICTORY_STAGE_A_WHOLE` it
    // is named marked prepared, so that its lists are the ones it runs.)
    let (deeper, deeper_parts) = if window_on {
        // (The window's threads do the entries after it.)
        (None, None)
    } else if whole::on() {
        match crate::queue::prefold_after_next() {
            Some((number, lists, parts)) => (Some((number, lists)), Some(parts)),
            None => (crate::queue::deeper_next_entry(), None),
        }
    } else if relax::deep() || front2::on() {
        (crate::queue::deeper_next_entry(), None)
    } else {
        (None, None)
    };
    if relax::deep() {
        STATS[if deeper.is_some() { DEEP_ASKED } else { DEEP_NONE }].fetch_add(1, Ordering::Relaxed);
    }
    // What the second thread did for this entry, if the join of the submission before waited for it.
    let cert = front2::retire();
    start();
    OFFERED_EVER.store(true, Ordering::Release);
    LANE.with(|l| l.set(true));
    HOLD.set(true);
    match GATE.offer(Asked { entry, lists, parts, deeper, deeper_parts, cert }) {
        Ok(()) => {
            STATS[OFFERS].fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            not_offered("the thread was still busy with the one before");
            HOLD.set(false);
            false
        }
    }
}

/// Before anything of a submission that was asked for is done on the thread of submissions, or a decision about it
/// (`Host::execute_parts`, the top of `Host::submit`): the thread is done with it.
pub(super) fn join() {
    if !OFFERED_EVER.load(Ordering::Acquire) {
        return;
    }
    let began = std::time::Instant::now();
    if GATE.join_watched("the thread of stage A (victory-front)") {
        STATS[WAITED].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        waits::note(waits::Wait::StageA, began.elapsed().as_nanos() as u64);
    }
}

/// At the top of a submission sent ahead, after [`join`]: what the thread did for it, if it did. Stops the process
/// if it was done for other lists than these: what its steps did cannot be taken back.
pub(super) fn take(runs: &[&HostList], parts: &[usize]) -> Option<Front> {
    if !OFFERED_EVER.load(Ordering::Acquire) {
        return None;
    }
    let at: Vec<usize> = runs.iter().map(|&run| std::ptr::from_ref::<HostList>(run) as usize).collect();
    take_addresses(&at, parts, crate::queue::doing_entry())
}

/// [`take`] for the lists as addresses, and the entry the line gave the submission the lane does (none off the lane's thread:
/// nothing parked is for a submission that is not the line's).
fn take_addresses(at: &[usize], parts: &[usize], entry: Option<u64>) -> Option<Front> {
    take_addresses_with(at, parts, entry, crate::queue::in_line)
}

/// [`take_addresses`] with what says whether the line still holds an entry.
fn take_addresses_with(at: &[usize], parts: &[usize], entry: Option<u64>, in_line: impl Fn(u64) -> bool) -> Option<Front> {
    // Prepared work whose entry left the line (flushed, reset) will never be taken: its number is given up now.
    expire_parked(entry, in_line);
    // What was prepared for these lists, for this entry, and was parked when another submission came first.
    let parked = take_parked(at, parts, entry);
    let front = match parked {
        Some(parked) => Some(parked),
        None => DONE.lock().unwrap_or_else(|e| e.into_inner()).take(),
    };
    // (The window's slot of these lists is looked at whatever `victory-front` had: it releases what stands before it, and says whether
    // the title wrote into what was done since.)
    // (Nothing of `victory-front`'s: this may be the entry the second thread did whole.)
    let front = front.or_else(|| whole::take(at, parts));
    let front = window::take(at, parts, entry, front);
    // (Threads that make a number of their own stay held back while an entry that has its number is not taken.)
    HOLD.set(whole::pending() || window::pending());
    let front = front?;
    if !same(&front, at, parts) {
        // Another submission than the one prepared comes first (the line was named for an order the lane did not keep). Its steps
        // are done and cannot be undone, so the prepared work is kept for the lists it was made for ([`take_parked`]), and
        // this submission is prepared by the lane as when stage A was not asked: never a stop of the process (the S7-AB2 crash).
        mismatched(&front, at.len(), parts.len());
        park(front);
        return None;
    }
    STATS[TAKEN].fetch_add(1, Ordering::Relaxed);
    Some(front)
}

/// Prepared work whose lists did not come at their turn, kept until they do.
static PARKED: Mutex<Vec<Front>> = Mutex::new(Vec::new());

/// The most prepared entries kept for a turn that did not come; the oldest is let go beyond it (its steps stay done, its lists
/// are prepared again by the lane when they come).
const PARKED_MOST: usize = 8;

pub(super) fn park(front: Front) {
    let oldest = {
        let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
        let oldest = (parked.len() >= PARKED_MOST).then(|| parked.remove(0));
        parked.push(front);
        oldest
    };
    // (Its lists will be prepared again by the lane; its number is given up when it is dropped, and the window lets go of its
    // footprint.)
    if let Some(oldest) = oldest {
        window::let_go(oldest.entry);
    }
}

/// The prepared work for the lists and parts of this entry that was parked, if any. Matched by the entry the line gave the
/// submission as well as the lists: host lists are pooled and an address is reused by a later submission, which must not pick up
/// steps made for other title bytes. Off the lane's thread (no entry) nothing is parked for it.
fn take_parked(runs: &[usize], parts: &[usize], entry: Option<u64>) -> Option<Front> {
    let entry = entry?;
    let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    let at = parked.iter().position(|front| front.entry == entry && same(front, runs, parts))?;
    let mut front = parked.remove(at);
    front.parked = true;
    Some(front)
}

/// Whether work for this entry, lists and parts stands parked: such an entry is not asked of anyone again ([`offer`]).
pub(super) fn parked_has(entry: u64, runs: &[usize], parts: &[usize]) -> bool {
    PARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|front| front.entry == entry && same(front, runs, parts))
}

/// Parked work whose entry is not the one the lane does (`current`) and is not in the line any more will never be taken: it is
/// dropped (its number given up, its footprint let go in the window). `in_line` says whether the line still holds an entry.
fn expire_parked(current: Option<u64>, in_line: impl Fn(u64) -> bool) {
    let mut gone: Vec<Front> = Vec::new();
    {
        let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
        if parked.is_empty() {
            return;
        }
        let mut i = 0;
        while i < parked.len() {
            let entry = parked[i].entry;
            if Some(entry) == current || in_line(entry) {
                i += 1;
            } else {
                gone.push(parked.remove(i));
            }
        }
    }
    for front in gone {
        EXPIRED.fetch_add(1, Ordering::Relaxed);
        window::let_go(front.entry);
    }
}

/// Parked work dropped because its entry left the line, since the last frame line.
static EXPIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Takes the count of parked work that expired, for the frame line.
pub(super) fn expired_taken() -> u64 {
    EXPIRED.swap(0, Ordering::Relaxed)
}

/// Counts and says (once in a while) that prepared work did not meet its submission.
pub(super) fn mismatched(front: &Front, runs: usize, parts: usize) {
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 8 || n.is_power_of_two() {
        tracing::warn!(
            "stage A prepared {} lists in {} parts and the submission to run has {} in {}: kept for the lists it was made for, this submission is prepared by the lane (mismatch number {})",
            front.lists.len(),
            front.parts.len() + 1,
            runs,
            parts + 1,
            n + 1
        );
    }
}

/// Prepared work that did not meet its submission, since the start (and since the last frame line).
static MISMATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Takes the count of mismatches for the frame line.
pub(super) fn mismatches_taken() -> u64 {
    MISMATCHED.swap(0, Ordering::Relaxed)
}

impl Front {
    pub(super) fn number(&self) -> u64 {
        self.number
    }

    /// Whether a plan for the card was committed with it (`VICTORY_STAGE_A_PLAN`).
    pub(super) fn planned(&self) -> bool {
        self.taken.is_some()
    }

    /// The lists it was done for (addresses, in order) and where their parts begin.
    pub(super) fn lists(&self) -> &[usize] {
        &self.lists
    }

    pub(super) fn parts(&self) -> &[usize] {
        &self.parts
    }

    /// The calls on the host queue the steps held for the lane: the lane makes them at its take, before the entry's lists are sent.
    pub(super) fn take_ordered(&mut self) -> Vec<ordered::Job> {
        std::mem::take(&mut self.ordered)
    }

    /// The lane uses it: what the steps placed, and the number is the lane's from here.
    pub(super) fn into_placed(mut self) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)> {
        self.spent = true;
        std::mem::take(&mut self.placed)
    }

    /// The entry the line gave it.
    pub(super) fn entry(&self) -> u64 {
        self.entry
    }

    /// The line's generation its steps read title memory at, if it stood parked and was taken from there: the lane repairs what the
    /// submissions that went first wrote since ([`Host::repair_stale`]) when the line is not at it any more.
    pub(super) fn parked_read_at(&self) -> Option<u64> {
        self.parked.then_some(self.read_at)
    }

    /// The plan for the card the thread made, once, and the generation of the line it is against.
    pub(super) fn take_plan(&mut self) -> Option<(card_steps::Taken, u64)> {
        self.taken.take().map(|taken| (taken, self.generation))
    }
}

/// The submission lock for a submission that is waited for and takes its number under it: the threads of the title
/// that make one (`Host::execute`, an internal upload list) get it only when stage A of the next submission of the
/// line is not asked for, so that numbers stay in the order of the lists. (At most 200 ms: nothing is waited for
/// forever.) `lock` takes the submission lock.
///
/// Whether stage A is asked for is decided with the lock held: the thread of submissions takes a submission and offers
/// the next under it, and a thread that looked before the lock could see "not asked for" in between and get the
/// lock after the offer (rev2). With stage A asked for, the lock is let go while it is waited for, or the thread of
/// submissions could not take what was done.
pub(super) fn lock_quiet<G>(lock: impl FnMut() -> G) -> G {
    // (The thread of submissions does not wait for itself.)
    let exempt = (LANE.with(|l| l.get()) && crate::queue::line_on()) || !OFFERED_EVER.load(Ordering::Acquire);
    acquire(&HOLD, exempt, std::time::Duration::from_millis(200), lock)
}

fn acquire<G>(hold: &Hold, exempt: bool, most: std::time::Duration, mut lock: impl FnMut() -> G) -> G {
    let began = std::time::Instant::now();
    loop {
        let guard = lock();
        if exempt || !hold.is_held() {
            return guard;
        }
        let left = most.saturating_sub(began.elapsed());
        if left.is_zero() {
            return guard;
        }
        drop(guard);
        hold.wait(left);
    }
}

fn start() {
    static STARTED_ONCE: std::sync::Once = std::sync::Once::new();
    STARTED_ONCE.call_once(|| {
        let made = std::thread::Builder::new().name("victory-front".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-front");
            crate::cores::prioritize("victory-front", crate::cores::Role::Helper);
            loop {
                let asked = GATE.take();
                crate::sched::front_sync();
                let began = std::time::Instant::now();
                let _span = crate::timeline::span("stage A of the next submission");
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match host() {
                    Some(host) => host.front(&asked),
                    None => Err("no host".into()),
                }));
                match result {
                    Ok(Ok(front)) => {
                        let entry = front.entry;
                        *DONE.lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
                        // (The entries of the window that declare what this one does wait for this to be over.)
                        window::front_done(entry);
                        STATS[DONE_OK].fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(Err(why)) => {
                        declined(why);
                        HOLD.set(false);
                        // The refreshes the offer after the take would have begun (the thread of submissions does the
                        // rest, as before).
                        // SAFETY: as in `Host::front`: the lists are the first of the line, held until `join`.
                        let spans = unsafe { prefetch::spans_of(&asked.lists, &[]) };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prefetch::run(spans)));
                    }
                    // (Steps may have been done: nothing can be undone.)
                    Err(_) => fail(format_args!("stage A of a submission panicked")),
                }
                STATS[WORKED].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                GATE.done();
            }
        });
        if let Err(e) = made {
            tracing::warn!(error = %e, "no thread for stage A: the submissions are prepared by the thread that sends them");
        }
    });
}

impl Host {
    /// Stage A of the submission whose lists are `asked`, on the thread of stage A: the same as the first half of
    /// [`Host::submit`] makes of a submission that waits for nothing ([`self`]'s third and fourth points), or a
    /// reason why it is not done, given before any step is.
    fn front(&self, asked: &Asked) -> Result<Front, Declined> {
        self.front_with(asked, None)
    }

    /// [`Host::front`], for the entry after the next with the whole of its stage A done beside the submission before
    /// (`beside`, `VICTORY_STAGE_A_WHOLE`): the same steps in the same order, but where the submission before would make this
    /// one wait, plan for the card or wait for flights, it is given back (before any step), and the number is taken only if
    /// nothing was numbered since the submission before took its own.
    fn front_with(&self, asked: &Asked, beside: Option<&whole::Ctx>) -> Result<Front, Declined> {
        // SAFETY: the entry is the first of the line and nothing takes it, or changes what it holds, before the
        // thread of submissions has called [`join`] (`Host::execute_parts` begins with it): the host lists do not move.
        let runs: Vec<&HostList> = asked.lists.iter().map(|&at| unsafe { &*(at as *const HostList) }).collect();
        // (The writes into title memory that the steps of this entry announce are not someone else's: the window marks the others.)
        let _doing = window::doing(asked.entry);
        let mut own_foot: Option<whole::Foot> = None;
        // The entries before it, still doing their stage, that declare a range it declares: it declares after them.
        let mut order_after: Vec<u64> = Vec::new();
        // What it may do beyond the first version: read once, and what is decided is for this submission alone.
        let bits = relax::bits();
        let mut seen = relax::Seen::default();
        for list in &runs {
            seen.steps(list.deferred().copies.iter());
        }
        if let Some(why) = seen.hard {
            return Err(Declined { why: format!("a step that no bit lets through: {why}"), need: 0, kinds: Vec::new() });
        }
        // Beside the submission before it, the whole of the stage: what that one does and what this one does must leave each
        // other alone (a footprint of each, by grain: `whole::Foot::conflicts`), and the asking must be one that stands beside
        // another's.
        if let Some(beside) = beside {
            if !crate::watch::once() || !ask_tokens() {
                return Err("the asking is not one that stands beside another (VICTORY_ASK_TOKENS)".into());
            }
            let foot = whole::Foot::of(&runs);
            if let Some(why) = beside.refuse(&foot) {
                return Err(why.into());
            }
            order_after = beside.declare_after(&foot);
            own_foot = Some(foot);
        }
        if !late() || !relay_exact() || !pending_flights() {
            return Err("the relay is not on as this needs".into());
        }
        if !refresh_front() {
            return Err("refreshes are not made ahead of the steps".into());
        }
        if split_blocked() != 0 {
            return Err("submissions are cut where they wait".into());
        }
        if upcheck::on() {
            return Err("the check of copies runs between submissions".into());
        }
        // Behind flights, as the thread of submissions would find it (no sweep, no settle).
        if !flying() {
            return Err("nothing in the air: the thread of submissions sweeps".into());
        }
        // (The lane's sweep settles every flight in the air, once in 1.5 s: a submission it settles for is not prepared
        // beside the send. It declined every submission, whenever it was, before `VICTORY_STAGE_A_SWEEP_DUE`.)
        if late_free_present() && (!sweep_only_when_due() || prepare::sweep_due()) {
            return Err("the present's own sweep".into());
        }
        if card_steps::cut_for(&runs).is_some() {
            return Err("the submission is cut for places".into());
        }
        // Flights that write what it reads: the thread of submissions plans the reads for the card or waits for them.
        let mut need = seen.need;
        let mut waits: Option<&'static str> = None;
        // With `VICTORY_STAGE_A_PLAN` the reads that flights stop are planned for the card here, as the thread of
        // submissions would after the send, instead of the submission being declined for them; planned before anything
        // else is done, and not committed until the point of no return below.
        let mut ahead: Option<plan::Planned> = None;
        let mut refused: Option<&'static str> = None;
        // The line's generation at the look at what flights write: what is registered after it, the steps did not see.
        let mut read_at = 0;
        // The asking of the submission's own lists begun beside the plan (`VICTORY_STAGE_A_ASK_ASIDE`).
        let aside_wanted = askaside::front_wanted();
        let mut aside = AsideAsking::default();
        {
            let (written, copies) = {
                let line = line();
                read_at = line.generation;
                (line.written.clone(), card_steps::copies(&line))
            };
            if !written.is_empty() {
                let blocked = blocked_by(&written, &runs, false).is_some();
                let copied = card_steps::copied_read(&copies, &runs);
                let mut waiting = blocked || copied;
                if waiting && beside.is_some() {
                    // (What the thread of the next would plan for the card or wait for: with the submission before still to be
                    // prepared, neither can be told yet.)
                    return Err("it reads what flights write".into());
                }
                if blocked && !copied && seen.need & !bits == 0 && plan::on() {
                    if aside_wanted {
                        let ranges = ask_spans(&runs, lean_steps());
                        if !ranges.is_empty() {
                            aside.0 = askaside::begin_front(ranges);
                        }
                    }
                    match self.plan_ahead(&runs) {
                        plan::Tried::Planned(planned) => {
                            ahead = Some(planned);
                            waiting = false;
                        }
                        plan::Tried::NotBlocked => waiting = false,
                        plan::Tried::NothingToTake => {}
                        plan::Tried::Refused(why) => refused = Some(why),
                    }
                }
                if waiting {
                    waits = Some(relax::what_waits(&written, &copies, &runs));
                    need |= relax::WAIT_READS;
                }
            }
        }
        // (All its waits for flights together are bounded: the threads that wait for a number are held back for 200 ms.)
        let waiting = std::time::Instant::now();
        let left = || relax::TOTAL_WAIT.saturating_sub(waiting.elapsed());
        let missing = need & !bits;
        if missing != 0 {
            let why = match waits {
                Some(what) if missing == relax::WAIT_READS => match refused {
                    Some(why) => format!("it waits for flights it reads from: {what} (the plan for the card was refused: {why})"),
                    None => format!("it waits for flights it reads from: {what}"),
                },
                _ => {
                    let what = waits.map(|w| format!(" (flights: {w})")).unwrap_or_default();
                    format!("it needs these of VICTORY_STAGE_A_RELAX: {}{what}", relax::describe(missing))
                }
            };
            return Err(Declined { why, need, kinds: seen.kinds });
        }
        if need & !relax::WAIT_READS != 0 {
            STATS[RELAXED].fetch_add(1, Ordering::Relaxed);
        }
        if waits.is_some() {
            // Landed, as `relay_wait` for the reads does in the thread of submissions (it takes no lock of ours).
            let began = std::time::Instant::now();
            let landed = relax::wait_flights(
                |line| blocked_by(&line.written, &runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), &runs),
                left(),
            );
            STATS[WAITS_US].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            if !landed {
                STATS[WAITS_GAVE_UP].fetch_add(1, Ordering::Relaxed);
                return Err(Declined { why: "flights it reads from did not land in time".into(), need, kinds: seen.kinds });
            }
            STATS[WAITS_OK].fetch_add(1, Ordering::Relaxed);
            // (The line moved while it waited.)
            if !flying() {
                return Err("nothing in the air after the wait: the thread of submissions sweeps".into());
            }
        }
        // The lists as the thread of submissions runs them: the plan's own list in front of the submission's, the parts
        // after it (the plan's list is in no part of its own).
        let with: Vec<&HostList>;
        let (lists, parts): (&[&HostList], Vec<usize>) = match &ahead {
            Some(planned) => {
                with = std::iter::once(planned.chosen.list()).chain(runs.iter().copied()).collect();
                (&with[..], asked.parts.iter().map(|&n| n + 1).collect())
            }
            None => (&runs[..], asked.parts.clone()),
        };
        // What the second thread asked about and refreshed for this entry while the one before was prepared, and still stands
        // (`VICTORY_STAGE_A_FRONT2`): taken as done, neither asked nor refreshed again. Judged now, with the plan known (the
        // copies its list and any later list name are not taken as done) and what is in the air looked at again.
        let cert_after = asked.cert.as_ref().map(front2::Cert::after);
        let certified = match &asked.cert {
            Some(cert) => {
                let air = line().written.clone();
                let mut extra: Vec<&HostList> = Vec::new();
                if let Some(planned) = &ahead {
                    extra.push(planned.chosen.list());
                }
                extra.extend(runs.iter().skip(cert.lists_len()).copied());
                cert.usable(asked.entry, &asked.lists, STARTED.load(Ordering::Acquire), &air, &front2::Held::of(&extra))
            }
            None => front2::Certified::default(),
        };
        let mut batch = Batch::new(lean_steps());
        let ranges = ask_spans_skipping(lists, batch.lean, &certified);
        let mut asking: Option<crate::watch::Standing> = None;
        match aside.0.take() {
            Some(offered) => {
                // The asking made beside the planning is over (a drop of the holder waits for it).
                offered.join();
                if waits.is_some() {
                    // What flights landed since is title memory written: everything is asked again, as after any wait.
                    askaside::redone();
                    ask_for_submission(&ranges, &mut asking);
                } else if ahead.is_some() {
                    // The plan's own list names a few more copies.
                    let own = ask_spans(&lists[..1], batch.lean);
                    if !own.is_empty() {
                        askaside::more(own.len());
                        crate::watch::ask_more(&own);
                    }
                }
            }
            None => ask_for_submission(&ranges, &mut asking),
        }
        let end = |asking: &mut Option<crate::watch::Standing>| match asking.take() {
            Some(standing) => crate::watch::end_standing(standing),
            None => crate::watch::ask_once_end(),
        };
        // What the title wrote under flights' writes that cannot be put in beside them waits for them: the thread of
        // submissions settles, or with bit 16 the thread waits for the flights that declared them, as `settle_stale`
        // does (three times at most: what is left after that waits as before).
        let mut stale = stale_under_flights(lists);
        if !stale.is_empty() && beside.is_some() {
            end(&mut asking);
            return Err("title bytes under flights' writes wait for them".into());
        }
        if !stale.is_empty() {
            need |= relax::WAIT_STALE;
            if bits & relax::WAIT_STALE == 0 || card_steps::stage() == 0 {
                end(&mut asking);
                if ahead.is_some() {
                    plan::dropped();
                }
                let why = if bits & relax::WAIT_STALE == 0 {
                    "title bytes under flights' writes wait for them (VICTORY_STAGE_A_RELAX bit 16)"
                } else {
                    "title bytes under flights' writes wait for them (the card's steps are off)"
                };
                return Err(Declined { why: why.into(), need, kinds: seen.kinds });
            }
            for _ in 0..3 {
                let began = std::time::Instant::now();
                let landed = relax::wait_flights(
                    |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)),
                    left(),
                );
                STATS[WAITS_US].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                if !landed {
                    break;
                }
                // What they landed is title memory written: asked and looked at again.
                ask_for_submission(&ranges, &mut asking);
                stale = stale_under_flights(lists);
                if stale.is_empty() {
                    break;
                }
            }
            if !stale.is_empty() {
                STATS[WAITS_GAVE_UP].fetch_add(1, Ordering::Relaxed);
                end(&mut asking);
                if ahead.is_some() {
                    plan::dropped();
                }
                return Err(Declined { why: "title bytes under flights' writes were still there after waiting".into(), need, kinds: seen.kinds });
            }
            STATS[WAITS_OK].fetch_add(1, Ordering::Relaxed);
        }
        // What this entry declares shaders write, and an entry before it that is still doing its stage declares too: the serial lane
        // declares them in the order of the line, so this entry waits until those are over (they have their numbers, and nothing of
        // theirs waits for this one). Before its own number and before the plan is committed, so that a wait that runs out (a thread
        // that does not answer) gives the entry back to the lane, which does it in the serial order: never goes on (REVIEW11 S2).
        if !order_after.is_empty() && !window::wait_staged(&order_after) {
            end(&mut asking);
            if ahead.is_some() {
                plan::dropped();
            }
            return Err(Declined {
                why: "the entries before it that declare what it declares did not finish their stage in time (the lane does it)".into(),
                need,
                kinds: seen.kinds,
            });
        }
        // The plan is committed (the descriptor slots made to show its buffer) only now, where nothing is given back after:
        // if a submission was registered since it was made, it did not know what that one writes, and the submission is
        // given back (the thread of submissions plans it).
        if let Some(planned) = &ahead {
            if !planned.holds() {
                plan::redone();
                end(&mut asking);
                return Err(Declined {
                    why: "the line of flights had a submission registered after the plan for the card was made".into(),
                    need,
                    kinds: seen.kinds,
                });
            }
            planned.chosen.commit();
        }
        // Nothing is declined from here on: the submission has its number, and its steps are done.
        let previous = match beside {
            // (Numbered right after the submission before it, or not at all: nothing is done yet that cannot be given back.)
            // (An entry of the window says first that it is about to: the lane takes back an entry whose thread was too slow to,
            // and the thread is then told no, here, before its number.)
            Some(beside) if beside.window && !window::confirm(asked.entry) => {
                end(&mut asking);
                return Err("the lane took the entry back before its number".into());
            }
            Some(beside) => match STARTED.compare_exchange(beside.after, beside.after + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(previous) => previous,
                Err(_) => {
                    end(&mut asking);
                    return Err("a number was taken after the submission before its own".into());
                }
            },
            None => STARTED.fetch_add(1, Ordering::AcqRel),
        };
        let number = previous + 1;
        crate::shadow::preparing(number);
        if let Some(beside) = beside {
            // (The second thread has its number: the lane need not wait for it at the submission before, and the threads that
            // make a number of their own wait until the lane has taken this entry, as for the one before it.)
            if beside.window {
                // (An entry of the window: the entries after it start from its number, against its footprint.)
                window::committed(asked.entry, &asked.lists, &asked.parts, own_foot.take().unwrap_or_default(), number);
            } else {
                whole::committed(asked.entry, &asked.lists, &asked.parts);
            }
            HOLD.set(true);
        } else if window::on() {
            // (The entry `victory-front` does: the entries the window does after it start from its number, beside its footprint.)
            window::committed(asked.entry, &asked.lists, &asked.parts, whole::Foot::of(&runs), number);
        }
        // The certificate was made for the number before this one: if another submission took one in between (a thread
        // that waited for its number gave up waiting), nothing is taken as done, and the refreshes are made after all (the
        // asking left out ranges only; what the refresh needs it asks itself).
        let certified = if cert_after.is_none_or(|after| after == previous) {
            certified
        } else {
            front2::number_moved();
            front2::Certified::default()
        };
        // The entry after this one has the refreshes of the copies this submission does nothing to begun now, beside
        // this one's asking, refreshes and steps (`VICTORY_STAGE_A_DEEP`, or with `VICTORY_STAGE_A_FRONT2` by a thread of its
        // own, which leaves a certificate): the lane joins them before it asks, refreshes or takes anything for this
        // submission, and so no copy is in two stages' hands.
        if let Some((entry, next)) = &asked.deeper {
            if front2::on() {
                let plan_held = ahead.as_ref().map(|planned| front2::Held::of(&[planned.chosen.list()])).unwrap_or_default();
                // (With the whole of its stage A for the second thread when the submission being prepared plans nothing for the card.)
                let parts = asked.deeper_parts.as_deref().filter(|_| ahead.is_none());
                front2::offer(&asked.lists, plan_held, (*entry, next.as_slice()), number, parts);
            } else if relax::deep() {
                prefetch::offer_deep(lists, next);
            }
        }
        let air = line().written.clone();
        batch.refresh_front_skipping(lists, &parts, Some(&certified));
        // The calls on the host queue that the steps make (tiles given to textures) are the lane's to make at its take.
        let holding = ordered::hold();
        for list in lists {
            // (The steps the card does are left out, as the thread of submissions does with its own plan.)
            list.run_deferred(&mut batch, &air, |i| ahead.as_ref().is_some_and(|planned| planned.chosen.takes(list, i)), None);
        }
        let held = holding.finish();
        batch.fill();
        batch.flush();
        end(&mut asking);
        let (generation, taken) = match ahead {
            Some(planned) => (planned.generation(), Some(planned.chosen.into_taken())),
            None => (0, None),
        };
        Ok(Front {
            lists: asked.lists.clone(),
            parts: asked.parts.clone(),
            entry: asked.entry,
            number,
            placed: std::mem::take(&mut batch.placed),
            taken,
            generation,
            read_at,
            parked: false,
            ordered: held,
            spent: false,
        })
    }
}

impl Host {
    /// The stage A of an entry done again, over title memory that changed since it was done (the window: [`window::take`]): the
    /// asking, the refreshes, the steps, the fills, with the number and the lists it had, and the plan for the card it did not
    /// make. Only for steps that give the same when done twice ([`whole::Foot::redoable`]).
    pub(super) fn redo_stage(&self, mut front: Front) -> Front {
        // SAFETY: as in `Host::front_with`: the entry is named and prepared, and the lists do not move until the lane takes it.
        let runs: Vec<&HostList> = front.lists.iter().map(|&at| unsafe { &*(at as *const HostList) }).collect();
        crate::shadow::preparing(front.number);
        let mut batch = Batch::new(lean_steps());
        let ranges = ask_spans_skipping(&runs, batch.lean, &front2::Certified::default());
        let mut asking: Option<crate::watch::Standing> = None;
        ask_for_submission(&ranges, &mut asking);
        let (air, read_at) = {
            let line = line();
            (line.written.clone(), line.generation)
        };
        batch.refresh_front_skipping(&runs, &front.parts, None);
        // (The calls the first time held are dropped with the front; these are made by the lane at its take.)
        let holding = ordered::hold();
        for list in &runs {
            list.run_deferred(&mut batch, &air, |_| false, None);
        }
        let held = holding.finish();
        batch.fill();
        batch.flush();
        match asking.take() {
            Some(standing) => crate::watch::end_standing(standing),
            None => crate::watch::ask_once_end(),
        }
        // (The number goes on to the one made again: the first is not given up when it is dropped.)
        front.spent = true;
        Front {
            lists: std::mem::take(&mut front.lists),
            parts: std::mem::take(&mut front.parts),
            entry: front.entry,
            number: front.number,
            placed: std::mem::take(&mut batch.placed),
            taken: None,
            generation: 0,
            read_at,
            parked: front.parked,
            ordered: held,
            spent: false,
        }
    }
}

/// The whole stage A of the entry (its number, lists and parts) after the one being prepared, on the second thread
/// (`VICTORY_STAGE_A_WHOLE`, [`whole`]): what [`Host::front`] makes of it beside that one, or why it is not done (before any step).
pub(super) fn whole_stage(entry: u64, lists: Vec<usize>, parts: Vec<usize>, beside: &whole::Ctx) -> Result<Front, Declined> {
    let asked = Asked { entry, lists, parts, deeper: None, deeper_parts: None, cert: None };
    match host() {
        Some(host) => host.front_with(&asked, Some(beside)),
        None => Err("no host".into()),
    }
}

/// For the frame-rate line.
pub(super) fn frame_line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64).collect();
    let why: Vec<(String, u64)> = std::mem::take(&mut *WHY.lock().unwrap_or_else(|e| e.into_inner()));
    let needs: Vec<(u32, u64)> = std::mem::take(&mut *NEEDS.lock().unwrap_or_else(|e| e.into_inner()));
    let kinds: Vec<(&'static str, u64)> = std::mem::take(&mut *KINDS.lock().unwrap_or_else(|e| e.into_inner()));
    let unasked: Vec<(&'static str, u64)> = std::mem::take(&mut *NOT_OFFERED.lock().unwrap_or_else(|e| e.into_inner()));
    let no_next = crate::queue::no_next_taken();
    let named = crate::queue::named_taken();
    if !crate::queue::stage_front() {
        return;
    }
    let by_count = |mut all: Vec<(&'static str, u64)>| {
        all.sort_by_key(|w| std::cmp::Reverse(w.1));
        all.iter().map(|(text, n)| format!("{:.2} {text}", *n as f64 / frames)).collect::<Vec<_>>().join("; ")
    };
    tracing::info!(
        "stage A of the next submission, the asks that were not made (VICTORY_STAGE_A_STEPS), per frame: [{}]; of them \"no submission is next\" is by what the line held [{}]",
        by_count(unasked),
        by_count(no_next)
    );
    tracing::info!(
        "stage A of the next submission, who was named (VICTORY_STAGE_A_LOOKAHEAD={}), per frame: {:.2} named, of them {:.2} not the first of the line, {:.2} of another queue than the one being done, {:.2} past signals or met waits of their own queue, {:.2} named while the lane did a present (from the present's own submission to the host), {:.2} named past an older submission that is held (VICTORY_STAGE_A_PICK={}), {:.2} times the pick would have named one with it off",
        u8::from(crate::queue::lookahead()),
        named[0] as f64 / frames,
        named[1] as f64 / frames,
        named[2] as f64 / frames,
        named[3] as f64 / frames,
        named[4] as f64 / frames,
        named[5] as f64 / frames,
        u8::from(crate::queue::pick()),
        named[6] as f64 / frames
    );
    let mut why = why;
    why.sort_by_key(|w| std::cmp::Reverse(w.1));
    let why: Vec<String> = why.iter().map(|(text, n)| format!("{:.2} {text}", *n as f64 / frames)).collect();
    tracing::info!(
        "stage A of the next submission beside the sending of this one (VICTORY_STAGE_A_STEPS), per frame: {:.1} asked for, {:.1} done, {:.1} taken by the thread of submissions, {:.1} declined [{}]; the thread worked {:.1} ms, the thread of submissions waited {:.1} ms for it",
        s[OFFERS] / frames,
        s[DONE_OK] / frames,
        s[TAKEN] / frames,
        s[DECLINED] / frames,
        why.join("; "),
        s[WORKED] / 1000.0 / frames,
        s[WAITED] / 1000.0 / frames
    );
    // What the declines say about what to relax next: what each declined offer would have needed of
    // VICTORY_STAGE_A_RELAX (all of it that was looked at), and the kinds of step that need a bit.
    let mut needs = needs;
    needs.sort_by_key(|n| std::cmp::Reverse(n.1));
    let needs: Vec<String> = needs.iter().map(|(mask, n)| format!("{:.2} need [{}]", *n as f64 / frames, relax::describe(*mask))).collect();
    let mut kinds = kinds;
    kinds.sort_by_key(|k| std::cmp::Reverse(k.1));
    let kinds: Vec<String> = kinds.iter().map(|(name, n)| format!("{:.2} {name}", *n as f64 / frames)).collect();
    tracing::info!(
        "stage A, what to relax next (VICTORY_STAGE_A_RELAX={}, VICTORY_STAGE_A_DEEP={}), per frame: the declined offers by what they would need {{{}}}; by kind of step they hold {{{}}}; {:.2} done with steps the bits let through; waits for flights on the thread: {:.2} done, {:.2} given up, {:.1} ms; offers with the entry after the next named {:.2}, with none {:.2}",
        relax::bits(),
        u8::from(relax::deep()),
        needs.join("; "),
        kinds.join("; "),
        s[RELAXED] / frames,
        s[WAITS_OK] / frames,
        s[WAITS_GAVE_UP] / frames,
        s[WAITS_US] / 1000.0 / frames,
        s[DEEP_ASKED] / frames,
        s[DEEP_NONE] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_that_run_closures_decline_the_submission() {
        let clean = [Step::Copy(8, 16, 4), Step::Fill(1, 2, 3, None)];
        let look = |steps: &[Step]| {
            let mut seen = relax::Seen::default();
            seen.steps(steps.iter());
            seen
        };
        assert!(look(&clean).hard.is_none() && look(&clean).need == 0);
        assert!(look(&[Step::Run(Box::new(|| {}))]).hard.is_some(), "a title copy that may write anywhere: never");
        // Host steps that note for later and plane fills are let through by a bit each, not by default.
        let host = Step::Host(Box::new(|| {}), (0, 0), relax::Kind::SlotFlip);
        assert_eq!(look(std::slice::from_ref(&host)).need, relax::BOOKKEEPING);
        assert_eq!(look(&[Step::Plane((0, 4), Box::new(|| {}))]).need, relax::PLANES);
    }

    /// (Numbers of the work these tests make are far from the numbers of the host's own, in a process of tests that share them.)
    const BIG: u64 = 9_000_000_000;

    /// The tests of the parked work share `DONE` and `PARKED`.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The calls on the host queue that a thread's steps held for the lane are handed over once, in order, and the thread made none.
    #[test]
    fn a_front_hands_its_held_calls_to_the_lane_once() {
        let log = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut front = made(31, vec![0x40]);
        for n in 0..3 {
            let log = log.clone();
            front.ordered.push(Box::new(move || log.lock().unwrap().push(n)));
        }
        let jobs = front.take_ordered();
        assert_eq!(jobs.len(), 3);
        assert!(front.take_ordered().is_empty(), "handed over once");
        assert!(log.lock().unwrap().is_empty(), "the thread that did the stage made no call");
        ordered::run(jobs);
        assert_eq!(*log.lock().unwrap(), vec![0, 1, 2], "the lane makes them in the order the steps ran");
        front.spent = true;
    }

    fn made(entry: u64, lists: Vec<usize>) -> Front {
        Front { lists, parts: Vec::new(), entry, number: BIG + entry, placed: Vec::new(), taken: None, generation: 0, read_at: 0, parked: false, ordered: Vec::new(), spent: false }
    }

    /// The lists the thread prepared must be those the thread of submissions runs, in the same order and parts.
    #[test]
    fn what_was_prepared_is_for_the_same_lists_in_the_same_parts() {
        let front = Front { lists: vec![0x10, 0x20, 0x30], parts: vec![2], entry: 1, number: BIG + 5, placed: Vec::new(), taken: None, generation: 0, read_at: 0, parked: false, ordered: Vec::new(), spent: false };
        let (a, b, c) = (0x10usize, 0x20usize, 0x30usize);
        assert!(same(&front, &[a, b, c], &[2]));
        assert!(!same(&front, &[a, c, b], &[2]), "another order");
        assert!(!same(&front, &[a, b], &[2]), "fewer lists");
        assert!(!same(&front, &[a, b, c], &[1]), "another part");
        assert!(!same(&front, &[a, b, c], &[]), "no part");
    }

    /// Prepared work that meets another submission than the one it was made for is never a stop of the process: this one is
    /// prepared by the lane (nothing is returned), and the work waits for its own lists, which take it when they come.
    #[test]
    fn prepared_work_that_meets_another_submission_is_kept_for_its_own_and_never_stops() {
        let _serial = serial();
        let in_line = |_: u64| true;
        *DONE.lock().unwrap() = Some(made(1, vec![0x10]));
        assert!(take_addresses_with(&[0x20], &[], Some(2), in_line).is_none(), "another submission goes first: the lane prepares it");
        assert!(DONE.lock().unwrap().is_none(), "what was prepared is not left to be taken by the next");
        assert!(mismatches_taken() >= 1);
        assert!(take_addresses_with(&[0x30], &[], Some(3), in_line).is_none(), "nothing is made up for a submission nobody prepared");
        let own = take_addresses_with(&[0x10], &[], Some(1), in_line).expect("the work made for these lists is given to them");
        assert_eq!((own.number(), own.lists()), (BIG + 1, &[0x10usize][..]));
        assert!(take_addresses_with(&[0x10], &[], Some(1), in_line).is_none(), "once");
    }

    /// Host lists are pooled: the address of a list whose submission ended is reused by a later one, with the same number of parts.
    /// Work that was parked for the first must not be picked up by the second (its steps were made for other title bytes).
    #[test]
    fn parked_work_is_matched_by_the_entry_as_well_as_the_lists() {
        let _serial = serial();
        let in_line = |_: u64| true;
        park(made(21, vec![0x40]));
        assert!(take_addresses_with(&[0x40], &[], Some(22), in_line).is_none(), "a later submission of the same pooled list is not the entry");
        assert!(take_addresses_with(&[0x40], &[], None, in_line).is_none(), "off the lane's thread nothing is parked for it");
        let own = take_addresses_with(&[0x40], &[], Some(21), in_line).expect("its own entry takes it");
        assert_eq!(own.entry(), 21);
    }

    /// An entry parked (with no plan too) remembers the line it read at, and says so when the lane takes it from there; one taken at
    /// its own turn does not (REVIEW11 S1: the lane repairs only what went first).
    #[test]
    fn a_parked_entry_says_the_line_it_read_at_and_one_taken_at_its_turn_does_not() {
        let _serial = serial();
        let in_line = |_: u64| true;
        let mut parked = made(5100, vec![0x70]);
        parked.read_at = 1234;
        park(parked);
        let mut again = take_addresses_with(&[0x70], &[], Some(5100), in_line).expect("its own entry takes it");
        assert_eq!(again.parked_read_at(), Some(1234));
        assert!(again.take_plan().is_none(), "it has no plan");
        let mut straight = made(5200, vec![0x80]);
        straight.read_at = 99;
        *DONE.lock().unwrap() = Some(straight);
        let straight = take_addresses_with(&[0x80], &[], Some(5200), in_line).expect("what was prepared for these lists");
        assert_eq!(straight.parked_read_at(), None);
        let now = line().generation;
        assert!(!plan::parked_stands(now.wrapping_sub(1)), "a line that is not where the steps read says so");
    }

    /// Work whose entry the line let go of will never be taken: it is dropped, its number given up, so that the mark of finished
    /// numbers does not stand below it for good.
    #[test]
    fn parked_work_whose_entry_left_the_line_is_dropped_and_its_number_given_up() {
        let _serial = serial();
        park(made(31, vec![0x50]));
        park(made(32, vec![0x60]));
        assert!(!watermark::MARKS.is_finished(BIG + 31));
        expire_parked(Some(99), |entry| entry == 32);
        assert!(!parked_has(31, &[0x50], &[]), "entry 31 left the line");
        assert!(watermark::MARKS.is_finished(BIG + 31), "its number is given up");
        assert!(parked_has(32, &[0x60], &[]), "entry 32 is in the line");
        assert!(!watermark::MARKS.is_finished(BIG + 32));
        // The entry the lane is doing is not in the line, and its work is not dropped.
        expire_parked(Some(32), |_| false);
        assert!(parked_has(32, &[0x60], &[]));
        let own = take_parked(&[0x60], &[], Some(32)).expect("taken by its own turn");
        assert_eq!(own.number(), BIG + 32);
        let _ = own.into_placed();
        assert!(!watermark::MARKS.is_finished(BIG + 32), "what the lane used is the lane's number: its flight finishes it");
    }

    /// An entry whose work stands parked is not asked of anyone again: its next naming would have `victory-front` do its steps a
    /// second time.
    #[test]
    fn an_entry_whose_work_stands_parked_is_not_prepared_a_second_time() {
        let _serial = serial();
        park(made(41, vec![0x70]));
        assert!(parked_has(41, &[0x70], &[]));
        assert!(!parked_has(42, &[0x70], &[]), "another entry of the same list");
        assert!(!parked_has(41, &[0x70], &[1]), "another part");
        let _ = take_parked(&[0x70], &[], Some(41));
    }

    /// Too much parked at once: the oldest is let go of with its number.
    #[test]
    fn parked_work_beyond_the_most_gives_the_oldest_number_up() {
        let _serial = serial();
        for entry in 0..PARKED_MOST as u64 + 1 {
            park(made(100 + entry, vec![0x1000 + entry as usize]));
        }
        assert!(watermark::MARKS.is_finished(BIG + 100), "the oldest was let go of");
        assert!(!parked_has(100, &[0x1000], &[]));
        assert!(parked_has(101, &[0x1001], &[]));
        for entry in 1..PARKED_MOST as u64 + 1 {
            let _ = take_parked(&[0x1000 + entry as usize], &[], Some(100 + entry));
        }
    }

    /// Work dropped unsent gives its number up; work the lane used does not (its flight finishes the number).
    #[test]
    fn work_dropped_unsent_gives_its_number_up_and_work_the_lane_used_does_not() {
        let dropped = made(51, vec![1]);
        let number = dropped.number();
        assert!(!watermark::MARKS.is_finished(number));
        drop(dropped);
        assert!(watermark::MARKS.is_finished(number), "no flight will ever finish it");
        let used = made(52, vec![2]);
        let number = used.number();
        let _ = used.into_placed();
        assert!(!watermark::MARKS.is_finished(number));
    }

    /// While the first half of a cut submission is sent nothing is offered, and the count nests.
    #[test]
    fn nothing_is_offered_while_the_first_half_of_a_cut_submission_is_sent() {
        assert!(!split_pending_here());
        let outer = split_pending();
        assert!(split_pending_here());
        {
            let _inner = split_pending();
            assert!(split_pending_here());
        }
        assert!(split_pending_here(), "the outer half is still being sent");
        // Another thread is not the thread of submissions.
        assert!(!std::thread::spawn(split_pending_here).join().unwrap());
        assert!(!offer(), "nothing offered");
        drop(outer);
        assert!(!split_pending_here());
    }

    /// A thread that looked at the hold before it had the lock may find stage A asked for once it has it (the thread of
    /// submissions offered between): it lets the lock go, waits, and does not return with the lock while stage A is asked
    /// for; nor does it wait beyond the time given.
    #[test]
    fn a_thread_that_waits_for_its_number_decides_under_the_lock() {
        let hold = std::sync::Arc::new(Hold::new());
        let lock = std::sync::Arc::new(Mutex::new(0u32));
        let ms = std::time::Duration::from_millis;
        // Not asked for: the lock, at once.
        drop(acquire(&hold, false, ms(500), || lock.lock().unwrap()));
        // Asked for, and taken while the thread waits: it returns with the lock after, never before. The lock can be
        // had by others (the thread of submissions) meanwhile.
        hold.set(true);
        let waiter = {
            let (hold, lock) = (hold.clone(), lock.clone());
            std::thread::spawn(move || {
                let guard = acquire(&hold, false, ms(10_000), || lock.lock().unwrap());
                let quiet = !hold.is_held();
                drop(guard);
                quiet
            })
        };
        std::thread::sleep(ms(60));
        assert!(lock.try_lock().is_ok(), "the waiting thread does not hold the lock");
        assert!(!waiter.is_finished(), "still waiting for stage A to be taken");
        hold.set(false);
        assert!(waiter.join().unwrap(), "stage A was not asked for when the lock was returned");
        // The thread of submissions is not held; nor is a thread that waited the time given.
        hold.set(true);
        drop(acquire(&hold, true, ms(500), || lock.lock().unwrap()));
        let began = std::time::Instant::now();
        drop(acquire(&hold, false, ms(40), || lock.lock().unwrap()));
        assert!(began.elapsed() < ms(2000));
        hold.set(false);
    }

    /// Threads that wait for their number wait while stage A is asked for and not taken, at most the time given, and
    /// go on at once when it is not.
    #[test]
    fn threads_that_take_a_number_wait_for_stage_a_to_be_taken() {
        let hold = std::sync::Arc::new(Hold::new());
        assert!(!hold.wait(std::time::Duration::from_millis(500)), "nothing held: no wait");
        hold.set(true);
        let began = std::time::Instant::now();
        assert!(hold.wait(std::time::Duration::from_millis(30)), "held: it waited");
        assert!(began.elapsed() >= std::time::Duration::from_millis(25), "until the time given");
        let waiter = {
            let hold = hold.clone();
            std::thread::spawn(move || {
                let began = std::time::Instant::now();
                hold.wait(std::time::Duration::from_secs(10));
                began.elapsed()
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(40));
        hold.set(false);
        assert!(waiter.join().unwrap() < std::time::Duration::from_secs(5), "released when taken");
    }
}

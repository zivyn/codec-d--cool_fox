//! The window of stage A deeper than one (`VICTORY_STAGE_A_DEPTH=N`; 1, the default, is the stage A of one entry that
//! `victory-front` does): several entries are prepared ahead at the same time, each by a thread of its own, while the lane sends the
//! one before them, and the lane only takes what was prepared, in the order of the line.
//!
//! ```text
//!  lane:    ... K (send) ......... E1 (take, send) ...... E2 (take, send) ...... E3 (take, send)
//!  front:           E1 [ask|number|steps]
//!  ahead 1:                 E2 [ask|number|steps]
//!  ahead 2:                         E3 [ask|number|steps]
//! ```
//!
//! STAGE7 measured the window of one entry: the thread of stage A worked 26.55 ms a frame, the lane waited 23.68 ms for it
//! (7.25 entries a frame, 3.66 ms of stage A for 1.4 ms of the lane's own stage B): stage A was serial with the lane. With
//! `depth` entries numbered and not taken at once the lane waits for an entry only when its own turn comes and it is not done,
//! and the work of the threads overlaps: the lane is the floor again (1.4 ms an entry) once `3.66 / threads <= 1.4`.
//!
//! ## What is where
//!
//! * The line ([`crate::queue::prefold_chain`]) names, at each offer, the next `depth` submissions one after the other: each is
//!   exactly the submission the lane does after the one before it, taken along into and marked prepared (so the lists named are
//!   the lists it runs). [`Window::name`] keeps them as *slots* in the order of the line; a slot knows which slot it follows.
//! * The entry the lane offers (E1) is given to `victory-front` as before (its full stage A: plans for the card, bounded waits for
//!   flights), unless a thread of the window has it already ([`Offer::Pool`]). The entries behind it are claimed by the window's
//!   threads ([`Window::claim`]) and done *beside* what is numbered and not yet taken: [`front::whole_stage`], the same stage A as
//!   the second thread's whole stage (`VICTORY_STAGE_A_WHOLE`), which gives an entry back before any step is made for anything
//!   it would have to wait or plan for.
//! * The lane's turn ([`take`]): the slot of the lists it runs. Done: taken. Being done: the lane waits for that slot only, never for
//!   another (a later entry that is ready does not make it wait, and a later one that is slow does not either). Not done, or given
//!   back: the lane prepares the submission itself, as with stage A off.
//!
//! ## The rules (the proof sketch is in tasks\stage8.md section 3)
//!
//! 1. **Order of numbers.** An entry takes its number by compare-and-swap from the number of the slot it follows
//!    ([`Claim::after`]), and is claimable only when that slot has its number: numbers are those of the line's order, with no one
//!    between (threads that make a number of their own are held back by `front::HOLD` while a number is not taken, and the window
//!    starts nothing while one waits, so that the hold ends).
//! 2. **Footprints.** An entry is claimed with the union of the footprints of every slot that has its number and is not released
//!    ([`Claim::before`]); it is refused, before any step, when its own conflicts with the union ([`whole::Foot::conflicts`]: no
//!    access of one meets a write of the other, no copy refreshed in the same grain by both, nothing that may do anything). A slot
//!    is released when the lane takes a later one: then everything the lane does for it (snapshots, declarations, the take, the
//!    flight) is over, and what the entries after it do is behind it by queue order (`front` point 1).
//! 3. **Late writes.** Title memory announced written ([`announce`]: the runtime's calls into [`crate::watch`]) after a slot has
//!    its number marks the slots whose footprint it touches dirty (the thread that is doing a slot does not mark it by its own
//!    steps). A dirty slot is done again when the lane takes it ([`redo`]) if its steps give the same when done twice over the
//!    changed memory ([`whole::Foot::redoable`]: no step reads what a step writes); the work wasted is that of one entry. One that
//!    cannot be done again is kept and counted (`unrepaired`).
//! 4. **A mismatch is never a stop.** What was prepared for lists that did not come at their turn is parked for the lists it was
//!    made for ([`front::take`]); the lane prepares what comes first.
//!
//! What is generic here ([`Window`]) is tested with a model of title memory, host copies and what each step observed, real threads
//! and the real claim, commit, take and release code (`tests`).

use super::*;

/// The most entries ahead the switch may ask for (and the most threads that do them).
pub(super) const MOST_DEPTH: usize = 6;

/// How many entries are prepared at the same time, the one `victory-front` does and those the window's threads do beside it
/// (`VICTORY_STAGE_A_DEPTH=N`; 1: the window is off; live in the A/B: `VICTORY_AB=10,VICTORY_STAGE_A_DEPTH=3`).
pub(super) fn depth() -> usize {
    crate::ab::live_value!("VICTORY_STAGE_A_DEPTH", usize, parse_depth)
}

fn parse_depth(text: Option<&str>) -> usize {
    text.and_then(|t| t.trim().parse::<usize>().ok())
        .map_or(1, |n| n.clamp(1, MOST_DEPTH))
}

/// Whether the window prepares entries ahead now: the depth, and what each entry done beside others needs (the look ahead, the
/// asking that stands beside other askings, the stage A of `victory-front`, picked writes off).
pub(super) fn on() -> bool {
    depth() >= 2 && crate::queue::lookahead() && ask_tokens() && front::on() && !crate::picked::on()
}

/// What happened to the slot of an entry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum St {
    /// In the chain the line named; nobody has it.
    Named,
    /// A thread of the window has it and has not taken its number (it may still give it back).
    Claimed,
    /// It has its number: its steps are being done (or `victory-front` is doing them).
    Running,
    /// Done by the window, waiting for the lane.
    Ready,
    /// The lane took it (its footprint stands until a later entry is taken).
    Taken,
    /// Given back, or lost its place: nobody does it but the lane (or `victory-front`).
    Gone,
    /// It has its number and was done (by a thread of the window or by `victory-front`) but the lane did another entry first: its
    /// work is parked for its own turn ([`front::park`]). Its footprint stands, and the title's writes still mark it, until the
    /// lane takes its lists or it is let go ([`Window::let_go`]); not before: its stage B has not happened.
    Parked,
}

/// One entry of the chain.
struct Slot<F> {
    entry: u64,
    lists: Vec<usize>,
    parts: Vec<usize>,
    /// The entry before it in the chain: this one is claimable only once that one has its number.
    follows: Option<u64>,
    st: St,
    /// `victory-front` has it: the lane takes what it did through `front::DONE`.
    by_front: bool,
    number: Option<u64>,
    foot: Option<whole::Foot>,
    done: Option<F>,
    /// Title memory its steps read or write was announced written after its number was taken.
    dirty: bool,
    /// The thread that claimed it has said it is about to take its number ([`Window::confirm`]): from there the lane waits for it,
    /// before it the lane may take the entry back ([`CLAIM_LIMIT`]).
    confirmed: bool,
    /// Its stage A is over (its steps are all done: a thread of the window finished it, `victory-front` did, or the lane did it
    /// itself): an entry after it that declares what it declares may declare now ([`Window::wait_staged`]).
    staged: bool,
}

impl<F> Slot<F> {
    /// It has its number and the lane has not taken it, and its work is not parked for a later turn: threads that make a number
    /// of their own stay held back for it, and it counts against the depth.
    fn is_untaken(&self) -> bool {
        self.number.is_some() && !matches!(self.st, St::Taken | St::Parked)
    }
}

/// What the lane says when it has waited for a slot longer than the watchdog's limit: which entry, in which state, and what the
/// thread that has it was to do (a hang of the thread's steps is read from this in `HUNG.txt`).
fn describe_wait<F>(waited: std::time::Duration, s: &Slot<F>) -> String {
    format!(
        "the lane has waited {} ms for the window's entry {} ({} lists, state {:?}{}, number {:?}, title wrote into it since: {}); a thread of the window has had it all that time",
        waited.as_millis(),
        s.entry,
        s.lists.len(),
        s.st,
        if s.by_front { " by victory-front" } else { "" },
        s.number,
        s.dirty
    )
}

/// Every slot, for the watchdog's line: entry, state, number.
fn describe_slots<F>(slots: &[Slot<F>]) -> String {
    slots
        .iter()
        .map(|s| format!("{}:{:?}{}{}{}", s.entry, s.st, if s.by_front { "/front" } else { "" }, s.number.map_or(String::new(), |n| format!("#{n}")), if s.confirmed { "+" } else { "" }))
        .collect::<Vec<_>>()
        .join(" ")
}

struct Win<F> {
    slots: Vec<Slot<F>>,
}

/// What a thread of the window is given for an entry.
#[derive(Debug)]
pub(super) struct Claim {
    pub(super) entry: u64,
    pub(super) lists: Vec<usize>,
    pub(super) parts: Vec<usize>,
    /// What every entry that has its number and is not released does.
    pub(super) before: whole::Foot,
    /// The number of the entry before it in the chain: the one it takes after.
    pub(super) after: u64,
    /// The entries that have their number and have not finished their stage, with what each does (only those that declare a
    /// range: what an entry that declares the same must wait for, [`whole::Ctx::declare_after`]).
    pub(super) running: Vec<(u64, whole::Foot)>,
}

/// Who prepares the entry the lane offers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Offer {
    /// A thread of the window has it (or did): `victory-front` is not asked.
    Pool,
    /// `victory-front` does it.
    Front,
    /// The window holds work for this entry number under other lists (a thread has it numbered or done, or the lane took it): it
    /// is nobody's to prepare ahead, and `victory-front` must not be given it (its number would be taken for the other lists'
    /// slot, HANG11). The lane prepares it itself.
    Lane,
}

/// What the lane finds at its turn.
pub(super) struct Taken<F> {
    /// What was prepared for the lists, if it was.
    pub(super) front: Option<F>,
    /// Title memory its steps touch was announced written since its number was taken, and whether doing them again is the same
    /// as doing them once over the new memory.
    pub(super) dirty: bool,
    pub(super) redoable: bool,
    /// Entries older than the one taken that were done and never taken: the lane did not keep the order they were named in.
    pub(super) strays: Vec<F>,
    /// Nanoseconds the lane waited for the slot.
    pub(super) waited: u64,
    /// Times the lane waited longer than the watchdog's limit for the slot (a line is warned once for each wait).
    pub(super) slow: u64,
    /// Times the lane took the entry back from a thread that had claimed it and not yet said it would number it.
    pub(super) revoked: u64,
    /// The entry was named and nobody claimed it before the lane's turn (the depth was full, the chain waited for a number, the
    /// threads were busy): the lane does it itself.
    pub(super) unclaimed: u64,
}

/// How long the lane waits for a slot of the window before it says so (once for each wait).
const WATCHDOG: std::time::Duration = std::time::Duration::from_millis(200);
/// After this long the lane's wait for a thread of the window says what every thread is doing ([`stuck::dump`]).
const STUCK_AFTER: std::time::Duration = std::time::Duration::from_secs(1);

/// How long the lane waits for a thread that claimed an entry and has not said it is about to take its number
/// ([`Window::confirm`]): then the entry is the lane's again and the thread, when it asks, is told no. A thread that has its number
/// is waited for as long as it takes (its steps are being done), with the watchdog's line. (Nothing a thread of the window does
/// before its number is worth more to the lane than doing the entry itself: 3.7 ms of stage A.)
const CLAIM_LIMIT: std::time::Duration = std::time::Duration::from_millis(30);

/// After the first line of the watchdog, another for each of these the wait goes on.
const WATCHDOG_AGAIN: std::time::Duration = std::time::Duration::from_secs(5);

pub(super) struct Window<F> {
    state: Mutex<Win<F>>,
    changed: std::sync::Condvar,
    /// Whether any slot stands (a quick look for [`Window::announce`], called for every write the runtime announces).
    any: std::sync::atomic::AtomicBool,
}

impl<F> Window<F> {
    pub(super) const fn new() -> Window<F> {
        Window {
            state: Mutex::new(Win { slots: Vec::new() }),
            changed: std::sync::Condvar::new(),
            any: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Win<F>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether no two slots carry the same entry number (what every call that takes an entry number relies on).
    fn unique(slots: &[Slot<F>]) -> bool {
        slots.iter().enumerate().all(|(i, s)| slots[..i].iter().all(|q| q.entry != s.entry))
    }

    fn settle(&self, w: &Win<F>) {
        debug_assert!(Self::unique(&w.slots), "two slots of one entry: {}", describe_slots(&w.slots));
        self.any.store(!w.slots.is_empty(), Ordering::Release);
        self.changed.notify_all();
    }

    /// The line named these entries, in order (number, lists, parts): the window keeps a slot for each. A slot that exists
    /// already for the same lists stays as it is; one that is not in use and names other lists is made again; one in use that
    /// names other lists ends the chain (what is named after it cannot follow it). Slots of entries older than the first are
    /// let go unless they are in use. Whether a slot was added.
    pub(super) fn name(&self, chain: &[(u64, Vec<usize>, Vec<usize>)]) -> bool {
        let mut w = self.lock();
        let Some(first) = chain.first().map(|c| c.0) else {
            return false;
        };
        w.slots
            .retain(|s| s.entry >= first || !matches!(s.st, St::Named | St::Gone));
        let (mut prev, mut added) = (None, false);
        for (entry, lists, parts) in chain {
            match w.slots.iter().position(|s| s.entry == *entry) {
                Some(at) => {
                    let s = &mut w.slots[at];
                    if s.lists != *lists || s.parts != *parts {
                        if !matches!(s.st, St::Named | St::Gone) || s.by_front {
                            break;
                        }
                        s.lists = lists.clone();
                        s.parts = parts.clone();
                        s.st = St::Named;
                        s.follows = prev;
                        added = true;
                    }
                }
                None => {
                    w.slots.push(Slot {
                        entry: *entry,
                        lists: lists.clone(),
                        parts: parts.clone(),
                        follows: prev,
                        st: St::Named,
                        by_front: false,
                        number: None,
                        foot: None,
                        done: None,
                        dirty: false,
                        confirmed: false,
                        staged: false,
                    });
                    added = true;
                }
            }
            prev = Some(*entry);
        }
        w.slots.sort_by_key(|s| s.entry);
        self.settle(&w);
        added
    }

    /// The entry the lane offers (its number, lists and parts): whether a thread of the window has it, or `victory-front` is to
    /// (then it is marked, and no thread of the window claims it).
    pub(super) fn offer_first(&self, entry: u64, lists: &[usize], parts: &[usize]) -> Offer {
        let mut w = self.lock();
        // (One slot for each entry number, always: every call that takes an entry number finds its slot by it. HANG11: a second
        // slot of the same number, made here for other lists than a slot in use, took the commit and the finish of the other one.)
        let offer = match w.slots.iter().position(|s| s.entry == entry) {
            Some(at) if w.slots[at].lists == lists && w.slots[at].parts == parts => {
                let s = &mut w.slots[at];
                if s.st == St::Parked || (matches!(s.st, St::Claimed | St::Running | St::Ready) && !s.by_front) {
                    // (Parked: it was done, the lane did another entry first, and its work waits for its own turn.)
                    Offer::Pool
                } else {
                    s.by_front = true;
                    Offer::Front
                }
            }
            // The entry number again, for other lists or parts than the slot has.
            Some(at) => {
                let s = &mut w.slots[at];
                if s.number.is_none() && (matches!(s.st, St::Named | St::Gone) || (s.st == St::Claimed && !s.confirmed)) {
                    // Nobody numbered it: the slot is made again for these lists, and `victory-front` has it. (A thread that
                    // claimed it and has not confirmed is told no at its confirm, as when the lane takes an entry back.)
                    s.lists = lists.to_vec();
                    s.parts = parts.to_vec();
                    s.st = St::Named;
                    s.follows = None;
                    s.by_front = true;
                    s.dirty = false;
                    s.confirmed = false;
                    s.staged = false;
                    Offer::Front
                } else {
                    tracing::warn!(
                        "the line offers entry {entry} ({} lists in {} parts) and the window holds it for {} lists in {} parts, state {:?}{}, number {:?}: nobody prepares it ahead, the lane does",
                        lists.len(),
                        parts.len() + 1,
                        s.lists.len(),
                        s.parts.len() + 1,
                        s.st,
                        if s.by_front { " by victory-front" } else { "" },
                        s.number
                    );
                    Offer::Lane
                }
            }
            None => {
                w.slots.push(Slot {
                    entry,
                    lists: lists.to_vec(),
                    parts: parts.to_vec(),
                    follows: None,
                    st: St::Named,
                    by_front: true,
                    number: None,
                    foot: None,
                    done: None,
                    dirty: false,
                    confirmed: false,
                    staged: false,
                });
                w.slots.sort_by_key(|s| s.entry);
                Offer::Front
            }
        };
        self.settle(&w);
        offer
    }

    /// Whether a thread of the window has the entry (claimed, being done, or done and not taken), whatever the depth says now:
    /// the switch may be flipped down while entries stand numbered, and the entry must not be done a second time by
    /// `victory-front` beside (or after) the thread that has it.
    pub(super) fn holds(&self, entry: u64, lists: &[usize], parts: &[usize]) -> bool {
        self.lock().slots.iter().any(|s| {
            s.entry == entry
                && s.lists == lists
                && s.parts == parts
                && match s.st {
                    St::Parked => true,
                    St::Claimed | St::Running | St::Ready => !s.by_front,
                    _ => false,
                }
        })
    }

    /// The first entry in the chain that a thread of the window may do now, claimed for it: the entry before it has its number,
    /// fewer than `depth` entries have a number and are not taken, and nobody waits for a number of their own (`may_start`).
    pub(super) fn claim(&self, depth: usize, may_start: bool) -> Option<Claim> {
        let mut w = self.lock();
        Self::claim_locked(&mut w, depth, may_start)
    }

    fn claim_locked(w: &mut Win<F>, depth: usize, may_start: bool) -> Option<Claim> {
        if !may_start {
            return None;
        }
        let untaken = w.slots.iter().filter(|s| s.is_untaken()).count();
        if untaken >= depth {
            return None;
        }
        let (at, after) = {
            let win: &Win<F> = w;
            let numbered = |entry: u64| {
                win.slots
                    .iter()
                    .find(|q| q.entry == entry)
                    .filter(|q| matches!(q.st, St::Running | St::Ready | St::Taken))
                    .and_then(|q| q.number)
            };
            (0..win.slots.len()).find_map(|i| {
                let s = &win.slots[i];
                (s.st == St::Named && !s.by_front).then_some(())?;
                let after = numbered(s.follows?)?;
                Some((i, after))
            })?
        };
        let before = whole::Foot::union_of(
            w.slots
                .iter()
                .filter(|s| s.number.is_some())
                .filter_map(|s| s.foot.as_ref()),
        );
        let running: Vec<(u64, whole::Foot)> = w
            .slots
            .iter()
            .filter(|s| s.number.is_some() && !s.staged)
            .filter_map(|s| s.foot.as_ref().filter(|f| f.declares()).map(|f| (s.entry, f.clone())))
            .collect();
        let s = &mut w.slots[at];
        s.st = St::Claimed;
        s.confirmed = false;
        Some(Claim {
            entry: s.entry,
            lists: s.lists.clone(),
            parts: s.parts.clone(),
            before,
            after,
            running,
        })
    }

    /// Blocks until [`Window::claim`] gives one. (The line, the depth and the waiters change without a call here, so it looks
    /// again every 2 ms.)
    pub(super) fn claim_wait(
        &self,
        depth: impl Fn() -> usize,
        may_start: impl Fn() -> bool,
    ) -> Claim {
        loop {
            // (What the switches say is read without the window's lock: the lane and the title's announcements take it.)
            let (now_depth, now_may_start) = (depth(), may_start());
            let mut w = self.lock();
            if let Some(claim) = Self::claim_locked(&mut w, now_depth, now_may_start) {
                return claim;
            }
            drop(
                self.changed
                    .wait_timeout(w, std::time::Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner())
                    .0,
            );
        }
    }

    /// The entry has its number (whoever took it: a thread of the window, or `victory-front` for the entry the lane offered): its
    /// footprint stands until it is released. (`lists` and `parts` are for the entry `victory-front` does and the line did not
    /// name.)
    pub(super) fn committed(
        &self,
        entry: u64,
        lists: &[usize],
        parts: &[usize],
        foot: whole::Foot,
        number: u64,
    ) {
        let mut w = self.lock();
        // (The slot of these lists and parts, not whichever slot carries the number: the number is the entry's, and a slot that
        // is not the one of these lists is another incarnation of it. HANG11: a commit that found the slot of other lists made a
        // slot a thread had finished "Running" again, with nobody to finish it, and the lane waited for it for ever.)
        match w.slots.iter().position(|s| s.entry == entry && s.lists == lists && s.parts == parts) {
            Some(at) => {
                let s = &mut w.slots[at];
                if s.number.is_some() || matches!(s.st, St::Ready | St::Taken | St::Parked) {
                    // (Numbered already: a second number would undo what the slot says it did.)
                    tracing::warn!("a second number ({number}) was taken for entry {entry}, which has {:?} in state {:?}: the window keeps the first", s.number, s.st);
                } else {
                    s.number = Some(number);
                    s.foot = Some(foot);
                    s.st = St::Running;
                    s.staged = false;
                }
            }
            None if w.slots.iter().any(|s| s.entry == entry) => {
                tracing::warn!("entry {entry} took the number {number} for lists the window does not hold it for: the window keeps the slot it has");
            }
            None => {
                w.slots.push(Slot {
                    entry,
                    lists: lists.to_vec(),
                    parts: parts.to_vec(),
                    follows: None,
                    st: St::Running,
                    by_front: true,
                    number: Some(number),
                    foot: Some(foot),
                    done: None,
                    dirty: false,
                    confirmed: true,
                    staged: false,
                });
                w.slots.sort_by_key(|s| s.entry);
            }
        }
        self.settle(&w);
    }

    /// The thread did the entry. Gives it back if the slot is gone (the lane let it go).
    pub(super) fn finish_ok(&self, entry: u64, front: F) -> Result<(), F> {
        let mut w = self.lock();
        let out = match w
            .slots
            .iter_mut()
            .find(|s| s.entry == entry && s.number.is_some())
        {
            Some(s) => {
                s.st = St::Ready;
                s.done = Some(front);
                s.staged = true;
                Ok(())
            }
            None => Err(front),
        };
        self.settle(&w);
        out
    }

    /// The thread gave the entry back (before its number): nobody but the lane does it.
    pub(super) fn finish_err(&self, entry: u64) {
        let mut w = self.lock();
        if let Some(s) = w
            .slots
            .iter_mut()
            .find(|s| s.entry == entry && s.number.is_none())
        {
            s.st = St::Gone;
        }
        self.settle(&w);
    }

    /// `victory-front` finished the stage of `entry` (its steps are all done): the entries after it that declare what it declares
    /// may declare now.
    pub(super) fn front_done(&self, entry: u64) {
        let mut w = self.lock();
        if let Some(s) = w.slots.iter_mut().find(|s| s.entry == entry && s.by_front) {
            s.staged = true;
        }
        self.settle(&w);
    }

    /// Whether the stage of every entry of `entries` is over (an entry that is not in the window any more is over: the lane took
    /// it and went on to a later one).
    fn staged_locked(w: &Win<F>, entries: &[u64]) -> bool {
        entries.iter().all(|e| match w.slots.iter().find(|s| s.entry == *e) {
            Some(s) => s.staged || s.st == St::Gone,
            None => true,
        })
    }

    /// Waits until the stage of every entry of `entries` is over, at most `most`: whether it is, and the nanoseconds it waited.
    /// (The entries have their numbers and are before the caller in the line: nothing they do waits for the caller, so this ends
    /// when their steps do.)
    pub(super) fn wait_staged_within(&self, entries: &[u64], most: std::time::Duration) -> (bool, u64) {
        let began = std::time::Instant::now();
        let mut w = self.lock();
        loop {
            if Self::staged_locked(&w, entries) {
                return (true, began.elapsed().as_nanos() as u64);
            }
            let left = most.saturating_sub(began.elapsed());
            if left.is_zero() {
                return (false, began.elapsed().as_nanos() as u64);
            }
            w = self
                .changed
                .wait_timeout(w, left.min(std::time::Duration::from_millis(2)))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// The lane's turn for the lists `lists` and `parts` of the line's entry `entry` (when it is known: a slot of the same lists
    /// but another entry is a stale one, a pooled list's address reused): waits for the slot if a thread of the window is doing it
    /// (and for no other), takes what was done, and releases the slots older than it that the lane is done with. What was done and
    /// not taken before it stays, its footprint with it, until its own turn ([`St::Parked`]).
    pub(super) fn take(&self, lists: &[usize], parts: &[usize], entry: Option<u64>) -> Taken<F> {
        self.take_within(lists, parts, entry, WATCHDOG, CLAIM_LIMIT)
    }

    /// [`Window::take`] that says so, once and then every [`WATCHDOG_AGAIN`], when the wait for a slot is longer than `watchdog`
    /// (with every slot of the window), and that takes the entry back from a thread that claimed it and has not confirmed
    /// ([`Window::confirm`]) after `claim_limit`: nothing the lane waits for before a thread has its number is worth the wait,
    /// and a thread that is slow or stuck there must not stop the lane.
    pub(super) fn take_within(
        &self,
        lists: &[usize],
        parts: &[usize],
        entry: Option<u64>,
        watchdog: std::time::Duration,
        claim_limit: std::time::Duration,
    ) -> Taken<F> {
        let began = std::time::Instant::now();
        let mut waited = false;
        let mut next_say = watchdog;
        let mut w = self.lock();
        let mut out = Taken {
            front: None,
            dirty: false,
            redoable: false,
            strays: Vec::new(),
            waited: 0,
            slow: 0,
            revoked: 0,
            unclaimed: 0,
        };
        let Some(entry) = w
            .slots
            .iter()
            .find(|s| s.lists == lists && s.parts == parts && entry.is_none_or(|e| e == s.entry))
            .map(|s| s.entry)
        else {
            return out;
        };
        loop {
            let Some(at) = w.slots.iter().position(|s| s.entry == entry && s.lists == lists && s.parts == parts) else {
                break;
            };
            let s = &mut w.slots[at];
            let mut wait = false;
            let mut text = None;
            let mut stacks = None;
            match s.st {
                // A thread claimed it and has not said it is about to take its number: past the limit it is the lane's.
                St::Claimed if !s.by_front && !s.confirmed && began.elapsed() >= claim_limit => {
                    s.st = St::Gone;
                    out.revoked += 1;
                    tracing::warn!(
                        "the lane took entry {entry} back from the thread of the window that claimed it {} ms ago and has not taken its number: the lane prepares it itself",
                        began.elapsed().as_millis()
                    );
                }
                St::Claimed | St::Running if !s.by_front => {
                    wait = true;
                    if began.elapsed() >= next_say {
                        text = Some(describe_wait(began.elapsed(), s));
                    }
                    // Past a second the stacks of the threads are said (REVIEW11: the next hang names its wait). Said without the
                    // window's lock: the dump takes tens of milliseconds, and the threads of the window would show as waiting for
                    // the lock the dump holds (S11-0's stacks did).
                    if began.elapsed() >= STUCK_AFTER {
                        stacks = Some(format!("the lane has waited {} ms for the window's entry {entry} ({:?})", began.elapsed().as_millis(), s.st));
                    }
                }
                St::Ready => {
                    out.front = s.done.take();
                    out.dirty = s.dirty;
                    out.redoable = s.foot.as_ref().is_some_and(whole::Foot::redoable);
                    s.st = St::Taken;
                }
                St::Named | St::Gone => {
                    if s.st == St::Named && !s.by_front {
                        out.unclaimed += 1;
                    }
                    s.st = St::Gone;
                }
                // (`victory-front`'s: the lane takes what it did from `front::DONE`, the slot is taken for the order of releases, and
                // says whether the title wrote into it since. Parked: the work is `front::PARKED`'s, the lane takes it from there.)
                St::Running | St::Parked => {
                    out.dirty = s.dirty;
                    out.redoable = s.foot.as_ref().is_some_and(whole::Foot::redoable);
                    // (`victory-front` was joined before the lane's take: its stage is over.)
                    s.staged = true;
                    s.st = St::Taken;
                }
                St::Taken | St::Claimed => {}
            }
            if !wait {
                break;
            }
            waited = true;
            if let Some(text) = text {
                if out.slow == 0 {
                    out.slow = 1;
                }
                next_say += WATCHDOG_AGAIN;
                tracing::warn!("{text}; the window holds: {}", describe_slots(&w.slots));
            }
            if let Some(why) = stacks {
                drop(w);
                stuck::dump(&why);
                w = self.lock();
            }
            w = self
                .changed
                .wait_timeout(w, std::time::Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        // Everything before it is over: the lane does nothing more for it. What has a number and was not taken (the lane did this
        // entry first) is not over: its stage B has not happened, so its footprint stays in the union of the claims after it, and
        // the title's writes go on marking it, until its own turn comes.
        let mut i = 0;
        while i < w.slots.len() {
            let s = &mut w.slots[i];
            if s.entry >= entry {
                i += 1;
                continue;
            }
            match s.st {
                St::Parked => i += 1,
                St::Claimed | St::Running if !s.by_front => i += 1,
                St::Running | St::Ready if s.number.is_some() => {
                    out.strays.extend(s.done.take());
                    s.staged = true;
                    s.st = St::Parked;
                    i += 1;
                }
                _ => {
                    let mut gone = w.slots.remove(i);
                    out.strays.extend(gone.done.take());
                }
            }
        }
        if waited {
            out.waited = began.elapsed().as_nanos() as u64;
        }
        self.settle(&w);
        out
    }

    /// The thread that claimed `entry` is about to take its number: whether it may. Not if the lane took the entry back (it waited
    /// longer than [`CLAIM_LIMIT`] for the thread): the thread gives it back before any step, and the lane does it. From here the
    /// lane waits for the thread, whatever it takes.
    pub(super) fn confirm(&self, entry: u64) -> bool {
        let mut w = self.lock();
        match w.slots.iter_mut().find(|s| s.entry == entry && s.st == St::Claimed && !s.by_front) {
            Some(s) => {
                s.confirmed = true;
                true
            }
            None => false,
        }
    }

    /// Entries that were done and not taken and whose lists will not come ([`front`] dropped their work: the line let go of the
    /// entry, or too many waited): their footprint leaves the union. How many.
    pub(super) fn let_go(&self, entry: u64) -> usize {
        let mut w = self.lock();
        let before = w.slots.len();
        w.slots.retain(|s| !(s.entry == entry && s.st == St::Parked));
        let gone = before - w.slots.len();
        if gone > 0 {
            self.settle(&w);
        }
        gone
    }

    /// Lets go of every slot that stands parked for an entry `keep` says is not in the line any more. How many.
    pub(super) fn reap(&self, keep: impl Fn(u64) -> bool) -> usize {
        let mut w = self.lock();
        let before = w.slots.len();
        w.slots.retain(|s| s.st != St::Parked || keep(s.entry));
        let gone = before - w.slots.len();
        if gone > 0 {
            self.settle(&w);
        }
        gone
    }

    /// Whether the entry (these lists) was given back or not claimed and the lane has not numbered it: the lane does it itself,
    /// and the entries that follow it in the chain wait for its number ([`Window::lane_numbered`]).
    pub(super) fn wants_number(&self, entry: u64, lists: &[usize], parts: &[usize]) -> bool {
        self.lock().slots.iter().any(|s| s.entry == entry && s.lists == lists && s.parts == parts && s.st == St::Gone && s.number.is_none())
    }

    /// The lane took the number of an entry nobody prepared ahead (it is doing its stage A itself, from its take): the entries
    /// that follow it in the chain are claimable from that number, against its footprint `foot` and everything else that stands,
    /// as for an entry `victory-front` numbered. The slot is the lane's, taken: its footprint stands until a later entry is taken.
    pub(super) fn lane_numbered(&self, entry: u64, lists: &[usize], parts: &[usize], foot: whole::Foot, number: u64) -> bool {
        let mut w = self.lock();
        let Some(s) = w
            .slots
            .iter_mut()
            .find(|s| s.entry == entry && s.lists == lists && s.parts == parts && s.st == St::Gone && s.number.is_none())
        else {
            return false;
        };
        s.number = Some(number);
        s.foot = Some(foot);
        s.st = St::Taken;
        s.by_front = true;
        // (The lane is at the start of its own stage: entries after it that declare what it declares wait for [`front_done`], which
        // the lane calls when its steps are over.)
        s.staged = false;
        self.settle(&w);
        true
    }

    /// How many entries have a number below `number`, which was just taken by someone else (not by the window, not for an entry the
    /// lane takes in the line's order) and have not been taken: they will be sent after it, so their numbers and the lane's order
    /// disagree. (Retiring and the descriptor flips go by the mark of finished numbers, which does not mind.)
    pub(super) fn skewed_by(&self, number: u64) -> usize {
        if !self.any.load(Ordering::Acquire) {
            return 0;
        }
        self.lock()
            .slots
            .iter()
            .filter(|s| s.is_untaken() && s.number.is_some_and(|n| n < number))
            .count()
    }

    /// Title memory `[at, at + len)` was written by someone other than the thread doing the entry `except`: the slots that have a
    /// number and touch it are marked dirty. How many.
    pub(super) fn announce(&self, at: usize, len: usize, except: Option<u64>) -> usize {
        if !self.any.load(Ordering::Acquire) {
            return 0;
        }
        let mut w = self.lock();
        let mut marked = 0;
        for s in w.slots.iter_mut() {
            if s.number.is_some()
                && matches!(s.st, St::Running | St::Ready | St::Parked)
                && Some(s.entry) != except
                && !s.dirty
            {
                if s.foot.as_ref().is_some_and(|f| f.touches(at, len)) {
                    s.dirty = true;
                    marked += 1;
                }
            }
        }
        marked
    }

    /// Whether an entry has its number and the lane has not taken it: threads that make a number of their own stay held back.
    pub(super) fn pending(&self) -> bool {
        self.any.load(Ordering::Acquire)
            && self
                .lock()
                .slots
                .iter()
                .any(Slot::is_untaken)
    }

    /// How many entries have a number and are not taken.
    #[cfg(test)]
    fn untaken(&self) -> usize {
        self.lock().slots.iter().filter(|s| s.is_untaken()).count()
    }

    /// How many slots stand parked (numbered, done, not taken, the lane did another entry first).
    #[cfg(test)]
    fn parked(&self) -> usize {
        self.lock().slots.iter().filter(|s| s.st == St::Parked).count()
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// The process's window.

static WINDOW: Window<front::Front> = Window::new();

thread_local! {
    /// The entry this thread is doing the stage A of (so that the writes of its own steps are not announced as someone else's).
    static DOING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// While it lives, the writes into title memory that this thread announces are those of the steps of `entry`.
pub(super) struct Doing(Option<u64>);

pub(super) fn doing(entry: u64) -> Doing {
    Doing(DOING.replace(Some(entry)))
}

impl Drop for Doing {
    fn drop(&mut self) {
        DOING.set(self.0);
    }
}

/// The runtime announced title memory `[at, at + len)` written (watch's `quiet_touched`).
pub(crate) fn announce(at: usize, len: usize) {
    let marked = WINDOW.announce(at, len, DOING.get());
    if marked != 0 {
        STATS[DIRTY].fetch_add(marked as u64, Ordering::Relaxed);
    }
}

/// The line named `chain` (the first is the entry offered): who prepares the first. Starts the threads of the window.
pub(super) fn offer(chain: &[(u64, Vec<usize>, Vec<usize>)]) -> Offer {
    start();
    if WINDOW.name(chain) {
        STATS[NAMED].fetch_add(chain.len() as u64, Ordering::Relaxed);
    }
    let Some((entry, lists, parts)) = chain.first() else {
        return Offer::Front;
    };
    let offer = WINDOW.offer_first(*entry, lists, parts);
    if offer == Offer::Pool {
        STATS[POOL_OFFERS].fetch_add(1, Ordering::Relaxed);
    }
    offer
}

/// `victory-front` (or a thread of the window) took the number of `entry`: `foot` is what it does.
pub(super) fn committed(
    entry: u64,
    lists: &[usize],
    parts: &[usize],
    foot: whole::Foot,
    number: u64,
) {
    WINDOW.committed(entry, lists, parts, foot, number);
}

/// Whether an entry that has its number is not taken (for `front::HOLD`).
pub(super) fn pending() -> bool {
    WINDOW.pending()
}

/// Whether a thread of the window has this entry (the depth may have been flipped down since it was named): it is then not
/// offered to `victory-front` ([`front::offer`]).
pub(super) fn holds(entry: u64, lists: &[usize], parts: &[usize]) -> bool {
    WINDOW.any.load(Ordering::Acquire) && WINDOW.holds(entry, lists, parts)
}

/// A thread of the window is about to take the number of `entry` it claimed: whether it may (the lane may have taken the entry back).
pub(super) fn confirm(entry: u64) -> bool {
    WINDOW.confirm(entry)
}

/// The lists of an entry that stood parked will not come (its work was let go of): its footprint leaves the union.
pub(super) fn let_go(entry: u64) {
    WINDOW.let_go(entry);
}

/// The lane took the number of the entry it is doing (`runs`, the lists the line gave it) and nobody prepared it ahead: the
/// entries behind it in the chain become claimable from this number, beside what the lane does for it, against its footprint.
/// (From the lane's thread, at the number.)
pub(super) fn lane_numbered(entry: Option<u64>, runs: &[&HostList], parts: &[usize], number: u64) {
    let Some(entry) = entry else {
        return;
    };
    if !WINDOW.any.load(Ordering::Acquire) {
        return;
    }
    let lists: Vec<usize> = runs.iter().map(|&run| std::ptr::from_ref::<HostList>(run) as usize).collect();
    if !WINDOW.wants_number(entry, &lists, parts) {
        return;
    }
    if WINDOW.lane_numbered(entry, &lists, parts, whole::Foot::of(runs), number) {
        STATS[LANE_NUMBERED].fetch_add(1, Ordering::Relaxed);
    }
}

/// A number was taken by a submission nobody prepared ahead (`number`): counts the entries numbered below it that the lane has
/// not taken yet, which will be sent after it.
pub(super) fn numbered_aside(number: u64) {
    let skewed = WINDOW.skewed_by(number);
    if skewed != 0 {
        STATS[SKEWED].fetch_add(skewed as u64, Ordering::Relaxed);
    }
}

/// What the lane does with an entry whose steps read or wrote title memory that was announced written since its number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Repair {
    Nothing,
    Redo,
    Keep,
}

/// Done again only when nothing was written since, or the steps give the same twice and the entry has no plan for the card
/// (`VICTORY_STAGE_A_PLAN`): the plan's slots are committed and its list goes in front of the submission's, and a redo makes a
/// new `Front` with neither, so the steps the card does would be done by the CPU over the bytes flights have not landed, and the
/// descriptor slots would show the plan's buffer, back in the pool.
fn repair(dirty: bool, redoable: bool, planned: bool) -> Repair {
    if !dirty {
        Repair::Nothing
    } else if redoable && !planned {
        Repair::Redo
    } else {
        Repair::Keep
    }
}

/// At the lane's turn, from `front::take`: what `victory-front` did for these lists (`own`), or what the window did, done again if
/// the title wrote into what it read; the entries that were never taken parked.
pub(super) fn take(
    lists: &[usize],
    parts: &[usize],
    entry: Option<u64>,
    own: Option<front::Front>,
) -> Option<front::Front> {
    if !WINDOW.any.load(Ordering::Acquire) {
        return own;
    }
    // (What stands parked for an entry the line let go of is let go of here too: its lists will not come.)
    WINDOW.reap(|parked| entry == Some(parked) || crate::queue::in_line(parked));
    let taken = WINDOW.take(lists, parts, entry);
    if taken.slow != 0 {
        STATS[SLOW].fetch_add(taken.slow, Ordering::Relaxed);
    }
    if taken.revoked != 0 {
        STATS[REVOKED].fetch_add(taken.revoked, Ordering::Relaxed);
    }
    if taken.unclaimed != 0 {
        STATS[UNCLAIMED].fetch_add(taken.unclaimed, Ordering::Relaxed);
    }
    if taken.waited != 0 {
        STATS[WAITED].fetch_add(taken.waited / 1000, Ordering::Relaxed);
        waits::note(waits::Wait::StageA, taken.waited);
    }
    for stray in taken.strays {
        STATS[STRAYS].fetch_add(1, Ordering::Relaxed);
        front::mismatched(&stray, lists.len(), parts.len());
        front::park(stray);
    }
    let front = match (own, taken.front) {
        (Some(own), Some(done)) => {
            // (Both: what `victory-front` did is for other lists than the lane's turn and the window's is for these, or both are
            // for these. The one made for the lane's lists is used, the other kept for its own or, if it is the same, let go.)
            let wanted = |f: &front::Front| front::same_lists(f.lists(), f.parts(), lists, parts);
            if wanted(&done) && !wanted(&own) {
                STATS[TAKEN].fetch_add(1, Ordering::Relaxed);
                front::mismatched(&own, lists.len(), parts.len());
                front::park(own);
                done
            } else {
                own
            }
        }
        (Some(own), None) => own,
        (None, Some(done)) => {
            STATS[TAKEN].fetch_add(1, Ordering::Relaxed);
            done
        }
        (None, None) => return None,
    };
    match repair(taken.dirty, taken.redoable, front.planned()) {
        Repair::Nothing => Some(front),
        Repair::Redo => {
            STATS[REDONE].fetch_add(1, Ordering::Relaxed);
            Some(redo(front))
        }
        Repair::Keep => {
            STATS[UNREPAIRED].fetch_add(1, Ordering::Relaxed);
            Some(front)
        }
    }
}

/// The stage A of an entry done again (title memory it read was written since): the same number and lists, the steps made over
/// what is there now. Only for an entry whose steps give the same when done twice ([`whole::Foot::redoable`]).
fn redo(front: front::Front) -> front::Front {
    match host() {
        Some(host) => host.redo_stage(front),
        None => front,
    }
}

/// Entries whose stage A was done by the window's threads since the last frame line, and the rest of the counts.
static STATS: [std::sync::atomic::AtomicU64; 24] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 24];
const NAMED: usize = 0;
const POOL_OFFERS: usize = 1;
const CLAIMED: usize = 2;
const DONE: usize = 3;
const GAVE_BACK: usize = 4;
const WORKED: usize = 5;
const TAKEN: usize = 6;
const WAITED: usize = 7;
const DIRTY: usize = 8;
const REDONE: usize = 9;
const UNREPAIRED: usize = 10;
const STRAYS: usize = 11;
const BEHIND: usize = 12;
const IDLE: usize = 13;
/// Numbered entries below a number that someone else took (they will be sent after it).
const SKEWED: usize = 14;
/// Times the lane waited longer than the watchdog's limit for an entry of the window.
const SLOW: usize = 15;
/// Entries the lane numbered itself that the chain went on from.
const LANE_NUMBERED: usize = 16;
/// Entries the lane took back from a thread that had claimed them and did not take their number in time.
const REVOKED: usize = 17;
/// Entries that declare what an entry before them declares, which waited for that entry's stage to be over before their steps.
const ORDERED_WAITS: usize = 18;
/// The microseconds they waited, and the times the wait ran out ([`ORDER_LIMIT`]).
const ORDERED_US: usize = 19;
const ORDERED_TIMEOUT: usize = 20;
/// Entries named in a chain that nobody claimed before the lane's turn.
const UNCLAIMED: usize = 21;
/// Conflicts on title bytes by what they were: the exact bytes of the two entries overlap (a data flow), or only the grains do.
const REAL_CONFLICT: usize = 22;
const GRAIN_CONFLICT: usize = 23;
static WHY: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
/// The same reasons by class, since the last frame line.
static CLASSES: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// The class a reason for giving an entry back falls in: what the next step would be (STAGE10).
fn class_of(why: &str) -> &'static str {
    let any = |parts: &[&str]| parts.iter().any(|p| why.contains(p));
    if any(&["shaders write", "leaves to shaders", "left to shaders"]) {
        "meets what the shaders of an entry before it write (a read, a write or a place of the one, a declared range of the other)"
    } else if any(&["both write title memory", "reads what the one before writes", "writes what the one before reads", "both refresh a copy"]) {
        "meets what an entry before it reads, writes or refreshes"
    } else if any(&["may touch anything"]) {
        "a step that may do anything"
    } else if any(&["flights", "in the air"]) {
        "flights in the air (it reads what they write, or title bytes wait under their writes)"
    } else if any(&["no bit lets through", "RELAX"]) {
        "a step the bits of VICTORY_STAGE_A_RELAX do not let through"
    } else if any(&["number", "the lane took the entry back"]) {
        "its number (taken by another, or the lane took the entry back)"
    } else if any(&["relay", "refreshes are not made", "cut", "check of copies", "sweep", "asking is not"]) {
        "the switches or the line it needs are not as it needs"
    } else {
        "another reason"
    }
}

fn gave_back(why: &str) {
    STATS[GAVE_BACK].fetch_add(1, Ordering::Relaxed);
    {
        let mut all = WHY.lock().unwrap_or_else(|e| e.into_inner());
        match all.iter_mut().find(|w| w.0 == why) {
            Some(w) => w.1 += 1,
            None => all.push((why.to_string(), 1)),
        }
    }
    let class = class_of(why);
    let mut all = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|w| w.0 == class) {
        Some(w) => w.1 += 1,
        None => all.push((class, 1)),
    }
}

/// How long an entry waits, before its number, for an entry before it that declares what it declares to finish its stage. (A thread
/// that does not answer is not waited for for ever: past this the entry is given back to the lane, which declares in the serial
/// order, REVIEW11 S2. A timeout is a hung thread, not a slow one: it is said and counted, and the pilot stops on it.)
const ORDER_LIMIT: std::time::Duration = std::time::Duration::from_secs(1);

/// An entry waits until the stage of each of `entries` is over: what both declare is declared in the order of the line, as the
/// serial lane does. The entries are before it in the chain and have their numbers: nothing they do waits for it. Whether they are
/// over; if not (the wait ran out) the entry must be given back to the lane, never go on.
pub(super) fn wait_staged(entries: &[u64]) -> bool {
    wait_staged_in(&WINDOW, entries, ORDER_LIMIT)
}

/// [`wait_staged`] in `window`, for at most `most`.
fn wait_staged_in<F>(window: &Window<F>, entries: &[u64], most: std::time::Duration) -> bool {
    let (ok, ns) = window.wait_staged_within(entries, most);
    STATS[ORDERED_WAITS].fetch_add(1, Ordering::Relaxed);
    STATS[ORDERED_US].fetch_add(ns / 1000, Ordering::Relaxed);
    if !ok {
        STATS[ORDERED_TIMEOUT].fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            "S10-STOP: an entry of the window waited {} ms for the stage of entries {:?} (which declare what it declares) and gave up: the entry is given back to the lane",
            ns / 1_000_000,
            entries
        );
    }
    ok
}

/// An entry was given back for a conflict on title bytes: whether the exact bytes overlap (`real`) or only the grains; the first few
/// are said with the ranges (REVIEW11: which of the window's conflicts are data flow and which are the grain).
pub(super) fn conflict_seen(real: bool, text: &str) {
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    STATS[if real { REAL_CONFLICT } else { GRAIN_CONFLICT }].fetch_add(1, Ordering::Relaxed);
    if SAID.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!("stage A, a conflict of the window ({}): {text}", if real { "the bytes overlap" } else { "only the grains overlap, the bytes do not" });
    }
}

/// `victory-front` finished the stage of `entry` (or the lane, for an entry it did itself: [`lane_numbered`]).
pub(super) fn front_done(entry: u64) {
    if WINDOW.any.load(Ordering::Acquire) {
        WINDOW.front_done(entry);
    }
}

/// The threads of the window: started when the line first names a chain.
fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        for n in 0..MOST_DEPTH - 1 {
            let made = std::thread::Builder::new().name(format!("victory-ahead{n}")).spawn(move || {
                crate::cores::keep_on_fast_cores("victory-ahead");
                crate::cores::prioritize("victory-ahead", crate::cores::Role::Helper);
                loop {
                    let idle = std::time::Instant::now();
                    let claim = WINDOW.claim_wait(|| depth(), || !front::waiting_for_a_number() && on());
                    STATS[IDLE].fetch_add(idle.elapsed().as_micros() as u64, Ordering::Relaxed);
                    STATS[CLAIMED].fetch_add(1, Ordering::Relaxed);
                    crate::sched::front_sync();
                    let began = std::time::Instant::now();
                    let _span = crate::timeline::span("stage A of an entry ahead (the window)");
                    let ctx = whole::Ctx { before: claim.before, after: claim.after, window: true, running: claim.running };
                    let (entry, lists, parts) = (claim.entry, claim.lists, claim.parts);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| front::whole_stage(entry, lists.clone(), parts.clone(), &ctx)));
                    match result {
                        Ok(Ok(front)) => {
                            if let Err(front) = WINDOW.finish_ok(entry, front) {
                                front::park(front);
                            }
                            STATS[DONE].fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(Err(why)) => {
                            WINDOW.finish_err(entry);
                            gave_back(why.why());
                        }
                        // (Steps may have been done: nothing can be undone.)
                        Err(_) => fail(format_args!("the stage A of an entry ahead panicked")),
                    }
                    STATS[WORKED].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            });
            if let Err(e) = made {
                tracing::warn!(error = %e, "no thread for the window of stage A: its entries are prepared by the thread that sends them");
            }
        }
    });
}

/// For the frame-rate line.
pub(super) fn frame_line(frames: f64) {
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64)
        .collect();
    let mut why = std::mem::take(&mut *WHY.lock().unwrap_or_else(|e| e.into_inner()));
    let mut classes = std::mem::take(&mut *CLASSES.lock().unwrap_or_else(|e| e.into_inner()));
    let mismatches = front::mismatches_taken();
    let marks = watermark::MARKS.counts();
    let expired = front::expired_taken();
    if s.iter().all(|&n| n == 0.0) && why.is_empty() && mismatches == 0 && marks.abandoned == 0 && marks.forced == 0 && expired == 0 {
        return;
    }
    why.sort_by_key(|w| std::cmp::Reverse(w.1));
    let why: Vec<String> = why
        .iter()
        .map(|(text, n)| format!("{:.2} {text}", *n as f64 / frames))
        .collect();
    tracing::info!(
        "stage A, the window (VICTORY_STAGE_A_DEPTH={}), per frame: {:.2} named in chains, {:.2} offered that a thread of the window had already; the threads claimed {:.2} and did {:.2} (worked {:.1} ms, waited for work {:.1} ms), gave back {:.2} [{}]; the lane took {:.2} and waited {:.1} ms for them; title writes into what was done {:.2}, done again {:.2}, kept (cannot be done again) {:.2}; {:.2} entries never taken, {:.2} prepared for lists that did not come at their turn",
        depth(),
        s[NAMED] / frames,
        s[POOL_OFFERS] / frames,
        s[CLAIMED] / frames,
        s[DONE] / frames,
        s[WORKED] / 1000.0 / frames,
        s[IDLE] / 1000.0 / frames,
        s[GAVE_BACK] / frames,
        why.join("; "),
        s[TAKEN] / frames,
        s[WAITED] / 1000.0 / frames,
        s[DIRTY] / frames,
        s[REDONE] / frames,
        s[UNREPAIRED] / frames,
        s[STRAYS] / frames,
        mismatches as f64 / frames
    );
    classes.sort_by_key(|c| std::cmp::Reverse(c.1));
    let classes: Vec<String> = classes.iter().map(|(text, n)| format!("{:.2} {text}", *n as f64 / frames)).collect();
    // The share of the entries named behind the first that the window took (STAGE10): done / (done + given back + never claimed).
    let (done, back, unclaimed) = (s[DONE], s[GAVE_BACK], s[UNCLAIMED]);
    let all = done + back + unclaimed;
    tracing::info!(
        "stage A, the window, why entries were not done by it (VICTORY_STAGE_A_WHOLE_GPU={}, VICTORY_STAGE_A_GPU_RANGES={}), per frame: {:.2} done, {:.2} given back by class [{}], {:.2} never claimed before the lane's turn (the depth was full or the chain waited for a number); share done by the window {:.0} %; {:.2} entries declared after an entry before them that declares the same (waited {:.2} ms, {:.2} times the wait ran out and the entry was given back to the lane: must be 0); conflicts on title bytes: {:.2} where the bytes overlap (a data flow), {:.2} where only the grains do (nothing shared)",
        u8::from(whole::gpu_allowed()),
        u8::from(whole::gpu_ranges_on()),
        done / frames,
        back / frames,
        classes.join("; "),
        unclaimed / frames,
        if all > 0.0 { 100.0 * done / all } else { 0.0 },
        s[ORDERED_WAITS] / frames,
        s[ORDERED_US] / 1000.0 / frames,
        s[ORDERED_TIMEOUT] / frames,
        s[REAL_CONFLICT] / frames,
        s[GRAIN_CONFLICT] / frames
    );
    let _ = s[BEHIND];
    tracing::info!(
        "stage A, the order of numbers (VICTORY_STAGE_A_DEPTH={}), per frame: {:.2} numbered entries stood below a number that a submission nobody prepared ahead took (sent after it); {:.2} entries the lane numbered itself and the chain went on from; the lane waited over {} ms for an entry of the window {:.2} times and took {:.2} entries back from threads that claimed them and were too slow to number them; the mark of finished numbers: {:.2} numbers given up unsent, {:.2} parked works let go (their entry left the line), {} holes given up (a lost number), at most {} numbers finished above a hole",
        depth(),
        s[SKEWED] / frames,
        s[LANE_NUMBERED] / frames,
        WATCHDOG.as_millis(),
        s[SLOW] / frames,
        s[REVOKED] / frames,
        marks.abandoned as f64 / frames,
        expired as f64 / frames,
        marks.forced,
        marks.most
    );
}

#[cfg(test)]
mod tests;

//! The submission lock in two (`VICTORY_PIPE=split`, E1 of PIPE1-LANE; off by default, read once: a process pair).
//!
//! Until now one Mutex, `Host::submitted`, was held by [`Host::submit`] from its first line to the end of what the caller does
//! with the flight (`send_late`: the registration in the line, the settles, `drop`). With the switch the same thread runs the
//! same phases in the same order, and the one lock is two, taken in this order and let go of in this order:
//!
//! 1. **The gate** ([`Gate`], a first come, first served ticket lock; `PREPARE`): the preparing. From the submission's first
//!    line to the moment `card_before` has taken what goes up to the card and the places are in the copies. It stands for what
//!    the old lock stood for in the preparing, and none of it is shrunk: the write journal's one standing asking (made by
//!    the ask and ended by the flush, `watch::once`; there is ONE, `VICTORY_ASK_TOKENS` is off), the refreshes of the host
//!    copies and the guards they take, the steps in list order (title memory written, `wrote()` noted), the snapshots
//!    (`shadow::SNAPS`), the declarations, the pending flight, the take (`QUEUE_ORDER` numbers, the copies' card sides), the
//!    heaps' round asked (tickets: `descriptor::SyncedHeaps`). A second submitter waits for the gate, in the order it came.
//! 2. **The order lock** (`Host::submitted` itself, the number): taken by the gate's holder just before `card_before` (or
//!    sooner: [`Hold::order`], see below), held through the heaps' wait, the number, the send (`ExecuteCommandLists`,
//!    `Signal`, or the job given to `sendq`), `card_sent`, and the flight's registration in the line, with the settles after
//!    it (`send_late`). Only the gate's holder ever asks for it, so it is granted in the gate's order, which is the order of the
//!    submissions' numbers (`STARTED`), of `QUEUE_ORDER`, of the signal values, of the flights in the line and so of the landing.
//!
//! **The hand-over** ([`Hold::hand_over`], at the end of the take, before the heaps' wait): the order lock is held by then (it
//! is taken before `card_before`: the take, the card's sync list and `QUEUE_ORDER` come after the tail of the submission before),
//! and the gate is let go. The next submitter then prepares (asks, stale bytes, refreshes, steps, snapshots, declarations,
//! its pending flight) while this one sends: that is the overlap, the time of the tail of a submission (heaps wait, send,
//! registration), 8-12 ms a frame of the lane in the dayroom (PIPE1-LANE section 1: send 2.95, kept send 3.82, kept card 2.59,
//! flights 2.9, heaps 0.7, note 0.5). **Everything that needs the tail to be over asks for the order lock first**: any
//! `&mut u64` taken of the hold ([`DerefMut`]) takes it (a settle, `settle_stale`, the card's wait, the sweep's), and so do
//! the steps that run closures (`Step::Run`, `Host`, `Plane`: they may call the host queue or write what the send reads:
//! [`steps_run`]) and `card_before`. A submitter that asks waits for the tail of the one before it, then goes on as it did
//! under the one lock: nothing it decides is made from a line that lacks that flight. (In this stage that wait is all that
//! stands in the way of two prepares overlapping a tail; a prepare overlapping another's PREPARE needs the journal's askings to
//! stand together, E2. The first step of E2 is [`overlap`], `VICTORY_PIPE=split,early`: a submitter that finds the gate held
//! prepares, before it takes its ticket, the refreshes of the copies the holder's steps do not name.)
//!
//! **Why what the next submitter reads is there** (stage A's argument, `front.rs` points 1 to 7, with the lock in place of
//! the thread): what the submission before declares written is in the line from before the hand-over (the pending flight,
//! `VICTORY_PENDING_FLIGHT=1`'s registration, which a submission that may hand over makes whatever the variable says), so
//! `late_blocked`, `stale_of`, `air` and the plan read it
//! and every refresh leaves it alone; what is written only shrinks as flights land; the registration of the flight moves the
//! pending entry into the line in one hold of the line's mutex. A settle waits for the line to be empty and the landing to be
//! over: with the order lock asked for first, the flight of the submission in its tail is in the line when it looks.
//!
//! **What does not change** (so the switch is for a process pair and a single submitter is bit for bit what it was, with the
//! gate and the order lock taken one after the other by one thread): every other taker of the old lock ([`Hold::exclusive`]:
//! `settle_now`, the landing thread of the first relay stage, the stamps' own submission) takes both and holds both, as the old
//! lock held everything; a submission that is waited for (`late == false`) holds both from the start and to the end; so does
//! anything with a route over lanes (`VICTORY_ASYNC_COMPUTE=2`), stage A, the prefetch thread, or a relay that is off.
//!
//! ## The lock map
//!
//! | what the old lock protected | now |
//! |---|---|
//! | the journal's asking order (one standing asking, `ask_once` .. `ask_once_end`) | the gate: from the ask to the flush a submitter is alone |
//! | refresh of host copies, guards, snapshots (`SNAPS`), the steps' writes of title memory, `wrote()` | the gate |
//! | `STARTED`, `QUEUE_ORDER` numbers, the copies' card-side states, the take | the gate (first come, first served = the order of the numbers) |
//! | the heaps' round (a ticket asked in the prepare, waited for in the tail) | the gate for the ask, the order lock for the wait (tickets are the heap thread's own order) |
//! | the submission number and the fence value, the order of the host queue's calls, `card_sent` | the order lock |
//! | the flight's registration in the line and its order (the landing order, the fences set after it) | the order lock (one hold of the line's mutex moves the pending entry to the flight) |
//! | a settle's `*submitted` and the event handle, `settle_now` of the title's threads | the order lock, asked for before any wait for flights; other threads take both |
//! | the upscalings recorded in submission order (`streamline::submitted`) | the gate (before the number is taken) |
//!
//! ## What is measured ([`frame_line`], with the frame-rate line)
//!
//! Per frame: the whole hold (what the one lock held: admission to the end, the same with the switch off), the gate's holds
//! and waits, the order lock's holds and waits, how many holds handed over, how many asked for the order lock before the
//! hand-over (a wait for flights, a step of ours: what E2 will have to shorten) and for how long they waited, and how many
//! preparings began while another submitter's order section ran, and the milliseconds of that section they overlapped.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Whether the submission lock is split (`VICTORY_PIPE=split`: a comma list of names, read once; the other names are other
/// stages').
pub(super) fn on() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| names_have(std::env::var("VICTORY_PIPE").ok().as_deref(), "split"))
}

/// Whether the comma list `text` names `name`.
pub(super) fn names_have(text: Option<&str>, name: &str) -> bool {
    text.is_some_and(|text| text.split(',').any(|n| n.trim().eq_ignore_ascii_case(name)))
}

/// A test's own answer for [`on`]: 0 as the variable says, 1 off, 2 on.
#[cfg(test)]
pub(super) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a submission that is sent ahead may hand the gate over at its take: the switch, and none of what needs the old lock
/// whole (a route over lanes, the threads of stage A and of the early refreshes, a relay that is off, the pending flight).
pub(super) fn eligible(late: bool) -> bool {
    on() && late && relay() && !lanes::lists_compute() && !front::on() && !prefetch::on()
}

/// Whether a step of `runs` runs a closure of ours (`Step::Run`, `Host`, `Plane`): such a step may call the host queue or
/// write what the send of a submission in its tail reads, so it is done after the tail (stage A declines them for the
/// same reason, `front.rs` point 4).
pub(super) fn steps_run(runs: &[&HostList]) -> bool {
    runs.iter().any(|list| {
        list.deferred()
            .copies
            .iter()
            .any(|step| matches!(step, Step::Run(_) | Step::Host(..) | Step::Plane(..)))
    })
}

/// A first come, first served lock: a ticket is taken on arrival and served in turn.
pub(super) struct Gate {
    state: Mutex<(u64, u64)>,
    moved: std::sync::Condvar,
}

/// The turn of a ticket: held until dropped.
pub(super) struct Turn<'a> {
    gate: &'a Gate,
}

impl Gate {
    pub(super) const fn new() -> Gate {
        Gate {
            state: Mutex::new((0, 0)),
            moved: std::sync::Condvar::new(),
        }
    }

    /// The turn if nobody holds or waits for it.
    pub(super) fn try_enter(&self) -> Option<Turn<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 != state.1 {
            return None;
        }
        state.0 += 1;
        Some(Turn { gate: self })
    }

    /// The turn, after those that came before.
    pub(super) fn enter(&self) -> Turn<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mine = state.0;
        state.0 += 1;
        while state.1 != mine {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        Turn { gate: self }
    }

    /// Whether somebody holds it or waits for it (what [`Gate::try_enter`] would refuse).
    pub(super) fn busy(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 != state.1
    }

    /// How many hold it or wait for it.
    #[cfg(test)]
    pub(super) fn queued(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 - state.1
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.1 += 1;
        drop(state);
        self.gate.moved.notify_all();
    }
}

/// The counters of a lock pair, since the last frame-rate line.
pub(crate) struct Locks {
    gate: Gate,
    /// What the holders of the gate do to host copies, for the submitter that waits for it (`VICTORY_PIPE=split,early`).
    pub(super) claims: overlap::Claims,
    stats: [AtomicU64; 18],
    /// When the order section of the last submitter that held it began and ended (nanoseconds since [`epoch`]).
    last_order: [AtomicU64; 2],
}

/// Holds, the microseconds they were held and the longest, and the microseconds waited, for the gate.
const P_N: usize = 0;
const P_HOLD: usize = 1;
const P_MAX: usize = 2;
const P_WAIT: usize = 3;
/// The same for the order lock.
const O_N: usize = 4;
const O_HOLD: usize = 5;
const O_MAX: usize = 6;
const O_WAIT: usize = 7;
/// The same for the whole of a submission, from its admission to the end of its hold of both (what the one lock held).
const W_N: usize = 8;
const W_HOLD: usize = 9;
const W_MAX: usize = 10;
/// Holds that handed the gate over before the end.
const HANDED: usize = 11;
/// Holds that asked for the order lock before the hand-over, and the microseconds they waited for it.
const QUIET_N: usize = 12;
const QUIET_WAIT: usize = 13;
/// Holds admitted while the order section of another had not ended, and the microseconds of it after their admission.
const OVER_N: usize = 14;
const OVER_US: usize = 15;
/// The microseconds a hold that handed over waited for the order lock at the hand-over (the tail of the one before it, not hidden).
const HAND_WAIT: usize = 16;
/// Holds of other takers of the old lock (the settles of other threads, the stamps), whole.
const EXCL_N: usize = 17;

impl Locks {
    pub(crate) const fn new() -> Locks {
        Locks {
            gate: Gate::new(),
            claims: overlap::Claims::new(),
            stats: [const { AtomicU64::new(0) }; 18],
            last_order: [const { AtomicU64::new(0) }; 2],
        }
    }

    #[cfg(test)]
    pub(super) fn gate(&self) -> &Gate {
        &self.gate
    }

    /// One counter, for the tests.
    #[cfg(test)]
    pub(super) fn stat(&self, i: usize) -> u64 {
        self.stats[i].load(Relaxed)
    }

    fn add(&self, i: usize, v: u64) {
        self.stats[i].fetch_add(v, Relaxed);
    }

    fn max(&self, i: usize, v: u64) {
        self.stats[i].fetch_max(v, Relaxed);
    }
}

/// The two locks of the process, as [`Host::submit`] takes them.
pub(super) static LOCKS: Locks = Locks::new();

pub(super) fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

pub(super) fn ns(at: Instant) -> u64 {
    at.saturating_duration_since(epoch()).as_nanos() as u64
}

fn us(since: Instant) -> u64 {
    since.elapsed().as_micros() as u64
}

/// What a submission holds of the submission lock: the gate, then the order lock, and for what it needs of the old lock (`*hold`,
/// `&mut *hold`) a `u64`, the last value signalled, which is the order lock's: asking for it takes the order lock.
pub(crate) struct Hold<'a> {
    locks: &'a Locks,
    order_lock: &'a Mutex<u64>,
    /// `None` after the hand-over.
    turn: Option<Turn<'a>>,
    order: Option<std::sync::MutexGuard<'a, u64>>,
    /// May hand the gate over before the end.
    split: bool,
    admitted: Instant,
    order_at: Option<Instant>,
    /// This hold's name in the claims ([`overlap::Claims`]).
    token: u64,
}

/// The names of the holds in the claims.
static TOKENS: AtomicU64 = AtomicU64::new(0);

impl<'a> Hold<'a> {
    /// The gate, and with `split` false the order lock too at once (what the old lock was).
    pub(crate) fn admit(locks: &'a Locks, order_lock: &'a Mutex<u64>, split: bool) -> Hold<'a> {
        Hold::admit_with(locks, order_lock, split, None)
    }

    /// [`Hold::admit`], and if the gate is held by another when this one comes, `early` is done first, on this thread, in the
    /// time it would wait (`VICTORY_PIPE=split,early`: the refreshes of what the holder's steps leave alone, [`overlap`]). The
    /// gate is asked for after it, in the order this one comes to it then; whatever `early` did, the preparing under the gate is
    /// the whole of it.
    pub(crate) fn admit_with(
        locks: &'a Locks,
        order_lock: &'a Mutex<u64>,
        split: bool,
        early: Option<&dyn Fn()>,
    ) -> Hold<'a> {
        if let Some(early) = early
            && locks.gate.busy()
        {
            early();
        }
        let began = Instant::now();
        let turn = waits::acquire(
            waits::Wait::SubmitLock,
            waits::Who::Relay,
            || locks.gate.try_enter(),
            || locks.gate.enter(),
        );
        let admitted = Instant::now();
        locks.add(P_WAIT, (admitted - began).as_micros() as u64);
        // (Waits for an early preparing of another submitter that is still at the copies, and names this hold to the next.)
        let token = TOKENS.fetch_add(1, Relaxed) + 1;
        locks.claims.enter(token);
        let mut hold = Hold {
            locks,
            order_lock,
            turn: Some(turn),
            order: None,
            split,
            admitted,
            order_at: None,
            token,
        };
        if !split {
            hold.take_order(false);
        }
        hold
    }

    /// Both, held to the end: the old lock, for the other takers of it.
    pub(super) fn exclusive(locks: &'a Locks, order_lock: &'a Mutex<u64>) -> Hold<'a> {
        locks.add(EXCL_N, 1);
        Hold::admit(locks, order_lock, false)
    }

    /// What this hold's steps do to host copies and title memory: the submitter that waits for the gate leaves those alone
    /// (`VICTORY_PIPE=split,early`). Until it is told, the hold stands for everything.
    pub(super) fn publish(&self, held: front2::Held) {
        self.locks.claims.publish(self.token, held);
    }

    /// Whether the gate may be handed over (and is not yet).
    pub(super) fn handing(&self) -> bool {
        self.split && self.turn.is_some()
    }

    /// Whether the order lock is held.
    #[cfg(test)]
    pub(super) fn has_order(&self) -> bool {
        self.order.is_some()
    }

    /// Whether the gate is held.
    #[cfg(test)]
    pub(super) fn has_gate(&self) -> bool {
        self.turn.is_some()
    }

    fn take_order(&mut self, quiet: bool) {
        if self.order.is_some() {
            return;
        }
        let began = Instant::now();
        let order_lock = self.order_lock;
        let guard = waits::acquire(
            waits::Wait::SubmitLock,
            waits::Who::Relay,
            || order_lock.try_lock().ok(),
            || order_lock.lock().unwrap_or_else(|e| e.into_inner()),
        );
        let got = Instant::now();
        let waited = (got - began).as_micros() as u64;
        self.locks.add(O_WAIT, waited);
        if quiet {
            self.locks.add(QUIET_N, 1);
            self.locks.add(QUIET_WAIT, waited);
        } else if self.split {
            self.locks.add(HAND_WAIT, waited);
        }
        // Whatever of the order section before this one came after this one's admission was beside its preparing.
        let (from, to) = (
            self.locks.last_order[0].load(Relaxed),
            self.locks.last_order[1].load(Relaxed),
        );
        let admitted = ns(self.admitted);
        if to > admitted && self.split {
            self.locks.add(OVER_N, 1);
            self.locks
                .add(OVER_US, to.saturating_sub(from.max(admitted)) / 1000);
        }
        self.order = Some(guard);
        self.order_at = Some(got);
    }

    /// The last value signalled on the host's fence, which only the order lock's holder may read and change. Asking takes the
    /// order lock if the hold has not got it: after the tail of the submission before it.
    pub(crate) fn order(&mut self) -> &mut u64 {
        if self.order.is_none() {
            let early = self.handing();
            self.take_order(early);
        }
        match self.order.as_mut() {
            Some(guard) => &mut **guard,
            None => unreachable!("the order lock was just taken"),
        }
    }

    /// The take is done and the places are in the copies: the order lock is taken (it is the next thing a submission needs), and the
    /// gate is let go, so that the next submitter prepares beside the heaps' wait, the send and the registration of this one.
    pub(crate) fn hand_over(&mut self) {
        if !self.handing() {
            return;
        }
        self.take_order(false);
        if let Some(turn) = self.turn.take() {
            let held = us(self.admitted);
            self.locks.add(P_N, 1);
            self.locks.add(P_HOLD, held);
            self.locks.max(P_MAX, held);
            self.locks.add(HANDED, 1);
            // (What the steps did to copies is over: the preparing of the next is no longer beside them.)
            self.locks.claims.leave(self.token);
            drop(turn);
        }
    }
}

impl std::ops::Deref for Hold<'_> {
    type Target = u64;

    fn deref(&self) -> &u64 {
        match self.order.as_ref() {
            Some(guard) => &**guard,
            None => panic!(
                "the last value signalled on the host's fence was read without the order lock: ask for it with `order()` or `&mut`"
            ),
        }
    }
}

impl std::ops::DerefMut for Hold<'_> {
    fn deref_mut(&mut self) -> &mut u64 {
        self.order()
    }
}

impl Drop for Hold<'_> {
    fn drop(&mut self) {
        let now = Instant::now();
        if let Some(at) = self.order_at.take() {
            let held = (now - at).as_micros() as u64;
            self.locks.add(O_N, 1);
            self.locks.add(O_HOLD, held);
            self.locks.max(O_MAX, held);
            // (Before the lock is let go: the next one reads it.)
            self.locks.last_order[0].store(ns(at), Relaxed);
            self.locks.last_order[1].store(ns(now), Relaxed);
        }
        drop(self.order.take());
        if self.turn.is_some() {
            let held = us(self.admitted);
            self.locks.add(P_N, 1);
            self.locks.add(P_HOLD, held);
            self.locks.max(P_MAX, held);
            self.locks.claims.leave(self.token);
        }
        drop(self.turn.take());
        let whole = us(self.admitted);
        self.locks.add(W_N, 1);
        self.locks.add(W_HOLD, whole);
        self.locks.max(W_MAX, whole);
    }
}

/// For the frame-rate line: what the submission lock held, and how it was split.
pub(super) fn frame_line(frames: f64) {
    let s: Vec<u64> = LOCKS.stats.iter().map(|s| s.swap(0, Relaxed)).collect();
    if s[W_N] == 0 {
        return;
    }
    let ms = |i: usize| s[i] as f64 / 1000.0 / frames;
    let mean = |hold: usize, n: usize| {
        if s[n] > 0 {
            s[hold] as f64 / 1000.0 / s[n] as f64
        } else {
            0.0
        }
    };
    tracing::info!(
        "the submission lock per frame (VICTORY_PIPE=split is {}): the old lock's span, admission to the end of the hold of both, \
         {:.1} holds, {:.2} ms (mean {:.2} ms, longest {:.2} ms); the gate (the preparing) {:.1} holds, {:.2} ms (mean {:.2}, longest {:.2}) \
         after {:.2} ms of waiting; the order lock (number, send, registration) {:.1} holds, {:.2} ms (mean {:.2}, longest {:.2}) after {:.2} ms \
         of waiting ({:.2} of it at the hand-over: the tail of the submission before not hidden); {:.1} holds handed the gate over at the take, \
         {:.2} asked for the order lock before it (a wait for flights, a step of ours) and waited {:.2} ms; {:.2} preparings began while \
         another's order section ran, {:.2} ms of it beside them; {:.2} holds of other threads (settles, stamps)",
        if on() { "on" } else { "off" },
        s[W_N] as f64 / frames,
        ms(W_HOLD),
        mean(W_HOLD, W_N),
        s[W_MAX] as f64 / 1000.0,
        s[P_N] as f64 / frames,
        ms(P_HOLD),
        mean(P_HOLD, P_N),
        s[P_MAX] as f64 / 1000.0,
        ms(P_WAIT),
        s[O_N] as f64 / frames,
        ms(O_HOLD),
        mean(O_HOLD, O_N),
        s[O_MAX] as f64 / 1000.0,
        ms(O_WAIT),
        ms(HAND_WAIT),
        s[HANDED] as f64 / frames,
        s[QUIET_N] as f64 / frames,
        ms(QUIET_WAIT),
        s[OVER_N] as f64 / frames,
        ms(OVER_US),
        s[EXCL_N] as f64 / frames,
    );
    LOCKS.claims.frame_line(frames);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    /// Waits (a few seconds at most) for `done` to hold.
    fn until(done: impl Fn() -> bool) {
        let begun = Instant::now();
        while !done() {
            assert!(
                begun.elapsed() < std::time::Duration::from_secs(20),
                "waited for a condition that never held"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn the_switch_is_a_name_in_a_comma_list() {
        assert!(names_have(Some("split"), "split"));
        assert!(names_have(Some("census, SPLIT"), "split"));
        assert!(!names_have(Some("census"), "split"));
        assert!(!names_have(Some("splits"), "split"));
        assert!(!names_have(None, "split"));
    }

    #[test]
    fn the_gate_serves_in_the_order_of_arrival() {
        let gate = Arc::new(Gate::new());
        let first = gate.enter();
        assert!(gate.try_enter().is_none(), "a held gate is not free");
        let served = Arc::new(Mutex::new(Vec::new()));
        let mut threads = Vec::new();
        for i in 0..6u64 {
            let (own, served) = (gate.clone(), served.clone());
            threads.push(std::thread::spawn(move || {
                let _turn = own.enter();
                served.lock().unwrap().push(i);
            }));
            // (Each is queued before the next is begun.)
            until(|| gate.queued() == 2 + i);
        }
        drop(first);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(*served.lock().unwrap(), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(gate.queued(), 0);
        assert!(gate.try_enter().is_some(), "a free gate is taken at once");
    }

    #[test]
    fn a_whole_hold_is_the_old_lock() {
        let locks = Locks::new();
        let order = Mutex::new(7u64);
        {
            let mut hold = Hold::admit(&locks, &order, false);
            assert!(hold.has_gate() && hold.has_order());
            assert!(
                order.try_lock().is_err(),
                "the order lock is held from the start"
            );
            assert!(locks.gate().try_enter().is_none(), "and the gate");
            *hold += 1;
            // (Nothing to hand over.)
            hold.hand_over();
            assert!(hold.has_gate(), "a whole hold keeps both to the end");
        }
        assert_eq!(*order.lock().unwrap(), 8);
        assert!(locks.gate().try_enter().is_some());
        assert_eq!(locks.stat(W_N), 1);
        assert_eq!(locks.stat(P_N), 1);
        assert_eq!(locks.stat(O_N), 1);
        assert_eq!(locks.stat(HANDED), 0);
    }

    #[test]
    fn a_split_hold_takes_the_order_lock_at_the_hand_over_and_lets_the_gate_go() {
        let locks = Locks::new();
        let order = Mutex::new(0u64);
        let mut hold = Hold::admit(&locks, &order, true);
        assert!(
            hold.has_gate() && !hold.has_order(),
            "only the gate at first"
        );
        assert!(
            order.try_lock().is_ok(),
            "the order lock is free while the submission prepares"
        );
        hold.hand_over();
        assert!(!hold.has_gate() && hold.has_order());
        let next = locks.gate().try_enter();
        assert!(next.is_some(), "the next submitter is let in");
        drop(next);
        assert!(
            order.try_lock().is_err(),
            "and the order lock is held to the end"
        );
        *hold += 1;
        assert_eq!(*hold, 1);
        drop(hold);
        assert_eq!(*order.lock().unwrap(), 1);
        assert_eq!(
            (
                locks.stat(HANDED),
                locks.stat(QUIET_N),
                locks.stat(P_N),
                locks.stat(O_N)
            ),
            (1, 0, 1, 1)
        );
    }

    #[test]
    fn asking_for_the_value_takes_the_order_lock_early_and_counts_it() {
        let locks = Locks::new();
        let order = Mutex::new(3u64);
        let mut hold = Hold::admit(&locks, &order, true);
        // (As a settle does: `&mut *hold` is an `&mut u64`.)
        let value: &mut u64 = &mut hold;
        assert_eq!(*value, 3);
        assert!(hold.has_gate() && hold.has_order());
        assert_eq!(locks.stat(QUIET_N), 1);
        hold.hand_over();
        assert!(!hold.has_gate(), "handed over all the same");
        assert_eq!(
            locks.stat(QUIET_N),
            1,
            "the hand-over's own take is not an early one"
        );
    }

    #[test]
    #[should_panic(expected = "without the order lock")]
    fn reading_the_value_without_the_order_lock_is_refused() {
        let locks = Locks::new();
        let order = Mutex::new(0u64);
        let hold = Hold::admit(&locks, &order, true);
        let _value: u64 = *hold;
    }

    #[test]
    fn a_hold_dropped_before_the_hand_over_lets_both_go() {
        let locks = Locks::new();
        let order = Mutex::new(0u64);
        let hold = Hold::admit(&locks, &order, true);
        drop(hold);
        assert!(locks.gate().try_enter().is_some());
        assert!(order.try_lock().is_ok());
        assert_eq!(
            (locks.stat(P_N), locks.stat(O_N), locks.stat(W_N)),
            (1, 0, 1)
        );
    }

    /// Two submitters: the second prepares while the first is in its tail, and sends after it; its early ask for the order lock
    /// waits for that tail.
    #[test]
    fn a_second_submitter_prepares_beside_the_tail_of_the_first_and_sends_after_it() {
        let locks = Arc::new(Locks::new());
        let order = Arc::new(Mutex::new(0u64));
        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let note = |events: &Arc<Mutex<Vec<&'static str>>>, what| events.lock().unwrap().push(what);
        let b_preparing = Arc::new(AtomicBool::new(false));
        let a_may_finish = Arc::new(AtomicBool::new(false));
        let a_in_tail = Arc::new(AtomicBool::new(false));
        let a = {
            let (locks, order, events, b_preparing, a_may_finish, a_in_tail) = (
                locks.clone(),
                order.clone(),
                events.clone(),
                b_preparing.clone(),
                a_may_finish.clone(),
                a_in_tail.clone(),
            );
            std::thread::spawn(move || {
                let mut hold = Hold::admit(&locks, &order, true);
                note(&events, "a prepares");
                hold.hand_over();
                a_in_tail.store(true, Relaxed);
                // The tail of A does not end until B is preparing.
                until(|| b_preparing.load(Relaxed));
                until(|| a_may_finish.load(Relaxed));
                *hold += 1;
                note(&events, "a sends");
            })
        };
        until(|| a_in_tail.load(Relaxed));
        let b = {
            let (locks, order, events, b_preparing) = (
                locks.clone(),
                order.clone(),
                events.clone(),
                b_preparing.clone(),
            );
            std::thread::spawn(move || {
                let mut hold = Hold::admit(&locks, &order, true);
                // (Admitted while A's tail runs: the preparing is beside it.)
                note(&events, "b prepares");
                b_preparing.store(true, Relaxed);
                // It needs the tail to be over (a wait for flights): it waits for A.
                let value = *hold.order();
                note(&events, "b has the order lock");
                *hold += 1;
                hold.hand_over();
                note(&events, "b sends");
                value
            })
        };
        until(|| b_preparing.load(Relaxed));
        // B is in its preparing, A still in its tail, and B does not have the order lock.
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(*events.lock().unwrap(), vec!["a prepares", "b prepares"]);
        a_may_finish.store(true, Relaxed);
        a.join().unwrap();
        let seen_by_b = b.join().unwrap();
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                "a prepares",
                "b prepares",
                "a sends",
                "b has the order lock",
                "b sends"
            ]
        );
        assert_eq!(seen_by_b, 1, "B read the number after A's send");
        assert_eq!(*order.lock().unwrap(), 2);
        assert_eq!(
            locks.stat(OVER_N),
            1,
            "B's preparing began while A's order section ran"
        );
        assert_eq!(locks.stat(QUIET_N), 1);
    }

    /// Three submitters in a few hundred rounds, with random phases: the gate is one at a time, the order lock is one at a time, the
    /// numbers are taken in the order of admission, the flights are registered in the order of the numbers, and the landing sees them
    /// in that order.
    #[test]
    fn many_submitters_keep_one_preparing_one_order_section_and_the_order_of_the_numbers() {
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
        }
        let rounds: u64 = std::env::var("VICTORY_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        let locks = Arc::new(Locks::new());
        let order = Arc::new(Mutex::new(0u64));
        let preparing = Arc::new(AtomicUsize::new(0));
        let sending = Arc::new(AtomicUsize::new(0));
        // The ticket of admission, taken inside the gate; the flights, registered inside the order section.
        let admitted = Arc::new(AtomicU64::new(0));
        let line = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
        let overlapped = Arc::new(AtomicU64::new(0));
        let (sender, landing) = std::sync::mpsc::channel::<u64>();
        let lander = std::thread::spawn(move || {
            let mut last = 0;
            let mut count = 0;
            while let Ok(number) = landing.recv() {
                assert!(
                    number > last,
                    "flights land in the order of the numbers: {number} after {last}"
                );
                last = number;
                count += 1;
            }
            count
        });
        let mut threads = Vec::new();
        for t in 0..3u64 {
            let (locks, order, preparing, sending, admitted, line, overlapped, sender) = (
                locks.clone(),
                order.clone(),
                preparing.clone(),
                sending.clone(),
                admitted.clone(),
                line.clone(),
                overlapped.clone(),
                sender.clone(),
            );
            threads.push(std::thread::spawn(move || {
                let mut random = Rng(0x9e37_79b9_7f4a_7c15 ^ (t + 1) * 0x1234_5678_9abc);
                for _ in 0..rounds {
                    let mode = random.next() % 4;
                    let mut hold = Hold::admit(&locks, &order, mode != 0);
                    // Inside the gate: one at a time. (The ticket is taken here.)
                    let ticket = admitted.fetch_add(1, Relaxed) + 1;
                    assert_eq!(preparing.fetch_add(1, Relaxed), 0, "two preparings at once");
                    if sending.load(Relaxed) > 0 {
                        overlapped.fetch_add(1, Relaxed);
                    }
                    for _ in 0..random.next() % 40 {
                        std::hint::spin_loop();
                    }
                    if mode == 2 {
                        // A wait for flights in the middle of the preparing: the order lock first.
                        let _ = hold.order();
                    }
                    preparing.fetch_sub(1, Relaxed);
                    hold.hand_over();
                    // Inside the order section: one at a time, in the order of admission.
                    assert_eq!(
                        sending.fetch_add(1, Relaxed),
                        0,
                        "two order sections at once"
                    );
                    *hold += 1;
                    let number = *hold;
                    assert_eq!(
                        number, ticket,
                        "the numbers are taken in the order of admission"
                    );
                    for _ in 0..random.next() % 60 {
                        std::hint::spin_loop();
                    }
                    line.lock().unwrap().push((number, ticket));
                    sender.send(number).unwrap();
                    sending.fetch_sub(1, Relaxed);
                }
            }));
        }
        drop(sender);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(lander.join().unwrap(), 3 * rounds);
        let line = line.lock().unwrap();
        assert!(
            line.windows(2).all(|w| w[0].0 + 1 == w[1].0),
            "the flights are registered in the order of the numbers"
        );
        assert_eq!(*order.lock().unwrap(), 3 * rounds);
        assert_eq!(locks.stat(W_N), 3 * rounds);
        assert_eq!(locks.stat(O_N), 3 * rounds);
        assert_eq!(locks.gate().queued(), 0);
    }

    /// The refresh model (title writers, the write journal's one asking, refreshes of a host copy) under two submitters whose
    /// locks are the split ones, 120 rounds: the preparings never overlap, the tails do not wait for the other's preparing, and
    /// when the writers stop one more submission finds every byte of the copy as the title has it.
    #[test]
    fn the_refresh_model_under_two_submitters_with_the_split_locks_ends_with_the_copy_up_to_date() {
        use super::super::refresh_tests::{PAGE, Random, memory, submission, title};
        use crate::shadow::Shadow;
        const LEN: usize = 16 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        let region = title(LEN, false);
        let data = memory(LEN);
        let copy = Shadow::unbacked(region as u64, data, LEN as u64, false);
        let locks = Arc::new(Locks::new());
        let order = Arc::new(Mutex::new(0u64));
        let stop = Arc::new(AtomicBool::new(false));
        let preparing = Arc::new(AtomicUsize::new(0));
        let sending = Arc::new(AtomicUsize::new(0));
        let beside = Arc::new(AtomicU64::new(0));
        let writers: Vec<_> = (0..2usize)
            .map(|t| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Relaxed) {
                        for _ in 0..3 {
                            value += 1;
                            let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                            // SAFETY: the title memory of the test, `LEN` long and never given back.
                            unsafe { ((region + at) as *mut u32).write_volatile(value) };
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                })
            })
            .collect();
        let submitters: Vec<_> = (0..2usize)
            .map(|t| {
                let (locks, order, preparing, sending, beside, copy) = (
                    locks.clone(),
                    order.clone(),
                    preparing.clone(),
                    sending.clone(),
                    beside.clone(),
                    copy.clone(),
                );
                std::thread::spawn(move || {
                    let mut random = Random(0x5555_4321_0000_0001 + t as u64 * 0x2222);
                    let mut last = 0;
                    for _ in 0..rounds {
                        let mut hold = Hold::admit(&locks, &order, true);
                        assert_eq!(preparing.fetch_add(1, Relaxed), 0, "two preparings at once");
                        if sending.load(Relaxed) > 0 {
                            beside.fetch_add(1, Relaxed);
                        }
                        let at = region + random.below(LEN / 2);
                        let len = 1 + random.below(LEN / 2);
                        submission(&[(copy.clone(), at, len)], 1 + random.below(3));
                        if random.below(4) == 0 {
                            // (A wait for flights: the tail of the other is over first.)
                            let _ = hold.order();
                        }
                        preparing.fetch_sub(1, Relaxed);
                        hold.hand_over();
                        assert_eq!(sending.fetch_add(1, Relaxed), 0, "two sends at once");
                        *hold += 1;
                        assert!(*hold > last, "the numbers rise");
                        last = *hold;
                        std::thread::sleep(std::time::Duration::from_micros(
                            50 * random.below(8) as u64,
                        ));
                        sending.fetch_sub(1, Relaxed);
                    }
                })
            })
            .collect();
        for t in submitters {
            t.join().unwrap();
        }
        stop.store(true, Relaxed);
        for t in writers {
            t.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), 2 * rounds as u64);
        // The writers are still: one more submission over the whole copy brings it up to date.
        submission(&[(copy.clone(), region, LEN)], 2);
        for i in 0..LEN {
            // SAFETY: the copy's memory and the title's, `LEN` long each.
            let (got, want) = unsafe {
                (
                    data.add(i).read_volatile(),
                    ((region + i) as *const u8).read_volatile(),
                )
            };
            assert_eq!(got, want, "the copy holds what the title has at byte {i}");
        }
        eprintln!(
            "the second submitter's preparing began beside the first's send {} times in {} rounds",
            beside.load(Relaxed),
            2 * rounds
        );
    }
}

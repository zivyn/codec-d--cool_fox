//! The second submitter prepares what the first leaves alone while it waits for the gate (`VICTORY_PIPE=split,early`, E2 step 1 of
//! PIPE1-LANE; off by default, read once: a process pair).
//!
//! With the split lock ([`submitlock`]) the preparing of a submission is under the gate from its ask to the end of its take, and the
//! journal's asking, the refreshes of the host copies and the steps are all in it: a second submitter (the compute lane, the present
//! thread's own list) waits at the gate with nothing to do for as long as the one before it prepares. Here that thread does, before
//! it takes its ticket, the part of its own preparing that **cannot meet** what the holder does: the asking and the refreshes in
//! front of its steps, for the spans of host copies that the holder's steps leave alone ([`front2::Held`], the rule of the second
//! thread of stage A) and that nothing in the air writes. When it has the gate it prepares as it always did, all of it: what was
//! done early is found brought up to date (`Shadow::nothing_new`), and the asking it makes then finds what the title wrote since.
//! So the early part is **advisory**: if it did nothing, or was refused, or panicked, the preparing under the gate is the same.
//!
//! ## The three prerequisites of PIPE3 (10.2), and what this step does about each
//!
//! 1. **Askings that stand together** (`VICTORY_ASK_TOKENS`). The early part asks with `watch::ask_standing` whatever that variable
//!    says: its asking stands beside the holder's (the old one, `ask_once`, or a token) and ends when the early part ends. Why
//!    that is enough (the journal is one, the numbers only grow):
//!    - a write the title makes sets the kernel's bit; one kernel call finds it and clears it, under `Asking::hold_all` (one asking
//!      at a time from the call to the notes), and the journal notes the page with that asking's number in the same hold of the
//!      journal as the number is taken. So **each write is found by exactly one asking** (`Standing::found`, the test
//!      `two_standing_askings_find_each_write_once`) and every refresh under any asking sees it as newer than the copy that was
//!      taken before;
//!    - a refresh answers from the journal for a range that an asking stands over. The union of the askings that stand is a
//!      question about **age**: a range answered from an asking made *before the submission came into the line* would miss the
//!      writes after it. The early part refreshes only spans of copies it asked about itself (`Shadow::asked_ahead`: the spans it
//!      refreshes lie in its own asking, made after its submission was in the line), and every other asking that stands is the
//!      holder's, which asks for what the holder refreshes and is answered for later than the holder's own entry: a refresh of
//!      the holder under the early part's asking is answered from an asking made after the holder was in the line (more, never
//!      less, is copied);
//!    - `Step::Run` ends **all** askings (`end_standing_all`): the early part's refreshes then ask the kernel themselves (slower,
//!      the same bytes), and a holder with a `Run` step is `unknown` in its [`front2::Held`]: nothing is given early beside it.
//! 2. **Ownership per copy** ([`Claims`]). A host copy has one owner at a time: the holder owns (until its take is done: the
//!    gate's hand-over) the copies its steps declare written by shaders or place on, the ranges it refreshes (by grain) and the
//!    title memory it writes ([`front2::Held`]); the early part owns the spans of its own lists that the holder leaves alone,
//!    **of a copy the holder does not name at all**, and that no flight in the air has a declared write in; nobody else refreshes
//!    the same copy at once: **one early part at a
//!    time**, and **a hold that takes the gate waits for an early part that is still at the copies** ([`Claims::enter`]), so an
//!    early part and a preparing under the gate never run at once. The holder publishes what its steps do after its planning (the
//!    planning's own list is among them); until then it stands for everything, and the early part waits for it (3 ms at most,
//!    then it is given up: the wait it would have made at the gate).
//! 3. **`shadow::SNAPS` per submission**: not needed here, because the early part makes no snapshot and declares nothing (a span
//!    of a copy a step declares is the holder's), and the gate still holds the one preparing that takes them. It is the first thing
//!    the next step (two preparings under the gate's successors at once) needs: see `tasks\pipe1-lane.md` section 11.
//!
//! ## What the early part does not touch (and why the holder's steps cannot meet it)
//!
//! It refreshes host copies (their CPU side, their ledgers, their stamps) and reads title memory. The holder's steps write title
//! memory (`Copy`, `Placed`: `wrote()` notes them with a number higher than any refresh that read before them, so the copy that
//! read old bytes is taken again) and declare copies; its take reads the marks of all copies. A span the early part refreshes is
//! a copy and a grain no step of the holder names, so what the holder's lists read of it is untouched, and the bytes it puts up
//! for the card are bytes the holder's lists do not read (queue order keeps them behind the flights in the air; the take of the
//! preparing under the gate finds fewer of them): the argument of `front2` and `whole`, with the gate's holder in place of the
//! first thread.
//!
//! ## What is measured ([`Claims::frame_line`], with the frame-rate line)
//!
//! Per frame: the early parts made, the milliseconds they worked and the milliseconds of it that ran **beside a holder** (the
//! hidden ms: the rest ran after the holder had left and is the wait the submitter would have made anyway), the spans seen, given
//! (refreshed), kept for the holder, kept for what is in the air, left for the gate (the copy is not asked ahead), the early
//! parts not made (no holder, another early part, the holder did not publish in time), the milliseconds waited for the holder
//! to publish, how many holds waited for an early part and for how long, and what the holder spent publishing.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar};
use std::time::{Duration, Instant};

/// Whether a waiting submitter prepares what the holder leaves alone (`VICTORY_PIPE=split,early`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        submitlock::names_have(std::env::var("VICTORY_PIPE").ok().as_deref(), "early")
    }) && submitlock::on()
        && !crate::picked::on()
}

/// A test's own answer for [`on`]: 0 as the variable says, 1 off, 2 on.
#[cfg(test)]
pub(super) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// How long the early part waits for the holder to say what its steps do (the planning is before it: a fraction of a ms).
const PUBLISH_WAIT: Duration = Duration::from_millis(3);

/// What the holders of the gate have said they do, and whether an early part is at the copies.
struct State {
    /// The holds that have the gate, by name, and what each said its steps do (`None`: not yet, which stands for everything).
    holders: Vec<(u64, Option<Arc<front2::Held>>)>,
    /// An early part is refreshing.
    early: bool,
}

/// The claims of the gate's holders and the one early part, with the counters of the step.
pub(super) struct Claims {
    state: Mutex<State>,
    changed: Condvar,
    stats: [AtomicU64; STATS],
    /// When the last holder left (nanoseconds since [`submitlock::epoch`]).
    last_leave: AtomicU64,
}

const STATS: usize = 17;
/// Early parts made; microseconds they worked; microseconds of it beside a holder.
const MADE: usize = 0;
const WORKED: usize = 1;
const HIDDEN: usize = 2;
/// Spans seen, given, kept for the holder, kept for what is in the air, left for the gate (the copy is not asked ahead); bytes
/// of range given.
const SEEN: usize = 3;
const GIVEN: usize = 4;
const HELD_BACK: usize = 5;
const FLYING: usize = 6;
const NOT_ASKED: usize = 7;
const BYTES: usize = 8;
/// Early parts not made: no holder by then, another early part at the copies, the holder did not publish in time, nothing to do.
const NO_HOLDER: usize = 9;
const BUSY: usize = 10;
const LATE: usize = 11;
const NOTHING: usize = 12;
/// Microseconds waited for the holder to publish; holds that waited for an early part and the microseconds.
const PUBLISH_US: usize = 13;
const ENTER_WAITS: usize = 14;
const ENTER_US: usize = 15;
/// Microseconds the holders spent saying what their steps do.
const SAID_US: usize = 16;

impl Claims {
    pub(super) const fn new() -> Claims {
        Claims {
            state: Mutex::new(State {
                holders: Vec::new(),
                early: false,
            }),
            changed: Condvar::new(),
            stats: [const { AtomicU64::new(0) }; STATS],
            last_leave: AtomicU64::new(0),
        }
    }

    fn count(&self, i: usize, v: u64) {
        self.stats[i].fetch_add(v, Relaxed);
    }

    /// One counter, for the tests.
    #[cfg(test)]
    pub(super) fn stat(&self, i: usize) -> u64 {
        self.stats[i].load(Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A hold has the gate: it stands for everything until it says what its steps do ([`Claims::publish`]). It waits first for an
    /// early part that is at the copies, so that the two never run at once.
    pub(super) fn enter(&self, token: u64) {
        let mut state = self.lock();
        if state.early {
            let began = Instant::now();
            while state.early {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            self.count(ENTER_WAITS, 1);
            self.count(ENTER_US, began.elapsed().as_micros() as u64);
        }
        state.holders.push((token, None));
    }

    /// The hold `token` says what its steps do to host copies and title memory.
    pub(super) fn publish(&self, token: u64, held: front2::Held) {
        let mut state = self.lock();
        if let Some(holder) = state.holders.iter_mut().find(|h| h.0 == token) {
            holder.1 = Some(Arc::new(held));
        }
        drop(state);
        self.changed.notify_all();
    }

    /// The hold `token` is done with the copies (its take is over, or it ends): what it named is free.
    pub(super) fn leave(&self, token: u64) {
        let mut state = self.lock();
        let before = state.holders.len();
        state.holders.retain(|h| h.0 != token);
        let left = state.holders.len() != before;
        drop(state);
        if left {
            self.last_leave
                .store(submitlock::ns(Instant::now()), Relaxed);
            self.changed.notify_all();
        }
    }

    /// The early part may begin: there is a holder, every holder has said what its steps do (waiting for that, up to
    /// [`PUBLISH_WAIT`]), and no other early part is at the copies. What the holders do, merged, and how long it waited.
    fn begin(&self) -> Result<(Early<'_>, front2::Held, Duration), usize> {
        self.begin_within(PUBLISH_WAIT)
    }

    /// [`Claims::begin`], waiting up to `limit` for the holders to say what their steps do.
    fn begin_within(&self, limit: Duration) -> Result<(Early<'_>, front2::Held, Duration), usize> {
        let began = Instant::now();
        let mut state = self.lock();
        loop {
            if state.early {
                return Err(BUSY);
            }
            if state.holders.is_empty() {
                return Err(NO_HOLDER);
            }
            if state.holders.iter().all(|h| h.1.is_some()) {
                break;
            }
            let Some(left) = limit.checked_sub(began.elapsed()) else {
                self.count(PUBLISH_US, began.elapsed().as_micros() as u64);
                return Err(LATE);
            };
            state = self
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        state.early = true;
        let held = state
            .holders
            .iter()
            .filter_map(|h| h.1.as_ref())
            .fold(front2::Held::default(), |all, h| all.merged((**h).clone()));
        drop(state);
        let waited = began.elapsed();
        self.count(PUBLISH_US, waited.as_micros() as u64);
        Ok((Early { claims: self }, held, waited))
    }

    /// Time the holders spent saying what their steps do.
    pub(super) fn said(&self, us: u64) {
        self.count(SAID_US, us);
    }

    /// For the frame-rate line.
    pub(super) fn frame_line(&self, frames: f64) {
        let s: Vec<f64> = self
            .stats
            .iter()
            .map(|s| s.swap(0, Relaxed) as f64)
            .collect();
        if !on() && s.iter().all(|&n| n == 0.0) {
            return;
        }
        let ms = |i: usize| s[i] / 1000.0 / frames;
        tracing::info!(
            "the early preparing of the submitter that waits for the gate per frame (VICTORY_PIPE=split,early is {}): {:.2} made, {:.2} ms \
             worked, {:.2} ms of it beside a holder of the gate (the wait hidden); spans: {:.1} seen, {:.1} refreshed ({:.2} MB of range), \
             {:.1} kept for what the holder's steps do, {:.1} for what is in the air, {:.1} left for the gate (not asked ahead); not made: \
             {:.2} no holder by then, {:.2} another early part at the copies, {:.2} the holder did not say what its steps do in time, \
             {:.2} nothing to do; waited {:.2} ms for the holder to say it; {:.2} holds waited {:.2} ms for an early part to end; the holders \
             spent {:.2} ms saying what their steps do",
            if on() { "on" } else { "off" },
            s[MADE] / frames,
            ms(WORKED),
            ms(HIDDEN),
            s[SEEN] / frames,
            s[GIVEN] / frames,
            s[BYTES] / (1 << 20) as f64 / frames,
            s[HELD_BACK] / frames,
            s[FLYING] / frames,
            s[NOT_ASKED] / frames,
            s[NO_HOLDER] / frames,
            s[BUSY] / frames,
            s[LATE] / frames,
            s[NOTHING] / frames,
            ms(PUBLISH_US),
            s[ENTER_WAITS] / frames,
            ms(ENTER_US),
            ms(SAID_US),
        );
    }
}

/// An early part is at the copies until this is dropped.
struct Early<'a> {
    claims: &'a Claims,
}

impl Drop for Early<'_> {
    fn drop(&mut self) {
        self.claims.lock().early = false;
        self.claims.changed.notify_all();
    }
}

/// What the holder of the gate will do to host copies and title memory with `lists` (its own and the planning's), for the
/// submitters that wait. The time it takes is counted.
pub(super) fn said(claims: &Claims, lists: &[&HostList]) -> front2::Held {
    let began = Instant::now();
    let held = front2::Held::of(lists);
    claims.said(began.elapsed().as_micros() as u64);
    held
}

/// Before the gate, on the thread that waits for it: the refreshes in front of the steps of `runs` (the lists of the submission)
/// that the holders leave alone ([`early_spans`]).
pub(super) fn early(claims: &Claims, runs: &[&HostList]) {
    if runs.is_empty() {
        return;
    }
    let lists: Vec<usize> = runs
        .iter()
        .map(|&run| std::ptr::from_ref::<HostList>(run) as usize)
        .collect();
    // SAFETY: the lists are the caller's `runs`, which stay where they are, and nothing takes or changes their steps while this
    // thread looks at them (it is the thread that prepares them).
    let spans = unsafe { prefetch::spans_of(&lists, &[]) };
    early_spans(claims, spans);
}

/// The spans of the submission's lists, refreshed if the holders leave them alone: what was given to the refresh. The spans are
/// asked about and refreshed as the early offer's are (`prefetch::run`: a standing asking beside the holder's, a prune by what the
/// copies know, `Batch::update`, which leaves alone what flights declare written), and the asking is over when it returns.
pub(super) fn early_spans(claims: &Claims, spans: prefetch::Spans) -> usize {
    if spans.is_empty() {
        claims.count(NOTHING, 1);
        return 0;
    }
    let (early, held, _waited) = match claims.begin() {
        Ok(began) => began,
        Err(why) => {
            claims.count(why, 1);
            return 0;
        }
    };
    let _span = crate::timeline::span(
        "the early preparing: the refreshes the holder of the gate leaves alone",
    );
    let started = Instant::now();
    let air = line().written.clone();
    let seen = spans.len();
    let (free, mut held_back, flying) = front2::free(spans, &held, &air);
    // A copy has one refresher at a time: not a copy the holder's steps name at all, whatever the grain (`Held::leaves` alone
    // would let two threads refresh different grains of one copy, which stage A's second thread does; here the rule is the
    // stricter one the gate's holder is owed).
    let before = free.len();
    let free: prefetch::Spans = free
        .into_iter()
        .filter(|(shadow, ..)| !held.names(std::sync::Arc::as_ptr(shadow) as usize))
        .collect();
    held_back += before - free.len();
    // (A copy that is not asked ahead is looked at by its own `writes`, which an asking of the holder's may answer from before
    // this submission was in the line: it is left for the gate.)
    let before = free.len();
    let free: prefetch::Spans = free
        .into_iter()
        .filter(|(shadow, ..)| shadow.asked_ahead())
        .collect();
    claims.count(SEEN, seen as u64);
    claims.count(HELD_BACK, held_back as u64);
    claims.count(FLYING, flying as u64);
    claims.count(NOT_ASKED, (before - free.len()) as u64);
    let given = free.len();
    if given > 0 {
        claims.count(GIVEN, given as u64);
        claims.count(BYTES, free.iter().map(|s| (s.2 - s.1) as u64).sum());
        // (A refresh that panicked leaves the copies as they were or newer: the preparing under the gate does all of it.)
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prefetch::run(free))).is_err() {
            tracing::warn!(
                "the early preparing panicked: the preparing under the gate does its refreshes"
            );
        }
    }
    let ended = Instant::now();
    drop(early);
    // The time beside a holder: until the last one left, if one did while this ran.
    let (from, to) = (submitlock::ns(started), submitlock::ns(ended));
    let left = claims.last_leave.load(Relaxed);
    let beside = if left > from {
        left.min(to) - from
    } else {
        to - from
    };
    claims.count(MADE, 1);
    claims.count(WORKED, (to - from) / 1000);
    claims.count(HIDDEN, beside / 1000);
    given
}

#[cfg(test)]
mod tests {
    use super::super::refresh_tests::{ONE, PAGE, Random, memory, submission_with, title};
    use super::*;
    use crate::shadow::Shadow;
    use std::sync::atomic::AtomicBool;

    /// What a holder whose steps refresh `[at, at + len)` of `copy` says.
    fn refreshing(copy: &Arc<Shadow>, at: usize, len: usize) -> front2::Held {
        let steps = [Step::Refresh(copy.clone(), at, len)];
        let mut held = front2::Held::default();
        held.note(steps.iter());
        held.finish()
    }

    /// `n` bytes of memory from `at` of `base`.
    fn bytes(base: usize, at: usize, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n];
        // SAFETY: the test's copies and title memory, `LEN` long, never given back; only refreshes write the copies, and the
        // callers read between them or while the refreshes that may write these bytes are not allowed to (a read that met one is
        // what the test is there to find).
        unsafe { std::ptr::copy_nonoverlapping((base + at) as *const u8, out.as_mut_ptr(), n) };
        out
    }

    fn fill(at: usize, n: usize, value: u8) {
        for i in 0..n {
            // SAFETY: the title memory of the test, `n` long and never given back.
            unsafe { ((at + i) as *mut u8).write_volatile(value) };
        }
    }

    #[test]
    fn the_switch_is_a_name_in_the_list() {
        assert!(submitlock::names_have(Some("split,early"), "early"));
        assert!(!submitlock::names_have(Some("split"), "early"));
    }

    #[test]
    fn there_is_nothing_to_do_before_a_holder_says_what_it_does_and_after_it_left() {
        let claims = Arc::new(Claims::new());
        assert_eq!(
            claims.begin().err(),
            Some(NO_HOLDER),
            "no holder, no early part"
        );
        claims.enter(1);
        // (The holder is silent: the early part gives up after its limit.)
        assert_eq!(
            claims.begin_within(Duration::from_millis(2)).err(),
            Some(LATE)
        );
        let waiter = {
            let claims = claims.clone();
            std::thread::spawn(move || {
                claims
                    .begin_within(Duration::from_secs(20))
                    .map(|(_, held, _)| held)
                    .is_ok()
            })
        };
        std::thread::sleep(Duration::from_millis(5));
        claims.publish(1, front2::Held::default());
        assert!(
            waiter.join().unwrap(),
            "an early part that waits for the holder begins when it has spoken"
        );
        claims.leave(1);
        assert_eq!(
            claims.begin().err(),
            Some(NO_HOLDER),
            "a holder that left owns nothing"
        );
    }

    #[test]
    fn one_early_part_at_a_time_and_a_hold_waits_for_it() {
        let claims = Arc::new(Claims::new());
        claims.enter(1);
        claims.publish(1, front2::Held::default());
        let first = claims.begin().ok().expect("the first early part begins");
        assert_eq!(
            claims.begin().err(),
            Some(BUSY),
            "a second early part does not"
        );
        let entered = Arc::new(AtomicBool::new(false));
        let next = {
            let (claims, entered) = (claims.clone(), entered.clone());
            std::thread::spawn(move || {
                claims.enter(2);
                entered.store(true, Relaxed);
                claims.leave(2);
            })
        };
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            !entered.load(Relaxed),
            "a hold that takes the gate waits for the early part at the copies"
        );
        drop(first);
        next.join().unwrap();
        assert!(entered.load(Relaxed));
        assert_eq!(claims.stat(ENTER_WAITS), 1);
        claims.leave(1);
    }

    #[test]
    fn the_early_part_leaves_what_the_holder_names_and_what_is_in_the_air() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        const LEN: usize = 8 * PAGE;
        let region = title(LEN, false);
        fill(region, LEN, 0x5A);
        let (named, other, flown) = (
            memory(LEN) as usize,
            memory(LEN) as usize,
            memory(LEN) as usize,
        );
        let named_copy = Shadow::unbacked(region as u64, named as *mut u8, LEN as u64, true);
        let other_copy = Shadow::unbacked(region as u64, other as *mut u8, LEN as u64, true);
        let flown_copy = Shadow::unbacked(region as u64, flown as *mut u8, LEN as u64, true);
        let claims = Claims::new();
        claims.enter(1);
        claims.publish(1, refreshing(&named_copy, region + PAGE, 2 * PAGE));
        // A flight in the air declared a range of this copy written by shaders.
        flown_copy.writing(region + 4 * PAGE, PAGE);
        let spans = vec![
            // The holder refreshes the same grains of the same copy.
            (named_copy.clone(), region + 2 * PAGE, region + 3 * PAGE),
            // The same copy, a grain the holder does not name (a copy is one refresher's at a time).
            (named_copy.clone(), region + 5 * PAGE, region + 6 * PAGE),
            // Another copy of the same memory.
            (other_copy.clone(), region + PAGE, region + 3 * PAGE),
            // The range the flight declared.
            (flown_copy.clone(), region + 4 * PAGE, region + 5 * PAGE),
        ];
        let given = early_spans(&claims, spans);
        assert_eq!(
            given, 1,
            "a copy the holder names (any grain of it) and a range declared written are left, the other copy is refreshed"
        );
        assert_eq!(claims.stat(HELD_BACK), 2);
        assert_eq!(claims.stat(FLYING), 1);
        assert!(
            bytes(named, 2 * PAGE, PAGE).iter().all(|&b| b == 0),
            "the grain the holder names was not touched"
        );
        assert!(
            bytes(named, 5 * PAGE, PAGE).iter().all(|&b| b == 0),
            "nor was another grain of the copy it names"
        );
        assert!(
            bytes(other, PAGE, 2 * PAGE).iter().all(|&b| b == 0x5A),
            "the other copy was refreshed"
        );
        assert!(
            bytes(flown, 4 * PAGE, PAGE).iter().all(|&b| b == 0),
            "the range in the air waits for its landing"
        );
        claims.leave(1);
    }

    /// The journal's attribution under askings that stand together: a write the title makes is found by one asking, the one that
    /// asks after it, and carries that asking's number.
    #[test]
    fn two_standing_askings_find_each_write_once() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        const LEN: usize = 8 * PAGE;
        let region = title(LEN, false);
        let touch = |page: usize| fill(region + page * PAGE + 8, 4, 1);
        let all = [(region, region + LEN)];
        touch(1);
        touch(3);
        let first = crate::watch::ask_standing(&all, None);
        assert_eq!(
            first.found(),
            2,
            "the pages written before the asking are found by it"
        );
        touch(3);
        touch(5);
        let second = crate::watch::ask_standing(&all, None);
        assert_eq!(
            second.found(),
            2,
            "page 3 again and page 5: what was written since, once"
        );
        assert!(second.number() > first.number());
        let written = |page: usize| crate::watch::journal_written(region / PAGE + page);
        assert!(
            written(1) > 0 && written(1) <= first.number(),
            "page 1 carries the first asking's number"
        );
        assert!(
            written(3) > first.number() && written(3) <= second.number(),
            "page 3 was found written again by the second"
        );
        assert!(written(5) > first.number() && written(5) <= second.number());
        crate::watch::end_standing(first);
        let third = crate::watch::ask_standing(&all, None);
        assert_eq!(third.found(), 0, "nothing was written since");
        crate::watch::end_standing(second);
        crate::watch::end_standing(third);
        // Two askers at once over the same pages: each page is found by one of them.
        for page in 0..8 {
            touch(page);
        }
        let askers: Vec<_> = (0..2)
            .map(|_| {
                std::thread::spawn(move || {
                    crate::watch::ask_standing(&[(region, region + LEN)], None)
                })
            })
            .collect();
        let found: Vec<_> = askers.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(
            found.iter().map(|s| s.found()).sum::<usize>(),
            8,
            "every page written is found by exactly one of the two"
        );
        for standing in found {
            crate::watch::end_standing(standing);
        }
    }

    /// Two submitters on the split lock with their early parts, title writers, 120 rounds (`VICTORY_TEST_ROUNDS`): what a holder
    /// names is not refreshed by another thread while it holds (a snapshot of the grains it refreshed is the same after its
    /// steps), no write is lost (every copy holds what the title has when the writers stop and one more submission has asked),
    /// and the numbers rise in the order of admission.
    #[test]
    fn two_submitters_with_early_parts_never_meet_at_a_copy_and_lose_no_write() {
        const LEN: usize = 16 * PAGE;
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        let region = title(LEN, false);
        let (a_data, b_data) = (memory(LEN) as usize, memory(LEN) as usize);
        let a = Shadow::unbacked(region as u64, a_data as *mut u8, LEN as u64, true);
        let b = Shadow::unbacked(region as u64, b_data as *mut u8, LEN as u64, true);
        let locks = Arc::new(submitlock::Locks::new());
        let order = Arc::new(Mutex::new(0u64));
        let stop = Arc::new(AtomicBool::new(false));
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
                        std::thread::sleep(Duration::from_micros(20));
                    }
                })
            })
            .collect();
        let submitters: Vec<_> = (0..2usize)
            .map(|t| {
                let (locks, order, a, b) = (locks.clone(), order.clone(), a.clone(), b.clone());
                std::thread::spawn(move || {
                    let mut random = Random(0x5555_4321_0000_0001 + t as u64 * 0x2222);
                    let mut last = 0;
                    for _ in 0..rounds {
                        // What this submission refreshes: a range of each copy.
                        let ra = (region + random.below(LEN / 2), 1 + random.below(LEN / 2));
                        let rb = (region + random.below(LEN / 2), 1 + random.below(LEN / 2));
                        // (One copy or both: the other submitter's early part has something to do beside a holder that names one.)
                        let which = random.below(3);
                        let (has_a, has_b) = (which != 1, which != 0);
                        let mut spans: prefetch::Spans = Vec::new();
                        let mut ranges: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
                        let mut steps: Vec<Step> = Vec::new();
                        if has_a {
                            spans.push((a.clone(), ra.0, ra.0 + ra.1));
                            ranges.push((a.clone(), ra.0, ra.1));
                            steps.push(Step::Refresh(a.clone(), ra.0, ra.1));
                        }
                        if has_b {
                            spans.push((b.clone(), rb.0, rb.0 + rb.1));
                            ranges.push((b.clone(), rb.0, rb.1));
                            steps.push(Step::Refresh(b.clone(), rb.0, rb.1));
                        }
                        let before = || {
                            early_spans(&locks.claims, spans.clone());
                        };
                        let mut hold = submitlock::Hold::admit_with(
                            &locks,
                            &order,
                            true,
                            Some(&before as &dyn Fn()),
                        );
                        let mut held = front2::Held::default();
                        held.note(steps.iter());
                        hold.publish(held.finish());
                        submission_with(&ranges, 1 + random.below(3), || {
                            // The holder's steps: the grains it named hold what its refreshes left until it hands the gate over.
                            let (snap_a, snap_b) = (bytes(a_data, 0, LEN), bytes(b_data, 0, LEN));
                            for _ in 0..1 + random.below(3) {
                                // A title buffer copy: title memory written, and told to the journal.
                                let (base, len) = if has_a { ra } else { rb };
                                let at = base + random.below(len);
                                // SAFETY: the title memory of the test, `LEN` long and never given back.
                                unsafe { (at as *mut u8).write_volatile(0xEE) };
                                crate::watch::wrote(at, 1);
                            }
                            std::thread::sleep(Duration::from_micros(30 * random.below(10) as u64));
                            // (Every byte of a copy it names, not only the grains it refreshed: the copy is its own.)
                            if has_a {
                                assert!(
                                    bytes(a_data, 0, LEN) == snap_a,
                                    "a copy the holder names was refreshed by another thread"
                                );
                            }
                            if has_b {
                                assert!(
                                    bytes(b_data, 0, LEN) == snap_b,
                                    "a copy the holder names was refreshed by another thread"
                                );
                            }
                        });
                        hold.hand_over();
                        *hold += 1;
                        assert!(*hold > last, "the numbers rise");
                        last = *hold;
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
        assert_eq!(locks.gate().queued(), 0);
        // The writers are still: one more submission over each whole copy brings it up to date.
        submission_with(
            &[(a.clone(), region, LEN), (b.clone(), region, LEN)],
            2,
            || {},
        );
        for (name, data) in [("a", a_data), ("b", b_data)] {
            let (got, want) = (bytes(data, 0, LEN), bytes(region, 0, LEN));
            if let Some(i) = (0..LEN).find(|&i| got[i] != want[i]) {
                panic!("copy {name} does not hold what the title has at byte {i}");
            }
        }
        let stat = |i: usize| locks.claims.stat(i);
        let attempts = stat(MADE) + stat(NO_HOLDER) + stat(BUSY) + stat(LATE) + stat(NOTHING);
        assert!(attempts > 0, "the submitters never met at the gate");
        eprintln!(
            "early parts: {} made, {} us worked, {} us beside a holder, {} spans seen, {} refreshed, {} kept for the holder; not made: {} no holder, {} busy, {} late; {} holds waited for one",
            stat(MADE),
            stat(WORKED),
            stat(HIDDEN),
            stat(SEEN),
            stat(GIVEN),
            stat(HELD_BACK),
            stat(NO_HOLDER),
            stat(BUSY),
            stat(LATE),
            stat(ENTER_WAITS)
        );
    }
}

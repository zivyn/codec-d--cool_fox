//! A fence signal does not wait for the flights of other queues that were sent after its own queue's work
//! (`VICTORY_SIG_EARLY`; off by default, live in the A/B; `=2` only counts what `=1` would do).
//!
//! What the title may see once it reads the value of a fence that queue Q signalled: everything Q did before the signal,
//! in Q's order (its submissions, the waits it passed, its bottom-of-pipe writes), and, because Q passed its waits before
//! the signal, whatever those waits were met by. D3D12 says no more than that, and the title does not rely on more: the
//! queues run in parallel on the console and it orders them with fences and values.
//!
//! The line of flights ([`Line`]) is one line for all queues, in the order the lane sent them, and a signal went at its
//! end: it was told after every flight sent before the signal was handed to us, whatever queue they were of, in the
//! one landing thread's order. A signal is handed to us a lane step after its queue's last submission, and the lane does
//! other queues' entries between: in the cutscene that is the time a title thread spins on the fence (TITLEWAIT1).
//!
//! **The rule.** For each queue the host keeps a *mark*: how many items had ever entered the line when the queue's lane
//! entry last finished (a submission, a joined run, a wait, a present: [`mark`]). The items before the mark are all the queue
//! could depend on: its own flights and writes, and everything that was in the line when it passed a wait (a wait is met
//! only by a flight or a signal that is already in the line, or by memory the landing wrote, or by the title's CPU). A signal
//! of queue Q goes in the line right behind the items of its mark, in front of the items that came after, or, if everything
//! behind its mark has been landed and told already, is set at once. Two guards:
//!
//! - a signal never goes before an earlier signal of the same fence (`fence::set` stores its value, it does not take the
//!   larger), and is not set at once while a signal of the same fence is in the line or in the landing under way;
//! - the whole batch the landing thread has in hand counts as not landed until it is told ([`State::landed`]).
//!
//! What the landing does is unchanged: the flights land one thread, whole, in the order they were sent, and a flight is
//! never landed after one that was sent later; only the place of one signal among the items that are not its queue's
//! changes. Items that passed it are told after it, as every item behind a signal is.
//!
//! Counted every 5 s with the fence lines (`the signals that did not wait for other queues`): signals seen, the ones that
//! kept their place and why, the ones set at once, the ones moved (and the items and flights they passed), and the time
//! that the old order would have kept them (a lower bound: from the early set to the end of the landing of the last item
//! that passed it).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;

/// `VICTORY_SIG_EARLY` as a text says: `1` on, `2` counts only (the signal goes where it always went), else off.
fn of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Tests: the mode a test asked for (255: none, the variable decides).
#[cfg(test)]
static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);

/// The switch now (live in the A/B): 0 off, 1 on, 2 counts what 1 would do.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    {
        let forced = FORCE.load(Relaxed);
        if forced != 255 {
            return forced;
        }
    }
    let asked = crate::ab::live_value!("VICTORY_SIG_EARLY", u8, of);
    if asked != 0 && refused() {
        return 0;
    }
    asked
}

/// Whether the line of flights is not the card's order: the title's compute queue runs on a card queue of its own
/// (`VICTORY_ASYNC_COMPUTE=2`) or has a lane thread of its own (`VICTORY_COMPUTE_LANE`). The rule is not argued for those
/// (review82 S3d): the switch reads as off there.
fn refused() -> bool {
    static REFUSED: OnceLock<bool> = OnceLock::new();
    *REFUSED.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        let lane = matches!(var("VICTORY_COMPUTE_LANE").as_deref().map(str::trim), Some("1" | "2"));
        let async_two = var("VICTORY_ASYNC_COMPUTE").is_some_and(|v| v.trim() == "2")
            || crate::ab::value_b("VICTORY_ASYNC_COMPUTE").is_some_and(|v| v.trim() == "2");
        if lane || async_two {
            tracing::warn!("VICTORY_SIG_EARLY is not used with VICTORY_COMPUTE_LANE or VICTORY_ASYNC_COMPUTE=2: signals keep their place");
        }
        lane || async_two
    })
}

/// A mark that says "not known" (a queue that passed a wait nothing met).
const TAINT: u64 = u64::MAX;

/// What the line keeps for the rule (inside [`Line`], under its lock).
pub(super) struct State {
    /// Items that have left the front of the line, ever (taken to be landed, or settled): an item's number is this plus
    /// its place in the line.
    pub(super) taken: u64,
    /// The items of the landing under way (taken, not told yet) and the fences of the signals among them.
    hand: u64,
    hand_fences: Vec<usize>,
    /// Per queue (its address): the number of items that had entered the line when it last finished an entry.
    marks: Vec<(usize, u64)>,
}

/// Where a signal goes, and why when it is the old place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// The end of the line, as ever.
    End(Why),
    /// Set at once: everything its queue stands behind has landed and been told.
    Now,
    /// In the line at this place, in front of the items of other queues that came after the queue's own.
    At(usize),
}

/// Why a signal stays at the end of the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// Nothing in the line is behind its queue's work (the common case: the signal is right behind it).
    Nothing,
    /// The queue has no mark (the switch was just turned on, or nothing of the queue has been done since).
    NoMark,
    /// Flights are not landed by the relay thread (the settle path): the order of the line is all there is.
    NoRelay,
}

impl State {
    pub(super) const fn new() -> State {
        State {
            taken: 0,
            hand: 0,
            hand_fences: Vec::new(),
            marks: Vec::new(),
        }
    }

    /// The landing thread took `items` out of the front of the line.
    pub(super) fn drained(&mut self, items: &[Late]) {
        self.taken += items.len() as u64;
        self.hand = items.len() as u64;
        self.hand_fences.clear();
        self.hand_fences
            .extend(items.iter().filter_map(|l| match l {
                Late::Signal(f, ..) => Some(*f),
                _ => None,
            }));
    }

    /// The landing under way is over: its items are landed and told.
    pub(super) fn landed(&mut self) {
        self.hand = 0;
        self.hand_fences.clear();
    }

    /// Something took the whole line off (the settle that does not go through the landing thread).
    pub(super) fn settled(&mut self, items: usize) {
        self.taken += items as u64;
        self.hand = 0;
        self.hand_fences.clear();
    }

    /// The queue finished an entry with `tail` items entered in all (also ends a [`State::taint`]).
    pub(super) fn mark(&mut self, queue: usize, tail: u64) {
        match self.marks.iter_mut().find(|m| m.0 == queue) {
            Some(m) => m.1 = tail,
            None => self.marks.push((queue, tail)),
        }
    }

    /// The queue's own signal went in the line with `tail` items entered: its mark follows, unless it is tainted.
    pub(super) fn mark_signal(&mut self, queue: usize, tail: u64) {
        match self.marks.iter_mut().find(|m| m.0 == queue) {
            Some(m) if m.1 == TAINT => {}
            Some(m) => m.1 = tail,
            None => self.marks.push((queue, tail)),
        }
    }

    /// The queue passed a wait that nothing met (forced at a present): what it stands behind is not known, and its signals
    /// keep the end of the line until it finishes an entry that was not forced.
    pub(super) fn taint(&mut self, queue: usize) {
        match self.marks.iter_mut().find(|m| m.0 == queue) {
            Some(m) => m.1 = TAINT,
            None => self.marks.push((queue, TAINT)),
        }
    }

    /// The queue is released: nothing of its marks is kept for another at the same address.
    pub(super) fn release(&mut self, queue: usize) {
        self.marks.retain(|m| m.0 != queue);
    }

    /// Where a signal of `queue` on `fence` goes, given the line `items`. `relay`: the landing thread lands the flights.
    pub(super) fn place(&self, items: &[Late], queue: usize, fence: usize, relay: bool) -> Place {
        if !relay {
            return Place::End(Why::NoRelay);
        }
        let tail = self.taken + items.len() as u64;
        let Some(need) = self
            .marks
            .iter()
            .find(|m| m.0 == queue && m.1 != TAINT)
            .map(|m| m.1.min(tail))
        else {
            return Place::End(Why::NoMark);
        };
        let landed = self.taken - self.hand;
        // The place right behind what the queue stands behind, and right behind the last signal of this fence.
        let behind_work = need.saturating_sub(self.taken) as usize;
        let behind_fence = items
            .iter()
            .rposition(|l| matches!(l, Late::Signal(f, ..) if *f == fence))
            .map_or(0, |i| i + 1);
        if need <= landed && behind_fence == 0 && !self.hand_fences.contains(&fence) {
            return Place::Now;
        }
        let at = behind_work.max(behind_fence);
        if at >= items.len() {
            return Place::End(Why::Nothing);
        }
        Place::At(at)
    }

    /// A signal was put in the line at place `at` of `queue`: the marks that counted items behind it count it too.
    pub(super) fn inserted(&mut self, queue: usize, at: usize) {
        let number = self.taken + at as u64;
        for m in &mut self.marks {
            if m.1 != TAINT && m.1 > number {
                m.1 += 1;
            }
        }
        self.mark(queue, number + 1);
    }
}

// What was counted since the last line.
const ASKED: usize = 0;
const KEPT_NOTHING: usize = 1;
const KEPT_NO_MARK: usize = 2;
const KEPT_NO_RELAY: usize = 3;
const NOW: usize = 4;
const NOW_BUSY: usize = 5;
const MOVED: usize = 6;
const PASSED: usize = 7;
const PASSED_FLIGHTS: usize = 8;
const FENCE_HELD: usize = 9;
const SAVED_N: usize = 10;
const SAVED_US: usize = 11;
const GHOST_LOST: usize = 12;
const STATS_N: usize = 13;

static STATS: [AtomicU64; STATS_N] = [const { AtomicU64::new(0) }; STATS_N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Signals set early, or moved, not yet answered for by the end of the landing of what stood before them in the old
/// order: that item number (the line's end when they were placed) and when they were set (µs).
static GHOSTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
const GHOSTS_MOST: usize = 512;

fn ghost(until: u64, at: u64) {
    let mut all = GHOSTS.lock().unwrap_or_else(|e| e.into_inner());
    if all.len() >= GHOSTS_MOST {
        add(GHOST_LOST, 1);
    } else {
        all.push((until, at));
    }
}

/// A moved signal was told by the landing thread, which now is at `now` µs.
pub(super) fn told(until: u64, now: u64) {
    if until != 0 {
        ghost(until, now);
    }
}

/// The landing of items up to number `taken` is over (`now`, µs): the signals the old order would have kept behind them
/// were set that much before.
pub(super) fn resolve(taken: u64, now: u64) {
    let mut all = GHOSTS.lock().unwrap_or_else(|e| e.into_inner());
    if all.is_empty() {
        return;
    }
    let (n, us) = answered(&mut all, taken, now);
    drop(all);
    if n > 0 {
        add(SAVED_N, n);
        add(SAVED_US, us);
    }
}

/// The ghosts of `all` that the landing of items up to number `taken` answers (taken out): how many, and the µs from each
/// early set to `now`.
fn answered(all: &mut Vec<(u64, u64)>, taken: u64, now: u64) -> (u64, u64) {
    let (mut n, mut us) = (0u64, 0u64);
    all.retain(|&(until, at)| {
        if until <= taken {
            n += 1;
            us += now.saturating_sub(at);
            false
        } else {
            true
        }
    });
    (n, us)
}

/// The queue `queue` finished an entry of the lane (a submission, joined parts, a wait, a present): what is in the line
/// now is all it can depend on. Kept whatever the switch says (a mark that is never older than the queue's last entry is
/// what the rule stands on, and the switch may flip at any instant): one lock of the line an entry. `forced`: the entry was
/// a wait nothing met, passed at a present: the queue's mark is not known until it finishes an entry that was not.
pub(crate) fn mark(queue: usize, forced: bool) {
    let mut line = line();
    if forced {
        line.sig.taint(queue);
    } else {
        let tail = line.sig.taken + line.line.len() as u64;
        line.sig.mark(queue, tail);
    }
}

/// The queue was released: its mark goes.
pub(crate) fn release(queue: usize) {
    line().sig.release(queue);
}

/// A fence signal of queue `queue` ([`late`]): at the end of the line of flights, as [`late_signal`], or, with
/// `VICTORY_SIG_EARLY=1`, in front of the flights of other queues that came after its queue's work, or at once (set here,
/// under the line's lock, so that no other signal of the fence is told between the check and the set). Whether it was
/// taken care of; if not the caller sets the fence now.
pub(crate) fn signal(queue: usize, fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut guard = line();
    // (Read under the lock: a flip of the switch between a read and the lock cannot leave a mark older than it should be,
    // the marks are kept in every mode.)
    let went = put(&mut guard, queue, fence, value, mode(), relay());
    drop(guard);
    if went {
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
    }
    went
}

/// [`signal`] on `line` (the lock held). Whether the signal is in it now.
pub(super) fn put(
    line: &mut Line,
    queue: usize,
    fence: usize,
    value: u64,
    mode: u8,
    relay: bool,
) -> bool {
    let Line {
        line: items,
        settling,
        sig,
        ..
    } = line;
    if items.is_empty() && !*settling {
        // Nothing in the air: set now, as ever.
        let tail = sig.taken;
        sig.mark_signal(queue, tail);
        return false;
    }
    if mode == 0 {
        // Off: the end of the line, as ever (and the queue's mark follows it).
        items.push(Late::Signal(fence, value, early::stamp(fence, value)));
        let tail = sig.taken + items.len() as u64;
        sig.mark_signal(queue, tail);
        LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let place = sig.place(items, queue, fence, relay);
    let flights = |from: usize| {
        items[from..]
            .iter()
            .filter(|l| matches!(l, Late::Run(_)))
            .count() as u64
    };
    add(ASKED, 1);
    add(
        FENCE_HELD,
        u64::from(
            items
                .iter()
                .any(|l| matches!(l, Late::Signal(f, ..) if *f == fence)),
        ),
    );
    let until = sig.taken + items.len() as u64;
    match place {
        Place::End(why) => {
            add(
                match why {
                    Why::Nothing => KEPT_NOTHING,
                    Why::NoMark => KEPT_NO_MARK,
                    Why::NoRelay => KEPT_NO_RELAY,
                },
                1,
            );
        }
        Place::Now => {
            add(NOW, 1);
            add(NOW_BUSY, u64::from(sig.hand > 0));
            add(PASSED, items.len() as u64);
            add(PASSED_FLIGHTS, flights(0));
            if mode == 1 {
                ghost(until, crate::syncshim::micros());
                // Set under the lock: the landing thread cannot tell another signal of this fence between the check
                // and the store (`fence::set` stores, it does not take the larger).
                crate::fence::set(fence as crate::object::This, value);
                return true;
            }
        }
        Place::At(at) => {
            add(MOVED, 1);
            add(PASSED, (items.len() - at) as u64);
            add(PASSED_FLIGHTS, flights(at));
            if mode == 1 {
                let mut told = early::stamp(fence, value);
                told.until = until;
                items.insert(at, Late::Signal(fence, value, told));
                sig.inserted(queue, at);
                return true;
            }
        }
    }
    // (Where it always went: the end of the line.)
    items.push(Late::Signal(fence, value, early::stamp(fence, value)));
    let tail = sig.taken + items.len() as u64;
    sig.mark_signal(queue, tail);
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    true
}

/// The line of the census (`None` when nothing was asked since the last).
pub(crate) fn line_text(per: f64, frames: bool) -> Option<String> {
    let s: Vec<u64> = STATS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if s[ASKED] == 0 {
        return None;
    }
    let unit = if frames { "frame" } else { "second" };
    let n = |i: usize| s[i] as f64 / per;
    let saved = if s[SAVED_N] > 0 {
        s[SAVED_US] as f64 / s[SAVED_N] as f64 / 1000.0
    } else {
        0.0
    };
    Some(format!(
        "the signals that did not wait for other queues, a {unit} (VICTORY_SIG_EARLY={}; {}): {:.2} signals behind flights, {:.2} kept their place (nothing of other queues behind their queue's work {:.2}, no mark {:.2}, no relay {:.2}), {:.2} set at once ({:.2} while a landing was under way), {:.2} moved up the line; they passed {:.2} items, {:.2} of them flights; {:.2} not placed first because a signal of the same fence stood in the line; saved at least {:.1} ms each over {:.2} answered ({:.1} ms a {unit}), {} answers lost",
        mode(),
        if mode() == 2 {
            "counting only: nothing was moved"
        } else {
            "moving"
        },
        n(ASKED),
        n(KEPT_NOTHING) + n(KEPT_NO_MARK) + n(KEPT_NO_RELAY),
        n(KEPT_NOTHING),
        n(KEPT_NO_MARK),
        n(KEPT_NO_RELAY),
        n(NOW),
        n(NOW_BUSY),
        n(MOVED),
        n(PASSED),
        n(PASSED_FLIGHTS),
        n(FENCE_HELD),
        saved,
        n(SAVED_N),
        s[SAVED_US] as f64 / 1000.0 / per,
        s[GHOST_LOST],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flight(number: u64) -> Late {
        Late::Run(Flight {
            number,
            fence: number,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            own: None,
            texture_back_ranges: Vec::new(),
        })
    }

    fn signal_of(fence: usize, value: u64) -> Late {
        Late::Signal(fence, value, early::Told::default())
    }

    const A: usize = 0xa0;
    const B: usize = 0xb0;
    const F: usize = 0xf0;
    const G: usize = 0xf8;

    /// The queue's own work is at the front of the line and another queue's flights came after: the signal goes behind
    /// the work and in front of them.
    #[test]
    fn a_signal_goes_behind_its_queues_work_and_in_front_of_other_queues_flights() {
        let mut state = State::new();
        let mut line = vec![flight(1), flight(2), flight(3)];
        // Queue A did flight 1 and 2 (the line had 2 items), then queue B sent flight 3.
        state.mark(A, 2);
        state.mark(B, 3);
        assert_eq!(state.place(&line, A, F, true), Place::At(2));
        line.insert(2, signal_of(F, 1));
        state.inserted(A, 2);
        // B's mark counted the item that is now behind the signal: it counts the signal too.
        assert_eq!(state.marks.iter().find(|m| m.0 == B).unwrap().1, 4);
        assert_eq!(state.marks.iter().find(|m| m.0 == A).unwrap().1, 3);
        // B's signal comes behind everything, A's next one behind A's signal.
        assert_eq!(state.place(&line, B, G, true), Place::End(Why::Nothing));
        assert_eq!(state.place(&line, A, G, true), Place::At(3));
    }

    /// A signal of a fence that has one in the line does not pass it, in the line or in the landing under way.
    #[test]
    fn a_signal_does_not_pass_one_of_its_own_fence() {
        let mut state = State::new();
        let line = vec![flight(1), signal_of(F, 1), flight(2), flight(3)];
        state.mark(A, 1);
        // Behind its work it would be at 1, but the signal of F at 1 stands there: behind it.
        assert_eq!(state.place(&line, A, F, true), Place::At(2));
        assert_eq!(state.place(&line, A, G, true), Place::At(1));
        // Nothing of the queue stands in the line, a landing is under way with a signal of F in it: no early set for F.
        let mut state = State::new();
        state.drained(&[flight(1), signal_of(F, 1)]);
        state.mark(A, 2);
        let rest = vec![flight(2)];
        assert_eq!(state.place(&rest, A, F, true), Place::At(0));
        // The landing is over and everything of the queue is told: at once, for the fence that was in it too.
        state.landed();
        assert_eq!(state.place(&rest, A, F, true), Place::Now);
    }

    /// What the queue stands behind in the landing under way is not landed: the signal goes first in the line, not at once.
    #[test]
    fn what_is_in_the_landing_under_way_is_not_told_yet() {
        let mut state = State::new();
        state.drained(&[flight(1), flight(2)]);
        state.mark(A, 2);
        let rest = vec![flight(3)];
        // (Everything of A is in hand: the signal goes to the front of the line, behind the landing.)
        assert_eq!(state.place(&rest, A, F, true), Place::At(0));
        // A queue whose work was told before this landing is at once.
        state.mark(B, 0);
        assert_eq!(state.place(&rest, B, F, true), Place::Now);
        state.landed();
        assert_eq!(state.place(&rest, A, F, true), Place::Now);
    }

    #[test]
    fn a_queue_without_a_mark_or_without_the_relay_keeps_its_place() {
        let mut state = State::new();
        let line = vec![flight(1), flight(2)];
        assert_eq!(state.place(&line, A, F, true), Place::End(Why::NoMark));
        state.mark(A, 1);
        assert_eq!(state.place(&line, A, F, false), Place::End(Why::NoRelay));
        assert_eq!(state.place(&line, A, F, true), Place::At(1));
        // A queue that stands behind nothing in the line is set at once.
        state.mark(A, 0);
        assert_eq!(state.place(&line, A, F, true), Place::Now);
        // The line was settled whole: nothing counted as in hand.
        let mut state = State::new();
        state.drained(&[flight(1)]);
        state.settled(3);
        assert_eq!((state.taken, state.hand), (4, 0));
    }

    /// The answers: a signal set before the end of the landing of what stood before it in the old order saved the time from
    /// its set to that end.
    #[test]
    fn the_time_saved_is_counted_when_the_items_before_it_are_landed() {
        let mut all = vec![(10, 1_000), (30, 2_000)];
        assert_eq!(answered(&mut all, 12, 5_000), (1, 4_000));
        assert_eq!(all, [(30, 2_000)]);
        assert_eq!(answered(&mut all, 40, 9_000), (1, 7_000));
        assert!(all.is_empty());
    }

    /// What a signal of queue `q` and `value` needs when it is told: every flight it stands behind has landed, and every
    /// signal of another queue that met a wait of the queue (the queue's signal implies it) has been told.
    fn told_ok(
        seed: u64,
        what: &str,
        needs: &std::collections::HashMap<(usize, u64), Vec<u64>>,
        after: &std::collections::HashMap<(usize, u64), Vec<(usize, u64)>>,
        landed: &[u64],
        told: &[(usize, u64)],
        key: (usize, u64),
    ) {
        for f in &needs[&key] {
            assert!(landed.contains(f), "seed {seed}: {what}: signal {key:?} before flight {f} landed");
        }
        for dep in after.get(&key).into_iter().flatten() {
            assert!(told.contains(dep), "seed {seed}: {what}: signal {key:?} before the signal {dep:?} that met its wait was told");
        }
    }

    /// The model: three queues send flights (with bottom-of-pipe writes), wait for each other's signals, are forced past
    /// waits nothing met, signal on a fence of their own and on one they share, and the switch is flipped; the card runs
    /// flights in order, the landing thread lands the prefix the card ran (cut as `=1` or as `=3` does), tells the signals in
    /// the line's order. Whatever a signal depends on (the flights of its queue, everything before the queue's last wait,
    /// and the signals that met its waits) has landed or been told before it is told; the signals of a fence are told in the
    /// order of their values; a queue passed a wait nothing met keeps the end of the line; flights land once, in order.
    #[test]
    fn no_signal_is_told_before_what_its_queue_stands_behind_has_landed() {
        struct Random(u64);
        impl Random {
            fn next(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as usize % n.max(1)
            }
        }
        let queues = [A, B, 0xc0];
        const SHARED: usize = 0x200;
        let (mut moved_seen, mut now_seen, mut tainted_seen, mut off_seen) = (false, false, false, false);
        for seed in 1..=120u64 {
            let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let mut state = State::new();
            let mut line: Vec<Late> = Vec::new();
            let (mut sent, mut completed) = (0u64, 0u64);
            let mut landed: Vec<u64> = Vec::new();
            // Per signal, by (queue, own count; the shared fence has queue 3 and its own value): the flights it needs, and
            // the signals that met the waits of its queue before it.
            let mut needs: std::collections::HashMap<(usize, u64), Vec<u64>> = std::collections::HashMap::new();
            let mut after: std::collections::HashMap<(usize, u64), Vec<(usize, u64)>> = std::collections::HashMap::new();
            let mut values = [0u64; 3];
            let (mut shared_value, mut shared_pushed) = (0u64, 0usize);
            let mut told: Vec<(usize, u64)> = Vec::new();
            let mut own: [Vec<u64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            // What each queue depends on besides its own flights: the flights sent when it last waited and the signals
            // that met its waits.
            let mut floor = [0u64; 3];
            let mut met: [Vec<(usize, u64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut last_signal: [Option<(usize, u64)>; 3] = [None; 3];
            let mut tainted = [false; 3];
            let mut off = false;
            let mut hand: Vec<Late> = Vec::new();
            let adaptive_cut = seed % 2 == 0;
            let cut = |ready: &[Late]| {
                if adaptive_cut {
                    early::adaptive(ready, 1, early::Knobs { min_us: 0, min_flights: 2, join: 1 })
                } else {
                    early::cut(ready, 1)
                }
            };
            for _ in 0..600 {
                let q = random.next(3);
                match random.next(11) {
                    0 | 1 => {
                        sent += 1;
                        line.push(flight(sent));
                        if random.next(2) == 0 {
                            line.push(Late::Write(0x10, crate::queue::Written::Value(sent), 4));
                        }
                        own[q].push(sent);
                        let tail = state.taken + line.len() as u64;
                        state.mark(queues[q], tail);
                        tainted[q] = false;
                    }
                    2 => {
                        // The queue passes a wait that another queue's signal (if one was handed to us) meets: it depends
                        // on all that is in the line now, and on that signal.
                        floor[q] = sent;
                        let giver = (0..3).filter(|&g| g != q).find_map(|g| last_signal[g]);
                        if let Some(giver) = giver {
                            met[q].push(giver);
                        }
                        let tail = state.taken + line.len() as u64;
                        state.mark(queues[q], tail);
                        tainted[q] = false;
                    }
                    3 => {
                        // Forced past a wait nothing met (a present): nothing is known of what the queue stands behind.
                        state.taint(queues[q]);
                        tainted[q] = true;
                    }
                    4 | 5 | 6 => {
                        // A signal on the queue's own fence or on the one all the queues share.
                        let shared = random.next(4) == 0;
                        let (key, fence) = if shared {
                            shared_value += 1;
                            ((3, shared_value), SHARED)
                        } else {
                            values[q] += 1;
                            ((q, values[q]), 0xf0 + q * 8)
                        };
                        let mut need: Vec<u64> = own[q].clone();
                        need.extend((1..=floor[q]).filter(|f| !own[q].contains(f)));
                        needs.insert(key, need);
                        after.insert(key, met[q].clone());
                        let place = if off {
                            off_seen = true;
                            Place::End(Why::Nothing)
                        } else {
                            state.place(&line, queues[q], fence, true)
                        };
                        if tainted[q] && !off {
                            tainted_seen = true;
                            assert_eq!(place, Place::End(Why::NoMark), "seed {seed}: a queue passed a wait nothing met");
                        }
                        match place {
                            Place::Now => {
                                now_seen = true;
                                told_ok(seed, "set at once", &needs, &after, &landed, &told, key);
                                // (The fence is told here: no other signal of it is in the line or in the landing.)
                                if shared {
                                    assert!(shared_pushed == told.iter().filter(|t| t.0 == 3).count());
                                    shared_pushed += 1;
                                }
                                told.push(key);
                            }
                            Place::At(at) => {
                                moved_seen = true;
                                line.insert(at, signal_of(fence, key.1));
                                state.inserted(queues[q], at);
                                if shared {
                                    shared_pushed += 1;
                                }
                            }
                            Place::End(_) => {
                                line.push(signal_of(fence, key.1));
                                let tail = state.taken + line.len() as u64;
                                state.mark_signal(queues[q], tail);
                                if shared {
                                    shared_pushed += 1;
                                }
                            }
                        }
                        last_signal[q] = Some(key);
                    }
                    7 => off = !off,
                    8 => completed = (completed + random.next(4) as u64).min(sent),
                    _ => {
                        // The landing thread: lands (in hand), then tells.
                        if hand.is_empty() {
                            let fences: Vec<Option<u64>> = line
                                .iter()
                                .map(|l| match l {
                                    Late::Run(f) => Some(f.fence),
                                    _ => None,
                                })
                                .collect();
                            let n = landable(&fences, completed);
                            if n == 0 {
                                continue;
                            }
                            let n = cut(&line[..n]);
                            hand = line.drain(..n).collect();
                            state.drained(&hand);
                        } else {
                            // The batch is told, in order.
                            for item in std::mem::take(&mut hand) {
                                match item {
                                    Late::Run(f) => {
                                        assert!(!landed.contains(&f.number), "a flight landed twice");
                                        landed.push(f.number);
                                    }
                                    Late::Signal(f, value, _) => {
                                        let key = if f == SHARED { (3, value) } else { ((f - 0xf0) / 8, value) };
                                        told_ok(seed, "told", &needs, &after, &landed, &told, key);
                                        told.push(key);
                                    }
                                    Late::Write(..) => {}
                                }
                            }
                            state.landed();
                        }
                    }
                }
            }
            // Everything lands.
            completed = sent;
            loop {
                if !hand.is_empty() {
                    for item in std::mem::take(&mut hand) {
                        match item {
                            Late::Run(f) => landed.push(f.number),
                            Late::Signal(f, value, _) => {
                                let key = if f == SHARED { (3, value) } else { ((f - 0xf0) / 8, value) };
                                told_ok(seed, "told at the end", &needs, &after, &landed, &told, key);
                                told.push(key);
                            }
                            Late::Write(..) => {}
                        }
                    }
                    state.landed();
                }
                if line.is_empty() {
                    break;
                }
                let fences: Vec<Option<u64>> = line
                    .iter()
                    .map(|l| match l {
                        Late::Run(f) => Some(f.fence),
                        _ => None,
                    })
                    .collect();
                let n = cut(&line[..landable(&fences, completed)]);
                assert!(n > 0, "the line does not move");
                hand = line.drain(..n).collect();
                state.drained(&hand);
            }
            let mut every = landed.clone();
            every.sort_unstable();
            assert_eq!(every, (1..=sent).collect::<Vec<_>>(), "every flight lands once");
            assert!(landed.windows(2).all(|w| w[0] < w[1]), "flights land in the order they were sent");
            for q in 0..3 {
                let order: Vec<u64> = told.iter().filter(|t| t.0 == q).map(|t| t.1).collect();
                assert!(order.windows(2).all(|w| w[0] < w[1]), "seed {seed}: queue {q}'s fence went down or told twice: {order:?}");
                assert_eq!(order.len() as u64, values[q], "every signal told once");
            }
            // The fence the queues share: in the order of its values, once each (one signal at a time of it is in the
            // line or in the landing, and a set at once finds none).
            let order: Vec<u64> = told.iter().filter(|t| t.0 == 3).map(|t| t.1).collect();
            assert!(order.windows(2).all(|w| w[0] < w[1]), "seed {seed}: the shared fence went down: {order:?}");
            assert_eq!(order.len() as u64, shared_value, "every signal of the shared fence told once");
        }
        assert!(moved_seen && now_seen && tainted_seen && off_seen, "the model went through the early place, the set at once, a forced wait and the switch off");
    }

    /// The flip of the switch (review82 S1): the marks are kept in every mode, so a flight pushed while the switch was off
    /// has its queue's mark behind it, and the signal of the next phase goes behind the flight, never in front of it.
    #[test]
    fn a_flight_pushed_with_the_switch_off_is_behind_the_mark_of_the_next_phase() {
        let mut line = Line::new();
        let fence = || {
            let mut f = std::ptr::null();
            assert_eq!(
                crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
                crate::object::S_OK
            );
            f as usize
        };
        let (a, b, fence_a) = (0xa2, 0xb2, fence());
        // An earlier phase: A's work is in the line and marked.
        line.line.push(flight(1));
        let t = line.sig.taken + line.line.len() as u64;
        line.sig.mark(a, t);
        // The switch is off: B's flight and A's flight come in, each marked by its queue's entry (in every mode), and a
        // signal of A goes to the end (mode 0).
        line.line.push(flight(2));
        let t = line.sig.taken + line.line.len() as u64;
        line.sig.mark(b, t);
        line.line.push(flight(3));
        let t = line.sig.taken + line.line.len() as u64;
        line.sig.mark(a, t);
        assert!(put(&mut line, a, fence_a, 1, 0, true));
        assert!(matches!(line.line[3], Late::Signal(f, 1, _) if f == fence_a));
        // The switch is on: A's next signal is behind A's flight 3 and its own earlier signal.
        let next = fence();
        assert!(put(&mut line, a, next, 2, 1, true));
        let at = line.line.iter().position(|l| matches!(l, Late::Signal(f, 2, _) if *f == next)).unwrap();
        assert!(at > 2, "in front of A's own flight 3: {at}");
    }

    /// A queue that passed a wait nothing met keeps the end of the line (and its marks are not seeded by its own signals)
    /// until it finishes an entry that was not forced; a released queue has no mark.
    #[test]
    fn a_forced_queue_keeps_the_end_of_the_line_and_a_released_queue_no_mark() {
        let mut state = State::new();
        let line = vec![flight(1), flight(2), flight(3)];
        state.mark(A, 1);
        assert_eq!(state.place(&line, A, F, true), Place::At(1));
        state.taint(A);
        assert_eq!(state.place(&line, A, F, true), Place::End(Why::NoMark));
        // Its own signal does not seed a mark over the taint.
        state.mark_signal(A, 4);
        assert_eq!(state.place(&line, A, F, true), Place::End(Why::NoMark));
        // Other queues' signals inserted meanwhile do not turn the taint into a number.
        state.mark(B, 3);
        state.inserted(B, 0);
        assert_eq!(state.place(&line, A, F, true), Place::End(Why::NoMark));
        // A normal entry ends it.
        state.mark(A, 2);
        assert_eq!(state.place(&line, A, F, true), Place::At(2));
        state.release(A);
        assert_eq!(state.place(&line, A, F, true), Place::End(Why::NoMark));
    }

    /// Through the real function on a line of its own: two queues, flights, a landing under way, the marks kept as the lane
    /// keeps them; the signal of the queue goes behind its work, the other's goes last, and a queue with nothing in the
    /// line or in the landing is set at once.
    #[test]
    fn put_places_a_signal_in_the_line() {
        let mut line = Line::new();
        // (Real fences: the stamp of a signal looks at the fence's cell.)
        let fence = || {
            let mut f = std::ptr::null();
            assert_eq!(
                crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
                crate::object::S_OK
            );
            f as usize
        };
        let (a, b, fence_a, fence_b) = (0xa1, 0xb1, fence(), fence());
        let tail = |line: &Line| line.sig.taken + line.line.len() as u64;
        // (An empty line and nothing landing: set now, as ever.)
        assert!(!put(&mut line, a, fence_a, 1, 1, true));
        line.line.push(flight(1));
        let t = tail(&line);
        line.sig.mark(a, t);
        line.line.push(flight(2));
        let t = tail(&line);
        line.sig.mark(b, t);
        assert!(put(&mut line, a, fence_a, 2, 1, true));
        assert!(matches!(line.line[1], Late::Signal(f, 2, t) if f == fence_a && t.until == 2));
        assert_eq!(line.line.len(), 3);
        assert!(put(&mut line, b, fence_b, 1, 1, true));
        assert!(
            matches!(line.line[3], Late::Signal(f, 1, _) if f == fence_b),
            "B's signal is last"
        );
        // Counting only: the signal of A goes to the end.
        assert!(put(&mut line, a, fence_a, 3, 2, true));
        assert!(matches!(line.line[4], Late::Signal(f, 3, _) if f == fence_a));
        // The landing takes the first four and tells them; then takes the rest (flight 2's and the signals behind): a queue
        // whose work was in the first batch is told at once, one whose work is in the batch under way goes behind it.
        let items: Vec<Late> = line.line.drain(..4).collect();
        line.sig.drained(&items);
        line.sig.landed();
        let items: Vec<Late> = line.line.drain(..).collect();
        line.sig.drained(&items);
        line.settling = true;
        line.sig.mark(a, 1);
        assert!(
            put(&mut line, a, fence_b, 9, 1, true),
            "set at once while a landing is under way, under the lock"
        );
        assert_eq!(crate::fence::completed(fence_b as crate::object::This), 9);
        assert!(line.line.is_empty(), "nothing went in the line");
        line.sig.mark(b, 5);
        assert!(
            put(&mut line, b, fence_a, 9, 1, true),
            "B's flight is in the landing under way: behind it"
        );
        assert_eq!(line.line.len(), 1);
        line.sig.landed();
        line.settling = false;
        assert!(
            put(&mut line, a, fence_b, 10, 1, true),
            "a signal of another fence stands in the line: not in its way"
        );
        assert_eq!(crate::fence::completed(fence_b as crate::object::This), 10);
    }
}

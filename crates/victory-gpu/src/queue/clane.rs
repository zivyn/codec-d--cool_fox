//! The compute lane (`VICTORY_COMPUTE_LANE=1|2`, off by default, read once: a process pair, not a live flip).
//!
//! Today one thread of ours (`victory-submit`, [`super::behind`]) serves every queue of the title from one line and does the
//! oldest entry that is free to go. The title's compute queue stands in that line behind the graphics queue's work: a
//! compute signal took 142 ms from the title's call to our set in the dayroom, 113 ms of it in the line (FENCE2), and the
//! title waits for those fences 28-30 ms of its own 84 ms frame. Each compute submission waits for a memory value or a
//! fence of the graphics queue (8-10 such waits a frame for 8 compute submissions: ASYNC2's census), and the lane does an
//! entry a step, oldest first, so the compute queue's entry that is free to go waits for the graphics entries before it.
//!
//! With the switch the compute queue's entries (`Work::compute_queue`) are kept in the same line, in the title's order, but a
//! second thread, `victory-clane`, serves them: [`super::behind::Lane::step_role`] with [`Role::Compute`] looks only at the
//! compute queue's first entry, the main thread ([`Role::Main`]) only at the others. What stays as it is:
//!
//! - each queue's own order and its fence values (an entry goes after the one before it on its queue, as a queue's first entry
//!   only is ever a candidate; signals take the values the title gave them);
//! - the title's waits: an entry that stands at a fence or a memory value goes when it is met, by the same rules as ever
//!   (the compute lane asks without waiting for the card, `Work::met_now`);
//! - a present comes behind everything given before it, the compute queue's entries included (the main lane stands at the
//!   present until the compute lane has done what is older, and asks it to force a wait that nothing meets, as one lane
//!   would at a present);
//! - one submission at a time from preparing to sending: [`turn`] is a first come, first served lock around the preparing
//!   and sending of a submission (`Host::execute_late` and what it calls). The lane that waits for the other waits only
//!   for the submission that is in hand, so the refresh, the asking of the write journal, the guards and the landing's
//!   registration are each done by one lane at a time, exactly as with one lane. Stage 1 gains latency, not CPU time.
//!
//! The gate (`=1`): a compute submission goes before graphics entries that are older in the title's order only if it reads
//! nothing they write and writes nothing they write ([`Work::apart`]: the host's own ranges, as `join_refusal` takes them),
//! and not while one of them is unknown (a submission whose lists are not translated, a step of ours that may write
//! anywhere, the entry the main lane is at). Anything else waits for them, as it did. `=2` leaves the gate out: the compute
//! queue goes as soon as the title's own waits are met (the title expressed its dependencies with fences and values, as
//! D3D12 asks; what the gate adds is a net under a dependency it did not express).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Which of the line's two lanes does an entry (`Lane::step_role`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// One lane does all, as before the switch.
    All,
    /// The thread that did all: everything but the compute queue.
    Main,
    /// The thread of the compute queue.
    Compute,
}

/// The title memory a submission writes and reads (sorted, joined ranges), as the gate reads it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Reach {
    pub(super) writes: Vec<(usize, usize)>,
    pub(super) reads: Vec<(usize, usize)>,
}

impl Reach {
    /// The reach of these ranges, joined.
    pub(super) fn of(mut writes: Vec<(usize, usize)>, mut reads: Vec<(usize, usize)>) -> Reach {
        merge(&mut writes);
        merge(&mut reads);
        Reach { writes, reads }
    }

    /// Whether a submission that reads `reads` and writes `writes` (joined ranges) may go before the entries that have
    /// this reach: it reads nothing they write, writes nothing they write and writes nothing they read.
    pub(super) fn apart_from(&self, reads: &[(usize, usize)], writes: &[(usize, usize)]) -> bool {
        !overlap(reads, &self.writes)
            && !overlap(writes, &self.writes)
            && !overlap(writes, &self.reads)
    }
}

/// What a submission touches in title memory, as the gate reads it.
#[derive(Clone, Debug, Default)]
pub(super) enum Foot {
    /// Not asked yet.
    #[default]
    Unset,
    /// It may touch anywhere, or its lists are not known yet.
    Unknown,
    /// This, and nothing else.
    Known(Arc<Reach>),
}

impl Foot {
    /// A foot that touches nothing.
    pub(super) fn nothing() -> Foot {
        Foot::Known(Arc::new(Reach::default()))
    }

    /// The foot of a submission that writes `writes` and reads `reads`.
    pub(super) fn of(writes: Vec<(usize, usize)>, reads: Vec<(usize, usize)>) -> Foot {
        Foot::Known(Arc::new(Reach::of(writes, reads)))
    }

    /// What it touches, if that is known.
    pub(super) fn arc(&self) -> Option<Arc<Reach>> {
        match self {
            Foot::Known(reach) => Some(reach.clone()),
            _ => None,
        }
    }
}

/// `ranges` sorted, with those that overlap or touch joined and the empty ones left out.
pub(super) fn merge(ranges: &mut Vec<(usize, usize)>) {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether two sorted, joined lists of ranges have a byte in common.
pub(super) fn overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].1 <= b[j].0 {
            i += 1;
        } else if b[j].1 <= a[i].0 {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

/// What the gate says of an entry that wants to go before older entries of the other lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Nothing older is pending.
    Alone,
    /// Older entries are pending, and none of them touches it.
    Apart,
    /// One of them writes what it reads or writes.
    Conflict,
    /// One of them is not known.
    Unknown,
}

/// The graphics lane's pending entries, as numbers and what they touch (`None`: not known), the one being done among them.
pub(super) struct Pending {
    pub(super) entries: Vec<(u64, Option<Arc<Reach>>)>,
}

impl Pending {
    /// What the gate says of a submission with number `number`: only entries older than it count. `apart` says whether it
    /// may go before the entries that have the reach it is given (their union).
    pub(super) fn verdict(&self, number: u64, apart: impl FnOnce(&Reach) -> bool) -> Verdict {
        let mut older = Reach::default();
        let mut any = false;
        for (n, foot) in &self.entries {
            if *n >= number {
                continue;
            }
            any = true;
            match foot {
                None => return Verdict::Unknown,
                Some(reach) => {
                    older.writes.extend(reach.writes.iter().copied());
                    older.reads.extend(reach.reads.iter().copied());
                }
            }
        }
        if !any {
            return Verdict::Alone;
        }
        merge(&mut older.writes);
        merge(&mut older.reads);
        if older == Reach::default() || apart(&older) {
            Verdict::Apart
        } else {
            Verdict::Conflict
        }
    }
}

/// What `VICTORY_COMPUTE_LANE` says: 0 off, 1 a lane of its own with the gate, 2 without the gate. Anything else is off.
pub(super) fn mode_of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// [`mode_of`] of the variable, read once.
pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_COMPUTE_LANE").ok().as_deref()))
}

/// Whether the line is split in two lanes (set once, when the thread of the compute queue is there).
static ON: AtomicBool = AtomicBool::new(false);

pub(super) fn on() -> bool {
    ON.load(Relaxed)
}

pub(super) fn set_on() {
    ON.store(true, Relaxed);
}

thread_local! {
    /// This is the thread of the compute queue.
    static COMPUTE: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn this_is_the_compute_lane() {
    COMPUTE.set(true);
}

fn is_compute_thread() -> bool {
    COMPUTE.get()
}

/// The submission in hand: first come, first served, so a lane that waits for the other waits for one submission, not for
/// as many as the other one can take in a row.
pub(super) struct Turn {
    state: Mutex<(u64, u64)>,
    moved: Condvar,
}

/// Held while a submission is prepared and sent.
pub(super) struct Held<'a>(&'a Turn);

impl Turn {
    pub(super) const fn new() -> Turn {
        Turn {
            state: Mutex::new((0, 0)),
            moved: Condvar::new(),
        }
    }

    pub(super) fn take(&self) -> Held<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mine = state.0;
        state.0 += 1;
        while state.1 != mine {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        Held(self)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.1 += 1;
        drop(state);
        self.0.moved.notify_all();
    }
}

static TURN: Turn = Turn::new();

/// The turn to prepare and send a submission, when the line is split (nothing otherwise); the time spent waiting for it is
/// counted by lane.
pub(super) fn turn() -> Option<Held<'static>> {
    if !on() {
        return None;
    }
    // With the submission lock split (`VICTORY_PIPE=split`, `host::submitlock`) the host's own gate is the first come, first
    // served lock around the preparing of a submission and its order lock is the one around its send: this turn is not taken
    // then, so the preparing of one lane goes on beside the send and the registration of the other's. (A submission cut in two
    // by `execute_parts` takes the gate once for each half; the title's waits and the gate above are what keep its order.)
    if crate::host::submission_lock_split() {
        return None;
    }
    let began = Instant::now();
    let held = TURN.take();
    let waited = began.elapsed().as_micros() as u64;
    let own = usize::from(is_compute_thread());
    S[TURN_WAIT + own].fetch_add(waited, Relaxed);
    S[TURNS + own].fetch_add(1, Relaxed);
    Some(held)
}

/// Since the last frame-rate line.
static S: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
/// Submissions the thread of the compute queue sent / signals, waits it did / microseconds it worked.
const RUNS: usize = 0;
const SIGNALS: usize = 1;
const WAITS: usize = 2;
const WORKED: usize = 3;
/// Microseconds waited for the turn, by lane (main, compute), and the turns taken.
const TURN_WAIT: usize = 4;
const TURNS: usize = 6;
/// Submissions the gate looked at: with nothing older pending, apart from what is, held for a conflict, held for an entry not known.
const G_ALONE: usize = 8;
const G_APART: usize = 9;
const G_CONFLICT: usize = 10;
const G_UNKNOWN: usize = 11;
/// Submissions that went (as a group or a part) while an older graphics entry was still pending.
const AHEAD: usize = 12;
/// Waits of the compute queue that were forced for a present of the graphics lane.
const FORCED: usize = 13;
/// Microseconds the gate took to look (the footprints it asked for are not in it).
const GATE_US: usize = 14;
/// Footprints made for the gate, and the microseconds they took.
const FEET: usize = 15;
const FEET_US: usize = 16;

/// The thread of the compute queue did an entry of this kind in `us` microseconds.
pub(super) fn did(runs: u64, signals: u64, waits: u64, us: u64) {
    S[RUNS].fetch_add(runs, Relaxed);
    S[SIGNALS].fetch_add(signals, Relaxed);
    S[WAITS].fetch_add(waits, Relaxed);
    S[WORKED].fetch_add(us, Relaxed);
}

/// Whether the work of the current entry counts for the lane of the compute queue.
pub(super) fn worked_here() -> bool {
    on() && is_compute_thread()
}

pub(super) fn gate_said(verdict: Verdict, us: u64) {
    let i = match verdict {
        Verdict::Alone => G_ALONE,
        Verdict::Apart => G_APART,
        Verdict::Conflict => G_CONFLICT,
        Verdict::Unknown => G_UNKNOWN,
    };
    S[i].fetch_add(1, Relaxed);
    S[GATE_US].fetch_add(us, Relaxed);
}

pub(super) fn went_ahead() {
    S[AHEAD].fetch_add(1, Relaxed);
}

pub(super) fn forced() {
    S[FORCED].fetch_add(1, Relaxed);
}

pub(super) fn foot_made(us: u64) {
    S[FEET].fetch_add(1, Relaxed);
    S[FEET_US].fetch_add(us, Relaxed);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<f64> = S.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    let n = |i: usize| s[i] / frames;
    tracing::info!(
        "the compute lane, per frame (VICTORY_COMPUTE_LANE={}): its thread did {:.1} submissions, {:.1} signals and {:.1} waits that were met, worked {:.1} ms; \
         waited for the turn to prepare and send {:.2} ms in {:.1} turns (the thread of the graphics queue: {:.2} ms in {:.1} turns); \
         the gate: {:.1} submissions with nothing older pending, {:.1} apart from what is, {:.1} held for a conflict, {:.1} for an entry not known \
         (looks, not submissions: a held one is looked at again), {:.1} went before an older graphics entry, {:.2} waits forced for a present, \
         {:.2} ms in the gate and {:.1} footprints made in {:.2} ms",
        mode(),
        n(RUNS),
        n(SIGNALS),
        n(WAITS),
        ms(WORKED),
        ms(TURN_WAIT + 1),
        n(TURNS + 1),
        ms(TURN_WAIT),
        n(TURNS),
        n(G_ALONE),
        n(G_APART),
        n(G_CONFLICT),
        n(G_UNKNOWN),
        n(AHEAD),
        n(FORCED),
        ms(GATE_US),
        n(FEET),
        ms(FEET_US)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_sorted_joined_and_compared() {
        let mut ranges = vec![(50, 60), (0, 10), (10, 20), (55, 70), (30, 30)];
        merge(&mut ranges);
        assert_eq!(ranges, [(0, 20), (50, 70)]);
        assert!(overlap(&[(0, 20), (50, 70)], &[(69, 80)]));
        assert!(
            !overlap(&[(0, 20), (50, 70)], &[(20, 50), (70, 90)]),
            "ranges that only touch have no byte in common"
        );
        assert!(!overlap(&[], &[(0, 1)]));
        assert!(overlap(&[(5, 6)], &[(0, 10)]));
    }

    #[test]
    fn the_variable_is_one_or_two() {
        assert_eq!(
            [
                None,
                Some("0"),
                Some("1"),
                Some(" 2 "),
                Some("3"),
                Some("on")
            ]
            .map(mode_of),
            [0, 0, 1, 2, 0, 0]
        );
    }

    #[test]
    fn the_gate_looks_only_at_older_entries_and_names_why() {
        let reach = |w: &[(usize, usize)], r: &[(usize, usize)]| {
            Some(Arc::new(Reach::of(w.to_vec(), r.to_vec())))
        };
        let pending = Pending {
            entries: vec![
                (3, reach(&[(0, 100)], &[(500, 600)])),
                (9, reach(&[(900, 950)], &[])),
            ],
        };
        let judge = |number, reads: &[(usize, usize)], writes: &[(usize, usize)]| {
            pending.verdict(number, |older| older.apart_from(reads, writes))
        };
        // Nothing older than 3.
        assert_eq!(judge(3, &[(0, 100)], &[(0, 100)]), Verdict::Alone);
        // Older than 5: only the entry of number 3 counts.
        assert_eq!(
            judge(5, &[(700, 800)], &[(900, 950)]),
            Verdict::Apart,
            "the entry of number 9 is younger"
        );
        assert_eq!(
            judge(5, &[(50, 60)], &[]),
            Verdict::Conflict,
            "reads what it writes"
        );
        assert_eq!(
            judge(5, &[], &[(50, 60)]),
            Verdict::Conflict,
            "writes what it writes"
        );
        assert_eq!(
            judge(5, &[], &[(550, 560)]),
            Verdict::Conflict,
            "writes what it reads"
        );
        assert_eq!(
            judge(5, &[(550, 560)], &[]),
            Verdict::Apart,
            "reads what it reads"
        );
        assert_eq!(
            judge(12, &[(920, 930)], &[]),
            Verdict::Conflict,
            "both are older now"
        );
        // One that is not known holds everything behind it, and nothing before it.
        let pending = Pending {
            entries: vec![(3, None), (9, reach(&[], &[]))],
        };
        assert_eq!(pending.verdict(5, |_| true), Verdict::Unknown);
        assert_eq!(pending.verdict(3, |_| false), Verdict::Alone);
        // Entries that touch nothing do not hold it.
        let pending = Pending {
            entries: vec![(1, reach(&[], &[])), (2, reach(&[], &[]))],
        };
        assert_eq!(pending.verdict(5, |_| false), Verdict::Apart);
    }

    #[test]
    fn the_turn_is_first_come_first_served_and_one_at_a_time() {
        let turn = Arc::new(Turn::new());
        let inside = Arc::new(AtomicU64::new(0));
        let order = Arc::new(Mutex::new(Vec::new()));
        let first = turn.take();
        let threads: Vec<_> = (0..4u64)
            .map(|i| {
                let (turn, inside, order) = (turn.clone(), inside.clone(), order.clone());
                // (Each is asked to start only after the one before it has queued: a small wait is enough for a test of order.)
                std::thread::sleep(std::time::Duration::from_millis(30));
                std::thread::spawn(move || {
                    let held = turn.take();
                    assert_eq!(inside.fetch_add(1, Relaxed), 0, "two submissions at once");
                    order.lock().unwrap().push(i);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    inside.fetch_sub(1, Relaxed);
                    drop(held);
                })
            })
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(30));
        drop(first);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), [0, 1, 2, 3]);
    }
}

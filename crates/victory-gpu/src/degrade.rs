//! Waits of our layer that a title thread makes, and that end in a degraded answer instead of never (HANG1).
//!
//! The title ends itself when its main loop stores no heartbeat for 30 s (`victory_game::watchdog`). Run G35-2 (the
//! card let run to its budget) froze the title's frame for 30 s and was ended that way, with the log full of "no card
//! copy for a title buffer": that line is only the card's answer *no*, which is given at once and waits for nothing
//! (`shadow::card_room_for`). What the title's thread waited for is behind it. A buffer without a card copy still
//! has its side in the PC's memory (`Host::shared_buffer`), and every new memory of ours is made resident
//! (`MakeResident`, a call of the system that does not come back until the card has made room: 380 ms the longest in
//! that run, 56 to 80 calls a frame) and then waited for through the mapping queue (`Host::mapped`, a fence wait with
//! no end). With the card at its budget the system demotes memory to make the room, and the thread that asks, often
//! the title's, stands in the call. The other waits that a title thread makes for a thread of ours (the room in the
//! lane's line, a drain before a synchronous submission, the landings of what the card wrote) end when the lane or
//! the relay is not stuck; none of them said what to do if it is.
//!
//! This module is what they have in common:
//! - a bound on each wait (`VICTORY_ROOM_WAIT_MS`, 500, for new memory; `VICTORY_SYNC_WAIT_MS`, 2000, for the waits
//!   on our own threads, which may last a whole slow frame when nothing is wrong: the title's own watchdog is 30 s);
//!   `VICTORY_ROOM_BOUND=0` brings the unbounded waits back;
//! - a breaker per site: after a wait that ran out, the next ones are refused at once for a while (no thread pays the
//!   bound again while the cause stands), and one of them is let through as a probe, with a shorter bound, to find
//!   out whether the cause is gone;
//! - a line in the log, at most once a second per site (what was refused, how many times, the longest wait).
//!
//! What a wait that ran out or was refused gives is the caller's: new memory is not made (the buffer has no copy, the
//! texture block is not made, the draw that reads it goes without: the same answers the code already has for a
//! failed allocation), a title thread goes on without waiting for the room or the landing.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, MutexGuard};
use std::time::{Duration, Instant};

/// Where a wait is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// `MakeResident` of new memory.
    Resident,
    /// The round trip through the mapping queue after it.
    Mapped,
    /// A present waits for the one before it to be sent (the lane's line).
    PresentLine,
    /// A submission waits for room in the lane's line.
    RunsLine,
    /// A thread waits for the lane to do what is free to run (before a synchronous submission).
    Drain,
    /// A thread waits for what the card wrote to land.
    Landings,
}

/// How many sites there are.
pub(crate) const SITES: usize = 6;

impl Site {
    fn name(self) -> &'static str {
        match self {
            Site::Resident => "making new card memory resident",
            Site::Mapped => "waiting for new card memory to be mapped",
            Site::PresentLine => "a present waiting for the lane's line",
            Site::RunsLine => "a submission waiting for room in the lane's line",
            Site::Drain => "a drain of the lane's line",
            Site::Landings => "waiting for landings",
        }
    }

    /// What the caller does instead, for the log line.
    fn instead(self) -> &'static str {
        match self {
            Site::Resident | Site::Mapped => {
                "the memory is not made (the buffer has no copy, the block is not made) and asked for again later"
            }
            Site::PresentLine | Site::RunsLine => "the thread goes on, with more in the line",
            Site::Drain | Site::Landings => {
                "the thread goes on without it (what it reads may be older)"
            }
        }
    }

    /// New memory (what the card's budget decides), or a wait on a thread of ours.
    fn is_room(self) -> bool {
        matches!(self, Site::Resident | Site::Mapped)
    }
}

/// The unbounded waits are back (`VICTORY_ROOM_BOUND=0`).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOM_BOUND").is_none_or(|v| v != "0"))
}

/// The number in a variable's text, or the default (`0`: the wait is unbounded).
pub(crate) fn parse_ms(text: Option<&str>, default: u64) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// What a wait at `site` may last: `None` if the bound is off.
pub(crate) fn bound(site: Site) -> Option<Duration> {
    if !enabled() {
        return None;
    }
    static ROOM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static SYNC: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = if site.is_room() {
        *ROOM.get_or_init(|| parse_ms(std::env::var("VICTORY_ROOM_WAIT_MS").ok().as_deref(), 500))
    } else {
        *SYNC.get_or_init(|| parse_ms(std::env::var("VICTORY_SYNC_WAIT_MS").ok().as_deref(), 2000))
    };
    (ms != 0).then(|| Duration::from_millis(ms))
}

/// What a probe waits, and how long the breaker stays open after a wait ran out, for a bound of `bound`.
fn probe_of(bound: Duration) -> Duration {
    (bound / 4).max(Duration::from_millis(50)).min(bound)
}

/// What the breaker said of a wait that begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admit {
    /// Wait, up to this long.
    Go(Duration),
    /// Wait up to this long, shorter: the breaker is open and this wait finds out whether it can close.
    Probe(Duration),
    /// Do not wait: the last wait ran out and the cause may stand.
    Refuse,
}

/// The breaker and the counters of one site. All of it is atomics: threads of the title and of ours meet here.
pub(crate) struct Gate {
    /// The breaker is open until this moment (ms of [`now_ms`]'s clock); 0: closed.
    open_until: AtomicU64,
    /// Waits that ran out, waits refused, the longest wait that ran out (ms), since the line was last said.
    since: [AtomicU64; 3],
    /// The same since the start: ran out, refused.
    total: [AtomicU64; 2],
    /// When the line was last said (ms), `u64::MAX`: never.
    said: AtomicU64,
}

impl Gate {
    pub(crate) const fn new() -> Gate {
        Gate {
            open_until: AtomicU64::new(0),
            since: [const { AtomicU64::new(0) }; 3],
            total: [const { AtomicU64::new(0) }; 2],
            said: AtomicU64::new(u64::MAX),
        }
    }

    /// A wait of at most `bound` begins at `now`.
    pub(crate) fn admit(&self, now: u64, bound: Duration) -> Admit {
        let until = self.open_until.load(Relaxed);
        if until == 0 {
            return Admit::Go(bound);
        }
        if now < until {
            self.since[1].fetch_add(1, Relaxed);
            self.total[1].fetch_add(1, Relaxed);
            return Admit::Refuse;
        }
        // The pause is over. One wait goes through as the probe: it holds the others off for as long as it may last
        // (a probe that ends well closes the breaker, one that runs out opens it again).
        let probe = probe_of(bound);
        let hold = now + probe.as_millis() as u64 + 1;
        if self
            .open_until
            .compare_exchange(until, hold, Relaxed, Relaxed)
            .is_ok()
        {
            Admit::Probe(probe)
        } else {
            self.since[1].fetch_add(1, Relaxed);
            self.total[1].fetch_add(1, Relaxed);
            Admit::Refuse
        }
    }

    /// A wait that was let through ended in time.
    pub(crate) fn completed(&self) {
        if self.open_until.load(Relaxed) != 0 {
            self.open_until.store(0, Relaxed);
        }
    }

    /// A wait that was let through ran out after `waited`: it opens the breaker for four probes' bounds (the bound
    /// itself, at least 200 ms), in which the others are refused at once. The line to say, if one is due.
    pub(crate) fn ran_out(
        &self,
        now: u64,
        waited: Duration,
        bound: Duration,
        name: &str,
        instead: &str,
        frame: u64,
    ) -> Option<String> {
        self.open_until.store(
            now + (probe_of(bound).as_millis() as u64).max(1) * 4,
            Relaxed,
        );
        self.since[0].fetch_add(1, Relaxed);
        self.total[0].fetch_add(1, Relaxed);
        self.since[2].fetch_max(waited.as_millis() as u64, Relaxed);
        self.line(now, name, instead, frame)
    }

    /// A wait was refused at once: the line to say, if one is due.
    pub(crate) fn refused_line(
        &self,
        now: u64,
        name: &str,
        instead: &str,
        frame: u64,
    ) -> Option<String> {
        self.line(now, name, instead, frame)
    }

    /// The line of what was refused since the last one, once a second at most.
    fn line(&self, now: u64, name: &str, instead: &str, frame: u64) -> Option<String> {
        let last = self.said.load(Relaxed);
        if last != u64::MAX && now < last.saturating_add(1000) {
            return None;
        }
        if self
            .said
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
        {
            return None;
        }
        let ran_out = self.since[0].swap(0, Relaxed);
        let refused = self.since[1].swap(0, Relaxed);
        let longest = self.since[2].swap(0, Relaxed);
        if ran_out == 0 && refused == 0 {
            return None;
        }
        Some(format!(
            "{name}: {ran_out} waits ran out (the longest {longest} ms) and {refused} were refused at once since the last line of this kind; \
             {instead} ({} ran out and {} refused since the start; VICTORY_ROOM_BOUND=0: unbounded as before), frame {frame}",
            self.total[0].load(Relaxed),
            self.total[1].load(Relaxed),
        ))
    }

    /// Waits that ran out and waits refused since the start.
    pub(crate) fn total_counts(&self) -> (u64, u64) {
        (self.total[0].load(Relaxed), self.total[1].load(Relaxed))
    }

    /// Waits that ran out and waits refused since the start.
    #[cfg(test)]
    pub(crate) fn totals(&self) -> (u64, u64) {
        self.total_counts()
    }
}

static GATES: [Gate; SITES] = [const { Gate::new() }; SITES];

/// Milliseconds since the first call.
fn now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// A log line that a storm would repeat, said once a second at most with how many were left out since the last.
pub(crate) struct Limited {
    /// When it was last said, plus one (0: never).
    at: AtomicU64,
    skipped: AtomicU64,
}

impl Limited {
    pub(crate) const fn new() -> Limited {
        Limited {
            at: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
        }
    }

    /// `Some(how many were left out)` if the line is to be said now.
    pub(crate) fn take(&self) -> Option<u64> {
        self.take_at(now_ms())
    }

    pub(crate) fn take_at(&self, now: u64) -> Option<u64> {
        let last = self.at.load(Relaxed);
        if (last != 0 && now + 1 < last + 1000)
            || self
                .at
                .compare_exchange(last, now + 1, Relaxed, Relaxed)
                .is_err()
        {
            self.skipped.fetch_add(1, Relaxed);
            return None;
        }
        Some(self.skipped.swap(0, Relaxed))
    }
}

/// What a wait at a site was told.
pub(crate) enum Start {
    /// The bound is off: wait as before.
    Off,
    /// Wait up to the ticket's bound, then say how it ended.
    Wait(Ticket),
    /// Do not wait.
    Refused,
}

/// A wait that was let through: say how it ended with [`Ticket::finish`].
#[must_use = "say how the wait ended"]
pub(crate) struct Ticket {
    gate: &'static Gate,
    name: &'static str,
    instead: &'static str,
    bound: Duration,
    began: Instant,
    /// The bound this wait has (shorter for a probe).
    allowed: Duration,
    /// A wait for new card memory: one that runs out is the card in trouble (`crate::room`).
    room: bool,
}

impl Ticket {
    /// What this wait may last.
    pub(crate) fn allowed(&self) -> Duration {
        self.allowed
    }

    /// What is left of the wait.
    pub(crate) fn left(&self) -> Duration {
        self.allowed.saturating_sub(self.began.elapsed())
    }

    /// The wait ended: `in_time` if what it waited for happened, else it ran out.
    pub(crate) fn finish(self, in_time: bool) {
        if in_time {
            self.gate.completed();
            return;
        }
        let line = self.gate.ran_out(
            now_ms(),
            self.began.elapsed(),
            self.bound,
            self.name,
            self.instead,
            crate::frame::current(),
        );
        if let Some(line) = line {
            tracing::warn!("{line}");
        }
        if self.room {
            crate::room::distress(crate::room::Cause::WaitRanOut);
        }
    }
}

/// Whether the breaker of `site` is open now (a wait there ran out and none has come in time since).
pub(crate) fn tripped(site: Site) -> bool {
    GATES[site as usize].open_until.load(Relaxed) != 0
}

/// A wait at `site` begins.
pub(crate) fn begin(site: Site) -> Start {
    match begin_with(
        &GATES[site as usize],
        bound(site),
        site.name(),
        site.instead(),
    ) {
        Start::Wait(mut ticket) => {
            ticket.room = site.is_room();
            Start::Wait(ticket)
        }
        other => other,
    }
}

/// Room came back (the system's budget notification says the card has more free): the breakers of the waits for new
/// memory close, so that the next one waits for the whole bound again instead of being refused until the pause is over.
pub(crate) fn room_arrived() {
    for site in [Site::Resident, Site::Mapped] {
        GATES[site as usize].completed();
    }
}

/// Waits for new memory that ran out and that were refused at once, since the start, both sites together.
pub(crate) fn room_totals() -> (u64, u64) {
    [Site::Resident, Site::Mapped]
        .iter()
        .map(|&s| GATES[s as usize].total_counts())
        .fold((0, 0), |a, t| (a.0 + t.0, a.1 + t.1))
}

/// [`begin`] with the gate and the bound named (the tests' own).
pub(crate) fn begin_with(
    gate: &'static Gate,
    bound: Option<Duration>,
    name: &'static str,
    instead: &'static str,
) -> Start {
    let Some(bound) = bound else {
        return Start::Off;
    };
    let now = now_ms();
    let allowed = match gate.admit(now, bound) {
        Admit::Go(d) | Admit::Probe(d) => d,
        Admit::Refuse => {
            if let Some(line) = gate.refused_line(now, name, instead, crate::frame::current()) {
                tracing::warn!("{line}");
            }
            return Start::Refused;
        }
    };
    Start::Wait(Ticket {
        gate,
        name,
        instead,
        bound,
        began: Instant::now(),
        allowed,
        room: false,
    })
}

/// Waits on `cv` while `blocked` holds of what `guard` guards, as long as the site's bound allows (or as long as it
/// takes, with the bound off). `true` with the guard: it still holds, and the wait was not made or ran out. A
/// condition that does not hold is no wait, whatever the breaker says.
pub(crate) fn wait_while<'a, T>(
    site: Site,
    cv: &Condvar,
    guard: MutexGuard<'a, T>,
    blocked: impl FnMut(&mut T) -> bool,
) -> (MutexGuard<'a, T>, bool) {
    wait_while_with(|| begin(site), cv, guard, blocked)
}

/// [`wait_while`] with the start of the wait made by `begin` (once, and only if there is something to wait for).
pub(crate) fn wait_while_with<'a, T>(
    begin: impl FnOnce() -> Start,
    cv: &Condvar,
    mut guard: MutexGuard<'a, T>,
    mut blocked: impl FnMut(&mut T) -> bool,
) -> (MutexGuard<'a, T>, bool) {
    if !blocked(&mut *guard) {
        return (guard, false);
    }
    match begin() {
        Start::Off => {
            let guard = cv
                .wait_while(guard, blocked)
                .unwrap_or_else(|e| e.into_inner());
            (guard, false)
        }
        Start::Refused => (guard, true),
        Start::Wait(t) => {
            let (guard, result) = cv
                .wait_timeout_while(guard, t.allowed(), blocked)
                .unwrap_or_else(|e| e.into_inner());
            let ran_out = result.timed_out();
            t.finish(!ran_out);
            (guard, ran_out)
        }
    }
}

/// A wait made in several wakes of one condition, as the landings' is: the bound is for all of them together.
pub(crate) struct Patience {
    start: Start,
}

impl Patience {
    pub(crate) fn new(site: Site) -> Patience {
        Patience { start: begin(site) }
    }

    /// One wait on `cv` (the caller looks at its condition between them). `true`: give up, the bound is over or the
    /// breaker refuses.
    pub(crate) fn wait<'a, T>(
        &mut self,
        cv: &Condvar,
        guard: MutexGuard<'a, T>,
    ) -> (MutexGuard<'a, T>, bool) {
        match &self.start {
            Start::Off => (cv.wait(guard).unwrap_or_else(|e| e.into_inner()), false),
            Start::Refused => (guard, true),
            Start::Wait(t) => {
                let left = t.left();
                if left.is_zero() {
                    return (guard, true);
                }
                let (guard, _) = cv
                    .wait_timeout(guard, left)
                    .unwrap_or_else(|e| e.into_inner());
                let over = t.left().is_zero();
                (guard, over)
            }
        }
    }

    /// The wait is over: `gave_up` if the caller left it without what it waited for.
    pub(crate) fn finish(self, gave_up: bool) {
        if let Start::Wait(t) = self.start {
            t.finish(!gave_up);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const B: Duration = Duration::from_millis(500);

    #[test]
    fn a_closed_breaker_lets_a_wait_through_with_the_whole_bound() {
        let g = Gate::new();
        assert_eq!(g.admit(10, B), Admit::Go(B));
        assert_eq!(g.totals(), (0, 0));
    }

    #[test]
    fn a_wait_that_ran_out_refuses_the_next_ones_for_a_while_and_one_probe_goes_through() {
        let g = Gate::new();
        assert!(
            g.ran_out(1000, B, B, "site", "instead", 7).is_some(),
            "the first is said"
        );
        // Pause: four probes' bounds (a quarter of the bound each), 500 ms here.
        assert_eq!(g.admit(1100, B), Admit::Refuse);
        assert_eq!(g.admit(1499, B), Admit::Refuse);
        // Over: one probe with a shorter bound, the others held off while it lasts.
        assert_eq!(g.admit(1500, B), Admit::Probe(Duration::from_millis(125)));
        assert_eq!(g.admit(1510, B), Admit::Refuse);
        // The probe ended in time: closed.
        g.completed();
        assert_eq!(g.admit(1520, B), Admit::Go(B));
    }

    #[test]
    fn a_probe_that_runs_out_opens_the_breaker_again() {
        let g = Gate::new();
        g.ran_out(0, B, B, "s", "i", 0);
        assert_eq!(g.admit(500, B), Admit::Probe(Duration::from_millis(125)));
        g.ran_out(625, Duration::from_millis(125), B, "s", "i", 0);
        assert_eq!(g.admit(700, B), Admit::Refuse);
        assert!(matches!(g.admit(1125, B), Admit::Probe(_)));
    }

    #[test]
    fn the_line_is_said_once_a_second_with_the_counts_of_the_second() {
        let g = Gate::new();
        let first = g
            .ran_out(
                5000,
                Duration::from_millis(510),
                B,
                "making memory",
                "none made",
                40,
            )
            .expect("the first is said at once");
        assert!(
            first.contains("making memory")
                && first.contains("1 waits ran out")
                && first.contains("510 ms"),
            "{first}"
        );
        // 200 events in the next second: none is said.
        for i in 0..200 {
            assert_eq!(g.admit(5100 + i, B), Admit::Refuse);
            assert!(
                g.refused_line(5100 + i, "making memory", "none made", 41)
                    .is_none()
            );
        }
        // The next second's line has all of them.
        let next = g
            .refused_line(6000, "making memory", "none made", 42)
            .expect("a second later");
        assert!(
            next.contains("0 waits ran out") && next.contains("200 were refused"),
            "{next}"
        );
        // Nothing more happened: nothing to say.
        assert!(
            g.refused_line(7100, "making memory", "none made", 43)
                .is_none()
        );
        assert_eq!(g.totals(), (1, 200));
    }

    #[test]
    fn a_limited_line_is_said_at_once_and_then_once_a_second_with_the_count_left_out() {
        let line = Limited::new();
        assert_eq!(
            line.take_at(0),
            Some(0),
            "the first is said, even at the very start"
        );
        for t in 1..500 {
            assert_eq!(line.take_at(t), None);
        }
        assert_eq!(line.take_at(999), None);
        assert_eq!(
            line.take_at(1000),
            Some(500),
            "a second later, with the 500 left out"
        );
        assert_eq!(line.take_at(1500), None);
        assert_eq!(line.take_at(2000), Some(1));
    }

    #[test]
    fn the_numbers_are_milliseconds_and_the_default_stands_for_anything_else() {
        assert_eq!(parse_ms(None, 500), 500);
        assert_eq!(parse_ms(Some(" 250 "), 500), 250);
        assert_eq!(parse_ms(Some("soon"), 500), 500);
        assert_eq!(parse_ms(Some("0"), 500), 0);
        assert_eq!(
            probe_of(Duration::from_millis(500)),
            Duration::from_millis(125)
        );
        assert_eq!(
            probe_of(Duration::from_millis(100)),
            Duration::from_millis(50)
        );
        assert_eq!(
            probe_of(Duration::from_millis(20)),
            Duration::from_millis(20)
        );
    }

    /// The simulated full budget: nothing ever makes the room. Whoever waits for it comes back "degraded" within the
    /// bound, and the next ones come back at once.
    #[test]
    fn a_wait_for_room_that_never_comes_ends_within_the_bound_and_the_next_ones_do_not_wait() {
        static GATE: Gate = Gate::new();
        let room = Arc::new((Mutex::new(false), Condvar::new()));
        let bound = Duration::from_millis(80);
        let mut times = Vec::new();
        for _ in 0..6 {
            let began = Instant::now();
            let (guard, degraded) = wait_while_with(
                || begin_with(&GATE, Some(bound), "room", "none made"),
                &room.1,
                room.0.lock().unwrap(),
                |full| !*full,
            );
            drop(guard);
            assert!(degraded, "the room never came");
            times.push(began.elapsed());
        }
        assert!(
            times[0] >= bound && times[0] < bound * 20,
            "the first waited the bound: {:?}",
            times[0]
        );
        for t in &times[1..] {
            assert!(*t < bound, "the ones after it were refused at once: {t:?}");
        }
        let (ran_out, refused) = GATE.totals();
        assert_eq!(ran_out, 1, "one ran out");
        assert!(refused >= 5, "the rest were refused: {refused}");
    }

    #[test]
    fn a_wait_that_is_answered_in_time_is_not_degraded() {
        static GATE: Gate = Gate::new();
        let room = Arc::new((Mutex::new(false), Condvar::new()));
        let waker = {
            let room = room.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *room.0.lock().unwrap() = true;
                room.1.notify_all();
            })
        };
        let (guard, degraded) = wait_while_with(
            || begin_with(&GATE, Some(Duration::from_secs(10)), "room", "none made"),
            &room.1,
            room.0.lock().unwrap(),
            |full| !*full,
        );
        assert!(!degraded && *guard);
        drop(guard);
        waker.join().unwrap();
        assert_eq!(GATE.totals(), (0, 0));
    }

    /// A condition that holds is no wait, and does not make a probe or a refusal out of the breaker's state.
    #[test]
    fn a_condition_that_holds_is_not_degraded_whatever_the_breaker_says() {
        static GATE: Gate = Gate::new();
        GATE.ran_out(
            now_ms(),
            Duration::from_millis(80),
            Duration::from_millis(80),
            "x",
            "y",
            0,
        );
        let state = Mutex::new(1u32);
        let cv = Condvar::new();
        let (guard, degraded) = wait_while_with(
            || begin_with(&GATE, Some(Duration::from_millis(80)), "x", "y"),
            &cv,
            state.lock().unwrap(),
            |n| *n == 0,
        );
        drop(guard);
        assert!(!degraded);
        assert_eq!(GATE.totals(), (1, 0));
    }

    #[test]
    fn a_bound_that_is_off_waits_until_the_condition_holds() {
        static GATE: Gate = Gate::new();
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let waker = {
            let state = state.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(60));
                *state.0.lock().unwrap() = true;
                state.1.notify_all();
            })
        };
        let began = Instant::now();
        let (guard, degraded) = wait_while_with(
            || begin_with(&GATE, None, "off", "none"),
            &state.1,
            state.0.lock().unwrap(),
            |done| !*done,
        );
        assert!(!degraded && *guard && began.elapsed() >= Duration::from_millis(50));
        drop(guard);
        waker.join().unwrap();
    }

    /// The landings' wait: several wakes, one bound.
    #[test]
    fn patience_is_one_bound_for_all_the_wakes_of_a_wait() {
        static GATE: Gate = Gate::new();
        let state = Mutex::new(0u32);
        let cv = Condvar::new();
        let mut patience = Patience {
            start: begin_with(
                &GATE,
                Some(Duration::from_millis(120)),
                "landings",
                "goes on",
            ),
        };
        let began = Instant::now();
        let mut guard = state.lock().unwrap();
        let mut gave_up = false;
        while *guard == 0 && !gave_up {
            let (back, up) = patience.wait(&cv, guard);
            guard = back;
            gave_up = up;
        }
        drop(guard);
        patience.finish(gave_up);
        assert!(
            gave_up
                && began.elapsed() >= Duration::from_millis(100)
                && began.elapsed() < Duration::from_secs(5),
            "{:?}",
            began.elapsed()
        );
        assert_eq!(GATE.totals().0, 1);
    }

    /// A budget notification that shows room coming back closes the breakers of the waits for new memory: the next
    /// wait takes its whole bound again and is not refused until the pause is over.
    #[test]
    fn room_that_comes_back_closes_the_breakers_of_the_waits_for_new_memory() {
        let gate = &GATES[Site::Resident as usize];
        gate.ran_out(
            now_ms(),
            Duration::from_millis(500),
            Duration::from_millis(500),
            "test: resident",
            "none",
            0,
        );
        assert!(tripped(Site::Resident));
        room_arrived();
        assert!(!tripped(Site::Resident));
        assert!(!tripped(Site::Mapped));
    }
}

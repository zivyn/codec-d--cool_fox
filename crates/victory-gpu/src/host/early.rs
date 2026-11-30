//! A fence is set when ITS flights have landed (`VICTORY_FENCE_EARLY`), and the census of what a signal waits for.
//!
//! What a title fence signal has to wait for before `fence::set` is right, on the queue that signals it: (1) the card has
//! run the work behind the signal (the flights before it in the line: `landable`), (2) what that work wrote has landed
//! in title memory, everything the title could read once it sees the value (the copies in the card's memory, the ranges
//! shaders may have written, the read-backs, the bottom-of-pipe values: `relay_land`), and (3) every signal and value
//! that stands before it in the line has been told before it (the line is the order of the title's calls, all queues).
//!
//! What the landing makes it wait for besides: the thread that lands takes everything the card has run at the moment it
//! looks, and tells the title only after the whole batch is in title memory (title memory is complete before the title is
//! told anything of the batch). A fence signal that stands in front of flights the card has already run (the card runs
//! ahead of the landing by about two frames' work) was told after the landing of those flights, which are no
//! prerequisite of it.
//!
//! With `VICTORY_FENCE_EARLY` the thread that lands takes, of what it may land, only up to and with the first signal (a
//! run of signals), if flights with something to land stand behind it (`=2`: whatever stands behind it), and lands that.
//! A landing of a prefix of the line is what the thread that lands does whenever the card has not run the rest, so
//! nothing the landing relies on is new: flights land in the line's order by one thread, each landing is whole before
//! the title is told anything of it and before the next begins, what a later flight declared stays closed while it is in
//! the line. The signal is set after the landing of the flights before it and no later than before.
//!
//! The census (every 5 s with the other fence lines): for each signal that went behind flights, the time from the title's
//! `Signal` to our set in four parts: our lane (the title's call to the line), the line while the thread that lands was
//! busy with earlier flights, the line while the card had not run the flights before it (and the thread's wake), and its
//! own landing (what the batch took from the moment the thread took it to the set); and how many flights stood behind it
//! in that batch (what the switch takes away).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;

/// When a signal behind flights was handed to us and when it went into the line (µs, the shim's clock; 0: not known).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Told {
    pub(super) call: u64,
    pub(super) line: u64,
}

/// The stamps of a signal of `value` on `fence` that goes into the line now.
pub(super) fn stamp(fence: usize, value: u64) -> Told {
    let call = crate::fence::call_of(fence as crate::object::This, value)
        .0
        .unwrap_or(0);
    Told {
        call,
        line: crate::syncshim::micros().max(1),
    }
}

/// What `VICTORY_FENCE_EARLY` is when nothing sets it: 1 since integ51 (the cutscene bundle), as before (0) in this crate's
/// own tests.
const UNSET: u8 = if cfg!(test) { 0 } else { 1 };

/// [`mode`] of the variable's text (`None`: not set): `0` is off, `1` and `2` the modes; any other text reads as not set.
fn of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => UNSET,
    }
}

/// The switch: 0 off, 1 the thread that lands takes only up to the first signal when flights with work stand behind it
/// (the default since integ51; `=0` turns it off), 2 up to the first signal always. Live in the A/B (the A phase is the
/// variable not set, the B phase `=0` or `=2`).
pub(crate) fn mode() -> u8 {
    crate::ab::live_value!("VICTORY_FENCE_EARLY", u8, of)
}

/// Whether the switch is named at all (`VICTORY_FENCE_EARLY` or `VICTORY_AB` naming it), for the census to print.
pub(crate) fn named() -> bool {
    static NAMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NAMED.get_or_init(|| {
        std::env::var_os("VICTORY_FENCE_EARLY").is_some()
            || std::env::var("VICTORY_AB").is_ok_and(|v| v.contains("VICTORY_FENCE_EARLY"))
    })
}

/// Whether a flight has something to land: card copies, declared writes or read-backs of buffers or textures, or steps
/// done on the card for it. (What the landing of a flight without costs is the fixed price of a landing.)
pub(super) fn is_work(flight: &Flight) -> bool {
    flight.card.is_some()
        || !flight.back.is_empty()
        || !flight.texture_back_ranges.is_empty()
        || flight.own.is_some()
        || flight.order.iter().any(|&i| {
            let deferred = flight.lists[i].host().deferred();
            !deferred.backs.is_empty() || !deferred.texture_backs.is_empty()
        })
}

/// Of `ready`, the things of the line the card has run, how many the thread that lands takes now (`mode`): all of them
/// (0, or no signal among them, or nothing behind the first signal that is worth a landing of its own), or up to and with
/// the first run of signals.
pub(super) fn cut(ready: &[Late], mode: u8) -> usize {
    if mode == 0 {
        return ready.len();
    }
    let Some(first) = ready.iter().position(|l| matches!(l, Late::Signal(..))) else {
        return ready.len();
    };
    let end = first
        + ready[first..]
            .iter()
            .take_while(|l| matches!(l, Late::Signal(..)))
            .count();
    let behind = &ready[end..];
    let worth = mode >= 2
        || behind
            .iter()
            .any(|l| matches!(l, Late::Run(f) if is_work(f)));
    if worth && !behind.is_empty() {
        end
    } else {
        ready.len()
    }
}

/// The end of the last landing, and when the items of the landing under way were taken (µs).
static CLOCK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The thread that lands has taken what it lands now.
pub(super) fn took() {
    CLOCK[1].store(crate::syncshim::micros().max(1), Relaxed);
}

/// The landing is over.
pub(super) fn landed() {
    CLOCK[0].store(crate::syncshim::micros().max(1), Relaxed);
}

/// The end of the last landing and the moment the landing now under way took its items.
pub(super) fn clock() -> (u64, u64) {
    (CLOCK[0].load(Relaxed), CLOCK[1].load(Relaxed))
}

/// The parts of a signal's latency, in µs: the title's call to the line (our lane), in the line while the thread that lands
/// was busy (`free`: it ended its last landing then), in the line while it waited for the card (until it took the items, at
/// `taken`), and the landing (until `set`).
pub(super) fn parts(told: Told, free: u64, taken: u64, set: u64) -> [u64; 4] {
    let lane = if told.call == 0 {
        0
    } else {
        told.line.saturating_sub(told.call)
    };
    let waited = taken.saturating_sub(told.line);
    let busy = free.saturating_sub(told.line).min(waited);
    [lane, busy, waited - busy, set.saturating_sub(taken)]
}

/// A signal is about to be set by the landing: its numbers go to the census.
pub(super) fn told(fence: usize, value: u64, stamps: Told, behind: usize) {
    let (free, taken) = clock();
    let [lane, busy, card, landing] = parts(stamps, free, taken, crate::syncshim::micros());
    let (_, kind) = crate::fence::call_of(fence as crate::object::This, value);
    crate::fence::told(kind, lane, busy, card, landing, behind as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `=0` turns the switch off whatever it is when nothing sets it (1 in the executable, 0 in this crate's tests).
    #[test]
    fn the_variable_says_the_mode_and_zero_is_off() {
        assert_eq!([Some("0"), Some("1"), Some(" 2 ")].map(of), [0, 1, 2]);
        assert_eq!([None, Some(""), Some("yes")].map(of), [UNSET; 3]);
    }

    fn flight(number: u64, ranges: Vec<(usize, usize)>) -> Late {
        Late::Run(Flight {
            number,
            fence: number,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            own: None,
            texture_back_ranges: ranges,
        })
    }

    fn work(number: u64) -> Late {
        flight(
            number,
            vec![(0x1000 * number as usize, 0x1000 * number as usize + 64)],
        )
    }

    fn bare(number: u64) -> Late {
        flight(number, Vec::new())
    }

    fn signal(fence: usize, value: u64) -> Late {
        Late::Signal(fence, value, Told::default())
    }

    fn write() -> Late {
        Late::Write(0x10, crate::queue::Written::Value(1), 4)
    }

    /// Off: all of it. On: up to the first run of signals when flights with something to land stand behind it (`=1`), or
    /// whatever stands behind it (`=2`); nothing behind it, or only flights with nothing to land, is not worth a landing.
    #[test]
    fn the_cut_is_the_first_run_of_signals_when_there_is_work_behind() {
        let line = [
            work(1),
            write(),
            signal(1, 5),
            signal(2, 3),
            work(2),
            signal(1, 6),
        ];
        assert_eq!(cut(&line, 0), 6);
        assert_eq!(cut(&line, 1), 4);
        assert_eq!(cut(&line, 2), 4);
        // Nothing behind the first run: all of it.
        assert_eq!(cut(&line[..4], 1), 4);
        assert_eq!(cut(&line[..4], 2), 4);
        // Only a flight with nothing to land, a write, or a signal behind it: `=1` takes it all, `=2` cuts.
        let tail = [work(1), signal(1, 5), bare(2), write(), signal(1, 6)];
        assert_eq!(cut(&tail, 1), 5);
        assert_eq!(cut(&tail, 2), 2);
        // No signal: all of it. A signal first, with work behind it: it goes alone (it waited for nothing before it).
        assert_eq!(cut(&[work(1), work(2)], 2), 2);
        assert_eq!(cut(&[signal(1, 1), work(1)], 1), 1);
        assert_eq!(cut(&[], 2), 0);
        // The signals of the first run stay together.
        assert_eq!(
            cut(
                &[bare(1), signal(1, 1), signal(1, 2), signal(2, 1), work(2)],
                1
            ),
            4
        );
    }

    /// The parts of a signal's time add to the time from the title's call to the set, whichever of the moments came first.
    #[test]
    fn the_parts_of_a_signals_time_add_up() {
        let told = Told {
            call: 100,
            line: 400,
        };
        // In the line at 400; the thread that lands was busy until 900; the card was waited for until 1_500 (it took the
        // items); set at 2_000.
        assert_eq!(parts(told, 900, 1_500, 2_000), [300, 500, 600, 500]);
        assert_eq!(
            parts(told, 900, 1_500, 2_000).iter().sum::<u64>(),
            2_000 - 100
        );
        // The thread was free before the signal came: all of the wait is the card's.
        assert_eq!(parts(told, 300, 1_500, 2_000), [300, 0, 1_100, 500]);
        // The landing before this took the items at once: all of the wait is the thread's.
        assert_eq!(parts(told, 1_500, 1_500, 2_000), [300, 1_100, 0, 500]);
        // No call known: no lane; a clock that shows less than it did: nothing negative.
        assert_eq!(
            parts(Told { call: 0, line: 400 }, 900, 1_500, 2_000),
            [0, 500, 600, 500]
        );
        assert_eq!(parts(told, 0, 100, 50), [300, 0, 0, 0]);
    }

    /// The model of the landing: the line as the title's calls make it (flights of two queues with the bytes each writes,
    /// writes, signals of fences), a card that runs flights in order and at its own pace, and a thread that lands what
    /// the card has run, as `relay_worker` takes it (`landable`, `cut`) and `relay_land` does it (the flights' bytes into
    /// title memory, whole, then what tells the title, in the line's order). Whatever the order of the title's calls, the
    /// card's pace and the switch:
    /// - no fence is set before every flight that stands before its signal in the line has landed (the bytes of all
    ///   queues, so a signal never overtakes work of another queue that stood before it);
    /// - fences are set in the order of the signals in the line, and each value once;
    /// - nothing is told twice or lost, and with the switch on a signal is told without waiting for flights behind it.
    #[test]
    fn no_fence_is_set_before_its_flights_have_landed_and_in_the_order_of_the_line() {
        struct Random(u64);
        impl Random {
            fn next(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as usize % n.max(1)
            }
        }
        for mode in [0u8, 1, 2] {
            let mut early_seen = false;
            for seed in 1..=60u64 {
                let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
                let mut line: Vec<Late> = Vec::new();
                // What the card has run (flight numbers up to), what has landed, and the history.
                let (mut sent, mut completed) = (0u64, 0u64);
                let mut landed: Vec<u64> = Vec::new();
                // Per signal pushed (value): the flights before it in the line when it was pushed.
                let mut owed: std::collections::HashMap<u64, Vec<u64>> =
                    std::collections::HashMap::new();
                let (mut pushed, mut told): (Vec<u64>, Vec<u64>) = (Vec::new(), Vec::new());
                let mut next_value = 0u64;
                let mut flights: Vec<u64> = Vec::new();
                for _ in 0..400 {
                    match random.next(5) {
                        0 | 1 => {
                            sent += 1;
                            line.push(if random.next(3) == 0 {
                                bare(sent)
                            } else {
                                work(sent)
                            });
                            flights.push(sent);
                            if random.next(2) == 0 {
                                line.push(write());
                            }
                        }
                        2 => {
                            // A signal on a queue (the fence is the queue's: 1 direct, 2 compute, 3 copy).
                            next_value += 1;
                            line.push(signal(1 + random.next(3), next_value));
                            owed.insert(next_value, flights.clone());
                            pushed.push(next_value);
                        }
                        3 => completed = (completed + random.next(4) as u64).min(sent),
                        _ => {
                            // The thread that lands looks.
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
                            let n = cut(&line[..n], mode);
                            let items: Vec<Late> = line.drain(..n).collect();
                            let behind: Vec<u64> = line
                                .iter()
                                .filter_map(|l| match l {
                                    Late::Run(f) if f.fence <= completed => Some(f.number),
                                    _ => None,
                                })
                                .collect();
                            // The landing: every flight of the batch, whole, first.
                            for item in &items {
                                if let Late::Run(f) = item {
                                    assert!(!landed.contains(&f.number), "a flight landed twice");
                                    landed.push(f.number);
                                }
                            }
                            // Then the title is told, in the line's order.
                            for item in items {
                                if let Late::Signal(_, value, _) = item {
                                    for before in &owed[&value] {
                                        assert!(
                                            landed.contains(before),
                                            "mode {mode}: signal {value} set before flight {before} landed"
                                        );
                                    }
                                    told.push(value);
                                    if behind.iter().any(|b| !landed.contains(b)) {
                                        early_seen = true;
                                    }
                                }
                            }
                        }
                    }
                }
                // Everything the card runs lands and is told.
                completed = sent;
                while !line.is_empty() {
                    let fences: Vec<Option<u64>> = line
                        .iter()
                        .map(|l| match l {
                            Late::Run(f) => Some(f.fence),
                            _ => None,
                        })
                        .collect();
                    let n = cut(&line[..landable(&fences, completed)], mode);
                    assert!(n > 0, "the line does not move");
                    for item in line.drain(..n) {
                        match item {
                            Late::Run(f) => landed.push(f.number),
                            Late::Signal(_, value, _) => {
                                for before in &owed[&value] {
                                    assert!(landed.contains(before));
                                }
                                told.push(value);
                            }
                            Late::Write(..) => {}
                        }
                    }
                }
                assert_eq!(
                    told, pushed,
                    "mode {mode} seed {seed}: signals are set in the order of the line, once each"
                );
                let mut every = landed.clone();
                every.sort_unstable();
                assert_eq!(every, flights, "every flight lands once");
                assert!(
                    landed.windows(2).all(|w| w[0] < w[1]),
                    "flights land in the order they were sent"
                );
            }
            // With the switch on, signals were told while the card had run flights behind them that had not landed; with it
            // off, never.
            assert_eq!(early_seen, mode > 0, "mode {mode}");
        }
    }

    /// `VICTORY_LAND_FAST=1`: the frees of retired objects go to another thread after the title is told. The same line of
    /// the title's calls, the same card and the same landing thread, with the frees inline (as before) and with the
    /// frees handed over and done at some later step: the fences are set in the same order, and an object is freed only
    /// when the card is past the submission that used it and its flight has landed (`bury`'s rule: the submission's
    /// number plus the lag is at most the last flight landed), whichever thread frees it and however late; everything is
    /// freed in the end.
    #[test]
    fn frees_handed_to_another_thread_change_no_fence_and_never_run_before_their_flight_landed() {
        struct Random(u64);
        impl Random {
            fn next(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as usize % n.max(1)
            }
        }
        const LAG: u64 = 4;
        // The told fences, and per object freed: the number it waited for and the last flight landed at that moment.
        type Run = (Vec<u64>, Vec<(u64, u64)>, usize);
        let run = |seed: u64, mode: u8, handed: bool| -> Run {
            let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let mut line: Vec<Late> = Vec::new();
            let (mut sent, mut completed, mut value) = (0u64, 0u64, 0u64);
            let (mut told, mut freed): (Vec<u64>, Vec<(u64, u64)>) = (Vec::new(), Vec::new());
            // The objects retired and not freed, by the number they wait for; what the landing has gone up to; what the
            // other thread was asked to go up to.
            let mut retired: Vec<u64> = Vec::new();
            let (mut landed_max, mut asked, mut done) = (0u64, 0u64, 0u64);
            let mut retired_total = 0usize;
            // The free: everything that waited for a number the card and the landing are past, less the lag.
            let mut free = |upto: u64, landed_max: u64, retired: &mut Vec<u64>| {
                let upto = upto.saturating_sub(LAG);
                retired.retain(|&n| {
                    let go = n <= upto;
                    if go {
                        freed.push((n, landed_max));
                    }
                    !go
                });
            };
            for _ in 0..500 {
                match random.next(7) {
                    0 | 1 => {
                        sent += 1;
                        line.push(if random.next(3) == 0 {
                            bare(sent)
                        } else {
                            work(sent)
                        });
                        // Objects the title let go of while this submission was the newest: they wait for it.
                        for _ in 0..random.next(3) {
                            retired.push(sent);
                            retired_total += 1;
                        }
                    }
                    2 => {
                        value += 1;
                        line.push(signal(1 + random.next(3), value));
                    }
                    3 => completed = (completed + random.next(4) as u64).min(sent),
                    4 if handed && asked > done => {
                        // The other thread wakes and frees up to what it was asked.
                        free(asked, landed_max, &mut retired);
                        done = asked;
                    }
                    _ => {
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
                        let n = cut(&line[..n], mode);
                        let mut last = 0;
                        for item in line.drain(..n) {
                            match item {
                                Late::Run(f) => last = f.number,
                                Late::Signal(_, v, _) => told.push(v),
                                Late::Write(..) => {}
                            }
                        }
                        if last > 0 {
                            landed_max = last;
                            if handed {
                                asked = asked.max(last);
                            } else {
                                free(last, landed_max, &mut retired);
                            }
                        }
                    }
                }
            }
            // The card runs everything; it lands; the other thread catches up.
            completed = sent;
            while !line.is_empty() {
                let fences: Vec<Option<u64>> = line
                    .iter()
                    .map(|l| match l {
                        Late::Run(f) => Some(f.fence),
                        _ => None,
                    })
                    .collect();
                let n = cut(&line[..landable(&fences, completed)], mode);
                assert!(n > 0, "the line does not move");
                let mut last = 0;
                for item in line.drain(..n) {
                    match item {
                        Late::Run(f) => last = f.number,
                        Late::Signal(_, v, _) => told.push(v),
                        Late::Write(..) => {}
                    }
                }
                if last > 0 {
                    landed_max = last;
                    if handed {
                        asked = asked.max(last);
                    } else {
                        free(last, landed_max, &mut retired);
                    }
                }
            }
            free(asked, landed_max, &mut retired);
            // What is left waits for a number within the lag of the last (it would go with the next flights).
            assert!(
                retired.iter().all(|&n| n + LAG > landed_max),
                "an object that could have been freed was not"
            );
            (told, freed, retired_total)
        };
        for mode in [0u8, 1, 2] {
            for seed in 1..=60u64 {
                let (told_here, freed_here, total) = run(seed, mode, false);
                let (told_there, freed_there, total_there) = run(seed, mode, true);
                assert_eq!(total, total_there);
                assert_eq!(
                    told_here, told_there,
                    "mode {mode} seed {seed}: the same fences in the same order"
                );
                for (n, landed) in freed_here.iter().chain(&freed_there) {
                    assert!(
                        n + LAG <= *landed,
                        "mode {mode} seed {seed}: an object waiting for {n} was freed with {landed} landed"
                    );
                }
                // The same objects are freed in the end, whoever frees them.
                let (mut a, mut b): (Vec<u64>, Vec<u64>) = (
                    freed_here.iter().map(|f| f.0).collect(),
                    freed_there.iter().map(|f| f.0).collect(),
                );
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "mode {mode} seed {seed}");
            }
        }
    }

    /// A signal that stands in front of flights the card has run is told with its own flights only.
    #[test]
    fn a_signal_in_front_of_flights_the_card_has_run_is_told_without_them() {
        let line = [
            work(1),
            work(2),
            signal(1, 7),
            work(3),
            work(4),
            signal(1, 8),
        ];
        let fences: Vec<Option<u64>> = line
            .iter()
            .map(|l| match l {
                Late::Run(f) => Some(f.fence),
                _ => None,
            })
            .collect();
        // The card has run everything: off, one landing of all of it; on, the first takes what the signal stands behind.
        let ready = landable(&fences, 4);
        assert_eq!(ready, 6);
        assert_eq!(cut(&line[..ready], 0), 6);
        assert_eq!(cut(&line[..ready], 1), 3);
        // The card has run flight 2 only: both ways the same.
        let ready = landable(&fences, 2);
        assert_eq!(ready, 3);
        assert_eq!(cut(&line[..ready], 1), 3);
    }
}

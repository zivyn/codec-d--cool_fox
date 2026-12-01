//! BAKEREDO: a decoration bake that is not given a source that is still noise.
//!
//! The bake (`State::early_textures`, `is_bake_draw`) is the title's one-shot compositor of ped textures: it picks
//! its input textures by index, the pass ahead of it uploads every due slot from title memory as it is at that moment,
//! and the output stays for the whole run. A source the title has not filled yet (the memory's last occupant, or the
//! title's payload before it is unpacked) reads as random bytes; if it is uploaded in the bake's pass the baked output
//! keeps the noise for good, whatever later looks do to the INPUT (MOSAIC10: 87 of 102 noisy uploads of one run fall
//! inside the bakes' window, and a forced re-look of every slot at +140 s did not heal the face).
//!
//! `VICTORY_BAKE_CLEAN_INPUTS=1` (off by default): the uploads recorded in a bake's pass are noted
//! ([`note`]); after the bake's synchronous submission (which detiles and scores every source, as MOSAIC does) the
//! ones that scored as noise are held ([`after_submit`]): the bake waits in short steps (`VICTORY_BAKE_CLEAN_MS` at
//! most, and `VICTORY_BAKE_CLEAN_TOTAL_MS` for the whole run), watching the memory of each (a 48 KiB fingerprint);
//! a source whose memory changed is uploaded again in an extra synchronous submission and scored again; the bake's
//! draw is recorded only after that. What is still noise at the end of the wait is baked as it is, counted, and
//! not waited for again.
//!
//! `VICTORY_BAKE_REDO=1` (off by default, observation only): the inputs a bake baked as noise are remembered; when
//! one of them later reads clean it is counted and logged, which is the case a re-run of the bake would fix. The
//! re-run itself is not built (see `tasks/bakeredo.md`: a bake is a chain of draws into a render target, a draw cannot
//! be replayed alone).
//!
//! No deadlock: the wait holds `BAKE_UPLOAD` (the bakes' own mutex) and nothing else, the title memory is not
//! mapped-for-reading across a sleep, every wait is a timed sleep bounded by the caps above, and nobody but this
//! thread's later steps needs what it holds. If the fill depends on the very thread that waits, or on the fence of the
//! bake's own draw, the wait runs out its cap and the bake goes on as it would without the switch.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::host::{Host, HostList};
use crate::object::This;
use crate::texture::Staging;

/// The longest one bake waits (ms), if the variable says nothing.
const CAP_MS: u64 = 100;
/// The most all bakes wait together (ms), if the variable says nothing.
const TOTAL_MS: u64 = 3000;
/// How long the wait sleeps between two looks (ms).
const STEP_MS: u64 = 3;
/// The most noisy addresses remembered as left to the bake (the late-clean book).
const MOST_LEFT: usize = 1024;

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

fn ms_of(text: Option<&str>, default: u64) -> u64 {
    text.and_then(|t| t.trim().parse().ok()).unwrap_or(default)
}

/// `VICTORY_BAKE_CLEAN_INPUTS=1`: hold a bake for its noisy inputs.
pub(crate) fn clean_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_BAKE_CLEAN_INPUTS"))
}

/// `VICTORY_BAKE_REDO=1`: remember what a bake baked as noise, and say when it reads clean later.
pub(crate) fn redo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_BAKE_REDO"))
}

/// Whether the uploads of a bake's pass are noted at all.
pub(crate) fn watching() -> bool {
    clean_on() || redo_on()
}

/// Whether the counters line is worth a line.
pub(crate) fn used() -> bool {
    watching()
}

fn cap_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        ms_of(
            std::env::var("VICTORY_BAKE_CLEAN_MS").ok().as_deref(),
            CAP_MS,
        )
    })
}

fn total_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        ms_of(
            std::env::var("VICTORY_BAKE_CLEAN_TOTAL_MS").ok().as_deref(),
            TOTAL_MS,
        )
    })
}

/// The counters. One instance for the run; the tests make their own.
pub(crate) struct Book {
    c: [AtomicU64; 18],
}

pub(crate) const INPUTS: usize = 0;
pub(crate) const BAKES: usize = 1;
pub(crate) const NOISY_BAKES: usize = 2;
pub(crate) const NOISY_INPUTS: usize = 3;
pub(crate) const HOLDS: usize = 4;
pub(crate) const ROUNDS: usize = 5;
pub(crate) const HELD_MS: usize = 6;
pub(crate) const REDONE: usize = 7;
pub(crate) const CLEANED: usize = 8;
pub(crate) const LEFT: usize = 9;
pub(crate) const NOISE_ANYWAY: usize = 10;
pub(crate) const OUT_OF_BUDGET: usize = 11;
pub(crate) const SKIPPED: usize = 12;
pub(crate) const LATE_CLEANED: usize = 13;
pub(crate) const LATE_MS: usize = 14;
pub(crate) const FOLLOWED: usize = 15;
pub(crate) const FOLLOWED_MAX: usize = 16;
pub(crate) const LONGEST_MS: usize = 17;

impl Book {
    pub(crate) const fn new() -> Self {
        Self {
            c: [const { AtomicU64::new(0) }; 18],
        }
    }

    fn add(&self, which: usize, n: u64) {
        self.c[which].fetch_add(n, Relaxed);
    }

    fn get(&self, which: usize) -> u64 {
        self.c[which].load(Relaxed)
    }

    fn max(&self, which: usize, n: u64) {
        self.c[which].fetch_max(n, Relaxed);
    }

    /// A bake's pass uploaded `inputs` textures from title memory.
    fn inputs(&self, inputs: usize, followed: usize) {
        self.add(FOLLOWED, followed as u64);
        self.max(FOLLOWED_MAX, followed as u64);
        if inputs > 0 {
            self.add(BAKES, 1);
            self.add(INPUTS, inputs as u64);
        }
    }

    /// The bake's submission found `noisy` of its inputs noisy.
    fn found(&self, noisy: usize) {
        if noisy > 0 {
            self.add(NOISY_BAKES, 1);
            self.add(NOISY_INPUTS, noisy as u64);
        }
    }

    /// A wait ended: `held` says how long it took, `cleaned` inputs came clean and `left` did not.
    fn waited(&self, held: &Held, cleaned: usize) {
        self.add(HOLDS, 1);
        self.add(ROUNDS, u64::from(held.rounds));
        self.add(HELD_MS, held.ms);
        self.max(LONGEST_MS, held.ms);
        self.add(CLEANED, cleaned as u64);
    }

    /// `left` inputs go into the bake as noise: it is a bake that ran with noise anyway.
    fn baked_with_noise(&self, left: usize) {
        if left > 0 {
            self.add(NOISE_ANYWAY, 1);
            self.add(LEFT, left as u64);
        }
    }
}

pub(crate) static BOOK: Book = Book::new();

/// An upload recorded in a bake's pass.
pub(crate) struct Input {
    resource: This,
    first: u32,
    staging: Arc<Staging>,
}

thread_local! {
    /// The uploads this thread recorded for the bake it is preparing (`None`: not noting).
    static NOTED: RefCell<Option<Vec<Input>>> = const { RefCell::new(None) };
}

/// A bake's pass is about to record uploads: note them from here on.
pub(crate) fn begin() {
    if watching() {
        NOTED.with(|n| *n.borrow_mut() = Some(Vec::new()));
    }
}

/// An upload of `resource` (from level `first`) was recorded by a bake's pass (`texture::upload_from`).
pub(crate) fn note(resource: This, first: u32, staging: &Arc<Staging>) {
    NOTED.with(|n| {
        if let Some(list) = n.borrow_mut().as_mut() {
            list.push(Input {
                resource,
                first,
                staging: staging.clone(),
            });
        }
    });
}

fn take() -> Vec<Input> {
    NOTED.with(|n| n.borrow_mut().take()).unwrap_or_default()
}

/// A noisy input being watched.
struct Noisy {
    resource: This,
    first: u32,
    at: u64,
    len: u64,
    /// The fingerprint of its memory at the last look.
    print: u64,
}

/// How a wait went.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Held {
    /// The pauses made.
    pub rounds: u32,
    /// The time the wait took by the clock it was given, including the work of its rounds.
    pub ms: u64,
    /// Inputs still noisy at its end.
    pub left: usize,
}

/// Waits while `noisy` inputs are noisy: `round` is called after every pause and says how many still are; the wait
/// ends when none are or `budget_ms` have passed by `now`, checked before each pause (a round's own work can run past
/// it by its own duration; no pause is longer than what is left). `pause(ms)` sleeps.
pub(crate) fn wait_for_fill(
    mut noisy: usize,
    budget_ms: u64,
    step_ms: u64,
    mut now: impl FnMut() -> u64,
    mut pause: impl FnMut(u64),
    mut round: impl FnMut() -> usize,
) -> Held {
    let began = now();
    let step = step_ms.max(1);
    let mut rounds = 0u32;
    while noisy > 0 {
        let spent = now().saturating_sub(began);
        if spent >= budget_ms {
            break;
        }
        pause(step.min(budget_ms - spent));
        rounds += 1;
        noisy = round();
    }
    Held {
        rounds,
        ms: now().saturating_sub(began),
        left: noisy,
    }
}

/// What one bake may wait: its cap, and what the whole run has left of its total (0: none).
pub(crate) fn grant(cap_ms: u64, total_ms: u64, spent_ms: u64) -> u64 {
    cap_ms.min(total_ms.saturating_sub(spent_ms))
}

/// The addresses a wait gave up on: not waited for again by another bake.
static GAVE_UP: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

/// Inputs a bake baked as noise, by address: which bake, and when (`crate::host::now_ms`).
#[derive(Default)]
pub(crate) struct Left {
    map: HashMap<u64, (u64, u64)>,
    /// The ones not remembered for want of room.
    dropped: u64,
}

impl Left {
    pub(crate) fn add(&mut self, at: u64, bake: u64, now: u64) {
        if self.map.len() >= MOST_LEFT && !self.map.contains_key(&at) {
            self.dropped += 1;
            return;
        }
        self.map.entry(at).or_insert((bake, now));
    }

    /// The memory at `at` reads clean at `now`: the bake it was left to, and how long it was noise since.
    pub(crate) fn cleaned(&mut self, at: u64, now: u64) -> Option<(u64, u64)> {
        self.map
            .remove(&at)
            .map(|(bake, since)| (bake, now.saturating_sub(since)))
    }
}

static LEFT_TO_BAKES: Mutex<Option<Left>> = Mutex::new(None);

/// The memory at `at`, which a bake baked as noise, reads as a picture now (`texture::score_source`): the bake's output
/// keeps what it was given; counted, and logged, because this is the case a re-run of the bake would fix.
pub(crate) fn cleaned_later(at: u64, now: u64) {
    if !redo_on() {
        return;
    }
    let found = LEFT_TO_BAKES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|left| left.cleaned(at, now));
    if let Some((bake, lasted_ms)) = found {
        BOOK.add(LATE_CLEANED, 1);
        BOOK.add(LATE_MS, lasted_ms);
        let n = BOOK.get(LATE_CLEANED);
        if crate::mosaic::loud(n) {
            tracing::info!(
                address = format_args!("{at:#x}"),
                bake,
                noise_lasted_ms = lasted_ms,
                nth = n,
                "bakeredo: an input that a decoration bake baked as noise reads as a picture now; the baked output keeps the noise (VICTORY_BAKE_REDO=1 only counts)"
            );
        }
    }
}

/// The bake's submission has run: the inputs its pass noted are scored. With `VICTORY_BAKE_CLEAN_INPUTS=1` the noisy
/// ones are waited for (`gpu` and `list` take the extra uploads of the ones that come clean); with `VICTORY_BAKE_REDO=1`
/// the ones baked as noise are remembered. Call it with `list` closed, executed and reset, before the draw is recorded.
pub(crate) fn after_submit(gpu: &Host, list: &HostList) {
    let inputs = take();
    BOOK.inputs(inputs.len(), crate::mosaic::following());
    let mut noisy: Vec<Noisy> = inputs
        .into_iter()
        .filter(|i| i.staging.noisy())
        .map(|i| {
            let (at, len) = i.staging.memory();
            Noisy {
                resource: i.resource,
                first: i.first,
                at: at as u64,
                len: len as u64,
                print: 0,
            }
        })
        .collect();
    BOOK.found(noisy.len());
    if noisy.is_empty() {
        return;
    }
    // The addresses that go into the bake as noise, whatever the wait does.
    let mut baked_as_noise: Vec<u64> = Vec::new();
    if clean_on() {
        // Not the ones an earlier wait gave up on: that wait was this one's, and the memory did not change.
        let given_up = take_given_up(&mut noisy);
        BOOK.add(SKIPPED, given_up.len() as u64);
        baked_as_noise.extend(given_up);
        let budget = grant(cap_ms(), total_ms(), BOOK.get(HELD_MS));
        if !noisy.is_empty() && budget == 0 {
            BOOK.add(OUT_OF_BUDGET, 1);
        } else if !noisy.is_empty() {
            for n in &mut noisy {
                n.print = crate::texture::fingerprint(n.at, n.len);
            }
            let first = noisy
                .iter()
                .take(3)
                .map(|n| format!("{:#x}/{}", n.at, n.len))
                .collect::<Vec<_>>()
                .join(" ");
            let held_for = noisy.len();
            let held = wait_for_fill(
                held_for,
                budget,
                STEP_MS,
                crate::host::now_ms,
                |ms| std::thread::sleep(std::time::Duration::from_millis(ms)),
                || round(gpu, list, &mut noisy),
            );
            let cleaned = held_for - held.left;
            BOOK.waited(&held, cleaned);
            let nth = BOOK.get(HOLDS);
            if held.left > 0 {
                GAVE_UP
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(HashSet::new)
                    .extend(noisy.iter().map(|n| n.at));
            }
            if crate::mosaic::loud(nth) {
                if held.left > 0 {
                    tracing::warn!(
                        waited_ms = held.ms,
                        rounds = held.rounds,
                        inputs = held_for,
                        cleaned,
                        left = held.left,
                        nth,
                        first = %first,
                        "bakeredo: a decoration bake waited for its noisy inputs and some stayed noise: baked as they are, not waited for again"
                    );
                } else {
                    tracing::info!(
                        waited_ms = held.ms,
                        rounds = held.rounds,
                        inputs = held_for,
                        cleaned,
                        nth,
                        first = %first,
                        "bakeredo: a decoration bake waited for its noisy inputs and they came clean"
                    );
                }
            }
        }
    }
    baked_as_noise.extend(noisy.iter().map(|n| n.at));
    BOOK.baked_with_noise(baked_as_noise.len());
    if redo_on() && !baked_as_noise.is_empty() {
        let bake = BOOK.get(NOISE_ANYWAY);
        let now = crate::host::now_ms();
        let mut guard = LEFT_TO_BAKES.lock().unwrap_or_else(|e| e.into_inner());
        let left = guard.get_or_insert_with(Left::default);
        for at in baked_as_noise {
            left.add(at, bake, now);
        }
    }
}

/// Takes out of `noisy` the inputs an earlier wait gave up on, and returns their addresses.
fn take_given_up(noisy: &mut Vec<Noisy>) -> Vec<u64> {
    let guard = GAVE_UP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gave_up) = guard.as_ref().filter(|set| !set.is_empty()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    noisy.retain(|n| {
        let known = gave_up.contains(&n.at);
        if known {
            out.push(n.at);
        }
        !known
    });
    out
}

/// One look at the inputs still noisy: the ones whose memory changed are uploaded again by an extra synchronous
/// submission and scored; the ones that come clean leave `noisy`. Returns how many are noisy still.
fn round(gpu: &Host, list: &HostList, noisy: &mut Vec<Noisy>) -> usize {
    let mut changed = Vec::new();
    for (i, n) in noisy.iter_mut().enumerate() {
        let print = crate::texture::fingerprint(n.at, n.len);
        if print != n.print {
            n.print = print;
            changed.push(i);
        }
    }
    if changed.is_empty() {
        return noisy.len();
    }
    begin_again();
    // As the pass that first made them: the bake's room for levels, the texture picked by index, exact.
    let _room = crate::resource::bake_room();
    crate::texture::BAKING.set(true);
    crate::texture::PICKING.set(Some(u64::MAX));
    for &i in &changed {
        crate::texture::upload_from(list, noisy[i].resource, noisy[i].first);
    }
    crate::texture::PICKING.set(None);
    crate::texture::BAKING.set(false);
    let _ = crate::residency::take_staging_deferred();
    if list.has_recorded_work() {
        list.close();
        gpu.execute_sync_internal(list);
        list.reset();
    }
    BOOK.add(REDONE, changed.len() as u64);
    let fresh = take();
    let clean: HashSet<usize> = fresh
        .iter()
        .filter(|i| !i.staging.noisy())
        .map(|i| i.resource as usize)
        .collect();
    noisy.retain(|n| !clean.contains(&(n.resource as usize)));
    noisy.len()
}

fn begin_again() {
    NOTED.with(|n| *n.borrow_mut() = Some(Vec::new()));
}

/// The counters line of the memory report.
pub(crate) fn line() -> String {
    let c = |i| BOOK.get(i);
    let late = c(LATE_CLEANED);
    let dropped = LEFT_TO_BAKES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |l| l.dropped);
    format!(
        "VICTORY_BAKE_CLEAN_INPUTS={} (cap {} ms a bake, {} ms in all), VICTORY_BAKE_REDO={} (BAKEREDO), since the start: {} bakes noted {} \
         uploads from title memory; {} bakes found {} of them noisy; {} waits ({} looks, {} ms held in all, the longest {} ms, \
         {} bakes found the budget spent, {} noisy inputs not waited for again); {} inputs uploaded again, {} came clean; \
         {} bakes ran with noise anyway ({} noisy inputs baked as they were); {} of those inputs read as a picture later \
         (the noise lasted {:.1} s on average; {} not remembered for want of room); noisy sources followed at a bake: {} in all, {} at most",
        u8::from(clean_on()),
        cap_ms(),
        total_ms(),
        u8::from(redo_on()),
        c(BAKES),
        c(INPUTS),
        c(NOISY_BAKES),
        c(NOISY_INPUTS),
        c(HOLDS),
        c(ROUNDS),
        c(HELD_MS),
        c(LONGEST_MS),
        c(OUT_OF_BUDGET),
        c(SKIPPED),
        c(REDONE),
        c(CLEANED),
        c(NOISE_ANYWAY),
        c(LEFT),
        late,
        if late == 0 {
            0.0
        } else {
            c(LATE_MS) as f64 / late as f64 / 1e3
        },
        dropped,
        c(FOLLOWED),
        c(FOLLOWED_MAX),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A clock the tests move: `pause` advances it, and so does a round's work.
    struct Clock(Cell<u64>);

    impl Clock {
        fn now(&self) -> u64 {
            self.0.get()
        }
        fn advance(&self, ms: u64) {
            self.0.set(self.0.get() + ms);
        }
    }

    #[test]
    fn a_wait_for_a_fill_that_never_comes_ends_at_its_cap() {
        let clock = Clock(Cell::new(1_000));
        let mut pauses = Vec::new();
        let held = wait_for_fill(
            2,
            150,
            3,
            || clock.now(),
            |ms| {
                pauses.push(ms);
                clock.advance(ms);
            },
            || 2,
        );
        assert_eq!(
            held,
            Held {
                rounds: 50,
                ms: 150,
                left: 2
            }
        );
        assert_eq!(pauses.iter().sum::<u64>(), 150);
        assert!(pauses.iter().all(|&p| p <= 3));
    }

    #[test]
    fn the_work_of_a_round_counts_against_the_cap_and_the_last_pause_is_cut() {
        let clock = Clock(Cell::new(0));
        let mut pauses = Vec::new();
        // Each round takes 40 ms of its own: 3 + 40 per turn, so the cap of 100 is met in three turns.
        let held = wait_for_fill(
            1,
            100,
            3,
            || clock.now(),
            |ms| {
                pauses.push(ms);
                clock.advance(ms);
            },
            || {
                clock.advance(40);
                1
            },
        );
        assert_eq!(held.rounds, 3);
        assert_eq!(held.left, 1);
        assert_eq!(pauses, vec![3, 3, 3]);
        // The overshoot is one round's work at most.
        assert!(held.ms <= 100 + 40, "{held:?}");
    }

    #[test]
    fn a_fill_that_arrives_ends_the_wait_at_once() {
        let clock = Clock(Cell::new(0));
        let mut rounds = 0;
        let held = wait_for_fill(
            3,
            1_000,
            3,
            || clock.now(),
            |ms| clock.advance(ms),
            || {
                rounds += 1;
                // Two come clean at the second look, the last at the fourth.
                match rounds {
                    1 => 3,
                    2 | 3 => 1,
                    _ => 0,
                }
            },
        );
        assert_eq!(
            held,
            Held {
                rounds: 4,
                ms: 12,
                left: 0
            }
        );
    }

    #[test]
    fn nothing_noisy_or_no_budget_makes_no_pause() {
        let clock = Clock(Cell::new(5));
        let none = wait_for_fill(
            0,
            150,
            3,
            || clock.now(),
            |_| panic!("paused"),
            || panic!("looked"),
        );
        assert_eq!(
            none,
            Held {
                rounds: 0,
                ms: 0,
                left: 0
            }
        );
        let broke = wait_for_fill(
            4,
            0,
            3,
            || clock.now(),
            |_| panic!("paused"),
            || panic!("looked"),
        );
        assert_eq!(
            broke,
            Held {
                rounds: 0,
                ms: 0,
                left: 4
            }
        );
        // A step of zero is one millisecond, not a spin.
        let mut pauses = 0;
        let held = wait_for_fill(
            1,
            3,
            0,
            || clock.now(),
            |ms| {
                pauses += 1;
                clock.advance(ms);
            },
            || 1,
        );
        assert_eq!((pauses, held.ms), (3, 3));
    }

    #[test]
    fn the_run_total_bounds_the_waits_of_all_bakes() {
        assert_eq!(grant(150, 4_000, 0), 150);
        assert_eq!(grant(150, 4_000, 3_900), 100);
        assert_eq!(grant(150, 4_000, 4_000), 0);
        assert_eq!(grant(150, 4_000, 9_999), 0);
        // A total below the cap is the cap.
        assert_eq!(grant(150, 60, 0), 60);
        // Waits that each take their whole grant stop after total / cap bakes.
        let (mut spent, mut waits) = (0, 0);
        while grant(150, 4_000, spent) > 0 {
            spent += grant(150, 4_000, spent);
            waits += 1;
        }
        assert_eq!((waits, spent), (27, 4_000));
    }

    #[test]
    fn the_counters_say_waits_held_time_cleaned_and_bakes_that_ran_with_noise() {
        let book = Book::new();
        // Bake 1: 40 uploads, 3 noisy, waited 21 ms, 2 came clean, 1 did not.
        book.inputs(40, 5);
        book.found(3);
        book.waited(
            &Held {
                rounds: 7,
                ms: 21,
                left: 1,
            },
            2,
        );
        book.baked_with_noise(1);
        // Bake 2: 10 uploads, all clean.
        book.inputs(10, 2);
        book.found(0);
        book.baked_with_noise(0);
        // Bake 3: no uploads (the pass found nothing due).
        book.inputs(0, 9);
        // Bake 4: 5 uploads, 2 noisy, waited the cap, none came clean.
        book.inputs(5, 1);
        book.found(2);
        book.waited(
            &Held {
                rounds: 50,
                ms: 150,
                left: 2,
            },
            0,
        );
        book.baked_with_noise(2);
        assert_eq!(book.get(BAKES), 3);
        assert_eq!(book.get(INPUTS), 55);
        assert_eq!(book.get(NOISY_BAKES), 2);
        assert_eq!(book.get(NOISY_INPUTS), 5);
        assert_eq!(book.get(HOLDS), 2);
        assert_eq!(book.get(ROUNDS), 57);
        assert_eq!(book.get(HELD_MS), 171);
        assert_eq!(book.get(LONGEST_MS), 150);
        assert_eq!(book.get(CLEANED), 2);
        assert_eq!(book.get(NOISE_ANYWAY), 2);
        assert_eq!(book.get(LEFT), 3);
        assert_eq!(book.get(FOLLOWED), 17);
        assert_eq!(book.get(FOLLOWED_MAX), 9);
    }

    #[test]
    fn an_input_left_to_a_bake_is_told_once_when_it_reads_clean_and_the_book_is_bounded() {
        let mut left = Left::default();
        left.add(0x7000_0000_0000, 3, 1_000);
        // A second bake with the same input does not move the first.
        left.add(0x7000_0000_0000, 4, 2_000);
        assert_eq!(left.cleaned(0x7000_0000_0000, 9_000), Some((3, 8_000)));
        assert_eq!(left.cleaned(0x7000_0000_0000, 9_500), None);
        assert_eq!(left.cleaned(0x7000_0000_1000, 9_500), None);
        for i in 0..MOST_LEFT as u64 + 5 {
            left.add(0x7100_0000_0000 + i * 0x1000, 1, 0);
        }
        assert_eq!(left.map.len(), MOST_LEFT);
        assert_eq!(left.dropped, 5);
        // Known ones still count when the book is full.
        assert!(left.cleaned(0x7100_0000_0000, 5).is_some());
    }

    #[test]
    fn the_variables_are_numbers_or_the_default() {
        assert_eq!(ms_of(None, 150), 150);
        assert_eq!(ms_of(Some(" 40 "), 150), 40);
        assert_eq!(ms_of(Some("0"), 150), 0);
        assert_eq!(ms_of(Some("soon"), 150), 150);
    }
}

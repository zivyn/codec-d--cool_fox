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
//! The wait leaves what it uploads as the bake's own pass leaves it: every texture it uploads again is moved back to the
//! shader-resource state in the same extra list (`readable`'s `ensure_state`), since the bake's draw, which names no
//! texture in a table, relies on that state. A source that reads clean is not let go at once: it stays watched until its
//! memory has not moved for one more look (a half-filled one scores as a picture and is still being written). The
//! watch's baseline is the fingerprint taken at the detile that scored it, not after the submission. Sources already
//! noisy for longer than a second (static: mip tails, dead views) are not waited for, and an address a wait gave up on is
//! not waited for again until it reads clean. The title resource of each watched input is held with an extra reference
//! for the wait, so the pointer cannot be recycled while the thread sleeps.
//!
//! Two budgets (BAKEREDOC): the bakes before the cutscene's entry run behind the loading card, so a wait there costs load
//! time only (`VICTORY_BAKE_CLEAN_PRE_MS` 300 a bake, `VICTORY_BAKE_CLEAN_PRE_TOTAL_MS` 8000); after it the budgets are
//! the visible-stutter ones (100 and 3000). The entry is the first pass over the heap's buffer views that takes 500 ms or
//! more ([`entered`], `draw.rs`: the line "buffer views of the heap made ready"), the signal BAKE6 and PREBAKE1 measured
//! the entry by; it is logged once. The counters, the budget logs and the "ran with noise" lines say which stage they are.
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
/// Before the cutscene's entry (the loading card is up: a wait costs load time only): the longest one bake waits (ms),
/// and what all of them wait together (ms), if the variables say nothing.
const PRE_CAP_MS: u64 = 300;
const PRE_TOTAL_MS: u64 = 8000;
/// The entry: the first pass over the heap's buffer views (`draw.rs`, the line "buffer views of the heap made ready")
/// that takes this long (ms), which is how PREBAKE1 and BAKE6 find the entry of a run.
const ENTRY_PASS_MS: u64 = 500;
/// A source that `crate::mosaic` has followed as noise for longer than this (ms) is static: not waited for.
const STATIC_MS: u64 = 1000;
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

/// `VICTORY_BAKE_CLEAN_PRE_MS`: the longest one bake waits before the entry.
fn pre_cap_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        ms_of(
            std::env::var("VICTORY_BAKE_CLEAN_PRE_MS").ok().as_deref(),
            PRE_CAP_MS,
        )
    })
}

/// `VICTORY_BAKE_CLEAN_PRE_TOTAL_MS`: what all bakes before the entry wait together.
fn pre_total_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        ms_of(
            std::env::var("VICTORY_BAKE_CLEAN_PRE_TOTAL_MS")
                .ok()
                .as_deref(),
            PRE_TOTAL_MS,
        )
    })
}

/// Before or after the cutscene's entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Pre,
    Post,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::Pre => "pre-entry",
            Stage::Post => "post-entry",
        }
    }
}

/// The cap of one bake and the total of all, for a stage, from the four numbers the variables give.
pub(crate) fn limits_of(stage: Stage, pre: (u64, u64), post: (u64, u64)) -> (u64, u64) {
    match stage {
        Stage::Pre => pre,
        Stage::Post => post,
    }
}

fn limits(stage: Stage) -> (u64, u64) {
    limits_of(
        stage,
        (pre_cap_ms(), pre_total_ms()),
        (cap_ms(), total_ms()),
    )
}

/// When the entry was seen (`crate::host::now_ms`, never 0 once seen).
pub(crate) struct Entry {
    at: AtomicU64,
}

impl Entry {
    pub(crate) const fn new() -> Self {
        Self {
            at: AtomicU64::new(0),
        }
    }

    /// A pass over the heap's buffer views took `pass_ms` ending at `now`: true the first time one took
    /// [`ENTRY_PASS_MS`] or more, which is the entry.
    pub(crate) fn note(&self, now: u64, pass_ms: u64) -> bool {
        pass_ms >= ENTRY_PASS_MS
            && self
                .at
                .compare_exchange(0, now.max(1), Relaxed, Relaxed)
                .is_ok()
    }

    pub(crate) fn seen(&self) -> Option<u64> {
        Some(self.at.load(Relaxed)).filter(|&at| at != 0)
    }
}

static ENTRY: Entry = Entry::new();

/// Where the run is now.
fn stage() -> Stage {
    if ENTRY.seen().is_some() {
        Stage::Post
    } else {
        Stage::Pre
    }
}

/// The counters of the bakes before and after the entry.
static PRE_BOOK: Book = Book::new();
static POST_BOOK: Book = Book::new();

fn book_of(stage: Stage) -> &'static Book {
    match stage {
        Stage::Pre => &PRE_BOOK,
        Stage::Post => &POST_BOOK,
    }
}

/// A pass over the heap's buffer views took `ms` (`draw.rs`): the first of 500 ms or more is the cutscene's entry (the
/// loading card's last frame; the bakes before it run behind the card), said once. The signal is the one PREBAKE1 and BAKE6
/// measured the entry by in 11 rows; the first 3D frame (the upscaler's first call) comes 3 s after it.
pub(crate) fn entered(slots: usize, views: u32, ms: u64) {
    if !watching() {
        return;
    }
    let now = crate::host::now_ms();
    if ENTRY.note(now, ms) {
        tracing::info!(
            at_ms = now,
            slots,
            views,
            pass_ms = ms,
            pre_entry_bakes = PRE_BOOK.get(BAKES),
            pre_entry_noisy_bakes = PRE_BOOK.get(NOISY_BAKES),
            pre_entry_held_ms = PRE_BOOK.get(HELD_MS),
            "bakeredo: the entry: the first heap pass of 500 ms or more; the bakes from here on are post-entry (VICTORY_BAKE_CLEAN_MS / _TOTAL_MS), the ones before were pre-entry (VICTORY_BAKE_CLEAN_PRE_MS / _PRE_TOTAL_MS)"
        );
    }
}

/// The counters. One instance for each stage of the run; the tests make their own.
pub(crate) struct Book {
    c: [AtomicU64; 27],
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
/// Bakes whose wait ended with every input clean / with some still noise.
pub(crate) const BAKES_CLEAN: usize = 18;
pub(crate) const BAKES_FAILED: usize = 19;
/// Inputs not waited for because the book had followed them as noise for over a second.
pub(crate) const STATIC: usize = 20;
/// Bakes that ran with noise anyway whose noisy inputs were all given-up or static ones (not waited for).
pub(crate) const FALSE_ONLY: usize = 21;
/// The bake (count of bakes that noted uploads) and the time (ms) at which the run's budget was first found spent.
pub(crate) const BUDGET_BAKE: usize = 22;
pub(crate) const BUDGET_AT_MS: usize = 23;
/// Inputs that left the watch after a clean score and one look with the memory not moved.
pub(crate) const SETTLED: usize = 24;
/// The most bytes of one noisy source baked as it was, and its score in thousandths.
pub(crate) const LARGEST_BYTES: usize = 25;
pub(crate) const LARGEST_SCORE: usize = 26;

/// A noisy input a bake went on with.
#[derive(Clone, Debug)]
pub(crate) struct Baked {
    pub at: u64,
    pub len: u64,
    pub score: f32,
    /// Not waited for: given up on before, or static.
    pub skipped: bool,
}

impl Book {
    pub(crate) const fn new() -> Self {
        Self {
            c: [const { AtomicU64::new(0) }; 27],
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

    /// A wait ended: `held` says how long it took, `cleaned` inputs came clean, and `failed` stayed noise.
    fn waited(&self, held: &Held, cleaned: usize, failed: usize) {
        self.add(HOLDS, 1);
        self.add(ROUNDS, u64::from(held.rounds));
        self.add(HELD_MS, held.ms);
        self.max(LONGEST_MS, held.ms);
        self.add(CLEANED, cleaned as u64);
        self.add(
            if failed == 0 {
                BAKES_CLEAN
            } else {
                BAKES_FAILED
            },
            1,
        );
    }

    /// The bake goes on with `baked` noisy inputs: it is a bake that ran with noise anyway.
    fn baked_with_noise(&self, baked: &[Baked]) {
        if baked.is_empty() {
            return;
        }
        self.add(NOISE_ANYWAY, 1);
        self.add(LEFT, baked.len() as u64);
        if baked.iter().all(|b| b.skipped) {
            self.add(FALSE_ONLY, 1);
        }
        if let Some(largest) = baked.iter().max_by_key(|b| b.len) {
            let was = self.c[LARGEST_BYTES].fetch_max(largest.len, Relaxed);
            if largest.len > was {
                self.c[LARGEST_SCORE].store((largest.score * 1000.0) as u64, Relaxed);
            }
        }
    }

    /// The run's budget of waiting (`total_ms`) is spent at `spent_ms`: true the first time, which records the bake
    /// and the time.
    fn budget_spent(&self, spent_ms: u64, total_ms: u64, now: u64) -> bool {
        if spent_ms < total_ms
            || self.c[BUDGET_BAKE]
                .compare_exchange(0, self.get(BAKES).max(1), Relaxed, Relaxed)
                .is_err()
        {
            return false;
        }
        self.c[BUDGET_AT_MS].store(now.max(1), Relaxed);
        true
    }
}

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
        begin_again();
    }
}

fn begin_again() {
    NOTED.with(|n| *n.borrow_mut() = Some(Vec::new()));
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

/// A reference held on a title resource while the wait sleeps: the object cannot be freed and its address reused by
/// another texture meanwhile.
struct Kept(This);

impl Kept {
    fn new(resource: This) -> Option<Self> {
        if resource.is_null() {
            return None;
        }
        crate::object::add_ref(resource);
        Some(Self(resource))
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        crate::resource::release_ref(self.0);
    }
}

/// Where a watched input is: noisy at its last score, or clean at it and settling (watched until its memory has not
/// moved for one more look).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Noisy,
    Settling,
}

/// A noisy input being watched.
struct Noisy {
    resource: This,
    _keep: Option<Kept>,
    first: u32,
    at: u64,
    len: u64,
    score: f32,
    /// The fingerprint of its memory at the last look (at first: the one taken at the detile that scored it; 0: none).
    print: u64,
    phase: Phase,
}

impl Noisy {
    fn key(&self) -> usize {
        self.resource as usize
    }
}

/// How a wait went.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Held {
    /// The pauses made.
    pub rounds: u32,
    /// The time the wait took by the clock it was given, including the work of its rounds.
    pub ms: u64,
    /// Inputs still watched at its end (noisy or settling).
    pub left: usize,
}

/// Waits while `noisy` inputs are watched: `round` is called after every pause and says how many still are; the wait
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

/// The addresses a wait gave up on: not waited for again by another bake until they read clean.
static GAVE_UP: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

/// Inputs a bake baked as noise, by address: which bake, and when (`crate::host::now_ms`).
#[derive(Default)]
pub(crate) struct Left {
    map: HashMap<u64, (u64, u64, Stage)>,
    /// The ones not remembered for want of room.
    dropped: u64,
}

impl Left {
    pub(crate) fn add(&mut self, at: u64, bake: u64, now: u64, stage: Stage) {
        if self.map.len() >= MOST_LEFT && !self.map.contains_key(&at) {
            self.dropped += 1;
            return;
        }
        self.map.entry(at).or_insert((bake, now, stage));
    }

    /// The memory at `at` reads clean at `now`: the bake it was left to, how long it was noise since, and the stage the
    /// bake was in.
    pub(crate) fn cleaned(&mut self, at: u64, now: u64) -> Option<(u64, u64, Stage)> {
        self.map
            .remove(&at)
            .map(|(bake, since, stage)| (bake, now.saturating_sub(since), stage))
    }
}

static LEFT_TO_BAKES: Mutex<Option<Left>> = Mutex::new(None);

/// The memory at `at`, which was noise, reads as a picture now (`texture::score_source`): a wait that gave up on it
/// takes it off its list; and with `VICTORY_BAKE_REDO=1`, if a bake baked it as noise, that bake's output keeps what it
/// was given: counted, and logged, because this is the case a re-run of the bake would fix.
pub(crate) fn cleaned_later(at: u64, now: u64) {
    if clean_on()
        && let Some(set) = GAVE_UP.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        set.remove(&at);
    }
    if !redo_on() {
        return;
    }
    let found = LEFT_TO_BAKES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|left| left.cleaned(at, now));
    if let Some((bake, lasted_ms, stage)) = found {
        let book = book_of(stage);
        book.add(LATE_CLEANED, 1);
        book.add(LATE_MS, lasted_ms);
        let n = book.get(LATE_CLEANED);
        if crate::mosaic::loud(n) {
            tracing::info!(
                address = format_args!("{at:#x}"),
                stage = stage.name(),
                bake,
                noise_lasted_ms = lasted_ms,
                nth = n,
                "bakeredo: an input that a decoration bake baked as noise reads as a picture now; the baked output keeps the noise (VICTORY_BAKE_REDO=1 only counts)"
            );
        }
    }
}

/// What `look` needs of the card and the list: the real one is [`Real`], the tests' is a model.
trait Recorder {
    /// The fingerprint of the memory of an input.
    fn fingerprint(&mut self, n: &Noisy) -> u64;
    /// An extra list of uploads begins.
    fn start(&mut self);
    /// Records the upload of an input.
    fn copy_in(&mut self, n: &Noisy);
    /// Leaves the input readable by the bake's draw (the pass's `readable` does).
    fn make_readable(&mut self, n: &Noisy);
    /// Submits the extra list and waits; for each input uploaded (by `Noisy::key`): whether it scored as noise.
    fn run(&mut self) -> Vec<(usize, bool)>;
}

/// The real thing: the bake's own list, on the card.
struct Real<'a> {
    gpu: &'a Host,
    list: &'a HostList,
    room: Option<crate::resource::BakeRoom>,
}

impl Recorder for Real<'_> {
    fn fingerprint(&mut self, n: &Noisy) -> u64 {
        crate::texture::fingerprint(n.at, n.len)
    }

    fn start(&mut self) {
        begin_again();
        // As the pass that first made them: the bake's room for levels, the texture picked by index, exact.
        self.room = Some(crate::resource::bake_room());
        crate::texture::BAKING.set(true);
        crate::texture::PICKING.set(Some(u64::MAX));
    }

    fn copy_in(&mut self, n: &Noisy) {
        crate::texture::upload_from(self.list, n.resource, n.first);
    }

    fn make_readable(&mut self, n: &Noisy) {
        crate::list::ensure_state(self.list, n.resource, crate::draw::SHADER_RESOURCE);
    }

    fn run(&mut self) -> Vec<(usize, bool)> {
        crate::texture::PICKING.set(None);
        crate::texture::BAKING.set(false);
        self.room = None;
        let _ = crate::residency::take_staging_deferred();
        if self.list.has_recorded_work() {
            self.list.close();
            self.gpu.execute_sync_internal(self.list);
            self.list.reset();
        }
        take()
            .iter()
            .map(|i| (i.resource as usize, i.staging.noisy()))
            .collect()
    }
}

/// One look at the inputs still watched. The ones whose memory changed are uploaded again by an extra synchronous
/// submission (each left readable, as the pass leaves it) and scored: noisy still, or clean and settling. A settling one
/// whose memory has not moved since the last look leaves the watch. Returns how many are watched still.
fn look(rec: &mut impl Recorder, noisy: &mut Vec<Noisy>, book: &Book) -> usize {
    let mut changed: Vec<usize> = Vec::new();
    for (i, n) in noisy.iter_mut().enumerate() {
        let print = rec.fingerprint(n);
        if print != n.print {
            n.print = print;
            changed.push(i);
        }
    }
    let settled: Vec<usize> = (0..noisy.len())
        .filter(|i| noisy[*i].phase == Phase::Settling && !changed.contains(i))
        .collect();
    if !changed.is_empty() {
        rec.start();
        for &i in &changed {
            rec.copy_in(&noisy[i]);
            rec.make_readable(&noisy[i]);
        }
        let scored = rec.run();
        book.add(REDONE, changed.len() as u64);
        for &i in &changed {
            if let Some(&(_, is_noisy)) = scored.iter().find(|(key, _)| *key == noisy[i].key()) {
                noisy[i].phase = if is_noisy {
                    Phase::Noisy
                } else {
                    Phase::Settling
                };
            }
        }
    }
    book.add(SETTLED, settled.len() as u64);
    let mut at = 0;
    noisy.retain(|_| {
        let keep = !settled.contains(&at);
        at += 1;
        keep
    });
    noisy.len()
}

/// The bake's submission has run: the inputs its pass noted are scored. With `VICTORY_BAKE_CLEAN_INPUTS=1` the noisy
/// ones are waited for (`gpu` and `list` take the extra uploads of the ones that come clean); with `VICTORY_BAKE_REDO=1`
/// the ones baked as noise are remembered. Call it with `list` closed, executed and reset, before the draw is recorded.
pub(crate) fn after_submit(gpu: &Host, list: &HostList) {
    if !watching() {
        return;
    }
    let stage = stage();
    let book = book_of(stage);
    let inputs = take();
    book.inputs(inputs.len(), crate::mosaic::following());
    let mut noisy: Vec<Noisy> = inputs
        .into_iter()
        .filter(|i| i.staging.noisy())
        .map(|i| {
            let (at, len) = i.staging.memory();
            Noisy {
                resource: i.resource,
                _keep: None,
                first: i.first,
                at: at as u64,
                len: len as u64,
                score: i.staging.noisy_score(),
                print: i.staging.noisy_print(),
                phase: Phase::Noisy,
            }
        })
        .collect();
    book.found(noisy.len());
    if noisy.is_empty() {
        return;
    }
    let now = crate::host::now_ms();
    // The inputs the bake goes on with as noise, whatever the wait does.
    let mut baked: Vec<Baked> = Vec::new();
    if clean_on() {
        baked.extend(set_aside(&mut noisy, now, book));
        let (cap, total) = limits(stage);
        let budget = grant(cap, total, book.get(HELD_MS));
        if !noisy.is_empty() && budget == 0 {
            book.add(OUT_OF_BUDGET, 1);
            note_budget_spent(book, stage, total, now);
        } else if !noisy.is_empty() {
            for n in &mut noisy {
                n._keep = Kept::new(n.resource);
                if n.print == 0 {
                    n.print = crate::texture::fingerprint(n.at, n.len);
                }
            }
            let first = noisy
                .iter()
                .take(3)
                .map(|n| format!("{:#x}/{}/{:.2}", n.at, n.len, n.score))
                .collect::<Vec<_>>()
                .join(" ");
            let held_for = noisy.len();
            let mut real = Real {
                gpu,
                list,
                room: None,
            };
            let held = wait_for_fill(
                held_for,
                budget,
                STEP_MS,
                crate::host::now_ms,
                |ms| std::thread::sleep(std::time::Duration::from_millis(ms)),
                || look(&mut real, &mut noisy, book),
            );
            // (A source that was clean at its last score and settling when the cap came counts as clean.)
            noisy.retain(|n| n.phase == Phase::Noisy);
            let failed = noisy.len();
            let cleaned = held_for - failed;
            book.waited(&held, cleaned, failed);
            let nth = book.get(HOLDS);
            if failed > 0 {
                GAVE_UP
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(HashSet::new)
                    .extend(noisy.iter().map(|n| n.at));
            }
            if book.get(HELD_MS) >= total {
                note_budget_spent(book, stage, total, now);
            }
            if crate::mosaic::loud(nth) {
                if failed > 0 {
                    tracing::warn!(
                        stage = stage.name(),
                        bake_in_stage = book.get(BAKES),
                        waited_ms = held.ms,
                        rounds = held.rounds,
                        watched_at_the_end = held.left,
                        inputs = held_for,
                        cleaned,
                        failed,
                        nth,
                        first = %first,
                        "bakeredo: a decoration bake waited for its noisy inputs and some stayed noise: baked as they are, not waited for again"
                    );
                } else {
                    tracing::info!(
                        stage = stage.name(),
                        bake_in_stage = book.get(BAKES),
                        waited_ms = held.ms,
                        rounds = held.rounds,
                        watched_at_the_end = held.left,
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
    baked.extend(noisy.iter().map(|n| Baked {
        at: n.at,
        len: n.len,
        score: n.score,
        skipped: false,
    }));
    book.baked_with_noise(&baked);
    if let Some(largest) = baked.iter().max_by_key(|b| b.len) {
        let nth = book.get(NOISE_ANYWAY);
        if crate::mosaic::loud(nth) {
            let all_skipped = baked.iter().all(|b| b.skipped);
            tracing::info!(
                stage = stage.name(),
                bake_in_stage = book.get(BAKES),
                inputs = baked.len(),
                skipped = baked.iter().filter(|b| b.skipped).count(),
                all_skipped,
                largest_bytes = largest.len,
                largest_score = f64::from(largest.score),
                largest_address = format_args!("{:#x}", largest.at),
                nth,
                "bakeredo: a decoration bake ran with noisy inputs (stage: before or after the entry; the largest source is named; skipped = not waited for: given up before or static)"
            );
        }
    }
    if redo_on() && !baked.is_empty() {
        let bake = book.get(NOISE_ANYWAY);
        let mut guard = LEFT_TO_BAKES.lock().unwrap_or_else(|e| e.into_inner());
        let left = guard.get_or_insert_with(Left::default);
        for b in baked {
            left.add(b.at, bake, now, stage);
        }
    }
}

/// Takes out of `noisy` the inputs not worth waiting for: an address an earlier wait gave up on, and a source that
/// `crate::mosaic` has followed as noise for over [`STATIC_MS`] (it did not change in all that time: a mip tail, a dead
/// view). They go into the bake as they are; they are counted apart.
fn set_aside(noisy: &mut Vec<Noisy>, now: u64, book: &Book) -> Vec<Baked> {
    let given_up: Vec<bool> = {
        let guard = GAVE_UP.lock().unwrap_or_else(|e| e.into_inner());
        noisy
            .iter()
            .map(|n| guard.as_ref().is_some_and(|set| set.contains(&n.at)))
            .collect()
    };
    let mut aside = Vec::new();
    for (n, given_up) in std::mem::take(noisy).into_iter().zip(given_up) {
        let stale =
            !given_up && crate::mosaic::noisy_for(n.at, now).is_some_and(|age| age > STATIC_MS);
        if given_up || stale {
            book.add(if given_up { SKIPPED } else { STATIC }, 1);
            aside.push(Baked {
                at: n.at,
                len: n.len,
                score: n.score,
                skipped: true,
            });
        } else {
            noisy.push(n);
        }
    }
    aside
}

/// The run's waiting budget is spent: said once, with the bake and the time.
fn note_budget_spent(book: &Book, stage: Stage, total: u64, now: u64) {
    if book.budget_spent(book.get(HELD_MS), total, now) {
        tracing::info!(
            stage = stage.name(),
            bake_in_stage = book.get(BUDGET_BAKE),
            at_ms = book.get(BUDGET_AT_MS),
            held_ms = book.get(HELD_MS),
            waits = book.get(HOLDS),
            noisy_bakes = book.get(NOISY_BAKES),
            "bakeredo: the budget of waiting of this stage is spent: the bakes after this one are not waited for in it"
        );
    }
}

/// The counters of one stage, for the memory line.
fn section(c: &dyn Fn(usize) -> u64, cap: u64, total: u64, dropped: u64) -> String {
    let late = c(LATE_CLEANED);
    let budget = match c(BUDGET_BAKE) {
        0 => "not spent".to_owned(),
        bake => format!(
            "spent at bake {bake}, {:.1} s into the run",
            c(BUDGET_AT_MS) as f64 / 1e3
        ),
    };
    format!(
        "cap {cap} ms a bake, {total} ms in all, {budget}: {} bakes noted {} uploads from title memory; {} bakes found {} of them noisy; \
         {} waits ({} looks, {} ms held in all, the longest {} ms): {} bakes fully cleaned, {} bakes whose wait failed, {} bakes found the \
         budget spent; not waited for: {} inputs given up on before, {} static (noisy for over {} ms); {} inputs uploaded again, {} came \
         clean, {} left the watch after a stable look; {} bakes ran with noise anyway ({} noisy inputs baked as they were; {} of those bakes \
         had only given-up or static ones; the largest source baked as it was: {} bytes, score {:.2}); {} of those inputs read as a picture \
         later (the noise lasted {:.1} s on average; {} not remembered for want of room); noisy sources followed at a bake: {} in all, {} at most",
        c(BAKES),
        c(INPUTS),
        c(NOISY_BAKES),
        c(NOISY_INPUTS),
        c(HOLDS),
        c(ROUNDS),
        c(HELD_MS),
        c(LONGEST_MS),
        c(BAKES_CLEAN),
        c(BAKES_FAILED),
        c(OUT_OF_BUDGET),
        c(SKIPPED),
        c(STATIC),
        STATIC_MS,
        c(REDONE),
        c(CLEANED),
        c(SETTLED),
        c(NOISE_ANYWAY),
        c(LEFT),
        c(FALSE_ONLY),
        c(LARGEST_BYTES),
        c(LARGEST_SCORE) as f64 / 1e3,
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

/// The counters line of the memory report.
pub(crate) fn line() -> String {
    let dropped = LEFT_TO_BAKES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |l| l.dropped);
    let entry = match ENTRY.seen() {
        None => "the entry not seen yet".to_owned(),
        Some(at) => format!(
            "the entry seen at {:.1} s of the clock (the first heap pass of 500 ms or more)",
            at as f64 / 1e3
        ),
    };
    let (pre, post) = (limits(Stage::Pre), limits(Stage::Post));
    format!(
        "VICTORY_BAKE_CLEAN_INPUTS={}, VICTORY_BAKE_REDO={} (BAKEREDO), {entry}; PRE-ENTRY bakes (behind the loading card): {}; POST-ENTRY bakes: {}",
        u8::from(clean_on()),
        u8::from(redo_on()),
        section(&|i| PRE_BOOK.get(i), pre.0, pre.1, dropped),
        section(&|i| POST_BOOK.get(i), post.0, post.1, 0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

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
        assert_eq!(grant(150, 60, 0), 60);
        let (mut spent, mut waits) = (0, 0);
        while grant(150, 4_000, spent) > 0 {
            spent += grant(150, 4_000, spent);
            waits += 1;
        }
        assert_eq!((waits, spent), (27, 4_000));
    }

    /// The card and the list as a model: a texture's state as the list leaves it, what was recorded, what scores as noise.
    #[derive(Default)]
    struct Model {
        /// What the memory of each input reads as now (the fingerprint).
        prints: HashMap<usize, u64>,
        /// What each input scores as when it is uploaded now.
        noisy: HashMap<usize, bool>,
        /// The state of each texture after the last list.
        states: HashMap<usize, u32>,
        recorded: Vec<usize>,
        started: u32,
        ran: u32,
        uploads: Vec<usize>,
        /// A hook the test runs at every look (the clock moving).
        tick: Option<Box<dyn FnMut(&mut HashMap<usize, u64>)>>,
    }

    const COPY_DEST: u32 = 0x400;

    impl Recorder for Model {
        fn fingerprint(&mut self, n: &Noisy) -> u64 {
            if let Some(tick) = self.tick.as_mut() {
                tick(&mut self.prints);
            }
            self.prints[&n.key()]
        }
        fn start(&mut self) {
            self.started += 1;
        }
        fn copy_in(&mut self, n: &Noisy) {
            // `upload_from` leaves the texture in the copy destination state.
            self.states.insert(n.key(), COPY_DEST);
            self.recorded.push(n.key());
        }
        fn make_readable(&mut self, n: &Noisy) {
            // `ensure_state` moves a texture the list used, and only that.
            if self.recorded.contains(&n.key()) {
                self.states.insert(n.key(), crate::draw::SHADER_RESOURCE);
            }
        }
        fn run(&mut self) -> Vec<(usize, bool)> {
            self.ran += 1;
            let done: Vec<usize> = self.recorded.drain(..).collect();
            self.uploads.extend(&done);
            done.into_iter().map(|k| (k, self.noisy[&k])).collect()
        }
    }

    fn input(key: usize, print: u64) -> Noisy {
        Noisy {
            resource: key as This,
            _keep: None,
            first: 0,
            at: 0x7000_0000_0000 + key as u64 * 0x10000,
            len: 700_416,
            score: 0.49,
            print,
            phase: Phase::Noisy,
        }
    }

    #[test]
    fn an_input_uploaded_again_is_left_readable_not_in_the_copy_destination_state() {
        let book = Book::new();
        let mut model = Model::default();
        model.prints.extend([(1, 11), (2, 22), (3, 33)]);
        model.noisy.extend([(1, false), (2, true), (3, false)]);
        // 1 and 2 changed since the baseline, 3 did not.
        let mut noisy = vec![input(1, 10), input(2, 20), input(3, 33)];
        look(&mut model, &mut noisy, &book);
        assert_eq!((model.started, model.ran), (1, 1));
        assert_eq!(model.uploads, vec![1, 2]);
        // Every texture the extra list uploaded ends in the shader-resource state, the one the bake's draw reads it in.
        for key in [1, 2] {
            assert_eq!(
                model.states[&key],
                crate::draw::SHADER_RESOURCE,
                "texture {key}"
            );
        }
        assert!(
            !model.states.contains_key(&3),
            "an unchanged input is not touched"
        );
        assert!(model.states.values().all(|&s| s != COPY_DEST));
        assert_eq!(book.get(REDONE), 2);
    }

    #[test]
    fn an_input_that_scores_clean_settles_and_leaves_after_one_look_with_the_memory_still() {
        let book = Book::new();
        let mut model = Model::default();
        model.prints.insert(1, 11);
        model.noisy.insert(1, false);
        let mut noisy = vec![input(1, 10)];
        // The first look sees the fill and scores clean: still watched.
        assert_eq!(look(&mut model, &mut noisy, &book), 1);
        assert_eq!(noisy[0].phase, Phase::Settling);
        // The second finds the memory as it was: it leaves.
        assert_eq!(look(&mut model, &mut noisy, &book), 0);
        assert_eq!(model.uploads, vec![1]);
        assert_eq!(book.get(SETTLED), 1);
    }

    #[test]
    fn a_half_filled_input_that_moves_again_is_uploaded_and_scored_again() {
        let book = Book::new();
        let mut model = Model::default();
        model.prints.insert(1, 11);
        model.noisy.insert(1, false);
        let mut noisy = vec![input(1, 10)];
        // Looks 1: half a picture scores clean; 2: the title writes on, the whole now scores noisy (a trap of the
        // verdict); 3: and again, clean; 4: still.
        assert_eq!(look(&mut model, &mut noisy, &book), 1);
        model.prints.insert(1, 12);
        model.noisy.insert(1, true);
        assert_eq!(look(&mut model, &mut noisy, &book), 1);
        assert_eq!(noisy[0].phase, Phase::Noisy);
        model.prints.insert(1, 13);
        model.noisy.insert(1, false);
        assert_eq!(look(&mut model, &mut noisy, &book), 1);
        assert_eq!(noisy[0].phase, Phase::Settling);
        assert_eq!(look(&mut model, &mut noisy, &book), 0);
        assert_eq!(model.uploads, vec![1, 1, 1]);
        assert!(
            model
                .states
                .values()
                .all(|&s| s == crate::draw::SHADER_RESOURCE)
        );
    }

    #[test]
    fn nothing_changed_makes_no_extra_list() {
        let book = Book::new();
        let mut model = Model::default();
        model.prints.extend([(1, 10), (2, 20)]);
        let mut noisy = vec![input(1, 10), input(2, 20)];
        assert_eq!(look(&mut model, &mut noisy, &book), 2);
        assert_eq!((model.started, model.ran), (0, 0));
        assert!(noisy.iter().all(|n| n.phase == Phase::Noisy));
    }

    #[test]
    fn a_fill_between_the_detile_and_the_wait_is_seen_when_the_baseline_is_the_detiles() {
        // The baseline is the fingerprint taken at the detile (10). A fill landed during the submission (the memory
        // reads 11 when the wait starts): the first look finds it. With the baseline taken after the submission it would
        // be 11 and the fill would never read as a change.
        let book = Book::new();
        let mut model = Model::default();
        model.prints.insert(1, 11);
        model.noisy.insert(1, false);
        let mut at_the_detile = vec![input(1, 10)];
        look(&mut model, &mut at_the_detile, &book);
        assert_eq!(model.uploads, vec![1]);
        let mut after_the_submission = vec![input(1, 11)];
        let mut other = Model::default();
        other.prints.insert(1, 11);
        look(&mut other, &mut after_the_submission, &book);
        assert!(other.uploads.is_empty());
    }

    #[test]
    fn the_wait_and_the_looks_together_end_when_the_fill_comes_and_settles_or_at_the_cap() {
        // The memory is filled at 20 ms (the clock the test moves): the wait ends a look after the settle.
        let clock = Rc::new(Cell::new(0u64));
        let book = Book::new();
        let mut model = Model::default();
        model.prints.insert(1, 10);
        model.noisy.insert(1, false);
        let seen = clock.clone();
        model.tick = Some(Box::new(move |prints| {
            prints.insert(1, if seen.get() >= 20 { 11 } else { 10 });
        }));
        let mut noisy = vec![input(1, 10)];
        let (now, pause) = (clock.clone(), clock.clone());
        let held = wait_for_fill(
            1,
            100,
            3,
            move || now.get(),
            move |ms| pause.set(pause.get() + ms),
            || look(&mut model, &mut noisy, &book),
        );
        assert_eq!(held.left, 0);
        assert!(held.ms >= 21 && held.ms <= 30, "{held:?}");
        // And a fill that never comes ends at the cap, with the input still noisy.
        let clock = Rc::new(Cell::new(0u64));
        let mut model = Model::default();
        model.prints.insert(1, 10);
        let mut noisy = vec![input(1, 10)];
        let (now, pause) = (clock.clone(), clock.clone());
        let held = wait_for_fill(
            1,
            100,
            3,
            move || now.get(),
            move |ms| pause.set(pause.get() + ms),
            || look(&mut model, &mut noisy, &Book::new()),
        );
        assert_eq!((held.ms, held.left), (100, 1));
        assert_eq!(noisy[0].phase, Phase::Noisy);
    }

    #[test]
    fn the_counters_say_waits_held_time_cleaned_failed_and_bakes_that_ran_with_noise() {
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
            1,
        );
        book.baked_with_noise(&[Baked {
            at: 1,
            len: 700_416,
            score: 0.49,
            skipped: false,
        }]);
        // Bake 2: 10 uploads, all clean.
        book.inputs(10, 2);
        book.found(0);
        book.baked_with_noise(&[]);
        // Bake 3: no uploads (the pass found nothing due).
        book.inputs(0, 9);
        // Bake 4: 5 uploads, 2 noisy, waited and all came clean.
        book.inputs(5, 1);
        book.found(2);
        book.waited(
            &Held {
                rounds: 4,
                ms: 12,
                left: 0,
            },
            2,
            0,
        );
        // Bake 5: 3 uploads, 2 noisy, both given up on or static: not waited for.
        book.inputs(3, 1);
        book.found(2);
        book.baked_with_noise(&[
            Baked {
                at: 2,
                len: 65_536,
                score: 0.47,
                skipped: true,
            },
            Baked {
                at: 3,
                len: 2_818_048,
                score: 0.48,
                skipped: true,
            },
        ]);
        assert_eq!(book.get(BAKES), 4);
        assert_eq!(book.get(INPUTS), 58);
        assert_eq!(book.get(NOISY_BAKES), 3);
        assert_eq!(book.get(NOISY_INPUTS), 7);
        assert_eq!(book.get(HOLDS), 2);
        assert_eq!(book.get(ROUNDS), 11);
        assert_eq!(book.get(HELD_MS), 33);
        assert_eq!(book.get(LONGEST_MS), 21);
        assert_eq!(book.get(CLEANED), 4);
        assert_eq!((book.get(BAKES_CLEAN), book.get(BAKES_FAILED)), (1, 1));
        assert_eq!(book.get(NOISE_ANYWAY), 2);
        assert_eq!(book.get(LEFT), 3);
        assert_eq!(book.get(FALSE_ONLY), 1);
        assert_eq!(book.get(LARGEST_BYTES), 2_818_048);
        assert_eq!(book.get(LARGEST_SCORE), 480);
        assert_eq!(book.get(FOLLOWED_MAX), 9);
    }

    #[test]
    fn the_budget_spent_is_told_once_with_the_bake_and_the_time() {
        let book = Book::new();
        book.inputs(5, 0);
        book.inputs(5, 0);
        assert!(!book.budget_spent(2_999, 3_000, 40_000));
        assert!(book.budget_spent(3_010, 3_000, 41_000));
        assert!(!book.budget_spent(3_100, 3_000, 42_000));
        assert_eq!((book.get(BUDGET_BAKE), book.get(BUDGET_AT_MS)), (2, 41_000));
    }

    #[test]
    fn an_input_left_to_a_bake_is_told_once_when_it_reads_clean_and_the_book_is_bounded() {
        let mut left = Left::default();
        left.add(0x7000_0000_0000, 3, 1_000, Stage::Pre);
        left.add(0x7000_0000_0000, 4, 2_000, Stage::Post);
        assert_eq!(
            left.cleaned(0x7000_0000_0000, 9_000),
            Some((3, 8_000, Stage::Pre))
        );
        assert_eq!(left.cleaned(0x7000_0000_0000, 9_500), None);
        assert_eq!(left.cleaned(0x7000_0000_1000, 9_500), None);
        for i in 0..MOST_LEFT as u64 + 5 {
            left.add(0x7100_0000_0000 + i * 0x1000, 1, 0, Stage::Post);
        }
        assert_eq!(left.map.len(), MOST_LEFT);
        assert_eq!(left.dropped, 5);
        assert!(left.cleaned(0x7100_0000_0000, 5).is_some());
    }

    #[test]
    fn the_entry_is_the_first_heap_pass_of_half_a_second_and_is_told_once() {
        let entry = Entry::new();
        assert_eq!(entry.seen(), None);
        // Short passes before it are not the entry.
        assert!(!entry.note(10_000, 39));
        assert!(!entry.note(20_000, 499));
        assert_eq!(entry.seen(), None);
        // The first one of 500 ms or more is, once; later long passes do not move it.
        assert!(entry.note(116_000, 1_513));
        assert!(!entry.note(120_000, 900));
        assert_eq!(entry.seen(), Some(116_000));
        // The clock reading 0 still counts as seen.
        let at_zero = Entry::new();
        assert!(at_zero.note(0, 600));
        assert_eq!(at_zero.seen(), Some(1));
    }

    #[test]
    fn before_the_entry_the_budget_is_the_generous_one_and_after_it_the_run_total_is_its_own() {
        let pre = (300, 8_000);
        let post = (100, 3_000);
        assert_eq!(limits_of(Stage::Pre, pre, post), (300, 8_000));
        assert_eq!(limits_of(Stage::Post, pre, post), (100, 3_000));
        // The pre-entry waits spent 8 s: nothing left before the entry, and the post-entry stage starts with all of its own
        // (each stage counts what it held, not what the other did).
        let (pre_book, post_book) = (Book::new(), Book::new());
        pre_book.waited(
            &Held {
                rounds: 100,
                ms: 7_900,
                left: 0,
            },
            3,
            0,
        );
        let (cap, total) = limits_of(Stage::Pre, pre, post);
        assert_eq!(grant(cap, total, pre_book.get(HELD_MS)), 100);
        pre_book.waited(
            &Held {
                rounds: 33,
                ms: 100,
                left: 0,
            },
            1,
            0,
        );
        assert_eq!(grant(cap, total, pre_book.get(HELD_MS)), 0);
        let (cap, total) = limits_of(Stage::Post, pre, post);
        assert_eq!(grant(cap, total, post_book.get(HELD_MS)), 100);
        // 8,000 ms of 300 ms waits is 26 full waits and a cut one.
        let (mut spent, mut waits) = (0, 0);
        while grant(300, 8_000, spent) > 0 {
            spent += grant(300, 8_000, spent);
            waits += 1;
        }
        assert_eq!((waits, spent), (27, 8_000));
    }

    #[test]
    fn the_variables_are_numbers_or_the_default() {
        assert_eq!(ms_of(None, 150), 150);
        assert_eq!(ms_of(Some(" 40 "), 150), 40);
        assert_eq!(ms_of(Some("0"), 150), 0);
        assert_eq!(ms_of(Some("soon"), 150), 150);
    }
}

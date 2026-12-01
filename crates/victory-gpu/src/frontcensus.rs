//! What the jobs of the refreshes in front of the steps cost, by kind of copy and by who ran them (perf/front1,
//! `VICTORY_FRONT_CENSUS=1`, or `=2` with the processor cycles).
//!
//! A submission's flush ([`crate::host::Batch::front_go`]) gives a job for each copy, and each texture due, to the kept threads
//! and to the submitting thread (the lane) helping. The lane's phase `kept_front` (16.7 ms a frame in the dayroom) is that
//! flush, and the numbers that were known of it did not agree: the jobs' wall time summed over the threads (59 ms a
//! frame, `the refresh walk per frame`), the part of it spent asking the write watch and taking pages (41 ms,
//! `the refresh jobs' own parts`) and the processor time the kept threads use (30-43 ms a frame, but a profile that
//! attributes a thread's cycles to wherever it is when sampled puts 25 of them in `WaitOnAddress`). None says which kind
//! of copy the time is spent on, how much of a job is on a processor and how much is a lock, a wake or a preemption, or
//! what the lane does itself against the kept threads.
//!
//! With the switch every job of a flush is counted when it ends: its wall time and (`=2`, `QueryThreadCycleTime`, a system
//! call of 0.4 us a read) the cycles its thread ran in it, the spans it had, how many of them the journal answered without
//! asking the kernel or the guards (`watch::coverage`), the bytes it took, and whether it took none; by the copy's kind
//! (watched by the kernel, by the guards or not at all; with or without a twin in the card's memory; the size of what it
//! refreshed) and by who ran it (the lane or a kept thread). A texture's job is counted apart. Each flush also says how long
//! after the dispatch the first kept thread began a job (the wake), how much of the flush the lane stood without a job
//! of its own (the tail), and how many jobs each side ran. The line is in the log with the refresh walk's, every second.
//!
//! What it is for: it says which of the front flush's ~1,000 jobs a frame cost the wall time and which the processor, so
//! that a lever that moves the work (a pool that refreshes ahead of the lane, which needs copies nothing else reads or
//! writes at the time) is aimed at the kinds that are worth it and allowed to touch only the kinds that are safe. It
//! changes nothing the flush does: a job is timed around its own call. Off, a flush costs one load.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::thread::ThreadId;
use std::time::Instant;

/// The switch: 0 off, 1 counts and wall time, 2 the processor cycles too. Read once (a test forces it for its own thread).
pub(crate) fn level() -> u8 {
    #[cfg(test)]
    {
        if let Some(forced) = FORCED.with(|f| f.get()) {
            return forced;
        }
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| level_of(std::env::var("VICTORY_FRONT_CENSUS").ok().as_deref()))
}

/// The level the text of the switch says: `1` or `2`, anything else off.
fn level_of(text: Option<&str>) -> u8 {
    match text.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// A test's own level for the flushes this thread begins (`None`: the process's).
#[cfg(test)]
pub(crate) fn force(level: Option<u8>) {
    FORCED.with(|f| f.set(level));
}

/// How a copy is watched: by the kernel, by the guards (view memory), not at all.
const WATCH: [&str; 3] = ["kernel", "guards", "unwatched"];
/// What a job refreshed, in bytes of range.
const SIZE: [&str; 3] = ["<64K", "<4M", ">=4M"];
/// The kinds of copy: watched (3) x with a twin in the card's memory (2) x size (3).
const CLASSES: usize = 3 * 2 * 3;

/// The kind of copy a job refreshed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Class {
    watch: u8,
    card: bool,
    size: u8,
}

impl Class {
    /// `watch` as [`crate::shadow::Shadow::census_kind`] says, whether the copy has a twin in the card's memory, and the
    /// bytes of range the job refreshed.
    pub(crate) fn of(watch: u8, card: bool, bytes: usize) -> Class {
        let size = if bytes < 64 << 10 {
            0
        } else if bytes < 4 << 20 {
            1
        } else {
            2
        };
        Class {
            watch: watch.min(2),
            card,
            size,
        }
    }

    fn index(self) -> usize {
        (self.watch as usize * 2 + usize::from(self.card)) * 3 + self.size as usize
    }

    fn name(index: usize) -> String {
        let (rest, size) = (index / 3, index % 3);
        format!(
            "{} {} {}",
            WATCH[rest / 2],
            if rest % 2 == 1 { "card" } else { "host" },
            SIZE[size]
        )
    }
}

/// What the jobs of one kind and one side added up to since the last line.
#[repr(align(64))]
struct Slot {
    jobs: AtomicU64,
    spans: AtomicU64,
    /// Spans the journal answered without asking (`watch::coverage`: asked ahead or known by the guards' bits).
    known: AtomicU64,
    wall_ns: AtomicU64,
    cycles: AtomicU64,
    bytes: AtomicU64,
    /// Jobs that took no byte.
    empty: AtomicU64,
    /// Nanoseconds of the jobs spent asking the write watch and taking pages (diagnostics builds: `rpool1`'s clocks).
    ask_ns: AtomicU64,
    take_ns: AtomicU64,
    /// Of the asking, the nanoseconds in `watch::guard` (the stripe's wait and the protection calls; diagnostics builds).
    guard_ns: AtomicU64,
    /// Jobs over a copy that has ranges declared to shaders in flight (no refresh ahead of the lane may touch it).
    pending: AtomicU64,
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            jobs: AtomicU64::new(0),
            spans: AtomicU64::new(0),
            known: AtomicU64::new(0),
            wall_ns: AtomicU64::new(0),
            cycles: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            empty: AtomicU64::new(0),
            ask_ns: AtomicU64::new(0),
            take_ns: AtomicU64::new(0),
            guard_ns: AtomicU64::new(0),
            pending: AtomicU64::new(0),
        }
    }

    fn add(&self, one: &One) {
        self.jobs.fetch_add(1, Relaxed);
        self.spans.fetch_add(one.spans, Relaxed);
        self.known.fetch_add(one.known, Relaxed);
        self.wall_ns.fetch_add(one.wall_ns, Relaxed);
        self.cycles.fetch_add(one.cycles, Relaxed);
        self.bytes.fetch_add(one.bytes, Relaxed);
        if one.bytes == 0 {
            self.empty.fetch_add(1, Relaxed);
        }
        self.ask_ns.fetch_add(one.ask_ns, Relaxed);
        self.take_ns.fetch_add(one.take_ns, Relaxed);
        self.guard_ns.fetch_add(one.guard_ns, Relaxed);
        self.pending.fetch_add(u64::from(one.pending), Relaxed);
    }

    fn take(&self) -> Sum {
        Sum {
            jobs: self.jobs.swap(0, Relaxed),
            spans: self.spans.swap(0, Relaxed),
            known: self.known.swap(0, Relaxed),
            wall_ns: self.wall_ns.swap(0, Relaxed),
            cycles: self.cycles.swap(0, Relaxed),
            bytes: self.bytes.swap(0, Relaxed),
            empty: self.empty.swap(0, Relaxed),
            ask_ns: self.ask_ns.swap(0, Relaxed),
            take_ns: self.take_ns.swap(0, Relaxed),
            guard_ns: self.guard_ns.swap(0, Relaxed),
            pending: self.pending.swap(0, Relaxed),
        }
    }
}

/// What one job was.
#[derive(Clone, Copy, Default)]
struct One {
    spans: u64,
    known: u64,
    wall_ns: u64,
    cycles: u64,
    bytes: u64,
    ask_ns: u64,
    take_ns: u64,
    guard_ns: u64,
    pending: bool,
}

/// A [`Slot`] taken out of the counters.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Sum {
    jobs: u64,
    spans: u64,
    known: u64,
    wall_ns: u64,
    cycles: u64,
    bytes: u64,
    empty: u64,
    ask_ns: u64,
    take_ns: u64,
    guard_ns: u64,
    pending: u64,
}

/// The copies' jobs by who ran them (0 a kept thread, 1 the lane) and by kind.
static COPY: [[Slot; CLASSES]; 2] = [const { [const { Slot::new() }; CLASSES] }; 2];
/// The textures' jobs by who ran them.
static TEXTURE: [Slot; 2] = [const { Slot::new() }; 2];

/// Flushes, the wall of their jobs' phase, the wake (the first kept job's start after the dispatch, over the flushes where
/// a kept thread ran one), the flushes where the lane ran no job, the lane's tail (the flush's end after the end of its last
/// job), and the jobs of each side.
static FLUSHES: AtomicU64 = AtomicU64::new(0);
static POOL_NS: AtomicU64 = AtomicU64::new(0);
static WAKE_NS: AtomicU64 = AtomicU64::new(0);
static WAKES: AtomicU64 = AtomicU64::new(0);
static LANE_IDLE: AtomicU64 = AtomicU64::new(0);
static LANE_TAIL_NS: AtomicU64 = AtomicU64::new(0);
static KEPT_ONLY_NS: AtomicU64 = AtomicU64::new(0);
static JOBS_LANE: AtomicU64 = AtomicU64::new(0);
static JOBS_KEPT: AtomicU64 = AtomicU64::new(0);

/// One flush's clock: when its jobs began and ended, by who ran them.
pub(crate) struct FlushClock {
    level: u8,
    lane: ThreadId,
    began: Instant,
    /// Nanoseconds after `began`: the first start of a kept thread's job, the last end of the lane's job and the last end of a
    /// kept thread's (0: none).
    first_kept: AtomicU64,
    lane_last_end: AtomicU64,
    kept_last_end: AtomicU64,
    jobs_lane: AtomicU64,
    jobs_kept: AtomicU64,
}

impl FlushClock {
    /// A flush that begins now on this thread, if the census is on.
    pub(crate) fn begin() -> Option<Arc<FlushClock>> {
        let level = level();
        (level > 0).then(|| Arc::new(FlushClock::new(level, std::thread::current().id())))
    }

    fn new(level: u8, lane: ThreadId) -> FlushClock {
        FlushClock {
            level,
            lane,
            began: Instant::now(),
            first_kept: AtomicU64::new(u64::MAX),
            lane_last_end: AtomicU64::new(0),
            kept_last_end: AtomicU64::new(0),
            jobs_lane: AtomicU64::new(0),
            jobs_kept: AtomicU64::new(0),
        }
    }

    /// A job of this flush begins on the calling thread.
    pub(crate) fn start(&self) -> Running<'_> {
        Running {
            clock: self,
            lane: std::thread::current().id() == self.lane,
            at: Instant::now(),
            start_ns: self.began.elapsed().as_nanos() as u64,
            cycles: if self.level >= 2 {
                crate::opcost::thread_cycles()
            } else {
                0
            },
            asked_taken: ASKED_TAKEN.with(|c| c.get()),
        }
    }

    /// A job ran from `start_ns` to `end_ns` after the flush began, on the lane or on a kept thread.
    fn note(&self, lane: bool, start_ns: u64, end_ns: u64) {
        if lane {
            self.jobs_lane.fetch_add(1, Relaxed);
            self.lane_last_end.fetch_max(end_ns.max(1), Relaxed);
        } else {
            self.jobs_kept.fetch_add(1, Relaxed);
            self.first_kept.fetch_min(start_ns, Relaxed);
            self.kept_last_end.fetch_max(end_ns.max(1), Relaxed);
        }
    }

    /// The flush is over, `pool_ns` after it began (the jobs' phase, the join included).
    pub(crate) fn finish(&self, pool_ns: u64) {
        FLUSHES.fetch_add(1, Relaxed);
        POOL_NS.fetch_add(pool_ns, Relaxed);
        let first = self.first_kept.load(Relaxed);
        if first != u64::MAX {
            WAKE_NS.fetch_add(first, Relaxed);
            WAKES.fetch_add(1, Relaxed);
        }
        match self.lane_last_end.load(Relaxed) {
            0 => {
                LANE_IDLE.fetch_add(1, Relaxed);
                LANE_TAIL_NS.fetch_add(pool_ns, Relaxed);
            }
            end => {
                LANE_TAIL_NS.fetch_add(pool_ns.saturating_sub(end), Relaxed);
            }
        }
        // The part of the flush after the lane's last job in which the kept threads were still at work.
        if let (end @ 1.., kept @ 1..) = (
            self.lane_last_end.load(Relaxed),
            self.kept_last_end.load(Relaxed),
        ) {
            KEPT_ONLY_NS.fetch_add(kept.saturating_sub(end), Relaxed);
        }
        JOBS_LANE.fetch_add(self.jobs_lane.load(Relaxed), Relaxed);
        JOBS_KEPT.fetch_add(self.jobs_kept.load(Relaxed), Relaxed);
    }
}

thread_local! {
    /// What this thread has spent asking the write watch and taking pages in refreshes, in nanoseconds (the diagnostics builds'
    /// clocks of [`crate::rpool1`] add here too): a job's share is the difference over the job.
    static ASKED_TAKEN: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// A refresh of this thread spent `ns` asking the write watch.
pub(crate) fn note_ask(ns: u64) {
    ASKED_TAKEN.with(|c| {
        let (ask, take, guard) = c.get();
        c.set((ask + ns, take, guard));
    });
}

/// A `watch::guard` of this thread (the stripe's wait and the protection calls) took `ns`; it is in what was asked.
pub(crate) fn note_guard(ns: u64) {
    ASKED_TAKEN.with(|c| {
        let (ask, take, guard) = c.get();
        c.set((ask, take, guard + ns));
    });
}

/// A refresh of this thread spent `ns` taking pages into its copy.
pub(crate) fn note_take(ns: u64) {
    ASKED_TAKEN.with(|c| {
        let (ask, take, guard) = c.get();
        c.set((ask, take + ns, guard));
    });
}

/// A job that is running: dropped without being said done, it counts nothing.
pub(crate) struct Running<'a> {
    clock: &'a FlushClock,
    lane: bool,
    at: Instant,
    start_ns: u64,
    cycles: u64,
    asked_taken: (u64, u64, u64),
}

impl Running<'_> {
    fn one(&self, spans: u64, known: u64, bytes: u64, pending: bool) -> (One, u64) {
        let wall_ns = self.at.elapsed().as_nanos() as u64;
        let cycles = if self.clock.level >= 2 {
            crate::opcost::thread_cycles().saturating_sub(self.cycles)
        } else {
            0
        };
        let (ask, take, guard) = ASKED_TAKEN.with(|c| c.get());
        (
            One {
                spans,
                known,
                wall_ns,
                cycles,
                bytes,
                ask_ns: ask.saturating_sub(self.asked_taken.0),
                take_ns: take.saturating_sub(self.asked_taken.1),
                guard_ns: guard.saturating_sub(self.asked_taken.2),
                pending,
            },
            self.start_ns + wall_ns,
        )
    }

    /// The job of a copy ended: its kind, the spans it had, how many the journal knew without asking, the bytes it took, and
    /// whether the copy had ranges declared to shaders in flight.
    pub(crate) fn copy_done(self, class: Class, spans: u64, known: u64, bytes: u64, pending: bool) {
        let (one, end_ns) = self.one(spans, known, bytes, pending);
        COPY[usize::from(self.lane)][class.index()].add(&one);
        self.clock.note(self.lane, self.start_ns, end_ns);
    }

    /// The job of a texture ended.
    pub(crate) fn texture_done(self) {
        let (one, end_ns) = self.one(1, 0, 0, false);
        TEXTURE[usize::from(self.lane)].add(&one);
        self.clock.note(self.lane, self.start_ns, end_ns);
    }
}

/// The jobs counted since the last line, by who ran them and by kind, the textures and the flushes, taken out of the counters.
#[derive(Default)]
struct Taken {
    copies: Vec<(usize, usize, Sum)>,
    textures: [Sum; 2],
    flushes: u64,
    pool_ns: u64,
    wake_ns: u64,
    wakes: u64,
    lane_idle: u64,
    lane_tail_ns: u64,
    kept_only_ns: u64,
    jobs: [u64; 2],
}

fn take() -> Taken {
    let mut taken = Taken::default();
    for (who, slots) in COPY.iter().enumerate() {
        for (class, slot) in slots.iter().enumerate() {
            let sum = slot.take();
            if sum.jobs > 0 {
                taken.copies.push((who, class, sum));
            }
        }
    }
    taken.textures = [TEXTURE[0].take(), TEXTURE[1].take()];
    taken.flushes = FLUSHES.swap(0, Relaxed);
    taken.pool_ns = POOL_NS.swap(0, Relaxed);
    taken.wake_ns = WAKE_NS.swap(0, Relaxed);
    taken.wakes = WAKES.swap(0, Relaxed);
    taken.lane_idle = LANE_IDLE.swap(0, Relaxed);
    taken.lane_tail_ns = LANE_TAIL_NS.swap(0, Relaxed);
    taken.kept_only_ns = KEPT_ONLY_NS.swap(0, Relaxed);
    taken.jobs = [JOBS_KEPT.swap(0, Relaxed), JOBS_LANE.swap(0, Relaxed)];
    taken
}

/// The text of a job count: calls a frame, wall ms, ms on a processor (with `ghz`, the cycles in a nanosecond; none when the
/// cycles were not read), MB taken, and the shares that took nothing and that the journal knew.
fn sum_text(sum: &Sum, frames: f64, ghz: f64) -> String {
    let ms = sum.wall_ns as f64 / 1e6 / frames;
    let cpu = if sum.cycles > 0 {
        format!(
            ", {:.2} ms on a processor",
            sum.cycles as f64 / ghz / 1e6 / frames
        )
    } else {
        String::new()
    };
    let parts = if sum.ask_ns + sum.take_ns > 0 {
        format!(
            ", asking {:.2} ms (in the guards {:.2}) and taking {:.2} ms of it",
            sum.ask_ns as f64 / 1e6 / frames,
            sum.guard_ns as f64 / 1e6 / frames,
            sum.take_ns as f64 / 1e6 / frames
        )
    } else {
        String::new()
    };
    let declared = if sum.pending > 0 {
        format!(
            ", {:.0}% over copies with shader writes declared",
            100.0 * sum.pending as f64 / sum.jobs.max(1) as f64
        )
    } else {
        String::new()
    };
    let known = if sum.spans > 0 {
        format!(
            ", {:.0}% of {:.0} spans known without asking",
            100.0 * sum.known as f64 / sum.spans as f64,
            sum.spans as f64 / frames
        )
    } else {
        String::new()
    };
    format!(
        "{:.0} jobs {ms:.2} ms{cpu}{parts}, {:.2} MB taken, {:.0}% took nothing{declared}{known}",
        sum.jobs as f64 / frames,
        sum.bytes as f64 / f64::from(1 << 20) / frames,
        100.0 * sum.empty as f64 / sum.jobs.max(1) as f64
    )
}

/// The text of the line, from what was taken: `None` when no flush was counted.
fn text(taken: &Taken, frames: f64, ghz: f64, shown: usize) -> Option<String> {
    if taken.flushes == 0 {
        return None;
    }
    let flushes = taken.flushes as f64;
    let mut kinds: Vec<&(usize, usize, Sum)> = taken.copies.iter().collect();
    kinds.sort_by_key(|(_, _, s)| std::cmp::Reverse(s.wall_ns));
    let by_kind: Vec<String> = kinds
        .iter()
        .take(shown)
        .map(|(who, class, sum)| {
            format!(
                "{} on the {}: {}",
                Class::name(*class),
                if *who == 1 { "lane" } else { "kept threads" },
                sum_text(sum, frames, ghz)
            )
        })
        .collect();
    let all = |who: usize| -> Sum {
        taken
            .copies
            .iter()
            .filter(|(w, ..)| *w == who)
            .fold(Sum::default(), |mut a, (_, _, s)| {
                a.jobs += s.jobs;
                a.spans += s.spans;
                a.known += s.known;
                a.wall_ns += s.wall_ns;
                a.cycles += s.cycles;
                a.bytes += s.bytes;
                a.empty += s.empty;
                a.ask_ns += s.ask_ns;
                a.take_ns += s.take_ns;
                a.guard_ns += s.guard_ns;
                a.pending += s.pending;
                a
            })
    };
    let textures = |who: usize| {
        (taken.textures[who].jobs > 0).then(|| sum_text(&taken.textures[who], frames, ghz))
    };
    Some(format!(
        "the front flush's jobs per frame (VICTORY_FRONT_CENSUS={}): {:.1} flushes, {:.2} ms each in the jobs' phase; jobs ran by the lane {:.0} and by the kept threads {:.0}; \
         a kept thread began its first job {:.0} us after the dispatch (in {:.0}% of the flushes), the lane ran no job in {:.0}% of them and waited {:.2} ms a flush after its last job \
         (the kept threads still worked {:.2} ms of it); copies on the lane [{}]; copies on the kept threads [{}]; textures on the lane [{}], on the kept threads [{}]; by kind, the most wall time first: {}",
        if taken.copies.iter().any(|(_, _, s)| s.cycles > 0) {
            2
        } else {
            1
        },
        flushes / frames,
        taken.pool_ns as f64 / 1e6 / flushes,
        taken.jobs[1] as f64 / frames,
        taken.jobs[0] as f64 / frames,
        taken.wake_ns as f64 / 1e3 / taken.wakes.max(1) as f64,
        100.0 * taken.wakes as f64 / flushes,
        100.0 * taken.lane_idle as f64 / flushes,
        taken.lane_tail_ns as f64 / 1e6 / flushes,
        taken.kept_only_ns as f64 / 1e6 / flushes,
        sum_text(&all(1), frames, ghz),
        sum_text(&all(0), frames, ghz),
        textures(1).unwrap_or_else(|| "none".into()),
        textures(0).unwrap_or_else(|| "none".into()),
        by_kind.join("; ")
    ))
}

/// For the frame-rate line, with `frames` frames since the last.
pub(crate) fn line(frames: f64) {
    if level() == 0 || frames <= 0.0 {
        return;
    }
    let taken = take();
    let ghz = if taken.copies.iter().any(|(_, _, s)| s.cycles > 0) {
        crate::opcost::ghz()
    } else {
        1.0
    };
    if let Some(text) = text(&taken, frames, ghz, 8) {
        tracing::info!("{text}");
    }
}

/// The jobs counted so far, for a test (it takes nothing out).
#[cfg(test)]
pub(crate) fn jobs_so_far() -> u64 {
    COPY.iter()
        .flatten()
        .map(|s| s.jobs.load(Relaxed))
        .sum::<u64>()
        + TEXTURE.iter().map(|s| s.jobs.load(Relaxed)).sum::<u64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_has_two_levels_and_nothing_else_turns_it_on() {
        assert_eq!(level_of(None), 0);
        assert_eq!(level_of(Some("0")), 0);
        assert_eq!(level_of(Some("1")), 1);
        assert_eq!(level_of(Some(" 2 ")), 2);
        assert_eq!(level_of(Some("yes")), 0);
    }

    #[test]
    fn every_kind_of_copy_has_a_place_of_its_own_and_a_name() {
        let mut seen = std::collections::HashSet::new();
        for watch in 0..3u8 {
            for card in [false, true] {
                for bytes in [
                    1usize,
                    (64 << 10) - 1,
                    64 << 10,
                    (4 << 20) - 1,
                    4 << 20,
                    1 << 30,
                ] {
                    let class = Class::of(watch, card, bytes);
                    assert!(class.index() < CLASSES);
                    seen.insert(class.index());
                }
            }
        }
        assert_eq!(seen.len(), CLASSES);
        assert_eq!(
            Class::name(Class::of(1, true, 5 << 20).index()),
            "guards card >=4M"
        );
        assert_eq!(
            Class::name(Class::of(0, false, 100).index()),
            "kernel host <64K"
        );
        // A value the copy cannot hold is the last way of being watched.
        assert_eq!(Class::of(9, false, 1).watch, 2);
    }

    #[test]
    fn a_flush_says_when_the_kept_threads_began_and_how_long_the_lane_stood_after_its_last_job() {
        let lane = std::thread::current().id();
        let clock = FlushClock::new(1, lane);
        // The lane works from 0 to 3 ms, a kept thread from 0.2 to 4 ms and another from 0.1 to 2 ms.
        clock.note(true, 0, 3_000_000);
        clock.note(false, 200_000, 4_000_000);
        clock.note(false, 100_000, 2_000_000);
        assert_eq!(clock.first_kept.load(Relaxed), 100_000);
        assert_eq!(clock.lane_last_end.load(Relaxed), 3_000_000);
        assert_eq!(clock.kept_last_end.load(Relaxed), 4_000_000);
        assert_eq!(
            (clock.jobs_lane.load(Relaxed), clock.jobs_kept.load(Relaxed)),
            (1, 2)
        );
    }

    #[test]
    fn the_text_of_a_flush_names_the_kinds_by_their_wall_time_and_the_cycles_only_when_they_were_read()
     {
        let sum = |jobs: u64, wall_ms: u64, cycles: u64, bytes: u64, empty: u64| Sum {
            jobs,
            spans: jobs * 2,
            known: jobs,
            wall_ns: wall_ms * 1_000_000,
            cycles,
            bytes,
            empty,
            ..Sum::default()
        };
        let taken = Taken {
            copies: vec![
                (
                    1,
                    Class::of(1, true, 100).index(),
                    sum(20, 4, 0, 1 << 20, 5),
                ),
                (
                    0,
                    Class::of(0, false, 1 << 22).index(),
                    sum(10, 30, 0, 10 << 20, 0),
                ),
            ],
            flushes: 10,
            pool_ns: 160_000_000,
            wake_ns: 1_000_000,
            wakes: 10,
            lane_idle: 1,
            lane_tail_ns: 20_000_000,
            kept_only_ns: 5_000_000,
            jobs: [10, 20],
            ..Taken::default()
        };
        let said = text(&taken, 10.0, 1.0, 8).expect("a flush was counted");
        assert!(said.contains("VICTORY_FRONT_CENSUS=1"), "{said}");
        assert!(!said.contains("on a processor"), "{said}");
        assert!(said.contains("1.0 flushes, 16.00 ms each"), "{said}");
        assert!(said.contains("100 us after the dispatch"), "{said}");
        let kept = said
            .find("kernel host >=4M on the kept threads")
            .expect("the kept kind");
        let lane = said
            .find("guards card <64K on the lane")
            .expect("the lane kind");
        assert!(kept < lane, "the kind with more wall time is first: {said}");
        // With the cycles read, the processor time appears: 3.6e9 cycles at 3.6 a nanosecond is one second, 100 ms a frame at 10 frames.
        let mut taken = taken;
        taken.copies[0].2.cycles = 3_600_000_000;
        let said = text(&taken, 10.0, 3.6, 8).expect("a flush was counted");
        assert!(said.contains("VICTORY_FRONT_CENSUS=2"), "{said}");
        assert!(said.contains("100.00 ms on a processor"), "{said}");
        assert!(!said.contains(", asking "), "{said}");
        taken.copies[1].2.ask_ns = 20_000_000;
        taken.copies[1].2.take_ns = 10_000_000;
        taken.copies[1].2.guard_ns = 12_000_000;
        taken.copies[1].2.pending = 5;
        let said = text(&taken, 10.0, 3.6, 8).expect("a flush was counted");
        assert!(
            said.contains("asking 2.00 ms (in the guards 1.20) and taking 1.00 ms of it"),
            "{said}"
        );
        assert!(
            said.contains("50% over copies with shader writes declared"),
            "{said}"
        );
        assert!(text(&Taken::default(), 10.0, 1.0, 8).is_none());
    }

    #[test]
    fn a_job_is_counted_where_it_ran_and_a_dropped_one_counts_nothing() {
        force(Some(2));
        let clock = FlushClock::begin().expect("forced on");
        let before = jobs_so_far();
        let running = clock.start();
        assert!(running.lane, "the thread that began the flush is the lane");
        // What the thread spends asking and taking while the job runs is the job's.
        note_ask(7_000);
        note_guard(2_000);
        note_take(3_000);
        let (one, _) = running.one(3, 2, 4096, true);
        assert_eq!(
            (one.ask_ns, one.take_ns, one.guard_ns),
            (7_000, 3_000, 2_000)
        );
        assert!(one.pending && one.bytes == 4096);
        running.copy_done(Class::of(0, false, 10), 3, 2, 4096, true);
        // (The totals are the process's: other tests of the front flush add to them meanwhile; the flush's own counts are exact.)
        assert!(jobs_so_far() > before);
        assert_eq!(
            (clock.jobs_lane.load(Relaxed), clock.jobs_kept.load(Relaxed)),
            (1, 0)
        );
        drop(clock.start());
        assert_eq!(
            (clock.jobs_lane.load(Relaxed), clock.jobs_kept.load(Relaxed)),
            (1, 0)
        );
        let other = {
            let clock = clock.clone();
            std::thread::spawn(move || {
                let running = clock.start();
                let lane = running.lane;
                running.texture_done();
                lane
            })
            .join()
            .expect("the thread ends")
        };
        assert!(!other, "another thread is a kept thread");
        assert_eq!(
            (clock.jobs_lane.load(Relaxed), clock.jobs_kept.load(Relaxed)),
            (1, 1)
        );
        clock.finish(5_000_000);
        force(None);
    }
}

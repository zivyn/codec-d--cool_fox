//! Which path made the value the lane stands idle at (`VICTORY_WAIT_TAGS`; WAITC1).
//!
//! The lane's idle time "at a fence or a value not met" (`Wait::IdleGate`) is the time its first entry in the line is a wait
//! (the title's queue waits for a fence to reach a value, or a part of a submission waits for a memory value) that is not
//! met. The wait recorder wrote nothing about what the wait was for (`c = 0`). This says it, with no change of behaviour:
//!
//! - every place that makes a fence value stamps the value with the **path** it takes (the fence's cell keeps one byte for
//!   each of the signals it remembers, [`crate::fence::Cell::tag`]): the title's own `Signal` on a fence, a queue's `Signal`
//!   by the kind of the queue (direct, compute, copy) while the lane has not reached it, the same signal sent behind the
//!   flights in the air (it is set when they have landed: the card, then the relay or a settle), a signal held behind the
//!   queue's own wait, a signal that rides on a submission taken along;
//! - at each pass of the lane's idle wait (about a millisecond), the lane reads the tag of the value its first entry waits
//!   for, how old the signal is (from the title's call to now), and says which thread waits (the one lane, the main lane,
//!   the compute lane);
//! - the 5 s line says, for each path: how many waits, how long, their p50 and p99, per frame, the runs (one value waited at
//!   over consecutive passes), the age of the signal at a pass, and how long the values of that path took to be set.
//!
//! The wait events of the trace (`VICTORY_CRIT=<path>`, kind 3, `b` = 22) carry it in `c`: the path in bits 0-3, the role in
//! bits 4-7, the age in microseconds from bit 8 ([`pack`]).
//!
//! Always on in diagnostics builds (a few atomic operations a pass, one stamp a signal); `VICTORY_WAIT_TAGS=1` turns it on
//! in any build, `=0` off.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The paths a waited value takes. Four bits in the trace.
pub(crate) mod path {
    /// A wait for a fence whose value no signal was handed to us for: the title has not asked for it yet.
    pub const NONE: u8 = 0;
    /// The title's `Signal` on the fence itself (a CPU call): set at once.
    pub const CPU: u8 = 1;
    /// A signal of the title's direct queue that the lane has not reached.
    pub const GFX: u8 = 2;
    /// A signal of the title's compute queue that the lane has not reached.
    pub const COMPUTE: u8 = 3;
    /// A signal of the title's copy queue that the lane has not reached.
    pub const COPY: u8 = 4;
    /// A direct queue's signal sent behind the flights in the air: set when the card has run them and they are landed.
    pub const LATE_GFX: u8 = 5;
    /// The same for the compute queue.
    pub const LATE_COMPUTE: u8 = 6;
    /// The same for the copy queue.
    pub const LATE_COPY: u8 = 7;
    /// A signal held behind its queue's own wait.
    pub const HELD: u8 = 8;
    /// A signal that rides on a submission taken along with another (set after it runs).
    pub const JOINED: u8 = 9;
    /// A wait for a memory value (a part of a submission waits for a write of the title's or a flight's).
    pub const VALUE: u8 = 10;
    /// A signal sent behind flights, from a queue of another kind.
    pub const LATE_OTHER: u8 = 11;
    /// A signal of a queue of another kind (a bundle, the console's own kinds), not reached.
    pub const OTHER_QUEUE: u8 = 12;
    /// The first entry is not a wait at all (a present, a submission, a signal) and the lane still stands at it.
    pub const OTHER_HEAD: u8 = 13;
    /// A signal that rode on a joined submission, sent behind the flights in the air (VALWAIT1: it was counted as 11).
    pub const LATE_JOINED: u8 = 14;
    /// A signal held behind its queue's own wait, sent behind the flights in the air (VALWAIT1: it was counted as 11).
    pub const LATE_HELD: u8 = 15;
    pub const COUNT: usize = 16;
}

/// What each path is called in the line.
pub(crate) const NAMES: [&str; path::COUNT] = [
    "no_signal_yet",
    "title_cpu_signal",
    "gfx_signal_in_line",
    "compute_signal_in_line",
    "copy_signal_in_line",
    "gfx_signal_behind_flights",
    "compute_signal_behind_flights",
    "copy_signal_behind_flights",
    "signal_held_by_queue_wait",
    "signal_joined_to_submission",
    "memory_value",
    "other_signal_behind_flights",
    "other_queue_signal_in_line",
    "head_not_a_wait",
    "joined_signal_behind_flights",
    "held_signal_behind_flights",
];

/// The waiting thread: one lane that does all, the main lane of a split line, the compute lane.
pub(crate) const ROLES: usize = 3;
pub(crate) const ROLE_NAMES: [&str; ROLES] = ["lane", "main", "compute"];

/// The path of a signal from a queue of `kind` (the list type: 0 direct, 1 bundle, 2 compute, 3 copy), not reached by the lane.
pub(crate) fn from_queue(kind: u32) -> u8 {
    match kind {
        0 => path::GFX,
        2 => path::COMPUTE,
        3 => path::COPY,
        _ => path::OTHER_QUEUE,
    }
}

/// `path` once the signal is sent behind the flights in the air.
pub(crate) fn to_late(path: u8) -> u8 {
    match path {
        path::GFX => path::LATE_GFX,
        path::COMPUTE => path::LATE_COMPUTE,
        path::COPY => path::LATE_COPY,
        path::JOINED => path::LATE_JOINED,
        path::HELD => path::LATE_HELD,
        _ => path::LATE_OTHER,
    }
}

/// What the lane read at the value its first entry waits for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tag {
    pub path: u8,
    /// Microseconds from the signal handed to us to the start of the wait (0: unknown).
    pub age_us: u64,
    /// Which value (the fence and the number), to tell one value's waits from another's.
    pub key: u64,
    /// For a wait at a memory value: which one (VALWAIT1).
    pub value: Option<ValueId>,
    /// What memory holds at it now, if it could be read (VALWAIT1).
    pub now: Option<u64>,
}

/// A memory value a part of a submission waits for: where, how it is compared, with what, and whether 64 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ValueId {
    pub address: u64,
    pub comparison: u32,
    pub reference: u64,
    pub wide: bool,
}

impl Tag {
    pub(crate) fn value() -> Tag {
        Tag {
            path: path::VALUE,
            age_us: 0,
            key: 1,
            value: None,
            now: None,
        }
    }
    /// A wait at the memory value `wait` (VALWAIT1: says which, for the table of the values the lane stood at).
    pub(crate) fn of_value(wait: &crate::list::ValueWait) -> Tag {
        let (address, comparison, reference, wide) = wait.describe();
        Tag {
            value: Some(ValueId {
                address,
                comparison,
                reference,
                wide,
            }),
            now: wait.current(),
            ..Tag::value()
        }
    }
    pub(crate) fn other_head() -> Tag {
        Tag {
            path: path::OTHER_HEAD,
            age_us: 0,
            key: 2,
            value: None,
            now: None,
        }
    }
}

const AGE_BITS: u32 = 40;

/// The `c` of the wait event: path in bits 0-3, role in 4-7, the age (µs) from bit 8.
pub(crate) fn pack(path: u8, role: u8, age_us: u64) -> u64 {
    u64::from(path & 15) | (u64::from(role & 15) << 4) | (age_us.min((1 << AGE_BITS) - 1) << 8)
}

/// [`pack`] undone: path, role, age in microseconds.
pub(crate) fn unpack(c: u64) -> (u8, u8, u64) {
    ((c & 15) as u8, ((c >> 4) & 15) as u8, c >> 8)
}

/// Whether the tags are kept and said (`VICTORY_WAIT_TAGS`: on in diagnostics builds and with the critical-path trace, `=0`
/// off, `=1` on in any build).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("VICTORY_WAIT_TAGS").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => cfg!(any(test, feature = "diagnostics")) || crit_on(),
        },
    )
}

#[cfg(windows)]
fn crit_on() -> bool {
    crate::crit::on()
}
#[cfg(not(windows))]
fn crit_on() -> bool {
    false
}

/// The tag of the wait of the title's queue for `value` on `fence`.
pub(crate) fn of_wait(fence: crate::object::This, value: u64) -> Tag {
    if !on() || fence.is_null() {
        return Tag::default();
    }
    let (path, called) = crate::fence::tag_of(fence, value);
    let age_us = called.map_or(0, |at| crate::fence::micros().saturating_sub(at));
    Tag {
        path,
        age_us,
        key: (fence as u64).rotate_left(17) ^ value.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 4,
        value: None,
        now: None,
    }
}

/// A fence of `path` was set `us` microseconds after the title handed us the signal (in a set).
pub(crate) fn made(path: u8, us: u64) {
    if on() {
        BOOK.made(path, us);
    }
}

/// The lane stood idle `ns` at a wait whose value has `tag`, as `role`; the `c` of the wait event (0: nothing to say).
pub(crate) fn idle(role: u8, tag: Tag, ns: u64) -> u64 {
    if !on() {
        return 0;
    }
    let now_us = clock_us();
    BOOK.idle_at(role, tag, ns, now_us);
    if let Some(id) = tag.value {
        BOOK.value_idle(id, tag.now, ns, now_us);
    }
    pack(tag.path, role, tag.age_us)
}

/// The 5 s line, for the window since the last one.
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    BOOK.flush_before(clock_us());
    let snap = BOOK.take();
    if let Some(line) = render(&snap, frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = render_values(&snap) {
        tracing::info!("{line}");
    }
}

fn clock_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Bins of the histograms: exact below 16, then 16 to the octave (6 % at most), up to 2^40.
const BINS: usize = 16 + 36 * 16;

fn bin(v: u64) -> usize {
    if v < 16 {
        return v as usize;
    }
    let e = 63 - v.leading_zeros();
    let sub = ((v >> (e - 4)) & 15) as usize;
    (16 + (e as usize - 4) * 16 + sub).min(BINS - 1)
}

/// The upper edge of bin `b`.
fn edge(b: usize) -> u64 {
    if b < 16 {
        return b as u64 + 1;
    }
    let i = b - 16;
    let (e, sub) = (i / 16 + 4, (i % 16) as u64);
    (16 + sub + 1) << (e - 4)
}

/// The value below which `q` of the counts lie, as the upper edge of its bin.
fn percentile(bins: &[u64], q: f64) -> u64 {
    let all: u64 = bins.iter().sum();
    if all == 0 {
        return 0;
    }
    let want = ((all as f64 * q).ceil() as u64).max(1);
    let mut seen = 0;
    for (b, &n) in bins.iter().enumerate() {
        seen += n;
        if seen >= want {
            return edge(b);
        }
    }
    edge(bins.len() - 1)
}

/// One value's consecutive passes of the idle wait: they are one run if they follow each other within this (µs).
const RUN_GAP_US: u64 = 5_000;

#[derive(Clone, Copy, Default)]
struct Run {
    key: u64,
    path: u8,
    ns: u64,
    end_us: u64,
}

/// What is counted since the last line.
struct Book {
    /// Passes and their time, by path and role.
    waits: [[AtomicU64; ROLES]; path::COUNT],
    ns: [AtomicU64; path::COUNT],
    /// Each pass's length (µs), the signal's age at it (µs).
    wait_hist: [[AtomicU64; BINS]; path::COUNT],
    age_hist: [[AtomicU64; BINS]; path::COUNT],
    /// The runs: how many, and their length (µs).
    runs: [AtomicU64; path::COUNT],
    run_ns: [AtomicU64; path::COUNT],
    run_hist: [[AtomicU64; BINS]; path::COUNT],
    /// The values set, by path: how many, the time from the signal to the set (µs, sum and longest).
    sets: [AtomicU64; path::COUNT],
    set_us: [AtomicU64; path::COUNT],
    set_max: [AtomicU64; path::COUNT],
    /// The run each role has open.
    open: Mutex<[Run; ROLES]>,
    /// The memory values the lane stood at (VALWAIT1), by value.
    values: Mutex<std::collections::BTreeMap<ValueId, Seen>>,
}

/// What the lane did at one memory value since the last line.
#[derive(Clone, Copy, Debug, Default)]
struct Seen {
    /// Passes and their time (ns).
    n: u64,
    ns: u64,
    /// The stretch open now: its time (ns) and when it last grew (µs); the longest stretch (ns).
    stretch: u64,
    end_us: u64,
    longest: u64,
    /// What memory held at the last pass.
    now: Option<u64>,
}

/// The most distinct values kept in a window (a value past it is not told apart).
const VALUES_MOST: usize = 2048;

static BOOK: Book = Book::new();

impl Book {
    const fn new() -> Book {
        Book {
            waits: [const { [const { AtomicU64::new(0) }; ROLES] }; path::COUNT],
            ns: [const { AtomicU64::new(0) }; path::COUNT],
            wait_hist: [const { [const { AtomicU64::new(0) }; BINS] }; path::COUNT],
            age_hist: [const { [const { AtomicU64::new(0) }; BINS] }; path::COUNT],
            runs: [const { AtomicU64::new(0) }; path::COUNT],
            run_ns: [const { AtomicU64::new(0) }; path::COUNT],
            run_hist: [const { [const { AtomicU64::new(0) }; BINS] }; path::COUNT],
            sets: [const { AtomicU64::new(0) }; path::COUNT],
            set_us: [const { AtomicU64::new(0) }; path::COUNT],
            set_max: [const { AtomicU64::new(0) }; path::COUNT],
            open: Mutex::new(
                [Run {
                    key: 0,
                    path: 0,
                    ns: 0,
                    end_us: 0,
                }; ROLES],
            ),
            values: Mutex::new(std::collections::BTreeMap::new()),
        }
    }

    /// A pass of `ns` at the memory value `id` (which memory held, `now`), ending at `now_us`.
    fn value_idle(&self, id: ValueId, now: Option<u64>, ns: u64, now_us: u64) {
        let mut values = self.values.lock().unwrap_or_else(|e| e.into_inner());
        if values.len() >= VALUES_MOST && !values.contains_key(&id) {
            return;
        }
        let seen = values.entry(id).or_default();
        let starts = ns / 1000;
        if seen.n == 0 || now_us.saturating_sub(starts) > seen.end_us + RUN_GAP_US {
            seen.stretch = 0;
        }
        seen.n += 1;
        seen.ns += ns;
        seen.stretch += ns;
        seen.longest = seen.longest.max(seen.stretch);
        seen.end_us = now_us;
        seen.now = now;
    }

    /// A pass of `ns` at a wait with `tag`, by `role`, ending at `now_us`.
    fn idle_at(&self, role: u8, tag: Tag, ns: u64, now_us: u64) {
        let (p, r) = (
            (tag.path as usize).min(path::COUNT - 1),
            (role as usize).min(ROLES - 1),
        );
        self.waits[p][r].fetch_add(1, Relaxed);
        self.ns[p].fetch_add(ns, Relaxed);
        self.wait_hist[p][bin(ns / 1000)].fetch_add(1, Relaxed);
        if tag.age_us > 0 {
            self.age_hist[p][bin(tag.age_us)].fetch_add(1, Relaxed);
        }
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let run = &mut open[r];
        let starts = ns / 1000;
        let continues = run.key == tag.key
            && run.key != 0
            && now_us.saturating_sub(starts) <= run.end_us + RUN_GAP_US;
        if !continues {
            let done = *run;
            *run = Run {
                key: tag.key,
                path: tag.path,
                ns: 0,
                end_us: now_us,
            };
            self.close(done);
        }
        run.ns += ns;
        run.end_us = now_us;
    }

    fn close(&self, run: Run) {
        if run.key == 0 {
            return;
        }
        let p = (run.path as usize).min(path::COUNT - 1);
        self.runs[p].fetch_add(1, Relaxed);
        self.run_ns[p].fetch_add(run.ns, Relaxed);
        self.run_hist[p][bin(run.ns / 1000)].fetch_add(1, Relaxed);
    }

    /// Closes the runs that nothing has been added to for a while (before a line).
    fn flush_before(&self, now_us: u64) {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        for run in open.iter_mut() {
            if run.key != 0 && now_us.saturating_sub(run.end_us) > RUN_GAP_US {
                let done = std::mem::take(run);
                self.close(done);
            }
        }
    }

    fn made(&self, path: u8, us: u64) {
        let p = (path as usize).min(path::COUNT - 1);
        self.sets[p].fetch_add(1, Relaxed);
        self.set_us[p].fetch_add(us, Relaxed);
        self.set_max[p].fetch_max(us, Relaxed);
    }

    /// Everything counted since the last time, leaving zeros.
    fn take(&self) -> Snap {
        let one = |a: &[AtomicU64]| -> Vec<u64> { a.iter().map(|n| n.swap(0, Relaxed)).collect() };
        let many =
            |a: &[[AtomicU64; BINS]]| -> Vec<Vec<u64>> { a.iter().map(|b| one(b)).collect() };
        Snap {
            waits: self.waits.iter().map(|r| one(r)).collect(),
            ns: one(&self.ns),
            wait_hist: many(&self.wait_hist),
            age_hist: many(&self.age_hist),
            runs: one(&self.runs),
            run_ns: one(&self.run_ns),
            run_hist: many(&self.run_hist),
            sets: one(&self.sets),
            set_us: one(&self.set_us),
            set_max: one(&self.set_max),
            values: std::mem::take(&mut *self.values.lock().unwrap_or_else(|e| e.into_inner()))
                .into_iter()
                .collect(),
        }
    }
}

struct Snap {
    waits: Vec<Vec<u64>>,
    ns: Vec<u64>,
    wait_hist: Vec<Vec<u64>>,
    age_hist: Vec<Vec<u64>>,
    runs: Vec<u64>,
    run_ns: Vec<u64>,
    run_hist: Vec<Vec<u64>>,
    sets: Vec<u64>,
    set_us: Vec<u64>,
    set_max: Vec<u64>,
    values: Vec<(ValueId, Seen)>,
}

/// The line for one window of `frames` frames, or none if the lane never stood idle at a value.
fn render(s: &Snap, frames: f64) -> Option<String> {
    let frames = frames.max(1.0);
    let count = |p: usize| -> u64 { s.waits[p].iter().sum() };
    let mut order: Vec<usize> = (0..path::COUNT).filter(|&p| count(p) > 0).collect();
    if order.is_empty() {
        return None;
    }
    order.sort_by_key(|&p| std::cmp::Reverse(s.ns[p]));
    let ms = |us: u64| us as f64 / 1000.0;
    let total: u64 = order.iter().map(|&p| s.ns[p]).sum();
    let mut parts: Vec<String> = Vec::new();
    for &p in &order {
        let by_role: Vec<String> = (0..ROLES)
            .filter(|&r| s.waits[p][r] > 0)
            .map(|r| format!("{} {}", ROLE_NAMES[r], s.waits[p][r]))
            .collect();
        parts.push(format!(
            "{}: {} waits {:.1} ms (p50 {:.2} p99 {:.2} ms, {:.1} per frame), {} runs p50 {:.1} p99 {:.1} ms, signal age p50 {:.1} ms, by {}",
            NAMES[p],
            count(p),
            s.ns[p] as f64 / 1e6,
            ms(percentile(&s.wait_hist[p], 0.5)),
            ms(percentile(&s.wait_hist[p], 0.99)),
            count(p) as f64 / frames,
            s.runs[p],
            ms(percentile(&s.run_hist[p], 0.5)),
            ms(percentile(&s.run_hist[p], 0.99)),
            ms(percentile(&s.age_hist[p], 0.5)),
            by_role.join(" ")
        ));
    }
    let made: Vec<String> = (0..path::COUNT)
        .filter(|&p| s.sets[p] > 0)
        .map(|p| {
            format!(
                "{} {} (mean {:.2} max {:.2} ms)",
                NAMES[p],
                s.sets[p],
                ms(s.set_us[p] / s.sets[p]),
                ms(s.set_max[p])
            )
        })
        .collect();
    Some(format!(
        "value waits by path (the lane idle at a fence or a value not met, {:.0} frames): {:.1} ms in {} waits; {}; values set, from the signal to the set: {}",
        frames,
        total as f64 / 1e6,
        order.iter().map(|&p| count(p)).sum::<u64>(),
        parts.join("; "),
        if made.is_empty() {
            "none".to_string()
        } else {
            made.join(", ")
        }
    ))
}

/// The memory values the lane stood at in the window, the ones it lost most time at first (VALWAIT1), or none.
fn render_values(s: &Snap) -> Option<String> {
    if s.values.is_empty() {
        return None;
    }
    let mut all: Vec<&(ValueId, Seen)> = s.values.iter().collect();
    all.sort_by_key(|(id, seen)| (std::cmp::Reverse(seen.ns), id.address, id.reference));
    let total: u64 = all.iter().map(|(_, seen)| seen.ns).sum();
    let passes: u64 = all.iter().map(|(_, seen)| seen.n).sum();
    let mut addresses: Vec<u64> = all.iter().map(|(id, _)| id.address).collect();
    addresses.dedup_by_key(|a| *a);
    addresses.sort_unstable();
    addresses.dedup();
    let ms = |ns: u64| ns as f64 / 1e6;
    let top: Vec<String> = all
        .iter()
        .take(8)
        .map(|(id, seen)| {
            format!(
                "{:#x} (compare {} with {:#x}, {} bits; memory held {}): {} passes {:.1} ms, longest stretch {:.1} ms",
                id.address,
                id.comparison,
                id.reference,
                if id.wide { 64 } else { 32 },
                seen.now.map_or_else(|| "unreadable".to_string(), |v| format!("{v:#x}")),
                seen.n,
                ms(seen.ns),
                ms(seen.longest)
            )
        })
        .collect();
    Some(format!(
        "memory values the lane stood at (VALWAIT1): {} distinct values at {} addresses, {:.1} ms in {} passes; by time lost: {}",
        all.len(),
        addresses.len(),
        ms(total),
        passes,
        top.join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(path: u8, age_us: u64, key: u64) -> Tag {
        Tag {
            path,
            age_us,
            key,
            value: None,
            now: None,
        }
    }

    /// The `c` of an event says the path, the role and the age, and nothing runs into the next field.
    #[test]
    fn the_event_field_packs_path_role_and_age() {
        for (p, r, a) in [
            (0u8, 0u8, 0u64),
            (5, 1, 740),
            (13, 2, 123_456_789),
            (15, 15, 1 << 39),
        ] {
            assert_eq!(unpack(pack(p, r, a)), (p, r, a));
        }
        // An age over 40 bits is held at the most; bits above 3 of a path do not leak into the role.
        assert_eq!(unpack(pack(3, 1, u64::MAX)).2, (1 << AGE_BITS) - 1);
        assert_eq!(unpack(pack(0x13, 0, 0)), (3, 0, 0));
        // With the tags off or nothing known the field is what it was before (0).
        assert_eq!(pack(path::NONE, 0, 0), 0);
    }

    #[test]
    fn every_path_is_named_and_the_queue_kinds_map_to_their_own() {
        assert_eq!(NAMES.len(), path::COUNT);
        assert_eq!(
            NAMES.iter().collect::<std::collections::HashSet<_>>().len(),
            path::COUNT
        );
        assert!(path::COUNT <= 16, "four bits");
        assert_eq!(
            [0, 1, 2, 3, 9].map(from_queue),
            [
                path::GFX,
                path::OTHER_QUEUE,
                path::COMPUTE,
                path::COPY,
                path::OTHER_QUEUE
            ]
        );
        assert_eq!(
            [
                path::GFX,
                path::COMPUTE,
                path::COPY,
                path::OTHER_QUEUE,
                path::NONE
            ]
            .map(to_late),
            [
                path::LATE_GFX,
                path::LATE_COMPUTE,
                path::LATE_COPY,
                path::LATE_OTHER,
                path::LATE_OTHER
            ]
        );
        // VALWAIT1: a joined signal and a held one keep their own names behind flights (they were "other").
        assert_eq!(to_late(path::JOINED), path::LATE_JOINED);
        assert_eq!(to_late(path::HELD), path::LATE_HELD);
        assert_eq!(to_late(path::CPU), path::LATE_OTHER);
    }

    /// The bins are exact below 16, within 6 % above, and the edge of a value's bin is above it.
    #[test]
    fn the_bins_are_close_and_their_edges_hold_the_value() {
        for v in [
            0u64,
            1,
            15,
            16,
            17,
            31,
            32,
            740,
            1000,
            50_000,
            3_000_000,
            1 << 35,
        ] {
            let b = bin(v);
            let e = edge(b);
            assert!(e > v, "{v} in bin {b} with edge {e}");
            assert!(
                (e as f64) <= (v as f64) * 1.0625 + 1.0,
                "{v} in bin {b} with edge {e}"
            );
        }
        assert!(bin(u64::MAX) < BINS);
        let mut bins = vec![0u64; BINS];
        for v in 1..=100u64 {
            bins[bin(v * 10)] += 1;
        }
        assert_eq!(percentile(&bins, 0.5), edge(bin(500)));
        assert_eq!(percentile(&bins, 0.99), edge(bin(990)));
        assert_eq!(percentile(&[0; 4], 0.5), 0);
    }

    /// Passes at one value that follow each other are one run; another value, or a gap, starts the next; the line says the paths
    /// longest first, with the counts, the roles and the percentiles.
    #[test]
    fn passes_make_runs_and_the_line_says_each_path() {
        let book = Box::new(Book::new());
        // Ten passes of 740 us at one value of a signal behind flights, the main lane's, ending 1 ms apart.
        for i in 0..10 {
            book.idle_at(
                1,
                tag(path::LATE_GFX, 2_000 + i * 1000, 77),
                740_000,
                100_000 + i * 1000,
            );
        }
        // The same value again after a long time: a second run. Then another value at once: a third.
        book.idle_at(1, tag(path::LATE_GFX, 30_000, 77), 740_000, 200_000);
        book.idle_at(1, tag(path::LATE_GFX, 30_000, 78), 740_000, 201_000);
        // The compute lane at a memory value, and a wait nothing was signalled for.
        book.idle_at(2, Tag::value(), 1_000_000, 150_000);
        book.idle_at(0, tag(path::NONE, 0, 99), 500_000, 150_000);
        book.flush_before(1_000_000);
        book.made(path::LATE_GFX, 3_000);
        book.made(path::LATE_GFX, 5_000);
        let snap = book.take();
        assert_eq!(snap.waits[path::LATE_GFX as usize].iter().sum::<u64>(), 12);
        assert_eq!(snap.waits[path::LATE_GFX as usize][1], 12);
        assert_eq!(snap.runs[path::LATE_GFX as usize], 3);
        assert_eq!(snap.runs[path::VALUE as usize], 1);
        assert_eq!(snap.runs[path::NONE as usize], 1);
        assert_eq!(snap.run_ns[path::LATE_GFX as usize], 12 * 740_000);
        let line = render(&snap, 4.0).expect("a line");
        assert!(line.starts_with("value waits by path"), "{line}");
        assert!(
            line.contains("gfx_signal_behind_flights: 12 waits 8.9 ms"),
            "{line}"
        );
        assert!(line.contains("3.0 per frame"), "{line}");
        assert!(line.contains("3 runs"), "{line}");
        assert!(line.contains("by main 12"), "{line}");
        assert!(line.contains("memory_value: 1 waits 1.0 ms"), "{line}");
        assert!(line.contains("by compute 1"), "{line}");
        assert!(line.contains("no_signal_yet: 1 waits"), "{line}");
        assert!(
            line.contains("gfx_signal_behind_flights 2 (mean 4.00 max 5.00 ms)"),
            "{line}"
        );
        // The longest path first.
        assert!(
            line.find("memory_value").unwrap() > line.find("gfx_signal_behind_flights").unwrap()
        );
        // Taken: the next window starts empty and says nothing.
        assert!(render(&book.take(), 4.0).is_none());
    }

    /// VALWAIT1: the table of the memory values the lane stood at counts passes and time by value, keeps the longest stretch at
    /// one, says what memory held, and the line names the most costly first.
    #[test]
    fn the_table_of_values_counts_stretches_and_says_what_memory_held() {
        let book = Box::new(Book::new());
        let a = ValueId {
            address: 0x1000,
            comparison: 7,
            reference: 5,
            wide: false,
        };
        let b = ValueId {
            address: 0x2000,
            comparison: 3,
            reference: 1,
            wide: true,
        };
        // Three passes of 1 ms in a row at a (one stretch of 3 ms), a pause, then one more (a new stretch of 1 ms); b once.
        for i in 0..3 {
            book.value_idle(a, Some(4), 1_000_000, 10_000 + i * 1_000);
        }
        book.value_idle(a, Some(4), 1_000_000, 100_000);
        book.value_idle(b, None, 500_000, 100_500);
        let snap = book.take();
        assert_eq!(snap.values.len(), 2);
        let (_, seen) = snap.values.iter().find(|(id, _)| *id == a).unwrap();
        assert_eq!(
            (seen.n, seen.ns, seen.longest, seen.now),
            (4, 4_000_000, 3_000_000, Some(4))
        );
        let line = render_values(&snap).expect("a line");
        assert!(
            line.contains("2 distinct values at 2 addresses, 4.5 ms in 5 passes"),
            "{line}"
        );
        assert!(
            line.contains("0x1000 (compare 7 with 0x5, 32 bits; memory held 0x4): 4 passes 4.0 ms, longest stretch 3.0 ms"),
            "{line}"
        );
        assert!(
            line.contains("0x2000 (compare 3 with 0x1, 64 bits; memory held unreadable)"),
            "{line}"
        );
        assert!(
            line.find("0x1000").unwrap() < line.find("0x2000").unwrap(),
            "{line}"
        );
        // Taken: the next window starts empty and says nothing.
        assert!(render_values(&book.take()).is_none());
    }

    /// VALWAIT1: the tag of a wait at a memory value says which value it is, and what memory holds if it can be read.
    #[cfg(windows)]
    #[test]
    fn a_wait_at_a_memory_value_says_which_one() {
        let word = Box::new(7u32);
        let address = std::ptr::from_ref(&*word) as u64;
        let tag = Tag::of_value(&crate::list::ValueWait::test(address, 7, 9, false));
        assert_eq!(tag.path, path::VALUE);
        assert_eq!(
            tag.value,
            Some(ValueId {
                address,
                comparison: 7,
                reference: 9,
                wide: false
            })
        );
        assert!(tag.now.is_none_or(|v| v == 7), "{:?}", tag.now);
        // A wait with no address reads nothing.
        assert_eq!(
            Tag::of_value(&crate::list::ValueWait::test(0, 3, 1, true)).now,
            None
        );
    }

    /// A pass of a run is not counted into the run of another role.
    #[test]
    fn each_role_has_its_own_run() {
        let book = Box::new(Book::new());
        book.idle_at(1, tag(path::GFX, 1, 5), 100_000, 1_000);
        book.idle_at(2, tag(path::GFX, 1, 5), 100_000, 1_100);
        book.idle_at(1, tag(path::GFX, 1, 5), 100_000, 1_200);
        book.idle_at(2, tag(path::GFX, 1, 5), 100_000, 1_300);
        book.flush_before(100_000);
        let snap = book.take();
        assert_eq!(snap.runs[path::GFX as usize], 2);
        assert_eq!(snap.waits[path::GFX as usize], vec![0, 2, 2]);
    }

    /// The tag a wait reads is the one the signal's path stamped, with its age, and a value nobody signalled is "no signal yet".
    #[cfg(windows)]
    #[test]
    fn a_wait_reads_the_path_its_signal_took() {
        let mut f = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
            crate::object::S_OK
        );
        assert_eq!(of_wait(f, 3).path, path::NONE);
        // A compute queue's Signal of 3, not reached; then the lane sends it behind flights; the title's CPU signals 4.
        crate::fence::note_signaller(f, 2, 3);
        assert_eq!(of_wait(f, 3).path, path::COMPUTE);
        crate::fence::tag_late(f, 3);
        assert_eq!(of_wait(f, 3).path, path::LATE_COMPUTE);
        crate::fence::tag(f, 4, path::JOINED);
        assert_eq!(of_wait(f, 3).path, path::LATE_COMPUTE);
        assert_eq!(
            of_wait(f, 4).path,
            path::NONE,
            "no signal of 4 was handed to us, so there is nothing to stamp"
        );
        crate::fence::note_signaller(f, 3, 5);
        crate::fence::tag(f, 5, path::HELD);
        assert_eq!(of_wait(f, 5).path, path::HELD);
        // A wait for a value under a bigger signal reads that signal's path (one signal of 9 meets a wait for 6).
        crate::fence::note_signaller(f, 0, 9);
        assert_eq!(of_wait(f, 6).path, path::GFX);
        // The tag has the key of the fence and value: the same wait the same key, another value another.
        assert_eq!(of_wait(f, 6).key, of_wait(f, 6).key);
        assert_ne!(of_wait(f, 6).key, of_wait(f, 7).key);
        assert_ne!(of_wait(f, 6).key, 0);
        #[cfg(windows)]
        assert!(of_wait(f, 3).age_us < 60_000_000);
        // A null fence says nothing.
        assert_eq!(of_wait(std::ptr::null(), 1), Tag::default());
    }

    /// A set makes the signal's path count its time (the fence's own test says the stamps).
    #[cfg(windows)]
    #[test]
    fn a_set_counts_the_time_of_its_path() {
        let mut f = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
            crate::object::S_OK
        );
        let before = BOOK.sets[path::LATE_COPY as usize].load(Relaxed);
        crate::fence::note_signaller(f, 3, 8);
        crate::fence::tag_late(f, 8);
        crate::fence::set(f, 8);
        #[cfg(windows)]
        assert_eq!(
            BOOK.sets[path::LATE_COPY as usize].load(Relaxed),
            before + 1
        );
        let _ = before;
    }
}

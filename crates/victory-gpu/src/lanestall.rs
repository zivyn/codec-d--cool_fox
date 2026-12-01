//! What the lane was doing in a frame of its own that took long (CUT10; diagnostics builds, `VICTORY_LANE_STALL=<ms>`, 400
//! unless set, `0` off).
//!
//! The lane (`victory-submit`) prepares and sends the title's submissions and its presents. A frame of the lane is the time
//! from one present job's end to the next. CUT9 found 79 % of the stall seconds of the opening cutscene on the lane's side
//! and, for the frames of 2.5 to 5 s, no line that said what the lane was blocked on: its phases (`VICTORY_CRIT`) held a few
//! per cent of the time. This is that line: when a lane frame took more than the threshold, one line (at most one in 700 ms
//! and 300 in a run, the ones left out counted in the next) with
//! - the time split into phases (a phase is stamped with this switch too: the lane's own time in each, nested ones taken
//!   out), idle (the lane at nothing, lists not translated yet, a fence not met: outside the phases) and what no stamp holds;
//! - the three largest of the phases and of the waits (`host::waits` kinds, with the idle ones among them);
//! - the longest single wait with the phase the lane was in, the longest phase span, the longest job, and the longest
//!   sub-step named by the place that times it ([`label`]: a texture refresh waiting for title memory, a call of
//!   Streamline's, the swap chain's `ResizeBuffers`, the texture pass itself);
//! - the events of the frame ([`event`]: the swap chain was resized, frame generation was switched);
//! - what the texture pass did in the meantime (`crate::texpace`): time, MB, slots, and what it left due.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The threshold in ms when `VICTORY_LANE_STALL` is not set.
const DEFAULT_MS: u64 = 400;
/// Room for the phases (the lane has fewer: `crate::crit::PHASE_COUNT`).
const PHASES: usize = 64;
/// The least time between two lines, ns, and the most lines of a run.
const GAP_NS: u64 = 700_000_000;
const MOST_LINES: u64 = 300;

/// The names of the sub-steps, in the order of the numbers of `crate::stallmark`.
pub(crate) const LABELS: [&str; crate::stallmark::COUNT] = [
    "a texture refresh waiting for the texture's own lock",
    "a texture refresh asking the write watch",
    "a texture refresh waiting for title memory to hold still (the runtime remapping)",
    "Streamline's slDLSSGSetOptions (frame generation switched: it makes its resources)",
    "Streamline's constants and tags at the present",
    "the lock of Streamline's calls",
    "the swap chain's ResizeBuffers and the settle before it",
    "Streamline's slDLSSGGetState (the memory estimate)",
    "the texture pass (heap_textures) on the lane",
];

/// The names of the events, by their bits.
const EVENTS_NAMED: [(u64, &str); 3] = [
    (
        crate::stallmark::RESIZED,
        "the swap chain was resized (another size or format)",
    ),
    (
        crate::stallmark::FRAMEGEN_SWITCHED,
        "frame generation was switched on or off",
    ),
    (
        crate::stallmark::FRAMEGEN_OFF_FOR_RESIZE,
        "frame generation was turned off for a resize",
    ),
];

/// The threshold in ms (0: off).
pub(crate) fn threshold_ms() -> u64 {
    static T: OnceLock<u64> = OnceLock::new();
    *T.get_or_init(|| parse_ms(std::env::var("VICTORY_LANE_STALL").ok().as_deref()))
}

fn parse_ms(text: Option<&str>) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MS)
}

/// Whether the lane's frames are looked at.
pub(crate) fn on() -> bool {
    threshold_ms() > 0
}

/// Since the last frame of the lane: its time in each phase, the longest span of one (microseconds, then the phase), the
/// longest wait (microseconds, kind, who, the phase it was in), the longest sub-step (microseconds, its label), the longest
/// job (microseconds, its name's place in [`NAMES`]), and the events.
static PHASE_NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static PHASE_LONG: AtomicU64 = AtomicU64::new(0);
static WAIT_LONG: AtomicU64 = AtomicU64::new(0);
static STEP_LONG: AtomicU64 = AtomicU64::new(0);
static JOB_LONG: AtomicU64 = AtomicU64::new(0);
static EVENTS: AtomicU64 = AtomicU64::new(0);
/// The names of the kinds of job, in the order they were first seen.
static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// When the last frame of the lane ended (ns after the first call, never 0), when the last line was said, lines said, lines
/// left out since, frames seen.
static LAST: AtomicU64 = AtomicU64::new(0);
static LAST_LINE: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// What the texture pass had done at the last frame's end: microseconds, bytes, slots.
static TEXTURE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

fn pack(us: u64, info: u64) -> u64 {
    us << 16 | info & 0xffff
}

/// The lane spent `ns` of its own in phase `id` (the time of the phases nested in it taken out).
pub(crate) fn phase(id: usize, ns: u64) {
    if !on() {
        return;
    }
    PHASE_NS[id.min(PHASES - 1)].fetch_add(ns, Relaxed);
    PHASE_LONG.fetch_max(pack(ns / 1000, id as u64), Relaxed);
}

/// The lane waited `ns` for a wait of `kind` for `who` (`host::waits`), in the phase it was in.
pub(crate) fn wait(kind: usize, who: usize, ns: u64) {
    if !on() {
        return;
    }
    let inside = crate::crit::current_phase().map_or(0, |p| p as u64 + 1);
    WAIT_LONG.fetch_max(
        pack(
            ns / 1000,
            kind as u64 & 31 | (who as u64 & 15) << 5 | (inside & 127) << 9,
        ),
        Relaxed,
    );
}

/// The lane spent `ns` at a sub-step a place names ([`label`]). Only the lane is counted.
pub(crate) fn step(what: usize, ns: u64) {
    if !on() || !crate::host::waits::lane() {
        return;
    }
    STEP_LONG.fetch_max(pack(ns / 1000, what as u64), Relaxed);
}

/// Something happened in the lane's frame ([`event`]).
pub(crate) fn event(what: u64) {
    if on() && crate::host::waits::lane() {
        EVENTS.fetch_or(what, Relaxed);
    }
}

/// The lane did a job called `name` that took `ns`.
pub(crate) fn job(name: &'static str, ns: u64) {
    if !on() {
        return;
    }
    let at = {
        let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        match names
            .iter()
            .position(|n| std::ptr::eq(*n, name) || *n == name)
        {
            Some(at) => at,
            None => {
                names.push(name);
                names.len() - 1
            }
        }
    };
    JOB_LONG.fetch_max(pack(ns / 1000, at as u64), Relaxed);
}

/// The indexes of the largest `n` values (not zero), largest first.
pub(crate) fn top(values: &[u64], n: usize) -> Vec<(usize, u64)> {
    let mut all: Vec<(usize, u64)> = values
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v > 0)
        .collect();
    all.sort_by_key(|&(i, v)| (std::cmp::Reverse(v), i));
    all.truncate(n);
    all
}

/// Whether a line may be said now: the least time since the last, and the most in a run.
pub(crate) fn allowed(now: u64, last_line: u64, lines: u64) -> bool {
    lines < MOST_LINES && (last_line == 0 || now.saturating_sub(last_line) >= GAP_NS)
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// A frame of the lane ended (a present job's end): `deltas` is its time in each kind of `host::waits` wait, the kinds from
/// `idle_from` on being idle ones.
pub(crate) fn frame_end(deltas: &[u64], idle_from: usize) {
    if !on() {
        return;
    }
    let now = now_ns();
    let last = LAST.swap(now, Relaxed);
    let phases: Vec<u64> = PHASE_NS.iter().map(|p| p.swap(0, Relaxed)).collect();
    let (phase_long, wait_long, step_long, job_long, events) = (
        PHASE_LONG.swap(0, Relaxed),
        WAIT_LONG.swap(0, Relaxed),
        STEP_LONG.swap(0, Relaxed),
        JOB_LONG.swap(0, Relaxed),
        EVENTS.swap(0, Relaxed),
    );
    let number = FRAMES.fetch_add(1, Relaxed) + 1;
    let stands = stand_text();
    let (us, bytes, slots) = crate::texpace::totals();
    let before = [
        TEXTURE[0].swap(us, Relaxed),
        TEXTURE[1].swap(bytes, Relaxed),
        TEXTURE[2].swap(slots, Relaxed),
    ];
    if last == 0 {
        return;
    }
    let wall = now - last;
    if wall < threshold_ms() * 1_000_000 {
        return;
    }
    let lines = LINES.load(Relaxed);
    if !allowed(now, LAST_LINE.load(Relaxed), lines) {
        LEFT_OUT.fetch_add(1, Relaxed);
        return;
    }
    LAST_LINE.store(now, Relaxed);
    LINES.fetch_add(1, Relaxed);
    let left_out = LEFT_OUT.swap(0, Relaxed);
    let phase_total: u64 = phases.iter().sum();
    let idle: u64 = deltas.iter().skip(idle_from).sum();
    let accounted = phase_total + idle;
    let mut text = format!(
        "lane stall (VICTORY_LANE_STALL={}): lane frame {number} took {:.0} ms present to present: {:.0} ms in phases, {:.0} ms idle, {:.0} ms in no phase and not idle",
        threshold_ms(),
        ms(wall),
        ms(phase_total),
        ms(idle),
        ms(wall.saturating_sub(accounted)),
    );
    let phase_names = |i: usize| crate::crit::phase_name(i);
    let list = |items: Vec<(usize, u64)>, name: &dyn Fn(usize) -> String| -> String {
        if items.is_empty() {
            "none".to_string()
        } else {
            items
                .iter()
                .map(|&(i, v)| format!("{} {:.0} ms", name(i), ms(v)))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    text += &format!(
        "; top phases: {}; top waits (idle ones among them): {}",
        list(top(&phases, 3), &|i| phase_names(i).to_string()),
        list(top(deltas, 3), &|k| crate::host::waits::kind_name(k)
            .to_string()),
    );
    if wait_long > 0 {
        let (us, info) = (wait_long >> 16, wait_long & 0xffff);
        let inside = info >> 9 & 127;
        text += &format!(
            "; longest wait {:.0} ms: {} for {}{}",
            us as f64 / 1e3,
            crate::host::waits::kind_name((info & 31) as usize),
            crate::host::waits::who_name((info >> 5 & 15) as usize),
            if inside > 0 {
                format!(", in phase {}", phase_names(inside as usize - 1))
            } else {
                ", outside the phases".to_string()
            },
        );
    }
    if phase_long > 0 {
        text += &format!(
            "; longest phase span {:.0} ms in {}",
            (phase_long >> 16) as f64 / 1e3,
            phase_names((phase_long & 0xffff) as usize),
        );
    }
    if job_long > 0 {
        let names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        text += &format!(
            "; longest job {:.0} ms: {}",
            (job_long >> 16) as f64 / 1e3,
            names
                .get((job_long & 0xffff) as usize)
                .copied()
                .unwrap_or("?")
        );
    }
    if step_long > 0 {
        text += &format!(
            "; longest sub-step {:.0} ms: {}",
            (step_long >> 16) as f64 / 1e3,
            LABELS
                .get((step_long & 0xffff) as usize)
                .copied()
                .unwrap_or("?")
        );
    }
    let happened: Vec<&str> = EVENTS_NAMED
        .iter()
        .filter(|(bit, _)| events & bit != 0)
        .map(|&(_, name)| name)
        .collect();
    if !happened.is_empty() {
        text += &format!("; events: {}", happened.join(", "));
    }
    if let Some(stands) = stands {
        text += &format!("; stands at the gate this frame: {stands}");
    }
    let (left, age_frames, age_ms) = crate::texpace::left_now();
    text += &format!(
        "; texture pass meanwhile: {:.0} ms, {:.1} MB, {} slots uploaded; left due {left} slots, the oldest {age_frames} frames / {age_ms} ms",
        us.saturating_sub(before[0]) as f64 / 1e3,
        bytes.saturating_sub(before[1]) as f64 / (1u64 << 20) as f64,
        slots.saturating_sub(before[2]),
    );
    if left_out > 0 {
        text += &format!(
            "; {left_out} lane frames over the threshold since the last line were left out"
        );
    }
    tracing::info!("{text}");
}

// ---------------------------------------------------------------------------------------------------------------------
// The stands at the gate (TGATE1 section 3): what the lane stands at when its first entry is held, for how long, and what
// ended each stand.
// ---------------------------------------------------------------------------------------------------------------------

/// What the first entry of the line is, when the lane stands at the gate (`Work::kind`'s text).
pub(crate) const STAND_KINDS: [&str; 5] = [
    "a wait for a fence",
    "a wait for a memory value",
    "a signal behind the line",
    "a submission held",
    "another entry",
];
/// The queues of a stand: the graphics lane, the compute lane's.
const STAND_QUEUES: [&str; 2] = ["graphics", "compute"];
const CELLS: usize = STAND_KINDS.len() * 2;
/// The upper edges of the bins of a stand's length, in microseconds (the last bin takes the rest).
const BIN_EDGES_US: [u64; 8] = [100, 250, 500, 1_000, 2_000, 5_000, 20_000, 100_000];
const BINS: usize = BIN_EDGES_US.len() + 1;

/// The class of the first entry of the line, by what `Work::kind` says of it.
pub(crate) fn stand_class(kind: &str) -> usize {
    if kind.contains("fence") {
        0
    } else if kind.contains("memory value") {
        1
    } else if kind.contains("signal") {
        2
    } else if kind.contains("submission") {
        3
    } else {
        4
    }
}

/// The bin of a stand of `us` microseconds.
pub(crate) fn stand_bin(us: u64) -> usize {
    BIN_EDGES_US
        .iter()
        .position(|&edge| us <= edge)
        .unwrap_or(BINS - 1)
}

/// A stand in progress: the entry it stands at (its number in the line), what it is, how long so far, and what stood behind it
/// at the last look: entries, lists not translated yet, submissions.
struct Stand {
    key: u64,
    cell: usize,
    ns: u64,
    behind: u64,
    untranslated: u64,
    submissions: u64,
}

static CURRENT: Mutex<Option<Stand>> = Mutex::new(None);
/// Per cell, since the last line: stands, nanoseconds, stands ended by a wake, stands ended by the poll (the entry was
/// released at a 1 ms look or went another way), entries behind (sum), stands with a list not translated yet behind,
/// submissions behind (sum); and the length bins.
static STANDS: [[AtomicU64; 7]; CELLS] = [const { [const { AtomicU64::new(0) }; 7] }; CELLS];
static STAND_BINS: [[AtomicU64; BINS]; CELLS] =
    [const { [const { AtomicU64::new(0) }; BINS] }; CELLS];
/// Since the last lane frame, by class of entry: stands that ended, nanoseconds.
static STAND_FRAME: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];

fn close(stand: Stand, woken: bool) {
    let c = &STANDS[stand.cell];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(stand.ns, Relaxed);
    c[if woken { 2 } else { 3 }].fetch_add(1, Relaxed);
    c[4].fetch_add(stand.behind, Relaxed);
    c[5].fetch_add(u64::from(stand.untranslated > 0), Relaxed);
    c[6].fetch_add(stand.submissions, Relaxed);
    STAND_BINS[stand.cell][stand_bin(stand.ns / 1000)].fetch_add(1, Relaxed);
    let class = stand.cell / 2;
    STAND_FRAME[class][0].fetch_add(1, Relaxed);
    STAND_FRAME[class][1].fetch_add(stand.ns, Relaxed);
}

/// The lane stood `ns` more at the gate (`Lane::serve_as`, one wait of at most 1 ms): at entry number `key`, of `kind`
/// (`Work::kind`), on the compute queue or not; `timed_out` says whether the wait ended by the poll (else something woke the
/// lane); what stands behind the entry (entries, lists not translated yet, submissions). Consecutive waits at the same entry
/// are one stand; it ends when the lane is woken or stands at another entry.
pub(crate) fn stand(
    key: u64,
    kind: &str,
    compute: bool,
    ns: u64,
    timed_out: bool,
    behind: [u64; 3],
) {
    if !on() {
        return;
    }
    let cell = stand_class(kind) * 2 + usize::from(compute);
    let mut cur = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
    if cur.as_ref().is_some_and(|c| c.key != key) {
        if let Some(done) = cur.take() {
            close(done, false);
        }
    }
    let at = cur.get_or_insert(Stand {
        key,
        cell,
        ns: 0,
        behind: 0,
        untranslated: 0,
        submissions: 0,
    });
    at.ns += ns;
    at.behind = behind[0];
    at.untranslated = at.untranslated.max(behind[1]);
    at.submissions = behind[2];
    if !timed_out {
        if let Some(done) = cur.take() {
            close(done, true);
        }
    }
}

/// The line of the frame-rate meter: the stands of the window, per kind of entry and queue.
pub(crate) fn stand_line(frames: f64) {
    if !on() {
        return;
    }
    let edges = ["0.1", "0.25", "0.5", "1", "2", "5", "20", "100", "more"];
    for cell in 0..CELLS {
        let c: Vec<u64> = STANDS[cell].iter().map(|n| n.swap(0, Relaxed)).collect();
        let bins: Vec<u64> = STAND_BINS[cell]
            .iter()
            .map(|n| n.swap(0, Relaxed))
            .collect();
        if c[0] == 0 {
            continue;
        }
        let n = c[0] as f64;
        let hist: Vec<String> = bins
            .iter()
            .zip(edges)
            .filter(|&(&b, _)| b > 0)
            .map(|(b, e)| format!("<={e} ms {b}"))
            .collect();
        tracing::info!(
            "lane stood at the gate per frame, at {} on the {} queue (VICTORY_LANE_STALL): {:.2} stands, {:.2} ms (mean {:.2} ms), ended by a wake {:.2} and by the 1 ms poll {:.2} (a poll loses up to 1 ms of what the entry waited for); \
             behind the held entry per stand: {:.1} entries, {:.1} of them submissions, {:.0} % of the stands had a list not translated yet behind; stand lengths in the window: {}",
            STAND_KINDS[cell / 2],
            STAND_QUEUES[cell % 2],
            n / frames,
            c[1] as f64 / 1e6 / frames,
            c[1] as f64 / 1e6 / n,
            c[2] as f64 / frames,
            c[3] as f64 / frames,
            c[4] as f64 / n,
            c[6] as f64 / n,
            100.0 * c[5] as f64 / n,
            hist.join(", "),
        );
    }
}

/// The stands that ended since the last lane frame, for the lane-stall line: a text, or none.
fn stand_text() -> Option<String> {
    let mut parts = Vec::new();
    for (class, name) in STAND_KINDS.iter().enumerate() {
        let (n, ns) = (
            STAND_FRAME[class][0].swap(0, Relaxed),
            STAND_FRAME[class][1].swap(0, Relaxed),
        );
        if n > 0 {
            parts.push(format!("{name} {:.0} ms in {n} stands", ms(ns)));
        }
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threshold_is_400_ms_unless_said_and_zero_is_off() {
        assert_eq!(parse_ms(None), 400);
        assert_eq!(parse_ms(Some("")), 400);
        assert_eq!(parse_ms(Some("250")), 250);
        assert_eq!(parse_ms(Some(" 0 ")), 0);
        assert_eq!(parse_ms(Some("soon")), 400);
    }

    #[test]
    fn the_top_of_the_values_is_the_largest_first_and_never_zero() {
        assert_eq!(top(&[0, 5, 0, 9, 7, 9], 3), vec![(3, 9), (5, 9), (4, 7)]);
        assert_eq!(top(&[0, 0], 3), vec![]);
        assert_eq!(top(&[4], 3), vec![(0, 4)]);
    }

    #[test]
    fn the_lines_are_a_gap_apart_and_a_run_has_at_most_so_many() {
        assert!(allowed(5, 0, 0));
        assert!(!allowed(GAP_NS + 5, 6, 1));
        assert!(allowed(GAP_NS + 6, 6, 1));
        assert!(!allowed(10 * GAP_NS, 1, MOST_LINES));
    }

    #[test]
    fn a_longest_wait_keeps_its_kind_its_who_and_its_phase() {
        let info = 21u64 | 6 << 5 | 12 << 9;
        let packed = pack(1234, info);
        assert_eq!(packed >> 16, 1234);
        assert_eq!(packed & 31, 21);
        assert_eq!(packed >> 5 & 15, 6);
        assert_eq!(packed >> 9 & 127, 12);
        // A longer one wins the maximum whatever its info.
        assert!(pack(1235, 0) > pack(1234, 0xffff));
    }

    #[test]
    fn a_stand_is_classed_by_its_entry_and_binned_by_its_length() {
        assert_eq!(
            stand_class("the first of the line is a wait for a fence"),
            0
        );
        assert_eq!(
            stand_class("the first of the line is a wait for a memory value"),
            1
        );
        assert_eq!(stand_class("the first of the line is a signal"), 2);
        assert_eq!(stand_class("the first of the line is a submission"), 3);
        assert_eq!(stand_class("the first of the line is a present"), 4);
        assert_eq!(stand_bin(0), 0);
        assert_eq!(stand_bin(100), 0);
        assert_eq!(stand_bin(101), 1);
        assert_eq!(stand_bin(1_000), 3);
        assert_eq!(stand_bin(1_001), 4);
        assert_eq!(stand_bin(100_000), 7);
        assert_eq!(stand_bin(100_001), BINS - 1);
    }

    #[test]
    fn polls_at_one_entry_are_one_stand_that_ends_by_a_wake_or_by_another_entry() {
        // (The counters are shared with the other tests' lanes: only differences are read.)
        let cell = stand_class("a wait for a memory value") * 2;
        let at = |i: usize| STANDS[cell][i].load(Relaxed);
        let before = [at(0), at(2), at(3)];
        stand(
            9_000_001,
            "a wait for a memory value",
            false,
            1_000_000,
            true,
            [3, 1, 2],
        );
        stand(
            9_000_001,
            "a wait for a memory value",
            false,
            1_000_000,
            true,
            [3, 1, 2],
        );
        stand(
            9_000_001,
            "a wait for a memory value",
            false,
            400_000,
            false,
            [3, 0, 2],
        );
        stand(
            9_000_002,
            "a wait for a memory value",
            false,
            1_000_000,
            true,
            [0, 0, 0],
        );
        stand(
            9_000_003,
            "a wait for a memory value",
            false,
            1_000_000,
            true,
            [0, 0, 0],
        );
        // The first stand (2.4 ms) ended by a wake, the second when the lane stood at the third (a test lane of another test may
        // close one early: only that stands were counted is asserted).
        assert!(at(0) > before[0] && at(2) + at(3) > before[1] + before[2]);
    }

    #[test]
    fn the_names_agree_with_the_places() {
        assert_eq!(LABELS.len(), crate::stallmark::COUNT);
        assert!(LABELS.iter().all(|n| !n.is_empty()));
        assert!(LABELS[crate::stallmark::RESIZE].contains("ResizeBuffers"));
        assert!(LABELS[crate::stallmark::SL_SET_OPTIONS].contains("slDLSSGSetOptions"));
        assert!(LABELS[crate::stallmark::TEXTURE_PASS].contains("texture pass"));
        assert!(crate::crit::PHASE_COUNT <= PHASES);
        let bits: u64 = EVENTS_NAMED.iter().map(|&(b, _)| b).sum();
        assert_eq!(bits, 7);
    }
}

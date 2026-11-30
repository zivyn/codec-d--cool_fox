//! GEOM1: torn polygons in the opening cutscene's phone close-up (spikes and stretched triangles with the right
//! textures: the positions or the indices of a few vertices are wrong, not the textures).
//!
//! Nothing here changes what is drawn unless `VICTORY_GEOM_BARRIER` is 1 or 2 or `VICTORY_GEOM_HOLD` is on. Three switches,
//! all off by default:
//!
//! - `VICTORY_GEOM_LOOK=1`: counts what the geometry of a frame is read from and says it in one line a second
//!   (`geometry reads per frame ...`): the vertex and index views of draws (how many, how many bytes), and of
//!   them the ones whose bytes lie under a declared shader write of a submission in the air (a skinned mesh read
//!   where compute skinning wrote it), the ones on a copy marked GPU-only (refreshes of it skip what nobody told
//!   of a write), the ones on a copy in the PC's memory, and the ones that found no copy at all (the host gives
//!   such a slot an empty view, which reads zeros: a vertex at the origin is a spike to the origin). Also the
//!   draws made after a dispatch of the same list with no barrier or pipeline sync of the title between them
//!   (the host orders nothing between a dispatch and a draw by itself: a draw that reads what the dispatch
//!   wrote with no such wait of the title between them reads it half written), and the first of each such pair of
//!   programs is named in the log (`geometry: a draw follows a dispatch with no wait between`, 16 pairs at most).
//!   The line is read against the shot's time: a second with nonzero `no copy` or `unsynced` in a torn run and
//!   zero in the clean ones names the cause.
//! - `VICTORY_GEOM_BARRIER=1`: a wait for every earlier shader write (a UAV barrier on every resource) in front of
//!   each draw that follows a dispatch with none of the title's waits between. If the picture is torn in some
//!   runs with this on at the same rate as with it off, the ordering of compute against draws is not the cause.
//!   Costs card time only where the title left such a draw without a wait. `=2` also puts the wait in front of
//!   the first draw of every list, for what an earlier list wrote (lists of one queue overlap on the card, and the
//!   host answers the title's fences by queue order and by a wait of the CPU for values, not by a barrier).
//! - `VICTORY_GEOM_HOLD=1` (GEOM2): a draw whose vertex or index view has no copy that covers it is not recorded
//!   (the copy is looked for again a few times first, with a short pause: a card at its budget refuses a copy in
//!   bursts), instead of reading zeros (a vertex at the origin is a spike to the origin, a fan across the frame);
//!   and a view that lies under a shader write of a submission in the air gets a wait for every earlier shader write
//!   in front of the draw (once until the next dispatch or wait of the title). Each case is counted in the line.
//!
//! The decisions are the pure functions [`decide`], [`retry`] and [`Pending::covered`].

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::precise::{Access, Span};

/// What is counted. The order is the order of [`COUNTS`].
#[derive(Clone, Copy)]
pub(crate) enum C {
    /// Vertex buffer views of draws, and their bytes.
    VertexViews,
    VertexBytes,
    /// Index buffer views of draws, and their bytes.
    IndexViews,
    IndexBytes,
    /// Of those views: under a declared shader write of a flight, on a GPU-only copy, on a copy in the PC's
    /// memory.
    UnderFlight,
    GpuOnly,
    InPcMemory,
    /// A vertex or index view whose bytes lie in no copy (the host's view is empty and reads zeros).
    NoCopy,
    /// Draws after a dispatch with no wait of the title between, and the runs of them (the first of each).
    Unsynced,
    Runs,
    /// Waits put in front of such draws (`VICTORY_GEOM_BARRIER=1`).
    Barriers,
    /// Buffer views (of draws' tables, shader or unordered access) made with no copy to show, and ones left null
    /// (off an element of their copy, or refused by the host): a shader reads zeros through either.
    ViewsNoCopy,
    ViewsNull,
    /// A vertex or index view longer than the copy that holds it (the rest is read as zeros).
    Short,
    /// A vertex slot the input layout reads that the title left empty (address or size 0).
    EmptySlot,
    /// `VICTORY_GEOM_HOLD`: a copy found only on a later try, draws not recorded for want of a copy or for a short
    /// view, and waits put in front of draws that read what a flight in the air writes.
    HoldRetried,
    HoldSkipped,
    HoldWaits,
}

const KINDS: usize = 18;

/// Since the last line, and since the start.
static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static TOTALS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// Whether `VICTORY_GEOM_LOOK=1` (read once).
pub(crate) fn look() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GEOM_LOOK"))
}

/// `VICTORY_GEOM_BARRIER`: 0 off, 1 in front of draws after a dispatch of their list with no wait of the title
/// between, 2 as 1 and also in front of the first draw of every list (what an earlier list wrote is waited for:
/// the console orders nothing between lists either, but a title may rely on its fences, which the host does by
/// queue order). Read once.
pub(crate) fn barrier_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_GEOM_BARRIER")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("2") => 2,
            _ if crate::switch::on("VICTORY_GEOM_BARRIER") => 1,
            _ => 0,
        }
    })
}

/// Whether a barrier goes in front of draws after a dispatch.
pub(crate) fn barrier_on() -> bool {
    barrier_mode() > 0
}

/// Whether `VICTORY_GEOM_HOLD=1` (read once): a draw with no copy for its geometry is held back, a view under a
/// flight's shader write is waited for.
pub(crate) fn hold() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GEOM_HOLD"))
}

/// Whether the draws and dispatches are followed at all.
pub(crate) fn active() -> bool {
    look() || barrier_on() || hold() || race()
}

/// Whether `VICTORY_GEOM_RACE=1` (read once, GEOM3): every draw and mesh dispatch is checked against the bytes the
/// dispatches of its list may have written with no wait of the title between (the read and write sets of
/// `State::access`), and counted. Nothing drawn changes.
pub(crate) fn race() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GEOM_RACE"))
}

/// What `VICTORY_GEOM_HOLD` does about one geometry view of a draw.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Hold {
    /// Record the draw as it is.
    Draw,
    /// Put a wait for every earlier shader write in front of it, then record it.
    Wait,
    /// Do not record it: its geometry would be read as zeros.
    Skip,
}

/// The decision for a view: `short` the copy ends before the view does, `flight` a submission in the air declared a
/// shader write over it, `covered` a wait of the title or of ours already follows the last dispatch of the list.
pub(crate) fn decide(short: bool, flight: bool, covered: bool) -> Hold {
    if short {
        Hold::Skip
    } else if flight && !covered {
        Hold::Wait
    } else {
        Hold::Draw
    }
}

/// How many more times a missing copy is looked for, and the pause before each (milliseconds).
const TRIES: u32 = 2;
const PAUSE_MS: u64 = 1;

/// `look` until it finds something, at most [`TRIES`] more times, with `pause` before each: `(found, tries used)`.
pub(crate) fn retry<T>(
    mut look: impl FnMut() -> Option<T>,
    mut pause: impl FnMut(),
) -> (Option<T>, u32) {
    for used in 1..=TRIES {
        pause();
        if let found @ Some(_) = look() {
            return (found, used);
        }
    }
    (None, TRIES)
}

/// The copy of the title memory `[address, address + len)` a draw's vertex or index view reads (as
/// `shadow::find_any`); with `VICTORY_GEOM_HOLD` a missing one is looked for again ([`retry`]) before it is given up.
pub(crate) fn find(address: u64, len: u64) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let found = crate::shadow::find_any(address, len);
    if found.is_some() || !hold() {
        return found;
    }
    let (found, _) = retry(
        || crate::shadow::find_any(address, len),
        || std::thread::sleep(std::time::Duration::from_millis(PAUSE_MS)),
    );
    if found.is_some() {
        add(C::HoldRetried, 1);
    }
    found
}

/// Counted (only with `VICTORY_GEOM_LOOK=1`, or a barrier put in).
pub(crate) fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    TOTALS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// A vertex or index view of a draw that was refreshed: `kind` is vertex (false) or index (true), `bytes` its
/// size, and `(flight, gpu_only, on_card)` what its copy says (`Shadow::geom_look`).
pub(crate) fn view(index: bool, bytes: u64, (flight, gpu_only, on_card): (bool, bool, bool)) {
    let (views, size) = if index {
        (C::IndexViews, C::IndexBytes)
    } else {
        (C::VertexViews, C::VertexBytes)
    };
    add(views, 1);
    add(size, bytes);
    if flight {
        add(C::UnderFlight, 1);
    }
    if gpu_only {
        add(C::GpuOnly, 1);
    }
    if !on_card {
        add(C::InPcMemory, 1);
    }
}

/// A buffer view was made with no copy of title memory to show (it is left null: shaders read zeros).
pub(crate) fn view_missing() {
    if look() {
        add(C::ViewsNoCopy, 1);
    }
}

/// A buffer view was left null for another reason (off an element of its copy, refused by the host).
pub(crate) fn view_null() {
    if look() {
        add(C::ViewsNull, 1);
    }
}

/// What a draw does about the dispatches before it in its list, as [`Pending`] decides.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Verdict {
    /// No dispatch is waiting for a wait of the title.
    Ordered,
    /// A dispatch is, and this is the first draw after it. `wait`: a barrier goes in front of it.
    First { wait: bool },
    /// A dispatch is, and an earlier draw already saw it. `wait`: as above (always false after a barrier).
    Again { wait: bool },
}

/// The dispatches of one list since the title last waited for shader writes: a count, whether a draw has seen
/// them, and the program of the last (for the log).
#[derive(Default, Debug)]
pub(crate) struct Pending {
    dispatches: u32,
    seen: bool,
    by: usize,
    /// Whether the list's first draw has been given its turn (`VICTORY_GEOM_BARRIER=2`).
    begun: bool,
    /// A wait (the title's, or ours) came after the last dispatch of the list: shader writes before it are waited
    /// for. False at the start of a list (what earlier lists wrote is not).
    covered: bool,
    /// `VICTORY_GEOM_RACE`: the bytes the dispatches since the title last waited may have written, with the program of
    /// each, and whether one of them wrote somewhere unknown (not bounded by the analysis, or an indirect dispatch).
    writes: Vec<(Span, usize)>,
    writes_any: bool,
}

impl Pending {
    /// A dispatch of the program `by` was recorded.
    pub(crate) fn dispatched(&mut self, by: usize) {
        self.dispatches = self.dispatches.saturating_add(1);
        self.seen = false;
        self.by = by;
        self.covered = false;
    }

    /// Whether a wait already follows the last dispatch of the list.
    pub(crate) fn covered(&self) -> bool {
        self.covered
    }

    /// A wait of ours (`VICTORY_GEOM_HOLD`) goes in now.
    pub(crate) fn cover(&mut self) {
        self.covered = true;
    }

    /// The title waited (a barrier, a barrier group, a pipeline sync or a wait of the list).
    pub(crate) fn waited(&mut self) {
        *self = Pending {
            begun: self.begun,
            covered: true,
            ..Pending::default()
        };
    }

    /// The list's first draw is here: with `VICTORY_GEOM_BARRIER=2` it counts as following a dispatch (of an
    /// earlier list), program 0.
    pub(crate) fn begin(&mut self, mode: u8) {
        if !self.begun {
            self.begun = true;
            if mode >= 2 {
                self.dispatched(0);
            }
        }
    }

    /// `VICTORY_GEOM_RACE`: the dispatch of the program `by` may write `spans` (`None`: anywhere).
    pub(crate) fn race_write(&mut self, spans: Option<&[Span]>, by: usize) {
        match spans {
            None => self.writes_any = true,
            Some(spans) => {
                for &s in spans {
                    if self.writes.len() >= RACE_SPANS {
                        self.writes_any = true;
                        break;
                    }
                    self.writes.push((s, by));
                }
            }
        }
    }

    /// `VICTORY_GEOM_RACE`: a draw (`mesh`: a mesh dispatch) that reads `access.reads` is about to be recorded. Counted:
    /// the draws, those with a dispatch's unwaited writes pending, of them the ones whose reads overlap those writes
    /// (`hazard`) and the ones that cannot be told (`unknown`: reads or writes anywhere), and the draws that read
    /// anywhere. The first of each pair of (dispatch, draw) programs with an overlap is named in the log.
    pub(crate) fn race_read(&mut self, access: &Access, mesh: bool, draw: usize) {
        let k = usize::from(mesh);
        race_add(k, R::Draws, 1);
        if access.reads.is_none() {
            race_add(k, R::ReadsAnywhere, 1);
        }
        if self.writes.is_empty() && !self.writes_any {
            return;
        }
        race_add(k, R::Pending, 1);
        let (bytes, by) = overlap(&self.writes, access.reads.as_deref());
        if bytes > 0 {
            race_add(k, R::Hazard, 1);
            race_add(k, R::HazardBytes, bytes);
            if new_pair(by, draw) {
                tracing::info!(
                    dispatch = %name(by),
                    draw = %name(draw),
                    mesh,
                    bytes,
                    "geometry: a draw reads bytes a dispatch of its list wrote with no wait of the title between (VICTORY_GEOM_RACE)"
                );
            }
        } else if self.writes_any || access.reads.is_none() {
            race_add(k, R::Unknown, 1);
        }
    }

    /// The program of the last dispatch.
    pub(crate) fn by(&self) -> usize {
        self.by
    }

    /// A draw is about to be recorded: with `put` (`VICTORY_GEOM_BARRIER`) the barrier goes in front of it and
    /// the dispatches are no longer waiting.
    pub(crate) fn draw(&mut self, put: bool) -> Verdict {
        if self.dispatches == 0 {
            return Verdict::Ordered;
        }
        let first = !self.seen;
        self.seen = true;
        if put {
            // (The caller asks `by()` before this, to name the pair.)
            *self = Pending {
                begun: self.begun,
                covered: true,
                ..Pending::default()
            };
        }
        if first {
            Verdict::First { wait: put }
        } else {
            Verdict::Again { wait: put }
        }
    }
}

/// The most spans of unwaited writes a [`Pending`] keeps before it says "somewhere".
const RACE_SPANS: usize = 512;

/// What `VICTORY_GEOM_RACE` counts, for vertex-pipeline draws (kind 0) and mesh dispatches (kind 1) apart.
#[derive(Clone, Copy)]
pub(crate) enum R {
    Draws,
    /// Draws with unwaited dispatch writes pending in the list.
    Pending,
    /// Of those: the reads overlap the writes (bytes in `HazardBytes`).
    Hazard,
    HazardBytes,
    /// Of those: no overlap proved, but not excluded either (reads or writes anywhere).
    Unknown,
    /// Draws whose reads are not bounded (title memory by address, a view picked by a computed index).
    ReadsAnywhere,
}

const RACES: usize = 6;
static RACE_COUNTS: [[AtomicU64; RACES]; 2] = [const { [const { AtomicU64::new(0) }; RACES] }; 2];
static RACE_DISPATCHES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn race_add(kind: usize, r: R, n: u64) {
    RACE_COUNTS[kind][r as usize].fetch_add(n, Ordering::Relaxed);
}

/// A dispatch was recorded: with spans of its writes, or (`anywhere`) writing somewhere unknown.
pub(crate) fn race_dispatch(anywhere: bool) {
    RACE_DISPATCHES[usize::from(anywhere)].fetch_add(1, Ordering::Relaxed);
}

/// The bytes of `reads` that lie in `writes` (spans of one key), and the program of the first writer that overlaps.
fn overlap(writes: &[(Span, usize)], reads: Option<&[Span]>) -> (u64, usize) {
    let mut bytes = 0;
    let mut by = 0;
    for r in reads.unwrap_or_default() {
        for (w, who) in writes {
            if r.0 == w.0 && r.1 < w.2 && w.1 < r.2 {
                if bytes == 0 {
                    by = *who;
                }
                bytes += r.2.min(w.2) - r.1.max(w.1);
            }
        }
    }
    (bytes, by)
}

fn race_text(frames: f64) -> String {
    let take =
        |k: usize, r: R| RACE_COUNTS[k][r as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let d0 = RACE_DISPATCHES[0].swap(0, Ordering::Relaxed) as f64 / frames;
    let d1 = RACE_DISPATCHES[1].swap(0, Ordering::Relaxed) as f64 / frames;
    let kind = |k: usize| {
        let draws = take(k, R::Draws);
        let pending = take(k, R::Pending);
        let hazard = take(k, R::Hazard);
        let bytes = take(k, R::HazardBytes) / 1e6;
        let unknown = take(k, R::Unknown);
        let anywhere = take(k, R::ReadsAnywhere);
        format!(
            "{draws:.1} drawn, {pending:.1} with a dispatch's writes unwaited in the list, {hazard:.1} of them reading what it \
             wrote ({bytes:.2} MB), {unknown:.1} not excluded (reads or writes anywhere); {anywhere:.1} read anywhere"
        )
    };
    let (ia, mesh) = (kind(0), kind(1));
    format!(
        "geometry races per frame (VICTORY_GEOM_RACE=1): dispatches {d0:.1} with spans of their writes, {d1:.1} writing \
         anywhere; vertex-pipeline draws: {ia}; mesh dispatches: {mesh}"
    )
}

/// The pairs of (dispatch program, draw program) named in the log so far.
fn pairs() -> &'static Mutex<HashSet<(usize, usize)>> {
    static PAIRS: OnceLock<Mutex<HashSet<(usize, usize)>>> = OnceLock::new();
    PAIRS.get_or_init(Mutex::default)
}

/// Whether the pair is new and room is left to name it (16 at most).
pub(crate) fn new_pair(dispatch: usize, draw: usize) -> bool {
    let mut set = pairs().lock().unwrap_or_else(|e| e.into_inner());
    set.len() < 16 && set.insert((dispatch, draw))
}

/// The name of the title's pipeline `this`, for the log.
pub(crate) fn name(this: usize) -> String {
    crate::pipeline::host_pipeline(this as crate::object::This)
        .map_or_else(|| format!("{this:#x}"), |p| p.name.clone())
}

/// A wait for every earlier shader write, on every resource.
pub(crate) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// The text of the line, from the counts since the last one over `frames`, and since the start.
fn text(now: &[u64; KINDS], total: &[u64; KINDS], frames: f64) -> String {
    let f = |i: C| now[i as usize] as f64 / frames;
    let mb = |i: C| now[i as usize] as f64 / 1e6 / frames;
    format!(
        "geometry reads per frame (VICTORY_GEOM_LOOK=1): {:.1} vertex views ({:.2} MB), {:.1} index views ({:.2} MB); of them under a \
         flight's shader write {:.1}, on a GPU-only copy {:.1}, on a copy in the PC's memory {:.1}, with no copy at all (read as zeros) {:.1}; \
         {:.1} draws after a dispatch with no wait of the title between ({:.1} runs), {:.1} waits put in front of them \
         (VICTORY_GEOM_BARRIER=1); buffer views of tables made with no copy {:.1}, left null {:.1}; \
         views longer than their copy {:.1}, empty vertex slots the layout reads {:.1}; \
         (VICTORY_GEOM_HOLD=1) draws held back {:.1}, copies found on a later try {:.1}, waits put for views under a flight {:.1}; \
         since the start: no copy {}, draws after a dispatch with no wait {} ({} runs), waits put {}, views with no copy {}, left null {}, \
         short {}, empty slots {}, held back {}, found on a later try {}, hold waits {}",
        f(C::VertexViews),
        mb(C::VertexBytes),
        f(C::IndexViews),
        mb(C::IndexBytes),
        f(C::UnderFlight),
        f(C::GpuOnly),
        f(C::InPcMemory),
        f(C::NoCopy),
        f(C::Unsynced),
        f(C::Runs),
        f(C::Barriers),
        f(C::ViewsNoCopy),
        f(C::ViewsNull),
        f(C::Short),
        f(C::EmptySlot),
        f(C::HoldSkipped),
        f(C::HoldRetried),
        f(C::HoldWaits),
        total[C::NoCopy as usize],
        total[C::Unsynced as usize],
        total[C::Runs as usize],
        total[C::Barriers as usize],
        total[C::ViewsNoCopy as usize],
        total[C::ViewsNull as usize],
        total[C::Short as usize],
        total[C::EmptySlot as usize],
        total[C::HoldSkipped as usize],
        total[C::HoldRetried as usize],
        total[C::HoldWaits as usize],
    )
}

/// With the frame line: the counts of the last second. Nothing while the switches are off.
pub(crate) fn line(frames: f64) {
    if !active() {
        return;
    }
    let now: [u64; KINDS] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let total: [u64; KINDS] = std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed));
    if look() || barrier_on() || hold() {
        tracing::info!("{}", text(&now, &total, frames.max(1.0)));
    }
    if race() {
        tracing::info!("{}", race_text(frames.max(1.0)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_that_lies_in_an_unwaited_write_is_counted_by_its_bytes() {
        let writes = [((0, 100, 200), 7usize), ((0, 400, 500), 8)];
        assert_eq!(
            overlap(&writes, Some(&[(0, 0, 100)])),
            (0, 0),
            "touching is not overlapping"
        );
        assert_eq!(
            overlap(&writes, Some(&[(0, 150, 450)])),
            (100, 7),
            "50 + 50, the first writer is named"
        );
        assert_eq!(
            overlap(&writes, Some(&[(1, 150, 450)])),
            (0, 0),
            "another resource"
        );
        assert_eq!(overlap(&writes, None), (0, 0));
    }

    #[test]
    fn the_race_keeps_the_writes_until_the_title_waits() {
        let mut p = Pending::default();
        p.race_write(Some(&[(0, 0, 64)]), 3);
        assert!(!p.writes.is_empty());
        p.race_write(None, 4);
        assert!(p.writes_any);
        p.waited();
        assert!(p.writes.is_empty() && !p.writes_any);
        let many: Vec<Span> = (0..RACE_SPANS as u64 + 5)
            .map(|i| (0, i * 64, i * 64 + 32))
            .collect();
        p.race_write(Some(&many), 5);
        assert!(p.writes_any && p.writes.len() == RACE_SPANS);
    }

    #[test]
    fn a_draw_with_no_dispatch_before_it_is_ordered() {
        let mut p = Pending::default();
        assert_eq!(p.draw(false), Verdict::Ordered);
        assert_eq!(p.draw(true), Verdict::Ordered);
    }

    #[test]
    fn the_first_draw_after_a_dispatch_is_told_and_the_next_ones_are_again() {
        let mut p = Pending::default();
        p.dispatched(7);
        assert_eq!(p.by(), 7);
        assert_eq!(p.draw(false), Verdict::First { wait: false });
        assert_eq!(p.draw(false), Verdict::Again { wait: false });
        // A new dispatch makes the next draw a first again, with the program of the last.
        p.dispatched(9);
        assert_eq!(p.by(), 9);
        assert_eq!(p.draw(false), Verdict::First { wait: false });
    }

    #[test]
    fn a_wait_of_the_title_ends_it() {
        let mut p = Pending::default();
        p.dispatched(1);
        p.dispatched(2);
        p.waited();
        assert_eq!(p.draw(false), Verdict::Ordered);
        assert_eq!(p.by(), 0);
    }

    #[test]
    fn with_the_barrier_one_wait_covers_the_draws_after_it() {
        let mut p = Pending::default();
        p.dispatched(1);
        assert_eq!(p.draw(true), Verdict::First { wait: true });
        assert_eq!(p.draw(true), Verdict::Ordered);
        p.dispatched(1);
        assert_eq!(p.draw(true), Verdict::First { wait: true });
    }

    #[test]
    fn a_pair_is_named_once_and_at_most_sixteen_are() {
        let base = 1 << 40;
        assert!(new_pair(base, base + 1));
        assert!(!new_pair(base, base + 1));
        let named: usize = (0..64)
            .filter(|&i| new_pair(base + 100 + i, base + 1))
            .count();
        assert!(named <= 15);
        assert!(!new_pair(base + 1000, base + 1));
    }

    #[test]
    fn mode_two_counts_the_first_draw_of_a_list_once() {
        let mut p = Pending::default();
        p.begin(1);
        assert_eq!(p.draw(true), Verdict::Ordered);
        let mut p = Pending::default();
        p.begin(2);
        assert_eq!(p.draw(true), Verdict::First { wait: true });
        // Only the first draw of the list: the barrier covers the draws after it, and begin does not run twice.
        p.begin(2);
        assert_eq!(p.draw(true), Verdict::Ordered);
        // A wait of the title does not give the list another first draw.
        p.waited();
        p.begin(2);
        assert_eq!(p.draw(true), Verdict::Ordered);
    }

    #[test]
    fn the_line_divides_by_the_frames_and_names_the_totals() {
        let mut now = [0u64; KINDS];
        let mut total = [0u64; KINDS];
        now[C::VertexViews as usize] = 200;
        now[C::VertexBytes as usize] = 20_000_000;
        now[C::NoCopy as usize] = 4;
        now[C::Unsynced as usize] = 10;
        now[C::Runs as usize] = 2;
        total[C::NoCopy as usize] = 9;
        let line = text(&now, &total, 2.0);
        assert!(line.contains("100.0 vertex views (10.00 MB)"), "{line}");
        assert!(
            line.contains("with no copy at all (read as zeros) 2.0"),
            "{line}"
        );
        assert!(
            line.contains(
                "5.0 draws after a dispatch with no wait of the title between (1.0 runs)"
            ),
            "{line}"
        );
        assert!(line.contains("since the start: no copy 9,"), "{line}");
    }

    #[test]
    fn a_short_view_is_skipped_and_a_view_under_a_flight_waits_once() {
        assert_eq!(decide(false, false, false), Hold::Draw);
        assert_eq!(decide(false, false, true), Hold::Draw);
        assert_eq!(decide(false, true, true), Hold::Draw);
        assert_eq!(decide(false, true, false), Hold::Wait);
        // A view that does not reach its end is skipped whatever else is true.
        assert_eq!(decide(true, true, true), Hold::Skip);
        assert_eq!(decide(true, false, false), Hold::Skip);
    }

    #[test]
    fn a_wait_covers_the_draws_until_the_next_dispatch() {
        let mut p = Pending::default();
        // The start of a list: what earlier lists wrote is not waited for.
        assert!(!p.covered());
        assert_eq!(decide(false, true, p.covered()), Hold::Wait);
        p.cover();
        assert_eq!(decide(false, true, p.covered()), Hold::Draw);
        // A dispatch writes again: the next view under a flight waits again.
        p.dispatched(3);
        assert_eq!(decide(false, true, p.covered()), Hold::Wait);
        // The title's own wait covers it, and so does the barrier of `VICTORY_GEOM_BARRIER`.
        p.waited();
        assert!(p.covered());
        p.dispatched(3);
        assert!(!p.covered());
        assert_eq!(p.draw(true), Verdict::First { wait: true });
        assert!(p.covered());
        // A wait of the title leaves no dispatch pending.
        p.dispatched(3);
        p.waited();
        assert_eq!(p.draw(false), Verdict::Ordered);
    }

    #[test]
    fn a_missing_copy_is_looked_for_again_a_few_times_and_the_try_that_finds_it_is_said() {
        let mut calls = 0;
        let mut pauses = 0;
        let (found, used) = retry(
            || {
                calls += 1;
                (calls == 2).then_some(7)
            },
            || pauses += 1,
        );
        assert_eq!((found, used, calls, pauses), (Some(7), 2, 2, 2));
        // Found on the first retry: one pause.
        let mut pauses = 0;
        assert_eq!(retry(|| Some(1), || pauses += 1), (Some(1), 1));
        assert_eq!(pauses, 1);
        // Never found: given up after the tries, each with its pause.
        let mut pauses = 0;
        let (found, used) = retry(|| None::<u8>, || pauses += 1);
        assert_eq!((found, used, pauses), (None, TRIES, TRIES));
    }

    #[test]
    fn the_line_names_what_the_hold_did() {
        let mut now = [0u64; KINDS];
        let mut total = [0u64; KINDS];
        now[C::HoldSkipped as usize] = 6;
        now[C::HoldRetried as usize] = 2;
        now[C::HoldWaits as usize] = 4;
        now[C::Short as usize] = 2;
        now[C::EmptySlot as usize] = 8;
        total[C::HoldSkipped as usize] = 11;
        let line = text(&now, &total, 2.0);
        assert!(
            line.contains("draws held back 3.0, copies found on a later try 1.0, waits put for views under a flight 2.0"),
            "{line}"
        );
        assert!(
            line.contains(
                "views longer than their copy 1.0, empty vertex slots the layout reads 4.0"
            ),
            "{line}"
        );
        assert!(line.contains("held back 11,"), "{line}");
    }

    #[test]
    fn the_barrier_waits_on_every_resource() {
        let b = uav_barrier();
        assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        // SAFETY: the union member the type names.
        assert!(unsafe { b.Anonymous.UAV.pResource.is_none() });
    }
}

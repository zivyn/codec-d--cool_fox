//! GEOM1: torn polygons in the opening cutscene's phone close-up (spikes and stretched triangles with the right
//! textures: the positions or the indices of a few vertices are wrong, not the textures).
//!
//! Nothing here changes what is drawn unless `VICTORY_GEOM_BARRIER` is 1 or 2. Two switches, both off by default:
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

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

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
}

const KINDS: usize = 13;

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

/// Whether the draws and dispatches are followed at all.
pub(crate) fn active() -> bool {
    look() || barrier_on()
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
}

impl Pending {
    /// A dispatch of the program `by` was recorded.
    pub(crate) fn dispatched(&mut self, by: usize) {
        self.dispatches = self.dispatches.saturating_add(1);
        self.seen = false;
        self.by = by;
    }

    /// The title waited (a barrier, a barrier group, a pipeline sync or a wait of the list).
    pub(crate) fn waited(&mut self) {
        *self = Pending {
            begun: self.begun,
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
         (VICTORY_GEOM_BARRIER=1); buffer views of tables made with no copy {:.1}, left null {:.1};          since the start: no copy {}, draws after a dispatch with no wait {} ({} runs), waits put {}, views with no copy {}, left null {}",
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
        total[C::NoCopy as usize],
        total[C::Unsynced as usize],
        total[C::Runs as usize],
        total[C::Barriers as usize],
        total[C::ViewsNoCopy as usize],
        total[C::ViewsNull as usize],
    )
}

/// With the frame line: the counts of the last second. Nothing while the switches are off.
pub(crate) fn line(frames: f64) {
    if !active() {
        return;
    }
    let now: [u64; KINDS] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let total: [u64; KINDS] = std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed));
    tracing::info!("{}", text(&now, &total, frames.max(1.0)));
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_barrier_waits_on_every_resource() {
        let b = uav_barrier();
        assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        // SAFETY: the union member the type names.
        assert!(unsafe { b.Anonymous.UAV.pResource.is_none() });
    }
}

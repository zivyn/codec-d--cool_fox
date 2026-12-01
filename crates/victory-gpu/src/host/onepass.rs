//! One walk over the steps of a submission's lists (`VICTORY_ONE_PASS`; on unless `=0` since integ55, with `VICTORY_LEAN_STEPS`).
//!
//! A submission's lists hold some 26,000 steps a frame, 21,800 of them refreshes of some 4,500 copies, and the
//! submitting thread went over them four times, each time looking each copy up in a table by its address: what to ask
//! the write watch about (`ask_spans`, and a read of the copy's own flags at every step), the copies flights may be
//! writing (`stale_under_flights`, again in `settle_stale`'s rounds), what is refreshed in front of the steps
//! (`Batch::refresh_front`), and the steps themselves (`HostList::run_deferred`, which asks `Batch::covered` of every
//! refresh).
//!
//! Here each list is summarized once, when it is closed (by the thread that translated it; by the submitting thread if it
//! was not: `Summary`), and the lists of a submission are looked through once, when the submission knows them: each distinct copy gets a number the first
//! time a step names it (one lookup by address for a copy that is not the one before, one hold on it), and the steps
//! that matter to the four users are written down as records of that number and the range: a refresh, a range given
//! to shaders (`GpuWrite`), a texture. Each user then goes over the records, which are in one flat table the thread
//! keeps for the next submission, and finds its copy by number in a table, not by address in a hash.
//!
//! What stays as it was: the order of the steps (the records are in the order of the lists, and a list put in front
//! of the others, as the planning's own list is when the asking was begun beside the planning, goes first), the moment
//! each question is asked of a copy (`asked_ahead` when the asking is gathered, `writes_pending` when the copies flights
//! may write are looked for: once for each copy, not at each step, but at the same moment), and what each user decides
//! (the tests compare each with the walk it replaces). Nothing a pass holds outlives the submission: it is emptied
//! when it is given back, and the holds on the copies go with it.

use super::scratch::Reset;
use super::*;
use crate::shadow::Shadow;
use std::sync::Arc;

/// Whether the lists are looked through once (on unless `VICTORY_ONE_PASS=0` since integ55, SCR-A/B; with `VICTORY_LEAN_STEPS`,
/// which is on too): 0.1 ms a frame of a pass's own, in place of four walks of the steps, each with a table of copies by
/// address. Off in this crate's own tests unless `=1`.
pub(super) fn on() -> bool {
    // (May change while the title runs, `VICTORY_AB`: a submission reads it once, makes its pass and uses it to the end.)
    crate::ab::live_flag_bundle!("VICTORY_ONE_PASS")
}

/// Since the last frame-rate line: lists looked through, records made, copies met, microseconds spent making them, and
/// lists whose steps did not agree with their records when they were followed (it should be none), and lists whose summary
/// the submitting thread had to make (the others were made by the thread that closed them).
static STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, std::sync::atomic::Ordering::Relaxed) as f64)
        .collect();
    if s[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the steps of the lists looked through once, per frame (VICTORY_ONE_PASS): {:.0} lists, {:.0} records of {:.0} copies, {:.2} ms taking them in ({:.0} of the lists summarized by the submitting thread, the others when they were closed); {:.0} lists whose steps did not agree with their records",
        s[0] / frames,
        s[1] / frames,
        s[2] / frames,
        s[3] / 1000.0 / frames,
        s[5] / frames,
        s[4] / frames
    );
}

/// A list's summary was made by the submitting thread.
pub(super) fn made_on_the_lane() {
    STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The steps the card's plan takes (their lists by address, their places in them) for each of `ids` (the addresses of the
/// lists of the submission, in order): the places, in order. A list that is named twice has them under both.
pub(super) fn steps_by_list(
    steps: impl Iterator<Item = (usize, usize)>,
    ids: &[usize],
) -> Vec<Vec<usize>> {
    let mut at: ByCopy<Vec<usize>> = ByCopy::default();
    for (n, &id) in ids.iter().enumerate() {
        at.entry(id).or_default().push(n);
    }
    let mut by = vec![Vec::new(); ids.len()];
    for (list, i) in steps {
        for &n in at.get(&list).into_iter().flatten() {
            by[n].push(i);
        }
    }
    by.iter_mut().for_each(|steps| steps.sort_unstable());
    by
}

/// Whether a step is one of `mine` (in order), asked for steps in order: one look forward each, not a search.
pub(super) fn taken_in_order(mine: &[usize]) -> impl FnMut(usize) -> bool + '_ {
    let mut at = 0;
    move |i| {
        while at < mine.len() && mine[at] < i {
            at += 1;
        }
        mine.get(at) == Some(&i)
    }
}

/// A list of steps that can be looked through: a host list (under its lock, as the walks always did) or, in tests,
/// a vector.
pub(super) trait StepList {
    fn steps<R>(&self, with: impl FnOnce(&[Step]) -> R) -> R;

    /// What the steps are to the four users ([`Summary`]): the one the list keeps, made when the list is
    /// closed by the thread that translated it, if it has one that is of the steps it has now.
    fn summary(&self) -> Arc<Summary>;
}

impl StepList for &HostList {
    fn steps<R>(&self, with: impl FnOnce(&[Step]) -> R) -> R {
        with(&self.deferred().copies)
    }

    fn summary(&self) -> Arc<Summary> {
        self.kept_summary(true)
    }
}

#[cfg(test)]
impl StepList for Vec<Step> {
    fn steps<R>(&self, with: impl FnOnce(&[Step]) -> R) -> R {
        with(self)
    }

    fn summary(&self) -> Arc<Summary> {
        Arc::new(Summary::of(self))
    }
}

/// What a list's steps are to the four users, by the number the copy has in the list: made once for a list, by the
/// thread that closes it, and kept with it. A submission's pass takes the records of each of its lists, with the
/// numbers of the copies changed to the submission's own, and never reads the steps of a refresh.
pub(super) struct Summary {
    /// How many steps the list had: the summary is of a list that has no other number.
    pub(super) steps: usize,
    /// The steps that read or write title memory on the CPU or that run something, each with its place in the list, in
    /// the order of the list: what the planning of the card's steps, the look for what flights stop and the joining of
    /// parts read of them (the refreshes and the ranges given to shaders are the records below).
    ops: Vec<(u32, Op)>,
    /// The ranges given to shaders (`GpuWrite`), in the order of the list: the copy by its number in the list, from, to.
    writes: Vec<(u32, usize, usize)>,
    has_placed: bool,
    has_copy_or_run: bool,
    /// The copies the refreshes and ranges given to shaders name, by their number in the list.
    copies: Vec<Arc<Shadow>>,
    /// The record of each of them in the dense index of the lane driven by the pages written (`crate::dirtylane`; `NONE` with
    /// the lane off): a copy's is given when it is made and kept until it is gone, and the list holds the copy.
    slots: Vec<u32>,
    textures: Vec<Arc<crate::texture::Staging>>,
    /// One record for each step, in the order of the list.
    recs: Vec<Rec>,
}

/// A step that is not a refresh or a range given to shaders, as the walks over the steps see it.
#[derive(Clone, Copy)]
pub(super) enum Op {
    Copy {
        dst: usize,
        src: usize,
        len: usize,
    },
    Fill {
        src: usize,
        len: usize,
        /// Its memory can be given the bytes on the card.
        to: bool,
    },
    /// A texture, by its place among the list's textures.
    Texture(u32),
    Plane {
        at: usize,
        len: usize,
    },
    /// Work that reads title memory `[from, to)` (not empty) and writes host memory only.
    Host {
        from: usize,
        to: usize,
    },
    /// A copy at its place ([`place`]).
    Placed {
        dst: usize,
        src: usize,
        len: usize,
    },
    Run,
}

impl Summary {
    /// The steps that read or write title memory on the CPU, with their places, in order.
    pub(super) fn ops(&self) -> &[(u32, Op)] {
        &self.ops
    }

    /// Whether the list has a copy at its place among its steps.
    pub(super) fn has_placed(&self) -> bool {
        self.has_placed
    }

    /// Whether the list has a title buffer copy or work that may write title memory among its steps.
    pub(super) fn has_copy_or_run(&self) -> bool {
        self.has_copy_or_run
    }

    /// The memory of the texture `k` of the list, now (from, bytes).
    pub(super) fn texture_memory(&self, k: u32) -> (usize, usize) {
        self.textures[k as usize].memory()
    }

    /// The refreshes among the steps, in order: the copy's address, from, to.
    pub(super) fn refreshes(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.recs
            .iter()
            .filter(|rec| rec.what & (WRITE | TEXTURE | EVENT) == 0)
            .map(|rec| {
                (
                    Arc::as_ptr(&self.copies[rec.what as usize]) as usize,
                    rec.from,
                    rec.to,
                )
            })
    }

    /// The ranges given to shaders, in order: the copy, from, to.
    pub(super) fn written(&self) -> impl Iterator<Item = (&Arc<Shadow>, usize, usize)> + '_ {
        self.writes
            .iter()
            .map(|&(copy, from, to)| (&self.copies[copy as usize], from, to))
    }

    fn note(&mut self, index: usize, op: Op) {
        self.has_placed |= matches!(op, Op::Placed { .. });
        self.has_copy_or_run |= matches!(op, Op::Copy { .. } | Op::Run);
        self.ops.push((index as u32, op));
    }

    /// The summary of `steps`.
    pub(super) fn of(steps: &[Step]) -> Summary {
        thread_local! {
            static AT: std::cell::RefCell<ByCopy<u32>> = std::cell::RefCell::new(ByCopy::default());
        }
        let mut at = scratch::Lean::of(&AT, true);
        let mut summary = Summary {
            steps: steps.len(),
            ops: Vec::new(),
            writes: Vec::new(),
            has_placed: false,
            has_copy_or_run: false,
            copies: Vec::new(),
            slots: Vec::new(),
            textures: Vec::new(),
            recs: Vec::with_capacity(steps.len()),
        };
        let lane = crate::dirtylane::on();
        // The steps of a list name one copy several on end (the views of a draw).
        let mut last = (0usize, 0u32);
        for (index, step) in steps.iter().enumerate() {
            let (shadow, rec) = match step {
                Step::Refresh(shadow, from, len) => (
                    Some(shadow),
                    Rec {
                        what: 0,
                        from: *from,
                        to: *from + *len,
                    },
                ),
                Step::GpuWrite(shadow, ..) => (
                    Some(shadow),
                    Rec {
                        what: WRITE,
                        from: 0,
                        to: index,
                    },
                ),
                Step::Texture(staging) => {
                    summary.textures.push(staging.clone());
                    let place = summary.textures.len() - 1;
                    summary.note(index, Op::Texture(place as u32));
                    (
                        None,
                        Rec {
                            what: TEXTURE,
                            from: place,
                            to: index,
                        },
                    )
                }
                other => {
                    match other {
                        &Step::Copy(dst, src, len) => {
                            summary.note(index, Op::Copy { dst, src, len })
                        }
                        Step::Fill(_, src, len, to) => summary.note(
                            index,
                            Op::Fill {
                                src: *src,
                                len: *len,
                                to: to.is_some(),
                            },
                        ),
                        &Step::Plane((at, len), _) => summary.note(index, Op::Plane { at, len }),
                        &Step::Host(_, (from, to), _) if from < to => {
                            summary.note(index, Op::Host { from, to })
                        }
                        Step::Placed(p) => summary.note(
                            index,
                            Op::Placed {
                                dst: p.dst,
                                src: p.src,
                                len: p.len,
                            },
                        ),
                        Step::Run(_) => summary.note(index, Op::Run),
                        _ => {}
                    }
                    (
                        None,
                        Rec {
                            what: EVENT,
                            from: index,
                            to: 0,
                        },
                    )
                }
            };
            let mut rec = rec;
            if let Some(shadow) = shadow {
                let key = Arc::as_ptr(shadow) as usize;
                if last.0 != key {
                    let (copies, slots) = (&mut summary.copies, &mut summary.slots);
                    let number = *at.entry(key).or_insert_with(|| {
                        copies.push(shadow.clone());
                        slots.push(if lane {
                            shadow.dirty_slot()
                        } else {
                            crate::dirtylane::NONE
                        });
                        (copies.len() - 1) as u32
                    });
                    last = (key, number);
                }
                rec.what |= last.1;
                if let Step::GpuWrite(_, address, len) = step {
                    summary.writes.push((last.1, *address, *address + *len));
                }
            }
            summary.recs.push(rec);
        }
        summary
    }
}

/// The record of a range given to shaders; of a texture; of any other step (an event: a copy, a fill, a run ...).
const WRITE: u32 = 1 << 31;
const TEXTURE: u32 = 1 << 30;
const EVENT: u32 = 1 << 29;
/// The number of the copy.
const NUMBER: u32 = EVENT - 1;
/// What a copy's place in a table says before it has one, and that it is left out.
const UNSEEN: u32 = u32::MAX;
const LEFT_OUT: u32 = u32::MAX - 1;

/// What a step is to the four users. Of a refresh: the copy's number, `from` and `to`. Of every other step the place
/// of the step in its list is in `to` (of an event, [`EVENT`], in `from`, as it has nothing else to say): a `GpuWrite`
/// has the number with [`WRITE`], a texture [`TEXTURE`] and in `from` the place of the texture in the pass's list of them.
#[derive(Clone, Copy)]
pub(super) struct Rec {
    what: u32,
    from: usize,
    to: usize,
}

/// A submission's steps, looked through once. Kept by the thread from one submission to the next
/// ([`PASS`], through `scratch::Lean`): emptied when it is given back.
#[derive(Default)]
pub(super) struct Pass {
    /// The copies, by number: in the order the steps first name them.
    pub(super) copies: Vec<Arc<Shadow>>,
    /// Number of a copy by its address: needed while the lists are looked through.
    table: ByCopy<u32>,
    recs: Vec<Rec>,
    /// Where the records of each list are (from, to), in the order the lists go.
    lists: Vec<(u32, u32)>,
    /// How many steps each of them had when it was looked through (by the same number as `lists`).
    steps: Vec<u32>,
    /// The submission's number of each copy of the list being taken in.
    map: Vec<u32>,
    textures: Vec<Arc<crate::texture::Staging>>,
    // What the users work in (each makes it of the size it needs: the thread keeps the room).
    slot: Vec<u32>,
    found: Vec<(u32, usize, usize)>,
    rank: Vec<u32>,
    order: Vec<u32>,
    given: Vec<u32>,
    flat: Vec<(u32, usize, usize)>,
    begins: Vec<u32>,
    next: Vec<u32>,
    ranges: Vec<(usize, usize)>,
    /// What [`Pass::front_spans`] found: (number of the copy, from, to).
    pub(super) spans: Vec<(u32, usize, usize)>,
    /// The title memory the lists' steps write (a title buffer copy, a copy at its place), `(from, to)`: what the lane driven
    /// by the pages written never leaves out (`crate::dirtylane::Written`).
    pub(super) written: Vec<(usize, usize)>,
    /// The record of each copy, by number (`Summary::slots`).
    slots: Vec<u32>,
    /// A bit for each copy (by number) that a list of the pass gives to shaders (`GpuWrite`).
    given_to_shaders: Vec<u64>,
    /// What the decision by copy number keeps for each copy while the spans are made (`front_spans` with a [`Lane3`]).
    lane: Vec<LaneCopy>,
    /// The refreshes of the copies that are candidates, `(rank, from, to)`, until the copy is left out or kept.
    held: Vec<(u32, usize, usize)>,
    /// The copies the lane left out whole: number and the hull of their refreshes. What is ahead for each is that one range.
    pub(super) skipped: Vec<(u32, usize, usize)>,
    /// The refreshes of those, `(number, from, to)`, if the lane wants them (`VICTORY_REFRESH_CHECK`).
    pub(super) skipped_refs: Vec<(u32, usize, usize)>,
}

/// Where a copy is in the decision by copy number.
const NEW: u8 = 0;
const CANDIDATE: u8 = 1;
const KEPT: u8 = 2;
const LEFT_OUT_WHOLE: u8 = 3;

/// What `front_spans` keeps of a copy for the lane's decision (a copy that has none of its own has the first state).
#[derive(Clone, Copy)]
struct LaneCopy {
    state: u8,
    /// The refreshes of it that were looked at and held.
    refs: u32,
    /// The lowest start and the highest end of them.
    hull: (usize, usize),
    /// The last refresh that was found held: any refresh inside it is, with no look.
    ok: (usize, usize),
}

impl LaneCopy {
    const NEW: LaneCopy = LaneCopy {
        state: NEW,
        refs: 0,
        hull: (usize::MAX, 0),
        ok: (usize::MAX, 0),
    };
}

impl Reset for Pass {
    fn reset(&mut self) {
        // (The copies' and textures' holds are let go here.)
        self.copies.reset();
        self.table.reset();
        self.recs.reset();
        self.lists.reset();
        self.steps.reset();
        self.map.reset();
        self.textures.reset();
        self.slot.reset();
        self.found.reset();
        self.rank.reset();
        self.order.reset();
        self.given.reset();
        self.flat.reset();
        self.begins.reset();
        self.next.reset();
        self.ranges.reset();
        self.spans.reset();
        self.written.reset();
        self.slots.reset();
        self.given_to_shaders.reset();
        self.lane.reset();
        self.held.reset();
        self.skipped.reset();
        self.skipped_refs.reset();
    }
}

thread_local! {
    /// The pass this thread kept from the submission before, emptied.
    pub(super) static PASS: std::cell::RefCell<Pass> = std::cell::RefCell::new(Pass::default());
    /// What a batch kept ahead of the steps by number of copy.
    pub(super) static AHEAD: std::cell::RefCell<Ahead> = std::cell::RefCell::new(Ahead::default());
}

/// Adds the title memory `ops` write to `written`, if `keep` (the dirty lane's records are kept: `crate::dirtylane::on`).
/// Nothing but the lane reads the list, so with the lane off the walk of every list's ops is not made at all.
fn note_written(written: &mut Vec<(usize, usize)>, keep: bool, ops: &[(u32, Op)]) {
    if !keep {
        return;
    }
    for (_, op) in ops {
        match *op {
            Op::Copy { dst, len, .. } => written.push((dst, dst + len)),
            Op::Placed { dst, src, len } => {
                written.push((dst, dst + len));
                written.push((src, src + len));
            }
            _ => {}
        }
    }
}

impl Pass {
    /// How many lists are in it.
    pub(super) fn lists(&self) -> usize {
        self.lists.len()
    }

    /// Looks through `lists`, one after the other, and puts them after the ones in it.
    pub(super) fn add<L: StepList>(&mut self, lists: &[L]) {
        for list in lists {
            self.look(list, false);
        }
    }

    /// Looks through `list` and puts it in front of the ones in it (the records are after the others', and
    /// the list is the first to be looked at).
    pub(super) fn add_first<L: StepList>(&mut self, list: &L) {
        self.look(list, true);
    }

    fn look<L: StepList>(&mut self, list: &L, first: bool) {
        let (began, copies, timed) = (
            self.recs.len() as u32,
            self.copies.len(),
            std::time::Instant::now(),
        );
        let summary = list.summary();
        // The copies of the list, each with the number it has in the submission (the next if it has none).
        self.map.clear();
        for (at, copy) in summary.copies.iter().enumerate() {
            let key = Arc::as_ptr(copy) as usize;
            let (copies, slots) = (&mut self.copies, &mut self.slots);
            let slot = summary
                .slots
                .get(at)
                .copied()
                .unwrap_or(crate::dirtylane::NONE);
            let number = *self.table.entry(key).or_insert_with(|| {
                copies.push(copy.clone());
                slots.push(slot);
                (copies.len() - 1) as u32
            });
            self.map.push(number);
        }
        // The copies this list gives to shaders (a bit for each, by the number in the pass).
        for &(copy, ..) in &summary.writes {
            let number = self.map[copy as usize] as usize;
            if self.given_to_shaders.len() <= number / 64 {
                self.given_to_shaders.resize(number / 64 + 1, 0);
            }
            self.given_to_shaders[number / 64] |= 1 << (number % 64);
        }
        note_written(&mut self.written, crate::dirtylane::on(), summary.ops());
        let textures = self.textures.len();
        self.textures.extend(summary.textures.iter().cloned());
        let map = &self.map;
        self.recs.extend(summary.recs.iter().map(|rec| {
            let mut rec = *rec;
            if rec.what & EVENT == 0 {
                if rec.what & TEXTURE != 0 {
                    rec.from += textures;
                } else {
                    rec.what = rec.what & WRITE | map[(rec.what & NUMBER) as usize];
                }
            }
            rec
        }));
        let seen = (began, self.recs.len() as u32);
        let counts = [
            1,
            (seen.1 - seen.0) as u64,
            (self.copies.len() - copies) as u64,
            timed.elapsed().as_micros() as u64,
        ];
        for (count, add) in STATS.iter().zip(counts) {
            count.fetch_add(add, std::sync::atomic::Ordering::Relaxed);
        }
        if first {
            self.lists.insert(0, seen);
            self.steps.insert(0, summary.steps as u32);
        } else {
            self.lists.push(seen);
            self.steps.push(summary.steps as u32);
        }
    }

    /// Per copy that `keep` says yes to (asked once, at the copy's first refresh among the lists named), the span of
    /// what those lists refresh of it, from the lowest to the highest, in the order the copies first come: handed to
    /// `out`.
    pub(super) fn spans_of(
        &mut self,
        lists: std::ops::Range<usize>,
        keep: impl Fn(&Shadow) -> bool,
        mut out: impl FnMut(&Arc<Shadow>, usize, usize),
    ) {
        self.slot.clear();
        self.slot.resize(self.copies.len(), UNSEEN);
        self.found.clear();
        for list in lists {
            let (from, to) = self.lists[list];
            for rec in &self.recs[from as usize..to as usize] {
                if rec.what & (WRITE | TEXTURE | EVENT) != 0 {
                    continue;
                }
                let number = rec.what as usize;
                let state = self.slot[number];
                match state {
                    LEFT_OUT => {}
                    UNSEEN => {
                        if keep(&*self.copies[number]) {
                            self.slot[number] = self.found.len() as u32;
                            self.found.push((rec.what, rec.from, rec.to));
                        } else {
                            self.slot[number] = LEFT_OUT;
                        }
                    }
                    at => {
                        let span = &mut self.found[at as usize];
                        span.1 = span.1.min(rec.from);
                        span.2 = span.2.max(rec.to);
                    }
                }
            }
        }
        for &(number, from, to) in &self.found {
            out(&self.copies[number as usize], from, to);
        }
    }

    /// What the write watch is asked about for `lists` (as `ask_spans`: the span of each copy that is asked ahead).
    pub(super) fn asks(&mut self, lists: std::ops::Range<usize>) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        self.spans_of(
            lists.clone(),
            |shadow| shadow.asked_ahead(),
            |_, from, to| out.push((from, to)),
        );
        // The copies in guarded view memory (`VICTORY_GUARD_AHEAD`): each range as the lists refresh it, not the copy's span (the
        // guards would guard every block of a gap, and every store to it would fault for nothing).
        for list in lists {
            let (from, to) = self.lists[list];
            for rec in &self.recs[from as usize..to as usize] {
                if rec.what & (WRITE | TEXTURE | EVENT) == 0 {
                    let shadow = &*self.copies[rec.what as usize];
                    if shadow.asked_on_guards() && shadow.asked_for_submission() {
                        out.push((rec.from, rec.to));
                    }
                }
            }
        }
        out
    }

    /// The spans of the copies flights may be writing (as `stale_where`: before the look at what the title wrote).
    pub(super) fn stale(&mut self) -> Vec<(Arc<Shadow>, usize, usize)> {
        let all = self.lists.len();
        let mut out = Vec::new();
        self.spans_of(
            0..all,
            |shadow| shadow.writes_pending(),
            |shadow, from, to| out.push((shadow.clone(), from, to)),
        );
        out
    }

    /// What `front_spans_flat` makes of the steps, by number of copy, in `self.spans`: each copy's refreshes up to
    /// the part that gave it to shaders last, joined where they lie within `gap`, the copies in the order a refresh
    /// or a range given to shaders first names them. A part begins at each of the lists of `parts`. `texture` is
    /// told each texture the lists name, in order.
    ///
    /// With a `lane` (stage 3 of the lane driven by the pages written, [`Lane3`]) the copies it leaves out whole have no span: none
    /// of their records is sorted, joined or made a span; they are in `skipped` with the hull of their refreshes, which is what is
    /// ahead for them. A copy is a candidate if no list of the pass gives it to shaders and the lane says so; it is left out if the
    /// lane holds every one of its refreshes; one that is not held makes the copy's refreshes (all of them, in the same order of
    /// the copies) the spans they are without the lane.
    pub(super) fn front_spans(
        &mut self,
        parts: &[usize],
        gap: usize,
        mut texture: impl FnMut(&Arc<crate::texture::Staging>),
        mut lane: Option<&mut dyn crate::dirtylane::Lane3>,
    ) {
        self.skipped.clear();
        self.skipped_refs.clear();
        self.held.clear();
        if lane.is_some() {
            self.lane.clear();
            self.lane.resize(self.copies.len(), LaneCopy::NEW);
        }
        self.rank.clear();
        self.rank.resize(self.copies.len(), UNSEEN);
        self.order.clear();
        self.given.clear();
        self.flat.clear();
        let mut part = 1u32;
        for (n, &(from, to)) in self.lists.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            for rec in &self.recs[from as usize..to as usize] {
                if rec.what & TEXTURE != 0 {
                    texture(&self.textures[rec.from]);
                    continue;
                }
                if rec.what & EVENT != 0 {
                    continue;
                }
                let number = (rec.what & NUMBER) as usize;
                let mut at = self.rank[number];
                if at == UNSEEN {
                    at = self.order.len() as u32;
                    self.rank[number] = at;
                    self.order.push(number as u32);
                    self.given.push(0);
                }
                if rec.what & WRITE != 0 {
                    self.given[at as usize] = part;
                } else if self.given[at as usize] != part {
                    if let Some(lane) = lane.as_mut()
                        && rec.from < rec.to
                    {
                        let st = &mut self.lane[number];
                        if st.state == NEW {
                            let given = self
                                .given_to_shaders
                                .get(number / 64)
                                .is_some_and(|word| word >> (number % 64) & 1 != 0);
                            st.state = if lane.candidate(self.slots[number], given) {
                                CANDIDATE
                            } else {
                                KEPT
                            };
                        }
                        if st.state == CANDIDATE {
                            let inside = st.ok.0 <= rec.from && rec.to <= st.ok.1;
                            if inside || lane.holds(self.slots[number], rec.from, rec.to) {
                                if !inside {
                                    st.ok = (rec.from, rec.to);
                                }
                                st.refs += 1;
                                st.hull = (st.hull.0.min(rec.from), st.hull.1.max(rec.to));
                                self.held.push((at, rec.from, rec.to));
                                continue;
                            }
                            st.state = KEPT;
                        }
                    }
                    self.flat.push((at, rec.from, rec.to));
                }
            }
        }
        if let Some(lane) = lane.as_mut() {
            // The copies whose refreshes all hold are left out; the refreshes of the others that were held back go with the rest.
            for &number in &self.order {
                let number = number as usize;
                let st = &mut self.lane[number];
                if st.state == CANDIDATE {
                    if st.refs > 0
                        && lane.hull_clean(self.slots[number], st.hull.0, st.hull.1)
                        && lane.leave_out(self.slots[number], st.refs as usize)
                    {
                        st.state = LEFT_OUT_WHOLE;
                        self.skipped.push((number as u32, st.hull.0, st.hull.1));
                    } else {
                        st.state = KEPT;
                    }
                }
            }
            let wanted = lane.wants_refs();
            for &(at, from, to) in &self.held {
                let number = self.order[at as usize];
                if self.lane[number as usize].state == LEFT_OUT_WHOLE {
                    if wanted {
                        self.skipped_refs.push((number, from, to));
                    }
                } else {
                    self.flat.push((at, from, to));
                }
            }
        }
        // Each copy's ranges together, in the order they came: where each begins, then put there.
        let copies = self.order.len();
        self.begins.clear();
        self.begins.resize(copies + 1, 0);
        for &(at, ..) in &self.flat {
            self.begins[at as usize + 1] += 1;
        }
        for k in 0..copies {
            self.begins[k + 1] += self.begins[k];
        }
        self.next.clear();
        self.next.extend_from_slice(&self.begins);
        self.ranges.clear();
        self.ranges.resize(self.flat.len(), (0, 0));
        for &(at, from, to) in &self.flat {
            self.ranges[self.next[at as usize] as usize] = (from, to);
            self.next[at as usize] += 1;
        }
        self.spans.clear();
        for k in 0..copies {
            let copy = self.order[k];
            let runs = &mut self.ranges[self.begins[k] as usize..self.begins[k + 1] as usize];
            runs.sort_unstable();
            let mut open: Option<(usize, usize)> = None;
            for &(from, to) in runs.iter() {
                if let Some(last) = open.as_mut()
                    && from <= last.1.saturating_add(gap)
                {
                    last.1 = last.1.max(to);
                    continue;
                }
                if let Some((a, b)) = open.take()
                    && a < b
                {
                    self.spans.push((copy, a, b));
                }
                open = Some((from, to));
            }
            if let Some((a, b)) = open
                && a < b
            {
                self.spans.push((copy, a, b));
            }
        }
    }

    /// The records of list number `list` (in the order the lists go), to be followed one after the other.
    pub(super) fn cursor(&self, list: usize) -> Option<Cursor<'_>> {
        let &(from, to) = self.lists.get(list)?;
        Some(Cursor {
            pass: self,
            at: from as usize,
            end: to as usize,
            steps: self.steps[list] as usize,
            lost: false,
        })
    }
}

/// What comes next in a list, by its records.
pub(super) enum Item<'a> {
    /// A refresh: the copy's number, the copy, the range.
    Refresh(usize, &'a Arc<Shadow>, usize, usize),
    /// Any other step: its place in the list.
    Step(usize),
    End,
}

/// A list's steps in their order, by its records: the refreshes (which are nearly all of them, and have everything the
/// batch needs in the record: the step itself is never read) and the places of the others. The list is taken as it was
/// when it was looked through: if it has another number of steps now (it should not) the records are not used
/// ([`Cursor::fits`]) and the steps are done as without a pass.
pub(super) struct Cursor<'a> {
    pass: &'a Pass,
    at: usize,
    end: usize,
    steps: usize,
    lost: bool,
}

impl Drop for Cursor<'_> {
    fn drop(&mut self) {
        if self.lost {
            STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl<'a> Cursor<'a> {
    /// Whether the list still has the steps the records are of (counted if not).
    pub(super) fn fits(&mut self, steps: usize) -> bool {
        self.lost = self.lost || steps != self.steps;
        !self.lost
    }

    /// The next step, in the order of the list.
    pub(super) fn next(&mut self) -> Item<'a> {
        if self.at >= self.end {
            return Item::End;
        }
        let rec = self.pass.recs[self.at];
        self.at += 1;
        if rec.what & EVENT != 0 {
            Item::Step(rec.from)
        } else if rec.what & (WRITE | TEXTURE) != 0 {
            Item::Step(rec.to)
        } else {
            let number = rec.what as usize;
            Item::Refresh(number, &self.pass.copies[number], rec.from, rec.to)
        }
    }
}

/// What a batch has refreshed in front of its steps, by the copy's number in the pass: the first range of each (nearly
/// always its only one) in a plain table, the others of those that have more apart. Forgetting all of it is a number
/// that goes up by one. The same answers as `Batch`'s tables by address (`first`, `rest`; the test of the batch
/// compares them).
#[derive(Default)]
pub(super) struct Ahead {
    epoch: u32,
    /// The epoch a copy's first range was put in; one that is not the epoch is none.
    stamp: Vec<u32>,
    first: Vec<(usize, usize)>,
    more: ByCopy<Vec<(usize, usize)>>,
}

impl Reset for Ahead {
    fn reset(&mut self) {
        self.epoch = 0;
        self.stamp.reset();
        self.first.reset();
        self.more.reset();
    }
}

impl Ahead {
    /// Nothing is ahead, for `copies` numbers.
    pub(super) fn begin(&mut self, copies: usize) {
        self.stamp.clear();
        self.stamp.resize(copies, 0);
        self.first.clear();
        self.first.resize(copies, (0, 0));
        self.more.clear();
        self.epoch = 1;
    }

    /// Whether `[address, end)` of copy `number` is in one range that is ahead (`sorted`: the ranges of a copy that has
    /// more than one are in order and apart).
    pub(super) fn covered(&self, number: usize, address: usize, end: usize, sorted: bool) -> bool {
        if self.stamp.get(number) != Some(&self.epoch) {
            return false;
        }
        let (from, to) = self.first[number];
        if from <= address && end <= to {
            return true;
        }
        !self.more.is_empty()
            && self
                .more
                .get(&number)
                .is_some_and(|ranges| ranges_cover(ranges, address, end, sorted))
    }

    /// Puts `[from, to)` among the ranges ahead for copy `number`; `unsorted` is set when it does not begin past the
    /// end of the one before it.
    pub(super) fn put(&mut self, number: usize, from: usize, to: usize, unsorted: &mut bool) {
        if self.stamp[number] != self.epoch {
            self.stamp[number] = self.epoch;
            self.first[number] = (from, to);
            return;
        }
        let ranges = self.more.entry(number).or_default();
        let last = ranges.last().copied().unwrap_or(self.first[number]);
        if from < last.1 {
            *unsorted = true;
        }
        ranges.push((from, to));
    }

    /// What is ahead for copy `number` is no more.
    #[cfg(test)]
    pub(super) fn forget_one(&mut self, number: usize) {
        if let Some(stamp) = self.stamp.get_mut(number) {
            *stamp = 0;
        }
        if !self.more.is_empty() {
            self.more.remove(&number);
        }
    }

    /// What is ahead is no more, for any copy.
    pub(super) fn forget_all(&mut self) {
        self.epoch += 1;
        if !self.more.is_empty() {
            self.more.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the dirty lane off nothing is built of the ranges the lists write (nothing but the lane reads them); with it on
    /// a copy is one range and a copy at its place is two.
    #[test]
    fn the_written_ranges_are_built_only_for_the_dirty_lane() {
        let ops = [
            (
                0,
                Op::Copy {
                    dst: 100,
                    src: 900,
                    len: 10,
                },
            ),
            (
                1,
                Op::Placed {
                    dst: 200,
                    src: 300,
                    len: 5,
                },
            ),
            (2, Op::Texture(0)),
        ];
        let mut off = Vec::new();
        note_written(&mut off, false, &ops);
        assert!(off.is_empty());
        assert_eq!(off.capacity(), 0, "not even a reservation");
        let mut on = Vec::new();
        note_written(&mut on, true, &ops);
        assert_eq!(on, [(100, 110), (200, 205), (300, 305)]);
    }

    /// A small generator of numbers (xorshift).
    struct Dice(u64);

    impl Dice {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Lists of random steps over some copies: refreshes (several on end for a copy, ranges that lie apart and that
    /// overlap), ranges given to shaders, and steps that are neither.
    fn random_lists(dice: &mut Dice, copies: &[Arc<Shadow>]) -> Vec<Vec<Step>> {
        (0..1 + dice.below(7))
            .map(|_| {
                let mut steps = Vec::new();
                let mut at = dice.below(copies.len());
                for _ in 0..dice.below(60) {
                    if dice.below(3) == 0 {
                        at = dice.below(copies.len());
                    }
                    let base = 0x10_0000 * (at + 1);
                    let (from, len) = (base + dice.below(3000), 1 + dice.below(500));
                    steps.push(match dice.below(16) {
                        0 | 1 => Step::GpuWrite(copies[at].clone(), from, len),
                        2 => Step::Copy(base, base + 8, 4),
                        3 => Step::Fill(base, base + 8, 4, None),
                        4 => Step::Run(Box::new(|| {})),
                        5 => Step::Plane((base + 8, 1 + dice.below(64)), Box::new(|| {})),
                        6 => Step::Host(
                            Box::new(|| {}),
                            (base + 16, base + 16 + dice.below(40)),
                            relax::Kind::RectVertices,
                        ),
                        _ => Step::Refresh(copies[at].clone(), from, len),
                    });
                }
                steps
            })
            .collect()
    }

    fn some_copies(memory: &[u8], n: usize) -> Vec<Arc<Shadow>> {
        (0..n)
            .map(|i| {
                Shadow::unbacked(
                    0x10_0000 * (i as u64 + 1),
                    memory.as_ptr().cast_mut(),
                    4096,
                    false,
                )
            })
            .collect()
    }

    fn key(shadow: &Arc<Shadow>) -> usize {
        Arc::as_ptr(shadow) as usize
    }

    /// What the walks that the pass replaces make of the same lists, whether the pass was made in the order of the lists
    /// or with the first put in front of the others (as the planning's own list is): the asks (per copy, of all of the
    /// lists and of all but the first), the copies flights may write, with the ranges, in order.
    #[test]
    fn the_pass_asks_and_finds_the_stale_what_the_walks_do() {
        let mut dice = Dice(0x9E37_79B9_7F4A_7C15);
        let memory = vec![0u8; 4096];
        let copies = some_copies(&memory, 11);
        let (mut asked, mut stale_found) = (0, 0);
        for trial in 0..600 {
            let lists = random_lists(&mut dice, &copies);
            // (The answers a copy gives: by its number, as `asked_ahead` and `writes_pending` give by what they hold.)
            let (asks, pending) = (|s: &Shadow| s.id() % 3 != 0, |s: &Shadow| s.id() % 2 == 0);
            for in_front in [false, true] {
                let mut pass = Pass::default();
                if in_front && lists.len() > 1 {
                    pass.add(&lists[1..]);
                    pass.add_first(&lists[0]);
                } else {
                    pass.add(&lists);
                }
                for lean in [false, true] {
                    for from in [0, lists.len() / 2] {
                        let mut want = ask_spans_where(&lists[from..], lean, asks);
                        want.sort_unstable();
                        let mut got = Vec::new();
                        pass.spans_of(from..lists.len(), asks, |_, a, b| got.push((a, b)));
                        got.sort_unstable();
                        assert_eq!(
                            got, want,
                            "trial {trial} lean {lean} from {from} in front {in_front}"
                        );
                        asked += got.len();
                    }
                    let want: Vec<_> = stale_where(&lists, lean, pending)
                        .iter()
                        .map(|(s, a, b)| (key(s), *a, *b))
                        .collect();
                    let mut got = Vec::new();
                    pass.spans_of(0..lists.len(), pending, |s, a, b| got.push((key(s), a, b)));
                    assert_eq!(
                        got, want,
                        "trial {trial} lean {lean} in front {in_front}: the copies, ranges and order"
                    );
                    stale_found += got.len();
                }
            }
        }
        assert!(
            asked > 500 && stale_found > 500,
            "{asked} asked, {stale_found} stale"
        );
    }

    /// What is refreshed in front of the steps, by number of copy, is what `front_spans_flat` and `front_spans_gap` make
    /// of the same steps by address (the touches as `Batch::refresh_front` makes them), for gaps of every kind and parts
    /// that begin at any list.
    #[test]
    fn the_spans_in_front_are_those_of_the_steps_by_address() {
        let mut dice = Dice(0x2545_f491_4f6c_dd1d);
        let memory = vec![0u8; 4096];
        let copies = some_copies(&memory, 9);
        let mut found = 0;
        for trial in 0..800 {
            let lists = random_lists(&mut dice, &copies);
            let parts: Vec<usize> = (0..lists.len()).filter(|_| dice.below(3) == 0).collect();
            let gap = [usize::MAX, 0, 64, 700, 64 << 10][dice.below(5)];
            let mut touches = Vec::new();
            for (n, list) in lists.iter().enumerate() {
                if parts.contains(&n) {
                    touches.push(Touch::Part);
                }
                for step in list {
                    match step {
                        Step::Refresh(shadow, at, len) => {
                            touches.push(Touch::Refresh(key(shadow), *at, *at + *len))
                        }
                        Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(key(shadow))),
                        _ => {}
                    }
                }
            }
            let by_address = front_spans_flat(touches.iter().map(clone_touch), gap);
            assert_eq!(
                by_address,
                front_spans_gap(touches.iter().map(clone_touch), gap),
                "trial {trial}"
            );
            let mut pass = Pass::default();
            pass.add(&lists);
            pass.front_spans(&parts, gap, |_| {}, None);
            let by_number: Vec<_> = pass
                .spans
                .iter()
                .map(|&(n, a, b)| (key(&pass.copies[n as usize]), a, b))
                .collect();
            assert_eq!(
                by_number, by_address,
                "trial {trial} gap {gap} parts {parts:?}"
            );
            found += by_number.len();
        }
        assert!(found > 1000, "{found} spans");
    }

    /// A lane that holds a refresh when it lies inside a range the test gives each record, and is a candidate for the copies
    /// whose record number is not a multiple of three, if no list gives the copy to shaders.
    struct Stub {
        held: std::collections::HashMap<u32, (usize, usize)>,
        audit: bool,
        wants: bool,
    }

    impl crate::dirtylane::Lane3 for Stub {
        fn candidate(&mut self, slot: u32, given: bool) -> bool {
            !given && slot % 3 != 0
        }

        fn holds(&mut self, slot: u32, from: usize, to: usize) -> bool {
            self.held
                .get(&slot)
                .is_some_and(|&(a, b)| a <= from && to <= b)
        }

        fn leave_out(&mut self, _slot: u32, _refs: usize) -> bool {
            !self.audit
        }

        fn wants_refs(&self) -> bool {
            self.wants
        }
    }

    /// The decision by copy number: a copy is left out whole if no list gives it to shaders, the lane says it is a candidate and
    /// holds every one of its refreshes (and it has one); then none of its records is a span, what is ahead for it is the hull of
    /// them, and the spans of every other copy are what they are without the lane, in the same order. An audited flush leaves
    /// nothing out. What is ahead covers every refresh of every copy not given to shaders, left out or not.
    #[test]
    fn the_decision_by_copy_number_leaves_out_whole_copies_and_nothing_else() {
        let mut dice = Dice(0x3C6E_F372_FE94_F82B);
        let memory = vec![0u8; 4096];
        let copies = some_copies(&memory, 11);
        let (mut left_all, mut kept_refs, mut kept_given, mut audited) =
            (0usize, 0usize, 0usize, 0usize);
        for trial in 0..600 {
            let mut lists = random_lists(&mut dice, &copies);
            if dice.below(2) == 0 {
                lists
                    .iter_mut()
                    .for_each(|list| list.retain(|step| !matches!(step, Step::GpuWrite(..))));
            }
            let parts: Vec<usize> = (0..lists.len()).filter(|_| dice.below(3) == 0).collect();
            let gap = [usize::MAX, 0, 64, 700, 64 << 10][dice.below(5)];
            let mut pass = Pass::default();
            pass.add(&lists);
            pass.front_spans(&parts, gap, |_| {}, None);
            let baseline = pass.spans.clone();
            assert!(pass.skipped.is_empty());
            let held: std::collections::HashMap<u32, (usize, usize)> = copies
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let base = 0x10_0000 * (i + 1);
                    (
                        c.dirty_slot(),
                        (base + dice.below(400), base + 3000 + dice.below(600)),
                    )
                })
                .collect();
            // What the decision should be, from the lists alone: the copies left out, by number in the pass, with the hull of
            // their refreshes and the refreshes themselves.
            let mut left = std::collections::BTreeMap::<u32, (usize, usize)>::new();
            let mut left_refs = Vec::new();
            let mut covered_refs = Vec::new();
            for c in copies.iter() {
                let Some(number) = pass.copies.iter().position(|p| Arc::ptr_eq(p, c)) else {
                    continue;
                };
                let given = lists
                    .iter()
                    .flatten()
                    .any(|step| matches!(step, Step::GpuWrite(g, ..) if Arc::ptr_eq(g, c)));
                let refs: Vec<(usize, usize)> = lists
                    .iter()
                    .flatten()
                    .filter_map(|step| match step {
                        Step::Refresh(r, at, len) if Arc::ptr_eq(r, c) && *len > 0 => {
                            Some((*at, *at + *len))
                        }
                        _ => None,
                    })
                    .collect();
                if refs.is_empty() {
                    continue;
                }
                if given {
                    kept_given += 1;
                    continue;
                }
                covered_refs.extend(refs.iter().map(|&(a, b)| (number as u32, a, b)));
                let (lo, hi) = held[&c.dirty_slot()];
                if c.dirty_slot() % 3 != 0 && refs.iter().all(|&(a, b)| lo <= a && b <= hi) {
                    let hull = refs
                        .iter()
                        .fold((usize::MAX, 0), |h, &(a, b)| (h.0.min(a), h.1.max(b)));
                    left.insert(number as u32, hull);
                    left_refs.extend(refs.iter().map(|&(a, b)| (number as u32, a, b)));
                } else {
                    kept_refs += 1;
                }
            }
            for audit in [false, true] {
                let mut stub = Stub {
                    held: held.clone(),
                    audit,
                    wants: true,
                };
                pass.front_spans(&parts, gap, |_| {}, Some(&mut stub));
                if audit {
                    assert_eq!(
                        pass.spans, baseline,
                        "trial {trial}: an audited flush leaves nothing out"
                    );
                    assert!(
                        pass.skipped.is_empty() && pass.skipped_refs.is_empty(),
                        "trial {trial}"
                    );
                    audited += 1;
                    continue;
                }
                let mut skipped = pass.skipped.clone();
                skipped.sort_unstable();
                let want: Vec<(u32, usize, usize)> =
                    left.iter().map(|(&n, &(a, b))| (n, a, b)).collect();
                assert_eq!(
                    skipped, want,
                    "trial {trial}: the copies left out and the hulls"
                );
                let kept: Vec<_> = baseline
                    .iter()
                    .copied()
                    .filter(|(n, ..)| !left.contains_key(n))
                    .collect();
                assert_eq!(
                    pass.spans, kept,
                    "trial {trial}: the spans of the other copies, in the same order"
                );
                let mut got = pass.skipped_refs.clone();
                got.sort_unstable();
                left_refs.sort_unstable();
                assert_eq!(
                    got, left_refs,
                    "trial {trial}: the refreshes of the copies left out"
                );
                // What is ahead covers every refresh of every copy that no list gives to shaders.
                let mut ahead = Ahead::default();
                ahead.begin(pass.copies.len());
                let mut unsorted = false;
                for &(n, a, b) in pass.spans.iter().chain(pass.skipped.iter()) {
                    ahead.put(n as usize, a, b, &mut unsorted);
                }
                for &(n, a, b) in &covered_refs {
                    assert!(
                        ahead.covered(n as usize, a, b, !unsorted),
                        "trial {trial}: {a:#x}..{b:#x} of copy {n} is not ahead"
                    );
                }
                left_all += left.len();
            }
        }
        assert!(
            left_all > 100 && kept_refs > 100 && kept_given > 100 && audited > 100,
            "{left_all} copies left out, {kept_refs} kept by a refresh or the lane, {kept_given} given to shaders, {audited} audited"
        );
    }

    fn clone_touch(t: &Touch) -> Touch {
        match t {
            Touch::Refresh(c, a, b) => Touch::Refresh(*c, *a, *b),
            Touch::Write(c) => Touch::Write(*c),
            Touch::Title => Touch::Title,
            Touch::Nothing => Touch::Nothing,
            Touch::Part => Touch::Part,
        }
    }

    /// The cursor of each list gives the steps in their order: a refresh with its copy and range as the step has them,
    /// every other step as its place; and it does not fit a list that has another number of steps.
    #[test]
    fn the_cursor_gives_the_steps_of_each_list_in_order() {
        let mut dice = Dice(0x0123_4567_89ab_cdef);
        let memory = vec![0u8; 4096];
        let copies = some_copies(&memory, 9);
        let (mut refreshes, mut others) = (0, 0);
        for trial in 0..300 {
            let lists = random_lists(&mut dice, &copies);
            let mut pass = Pass::default();
            pass.add(&lists);
            for (n, list) in lists.iter().enumerate() {
                let mut cursor = pass.cursor(n).unwrap();
                assert!(cursor.fits(list.len()));
                for (i, step) in list.iter().enumerate() {
                    match (step, cursor.next()) {
                        (Step::Refresh(shadow, at, len), Item::Refresh(number, copy, from, to)) => {
                            assert!(
                                Arc::ptr_eq(copy, shadow)
                                    && Arc::ptr_eq(&pass.copies[number], shadow)
                            );
                            assert_eq!((from, to), (*at, *at + *len), "trial {trial}");
                            refreshes += 1;
                        }
                        (Step::Refresh(..), _) | (_, Item::Refresh(..)) => {
                            panic!("trial {trial} list {n} step {i}: a refresh is not")
                        }
                        (_, Item::Step(at)) => {
                            assert_eq!(at, i, "trial {trial} list {n}");
                            others += 1;
                        }
                        (_, Item::End) => {
                            panic!("trial {trial} list {n}: the records end at step {i}")
                        }
                    }
                }
                assert!(matches!(cursor.next(), Item::End));
                assert!(!pass.cursor(n).unwrap().fits(list.len() + 1));
            }
        }
        assert!(
            refreshes > 1000 && others > 500,
            "{refreshes} refreshes, {others} others"
        );
    }

    /// What flights stop, what the plan does and what the writes declared are, from the summaries of the lists as from
    /// their steps: the same `Does` in the same order (with their places), the same refreshes, the same first step that
    /// stops (or the same copies at their place left to look for), the same ranges declared (copy, ranges, order).
    #[test]
    fn the_summaries_answer_what_the_walks_over_the_steps_do() {
        use super::super::card_steps::{does_of_in, does_of_summarized};
        let mut dice = Dice(0x5851_f42d_4c95_7f2d);
        let memory = vec![0u8; 4096];
        let copies = some_copies(&memory, 9);
        let id = |list: &Vec<Step>| std::ptr::from_ref::<Vec<Step>>(list) as usize;
        let (mut blocked, mut free, mut both) = (0, 0, 0);
        for trial in 0..500 {
            let mut lists = random_lists(&mut dice, &copies);
            // (A list with a `Run` stops at it, whatever is written: half of them have none.)
            if dice.below(2) == 0 {
                lists
                    .iter_mut()
                    .for_each(|list| list.retain(|step| !matches!(step, Step::Run(_))));
            }
            let mut written = Vec::new();
            for _ in 0..dice.below(5) {
                let at = 0x10_0000 * (1 + dice.below(9)) + dice.below(3000);
                written.push((at, at + 1 + dice.below(600)));
            }
            let mut joined = Vec::new();
            join_ranges(&mut joined, written);
            assert_eq!(
                does_of_in(&joined, &lists, true, id),
                does_of_summarized(&joined, &lists, id),
                "trial {trial}: what the steps do"
            );
            let walked = blocked_scan(&joined, &joined, &lists, false);
            assert_eq!(
                Some(walked.clone()),
                blocked_summarized(&joined, &joined, &lists, false),
                "trial {trial}: what stops"
            );
            match walked {
                Err(_) => blocked += 1,
                Ok(_) if joined.is_empty() => both += 1,
                Ok(_) => free += 1,
            }
            let declared = |all: Vec<crate::host::Declared>| {
                all.into_iter()
                    .map(|(shadow, ranges)| (key(&shadow), ranges))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                declared(declared_writes_steps(&lists)),
                declared(declared_writes_summarized(&lists)),
                "trial {trial}: what is declared"
            );
            // (`VICTORY_LANE_LEAN`: the ranges alone, flat, are the ranges of the copies as a set, by either way of reading.)
            let ranges = |all: Vec<crate::host::Declared>| {
                let mut flat: Vec<(usize, usize)> = all.into_iter().flat_map(|(_, ranges)| ranges).collect();
                flat.sort_unstable();
                flat.dedup();
                flat
            };
            for flat_of in [declared_flat_steps::<Vec<Step>>, declared_flat_summarized::<Vec<Step>>] {
                let mut flat = Vec::new();
                flat_of(&lists, &mut flat);
                let met = flat.len();
                flat.sort_unstable();
                flat.dedup();
                assert_eq!(met, flat.len(), "trial {trial}: each range once");
                assert_eq!(flat, ranges(declared_writes_steps(&lists)), "trial {trial}: the declared ranges, flat");
                // (And what the join test makes of them is the same: joined.)
                let (mut a, mut b) = (Vec::new(), Vec::new());
                join_ranges(&mut a, flat);
                join_ranges(&mut b, ranges(declared_writes_steps(&lists)));
                assert_eq!(a, b, "trial {trial}");
            }
            for list in &lists {
                assert_eq!(
                    list.summary().has_copy_or_run(),
                    list.iter()
                        .any(|s| matches!(s, Step::Copy(..) | Step::Run(_))),
                    "trial {trial}"
                );
            }
        }
        assert!(
            blocked > 30 && free > 20 && both > 5,
            "{blocked} stopped, {free} free, {both} with nothing written"
        );
    }

    /// The steps the plan takes are found by list in order, whichever lists are named twice, and the steps asked for in
    /// order are answered as a look in the set answers.
    #[test]
    fn the_steps_taken_are_found_by_list_in_order() {
        let mut dice = Dice(0x1405_7b7e_f767_814f);
        for trial in 0..300 {
            let ids: Vec<usize> = (0..1 + dice.below(8))
                .map(|_| 0x1000 * (1 + dice.below(5)))
                .collect();
            let set: std::collections::BTreeSet<(usize, usize)> = (0..dice.below(60))
                .map(|_| (0x1000 * (1 + dice.below(6)), dice.below(40)))
                .collect();
            let by = steps_by_list(set.iter().copied(), &ids);
            assert_eq!(by.len(), ids.len());
            for (n, mine) in by.iter().enumerate() {
                assert!(mine.windows(2).all(|w| w[0] < w[1]), "trial {trial}");
                let mut asked = taken_in_order(mine);
                for i in 0..45 {
                    assert_eq!(
                        asked(i),
                        set.contains(&(ids[n], i)),
                        "trial {trial} list {n} step {i}"
                    );
                }
            }
        }
    }

    /// A pass made twice from the same thread's kept one finds nothing of the first, and lets go of its holds.
    #[test]
    fn a_pass_given_back_holds_nothing() {
        let mut dice = Dice(0x7f4a_7c15_9e37_79b9);
        let memory = vec![0u8; 4096];
        let copies = some_copies(&memory, 5);
        // (A copy may be held by the table of copies too: what is counted is what the pass adds.)
        let held: Vec<usize> = copies.iter().map(Arc::strong_count).collect();
        {
            let mut pass = scratch::Lean::of(&PASS, true);
            let mut lists = random_lists(&mut dice, &copies);
            lists.push(vec![Step::Refresh(copies[0].clone(), 1, 2)]);
            pass.add(&lists);
            drop(lists);
            assert!(
                Arc::strong_count(&copies[0]) > held[0],
                "the pass holds the copy"
            );
        }
        assert!(
            copies
                .iter()
                .map(Arc::strong_count)
                .eq(held.iter().copied()),
            "the copies are let go of"
        );
        let pass = scratch::Lean::of(&PASS, true);
        assert_eq!(pass.lists(), 0);
        assert!(pass.copies.is_empty());
    }

    /// What is ahead by number of copy answers as what is ahead by address does, for ranges put in order and apart
    /// or not, one or several for a copy, a copy forgotten and everything forgotten.
    #[test]
    fn what_is_ahead_by_number_answers_as_by_address() {
        let mut dice = Dice(0xdead_beef_1234_5678);
        let (mut yes, mut no) = (0, 0);
        for trial in 0..500 {
            let mut plain = Batch::new(true);
            let mut ahead = Ahead::default();
            ahead.begin(9);
            let mut unsorted = false;
            for step in 0..200 {
                let number = if dice.below(3) == 0 {
                    dice.below(9)
                } else {
                    (step / 7) % 9
                };
                let key = 0x1000 * (number + 1);
                let base = 0x10_0000 * (number + 1);
                match dice.below(12) {
                    0 | 1 => {
                        let from = base + dice.below(3000);
                        let to = if trial % 3 == 0 {
                            from + dice.below(400)
                        } else {
                            base + 3000 + dice.below(1000)
                        };
                        plain.put_ahead(key, from, to);
                        ahead.put(number, from, to, &mut unsorted);
                    }
                    2 => {
                        if dice.below(2) == 0 {
                            plain.forget_ahead(Some(key));
                            ahead.forget_one(number);
                        } else {
                            plain.forget_ahead(None);
                            ahead.forget_all();
                        }
                    }
                    _ => {
                        let at = base + dice.below(4000);
                        let end = at + dice.below(300);
                        let a = plain.covered(key, at, end);
                        assert_eq!(
                            a,
                            ahead.covered(number, at, end, !unsorted),
                            "trial {trial} step {step}: {at:#x}..{end:#x}"
                        );
                        assert_eq!(plain.unsorted, unsorted);
                        if a {
                            yes += 1;
                        } else {
                            no += 1;
                        }
                    }
                }
            }
        }
        assert!(yes > 500 && no > 500, "{yes} covered, {no} not");
    }
}

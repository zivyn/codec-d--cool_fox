//! The refreshes in front of the steps, given to the threads in pieces (`VICTORY_REFRESH_PIECES`; off by default).
//!
//! The 'ahead' phase of the lane is the largest of its phases, and 8 of its 27 ms a frame are the lane waiting at the
//! end of `Batch::front_go`: the lane and the kept threads take the work a job at a time, and a job was ALL the spans of one
//! copy, one after the other, in the order the copies first came. The last job taken was waited for whole, however long
//! it was (a copy's one long span, or the hundreds of a narrowed one), and the kept threads that finished earlier had
//! nothing to take.
//!
//! Here the work is cut into pieces that cannot be long, and they are given costliest first:
//!
//! - the spans of one copy, in their order, in runs of about [`BATCH_US`] of expected work (a few dozen small ones to a
//!   piece: the look that finds nothing new is a microsecond and a half, the claim of a piece must not cost more);
//! - a span that is expected to take [`CUT_US`] or more (what the copy's refreshes took lately, or the pages its ledger
//!   holds, or, of a copy not timed, its range at 8 KiB a microsecond) cut at 64 KiB page lines into up to
//!   [`MAX_PARTS`] pieces of its own (`Shadow::finish_cut` notes the span whole when they are done);
//! - a texture, which is a piece as it was (its hash and its detiling are one decision: `Staging::refresh`).
//!
//! The pieces are sorted by their expected cost, largest first, the ties in the order they came; a thread (the lane is
//! one of them) takes the largest piece left that it may: at most `cap` pieces of one copy run at a time, because they
//! take the copy's lock one after the other, and a thread that waited for it would be a thread that took no other
//! copy's piece. A thread that finds only pieces of copies that are full leaves; the thread that has the copy takes
//! them when it is done. Nothing is allocated for a piece: the tables are the lane's, kept from one flush to the next.
//!
//! What stays as it was: each span is refreshed by `Batch::update` as before (the same look first when the spans were not
//! all looked at ahead, `many`), the same ranges in the same copies, and what a copy is told after a refresh. The pieces
//! of one span are disjoint, and cut at page lines, so the page a piece takes whole is no other piece's, and a page that
//! two pieces hold in part (the span's two ends) is cut by its span as it is for one call.

use super::*;
use crate::shadow::Shadow;
use crate::shadow::cut::CutNote;
use crate::texture::Staging;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize};

const PAGE: usize = crate::watch::PAGE;

/// The pieces of one copy that may run at the same time when `VICTORY_REFRESH_PIECES` has no number (`=1`).
const DEFAULT_CAP: u32 = 3;

/// A run of spans of one copy is closed at this much expected work (microseconds), or at [`MOST_SPANS`].
const BATCH_US: u32 = 80;
const MOST_SPANS: usize = 64;

/// A span expected to take this long (microseconds) is cut, into pieces of about [`TARGET_US`], up to [`MAX_PARTS`], each
/// at least [`MIN_PAGES`] pages long.
const CUT_US: u32 = 300;
const TARGET_US: u32 = 150;
const MAX_PARTS: usize = 8;
const MIN_PAGES: usize = 2;

/// The copy number of a piece that is of none (a texture).
const NONE: u32 = u32::MAX;

/// Whether the refreshes in front of the steps go in pieces, and how many pieces of one copy may run at once (0: they
/// do not; `VICTORY_REFRESH_PIECES=<n>`, `=1` is [`DEFAULT_CAP`]). May change while the title runs (`VICTORY_AB`): each
/// flush reads it once.
pub(super) fn cap() -> u32 {
    fn of_text(text: Option<&str>) -> u32 {
        match text.map(str::trim).and_then(|t| t.parse::<u32>().ok()) {
            Some(1) => DEFAULT_CAP,
            Some(n) => n.min(16),
            None => 0,
        }
    }
    crate::ab::live_value!("VICTORY_REFRESH_PIECES", u32, of_text)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// A run of spans of one copy.
    Spans,
    /// A part of one span.
    Cut,
    /// A texture.
    Texture,
}

/// One piece of a flush's work.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub(super) kind: Kind,
    /// What it is expected to take, in microseconds.
    pub(super) cost: u32,
    /// The copy it belongs to, by its number in the flush ([`NONE`]: none).
    pub(super) copy: u32,
    /// `Spans`: where its run begins in [`Plan::order`]. `Cut`: its span. `Texture`: its number.
    pub(super) a: u32,
    /// `Spans`: how many spans are in its run. `Cut`: the number of its span's note.
    pub(super) b: u32,
    /// `Cut`: the range, in title memory.
    pub(super) from: usize,
    pub(super) to: usize,
}

impl Piece {
    /// A run of `count` spans of the copy `copy`, from the place `first` of the plan's order.
    fn spans(copy: u32, cost: u32, first: usize, count: usize) -> Piece {
        Piece {
            kind: Kind::Spans,
            cost,
            copy,
            a: first as u32,
            b: count as u32,
            from: 0,
            to: 0,
        }
    }
}

/// What a flush is made of, as pieces, and which of them are taken. Kept by the thread from one flush to the next.
#[derive(Default)]
pub(super) struct Plan {
    /// A copy's address -> its number in the flush, in the order the copies came.
    table: ByCopy<u32>,
    /// For each span, the number of its copy.
    copy_of: Vec<u32>,
    /// For each copy, where its spans begin in `order` (and one more at the end).
    starts: Vec<u32>,
    fill: Vec<u32>,
    /// The numbers of the spans, copy by copy, each copy's in the order they came.
    pub(super) order: Vec<u32>,
    /// The pieces, costliest first.
    pub(super) pieces: Vec<Piece>,
    /// The spans that were cut (the span, and its range cut to the copy) and what their pieces took.
    pub(super) cuts: Vec<(usize, usize, usize)>,
    pub(super) notes: Vec<CutNote>,
    /// For each piece, whether a thread has it; for each copy, how many of its pieces are being run.
    taken: Vec<AtomicBool>,
    busy: Vec<AtomicU32>,
    /// Every piece before this one is taken.
    head: AtomicUsize,
    cap: u32,
}

impl scratch::Reset for Plan {
    fn reset(&mut self) {
        self.clear();
        if self.table.capacity() > (1 << 16) {
            self.table = ByCopy::default();
        }
        for room in [
            &mut self.copy_of,
            &mut self.starts,
            &mut self.fill,
            &mut self.order,
        ] {
            if room.capacity() > (1 << 16) {
                *room = Vec::new();
            }
        }
    }
}

thread_local! {
    static PLAN: std::cell::RefCell<Plan> = std::cell::RefCell::new(Plan::default());
}

impl Plan {
    /// The plan this thread kept (emptied), or a new one.
    pub(super) fn take() -> Plan {
        scratch::take(&PLAN)
    }

    /// Keeps the plan for the next flush.
    pub(super) fn give(self) {
        scratch::give(&PLAN, self);
    }

    fn clear(&mut self) {
        self.table.clear();
        self.copy_of.clear();
        self.starts.clear();
        self.fill.clear();
        self.order.clear();
        self.pieces.clear();
        self.cuts.clear();
        self.notes.clear();
        self.taken.clear();
        self.busy.clear();
        *self.head.get_mut() = 0;
    }

    /// Makes the pieces of a flush: the `spans` (a copy, from, to) and the textures `due`, with at most `cap` pieces of a
    /// copy running at a time. With `many` the spans were not all looked at ahead: a span expected to be cut is looked at
    /// here, and one the copy holds nothing new in is left out.
    pub(super) fn build(
        &mut self,
        spans: &[(Arc<Shadow>, usize, usize)],
        due: &[Arc<Staging>],
        many: bool,
        cap: u32,
    ) {
        self.clear();
        self.cap = cap.max(1);
        // The copies by number, in the order they first come.
        let mut copies = 0u32;
        for (shadow, ..) in spans {
            let next = copies;
            let number = *self
                .table
                .entry(Arc::as_ptr(shadow) as usize)
                .or_insert(next);
            copies += u32::from(number == next);
            self.copy_of.push(number);
        }
        let copies = copies as usize;
        // The spans copy by copy (a counting sort: each copy's in the order they came).
        self.starts.resize(copies + 1, 0);
        for &number in &self.copy_of {
            self.starts[number as usize + 1] += 1;
        }
        for c in 0..copies {
            self.starts[c + 1] += self.starts[c];
        }
        self.fill.extend_from_slice(&self.starts[..copies]);
        self.order.resize(spans.len(), 0);
        for (span, &number) in self.copy_of.iter().enumerate() {
            let at = &mut self.fill[number as usize];
            self.order[*at as usize] = span as u32;
            *at += 1;
        }
        // The pieces of each copy.
        for c in 0..copies {
            let (lo, hi) = (self.starts[c] as usize, self.starts[c + 1] as usize);
            let (mut first, mut expected) = (lo, 0u32);
            for k in lo..hi {
                let span = self.order[k] as usize;
                let (shadow, from, to) = &spans[span];
                let cost = span_cost(shadow, *from, *to);
                if cost >= CUT_US
                    && let Some((a, b)) = cut_range(shadow, *from, *to)
                {
                    if first < k {
                        self.pieces
                            .push(Piece::spans(c as u32, expected, first, k - first));
                    }
                    (first, expected) = (k + 1, 0);
                    if many && shadow.nothing_new(*from, *to - *from) {
                        continue;
                    }
                    self.cut(c as u32, span, (a, b), cost);
                    continue;
                }
                expected = expected.saturating_add(cost);
                if expected >= BATCH_US || k + 1 - first >= MOST_SPANS {
                    self.pieces
                        .push(Piece::spans(c as u32, expected, first, k + 1 - first));
                    (first, expected) = (k + 1, 0);
                }
            }
            if first < hi {
                self.pieces
                    .push(Piece::spans(c as u32, expected, first, hi - first));
            }
        }
        for (t, staging) in due.iter().enumerate() {
            let cost = staging.refresh_cost().min(u64::from(u32::MAX / 2)) as u32;
            self.pieces.push(Piece {
                kind: Kind::Texture,
                cost,
                copy: NONE,
                a: t as u32,
                b: 0,
                from: 0,
                to: 0,
            });
        }
        // Costliest first; the ties in the order they came (a copy's number, then its span).
        self.pieces
            .sort_unstable_by_key(|p| (std::cmp::Reverse(p.cost), p.copy, p.a, p.from));
        self.taken
            .extend((0..self.pieces.len()).map(|_| AtomicBool::new(false)));
        self.busy.extend((0..copies).map(|_| AtomicU32::new(0)));
    }

    /// The range `(a, b)` of the span number `span`, cut at page lines into the pieces of a long span.
    fn cut(&mut self, copy: u32, span: usize, (a, b): (usize, usize), cost: u32) {
        let note = self.notes.len() as u32;
        self.notes.push(CutNote::default());
        self.cuts.push((span, a, b));
        let parts = ((cost / TARGET_US) as usize)
            .clamp(2, MAX_PARTS)
            .min(((b - a) / PAGE / MIN_PAGES).max(2));
        let each = (cost / parts as u32).max(1);
        let mut prev = a;
        for j in 1..=parts {
            let end = if j == parts {
                b
            } else {
                ((a + (b - a) / parts * j + PAGE / 2) / PAGE * PAGE).clamp(prev, b)
            };
            if end <= prev {
                continue;
            }
            self.pieces.push(Piece {
                kind: Kind::Cut,
                cost: each,
                copy,
                a: span as u32,
                b: note,
                from: prev,
                to: end,
            });
            prev = end;
        }
    }

    /// Takes the largest piece left that a thread may run now (at most `cap` of a copy's at once), and says it is run; `None`
    /// when there is none: the pieces that are left are of copies that are full, whose threads will take them.
    pub(super) fn claim(&self) -> Option<usize> {
        let n = self.pieces.len();
        let mut at = self.head.load(Ordering::Relaxed);
        // (Every piece before `at` is taken, as long as `behind`.)
        let mut behind = true;
        while at < n {
            if self.taken[at].load(Ordering::Acquire) {
                if behind {
                    self.head.fetch_max(at + 1, Ordering::Relaxed);
                }
                at += 1;
                continue;
            }
            behind = false;
            let copy = self.pieces[at].copy;
            if copy == NONE || self.enter(copy as usize) {
                if self.taken[at]
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Some(at);
                }
                if copy != NONE {
                    self.leave(copy as usize);
                }
            }
            at += 1;
        }
        None
    }

    /// The piece `at` that [`Plan::claim`] gave is done.
    pub(super) fn release(&self, at: usize) {
        let copy = self.pieces[at].copy;
        if copy != NONE {
            self.leave(copy as usize);
        }
    }

    fn enter(&self, copy: usize) -> bool {
        let busy = &self.busy[copy];
        let mut now = busy.load(Ordering::Relaxed);
        loop {
            if now >= self.cap {
                return false;
            }
            match busy.compare_exchange_weak(now, now + 1, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(was) => now = was,
            }
        }
    }

    fn leave(&self, copy: usize) {
        self.busy[copy].fetch_sub(1, Ordering::Release);
    }
}

/// What refreshing `[from, to)` of `shadow` is expected to take, in microseconds. A short span (most are: 11 KB on average)
/// by its length alone, 8 KiB a microsecond, and 2 for the look and the call: the copy is not touched, and its lines are
/// cold on this thread. A long one by what its refreshes took lately and the pages its ledger holds (the pages the title
/// wrote since it took them, 5 microseconds a page), the larger of the two, but never more than the range at 4 KiB a
/// microsecond.
fn span_cost(shadow: &Shadow, from: usize, to: usize) -> u32 {
    /// Spans this long are looked into.
    const LONG: usize = 256 << 10;
    let len = to.saturating_sub(from);
    if len < LONG {
        return 2 + (len >> 13) as u32;
    }
    let bound = (len as u64 >> 12) + 1;
    let history = predicted_us(shadow, from, to).min(bound);
    let dirty = ((shadow.ledger().len() as u64).min((len / PAGE) as u64 + 2) * 5).min(bound);
    (2 + history.max(dirty)).min(u64::from(u32::MAX / 2)) as u32
}

/// The range of a span that is cut (to the copy), or `None`: it is too short for pieces, or the copy may not be cut now.
fn cut_range(shadow: &Shadow, from: usize, to: usize) -> Option<(usize, usize)> {
    #[cfg(test)]
    if TEST_NO_CUT.load(Ordering::Relaxed) {
        return None;
    }
    if !shadow.may_be_cut() {
        return None;
    }
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let (a, b) = (from.max(start), to.min(end));
    (b > a && b - a >= 2 * MIN_PAGES * PAGE).then_some((a, b))
}

/// For the stress tests that say which part of the scheme a miss comes from: no span is cut.
#[cfg(test)]
pub(super) static TEST_NO_CUT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// What the threads run: the plan over the flush's spans and textures.
pub(super) struct Run<'a> {
    pub(super) plan: &'a Plan,
    pub(super) spans: &'a [(Arc<Shadow>, usize, usize)],
    pub(super) due: &'a [Arc<Staging>],
    /// The spans were not all looked at ahead: a span a copy holds nothing new in is left (as `Batch::refresh_group` does).
    pub(super) many: bool,
}

impl Run<'_> {
    /// Takes pieces and runs them until none is left to take. How many it ran.
    pub(super) fn drive(&self) -> usize {
        let mut ran = 0;
        while let Some(at) = self.plan.claim() {
            self.piece(at);
            self.plan.release(at);
            ran += 1;
        }
        ran
    }

    pub(super) fn piece(&self, at: usize) {
        let began = std::time::Instant::now();
        let piece = self.plan.pieces[at];
        match piece.kind {
            Kind::Texture => self.due[piece.a as usize].refresh(),
            Kind::Spans => {
                for &span in &self.plan.order[piece.a as usize..(piece.a + piece.b) as usize] {
                    let (shadow, from, to) = &self.spans[span as usize];
                    if self.many && shadow.nothing_new(*from, *to - *from) {
                        #[cfg(feature = "diagnostics")]
                        FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    Batch::update(shadow, *from, *to);
                }
            }
            Kind::Cut => update_piece(
                &self.spans[piece.a as usize].0,
                piece.from,
                piece.to,
                &self.plan.notes[piece.b as usize],
            ),
        }
        crate::refresh1::job(began.elapsed().as_nanos() as u64);
    }
}

/// [`Batch::update`] of a piece of a span: its time is the span's (`CutNote`), and what the copy took is noted for the
/// span when all its pieces are done.
fn update_piece(shadow: &Shadow, from: usize, to: usize, note: &CutNote) {
    let started = std::time::Instant::now();
    let _one = crate::timeline::span("a copy's refresh");
    let copied = note.wrap(|| shadow.update(from, to - from));
    let us = started.elapsed().as_micros() as u64;
    note.add_us(us);
    #[cfg(feature = "diagnostics")]
    crate::copystat::range(from, to - from, us, 0);
    PREPARING[0].fetch_add(us, Ordering::Relaxed);
    PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
}

/// Runs the plan on the kept threads and on this one, and returns when every piece is done: the spans cut are noted whole.
pub(super) fn run(
    plan: &Plan,
    spans: &[(Arc<Shadow>, usize, usize)],
    due: &[Arc<Staging>],
    many: bool,
) {
    let run = Run {
        plan,
        spans,
        due,
        many,
    };
    // One looper for each thread that may help; a looper that finds nothing to take is done.
    let loopers = plan.pieces.len().min(16);
    if loopers >= 2 {
        let at = std::ptr::from_ref(&run) as usize;
        // (`wide_each_pooled`: the number is a count of threads, each drives the whole plan; never done by the caller alone.)
        crate::shadow::wide_each_pooled(loopers, move |_| {
            // SAFETY: `wide_each` returns when every looper is done, before `run` (on the caller's stack) ends.
            let run = unsafe { &*(at as *const Run<'_>) };
            run.drive();
        });
    }
    // What is left, if the loopers left any (they leave only the pieces of copies that were full, and their threads take
    // those): every thread is done now, so nothing is full.
    let left = run.drive();
    let noted = finish(plan, spans);
    count(S_FLUSHES, 1);
    count(S_PIECES, plan.pieces.len() as u64);
    count(S_CUT_SPANS, plan.cuts.len() as u64);
    count(
        S_CUT_PIECES,
        plan.pieces.iter().filter(|p| p.kind == Kind::Cut).count() as u64,
    );
    count(S_NOTED_WHOLE, noted as u64);
    count(S_LEFT_TO_LANE, left as u64);
}

/// Every piece is done: each span that was cut is noted whole, if its pieces took all of it. How many were noted.
pub(super) fn finish(plan: &Plan, spans: &[(Arc<Shadow>, usize, usize)]) -> usize {
    let mut noted = 0;
    for (note, &(span, from, to)) in plan.notes.iter().zip(&plan.cuts) {
        noted += usize::from(spans[span].0.finish_cut(from, to, note));
    }
    noted
}

/// The flush done by one thread, the spans in the order they came (a flush that is expected to take less than a kept thread
/// takes to wake, `VICTORY_REFRESH_INLINE`).
pub(super) fn inline(spans: &[(Arc<Shadow>, usize, usize)], many: bool) {
    for (shadow, from, to) in spans {
        if many && shadow.nothing_new(*from, *to - *from) {
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        Batch::update(shadow, *from, *to);
    }
}

const S_FLUSHES: usize = 0;
const S_PIECES: usize = 1;
const S_CUT_SPANS: usize = 2;
const S_CUT_PIECES: usize = 3;
const S_NOTED_WHOLE: usize = 4;
const S_LEFT_TO_LANE: usize = 5;

/// Since the last frame-rate line: flushes given in pieces, their pieces, the spans cut and the pieces they made, the spans
/// noted whole after it, and the pieces nobody had taken when the threads were done (the lane ran them: it should be none).
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn count(what: usize, n: u64) {
    STATS[what].fetch_add(n, Ordering::Relaxed);
}

/// The frame line.
pub(super) fn line(frames: f64) {
    let per = |i: usize| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames;
    let (flushes, pieces, cut, made, noted, left) = (
        per(S_FLUSHES),
        per(S_PIECES),
        per(S_CUT_SPANS),
        per(S_CUT_PIECES),
        per(S_NOTED_WHOLE),
        per(S_LEFT_TO_LANE),
    );
    if flushes == 0.0 {
        return;
    }
    tracing::info!(
        "the front refreshes in pieces per frame (VICTORY_REFRESH_PIECES={}): {flushes:.1} flushes in {pieces:.0} pieces, {cut:.2} spans cut into {made:.1} pieces ({noted:.2} noted whole after it), {left:.2} pieces left for the lane at the end",
        cap(),
    );
}

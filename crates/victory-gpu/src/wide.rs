//! Shader writes declared over a range of a copy in the card's memory so big that nearly all of it is never written
//! (`VICTORY_WIDE_PIECES=1`; off unless asked for, or flipped while the title runs by `VICTORY_AB`).
//!
//! The title's skinning passes store through views of its whole 174 MB heap, so each of the ~15 submissions of a frame
//! declares all of it written ([`crate::host::precise`]): the card compares all of it after each (the 2,912 pieces of
//! 64 KiB of the heap, 11 views a frame: the 842 MB a frame of `card2.md`), the lane's refreshes walk 5.7 GB of range a
//! frame, and everything the title's CPU puts into the heap meanwhile (its ring of constants above all) lies under the
//! flights' declared writes and is merged in beside them (`Shadow::merge_under_writes`). What the passes change is a few
//! hundred pieces a frame. (The idea is VIctory-NVIDIA PR #3411's WIDE_PIECES; this is written against our ledger.)
//!
//! What says which pieces a shader wrote is the compare on the card: it says what changed since it last looked,
//! whoever wrote it, and a piece written once is written again (as `crate::picked` has it for views picked from the
//! heap). So of a range of [`least`] bytes or more of a copy in the card's memory, declared through a shader's view:
//!
//! - for the copy's first [`warm`] frames the range is declared whole, as before, and the pieces the compares find
//!   changed are noted;
//! - from then on only the noted pieces of it are declared (the runs of them, at most [`max_runs`] a declaration: the
//!   smallest gaps between runs are declared too, which costs a compare and nothing else);
//! - each frame the next [`look_bytes`] of the widest such range, in turn, are compared and not declared, whichever
//!   submission it is, but never a piece that submission declares: a piece found changed there is noted and declared from
//!   then on, and the range is gone through whole in a few frames. A copy that goes unseen for a [`warm`] (the switch
//!   was off, no skinning in the scene) is warmed again, whole, and so is one whose looks find [`rewarm_pieces`] new
//!   pieces in a frame (a scene that begins writing elsewhere declares everything again until it has found it).
//!
//! What this is sound for, and what it is not. A piece that a shader wrote and that is noted is compared and landed with
//! the submission, as before. A piece that is not noted is not declared: what a shader writes there for the first time
//! stays on the card until a look finds it (at most `range / look` frames, 3 with the defaults), and goes to title memory
//! with the next declared write of it ([`crate::picked`] says the same of what it finds late). In between the title,
//! if it reads those bytes, reads what it had, and a refresh of a part of the same 64 KiB that the title wrote puts the
//! title's bytes over only those bytes. The pieces both the CPU and the shaders write are found in the first frames,
//! which declare everything. `VICTORY_WIDE_PIECES_CHECK=1` measures the exposure: the rest of every narrowed range is
//! compared in the submission itself (not landed; costs what the switch saves: not for a timed run), and a piece found
//! changed there is a warning and a count in the frame line. 0 after the warm-up is what says nothing was missed.
//!
//! Only declarations through shaders' views ([`crate::shadow::Shadow::shader_writes`]) are narrowed: the ranges the host
//! writes itself (title copies done on the card, fills) are declared as they were, exact.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use crate::picked::Range;
use crate::shadow::Shadow;

/// The pieces the compare on the card cuts copies into: 64 KiB of title memory.
const PIECE: usize = 64 << 10;

/// What a test makes of the switches on its own thread (the variables are read once, for the process).
#[cfg(test)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Forced {
    pub(crate) on: bool,
    pub(crate) check: bool,
    pub(crate) warm: Option<u64>,
    pub(crate) least: Option<usize>,
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Forced> = std::cell::Cell::new(Forced::default());
}

/// Holds the switches of `forced` on this thread until it is dropped.
#[cfg(test)]
pub(crate) fn force(forced: Forced) -> impl Drop {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(Forced::default()));
        }
    }
    FORCED.with(|f| f.set(forced));
    Back
}

/// Whether big declared ranges are narrowed to the pieces found written (`VICTORY_WIDE_PIECES=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCED.with(|f| f.get().on) {
        return true;
    }
    crate::ab::live_flag!("VICTORY_WIDE_PIECES")
}

/// Whether the rest of every narrowed range is compared all the same, to say if a shader wrote there
/// (`VICTORY_WIDE_PIECES_CHECK=1`; read once; costs the compare the switch saves: not for a timed run).
pub(crate) fn check() -> bool {
    #[cfg(test)]
    if FORCED.with(|f| f.get().check) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_PIECES_CHECK").is_some_and(|v| v == "1"))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// The least declared range that is narrowed, in bytes (`VICTORY_WIDE_PIECES_MB`, 32).
pub(crate) fn least() -> usize {
    #[cfg(test)]
    if let Some(least) = FORCED.with(|f| f.get().least) {
        return least;
    }
    static LEAST: OnceLock<usize> = OnceLock::new();
    *LEAST.get_or_init(|| number("VICTORY_WIDE_PIECES_MB").unwrap_or(32).max(1) << 20)
}

/// Frames a copy's big ranges are declared whole first, and again after (`VICTORY_WIDE_WARM`, 64).
fn warm() -> u64 {
    #[cfg(test)]
    if let Some(warm) = FORCED.with(|f| f.get().warm) {
        return warm;
    }
    static WARM: OnceLock<u64> = OnceLock::new();
    *WARM.get_or_init(|| number("VICTORY_WIDE_WARM").unwrap_or(64) as u64)
}

/// Bytes of each such copy compared and not declared, in turn, per frame (`VICTORY_WIDE_LOOK_MB`, 64).
fn look_bytes() -> usize {
    static LOOK: OnceLock<usize> = OnceLock::new();
    *LOOK.get_or_init(|| {
        (number("VICTORY_WIDE_LOOK_MB").unwrap_or(64).max(1) << 20).next_multiple_of(PIECE)
    })
}

/// New pieces found by looks in one frame that make a copy declare everything again (`VICTORY_WIDE_REWARM`, 16;
/// 0: never).
fn rewarm_pieces() -> usize {
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| number("VICTORY_WIDE_REWARM").unwrap_or(16))
}

/// The most runs of pieces one declaration is made of (`VICTORY_WIDE_RUNS`, 64): a declaration of hundreds of
/// scattered pieces would make the ledger's steps, the compare's passes and the lane's walks as many.
pub(crate) fn max_runs() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_WIDE_RUNS").unwrap_or(64).max(1))
}

/// A declared range cut to a list of runs, shared by every declaration of it until a piece is noted.
type Runs = Arc<[(usize, usize)]>;

/// What is known of one copy.
struct Wide {
    copy: Weak<Shadow>,
    /// The widest big range declared of it, title addresses.
    from: usize,
    to: usize,
    /// The pieces (title address / [`PIECE`]) found written: a bit each, from piece `base` on.
    base: usize,
    noted: Vec<u64>,
    count: usize,
    /// The frame its big ranges began to be declared whole, and the last frame one was asked about.
    first: u64,
    seen: u64,
    /// The frame of its last look, and where the next begins.
    looked: u64,
    next: usize,
    /// New pieces found by looks in `late_frame`.
    late_frame: u64,
    late: usize,
    /// The runs given for a range (`from`, `to`) since the last piece was noted.
    cached: Vec<(usize, usize, Runs)>,
}

impl Wide {
    fn new(copy: Weak<Shadow>, start: usize, from: usize, to: usize, frame: u64) -> Self {
        Wide {
            copy,
            from,
            to,
            base: start / PIECE,
            noted: Vec::new(),
            count: 0,
            first: frame,
            seen: frame,
            looked: u64::MAX,
            next: from / PIECE * PIECE,
            late_frame: u64::MAX,
            late: 0,
            cached: Vec::new(),
        }
    }

    /// Whether the copy's big ranges are declared whole.
    fn warming(&self, frame: u64) -> bool {
        frame.saturating_sub(self.first) < warm()
    }

    /// The pieces found so far are kept, and everything is declared whole for another [`warm`] frames.
    fn rewarm(&mut self, frame: u64) {
        self.first = frame;
        self.cached.clear();
    }

    /// Notes piece `piece`; whether it was new.
    fn note(&mut self, piece: usize) -> bool {
        let Some(i) = piece.checked_sub(self.base) else {
            return false;
        };
        if self.noted.len() <= i / 64 {
            self.noted.resize(i / 64 + 1, 0);
        }
        let bit = 1u64 << (i % 64);
        let word = &mut self.noted[i / 64];
        if *word & bit != 0 {
            return false;
        }
        *word |= bit;
        self.count += 1;
        true
    }

    /// The noted pieces of title memory `[from, to)`, as runs cut to it, joined where they touch.
    fn runs(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::new();
        if from >= to {
            return out;
        }
        let (first, last) = (from / PIECE, (to - 1) / PIECE);
        let lo_word = first.saturating_sub(self.base) / 64;
        for (w, &bits) in self.noted.iter().enumerate().skip(lo_word) {
            let mut rest = bits;
            while rest != 0 {
                let piece = self.base + w * 64 + rest.trailing_zeros() as usize;
                rest &= rest - 1;
                if piece < first {
                    continue;
                }
                if piece > last {
                    return out;
                }
                let (lo, hi) = ((piece * PIECE).max(from), ((piece + 1) * PIECE).min(to));
                match out.last_mut() {
                    Some(run) if run.1 == lo => run.1 = hi,
                    _ => out.push((lo, hi)),
                }
            }
        }
        out
    }

    /// What a declaration of `[address, address + len)` is made of: `None` for all of it (the copy is warming), else
    /// the runs of its noted pieces. Counted: the bytes asked and the bytes declared.
    fn plan(&mut self, frame: u64, address: usize, len: usize) -> Option<Runs> {
        (self.from, self.to) = (self.from.min(address), self.to.max(address + len));
        // Unseen for a while: what was written meanwhile was not noted.
        if frame.saturating_sub(self.seen) > warm() {
            self.rewarm(frame);
        }
        self.seen = frame;
        COUNTS[ASKED].fetch_add(len as u64, Relaxed);
        if self.warming(frame) {
            COUNTS[DECLARED].fetch_add(len as u64, Relaxed);
            return None;
        }
        let end = address + len;
        let runs = match self.cached.iter().find(|c| (c.0, c.1) == (address, end)) {
            Some(c) => c.2.clone(),
            None => {
                let runs: Runs = cap_runs(self.runs(address, end), max_runs()).into();
                if self.cached.len() >= 16 {
                    self.cached.clear();
                }
                self.cached.push((address, end, runs.clone()));
                runs
            }
        };
        COUNTS[DECLARED].fetch_add(runs.iter().map(|r| (r.1 - r.0) as u64).sum(), Relaxed);
        Some(runs)
    }

    /// The compare found title memory `[lo, hi)` changed: its pieces are noted. `late`: by a look or by the check, not by
    /// a declaration. How many were new.
    fn find(&mut self, frame: u64, lo: usize, hi: usize, late: bool) -> usize {
        if lo >= hi {
            return 0;
        }
        let new = (lo / PIECE..=(hi - 1) / PIECE)
            .filter(|&piece| self.note(piece))
            .count();
        if new == 0 {
            return 0;
        }
        self.cached.clear();
        if late && !self.warming(frame) {
            if self.late_frame != frame {
                (self.late_frame, self.late) = (frame, 0);
            }
            self.late += new;
            if rewarm_pieces() > 0 && self.late >= rewarm_pieces() {
                self.rewarm(frame);
                COUNTS[REWARMS].fetch_add(1, Relaxed);
            }
        }
        new
    }

    /// The next `bytes` of the widest range to look at, in turn: title addresses, whole pieces.
    fn turn(&mut self, bytes: usize) -> (usize, usize) {
        let start = self.from / PIECE * PIECE;
        let at = if (start..self.to).contains(&self.next) {
            self.next
        } else {
            start
        };
        let end = at.saturating_add(bytes).min(self.to);
        self.next = if end >= self.to { start } else { end };
        (at, end)
    }
}

/// `runs`, in order and apart, in at most `most`: the smallest gaps between them are closed (declared, and compared:
/// more than was written, never less). Fewer than that comes out as it is.
fn cap_runs(mut runs: Vec<(usize, usize)>, most: usize) -> Vec<(usize, usize)> {
    if runs.len() <= most {
        return runs;
    }
    let mut gaps: Vec<(usize, usize)> = (1..runs.len())
        .map(|i| (runs[i].0 - runs[i - 1].1, i))
        .collect();
    // The `runs.len() - most` smallest, the earlier first where they are as small.
    let close = runs.len() - most;
    gaps.select_nth_unstable(close - 1);
    let mut closed = vec![false; runs.len()];
    for &(_, i) in &gaps[..close] {
        closed[i] = true;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(most);
    for (i, run) in runs.drain(..).enumerate() {
        match out.last_mut() {
            Some(last) if closed[i] => last.1 = run.1,
            _ => out.push(run),
        }
    }
    out
}

/// `[from, to)` without the pieces `declared` touches (`declared`: title addresses, any order).
fn without(from: usize, to: usize, declared: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut apart: Vec<(usize, usize)> = declared
        .iter()
        .filter(|d| d.0 < d.1)
        .map(|&(a, b)| (a / PIECE * PIECE, b.div_ceil(PIECE) * PIECE))
        .collect();
    apart.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in apart {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// What [`narrow`] and the others change: bumped whenever a piece is noted or a copy warms again, so that what a list
/// remembers of a declaration is made again.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Whether any copy has big ranges narrowed (its compares are noted).
static KNOWN: AtomicBool = AtomicBool::new(false);

static COPIES: Mutex<Option<HashMap<u64, Wide>>> = Mutex::new(None);

fn copies() -> MutexGuard<'static, Option<HashMap<u64, Wide>>> {
    COPIES.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a declaration was made of, last time: a list asks before it declares again.
pub(crate) fn generation() -> u64 {
    GENERATION.load(Relaxed)
}

/// Since the last frame-rate line: bytes of big ranges asked to be declared, bytes declared of them, bytes looked at,
/// bytes of rests compared (the check), pieces found by looks and rests, copies warmed again by them, pieces found
/// all in all.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const ASKED: usize = 0;
const DECLARED: usize = 1;
const LOOKED: usize = 2;
const REST: usize = 3;
const LATE: usize = 4;
const REWARMS: usize = 5;
const FOUND: usize = 6;
const REFUSED: usize = 7;

/// Copies (by id) already named as refused by [`allowed`].
static REFUSED_COPIES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Whether a big range declared of `copy` may be narrowed at all: only a copy that keeps what shaders store in it
/// (`Shadow::keeps_stores`: it sends only the dwords the title changed). Of any other, a refresh puts a whole page
/// of title bytes over the card's, and a piece a shader wrote and that was left undeclared would be lost. Counted
/// (declarations left whole) and said once for each copy.
pub(crate) fn allowed(copy: &Arc<Shadow>) -> bool {
    if copy.keeps_stores() {
        return true;
    }
    COUNTS[REFUSED].fetch_add(1, Relaxed);
    let mut said = REFUSED_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&copy.id()) {
        said.push(copy.id());
        let (span, len) = copy.span();
        tracing::warn!(
            "VICTORY_WIDE_PIECES: {span:#x}+{len:#x} does not keep the shaders' stores (it sends whole pages): its big declarations stay whole"
        );
    }
    false
}

/// Shaders may write `[address, address + len)` of `copy` (in the card's memory, `len` of [`least`] or more): the
/// runs of it to declare, or `None` for all of it.
pub(crate) fn narrow(copy: &Arc<Shadow>, address: usize, len: usize) -> Option<Runs> {
    let frame = crate::frame::current();
    let (start, _) = copy.span();
    let mut all = copies();
    let all = all.get_or_insert_with(HashMap::new);
    // A copy that was freed leaves its entry behind (a copy made anew at its address has a new id and its own entry, which
    // begins warm): drop the dead ones when another is added.
    if !all.contains_key(&copy.id()) {
        all.retain(|_, wide| wide.copy.strong_count() > 0);
    }
    let wide = all.entry(copy.id()).or_insert_with(|| {
        KNOWN.store(true, Relaxed);
        Wide::new(
            Arc::downgrade(copy),
            start as usize,
            address,
            address + len,
            frame,
        )
    });
    let before = wide.first;
    let runs = wide.plan(frame, address, len);
    if wide.first != before {
        GENERATION.fetch_add(1, Relaxed);
    }
    runs
}

/// Whether some copy has big ranges narrowed (a cheap look, for the compare's results).
pub(crate) fn known() -> bool {
    KNOWN.load(Relaxed)
}

/// The compare's results about copies with narrowed ranges, noted under one lock.
pub(crate) struct Notes(MutexGuard<'static, Option<HashMap<u64, Wide>>>, u64);

pub(crate) fn notes() -> Notes {
    Notes(copies(), crate::frame::current())
}

impl Notes {
    /// The compare on the card found offsets `[lo, hi)` of `copy` changed. `late`: it only looked there, or it
    /// compared the rest (nothing declared it).
    pub(crate) fn found(&mut self, copy: &Arc<Shadow>, lo: usize, hi: usize, late: bool) {
        let Some(wide) = self.0.as_mut().and_then(|all| all.get_mut(&copy.id())) else {
            return;
        };
        let (start, _) = copy.span();
        let rewarms = COUNTS[REWARMS].load(Relaxed);
        let new = wide.find(self.1, start as usize + lo, start as usize + hi, late);
        if new == 0 {
            return;
        }
        GENERATION.fetch_add(1, Relaxed);
        COUNTS[FOUND].fetch_add(new as u64, Relaxed);
        if !late {
            return;
        }
        let n = COUNTS[LATE].fetch_add(new as u64, Relaxed) + new as u64;
        let said = n <= 16 || n.is_power_of_two();
        let (span, len) = copy.span();
        if check() {
            if said {
                tracing::warn!(
                    hit = n,
                    "VICTORY_WIDE_PIECES_CHECK: a shader wrote a piece the narrowed declaration left out: {span:#x}+{len:#x} at +{lo:#x} (noted: declared from here on)"
                );
            }
        } else if said {
            tracing::info!(
                hit = n,
                "VICTORY_WIDE_PIECES: a look found a piece written that was not declared: {span:#x}+{len:#x} at +{lo:#x} (declared from here on, landed with its next declaration)"
            );
        }
        if COUNTS[REWARMS].load(Relaxed) != rewarms {
            tracing::info!(
                "VICTORY_WIDE_PIECES: {} pieces found written in a frame by looks: {span:#x}+{len:#x} is declared whole for {} frames",
                wide.late,
                warm()
            );
        }
    }
}

/// Of a submission about to go to the card, which declares the ranges `declared`: the parts of the other big ranges
/// to compare without declaring them, once a frame each, in turn, and what the submission declares of the copy left
/// out of them (a piece compared as declared and as looked at in one submission would be told twice).
pub(crate) fn look(declared: &[(Arc<Shadow>, Vec<(usize, usize)>)]) -> Vec<Range> {
    if !known() || !on() || check() {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let mut all = copies();
    let Some(all) = all.as_mut() else {
        return Vec::new();
    };
    all.retain(|_, wide| wide.copy.strong_count() > 0);
    let mut out = Vec::new();
    for wide in all.values_mut() {
        if wide.looked == frame || wide.warming(frame) {
            continue;
        }
        let Some(copy) = wide.copy.upgrade() else {
            continue;
        };
        let (from, to) = wide.turn(look_bytes());
        wide.looked = frame;
        let own: Vec<(usize, usize)> = declared
            .iter()
            .filter(|(c, _)| Arc::ptr_eq(c, &copy))
            .flat_map(|(_, r)| r.iter().copied())
            .collect();
        for (at, end) in without(from, to, &own) {
            COUNTS[LOOKED].fetch_add((end - at) as u64, Relaxed);
            out.push((copy.clone(), at, end - at));
        }
    }
    out
}

/// With `VICTORY_WIDE_PIECES_CHECK=1`: the parts of narrowed ranges the lists left out (`rest`, title addresses of copies
/// as the lists gave them), joined, and what the submission declares of the copy left out of them.
pub(crate) fn rest(
    mut rest: Vec<Range>,
    declared: &[(Arc<Shadow>, Vec<(usize, usize)>)],
) -> Vec<Range> {
    rest.sort_by_key(|(copy, at, len)| (copy.id(), *at, *len));
    let mut joined: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    for (copy, at, len) in rest {
        match joined.last_mut() {
            Some(last) if Arc::ptr_eq(&last.0, &copy) && at <= last.2 => {
                last.2 = last.2.max(at + len)
            }
            _ => joined.push((copy, at, at + len)),
        }
    }
    let mut out = Vec::new();
    for (copy, from, to) in joined {
        let own: Vec<(usize, usize)> = declared
            .iter()
            .filter(|(c, _)| Arc::ptr_eq(c, &copy))
            .flat_map(|(_, r)| r.iter().copied())
            .collect();
        for (at, end) in without(from, to, &own) {
            COUNTS[REST].fetch_add((end - at) as u64, Relaxed);
            out.push((copy.clone(), at, end - at));
        }
    }
    out
}

/// The parts of `[address, address + len)` that `runs` (in order, inside it) leave out.
pub(crate) fn left_out(address: usize, len: usize, runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = address;
    for &(a, b) in runs {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < address + len {
        out.push((at, address + len));
    }
    out
}

/// For the frame-rate line.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let mb = |i: usize| COUNTS[i].swap(0, Relaxed) as f64 / frames / (1 << 20) as f64;
    let (asked, declared, looked, rest) = (mb(ASKED), mb(DECLARED), mb(LOOKED), mb(REST));
    let [late, rewarms, found, refused] =
        [LATE, REWARMS, FOUND, REFUSED].map(|i| COUNTS[i].swap(0, Relaxed));
    let all = copies();
    let (n, noted): (usize, usize) = all.as_ref().map_or((0, 0), |all| {
        (all.len(), all.values().map(|w| w.count).sum())
    });
    tracing::info!(
        "big declared ranges per frame (VICTORY_WIDE_PIECES=1{}): {asked:.0} MB asked of {n} copies, {declared:.1} MB declared, \
         {looked:.1} MB looked at in turn{}; {noted} pieces of 64 KiB noted written in all ({:.0} MB), {found} new since the last line, \
         of them {late} found by looks{} (declaration left them out), {rewarms} copies declared whole again,          {refused} big declarations of copies that do not keep stores left whole",
        if check() { ", CHECK" } else { "" },
        if check() {
            format!(", {rest:.1} MB of rests compared")
        } else {
            String::new()
        },
        noted as f64 * PIECE as f64 / (1 << 20) as f64,
        if check() { " or rests" } else { "" },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(from: usize, to: usize) -> Wide {
        Wide::new(Weak::new(), from, from, to, 0)
    }

    /// Noted pieces come out as runs cut to the range asked, joined where they touch, and nothing else.
    #[test]
    fn noted_pieces_come_out_as_runs_of_the_range() {
        let start = 0x3_4310_0000usize;
        let mut w = wide(start, start + 200 * PIECE);
        for piece in [3usize, 4, 5, 9, 63, 64, 65, 130, 199] {
            assert!(w.note(start / PIECE + piece));
        }
        assert!(!w.note(start / PIECE + 4), "noted once");
        assert_eq!(w.count, 9);
        let p = |n: usize| start + n * PIECE;
        assert_eq!(
            w.runs(p(0), p(200)),
            [
                (p(3), p(6)),
                (p(9), p(10)),
                (p(63), p(66)),
                (p(130), p(131)),
                (p(199), p(200))
            ]
        );
        // Cut to a range that begins and ends inside pieces.
        assert_eq!(
            w.runs(p(4) + 100, p(64) + 7),
            [(p(4) + 100, p(6)), (p(9), p(10)), (p(63), p(64) + 7)]
        );
        assert!(w.runs(p(10), p(63)).is_empty());
        assert!(w.runs(p(5), p(5)).is_empty());
        // Below the copy's first piece: nothing noted, nothing out.
        assert!(!w.note(start / PIECE - 1));
        assert!(w.runs(start - PIECE, start).is_empty());
    }

    /// The looks go through the widest range in turn, in whole pieces, and begin again at its start.
    #[test]
    fn looks_go_through_the_range_in_turn() {
        let start = 0x10_0000usize;
        let mut w = wide(start + 100, start + 5 * PIECE);
        assert_eq!(w.turn(2 * PIECE), (start, start + 2 * PIECE));
        assert_eq!(w.turn(2 * PIECE), (start + 2 * PIECE, start + 4 * PIECE));
        assert_eq!(w.turn(2 * PIECE), (start + 4 * PIECE, start + 5 * PIECE));
        assert_eq!(w.turn(2 * PIECE), (start, start + 2 * PIECE));
        // The range grew: the next look goes on where it was.
        w.to = start + 8 * PIECE;
        assert_eq!(w.turn(10 * PIECE), (start + 2 * PIECE, start + 8 * PIECE));
    }

    /// A copy's big ranges are declared whole for its first frames, and again when it was not asked about for a while.
    #[test]
    fn the_first_frames_declare_everything_and_so_does_a_copy_not_seen_for_a_while() {
        let mut w = wide(0, 64 * PIECE);
        w.first = 100;
        w.seen = 100;
        assert!(w.warming(100));
        assert!(w.warming(100 + warm() - 1));
        assert!(!w.warming(100 + warm()));
        assert!(w.plan(100, 0, 64 * PIECE).is_none());
        assert!(w.plan(100 + warm(), 0, 64 * PIECE).is_some());
        // Not seen since: warm again, the pieces kept.
        w.note(5);
        let later = 100 + 3 * warm() + 1;
        assert!(w.plan(later, 0, 64 * PIECE).is_none());
        assert_eq!(w.count, 1);
        assert!(w.plan(later + warm(), 0, 64 * PIECE).unwrap().len() == 1);
    }

    /// Where there are more runs than the most, the smallest gaps are closed and nothing else: every piece that was in a
    /// run still is, the runs stay in order and apart, and what is closed is the least that had to be.
    #[test]
    fn runs_are_capped_by_closing_the_smallest_gaps() {
        let p = |n: usize| n * PIECE;
        let runs: Vec<(usize, usize)> = [(0, 1), (3, 4), (5, 6), (20, 22), (23, 24), (40, 41)]
            .iter()
            .map(|&(a, b)| (p(a), p(b)))
            .collect();
        assert_eq!(cap_runs(runs.clone(), 6), runs);
        assert_eq!(cap_runs(runs.clone(), 7), runs);
        // The gaps are 2, 1, 14, 1 and 16 pieces wide: the first of the two of one piece goes first.
        let five = cap_runs(runs.clone(), 5);
        assert_eq!(five.len(), 5);
        let four = cap_runs(runs.clone(), 4);
        assert_eq!(four.len(), 4);
        let one = cap_runs(runs.clone(), 1);
        assert_eq!(one, [(p(0), p(41))]);
        for capped in [five, four] {
            assert!(
                capped.windows(2).all(|w| w[0].1 < w[1].0),
                "in order and apart"
            );
            for &(a, b) in &runs {
                assert!(
                    capped.iter().any(|c| c.0 <= a && b <= c.1),
                    "{a}..{b} is still in a run"
                );
            }
            // The widest gap is never what is closed first.
            assert!(
                capped.iter().all(|c| !(c.0 <= p(10) && p(10) < c.1)),
                "the gap of 14 pieces stays"
            );
        }
    }

    /// A piece the submission declares is not looked at in it; the rest of the window is, in order.
    #[test]
    fn what_a_submission_declares_is_left_out_of_what_it_looks_at() {
        let p = |n: usize| n * PIECE;
        assert_eq!(without(p(0), p(10), &[]), [(p(0), p(10))]);
        // A declared range that holds a part of a piece takes the piece out.
        assert_eq!(
            without(p(0), p(10), &[(p(3) + 5, p(4) + 5)]),
            [(p(0), p(3)), (p(5), p(10))]
        );
        assert_eq!(
            without(p(0), p(10), &[(p(8), p(12)), (p(0), p(1)), (p(4), p(5))]),
            [(p(1), p(4)), (p(5), p(8))]
        );
        assert!(without(p(2), p(4), &[(p(0), p(10))]).is_empty());
        assert_eq!(without(p(2), p(4), &[(p(7), p(8))]), [(p(2), p(4))]);
        assert_eq!(
            left_out(p(2), p(8), &[(p(3), p(4)), (p(6), p(7))]),
            [(p(2), p(3)), (p(4), p(6)), (p(7), p(10))]
        );
        assert!(left_out(p(2), p(8), &[(p(2), p(10))]).is_empty());
        assert_eq!(left_out(p(2), p(8), &[]), [(p(2), p(10))]);
    }

    /// The model of the card: what the shaders wrote into each piece (a version), what the compare last stored of it, what
    /// title memory has of it. A declared piece is compared and landed, a looked-at one only found.
    struct Card {
        written: Vec<u64>,
        hash: Vec<u64>,
        landed: Vec<u64>,
        /// The frame a piece was written first, and the frame each version was landed.
        born: Vec<u64>,
    }

    impl Card {
        fn new(pieces: usize) -> Card {
            Card {
                written: vec![0; pieces],
                hash: vec![0; pieces],
                landed: vec![0; pieces],
                born: vec![0; pieces],
            }
        }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// 120 rounds (`VICTORY_TEST_ROUNDS`) of frames of three submissions each, shaders that write a steady set of pieces
    /// every frame and, now and then, pieces nobody wrote before, against the narrowed declaration of one whole-heap
    /// range, the looks and the compare and landing of the model above. What must hold: while the copy warms, every
    /// piece written is landed by the submission that wrote it; once it does not, every piece noted is too (zero
    /// latency for what is known); a piece written for the first time is landed within the looks' turn and one more
    /// declaration (the bound printed); and when the shaders stop and a few frames pass, no piece anywhere holds in title
    /// memory a version older than the card's: nothing a shader wrote is missed. With the switch's `check` on, the same
    /// run: the rest compared in the submission finds every first write at once (no look needed).
    #[test]
    fn nothing_a_shader_wrote_is_missed_in_120_rounds_of_narrowed_declarations() {
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        let look = 8usize;
        for seed in 1..=12u64 {
            for checked in [false, true] {
                let mut random =
                    Random(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0x1234_5678_9ABC_DEF1));
                const PIECES: usize = 96;
                let start = 0x4000_0000usize;
                let (from, to) = (start, start + PIECES * PIECE);
                let mut w = wide(from, to);
                let mut card = Card::new(PIECES);
                let steady: Vec<usize> = (0..PIECES).filter(|_| random.below(5) == 0).collect();
                let mut first_write: Vec<Option<u64>> = vec![None; PIECES];
                let mut version = 0u64;
                let mut worst = 0u64;
                for round in 0..rounds + 16 {
                    let frame = round as u64 + 10;
                    let live = round < rounds;
                    // A frame: three submissions. The first-time writes of the frame come in one of them.
                    let newcomers: Vec<usize> = if live && round > 70 && random.below(4) == 0 {
                        (0..1 + random.below(3))
                            .map(|_| random.below(PIECES))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let new_at = random.below(3);
                    for sub in 0..3 {
                        let warming = w.warming(frame);
                        // The declaration of the whole heap range.
                        let runs: Vec<(usize, usize)> = match w.plan(frame, from, to - from) {
                            None => vec![(from, to)],
                            Some(runs) => {
                                assert!(!warming);
                                assert!(runs.len() <= max_runs());
                                runs.to_vec()
                            }
                        };
                        let declared = |piece: usize| {
                            runs.iter()
                                .any(|r| r.0 <= from + piece * PIECE && from + piece * PIECE < r.1)
                        };
                        // The submission's lists run: shaders write.
                        let mut wrote: Vec<usize> = Vec::new();
                        if live {
                            version += 1;
                            wrote.extend(steady.iter().copied());
                            if sub == new_at {
                                wrote.extend(newcomers.iter().copied());
                            }
                            for &piece in &wrote {
                                card.written[piece] = version;
                                if card.born[piece] == 0 {
                                    card.born[piece] = frame;
                                }
                                first_write[piece].get_or_insert(frame);
                            }
                        }
                        // What it looks at.
                        let mut looked: Vec<(usize, usize)> = Vec::new();
                        if checked {
                            if !warming {
                                for (a, b) in left_out(from, to - from, &runs) {
                                    looked.push((a, b));
                                }
                            }
                        } else if !warming && w.looked != frame {
                            w.looked = frame;
                            let (a, b) = w.turn(look * PIECE);
                            looked = without(a, b, &runs);
                        }
                        // The compare: declared pieces are flagged against the stored hash, stored, and landed.
                        for piece in (0..PIECES).filter(|&p| declared(p)) {
                            if card.written[piece] != card.hash[piece] {
                                // (Found by a declaration: not late.)
                                w.find(
                                    frame,
                                    from + piece * PIECE,
                                    from + (piece + 1) * PIECE,
                                    false,
                                );
                                card.hash[piece] = card.written[piece];
                                card.landed[piece] = card.written[piece];
                            }
                        }
                        // Looked at: found, not stored, not landed.
                        for (a, b) in looked {
                            for piece in (a - from) / PIECE..(b - from).div_ceil(PIECE) {
                                if card.written[piece] != card.hash[piece] {
                                    w.find(
                                        frame,
                                        from + piece * PIECE,
                                        from + (piece + 1) * PIECE,
                                        true,
                                    );
                                }
                            }
                        }
                        // Zero latency for what is declared, whole or noted: nothing declared is left behind.
                        for piece in (0..PIECES).filter(|&p| declared(p)) {
                            assert_eq!(
                                card.landed[piece], card.written[piece],
                                "seed {seed} round {round}: declared piece {piece} landed"
                            );
                        }
                        if warming {
                            for &piece in &wrote {
                                assert_eq!(
                                    card.landed[piece], card.written[piece],
                                    "seed {seed} round {round}: warming, piece {piece}"
                                );
                            }
                        }
                    }
                    // How late is any piece, at the end of the frame.
                    for piece in 0..PIECES {
                        if card.landed[piece] != card.written[piece] {
                            // Only first-time writes after the warm-up may be late, and not for ever.
                            let born = first_write[piece].unwrap();
                            worst = worst.max(frame - born);
                        }
                    }
                }
                // The shaders stopped sixteen frames ago (the looks' turn is twelve): nothing a shader wrote is left on the card alone.
                for piece in 0..PIECES {
                    assert_eq!(
                        card.landed[piece], card.written[piece],
                        "seed {seed} checked {checked}: piece {piece} was missed"
                    );
                }
                // A first write was never left more than the turn of the looks and one declaration (or in the check, none).
                let turn = (PIECES.div_ceil(look) + 2) as u64;
                assert!(
                    worst <= if checked { 1 } else { turn },
                    "seed {seed} checked {checked}: the longest a piece stood unlanded was {worst} frames (bound {turn})"
                );
            }
        }
    }

    /// A burst of pieces found by looks makes the copy declare everything again, and the pieces it knows stay noted.
    #[test]
    fn a_burst_of_late_finds_declares_everything_again() {
        let mut w = wide(0, 400 * PIECE);
        let after = warm() + 5;
        w.seen = after;
        assert!(w.plan(after, 0, 400 * PIECE).is_some());
        assert!(!w.warming(after));
        let few = rewarm_pieces().saturating_sub(1);
        // A few, then more in another frame: no.
        assert_eq!(w.find(after, 0, few * PIECE, true), few);
        assert!(!w.warming(after));
        // Late finds of one frame past the threshold: warm again.
        if rewarm_pieces() > 0 {
            w.find(
                after,
                300 * PIECE,
                300 * PIECE + rewarm_pieces() * PIECE,
                true,
            );
            assert!(w.warming(after), "declared whole again");
            assert!(w.plan(after + 1, 0, 400 * PIECE).is_none());
            assert_eq!(w.count, few + rewarm_pieces());
        }
    }
}

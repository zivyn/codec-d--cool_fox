//! CHECK1: the oracles of `VICTORY_REFRESH_CHECK=1` for the levers that leave work out of the refresh path (the dirty lane,
//! the prune of the front flush, `VICTORY_UNDER_GATE`).
//!
//! The lane, the prune and the gate decide "this span holds nothing new" from the ledgers, the copies' notes and the asking.
//! A hole in those (a write nobody noted) is invisible to all of them together, so the check asks something else:
//!
//! - **A span a lever left out of the front flush** ([`Shadow::look_skipped`], REVLANE S2-2): the first 256 bytes of every
//!   64 KiB block of it are read from title memory and compared with the copy, as [`Shadow::refresh_check`] does after a
//!   refresh, under the asking that stands. A block that differs under three askings in a row, with no write of the title's
//!   numbered above the asking (`differing_streak`, `written_after`), is stale: counted by the lever that left it out, and
//!   said in a WARN. (Not on one look: a write that came between the asking and the look differs once and is the next
//!   asking's.)
//! - **A range the gate left alone under flights' writes** ([`Shadow::gate_omits`], REVLANE S2-3): the journal (not the
//!   ledger) is asked whether a page of it was written, under the asking that stands, after the copy took it whole. If it
//!   was, the gate was wrong: it is counted, said in a WARN, and the call goes on to put the bytes in as it would without
//!   the gate. (Bytes cannot be compared there: the copy holds what the title wrote and the shaders' own writes are not yet
//!   in title memory.)

use super::{PAGE, Shadow, differing_streak, refresh_check_on};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Which lever left a span out of a front flush.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Skip {
    /// `VICTORY_DIRTY_LANE=2` or `=3`: the copy's dense record said clean and the asking covers the span.
    Lane = 0,
    /// The prune of the flush with `VICTORY_REFRESH_PRUNE` or `VICTORY_REFRESH_PREFETCH` on: the copy's notes said nothing new.
    Prune = 1,
    /// The same stage with both off, which is the walk's own (the old code).
    Walk = 2,
    /// `VICTORY_LAND_PROPAGATE`: a block the landing gave the copy on the card (and stamped current) is not taken from title
    /// memory by the refresh; looked at against the copy it was given from ([`Shadow::look_propagated`]).
    Prop = 3,
}

impl Skip {
    fn name(self) -> &'static str {
        match self {
            Skip::Lane => "the dirty lane (VICTORY_DIRTY_LANE)",
            Skip::Prune => {
                "the prune of the front flush (VICTORY_REFRESH_PRUNE / VICTORY_REFRESH_PREFETCH)"
            }
            Skip::Walk => "the walk's own prune of the front flush",
            Skip::Prop => "card-side propagation of landed blocks (VICTORY_LAND_PROPAGATE)",
        }
    }
}

/// The counters of a lever: spans looked at, blocks looked at, blocks that differ, blocks stale for the third time (the lever's
/// fault: the journal says the copy was stale at the decision), spans the asking did not number (looked at by the guards' bits
/// alone), and blocks that differ for the third time with the journal saying the copy was current at the decision (not the
/// lever's: WARN1).
const SPANS: usize = 0;
const LOOKED: usize = 1;
const DIFFER: usize = 2;
const STALE: usize = 3;
const UNASKED: usize = 4;
const UNBACKED: usize = 5;
const COUNTERS: usize = 6;

#[cfg(not(test))]
static COUNTS: [[AtomicU64; COUNTERS]; 4] = [const { [const { AtomicU64::new(0) }; COUNTERS] }; 4];

/// The gate's: ranges looked at, ranges the journal says hold a page the title wrote since the copy took it, ranges the asking
/// did not answer for.
#[cfg(not(test))]
static GATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

// (In the tests the counters are each thread's own: the tests run side by side, and a test that makes a lever wrong on purpose
// must not be counted by another that looks at its levers being right. What is looked at is looked at on the thread that
// refreshes.)
#[cfg(test)]
thread_local! {
    static COUNTS: std::cell::Cell<[[u64; COUNTERS]; 4]> = const { std::cell::Cell::new([[0; COUNTERS]; 4]) };
    static GATE: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// One more of what `lever`'s counters count (`SPANS` ...).
fn bump(lever: Skip, what: usize) {
    #[cfg(not(test))]
    COUNTS[lever as usize][what].fetch_add(1, Relaxed);
    #[cfg(test)]
    COUNTS.with(|c| {
        let mut all = c.get();
        all[lever as usize][what] += 1;
        c.set(all);
    });
}

/// One more of what the gate's counters count (0: looked at, 1: stale, 2: not answered for).
fn bump_gate(what: usize) {
    #[cfg(not(test))]
    GATE[what].fetch_add(1, Relaxed);
    #[cfg(test)]
    GATE.with(|c| {
        let mut all = c.get();
        all[what] += 1;
        c.set(all);
    });
}

/// Blocks found differing, by address: how many askings in a row (see [`differing_streak`]).
static STREAKS: Mutex<Option<std::collections::HashMap<usize, (u32, u64)>>> = Mutex::new(None);

#[cfg(test)]
thread_local! {
    /// A test's own: `Some(on)` is what [`on`] says on its thread; and which lever it makes leave out everything (`broken`).
    static FORCED: std::cell::Cell<(Option<bool>, Option<u8>)> = const { std::cell::Cell::new((None, None)) };
}

/// Whether the checks of this module run (`VICTORY_REFRESH_CHECK=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get().0) {
        return on;
    }
    refresh_check_on()
}

/// A test's switch for its thread: [`on`] says `on`. `None`: what the environment says.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCED.with(|f| f.set((on, f.get().1)));
}

/// A test's deliberately broken lever for its thread: every span the lever is asked of is left out, whatever the copy
/// says (checked only where a check stands to look at what it left out). `None`: none.
#[cfg(test)]
pub(crate) fn force_broken(lever: Option<Skip>) {
    FORCED.with(|f| f.set((f.get().0, lever.map(|l| l as u8))));
}

/// A test's deliberately broken gate for its thread: [`Shadow::under_quiet`] says yes to every range.
#[cfg(test)]
pub(crate) fn force_broken_gate(broken: bool) {
    FORCED.with(|f| f.set((f.get().0, broken.then_some(GATE_LEVER))));
}

/// What [`FORCED`] holds for the gate (the lanes' are the numbers of [`Skip`]).
#[cfg(test)]
const GATE_LEVER: u8 = 3;

/// Whether a test made `lever` leave out everything (never, outside the tests).
#[inline(always)]
pub(crate) fn broken(lever: Skip) -> bool {
    #[cfg(test)]
    {
        FORCED.with(|f| f.get().1) == Some(lever as u8)
    }
    #[cfg(not(test))]
    {
        let _ = lever;
        false
    }
}

/// Whether a test made the gate say yes to every range (never, outside the tests).
#[inline(always)]
pub(crate) fn broken_gate() -> bool {
    #[cfg(test)]
    {
        FORCED.with(|f| f.get().1) == Some(GATE_LEVER)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The counters of `lever` of this thread (tests: never taken, read as they are).
#[cfg(test)]
pub(crate) fn totals(lever: Skip) -> [u64; COUNTERS] {
    COUNTS.with(|c| c.get()[lever as usize])
}

/// The gate's counters of this thread (tests).
#[cfg(test)]
pub(crate) fn gate_totals() -> [u64; 3] {
    GATE.with(|c| c.get())
}

/// (The tests print no frame line.)
#[cfg(test)]
pub(crate) fn line(_frames: f64) {}

/// The frame line of the checks: what they looked at and found, by lever. Nothing is printed while no check ran.
#[cfg(not(test))]
pub(crate) fn line(frames: f64) {
    let taken: Vec<[u64; COUNTERS]> = (0..4)
        .map(|l| std::array::from_fn(|i| COUNTS[l][i].swap(0, Relaxed)))
        .collect();
    let gate: [u64; 3] = std::array::from_fn(|i| GATE[i].swap(0, Relaxed));
    if taken.iter().all(|t| t.iter().all(|&n| n == 0)) && gate.iter().all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let one = |t: &[u64; COUNTERS]| {
        format!(
            "{:.0} spans, {:.0} blocks looked at, {:.0} differ now, {} STALE (must be 0: the journal says the copy was stale at the decision), {} differ under three askings with the journal saying the copy current at the decision (not the lever's: a refresh without the lever takes nothing there either), {:.0} of them with no asking standing over them (looked at by the guards' bits)",
            per(t[SPANS]),
            per(t[LOOKED]),
            per(t[DIFFER]),
            t[STALE],
            t[UNBACKED],
            per(t[UNASKED]),
        )
    };
    tracing::info!(
        "REFRESH_CHECK of what the levers leave out, per frame (bytes against title memory, 256 of each 64 KiB block, under the asking): left out by the dirty lane: {}; by the prune of the front flush (REFRESH_PRUNE / PREFETCH): {}; by the walk's own prune: {}; by card-side propagation (VICTORY_LAND_PROPAGATE, against the copy the card side was given from): {}; UNDER_GATE ranges left alone, asked of the journal: {:.0} looked at, {} STALE (must be 0), {:.0} the asking did not answer for (not looked at)",
        one(&taken[0]),
        one(&taken[1]),
        one(&taken[2]),
        one(&taken[3]),
        per(gate[0]),
        gate[1],
        per(gate[2]),
    );
}

/// What the journal says of a block at the decision a lever made ([`Shadow::decision_at`]).
pub(crate) struct Decision {
    page: usize,
    copied: u64,
    ranged: u64,
    write: u64,
    since: u64,
    bound: u64,
    /// The journal says the copy was stale when the lever decided.
    pub(crate) stale: bool,
}

impl Decision {
    /// For the log: the numbers the rule was made of, and what else the copy is (WARN1).
    fn text(&self, copy: &Shadow) -> String {
        format!(
            "the copy's stamp {}, a range that holds the block taken whole under asking {}, the journal's last write {}, the ledger exists since {}, decided as of asking {}: {}; keeps stores {}, ledger holds {:?}",
            self.copied,
            self.ranged,
            self.write,
            self.since,
            self.bound,
            if self.stale {
                "STALE by the journal"
            } else {
                "current by the journal"
            },
            copy.keeps_stores(),
            copy.ledger.noted(self.page),
        )
    }
}

impl Shadow {
    /// The block at `at` (the first 256 bytes of it, or from `at` on) of this copy is ahead: its card side was given another
    /// copy's bytes on the card, and its CPU side is not title memory's. Title memory is compared with the copy they were given
    /// from (what its card side holds there, as the landing put the same bytes into title memory and into its CPU side), as
    /// [`Shadow::look_skipped`] compares a span a lever left out, under the asking `now`: a block that differs under three
    /// askings in a row with no write of the title's after the asking is STALE (the card side holds bytes that are not title
    /// memory's, and nothing noted it).
    pub(crate) fn look_ahead_blocks(&self, from: usize, to: usize, now: u64) {
        if from >= to {
            return;
        }
        for block in from / PAGE..=(to - 1) / PAGE {
            if self.is_ahead(block) {
                self.look_propagated(from.max(block * PAGE), to, now);
            }
        }
    }

    /// [`Shadow::look_ahead_blocks`] of the block at `at` (and the bytes to `to`): EVERY byte of the block's part of the copy,
    /// not a sample (REVIEW79 S2.3). The bytes the copy was given on the card (`lo..hi` of the block) are title memory's in the
    /// source's CPU side (which the landing gave the same bytes), and the others are title memory's in this copy's own CPU side,
    /// which no propagation touches: a write of the title's that the twin never retook shows in either part.
    pub(crate) fn look_propagated(&self, at: usize, to: usize, now: u64) {
        /// A mark that stands for this many frames with its copy recorded long ago is said (a block that nothing writes
        /// again stays ahead by design, so this is a thing to look at, not a stop).
        const OLD_MARK_FRAMES: u64 = 1800;
        let block = at / PAGE;
        let Some((source, src_block, lo, hi)) = self.ahead_source(block) else {
            return;
        };
        let (b0, start, end) = (block * PAGE, self.start as usize, (self.start + self.len) as usize);
        let (from, upto) = (at.max(b0).max(start), to.min(b0 + PAGE).min(end));
        if from >= upto {
            return;
        }
        if let Some((frame, waiting)) = self.ahead_age(block) {
            let age = crate::frame::current().saturating_sub(frame);
            static OLD: AtomicU64 = AtomicU64::new(0);
            if !waiting && age > OLD_MARK_FRAMES {
                let said = OLD.fetch_add(1, Relaxed) + 1;
                if said <= 16 || said.is_power_of_two() {
                    tracing::warn!(
                        said,
                        copy = self.id,
                        source = source.id,
                        block = format_args!("{block:#x}"),
                        frames = age,
                        "a block of a copy that the landing gave its bytes on the card has stood ahead for many frames with its copy recorded: nothing wrote it again, or the mark was never cleared (a look, not a stop; VICTORY_REFRESH_CHECK=1)"
                    );
                }
            }
        }
        let (s_start, s_end) = (source.start as usize, (source.start + source.len) as usize);
        let mut title = vec![0u8; upto - from];
        if !crate::host::read_into(from as *const u8, &mut title) {
            return;
        }
        let (given_from, given_to) = (b0 + lo, b0 + hi);
        // The first byte that differs (its address, whether it is in the given bytes), the copy's and title memory's bytes there.
        let mut differs: Option<(usize, bool, Vec<u8>, Vec<u8>)> = None;
        let mut here = from;
        while here < upto {
            let (stop, shared) = if here < given_from {
                (given_from.min(upto), false)
            } else if here < given_to {
                (given_to.min(upto), true)
            } else {
                (upto, false)
            };
            let n = stop - here;
            let theirs_at = src_block * PAGE + (here - b0);
            if shared && (theirs_at < s_start || theirs_at + n > s_end) {
                here = stop;
                continue;
            }
            // SAFETY: inside the mapping of the source (checked above) or of this copy (`[from, upto)` is inside it), read only.
            let mine = unsafe {
                if shared {
                    std::slice::from_raw_parts(source.data.add(theirs_at - s_start).cast_const(), n)
                } else {
                    std::slice::from_raw_parts(self.data.add(here - start).cast_const(), n)
                }
            };
            let theirs = &title[here - from..here - from + n];
            if mine != theirs {
                let k = mine.iter().zip(theirs).position(|(a, b)| a != b).unwrap_or(0);
                let head = |x: &[u8]| x[k..(k + 16).min(n)].to_vec();
                differs = Some((here + k, shared, head(mine), head(theirs)));
                break;
            }
            here = stop;
        }
        let lever = Skip::Prop;
        bump(lever, LOOKED);
        let same = differs.is_none();
        if !same {
            bump(lever, DIFFER);
        }
        let (da, shared) = differs.as_ref().map_or((from, false), |d| (d.0, d.1));
        let stale = {
            let mut map = STREAKS.lock().unwrap_or_else(|e| e.into_inner());
            let map = map.get_or_insert_with(Default::default);
            // (Its own keys: the same address may be looked at as a span a lever left out.)
            differing_streak(map, da ^ (1 << 62), same, || Self::written_after(da, now), now)
        };
        if stale && let Some((_, _, mine, theirs)) = differs {
            bump(lever, STALE);
            static SAID: AtomicU64 = AtomicU64::new(0);
            let said = SAID.fetch_add(1, Relaxed) + 1;
            if said <= 64 || said.is_power_of_two() {
                tracing::warn!(
                    said,
                    lever = lever.name(),
                    copy = self.id,
                    source = source.id,
                    copy_start = format_args!("{:#x}", self.start),
                    copy_bytes = self.len,
                    address = format_args!("{da:#x}"),
                    in_the_given_bytes = shared,
                    asking = now,
                    title_head = format_args!("{theirs:02x?}"),
                    copy_head = format_args!("{mine:02x?}"),
                    detail = %self.stale_detail(da),
                    "a block of a copy that the landing gave its bytes on the card is not title memory's, under three askings in a row, with no write of the title's noted after the asking: the propagation was wrong (VICTORY_REFRESH_CHECK=1)"
                );
            }
        }
    }

    /// A span `[from, to)` of this copy that `lever` left out of a front flush, looked at before the asking stands no more: the
    /// first 256 bytes of every 64 KiB block of it, in title memory and in the copy. Counted by the lever; a block that
    /// differs under three askings in a row, with no write of the title's numbered above them, is looked at once more by the
    /// journal's rule as of the decision (`bound`, WARN1): if the journal says the copy was stale then, the lever was wrong
    /// (STALE, a WARN); if it says the copy was current, the lever did what a refresh without it does too (that one takes the
    /// pages the journal says were written after the copy took them, and none here), so the difference is not the lever's
    /// (counted apart, said in an INFO).
    pub(crate) fn look_skipped(&self, from: usize, to: usize, lever: Skip, bound: u64) {
        const SAMPLE: usize = 256;
        let start = self.start as usize;
        let (from, to) = (from.max(start), to.min((self.start + self.len) as usize));
        if from >= to || self.place.is_some() {
            return;
        }
        // (The asking that stands: a copy is title memory as of its number. A span that only the guards' bits cover, as memory of
        // views is, has none: the asking numbers reached so far then; a store through a guarded view opens its guard before it
        // executes, which `written_after` reads, so the look does not need the number there. Counted apart.)
        let now = match crate::watch::asked_with(from, to, false) {
            Some((now, _)) => now,
            None => {
                bump(lever, UNASKED);
                crate::watch::asked_so_far()
            }
        };
        bump(lever, SPANS);
        // (No bytes: the copy must hold every note of the journal up to the decision's asking for each whole block the lever left out.)
        self.behind_in_skipped(from, to, bound, lever.name());
        static SAID: AtomicU64 = AtomicU64::new(0);
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        // (What an earlier look found different with its guard up, a frame ago or more: looked at again.)
        self.confirm_pending();
        while at < to {
            // A rotating sixteenth of the blocks whose guard is up, which the decision's asking says nothing wrote since: compared in
            // every byte (`strict`), the rest sampled as before.
            if self.strict_skipped(at, ((at / PAGE + 1) * PAGE).min(to), bound, lever.name()) {
                at = (at / PAGE + 1) * PAGE;
                continue;
            }
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer, so these bytes are inside the copy's mapping.
                let copy = unsafe {
                    std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n)
                };
                bump(lever, LOOKED);
                let same = copy == &title[..n];
                if !same {
                    bump(lever, DIFFER);
                }
                let stale = {
                    let mut map = STREAKS.lock().unwrap_or_else(|e| e.into_inner());
                    let map = map.get_or_insert_with(Default::default);
                    differing_streak(map, at, same, || Self::written_after(at, now), now)
                };
                if stale {
                    // (Where the 256 bytes first differ and what each side holds there: the heads alone say nothing when the first 16 match.)
                    let first_diff = copy
                        .iter()
                        .zip(&title[..n])
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    let there = first_diff & !7..(first_diff & !7) + 8;
                    let there = there.start..there.end.min(n);
                    let decision = self.decision_at(at, bound, (from, to));
                    let said = SAID.fetch_add(1, Relaxed) + 1;
                    let loud = said <= 64 || said.is_power_of_two();
                    if decision.stale {
                        bump(lever, STALE);
                        if loud {
                            tracing::warn!(
                                said,
                                lever = lever.name(),
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                left_out = format_args!("{from:#x}..{to:#x}"),
                                asking = now,
                                bound,
                                on_the_card = self.card.is_some(),
                                title_head = format_args!("{:02x?}", &title[..n.min(16)]),
                                copy_head = format_args!("{:02x?}", &copy[..n.min(16)]),
                                first_diff,
                                title_there = format_args!("{:02x?}", &title[there.clone()]),
                                copy_there = format_args!("{:02x?}", &copy[there.clone()]),
                                decision = %decision.text(self),
                                detail = %self.stale_detail(at),
                                "a span that a lever of the refresh path left out holds a block that is not title memory, under three askings in a row, and the journal says the copy was stale when the lever decided (a page written after the copy took it, by an asking up to the decision's): the lever was wrong (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    } else {
                        bump(lever, UNBACKED);
                        if loud {
                            tracing::info!(
                                said,
                                lever = lever.name(),
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                left_out = format_args!("{from:#x}..{to:#x}"),
                                asking = now,
                                bound,
                                on_the_card = self.card.is_some(),
                                title_head = format_args!("{:02x?}", &title[..n.min(16)]),
                                copy_head = format_args!("{:02x?}", &copy[..n.min(16)]),
                                first_diff,
                                title_there = format_args!("{:02x?}", &title[there.clone()]),
                                copy_there = format_args!("{:02x?}", &copy[there.clone()]),
                                decision = %decision.text(self),
                                detail = %self.stale_detail(at),
                                "a block of a span that a lever of the refresh path left out differs from title memory under three askings in a row, and the journal says the copy was current when the lever decided: not the lever's (a refresh without it takes the pages the journal says were written, and none here); a write nothing noted, or bytes of the copy that are not title memory's (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// What the journal says of the 64 KiB block at `at` as of the decision made at asking `bound` (WARN1): the copy's stamp for
    /// the page, the asking a whole range that holds it was taken under (`ranged`), the journal's last write of the page and the
    /// asking the ledger exists since. The copy was stale then, by the rule of the walk's own take (`copy_stale`) and of the lane's
    /// audit, if it had never taken the page, or the page was written after the copy took it by an asking up to the
    /// decision's and after the ledger existed. A write numbered above `bound` (found by an asking made after the decision) is
    /// the next submission's, as in `stale_by`.
    ///
    /// `span` is the span the lever left out (PRUNE1). The range a refresh takes whole is the span, whose ends are rarely on a
    /// block's: the refresh's note (`ranged`) vouches for `[from, to)` and for no more, so a block that the span holds only in
    /// part (the first and the last) is current by it for the part the span holds (`Shadow::copy_stale` and the gates of the
    /// prune read `ranged(from, to)` of the span, never of the block). Asking for a range that holds the whole 64 KiB block,
    /// as this did, found none for those two blocks and called them "never taken": the 4 WARNs of PLAN3-CTRL-CHK, all at the
    /// unaligned start of a span whose interior blocks the same rule called current.
    pub(crate) fn decision_at(&self, at: usize, bound: u64, span: (usize, usize)) -> Decision {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let page = at / PAGE;
        let (lo, hi) = (
            (page * PAGE).max(start).max(span.0),
            ((page + 1) * PAGE).min(end).min(span.1),
        );
        let ranged = self.ranged(lo, hi);
        let copied = self
            .copied
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(page.wrapping_sub(start / PAGE))
            .copied()
            .unwrap_or(0);
        let write = crate::watch::journal_written(page);
        let since = self.ledger.since();
        let taken = copied.max(ranged);
        let stale = taken == 0 || (write > taken && write <= bound && write > since);
        Decision {
            page,
            copied,
            ranged,
            write,
            since,
            bound,
            stale,
        }
    }

    /// `VICTORY_REFRESH_CHECK=1`, for [`Shadow::under_quiet`] when it says the range holds nothing to put in: does the journal,
    /// which does not share the ledger's facts, say a page of `[from, to)` (inside the copy) was written, by an asking up to the one
    /// that stands, after the copy took it whole? Then the gate is wrong: counted, said in a WARN, and the caller must not leave
    /// the range alone.
    pub(crate) fn gate_omits(&self, from: usize, to: usize) -> bool {
        let Some((now, _)) = crate::watch::asked_with(from, to, false) else {
            bump_gate(2);
            return false;
        };
        let base = self.start as usize / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let ranged = self.ranged(from, to);
        let since = self.ledger.since();
        // (Only a write numbered at or below the asking that stands counts: a note made since is queued for the ledgers and is the
        // next submission's, as `copy_stale` counts it.)
        let stale: Vec<_> =
            crate::watch::journal_stale_pages(from, to, base, &copied, ranged, since, 64)
                .into_iter()
                .filter(|&(_, written, _)| written <= now)
                .collect();
        bump_gate(0);
        if stale.is_empty() {
            return false;
        }
        bump_gate(1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let said = SAID.fetch_add(1, Relaxed) + 1;
        if said <= 64 || said.is_power_of_two() {
            let report = self.gate_miss_report(
                from,
                to,
                &copied,
                (ranged, since, crate::watch::asked_so_far()),
            );
            tracing::warn!(
                said,
                pages = stale.len(),
                first_page = format_args!("{:#x}", stale[0].0 * PAGE),
                report = %report,
                "UNDER_GATE left alone a range under flights' writes in which the journal says the title wrote {} page(s) after the copy took them: the merge runs as without the gate (VICTORY_REFRESH_CHECK=1)",
                stale.len()
            );
        }
        true
    }
}

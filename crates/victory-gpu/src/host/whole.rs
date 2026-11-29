//! The whole stage A of the entry after the next, by the second thread of stage A (`VICTORY_STAGE_A_WHOLE=1`, with
//! `VICTORY_STAGE_A_FRONT2`, `VICTORY_STAGE_A_LOOKAHEAD` and `VICTORY_ASK_TOKENS=1`; off by default): the window of stage A
//! deeper than two.
//!
//! [`front2`] already asks and refreshes the spans of the entry after the next (E2) beside the steps of the next (E1), and
//! leaves a certificate for the thread that prepares E2 when its turn comes. That thread (`victory-front`) then still does
//! E2's stale-bytes step, its steps, fills and flush, and every span the certificate did not stand for: about 40 ms of a
//! frame of 40 once stage A works, with the lane about 20. Here the second thread does **all** of E2's stage A (the ask, the
//! refreshes, the steps, the number) when its footprint leaves E1's alone, and the thread of stage A is not asked for E2 at
//! all: the lane takes what the second thread did ([`take`]) as it takes what `victory-front` did.
//!
//! ## Why it is the serial order of effects
//!
//! Stage A of a submission reads title memory and writes host copies and title memory (marks for the next take, the places).
//! Two stages, E1's and E2's, run beside each other **only if no access of one meets a write of the other**
//! ([`Foot::conflicts`]; the rule is symmetric, by the grain pages are taken in):
//!
//! | E1 does \ E2 does | read | write | refresh a copy | shaders write (declared) |
//! |---|---|---|---|---|
//! | read | free | no | free (but see the refresh row) | no |
//! | write | no | no | no | no |
//! | refresh a copy | no write meets it; **no** refresh of the same copy and grain | no | no | no |
//! | shaders write | no | no | no | no |
//!
//! What each stage does is *commutative* with the other's when that holds: every byte a stage reads or writes is either its
//! own or read by both, so the bytes, the marks the next take sends, the host copies, and what each step observed are the
//! same whatever the interleaving of the two stages' steps; and what the serial order would have made of E2 after E1 is
//! made of E2 beside E1 (the test `a_pair_that_leaves_each_other_alone_makes_the_serial_state_whatever_the_interleaving`
//! runs a model of memory, host copies and declarations through serial, every random interleaving and real threads, and
//! the same pairs forced when the rule says no, which differ).
//!
//! What is in E1 that is not in its steps, and the answer for each:
//!
//! - **What the lane does for E1 after its stage A** (snapshots, declarations, `card_before`, the send, the flight): it
//!   declares the copies E1's steps declare ([`Access::Gpu`]: the whole span of the copy; `VICTORY_PICKED_WRITES` would declare
//!   copies no step names, so the switch needs it off), takes (sends) the marks of **every** copy, E2's among them, and
//!   registers the flight. E2's marks go up with E1's take: they are bytes E1's lists do not read (no refresh, copy source or
//!   texture of E1 names them: the rule above), queue order puts them behind the flights in the air, and E2's own take
//!   finds fewer of them. The declarations E1 makes name only copies E1's steps name, which E2 leaves alone.
//! - **What flights declare** (`line.written`, `PendingFlight`): K, the submission being sent, is registered before E1 is
//!   offered, so E2 sees it exactly as E1 does ([`Host::front`]'s own checks: it refuses what reads what flights write,
//!   what they leave stale, and a line with nothing in the air); E1's declarations are in the footprint instead.
//! - **The number**: E2 takes `STARTED` by a compare-and-swap from E1's number ([`Ctx::after`]): if anything took one in
//!   between it declines before any step is made. Threads that make a number of their own are held back by `front::HOLD`
//!   until the lane has taken E2 too ([`pending`]).
//! - **The line**: E2 is named by [`crate::queue::prefold_after_next`], which marks it prepared (nothing more is taken into it,
//!   so its lists are the lists it runs) and names it only if it is exactly the submission the lane does next after E1 (what
//!   stands before it on its own queue is a signal or a met wait; the unit test
//!   `the_submission_named_after_the_named_is_the_one_the_lane_does_next` runs random lines over three queues).
//! - **Declining after E1 has the number is free; after E2 has it is not**: every decision is made before E2's number is
//!   taken (the footprint, the flights, the stale bytes, the ask), as in `Host::front`; E2's steps cannot be given back, and
//!   the lane takes them whatever the switch says by then ([`take`] looks at what there is; a mismatch of lists stops the
//!   process, as `front::take` does).
//!
//! ## What the lane does differently
//!
//! `front::offer` for E2 finds it done ([`named`]) and does not wake `victory-front`; at E2's turn `front::take` finds it
//! here when `victory-front` has nothing ([`take`]). The lane joins the second thread at the top of E1's submission as it
//! does for the certificate, **except** once the thread has taken E2's number ([`committed`]): from there it does nothing but
//! E2's steps, whose footprint leaves E1's alone, so the lane takes E1 (the marks of every copy, E2's among them, go up with
//! it: a mark is made after its bytes are in, so a take that meets a range being written sends bytes that are sent again
//! with E2's own take) without waiting, and waits for the thread at E2's own turn ([`beside_other`]). Without that wait the
//! two threads' stages would not overlap with the lane's: the lane would take E1 only when both were done.
//!
//! Tests: footprints (`foot_*`), the model of effects (random pairs, interleavings, real threads, forced conflicts), the
//! names the line gives (`behind.rs`), and the stress test with the switch flipped under load.

use super::*;

/// The grain a copy's pages are taken, noted and refreshed in: footprints are by whole grains.
const GRAIN: usize = crate::watch::PAGE;

/// Whether the second thread does the whole of the entry after the next (`VICTORY_STAGE_A_WHOLE=1`).
///
/// (May change while the title runs, `VICTORY_AB`: `front::offer` names the entry for it once per submission, and what the
/// second thread did is taken whatever the switch says by then.)
pub(super) fn on() -> bool {
    crate::ab::live_flag!("VICTORY_STAGE_A_WHOLE")
        && front2::on()
        && crate::queue::lookahead()
        && ask_tokens()
        && !crate::picked::on()
}

/// Whether a submission that declares what shaders write (or places on a copy) may be done whole: on unless
/// `VICTORY_STAGE_A_WHOLE_GPU=0` (STAGE10; it was off by default and refused every such entry, which is most of the title's
/// lists, so the window did nothing).
///
/// Why it is safe (the argument is in `tasks\stage10.md` section 1): what a declaration does is bookkeeping on the host copy it
/// names (`Shadow::writing`: the range joins the copy's pending ranges, the flights count it for the submission's own number, the
/// bytes no declared range holds yet are noted for a snapshot), and what a declared range may meet is decided by the footprint:
/// no step of another entry that has its number reads, writes or places on the range ([`Foot::conflicts`]), and what flights
/// in the air write is looked at by `Host::front_with` as for any entry. Entries whose declared ranges only overlap each other
/// declare in the order of the line ([`Ctx::declare_after`]).
fn gpu_ok() -> bool {
    gpu_allowed()
}

/// [`gpu_ok`], for the frame line.
pub(super) fn gpu_allowed() -> bool {
    crate::ab::live_value!("VICTORY_STAGE_A_WHOLE_GPU", bool, crate::ab::unless_zero)
}

/// Whether a declared write is the range it declares in the footprint, not the whole host copy it is in
/// (`VICTORY_STAGE_A_GPU_RANGES`, on unless `=0`): two lists that write different ranges of the title's big buffer are then not
/// refused for each other.
fn gpu_ranges() -> bool {
    gpu_ranges_on()
}

/// [`gpu_ranges`], for the frame line.
pub(super) fn gpu_ranges_on() -> bool {
    crate::ab::live_value!("VICTORY_STAGE_A_GPU_RANGES", bool, crate::ab::unless_zero)
}

/// One thing a step does, for [`Foot`]; title memory by address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Access {
    /// Title memory read (`[from, to)`): a copy's source, the memory of a fill, a texture or a movie plane.
    Read(usize, usize),
    /// Title memory written (a copy's destination, a place).
    Write(usize, usize),
    /// A host copy (by address) brought up to date from title memory: `[from, to)` is read, the copy's bytes there written.
    Refresh(usize, usize, usize),
    /// What shaders write, or a copy a list places on: the whole span `[from, to)` of the host copy.
    Gpu(usize, usize),
    /// A range `[from, to)` a list declares shaders write (`Step::GpuWrite`): bookkeeping on the copy it is in. Two entries may
    /// declare ranges that overlap (in the order of the line); nothing else may touch a declared range.
    Decl(usize, usize),
    /// Title memory the lane writes once the list has run (a read back, an occlusion result, a value written when done): a step
    /// of an entry after that reads it must see what the card gave, which is not there when the steps are done ahead.
    Late(usize, usize),
    /// A step that may do anything (`Step::Run`, a host step).
    Unknown,
}

/// What a submission's steps do to title memory and host copies, by grain; the thing two stages must not share.
#[derive(Default, Debug, Clone, PartialEq)]
pub(super) struct Foot {
    /// Title memory read, sorted and joined (the ranges refreshed are here too).
    reads: Vec<(usize, usize)>,
    /// Title memory written, sorted and joined.
    writes: Vec<(usize, usize)>,
    /// The spans of the copies shaders write or a list places on, sorted and joined.
    gpu: Vec<(usize, usize)>,
    /// The ranges the list's declarations say shaders write, sorted and joined (STAGE10: the range, not the copy).
    decl: Vec<(usize, usize)>,
    /// Title memory written once the lists have run (`backs`, `writes` of the list), sorted and joined (REVIEW10).
    late: Vec<(usize, usize)>,
    /// `gpu`, `decl` and `late` together, sorted and joined: what is left to the card, whichever way it was said.
    shaded: Vec<(usize, usize)>,
    /// (copy, from, to): the ranges of host copies refreshed, sorted and joined.
    refreshed: Vec<(usize, usize, usize)>,
    /// A step that may do anything.
    unknown: bool,
    /// What the steps read and write of title memory, as they name it (not widened), while the footprint is made.
    raw_reads: Vec<(usize, usize)>,
    raw_writes: Vec<(usize, usize)>,
    /// What the steps read and write of title memory, as they name it (sorted and joined, not widened): what says whether a
    /// conflict by grain is about the same bytes ([`Foot::real_overlap`]).
    exact_reads: Vec<(usize, usize)>,
    exact_writes: Vec<(usize, usize)>,
    /// A step reads bytes that a step of the same submission writes, so that doing the steps again over what the title wrote
    /// meanwhile is not what doing them once makes ([`Foot::redoable`]).
    selfdep: bool,
}

/// `[from, to)` widened to whole grains.
fn widen(from: usize, to: usize) -> (usize, usize) {
    (
        from - from % GRAIN,
        to.div_ceil(GRAIN).saturating_mul(GRAIN),
    )
}

/// Whether two lists of ranges, each sorted and joined, have a byte in common.
fn overlaps(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].1 <= b[j].0 {
            i += 1;
        } else if b[j].1 <= a[i].0 {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

/// The first range two lists of ranges, each sorted and joined, have in common.
fn first_common(a: &[(usize, usize)], b: &[(usize, usize)]) -> Option<(usize, usize)> {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].1 <= b[j].0 {
            i += 1;
        } else if b[j].1 <= a[i].0 {
            j += 1;
        } else {
            return Some((a[i].0.max(b[j].0), a[i].1.min(b[j].1)));
        }
    }
    None
}

/// The same for ranges of host copies, by copy.
fn overlaps_by_copy(a: &[(usize, usize, usize)], b: &[(usize, usize, usize)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if (a[i].0, a[i].2) <= (b[j].0, b[j].1) {
            i += 1;
        } else if (b[j].0, b[j].2) <= (a[i].0, a[i].1) {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

impl Foot {
    pub(super) fn push(&mut self, access: Access) {
        match access {
            Access::Read(from, to) if from < to => {
                self.reads.push(widen(from, to));
                self.raw_reads.push((from, to));
            }
            Access::Write(from, to) if from < to => {
                self.writes.push(widen(from, to));
                self.raw_writes.push((from, to));
            }
            Access::Refresh(copy, from, to) if from < to => {
                self.raw_reads.push((from, to));
                let (from, to) = widen(from, to);
                self.reads.push((from, to));
                self.refreshed.push((copy, from, to));
            }
            Access::Gpu(from, to) if from < to => self.gpu.push(widen(from, to)),
            Access::Decl(from, to) if from < to => self.decl.push(widen(from, to)),
            Access::Late(from, to) if from < to => self.late.push(widen(from, to)),
            Access::Unknown => self.unknown = true,
            _ => {}
        }
    }

    /// Sorted and joined: what [`Foot::conflicts`] needs.
    pub(super) fn finish(mut self) -> Foot {
        for ranges in [&mut self.reads, &mut self.writes, &mut self.gpu, &mut self.decl, &mut self.late] {
            let more = std::mem::take(ranges);
            join_ranges(ranges, more);
        }
        let mut shaded = self.gpu.clone();
        shaded.extend_from_slice(&self.decl);
        shaded.extend_from_slice(&self.late);
        self.shaded = Vec::new();
        join_ranges(&mut self.shaded, shaded);
        self.refreshed.sort_unstable();
        let mut joined: Vec<(usize, usize, usize)> = Vec::with_capacity(self.refreshed.len());
        for (copy, from, to) in std::mem::take(&mut self.refreshed) {
            match joined.last_mut() {
                Some(last) if last.0 == copy && from <= last.2 => last.2 = last.2.max(to),
                _ => joined.push((copy, from, to)),
            }
        }
        self.refreshed = joined;
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        join_ranges(&mut reads, std::mem::take(&mut self.raw_reads));
        join_ranges(&mut writes, std::mem::take(&mut self.raw_writes));
        self.selfdep = overlaps(&reads, &writes);
        self.exact_reads = reads;
        self.exact_writes = writes;
        self
    }

    /// Every footprint of `all` in one (what a submission prepared beside several must leave alone).
    pub(super) fn union_of<'a>(all: impl IntoIterator<Item = &'a Foot>) -> Foot {
        let mut out = Foot::default();
        for foot in all {
            out.reads.extend_from_slice(&foot.reads);
            out.writes.extend_from_slice(&foot.writes);
            out.gpu.extend_from_slice(&foot.gpu);
            out.decl.extend_from_slice(&foot.decl);
            out.late.extend_from_slice(&foot.late);
            out.refreshed.extend_from_slice(&foot.refreshed);
            out.raw_reads.extend_from_slice(&foot.exact_reads);
            out.raw_writes.extend_from_slice(&foot.exact_writes);
            out.unknown |= foot.unknown;
        }
        out.finish()
    }

    /// Whether title memory `[at, at + len)` (widened to the grain) is read or written by these steps: what a late write into
    /// title memory makes stale.
    pub(super) fn touches(&self, at: usize, len: usize) -> bool {
        let (from, to) = widen(at, at.saturating_add(len.max(1)));
        let one = [(from, to)];
        // (A declared range is not here: a write into it that the steps did not read cannot change what they did, and the card's
        // result is merged over what the title holds then, as it is when the title writes while a flight runs.)
        overlaps(&self.reads, &one) || overlaps(&self.writes, &one) || overlaps(&self.gpu, &one)
    }

    /// Whether doing the steps again, over title memory some bytes of which changed since, makes what doing them once over the
    /// changed memory would: no step reads what a step writes, nothing is left to shaders, no step may do anything.
    pub(super) fn redoable(&self) -> bool {
        !self.selfdep && self.gpu.is_empty() && self.decl.is_empty() && !self.unknown
    }

    /// What `accesses` do.
    #[cfg(test)]
    pub(super) fn from_accesses(accesses: impl IntoIterator<Item = Access>) -> Foot {
        let mut foot = Foot::default();
        for access in accesses {
            foot.push(access);
        }
        foot.finish()
    }

    /// What one step does.
    pub(super) fn note(&mut self, step: &Step) {
        match step {
            Step::Refresh(shadow, at, len) => self.push(Access::Refresh(
                std::sync::Arc::as_ptr(shadow) as usize,
                *at,
                *at + *len,
            )),
            Step::GpuWrite(shadow, address, len) => {
                if gpu_ranges() {
                    // The range the declaration names: what it does to the copy is bookkeeping of that range (`Shadow::writing`).
                    self.push(Access::Decl(*address, address.saturating_add(*len)));
                } else {
                    let (start, len) = shadow.span();
                    self.push(Access::Gpu(start as usize, (start + len) as usize));
                }
            }
            Step::Placed(p) => {
                let (start, len) = p.shadow.span();
                self.push(Access::Gpu(start as usize, (start + len) as usize));
                // (As `front2::Held`: both ends are written; the copy is done on the card, the bytes put after the take.)
                self.push(Access::Write(p.dst, p.dst + p.len));
                self.push(Access::Write(p.src, p.src + p.len));
            }
            &Step::Copy(dst, src, len) => {
                self.push(Access::Write(dst, dst + len));
                self.push(Access::Read(src, src + len));
            }
            // (A fill writes the list's own upload memory.)
            &Step::Fill(_, src, len, _) => self.push(Access::Read(src, src + len)),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                self.push(Access::Read(at, at.saturating_add(len)));
            }
            &Step::Plane((at, len), _) => self.push(Access::Read(at, at.saturating_add(len))),
            Step::Run(_) => self.push(Access::Unknown),
            Step::Host(_, (from, to), kind) => match kind.class() {
                // (Notes for later with the entry's number, flags of its own, and what it reads of title memory.)
                relax::Class::Bookkeeping | relax::Class::ReadsTitle => self.push(Access::Read(*from, *to)),
                // (The call on the host queue is made by the lane at its take, `ordered`: nothing of it is done beside others.)
                relax::Class::Unproven(_) if kind.at_take() && ordered::on() => {}
                relax::Class::Unproven(_) => self.push(Access::Unknown),
            },
        }
    }

    /// What `steps` do.
    #[cfg(test)]
    pub(super) fn of_steps<'a>(steps: impl IntoIterator<Item = &'a Step>) -> Foot {
        let mut foot = Foot::default();
        for step in steps {
            foot.note(step);
        }
        foot.finish()
    }

    /// What the lists of a submission do (their steps, and the title memory their read backs of textures are copied into).
    pub(super) fn of(lists: &[&HostList]) -> Foot {
        let mut foot = Foot::default();
        for list in lists {
            let deferred = list.deferred();
            for step in &deferred.copies {
                foot.note(step);
            }
            // (What the lane writes into title memory once the list has run: read backs and occlusion results, values written when
            // done. A flight registered for the line says them (`plan::pending_writers`); an entry numbered ahead is not one yet.)
            for &(_, at, [row, rows, pitch]) in &deferred.backs {
                foot.push(Access::Late(at, at + rows.saturating_sub(1) * pitch + row));
            }
            for &(at, _, bytes) in &deferred.writes {
                foot.push(Access::Late(at, at + bytes));
            }
            for back in &deferred.texture_backs {
                let (from, to) = back.range();
                foot.push(Access::Gpu(from, to));
            }
        }
        foot.finish()
    }

    /// Whether shaders write something of it (a declaration, a place, a read back).
    pub(super) fn declares(&self) -> bool {
        !self.gpu.is_empty() || !self.decl.is_empty()
    }

    /// Whether a range this footprint declares written by shaders meets one `later` declares: not a conflict, but the two
    /// entries must declare in the order of the line ([`Ctx::declare_after`]).
    pub(super) fn order_overlap(&self, later: &Foot) -> bool {
        overlaps(&self.decl, &later.decl)
    }

    /// For a conflict on title bytes (`why`, from [`Foot::conflicts`], this footprint being the earlier): whether the bytes the two
    /// entries name overlap (a real data flow between them), or only the grains the footprints are widened to (nothing the
    /// entries share), with where, for the log. None for the conflicts that are not about title bytes.
    pub(super) fn real_overlap(&self, later: &Foot, why: &str) -> Option<(bool, String)> {
        let (a, b) = (self, later);
        let (grain, exact) = match why {
            "both write title memory in a grain" => ((a.writes.as_slice(), b.writes.as_slice()), (a.exact_writes.as_slice(), b.exact_writes.as_slice())),
            "it reads what the one before writes" => ((a.writes.as_slice(), b.reads.as_slice()), (a.exact_writes.as_slice(), b.exact_reads.as_slice())),
            "it writes what the one before reads" => ((b.writes.as_slice(), a.reads.as_slice()), (b.exact_writes.as_slice(), a.exact_reads.as_slice())),
            _ => return None,
        };
        let real = overlaps(exact.0, exact.1);
        // The first grain they share, and the exact ranges of each inside it.
        let (lo, hi) = first_common(grain.0, grain.1)?;
        let inside = |ranges: &[(usize, usize)]| -> Vec<(usize, usize)> { ranges.iter().copied().filter(|r| r.0 < hi && lo < r.1).take(3).collect() };
        Some((real, format!("{why}: the grains share {lo:#x}..{hi:#x}; the earlier names {:#x?}, the later {:#x?} there", inside(exact.0), inside(exact.1))))
    }

    /// Why a submission with this footprint and the one after it with `later` cannot be prepared at the same time, if so: an
    /// access of one meets a write of the other, a copy they both refresh in the same grain, or a step of either may do
    /// anything.
    pub(super) fn conflicts(&self, later: &Foot) -> Option<&'static str> {
        if self.unknown || later.unknown {
            return Some("a step of ours may touch anything");
        }
        let (a, b) = (self, later);
        if overlaps(&a.writes, &b.writes) {
            return Some("both write title memory in a grain");
        }
        if overlaps(&a.writes, &b.reads) {
            return Some("it reads what the one before writes");
        }
        if overlaps(&b.writes, &a.reads) {
            return Some("it writes what the one before reads");
        }
        if overlaps(&a.shaded, &b.reads) || overlaps(&a.shaded, &b.writes) {
            return Some("it reads or writes what the shaders of an entry before it write");
        }
        if overlaps(&a.gpu, &b.shaded) || overlaps(&a.decl, &b.gpu) {
            return Some("it touches what the one before leaves to shaders");
        }
        if overlaps(&b.shaded, &a.reads) || overlaps(&b.shaded, &a.writes) {
            return Some("its shaders write what the entry before it reads or writes");
        }
        if overlaps_by_copy(&a.refreshed, &b.refreshed) {
            return Some("both refresh a copy in the same grain");
        }
        None
    }
}

/// What the second thread is given for the entry it does whole: what the submission before it does, and the number that
/// submission took.
pub(super) struct Ctx {
    pub(super) before: Foot,
    pub(super) after: u64,
    /// The entry is one of the window's (`VICTORY_STAGE_A_DEPTH`, [`window`]): its number and footprint are told to it.
    pub(super) window: bool,
    /// The entries that have their number and whose stage A is not over, with what each does (the window only: it knows when
    /// an entry's stage A is over, [`window::wait_staged`]).
    pub(super) running: Vec<(u64, Foot)>,
}

impl Ctx {
    /// Why the entry with footprint `foot` is not done whole beside the submission before, if so.
    pub(super) fn refuse(&self, foot: &Foot) -> Option<&'static str> {
        self.refuse_with(foot, gpu_ok())
    }

    /// [`Ctx::refuse`] with the switch for declarations said.
    pub(super) fn refuse_with(&self, foot: &Foot, gpu_ok: bool) -> Option<&'static str> {
        if foot.declares() && !gpu_ok {
            return Some("it declares what shaders write (VICTORY_STAGE_A_WHOLE_GPU=0)");
        }
        if let Some(why) = self.before.conflicts(foot) {
            if self.window && let Some((real, text)) = self.before.real_overlap(foot, why) {
                window::conflict_seen(real, &text);
            }
            return Some(why);
        }
        // Declared ranges that overlap are bookkeeping of one copy done in the order of the line: where nobody can say that an
        // entry before this one has finished declaring (not the window), they are a conflict.
        if !self.window && self.before.order_overlap(foot) {
            return Some("its declared shader writes overlap the one before's and nothing orders the two declarations");
        }
        None
    }

    /// The entries before this one, whose stage A is not over, that declare a range this entry declares too: it declares after
    /// they are done ([`window::wait_staged`]), as the serial lane would.
    pub(super) fn declare_after(&self, foot: &Foot) -> Vec<u64> {
        if !self.window || foot.decl.is_empty() {
            return Vec::new();
        }
        self.running.iter().filter(|(_, other)| other.order_overlap(foot)).map(|(entry, _)| *entry).collect()
    }
}

/// The lists (addresses) of the entry the second thread has taken the number of and is doing the steps of: from there its
/// footprint is the only thing it needs of the others, so the lane may go on with the submission before it ([`beside_other`]).
static COMMITTED: Mutex<Option<(u64, Vec<usize>, Vec<usize>)>> = Mutex::new(None);

/// The second thread took the number of `entry` (its lists and parts): nothing of it is given back any more.
pub(super) fn committed(entry: u64, lists: &[usize], parts: &[usize]) {
    *COMMITTED.lock().unwrap_or_else(|e| e.into_inner()) =
        Some((entry, lists.to_vec(), parts.to_vec()));
}

/// The second thread is done with the entry it was doing (its result is in [`store`], or it was given back).
pub(super) fn finished() {
    *COMMITTED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Whether the second thread is doing the steps of an entry other than the one whose lists are `lists` (the lane is at the
/// submission before it): the lane need not wait for it, as the footprints of the two leave each other alone.
pub(super) fn beside_other(lists: &[usize]) -> bool {
    COMMITTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|committed| committed.1 != lists)
}

/// What the second thread did for an entry, until the lane takes it.
struct Ready {
    entry: u64,
    front: front::Front,
}

static READY: Mutex<Option<Ready>> = Mutex::new(None);

/// The second thread did the whole of `entry`.
pub(super) fn store(entry: u64, front: front::Front) {
    *READY.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ready { entry, front });
}

/// Whether an entry has its number from the second thread and the lane has not taken it (it is being done, or was done whole
/// and waits): threads that make a number of their own stay held back until it is, or their number would be ahead of the
/// entry's and their lists sent before it.
pub(super) fn pending() -> bool {
    COMMITTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
        || READY.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// For `front::offer`, which names `entry` (its lists and parts) as the submission to prepare next: whether it was done whole.
/// One that was done for another submission cannot be undone: the process stops, as `front::take` does for lists it did not
/// prepare.
pub(super) fn named(entry: u64, lists: &[usize], parts: &[usize]) -> bool {
    // Being done by the second thread, which has its number (the lane did not wait for it at the submission before): it is
    // this entry, or the process stops.
    if let Some((number, done_lists, done_parts)) =
        COMMITTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
    {
        if *number != entry || !front::same_lists(done_lists, done_parts, lists, parts) {
            // (Not this entry: the lane's order is not the one named. Nothing is named for `victory-front` and the lane takes
            // what was done for the lists it was done for when they come, `front::take`.)
            STATS[GAVE_BACK].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        STATS[NAMED].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    let ready = READY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ready) = ready.as_ref() else {
        return false;
    };
    if ready.entry != entry
        || !front::same_lists(ready.front.lists(), ready.front.parts(), lists, parts)
    {
        // (Kept for its own turn, `take`.)
        return false;
    }
    STATS[NAMED].fetch_add(1, Ordering::Relaxed);
    true
}

/// At the top of a submission sent ahead, after the joins: what the second thread did for these lists, if it did.
pub(super) fn take(lists: &[usize], parts: &[usize]) -> Option<front::Front> {
    let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
    if ready
        .as_ref()
        .is_some_and(|r| front::same_lists(r.front.lists(), r.front.parts(), lists, parts))
    {
        STATS[TAKEN].fetch_add(1, Ordering::Relaxed);
        return ready.take().map(|r| r.front);
    }
    None
}

/// Since the last frame-rate line: entries offered to the second thread to do whole, those done, those it gave back, those named
/// for `victory-front` that were done already, those the lane took, the microseconds the thread worked, and why it gave back.
static STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
const OFFERED: usize = 0;
const DONE: usize = 1;
const GAVE_BACK: usize = 2;
const NAMED: usize = 3;
const TAKEN: usize = 4;
const WORKED: usize = 5;
static WHY: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// The second thread was asked to do an entry whole.
pub(super) fn offered() {
    STATS[OFFERED].fetch_add(1, Ordering::Relaxed);
}

/// It did.
pub(super) fn done(took: std::time::Duration) {
    STATS[DONE].fetch_add(1, Ordering::Relaxed);
    STATS[WORKED].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
}

/// It gave the entry back before any step was made, for `why` (what is left is as `front2` did it: a certificate).
pub(super) fn gave_back(why: &str, took: std::time::Duration) {
    STATS[GAVE_BACK].fetch_add(1, Ordering::Relaxed);
    STATS[WORKED].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    let mut all = WHY.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|w| w.0 == why) {
        Some(w) => w.1 += 1,
        None => all.push((why.to_string(), 1)),
    }
}

/// For the frame-rate line.
pub(super) fn frame_line(frames: f64) {
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64)
        .collect();
    let why = std::mem::take(&mut *WHY.lock().unwrap_or_else(|e| e.into_inner()));
    if s.iter().all(|&n| n == 0.0) && why.is_empty() {
        return;
    }
    let mut why: Vec<String> = why
        .into_iter()
        .map(|(why, n)| format!("{:.2} {why}", n as f64 / frames))
        .collect();
    why.sort();
    tracing::info!(
        "stage A of the entry after the next, whole, by the second thread (VICTORY_STAGE_A_WHOLE), per frame: {:.2} offered, {:.2} done (the thread worked {:.1} ms), {:.2} given back ({}); {:.2} named for the thread of stage A that were done already, {:.2} taken by the lane",
        s[OFFERED] / frames,
        s[DONE] / frames,
        s[WORKED] / 1000.0 / frames,
        s[GAVE_BACK] / frames,
        why.join("; "),
        s[NAMED] / frames,
        s[TAKEN] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::Shadow;
    use std::sync::Arc;

    /// A small deterministic generator (a failure is reproduced from its seed).
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    const G: usize = GRAIN;
    /// Cells of the model's title memory (one grain each), and copies of CELLS_PER_COPY cells each.
    const CELLS: usize = 64;
    const COPIES: usize = 8;
    const CELLS_PER_COPY: usize = CELLS / COPIES;
    const BASE: usize = 0x4000_0000;

    fn cell(i: usize) -> usize {
        BASE + i * G
    }

    /// The model's host copies as real shadows (their spans are what a footprint reads).
    fn copies() -> Vec<Arc<Shadow>> {
        (0..COPIES)
            .map(|c| {
                let len = CELLS_PER_COPY * G;
                let data: &'static mut [u8] = Box::leak(vec![0u8; len].into_boxed_slice());
                Shadow::unbacked(
                    cell(c * CELLS_PER_COPY) as u64,
                    data.as_mut_ptr(),
                    len as u64,
                    true,
                )
            })
            .collect()
    }

    /// One step of the model, by cells.
    #[derive(Clone, Copy, Debug)]
    enum Op {
        /// Title memory cell `dst` = cell `src` + 1 (a title buffer copy).
        Copy { dst: usize, src: usize },
        /// Host copy `copy` cell `at` = title memory cell `at`, unless a declaration holds it (a refresh).
        Refresh { copy: usize, at: usize },
        /// What the step observes of cell `src` (a fill, a texture).
        Fill { src: usize },
        /// Shaders write copy `copy` (declared at the lane's turn: refreshes leave its cells alone from then on).
        Declare { copy: usize },
    }

    impl Op {
        fn access(self) -> Vec<Access> {
            match self {
                Op::Copy { dst, src } => vec![
                    Access::Write(cell(dst), cell(dst) + G),
                    Access::Read(cell(src), cell(src) + G),
                ],
                Op::Refresh { copy, at } => vec![Access::Refresh(copy, cell(at), cell(at) + G)],
                Op::Fill { src } => vec![Access::Read(cell(src), cell(src) + G)],
                // (The whole copy is the range the model declares: what the model's lane does for it is copy-wide.)
                Op::Declare { copy } => vec![Access::Decl(
                    cell(copy * CELLS_PER_COPY),
                    cell((copy + 1) * CELLS_PER_COPY),
                )],
            }
        }

        /// The same as a real step.
        fn step(self, copies: &[Arc<Shadow>]) -> Step {
            match self {
                Op::Copy { dst, src } => Step::Copy(cell(dst), cell(src), G),
                Op::Refresh { copy, at } => Step::Refresh(copies[copy].clone(), cell(at), G),
                Op::Fill { src } => Step::Fill(0, cell(src), G, None),
                Op::Declare { copy } => {
                    Step::GpuWrite(copies[copy].clone(), cell(copy * CELLS_PER_COPY), CELLS_PER_COPY * G)
                }
            }
        }
    }

    /// The whole state the stages touch: title memory, the host copies, what the steps observed, and the declarations the lane
    /// made.
    #[derive(Default, Clone, PartialEq, Debug)]
    struct World {
        memory: Vec<u64>,
        host: Vec<u64>,
        seen: Vec<Vec<u64>>,
        declared: Vec<bool>,
    }

    impl World {
        fn new(rng: &mut Rng, submissions: usize) -> World {
            World {
                memory: (0..CELLS).map(|_| rng.below(1000)).collect(),
                host: vec![0; CELLS],
                seen: vec![Vec::new(); submissions],
                declared: vec![false; COPIES],
            }
        }

        /// One step of submission `n`'s stage A.
        fn stage(&mut self, n: usize, op: Op) {
            match op {
                Op::Copy { dst, src } => self.memory[dst] = self.memory[src] + 1,
                Op::Refresh { copy, at } => {
                    if !self.declared[copy] {
                        self.host[at] = self.memory[at];
                    }
                }
                Op::Fill { src } => self.seen[n].push(self.memory[src]),
                // (The declaration is made by the lane, after the stage.)
                Op::Declare { .. } => {}
            }
        }

        /// The lane's turn for submission `n`: its declarations.
        fn lane(&mut self, ops: &[Op]) {
            for op in ops {
                if let Op::Declare { copy } = *op {
                    self.declared[copy] = true;
                }
            }
        }
    }

    fn random_ops(rng: &mut Rng, copies_in_play: usize) -> Vec<Op> {
        (0..1 + rng.below(6))
            .map(|_| {
                let pick = |rng: &mut Rng| rng.below(CELLS as u64) as usize;
                match rng.below(4) {
                    0 => Op::Copy {
                        dst: pick(rng),
                        src: pick(rng),
                    },
                    1 => {
                        let at = pick(rng);
                        Op::Refresh {
                            copy: at / CELLS_PER_COPY,
                            at,
                        }
                    }
                    2 => Op::Fill { src: pick(rng) },
                    _ => Op::Declare {
                        copy: rng.below(copies_in_play as u64) as usize,
                    },
                }
            })
            .collect()
    }

    /// The footprint through the real steps is the footprint through the accesses.
    #[test]
    fn foot_of_real_steps_is_foot_of_the_accesses() {
        let copies = copies();
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for _ in 0..300 {
            let ops = random_ops(&mut rng, COPIES);
            let steps: Vec<Step> = ops.iter().map(|op| op.step(&copies)).collect();
            let by_steps = Foot::of_steps(steps.iter());
            // (The step of a refresh names its copy by address: the model's copy number stands for it.)
            let by_access = Foot::from_accesses(ops.iter().flat_map(|op| {
                op.access().into_iter().map(|a| match a {
                    Access::Refresh(copy, from, to) => {
                        Access::Refresh(Arc::as_ptr(&copies[copy]) as usize, from, to)
                    }
                    other => other,
                })
            }));
            assert_eq!(by_steps, by_access, "{ops:?}");
        }
    }

    /// Each access of one stage that meets a write of the other is a conflict, in either order, at the grain; what does not
    /// meet is free; a step that may do anything conflicts with everything.
    #[test]
    fn foot_conflicts_are_the_symmetric_rule_by_grain() {
        let f = |accesses: &[Access]| Foot::from_accesses(accesses.iter().copied());
        let (a, b) = (3 * G, 4 * G);
        // Reads beside reads are free, even of the same bytes.
        assert_eq!(
            f(&[Access::Read(a, a + 8)]).conflicts(&f(&[Access::Read(a, a + 8)])),
            None
        );
        // A write meets a read, a write or a shader's write of the same grain, whichever stage has which, and not the next grain.
        let w = f(&[Access::Write(a + 100, a + 108)]);
        for other in [
            Access::Read(a + 5000, a + 5001),
            Access::Write(a + 9, a + 10),
            Access::Gpu(a, a + G),
        ] {
            let o = f(&[other]);
            assert!(
                w.conflicts(&o).is_some() && o.conflicts(&w).is_some(),
                "{other:?}"
            );
        }
        assert_eq!(w.conflicts(&f(&[Access::Read(b, b + 1)])), None);
        assert_eq!(f(&[Access::Read(b, b + 1)]).conflicts(&w), None);
        // A shader's write meets reads and writes of the span, not what is beside it.
        let g = f(&[Access::Gpu(2 * G, 5 * G)]);
        assert!(
            g.conflicts(&f(&[Access::Read(4 * G + 1, 4 * G + 2)]))
                .is_some()
        );
        assert!(
            f(&[Access::Read(4 * G + 1, 4 * G + 2)])
                .conflicts(&g)
                .is_some()
        );
        assert_eq!(g.conflicts(&f(&[Access::Read(5 * G, 5 * G + 1)])), None);
        // A refresh is a read of title memory and a write of the copy: against a write it is a conflict, against a refresh of
        // another copy or another grain it is not, and against a refresh of the same copy and grain it is.
        let r = f(&[Access::Refresh(7, 10 * G, 11 * G)]);
        assert!(
            r.conflicts(&f(&[Access::Write(10 * G + 8, 10 * G + 16)]))
                .is_some()
        );
        assert!(
            r.conflicts(&f(&[Access::Refresh(7, 10 * G + 1, 10 * G + 2)]))
                .is_some()
        );
        assert_eq!(
            r.conflicts(&f(&[Access::Refresh(8, 10 * G, 11 * G)])),
            None,
            "another copy, the same title memory read"
        );
        assert_eq!(
            r.conflicts(&f(&[Access::Refresh(7, 11 * G, 12 * G)])),
            None,
            "the next grain"
        );
        // Anything may be anywhere.
        assert!(f(&[Access::Unknown]).conflicts(&f(&[])).is_some());
        assert!(f(&[]).conflicts(&f(&[Access::Unknown])).is_some());
        // The empty footprint conflicts with nothing.
        assert_eq!(f(&[]).conflicts(&f(&[Access::Write(0, 100)])), None);
        // Joined and widened: two writes that touch are one.
        // (By grain: the exact bytes the two name are not the same, and are kept apart.)
        assert_eq!(
            f(&[Access::Write(0, 1), Access::Write(G, G + 1)]).writes,
            f(&[Access::Write(0, 2 * G)]).writes
        );
    }

    /// Runs `first` and `second` (the stage A of two submissions) beside each other on a world, the order of their steps given
    /// by `rng`: each step of one is made whole before the next of either, as two threads that take turns would.
    fn interleaved(world: &mut World, rng: &mut Rng, first: &[Op], second: &[Op]) {
        let (mut i, mut j) = (0, 0);
        while i < first.len() || j < second.len() {
            if j >= second.len() || (i < first.len() && rng.below(2) == 0) {
                world.stage(0, first[i]);
                i += 1;
            } else {
                world.stage(1, second[j]);
                j += 1;
            }
        }
    }

    /// The model: random pairs of submissions with random footprints. Those whose footprints leave each other alone are
    /// done beside each other, in every random interleaving of their steps, and what is left (title memory, host copies, what
    /// each step saw, the declarations after the lane's turns) is what the serial order leaves. The pairs the rule refuses
    /// are done beside each other too, to show that the model sees what the rule is for: some of them differ.
    #[test]
    fn a_pair_that_leaves_each_other_alone_makes_the_serial_state_whatever_the_interleaving() {
        let (mut free, mut refused, mut refused_that_differ) = (0, 0, 0);
        for seed in 1..=4000u64 {
            let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
            let (a, b) = (random_ops(&mut rng, COPIES), random_ops(&mut rng, COPIES));
            let (fa, fb) = (
                Foot::from_accesses(a.iter().flat_map(|o| o.access())),
                Foot::from_accesses(b.iter().flat_map(|o| o.access())),
            );
            let world = World::new(&mut rng, 2);
            // The serial order: A's stage, A's lane turn, B's stage, B's lane turn.
            let mut serial = world.clone();
            a.iter().for_each(|&op| serial.stage(0, op));
            serial.lane(&a);
            b.iter().for_each(|&op| serial.stage(1, op));
            serial.lane(&b);
            // Beside each other: both stages, then the lane's turns (A's declarations come before B's stage in the serial
            // order and after it here: that is the difference the rule must leave nothing for).
            let mut beside = world.clone();
            interleaved(&mut beside, &mut rng, &a, &b);
            beside.lane(&a);
            beside.lane(&b);
            match fa.conflicts(&fb) {
                None => {
                    free += 1;
                    assert_eq!(
                        beside, serial,
                        "seed {seed}: {a:?} beside {b:?} left a state the serial order does not"
                    );
                }
                Some(_) => {
                    refused += 1;
                    refused_that_differ += usize::from(beside != serial);
                }
            }
        }
        assert!(
            free > 400 && refused > 400,
            "the pairs are mixed: {free} free, {refused} refused"
        );
        assert!(
            refused_that_differ > refused / 10,
            "the model sees what the rule is for: {refused_that_differ} of {refused} refused pairs differ"
        );
    }

    /// The same with real threads: two threads do the steps of a pair that the rule lets be beside each other, on shared state
    /// with a lock only around each cell (so that two steps on a cell are never torn, but nothing orders them), many times,
    /// with the threads started at random moments: the state is the serial one every time.
    #[test]
    fn free_pairs_on_two_real_threads_make_the_serial_state() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let mut done = 0;
        for seed in 1..=300u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let (a, b) = (random_ops(&mut rng, COPIES), random_ops(&mut rng, COPIES));
            let (fa, fb) = (
                Foot::from_accesses(a.iter().flat_map(|o| o.access())),
                Foot::from_accesses(b.iter().flat_map(|o| o.access())),
            );
            if fa.conflicts(&fb).is_some() {
                continue;
            }
            done += 1;
            let world = World::new(&mut rng, 2);
            let mut serial = world.clone();
            a.iter().for_each(|&op| serial.stage(0, op));
            serial.lane(&a);
            b.iter().for_each(|&op| serial.stage(1, op));
            serial.lane(&b);
            for round in 0..20 {
                // Shared state: one atomic per cell of memory and of the host copies, the declarations (made by the lane after).
                let memory: Arc<Vec<AtomicU64>> =
                    Arc::new(world.memory.iter().map(|&v| AtomicU64::new(v)).collect());
                let host: Arc<Vec<AtomicU64>> =
                    Arc::new(world.host.iter().map(|&v| AtomicU64::new(v)).collect());
                let seen: Arc<Mutex<Vec<Vec<u64>>>> = Arc::new(Mutex::new(vec![Vec::new(); 2]));
                let declared = world.declared.clone();
                let run = |n: usize, ops: Vec<Op>, delay: u64| {
                    let (memory, host, seen, declared) =
                        (memory.clone(), host.clone(), seen.clone(), declared.clone());
                    std::thread::spawn(move || {
                        for _ in 0..delay {
                            std::hint::spin_loop();
                        }
                        for op in ops {
                            match op {
                                Op::Copy { dst, src } => memory[dst].store(
                                    memory[src].load(Ordering::SeqCst) + 1,
                                    Ordering::SeqCst,
                                ),
                                Op::Refresh { copy, at } => {
                                    if !declared[copy] {
                                        host[at].store(
                                            memory[at].load(Ordering::SeqCst),
                                            Ordering::SeqCst,
                                        );
                                    }
                                }
                                Op::Fill { src } => {
                                    seen.lock().unwrap()[n].push(memory[src].load(Ordering::SeqCst))
                                }
                                Op::Declare { .. } => {}
                            }
                            std::thread::yield_now();
                        }
                    })
                };
                let (ta, tb) = (
                    run(0, a.clone(), rng.below(2000) * (round % 3)),
                    run(1, b.clone(), rng.below(2000) * ((round + 1) % 3)),
                );
                ta.join().unwrap();
                tb.join().unwrap();
                let mut after = world.clone();
                after.memory = memory.iter().map(|v| v.load(Ordering::SeqCst)).collect();
                after.host = host.iter().map(|v| v.load(Ordering::SeqCst)).collect();
                after.seen = seen.lock().unwrap().clone();
                after.lane(&a);
                after.lane(&b);
                assert_eq!(
                    after, serial,
                    "seed {seed} round {round}: {a:?} beside {b:?}"
                );
            }
        }
        assert!(done > 40, "{done} pairs were free");
    }

    /// A window: a run of submissions in which each is done beside the one before it only when its footprint leaves the one
    /// before alone (the rule E2 is held to, with E1 the one before): the state is the serial one. (Three at a time would hold
    /// each to both before it; the pipeline has two stages in flight beside the lane's turn, which is what is tested.)
    #[test]
    fn a_run_of_submissions_done_pair_by_pair_makes_the_serial_state() {
        for seed in 1..=1500u64 {
            let mut rng = Rng(seed.wrapping_mul(0x1b87_3593_cc9e_2d51) | 1);
            let n = 2 + rng.below(8) as usize;
            let subs: Vec<Vec<Op>> = (0..n).map(|_| random_ops(&mut rng, COPIES)).collect();
            let foots: Vec<Foot> = subs
                .iter()
                .map(|ops| Foot::from_accesses(ops.iter().flat_map(|o| o.access())))
                .collect();
            let world = World::new(&mut rng, n);
            let mut serial = world.clone();
            for (i, ops) in subs.iter().enumerate() {
                ops.iter().for_each(|&op| serial.stage(i, op));
                serial.lane(ops);
            }
            // The pipeline: E1 = i and E2 = i + 1 beside each other when their footprints leave each other alone; otherwise
            // one after the other (E2's stage is done at its turn).
            let mut piped = world.clone();
            let mut i = 0;
            while i < n {
                if i + 1 < n && foots[i].conflicts(&foots[i + 1]).is_none() {
                    interleaved_numbered(
                        &mut piped,
                        &mut rng,
                        (i, &subs[i][..]),
                        (i + 1, &subs[i + 1][..]),
                    );
                    piped.lane(&subs[i]);
                    piped.lane(&subs[i + 1]);
                    i += 2;
                } else {
                    subs[i].iter().for_each(|&op| piped.stage(i, op));
                    piped.lane(&subs[i]);
                    i += 1;
                }
            }
            assert_eq!(piped, serial, "seed {seed}");
        }
    }

    fn interleaved_numbered(
        world: &mut World,
        rng: &mut Rng,
        first: (usize, &[Op]),
        second: (usize, &[Op]),
    ) {
        let (mut i, mut j) = (0, 0);
        while i < first.1.len() || j < second.1.len() {
            if j >= second.1.len() || (i < first.1.len() && rng.below(2) == 0) {
                world.stage(first.0, first.1[i]);
                i += 1;
            } else {
                world.stage(second.0, second.1[j]);
                j += 1;
            }
        }
    }

    /// The model's world in atomics, for threads that step on it at the same time.
    struct Shared {
        memory: Vec<std::sync::atomic::AtomicU64>,
        host: Vec<std::sync::atomic::AtomicU64>,
        seen: Mutex<Vec<Vec<u64>>>,
        declared: Vec<std::sync::atomic::AtomicBool>,
    }

    impl Shared {
        fn from(world: &World) -> Shared {
            use std::sync::atomic::{AtomicBool, AtomicU64};
            Shared {
                memory: world.memory.iter().map(|&v| AtomicU64::new(v)).collect(),
                host: world.host.iter().map(|&v| AtomicU64::new(v)).collect(),
                seen: Mutex::new(world.seen.clone()),
                declared: world.declared.iter().map(|&v| AtomicBool::new(v)).collect(),
            }
        }

        fn stage(&self, n: usize, op: Op) {
            use std::sync::atomic::Ordering::SeqCst;
            match op {
                Op::Copy { dst, src } => {
                    self.memory[dst].store(self.memory[src].load(SeqCst) + 1, SeqCst)
                }
                Op::Refresh { copy, at } => {
                    if !self.declared[copy].load(SeqCst) {
                        self.host[at].store(self.memory[at].load(SeqCst), SeqCst);
                    }
                }
                Op::Fill { src } => {
                    self.seen.lock().unwrap()[n].push(self.memory[src].load(SeqCst))
                }
                Op::Declare { .. } => {}
            }
        }

        fn lane(&self, ops: &[Op]) {
            for op in ops {
                if let Op::Declare { copy } = *op {
                    self.declared[copy].store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }

        fn world(&self) -> World {
            use std::sync::atomic::Ordering::SeqCst;
            World {
                memory: self.memory.iter().map(|v| v.load(SeqCst)).collect(),
                host: self.host.iter().map(|v| v.load(SeqCst)).collect(),
                seen: self.seen.lock().unwrap().clone(),
                declared: self.declared.iter().map(|v| v.load(SeqCst)).collect(),
            }
        }
    }

    /// The A/B flip under load: a long run of random submissions, the lane doing each pair beside each other on two real threads
    /// when the switch is on and the footprints leave each other alone, and one after the other when it is off, while another
    /// thread flips the switch as fast as it can: the state at the end is the serial one, every time.
    #[test]
    fn a_flip_between_serial_and_beside_under_load_makes_the_serial_state() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        let mut besides = 0;
        for seed in 1..=10u64 {
            let mut rng = Rng(seed.wrapping_mul(0xd6e8_feb8_6659_fd93) | 1);
            let n = 600;
            let subs: Vec<Vec<Op>> = (0..n).map(|_| random_ops(&mut rng, COPIES)).collect();
            let foots: Vec<Foot> = subs
                .iter()
                .map(|ops| Foot::from_accesses(ops.iter().flat_map(|o| o.access())))
                .collect();
            let world = World::new(&mut rng, n);
            let mut serial = world.clone();
            for (i, ops) in subs.iter().enumerate() {
                ops.iter().for_each(|&op| serial.stage(i, op));
                serial.lane(ops);
            }
            let shared = Shared::from(&world);
            let (flip, stop) = (AtomicBool::new(true), AtomicBool::new(false));
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    while !stop.load(SeqCst) {
                        flip.fetch_xor(true, SeqCst);
                        std::hint::spin_loop();
                    }
                });
                let mut i = 0;
                while i < n {
                    let on = flip.load(SeqCst);
                    if on && i + 1 < n && foots[i].conflicts(&foots[i + 1]).is_none() {
                        besides += 1;
                        std::thread::scope(|pair| {
                            pair.spawn(|| subs[i].iter().for_each(|&op| shared.stage(i, op)));
                            pair.spawn(|| {
                                subs[i + 1].iter().for_each(|&op| shared.stage(i + 1, op))
                            });
                        });
                        shared.lane(&subs[i]);
                        shared.lane(&subs[i + 1]);
                        i += 2;
                    } else {
                        subs[i].iter().for_each(|&op| shared.stage(i, op));
                        shared.lane(&subs[i]);
                        i += 1;
                    }
                }
                stop.store(true, SeqCst);
            });
            assert_eq!(shared.world(), serial, "seed {seed}");
        }
        assert!(besides > 100, "{besides} pairs were done beside each other");
    }

    /// REVIEW11: a conflict on title bytes says whether the exact bytes of the two entries overlap (a data flow) or only the grains
    /// they are widened to (two entries that name different bytes of the same 64 KiB), and where; other conflicts say nothing.
    #[test]
    fn a_conflict_says_whether_the_bytes_overlap_or_only_the_grains() {
        let g = cell(10);
        let writes = Foot::from_accesses([Access::Write(g, g + 16)]);
        // The same grain, other bytes: a conflict by grain only.
        let reads_near = Foot::from_accesses([Access::Read(g + 64, g + 80)]);
        let why = writes.conflicts(&reads_near).expect("the grain is shared");
        let (real, text) = writes.real_overlap(&reads_near, why).expect("it is about title bytes");
        assert!(!real, "{text}");
        assert!(text.contains("the grains share"), "{text}");
        // The same bytes: a data flow.
        let reads_same = Foot::from_accesses([Access::Read(g + 8, g + 24)]);
        let why = writes.conflicts(&reads_same).expect("the bytes are shared");
        assert!(writes.real_overlap(&reads_same, why).expect("title bytes").0);
        // The union of entries keeps the exact bytes of each.
        let union = Foot::union_of([&writes, &Foot::from_accesses([Access::Write(cell(20), cell(20) + 8)])]);
        let why = union.conflicts(&reads_near).expect("the grain is shared");
        assert!(!union.real_overlap(&reads_near, why).expect("title bytes").0);
        // What is left to shaders is not about bytes this way.
        let shaded = Foot::from_accesses([Access::Gpu(g, g + 8)]);
        let why = shaded.conflicts(&reads_near).expect("it reads what shaders write");
        assert!(shaded.real_overlap(&reads_near, why).is_none());
    }

    /// A submission whose steps are all of one of the copies and cells nothing else names is free beside any other that
    /// leaves them alone; one that declares a copy is refused unless the switch for them is on.
    #[test]
    fn a_submission_that_declares_is_refused_unless_the_switch_for_them_is_on() {
        let before = Foot::from_accesses([Access::Read(cell(0), cell(1))]);
        let ctx = Ctx { before, after: 41, window: false, running: Vec::new() };
        let plain = Foot::from_accesses([Access::Read(cell(5), cell(6))]);
        assert_eq!(ctx.refuse(&plain), None);
        let declares = Foot::from_accesses([Access::Gpu(cell(8), cell(16))]);
        assert!(declares.declares());
        assert!(ctx.refuse_with(&declares, false).is_some());
        assert_eq!(ctx.refuse_with(&declares, true), None, "declaring is let through when the switch is on (the default)");
        // (A conflict is a conflict whatever the switch says.)
        let meets = Foot::from_accesses([Access::Write(cell(0), cell(0) + 4)]);
        assert!(ctx.refuse(&meets).is_some());
    }

    /// A declared range (STAGE10) is not the whole copy: what meets the range is a conflict, in either order, what is in another
    /// grain is not, and two entries that only declare ranges that overlap are not in conflict but are to be ordered.
    #[test]
    fn a_declared_range_leaves_other_ranges_alone_and_orders_the_overlaps() {
        let f = |accesses: &[Access]| Foot::from_accesses(accesses.iter().copied());
        let (a, b, c) = (3 * G, 4 * G, 9 * G);
        let decl = f(&[Access::Decl(a, a + G)]);
        let same_grain = f(&[Access::Decl(a + 8, a + 16)]);
        let next_grain = f(&[Access::Decl(b, b + G)]);
        assert_eq!((decl.conflicts(&next_grain), decl.order_overlap(&next_grain)), (None, false), "other grains leave each other alone");
        assert_eq!(decl.conflicts(&same_grain), None, "declaring the same range is bookkeeping, not a conflict");
        assert!(decl.order_overlap(&same_grain) && same_grain.order_overlap(&decl), "but the two are ordered");
        for other in [Access::Read(a + 1, a + 2), Access::Write(a + 1, a + 2), Access::Refresh(7, a, a + G), Access::Gpu(a, a + G)] {
            let o = f(&[other]);
            assert!(decl.conflicts(&o).is_some(), "{other:?} after a declaration");
            assert!(o.conflicts(&decl).is_some(), "{other:?} before a declaration");
        }
        for other in [Access::Read(c, c + 4), Access::Write(c, c + 4), Access::Refresh(7, c, c + G), Access::Gpu(c, c + G)] {
            let o = f(&[other]);
            assert_eq!(decl.conflicts(&o), None, "{other:?} elsewhere");
            assert_eq!(o.conflicts(&decl), None, "{other:?} elsewhere, before");
        }
        // A declaration is not what a late write of the title dirties, nor something a step can be done again over.
        assert!(!decl.touches(a, 4));
        assert!(!decl.redoable() && decl.declares());
        // The union of footprints keeps the ranges.
        let union = Foot::union_of([&decl, &next_grain]);
        assert!(union.order_overlap(&same_grain) && !union.order_overlap(&f(&[Access::Decl(c, c + 4)])));
        // The whole copy is still what a place or a read back leaves to shaders: it conflicts with a declaration over it.
        let place = f(&[Access::Gpu(2 * G, 6 * G)]);
        assert!(place.conflicts(&decl).is_some() && decl.conflicts(&place).is_some());
        // Declared ranges that overlap are a conflict only where nothing orders the declarations (not the window).
        let window = Ctx { before: decl.clone(), after: 1, window: true, running: vec![(5, decl.clone())] };
        assert_eq!(window.refuse_with(&same_grain, true), None);
        assert_eq!(window.declare_after(&same_grain), vec![5]);
        assert!(window.declare_after(&next_grain).is_empty());
        let second = Ctx { before: decl.clone(), after: 1, window: false, running: Vec::new() };
        assert!(second.refuse_with(&same_grain, true).is_some() && second.declare_after(&same_grain).is_empty());
        assert_eq!(second.refuse_with(&next_grain, true), None);
        // An entry that declares is refused only when the switch for declarations says so.
        assert!(window.refuse_with(&next_grain, false).is_some());
    }

    /// REVIEW10: title memory the lane writes once a list has run (read backs, occlusion results, values written when done) is
    /// not what a later entry's steps may read or write ahead; two such writes are not a conflict (the lane makes them in order).
    #[test]
    fn what_the_lane_writes_after_a_list_has_run_is_not_read_ahead() {
        let f = |accesses: &[Access]| Foot::from_accesses(accesses.iter().copied());
        let late = f(&[Access::Late(5 * G, 5 * G + 64)]);
        for other in [Access::Read(5 * G + 8, 5 * G + 16), Access::Write(5 * G + 8, 5 * G + 16), Access::Refresh(3, 5 * G, 6 * G)] {
            let o = f(&[other]);
            assert!(late.conflicts(&o).is_some(), "{other:?} after a late write");
            assert!(o.conflicts(&late).is_some(), "{other:?} before a late write");
        }
        assert_eq!(late.conflicts(&f(&[Access::Read(9 * G, 9 * G + 8)])), None, "elsewhere");
        assert_eq!(late.conflicts(&f(&[Access::Late(5 * G + 8, 5 * G + 16)])), None, "two late writes are made in order by the lane");
        assert!(Foot::union_of([&late]).conflicts(&f(&[Access::Read(5 * G, 5 * G + 1)])).is_some(), "the union keeps them");
    }

    /// What a `Host` step does to the footprint is told by its kind: notes for later touch nothing, a read of title memory is a
    /// read, the tiles' calls are the lane's (nothing of the thread's), and every kind that is not proven may touch anything.
    #[test]
    fn a_host_step_is_known_by_its_kind_and_only_the_unproven_ones_may_touch_anything() {
        use relax::Kind;
        let step = |kind: Kind, range: (usize, usize)| Step::Host(Box::new(|| {}), range, kind);
        let plain = Foot::from_accesses([Access::Read(cell(1), cell(2))]);
        let notes = [step(Kind::SlotFlip, (0, 0)), step(Kind::UploadNoted, (0, 0)), step(Kind::BudgetNotes, (0, 0)), step(Kind::Diagnostics, (0, 0))];
        let foot = Foot::of_steps(notes.iter());
        assert_eq!(foot, Foot::from_accesses([]), "notes for later touch nothing");
        assert_eq!(foot.conflicts(&plain), None);
        let reads = Foot::of_steps([step(Kind::RectVertices, (cell(4), cell(4) + 100))].iter());
        assert_eq!(reads, Foot::from_accesses([Access::Read(cell(4), cell(4) + 100)]));
        for kind in [Kind::MemoryLanded, Kind::Other] {
            let foot = Foot::of_steps([step(kind, (0, 0))].iter());
            assert!(foot.conflicts(&plain).is_some(), "{kind:?} may touch anything");
        }
        for kind in [Kind::TilesGiven, Kind::TilesClaimed] {
            let foot = Foot::of_steps([step(kind, (0, 0))].iter());
            assert_eq!(foot.conflicts(&plain).is_none(), ordered::on(), "{kind:?}: the lane's call when it is on, else anything");
        }
    }

    /// What the second thread did is kept for the entry it was done for, and handed over only to the lists it was done for;
    /// threads that make a number stay held back while it is kept.
    #[test]
    fn what_was_done_whole_is_handed_over_to_the_lists_it_was_done_for() {
        // (The process's slot: no other test of the module uses it.)
        assert!(!pending());
        assert!(take(&[1, 2], &[]).is_none());
        assert!(!named(9, &[1, 2], &[]));
        // The lane need not wait for the second thread at the submission before the one it does, once it has its number.
        assert!(!beside_other(&[3]), "nothing is being done");
        committed(7, &[1, 2], &[]);
        assert!(pending(), "an entry that has its number is not taken");
        assert!(
            named(7, &[1, 2], &[]),
            "being done: the thread of stage A is not asked for it"
        );
        assert!(
            beside_other(&[3]) && beside_other(&[1]),
            "at another submission"
        );
        assert!(!beside_other(&[1, 2]), "at its own turn the lane waits");
        finished();
        assert!(!beside_other(&[3]));
        assert!(!pending());
    }
}

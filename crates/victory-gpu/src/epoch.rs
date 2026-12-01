//! SPINE S1 (`VICTORY_EPOCHS=1`, off): per-block epochs of title memory, in SHADOW mode. Nothing here changes what a refresh
//! decides or does; it keeps a second record of "this block of title memory changed" beside the journal, the guards' bits
//! and the copies' stamps, and counts where the two records disagree. The design, the list of openers and the pilot plan are
//! in `tasks\spine1.md` of the work notes.
//!
//! # The epoch
//!
//! One 64-bit word for every 64 KiB block of the address space, kept apart from any copy (a block is the title's address:
//! the openers, which know addresses and not copies, bump it; copies of any size and overlap read it). Two halves:
//!
//! - `begun` (high 32 bits): counts the events that make the block's bytes possibly different from what any copy holds, by
//!   whoever: a store that faults into a guard (the guard is opened first), a landing or a kernel write through the title's
//!   own address, a remap, an unmap, a free, a view mapped over its pages, bytes put beside a guard, a note of the journal
//!   (a write found by an asking, which is the only evidence for memory nothing guards).
//! - `closed` (low 32 bits): the value of `begun` at the last moment the block was known quiet: the asking that found it
//!   written put the guard up again and published it (`end`), or the journal noted a write of memory that has no guard to
//!   wait for.
//!
//! The block is **open** while `begun != closed`: a writer may be writing it, or it is written and not yet guarded again;
//! the guard is the seqlock's writer lock, with no thread holding anything. An open block is "changed" for every copy,
//! always. A closed one is as it was for whoever took its bytes at `closed`: **a copy that read the block's bytes after
//! sampling the word closed, and sampled `closed` equal again after them, holds the block as of that `closed`.** A copy's
//! record of the block is that number (`Seen`), kept beside its `copied` stamp; "the block changed since my last copy" is
//! `closed now != closed seen`, or open now. Counting events (`begun`) instead of using one parity bit makes several
//! writers at once (a landing, a store, a remap) safe: the block is quiet again only when the guard is, not when the second
//! writer's bump flips a bit back.
//!
//! # Ordering
//!
//! Every access is `SeqCst`, as the bits of `crate::watch` are. A writer bumps `begun` (`begin`) **before** it lets the
//! store through: in `unpublish`, which every opener calls ahead of the protection change that lets a store execute (and it
//! clears the published bit first, then bumps, so who sees the bit set after reading the word saw no bump). `end` runs
//! under the stripe's lock of the block, after the guard is up (`publish`), so no `begin` of a faulting store can fall
//! between the guard and `end`. A note of the journal for memory with no guard (kernel write watch, private heaps) is
//! the only event there is: it closes at once, but only when `begun` is the value that was sampled before the published bit
//! was looked at (`noted`), so it never closes a block a writer opened meanwhile.
//!
//! A reader (a refresh) samples the word, reads the bytes, and may sample again; it records `closed` of the first sample, or
//! "none" if the block was open at the first. The bytes it read are then at least as new as that `closed`. A store after the
//! first sample opens the block (`begun` moves) and the next ask closes it with a larger `closed`: the copy is told to take
//! the block again. A store before the first sample either left the block open (recorded as none: taken again) or was
//! closed by an ask, whose `closed` the sample holds.
//!
//! # What the word does not say
//!
//! `closed == begun` means "quiet" only for a block whose guard is up (`PUBLISHED`): that bit, read after the word, is what
//! makes the pair a seqlock. For a block with no guard (kernel write watch, private heaps, a view the guards leave alone: a
//! block that rests after a write, a foreign one) nothing opens it and the word moves only when an asking notes the page
//! written (`noted`, closed at once, because that asking is also what ends the write there): it says what the journal says,
//! at the same moment, and no more. A refresh that wants to trust the word without asking (S2) must also require the bit.
//!
//! # What the shadow compares
//!
//! At each refresh of a copy (`Shadow::copy_stale`, whole 64 KiB pages only) the epoch's verdict is compared with the
//! journal's decision for the same page, and for the spans a lever or a look left out. See [`Verdict`] and the counters.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::SeqCst};

/// Blocks in a piece of the table: 4,096 of 64 KiB, 256 MiB of address space in 32 KiB.
const PIECE: usize = 1 << 12;
/// Pieces of the process: 128 TiB.
const PIECES: usize = 1 << 19;

/// The most blocks one announcement bumps.
const TELL_MOST: usize = 1 << 16;

/// `begun` goes in the high half.
const ONE: u64 = 1 << 32;

/// The copy's entry for a page it took while the block was open: no `closed` can equal it.
pub(crate) const NONE: u64 = u64::MAX;

/// One block's word, as read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Sample(u64);

impl Sample {
    pub(crate) fn begun(self) -> u32 {
        (self.0 >> 32) as u32
    }

    pub(crate) fn closed(self) -> u32 {
        self.0 as u32
    }

    /// A writer may be writing, or the block was written and no asking has put its guard up again.
    pub(crate) fn open(self) -> bool {
        self.begun() != self.closed()
    }
}

/// The table: words for the blocks of the address space, in pieces made when first touched and never let go (a table of
/// the process is never dropped; one of a test is).
pub(crate) struct Table<const N: usize> {
    pieces: [AtomicPtr<AtomicU64>; N],
}

impl<const N: usize> Table<N> {
    pub(crate) const fn new() -> Self {
        Table {
            pieces: [const { AtomicPtr::new(std::ptr::null_mut()) }; N],
        }
    }

    /// The word of `block`, made if `make`.
    fn word(&self, block: usize, make: bool) -> Option<&AtomicU64> {
        let place = self.pieces.get(block / PIECE)?;
        let mut piece = place.load(SeqCst);
        if piece.is_null() {
            if !make {
                return None;
            }
            let fresh: Box<[AtomicU64]> = (0..PIECE).map(|_| AtomicU64::new(0)).collect();
            let raw = Box::into_raw(fresh) as *mut AtomicU64;
            match place.compare_exchange(std::ptr::null_mut(), raw, SeqCst, SeqCst) {
                Ok(_) => piece = raw,
                Err(other) => {
                    // SAFETY: made just now, from a boxed slice of this length, and another thread's is there.
                    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, PIECE)) });
                    piece = other;
                }
            }
        }
        // SAFETY: a piece of `PIECE` words that is never freed while the table lives; the index is inside it.
        Some(unsafe { &*piece.add(block % PIECE) })
    }

    /// The block's word now (0 for a block nobody touched).
    pub(crate) fn sample(&self, block: usize) -> Sample {
        Sample(self.word(block, false).map_or(0, |w| w.load(SeqCst)))
    }

    /// An event that makes the block's bytes possibly different, and leaves the block open until `end` (a store is about to
    /// execute, or a writer is writing). Called before whatever lets the write through.
    pub(crate) fn begin(&self, block: usize) {
        if let Some(w) = self.word(block, true) {
            w.fetch_add(ONE, SeqCst);
        }
    }

    /// The guard is up again (an asking found the block written, put its guard back and published it): every `begin` so far
    /// is covered. Whether the block was open.
    pub(crate) fn end(&self, block: usize) -> bool {
        let Some(w) = self.word(block, false) else {
            return false;
        };
        let mut cur = w.load(SeqCst);
        loop {
            let s = Sample(cur);
            if !s.open() {
                return false;
            }
            let new = (cur & !(ONE - 1)) | u64::from(s.begun());
            match w.compare_exchange_weak(cur, new, SeqCst, SeqCst) {
                Ok(_) => return true,
                Err(now) => cur = now,
            }
        }
    }

    /// A write was found or announced: one more `begun`, and, if `settled` and nobody began a write since `before` was read,
    /// closed at once. Returns whether the block was NOT open when it was noted: a write that nobody announced
    /// (the evidence came after the bytes).
    pub(crate) fn noted(&self, block: usize, before: Sample, settled: bool) -> bool {
        let Some(w) = self.word(block, true) else {
            return false;
        };
        let mut cur = w.load(SeqCst);
        loop {
            let s = Sample(cur);
            let begun = s.begun().wrapping_add(1);
            // (Only if nobody began a write since the caller looked at the block, and then whatever it was: for memory with no
            // guard this note is the asking that reset the kernel's bit, which ends the writers an announcement began.)
            let closed = if settled && s.begun() == before.begun() {
                begun
            } else {
                s.closed()
            };
            let new = (u64::from(begun) << 32) | u64::from(closed);
            match w.compare_exchange_weak(cur, new, SeqCst, SeqCst) {
                Ok(_) => return !s.open(),
                Err(now) => cur = now,
            }
        }
    }

    /// Every block of `[at, at + len)` told written (or changed): [`Table::noted`], settled where `settled(block)` says and the
    /// block was not open when it was looked at (an open block stays open, to be ended by the asking that finds the write: it
    /// may have been opened by the very opener that tells). How many were not open.
    pub(crate) fn told_range(
        &self,
        at: usize,
        len: usize,
        settled: impl Fn(usize) -> bool,
    ) -> usize {
        let (first, last) = (at / BLOCK, at.saturating_add(len.max(1)).div_ceil(BLOCK));
        // (A length the title gave and saturated (`fread`'s) is not a range: the first 4 GiB of it are told, and a block whose
        // end is past the address space is none.)
        let last = last
            .min(first.saturating_add(TELL_MOST))
            .min(usize::MAX / BLOCK - 1);
        (first..last)
            .filter(|&block| {
                let before = self.sample(block);
                self.noted(block, before, settled(block) && !before.open())
            })
            .count()
    }
}

impl<const N: usize> Drop for Table<N> {
    fn drop(&mut self) {
        for place in &self.pieces {
            let piece = place.load(SeqCst);
            if !piece.is_null() {
                // SAFETY: made by `word` from a boxed slice of `PIECE` words; nothing refers to it after the table.
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(piece, PIECE)) });
            }
        }
    }
}

/// The blocks are the guards' (64 KiB).
const BLOCK: usize = crate::watch::PAGE;

static TABLE: Table<PIECES> = Table::new();

/// Whether the table is kept (`VICTORY_EPOCHS=1`; always in the tests, which cost nothing by it).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        env_on()
    }
}

#[cfg(not(test))]
fn env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (The skip of S2 reads the table and the copies' entries: it keeps them.)
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_EPOCHS").is_some_and(|v| v == "1") || skip_mode() > 0
    })
}

/// Whether the S1 shadow's own comparisons run: every page the walk looks at gets a verdict, the spans a lever leaves out are
/// looked at (`VICTORY_EPOCHS=1`; always in the tests). With `VICTORY_SPINE_SKIP` alone the table and the copies' entries are
/// kept and a verdict is made only for the pages the walk takes again.
#[cfg(not(test))]
pub(crate) fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EPOCHS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
pub(crate) fn stats_on() -> bool {
    true
}

/// SPINE S2 (`VICTORY_SPINE_SKIP`, off): 0 off, 1 a page the walk would take again that the epoch vouches for is not taken
/// ([`decide`]), 2 audit (the same decision is made and compared with the bytes, nothing is skipped). Read once.
#[cfg(not(test))]
pub(crate) fn skip_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_SPINE_SKIP")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    })
}

/// `VICTORY_SPINE_SKIP_VERIFY=N`: with `VICTORY_SPINE_SKIP=1`, one skipped page in N is compared in place with title memory
/// (default 64; 0: never). Read once.
#[cfg(not(test))]
pub(crate) fn skip_verify() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_SPINE_SKIP_VERIFY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// Whether a page a landing of ours wrote lately may be skipped (`VICTORY_SPINE_SKIP_LANDED=1`; off: such a page is taken as
/// before, for a landing puts its bytes beside the guard with no `begin`, gap G1 of `tasks\spine1.md`). Read once.
#[cfg(not(test))]
pub(crate) fn skip_landed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPINE_SKIP_LANDED").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's own: whether the shadow decisions run on its thread.
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the copies record what they saw and the refreshes compare (`VICTORY_EPOCHS=1`; a test's own for its thread).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        FORCED.with(|f| f.get())
    }
    #[cfg(not(test))]
    {
        env_on()
    }
}

/// A test's switch for its thread.
#[cfg(test)]
pub(crate) fn force(on: bool) {
    FORCED.with(|f| f.set(on));
}

#[cfg(test)]
thread_local! {
    /// A test's own `VICTORY_SPINE_SKIP` and `VICTORY_SPINE_SKIP_LANDED` for its thread.
    static SKIP: std::cell::Cell<(u8, bool, u32)> = const { std::cell::Cell::new((0, false, 0)) };
}

/// A test's `VICTORY_SPINE_SKIP` (and whether pages a landing wrote lately may be skipped) for its thread; turns the
/// epoch's decisions on with it.
#[cfg(test)]
pub(crate) fn force_skip(mode: u8, landed: bool) {
    SKIP.with(|f| f.set((mode, landed, 0)));
    force(mode > 0);
}

/// A test's `VICTORY_SPINE_SKIP_VERIFY` for its thread (0 in the tests unless set).
#[cfg(test)]
pub(crate) fn force_verify(n: u32) {
    SKIP.with(|f| {
        let (mode, landed, _) = f.get();
        f.set((mode, landed, n));
    });
}

#[cfg(test)]
pub(crate) fn skip_verify() -> u32 {
    SKIP.with(|f| f.get().2)
}

#[cfg(test)]
pub(crate) fn skip_mode() -> u8 {
    SKIP.with(|f| f.get().0)
}

#[cfg(test)]
pub(crate) fn skip_landed() -> bool {
    SKIP.with(|f| f.get().1)
}

/// The block's word now.
pub(crate) fn sample(block: usize) -> Sample {
    TABLE.sample(block)
}

/// An opener is about to let a write through block `block` (see [`Table::begin`]).
pub(crate) fn begin(block: usize) {
    if enabled() {
        TABLE.begin(block);
        table_count(T::Begin);
    }
}

/// The guard of `block` is up again and published (see [`Table::end`]).
pub(crate) fn end(block: usize) {
    if enabled() && TABLE.end(block) {
        table_count(T::End);
    }
}

/// The journal noted `block` written (see [`Table::noted`]). `settled`: the block has no guard to wait for (kernel write
/// watch, private memory) or its guard is up and published; sampled with the published bit read AFTER `before`.
pub(crate) fn noted(block: usize, before: Sample, settled: bool) {
    if enabled() {
        let silent = TABLE.noted(block, before, settled);
        table_count(T::Note);
        if silent {
            // Not open: nobody announced it before its evidence (a write of memory with no guard, a landing beside a guard).
            table_count(if crate::watch::guards_any(block * BLOCK, BLOCK) {
                T::SilentView
            } else {
                T::SilentOther
            });
        }
    }
}

/// A write that is announced (before or after its bytes) to every block of `[at, at + len)`, closed at once. `late`: the
/// bytes were in before the word; counted as silent.
pub(crate) fn told_range(at: usize, len: usize, late: bool) {
    if enabled() {
        // (A block with its guard up and published is stable: told, it is as quiet as it was. A block with no guard has nothing
        // that will end an announcement but a note of the kernel's bit, which a remap or an allocation of fresh pages never
        // makes: closed at once. A guarded block that is open stays open, to be ended by the asking that finds the write.)
        let silent = TABLE.told_range(at, len, |block| {
            crate::watch::block_published(block) || !crate::watch::guards_any(block * BLOCK, BLOCK)
        });
        table_count(T::Told);
        if late && silent > 0 {
            table_count_by(T::SilentView, silent as u64);
        }
    }
}

/// A block announced by a write that touches no guard (quiet memory).
pub(crate) fn told(block: usize) {
    if enabled() {
        TABLE.noted(block, TABLE.sample(block), true);
        table_count(T::Told);
    }
}

/// What the epoch of a page says against what the copy saw of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Verdict {
    /// The copy has no entry for the page it holds (it took it by another road, or never).
    Unknown,
    /// The block is closed and as the copy saw it.
    Unchanged,
    /// As the copy saw it, but a writer is open: a store after the last asking (the next asking's), or a block no guard can
    /// close.
    Open,
    /// The block was closed again with a larger number, or the copy took it while it was open.
    Changed,
}

/// The copy's entries: for each page of its range, the `copied` stamp the entry was made with and the `closed` the page was
/// taken at ([`NONE`]: taken while open). An entry whose stamp is not the page's stamp now is another road's (a landing told
/// the copy it held the page), and says nothing.
#[derive(Default)]
pub(crate) struct Seen {
    entries: Vec<(u64, u64)>,
}

impl Seen {
    /// Sized to the copy's pages.
    pub(crate) fn fit(&mut self, pages: usize) {
        if self.entries.len() != pages {
            self.entries.resize(pages, (0, 0));
        }
    }

    pub(crate) fn judge(&self, index: usize, stamp: u64, now: Sample) -> Verdict {
        let Some(&(was, closed)) = self.entries.get(index) else {
            return Verdict::Unknown;
        };
        if stamp == 0 || was != stamp {
            return Verdict::Unknown;
        }
        if closed == NONE || closed != u64::from(now.closed()) {
            return Verdict::Changed;
        }
        if now.open() {
            Verdict::Open
        } else {
            Verdict::Unchanged
        }
    }

    /// The page was taken under `stamp`, the word having been `at` before its bytes were read.
    pub(crate) fn record(&mut self, index: usize, stamp: u64, at: Sample) {
        if let Some(entry) = self.entries.get_mut(index) {
            *entry = (
                stamp,
                if at.open() {
                    NONE
                } else {
                    u64::from(at.closed())
                },
            );
        }
    }

    /// The copy took the page while its block was open.
    pub(crate) fn took_open(&self, index: usize) -> bool {
        self.entries.get(index).is_some_and(|e| e.1 == NONE)
    }

    #[cfg(test)]
    pub(crate) fn entry(&self, index: usize) -> Option<(u64, u64)> {
        self.entries.get(index).copied()
    }
}

/// What the shadow counts. Per refreshed whole page of a copy that was taken before ("looked at"), the epoch's verdict
/// against the walk's decision (`refresh`: the page is taken again).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum C {
    /// Pages looked at whose verdict is known.
    Looked,
    /// First takes (nothing to compare).
    First,
    /// Pages the range holds in part (no entry is made for them).
    Partial,
    /// Pages with no entry of the copy's for the stamp they hold: another road advanced it (a landing told the copy it held
    /// the page, a patch, a whole copy).
    Unknown,
    /// The epoch says unchanged and the walk skips.
    Same,
    /// Both say take it again; of them, those a landing of ours put there lately (the echo).
    Moved,
    MovedLanded,
    /// The epoch says unchanged and the walk takes the page: a refresh S2 would save.
    Wasted,
    WastedLanded,
    /// The epoch says changed and the walk skips, and the journal has no note above the copy's stamp: a block the journal does
    /// not know changed (a stale-copy lead).
    Lead,
    /// The same, but the journal has a note above the stamp by now: an asking after the walk's, the next one's.
    LeadNewer,
    /// The epoch says only "open" (a store after the last asking) and the walk skips: the benign case of "as of the asking".
    OpenSkipped,
    /// The epoch says only "open" and the walk takes the page (a block no guard closes, or the store came between).
    OpenTaken,
    /// Pages taken whose word moved between the sample before the bytes and the sample after them: a writer in the window of
    /// the take (the seqlock's retry, in S2).
    Torn,
    /// Pages taken (the denominator of [`C::Torn`]).
    Taken,
    /// Spans left out of a flush or skipped by `nothing_new` that were looked at, and their pages by verdict.
    Spans,
    SpanPages,
    SpanSame,
    SpanOpen,
    SpanLead,
    SpanLeadNewer,
    /// Of the leads, those of a page the copy took while its block was open.
    LeadNone,
    SpanUnknown,
    SpanBusy,
    /// Nanoseconds spent looking at spans (`Shadow::epoch_span`), on whatever thread: the cost of the shadow that can be timed
    /// apart.
    SpanNs,
    /// `VICTORY_REFRESH_CHECK` found a block stale (three askings) and the epoch says unchanged and closed: the registry did
    /// not see the writer, or the copy was never meant to equal title memory there. The kill line of the plan when above 0
    /// with the check's own counters at 0.
    Unseen,
    /// The same, with the epoch saying changed or open: the registry saw it (the copy was told to take it again).
    Seen,
    // SPINE S2 (`VICTORY_SPINE_SKIP`).
    /// Pages the walk would take again that were not taken (mode 1): the epoch vouched for them and nothing in the way
    /// ([`decide`]); their bytes are `SkipPages * 64 KiB`.
    SkipPages,
    /// Audit (mode 2): pages the decision would have skipped, and what their bytes said when compared with title memory
    /// inside a window in which the word did not move and the guard stayed up: `AuditWrong` the copy differed (a skip would
    /// have left it stale: must be 0), `AuditRaced` a writer began or the guard went down meanwhile (no verdict),
    /// `AuditUnread` title memory could not be read.
    AuditPages,
    AuditWrong,
    AuditRaced,
    AuditUnread,
    /// A difference the compare found with the word and the guard unmoved, which the journal explained within two frames (a note
    /// above the decision's asking: a landing beside the guards or a DirectStorage page write, announced after its bytes), and
    /// the same for the sampled verify of `=1`. `AuditWrong` / `VerifyWrong` count only the differences nothing explained.
    AuditExplained,
    /// Mode 1, `VICTORY_SPINE_SKIP_VERIFY`: skipped pages compared in place (after the bookkeeping, same window rule).
    VerifyPages,
    VerifyWrong,
    VerifyExplained,
    VerifyRaced,
    VerifyUnread,
    /// Differences waiting for their explanation that were dropped (too old, or the list was full).
    PendingLost,
    /// Pages the walk would take again, the epoch says unchanged or does not know, and the page is taken as before: by reason.
    FbUnknown,
    FbNoGuard,
    FbKernel,
    FbLanded,
    FbMoved,
    /// Nanoseconds and bytes of the takes of a refresh (the wall of `take_all`, whatever threads did it): the price of a byte
    /// the skip did not take.
    TakeNs,
    TakeBytes,
}

const COUNTERS: usize = C::TakeBytes as usize + 1;

/// Why a page the walk would take again, that the epoch calls unchanged (or cannot judge), is taken as before.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    /// The copy's entry is not of the stamp the page holds (another road advanced it: a landing, a patch, a whole copy).
    Unknown,
    /// No guard stands on the block, or it is not published (a writer may be open: the word says "quiet" only for a block whose
    /// guard is up, read after the word), or it is memory no guard covers (the kernel's write watch, private heaps).
    NoGuard,
    /// The kernel is writing the range (a read into title memory, DirectStorage) or the runtime is changing what it shows.
    Kernel,
    /// A landing of ours wrote shaders' bytes into the page lately: they go in beside the guard with no `begin`.
    Landed,
    /// The word moved between the verdict and the look at the guard.
    Moved,
}

impl Why {
    fn counter(self) -> C {
        match self {
            Why::Unknown => C::FbUnknown,
            Why::NoGuard => C::FbNoGuard,
            Why::Kernel => C::FbKernel,
            Why::Landed => C::FbLanded,
            Why::Moved => C::FbMoved,
        }
    }
}

/// What the skip does with a page the walk would take again.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Decision {
    /// The copy holds the block as of now: not taken.
    Skip,
    /// The epoch says the block changed or is open: taken, as the walk decides.
    Take,
    /// Taken as the walk decides, for the reason.
    Fallback(Why),
}

/// SPINE S2: the decision for a page of a copy that held it before (a whole 64 KiB page with a stamp), which the walk would take
/// again (the journal has a note above the stamp), given the epoch's `verdict` against the copy's entry. It skips only when the
/// word is exactly what the copy saw (closed and quiet), the guard is up and published AFTER the word was read (`untrusted`
/// says why not), no landing of ours wrote there lately (unless `allow_landed`) and the word has not moved by the time the
/// guard was looked at (`unmoved`). Everything else is the walk's take. The closures are asked in this order, one by one.
pub(crate) fn decide(
    verdict: Verdict,
    untrusted: impl FnOnce() -> Option<Why>,
    landed: impl FnOnce() -> bool,
    allow_landed: bool,
    unmoved: impl FnOnce() -> bool,
) -> Decision {
    match verdict {
        Verdict::Unknown => Decision::Fallback(Why::Unknown),
        Verdict::Changed | Verdict::Open => Decision::Take,
        Verdict::Unchanged => {
            if let Some(why) = untrusted() {
                return Decision::Fallback(why);
            }
            if !allow_landed && landed() {
                return Decision::Fallback(Why::Landed);
            }
            if !unmoved() {
                return Decision::Fallback(Why::Moved);
            }
            Decision::Skip
        }
    }
}

#[cfg(not(test))]
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

// (In the tests the decisions' counters are each thread's own, as the checks' of `shadow::skipcheck`.)
#[cfg(test)]
thread_local! {
    static COUNTS: std::cell::Cell<[u64; COUNTERS]> = const { std::cell::Cell::new([0; COUNTERS]) };
}

pub(crate) fn count(what: C) {
    count_at(what as usize, 1);
}

pub(crate) fn count_by(what: C, n: u64) {
    count_at(what as usize, n);
}

fn count_at(i: usize, n: u64) {
    #[cfg(not(test))]
    COUNTS[i].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    COUNTS.with(|c| {
        let mut all = c.get();
        all[i] += n;
        c.set(all);
    });
}

/// What this thread counted (tests).
#[cfg(test)]
thread_local! {
    /// The leads this thread saw, in words (the first few).
    static LEADS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A lead's numbers, kept for the test that asserts there is none.
#[cfg(test)]
pub(crate) fn note_lead(text: String) {
    LEADS.with(|l| {
        let mut l = l.borrow_mut();
        if l.len() < 6 {
            l.push(text);
        }
    });
}

#[cfg(test)]
pub(crate) fn leads_seen() -> Vec<String> {
    LEADS.with(|l| l.borrow().clone())
}

#[cfg(test)]
pub(crate) fn counted(what: C) -> u64 {
    COUNTS.with(|c| c.get()[what as usize])
}

/// What the table's own events count: the openers' and the askings', from any thread.
#[derive(Clone, Copy)]
enum T {
    Begin,
    End,
    Note,
    Told,
    /// A note found the block not open: the evidence of a write came after its bytes. Of a guarded view block, and of memory
    /// no guard covers (the kernel's write watch is all there is: not an unannounced writer, the only kind of announcement).
    SilentView,
    SilentOther,
}

const TABLE_COUNTERS: usize = T::SilentOther as usize + 1;

static EVENTS: [AtomicU64; TABLE_COUNTERS] = [const { AtomicU64::new(0) }; TABLE_COUNTERS];

fn table_count(what: T) {
    table_count_by(what, 1);
}

fn table_count_by(what: T, n: u64) {
    EVENTS[what as usize].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// The walk's decision against the epoch's verdict for one page (taken before: not a first take). `refresh`: the walk takes
/// it again; `landed`: it was put there by a landing of ours lately; `newer`: whether the journal has a note above the
/// copy's stamp now (asked only for a lead).
pub(crate) fn classify(
    verdict: Verdict,
    refresh: bool,
    landed: bool,
    newer: impl FnOnce() -> bool,
) -> C {
    match (verdict, refresh) {
        (Verdict::Unknown, _) => C::Unknown,
        (Verdict::Unchanged, false) => C::Same,
        (Verdict::Unchanged, true) => {
            if landed {
                C::WastedLanded
            } else {
                C::Wasted
            }
        }
        (Verdict::Changed, true) => {
            if landed {
                C::MovedLanded
            } else {
                C::Moved
            }
        }
        (Verdict::Changed, false) => {
            if newer() {
                C::LeadNewer
            } else {
                C::Lead
            }
        }
        (Verdict::Open, false) => C::OpenSkipped,
        (Verdict::Open, true) => C::OpenTaken,
    }
}

/// The verdict of a page of a span a lever or `nothing_new` left out.
pub(crate) fn classify_span(verdict: Verdict, newer: impl FnOnce() -> bool) -> C {
    match verdict {
        Verdict::Unknown => C::SpanUnknown,
        Verdict::Unchanged => C::SpanSame,
        Verdict::Open => C::SpanOpen,
        Verdict::Changed => {
            if newer() {
                C::SpanLeadNewer
            } else {
                C::SpanLead
            }
        }
    }
}

/// What one refresh (or one span) counted, put into the process's counters in one go: a page a walk looks at costs no atomic.
pub(crate) struct Tally(Option<[u64; COUNTERS]>);

// (By hand: `Default` is derived for arrays of 32 at most.)
impl Default for Tally {
    fn default() -> Self {
        Tally(Some([0; COUNTERS]))
    }
}

impl Tally {
    /// A tally that counts nothing and costs nothing (a refresh of a copy with the epochs off: no array to zero, no flush).
    pub(crate) const fn off() -> Self {
        Tally(None)
    }

    fn bump(&mut self, what: C, n: u64) {
        if let Some(all) = self.0.as_mut() {
            all[what as usize] += n;
        }
    }

    /// A page of the walk: its class, and the totals it belongs to.
    pub(crate) fn page(&mut self, what: C) {
        self.bump(what, 1);
        if what != C::Unknown {
            self.bump(C::Looked, 1);
        }
        if what == C::MovedLanded {
            self.bump(C::Moved, 1);
        }
        if what == C::WastedLanded {
            self.bump(C::Wasted, 1);
        }
    }

    /// A page the walk would take that the skip leaves to the take, for `why`.
    pub(crate) fn fallback(&mut self, why: Why) {
        self.bump(why.counter(), 1);
    }

    /// A page of a span left out.
    pub(crate) fn span_page(&mut self, what: C) {
        self.bump(what, 1);
        self.bump(C::SpanPages, 1);
    }

    pub(crate) fn add(&mut self, what: C, n: u64) {
        self.bump(what, n);
    }

    pub(crate) fn flush(self) {
        if let Some(all) = self.0 {
            for (i, &n) in all.iter().enumerate() {
                if n != 0 {
                    count_at(i, n);
                }
            }
        }
    }
}

/// The frame line: the table's events and the shadow's counts, per frame. Nothing is printed while nothing was counted.
#[cfg(test)]
pub(crate) fn line(_frames: f64) {}

#[cfg(not(test))]
pub(crate) fn line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !enabled() {
        return;
    }
    let n: [u64; COUNTERS] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let t: [u64; TABLE_COUNTERS] = std::array::from_fn(|i| EVENTS[i].swap(0, Relaxed));
    if n.iter().chain(t.iter()).all(|&x| x == 0) {
        return;
    }
    let per = |x: u64| x as f64 / frames;
    let c = |what: C| n[what as usize];
    let looked = c(C::Looked).max(1) as f64;
    tracing::info!(
        "SPINE S1 epochs (VICTORY_EPOCHS=1, shadow), per frame, whole 64 KiB pages the walk looked at: {:.0} with a verdict ({:.0} first takes, {:.0} partial, {:.0} with no entry of the epoch's); AGREE: {:.0} unchanged and skipped, {:.0} changed and taken ({:.0} of them landed by us lately); EPOCH-SAYS-CHANGED-BUT-SKIPPED {:.0} (journal says nothing above the copy's stamp: a lead, must be 0) + {:.0} (the journal has a note by now: the next asking's); CURRENT-REFRESHED-BUT-EPOCH-UNCHANGED (wasted) {:.0} ({:.1} % of the pages looked at, {:.0} of them landed by us lately); open only (a store after the asking): {:.0} skipped, {:.0} taken; torn takes (a writer in the window) {:.0} of {:.0} pages taken; left-out spans and nothing_new skips: {:.0} spans, {:.0} pages: {:.0} unchanged, {:.0} open, {:.0} LEAD (must be 0) + {:.0} newer, {:.0} no entry, {:.0} busy, {:.2} ms of all threads looking at them; REFRESH_CHECK stale blocks the epoch had not seen: {} UNSEEN (the kill line: must be 0), {} seen; table: {:.0} begins, {:.0} guards back up, {:.0} journal notes, {:.0} announced writes, silent writes (evidence after the bytes): {:.0} of guarded view blocks, {:.0} of memory no guard covers",
        per(c(C::Looked)),
        per(c(C::First)),
        per(c(C::Partial)),
        per(c(C::Unknown)),
        per(c(C::Same)),
        per(c(C::Moved)),
        per(c(C::MovedLanded)),
        per(c(C::Lead)),
        per(c(C::LeadNewer)),
        per(c(C::Wasted)),
        100.0 * c(C::Wasted) as f64 / looked,
        per(c(C::WastedLanded)),
        per(c(C::OpenSkipped)),
        per(c(C::OpenTaken)),
        per(c(C::Torn)),
        per(c(C::Taken)),
        per(c(C::Spans)),
        per(c(C::SpanPages)),
        per(c(C::SpanSame)),
        per(c(C::SpanOpen)),
        per(c(C::SpanLead)),
        per(c(C::SpanLeadNewer)),
        per(c(C::SpanUnknown)),
        per(c(C::SpanBusy)),
        per(c(C::SpanNs)) / 1e6,
        c(C::Unseen),
        c(C::Seen),
        per(t[T::Begin as usize]),
        per(t[T::End as usize]),
        per(t[T::Note as usize]),
        per(t[T::Told as usize]),
        per(t[T::SilentView as usize]),
        per(t[T::SilentOther as usize]),
    );
    let mode = skip_mode();
    if mode > 0 {
        let skipped = c(C::SkipPages) as f64 * crate::watch::PAGE as f64;
        // (The price of a byte: the wall of the takes over the bytes they took, on this run; an estimate of the wall a skipped page
        // would have cost the refresh, not a measure of the frame.)
        let ns_per_byte = c(C::TakeNs) as f64 / c(C::TakeBytes).max(1) as f64;
        let audited = c(C::AuditPages);
        let verified = c(C::VerifyPages);
        tracing::info!(
            "SPINE S2 skip (VICTORY_SPINE_SKIP={mode}{}, verify 1 in {}), per frame: {:.0} blocks skipped = {:.2} MB not refreshed, EST {:.2} ms saved ({:.3} ns a byte taken, {:.2} MB taken); fallbacks to the full refresh: {:.0} no entry (another road advanced the stamp), {:.0} no guard / not published, {:.0} kernel write or remap in flight, {:.0} landed lately, {:.0} word moved; AUDIT (mode 2): {:.0} blocks the skip would have left, {:.0} WOULD-BE-WRONG (a difference with the word and the guard unmoved that no note of the journal explained within 2 frames: must be 0), {:.0} explained by a note (a landing beside the guards or a DirectStorage page write, announced after its bytes: benign), {:.0} raced (no verdict), {:.0} unreadable; VERIFY (mode 1, one skipped page in N compared in place): {:.0} compared, {:.0} WOULD-BE-WRONG (must be 0), {:.0} explained, {:.0} raced, {:.0} unreadable; {:.0} differences dropped before they were explained",
            if skip_landed() {
                ", landed allowed"
            } else {
                ""
            },
            skip_verify(),
            per(c(C::SkipPages)),
            per(skipped as u64) / 1e6,
            per(skipped as u64) * ns_per_byte / 1e6,
            ns_per_byte,
            per(c(C::TakeBytes)) / 1e6,
            per(c(C::FbUnknown)),
            per(c(C::FbNoGuard)),
            per(c(C::FbKernel)),
            per(c(C::FbLanded)),
            per(c(C::FbMoved)),
            per(audited),
            c(C::AuditWrong) as f64 / frames,
            per(c(C::AuditExplained)),
            per(c(C::AuditRaced)),
            per(c(C::AuditUnread)),
            per(verified),
            c(C::VerifyWrong) as f64 / frames,
            per(c(C::VerifyExplained)),
            per(c(C::VerifyRaced)),
            per(c(C::VerifyUnread)),
            per(c(C::PendingLost)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    /// A table of 4 pieces (1 GiB of address space).
    fn table() -> Arc<Table<4>> {
        Arc::new(Table::new())
    }

    #[test]
    fn a_block_nobody_touched_is_quiet_and_a_begin_opens_it_until_the_guard_is_back() {
        let t = table();
        assert_eq!(t.sample(7), Sample(0));
        assert!(!t.sample(7).open());
        t.begin(7);
        assert!(t.sample(7).open());
        // Two writers: the guard coming back covers both, a bump of the second does not flip a parity back.
        t.begin(7);
        assert!(t.sample(7).open());
        assert!(t.end(7));
        let s = t.sample(7);
        assert!(!s.open());
        assert_eq!((s.begun(), s.closed()), (2, 2));
        // A guard back with nothing open is not an event.
        assert!(!t.end(7));
        assert!(!t.end(123_456));
    }

    #[test]
    fn a_note_closes_memory_with_no_guard_at_once_and_not_a_block_opened_since_it_was_looked_at() {
        let t = table();
        // A write nobody announced: found by the kernel's bits.
        let before = t.sample(9);
        assert!(t.noted(9, before, true), "not open before: silent");
        let s = t.sample(9);
        assert!(!s.open());
        assert_eq!(s.begun(), 1);
        // A store that opened the block between the look and the note: the note does not close what it did not see.
        let before = t.sample(9);
        t.begin(9);
        t.noted(9, before, true);
        assert!(t.sample(9).open());
        // An unsettled note (the guard is not up): open until the asking's `end`.
        let before = t.sample(10);
        assert!(t.noted(10, before, false));
        assert!(t.sample(10).open());
        assert!(t.end(10));
        assert!(!t.sample(10).open());
        assert_eq!(
            t.told_range(100 * BLOCK + 5, 3 * BLOCK, |block| block != 102),
            4
        );
        assert!(!t.sample(101).open());
        assert_eq!(t.sample(101).begun(), 1);
        // A block with a guard stays open until the asking puts the guard back.
        assert!(t.sample(102).open());
        assert!(t.end(102));
    }

    #[test]
    fn what_a_copy_saw_is_compared_by_the_closed_number_and_a_copy_taken_while_open_is_always_changed()
     {
        let t = table();
        let mut seen = Seen::default();
        seen.fit(3);
        // Page 0: taken at a quiet block.
        seen.record(0, 10, t.sample(50));
        assert_eq!(seen.judge(0, 10, t.sample(50)), Verdict::Unchanged);
        // Another road advanced the copy's stamp: no verdict.
        assert_eq!(seen.judge(0, 11, t.sample(50)), Verdict::Unknown);
        assert_eq!(seen.judge(1, 0, t.sample(50)), Verdict::Unknown);
        // A store: open, as the copy saw it until the guard is back, then changed.
        t.begin(50);
        assert_eq!(seen.judge(0, 10, t.sample(50)), Verdict::Open);
        t.end(50);
        assert_eq!(seen.judge(0, 10, t.sample(50)), Verdict::Changed);
        // Page 1: taken while open: changed whatever comes.
        t.begin(51);
        seen.record(1, 12, t.sample(51));
        assert_eq!(seen.entry(1), Some((12, NONE)));
        assert_eq!(seen.judge(1, 12, t.sample(51)), Verdict::Changed);
        t.end(51);
        assert_eq!(seen.judge(1, 12, t.sample(51)), Verdict::Changed);
        // A retake at the closed block is unchanged again.
        seen.record(1, 13, t.sample(51));
        assert_eq!(seen.judge(1, 13, t.sample(51)), Verdict::Unchanged);
    }

    #[test]
    fn the_verdict_against_the_walk_makes_the_counts() {
        let all = [
            C::Wasted,
            C::Moved,
            C::Looked,
            C::Lead,
            C::LeadNewer,
            C::Unknown,
            C::SpanPages,
            C::SpanLead,
        ];
        let before = all.map(counted);
        let no = || false;
        let mut tally = Tally::default();
        for (verdict, refresh, landed, newer, expect) in [
            (Verdict::Unchanged, false, false, false, C::Same),
            (Verdict::Unchanged, true, false, false, C::Wasted),
            (Verdict::Unchanged, true, true, false, C::WastedLanded),
            (Verdict::Changed, true, false, false, C::Moved),
            (Verdict::Changed, true, true, false, C::MovedLanded),
            (Verdict::Changed, false, false, false, C::Lead),
            (Verdict::Changed, false, false, true, C::LeadNewer),
            (Verdict::Open, false, false, false, C::OpenSkipped),
            (Verdict::Open, true, false, false, C::OpenTaken),
            (Verdict::Unknown, true, false, false, C::Unknown),
        ] {
            let got = classify(verdict, refresh, landed, || newer);
            assert_eq!(got, expect, "{verdict:?} refresh {refresh}");
            tally.page(got);
        }
        let _ = no;
        tally.span_page(classify_span(Verdict::Changed, || false));
        tally.span_page(classify_span(Verdict::Unchanged, || false));
        tally.flush();
        // The landed ones count in the whole too.
        let after = all.map(counted);
        let got: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(got, [2, 2, 9, 1, 1, 1, 2, 1]);
    }

    /// The seqlock's one-generation property: a writer puts one generation number in every word of a block between its
    /// `begin` and its `end`, and the guard comes back only when it is done; a taker that samples the word (closed), reads
    /// the whole block and finds it quiet (not open, `closed` the same) never holds words of two generations. Three writers
    /// at once, two takers.
    #[test]
    fn a_taker_that_finds_the_block_quiet_before_and_after_its_read_holds_one_generation() {
        const WORDS: usize = 512;
        let t = table();
        let block = 77usize;
        let words: Arc<Vec<AtomicU64>> = Arc::new((0..WORDS).map(|_| AtomicU64::new(0)).collect());
        // The "guard": writers take it one at a time, as the title's stores into one guarded block do; the epoch does not
        // know of it.
        let writing = Arc::new(std::sync::Mutex::new(0u64));
        let stop = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        for _ in 0..3 {
            let (t, words, writing, stop) =
                (t.clone(), words.clone(), writing.clone(), stop.clone());
            threads.push(std::thread::spawn(move || {
                let mut done = 0u64;
                while !stop.load(SeqCst) {
                    {
                        let mut generation = writing.lock().unwrap();
                        *generation += 1;
                        // Before the first word is changed.
                        t.begin(block);
                        for w in words.iter() {
                            w.store(*generation, SeqCst);
                        }
                        // The asking: the guard goes back, the block is published, and every begin is covered, whether
                        // another writer began again meanwhile or not (the second begin leaves it open).
                        t.end(block);
                    }
                    done += 1;
                    // (Quiet stretches between the stores, for the takers to be accepted in.)
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                done
            }));
        }
        let torn = Arc::new(AtomicU64::new(0));
        let accepted = Arc::new(AtomicU64::new(0));
        let mut takers = Vec::new();
        for _ in 0..2 {
            let (t, words, stop, torn, accepted) = (
                t.clone(),
                words.clone(),
                stop.clone(),
                torn.clone(),
                accepted.clone(),
            );
            takers.push(std::thread::spawn(move || {
                while !stop.load(SeqCst) {
                    let first = t.sample(block);
                    let read: Vec<u64> = words.iter().map(|w| w.load(SeqCst)).collect();
                    let second = t.sample(block);
                    if first.open() || second != first {
                        continue;
                    }
                    accepted.fetch_add(1, SeqCst);
                    if read.iter().any(|&w| w != read[0]) {
                        torn.fetch_add(1, SeqCst);
                    }
                }
            }));
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        stop.store(true, SeqCst);
        let written: u64 = threads.into_iter().map(|h| h.join().unwrap()).sum();
        takers.into_iter().for_each(|h| h.join().unwrap());
        assert!(written > 10, "the writers wrote {written} generations");
        assert_eq!(
            torn.load(SeqCst),
            0,
            "a block found quiet before and after the read was torn ({} accepted)",
            accepted.load(SeqCst)
        );
        // (The takers accepted some, or the test says nothing.)
        assert!(accepted.load(SeqCst) > 0, "no read was ever accepted");
    }

    /// Many threads bump and close the same blocks and notes come in: the counts stay whole (no lost begin: `begun` is the
    /// number of events), and a block with no event after the last `end` is quiet.
    #[test]
    fn concurrent_begins_and_notes_lose_no_event() {
        let t = table();
        let mut threads = Vec::new();
        for k in 0..6usize {
            let t = t.clone();
            threads.push(std::thread::spawn(move || {
                for i in 0..2000usize {
                    let block = 5 + (i + k) % 3;
                    match (i + k) % 4 {
                        0 | 1 => t.begin(block),
                        2 => {
                            t.end(block);
                        }
                        _ => {
                            let before = t.sample(block);
                            t.noted(block, before, i % 2 == 0);
                        }
                    }
                }
            }));
        }
        threads.into_iter().for_each(|h| h.join().unwrap());
        // Events: begins and notes each add one to `begun`.
        let begun: u32 = (5..8).map(|b| t.sample(b).begun()).sum();
        let expected: u32 = (0..6usize)
            .map(|k| {
                (0..2000usize)
                    .filter(|i| matches!((i + k) % 4, 0 | 1 | 3))
                    .count() as u32
            })
            .sum();
        assert_eq!(begun, expected);
        for b in 5..8 {
            t.end(b);
            assert!(!t.sample(b).open());
        }
    }
}

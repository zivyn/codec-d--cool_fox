//! SPINE S2 (`VICTORY_SPINE_SKIP=1`, off; `=2` audit): the part of the skip that reads a copy's own bytes. The decision is
//! [`crate::epoch::decide`], taken in `Shadow::copy_stale`; the writers, the safety argument and the pilot plan are in
//! `tasks\spine2.md` of the work notes.
//!
//! A compare of the copy with title memory (the audit of `=2` before the take, the sampled verify of `=1` after the skip) that finds
//! a difference with the word and the guard unmoved is not judged at once: some writers announce after their bytes (a landing
//! beside the guards, a DirectStorage page write through our own view), so the difference may be a write whose note is a job away.
//! It is kept, and two frames later (and after a later asking) the journal is asked: a note above the decision's asking for the
//! block or any view of its page EXPLAINS it (benign: the next asking would have taken it), no note makes it WRONG (a writer nobody
//! announced, in a window of two frames). The strict check judges the same way (`confirm_pending`).

use super::{PAGE, Shadow};
use crate::epoch::{self, C, Sample, Tally};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Which compare found it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// `=2`: before the take; the copy is healed by it.
    Audit,
    /// `=1`: after the skip's bookkeeping; the copy keeps what it holds.
    Verify,
}

impl Kind {
    fn counters(self) -> (C, C, C, C, C) {
        match self {
            Kind::Audit => (
                C::AuditPages,
                C::AuditUnread,
                C::AuditRaced,
                C::AuditWrong,
                C::AuditExplained,
            ),
            Kind::Verify => (
                C::VerifyPages,
                C::VerifyUnread,
                C::VerifyRaced,
                C::VerifyWrong,
                C::VerifyExplained,
            ),
        }
    }
}

/// A difference found in a quiet window, waiting for its explanation.
struct Pending {
    kind: Kind,
    /// The thread that found it (in the tests, which count on their own thread, only that one judges it).
    thread: std::thread::ThreadId,
    copy: u64,
    copy_start: usize,
    page: usize,
    /// The asking the decision was made under, and the last asking made when it was found.
    now: u64,
    asked: u64,
    frame: u64,
    first_difference: usize,
    begun: u32,
    closed: u32,
    on_the_card: bool,
    /// The detail of the block when it was found (for the first ones; empty after).
    detail: String,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
static WAITING: AtomicUsize = AtomicUsize::new(0);
/// Differences kept at most; the oldest are dropped past this.
const MOST: usize = 4096;
/// Frames a difference waits for a note before it is judged, and the frames after which one that could not be judged is dropped.
const DUE: u64 = 2;
const EXPIRES: u64 = 64;

/// Judges the differences that have waited two frames (and for which a later asking has been made): called at the head of
/// `copy_stale`, before any lock of a copy is taken. Takes the journal only.
pub(super) fn resolve() {
    if WAITING.load(Relaxed) == 0 {
        return;
    }
    let (frame, asked) = (crate::frame::current(), crate::watch::asked_so_far());
    let due: Vec<Pending> = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let mut due = Vec::new();
        let mut i = 0;
        while i < pending.len() {
            if cfg!(test) && pending[i].thread != std::thread::current().id() {
                i += 1;
                continue;
            }
            let age = frame.saturating_sub(pending[i].frame);
            if age > EXPIRES {
                epoch::count(C::PendingLost);
                pending.swap_remove(i);
            } else if age >= DUE && asked > pending[i].asked {
                due.push(pending.swap_remove(i));
            } else {
                i += 1;
            }
        }
        WAITING.store(pending.len(), Relaxed);
        due
    };
    for p in due {
        let (_, _, _, wrong, explained) = p.kind.counters();
        let noted = crate::watch::journal_written(p.page) > p.now
            || crate::inplace::pages_of(p.page * PAGE)
                .iter()
                .any(|&view| crate::watch::journal_written(view / PAGE) > p.now);
        if noted {
            epoch::count(explained);
            continue;
        }
        epoch::count(wrong);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let said = SAID.fetch_add(1, Relaxed) + 1;
        if said > 16 && !said.is_power_of_two() {
            continue;
        }
        let journal = crate::watch::journal_written(p.page);
        tracing::warn!(
            said,
            mode = if p.kind == Kind::Audit { "audit (=2)" } else { "verify (=1)" },
            copy = p.copy,
            copy_start = format_args!("{:#x}", p.copy_start),
            block = format_args!("{:#x}", p.page),
            first_difference = format_args!("{:#x}", p.first_difference),
            asking = p.now,
            journal,
            found_in_frame = p.frame,
            judged_in_frame = frame,
            begun = p.begun,
            closed = p.closed,
            on_the_card = p.on_the_card,
            detail = %p.detail,
            "SPINE S2: a block the skip leaves (or would leave) alone differs from title memory with the epoch word unmoved and the guard up, and no note of the journal came for it in two frames: a writer nobody announced (VICTORY_SPINE_SKIP; a skip here leaves the copy stale)"
        );
    }
}

impl Shadow {
    /// The bytes of the 64 KiB block `page` that the copy holds: the block clipped to the copy (the first and the last block of a
    /// copy that does not start or end on a 64 KiB boundary are whole for the walk, and are held in part).
    fn held_part(&self, page: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        ((page * PAGE).max(start), ((page + 1) * PAGE).min(end))
    }

    /// The compare of the block `page` (the decision said the copy holds it as title memory has it; `word` is the epoch word the
    /// decision read, `held` the stamp the copy holds it by, `now` the asking): `Kind::Audit` (`=2`, before the take) or
    /// `Kind::Verify` (`=1`, after the skip). The compare counts only if the word is the same afterwards and the guard is still
    /// up and published: then no announced writer was in the window. A difference is kept for its explanation (see the module).
    /// Called inside `copy_stale`, with the copy's lock held: nothing here takes it, and a tracing field must not either, CRASH56.
    pub(super) fn spine_judge(
        &self,
        kind: Kind,
        page: usize,
        word: Sample,
        held: u64,
        now: u64,
        tally: &mut Tally,
    ) {
        let (pages, unread, raced, ..) = kind.counters();
        tally.add(pages, 1);
        let (from, to) = self.held_part(page);
        if from >= to {
            return;
        }
        let Some(differ) = self.differs_at(from, to) else {
            tally.add(unread, 1);
            return;
        };
        let Some(at) = differ else {
            // Equal: a skip is right.
            return;
        };
        if epoch::sample(page) != word || crate::watch::epoch_untrusted(page).is_some() {
            tally.add(raced, 1);
            return;
        }
        static FOUND: AtomicU64 = AtomicU64::new(0);
        let found = FOUND.fetch_add(1, Relaxed) + 1;
        let detail = if found <= 64 || found.is_power_of_two() {
            let held = format!("Some({held})");
            format!(
                "{}; owed landing in the block {}",
                self.stale_detail_held(page * PAGE, &held),
                crate::land::owed::owed_in(page * PAGE, PAGE)
            )
        } else {
            String::new()
        };
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if pending.len() >= MOST {
            pending.swap_remove(0);
            epoch::count(C::PendingLost);
        }
        pending.push(Pending {
            kind,
            thread: std::thread::current().id(),
            copy: self.id,
            copy_start: self.start as usize,
            page,
            now,
            asked: crate::watch::asked_so_far(),
            frame: crate::frame::current(),
            first_difference: at,
            begun: word.begun(),
            closed: word.closed(),
            on_the_card: self.card.is_some(),
            detail,
        });
        WAITING.store(pending.len(), Relaxed);
    }

    /// The address of the first byte of `[at, end)` (inside the copy and one block) where the copy differs from title memory:
    /// `Some(None)` if they are equal, `None` if title memory cannot be read.
    fn differs_at(&self, at: usize, end: usize) -> Option<Option<usize>> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        debug_assert!(at >= self.start as usize && end <= (self.start + self.len) as usize);
        let n = end - at;
        // SAFETY: `[at, end)` is inside the copy (`held_part` clips the block to it), so these bytes are inside the copy's mapping.
        let copy = unsafe {
            std::slice::from_raw_parts(self.data.add(at - self.start as usize).cast_const(), n)
        };
        TITLE.with(|title| {
            let mut title = title.borrow_mut();
            title.resize(n, 0);
            if !crate::host::read_into(at as *const u8, &mut title[..n]) {
                return None;
            }
            Some((copy != &title[..n]).then(|| {
                at + copy
                    .iter()
                    .zip(title.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0)
            }))
        })
    }
}

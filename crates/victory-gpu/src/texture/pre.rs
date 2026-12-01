//! `VICTORY_BAKE_DETILE_PAR=<n>` (see [`crate::bake_pre`]): the detile of a bake's staging buffers on the threads that record
//! them, and the check of it at the submission.
//!
//! A staging buffer recorded for a decoration bake (`BAKING`) used to be read and detiled when the chunk's list was submitted
//! (`Staging::refresh`, on the submitting thread and its kept threads). With the switch, the thread that has just recorded the
//! upload (a shard of the pass, or the flush) reads the title memory and detiles it ([`Staging::pre_detile`]) and notes the
//! digest it detiled ([`Last::pre`]). The submission's refresh then does not detile: it reads the memory again, takes its
//! digest and, when that is the digest noted, leaves the buffer as it is, because the detile is a pure function of the bytes
//! read and the plan they were read by ([`Staging::verify_pre`]); when the memory changed (or is not all mapped any more) it
//! goes the way it always did. The title memory a bake shows is therefore the memory at the submission, as before; only the
//! detile moved.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Digest, Staging, committed, digest, ranges, through_copy, waited};

thread_local! {
    /// The staging buffers this thread's recordings deferred for a submission since [`Collecting::begin`].
    static COLLECT: RefCell<Option<Vec<Arc<Staging>>>> = const { RefCell::new(None) };
}

/// While it lives, the uploads this thread records for a bake note their staging buffers ([`note`]).
pub(crate) struct Collecting;

impl Collecting {
    pub(crate) fn begin() -> Self {
        COLLECT.with(|c| *c.borrow_mut() = Some(Vec::new()));
        Collecting
    }

    /// The staging buffers noted so far, in the order of the recordings.
    pub(crate) fn take(&self) -> Vec<Arc<Staging>> {
        COLLECT.with(|c| {
            c.borrow_mut()
                .as_mut()
                .map(std::mem::take)
                .unwrap_or_default()
        })
    }
}

impl Drop for Collecting {
    fn drop(&mut self) {
        COLLECT.with(|c| *c.borrow_mut() = None);
    }
}

/// A recording deferred `staging` for the submission: noted when this thread is collecting.
pub(super) fn note(staging: &Arc<Staging>) {
    COLLECT.with(|c| {
        if let Some(list) = c.borrow_mut().as_mut() {
            list.push(staging.clone());
        }
    });
}

/// Since the start: microseconds, textures and bytes of title memory detiled ahead of the submission, on the workers; and what
/// the submission's check of them did: microseconds, how many it found unchanged, how many it had to detile again.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// `[ahead us, ahead textures, ahead bytes, check us, check unchanged, check changed, left to the submission because
/// the texture had been uploaded already]` since the start.
pub(crate) fn stats() -> [u64; 7] {
    std::array::from_fn(|i| STATS[i].load(Relaxed))
}

/// What the check of a texture detiled ahead finds, given the digest noted and the one of the memory now.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Check {
    /// The memory is what was detiled: the staging buffer stands.
    Unchanged,
    /// The memory changed since: detile it again.
    Changed,
}

/// What a worker noted when it detiled a texture ahead: the digest of the memory, and what the recording had decided about
/// the levels (`rec_mask`, `rec_judged`: a later recording of the same texture may change them before the submission, and
/// the detile that stands must be the one the later mask asks for), and whether the write watch (not the digest) judges it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Noted {
    digest: Digest,
    mask: u32,
    judged: [u64; 2],
    watched: bool,
}

pub(super) fn check_of(noted: &Noted, now: &Noted) -> Check {
    if noted.digest == now.digest && noted.mask == now.mask && noted.judged == now.judged {
        Check::Unchanged
    } else {
        Check::Changed
    }
}

/// Detiles the staging buffers of `list` here, one after the other (a shard's thread does its own textures; the flush fans
/// them out, [`crate::bake_pre::fan_out`]).
pub(crate) fn detile_here(list: &[Arc<Staging>]) {
    for staging in list {
        staging.pre_detile();
    }
}

/// [`Staging::pre_detile`] of one staging buffer (for the fan-out).
pub(crate) fn detile_one(staging: &Arc<Staging>) -> bool {
    staging.pre_detile()
}

impl Staging {
    /// Reads the title memory of a texture recorded for a bake and detiles it into the staging buffer, noting the digest of
    /// what was read ([`Last::pre`]) for the check at the submission. Does nothing (and leaves everything to the
    /// submission's refresh, as it was) for a texture that was not recorded for a bake, whose memory is not all mapped, or
    /// whose digest is the one it was last detiled from (the refresh at submission goes its way then). Returns whether it
    /// detiled.
    pub(super) fn pre_detile(&self) -> bool {
        // A texture that a submitted list has uploaded may have a copy of its buffer still queued or running (a chunk that
        // was sent and not waited for): writing the buffer now would feed that copy bytes of two detiles. Its refresh stays at
        // the submission, which settles the flights first, as it always did. The first upload of a texture (the bulk of a
        // bake) has no such copy.
        if self.uploaded.load(Relaxed) {
            STATS[6].fetch_add(1, Relaxed);
            return false;
        }
        if !self.exact.load(Relaxed) || through_copy() {
            return false;
        }
        let began = std::time::Instant::now();
        let (size, start) = (self.read, self.memory as usize);
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let alone = self.once.load(Relaxed);
        // What the refresh does before it reads: asks the write watch (or the guard of view memory), so that a write after
        // this point is seen by the next one.
        let asked = if alone {
            None
        } else {
            waited(1, || {
                crate::watch::writes(start, start + size, false)
                    .or_else(|| crate::watch::writes(start, start + size, true))
            })
        };
        // The memory is held still while it is read (see `Staging::refresh_timed`).
        let _mapped = waited(2, || crate::watch::title_memory_reading_of(start, size));
        let plan = self.ranged_plan();
        if !committed(self.memory, size) {
            return false;
        }
        let read_bytes = plan.as_ref().map_or(size, |plan| plan.bytes);
        // SAFETY: committed memory of the texture's layout size, held committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = match &plan {
            Some(plan) => ranges::digest_ranges(tiled, &plan.ranges, plan.held),
            None => digest(tiled),
        };
        if last.hash == Some(hash) {
            return false;
        }
        let watched = asked.is_some();
        if let Some((now, _)) = asked {
            last.asked = now;
        }
        // (The watch path never kept a hash: a write-watched texture is judged by the watch, not by a digest it would
        // otherwise compare with later.)
        if !watched {
            last.hash = Some(hash);
        }
        // The recording's verdicts as the detile reads them, noted with the digest.
        let noted = self.noted(hash, watched);
        self.detile_with(tiled, plan.as_ref());
        last.pre = Some(noted);
        STATS[0].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        STATS[1].fetch_add(1, Relaxed);
        STATS[2].fetch_add(read_bytes as u64, Relaxed);
        true
    }

    /// The digest `hash` of the memory with the recording's verdicts as they are now.
    fn noted(&self, hash: Digest, watched: bool) -> Noted {
        Noted {
            digest: hash,
            mask: self.rec_mask.load(Relaxed),
            judged: [
                self.rec_judged[0].load(Relaxed),
                self.rec_judged[1].load(Relaxed),
            ],
            watched,
        }
    }

    /// The refresh of a bake's texture at the submission, when a worker detiled it ahead (`was`: the digest it noted): the
    /// memory is read again and, if it is what was detiled, the staging buffer stands; else it is detiled again. `None`: the
    /// memory is not all mapped now, and the refresh goes the way it always did.
    pub(super) fn verify_pre(&self, last: &mut super::Last, was: Noted) -> Option<usize> {
        let began = std::time::Instant::now();
        let (size, start) = (self.read, self.memory as usize);
        let _mapped = waited(2, || crate::watch::title_memory_reading_of(start, size));
        let plan = self.ranged_plan();
        if !committed(self.memory, size) {
            return None;
        }
        let read_bytes = plan.as_ref().map_or(size, |plan| plan.bytes);
        // SAFETY: as in `pre_detile`.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = match &plan {
            Some(plan) => ranges::digest_ranges(tiled, &plan.ranges, plan.held),
            None => digest(tiled),
        };
        let now = self.noted(hash, was.watched);
        match check_of(&was, &now) {
            Check::Unchanged => {
                // (What a detile leaves: the buffer is newer than the host copy's last upload.)
                self.dirty.store(true, Relaxed);
                STATS[4].fetch_add(1, Relaxed);
            }
            Check::Changed => {
                if !was.watched {
                    last.hash = Some(hash);
                }
                self.detile_with(tiled, plan.as_ref());
                STATS[5].fetch_add(1, Relaxed);
            }
        }
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        Some(read_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_check_leaves_a_buffer_whose_memory_has_the_digest_that_was_detiled_and_redoes_any_other()
    {
        let note = |bytes: &[u8], mask: u32, judged: [u64; 2]| Noted {
            digest: digest(bytes),
            mask,
            judged,
            watched: false,
        };
        let a = note(&[1, 2, 3, 4], 0xf, [0, 4]);
        assert_eq!(
            check_of(&a, &note(&[1, 2, 3, 4], 0xf, [0, 4])),
            Check::Unchanged
        );
        assert_eq!(
            check_of(&a, &note(&[1, 2, 3, 5], 0xf, [0, 4])),
            Check::Changed
        );
        // A later recording that changed the levels it takes: the detile that stands is not the one it asks for.
        assert_eq!(
            check_of(&a, &note(&[1, 2, 3, 4], 0x7, [0, 4])),
            Check::Changed
        );
        assert_eq!(
            check_of(&a, &note(&[1, 2, 3, 4], 0xf, [1, 4])),
            Check::Changed
        );
    }

    #[test]
    fn a_thread_notes_the_staging_buffers_only_while_it_collects_and_each_thread_has_its_own() {
        // (No staging buffer can be made without a card: the list itself is what is checked.)
        COLLECT.with(|c| assert!(c.borrow().is_none()));
        let collecting = Collecting::begin();
        COLLECT.with(|c| assert!(c.borrow().as_ref().is_some_and(Vec::is_empty)));
        assert!(collecting.take().is_empty());
        let other = std::thread::spawn(|| COLLECT.with(|c| c.borrow().is_none()))
            .join()
            .unwrap();
        assert!(other, "another thread is not collecting");
        drop(collecting);
        COLLECT.with(|c| assert!(c.borrow().is_none()));
    }
}

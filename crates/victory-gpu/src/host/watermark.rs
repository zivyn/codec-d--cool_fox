//! The mark of finished submission numbers ([`crate::host::submissions`], `FINISHED`): every number up to it is over.
//!
//! A number is taken when a submission's stage A takes it (`STARTED`), which is not always the order the lane sends in: an entry
//! the window numbered ahead, or one `victory-front` did, waits to be taken by the lane while the lane may send another first
//! (an entry nobody prepared takes a later number), and prepared work that met another submission is parked for its own turn.
//! `FINISHED` was the number of the last flight landed, a plain store: it said "everything up to M finished" while entries
//! numbered below M were not sent. What waits for a number to be over (retired objects freed by number, descriptor slot flips
//! that apply once the upload before them ran, the lifetimes sweep, a present's list reused) would then free or apply early.
//!
//! Here a number is *finished* when its flight landed, or when what was prepared for it was given up (its [`Front`] dropped
//! without being sent). The mark is the largest `m` with every number `1..=m` finished: it rises when the hole below it is
//! filled, never otherwise, and never falls.
//!
//! A hole that is never filled (a bug: a number nobody finishes) would stop the mark for good. After [`HOLE_MOST`] numbers
//! finished above the first hole the hole is given up with a warning, which is the old rule's risk for that one number and no
//! more: a frozen mark would stop every descriptor flip.
//!
//! [`Front`]: super::front::Front

use super::*;

/// The most numbers finished above the first one that is not before that one is given up.
pub(super) const HOLE_MOST: usize = 1024;

struct Inner {
    /// Every number up to it is finished.
    base: u64,
    /// Finished numbers above `base + 1` (the first number not finished is `base + 1`), sorted, each once.
    above: Vec<u64>,
    /// Since the last frame line: numbers given up, holes given up, the most numbers waiting above a hole.
    abandoned: u64,
    forced: u64,
    most: usize,
}

pub(super) struct Marks {
    inner: Mutex<Inner>,
}

/// What the frame line says: numbers given up unsent, holes given up for a bug, the most numbers that stood finished above a hole.
pub(super) struct Counts {
    pub(super) abandoned: u64,
    pub(super) forced: u64,
    pub(super) most: usize,
}

impl Marks {
    pub(super) const fn new() -> Marks {
        Marks { inner: Mutex::new(Inner { base: 0, above: Vec::new(), abandoned: 0, forced: 0, most: 0 }) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// These numbers are finished (flown and landed). The mark afterwards.
    pub(super) fn finish_all(&self, numbers: &[u64]) -> u64 {
        let mut inner = self.lock();
        for &number in numbers {
            inner.add(number);
        }
        inner.advance()
    }

    /// This number is given up: what was prepared for it was never sent (and never will be). The mark afterwards.
    pub(super) fn abandon(&self, number: u64) -> u64 {
        let mut inner = self.lock();
        inner.abandoned += 1;
        inner.add(number);
        inner.advance()
    }

    /// The mark now.
    #[cfg(test)]
    pub(super) fn mark(&self) -> u64 {
        self.lock().base
    }

    /// Whether this number is finished (under the mark, or above a hole).
    #[cfg(test)]
    pub(super) fn is_finished(&self, number: u64) -> bool {
        let inner = self.lock();
        number <= inner.base || inner.above.binary_search(&number).is_ok()
    }

    /// How many numbers stand finished above the first one that is not.
    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.lock().above.len()
    }

    /// The counts since the last call, for the frame line.
    pub(super) fn counts(&self) -> Counts {
        let mut inner = self.lock();
        let counts = Counts { abandoned: inner.abandoned, forced: inner.forced, most: inner.most };
        inner.abandoned = 0;
        inner.forced = 0;
        inner.most = inner.above.len();
        counts
    }
}

impl Inner {
    fn add(&mut self, number: u64) {
        if number <= self.base {
            return;
        }
        if let Err(at) = self.above.binary_search(&number) {
            self.above.insert(at, number);
        }
    }

    /// Moves the mark over the numbers that are finished in a row, and gives up a hole that has waited too long.
    fn advance(&mut self) -> u64 {
        self.most = self.most.max(self.above.len());
        if self.above.len() > HOLE_MOST {
            let first = self.above[0];
            self.forced += 1;
            if self.forced == 1 || self.forced.is_power_of_two() {
                tracing::warn!(
                    "{} submission numbers finished above number {}, which never did: the mark is moved over it (a submission prepared ahead was lost, number {} of such holes)",
                    self.above.len(),
                    self.base + 1,
                    self.forced
                );
            }
            self.base = first - 1;
        }
        let mut run = 0;
        while run < self.above.len() && self.above[run] == self.base + 1 + run as u64 {
            run += 1;
        }
        if run > 0 {
            self.base += run as u64;
            self.above.drain(..run);
        }
        self.base
    }
}

/// The numbers of the process.
pub(super) static MARKS: Marks = Marks::new();

#[cfg(test)]
mod tests;

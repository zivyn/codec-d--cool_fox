//! A copy of title memory whose memory was found not write-watched is looked at again after a while
//! (`VICTORY_UNWATCHED_RETRY=0` keeps the mark for good, as it was).
//!
//! The mark (`NOT_WATCHED`) was written by the first refresh whose asking of the write watch found no answer, and never
//! taken off: every refresh of that copy took its range whole, the merge under shader writes settled (a wait for the
//! flights) and the card's steps were not taken. For the title's 174 MB heap that is ~3 whole copies a frame (550-700
//! MB), a wait for flights in every submission and a frame of 300 ms instead of 90 for the rest of the run
//! (TITLE4-A1, 2026-11-29: from the second after a flip of the descriptor heap's private runs, 20 minutes). An asking
//! has no answer for reasons that pass: memory in flux (a run made or put back, a hole the runtime is mapping, a view
//! that is private for a moment), not only for memory that is never watched.
//!
//! What this keeps: when the mark is made, a time after which the next refresh asks again (1 s, doubled each time the
//! copy is marked again within a minute of its last re-arming, at most 16 s). An asking that has an answer takes the
//! mark off, and the copy forgets what it knew of what it took before (every page is "never taken": the stamps, the
//! ranges taken whole, the notes of nothing new), because pages the title wrote while the memory was not watched are in
//! no journal: each range is taken whole once more, at its next refresh, and from then on by what the watch says.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The first wait before a marked copy is asked about again, in ms.
pub(super) const FIRST_MS: u64 = 1_000;
/// The longest wait.
pub(super) const MOST_MS: u64 = 16_000;
/// A copy marked again within this long of its re-arming is flapping: the wait doubles.
pub(super) const FLAP_MS: u64 = 60_000;

/// `VICTORY_UNWATCHED_RETRY=0`: a mark is for good.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UNWATCHED_RETRY").is_none_or(|v| v != "0"))
}

/// The doubling of the wait: a copy marked again with no asking that had an answer between, or within [`FLAP_MS`] of
/// its re-arming, waits twice as long as the time before, up to [`MOST_MS`]; any other mark starts at [`FIRST_MS`].
pub(super) fn next_level(level: u32, again: bool) -> u32 {
    if again { (level + 1).min(4) } else { 0 }
}

/// The wait of a level, in ms.
pub(super) fn wait_of(level: u32) -> u64 {
    (FIRST_MS << level).min(MOST_MS)
}

/// When a marked copy is asked about again.
#[derive(Default)]
pub(super) struct Rearm {
    /// The time (ms) from which a marked copy is asked about again.
    retry_at: AtomicU64,
    /// The doubling of the last mark's wait.
    level: AtomicU32,
    /// When the copy was last marked and last re-armed (ms; 0: never).
    marked_at: AtomicU64,
    rearmed_at: AtomicU64,
}

impl Rearm {
    /// The copy is marked at `now`. Returns the wait before it is asked about again.
    pub(super) fn mark(&self, now: u64) -> u64 {
        let (marked, rearmed) = (self.marked_at.load(Ordering::Relaxed), self.rearmed_at.load(Ordering::Relaxed));
        let consecutive = marked != 0 && rearmed < marked;
        let flapping = rearmed != 0 && now.saturating_sub(rearmed) < FLAP_MS;
        let level = next_level(self.level.load(Ordering::Relaxed), consecutive || flapping);
        self.level.store(level, Ordering::Relaxed);
        self.marked_at.store(now.max(1), Ordering::Relaxed);
        let wait = wait_of(level);
        self.retry_at.store(now.saturating_add(wait), Ordering::Relaxed);
        wait
    }

    /// Whether a marked copy is asked about again at `now`.
    pub(super) fn due(&self, now: u64) -> bool {
        now >= self.retry_at.load(Ordering::Relaxed)
    }

    /// (Tests: the wait is over.)
    #[cfg(test)]
    pub(super) fn due_now(&self) {
        self.retry_at.store(0, Ordering::Relaxed);
    }

    /// An asking had an answer at `now`: the mark is off.
    pub(super) fn rearmed(&self, now: u64) {
        self.rearmed_at.store(now.max(1), Ordering::Relaxed);
    }
}

/// Forgets what a copy took before: every page is "never taken". `copied` is the copy's stamps per page.
pub(super) fn forget_taken(copied: &mut [u64]) {
    copied.fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_marked_copy_is_asked_about_again_after_one_second_and_flapping_doubles_the_wait_to_a_limit() {
        let r = Rearm::default();
        let mut now = 10_000;
        assert_eq!(r.mark(now), FIRST_MS);
        assert!(!r.due(now) && !r.due(now + FIRST_MS - 1));
        assert!(r.due(now + FIRST_MS));
        // Re-armed, and marked again at once: 2 s, 4 s, 8 s, 16 s, 16 s.
        let mut waits = Vec::new();
        for _ in 0..6 {
            now += FIRST_MS;
            r.rearmed(now);
            now += 100;
            waits.push(r.mark(now));
        }
        assert_eq!(waits, [2_000, 4_000, 8_000, 16_000, 16_000, 16_000]);
        // A copy that stayed watched for a minute starts again from one second.
        now += FLAP_MS + 1;
        r.rearmed(now - FLAP_MS - 1);
        assert_eq!(r.mark(now), FIRST_MS);
    }

    #[test]
    fn a_pressure_free_stretch_brings_a_marked_copy_back_within_the_longest_wait() {
        // The memory that gave no answer answers from second 7 on: the copy is asked about at 1, 3, 7 (doubling after
        // each failed asking in the same way) and is watched again at the first asking that has an answer, at most
        // MOST_MS after the cause went.
        let r = Rearm::default();
        let (answers_from, mut now, mut watched, mut asked) = (7_000u64, 100u64, false, 0);
        r.mark(now);
        let mut when = 0;
        while now < 120_000 && !watched {
            now += 50;
            if r.due(now) {
                asked += 1;
                if now >= answers_from {
                    r.rearmed(now);
                    watched = true;
                    when = now;
                } else {
                    r.mark(now);
                }
            }
        }
        assert!(watched);
        assert!(when - answers_from <= MOST_MS, "back at {when} ms");
        assert!(asked <= 6, "asked {asked} times: a marked copy is not asked at every refresh");
    }

    #[test]
    fn what_a_copy_took_before_is_forgotten_whole() {
        let mut stamps = vec![5u64, 0, 9, 12];
        forget_taken(&mut stamps);
        assert_eq!(stamps, [0, 0, 0, 0]);
    }
}

//! When the lane was idle, by kind: the census of the signals that went behind flights splits their "lane" time (the title's
//! signal to the line) into the lane's idle time and the rest, which is the lane in its own phases (`VICTORY_FENCE_PRIO`'s
//! diagnostic, PRIOFENCE1).
//!
//! The lane notes each idle wait as it ends ([`note`]: kind, start, end, on the shim's clock); [`between`] says how much
//! of an interval was idle, by kind. The waits that follow each other are one sample, so the log of a lane that idles for
//! seconds in 1 ms waits is a few samples, not thousands.

use std::collections::VecDeque;
use std::sync::Mutex;

/// The kinds of idle: lists not translated yet, a fence or a memory value not met, nothing in the line.
pub(crate) const KINDS: usize = 3;
pub(crate) const LISTS: usize = 0;
pub(crate) const GATE: usize = 1;
pub(crate) const TITLE: usize = 2;

/// Waits that end within this many µs of the start of the next one of the same kind are one stretch.
const JOIN_US: u64 = 300;
/// Samples kept.
const KEPT: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sample {
    start: u64,
    end: u64,
    kind: usize,
    /// The idle time of each kind from before this sample.
    before: [u64; KINDS],
}

/// The log.
#[derive(Default)]
pub(crate) struct Log {
    samples: VecDeque<Sample>,
}

impl Log {
    pub(crate) const fn new() -> Log {
        Log {
            samples: VecDeque::new(),
        }
    }

    /// An idle wait of `kind` lasted from `start` to `end` (µs). Waits come in the order of their ends, from one thread.
    pub(crate) fn note(&mut self, kind: usize, start: u64, end: u64) {
        let kind = kind.min(KINDS - 1);
        if end <= start {
            return;
        }
        if let Some(last) = self.samples.back_mut()
            && last.kind == kind
            && start <= last.end + JOIN_US
        {
            last.end = last.end.max(end);
            return;
        }
        let before = match self.samples.back() {
            Some(last) => {
                let mut b = last.before;
                b[last.kind] += last.end - last.start;
                b
            }
            None => [0; KINDS],
        };
        // (A wait that began before the last sample ended is cut at that end: the waits of one thread do not overlap.)
        let start = self
            .samples
            .back()
            .map_or(start, |last| start.max(last.end));
        if end <= start {
            return;
        }
        self.samples.push_back(Sample {
            start,
            end,
            kind,
            before,
        });
        if self.samples.len() > KEPT {
            self.samples.pop_front();
        }
    }

    /// The idle time of each kind up to `t` since the first sample kept.
    fn upto(&self, t: u64) -> [u64; KINDS] {
        let at = self.samples.partition_point(|s| s.start <= t);
        let Some(s) = at.checked_sub(1).and_then(|i| self.samples.get(i)) else {
            return self.samples.front().map_or([0; KINDS], |s| s.before);
        };
        let mut sum = s.before;
        sum[s.kind] += t.min(s.end) - s.start;
        sum
    }

    /// How much of the interval from `from` to `to` was idle, by kind.
    pub(crate) fn between(&self, from: u64, to: u64) -> [u64; KINDS] {
        if to <= from {
            return [0; KINDS];
        }
        let (a, b) = (self.upto(from), self.upto(to));
        std::array::from_fn(|k| b[k].saturating_sub(a[k]))
    }
}

static LOG: Mutex<Log> = Mutex::new(Log::new());

/// The lane was idle `ns` as of now, in the state `kind` says.
pub(crate) fn note(kind: usize, ns: u64) {
    let end = crate::syncshim::micros();
    let start = end.saturating_sub(ns / 1000);
    LOG.lock()
        .unwrap_or_else(|e| e.into_inner())
        .note(kind, start, end);
}

/// How much of the interval from `from` to `to` (µs of the shim's clock) the lane was idle, by kind.
pub(crate) fn between(from: u64, to: u64) -> [u64; KINDS] {
    LOG.lock()
        .unwrap_or_else(|e| e.into_inner())
        .between(from, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The idle time of an interval is what the waits inside it add up to, by kind, cut at the ends of the interval.
    #[test]
    fn an_interval_is_split_into_the_idle_time_inside_it_by_kind_and_the_rest() {
        let mut log = Log::new();
        log.note(TITLE, 0, 100);
        log.note(LISTS, 200, 1_000);
        log.note(GATE, 1_500, 1_800);
        log.note(LISTS, 2_000, 2_500);
        assert_eq!(log.between(0, 3_000), [1_300, 300, 100]);
        // Cut inside a wait: only the part inside the interval counts.
        assert_eq!(log.between(500, 1_600), [500, 100, 0]);
        assert_eq!(log.between(1_000, 1_500), [0, 0, 0]);
        // Before the log and after it, and an interval that is not one.
        assert_eq!(log.between(0, 0), [0, 0, 0]);
        assert_eq!(log.between(5_000, 6_000), [0, 0, 0]);
        assert_eq!(log.between(2_000, 1_000), [0, 0, 0]);
    }

    /// Waits of one kind that follow each other are one stretch, so a lane that idles in 1 ms waits for seconds is a sample,
    /// and the numbers are the same as if each were kept.
    #[test]
    fn waits_that_follow_each_other_are_one_stretch_with_the_same_numbers() {
        let mut log = Log::new();
        let mut t = 0;
        for _ in 0..5_000 {
            // (1 ms waits with 100 µs between them.)
            log.note(LISTS, t, t + 1_000);
            t += 1_100;
        }
        assert_eq!(log.samples.len(), 1);
        assert_eq!(log.between(0, t), [5_000 * 1_000 + 4_999 * 100, 0, 0]);
        // A wait of another kind starts a new sample, and the sums carry over.
        log.note(GATE, t + 5_000, t + 6_000);
        assert_eq!(log.samples.len(), 2);
        assert_eq!(log.between(0, t + 10_000)[GATE], 1_000);
    }

    /// The log keeps the last samples only; what is asked of an older interval reads as the oldest kept.
    #[test]
    fn the_log_is_bounded() {
        let mut log = Log::new();
        for i in 0..(KEPT as u64 + 100) {
            // (Apart, and of two kinds in turn: nothing is joined.)
            log.note((i % 2) as usize, i * 10_000, i * 10_000 + 1_000);
        }
        assert_eq!(log.samples.len(), KEPT);
        let t = (KEPT as u64 + 99) * 10_000 + 1_000;
        let sum: u64 = log.between(0, t).iter().sum();
        assert_eq!(sum, KEPT as u64 * 1_000);
    }
}

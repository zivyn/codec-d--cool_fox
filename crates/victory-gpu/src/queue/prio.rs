//! `VICTORY_FENCE_PRIO` (PRIOFENCE1): what the title's fence wait stands behind, and the order it asks of the lane.
//!
//! The title's cutscene entry is one thread spinning on one fence that only our side sets (TITLE7). The signal that sets it
//! stands in the line behind the entries of its queue, and those behind the entries of other queues they wait for: a wait
//! for a fence or a memory value is met by an older entry of another queue (that submission writes the value, signals the
//! fence). This module says which entries those are, given the line as a list of [`Node`]s in the title's order:
//!
//! - a signal the title waits for ([`Kind::Signal`] with `polled`) is the start of the path, with every entry of its queue
//!   before it;
//! - a wait on that path ([`Kind::Wait`], [`Kind::Value`]) can be met only by an older entry of another queue, so every older
//!   entry of the other queues is on the path too (the writer is not known to the line; the oldest-first order the lane keeps
//!   would do them first anyway), and what they wait for is followed the same way until nothing is added.
//!
//! What the lane does with the path (`behind.rs`): the lists of its entries are translated first, and its first entries
//! that are free to go go before older ones that are not on it. Each queue keeps its order, every entry is done only when
//! its ask is met, and a present is never moved: only which free entry is taken at a step changes.

/// What an entry of the line is, as the path sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Nothing the path follows (a submission already translated, a signal nobody waits for).
    Other,
    /// A signal of its queue; `polled`: a title thread waits for the fence to reach its value now.
    Signal { polled: bool },
    /// The queue waits for a fence.
    Wait,
    /// The queue waits for a memory value.
    Value,
    /// A submission whose lists are not translated yet.
    Lists,
    /// A present: it can stand in the path (it is before the signal in its queue) but is never moved ahead.
    Present,
}

/// How far along an entry is, for the STUCK dump's account of what a fence wait stands behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Signal,
    Wait {
        met: bool,
    },
    /// (Whether its value is in memory is not read: that goes through the landing.)
    Value,
    /// A submission being translated: recordings done of all.
    Lists {
        done: usize,
        total: usize,
    },
    /// A submission translated and in the line (not begun).
    Run,
    Present,
    Other,
}

/// One entry of the line.
#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    pub(super) number: u64,
    pub(super) queue: usize,
    pub(super) kind: Kind,
}

/// The path: for each queue that has entries on it, the number of the last of them (an entry is on the path when its queue
/// is here and its number is at most this one). Empty when no signal is polled.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub(super) struct Path(Vec<(usize, u64)>);

impl Path {
    /// No path (const, for the thread-local cache).
    pub(super) const fn none() -> Path {
        Path(Vec::new())
    }

    /// Whether the entry of `queue` with `number` is on the path.
    pub(super) fn has(&self, queue: usize, number: u64) -> bool {
        self.0.iter().any(|&(q, last)| q == queue && number <= last)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The path of a line given as `nodes`, oldest first. A node's place is its index (the parts of a submission share a number).
pub(super) fn path(nodes: &[Node]) -> Path {
    let mut last: Vec<(usize, usize)> = Vec::new();
    let reach = |last: &mut Vec<(usize, usize)>, queue: usize, at: usize| -> bool {
        match last.iter_mut().find(|(q, _)| *q == queue) {
            Some((_, l)) if *l >= at => false,
            Some((_, l)) => {
                *l = at;
                true
            }
            None => {
                last.push((queue, at));
                true
            }
        }
    };
    for (at, n) in nodes.iter().enumerate() {
        if n.kind == (Kind::Signal { polled: true }) {
            reach(&mut last, n.queue, at);
        }
    }
    if last.is_empty() {
        return Path::default();
    }
    // A wait on the path is met by an older entry of another queue: the last of those goes on the path. (Each round can only
    // move a queue's last entry later, and there are as many places as nodes, so it ends.)
    loop {
        let mut grew = false;
        for (at, n) in nodes.iter().enumerate() {
            if !matches!(n.kind, Kind::Wait | Kind::Value)
                || !last.iter().any(|&(q, l)| q == n.queue && at <= l)
            {
                continue;
            }
            for (other, m) in nodes[..at].iter().enumerate().rev() {
                if m.queue != n.queue {
                    // (The newest older entry of each other queue; the ones before it are on the path with it.)
                    let queue = m.queue;
                    if !nodes[other + 1..at].iter().any(|x| x.queue == queue) {
                        grew |= reach(&mut last, queue, other);
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    Path(
        last.into_iter()
            .map(|(q, l)| (q, nodes[l].number))
            .collect(),
    )
}

/// Whether the line has a polled signal at all (without one there is no path).
pub(super) fn worth(nodes: &[Node]) -> bool {
    nodes
        .iter()
        .any(|n| n.kind == (Kind::Signal { polled: true }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(number: u64, queue: usize, kind: Kind) -> Node {
        Node {
            number,
            queue,
            kind,
        }
    }
    const POLLED: Kind = Kind::Signal { polled: true };
    const SIGNAL: Kind = Kind::Signal { polled: false };

    /// No polled signal, no path: the lane keeps its order.
    #[test]
    fn a_line_without_a_polled_signal_has_no_path() {
        let line = [n(1, 1, Kind::Lists), n(2, 9, Kind::Value), n(3, 9, SIGNAL)];
        assert!(path(&line).is_empty());
        assert!(!worth(&line));
        assert!(path(&[]).is_empty());
    }

    /// The signal's own queue, up to the signal and no further.
    #[test]
    fn the_path_of_a_signal_is_the_entries_of_its_queue_up_to_it() {
        let line = [
            n(1, 9, Kind::Lists),
            n(2, 1, Kind::Lists),
            n(3, 9, Kind::Other),
            n(4, 9, POLLED),
            n(5, 9, Kind::Lists),
        ];
        let p = path(&line);
        assert!(p.has(9, 1) && p.has(9, 3) && p.has(9, 4));
        assert!(
            !p.has(9, 5),
            "what the title called after the signal is not on the path"
        );
        assert!(
            !p.has(1, 2),
            "no wait links the queues: the other queue's entries are not on it"
        );
    }

    /// A wait for a value or a fence on the path pulls in the older entries of the other queues, the writer among them.
    #[test]
    fn a_wait_on_the_path_puts_the_older_entries_of_the_other_queues_on_it() {
        let line = [
            n(1, 1, Kind::Lists),
            n(2, 1, Kind::Lists),
            n(3, 1, Kind::Lists),
            n(4, 9, Kind::Value),
            n(5, 1, Kind::Lists),
            n(6, 9, Kind::Other),
            n(7, 9, POLLED),
        ];
        let p = path(&line);
        assert!(p.has(9, 4) && p.has(9, 6) && p.has(9, 7));
        assert!(
            p.has(1, 1) && p.has(1, 2) && p.has(1, 3),
            "the entries the value may be written by"
        );
        assert!(
            !p.has(1, 5),
            "an entry called after the wait cannot be what it waits for"
        );
    }

    /// The waits of the queues pulled in lead nowhere new (what they wait for is older than they are, so older than the first
    /// wait, and on the path already), and a wait of another queue that stands after the first adds nothing.
    #[test]
    fn the_waits_of_the_queues_pulled_in_add_nothing_and_later_ones_are_left_out() {
        let line = [
            n(1, 5, Kind::Lists),
            n(2, 1, Kind::Wait),
            n(3, 1, Kind::Lists),
            n(4, 9, Kind::Value),
            n(5, 9, POLLED),
            n(6, 1, Kind::Wait),
            n(7, 5, Kind::Lists),
        ];
        let p = path(&line);
        assert!(p.has(1, 3) && p.has(1, 2), "{p:?}");
        assert!(p.has(5, 1), "{p:?}");
        assert!(
            !p.has(1, 6) && !p.has(5, 7),
            "after the wait: not on the path"
        );
    }

    /// A wait that stands after the signal in its queue is not on the path; a wait on the path of another queue that is
    /// after nothing polled either.
    #[test]
    fn a_wait_behind_the_signal_is_not_on_the_path() {
        let line = [
            n(1, 1, Kind::Lists),
            n(2, 9, POLLED),
            n(3, 9, Kind::Value),
            n(4, 1, Kind::Lists),
        ];
        let p = path(&line);
        assert!(p.has(9, 2) && !p.has(9, 3));
        assert!(!p.has(1, 1) && !p.has(1, 4));
    }

    /// Two queues that wait for each other still end, and a present before the wait stands in the path (it is only never moved).
    #[test]
    fn queues_that_wait_for_each_other_end_the_search() {
        let line = [
            n(1, 1, Kind::Present),
            n(2, 1, Kind::Value),
            n(3, 9, Kind::Value),
            n(4, 1, Kind::Lists),
            n(5, 9, POLLED),
            n(6, 1, Kind::Wait),
        ];
        let p = path(&line);
        assert!(p.has(9, 5) && p.has(1, 2) && p.has(1, 1));
        assert!(!p.has(1, 4) && !p.has(1, 6));
    }

    /// The parts of one submission share a number: they are on the path together.
    #[test]
    fn parts_that_share_a_number_are_on_the_path_together() {
        let line = [
            n(1, 1, Kind::Lists),
            n(1, 1, Kind::Other),
            n(2, 9, Kind::Value),
            n(3, 9, POLLED),
        ];
        let p = path(&line);
        assert!(p.has(1, 1) && p.has(9, 2) && p.has(9, 3));
    }
}

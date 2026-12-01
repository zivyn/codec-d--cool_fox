//! `card_before` with the copying of its take beside the recording of its list (`VICTORY_CARD_BEFORE_PIPE`, on unless `=0` since integ56,
//! live in the A/B), and the split of `card_before`'s wall that is always counted (no switch needed to read it).
//!
//! ## What the lane did in `card_before` (dayroom, 10 calls a frame, 72 ms frames)
//! Under the queue's order lock it numbered the send (`card_dirty`), took the bytes of the dirty ranges out of the copies'
//! CPU sides into upload memory (`send::take`: 24 MB a frame, 3.5 ms: the lane copied most of it itself, the join waited
//! 0.3 ms), let the next submission's refreshes begin (`after_take`), and only then recorded the list that sends the bytes
//! (reset, one `CopyBufferRegion` a run, the passes that hash the pieces, close: 2.7 ms) and gave it to the queue or to the
//! call of the submission's lists (`VICTORY_SYNC_FOLD`). The recording needs the layout of the take (which run lies where
//! in the upload memory), not its bytes: the GPU reads them when the list runs, after the call that holds it.
//!
//! ## What this does
//! The layout is made as before, and the copying (the pairs and the pieces of moves: `send::Copying`) is begun on the
//! threads of its own (`land::begin_send`) and not done by the lane. The lane records the list. Then it joins the copying
//! (`Taking::finish`: it calls the numbers no thread has taken, and waits for those still inside one), and only then
//! lets the next submission's refreshes begin and closes the list. So:
//! 1. **The number and the dirty ranges are as before**: `card_dirty(sent_as)` is under the lock, before anything here.
//! 2. **The bytes are as they were at the take**: nothing writes the copies' CPU sides in the ranges taken between the
//!    take and the join: the refreshes that write them are begun by `after_take`, which is after the join (the order is
//!    kept by the code's own sequence, and modelled by [`Order`] in the tests), and the lane writes nothing while it records.
//! 3. **No list goes to the queue before the bytes are in the memory**: the join is before `Close`, so before the list
//!    can be given to the queue (inline) or put first in the submission's call (`VICTORY_SYNC_FOLD`).
//! 4. **The hold of the queue's order lock** is as long as before or shorter (take and record overlap).
//! Not for a take that is staged on the copy queue, a take of less than `LEAN_MOVES` (the lane does it as before), a
//! submission over lanes, `VICTORY_UPCHECK` and the zero observer (they read what the take writes).

use super::*;
use std::sync::atomic::AtomicU64;

/// Whether `card_before` records its list while the pool copies its take.
pub(super) fn on() -> bool {
    crate::ab::live_flag_bundle!("VICTORY_CARD_BEFORE_PIPE")
}

/// The steps of `card_before`, in the order the code takes them (`SPLIT`).
pub(super) mod step {
    /// The wait for the queue's order lock.
    pub const LOCK: usize = 0;
    /// `card_dirty`: the ranges taken, numbered.
    pub const DIRTY: usize = 1;
    /// The twins (device buffers of hashes) of copies declared for the first time.
    pub const TWINS: usize = 2;
    /// The route's note of what the plan touches.
    pub const ROUTE: usize = 3;
    /// `send::take`: the layout, and the copying unless it is begun.
    pub const TAKE: usize = 4;
    /// `after_take`: the snapshots' wait and the offer of the next refreshes.
    pub const AFTER: usize = 5;
    /// The sync list: reset, record, the hashing passes, close.
    pub const RECORD: usize = 6;
    /// The sync list given to the queue (inline): the barrier, the route's waits, the call.
    pub const EXECUTE: usize = 7;
    /// The join of the copying that was begun.
    pub const JOIN: usize = 8;
    /// The plan of the compare: what is left after the list.
    pub const PLAN: usize = 9;
    /// All of `card_before`, from its entry.
    pub const ALL: usize = 10;
    /// Calls, and calls with a sync list.
    pub const CALLS: usize = 11;
    pub const LISTS: usize = 12;
    pub const N: usize = 13;
}

/// Since the last frame-rate line: microseconds by [`step`] (the last two are counts).
pub(super) static SPLIT: [AtomicU64; step::N] = [const { AtomicU64::new(0) }; step::N];

/// Since the last frame-rate line, of the pipelined takes: begun, joined with the lane waiting, numbers the lane called at
/// the join, microseconds waited at the join, microseconds of the join in all, microseconds from the begin to the join.
pub(super) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn begun() {
    STATS[0].fetch_add(1, Ordering::Relaxed);
}

pub(super) fn finished(by_caller: usize, waited_us: u64, join_us: u64, window_us: u64) {
    if waited_us > 0 {
        STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    STATS[2].fetch_add(by_caller as u64, Ordering::Relaxed);
    STATS[3].fetch_add(waited_us, Ordering::Relaxed);
    STATS[4].fetch_add(join_us, Ordering::Relaxed);
    STATS[5].fetch_add(window_us, Ordering::Relaxed);
}

/// The time since the last lap, counted for `i`.
pub(super) fn lap(i: usize, since: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    SPLIT[i].fetch_add(
        now.duration_since(*since).as_micros() as u64,
        Ordering::Relaxed,
    );
    *since = now;
}

/// The line of the split and of the pipe, every second with the frame line.
pub(super) fn log(frames: f64) {
    let s: Vec<f64> = SPLIT
        .iter()
        .map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    let p: Vec<f64> = STATS
        .iter()
        .map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if s[step::CALLS] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    tracing::info!(
        "card_before per frame (VICTORY_CARD_BEFORE_PIPE={}): {:.1} calls, {:.1} with a sync list, {:.2} ms in all: waiting for the order lock {:.2}, \
         dirty ranges {:.2}, twins {:.2}, route {:.2}, take {:.2}, after the take (snapshots, offer) {:.2}, recording the list {:.2}, \
         giving it to the queue {:.2}, join of the copying {:.2}, plan {:.2}; pipe: {:.1} takes begun, {:.1} joined with a wait ({:.2} ms), \
         {:.1} numbers called by the lane at the join, join {:.2} ms in all, {:.2} ms from begin to join",
        u8::from(on()),
        s[step::CALLS],
        s[step::LISTS],
        ms(step::ALL),
        ms(step::LOCK),
        ms(step::DIRTY),
        ms(step::TWINS),
        ms(step::ROUTE),
        ms(step::TAKE),
        ms(step::AFTER),
        ms(step::RECORD),
        ms(step::EXECUTE),
        ms(step::JOIN),
        ms(step::PLAN),
        p[0],
        p[1],
        p[3] / 1000.0,
        p[2],
        p[4] / 1000.0,
        p[5] / 1000.0,
    );
}

/// The order of the steps of `card_before` that matter for the bytes: what the pipe changes is where the join and the
/// offer of the next refreshes lie among the recording and the list's close. A test pins it (a model of the steps of
/// both orders, and what each must keep).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    /// The dirty ranges are taken and numbered.
    Dirty,
    /// The layout of the take is made.
    Layout,
    /// The copying is begun (the pipe) or done (not).
    Copy,
    /// The list is recorded.
    Record,
    /// The copying is joined (the pipe: after the recording; else it is done at `Copy`).
    Join,
    /// The next submission's refreshes may begin.
    Offer,
    /// The list is closed and goes to the queue (or into the submission's call).
    Close,
}

/// The steps in the order `card_before` takes them.
#[cfg(test)]
pub(super) fn order(pipe: bool) -> Vec<Order> {
    use Order::*;
    if pipe {
        vec![Dirty, Layout, Copy, Record, Join, Offer, Close]
    } else {
        vec![Dirty, Layout, Copy, Join, Offer, Record, Close]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(order: &[Order], step: Order) -> usize {
        order.iter().position(|&s| s == step).unwrap()
    }

    /// Either way: the ranges are numbered before the bytes are taken, the bytes are all in before the next refreshes may
    /// write the copies and before the list is closed (so before it can be given to the queue), and the refreshes begin
    /// only after the copying is joined.
    #[test]
    fn the_bytes_are_in_before_anything_may_write_the_copies_or_the_list_goes() {
        for pipe in [false, true] {
            let o = order(pipe);
            assert!(
                at(&o, Order::Dirty) < at(&o, Order::Layout)
                    && at(&o, Order::Layout) < at(&o, Order::Copy),
                "pipe {pipe}"
            );
            assert!(at(&o, Order::Copy) <= at(&o, Order::Join), "pipe {pipe}");
            assert!(
                at(&o, Order::Join) < at(&o, Order::Offer),
                "pipe {pipe}: a refresh could write what is being copied"
            );
            assert!(
                at(&o, Order::Join) < at(&o, Order::Close),
                "pipe {pipe}: a list could reach the queue before its bytes"
            );
        }
    }

    /// What the pipe changes: the recording lies between the begin of the copying and its join.
    #[test]
    fn the_recording_is_beside_the_copying_only_with_the_pipe() {
        let (a, b) = (order(false), order(true));
        assert!(
            !(at(&a, Order::Copy) < at(&a, Order::Record)
                && at(&a, Order::Record) < at(&a, Order::Join))
        );
        assert!(
            at(&b, Order::Copy) < at(&b, Order::Record)
                && at(&b, Order::Record) < at(&b, Order::Join)
        );
        // (The same steps, once each.)
        let mut x = a.clone();
        let mut y = b.clone();
        x.sort_by_key(|s| *s as u8);
        y.sort_by_key(|s| *s as u8);
        assert_eq!(x, y);
    }
}

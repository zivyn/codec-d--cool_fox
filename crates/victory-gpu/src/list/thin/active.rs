//! How many of the threads that translate lists take work at once (`VICTORY_LIST_ACTIVE=<n>`, live in the A/B; unset or
//! 0: all of them, as before).
//!
//! The machine is 95 % busy while the title runs (SATUR1) and the eight translators are at the title's own priority,
//! so a translator that has work is one more thread in the line for a processor, ahead of or behind the title's and
//! the lane's. The 200 lists a frame need 2 cores of processor time (the busiest translator 0.3 core), yet in the
//! dayroom a list call spends 440-560 ms of wall time in translation for 198 ms of processor time: the rest is
//! waiting for a processor or for a lock. With `n` below the number of threads the others are spares: they sleep on a
//! condition of their own and take a recording only when more recordings are in flight (waiting, or being
//! translated) than `n` threads can hold, so a burst still gets all eight and the lane's wait for a list is not longer
//! than it was; what falls is how many of them are runnable when the load is steady.
//!
//! The rules here are plain functions so that they are tested without threads; `thin.rs` holds the queue.

/// The number of active threads the text of `VICTORY_LIST_ACTIVE` asks for: 0 (all) when it is not a number.
pub(super) fn active_of(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// The active threads of `total` for `asked` (0: all): at least one, at most all.
pub(super) fn cap(asked: usize, total: usize) -> usize {
    if asked == 0 { total } else { asked.clamp(1, total.max(1)) }
}

/// Whether thread number `index` (from 0) is a spare for `cap` active ones.
pub(super) fn is_spare(index: usize, cap: usize) -> bool {
    index >= cap
}

/// Whether a spare takes a recording: `in_flight` recordings are waiting or being translated, the one it would take
/// among them, and `cap` threads can hold that many without it.
pub(super) fn spare_takes(in_flight: usize, cap: usize) -> bool {
    in_flight > cap
}

/// Whether the spares are woken when a recording is queued: some are asleep, and either more is in flight than the
/// active threads hold, or every thread is active again (`cap >= total`: they sleep on the spares' condition from
/// before the switch flipped, and the next queued recording is what wakes them to take work as any other thread).
pub(super) fn wake_spare(sleeping: usize, in_flight: usize, cap: usize, total: usize) -> bool {
    sleeping > 0 && (cap >= total || in_flight > cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_is_a_number_of_threads_and_anything_else_is_all_of_them() {
        assert_eq!(active_of(None), 0);
        assert_eq!(active_of(Some("5")), 5);
        assert_eq!(active_of(Some(" 3 ")), 3);
        assert_eq!(active_of(Some("many")), 0);
        assert_eq!(active_of(Some("-1")), 0);
    }

    #[test]
    fn the_cap_is_at_least_one_and_at_most_all() {
        assert_eq!(cap(0, 8), 8);
        assert_eq!(cap(5, 8), 5);
        assert_eq!(cap(1, 8), 1);
        assert_eq!(cap(20, 8), 8);
        // No thread was made (every spawn failed): still a number that is not zero.
        assert_eq!(cap(3, 0), 1);
    }

    #[test]
    fn the_last_threads_are_the_spares() {
        let spares: Vec<usize> = (0..8).filter(|&i| is_spare(i, 5)).collect();
        assert_eq!(spares, vec![5, 6, 7]);
        assert!((0..8).all(|i| !is_spare(i, 8)));
        // One active thread leaves seven.
        assert_eq!((0..8).filter(|&i| is_spare(i, 1)).count(), 7);
    }

    #[test]
    fn a_spare_takes_work_only_past_what_the_active_threads_hold() {
        // Five active threads, four recordings in flight: they hold them. The fifth, sixth: still theirs.
        assert!(!spare_takes(4, 5));
        assert!(!spare_takes(5, 5));
        // The sixth in flight is the first the spares take.
        assert!(spare_takes(6, 5));
        // One active thread: the second recording in flight goes to a spare, so a list is not left waiting behind
        // a long one while seven threads sleep.
        assert!(spare_takes(2, 1));
        assert!(!spare_takes(1, 1));
    }

    #[test]
    fn the_spares_are_woken_for_a_burst_and_when_every_thread_is_active_again() {
        // Nobody asleep on the spares' condition: nothing to wake.
        assert!(!wake_spare(0, 9, 5, 8));
        // Asleep, and a quiet moment: they stay so.
        assert!(!wake_spare(3, 5, 5, 8));
        // Asleep, and more in flight than five hold: woken.
        assert!(wake_spare(3, 6, 5, 8));
        // The switch flipped back to all of them: any queued recording wakes the sleepers.
        assert!(wake_spare(3, 1, 8, 8));
    }

    /// The queue the way `thin.rs` runs it, on plain integers: a recording is queued, a thread is woken, a thread takes
    /// it. A burst of recordings never leaves one waiting while a spare sleeps, and a quiet stream never wakes a spare.
    #[test]
    fn a_model_of_the_queue_leaves_no_recording_waiting_for_a_sleeping_thread() {
        let (total, asked) = (8usize, 5usize);
        let c = cap(asked, total);
        // Each step queues one recording; threads translate for `hold` steps.
        for burst in 1..=12usize {
            let mut busy_active = 0usize;
            let mut busy_spare = 0usize;
            let mut queued = 0usize;
            let mut woken_spares = 0usize;
            for _ in 0..burst {
                queued += 1;
                // The active threads take what they can.
                while queued > 0 && busy_active < c {
                    queued -= 1;
                    busy_active += 1;
                }
                // Spares: woken when the in-flight count is past the cap, each takes one.
                loop {
                    let in_flight = queued + busy_active + busy_spare;
                    if queued > 0 && busy_spare < total - c && spare_takes(in_flight, c) {
                        queued -= 1;
                        busy_spare += 1;
                        woken_spares += 1;
                    } else {
                        break;
                    }
                }
            }
            if burst <= c {
                assert_eq!(woken_spares, 0, "a quiet stream of {burst} wakes no spare");
            }
            // Nothing queued while a thread (active or spare) could take it.
            let free = (c - busy_active) + (total - c - busy_spare);
            assert!(queued == 0 || free == 0, "burst {burst}: {queued} wait with {free} threads free");
        }
    }
}

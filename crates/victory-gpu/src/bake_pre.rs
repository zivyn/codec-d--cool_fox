//! `VICTORY_BAKE_FLUSH_PAR=<n>` and `VICTORY_BAKE_DETILE_PAR=<n>` (both off): the two pieces of a decoration bake's CPU work
//! that BAKE4 left on one thread (tasks/bake5.md).
//!
//! - **The flush** (`State::flush_for_bake`, 14 % of the bake wall): the pending list flips the flush promotes each record the
//!   upload of a texture (`readable`) into the open chunk's list, one after the other, on the thread that holds the bake's lock.
//!   With `FLUSH_PAR` the items that need such an upload are cut in at most `n` groups by [`crate::bake_shards::split`] (all the
//!   items of one texture in one group, in the flush's order), each group records into a list of its own on the shard engine's
//!   threads, and the lists are sealed as chunks in group order (the same rules as a round of the sharded pass).
//! - **The detile** (`Staging::refresh`, run at the submission of each chunk on the submitting thread and its kept threads):
//!   with `DETILE_PAR` the staging buffers a shard (or the flush) has just recorded are read and detiled right there, on the
//!   shard's thread, and the submission only VERIFIES: it reads the title memory again, and when its digest is the one the
//!   worker detiled it leaves the staging buffer as it is (the same bytes in, so the same bytes out); when the memory changed
//!   meanwhile, it detiles as it always did. Nothing is published by a worker and nothing per texture.
//!
//! This module holds the switches and [`fan_out`], the engine of the work that has no list of its own (the detile of the
//! flush's staging buffers): every item is done exactly once whichever thread takes it, the results come back in the order of
//! the items, and a worker that panics is the caller's panic after the others have finished.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::bake_shards::{Ran, run};

/// The most workers of a fan-out.
pub(crate) const MOST: usize = 8;

/// The count that the text of one of the switches asks for: 0 (off) for no text, `0` and a text that is not a number; 4 for
/// `on`; else the number, at most [`MOST`].
pub(crate) fn par_of(text: Option<&str>) -> usize {
    let Some(text) = text else {
        return 0;
    };
    let text = text.trim();
    if text.eq_ignore_ascii_case("on") {
        return 4;
    }
    text.parse::<usize>().map_or(0, |n| n.min(MOST))
}

/// `VICTORY_BAKE_FLUSH_PAR` (needs `VICTORY_BAKE_CHUNK`), read once.
pub(crate) fn flush_par() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| par_of(std::env::var("VICTORY_BAKE_FLUSH_PAR").ok().as_deref()))
}

/// `VICTORY_BAKE_DETILE_PAR`, read once.
pub(crate) fn detile_par() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| par_of(std::env::var("VICTORY_BAKE_DETILE_PAR").ok().as_deref()))
}

/// What a fan-out did.
pub(crate) struct Fanned<R> {
    /// The result of each item in the order of the items, or the payload of the panic of the lowest worker that had one.
    pub(crate) results: std::thread::Result<Vec<R>>,
    /// The workers' own times, summed (microseconds), and the number that ran.
    pub(crate) sum_us: u64,
    pub(crate) workers: usize,
}

/// Does `work` for every item of `items` on at most `n` workers (the shard engine's: this thread, the translators that stand
/// at the bake's lock and the pool), the next item to whichever worker is free. Every item is done once; the results are in
/// the order of the items whatever thread did which. A worker that panics does not stop the others (they take what is left,
/// the item it was on is lost) and its payload is handed back after every worker has finished, so nothing still runs on
/// `items` or `work` when this returns.
pub(crate) fn fan_out<'a, T, R>(
    items: &'a [T],
    n: usize,
    work: impl Fn(&'a T) -> R + Sync + 'a,
) -> Fanned<R>
where
    T: Sync,
    R: Send + 'a,
{
    if items.is_empty() {
        return Fanned {
            results: Ok(Vec::new()),
            sum_us: 0,
            workers: 0,
        };
    }
    let workers = n.clamp(1, MOST).min(items.len());
    let next = AtomicUsize::new(0);
    let (next, work) = (&next, &work);
    let jobs: Vec<_> = (0..workers)
        .map(|_| {
            move || {
                let mut done: Vec<(usize, R)> = Vec::new();
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(at) else {
                        break;
                    };
                    done.push((at, work(item)));
                }
                done
            }
        })
        .collect();
    let ran: Vec<Ran<Vec<(usize, R)>>> = run(jobs);
    let sum_us = ran.iter().map(|r| r.us).sum();
    let mut slots: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    let mut panic = None;
    for r in ran {
        match r.result {
            Ok(done) => {
                for (at, result) in done {
                    slots[at] = Some(result);
                }
            }
            Err(payload) => {
                panic.get_or_insert(payload);
            }
        }
    }
    let results = match panic {
        Some(payload) => Err(payload),
        None => Ok(slots
            .into_iter()
            .map(|r| r.expect("an item of a fan-out is done once when no worker panicked"))
            .collect()),
    };
    Fanned {
        results,
        sum_us,
        workers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    /// A small deterministic generator (no dependency).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    /// A synthetic "texture": its tiled bytes (a mip chain in 4x4 tiles, row-major tiles) and what detiling it gives.
    struct Synthetic {
        tiled: Vec<u8>,
        width: usize,
    }

    /// The detile of the synthetic texture: the 4x4 tiles laid out one after the other become rows of the linear image.
    /// A pure function of the bytes, as the real one is (`Staging::detile_with`).
    fn detile(t: &Synthetic) -> Vec<u8> {
        let tiles_per_row = t.width / 4;
        let rows = t.tiled.len() / t.width;
        let mut out = vec![0u8; t.tiled.len()];
        for (tile, bytes) in t.tiled.chunks(16).enumerate() {
            let (tx, ty) = (tile % tiles_per_row, tile / tiles_per_row);
            for (r, row) in bytes.chunks(4).enumerate() {
                let y = ty * 4 + r;
                if y < rows {
                    let at = y * t.width + tx * 4;
                    out[at..at + 4].copy_from_slice(row);
                }
            }
        }
        out
    }

    fn textures(rng: &mut Rng, count: usize) -> Vec<Synthetic> {
        (0..count)
            .map(|_| {
                let width = 4 * (1 + rng.below(16) as usize);
                let rows = 4 * (1 + rng.below(16) as usize);
                let tiled = (0..width * rows).map(|_| rng.next() as u8).collect();
                Synthetic { tiled, width }
            })
            .collect()
    }

    #[test]
    fn the_switches_read_their_text() {
        assert_eq!(par_of(None), 0);
        assert_eq!(par_of(Some("")), 0);
        assert_eq!(par_of(Some("0")), 0);
        assert_eq!(par_of(Some("x")), 0);
        assert_eq!(par_of(Some("1")), 1);
        assert_eq!(par_of(Some(" 3 ")), 3);
        assert_eq!(par_of(Some("on")), 4);
        assert_eq!(par_of(Some("99")), MOST);
    }

    #[test]
    fn the_detile_of_synthetic_textures_is_the_serial_detile_for_one_to_eight_workers_in_the_order_of_the_items()
     {
        let mut rng = Rng(5);
        for episode in 0..40 {
            let count = rng.below(120) as usize;
            let all = textures(&mut rng, count);
            let serial: Vec<Vec<u8>> = all.iter().map(detile).collect();
            for n in 1..=8 {
                // Random sleeps make the workers take the items in a different order every time.
                let delays: Vec<u64> = (0..count).map(|_| rng.below(300)).collect();
                let done = AtomicU64::new(0);
                let at: Vec<usize> = (0..count).collect();
                let fanned = fan_out(&at, n, |&at| {
                    std::thread::sleep(Duration::from_micros(delays[at]));
                    done.fetch_add(1, Ordering::SeqCst);
                    detile(&all[at])
                });
                let results = fanned.results.expect("no worker panicked");
                assert_eq!(
                    done.load(Ordering::SeqCst),
                    count as u64,
                    "episode {episode}, n {n}: every item once"
                );
                assert_eq!(
                    results, serial,
                    "episode {episode}, n {n}: the output is the serial output, in the order of the items"
                );
                assert!(fanned.workers <= n.max(1));
            }
        }
    }

    #[test]
    fn every_item_is_done_once_and_the_order_of_the_results_does_not_depend_on_the_threads() {
        let items: Vec<u32> = (0..64).collect();
        let first = fan_out(&items, 6, |&i| {
            std::thread::sleep(Duration::from_micros(u64::from((i * 7919) % 400)));
            i * 3
        })
        .results
        .expect("done");
        for _ in 0..5 {
            let again = fan_out(&items, 6, |&i| {
                std::thread::sleep(Duration::from_micros(u64::from((i * 104_729) % 500)));
                i * 3
            })
            .results
            .expect("done");
            assert_eq!(again, first);
        }
        assert_eq!(first, (0..64).map(|i| i * 3).collect::<Vec<_>>());
        assert!(
            fan_out(&Vec::<u32>::new(), 4, |&i| i)
                .results
                .expect("nothing to do")
                .is_empty()
        );
    }

    #[test]
    fn a_worker_that_panics_is_the_callers_panic_after_the_others_ran() {
        let items: Vec<u32> = (0..40).collect();
        let ran = AtomicUsize::new(0);
        let fanned = fan_out(&items, 4, |&i| {
            std::thread::sleep(Duration::from_millis(1));
            if i == 7 {
                panic!("the texture {i} fails");
            }
            ran.fetch_add(1, Ordering::SeqCst);
            i
        });
        // Every other item was done before the fan-out returned (nothing runs on the borrowed items afterwards).
        assert_eq!(ran.load(Ordering::SeqCst), 39);
        let payload = fanned.results.expect_err("the panic is handed back");
        assert_eq!(
            payload.downcast_ref::<String>().cloned(),
            Some("the texture 7 fails".to_string())
        );
        // The engine is still good for the next call.
        let again = fan_out(&items, 4, |&i| i + 1).results.expect("done");
        assert_eq!(again, (1..=40).collect::<Vec<_>>());
    }
}

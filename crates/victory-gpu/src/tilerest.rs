//! MOSAIC1: the pool's tiles, when they are taken again (`crate::tiles`).
//!
//! A texture made level by level (`tiles.rs`) gives its tiles back to the pool when a level is taken from it
//! (`Tiled::unmap`: the null mapping is sent on the queue first) and when the texture goes (`Drop for Tiled`), and the
//! next texture that wants tiles takes the lowest free ones, mapped to it on the queue and written whole by its upload.
//! Tiles hold what their last owner left. The pool's other kind of memory, a block of placed textures, waits 2.5 s
//! after a piece is let go before it is cut again (`pool::REST`) because lists that read a slot by index are in the air
//! for that long; the tiles do not wait.
//!
//! Two things here, both counted for `VICTORY_MOSAIC` (`crate::mosaic`):
//! - a ledger of the tiles let go (when, which submissions had begun, how many had finished, and whether the texture
//!   went or a level was taken out of a live one), checked when the tiles are taken again: tiles taken again within
//!   [`YOUNG_MS`] while a submission begun before their release has not finished is the hazard of the pool's rest, and
//!   is logged with the texture that took them;
//! - `VICTORY_TILE_REST_MS=<ms>` (off): tiles let go are held back, out of the free runs, until that many milliseconds
//!   have passed and every submission begun before they were let go has finished ([`Quarantine`]). It is the rest of
//!   the placed blocks and the "fence before reuse" for tiles, as a switch for the pilot to turn on.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// The rest of the pool's placed pieces (`pool::REST`): tiles taken again within it are young.
pub(crate) const YOUNG_MS: u64 = 2500;

/// The most held back at once, in runs; past it tiles go back at once (a bound on memory of the book, not on tiles).
const MOST_HELD: usize = 65_536;

/// `VICTORY_TILE_REST_MS`: how long tiles given back are held (0, the default: not at all). Read once.
pub(crate) fn rest_ms() -> u64 {
    static REST: OnceLock<u64> = OnceLock::new();
    *REST.get_or_init(|| parse_rest(std::env::var("VICTORY_TILE_REST_MS").ok().as_deref()))
}

fn parse_rest(text: Option<&str>) -> u64 {
    text.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms <= 60_000)
        .unwrap_or(0)
}

/// How tiles came back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The texture went.
    Drop,
    /// A level was taken out of a texture that lives.
    Unmap,
}

#[derive(Clone, Copy, Debug)]
struct Released {
    at_ms: u64,
    begun: u64,
    finished: u64,
    kind: Kind,
}

/// What taking tiles again found, summed over the tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reuse {
    /// Tiles that were let go before (the ledger knew them).
    pub(crate) known: u32,
    /// Of them, taken again within [`YOUNG_MS`].
    pub(crate) young: u32,
    /// Of them, taken again while a submission begun before the release had not finished: let go with the texture,
    /// and taken out of a live one.
    pub(crate) drop_in_air: u32,
    pub(crate) unmap_in_air: u32,
    /// The youngest of them, ms after its release, and the most submissions in the air at a release.
    pub(crate) youngest_ms: u64,
    pub(crate) most_in_air: u64,
}

/// The tiles let go, by heap (its place in the pool) and tile.
#[derive(Default)]
pub(crate) struct Ledger {
    map: HashMap<(usize, u32), Released>,
}

impl Ledger {
    pub(crate) fn release(
        &mut self,
        heap: usize,
        runs: &[(u32, u32)],
        now: u64,
        begun: u64,
        finished: u64,
        kind: Kind,
    ) {
        for &(first, tiles) in runs {
            for tile in first..first + tiles {
                self.map.insert(
                    (heap, tile),
                    Released {
                        at_ms: now,
                        begun,
                        finished,
                        kind,
                    },
                );
            }
        }
    }

    pub(crate) fn take(
        &mut self,
        heap: usize,
        runs: &[(u32, u32)],
        now: u64,
        finished: u64,
    ) -> Reuse {
        let mut r = Reuse {
            youngest_ms: u64::MAX,
            ..Reuse::default()
        };
        for &(first, tiles) in runs {
            for tile in first..first + tiles {
                let Some(was) = self.map.remove(&(heap, tile)) else {
                    continue;
                };
                r.known += 1;
                let age = now.saturating_sub(was.at_ms);
                r.youngest_ms = r.youngest_ms.min(age);
                if age < YOUNG_MS {
                    r.young += 1;
                }
                if finished < was.begun {
                    match was.kind {
                        Kind::Drop => r.drop_in_air += 1,
                        Kind::Unmap => r.unmap_in_air += 1,
                    }
                    r.most_in_air = r.most_in_air.max(was.begun - finished);
                }
            }
        }
        if r.known == 0 {
            r.youngest_ms = 0;
        }
        r
    }

    /// The heap at `heap` went back to the card (or a new one took its place): what is known of its tiles is gone.
    pub(crate) fn forget_heap(&mut self, heap: usize) {
        self.map.retain(|&(h, _), _| h != heap);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }
}

/// Tiles let go and held back.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) heap: usize,
    pub(crate) runs: Vec<(u32, u32)>,
    /// Whether the heap goes back to the card when every tile in it is free ([`crate::tiles`] `give_back_with`).
    pub(crate) release: bool,
    ready_ms: u64,
    begun: u64,
}

/// Tiles let go that wait for their rest and for the submissions begun before them.
#[derive(Default)]
pub(crate) struct Quarantine {
    held: Vec<Held>,
    tiles: u64,
}

impl Quarantine {
    /// Holds `runs` of `heap` until `rest` ms have passed and every submission up to `begun` has finished. `false`:
    /// not held (too many runs are), the caller gives them back at once.
    pub(crate) fn hold(
        &mut self,
        heap: usize,
        runs: &[(u32, u32)],
        release: bool,
        now: u64,
        begun: u64,
        rest: u64,
    ) -> bool {
        if self.held.len() >= MOST_HELD {
            return false;
        }
        self.tiles += runs.iter().map(|r| u64::from(r.1)).sum::<u64>();
        self.held.push(Held {
            heap,
            runs: runs.to_vec(),
            release,
            ready_ms: now + rest,
            begun,
        });
        true
    }

    /// What may go back now, in the order it was held.
    pub(crate) fn ready(&mut self, now: u64, finished: u64) -> Vec<Held> {
        if self.held.is_empty() {
            return Vec::new();
        }
        let (ready, later): (Vec<Held>, Vec<Held>) = self
            .held
            .drain(..)
            .partition(|h| now >= h.ready_ms && finished >= h.begun);
        self.held = later;
        self.tiles -= ready
            .iter()
            .flat_map(|h| h.runs.iter())
            .map(|r| u64::from(r.1))
            .sum::<u64>();
        ready
    }

    pub(crate) fn tiles(&self) -> u64 {
        self.tiles
    }
}

/// The ledger and the quarantine of the process.
pub(crate) static STATE: Mutex<Option<(Ledger, Quarantine)>> = Mutex::new(None);

/// Runs `f` on the process's ledger and quarantine.
pub(crate) fn with<T>(f: impl FnOnce(&mut Ledger, &mut Quarantine) -> T) -> T {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (ledger, quarantine) = guard.get_or_insert_with(Default::default);
    f(ledger, quarantine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rest_is_read_from_the_variable() {
        assert_eq!(parse_rest(None), 0);
        assert_eq!(parse_rest(Some("2500")), 2500);
        assert_eq!(parse_rest(Some(" 100 ")), 100);
        assert_eq!(parse_rest(Some("-1")), 0);
        assert_eq!(parse_rest(Some("100000")), 0);
        assert_eq!(parse_rest(Some("x")), 0);
    }

    #[test]
    fn tiles_taken_again_are_counted_by_age_and_by_what_was_in_the_air() {
        let mut ledger = Ledger::default();
        // Heap 0, tiles 4..8 let go with their texture at 1000 ms when submissions up to 50 had begun and 45 finished.
        ledger.release(0, &[(4, 4)], 1000, 50, 45, Kind::Drop);
        // Tiles 10..12 taken out of a live texture at 1500 ms, submissions up to 52 begun and 46 finished.
        ledger.release(0, &[(10, 2)], 1500, 52, 46, Kind::Unmap);
        assert_eq!(ledger.len(), 6);
        // Taken at 1800 ms with 47 finished: tiles 4 and 5 were let go 800 ms ago with submissions 48..50 not
        // finished (3 in the air), tile 10 300 ms ago with 48..52 (5).
        let r = ledger.take(0, &[(4, 2), (10, 1)], 1800, 47);
        assert_eq!(r.known, 3);
        assert_eq!(r.young, 3);
        assert_eq!((r.drop_in_air, r.unmap_in_air), (2, 1));
        assert_eq!(r.youngest_ms, 300);
        assert_eq!(r.most_in_air, 5);
        // Taken once: gone from the ledger; tiles never let go are not known.
        let again = ledger.take(0, &[(4, 2), (20, 4)], 9000, 99);
        assert_eq!(again.known, 0);
        // The rest of them, late and with nothing in the air.
        let late = ledger.take(0, &[(6, 2), (11, 1)], 9000, 99);
        assert_eq!(
            (late.known, late.young, late.drop_in_air, late.unmap_in_air),
            (3, 0, 0, 0)
        );
        assert_eq!(ledger.len(), 0);
    }

    #[test]
    fn a_heap_that_went_is_forgotten() {
        let mut ledger = Ledger::default();
        ledger.release(1, &[(0, 4)], 0, 1, 0, Kind::Drop);
        ledger.release(2, &[(0, 4)], 0, 1, 0, Kind::Drop);
        ledger.forget_heap(1);
        assert_eq!(ledger.len(), 4);
        assert_eq!(ledger.take(1, &[(0, 4)], 10, 0).known, 0);
        assert_eq!(ledger.take(2, &[(0, 4)], 10, 0).known, 4);
    }

    #[test]
    fn held_tiles_wait_for_the_rest_and_for_the_submissions_before_them() {
        let mut q = Quarantine::default();
        assert!(q.hold(0, &[(0, 3), (8, 1)], false, 1000, 20, 2500));
        assert!(q.hold(1, &[(5, 2)], true, 2000, 30, 2500));
        assert_eq!(q.tiles(), 6);
        // Too early, however far the submissions have got.
        assert!(q.ready(3000, 99).is_empty());
        // The rest is over for the first; the submission it waits for (20) has not finished.
        assert!(q.ready(3500, 19).is_empty());
        let first = q.ready(3500, 20);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].heap, first[0].release), (0, false));
        assert_eq!(first[0].runs, vec![(0, 3), (8, 1)]);
        assert_eq!(q.tiles(), 2);
        // The second waits for submission 30.
        assert!(q.ready(9000, 29).is_empty());
        let second = q.ready(9000, 30);
        assert_eq!(
            (second.len(), second[0].heap, second[0].release),
            (1, 1, true)
        );
        assert_eq!(q.tiles(), 0);
    }

    #[test]
    fn a_full_book_gives_tiles_back_at_once() {
        let mut q = Quarantine::default();
        for i in 0..MOST_HELD {
            assert!(q.hold(0, &[(i as u32 % 1024, 1)], false, 0, 0, 10));
        }
        assert!(!q.hold(0, &[(0, 1)], false, 0, 0, 10));
        assert_eq!(q.ready(10, 0).len(), MOST_HELD);
    }
}

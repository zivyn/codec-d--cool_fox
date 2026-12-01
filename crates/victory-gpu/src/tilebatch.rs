//! TILEB1: fewer calls of `ID3D12CommandQueue::UpdateTileMappings`, behind `VICTORY_TILE_BATCH` (off unless `=1`, `on` or
//! `true`).
//!
//! The census of the calls (`tasks/tileb1.md`): about 26,000 to 30,000 calls in a row, every one of them in the first
//! three minutes (the world load and the cutscene after it), ~65-80 us a call, 2.0 s in all; bursts of 2,000 to 5,000
//! calls in 5 s. Not millions: the "2,081,492" of the first reading is the line's microseconds. A call is made for
//! each *level* of a texture that is given tiles (`Tiled::give_locked`: one region of the level's tiles, on as many
//! ranges of one heap as the runs taken) and for each level taken back (`Tiled::unmap`: one region, one null range).
//! An average call maps about one tile (1.1: 27,500 tiles on 24,400 level gives): the fixed cost of a call
//! (user mode, driver, the kernel's `UpdateGpuVirtualAddress`) is the whole cost.
//!
//! The API takes arrays of regions and of ranges for ONE resource and ONE heap. So the unit that can be merged is
//! the levels one step of one texture gives (or one finish takes back): each becomes a region of one call, the runs
//! that touch in the heap become one range (the ranges are consumed in order over the tiles of all the regions, so a
//! range may cross from one region to the next), and the levels whose tiles lie in another heap are another call.
//! Ordering is that of the unbatched code: the calls are still made in the submission-time step of the list that
//! writes the levels (mapping ahead of the copy on the queue), and the null mappings in `finish_retired`, after the
//! submissions that may read the tiles have finished; the tiles go back to the pool after their null mapping was
//! made, as before. Nothing is moved to another time. The queue's own order is the fence.
//!
//! Everything that does not need a device is here and is tested: [`plan_gives`] (which pieces make which calls),
//! [`plan_unmaps`], the counters. The calls themselves are [`issue`].

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether the calls are batched: `VICTORY_TILE_BATCH=1`. Read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::defaults::on_if_on(
            crate::defaults::var_os("VICTORY_TILE_BATCH")
                .as_deref()
                .and_then(|v| v.to_str()),
        )
    })
}

/// The most regions in one call: `VICTORY_TILE_BATCH_MAX` (1 to 4,096), 64 by default. Read once. (A texture has at most
/// 15 levels; the limit is for the calls that a list of textures may make one day.)
pub(crate) fn max_regions() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_TILE_BATCH_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(64, |n| n.clamp(1, 4096))
    })
}

/// What one level (or the packed tail) takes of the pool: `tiles` tiles of the subresource `sub`, on `runs` (first tile,
/// tiles) of the heap named `heap` (its address: two heaps of the pool are never the same call, even when a place was
/// reused between two takes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece<'a> {
    pub sub: u32,
    pub tiles: u32,
    pub heap: usize,
    pub runs: &'a [(u32, u32)],
}

/// One call: `regions` (subresource, tiles) and `ranges` (first tile in the heap, tiles), `members`: the indexes of the
/// pieces it carries, in the order given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    pub heap: usize,
    pub members: Vec<usize>,
    pub regions: Vec<(u32, u32)>,
    pub ranges: Vec<(u32, u32)>,
}

impl Call {
    pub(crate) fn tiles(&self) -> u64 {
        self.regions.iter().map(|r| u64::from(r.1)).sum()
    }
}

/// The calls that map `pieces`. With `merge` false, one call a piece and its runs as taken (what the code did before
/// `VICTORY_TILE_BATCH`). With `merge` true, the pieces of one heap share a call (in the order of their first
/// appearance and, inside a call, the order given; at most `limit` regions a call, the next chunk another call), and
/// runs that touch (the next starts where the last ends, in the same heap) are one range, also across regions.
pub(crate) fn plan_gives(pieces: &[Piece], merge: bool, limit: usize) -> Vec<Call> {
    let mut calls: Vec<Call> = Vec::new();
    if !merge {
        for (i, p) in pieces.iter().enumerate() {
            calls.push(Call {
                heap: p.heap,
                members: vec![i],
                regions: vec![(p.sub, p.tiles)],
                ranges: p.runs.to_vec(),
            });
        }
        return calls;
    }
    let limit = limit.max(1);
    // The open call of each heap (index in `calls`), by order of appearance: a heap that has a full call opens another.
    let mut open: Vec<(usize, usize)> = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        let at = match open.iter().find(|o| o.0 == p.heap).map(|o| o.1) {
            Some(at) if calls[at].members.len() < limit => at,
            found => {
                calls.push(Call {
                    heap: p.heap,
                    members: Vec::new(),
                    regions: Vec::new(),
                    ranges: Vec::new(),
                });
                let at = calls.len() - 1;
                match found {
                    Some(_) => {
                        if let Some(o) = open.iter_mut().find(|o| o.0 == p.heap) {
                            o.1 = at;
                        }
                    }
                    None => open.push((p.heap, at)),
                }
                at
            }
        };
        let call = &mut calls[at];
        call.members.push(i);
        call.regions.push((p.sub, p.tiles));
        for &(start, count) in p.runs {
            match call.ranges.last_mut() {
                Some(last) if last.0.checked_add(last.1) == Some(start) => last.1 += count,
                _ => call.ranges.push((start, count)),
            }
        }
    }
    calls
}

/// A call of null mappings: `regions` (subresource, tiles), one null range for each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Unmap {
    pub regions: Vec<(u32, u32)>,
}

/// The calls that take back the levels `going` (subresource, tiles): one a level with `merge` false, else in chunks of
/// at most `limit` levels, in order.
pub(crate) fn plan_unmaps(going: &[(u32, u32)], merge: bool, limit: usize) -> Vec<Unmap> {
    let step = if merge { limit.max(1) } else { 1 };
    going
        .chunks(step)
        .map(|chunk| Unmap {
            regions: chunk.to_vec(),
        })
        .collect()
}

/// Makes the call: `regions` of `texture` on `ranges` of `heap` (or null ranges: `null`, one a region with its tiles,
/// `heap` only named), and returns the microseconds it took.
///
/// This is the only place that calls `UpdateTileMappings`, and the call is wrapped here by construction ([`wrapped`]): noted
/// in `tilecap::FLIGHT` while it lasts (the hold on the title's watchdog and the dump of a stuck title read it) and counted
/// when it ends. A caller cannot make a call that is not noted, nor note one twice.
pub(crate) fn issue(
    queue: &ID3D12CommandQueue,
    texture: &ID3D12Resource,
    heap: Option<&ID3D12Heap>,
    regions: &[(u32, u32)],
    ranges: &[(u32, u32)],
    null: bool,
) -> u64 {
    let at: Vec<D3D12_TILED_RESOURCE_COORDINATE> = regions
        .iter()
        .map(|&(sub, _)| D3D12_TILED_RESOURCE_COORDINATE {
            X: 0,
            Y: 0,
            Z: 0,
            Subresource: sub,
        })
        .collect();
    let size: Vec<D3D12_TILE_REGION_SIZE> = regions
        .iter()
        .map(|&(_, tiles)| D3D12_TILE_REGION_SIZE {
            NumTiles: tiles,
            ..Default::default()
        })
        .collect();
    let flag = if null {
        D3D12_TILE_RANGE_FLAG_NULL
    } else {
        D3D12_TILE_RANGE_FLAG_NONE
    };
    let flags = vec![flag; ranges.len()];
    let starts: Vec<u32> = ranges.iter().map(|r| if null { 0 } else { r.0 }).collect();
    let counts: Vec<u32> = ranges.iter().map(|r| r.1).collect();
    let tiles: u64 = regions.iter().map(|r| u64::from(r.1)).sum();
    wrapped(
        if null { Kind::Unmap } else { Kind::Give },
        tiles.min(u64::from(u32::MAX)) as u32,
        ranges.len() as u32,
        || {
            // SAFETY: a live reserved texture and (named) heap of ours; `regions.len()` regions of the given tiles from each
            // subresource's first tile; `ranges.len()` ranges whose counts add up to the regions' tiles, in arrays of that
            // length that live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    texture,
                    regions.len() as u32,
                    Some(at.as_ptr()),
                    Some(size.as_ptr()),
                    heap,
                    ranges.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        },
    )
}

/// Runs `call` (one `UpdateTileMappings` of `tiles` tiles on `runs` runs) noted in the calls in flight of the process
/// while it lasts, then counted: a give through `tilecap::spent` (the long-call counters and the cap's window), an unmap
/// through `tilecap::long` (the long-call counters only: it gives memory back, so it is never charged to the window).
/// Returns the microseconds from the note to the end.
fn wrapped(kind: Kind, tiles: u32, runs: u32, call: impl FnOnce()) -> u64 {
    wrapped_in(
        &crate::tilecap::FLIGHT,
        crate::stuck::clock_ms,
        &mut counted,
        kind,
        tiles,
        runs,
        call,
    )
}

/// Where a call that ended is counted: the process-wide counters of `tilecap`.
fn counted(kind: Kind, tiles: u32, runs: u32, micros: u64) {
    match kind {
        Kind::Give => crate::tilecap::spent(tiles, runs, micros),
        Kind::Unmap => crate::tilecap::long(runs, micros),
    }
}

/// [`wrapped`] on the given calls in flight, clock and counter, so that a test can watch one call without the process-wide
/// state: `enter`, `call`, the end of the note (also if `call` unwinds), then `count` once.
fn wrapped_in(
    flight: &crate::tilecap::Flight,
    clock: fn() -> u64,
    count: &mut dyn FnMut(Kind, u32, u32, u64),
    kind: Kind,
    tiles: u32,
    runs: u32,
    call: impl FnOnce(),
) -> u64 {
    let began = std::time::Instant::now();
    let noted = flight.enter_at(clock(), clock, tiles, runs);
    call();
    drop(noted);
    let micros = began.elapsed().as_micros() as u64;
    count(kind, tiles, runs, micros);
    micros
}

// ---- counters (both arms: the unbatched code counts through the same function, one region a call) ----

/// The two kinds of call.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Give = 0,
    Unmap = 1,
}

const BUCKETS: usize = 5;
// Per kind: calls, regions, tiles, ranges, microseconds, most regions in one call, then BUCKETS of regions a call, then
// BUCKETS of tiles a call.
const CALLS: usize = 0;
const REGIONS: usize = 1;
const TILES: usize = 2;
const RANGES: usize = 3;
const MICROS: usize = 4;
const MOST: usize = 5;
const BY_REGIONS: usize = 6;
const BY_TILES: usize = BY_REGIONS + BUCKETS;
const WIDTH: usize = BY_TILES + BUCKETS;

static COUNTS: [AtomicU64; 2 * WIDTH] = [const { AtomicU64::new(0) }; 2 * WIDTH];

/// The bucket of a count of regions: 1, 2, 3-4, 5-8, 9 or more.
pub(crate) fn bucket_regions(n: u64) -> usize {
    match n {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

/// The bucket of a count of tiles: 1, 2-3, 4-15, 16-63, 64 or more.
pub(crate) fn bucket_tiles(n: u64) -> usize {
    match n {
        0..=1 => 0,
        2..=3 => 1,
        4..=15 => 2,
        16..=63 => 3,
        _ => 4,
    }
}

/// A call was made: `regions`, `tiles`, `ranges`, `micros` in it.
pub(crate) fn note(kind: Kind, regions: u64, tiles: u64, ranges: u64, micros: u64) {
    let base = kind as usize * WIDTH;
    let c = &COUNTS[base..base + WIDTH];
    c[CALLS].fetch_add(1, Ordering::Relaxed);
    c[REGIONS].fetch_add(regions, Ordering::Relaxed);
    c[TILES].fetch_add(tiles, Ordering::Relaxed);
    c[RANGES].fetch_add(ranges, Ordering::Relaxed);
    c[MICROS].fetch_add(micros, Ordering::Relaxed);
    c[MOST].fetch_max(regions, Ordering::Relaxed);
    c[BY_REGIONS + bucket_regions(regions)].fetch_add(1, Ordering::Relaxed);
    c[BY_TILES + bucket_tiles(tiles)].fetch_add(1, Ordering::Relaxed);
}

/// Since the start, one kind: calls, regions, tiles, ranges, microseconds.
fn totals(kind: Kind) -> [u64; 5] {
    let base = kind as usize * WIDTH;
    std::array::from_fn(|i| COUNTS[base + i].load(Ordering::Relaxed))
}

/// The line of the log, every 5 s (after the texture queue's line): both arms, so a row with the switch and one without
/// read the same fields. Calls a second, tiles and regions a call, the microseconds in calls a frame of the title.
pub(crate) fn line() {
    static BEFORE: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    static AT: std::sync::Mutex<Option<(std::time::Instant, u64)>> = std::sync::Mutex::new(None);
    let now = std::time::Instant::now();
    let frame = crate::frame::current();
    let (secs, frames) = {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let before = at.replace((now, frame));
        match before {
            Some((t, f)) => (
                now.duration_since(t).as_secs_f64().max(0.001),
                frame.saturating_sub(f),
            ),
            None => return,
        }
    };
    let mut d = [[0u64; 5]; 2];
    for (k, kind) in [Kind::Give, Kind::Unmap].into_iter().enumerate() {
        let t = totals(kind);
        for i in 0..5 {
            d[k][i] = t[i].saturating_sub(BEFORE[k * 5 + i].swap(t[i], Ordering::Relaxed));
        }
    }
    let calls = d[0][0] + d[1][0];
    if calls == 0 && totals(Kind::Give)[0] == 0 {
        return;
    }
    let micros = d[0][4] + d[1][4];
    let per = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let hist = |kind: Kind, from: usize| -> String {
        let base = kind as usize * WIDTH + from;
        (0..BUCKETS)
            .map(|i| COUNTS[base + i].load(Ordering::Relaxed).to_string())
            .collect::<Vec<_>>()
            .join("/")
    };
    let most = |kind: Kind| COUNTS[kind as usize * WIDTH + MOST].load(Ordering::Relaxed);
    tracing::info!(
        "tile mapping calls (VICTORY_TILE_BATCH, {}; at most {} regions a call): since the line before {} calls ({:.0} a second; {:.1} a frame), \
         {} microseconds in them ({:.0} a frame, {:.0} a call); gives: {} calls, {:.2} regions and {:.2} tiles and {:.2} ranges a call, {:.0} microseconds a call; \
         unmaps: {} calls, {:.2} regions and {:.2} tiles a call, {:.0} microseconds a call; in all: gives by regions a call (1/2/3-4/5-8/9+) {}, by tiles a call (1/2-3/4-15/16-63/64+) {}, most regions in one call {}; \
         unmaps by regions {}, by tiles {}, most regions {}",
        if on() { "on" } else { "off" },
        max_regions(),
        calls,
        calls as f64 / secs,
        per(calls, frames),
        micros,
        per(micros, frames),
        per(micros, calls),
        d[0][0],
        per(d[0][1], d[0][0]),
        per(d[0][2], d[0][0]),
        per(d[0][3], d[0][0]),
        per(d[0][4], d[0][0]),
        d[1][0],
        per(d[1][1], d[1][0]),
        per(d[1][2], d[1][0]),
        per(d[1][4], d[1][0]),
        hist(Kind::Give, BY_REGIONS),
        hist(Kind::Give, BY_TILES),
        most(Kind::Give),
        hist(Kind::Unmap, BY_REGIONS),
        hist(Kind::Unmap, BY_TILES),
        most(Kind::Unmap),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(sub: u32, heap: usize, runs: &[(u32, u32)]) -> (u32, usize, Vec<(u32, u32)>) {
        (sub, heap, runs.to_vec())
    }

    fn pieces(src: &[(u32, usize, Vec<(u32, u32)>)]) -> Vec<Piece<'_>> {
        src.iter()
            .map(|(sub, heap, runs)| Piece {
                sub: *sub,
                tiles: runs.iter().map(|r| r.1).sum(),
                heap: *heap,
                runs,
            })
            .collect()
    }

    /// Every tile of every piece, in order, as (sub, heap, tile in heap): what the calls must map, however they cut it.
    fn mapped_by_pieces(p: &[Piece]) -> Vec<(u32, usize, u32)> {
        let mut out = Vec::new();
        for piece in p {
            let mut k = 0;
            for &(start, count) in piece.runs {
                for t in 0..count {
                    out.push((piece.sub, piece.heap, start + t));
                    k += 1;
                }
            }
            assert_eq!(k, piece.tiles);
        }
        out.sort_unstable();
        out
    }

    /// The same from the calls: walk each call's ranges over the tiles of its regions in order.
    fn mapped_by_calls(calls: &[Call]) -> Vec<(u32, usize, u32)> {
        let mut out = Vec::new();
        for call in calls {
            let mut heap_tiles = call
                .ranges
                .iter()
                .flat_map(|&(s, c)| (0..c).map(move |t| s + t));
            for &(sub, tiles) in &call.regions {
                for _ in 0..tiles {
                    out.push((
                        sub,
                        call.heap,
                        heap_tiles.next().expect("a range for every tile"),
                    ));
                }
            }
            assert!(
                heap_tiles.next().is_none(),
                "the ranges cover exactly the tiles of the regions"
            );
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn unmerged_is_one_call_a_piece_with_the_runs_as_taken() {
        let src = [
            piece(0, 7, &[(0, 3), (10, 2)]),
            piece(1, 7, &[(5, 1)]),
            piece(5, 9, &[(0, 1)]),
        ];
        let p = pieces(&src);
        let calls = plan_gives(&p, false, 64);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].ranges, vec![(0, 3), (10, 2)]);
        assert_eq!(calls[0].regions, vec![(0, 5)]);
        assert_eq!(calls[1].members, vec![1]);
        assert_eq!(calls[2].heap, 9);
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
    }

    #[test]
    fn one_heap_is_one_call_in_the_order_given() {
        let src = [
            piece(3, 7, &[(8, 2)]),
            piece(1, 7, &[(20, 1)]),
            piece(5, 7, &[(0, 1)]),
        ];
        let p = pieces(&src);
        let calls = plan_gives(&p, true, 64);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].members, vec![0, 1, 2]);
        assert_eq!(calls[0].regions, vec![(3, 2), (1, 1), (5, 1)]);
        assert_eq!(calls[0].ranges, vec![(8, 2), (20, 1), (0, 1)]);
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
    }

    #[test]
    fn runs_that_touch_are_one_range_also_across_regions() {
        // level 2 on tiles 0..2, level 3 on 2..3, the packed tail on 3..4: one range of four; a gap breaks it; a region's
        // own runs that touch join too.
        let src = [
            piece(2, 4, &[(0, 2)]),
            piece(3, 4, &[(2, 1)]),
            piece(4, 4, &[(3, 1)]),
            piece(5, 4, &[(7, 1)]),
            piece(6, 4, &[(10, 2), (12, 1)]),
        ];
        let p = pieces(&src);
        let calls = plan_gives(&p, true, 64);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].ranges, vec![(0, 4), (7, 1), (10, 3)]);
        assert_eq!(calls[0].regions.len(), 5);
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
    }

    #[test]
    fn a_range_is_not_merged_backwards_or_over_a_gap() {
        let src = [
            piece(0, 1, &[(5, 1)]),
            piece(1, 1, &[(4, 1)]),
            piece(2, 1, &[(7, 1)]),
        ];
        let p = pieces(&src);
        let calls = plan_gives(&p, true, 64);
        assert_eq!(calls[0].ranges, vec![(5, 1), (4, 1), (7, 1)]);
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
    }

    #[test]
    fn heaps_do_not_share_a_call_and_keep_their_first_appearance_order() {
        let src = [
            piece(0, 10, &[(0, 1)]),
            piece(1, 20, &[(0, 1)]),
            piece(2, 10, &[(1, 1)]),
            piece(3, 20, &[(1, 2)]),
            piece(4, 30, &[(0, 1)]),
        ];
        let p = pieces(&src);
        let calls = plan_gives(&p, true, 64);
        assert_eq!(
            calls.iter().map(|c| c.heap).collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
        assert_eq!(calls[0].members, vec![0, 2]);
        assert_eq!(calls[1].members, vec![1, 3]);
        assert_eq!(calls[0].ranges, vec![(0, 2)]);
        assert_eq!(calls[1].ranges, vec![(0, 3)]);
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
    }

    #[test]
    fn the_limit_cuts_a_call_and_the_next_one_goes_on_in_order() {
        let src: Vec<_> = (0..7).map(|i| piece(i, 5, &[(i * 3, 2)])).collect();
        let p = pieces(&src);
        let calls = plan_gives(&p, true, 3);
        assert_eq!(
            calls.iter().map(|c| c.members.clone()).collect::<Vec<_>>(),
            vec![vec![0, 1, 2], vec![3, 4, 5], vec![6]]
        );
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
        // a limit of 0 is 1
        assert_eq!(plan_gives(&p, true, 0).len(), 7);
    }

    #[test]
    fn a_full_call_of_one_heap_does_not_close_another_heap_s_call() {
        let src = [
            piece(0, 1, &[(0, 1)]),
            piece(1, 2, &[(0, 1)]),
            piece(2, 1, &[(1, 1)]),
            piece(3, 2, &[(1, 1)]),
            piece(4, 1, &[(2, 1)]),
        ];
        let p = pieces(&src);
        let calls = plan_gives(&p, true, 2);
        // heap 1: pieces 0,2 then 4; heap 2: pieces 1,3.
        let members: Vec<_> = calls.iter().map(|c| (c.heap, c.members.clone())).collect();
        assert_eq!(
            members,
            vec![(1, vec![0, 2]), (2, vec![1, 3]), (1, vec![4])]
        );
        assert_eq!(mapped_by_calls(&calls), mapped_by_pieces(&p));
    }

    #[test]
    fn nothing_is_dropped_whatever_the_pieces_look_like() {
        // A small deterministic generator: random pieces over three heaps, every limit, both arms.
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        for round in 0..400 {
            let count = 1 + next(9) as usize;
            let mut src = Vec::new();
            let mut cursor = [0u32; 3];
            for i in 0..count {
                let heap = 100 + next(3) as usize;
                let mut runs = Vec::new();
                for _ in 0..1 + next(3) {
                    let gap = if next(2) == 0 { 0 } else { 1 + next(4) as u32 };
                    cursor[heap - 100] += gap;
                    let n = 1 + next(5) as u32;
                    runs.push((cursor[heap - 100], n));
                    cursor[heap - 100] += n;
                }
                src.push((i as u32, heap, runs));
            }
            let p = pieces(&src);
            let want = mapped_by_pieces(&p);
            for merge in [false, true] {
                for limit in [1, 2, 3, 64] {
                    let calls = plan_gives(&p, merge, limit);
                    assert_eq!(
                        mapped_by_calls(&calls),
                        want,
                        "round {round} merge {merge} limit {limit}"
                    );
                    let mut seen: Vec<usize> = calls
                        .iter()
                        .flat_map(|c| c.members.iter().copied())
                        .collect();
                    seen.sort_unstable();
                    assert_eq!(
                        seen,
                        (0..count).collect::<Vec<_>>(),
                        "every piece in exactly one call"
                    );
                    for c in &calls {
                        assert!(
                            c.members.windows(2).all(|w| w[0] < w[1]),
                            "members in the order given"
                        );
                        assert!(c.members.iter().all(|&m| p[m].heap == c.heap));
                        assert_eq!(
                            c.tiles(),
                            c.ranges.iter().map(|r| u64::from(r.1)).sum::<u64>()
                        );
                        if merge {
                            assert!(c.members.len() <= limit);
                            assert!(
                                c.ranges.windows(2).all(|w| w[0].0 + w[0].1 != w[1].0),
                                "touching ranges are merged"
                            );
                        }
                    }
                    if !merge {
                        assert_eq!(calls.len(), count);
                    }
                    assert!(calls.len() <= count);
                }
            }
        }
    }

    #[test]
    fn unmaps_unbatched_are_one_a_level_and_batched_are_chunks_in_order() {
        let going = [(0, 4), (1, 2), (2, 1), (5, 1), (6, 1)];
        let one = plan_unmaps(&going, false, 64);
        assert_eq!(one.len(), 5);
        assert!(one.iter().all(|u| u.regions.len() == 1));
        let all = plan_unmaps(&going, true, 64);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].regions, going.to_vec());
        let two = plan_unmaps(&going, true, 2);
        assert_eq!(
            two.iter().map(|u| u.regions.clone()).collect::<Vec<_>>(),
            vec![vec![(0, 4), (1, 2)], vec![(2, 1), (5, 1)], vec![(6, 1)]]
        );
        let flat: Vec<_> = two.iter().flat_map(|u| u.regions.clone()).collect();
        assert_eq!(flat, going.to_vec());
        assert!(plan_unmaps(&[], true, 8).is_empty());
    }

    #[test]
    fn the_buckets_cover_every_count_once() {
        assert_eq!(
            [1, 2, 3, 4, 5, 8, 9, 100].map(bucket_regions),
            [0, 1, 2, 2, 3, 3, 4, 4]
        );
        assert_eq!(
            [1, 2, 3, 4, 15, 16, 63, 64, 1000].map(bucket_tiles),
            [0, 1, 1, 2, 2, 3, 3, 4, 4]
        );
        assert_eq!(bucket_regions(0), 0);
        assert_eq!(bucket_tiles(0), 0);
    }

    #[test]
    fn the_counters_add_up_by_kind() {
        let before = totals(Kind::Unmap);
        note(Kind::Unmap, 3, 7, 3, 120);
        note(Kind::Unmap, 1, 1, 1, 10);
        let after = totals(Kind::Unmap);
        assert_eq!(after[0] - before[0], 2);
        assert_eq!(after[1] - before[1], 4);
        assert_eq!(after[2] - before[2], 8);
        assert_eq!(after[3] - before[3], 4);
        assert_eq!(after[4] - before[4], 130);
        assert!(COUNTS[WIDTH + MOST].load(Ordering::Relaxed) >= 3);
    }

    fn fake_clock() -> u64 {
        5_000
    }

    #[test]
    fn a_call_is_noted_while_it_lasts_and_counted_once() {
        for kind in [Kind::Give, Kind::Unmap] {
            let flight = crate::tilecap::Flight::new();
            let mut seen_counts = Vec::new();
            for call_no in 1..=3u32 {
                let micros = wrapped_in(
                    &flight,
                    fake_clock,
                    &mut |k, tiles, runs, us| seen_counts.push((k as usize, tiles, runs, us)),
                    kind,
                    10 * call_no,
                    call_no,
                    || {
                        // In flight inside the call, as the call it is: the hold and the dump of a stuck title see it.
                        assert_eq!(flight.in_flight(), 1);
                        let seen = flight.oldest(fake_clock()).expect("the call is noted");
                        assert_eq!((seen.tiles, seen.runs), (10 * call_no, call_no));
                    },
                );
                // Out of flight after it, and not yet counted by anything but the end of the call.
                assert_eq!(flight.in_flight(), 0);
                assert_eq!(seen_counts.len(), call_no as usize);
                assert_eq!(seen_counts.last().map(|c| c.3), Some(micros));
            }
            // Entered and left as often as counted, and each counted once with its own tiles and runs.
            assert_eq!(flight.last().3, 3);
            assert_eq!(
                seen_counts
                    .iter()
                    .map(|c| (c.0, c.1, c.2))
                    .collect::<Vec<_>>(),
                (1..=3)
                    .map(|n| (kind as usize, 10 * n, n))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn a_call_that_unwinds_leaves_no_note_behind_and_is_not_counted() {
        let flight = crate::tilecap::Flight::new();
        let mut ended = 0;
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wrapped_in(
                &flight,
                fake_clock,
                &mut |_, _, _, _| ended += 1,
                Kind::Give,
                1,
                1,
                || panic!("the call failed"),
            )
        }));
        assert!(out.is_err());
        assert_eq!(flight.in_flight(), 0);
        assert_eq!(flight.last().3, 1);
        assert_eq!(ended, 0);
    }

    #[test]
    fn an_unmap_reaches_the_long_call_counters() {
        use std::sync::atomic::Ordering::Relaxed;
        let over = |i: usize| crate::tilecap::STATS[i].load(Relaxed);
        let (c10, c100) = (
            over(crate::tilecap::CALLS_OVER_10MS),
            over(crate::tilecap::CALLS_OVER_100MS),
        );
        counted(Kind::Unmap, 5, 5, 200_000);
        // (Counters only grow, so other tests in the process cannot make this fail.)
        assert!(over(crate::tilecap::CALLS_OVER_10MS) > c10);
        assert!(over(crate::tilecap::CALLS_OVER_100MS) > c100);
        assert!(over(crate::tilecap::CALL_LONGEST_US) >= 200_000);
    }
}

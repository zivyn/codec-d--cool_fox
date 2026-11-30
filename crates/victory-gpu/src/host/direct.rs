//! The bytes a refresh takes into a copy in the card's memory, also written into upload memory that the submission
//! which sends them copies from (`VICTORY_UPLOAD_DIRECT`; off by default, live in the A/B).
//!
//! A byte that title memory changes crosses the PC's memory three times before the card has it: title memory into the
//! copy's CPU side (the refresh, `Shadow::copy`), the CPU side into the submission's upload memory (`send::take`, taken
//! as it was when the submission was prepared, because the next refreshes write the same CPU side), and the upload
//! memory into the card (`CopyBufferRegion`). The second crossing reads the CPU side cold, some 10 to 26 MB a frame, on
//! the submitting thread and the threads it wakes for it (profile LANE7: `send::take` 2.76 ms of the lane, 1.95 of it
//! the CRT's `memcpy` and 0.5 the join of the pool).
//!
//! With the switch the refresh writes what it copied into upload memory as well, while the bytes are in its cache
//! (`Shadow::card_copied`), and notes where ([`Rec`]) beside the range it notes dirty, under the same lock. What the
//! CPU side holds is not changed: it is still the copy's complete mirror, the reference of every compare, so the
//! upload memory is a second copy of bytes the CPU side holds, never the only one, and a submission may always take
//! its bytes out of the CPU side as before. That is the whole of the safety argument, and what the rest keeps:
//!
//! - **A record is the CPU side's bytes of its range, or it is not there.** Every writer of a copy's CPU side that
//!   notes a range dirty (`Shadow::card_changed_runs`: the refresh's other ways, the merge under flights' writes, the
//!   landing's merge, `resend`) takes that range out of the records first ([`clip`], under the dirty lock); the one
//!   writer that does not note (`Shadow::placed_copy`) clips too. The landings and the relay's merge never write what
//!   is dirty ([`Shadow::land_card_skipping`] skips it). So records lie inside dirty ranges, never overlap one another
//!   (the newest note clips the older ones), and equal the CPU side's bytes where they are.
//! - **The submission takes ranges and records together** (`dirty_of_with`, under the same lock), and plans its sends
//!   ([`plan`]): the parts of each dirty range that records cover are copied from upload memory by their own
//!   `CopyBufferRegion`, the rest from the CPU side as before (`send::take`). A range that is a few words (pairs) or a
//!   submission that crosses on the copy queue (`stage`) takes everything from the CPU side.
//! - **GPU lifetime.** Upload memory comes in chunks ([`Chunk`]) cut by a bump allocator, each segment written once,
//!   before its record is noted, and never again: a chunk is reused only when no one holds it any more and the last
//!   one to let go is a submission that has run (`send::give_back`, which is after the fence of the submission that
//!   read it, as the memory of `send::Memory` always was): [`Pool::release`] puts a chunk in the spare list only if it
//!   is the last holder (`Arc::into_inner`); a chunk let go of by anything else is dropped, not reused. A chunk is
//!   never written again from below its bump point, so a segment is never overwritten while a submission may read
//!   it, wraparound or not.

use super::*;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

/// Whether the refreshes write what they copy into upload memory too, and the submissions send from it where they can
/// (`VICTORY_UPLOAD_DIRECT=1`). Read at each copy, and at each submission's taking: it may change at any instant,
/// because a record is only an addition to what the CPU side holds.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    match FORCED.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    super::send::own() && crate::ab::live_flag!("VICTORY_UPLOAD_DIRECT")
}

/// For the tests: 0 as the switch says, 1 off, 2 on; and with it on, the pool's chunks are plain memory.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// A segment is cut to this (CopyBufferRegion needs none, a cache line is kind to the writer).
const ALIGN: u64 = 16;

/// What a chunk is: upload memory is created and mapped once, in this size.
const CHUNK: u64 = if cfg!(test) { 4 << 20 } else { 16 << 20 };

/// What goes through upload memory at the refresh: at least this many bytes (less are the pairs' or a copy of their own, as
/// before), and at most this many (a longer range, copied whole by many threads, is taken from the CPU side).
pub(crate) const LEAST: usize = 512;
pub(crate) const MOST: usize = 4 << 20;

/// The most records a copy keeps between two takings (more are left to the CPU side).
pub(crate) const RECORDS: usize = 1024;

/// Since the last frame-rate line: bytes written into upload memory by the refreshes, records made, pieces a submission
/// sent from them, the bytes of those pieces.
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A piece of upload memory, mapped: bytes written once by a refresh, read by the card.
pub(crate) struct Chunk {
    /// `None` only in tests (plain memory).
    pub(crate) buffer: Option<ID3D12Resource>,
    data: usize,
    size: u64,
    used: AtomicU64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping; the bytes of a segment are written by one thread before the
// segment is made known and read after, and a segment is cut once.
unsafe impl Send for Chunk {}
// SAFETY: as above.
unsafe impl Sync for Chunk {}

impl Chunk {
    /// A chunk of plain memory (tests): `memory` stays where it is.
    #[cfg(test)]
    pub(crate) fn plain(memory: &'static mut [u8]) -> Chunk {
        Chunk {
            buffer: None,
            data: memory.as_mut_ptr() as usize,
            size: memory.len() as u64,
            used: AtomicU64::new(0),
        }
    }

    /// Writes `n` bytes from `from` at `at` of the chunk.
    ///
    /// # Safety
    /// `[at, at + n)` is a segment of this chunk that the caller cut, and `from` holds `n` bytes.
    pub(crate) unsafe fn write(&self, at: u64, from: *const u8, n: usize) {
        debug_assert!(at + n as u64 <= self.size);
        // SAFETY: the caller's; the mapping lives as long as the chunk.
        unsafe { std::ptr::copy_nonoverlapping(from, (self.data + at as usize) as *mut u8, n) };
    }

    /// The bytes `[at, at + n)`.
    ///
    /// # Safety
    /// A segment written and not written again.
    #[cfg(test)]
    pub(crate) unsafe fn read(&self, at: u64, n: usize) -> &[u8] {
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts((self.data + at as usize) as *const u8, n) }
    }

    /// Where the memory is (tests).
    #[cfg(test)]
    pub(crate) fn address(&self) -> usize {
        self.data
    }
}

/// `n` bytes cut from `used` of a chunk of `size`: where, if there is room.
fn bump(used: &AtomicU64, size: u64, n: u64) -> Option<u64> {
    let n = n.next_multiple_of(ALIGN);
    let mut at = used.load(Ordering::Relaxed);
    loop {
        if at + n > size {
            return None;
        }
        match used.compare_exchange_weak(at, at + n, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(at),
            Err(now) => at = now,
        }
    }
}

/// What a pool makes a chunk of: the buffer (none in tests) and where its memory is.
type Made = (Option<ID3D12Resource>, usize);

/// Chunks of upload memory: the one being cut, and spare ones.
pub(crate) struct Pool {
    current: std::sync::RwLock<Option<Arc<Chunk>>>,
    spare: Mutex<Vec<Chunk>>,
    make: fn(u64) -> Option<Made>,
    chunk: u64,
    /// The most chunks kept spare.
    kept: usize,
}

impl Pool {
    pub(crate) const fn new(make: fn(u64) -> Option<Made>, chunk: u64, kept: usize) -> Pool {
        Pool {
            current: std::sync::RwLock::new(None),
            spare: Mutex::new(Vec::new()),
            make,
            chunk,
            kept,
        }
    }

    /// A segment of `n` bytes (a chunk and where in it); `None` if it is too long for the pool's chunks or no memory can be made.
    pub(crate) fn alloc(&self, n: usize) -> Option<(Arc<Chunk>, u64)> {
        let n = n as u64;
        if n == 0 || n.next_multiple_of(ALIGN) > self.chunk / 4 {
            return None;
        }
        loop {
            {
                let current = self.current.read().unwrap_or_else(|e| e.into_inner());
                if let Some(chunk) = current.as_ref()
                    && let Some(at) = bump(&chunk.used, chunk.size, n)
                {
                    return Some((chunk.clone(), at));
                }
            }
            let mut current = self.current.write().unwrap_or_else(|e| e.into_inner());
            // (Another thread may have put a new one there while this waited for the lock.)
            if let Some(chunk) = current.as_ref()
                && let Some(at) = bump(&chunk.used, chunk.size, n)
            {
                return Some((chunk.clone(), at));
            }
            let fresh = Arc::new(self.fresh()?);
            if let Some(old) = current.replace(fresh) {
                // (Nobody else holds it, if the pool's was the last: not in the air, not noted: it is spare again.)
                self.release(old);
            }
        }
    }

    /// A spare chunk, rewound, or a new one.
    fn fresh(&self) -> Option<Chunk> {
        let spare = self.spare.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(chunk) = spare {
            chunk.used.store(0, Ordering::Relaxed);
            return Some(chunk);
        }
        let (buffer, data) = (self.make)(self.chunk)?;
        Some(Chunk {
            buffer,
            data,
            size: self.chunk,
            used: AtomicU64::new(0),
        })
    }

    /// A holder of `chunk` lets go of it for good, and what it read is done with (the submission has run). If no one else
    /// holds it, it is spare; if others do, the last of them will find it so (or, if that is not a call of this, it is
    /// dropped).
    pub(crate) fn release(&self, chunk: Arc<Chunk>) {
        let Some(chunk) = Arc::into_inner(chunk) else {
            return;
        };
        let mut spare = self.spare.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < self.kept {
            spare.push(chunk);
        }
        // (Else it is dropped with the lock held: the buffer's release is short.)
    }

    /// Lets go of spare chunks while the pool holds more than `bytes` in all; the bytes let go.
    pub(crate) fn trim_to(&self, bytes: u64, wait: bool) -> u64 {
        let mut gone = 0;
        let mut freed = Vec::new();
        {
            let Some(mut spare) = (if wait { Some(self.spare.lock().unwrap_or_else(|e| e.into_inner())) } else { crate::rescue::try_lock(&self.spare) }) else {
                return 0;
            };
            while spare.iter().map(|c| c.size).sum::<u64>() > bytes && !spare.is_empty() {
                let chunk = spare.remove(0);
                gone += chunk.size;
                freed.push(chunk);
            }
        }
        drop(freed);
        gone
    }

    /// Chunks spare, and the chunk being cut has this many bytes cut already (tests, the memory line).
    #[cfg(test)]
    pub(crate) fn spare_chunks(&self) -> usize {
        self.spare.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// The pool of the process.
static POOL: Pool = Pool::new(make, CHUNK, 3);

pub(crate) fn pool() -> &'static Pool {
    &POOL
}

fn make(size: u64) -> Option<Made> {
    #[cfg(test)]
    if FORCED.load(Ordering::Relaxed) == 2 {
        let memory = vec![0u8; size as usize].into_boxed_slice();
        let data = Box::leak(memory).as_mut_ptr() as usize;
        return Some((None, data));
    }
    let host = super::host()?;
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || {
        "bytes the refreshes took into upload memory".into()
    });
    Some((Some(buffer), data as usize))
}

/// Bytes of a copy's CPU side at offsets `[from, to)`, also at `at` of a chunk.
pub(crate) struct Rec {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) chunk: Arc<Chunk>,
    pub(crate) at: u64,
}

/// `[from, to)` is not what the records say any more: the parts of records that lie in it go.
pub(crate) fn clip(recs: &mut Vec<Rec>, from: usize, to: usize) {
    if from >= to {
        return;
    }
    let mut tail: Vec<Rec> = Vec::new();
    let mut i = 0;
    while i < recs.len() {
        let (rf, rt, at) = (recs[i].from, recs[i].to, recs[i].at);
        if rt <= from || rf >= to {
            i += 1;
        } else if rf >= from && rt <= to {
            recs.swap_remove(i);
        } else if rf < from && rt > to {
            tail.push(Rec {
                from: to,
                to: rt,
                chunk: recs[i].chunk.clone(),
                at: at + (to - rf) as u64,
            });
            recs[i].to = from;
            i += 1;
        } else if rf < from {
            recs[i].to = from;
            i += 1;
        } else {
            recs[i].from = to;
            recs[i].at = at + (to - rf) as u64;
            i += 1;
        }
    }
    recs.extend(tail);
}

/// A part of a dirty range: `rec` (an index into the records) if the records hold its bytes, at `at` of the record's chunk.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) rec: Option<usize>,
    pub(crate) at: u64,
}

/// The dirty range `[a, b)` as pieces in order that the records (disjoint, sorted by `from`) cover, and those they do not.
/// Neighbours that continue each other (the same chunk, one place after the other) are one piece.
pub(crate) fn plan(range: (usize, usize), recs: &[Rec]) -> Vec<Piece> {
    let (a, b) = range;
    let mut pieces: Vec<Piece> = Vec::new();
    let mut cursor = a;
    let first = recs.partition_point(|r| r.to <= a);
    for (i, r) in recs.iter().enumerate().skip(first) {
        if r.from >= b {
            break;
        }
        let (lo, hi) = (r.from.max(a), r.to.min(b));
        if lo >= hi {
            continue;
        }
        if cursor < lo {
            pieces.push(Piece {
                from: cursor,
                to: lo,
                rec: None,
                at: 0,
            });
        }
        let at = r.at + (lo - r.from) as u64;
        match pieces.last_mut() {
            Some(last)
                if last.to == lo
                    && last
                        .rec
                        .is_some_and(|j| Arc::ptr_eq(&recs[j].chunk, &r.chunk))
                    && last.at + (last.to - last.from) as u64 == at =>
            {
                last.to = hi;
            }
            _ => pieces.push(Piece {
                from: lo,
                to: hi,
                rec: Some(i),
                at,
            }),
        }
        cursor = hi;
    }
    if cursor < b {
        pieces.push(Piece {
            from: cursor,
            to: b,
            rec: None,
            at: 0,
        });
    }
    pieces
}

/// One range sent by a copy command: where in the copy, which buffer it is read from (0: the submission's memory or its stage;
/// `k`: the chunk `k - 1` of the submission's chunks), where in that buffer, and how many bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) at: usize,
    pub(crate) source: u32,
    pub(crate) from: u64,
    pub(crate) n: usize,
}

/// A copy's dirty `ranges` cut by its records (sorted here): what a submission still sends from the CPU side (the ranges
/// for which `stays` is true whole, and the parts no record holds), and the runs it sends from the records, with the
/// chunks they read added to `chunks` (once each, in the order met; a run's `source` is the place + 1).
pub(crate) fn sources(
    ranges: &[(usize, usize)],
    recs: &mut [Rec],
    chunks: &mut Vec<Arc<Chunk>>,
    stays: impl Fn(usize, usize) -> bool,
) -> (Vec<(usize, usize)>, Vec<Run>) {
    recs.sort_unstable_by_key(|rec| rec.from);
    let (mut mine, mut runs) = (Vec::with_capacity(ranges.len()), Vec::new());
    for &(a, b) in ranges {
        if stays(a, b) {
            mine.push((a, b));
            continue;
        }
        for piece in plan((a, b), recs) {
            let Some(r) = piece.rec else {
                mine.push((piece.from, piece.to));
                continue;
            };
            let chunk = &recs[r].chunk;
            let k = match chunks.iter().position(|c| Arc::ptr_eq(c, chunk)) {
                Some(k) => k,
                None => {
                    chunks.push(chunk.clone());
                    chunks.len() - 1
                }
            };
            runs.push(Run {
                at: piece.from,
                source: k as u32 + 1,
                from: piece.at,
                n: piece.to - piece.from,
            });
        }
    }
    (mine, runs)
}

/// Whether a submission may take bytes out of records: not for memory in the card's own or a stage on the copy queue,
/// which read the sends' upload memory as one buffer.
pub(crate) fn usable(staging: bool) -> bool {
    on() && !staging
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pool of plain memory, `chunk` bytes a chunk.
    fn plain_pool(chunk: u64, kept: usize) -> Pool {
        fn make(size: u64) -> Option<Made> {
            let memory = vec![0u8; size as usize].into_boxed_slice();
            Some((None, Box::leak(memory).as_mut_ptr() as usize))
        }
        Pool::new(make, chunk, kept)
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n.max(1)
        }
    }

    fn rec(from: usize, to: usize, chunk: &Arc<Chunk>, at: u64) -> Rec {
        Rec {
            from,
            to,
            chunk: chunk.clone(),
            at,
        }
    }

    fn chunk_of(len: usize) -> Arc<Chunk> {
        Arc::new(Chunk::plain(Box::leak(vec![0u8; len].into_boxed_slice())))
    }

    /// The pieces cover the range once, in order, and no neighbours that could be one are two.
    #[test]
    fn a_range_is_cut_into_what_the_records_hold_and_what_they_do_not() {
        let c = chunk_of(4096);
        let d = chunk_of(4096);
        // [100, 200) at 0 of c, [200, 260) at 100 of c (continues it), [300, 400) at 0 of d, [500, 600) at 300 of c.
        let recs = vec![
            rec(100, 200, &c, 0),
            rec(200, 260, &c, 100),
            rec(300, 400, &d, 0),
            rec(500, 600, &c, 300),
        ];
        let pieces = plan((50, 550), &recs);
        assert_eq!(
            pieces,
            vec![
                Piece {
                    from: 50,
                    to: 100,
                    rec: None,
                    at: 0
                },
                Piece {
                    from: 100,
                    to: 260,
                    rec: Some(0),
                    at: 0
                },
                Piece {
                    from: 260,
                    to: 300,
                    rec: None,
                    at: 0
                },
                Piece {
                    from: 300,
                    to: 400,
                    rec: Some(2),
                    at: 0
                },
                Piece {
                    from: 400,
                    to: 500,
                    rec: None,
                    at: 0
                },
                Piece {
                    from: 500,
                    to: 550,
                    rec: Some(3),
                    at: 300
                },
            ]
        );
        // A range inside one record is that record's part; a range outside all is the CPU side's.
        assert_eq!(
            plan((120, 140), &recs),
            vec![Piece {
                from: 120,
                to: 140,
                rec: Some(0),
                at: 20
            }]
        );
        assert_eq!(
            plan((700, 800), &recs),
            vec![Piece {
                from: 700,
                to: 800,
                rec: None,
                at: 0
            }]
        );
        assert!(plan((10, 10), &recs).is_empty());
    }

    /// Clipping takes exactly the clipped bytes out of records and leaves the others where they were (the place in the
    /// chunk of every byte that stays is the same): checked on bytes, over random records and random clips.
    #[test]
    fn clipping_keeps_what_is_outside_and_the_place_of_each_byte() {
        let mut random = Random(0x5eed_0001);
        let c = chunk_of(1 << 16);
        for _ in 0..2000 {
            // Disjoint records: a place in the chunk for each byte of the copy that a record holds.
            let mut recs: Vec<Rec> = Vec::new();
            let mut at = 0usize;
            let mut place = vec![u64::MAX; 1000];
            while at < 1000 {
                let n = 1 + random.below(120);
                if random.below(3) != 0 && at + n <= 1000 {
                    let chunk_at = random.below(40000) as u64;
                    recs.push(rec(at, at + n, &c, chunk_at));
                    for k in 0..n {
                        place[at + k] = chunk_at + k as u64;
                    }
                }
                at += n + random.below(30);
            }
            let from = random.below(1000);
            let to = (from + random.below(300)).min(1000);
            clip(&mut recs, from, to);
            let mut after = vec![u64::MAX; 1000];
            for r in &recs {
                assert!(r.from < r.to);
                for k in r.from..r.to {
                    assert_eq!(after[k], u64::MAX, "records overlap at {k}");
                    after[k] = r.at + (k - r.from) as u64;
                }
            }
            for k in 0..1000 {
                let want = if (from..to).contains(&k) {
                    u64::MAX
                } else {
                    place[k]
                };
                assert_eq!(after[k], want, "byte {k} after clipping {from}..{to}");
            }
        }
    }

    /// The bump allocator gives each caller its own bytes: threads cut segments at once, none overlaps another, none
    /// is past the chunk.
    #[test]
    fn threads_cutting_one_chunk_get_segments_that_do_not_overlap() {
        let used = AtomicU64::new(0);
        let size = 1u64 << 20;
        let got: Vec<Vec<(u64, u64)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|t| {
                    let used = &used;
                    scope.spawn(move || {
                        let mut random = Random(0x1234_5678 + t);
                        let mut mine = Vec::new();
                        loop {
                            let n = 1 + random.below(3000) as u64;
                            match bump(used, size, n) {
                                Some(at) => mine.push((at, n.next_multiple_of(ALIGN))),
                                None => break,
                            }
                        }
                        mine
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut all: Vec<(u64, u64)> = got.into_iter().flatten().collect();
        all.sort_unstable();
        for w in all.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "{:?} overlaps {:?}", w[0], w[1]);
        }
        assert!(all.last().is_none_or(|l| l.0 + l.1 <= size));
        assert!(all.iter().all(|s| s.0 % ALIGN == 0));
    }

    /// Ring wraparound against fences: submissions take segments and hold them until their fence completes, the fences
    /// complete in order a few submissions late; a chunk is handed out again only after every holder has been given back,
    /// and the bytes of a segment are what was written there until then, across many more chunks' worth than the pool has.
    #[test]
    fn a_chunk_comes_back_only_when_every_submission_that_read_it_has_run() {
        let pool = plain_pool(1 << 16, 2);
        let mut random = Random(0xfeed_0002);
        // (the segment's chunk, where, its length, the byte written, the fence value of the submission that sends it)
        struct Segment {
            chunk: Arc<Chunk>,
            at: u64,
            n: usize,
            byte: u8,
        }
        let mut in_air: std::collections::VecDeque<(u64, Vec<Segment>)> =
            std::collections::VecDeque::new();
        let mut completed = 0u64;
        let mut distinct = std::collections::HashSet::new();
        let mut last_chunk = 0usize;
        let mut moved_on = 0;
        let mut wrapped = 0;
        for fence in 1..=3000u64 {
            // A submission: segments written by refreshes, then taken by it.
            let mut segments = Vec::new();
            for _ in 0..1 + random.below(6) {
                let n = 200 + random.below(5000);
                let Some((chunk, at)) = pool.alloc(n) else {
                    panic!("no room for {n} bytes")
                };
                let byte = (fence % 251) as u8 + 1;
                let fill = vec![byte; n];
                // SAFETY: a segment cut here.
                unsafe { chunk.write(at, fill.as_ptr(), n) };
                distinct.insert(chunk.address());
                if chunk.address() != last_chunk {
                    moved_on += 1;
                    last_chunk = chunk.address();
                }
                segments.push(Segment { chunk, at, n, byte });
            }
            in_air.push_back((fence, segments));
            // The card finishes a submission or two, a few behind.
            while in_air.len() > 2 + random.below(3) {
                let (done, segments) = in_air.pop_front().unwrap();
                completed = done;
                for s in segments {
                    // Until now the bytes are what was written.
                    // SAFETY: a segment written once.
                    assert!(
                        unsafe { s.chunk.read(s.at, s.n) }
                            .iter()
                            .all(|&b| b == s.byte),
                        "segment of fence {done} was overwritten"
                    );
                    pool.release(s.chunk);
                }
            }
            // Every segment in the air still holds its bytes, whatever the pool did since.
            for (fence, segments) in &in_air {
                for s in segments {
                    // SAFETY: as above.
                    assert!(
                        unsafe { s.chunk.read(s.at, s.n) }
                            .iter()
                            .all(|&b| b == s.byte),
                        "segment of fence {fence} (completed {completed}) was overwritten"
                    );
                }
            }
            if pool.spare_chunks() > 0 {
                wrapped += 1;
            }
        }
        assert!(
            wrapped > 100,
            "the pool never had a chunk spare to cut again: {wrapped}"
        );
        // The pool went on to another chunk again and again (the test cuts some 28 MB from chunks of 64 KiB), and made few: the
        // chunks it went on to were, for the most part, chunks given back.
        assert!(
            moved_on > 200,
            "the test did not wrap around ({moved_on} moves on to another chunk)"
        );
        assert!(
            distinct.len() * 10 < moved_on,
            "{} chunks made for {moved_on} moves on to one",
            distinct.len()
        );
    }

    /// A chunk someone still holds is not made spare by another's release; the last one to let go makes it spare, and a
    /// chunk let go of that way is cut again from its start.
    #[test]
    fn the_last_holder_returns_a_chunk_and_not_before() {
        let pool = plain_pool(1 << 14, 2);
        let (a, at) = pool.alloc(1000).unwrap();
        let b = a.clone();
        let c = a.clone();
        assert_eq!(at, 0);
        // The pool's own hold: fill it so that it moves on.
        let mut held = vec![];
        while let Some((x, _)) = pool.alloc(3000) {
            if !Arc::ptr_eq(&x, &a) {
                held.push(x);
                break;
            }
            held.push(x);
        }
        drop(held);
        pool.release(a);
        assert_eq!(pool.spare_chunks(), 0, "two holders left");
        pool.release(b);
        assert_eq!(pool.spare_chunks(), 0, "one holder left");
        let address = c.address();
        pool.release(c);
        assert!(pool.spare_chunks() >= 1);
        // The next chunk the pool needs is a spare one, from its start: when the chunk being cut is full.
        let mut again = None;
        for _ in 0..10 {
            let (x, at) = pool.alloc(4000).unwrap();
            if x.address() == address {
                again = Some(at);
                break;
            }
        }
        assert_eq!(again, Some(0), "the chunk came back cut from its start");
    }

    /// What goes through the planner and a model of the card's copy ends as the CPU side's bytes: random writes of the
    /// copy (some noted as records, some not, some clipping) and takings, the card's copy made from the pieces.
    #[test]
    fn the_card_ends_with_the_bytes_of_the_cpu_side_through_records_and_clips() {
        let pool = plain_pool(1 << 16, 2);
        let mut random = Random(0xabcd_0003);
        const N: usize = 6000;
        let mut cpu = vec![0u8; N];
        let mut card = vec![0u8; N];
        let mut dirty: Vec<(usize, usize)> = Vec::new();
        let mut recs: Vec<Rec> = Vec::new();
        let mut byte = 0u8;
        let mut from_ring = 0usize;
        for step in 0..4000 {
            let a = random.below(N - 1);
            let b = (a + 1 + random.below(900)).min(N);
            byte = byte.wrapping_add(1).max(1);
            for x in &mut cpu[a..b] {
                *x = byte;
            }
            clip(&mut recs, a, b);
            if random.below(3) != 0 && b - a >= 16 {
                // A refresh's write, also into the ring.
                let (chunk, at) = pool.alloc(b - a).unwrap();
                // SAFETY: a segment cut here.
                unsafe { chunk.write(at, cpu[a..b].as_ptr(), b - a) };
                recs.push(Rec {
                    from: a,
                    to: b,
                    chunk,
                    at,
                });
            }
            // (Noted dirty, joined.)
            dirty.push((a, b));
            dirty.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for (x, y) in dirty.drain(..) {
                match joined.last_mut() {
                    Some(last) if x <= last.1 => last.1 = last.1.max(y),
                    _ => joined.push((x, y)),
                }
            }
            dirty = joined;
            if random.below(5) == 0 {
                // A submission takes the ranges and the records; the card's copies from the pieces.
                recs.sort_unstable_by_key(|r| r.from);
                for &range in &dirty {
                    for piece in plan(range, &recs) {
                        match piece.rec {
                            Some(i) => {
                                from_ring += piece.to - piece.from;
                                // SAFETY: a segment written once, and not clipped: the bytes are the CPU side's.
                                let bytes =
                                    unsafe { recs[i].chunk.read(piece.at, piece.to - piece.from) };
                                card[piece.from..piece.to].copy_from_slice(bytes);
                            }
                            None => card[piece.from..piece.to]
                                .copy_from_slice(&cpu[piece.from..piece.to]),
                        }
                    }
                }
                dirty.clear();
                for r in recs.drain(..) {
                    pool.release(r.chunk);
                }
                assert!(
                    card == cpu,
                    "step {step}: the card does not hold what the CPU side holds"
                );
            }
        }
        assert!(
            from_ring > 10_000,
            "the test sent {from_ring} bytes from records"
        );
    }
}

//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::BTreeMap;
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

mod faultstat;
mod holds;
mod lean;
mod park;
mod private;
pub(crate) mod preask;
mod stripes;
pub(crate) mod texblocks;
pub(crate) mod told;

pub use private::{Frozen, PrivateBacker, freeze_others, set_private_backer, title_memory_private, title_memory_unprivate};
pub(crate) use private::{heap_created, heap_dropped, heap_switch};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Journal {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        // (A copy's note that it found nothing new in the page is void.)
        stamp(page);
        texblocks::touched(page, false);
        // The copies that cover the page are told, in this same step (`VICTORY_PAGE_REFRESH`).
        crate::pagedrive::noted(page, now);
        let before = self.written.insert(page, now).unwrap_or(0);
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// For the tests of the runtime's crate: [`writes`] of view or private memory, guarding what it can.
#[doc(hidden)]
pub fn title_memory_asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    writes(start, end, true)
}

/// For the tests of the runtime's crate: [`parts_written`].
#[doc(hidden)]
pub fn title_memory_parts(pages: &[(usize, u64)]) -> Vec<u16> {
    parts_written(pages)
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// The number of the last asking made (0: none): every note numbered up to it was made before this call.
pub(crate) fn asked_so_far() -> u64 {
    ASKED.load(std::sync::atomic::Ordering::SeqCst)
}

/// The number of the last asking whose notes are all made: read with the journal held shared. Every asking takes its number and
/// notes the pages it found inside one hold of the journal for writing (`next_asking` is called only there, or with nothing to
/// note), so none is between its number and its notes while a reader holds the journal, and every note numbered up to the
/// answer has been told to the copies' ledgers' queue (`pagedrive::noted`, inside `Journal::note`): a `pagedrive::drain` after
/// this call puts them in the ledgers. [`asked_so_far`] reads the counter alone and can include the number of an asking whose
/// notes are not made yet (DIRTY3).
pub(crate) fn asking_bound() -> u64 {
    let _journal = journal();
    ASKED.load(std::sync::atomic::Ordering::SeqCst)
}

/// The asking that last found 64 KiB page `page` written (0: none), for the log of a stale copy (STALE41).
pub(crate) fn journal_written(page: usize) -> u64 {
    journal().written.get(&page).copied().unwrap_or(0)
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// Askings of whole submissions that stand side by side
    /// ([`ask_standing`]), each with the ranges it asked about: `writes`
    /// answers for a range inside one of them from the journal, as for
    /// `ahead`. Empty unless something asks that way.
    standing: Vec<Stood>,
}

/// One standing asking's ranges (page ranges) and its number.
struct Stood {
    id: u64,
    ranges: Vec<(usize, usize)>,
}

impl Journal {
    /// Whether the pages `[first, last)` lie in a range asked ahead, by an
    /// asking in turn ([`ask_ahead`]) or by one that stands.
    fn covers(&self, first: usize, last: usize) -> bool {
        let inside = |ranges: &[(usize, usize)]| ranges.iter().any(|&(a, b)| a <= first && last <= b);
        inside(&self.ahead) || self.standing.iter().any(|s| inside(&s.ranges))
    }

    /// Whether an asking of a whole submission stands, of either kind.
    fn standing_any(&self) -> bool {
        self.kept || !self.standing.is_empty()
    }
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: BTreeMap::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    standing: Vec::new(),
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    let ns = began.elapsed().as_nanos() as u64;
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(ns, Relaxed);
    crate::host::waits::note(waited_for(what), ns);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    crate::host::waits::timed(waited_for(what), f)
}

/// What the lane waits for when a wait of `what` (the numbers of [`WAITS`]) is its own.
fn waited_for(what: usize) -> crate::host::waits::Wait {
    use crate::host::waits::Wait;
    [Wait::Hold, Wait::Journal, Wait::Journal, Wait::Guards][what]
}

/// Since the last line: the protection changes of guarding (calls, nanoseconds,
/// the longest, those over half a millisecond, and their blocks), made with the
/// guards' lock held.
static PROTECTS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn protected_for(blocks: usize, began: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = began.elapsed().as_nanos() as u64;
    PROTECTS[0].fetch_add(1, Relaxed);
    PROTECTS[1].fetch_add(ns, Relaxed);
    PROTECTS[2].fetch_max(ns, Relaxed);
    if ns > 500_000 {
        PROTECTS[3].fetch_add(1, Relaxed);
        PROTECTS[4].fetch_add(blocks as u64, Relaxed);
    }
}

/// The blocks `[from, to)` cut in pieces of `step` blocks, in order (`step` 0:
/// one piece).
fn chunks_of(from: usize, to: usize, step: usize) -> Vec<(usize, usize)> {
    if step == 0 || to - from <= step {
        return vec![(from, to)];
    }
    (from..to).step_by(step).map(|a| (a, (a + step).min(to))).collect()
}

/// How many blocks a protection change of guarding covers while the guards'
/// lock is held (`VICTORY_GUARD_CHUNK=<blocks>`, 0 (off): a run is one call): a
/// run of 2,800 blocks, the title's whole heap, is one call of milliseconds,
/// and the threads that fault on the heap's blocks, or ask about them, wait
/// for the lock all of that time.
fn guard_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_GUARD_CHUNK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// [`protect`] of `[from, to)`, in pieces of [`guard_chunk`] blocks with the
/// lock let go and taken again between them (a block no piece has reached is
/// as it was: not clean, told written at the next asking).
fn protect_chunked(mut g: Guards, from: usize, to: usize) -> Guards {
    let pieces = chunks_of(from, to, guard_chunk());
    let last = pieces.len() - 1;
    for (i, (a, b)) in pieces.into_iter().enumerate() {
        if i == 0 {
            protect(&mut g, a, b);
        } else {
            // (The lock was let go: what the kernel began to write or the
            // runtime to change meanwhile is left alone.)
            let mut at = a;
            for block in a..b {
                if g.left_alone(block) {
                    if at < block {
                        protect(&mut g, at, block);
                    }
                    at = block + 1;
                }
            }
            if at < b {
                protect(&mut g, at, b);
            }
        }
        if i < last {
            g = g.again();
        }
    }
    g
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [calls, ns, longest, slow, blocks] = [0, 1, 2, 3, 4].map(|i| PROTECTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let [locks, stripes, again, all] = [0, 1, 2, 3].map(|i| LOCKED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; protection changes with the lock held: {:.0} calls {:.2} ms, the longest {:.2} ms, {:.1} over 0.5 ms ({:.0} blocks) (VICTORY_GUARD_CHUNK={}); guards taken {:.0} times, {:.2} stripes each, {:.1} taken again for another view's stripe, {:.2} of all stripes (VICTORY_GUARD_SHARDS={})",
        of(0),
        of(1),
        of(2),
        of(3),
        calls as f64 / frames,
        ns as f64 / 1e6 / frames,
        longest as f64 / 1e6,
        slow as f64 / frames,
        blocks as f64 / frames,
        guard_chunk(),
        locks as f64 / frames,
        stripes as f64 / locks.max(1) as f64,
        again as f64 / frames,
        all as f64 / frames,
        shards()
    )
}

/// What the faults that reach the vectored handler cost since the last call, per frame, for the log: by kind, by
/// thread and by block, and who held the stripes the title's faults waited for.
#[cfg(feature = "diagnostics")]
pub(crate) fn fault_lines(frames: f64) -> Vec<String> {
    let mut lines = faultstat::lines(frames);
    lines.push(holds::stat::line(frames));
    lines.push(park::line(frames));
    lines.extend(private::lines(frames));
    lines
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// The gap, in pages, under which ranges of one submission are asked about together: [`AHEAD_GAP`] unless
/// `VICTORY_ASK_GAP_MB=<n>` says another size in MiB. The calls of a frame's lane cost some 23 microseconds
/// each and about 1.8 microseconds a MiB of range (run K6, 374 calls of the submitting thread: 15 under 1 MiB
/// 25 us, 101 of 1 to 8 MiB 36 us, 184 of 8 to 32 MiB 51 us, 74 over 32 MiB 152 us), so a gap of a few
/// tens of MiB pays when it joins two calls.
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_ASK_GAP_MB=32`: read once by each asking; ranges asked
/// together or apart are noted in the journal the same way.)
fn ask_gap() -> usize {
    crate::ab::live_value!("VICTORY_ASK_GAP_MB", usize, gap_pages)
}

/// The gap of [`ask_gap`] as the text of the variable says: [`AHEAD_GAP`] if it is not set, is not a number or is 0.
fn gap_pages(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .map_or(AHEAD_GAP, |mb| (mb << 20) / PAGE)
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().standing_any() {
        return;
    }
    #[cfg(test)]
    if let Some(hook) = BEFORE_HOLD.with(|h| h.take()) {
        hook();
    }
    let _all = Asking::hold_all();
    // Looked at again with every range held: an asking that stands is made under this same hold (`ask_into`,
    // `ask_rest`, `ask_standing` set what stands before they let go of it), so what is seen now stays so until this
    // one is done. The look above, before the wait for the hold, may be older than an asking that was made while this
    // thread waited; then this asking would put its ranges in the place of the standing one's (`j.ahead`, with `kept`
    // still set), and `ask_ahead_done` would not take them out: ranges asked once, answered from the journal for
    // as long as the other asking stands, with no look at what the title wrote since.
    if journal().standing_any() {
        return;
    }
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let gap = ask_gap();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(&pieces[i..k], &mut asked, &mut written);
        i = k;
    }
    note_hot(&written);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = asked;
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
///
/// (May change while the title runs, `VICTORY_AB=..,VICTORY_ASK_EARLY=2`: a submission's asking decides at each one
/// whether to note the pages it found for the thread; the thread, begun at the first, keeps the pace it was begun
/// with, asks the pieces that were noted whatever the switch says, and has none left a second or so after it is off
/// (the count of each piece is halved every 64 rounds): leave out the first seconds of a phase, `VICTORY_AB_SKIP=3`.
/// What it asks is what a submission asks for itself, and a page found written is in the journal either way.)
fn early() -> Option<std::time::Duration> {
    crate::ab::live_value!("VICTORY_ASK_EARLY", Option<std::time::Duration>, early_every)
}

/// The pace of [`early`] as the text of the variable says: none if it is not set, 2 ms if it is not a number.
fn early_every(text: Option<&str>) -> Option<std::time::Duration> {
    let ms = text.map_or(0.0, |v| v.trim().parse::<f64>().unwrap_or(2.0));
    std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round % 64 == 0 {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

#[cfg(test)]
thread_local! {
    /// What a test does on this thread between `ask_ahead`'s first look at the standing asking and its wait for the hold,
    /// where another thread's asking may come in.
    static BEFORE_HOLD: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
}

/// A test's step for [`BEFORE_HOLD`], once.
#[cfg(test)]
pub(crate) fn before_hold(hook: Box<dyn FnOnce()>) {
    BEFORE_HOLD.with(|h| h.set(Some(hook)));
}

/// The standing asking (`kept`, `ahead`, `ahead_asked`) and the journal are the PROCESS's, and `ask_once` and `ask_once_end` of
/// one test end and replace those of another: a test that makes or ends an asking, or that looks at what the asking covers
/// (the gates of the refreshes), holds this for its whole length (FLAKY9). One lock for all of them, so that two groups with
/// locks of their own cannot meet; it is taken first and nothing that holds another lock of the tests takes it after.
#[cfg(test)]
pub(crate) static ASKING_TESTS: Mutex<()> = Mutex::new(());

/// The journal's standing state, for a failing test's message.
#[cfg(test)]
pub(crate) fn state_line() -> String {
    let j = journal();
    format!("kept {} standing {} ahead {:?} ahead_asked {} asked_so_far {}", j.kept, j.standing.len(), j.ahead, j.ahead_asked, asked_so_far())
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (on unless `VICTORY_ASK_ONCE=0`).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    ask_once_since(ranges, 0);
}

/// [`ask_once`] for a submission that came into the line with the ticket `since` ([`preask::stamp`], 0: none): a range
/// that a run of the thread that asks ahead (`VICTORY_ASK_AHEAD`) held, asked after the ticket, is not asked again.
pub(crate) fn ask_once_since(ranges: &[(usize, usize)], since: u64) {
    if !once() {
        return;
    }
    ask_once_end();
    if merged() {
        ask_into(ranges, false, since);
        return;
    }
    ask_ahead(ranges);
    ask_rest(ranges);
}

/// Whether [`ask_once`] asks in one pass (on unless `VICTORY_ASK_MERGE=0`): the ranges sorted once, joined by
/// the gap ([`ask_gap`]) into runs, every run asked (a range that lies alone as well, which [`ask_rest`] asks one
/// by one after [`ask_ahead`] has left it), under one hold of the ranges and one number. What it notes in the
/// journal and what it leaves standing are what the two parts leave, with fewer holds, filters and looks at the
/// ranges asked so far (each range was looked at by every run in turn).
///
/// (May change while the title runs, `VICTORY_AB`: each asking takes the answer once, and an asking leaves the same
/// kind of thing standing either way.)
fn merged() -> bool {
    crate::ab::live_value!("VICTORY_ASK_MERGE", bool, crate::ab::unless_zero)
}

/// With the asking that stands ([`ask_once`], made before) kept, asks about the `ranges` that it does not hold, and
/// holds them too: for a submission whose ranges are known in two parts, the first asked on another thread
/// (`VICTORY_ASK_ASIDE`). With none that stands, asks about all of them as [`ask_once`] does.
pub(crate) fn ask_more(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    if !journal().kept {
        ask_once(ranges);
        return;
    }
    ask_into(ranges, true, 0);
}

/// Pages `[first, last)` as a run of `pieces`, asked in one call; by halves if it fails (a run across two
/// reservations or into memory that is not write-watched does), and a piece alone that fails is left to
/// [`writes`]. Adds what was asked to `asked` and the pages found written to `written`. As [`ask_run`], which
/// leaves a piece that lies alone to its caller.
fn ask_run_each(
    pieces: &[(usize, usize)],
    asked: &mut Vec<(usize, usize)>,
    written: &mut Vec<(usize, u16)>,
) {
    let Some(first) = pieces.first().map(|p| p.0) else {
        return;
    };
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    if pieces.len() < 2 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_each(a, asked, written);
    ask_run_each(b, asked, written);
}

/// The runs of `pieces` (sorted pages, as `(first, last)`): each is the index range `(i, k)` of pieces that lie within `gap` of the
/// one before, no longer than [`AHEAD_MAX`] pages from the first to the last, and is asked in one call.
fn runs_of(pieces: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len() && pieces[k].0 <= last + gap && last.max(pieces[k].1) - first <= AHEAD_MAX {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k));
        i = k;
    }
    runs
}

/// What one run answered: the ranges asked and the pages found written.
type Answer = (Vec<(usize, usize)>, Vec<(usize, u16)>);

/// `ask` for every run of `runs` (of [`runs_of`], over `pieces`), on the kept threads and on this one, and the answers put
/// together in the order of the runs: the same `asked` and `written` as the runs asked one after the other give. The caller
/// holds the ranges ([`Asking`]); the kernel's answer is per range and does not depend on the thread that asks.
///
/// A run that panicked on a kept thread (no known way) leaves its slot empty and is asked again here, by the asking thread. A page
/// that two runs both found (the runs of a gap-joined asking can overlap by a few pages when a cut falls inside a piece) is told
/// once, with the parts of both.
fn ask_runs_wide<F>(pieces: Vec<(usize, usize)>, runs: Vec<(usize, usize)>, ask: F) -> Answer
where
    F: Fn(&[(usize, usize)], &mut Vec<(usize, usize)>, &mut Vec<(usize, u16)>) + Send + Sync + 'static,
{
    let n = runs.len();
    let ask = std::sync::Arc::new(ask);
    let answers: std::sync::Arc<Vec<Mutex<Option<Answer>>>> = std::sync::Arc::new((0..n).map(|_| Mutex::new(None)).collect());
    let (pieces, runs) = (std::sync::Arc::new(pieces), std::sync::Arc::new(runs));
    let (put, in_pieces, in_runs, by) = (answers.clone(), pieces.clone(), runs.clone(), ask.clone());
    crate::shadow::wide_each(n, move |r| {
        let (i, k) = in_runs[r];
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (mut asked, mut written) = (Vec::new(), Vec::new());
            by(&in_pieces[i..k], &mut asked, &mut written);
            (asked, written)
        }));
        if let Ok(answer) = made {
            *put[r].lock().unwrap_or_else(|e| e.into_inner()) = Some(answer);
        }
    });
    let (mut asked, mut written): Answer = (Vec::new(), Vec::new());
    for (r, slot) in answers.iter().enumerate() {
        let got = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        match got {
            Some((mut a, mut w)) => {
                asked.append(&mut a);
                written.append(&mut w);
            }
            None => {
                let (i, k) = runs[r];
                ask(&pieces[i..k], &mut asked, &mut written);
            }
        }
    }
    merge_pages(&mut written);
    (asked, written)
}

/// Pages in `written` are in order; those that are told twice (runs that overlap) are told once, with the parts of both.
fn merge_pages(written: &mut Vec<(usize, u16)>) {
    if written.windows(2).all(|w| w[0].0 < w[1].0) {
        return;
    }
    written.sort_by_key(|w| w.0);
    written.dedup_by(|later, kept| {
        if later.0 == kept.0 {
            kept.1 |= later.1;
            true
        } else {
            false
        }
    });
}

/// One asking about `ranges` that stands for a submission, in one pass ([`merged`]). With `more`, what the asking
/// that stands holds already (`Journal::ahead`) is left alone and what is asked is added to it ([`ask_more`]);
/// without, it is the whole asking, begun after [`ask_once_end`].
///
/// The number: one, taken after the last kernel call and used for everything this noted and for the answer the
/// journal gives from now on (`ahead_asked`), as [`ask_rest`] does for its part. A page the title writes after a
/// call, before the number is taken, is found by the next asking and is newer than any copy that reads under this
/// number: it is copied again, never skipped. And the whole is under one hold of the ranges
/// ([`Asking::hold_all`]), so no other thread asks about any of these pages between the calls and the notes.
fn ask_into(ranges: &[(usize, usize)], more: bool, since: u64) {
    let _all = Asking::hold_all();
    let mut held = if more {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    } else {
        Vec::new()
    };
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !held.iter().any(|&(a, b)| a <= first && last <= b))
        .collect();
    pieces.sort_unstable();
    // The ranges of copies in view memory, guarded by our hand (`VICTORY_GUARD_AHEAD`): asked here, on the guards, as the
    // lane would ask them at its refresh (`writes_with`), and not on the kernel, which refuses them.
    let views = if guard_ahead() { take_guarded(&mut pieces) } else { Vec::new() };
    // What a run of the thread that asks ahead holds, asked after the submission came into the line, is held by this
    // asking too, with no kernel call (`VICTORY_ASK_AHEAD`).
    let mut seen = Vec::new();
    let covered = preask::split(&mut pieces, since, &mut seen);
    let wanted = preask::union_len(&pieces);
    let gap = ask_gap();
    let runs = runs_of(&pieces, gap);
    // (`VICTORY_ASK_SPLIT`: the runs are asked on the kept threads and this one, the answers in the order of the runs.)
    let split = crate::join1::ask_split();
    let (asked, written) = if split > 0 && runs.len() as u64 >= split {
        let began = std::time::Instant::now();
        let count = runs.len();
        let got = ask_runs_wide(pieces, runs, ask_run_each);
        if crate::join1::counting() {
            crate::join1::split(count, began.elapsed().as_nanos() as u64);
        }
        got
    } else {
        let (mut asked, mut written) = (Vec::new(), Vec::new());
        for &(i, k) in &runs {
            ask_run_each(&pieces[i..k], &mut asked, &mut written);
        }
        (asked, written)
    };
    note_hot(&written);
    preask::count_walk(wanted, asked.iter().map(|&(a, b)| b - a).sum());
    if preask::on() {
        seen.extend(asked.iter().copied());
        preask::remember(&seen);
    }
    // The guards asked about the ranges in view memory: each chunk's answer noted and published as soon as it is in, under a number of
    // its own taken after it (`ask_guarded_ahead`), not held in the journal's `ahead`: see `guard_ahead`.
    if !views.is_empty() {
        ask_guarded_ahead(&views);
    }
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    held.extend(covered);
    held.extend(asked);
    j.kept = !held.is_empty();
    j.ahead = held;
}

/// Whether the asking about a submission's ranges also asks the guards about the ranges of copies in view memory, on the thread
/// that asks beside the planning (`VICTORY_GUARD_AHEAD=1`, off; live in the A/B). Without it the lane asks for each such range
/// itself, at the refresh that reads it (`writes_with`, the `guard` branch), taking the guards' one stripe in the queue of the
/// title's faults and of its own helpers' askings (the lane waited 4.7 ms a frame for the guards in the dayroom, 3.4 of them in
/// `Shadow::update` under `kept_front`, L15-CRIT).
///
/// What the asking ahead leaves is the bits and the journal, never an answer held for the submission: the blocks the guards found
/// written are noted in the journal under a number taken after `guard()` returned, they are guarded again and PUBLISHED
/// (`publish`), and that is all. The lane's refresh then finds the range published (`writes_with`'s lock-free look at the bits,
/// the same look that answers any range no store has reached since an asking) and takes no stripe; a block opened since by
/// anything, a store or not (a remap, an unmapping, a split, a free, `writing`, a landing: none of them notes the journal), is no
/// longer published, so the lane asks the guards for it live, as it always did. Nothing is read from a snapshot older than the
/// refresh (REVIEW74 S1), and `covered`, `nothing_new` and the dirty lane's decision, which are all `published(..)`, agree with
/// the refresh by construction.
///
/// Why a write is not lost: the same as the kernel's asking ahead for what the title writes after it: the asking leaves its blocks
/// read-only, so a store opens its block and is the next asking's, under a higher number.
pub(crate) fn guard_ahead() -> bool {
    #[cfg(test)]
    if let Some(on) = GUARD_AHEAD_IN_TEST.with(|f| f.get()) {
        return on;
    }
    crate::ab::live_flag!("VICTORY_GUARD_AHEAD")
}

/// Whether a submission's asking names the ranges of guarded copies: the switch, with the guards (`light`), and the kind of asking
/// that asks them (the one pass, `ask_into`: with `VICTORY_ASK_MERGE=0` or `VICTORY_ASK_TOKENS=1` the ranges would go to the
/// kernel's askers, which halve over refusals).
pub(crate) fn guard_ahead_asks() -> bool {
    guard_ahead() && light() && merged() && !crate::host::ask_tokens()
}

#[cfg(test)]
thread_local! {
    /// [`guard_ahead`], for what this thread does (None: as the switch says).
    static GUARD_AHEAD_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`guard_ahead`] is `on` for what this thread does until `None` is given (tests of other modules).
#[cfg(test)]
pub(crate) fn force_guard_ahead(on: Option<bool>) {
    GUARD_AHEAD_IN_TEST.with(|f| f.set(on));
}

/// Since the last frame line: ranges asked ahead on the guards, blocks they found written, nanoseconds that took (on the thread
/// that asked); answers of the journal for a range of guarded memory that the asking ahead held (each is a guard asking the
/// lane did not make); guard askings the lane made for itself with the switch on (ranges nobody asked ahead), their nanoseconds;
/// ranges refused (not a view).
static GA: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
const GA_ASKED: usize = 0;
const GA_WRITTEN: usize = 1;
const GA_NS: usize = 2;
const GA_HITS: usize = 3;
const GA_MISSES: usize = 4;
const GA_MISS_NS: usize = 5;
const GA_REFUSED: usize = 6;
const GA_PUBLISHED: usize = 7;

/// Takes out of `pieces` (sorted page ranges) those that lie in view memory guarded by our hand, as `writes_with` would take the
/// guards for them (`refused`), and returns them, overlapping ones joined.
fn take_guarded(pieces: &mut Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if !light() {
        return Vec::new();
    }
    let mut guarded: Vec<(usize, usize)> = Vec::new();
    pieces.retain(|&(first, last)| {
        // (Some of it private memory the runtime made of hot views: the lane asks for those, mixed. A range whose blocks the title has
        // all opened holds no guard now, and is view memory all the same: the guards' own test, `is_view`, as `guard` makes it.)
        if (PROTECTED.any(first, last) || is_view(first * PAGE, last * PAGE)) && !private::any(first, last) {
            match guarded.last_mut() {
                Some(prev) if first <= prev.1 => prev.1 = prev.1.max(last),
                _ => guarded.push((first, last)),
            }
            false
        } else {
            true
        }
    });
    guarded
}

/// Blocks asked of the guards in one call by the asking ahead (the lane's `guard` has no such bound with `VICTORY_GUARD_CHUNK`
/// unset: one call, and the stripe, for as long as the range is long).
const GUARD_AHEAD_CHUNK: usize = 128;

/// Asks the guards about `ranges` (sorted, joined page ranges, held by the caller), a chunk at a time: the blocks written since
/// they were last guarded, guarded again; each chunk's answer is noted in the journal under a number of its own, taken after the
/// call, and published before the next chunk is asked, so that a panic loses nothing (what `guard()` made clean is in the journal).
fn ask_guarded_ahead(ranges: &[(usize, usize)]) {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let (mut asked, mut found) = (0u64, 0u64);
    for &(first, last) in ranges {
        let mut at = first;
        let mut answered = false;
        while at < last {
            let to = (at + GUARD_AHEAD_CHUNK).min(last);
            let Some(blocks) = guard(at * PAGE, to * PAGE) else {
                // (Not a view after all: left to the refresh, which asks as it did.)
                GA[GA_REFUSED].fetch_add(1, Relaxed);
                break;
            };
            answered = true;
            if !blocks.is_empty() {
                found += blocks.len() as u64;
                {
                    let mut j = journal_mut();
                    let now = next_asking();
                    for &block in &blocks {
                        j.note(block, WHOLE, now);
                    }
                }
                // Noted: what the guards made clean of it is known by its bits from now on (the ranges are still held).
                if light() {
                    publish(&blocks);
                }
            }
            at = to;
        }
        // (One count a range, for both: `ranges asked` and `ranges published whole afterwards` are the same unit. A range with a hole
        // in it, or a block not guarded, is not published whole: the lane asks the guards for it as it did.)
        if answered {
            asked += 1;
            if light() && published(first * PAGE, last * PAGE) {
                GA[GA_PUBLISHED].fetch_add(1, Relaxed);
            }
        }
    }
    GA[GA_ASKED].fetch_add(asked, Relaxed);
    GA[GA_WRITTEN].fetch_add(found, Relaxed);
    GA[GA_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// The blocks of `[first, last)` that the guards would report written now: neither clean (with nothing put beside) nor known absent,
/// by their bits alone (no lock), at most `limit` of them, in order. What the refresh check records before an asking
/// (`Shadow::open_blocks`). Only blocks the asking goes through `guard()` for (REVIEW76 S1.2): a private block (WATCH2,
/// `VICTORY_HEAP_PRIVATE`) has no bit in any set and is asked of the kernel, which notes a page only when it was written; memory that
/// is no view (a kernel-watched heap in a mixed range) is the same; neither is "open", and the asking owes them no note.
pub(crate) fn blocks_open(first: usize, last: usize, limit: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if !light() || first >= last {
        return out;
    }
    // (The region the last block looked at lies in: `[from, to)` and whether it is a view.)
    let mut region = (0usize, 0usize, false);
    'words: for word in first / 64..last.div_ceil(64) {
        let known = SETS.clean.word(word) & !BESIDE.word(word) | SETS.absent.word(word);
        for bit in BitsOf(!known & !private::PRIVATE.word(word) & in_word(word * 64, first, last)) {
            let block = word * 64 + bit;
            if !mapped_view(block * BLOCK, &mut region) {
                continue;
            }
            out.push(block);
            if out.len() >= limit {
                break 'words;
            }
        }
    }
    out
}

/// Whether the memory at `at` is a view (mapped memory), by what Windows says of its region, kept in `region` for the next call.
fn mapped_view(at: usize, region: &mut (usize, usize, bool)) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if (region.0..region.1).contains(&at) {
        return region.2;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        *region = (at, at + 1, false);
        return false;
    }
    let base = info.BaseAddress as usize;
    *region = (base, base.saturating_add(info.RegionSize), info.Type == MEM_MAPPED);
    region.2
}

/// A test makes block `block` private memory (or not) in the bits, with no memory of the sort behind it.
#[cfg(test)]
pub(crate) fn private_for_test(block: usize, on: bool) {
    if on {
        private::PRIVATE.insert(block);
    } else {
        private::PRIVATE.remove(block);
    }
}

/// A test says shaders' writes landed in `[at, at + len)` in the frame that is current.
#[cfg(test)]
pub(crate) fn landed_for_test(at: usize, len: usize) {
    let frame = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).for_each(|page| LANDED.note(page, frame));
}

/// With the switch on, a lane's look at a range of guarded memory found it published: no stripe taken, no guard asked (the blocks
/// the asking ahead published are among them, with those no store has reached since an earlier asking).
fn count_guard_hit(first: usize, last: usize) {
    if guard_ahead() && light() && PROTECTED.any(first, last) {
        GA[GA_HITS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// For the frame-rate line: what the asking ahead of guarded memory did (nothing said unless the switch is on or did something).
pub(crate) fn guard_ahead_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let s: Vec<f64> = GA.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    if !guard_ahead() && s.iter().all(|&n| n == 0.0) {
        return;
    }
    let per = |n: f64| n / frames;
    tracing::info!(
        "the guards asked ahead, per frame (VICTORY_GUARD_AHEAD): {:.1} ranges asked on the asking thread in {:.2} ms ({:.1} blocks found written, {:.2} ranges refused: not a view, {:.1} ranges published whole afterwards: a range with holes never is); \
         {:.1} refreshes of guarded memory found their range published (no stripe, no guard asking by the lane; those the asking ahead published are among them); \
         the lane still made {:.1} guard askings of its own in {:.2} ms (ranges nobody asked ahead, or asked after a wait for flights)",
        per(s[GA_ASKED]),
        per(s[GA_NS]) / 1e6,
        per(s[GA_WRITTEN]),
        per(s[GA_REFUSED]),
        per(s[GA_PUBLISHED]),
        per(s[GA_HITS]),
        per(s[GA_MISSES]),
        per(s[GA_MISS_NS]) / 1e6
    );
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)]) {
    let _all = Asking::hold_all();
    let mut ahead = {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    };
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    let mut written = Vec::new();
    for &(start, end) in ranges {
        if start >= end || published(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !ahead.iter().any(|&(a, b)| a <= first && last <= b)
            && let Some(pages) = kernel_written(first, last)
        {
            written.extend(pages);
            ahead.push((first, last));
        }
    }
    note_hot(&written);
    let mut j = journal_mut();
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    j.ahead = ahead;
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// A submission's asking that stands beside others ([`ask_standing`]).
#[derive(Debug)]
pub(crate) struct Standing(u64);

static STANDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// As [`ask_once`], but the asking is one of several that may stand at the
/// same time (`VICTORY_ASK_TOKENS=1`): the journal answers for the ranges of
/// each until it is ended with its own [`Standing`], and neither asking nor
/// ending one touches the others. `replace`: a standing asking of the
/// caller's own that this one takes the place of (a submission asks again
/// after it waited for flights).
///
/// What the stamps say is as for one asking: pages found written carry the
/// number of the asking that found them, numbers only grow, and the answer
/// for a range is the journal's `ahead_asked` at the time it is read, which
/// is never later than the memory read after it. A refresh that reads under
/// one asking while another is made finds the pages the other found as newer
/// than its own copy, and copies them again: more, never less, than with one
/// asking after the other.
pub(crate) fn ask_standing(ranges: &[(usize, usize)], replace: Option<Standing>) -> Standing {
    ask_standing_since(ranges, replace, 0)
}

/// [`ask_standing`] for a submission that came into the line with the ticket `since` ([`ask_once_since`]).
pub(crate) fn ask_standing_since(ranges: &[(usize, usize)], replace: Option<Standing>, since: u64) -> Standing {
    // One asking at a time holds every range, as `ask_ahead` and `ask_rest`
    // do, so no other thread's asking comes between the two parts.
    let _all = Asking::hold_all();
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    let (mut asked, mut found) = (Vec::new(), Vec::new());
    let mut seen = Vec::new();
    asked.extend(preask::split(&mut pieces, since, &mut seen));
    if pieces.len() >= 2 {
        pieces.sort_unstable();
        let gap = ask_gap();
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].0 <= last + gap && last.max(pieces[k].1) - first <= AHEAD_MAX {
                last = last.max(pieces[k].1);
                k += 1;
            }
            ask_run(&pieces[i..k], &mut asked, &mut found);
            i = k;
        }
    }
    note_hot(&found);
    if preask::on() {
        seen.extend(asked.iter().copied());
        preask::remember(&seen);
    }
    // The first part's pages are noted under a number of their own, the rest
    // under another (as `ask_once`'s two parts).
    if !found.is_empty() {
        let mut j = journal_mut();
        let first = next_asking();
        j.ahead_asked = first;
        for (page, parts) in std::mem::take(&mut found) {
            j.note(page, parts, first);
        }
    }
    let mut alone = Vec::new();
    for &(start, end) in ranges {
        if start >= end || published(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !asked.iter().any(|&(a, b)| a <= first && last <= b)
            && let Some(pages) = kernel_written(first, last)
        {
            alone.extend(pages);
            asked.push((first, last));
        }
    }
    note_hot(&alone);
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in alone {
        j.note(page, parts, now);
    }
    if let Some(Standing(old)) = replace {
        j.standing.retain(|s| s.id != old);
    }
    let id = STANDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !asked.is_empty() {
        j.standing.push(Stood { id, ranges: asked });
    }
    Standing(id)
}

/// The asking `standing` stands no longer: the others do.
pub(crate) fn end_standing(standing: Standing) {
    let mut j = journal_mut();
    j.standing.retain(|s| s.id != standing.0);
}

/// No asking that stands answers any longer: title memory was written in a
/// way the journal was not told (what [`ask_once_end`] says for the one
/// asking).
pub(crate) fn end_standing_all() {
    journal_mut().standing.clear();
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = journal_mut();
    if !j.standing_any() || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// The pages that other views show of the title memory `[at, at + len)`, each as the range `(from, to)` of the page at its
/// own address (what [`wrote`] notes for them): a write into `[at, at + len)` is a write there too.
pub(crate) fn shown_elsewhere_pages(at: usize, len: usize) -> Vec<(usize, usize)> {
    elsewhere(at, len)
        .into_iter()
        .flat_map(|(_, others)| others)
        .map(|other| (other / PAGE * PAGE, other / PAGE * PAGE + PAGE))
        .collect()
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    asked_with(start, end, true)
}

/// [`asked`] without the list of pages when `list` is false (the caller has the pages from the copies' ledgers,
/// `crate::pagedrive`, and walks none of the journal's entries).
pub(crate) fn asked_with(start: usize, end: usize, list: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    j.covers(first, last).then(|| {
        (j.ahead_asked, if list { j.written.range(first..last).map(|(&p, &w)| (p, w)).collect() } else { Vec::new() })
    })
}

/// Whether the journal answers for `[start, end)` without the kernel: an asking that stands holds it, or its blocks
/// are known by their bits (what [`nothing_new`] needs before it can say anything).
pub(crate) fn covered(start: usize, end: usize) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    published(start, end) || journal().covers(first, last)
}

/// The asking runs that stand (the one a submission's `ask_once` left, and the ones that stand beside it), read once and kept
/// as a table: [`Coverage::covers`] says what [`covered`] says for a range, with a bisection and no look at the journal (the
/// lane that acts asks it of ~5,000 spans a flush: `crate::dirtylane`). It is a picture of the moment [`Coverage::take`] was
/// called: a run that ends later (`ask_once_end`) is still in it, as it is for a span the walk looked at a moment before.
#[derive(Default)]
pub(crate) struct Coverage {
    /// The page runs `(first, last)`, by first.
    runs: Vec<(usize, usize)>,
    /// The highest `last` of the runs up to this one.
    reach: Vec<usize>,
}

impl Coverage {
    /// Reads the runs that stand now.
    pub(crate) fn take(&mut self) {
        self.runs.clear();
        {
            let j = journal();
            self.runs.extend_from_slice(&j.ahead);
            for s in &j.standing {
                self.runs.extend_from_slice(&s.ranges);
            }
        }
        self.runs.sort_unstable();
        self.reach.clear();
        let mut highest = 0;
        for run in &self.runs {
            highest = highest.max(run.1);
            self.reach.push(highest);
        }
    }

    /// How many runs it holds.
    pub(crate) fn len(&self) -> usize {
        self.runs.len()
    }

    /// As [`covered`]: a run holds all of the pages of `[start, end)`, or its blocks are known by their bits.
    pub(crate) fn covers(&self, start: usize, end: usize) -> bool {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let at = self.runs.partition_point(|r| r.0 <= first);
        (at > 0 && self.reach[at - 1] >= last) || published(start, end)
    }
}

/// Whether the journal says a page of `[start, end)` was written after the copy with the notes `copied` (from page
/// `base`) and `ranged` took it (`crate::pagedrive`, mode 1: what the ledger has to hold). Pages never taken are
/// not counted: they are stale by `copied` alone, nor are notes numbered up to `since` (the ledger's registration: the
/// copy took the page after those writes, whatever stamp the asking gave it).
pub(crate) fn journal_stale(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64, since: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    journal().written.range(first..last).any(|(&page, &write)| {
        let at = taken[page - first].max(ranged);
        at != 0 && write > at && write > since
    })
}

/// The pages [`journal_stale`] calls stale, at most `limit` of them, as `(page, the asking that last found it written,
/// the asking the copy holds it by)`: for the log of a span the gate would have left stale.
pub(crate) fn journal_stale_pages(
    start: usize,
    end: usize,
    base: usize,
    copied: &[u64],
    ranged: u64,
    since: u64,
    limit: usize,
) -> Vec<(usize, u64, u64)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return Vec::new();
    };
    journal()
        .written
        .range(first..last)
        .filter_map(|(&page, &write)| {
            let at = taken[page - first].max(ranged);
            (at != 0 && write > at && write > since).then_some((page, write, at))
        })
        .take(limit)
        .collect()
}

/// How the journal covers `[start, end)`: by the blocks' bits, by an asking that stands, and the number it gives
/// (`ahead_asked`). For the log.
pub(crate) fn coverage(start: usize, end: usize) -> (bool, bool, u64) {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    (published(start, end), j.covers(first, last), j.ahead_asked)
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with(start, end, guarded, true)
}

/// [`writes`] without the list of pages when `list` is false: the asking is made and noted as it is, and the journal's
/// entries in the range are not walked (the caller lists the pages from the copy's ledger, `crate::pagedrive`).
pub(crate) fn writes_with(start: usize, end: usize, guarded: bool, list: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal| -> Vec<(usize, u64)> {
        if list { j.written.range(first..last).map(|(&p, &w)| (p, w)).collect() } else { Vec::new() }
    };
    // Asked ahead with the submission's other ranges: the journal has it.
    let ahead = |j: &Journal| j.covers(first, last).then(|| (j.ahead_asked, of(j)));
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        count_guard_hit(first, last);
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Some of it is private memory the runtime made of hot views (WATCH2): the kernel for those blocks, the guards for
    // the rest.
    if private::any(first, last) {
        return private::writes_mixed(first, last, guarded, list);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse.)
    let refused = guarded && light() && PROTECTED.any(first, last);
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            // (With `VICTORY_GUARD_AHEAD` on: a range nobody asked ahead, which the lane asks for itself.)
            let own = guard_ahead().then(std::time::Instant::now);
            let written = guard(first * PAGE, last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            if let Some(own) = own {
                GA[GA_MISSES].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                GA[GA_MISS_NS].fetch_add(own.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        (now, of(&j))
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let j = journal();
    if !known && !j.covers(first, last) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    (ranged != 0 || taken.iter().all(|&at| at != 0))
        && j.written.range(first..last).all(|(&page, &write)| write <= taken[page - first].max(ranged))
}

impl Tracked {
    /// The range tracked.
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.start, self.end)
    }

    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VICTORY_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go; and how many pieces from the first there are at most
/// (a look for the next bit set goes no further).
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES], std::sync::atomic::AtomicUsize);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES], std::sync::atomic::AtomicUsize::new(0))
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        self.insert(block);
    }

    /// Sets it; whether it was not set.
    fn insert(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return false;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        // (Before the bit is set, by whoever finds the piece there too.)
        if self.1.load(SeqCst) <= word / Bits::WORDS {
            self.1.fetch_max(word / Bits::WORDS + 1, SeqCst);
        }
        self.piece(word)
            .is_some_and(|piece| piece[word % Bits::WORDS].fetch_or(1 << (block % 64), SeqCst) & (1 << (block % 64)) == 0)
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// Slots of [`STAMPED`]; a block's is its number modulo this (blocks that
/// share a slot only make each other's notes void sooner).
const STAMPS: usize = 1 << 18;

/// Per block (see [`STAMPS`]), the [`TICK`] of the last time something
/// could have made what a copy knows of the block wrong: its bit was
/// cleared ([`unpublish`]) or an asking noted it written
/// ([`Journal::note`]).
static STAMPED: [std::sync::atomic::AtomicU64; STAMPS] = [const { std::sync::atomic::AtomicU64::new(0) }; STAMPS];

/// Counts the stamps.
static TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn stamp(block: usize) {
    use std::sync::atomic::Ordering::SeqCst;
    let tick = TICK.fetch_add(1, SeqCst) + 1;
    STAMPED[block % STAMPS].fetch_max(tick, SeqCst);
}

/// The number to hold [`untouched_since`] against: read before what a note
/// is made of is looked at.
pub(crate) fn tick() -> u64 {
    TICK.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether `[start, end)` is view memory known by its bits ([`PUBLISHED`])
/// that nothing has touched since `tick` (taken ahead of a look at it that
/// found nothing new): no write opened any block of it, and no asking noted
/// any written. What a copy found of the range is then as it was, and the
/// look need not be made again.
///
/// The bits are read first, then the stamps: an asking stamps the page
/// before it sets the bit again, so a bit seen set after a stamp reads the
/// stamp too.
pub(crate) fn untouched_since(start: usize, end: usize, tick: u64) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    published(start, end)
        && last - first < STAMPS
        && (first..last).all(|block| STAMPED[block % STAMPS].load(std::sync::atomic::Ordering::SeqCst) <= tick)
}

/// The blocks of buffers the title's CPU cannot write (a default heap) that
/// a copy in the card's memory may skip refreshing ([`quiet_mark`]); set
/// for good, so that a block shared by two buffers stays marked.
static QUIET: Bits = Bits::new();

/// Blocks of `[start, end)` are those of a buffer no CPU of the title
/// writes: the announcements of writes to title memory ([`quiet_touched`])
/// stamp them from now on.
pub(crate) fn quiet_mark(start: usize, end: usize) {
    for block in start / BLOCK..end.div_ceil(BLOCK) {
        QUIET.set(block);
    }
}

/// Title memory `[at, at + len)` is written by someone but the title's own
/// CPU stores (the runtime, a file read, DirectStorage, our copies of the
/// title's buffers, memory given up): what a copy noted of the marked blocks
/// there is void.
fn quiet_touched(at: usize, len: usize) {
    let (first, last) = (at / BLOCK, at.saturating_add(len.max(1)).div_ceil(BLOCK));
    if !QUIET.any(first, last) {
        return;
    }
    for block in first..last {
        if QUIET.any(block, block + 1) {
            stamp(block);
        }
    }
}

/// Whether nothing was announced written in `[start, end)` since `tick`
/// (read ahead of the look the note stands for): of marked blocks.
pub(crate) fn quiet_since(start: usize, end: usize, tick: u64) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    last - first < STAMPS
        && QUIET.all(first, last)
        && (first..last).all(|block| STAMPED[block % STAMPS].load(std::sync::atomic::Ordering::SeqCst) <= tick)
}

/// Clears `block`'s bit, noting that it was touched.
fn unpublish(block: usize) {
    stamp(block);
    texblocks::touched(block, true);
    PUBLISHED.clear(block);
}

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
static BESIDE: Bits = Bits::new();

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        unpublish(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    let mut g = guards_to_open(at / BLOCK, at / BLOCK + 1, false);
    if open(&mut g, at, at + 1) != 0 {
        opened_block(at / BLOCK, None);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    // (A stripe at a time: the pages come in order, those of a unit together.)
    let mut g = Guards::none();
    for &page in pages {
        if !g.covers(page) {
            // (Let go of the one before taking the next: they are taken in order.)
            drop(std::mem::replace(&mut g, Guards::none()));
            g = guards_for(page, page + 1, false);
        }
        if g.clean.contains(page) || g.held.contains(page) {
            PUBLISHED.set(page);
            // (Put there since: whoever did clears the bit after this is
            // set, or its own bit is found here.)
            if BESIDE.any(page, page + 1) {
                unpublish(page);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    preask::invalidate(at, len);
    if len == 0 || !known_holes() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let g = guards_for(first, last, false);
    // (Held or not: one that an asking took for no placeholder's while its address was free ([`guard`]) is asked about
    // as well, and no probe of the asking is to note it as a hole again against the runtime's word.)
    let blocks: Vec<usize> = g.absent.range(first..last).collect();
    for block in blocks {
        g.allocated.insert(block);
        if g.held.remove(block) {
            unpublish(block);
        }
    }
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = SETS.held.range(from..).take(SETS.held.len() / PARTS + 1).collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until && forget_filled(block) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    address = format_args!("{:#x}", block * BLOCK),
                    "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                );
            });
        }
    }
}

/// [`look_at_holes`] found `block`, a known hole, mapped or committed: forgets it as one, if it still is one under
/// the lock (it was looked at without it). Whether it did.
///
/// The look was made before the lock and the part of the holes was taken before that: the runtime may have mapped the
/// block, told of it (which forgets it), and unmapped it again, and an asking may have noted the hole anew, all
/// meanwhile. Forgetting that one would leave the block absent and no longer known as a hole, with nothing to note it
/// as one again until the runtime maps it next: it would be asked about at every asking, never answered by its bit.
fn forget_filled(block: usize) -> bool {
    let g = guards_for(block, block + 1, false);
    if !g.held.contains(block) || uncommitted_end(block) > block {
        return false;
    }
    g.held.remove(block);
    unpublish(block);
    true
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is. Read without a lock; a block's bit is changed with its
/// stripe held ([`Guards`]).
struct Blocks(Bits);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = Bits::WORDS;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(Bits::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.word(word)
    }

    fn contains(&self, block: usize) -> bool {
        self.0.any(block, block + 1)
    }

    /// Whether it was not there.
    fn insert(&self, block: usize) -> bool {
        self.0.insert(block)
    }

    /// Whether it was there.
    fn remove(&self, block: usize) -> bool {
        self.0.take(block)
    }

    fn insert_all(&self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        let top = self.0.1.load(std::sync::atomic::Ordering::SeqCst);
        let pieces = first / Blocks::IN_PIECE..=(last / Blocks::IN_PIECE).min(top.saturating_sub(1));
        pieces.flat_map(move |piece| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words: &[std::sync::atomic::AtomicU64] = match self.0.piece(piece * Blocks::WORDS) {
                Some(words) if from < to => &words[from / 64..to.div_ceil(64)],
                _ => &[],
            };
            words.iter().enumerate().flat_map(move |(k, word)| {
                let at = (from / 64 + k) * 64;
                BitsOf(word.load(std::sync::atomic::Ordering::SeqCst) & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

    /// How many of `[first, last)` are there.
    fn count(&self, first: usize, last: usize) -> usize {
        (first / 64..last.div_ceil(64))
            .map(|word| (self.word(word) & in_word(word * 64, first, last)).count_ones() as usize)
            .sum()
    }

    fn len(&self) -> usize {
        (0..self.0.1.load(std::sync::atomic::Ordering::SeqCst))
            .filter_map(|piece| self.0.piece(piece * Blocks::WORDS))
            .flat_map(|piece| piece.iter())
            .map(|word| word.load(std::sync::atomic::Ordering::SeqCst).count_ones() as usize)
            .sum()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// The frame number the write-fault handler goes by to tell the blocks the title wrote lately ([`lean::hot`]): the title's
/// frame, and in a test that gave its thread one ([`FRAME_IN_TEST`]), that, so that what other tests do to the frame
/// counter and to the heat of the blocks (it is for all of memory, and the address of a view a test unmapped is the one
/// the next test maps) is not seen by it.
fn frame_now() -> u64 {
    #[cfg(test)]
    if let Some(frame) = FRAME_IN_TEST.get() {
        return frame;
    }
    crate::frame::current()
}

#[cfg(test)]
thread_local! {
    /// [`frame_now`], for what this thread does (none: the title's).
    static FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`hot_rest`], for what this thread asks.
    static HOT_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// How long a block the title writes in every frame is left open (`VICTORY_GUARD_HOT=<milliseconds>`, 0 and off unless
/// given; live in the A/B).
///
/// TITLE1. The title takes some 320 write faults a frame, and they are nearly the same blocks every frame: it writes its
/// constants and list records in arrays, each block once a frame. Each fault costs a change of protection (24 us), the
/// exception's round trip, and for most of them a wait for a stripe (207-280 us) that is a sleep of a title thread, in which
/// the thread that waits is not running game code; and every change of protection of a page of this process sends the
/// processors that run its threads a TLB shootdown. [`rest`] leaves a block open for 3 ms after a fault so that the
/// askings that come in a burst do not guard it again at once; a block that was opened by a fault in each of the last
/// [`HOT_STREAK`] frames rests for this long instead, a frame or two, and then the title's writes to it in the following
/// frames do not fault. What it costs: the block counts as written at every asking in that time (a copy of its 64 KiB is
/// compared with what the card has, a read of memory that was written in the frame anyway), and it is guarded again at the
/// first asking after the time is up, so nothing is missed.
fn hot_rest() -> std::time::Duration {
    #[cfg(test)]
    {
        HOT_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        let ms = crate::ab::live_value!("VICTORY_GUARD_HOT", u64, |v| {
            v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0).min(2000)
        });
        std::time::Duration::from_millis(ms)
    }
}

/// Frames in a row that a fault opened a block before it counts as hot.
const HOT_STREAK: u32 = 3;
const HOT_FRAME_MASK: u32 = 0x00FF_FFFF;

/// Per block (a slot is its number modulo [`OPENED_SLOTS`]): the frame a fault last opened it, plus one, in the upper 24
/// bits, and in how many frames in a row, in the lower 8.
static HOTRUN: [std::sync::atomic::AtomicU32; OPENED_SLOTS] = [const { std::sync::atomic::AtomicU32::new(0) }; OPENED_SLOTS];

/// The entry of a block after a fault opened it in `frame`, given what it was.
fn hot_after(old: u32, frame: u64) -> u32 {
    let f = frame.wrapping_add(1) as u32 & HOT_FRAME_MASK;
    let (was, streak) = (old >> 8, old & 0xFF);
    let streak = if old == 0 {
        1
    } else if f == was {
        streak.max(1)
    } else if f == (was + 1) & HOT_FRAME_MASK {
        (streak + 1).min(0xFF)
    } else {
        1
    };
    f << 8 | streak
}

/// Whether an entry says the block was opened by a fault in each of the last [`HOT_STREAK`] frames, the last one `frame` or
/// the frame before.
fn hot_in(entry: u32, frame: u64) -> bool {
    if entry == 0 {
        return false;
    }
    let f = frame.wrapping_add(1) as u32 & HOT_FRAME_MASK;
    (entry & 0xFF) >= HOT_STREAK && (f.wrapping_sub(entry >> 8) & HOT_FRAME_MASK) <= 1
}

/// How many frames a block that the title writes in every frame, and that has another view, stays open
/// (`VICTORY_GUARD_PIN=<frames>`, 0 and off unless given; live in the A/B).
///
/// TITLE5. After `VICTORY_HEAP_PRIVATE` the title's threads still take ~300 write faults a frame, 190 of them each on a
/// block of its own, and 67 % of those blocks have another view (the title writes the pages of its pools through the CPU's
/// address and the card reads them at the address of the buffer or texture they hold: no private memory can be shown at
/// two addresses, `watch2.md` 1, so the kernel's dirty bit is no answer). 97 % of the blocks a fault opens were not opened
/// before in the same frame (the guards ask about a block once between two writes of it), so leaving a block open for the
/// rest of the frame, or re-guarding it once a frame, saves none of them: only a block that is open over the frame boundary
/// does not fault at its next write.
///
/// That is [`hot_rest`], and what made it lose (TITLE3-A1: the lane +4.5 ms, the period +6.6) is that a block that is open is
/// told written at every asking, and every copy over it compares its 64 KiB again at every refresh that follows: the
/// descriptor heap, then, with 17 rounds a frame over all of its blocks. A pinned block costs one compare of up to 64 KiB
/// (about 12 us of a helper thread: 2 x 64 KiB at 10-15 GB/s) for each asking after the first of the frame; the fault it saves
/// costs 110 us of a title thread (and, for the lane, the change of protection that guards it again and the stripes held for
/// it). So this pins only the blocks that can pay: a block is left open for `<frames>` frames after its last fault if a fault
/// opened it in each of the last 3 frames, its page has another view (`VICTORY_GUARD_PIN_ALL=1`: every block of view memory),
/// and it has not been asked about more than [`pin_notes`] times in the frame (`VICTORY_GUARD_PIN_NOTES`, 6): a block over that
/// is guarded again at once and left alone for [`PIN_BAN_FRAMES`] frames. A fault at the end of the time starts a new one: the
/// streak is kept.
///
/// What it does not change: a block that is open is told written at every asking, as with [`rest`], so a write is never
/// missed; the block is guarded again at the first asking after the time, as every block that rests.
pub(crate) fn pin_frames() -> u32 {
    #[cfg(test)]
    {
        lean::EXTRA_IN_TEST.get().pin_frames
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_GUARD_PIN", u64, |v| {
            v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0).min(600)
        }) as u32
    }
}

/// `VICTORY_GUARD_PIN_NOTES`: the askings a frame a pinned block may be told written again by.
pub(crate) fn pin_notes() -> u32 {
    #[cfg(test)]
    {
        lean::EXTRA_IN_TEST.get().pin_notes
    }
    #[cfg(not(test))]
    {
        static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("VICTORY_GUARD_PIN_NOTES").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(6).clamp(1, 250)
        })
    }
}

/// `VICTORY_GUARD_PIN_ALL=1`: blocks with no other view are pinned too (the unaliased ones can be private memory,
/// `VICTORY_WATCH2`, which is exact and costs no compare).
fn pin_all() -> bool {
    #[cfg(test)]
    {
        lean::EXTRA_IN_TEST.get().pin_all
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_PIN_ALL").is_some_and(|v| v == "1"))
    }
}

/// Frames in a row a fault must have opened a block before it is pinned.
fn pin_streak() -> u32 {
    #[cfg(test)]
    {
        lean::EXTRA_IN_TEST.get().pin_streak
    }
    #[cfg(not(test))]
    {
        HOT_STREAK
    }
}

/// Frames a block asked about too often is left alone for.
const PIN_BAN_FRAMES: u32 = 30;

/// For the tests: askings that found a pinned block, and blocks banned.
#[cfg(test)]
static PINS_SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Per block (a slot is its number modulo [`OPENED_SLOTS`]): in the lower 24 bits the frame (plus one) of the last asking that
/// found it pinned, in the next 8 how many did in that frame, in the next 24 the frame (plus one) it is banned until, and
/// in bit 56 whether its page had another view at the last fault that opened it.
static PIN: [std::sync::atomic::AtomicU64; OPENED_SLOTS] = [const { std::sync::atomic::AtomicU64::new(0) }; OPENED_SLOTS];
const PIN_ALIASED: u64 = 1 << 56;

/// A frame number as the 24 bits of [`HOTRUN`].
fn frame24(frame: u64) -> u32 {
    frame.wrapping_add(1) as u32 & HOT_FRAME_MASK
}

/// Frames from `then` to `now` (both as [`frame24`]; a `then` in the future is a large number).
fn frames_since(now: u32, then: u32) -> u32 {
    now.wrapping_sub(then) & HOT_FRAME_MASK
}

/// The entry of [`HOTRUN`] after a fault opened a block in `frame`: as [`hot_after`], but a block that was hot keeps its
/// streak across the frames a pin left it open (up to `pin` and two more).
fn hot_after_pinned(old: u32, frame: u64, pin: u32) -> u32 {
    if pin != 0 && old != 0 {
        let (was, streak) = (old >> 8, old & 0xFF);
        if streak >= pin_streak() && frames_since(frame24(frame), was) <= pin + 2 {
            return frame24(frame) << 8 | streak;
        }
    }
    hot_after(old, frame)
}

/// Whether an asking leaves `block` open, told written, for a pin of `pin` frames (and counts the asking).
fn pinned(block: usize, frame: u64, pin: u32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let slot = block % OPENED_SLOTS;
    let (hot, now) = (HOTRUN[slot].load(Relaxed), frame24(frame));
    // A fault opened it in each of the last frames, the last within the time of a pin.
    if hot == 0 || (hot & 0xFF) < pin_streak() || frames_since(now, hot >> 8) > pin {
        return false;
    }
    let entry = PIN[slot].load(Relaxed);
    if entry & PIN_ALIASED == 0 && !pin_all() {
        return false;
    }
    let ban = (entry >> 32 & 0xFF_FFFF) as u32;
    let until = frames_since(ban, now);
    if ban != 0 && until != 0 && until < 1 << 23 {
        return false;
    }
    let (at, n) = ((entry & 0xFF_FFFF) as u32, (entry >> 24 & 0xFF) as u32);
    let n = if at == now { n + 1 } else { 1 };
    if n > pin_notes() {
        // Asked about too often: the compares cost more than the faults it saves. Guarded again, and left alone.
        let ban = (now + PIN_BAN_FRAMES) & HOT_FRAME_MASK;
        PIN[slot].store(entry & PIN_ALIASED | u64::from(ban) << 32, Relaxed);
        faultstat::pinned(true);
        #[cfg(test)]
        PINS_SEEN[1].fetch_add(1, Relaxed);
        return false;
    }
    PIN[slot].store(entry & !(0xFF_FFFF | 0xFF << 24) | u64::from(now) | u64::from(n) << 24, Relaxed);
    faultstat::pinned(false);
    #[cfg(test)]
    PINS_SEEN[0].fetch_add(1, Relaxed);
    true
}

/// What the guards know of the blocks, a bit each: read by anyone without a
/// lock, changed only by whoever holds the block's stripe ([`Guards`]).
struct Sets {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Of the absent blocks, the ones the runtime told as allocated ([`title_memory_allocated`]) while they were holes,
    /// which are asked about until it tells otherwise: the asking does not note them as holes again, whatever Windows
    /// shows there. Cleared when a block is noted absent anew.
    allocated: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: Blocks,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
}

static SETS: Sets = Sets {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    allocated: Blocks::new(),
    foreign: Blocks::new(),
    aliased: Blocks::new(),
};

/// Blocks (first, past the last) the kernel writes now
/// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
/// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
/// left as they are by [`guard`], which reports them written.
///
/// Taken last of all the locks here, under a stripe or not, and nothing is
/// taken under it.
struct Ranges {
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
}

static RANGES: Mutex<Ranges> = Mutex::new(Ranges {
    kernel: Vec::new(),
    changing: Vec::new(),
});

/// How many ranges [`RANGES`] holds: a look at none need not take its lock.
static RANGES_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn ranges() -> std::sync::MutexGuard<'static, Ranges> {
    RANGES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets [`RANGES_HELD`] while the lock is held.
fn ranges_counted(r: &Ranges) {
    RANGES_HELD.store(r.kernel.len() + r.changing.len(), std::sync::atomic::Ordering::SeqCst);
}

/// Whether `block` is in a range the kernel writes or the runtime changes.
/// Asked with the block's stripe held, by whoever is to guard it: the ranges
/// are put in with the stripes of theirs held, so a block is either guarded
/// before the range is told (and opened by the one who tells it) or left alone.
fn left_alone(block: usize) -> bool {
    if RANGES_HELD.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    let r = ranges();
    r.kernel.iter().chain(&r.changing).any(|&(first, last)| (first..last).contains(&block))
}

fn kernel_add(first: usize, last: usize) {
    let mut r = ranges();
    r.kernel.push((first, last));
    ranges_counted(&r);
}

fn kernel_remove(first: usize, last: usize) {
    let mut r = ranges();
    if let Some(i) = r.kernel.iter().position(|&r| r == (first, last)) {
        r.kernel.swap_remove(i);
    }
    ranges_counted(&r);
}

fn changing_add(first: usize, last: usize) {
    let mut r = ranges();
    match r.changing.last_mut() {
        Some(before) if before.1 == first => before.1 = last,
        _ => r.changing.push((first, last)),
    }
    ranges_counted(&r);
}

/// Whether the runtime is changing what `block` shows right now: it is in the ranges of the change (`title_memory_unmapping`).
/// A title thread that faults there waits for the change to be over, not for the memory to be there: private memory that
/// replaces a placeholder is there, writable and empty, before the bytes of the views are copied into it (WATCH2).
fn being_changed(block: usize) -> bool {
    if RANGES_HELD.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    ranges().changing.iter().any(|&(first, last)| (first..last).contains(&block))
}

fn changing_clear() {
    let mut r = ranges();
    r.changing.clear();
    ranges_counted(&r);
}

/// Slots of [`OPENED`].
const OPENED_SLOTS: usize = 1 << 16;

/// Per block (a slot is its number modulo [`OPENED_SLOTS`]; blocks that share
/// one only make each other rest sooner or later), when a write fault opened
/// it last, in nanoseconds of [`clock_ns`] (0: never) ([`rest`]).
static OPENED: [std::sync::atomic::AtomicU64; OPENED_SLOTS] = [const { std::sync::atomic::AtomicU64::new(0) }; OPENED_SLOTS];

/// Nanoseconds since the first look at the clock, and one.
fn clock_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// A write fault opened `block`.
fn opened_block(block: usize, aliased: Option<bool>) {
    use std::sync::atomic::Ordering::Relaxed;
    put_count(block).store(0, Relaxed);
    OPENED[block % OPENED_SLOTS].store(clock_ns(), Relaxed);
    if let Some(aliased) = aliased {
        private::fault(aliased);
    }
    let watch2 = private::level() != 0;
    let pin = pin_frames();
    if pin != 0
        && let Some(aliased) = aliased
    {
        let slot = &PIN[block % OPENED_SLOTS];
        let old = slot.load(Relaxed);
        slot.store(if aliased { old | PIN_ALIASED } else { old & !PIN_ALIASED }, Relaxed);
    }
    if !hot_rest().is_zero() || watch2 || pin != 0 {
        let slot = &HOTRUN[block % OPENED_SLOTS];
        let frame = crate::frame::current();
        let entry = hot_after_pinned(slot.load(Relaxed), frame, pin);
        slot.store(entry, Relaxed);
        private::consider(block, entry, frame);
    }
}

/// Whether `block` is left open for now: the title has just written it.
fn rests(block: usize, rest: std::time::Duration) -> bool {
    let (hot, pin) = (hot_rest(), pin_frames());
    if rest.is_zero() && hot.is_zero() && pin == 0 {
        return false;
    }
    let at = OPENED[block % OPENED_SLOTS].load(std::sync::atomic::Ordering::Relaxed);
    if at == 0 {
        return false;
    }
    let age = clock_ns().saturating_sub(at);
    age < rest.as_nanos() as u64
        || (!hot.is_zero()
            && age < hot.as_nanos() as u64
            && hot_in(HOTRUN[block % OPENED_SLOTS].load(std::sync::atomic::Ordering::Relaxed), crate::frame::current()))
        || (pin != 0 && pinned(block, crate::frame::current(), pin))
}

/// The guards' bookkeeping is one set of bits for all of title memory
/// ([`Sets`]) and a lock for each stripe of it: a stripe is [`UNIT`] blocks
/// (4 MiB) and, of the [`STRIPES`] locks, a stripe's is picked by a hash of
/// its number. Whoever changes what is known of a block, or protects it,
/// holds its stripe's lock ([`Guards`]), and so do those that do so for
/// another view of its page: a write through any view is a write of all.
///
/// The lock order, from the first taken to the last:
///
/// 1. [`MAPPING`] (held by the runtime while it changes mappings, shared by
///    readers in place), then [`ASKING`]'s ranges (a claim, not held under a
///    lock), the runtime's own locks;
/// 2. [`GATE`], when a diagnostics run alternates the mode ([`gated`]);
/// 3. the stripes' locks, in the order of their numbers, all taken at once
///    ([`Guards::lock`]); a thread that finds it needs another stripe lets
///    all go and takes the larger set again ([`Guards::extend`]), so none
///    waits for a stripe while it holds a higher one;
/// 4. under them: `crate::inplace`'s views (shared), [`RANGES`], the
///    faultbook, and nothing else.
///
/// Nothing that holds a stripe takes [`MAPPING`], [`ASKING`] or the lock of a
/// copy, and nobody holds `crate::inplace`'s views alone while taking one.
const STRIPES: usize = 64;

/// Blocks in the unit that a stripe is picked for.
const UNIT: usize = 64;

/// A stripe's lock, a cache line pair of its own.
#[repr(align(128))]
struct Stripe(Mutex<()>);

static STRIPE: [Stripe; STRIPES] = [const { Stripe(Mutex::new(())) }; STRIPES];

/// Only taken when a diagnostics run alternates `VICTORY_GUARD_SHARDS`
/// ([`gated`]): shared by whoever works by stripes, alone by whoever works
/// with the one lock, so that the two never work at once and the mode can
/// change between any two instants.
static GATE: RwLock<()> = RwLock::new(());

/// How many stripes the guards are divided in (`VICTORY_GUARD_SHARDS=<n>`, 0
/// (unset): the one lock as before; at most [`STRIPES`]).
fn shards() -> usize {
    #[cfg(test)]
    {
        if let Some(n) = SHARDS_IN_TEST.get() {
            return n;
        }
    }
    crate::ab::live_value!("VICTORY_GUARD_SHARDS", usize, |v| {
        v.and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0).min(STRIPES)
    })
}

/// Whether the mode may change while the title runs (`VICTORY_AB` names
/// `VICTORY_GUARD_SHARDS`): then everything is taken through [`GATE`].
fn gated() -> bool {
    #[cfg(test)]
    {
        GATED_IN_TEST.get()
    }
    #[cfg(all(not(test), feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::ab::bit("VICTORY_GUARD_SHARDS").is_some())
    }
    #[cfg(all(not(test), not(feature = "diagnostics")))]
    {
        false
    }
}

#[cfg(test)]
thread_local! {
    /// [`shards`], for what this thread does (None: as the switch says).
    static SHARDS_IN_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// [`gated`], for what this thread does.
    static GATED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The stripe of `block` when there are `n` (0 and 1: the one).
fn stripe_of(block: usize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    (((block / UNIT) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % n
}

/// All the stripes of `n`, a bit each.
fn all_stripes(n: usize) -> u64 {
    match n {
        0 | 1 => 1,
        n if n >= 64 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// The stripes of blocks `[first, last)`, a bit each (of all of them when
/// the range is long: asking for the stripes of one by one is not worth it).
fn mask_of(first: usize, last: usize, n: usize) -> u64 {
    if first >= last {
        return 0;
    }
    if n <= 1 {
        return 1;
    }
    let (a, b) = (first / UNIT, (last - 1) / UNIT);
    if b - a >= 4 * n {
        return all_stripes(n);
    }
    (a..=b).fold(0, |mask, unit| mask | 1 << stripe_of(unit * UNIT, n))
}

/// What counts the locks taken: locks, stripes in them, the larger sets taken
/// again because a block's other view lay in another stripe, those that went
/// to all the stripes at the end of their patience.
#[cfg(feature = "diagnostics")]
static LOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[allow(dead_code)]
enum Gate {
    Read(std::sync::RwLockReadGuard<'static, ()>),
    Write(std::sync::RwLockWriteGuard<'static, ()>),
}

/// The stripes' locks held, which stand where the one guards' lock stood:
/// the sets are read through it (`g.clean`), and what it holds is what may
/// be changed.
struct Guards {
    /// Dropped first.
    #[allow(dead_code)]
    stripes: Vec<std::sync::MutexGuard<'static, ()>>,
    /// The stripes held, a bit each.
    mask: u64,
    /// The mode it was taken in ([`shards`]).
    n: usize,
    #[allow(dead_code)]
    gate: Option<Gate>,
    /// What the thread was doing when it took them (for the log of who holds the stripes, `holds`).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: holds::Kind,
    /// When it had them.
    #[cfg(feature = "diagnostics")]
    since: std::time::Instant,
}

impl Drop for Guards {
    fn drop(&mut self) {
        // (The stripes themselves are let go when the fields are dropped, just after this.)
        #[cfg(feature = "diagnostics")]
        if !self.stripes.is_empty() {
            holds::stat::released(self.kind, self.since.elapsed());
        }
    }
}

impl std::ops::Deref for Guards {
    type Target = Sets;
    fn deref(&self) -> &Sets {
        &SETS
    }
}

fn lock_stripe(stripe: usize) -> std::sync::MutexGuard<'static, ()> {
    if let Ok(g) = STRIPE[stripe].0.try_lock() {
        return g;
    }
    // (`VICTORY_FAULT_SPIN`: a title thread in the fault handler looks for it again for a while first.)
    if let Some(g) = lean::spin_for(stripe, &STRIPE[stripe].0) {
        return g;
    }
    // (Known to the threads that let go of stripes for the ones that want them, `VICTORY_GUARD_HANDOFF`, until this one has it.)
    let _waiting = lean::Waiting::on(stripe);
    #[cfg(feature = "diagnostics")]
    let (holder, holder_kind, began) = (faultstat::holder(stripe), holds::stat::holder_kind(stripe), std::time::Instant::now());
    let g = {
        let _own = crate::crit::own::scope(crate::crit::own::Cat::FaultWait);
        waited(3, || STRIPE[stripe].0.lock().unwrap_or_else(|e| e.into_inner()))
    };
    #[cfg(feature = "diagnostics")]
    {
        faultstat::waited_on(holder, began.elapsed());
        if lean::faulting() {
            holds::stat::waited_on(holder_kind, began.elapsed());
        } else if crate::host::waits::lane() {
            // (LOCK1: who holds the stripe when the lane waits for it.)
            holds::stat::lane_waited_on(holder_kind, began.elapsed());
        }
    }
    g
}

fn gate_read() -> std::sync::RwLockReadGuard<'static, ()> {
    if let Ok(g) = GATE.try_read() {
        return g;
    }
    waited(3, || GATE.read().unwrap_or_else(|e| e.into_inner()))
}

fn gate_write() -> std::sync::RwLockWriteGuard<'static, ()> {
    if let Ok(g) = GATE.try_write() {
        return g;
    }
    waited(3, || GATE.write().unwrap_or_else(|e| e.into_inner()))
}

impl Guards {
    /// Nothing held.
    fn none() -> Guards {
        Guards {
            stripes: Vec::new(),
            mask: 0,
            n: 1,
            gate: None,
            kind: holds::Kind::Other,
            #[cfg(feature = "diagnostics")]
            since: std::time::Instant::now(),
        }
    }

    /// The stripes of `mask`, in the order of their numbers, in mode `n`;
    /// `timed`: the wait is counted among the askings'.
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    fn lock(mask: u64, n: usize, timed: bool) -> Guards {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let gate = gated().then(|| if n == 0 { Gate::Write(gate_write()) } else { Gate::Read(gate_read()) });
        let mut stripes = Vec::with_capacity(mask.count_ones() as usize);
        let kind = holds::current();
        let mut left = mask;
        while left != 0 {
            let stripe = left.trailing_zeros() as usize;
            stripes.push(lock_stripe(stripe));
            holds::stat::took(stripe, kind);
            #[cfg(feature = "diagnostics")]
            faultstat::held(stripe);
            left &= left - 1;
        }
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            if timed {
                tally(7, started.elapsed().as_nanos() as u64);
            }
            LOCKED[0].fetch_add(1, Relaxed);
            LOCKED[1].fetch_add(stripes.len() as u64, Relaxed);
        }
        Guards {
            stripes,
            mask,
            n,
            gate,
            kind,
            #[cfg(feature = "diagnostics")]
            since: std::time::Instant::now(),
        }
    }

    /// The stripes of the blocks of `ranges` and of `blocks`.
    fn lock_for(ranges: &[(usize, usize)], blocks: &[usize], timed: bool) -> Guards {
        let n = shards();
        let mut mask = ranges.iter().fold(0, |mask, &(first, last)| mask | mask_of(first, last, n));
        for &block in blocks {
            mask |= 1 << stripe_of(block, n);
        }
        Guards::lock(mask, n, timed)
    }

    /// Whether `block` lies in a stripe held.
    fn covers(&self, block: usize) -> bool {
        self.mask >> stripe_of(block, self.n) & 1 != 0
    }

    /// Whether every block of `[first, last)` does.
    fn covers_range(&self, first: usize, last: usize) -> bool {
        let need = mask_of(first, last, self.n);
        self.mask & need == need
    }

    fn left_alone(&self, block: usize) -> bool {
        left_alone(block)
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        rests(block, rest)
    }

    /// Let go and take the same again: others that wait for them go first.
    fn again(self) -> Guards {
        let (mask, n) = (self.mask, self.n);
        drop(self);
        // (A mutex is not handed to the thread that waits for it: this one would take it again before that one is awake,
        // and the waiter, a title thread in the fault handler, would wait for every run of blocks after this one.)
        lean::hand_off(mask);
        Guards::lock(mask, n, true)
    }

    /// Takes the stripes of `[first, last)` and of `blocks` as well as those
    /// held now: all are let go first, so that nothing is waited for while
    /// another is held, and what was looked at under them must be looked at
    /// again.
    fn extend(&mut self, first: usize, last: usize, blocks: &[usize]) {
        let old = std::mem::replace(self, Guards::none());
        let (n_old, mask_old) = (old.n, old.mask);
        drop(old);
        let n = shards();
        let mut mask = mask_of(first, last, n);
        for &block in blocks {
            mask |= 1 << stripe_of(block, n);
        }
        // (The mode may have changed meanwhile: what was held is not kept.)
        if n == n_old {
            mask |= mask_old;
        }
        #[cfg(feature = "diagnostics")]
        LOCKED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        *self = Guards::lock(mask, n, false);
    }
}

/// The stripes of blocks `[first, last)`.
fn guards_for(first: usize, last: usize, timed: bool) -> Guards {
    Guards::lock_for(&[(first, last)], &[], timed)
}

/// Every stripe: for what looks at all of title memory.
fn guards() -> Guards {
    let n = shards();
    Guards::lock(all_stripes(n), n, false)
}

/// The blocks that the guarded blocks among `[first, last)` are guarded
/// with, at other views of their pages (read without a lock).
fn aliased_with(first: usize, last: usize) -> Vec<usize> {
    SETS.aliased
        .range(first..last)
        .flat_map(|block| crate::inplace::pages_of(block * BLOCK))
        .map(|at| at / BLOCK)
        .collect()
}

/// The stripes of `[first, last)` and of the other views of its guarded
/// blocks, for what is to open them ([`open`]).
fn guards_to_open(first: usize, last: usize, timed: bool) -> Guards {
    let others = if first < last { aliased_with(first, last) } else { Vec::new() };
    Guards::lock_for(&[(first, last)], &others, timed)
}

/// The blocks at which the pages of `[first, last)` are shown besides.
fn shown_with(first: usize, last: usize) -> Vec<usize> {
    elsewhere(first * BLOCK, (last - first) * BLOCK)
        .into_iter()
        .flat_map(|(_, others)| others)
        .map(|at| at / BLOCK)
        .collect()
}

/// The stripes of `[first, last)` and of every other view of its pages, for
/// what is to guard it ([`protect`], [`cover`]): the views are looked at
/// again under the locks, since one may be mapped meanwhile.
fn guards_around(first: usize, last: usize, timed: bool) -> Guards {
    let mut others: Vec<usize> = Vec::new();
    for _ in 0..4 {
        let g = Guards::lock_for(&[(first, last)], &others, timed);
        if g.n <= 1 {
            return g;
        }
        let now = shown_with(first, last);
        if now.iter().all(|&block| g.covers(block)) {
            return g;
        }
        others = now;
        #[cfg(feature = "diagnostics")]
        LOCKED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    LOCKED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let n = shards();
    Guards::lock(all_stripes(n), n, timed)
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// Whether the kernel's write watch holds no written page of 64 KiB block
/// `block`: `Some(true)`; `Some(false)` if it holds one (the title wrote
/// and nobody asked); `None` if the block is not memory the kernel watches
/// (a view of pages, another reservation, memory that is not there). Does not
/// reset anything.
pub(crate) fn kernel_block_clean(block: usize) -> Option<bool> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut found = [0usize; BLOCK / KERNEL_PAGE];
    let (mut count, mut granularity) = (found.len(), 0);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(0, (block * BLOCK) as *const _, BLOCK, found.as_mut_ptr().cast(), &mut count, &mut granularity)
    } != 0;
    (!failed).then_some(count == 0)
}

/// Takes `[at, at + len)` (whole kernel pages) off the kernel's write watch:
/// what is written there from now on is told written by the next asking, and
/// what was is not. Only for what we wrote ourselves in a block that was clean
/// ([`kernel_block_clean`]); a page that is not watched is left as it is.
pub(crate) fn kernel_reset(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::ResetWriteWatch;
    // SAFETY: a plain call; the kernel refuses what it does not watch.
    unsafe { ResetWriteWatch(at as *const _, len) };
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    let _kind = holds::Tag::new(holds::Kind::Landing);
    // (`VICTORY_READ_CENSUS`: the pages it watches in this range are written again: that sample ends.)
    crate::readcensus::before_range(at, len);
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    open_for_writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    landed_beside_resetting(pages, spans, &[])
}

/// [`landed_beside`], and the kernel's write watch of the 4 KiB pages `reset` (by number, in order, each once) taken
/// off them (`VICTORY_LAND_UNWATCH`: pages a landing wrote through the title's own address, which the kernel counts as
/// written): inside the same hold of the journal as the number is taken from, and before it.
///
/// Why there. An asking that read the kernel's bits after the reset and before the note would be numbered below the
/// note's number, and a write of the title's that it found (made after the reset) would then look older than the copy
/// that is told it holds the page from that number on: lost. Numbers are taken under the journal, after the kernel is
/// read, so an asking that reads the bits after the reset below can only take its number after this hold, above ours;
/// one that read them before has the landing's own bits and the title's older writes, which are above the copy's
/// number too, and the copy takes them again.
pub(crate) fn landed_beside_resetting(pages: &[usize], spans: &[(usize, usize)], reset: &[usize]) -> (u64, Vec<(usize, u64)>) {
    landed_beside_resetting_with(pages, spans, reset, None)
}

/// [`landed_beside_resetting`], and with `aliases` given, the other views of the pages put there that were noted too: for each
/// (the block number of the page as written, the block number of its other view, the number of the other view's last write
/// before this note) is pushed (`VICTORY_LAND_PROPAGATE_ALIAS`, [`crate::shadow::prop`]).
pub(crate) fn landed_beside_resetting_with(
    pages: &[usize],
    spans: &[(usize, usize)],
    reset: &[usize],
    mut aliases: Option<&mut Vec<(usize, usize, u64)>>,
) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut j = journal_mut();
        for run in reset.chunk_by(|a, b| a + 1 == *b) {
            kernel_reset(run[0] * KERNEL_PAGE, run.len() * KERNEL_PAGE);
        }
        let now = next_asking();
        noted = now;
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        for (block, parts) in blocks {
            before.push((block, j.note(block, parts, now)));
        }
        for (block, others) in &elsewhere {
            for other in others {
                let was = j.note(other / PAGE, WHOLE, now);
                if let Some(out) = aliases.as_mut() {
                    out.push((block / PAGE, other / PAGE, was));
                }
            }
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let g = guards_for(at / BLOCK, (at + len - 1) / BLOCK + 1, false);
    (at / BLOCK..=(at + len - 1) / BLOCK)
        .all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b))
}

/// Whether [`guard`] looks at the sets of the guards without a lock when there is the one lock (`VICTORY_GUARD_PEEK=1`, off;
/// live in the A/B). With the stripes it always does: the two looks at the top of `guard` (is the first block known, are all
/// of the range clean) read bits and take nothing, and the lock was held only for the length of the look, let go before
/// anything is done on the answer, so what it gave was as old as the thing the asking did next either way. With the one lock
/// every asking about a range that is clean (nearly all of them: 10 GB of view memory a frame, 150,000 blocks) still took it
/// once to read two words, queued behind the title's faults that open blocks (320 holds of 10 us a frame, the longest 9-12
/// ms) and its holder's wake-up: the lane waited 1.3 to 6.4 ms a frame for the guards, 10 to 26 waits, the threads it gives
/// work to 1,200 wait samples more (PLAN2-L12-PROF), and each take is one more place in the queue the faults wait in.
///
/// Why a write is not lost: `protect_here` makes a block read-only first and then puts its bits (protected, clean) on, and
/// `unguard` takes them off first and then gives the write back, so a look that finds a block's clean bit on finds the block
/// read-only at that instant, whoever is in the middle of changing it: no write of the title's has reached it since the bit
/// went on. A bit seen on just before the opener takes it off is the answer a look made a moment earlier, under the lock,
/// would have had; the write that follows is told by the next asking, and a copy that took the block meanwhile took it with an
/// earlier number and takes it again. (`BESIDE` is set with no lock by whoever puts bytes beside a guard, and read by this look
/// under the lock all the same.) The stripes' mode makes the same two reads with no lock today.
fn guard_peek() -> bool {
    #[cfg(test)]
    {
        lean::EXTRA_IN_TEST.get().peek
    }
    #[cfg(not(test))]
    {
        crate::ab::live_flag!("VICTORY_GUARD_PEEK")
    }
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    let _kind = holds::Tag::new(holds::Kind::Ask);
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (With the one lock the sets are looked at under it, as they were: unless `VICTORY_GUARD_PEEK`, see [`guard_peek`].)
    let one_lock = shards() <= 1;
    let locked_peek = one_lock && !guard_peek();
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            let _g = locked_peek.then(|| guards_for(first, first + 1, true));
            SETS.protected.contains(first) || SETS.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with no lock held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let unsure: Vec<usize> = {
        let _g = locked_peek.then(|| guards_for(first, last, true));
        if first >= last || (SETS.clean.0.all(first, last) && !BESIDE.any(first, last)) {
            // Nothing written, mapped or new since the range was last taken.
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            return Some(Vec::new());
        }
        SETS.absent.range(first..last).filter(|block| !SETS.held.contains(*block)).collect()
    };
    // (Each: the block, whether it is a view, and whether it is a placeholder's hole to be noted anew.)
    let mut came: Vec<(usize, bool, bool)> = Vec::new();
    let mut uncommitted_until = first;
    // Whether the region that the block is in, which is not committed, is a placeholder (asked when a block needs it).
    let mut placeholders: Option<bool> = None;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            placeholders = None;
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK), false));
        } else if known_holes() && !SETS.allocated.contains(block) {
            // Noted absent while Windows showed no placeholder there: the address is free for a moment when a view
            // is unmapped from a placeholder or mapped into it, and an asking that meets it takes the block for a
            // hole of the other kind, which is asked about every time and no bit answers. Nothing tells the block
            // of the runtime again until it is mapped next. Noted anew if it is a placeholder, unless the runtime
            // told the block as allocated: its word wins, and the block stays asked about until it tells otherwise.
            if *placeholders.get_or_insert_with(|| placeholder(block) && placeholder(uncommitted_until - 1)) {
                came.push((block, true, true));
            }
        }
    }
    let rest = rest();
    // With stripes, a unit at a time, each under the locks of its own (and of
    // the other views of its pages): the title's faults on the other units
    // go on meanwhile. A frame asks about some 10 GB of view memory, 150,000
    // blocks, nearly all clean: a unit of which that is so is not locked.
    let sharded = !one_lock;
    let mut written = Vec::new();
    let mut at = first;
    let mut next_came = 0;
    while at < last {
        let upto = if sharded { ((at / UNIT + 1) * UNIT).min(last) } else { last };
        let came_here = came[next_came..].iter().take_while(|c| c.0 < upto).count();
        if sharded && came_here == 0 {
            let busy = (at / 64..upto.div_ceil(64)).any(|word| {
                let known = SETS.clean.word(word) & !BESIDE.word(word) | SETS.absent.word(word);
                !known & in_word(word * 64, at, upto) != 0
            });
            if !busy {
                at = upto;
                continue;
            }
        }
        let mut g = guards_around(at, upto, true);
        #[cfg(feature = "diagnostics")]
        tally(4, 1);
        for &(block, view, again) in &came[next_came..next_came + came_here] {
            if again {
                // (Looked at again under the lock: the runtime may have told of the block since, as allocated, or of
                // a mapping, which forgets it; nothing is noted anew against its word.)
                if g.absent.contains(block) && !g.held.contains(block) && !g.allocated.contains(block) {
                    g.absent.remove(block);
                }
            } else if g.absent.remove(block) && !view {
                g.foreign.insert(block);
            }
        }
        next_came += came_here;
        // The piece's blocks that are neither clean nor known to be holes.
        let began = written.len();
        for word in at / 64..upto.div_ceil(64) {
            let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word);
            written.extend(BitsOf(!known & in_word(word * 64, at, upto)).map(|bit| word * 64 + bit));
        }
        let mut run: Option<(usize, usize)> = None;
        for &block in &written[began..] {
            if let Some((from, to)) = run
                && to != block
            {
                g = protect_chunked(g, from, to);
                run = None;
                // Faults of the title's wait for the lock: each block is done on
                // its own, and looked at anew below.
                g = g.again();
            }
            // Told as written by this, and read by the caller after.
            if BESIDE.take(block) {
                put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
            }
            if g.protected.contains(block) {
                // Read-only by way of another view of its page, or not clean
                // because one could not be made so. (Or clean, and bytes were put
                // in beside the guard: it stays.)
                if let Some((from, to)) = run.take() {
                    g = protect_chunked(g, from, to);
                }
                if g.clean.contains(block) {
                    continue;
                }
                if cover(&mut g, block, block + 1) {
                    g.clean.insert(block);
                }
            } else if !g.foreign.contains(block) && !g.left_alone(block) && !g.rests(block, rest) {
                run = Some((run.map_or(block, |r| r.0), block + 1));
            } else if let Some((from, to)) = run.take() {
                g = protect_chunked(g, from, to);
            }
        }
        if let Some((from, to)) = run {
            g = protect_chunked(g, from, to);
        }
        drop(g);
        at = upto;
    }
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Guards, from: usize, to: usize) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
fn cover(g: &mut Guards, from: usize, to: usize) -> bool {
    let shown = elsewhere(from * BLOCK, (to - from) * BLOCK);
    if lean::alias_batch() {
        return cover_batched(g, &shown);
    }
    let mut all = true;
    for (page, others) in shown {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let mut covered = true;
        for other in others {
            // (A view whose stripe is not held, one mapped since the stripes
            // were taken, is not made read-only: the block is not clean.)
            covered &= g.covers(other / BLOCK) && protect_alias(g, other / BLOCK);
        }
        if !covered {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// [`cover`] for the pages `shown` (`elsewhere`) with the other views of the
/// blocks of a run made read-only by one change of protection for each run of
/// them that lies side by side (`VICTORY_ALIAS_BATCH`): the same blocks are
/// guarded and noted as when each is done alone, in fewer calls, and with the
/// stripes held for less time.
fn cover_batched(g: &mut Guards, shown: &[(usize, Vec<usize>)]) -> bool {
    let mut ours: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut wanted: Vec<usize> = Vec::new();
    for (page, others) in shown {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let others: Vec<usize> = others.iter().map(|other| other / BLOCK).collect();
        // (A view whose stripe is not held, one mapped since the stripes
        // were taken, is not made read-only: the block is not clean.)
        wanted.extend(others.iter().copied().filter(|&other| g.covers(other)));
        ours.push((block, others));
    }
    let done = protect_aliases(g, &wanted);
    let mut all = true;
    for (block, others) in ours {
        if !others.iter().all(|other| done.binary_search(other).is_ok()) {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// [`protect_alias`] for `blocks`, which the stripes held cover: those of
/// them that are read-only by our hand now, in order. A run of blocks that
/// lie side by side is one change of protection (and each alone if that does
/// not come out as it does for each).
fn protect_aliases(g: &mut Guards, blocks: &[usize]) -> Vec<usize> {
    let mut done = Vec::with_capacity(blocks.len());
    let rest = rest();
    for (first, past) in lean::runs_of(blocks) {
        // The run's blocks that are to be made read-only now, side by side.
        let mut from = first;
        for block in first..=past {
            let wanted = block < past && {
                g.aliased.insert(block);
                if g.protected.contains(block) {
                    done.push(block);
                    false
                } else {
                    !(g.left_alone(block) || g.rests(block, rest))
                }
            };
            if wanted {
                continue;
            }
            if from < block {
                if protect_alias_run(g, from, block) {
                    done.extend(from..block);
                } else if block - from > 1 {
                    for one in from..block {
                        if protect_alias_run(g, one, one + 1) {
                            done.push(one);
                        }
                    }
                }
            }
            from = block + 1;
        }
    }
    done.sort_unstable();
    done
}

/// The core of [`protect_alias`] for the blocks `[first, past)`: read-only by one call, and noted so, or as they were.
fn protect_alias_run(g: &mut Guards, first: usize, past: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    // Ahead of the protection.
    (first..past).for_each(|block| PROTECTED.set(block));
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((first * BLOCK) as *const _, (past - first) * BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, (past - first) as u64);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    // (A page the read probe armed, `crate::readprobe`, is read-only too.)
    if done && matches!(old & !PAGE_GUARD, PAGE_READWRITE | PAGE_READONLY) {
        for block in first..past {
            g.protected.insert(block);
            #[cfg(feature = "diagnostics")]
            crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        }
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((first * BLOCK) as *const _, (past - first) * BLOCK, old, &mut old) };
    }
    (first..past).for_each(|block| PROTECTED.clear(block));
    false
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    debug_assert!(g.covers(block));
    g.aliased.insert(block);
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) || g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    // (A page the read probe armed, `crate::readprobe`, is read-only too.)
    if done && matches!(old & !PAGE_GUARD, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    debug_assert!(g.covers_range(from, to));
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let timing = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        protected_for(to - from, timing);
        if done && !matches!(old & !PAGE_GUARD, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            g.allocated.remove(block);
            if known_holes() && placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &mut Guards, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    // What the range's blocks are guarded together with is looked at under
    // the locks of the range's stripes; if it lies in others, those are
    // taken too (all that were held are let go for that: so it is looked at
    // again) and, if that does not end, all of them.
    let mut tries = 0;
    let (mut blocks, aliased) = loop {
        let blocks: Vec<usize> = g.protected.range(first..last).collect();
        let aliased: Vec<(usize, Vec<usize>)> =
            g.aliased.range(first..last).map(|block| (block, crate::inplace::pages_of(block * BLOCK))).collect();
        let others: Vec<usize> = aliased.iter().flat_map(|(_, pages)| pages.iter().map(|at| at / BLOCK)).collect();
        if g.covers_range(first, last) && others.iter().all(|&other| g.covers(other)) {
            break (blocks, aliased);
        }
        tries += 1;
        if tries <= 3 {
            g.extend(first, last, &others);
        } else {
            drop(std::mem::replace(g, Guards::none()));
            *g = guards();
        }
    };
    let here = blocks.len();
    if !aliased.is_empty() {
        let one = open_one_view();
        for (block, pages) in aliased {
            g.aliased.remove(block);
            for other in pages {
                let other = other / BLOCK;
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    unpublish(other);
                    continue;
                }
                g.aliased.remove(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    debug_assert!(blocks.iter().all(|&block| g.covers(block)));
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        unpublish(block);
    }
    // (`VICTORY_FAULT_AROUND`: the blocks that lie side by side are one change of protection.)
    let runs = if lean::around() >= 1 {
        lean::runs_of(blocks)
    } else {
        blocks.iter().map(|&block| (block, block + 1)).collect()
    };
    // Whether the call took: a run that spans two allocations (views side by side) is refused whole, and is done
    // block by block, as every run was before.
    let give_back = |first: usize, past: usize| -> bool {
        let mut old = 0;
        // SAFETY: blocks we made read-only.
        unsafe {
            let done = VirtualProtect((first * BLOCK) as *const _, (past - first) * BLOCK, PAGE_READWRITE, &mut old) != 0;
            if done && !matches!(old & !PAGE_GUARD, PAGE_READONLY | PAGE_READWRITE) {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((first * BLOCK) as *const _, (past - first) * BLOCK, old, &mut old);
            }
            done
        }
    };
    for (first, past) in runs {
        if !give_back(first, past) && past - first > 1 {
            for block in first..past {
                give_back(block, block + 1);
            }
        }
        (first..past).for_each(|block| PROTECTED.clear(block));
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    let _kind = holds::Tag::new(holds::Kind::Kernel);
    // (The kernel's write into a page owed would fail.)
    crate::land::owed::land_range_for(at, len, crate::pagetrap::Cause::KernelWrite);
    quiet_touched(at, len);
    open_for_writing(at, len);
}

/// Before the kernel reads title memory `[at, at + len)` for the title (a file or socket write the runtime passes on,
/// a save the title asks for, a DirectStorage memory source): what shaders wrote there and a lazy landing owes is
/// landed first, and the traps `VICTORY_GPUPAGES=shadow` set over it come off. The kernel does not fault into our
/// handler on such a page: its read fails (`ERROR_NOACCESS`), which the title takes for a failed write. The mirror of
/// [`writing`] (`kernel_will_write`); call it before the call takes any lock of its own.
pub fn will_read(at: usize, len: usize) {
    // (Nothing owed and nothing trapped: the usual case, a few loads.)
    if !crate::pagetrap::armed() && !crate::land::owed::active() {
        return;
    }
    let _kind = holds::Tag::new(holds::Kind::Kernel);
    crate::land::owed::land_range_for(at, len, crate::pagetrap::Cause::KernelRead);
}

/// [`writing`] without telling the copies that skip refreshes: the landing
/// of what shaders wrote (it puts the same bytes into the copy's CPU side).
fn open_for_writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let mut g = guards_to_open(at / BLOCK, last, true);
        let opened = open(&mut g, at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written (and at the other addresses of these pages).
    crate::descriptor::host::written(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize, usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    let _kind = holds::Tag::new(holds::Kind::Kernel);
    crate::land::owed::land_range_for(at, len, crate::pagetrap::Cause::KernelWrite);
    quiet_touched(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    {
        let mut g = guards_to_open(first, last, true);
        if len != 0 {
            // (Told before the blocks are opened, which may let go of the
            // stripes for a moment: no refresh guards them meanwhile.)
            kernel_add(first, last);
        }
        open(&mut g, at, at.saturating_add(len));
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    unpublish(block);
                }
            }
        }
    }
    // (A write: with `VICTORY_ALIAS_NOTICES` the slots at the other addresses of these pages are made due as well.)
    crate::descriptor::host::written(at, len);
    KernelWrite(first, if len == 0 { first } else { last }, at, len)
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        kernel_remove(self.0, self.1);
        // The bytes are in: told again (`VICTORY_ALIAS_NOTICES`), for the pass that took the note made before the read
        // while a slow read was still going on.
        crate::descriptor::host::written_end(self.2, self.3);
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    quiet_touched(at, len);
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
        let guarded = SETS.protected.count(first, last) as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut guards_to_open(first, last, false), at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    let _kind = holds::Tag::new(holds::Kind::Remap);
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let spans: Vec<(usize, usize)> = ranges.iter().map(|&(at, n)| (at / BLOCK, (at + n).div_ceil(BLOCK))).collect();
    let mut g = Guards::lock_for(&spans, &[], false);
    let blocks: Vec<usize> = spans.iter().flat_map(|&(first, last)| g.protected.range(first..last).collect::<Vec<_>>()).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&mut g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let _kind = holds::Tag::new(holds::Kind::Remap);
    preask::invalidate(at, len);
    quiet_touched(at, len);
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let blocks: Vec<usize> = others.iter().map(|other| other / BLOCK).collect();
    let mut g = Guards::lock_for(&[(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))], &blocks, false);
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        unpublish(other / BLOCK);
    }
    open(&mut g, at, at.saturating_add(len));
    for other in others {
        open(&mut g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            changing_add(other / BLOCK, other / BLOCK + 1);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// The same lock in stripes by address (`VICTORY_MAPPING_STRIPES=1`, [`title_memory_striped`]): a read and a change
/// wait for each other only where their bytes can meet (`watch/stripes.rs`). Then [`MAPPING`] is not taken at all.
static STRIPED: stripes::Lock = stripes::Lock::new();

/// Whether the runtime should name the ranges of a change of mapping ([`title_memory_remapping_of`]): the readers' lock
/// of title memory is in stripes by address (`VICTORY_MAPPING_STRIPES=1`), or may be at any instant (`VICTORY_AB` names
/// it, diagnostics builds: [`stripes_live`]). The tests run with it on.
pub fn title_memory_striped() -> bool {
    cfg!(test) || stripes_now() || stripes_live()
}

/// Whether the reads of title memory take the stripes now (the switch is on; in the A/B, the phase says).
fn stripes_now() -> bool {
    #[cfg(test)]
    match LIVE_IN_TEST.get() {
        1 => return false,
        2 => return true,
        _ => {}
    }
    crate::ab::live_flag!("VICTORY_MAPPING_STRIPES")
}

#[cfg(test)]
thread_local! {
    /// What this thread's reads and changes take as the A/B would: 0 as every test does (the stripes, the switch fixed),
    /// 1 the switch is being flipped and this phase is off (reads take the one lock), 2 the same and this phase is on.
    static LIVE_IN_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Whether `VICTORY_AB` names `VICTORY_MAPPING_STRIPES`: the one lock and the stripes are in use by turns, and a change
/// of mapping holds both (the one lock, then the stripes of its ranges), so that it waits for a read of either kind that
/// began before a flip; a read holds the kind of the phase, and a read inside another read the kind of the outer
/// ([`Reading`]), so that no thread waits for the lock it does not hold while holding the other. Always false in tests
/// and in builds without diagnostics, where the switch is read once.
fn stripes_live() -> bool {
    #[cfg(test)]
    if LIVE_IN_TEST.get() != 0 {
        return true;
    }
    #[cfg(all(not(test), feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::ab::bit("VICTORY_MAPPING_STRIPES").is_some())
    }
    #[cfg(not(all(not(test), feature = "diagnostics")))]
    {
        false
    }
}

thread_local! {
    /// The reads of title memory this thread holds now, and whether they are in the stripes (only while
    /// [`stripes_live`]: a read inside another takes the kind of lock the outer one did).
    static HOLDING: std::cell::Cell<(u32, bool)> = const { std::cell::Cell::new((0, false)) };
}

/// Whether a read that begins now takes the stripes.
fn reads_striped() -> bool {
    if !stripes_live() {
        return title_memory_striped();
    }
    let (depth, outer) = HOLDING.get();
    if depth > 0 { outer } else { stripes_now() }
}

/// A read took the lock of kind `striped` (only while [`stripes_live`]).
fn holding_begins(striped: bool) {
    if stripes_live() {
        let (depth, outer) = HOLDING.get();
        HOLDING.set((depth + 1, if depth > 0 { outer } else { striped }));
    }
}

/// A read let go (only while [`stripes_live`]).
fn holding_ends() {
    if stripes_live() {
        let (depth, outer) = HOLDING.get();
        HOLDING.set((depth.saturating_sub(1), outer));
    }
}

/// What a change of mapping holds, by the lock it is in.
enum Writing {
    One(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>),
    Striped(#[allow(dead_code)] stripes::HeldAlone<'static>),
    /// Both, while the A/B flips the switch ([`stripes_live`]): the one lock first, then the stripes.
    Both(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>, #[allow(dead_code)] stripes::HeldAlone<'static>),
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping {
    held: Option<Writing>,
    since: std::time::Instant,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        mapping_stats::held(self.since.elapsed());
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            changing_clear();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // (Only now: whoever is let in finds the change over.)
        drop(self.held.take());
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    if being_changed(at / BLOCK) {
        change_done();
    }
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open(&mut guards_to_open(at / BLOCK, at / BLOCK + 1, false), at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        // (Private memory that was a view a moment ago: a run the runtime made private, WATCH2.)
        && (info.Type == MEM_MAPPED || private::PRIVATE.contains(at / BLOCK))
        && matches!(info.Protect & !PAGE_GUARD, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    remapping(None)
}

/// Whether [`title_memory_land_first`] has anything to do now (`VICTORY_LAND_URGENT=1` and something owed): what the runtime
/// asks before it builds the ranges.
pub fn title_memory_land_first_wanted() -> bool {
    crate::land::urgent::wanted()
}

/// What shaders wrote into the pages of `ranges` (address, length) and is owed lands now, before the change of mapping
/// that is about to take the readers' lock for them: the landing is done with the readers going on, and the calls
/// inside the lock find nothing. Only with `VICTORY_LAND_URGENT=1` and something owed; it changes when a unit lands, never
/// whether (a unit armed after it is landed inside the lock as before).
pub fn title_memory_land_first(ranges: &[(usize, usize)]) {
    if crate::land::urgent::wanted() {
        crate::land::urgent::before_the_change(ranges);
    }
}

/// [`title_memory_remapping`] of the bytes of `ranges` (address, length) alone, with `VICTORY_MAPPING_STRIPES=1`:
/// reads in place of other bytes go on, and what waits for the change is a read that could meet it. The ranges are
/// every byte whose mapping the change may take away for a moment: the pages it changes and the whole of every view
/// it takes away of them (the runtime unmaps a view and maps what stays of it again). Without the switch, as
/// [`title_memory_remapping`].
pub fn title_memory_remapping_of(ranges: &[(usize, usize)]) -> Remapping {
    remapping(Some(ranges))
}

fn remapping(ranges: Option<&[(usize, usize)]>) -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let asked = std::time::Instant::now();
    let held = if title_memory_striped() {
        let mask = ranges.map_or(stripes::Mask::ALL, |r| r.iter().fold(stripes::Mask::NONE, |m, &(at, len)| m.with(at, len)));
        mapping_stats::striped_change(mask.count());
        if stripes_live() {
            let one = MAPPING.write().unwrap_or_else(|e| e.into_inner());
            Writing::Both(one, STRIPED.write(&mask))
        } else {
            Writing::Striped(STRIPED.write(&mask))
        }
    } else {
        Writing::One(MAPPING.write().unwrap_or_else(|e| e.into_inner()))
    };
    let waited = asked.elapsed();
    mapping_stats::waited(waited);
    crate::lockstat::note(crate::lockstat::id::MAPPING_WRITE, (waited.as_micros() > 20).then_some(waited));
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping { held: Some(held), since: std::time::Instant::now() }
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading {
    #[allow(dead_code)]
    held: Reads,
    since: std::time::Instant,
    site: &'static std::panic::Location<'static>,
}

/// What a read holds, by the lock it is in.
enum Reads {
    One(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>),
    Striped(#[allow(dead_code)] stripes::Held<'static>),
}

impl Reading {
    /// Whether the read holds stripes (and not the one lock).
    #[cfg(test)]
    fn in_stripes(&self) -> bool {
        matches!(self.held, Reads::Striped(_))
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        mapping_stats::read(self.site, self.since.elapsed());
        holding_ends();
    }
}

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
#[track_caller]
pub fn title_memory_reading() -> Reading {
    reading(None, std::panic::Location::caller())
}

/// [`title_memory_reading`] of the bytes `[at, at + len)` alone, with `VICTORY_MAPPING_STRIPES=1`: until what it
/// returns is dropped no change of mapping that can touch those bytes is made (one that is of other bytes may be, and
/// is not waited for). Memory outside them is not kept mapped. Without the switch, as [`title_memory_reading`].
#[track_caller]
pub fn title_memory_reading_of(at: usize, len: usize) -> Reading {
    reading(Some((at, len)), std::panic::Location::caller())
}

/// What the runtime does about the host's unmapping of views the title took away that a worker has not done yet
/// (`VICTORY_UNMAP_LATER`): finish those in the bytes `[at, at + len)`, and say whether there are any in them. See
/// [`set_unmap_finisher`].
struct Unmaps {
    finish: fn(usize, usize),
    pending_in: fn(usize, usize) -> bool,
}

static UNMAPS: std::sync::OnceLock<Unmaps> = std::sync::OnceLock::new();

/// The runtime tells how to finish the unmappings it handed to a worker (`xmem/later.rs`), and how to ask whether any lies in
/// some bytes. A change of mapping the title makes is done under the readers' lock, but the host's unmapping of a view taken
/// away may come after it, from a worker: until then the view is still there for the host, and a read in place that asked
/// whether a page was mapped (and was told yes) and holds the lock takes an access violation when the worker unmaps the
/// view under it (G52-1: the hash of a streamed texture in `Staging::refresh`, "reserved, never committed"). A reader
/// finishes those of its bytes before it looks (`reading`), or is refused (`reading_now_of`: it does not wait).
pub fn set_unmap_finisher(finish: fn(usize, usize), pending_in: fn(usize, usize) -> bool) {
    let _ = UNMAPS.set(Unmaps { finish, pending_in });
}

/// The unmappings handed to a worker that lie in the bytes of `range` are done. Called before the lock is taken (most of
/// the views are unmapped with nothing held) and after (no change of mapping can hand one more while the lock is held,
/// so what the second call leaves is nothing). A reader of no bytes in particular is not made to wait for all of them: the
/// one in the code, `put_beside`, writes through our own view of a page, which the unmapping of the title's view does not
/// take away.
fn finish_unmaps(range: Option<(usize, usize)>) {
    if let (Some(unmaps), Some((at, len))) = (UNMAPS.get(), range)
        && len != 0
    {
        (unmaps.finish)(at, len);
    }
}

/// Whether an unmapping handed to a worker lies in the bytes of `range`.
fn unmaps_pending(range: Option<(usize, usize)>) -> bool {
    match (UNMAPS.get(), range) {
        (Some(unmaps), Some((at, len))) if len != 0 => (unmaps.pending_in)(at, len),
        _ => false,
    }
}

fn reading(range: Option<(usize, usize)>, site: &'static std::panic::Location<'static>) -> Reading {
    // (Before the lock: the title's calls that want these bytes are not held off while the views are unmapped.)
    finish_unmaps(range);
    let asked = std::time::Instant::now();
    let striped = reads_striped();
    let held = if striped {
        let held = match range {
            Some((at, len)) => STRIPED.read(&stripes::Mask::of(at, len)),
            None => STRIPED.read_all(),
        };
        mapping_stats::striped_read(held.stripes());
        Reads::Striped(held)
    } else {
        Reads::One(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
    };
    let waited = asked.elapsed();
    mapping_stats::read_waited(waited);
    crate::lockstat::note(crate::lockstat::id::MAPPING_READ, (waited.as_micros() > 20).then_some(waited));
    finish_unmaps(range);
    holding_begins(striped);
    Reading { held, since: std::time::Instant::now(), site }
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
#[track_caller]
pub fn title_memory_reading_now() -> Option<Reading> {
    reading_now(None, std::panic::Location::caller(), false)
}

/// [`title_memory_reading_now`] of the bytes `[at, at + len)` alone ([`title_memory_reading_of`]).
#[track_caller]
pub fn title_memory_reading_now_of(at: usize, len: usize) -> Option<Reading> {
    reading_now(Some((at, len)), std::panic::Location::caller(), true)
}

/// [`title_memory_reading_now_of`] for a reader that keeps the record of the views still while it works and reads no byte
/// of the title's memory in place (it writes through our own whole view of the pages, as `put_beside` does, or reads
/// through the kernel): it is not refused for a view that the runtime handed to its worker to unmap. Not for a reader
/// that dereferences the title's address.
#[track_caller]
pub fn title_memory_reading_beside_now_of(at: usize, len: usize) -> Option<Reading> {
    reading_now(Some((at, len)), std::panic::Location::caller(), false)
}

fn reading_now(
    range: Option<(usize, usize)>,
    site: &'static std::panic::Location<'static>,
    in_place: bool,
) -> Option<Reading> {
    let striped = reads_striped();
    let held = |held| {
        // A read in place that does not wait is refused while a view of its bytes is handed to the worker (it has the
        // kernel's read to fall back on); the lock goes with `held`. No view can be handed while it is held.
        if in_place && unmaps_pending(range) {
            mapping_stats::refused();
            return None;
        }
        holding_begins(striped);
        Some(Reading { held, since: std::time::Instant::now(), site })
    };
    if striped {
        let got = match range {
            Some((at, len)) => STRIPED.try_read(&stripes::Mask::of(at, len)),
            None => STRIPED.try_read_all(),
        };
        return match got {
            Some(got) => {
                mapping_stats::striped_read(got.stripes());
                held(Reads::Striped(got))
            }
            None => {
                mapping_stats::refused();
                None
            }
        };
    }
    match MAPPING.try_read() {
        Ok(guard) => held(Reads::One(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => held(Reads::One(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => {
            mapping_stats::refused();
            None
        }
    }
}

/// What the lock of [`title_memory_remapping`] and [`title_memory_reading`]
/// cost, for the runtime's line about the title's memory calls: how long
/// those that change a mapping waited for the readers, how long they held it,
/// and who the readers were and for how long (by the place that took the
/// lock). Counted always: a few atomics a call.
pub mod mapping_stats {
    use std::panic::Location;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Duration;

    static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static HELD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static READ_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    /// Readers by the place that took the lock, in a table that is never locked (every read of title memory in place
    /// ends here, from every thread: a mutex was a lock of its own, taken some 7,000 times a second):
    /// the place (an address of a `Location`, 0: a slot not taken yet), how often, ns held, longest ns.
    static SITES: [[AtomicU64; 4]; SITE_SLOTS] = [const { [const { AtomicU64::new(0) }; 4] }; SITE_SLOTS];
    const SITE_SLOTS: usize = 128;
    /// Reads by the stripes' lock: reads, the stripes they held (0 for the one lock of reads of no range), changes,
    /// the stripes they held.
    static STRIPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    fn add(of: &[AtomicU64; 3], d: Duration) {
        let ns = d.as_nanos() as u64;
        of[0].fetch_add(1, Relaxed);
        of[1].fetch_add(ns, Relaxed);
        of[2].fetch_max(ns, Relaxed);
    }

    /// A change of mapping waited `d` for the readers.
    pub(super) fn waited(d: Duration) {
        add(&WAITS, d);
    }

    /// A change of mapping held the lock for `d`.
    pub(super) fn held(d: Duration) {
        add(&HELD, d);
    }

    /// A reader waited `d` for the lock (for a change of mapping).
    pub(super) fn read_waited(d: Duration) {
        add(&READ_WAITS, d);
    }

    /// A reader that would not wait was turned away.
    pub(super) fn refused() {
        REFUSED.fetch_add(1, Relaxed);
    }

    /// A reader of the stripes' lock held `stripes` of them.
    pub(super) fn striped_read(stripes: usize) {
        STRIPED[0].fetch_add(1, Relaxed);
        STRIPED[1].fetch_add(stripes as u64, Relaxed);
    }

    /// A change of mapping held `stripes` of them.
    pub(super) fn striped_change(stripes: usize) {
        STRIPED[2].fetch_add(1, Relaxed);
        STRIPED[3].fetch_add(stripes as u64, Relaxed);
    }

    /// A reader held the lock for `d`.
    pub(super) fn read(site: &'static Location<'static>, d: Duration) {
        let ns = d.as_nanos() as u64;
        let key = std::ptr::from_ref(site) as usize as u64;
        // The slot by the place's address, the next ones if it is another's (the places are a dozen).
        let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize % SITE_SLOTS;
        for _ in 0..SITE_SLOTS {
            let s = &SITES[slot];
            let mut held = s[0].load(Relaxed);
            if held == 0 {
                held = match s[0].compare_exchange(0, key, Relaxed, Relaxed) {
                    Ok(_) => key,
                    Err(now) => now,
                };
            }
            if held == key {
                s[1].fetch_add(1, Relaxed);
                s[2].fetch_add(ns, Relaxed);
                s[3].fetch_max(ns, Relaxed);
                return;
            }
            slot = (slot + 1) % SITE_SLOTS;
        }
    }

    /// Since the last asking.
    #[derive(Default, Debug)]
    pub struct Taken {
        /// Count, total ns and longest ns of: changes of mapping waiting for
        /// readers; their holds; readers waiting for a change; and the
        /// readers turned away.
        pub change_waits: [u64; 3],
        pub change_holds: [u64; 3],
        pub reader_waits: [u64; 3],
        pub refused: u64,
        /// By the stripes' lock: reads, the stripes they held, changes, the stripes they held.
        pub striped: [u64; 4],
        /// Readers by place: `file:line`, holds, ns, longest ns; the longest
        /// total first.
        pub readers: Vec<(String, u64, u64, u64)>,
    }

    pub fn take() -> Taken {
        let n = |of: &[AtomicU64; 3]| [of[0].swap(0, Relaxed), of[1].swap(0, Relaxed), of[2].swap(0, Relaxed)];
        let mut readers: Vec<(String, u64, u64, u64)> = SITES
            .iter()
            .filter_map(|s| {
                let at = s[0].load(Relaxed);
                let [n, ns, max] = [1, 2, 3].map(|i| s[i].swap(0, Relaxed));
                if at == 0 || n == 0 {
                    return None;
                }
                // SAFETY: the address of the `&'static Location` that `read` was given.
                let at = unsafe { &*(at as usize as *const Location<'static>) };
                let file = at.file().replace(std::path::MAIN_SEPARATOR, "/");
                Some((format!("{}:{}", file.rsplit('/').next().unwrap_or(&file), at.line()), n, ns, max))
            })
            .collect();
        readers.sort_by_key(|r| std::cmp::Reverse(r.2));
        Taken {
            change_waits: n(&WAITS),
            change_holds: n(&HELD),
            reader_waits: n(&READ_WAITS),
            refused: REFUSED.swap(0, Relaxed),
            striped: [0, 1, 2, 3].map(|i| STRIPED[i].swap(0, Relaxed)),
            readers,
        }
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds its stripe's lock, which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    let _told = told::begin(told::Kind::Remapped);
    // (Told of what was unmapped before, as well: nothing owed is left to
    // land over the new memory.)
    crate::land::owed::land_range_for(at, len, crate::pagetrap::Cause::Remap);
    told::mark(told::Step::Tickets);
    crate::texback::remapped(at, len);
    let mut changed = title_memory_changed(at, len);
    told::mark(told::Step::Open);
    open(&mut changed, at, at.saturating_add(len));
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    let _told = told::begin(told::Kind::Unmapping);
    // What shaders wrote there and is owed lands while it is the same memory.
    crate::land::owed::land_range_for(at, len, crate::pagetrap::Cause::Remap);
    told::mark(told::Step::Tickets);
    crate::texback::remapped(at, len);
    let g = title_memory_changed(at, len);
    told::mark(told::Step::Open);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        changing_add(first, last);
    }
    let blocks: Vec<usize> = g.protected.range(first..last).collect();
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        unpublish(block);
        PROTECTED.clear(block);
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    // (What the thread that asks ahead asked about there is the old memory's: with no length, all of it is let go.)
    preask::invalidate(at, len);
    // What is in place there (`crate::inplace`) goes first: it holds the pages, which cannot be freed or guarded
    // while it stands (the lists that hold it let go of it when they have run: `title_memory_unpin_wait`).
    if crate::inplace::any_pinned() {
        let len = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::inplace::title_memory_freeing(at, len);
    }
    // Pages noted as GPU-read-only in it are the title's no more (the whole allocation when `len` is 0).
    if crate::shadow::gpu_readonly_after(at) {
        let len = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::shadow::title_memory_gpu_writable(at, len);
    }
    // What shaders wrote there and is owed lands now, while it is the title's
    // memory: after the free it may be another allocation's.
    if crate::land::owed::active() || crate::pagetrap::on() {
        let len = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::land::owed::land_range_for(at, len, crate::pagetrap::Cause::Remap);
    }
    let first = at / BLOCK;
    let noted = [SETS.protected.range(first..).next(), SETS.absent.range(first..).next(), SETS.foreign.range(first..).next()];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let mut g = guards_to_open(first, end, false);
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            unpublish(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).collect();
    for block in foreign {
        g.foreign.remove(block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&mut g, at, end * BLOCK);
}

/// The title's `VirtualFree` of `[at, at + len)` (`len` 0: the whole allocation) failed: waits for what is in place
/// there to be let go of (two seconds at most), so that the call can be made again. `false`: nothing was held open
/// there, or still is.
pub fn title_memory_unpin_wait(at: usize, len: usize) -> bool {
    if !crate::inplace::any_pinned() {
        return false;
    }
    let len = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
    crate::inplace::unpin_wait(at, len)
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
fn title_memory_changed(at: usize, len: usize) -> Guards {
    let _kind = holds::Tag::new(holds::Kind::Remap);
    told::mark(told::Step::Asked);
    preask::invalidate(at, len);
    quiet_touched(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    told::mark(told::Step::Descriptor);
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    told::mark(told::Step::Views);
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    told::mark(told::Step::Freeing);
    crate::inplace::title_memory_freeing(at, len);
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    told::mark(told::Step::Guards);
    let g = guards_for(range.start, range.end, false);
    told::mark(told::Step::Sets);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            unpublish(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).collect();
    for block in foreign {
        g.foreign.remove(block);
    }
    let aliased: Vec<usize> = g.aliased.range(range).collect();
    for block in aliased {
        g.aliased.remove(block);
    }
    g
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        use faultstat::{Kind, Probe};
        crate::place::note_cpu();
        let _kind = holds::Tag::new(holds::Kind::Fault);
        let _own = crate::crit::own::scope(crate::crit::own::Cat::Fault);
        let _fault = crate::timeline::span("a fault looked at");
        // (What the trip costs, by kind, in a diagnostics build; and a thread in the handler may look for a busy
        // stripe for a while, `VICTORY_FAULT_SPIN`.)
        let mut probe = Probe::begin();
        let _in_handler = lean::Faulting::enter();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        // A page the shadow of the lazy landing trapped hard (`crate::pagetrap`, PAGE_NOACCESS): the first access of
        // any thread lands here, before anything else (the failing exit of our own copies would turn the page into
        // zeros). The handler makes it readable and the access goes on; a page that is not ours is passed on.
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && r.ExceptionInformation[0] != 8
            && crate::pagetrap::fault(
                r.ExceptionInformation[1],
                r.ExceptionAddress as usize,
                r.ExceptionInformation[0] == 1,
            )
        {
            probe.is(Kind::Owed);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // The first touch of a page the read probe armed (`crate::readprobe`):
        // noted, and the access goes on. Another guard page is not ours.
        if r.ExceptionCode == 0x8000_0001u32 as NTSTATUS && r.NumberParameters >= 2 {
            let write = r.ExceptionInformation[0] == 1;
            // (Last: a page of a unit that landed since the touch.)
            let ours = crate::land::owed::fault(r.ExceptionInformation[1])
                || crate::readprobe::fault(r.ExceptionInformation[1], r.ExceptionAddress as usize, write)
                || crate::readcensus::fault(r.ExceptionInformation[1], r.ExceptionAddress as usize, write)
                || crate::pagetrap::fault_guard(r.ExceptionInformation[1], r.ExceptionAddress as usize, write)
                || crate::land::owed::finished_lately(r.ExceptionInformation[1]);
            probe.is(if ours { Kind::Owed } else { Kind::Passed });
            probe.code(r.ExceptionCode as u32);
            return if ours { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
        }
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => {
                    probe.is(Kind::Own);
                    fail(exit)
                }
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    probe.is(Kind::Back);
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => {
                    probe.is(Kind::Passed);
                    probe.code(r.ExceptionCode as u32);
                    EXCEPTION_CONTINUE_SEARCH
                }
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        probe.at(block);
        // (Memory the runtime is changing may be there before it is what the title left in it: after the change.)
        if ours.is_none() && being_changed(block) {
            change_done();
        }
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            probe.is(Kind::Store);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        let frame = frame_now();
        // (`VICTORY_GUARD_PARK`: in the handler for this block, for the threads that come in behind this one; None: off.)
        let mut opening: Option<park::Opening> = None;
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                probe.is(Kind::Seen);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // (`VICTORY_FAULT_AROUND`: with it, the blocks the title writes beside this one, in runs, in the same
            // call; without it, this one.)
            // (`VICTORY_GUARD_PARK`: a thread that wrote a block another thread is already opening sleeps behind it, in place of
            // the queue of the stripe, and goes on without the stripe when the block is open.)
            let sleep_us = park::park_us();
            if sleep_us != 0 {
                let mine = opening.get_or_insert_with(|| park::Opening::enter(block));
                if mine.others() {
                    #[cfg(feature = "diagnostics")]
                    let slept = std::time::Instant::now();
                    if mine.park(std::time::Duration::from_micros(sleep_us), || !PROTECTED.any(block, block + 1)) && writable(at) {
                        #[cfg(feature = "diagnostics")]
                        probe.waited(slept.elapsed().as_nanos() as u64);
                        probe.is(Kind::Seen);
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                }
            }
            let (first, past) = lean::plan(block, frame);
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (`VICTORY_FAULT_WAIT`: with the stripe busy, a thread that wrote a block another thread is opening looks at
            // the block, not at the stripe, and goes on when it is open.)
            {
                let stripe = stripe_of(block, shards());
                if lean::wait_for_open(stripe, &STRIPE[stripe].0, || !PROTECTED.any(block, block + 1)) && writable(at) {
                    #[cfg(feature = "diagnostics")]
                    probe.waited(began.elapsed().as_nanos() as u64);
                    probe.is(Kind::Seen);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            let mut g = guards_to_open(first, past, false);
            #[cfg(feature = "diagnostics")]
            let waited = began.elapsed();
            let aliased_here = g.aliased.contains(block);
            #[cfg(feature = "diagnostics")]
            if aliased_here {
                // (For the census of the faults by what the block is shown beside.)
                if let Some(other) = crate::inplace::pages_of(block * BLOCK).into_iter().find(|at| at / BLOCK != block) {
                    probe.partner(other);
                }
            }
            let opened = open(&mut g, first * BLOCK, past * BLOCK);
            // (A thread that slept on the stripe for a block another thread opened meanwhile: the wait was real.)
            #[cfg(feature = "diagnostics")]
            if opened == 0 {
                probe.waited(waited.as_nanos() as u64);
            }
            if opened != 0 {
                // (The block is open: the threads that sleep behind this one go on now, with the stripe still held.)
                drop(opening.take());
                for opened_here in first..past {
                    opened_block(opened_here, Some(aliased_here && opened_here == block));
                }
                drop(g);
                let before = lean::faulted(block, frame);
                probe.is(Kind::Open);
                probe.opened(opened, opened.saturating_sub(1));
                probe.heat(block, frame, before);
                (first..past).filter(|&beside| beside != block).for_each(|beside| lean::kept(beside, frame));
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = (began.elapsed() - waited).as_nanos() as u64;
                    probe.waited(waited.as_nanos() as u64);
                    probe.held(held);
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            probe.is(Kind::Seen);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => {
                probe.is(Kind::Own);
                fail(exit)
            }
            None if came_back(at, true) => {
                probe.is(Kind::Back);
                EXCEPTION_CONTINUE_EXECUTION
            }
            None => {
                probe.is(Kind::Passed);
                probe.code(r.ExceptionCode as u32);
                EXCEPTION_CONTINUE_SEARCH
            }
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod private_tests;

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Journal {
            written: BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            standing: Vec::new(),
        };
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    /// Runs `body` on the blocks from `base`, again on others if it fails. A stamp is kept in a slot of the block's
    /// number modulo [`STAMPS`], which every stamp of every test in the process shares (blocks of the views other
    /// tests map, 16 GiB apart, fall in the same slots), so a stamp of another test's in a slot of `body`'s blocks
    /// after its `tick()` makes a check that nothing touched them since false, as it should be (a slot that is
    /// shared only makes notes void sooner). Such a stamp is rare and does not come twice into the same slots, so
    /// the last of the tries is the one that counts: a check that really fails fails in all of them. (The two tests
    /// here start in slots far apart: each other's stamps are not the ones that come.)
    fn on_blocks_not_shared(base: usize, body: impl Fn(usize)) {
        const TRIES: usize = 8;
        for attempt in 0..TRIES - 1 {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(base + attempt * 0x10))).is_ok() {
                return;
            }
        }
        body(base + (TRIES - 1) * 0x10);
    }

    #[test]
    fn what_opens_or_notes_a_block_voids_what_was_known_of_it() {
        // Blocks no memory has: only their bits and stamps.
        on_blocks_not_shared(0x6000_0000usize, what_opens_or_notes_a_block_voids_what_was_known_of_it_at);
    }

    fn what_opens_or_notes_a_block_voids_what_was_known_of_it_at(first: usize) {
        let (start, end) = (first * BLOCK, (first + 4) * BLOCK);
        for block in first..first + 4 {
            PUBLISHED.set(block);
        }
        let before = tick();
        assert!(untouched_since(start, end, before));
        // A write opens a block: the bit goes, and the stamp stays when an asking
        // sets the bit again.
        unpublish(first + 2);
        assert!(!untouched_since(start, end, before));
        PUBLISHED.set(first + 2);
        assert!(!untouched_since(start, end, before));
        // Beside it nothing happened; of a later look the block is as it is.
        assert!(untouched_since(start, start + 2 * BLOCK, before));
        let after = tick();
        assert!(untouched_since(start, end, after));
        // An asking that notes a page written stamps it, with the bit set.
        let mut j = Journal {
            written: BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            standing: Vec::new(),
        };
        j.note(first + 1, WHOLE, 5);
        assert!(!untouched_since(start, end, after));
        assert!(untouched_since(start + 2 * BLOCK, end, after));
        // Memory whose bits are not set is not known, whatever the stamps.
        assert!(!untouched_since(end, end + BLOCK, tick()));
    }

    #[test]
    fn announced_writes_void_what_is_known_of_marked_blocks_and_landings_do_not() {
        on_blocks_not_shared(0x6100_2000usize, announced_writes_void_what_is_known_of_marked_blocks_at);
    }

    fn announced_writes_void_what_is_known_of_marked_blocks_at(first: usize) {
        let (start, end) = (first * BLOCK + 100, (first + 4) * BLOCK - 100);
        // Not marked: nothing is known of it.
        let before = tick();
        assert!(!quiet_since(start, end, before));
        quiet_mark(start, end);
        assert!(quiet_since(start, end, before));
        // A write beside the buffer, in no marked block, changes nothing.
        quiet_touched((first + 8) * BLOCK, 64);
        assert!(quiet_since(start, end, before));
        // One inside a block of it, by whoever tells of it, voids the note.
        quiet_touched((first + 2) * BLOCK + 5, 8);
        assert!(!quiet_since(start, end, before));
        assert!(quiet_since(start, (first + 2) * BLOCK, before));
        let after = tick();
        assert!(quiet_since(start, end, after));
        // What shaders landed is the copy's own bytes put into title
        // memory: it does not tell.
        open_for_writing((first + 1) * BLOCK, 64);
        assert!(quiet_since(start, end, after));
        writing((first + 3) * BLOCK, 64);
        assert!(!quiet_since(start, end, after));
    }
}

#[cfg(test)]
mod tests {
    // Tests run in parallel in one process, and address space freed by one is
    // mapped by another at once. A change of mapping notes the range it
    // unmaps until it is over (`Guards::changing`), whatever lies there by
    // then: a view of another test mapped meanwhile is left alone by the
    // guard and not made read-only (`kernel_reads_into_guarded_blocks_after_
    // opening` failed so). The runtime maps under the same lock
    // (`title_memory_remapping`), so the tests that map do too.
    use super::*;

    /// `VICTORY_ASK_EARLY` in the phases of `VICTORY_AB`: none while unset, the named pace while on.
    #[test]
    fn the_early_asking_goes_by_the_text_of_the_variable() {
        let ms = |text| early_every(text).map(|d| d.as_micros());
        assert_eq!([None, Some("0"), Some("2"), Some(" 0.5 "), Some("x")].map(ms), [None, None, Some(2000), Some(500), Some(2000)]);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let _map = title_memory_remapping();
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let _map = title_memory_remapping();
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let _map = title_memory_remapping();
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let _map = title_memory_remapping();
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = journal().written.get(&(p / PAGE + 1)).copied();
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Askings of submissions that stand side by side answer each for its
    /// own ranges, ending one leaves the other, and a replaced one is gone.
    #[test]
    fn askings_that_stand_side_by_side_end_alone() {
        let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 12 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let at = |n: usize| p + n * PAGE;
        let a = [(at(0), at(2)), (at(2), at(3))];
        let b = [(at(4), at(5)), (at(5), at(6))];
        let c = [(at(8), at(9)), (at(9), at(10))];
        let first = ask_standing(&a, None);
        let second = ask_standing(&b, None);
        assert!(asked(at(0), at(3)).is_some() && asked(at(4), at(6)).is_some());
        // Not asked about, and not between the two.
        assert!(asked(at(7), at(8)).is_none() && asked(at(3), at(5)).is_none());
        end_standing(first);
        assert!(asked(at(0), at(3)).is_none(), "the first ended");
        assert!(asked(at(4), at(6)).is_some(), "the second stands");
        // A submission that asks again takes the place of its own asking only.
        let third = ask_standing(&c, None);
        let again = ask_standing(&[(at(10), at(11)), (at(11), at(12))], Some(third));
        assert!(asked(at(8), at(10)).is_none(), "the replaced one is gone");
        assert!(asked(at(10), at(12)).is_some() && asked(at(4), at(6)).is_some());
        end_standing(second);
        end_standing(again);
        assert!(asked(at(4), at(6)).is_none() && asked(at(10), at(12)).is_none());
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A page the title writes after one asking and before the next is found
    /// by the next, with a number higher than the first's, whichever of the
    /// two stands: an older asking's refresh copies it again, never skips it.
    #[test]
    fn a_later_asking_finds_what_is_written_after_an_earlier_one_that_stands() {
        let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let at = |n: usize| p + n * PAGE;
        let first = ask_standing(&[(at(0), at(2)), (at(2), at(4))], None);
        let (first_number, _) = asked(at(0), at(4)).expect("stands");
        // SAFETY: committed pages of ours.
        unsafe { (at(1) as *mut u8).write_volatile(7) };
        let second = ask_standing(&[(at(4), at(6)), (at(6), at(8))], None);
        // The second asking covers other ranges: the page of the first is
        // not in what it found, and is found by the first's own next asking.
        let again = ask_standing(&[(at(0), at(2)), (at(2), at(4))], Some(first));
        let (now, pages) = asked(at(0), at(4)).expect("stands");
        let found = pages.iter().find(|&&(page, _)| page == at(1) / PAGE).map(|&(_, number)| number);
        assert!(now > first_number, "numbers only grow: {now} after {first_number}");
        assert!(found.is_some_and(|found| found > first_number), "{found:?} after {first_number}");
        end_standing(second);
        end_standing(again);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Our own writes into title memory are told while only a standing
    /// asking stands, and not otherwise.
    #[test]
    fn our_writes_are_noted_while_an_asking_stands() {
        let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let page = (p + PAGE) / PAGE;
        let standing = ask_standing(&[(p, p + 2 * PAGE), (p + 2 * PAGE, p + 3 * PAGE)], None);
        let before = journal().written.get(&page).copied();
        wrote(p + PAGE, 8);
        let after = journal().written.get(&page).copied();
        assert!(after > before, "{after:?} is not after {before:?}");
        end_standing(standing);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let _map = title_memory_remapping();
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let _map = title_memory_remapping();
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let _map = title_memory_remapping();
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let _map = title_memory_remapping();
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let _map = title_memory_remapping();
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// The switches of [`lean`] for the thread of a test, off again when it ends (a test that fails leaves
    /// nothing behind).
    struct LeanFor;

    impl LeanFor {
        fn set(around: usize, spin_us: u64, batch: bool) -> LeanFor {
            lean::LEAN_IN_TEST.set(lean::Lean { around, spin_us, batch, handoff_us: 0 });
            LeanFor
        }
    }

    impl Drop for LeanFor {
        fn drop(&mut self) {
            lean::LEAN_IN_TEST.set(lean::Lean::OFF);
        }
    }

    /// The frame the faults of this thread go by is `frame` until this is dropped ([`frame_now`]). A test of what a fault
    /// opens by the heat of the blocks takes a frame of its own, far from the frames the other tests run in (the
    /// counter is the whole process's, and three tests advance it; the heat of a block is kept for all of memory and
    /// the address of a view that was unmapped is the one the next map takes): the heat that others left in the
    /// blocks it uses is long cold in that frame, and nothing they do to the counter changes its age.
    struct FrameFor;

    impl FrameFor {
        fn set(frame: u64) -> FrameFor {
            FRAME_IN_TEST.set(Some(frame));
            FrameFor
        }
    }

    impl Drop for FrameFor {
        fn drop(&mut self) {
            FRAME_IN_TEST.set(None);
        }
    }

    /// This thread owns the memory of `spans` (address, bytes) until it is dropped: no fault of it opens a block
    /// beside its own in any other ([`lean::OWN_IN_TEST`]).
    pub(super) struct OwnFor;

    impl OwnFor {
        pub(super) fn set(spans: &[(usize, usize)]) -> OwnFor {
            lean::OWN_IN_TEST.with(|own| {
                *own.borrow_mut() = spans.iter().map(|&(at, len)| (at / BLOCK, (at + len).div_ceil(BLOCK))).collect();
            });
            OwnFor
        }
    }

    impl Drop for OwnFor {
        fn drop(&mut self) {
            lean::OWN_IN_TEST.with(|own| own.borrow_mut().clear());
        }
    }

    /// The frames of the two tests that open hot blocks beside a fault ([`FrameFor`]): far from the frames of the title's
    /// counter in a test run (a few) and from each other, and in the 24 bits the heat keeps.
    const FRAME_OF_THE_HOT_TEST: u64 = 0x40_0000;
    const FRAME_OF_THE_OWN_TEST: u64 = 0x80_0000;

    /// The pages, of those written, that a check was not told of.
    fn missed(told: &[usize], wrote: &[usize]) -> Vec<usize> {
        wrote.iter().copied().filter(|page| !told.contains(page)).collect()
    }

    /// With `VICTORY_FAULT_AROUND` a fault opens the hot blocks beside the one it is on, in the one trip: what
    /// the title writes in them next does not fault, and the next check tells of every one of them (and of no
    /// block it left alone). The kernel's write into a range opens it in one call too.
    #[test]
    fn a_fault_opens_the_hot_blocks_beside_it_and_no_write_is_missed() {
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
        const BLOCKS: usize = 16;
        let _lean = LeanFor::set(4, 0, false);
        let _frame = FrameFor::set(FRAME_OF_THE_HOT_TEST);
        let (section, guarded, other) = two_views(BLOCKS * BLOCK);
        let _own = OwnFor::set(&[(guarded, BLOCKS * BLOCK), (other, BLOCKS * BLOCK)]);
        let page = |block: usize| guarded / PAGE + block;
        let end = guarded + BLOCKS * BLOCK;
        // What an earlier test left in the heat of these addresses (it unmapped a view the system gave this one again,
        // and wrote the blocks beside the ones this test makes hot, in a frame the counter was in then): not hot in
        // this test's frame, so that a fault does not open it.
        for block in [2, 3, 8, 10, 11] {
            lean::faulted(guarded / BLOCK + block, crate::frame::current());
        }
        assert_eq!(guard(guarded, end), Some((0..BLOCKS).map(page).collect()));
        assert_eq!(guard(guarded, end), Some(Vec::new()), "nothing written yet");
        // Blocks 4 to 7 and 9 were opened by faults in the last frame.
        let frame = frame_now();
        for block in [4, 5, 6, 7, 9] {
            lean::faulted(guarded / BLOCK + block, frame);
        }
        let open_in = |view: usize| (0..BLOCKS).filter(|&b| writable(view + b * BLOCK)).collect::<Vec<_>>();
        assert!(open_in(guarded).is_empty());
        // One write is one fault, and opens the run it is in: not 9, which has no hot block beside it, and
        // not the others.
        // SAFETY: a view of ours, read-write once the handler has opened it.
        unsafe { ((guarded + 5 * BLOCK + 8) as *mut u64).write_volatile(1) };
        assert_eq!(open_in(guarded), [4, 5, 6, 7]);
        // SAFETY: as above; the block is open, so that no fault comes.
        unsafe { ((guarded + 6 * BLOCK + 16) as *mut u64).write_volatile(2) };
        // Every block opened is told as written, the two that were and the two that were not.
        let wrote = [page(5), page(6)];
        let told = guard(guarded, end).expect("a view");
        assert_eq!(missed(&told, &wrote), Vec::<usize>::new());
        assert_eq!(told, (4..8).map(page).collect::<Vec<_>>());
        assert!(open_in(guarded).is_empty(), "guarded again");
        assert_eq!(guard(guarded, end), Some(Vec::new()));
        // A write through the other view of the page opens that view's block and is told at the guarded one.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + 12 * BLOCK + 8) as *mut u64).write_volatile(3) };
        assert_eq!(guard(guarded, end), Some(vec![page(12)]));
        // The kernel's write into three blocks opens them in one go.
        writing(guarded + 10 * BLOCK, 3 * BLOCK);
        assert_eq!(open_in(guarded), [10, 11, 12]);
        assert_eq!(guard(guarded, end), Some((10..13).map(page).collect()));
        // The check can fail: a block made writable behind the guards' back and written is not told of.
        let mut old = 0;
        // SAFETY: a block of our view.
        unsafe { VirtualProtect((guarded + 14 * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        // SAFETY: as above.
        unsafe { ((guarded + 14 * BLOCK + 8) as *mut u64).write_volatile(4) };
        let told = guard(guarded, end).expect("a view");
        assert_eq!(missed(&told, &[page(14)]), [page(14)], "a write nobody was told of is found missing");
        drop_views(section, &[guarded, other], BLOCKS * BLOCK);
    }

    /// A fault opens beside its block only blocks of memory its thread owns, in a test (what lies next to a view
    /// is another test's, with its own locks): hot and read-only as they are, the blocks past the owned ones stay
    /// as they are, and the ones within are opened.
    #[test]
    fn a_fault_opens_no_hot_block_past_the_memory_its_thread_owns() {
        const BLOCKS: usize = 8;
        let _lean = LeanFor::set(8, 0, false);
        let _frame = FrameFor::set(FRAME_OF_THE_OWN_TEST);
        let (section, guarded, other) = two_views(BLOCKS * BLOCK);
        let end = guarded + BLOCKS * BLOCK;
        // Blocks 0 to 3 are this test's; 4 to 7 are "another test's", lying next to them.
        let _own = OwnFor::set(&[(guarded, 4 * BLOCK), (other, BLOCKS * BLOCK)]);
        assert_eq!(guard(guarded, end).map(|pages| pages.len()), Some(BLOCKS));
        let frame = frame_now();
        for block in 0..BLOCKS {
            lean::faulted(guarded / BLOCK + block, frame);
        }
        let open_in = |view: usize| (0..BLOCKS).filter(|&b| writable(view + b * BLOCK)).collect::<Vec<_>>();
        assert!(open_in(guarded).is_empty());
        // SAFETY: a view of ours, read-write once the handler has opened it.
        unsafe { ((guarded + 2 * BLOCK + 8) as *mut u64).write_volatile(1) };
        assert_eq!(open_in(guarded), [0, 1, 2, 3], "its own hot blocks, and none of those past them");
        // SAFETY: as above; a fault in the foreign part opens that block alone.
        unsafe { ((guarded + 5 * BLOCK + 8) as *mut u64).write_volatile(3) };
        assert_eq!(open_in(guarded), [0, 1, 2, 3, 5], "a block in the foreign part opens alone");
        drop_views(section, &[guarded, other], BLOCKS * BLOCK);
    }

    /// The other views of a run of blocks made read-only in one call are as they are made one by one: the same
    /// protection, the same blocks told as written after the same writes.
    #[test]
    fn views_guarded_in_runs_are_guarded_as_they_are_one_by_one() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        const BLOCKS: usize = 6;
        let run = |batch: bool| {
            let _lean = LeanFor::set(0, 0, batch);
            let (section, guarded, other) = two_views(BLOCKS * BLOCK);
            let end = guarded + BLOCKS * BLOCK;
            let relative = |told: Option<Vec<usize>>| {
                told.expect("a view").into_iter().map(|page| page - guarded / PAGE).collect::<Vec<_>>()
            };
            let first = relative(guard(guarded, end));
            let after_first: Vec<u32> = (0..BLOCKS).map(|b| protection(other + b * BLOCK)).collect();
            assert!(after_first.iter().all(|&p| p == PAGE_READONLY), "{after_first:?}");
            // SAFETY: the second view, read-write once the handler has opened it.
            unsafe { ((other + 2 * BLOCK + 8) as *mut u64).write_volatile(1) };
            // SAFETY: the guarded view, as above.
            unsafe { ((guarded + 4 * BLOCK + 8) as *mut u64).write_volatile(1) };
            let second = relative(guard(guarded, end));
            let after_second: Vec<u32> = (0..BLOCKS).map(|b| protection(other + b * BLOCK)).collect();
            drop_views(section, &[guarded, other], BLOCKS * BLOCK);
            (first, second, after_second)
        };
        let (one_by_one, in_runs) = (run(false), run(true));
        assert_eq!(one_by_one.0, (0..BLOCKS).collect::<Vec<_>>());
        assert_eq!(one_by_one.1, [2, 4]);
        assert_eq!(in_runs, one_by_one);
    }

    /// A pagefile section of `bytes` mapped twice, 8 MiB apart, so that the
    /// two views lie in stripes of their own (some number of stripes tells
    /// them apart): the section handle, the two addresses.
    fn views_apart(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_NOACCESS,
            UnmapViewOfFile,
        };
        const APART: usize = 8 << 20;
        // SAFETY: a fresh pagefile section; the views are put where nothing
        // is mapped (nothing stays reserved), or the try is let go of.
        unsafe {
            let _map = title_memory_remapping();
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            for _ in 0..50 {
                let base = VirtualAlloc(std::ptr::null(), 2 * APART, MEM_RESERVE, PAGE_NOACCESS) as usize;
                assert_ne!(base, 0);
                VirtualFree(base as *mut _, 0, MEM_RELEASE);
                let one = MapViewOfFileEx(section, FILE_MAP_WRITE, 0, 0, bytes, base as *const _).Value as usize;
                let two = MapViewOfFileEx(section, FILE_MAP_WRITE, 0, 0, bytes, (base + APART) as *const _).Value as usize;
                if one != 0 && two != 0 {
                    crate::inplace::title_memory_view(one, bytes, section as usize, 0);
                    crate::inplace::title_memory_view(two, bytes, section as usize, 0);
                    return (section as usize, one, two);
                }
                for view in [one, two].into_iter().filter(|&view| view != 0) {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
                }
            }
            panic!("no two free places 8 MiB apart");
        }
    }

    /// Two views of the same pages in stripes of their own: a write through
    /// one opens it and takes the clean bit of the other, and the other's
    /// next check reports the pages written, with the stripes of both held.
    #[test]
    fn views_in_other_stripes_are_opened_and_noted_together() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = views_apart(SIZE);
        let n = (2..=STRIPES)
            .find(|&n| (0..2).all(|k| stripe_of(guarded / BLOCK + k, n) != stripe_of(other / BLOCK + k, n)))
            .expect("some number of stripes tells the views apart");
        SHARDS_IN_TEST.set(Some(n));
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        assert!(SETS.protected.contains(other / BLOCK) && SETS.clean.contains(guarded / BLOCK + 1));
        // The fault of this thread opens the other view's block, and the
        // guarded view's is no more clean, though it lies in another stripe.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert!(!SETS.protected.contains(other / BLOCK + 1) && !SETS.clean.contains(guarded / BLOCK + 1));
        assert!(SETS.clean.contains(guarded / BLOCK), "the other block is as it was");
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Told by the runtime at one view, as `writing` is.
        writing(other, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// LOCK1 (`VICTORY_GUARD_PEEK`): with the one lock, an asking about a range that is clean does not wait for the lock a
    /// thread holds, and says what the asking that takes the lock says: nothing written; and one about a range with a write
    /// in it finds the write.
    #[test]
    fn a_peek_without_the_lock_does_not_wait_for_it_and_answers_the_same() {
        use super::lean::{EXTRA_IN_TEST, Extra};
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = views_apart(SIZE);
        SHARDS_IN_TEST.set(Some(0));
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        // The one lock held by this thread; another asks about the range, which is clean now.
        let held = guards_for(guarded / BLOCK, guarded / BLOCK + 1, false);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                SHARDS_IN_TEST.set(Some(0));
                EXTRA_IN_TEST.set(Extra { peek: true, ..Extra::OFF });
                tx.send(guard(guarded, guarded + SIZE)).unwrap();
            });
            let got = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("the look waited for a lock that a clean range does not need");
            assert_eq!(got, Some(Vec::new()), "nothing was written: nothing is told");
            drop(held);
        });
        // A write through the view: its fault opens the block, and the look without the lock tells it, once.
        EXTRA_IN_TEST.set(Extra { peek: true, ..Extra::OFF });
        // SAFETY: the guarded view, read-write once the handler has opened the block.
        unsafe { ((guarded + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        EXTRA_IN_TEST.set(Extra::OFF);
        drop_views(section, &[guarded, other], SIZE);
    }

    /// The one lock and the stripes are told apart by what they hold.
    #[test]
    fn what_a_set_of_guards_holds_is_what_it_covers() {
        let (a, b) = (5 * UNIT, 5 * UNIT + 3 * 4000);
        for n in [0usize, 1, 2, 7, 64] {
            SHARDS_IN_TEST.set(Some(n));
            let g = guards_for(a, a + 1, false);
            assert!(g.covers(a) && g.covers_range(a, a + UNIT), "n {n}: the unit of the block");
            assert_eq!(g.covers(b), stripe_of(a, n) == stripe_of(b, n), "n {n}");
            drop(g);
            let all = guards();
            assert!(all.covers(a) && all.covers(b) && all.covers_range(0, usize::MAX / 2), "n {n}");
        }
    }

    /// The stripes of a range are those of its blocks, no more than all of
    /// them, and a block is always in one stripe.
    #[test]
    fn the_stripes_of_a_range_hold_each_of_its_blocks() {
        let mut seed = 5u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for n in [0usize, 1, 2, 3, 7, 64] {
            for _ in 0..2000 {
                let first = [0, 63, 64, 1000, 1 << 20, 3 * UNIT * 17][next(6)] + next(300);
                let len = [0, 1, 2, 64, 65, 300, 5000][next(7)];
                let mask = mask_of(first, first + len, n);
                assert_eq!(mask & !all_stripes(n), 0, "n {n}");
                assert_eq!(mask == 0, len == 0, "n {n}");
                for block in first..first + len.min(700) {
                    assert!(mask >> stripe_of(block, n) & 1 != 0, "n {n}, block {block} of {first}+{len}");
                }
            }
        }
        // (Blocks that follow each other do not all share a lock.)
        let used: std::collections::BTreeSet<usize> = (0..4096).map(|unit| stripe_of(unit * UNIT, 64)).collect();
        assert!(used.len() > 60, "{} stripes used", used.len());
        assert_eq!(stripe_of(7 * UNIT, 64), stripe_of(7 * UNIT + UNIT - 1, 64), "a unit has one");
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A fault opens `block` in `frame`, with or without another view, as `opened_block` notes it for a pin of `pin` frames.
    fn fault_in(block: usize, frame: u64, pin: u32, aliased: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let slot = block % OPENED_SLOTS;
        PIN[slot].store(if aliased { PIN[slot].load(Relaxed) | PIN_ALIASED } else { PIN[slot].load(Relaxed) & !PIN_ALIASED }, Relaxed);
        HOTRUN[slot].store(hot_after_pinned(HOTRUN[slot].load(Relaxed), frame, pin), Relaxed);
    }

    #[test]
    fn a_pin_leaves_a_hot_block_with_another_view_open_for_its_frames_and_bans_one_asked_about_too_often() {
        use super::lean::{EXTRA_IN_TEST, Extra};
        let on = Extra { pin_frames: 5, pin_streak: 3, pin_notes: 3, ..Extra::OFF };
        EXTRA_IN_TEST.set(on);
        // (Blocks no memory has, in slots no other test uses.)
        let (a, b, c, d) = (0x7200_0011usize, 0x7200_0022usize, 0x7200_0033usize, 0x7200_0044usize);
        // Never written by a fault: no.
        assert!(!pinned(a, 100, 5));
        // Opened by a fault in frames 98, 99, 100: hot, so it is left open for its frames and no longer; asked about
        // three times in a frame, the fourth bans it.
        for f in 98..=100 {
            fault_in(a, f, 5, true);
        }
        assert!(pinned(a, 100, 5) && pinned(a, 100, 5) && pinned(a, 100, 5));
        assert!(!pinned(a, 100, 5), "the fourth asking of the frame");
        assert!(!pinned(a, 101, 5), "banned");
        assert!(!pinned(a, 129, 5), "banned for 30 frames");
        // The ban over, the block is not hot any more (no fault in 30 frames).
        assert!(!pinned(a, 130, 5));
        // A new frame counts anew: three askings each frame are all right.
        for f in 98..=100 {
            fault_in(b, f, 5, true);
        }
        for frame in 100..=105 {
            assert!(pinned(b, frame, 5) && pinned(b, frame, 5) && pinned(b, frame, 5), "frame {frame}");
        }
        assert!(!pinned(b, 106, 5), "past its five frames");
        // A fault at the end of the time keeps the streak: pinned again at once.
        fault_in(b, 107, 5, true);
        assert!(pinned(b, 107, 5));
        // ... and one that comes later than that (a block the title stopped writing) does not.
        fault_in(b, 130, 5, true);
        assert!(!pinned(b, 130, 5));
        // A block whose page has no other view is no business of this, but for `VICTORY_GUARD_PIN_ALL`.
        for f in 98..=100 {
            fault_in(c, f, 5, false);
        }
        assert!(!pinned(c, 100, 5));
        EXTRA_IN_TEST.set(Extra { pin_all: true, ..on });
        assert!(pinned(c, 100, 5));
        // Not hot (two frames only): no.
        EXTRA_IN_TEST.set(on);
        fault_in(d, 99, 5, true);
        fault_in(d, 100, 5, true);
        assert!(!pinned(d, 100, 5));
        // A pin of 0 frames is off: `rests` does not even look.
        EXTRA_IN_TEST.set(Extra::OFF);
        assert!(!rests(a, std::time::Duration::ZERO));
        EXTRA_IN_TEST.set(Extra::OFF);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block is hot when a fault opened it in each of the last three frames, the last one this frame or the one before;
    /// a gap, or a frame counter that wraps, starts over (`VICTORY_GUARD_HOT`).
    #[test]
    fn a_block_that_faulted_in_three_frames_in_a_row_is_hot_for_a_frame_or_two() {
        let mut entry = 0u32;
        assert!(!hot_in(entry, 10));
        for (frame, hot_now) in [(10u64, false), (11, false), (12, true)] {
            entry = hot_after(entry, frame);
            assert_eq!(hot_in(entry, frame), hot_now, "frame {frame}");
        }
        // Faulting again in the same frame does not count twice; a frame later it is the fourth.
        assert_eq!(hot_after(entry, 12) & 0xFF, 3);
        assert_eq!(hot_after(entry, 13) & 0xFF, 4);
        // Still hot a frame after its last fault, not two.
        assert!(hot_in(entry, 13) && !hot_in(entry, 14));
        // A gap starts the streak again.
        let after_gap = hot_after(entry, 20);
        assert_eq!(after_gap & 0xFF, 1);
        assert!(!hot_in(after_gap, 20));
        // The counter wraps in 24 bits: the streak goes on across the wrap.
        let top = u64::from(HOT_FRAME_MASK) - 1;
        let mut e = 0;
        for f in [top, top + 1, top + 2] {
            e = hot_after(e, f);
        }
        assert!(hot_in(e, top + 2));
    }

    /// With the switch on, a hot block rests for the long time and an ordinary one for the short; with it off nothing is new.
    #[test]
    fn a_hot_block_rests_longer_and_the_others_as_before() {
        let (hot_block, plain_block) = (0x7_1000usize, 0x7_2000usize);
        for frame in 100..103 {
            HOTRUN[hot_block % OPENED_SLOTS].store(hot_after(HOTRUN[hot_block % OPENED_SLOTS].load(std::sync::atomic::Ordering::Relaxed), frame), std::sync::atomic::Ordering::Relaxed);
        }
        // Both were opened a moment ago; the clock says so for both.
        for b in [hot_block, plain_block] {
            OPENED[b % OPENED_SLOTS].store(clock_ns(), std::sync::atomic::Ordering::Relaxed);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        let short = std::time::Duration::from_millis(1);
        HOT_IN_TEST.set(std::time::Duration::ZERO);
        assert!(!rests(hot_block, short) && !rests(plain_block, short), "short time over, switch off");
        HOT_IN_TEST.set(std::time::Duration::from_secs(3600));
        // (The frame the test sees is the frame counter's: the entry says frames 100-102, so only when it is that near is it hot.)
        let entry = HOTRUN[hot_block % OPENED_SLOTS].load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(rests(hot_block, short), hot_in(entry, crate::frame::current()));
        assert!(!rests(plain_block, short));
        HOT_IN_TEST.set(std::time::Duration::ZERO);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        use std::collections::BTreeSet;
        let (set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        // The frame counter is the process's: other tests advance it, and the notes of where shaders' writes landed are
        // kept by address, which an earlier test's views may have had. So the window is "since this test began", and a
        // page that was noted in it before the landing is not counted as proof that it was not landed on.
        let began = crate::frame::current();
        let since = || crate::frame::current() - began;
        let (section, one, two) = two_views(BLOCK);
        let stale = landed_lately(two + 4 * 4096, 16, since());
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, since()));
        assert!(stale || !landed_lately(two + 4 * 4096, 16, since()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// What the lock costs is counted: who read, for how long, and how long
    /// a change waited for them (the only test that takes the counts).
    #[test]
    fn reads_and_changes_are_counted_by_where_they_were_taken() {
        use super::mapping_stats;
        let line = line!() + 1;
        let reading = title_memory_reading();
        let (go, wait) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let change = {
            let (go, wait) = (go.clone(), wait.clone());
            std::thread::spawn(move || {
                go.store(true, Ordering::SeqCst);
                let _changing = title_memory_remapping();
                wait.store(true, Ordering::SeqCst);
            })
        };
        while !go.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(60));
        drop(reading);
        change.join().unwrap();
        assert!(wait.load(Ordering::SeqCst));
        let taken = mapping_stats::take();
        let site = format!("watch.rs:{line}");
        let ours = taken.readers.iter().find(|r| r.0 == site).unwrap_or_else(|| panic!("{site} in {:?}", taken.readers));
        assert!(ours.1 >= 1 && ours.2 >= 50_000_000 && ours.3 >= 50_000_000, "{ours:?}");
        assert!(taken.change_waits[0] >= 1 && taken.change_waits[1] >= 10_000_000, "{taken:?}");
        assert!(taken.change_holds[0] >= 1, "{taken:?}");
        // Taken: counted from nothing again.
        assert!(mapping_stats::take().readers.iter().all(|r| r.0 != site));
    }

    /// `VICTORY_MAPPING_STRIPES` flipped by the A/B while reads are under way (the thread's `LIVE_IN_TEST` stands for the
    /// phase): a change holds both locks, so it waits for a read of either kind that began before the flip, and not for a
    /// read of the stripes of other bytes; a read inside another takes the outer one's kind whatever the phase says now.
    #[test]
    fn a_change_waits_for_a_read_of_either_kind_while_the_switch_flips() {
        use super::{LIVE_IN_TEST, stripes::Mask, title_memory_reading_of, title_memory_remapping_of};
        const AT: usize = 0x7000_0000_0000;
        const MB: usize = 1 << 20;
        for phase in [1u8, 2] {
            LIVE_IN_TEST.set(phase);
            let reading = title_memory_reading_of(AT, 4 * MB);
            assert_eq!(reading.in_stripes(), phase == 2);
            // The phase flips; a read inside takes the kind of the outer one.
            LIVE_IN_TEST.set(3 - phase);
            let inner = title_memory_reading_of(AT + 8 * MB, MB);
            assert_eq!(inner.in_stripes(), phase == 2, "the inner read follows the outer one");
            drop(inner);
            let done = Arc::new(AtomicBool::new(false));
            let change = |at: usize, len: usize, flag: Arc<AtomicBool>| {
                std::thread::spawn(move || {
                    // Whichever phase this thread is in, a change holds both.
                    LIVE_IN_TEST.set(1 + (at as u8 & 1));
                    let _changing = title_memory_remapping_of(&[(at, len)]);
                    flag.store(true, Ordering::SeqCst);
                })
            };
            let waiting = change(AT + MB, MB, done.clone());
            std::thread::sleep(Duration::from_millis(200));
            assert!(!done.load(Ordering::SeqCst), "a change went past a read of its bytes (phase {phase})");
            // A read of bytes of other stripes goes in while the change waits (in the phase of the stripes; in the one
            // lock's, every read waits behind a change that waits).
            let far = AT + 1024 * MB;
            if phase == 2 && !Mask::of(far, MB).intersects(&Mask::of(AT + MB, MB)) {
                std::thread::spawn(move || {
                    LIVE_IN_TEST.set(2);
                    let _other = title_memory_reading_of(far, MB);
                })
                .join()
                .unwrap();
            }
            drop(reading);
            waiting.join().unwrap();
            assert!(done.load(Ordering::SeqCst));
        }
        LIVE_IN_TEST.set(0);
    }

    /// Reads that name their bytes and changes that name theirs, over a few hundred megabytes of addresses (the
    /// locks are numbers: no memory behind them), the readers some of them in places that take the lock only if it is
    /// free: no read is ever under way while a change of bytes it shares is, whichever of the two came first, and the
    /// change of everything (`title_memory_remapping`) and the reads of no range keep out all the others.
    #[test]
    fn reads_and_changes_by_bytes_never_meet() {
        use super::{
            title_memory_reading, title_memory_reading_now, title_memory_reading_now_of, title_memory_reading_of,
            title_memory_remapping_of,
        };
        use std::sync::Mutex;
        #[derive(Default)]
        struct Inside {
            reads: Vec<(usize, usize)>,
            changes: Vec<(usize, usize)>,
        }
        static INSIDE: Mutex<Inside> = Mutex::new(Inside { reads: Vec::new(), changes: Vec::new() });
        fn meets(list: &[(usize, usize)], (at, len): (usize, usize)) -> bool {
            list.iter().any(|&(a, l)| a < at.saturating_add(len) && at < a.saturating_add(l))
        }
        let stuck = Arc::new(AtomicBool::new(false));
        {
            let stuck = stuck.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(120));
                if !stuck.load(Ordering::SeqCst) {
                    eprintln!("reads and changes by bytes are stuck");
                    std::process::exit(101);
                }
            });
        }
        std::thread::scope(|s| {
            for t in 0..8usize {
                s.spawn(move || {
                    let mut seed = 5 + t as u64 * 104729;
                    let mut next = |n: u64| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) % n
                    };
                    for _ in 0..2500 {
                        let range = ((next(200) as usize) << 21 | (next(512) as usize) << 12, [1usize, 1 << 16, 5 << 20][next(3) as usize]);
                        if t < 2 {
                            // Changes, one in thirty of everything.
                            let all = next(30) == 0;
                            let _changing = if all {
                                super::title_memory_remapping()
                            } else {
                                title_memory_remapping_of(&[range])
                            };
                            let mine = if all { (0, usize::MAX) } else { range };
                            {
                                let mut inside = INSIDE.lock().unwrap();
                                assert!(!meets(&inside.reads, mine), "a change began under a read of its bytes");
                                assert!(!meets(&inside.changes, mine), "two changes at once");
                                inside.changes.push(mine);
                            }
                            for _ in 0..next(300) {
                                std::hint::spin_loop();
                            }
                            let mut inside = INSIDE.lock().unwrap();
                            let at = inside.changes.iter().position(|&c| c == mine).unwrap();
                            inside.changes.swap_remove(at);
                        } else {
                            let (reading, mine) = match next(4) {
                                0 => (title_memory_reading_now_of(range.0, range.1), range),
                                1 => (title_memory_reading_now(), (0, usize::MAX)),
                                2 => (Some(title_memory_reading()), (0, usize::MAX)),
                                _ => (Some(title_memory_reading_of(range.0, range.1)), range),
                            };
                            let Some(_reading) = reading else {
                                continue;
                            };
                            {
                                let mut inside = INSIDE.lock().unwrap();
                                assert!(!meets(&inside.changes, mine), "a read began in a change of its bytes");
                                inside.reads.push(mine);
                            }
                            for _ in 0..next(300) {
                                std::hint::spin_loop();
                            }
                            let mut inside = INSIDE.lock().unwrap();
                            let at = inside.reads.iter().position(|&c| c == mine).unwrap();
                            inside.reads.swap_remove(at);
                        }
                    }
                });
            }
        });
        stuck.store(true, Ordering::SeqCst);
    }

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50);
        writes_to_views_are_not_lost::<3>(50);
    }

    /// The same with the guards in stripes (`VICTORY_GUARD_SHARDS`): each of
    /// the threads asks, opens and guards under the locks of its blocks'
    /// stripes (of 64, and of 2, where the views of a page often share one).
    #[test]
    fn no_write_to_views_is_lost_between_askers_in_stripes() {
        for shards in [64, 2] {
            writes_to_views_are_not_lost_with::<1, 12, 3>(0, shards);
            writes_to_views_are_not_lost_with::<1, 12, 3>(50, shards);
        }
    }

    /// The same of pages shown at three addresses (stripes of their own, so
    /// that a write through one is told by locks of several).
    #[test]
    fn no_write_through_another_view_is_lost_between_askers_in_stripes() {
        for shards in [64, 3] {
            writes_to_views_are_not_lost_with::<3, 12, 3>(0, shards);
            writes_to_views_are_not_lost_with::<3, 12, 3>(50, shards);
        }
    }

    /// The same over views of 140 blocks (three units), asked about in spans
    /// of up to 70 blocks, so that an asking is several pieces and the pieces
    /// of several threads meet in the stripes of the units.
    #[test]
    fn no_write_is_lost_across_the_units_of_a_view() {
        writes_to_views_are_not_lost_with::<3, 140, 70>(0, 64);
        writes_to_views_are_not_lost_with::<1, 140, 70>(50, 2);
    }

    /// The same while the mode changes between every two rounds of each
    /// thread (`VICTORY_AB` with `VICTORY_GUARD_SHARDS`): the one lock and the
    /// stripes never work at once.
    #[test]
    fn no_write_is_lost_when_the_mode_of_the_guards_changes() {
        writes_to_views_are_not_lost_with::<3, 12, 3>(0, MIXED);
        writes_to_views_are_not_lost_with::<1, 12, 3>(50, MIXED);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0);
    }

    /// The same with a fault opening the hot blocks beside the one it is on (`VICTORY_FAULT_AROUND`), the other
    /// views of a run of blocks guarded in one call (`VICTORY_ALIAS_BATCH`) and a thread in the fault handler
    /// looking for a busy stripe before it sleeps on it (`VICTORY_FAULT_SPIN`), in the modes of the guards and
    /// with blocks that rest: no write is lost. (A span of more than three blocks: with blocks opened beside
    /// the others the bits answer fewer askings.)
    #[test]
    fn no_write_is_lost_when_faults_open_runs_and_views_are_guarded_in_runs() {
        use super::lean::Lean;
        for (shards, rest) in [(0, 0), (64, 0), (2, 50)] {
            writes_to_views_are_not_lost_lean::<3, 12, 4>(rest, shards, Lean { around: 8, spin_us: 0, batch: true, handoff_us: 0 });
            writes_to_views_are_not_lost_lean::<1, 12, 4>(rest, shards, Lean { around: 4, spin_us: 40, batch: false, handoff_us: 0 });
        }
        writes_to_views_are_not_lost_lean::<3, 140, 70>(0, 64, Lean { around: 64, spin_us: 20, batch: true, handoff_us: 0 });
        writes_to_views_are_not_lost_lean::<3, 12, 4>(0, MIXED, Lean { around: 3, spin_us: 5, batch: true, handoff_us: 0 });
    }

    /// The same with the askers handing the stripes to the threads that wait for them between two runs of blocks
    /// (`VICTORY_GUARD_HANDOFF`), with the faults spinning for a stripe (which counts them as waiting) or not, in the
    /// modes of the guards and with blocks that rest: no write is lost.
    #[test]
    fn a_helper_that_hands_off_loses_no_write_with_title_threads_faulting() {
        use super::lean::Lean;
        for (shards, rest) in [(0, 0), (64, 0), (2, 50)] {
            writes_to_views_are_not_lost_lean::<3, 12, 4>(rest, shards, Lean { around: 0, spin_us: 0, batch: false, handoff_us: 300 });
            writes_to_views_are_not_lost_lean::<1, 12, 4>(rest, shards, Lean { around: 4, spin_us: 40, batch: true, handoff_us: 1000 });
        }
        writes_to_views_are_not_lost_lean::<3, 12, 4>(0, MIXED, Lean { around: 3, spin_us: 5, batch: false, handoff_us: 200 });
    }

    /// TITLE5: with the faults looking at their block in place of the busy stripe (`VICTORY_FAULT_WAIT`), in the modes of the
    /// guards, with the writes to views through three addresses and blocks that rest: no write is lost.
    #[test]
    fn faults_that_wait_for_their_block_lose_no_write() {
        use super::lean::{Extra, Lean};
        for (shards, rest) in [(0, 0), (64, 0), (2, 50)] {
            let extra = Extra { wait_us: 150, ..Extra::OFF };
            writes_to_views_are_not_lost_extra::<3, 12, 4>(rest, shards, Lean::OFF, extra);
            writes_to_views_are_not_lost_extra::<1, 12, 4>(rest, shards, Lean { around: 4, spin_us: 40, batch: true, handoff_us: 0 }, extra);
        }
        writes_to_views_are_not_lost_extra::<3, 12, 4>(0, MIXED, Lean::OFF, Extra { wait_us: 60, ..Extra::OFF });
    }

    /// LOCK1: with the looks at the top of the asking made with no lock when there is the one lock (`VICTORY_GUARD_PEEK`), in
    /// the modes of the guards (the one lock, and the mode that changes with the round), with the writes to views through
    /// three addresses and blocks that rest: no write is lost.
    #[test]
    fn no_write_is_lost_when_the_asking_looks_without_the_lock() {
        use super::lean::{Extra, Lean};
        let extra = Extra { peek: true, ..Extra::OFF };
        for (shards, rest) in [(0, 0), (1, 50), (0, 50)] {
            writes_to_views_are_not_lost_extra::<3, 12, 4>(rest, shards, Lean::OFF, extra);
            writes_to_views_are_not_lost_extra::<1, 12, 4>(rest, shards, Lean { around: 4, spin_us: 40, batch: true, handoff_us: 0 }, extra);
        }
        writes_to_views_are_not_lost_extra::<3, 12, 4>(0, MIXED, Lean::OFF, extra);
    }

    /// GUARD2: with the threads that wrote a block another is opening sleeping behind it in place of the queue of the stripe
    /// (`VICTORY_GUARD_PARK`), in the modes of the guards, with the writes to views through three addresses, blocks that rest,
    /// the other switches that wait or leave blocks open and a limit so short that some run out of it: no write is lost, and
    /// the threads were parked.
    #[test]
    fn faults_that_sleep_behind_the_opener_lose_no_write() {
        use super::lean::{Extra, Lean};
        let seen = || {
            let parks = &super::park::PARKS;
            parks[0].load(std::sync::atomic::Ordering::Relaxed) + parks[1].load(std::sync::atomic::Ordering::Relaxed)
        };
        let before = seen();
        for (shards, rest) in [(0, 0), (64, 0), (2, 50)] {
            let extra = Extra { park_us: 400, ..Extra::OFF };
            writes_to_views_are_not_lost_extra::<3, 12, 4>(rest, shards, Lean::OFF, extra);
            writes_to_views_are_not_lost_extra::<1, 12, 4>(rest, shards, Lean { around: 4, spin_us: 40, batch: true, handoff_us: 0 }, Extra { park_us: 30, wait_us: 100, ..extra });
        }
        writes_to_views_are_not_lost_extra::<3, 12, 4>(0, MIXED, Lean::OFF, Extra { park_us: 1500, pin_frames: 8, pin_streak: 1, pin_notes: 2, ..Extra::OFF });
        assert!(seen() > before, "no thread slept behind another: the park was not exercised");
    }

    /// TITLE5: blocks with another view left open for a number of frames and banned when asked about too often
    /// (`VICTORY_GUARD_PIN`), in the modes of the guards and with the other switches that leave blocks open: every write
    /// is told, and the pin was exercised.
    #[test]
    fn pinned_blocks_lose_no_write_and_are_pinned() {
        use super::lean::{Extra, Lean};
        let before = super::PINS_SEEN[0].load(std::sync::atomic::Ordering::Relaxed);
        for (shards, rest) in [(0, 0), (64, 0), (2, 50)] {
            // (A streak of one frame and a cap of 4 askings: in a test the frame does not move, the blocks are written often
            // and asked about by many.)
            let extra = Extra { pin_frames: 50, pin_streak: 1, pin_notes: 4, ..Extra::OFF };
            writes_to_views_are_not_lost_extra::<3, 12, 4>(rest, shards, Lean::OFF, extra);
            writes_to_views_are_not_lost_extra::<2, 12, 4>(rest, shards, Lean { around: 4, spin_us: 0, batch: true, handoff_us: 0 }, Extra { pin_all: true, wait_us: 100, ..extra });
        }
        writes_to_views_are_not_lost_extra::<3, 12, 4>(0, MIXED, Lean::OFF, Extra { pin_frames: 8, pin_streak: 1, pin_notes: 2, ..Extra::OFF });
        assert!(
            super::PINS_SEEN[0].load(std::sync::atomic::Ordering::Relaxed) > before,
            "no asking found a pinned block: the pin was not exercised"
        );
    }

    /// The mode of the guards that changes with the round (and goes through the gate).
    const MIXED: usize = usize::MAX;

    /// One run of the harness with `VIEWS` views of 12 blocks, asked about in spans of up to 3, in `mode`; `lean_on`
    /// has the switches of `super::lean` on (cpu5: faults opening runs, the spin, the alias batch).
    fn one_case<const VIEWS: usize>(rest: u64, mode: usize, lean_on: bool) {
        let lean = if lean_on {
            super::lean::Lean { around: 8, spin_us: 40, batch: true, handoff_us: 0 }
        } else {
            super::lean::Lean::OFF
        };
        // (With the switches of TITLE5 as well: the faults that look at their block, and the pin.)
        let extra = if lean_on {
            super::lean::Extra { wait_us: 60, pin_frames: 40, pin_streak: 1, pin_notes: 3, pin_all: false, park_us: 400, peek: false }
        } else {
            super::lean::Extra::OFF
        };
        writes_to_views_are_not_lost_extra::<VIEWS, 12, 3>(rest, mode, lean, extra);
    }

    /// CI only (the `stress_guards` input of build.yml): a case of the tests above run again and again with varied
    /// counts of threads (and idle cores taken by spinners every third time), and the runs that lost a write
    /// counted, so that a flake has a rate. `VICTORY_STRESS_CASE` (`mixed_r50_1v`, `mixed_r0_3v`, `mixed_r50_3v`,
    /// `s64_r50_1v`, `s0_r50_1v`, `s2_r50_1v`, `s64_r0_1v`, `s2_r0_1v`, `in_stripes`), `VICTORY_STRESS_N` runs at most, `VICTORY_STRESS_SECS` at most,
    /// `VICTORY_STRESS_LEAN=1` for the switches of cpu5. Fails if a run lost a write (or failed otherwise).
    #[test]
    #[ignore = "the stress of the CI job stress-guards"]
    fn stress_guard_modes() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use std::sync::Mutex;
        static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let var = |key: &str, default: &str| std::env::var(key).unwrap_or_else(|_| default.to_string());
        let (n, secs): (usize, u64) = (var("VICTORY_STRESS_N", "100").parse().unwrap(), var("VICTORY_STRESS_SECS", "1500").parse().unwrap());
        let (case, lean_on) = (var("VICTORY_STRESS_CASE", "mixed_r50_1v"), var("VICTORY_STRESS_LEAN", "0") == "1");
        std::panic::set_hook(Box::new(|info| {
            let text = info.to_string();
            eprintln!("STRESS-PANIC {}", text.replace('\n', " | "));
            MESSAGES.lock().unwrap_or_else(|e| e.into_inner()).push(text);
        }));
        let counts = [8usize, 4, 12, 16, 2];
        let started = std::time::Instant::now();
        let (mut done, mut lost, mut other) = (0usize, 0usize, 0usize);
        let mut by_threads = [[0usize; 2]; 5];
        for i in 0..n {
            if started.elapsed().as_secs() >= secs {
                break;
            }
            let k = i % counts.len();
            THREADS_IN_TEST.set(counts[k]);
            let stop = AtomicBool::new(false);
            MESSAGES.lock().unwrap_or_else(|e| e.into_inner()).clear();
            let result = std::thread::scope(|s| {
                for _ in 0..if i % 3 == 2 { 2 } else { 0 } {
                    s.spawn(|| {
                        while !stop.load(Relaxed) {
                            std::hint::spin_loop();
                        }
                    });
                }
                let result = std::panic::catch_unwind(|| match case.as_str() {
                    "mixed_r50_1v" => one_case::<1>(50, MIXED, lean_on),
                    "mixed_r0_3v" => one_case::<3>(0, MIXED, lean_on),
                    "mixed_r50_3v" => one_case::<3>(50, MIXED, lean_on),
                    "s64_r50_1v" => one_case::<1>(50, 64, lean_on),
                    "s0_r50_1v" => one_case::<1>(50, 0, lean_on),
                    "s2_r50_1v" => one_case::<1>(50, 2, lean_on),
                    "s64_r0_1v" => one_case::<1>(0, 64, lean_on),
                    "s2_r0_1v" => one_case::<1>(0, 2, lean_on),
                    // The body of `no_write_to_views_is_lost_between_askers_in_stripes`.
                    "in_stripes" => {
                        for shards in [64, 2] {
                            one_case::<1>(0, shards, lean_on);
                            one_case::<1>(50, shards, lean_on);
                        }
                    }
                    unknown => panic!("no such case {unknown}"),
                });
                stop.store(true, Relaxed);
                result
            });
            done += 1;
            if result.is_err() {
                let messages = MESSAGES.lock().unwrap_or_else(|e| e.into_inner());
                if messages.iter().any(|m| m.contains("is not after")) {
                    lost += 1;
                    by_threads[k][0] += 1;
                } else {
                    other += 1;
                    by_threads[k][1] += 1;
                }
            }
        }
        let _ = std::panic::take_hook();
        println!(
            "STRESS-RESULT case={case} lean={} runs={done} lost_a_write={lost} other_failures={other} seconds={} lost_by_threads(8,4,12,16,2)={:?} other_by_threads={:?}",
            u8::from(lean_on),
            started.elapsed().as_secs(),
            by_threads.map(|b| b[0]),
            by_threads.map(|b| b[1])
        );
        assert_eq!(lost + other, 0, "{lost} runs lost a write, {other} failed otherwise, of {done}");
    }

    thread_local! {
        /// Threads that write and ask in the harness below, for what this thread runs (the stress only changes it).
        static THREADS_IN_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(8) };
    }

    /// This thread works in `mode` (`shards`, or [`MIXED`]) in round `round`.
    fn tune(mode: usize, round: usize) {
        if mode == MIXED {
            super::GATED_IN_TEST.set(true);
            super::SHARDS_IN_TEST.set(Some(if round % 2 == 0 { 0 } else { 64 }));
        } else {
            super::SHARDS_IN_TEST.set(Some(mode));
        }
    }

    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64) {
        writes_to_views_are_not_lost_with::<VIEWS, 12, 3>(rest, 0);
    }

    /// `PAGES` blocks in each view; a thread asks about up to `SPAN` blocks
    /// either side of the one it wrote.
    fn writes_to_views_are_not_lost_with<const VIEWS: usize, const PAGES: usize, const SPAN: usize>(rest: u64, mode: usize) {
        writes_to_views_are_not_lost_lean::<VIEWS, PAGES, SPAN>(rest, mode, super::lean::Lean::OFF);
    }

    /// The same with the switches of `super::lean` as `lean` has them, in every thread.
    fn writes_to_views_are_not_lost_lean<const VIEWS: usize, const PAGES: usize, const SPAN: usize>(
        rest: u64,
        mode: usize,
        lean: super::lean::Lean,
    ) {
        writes_to_views_are_not_lost_extra::<VIEWS, PAGES, SPAN>(rest, mode, lean, super::lean::Extra::OFF);
    }

    /// The same with the switches of TITLE5 (`VICTORY_FAULT_WAIT`, `VICTORY_GUARD_PIN`) as `extra` has them, in every thread.
    fn writes_to_views_are_not_lost_extra<const VIEWS: usize, const PAGES: usize, const SPAN: usize>(
        rest: u64,
        mode: usize,
        lean: super::lean::Lean,
        extra: super::lean::Extra,
    ) {
        tune(mode, 0);
        let rest = std::time::Duration::from_micros(rest);
        let threads = THREADS_IN_TEST.get();
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let _map = super::title_memory_remapping();
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::lean::LEAN_IN_TEST.set(lean);
                    super::lean::EXTRA_IN_TEST.set(extra);
                    // (Only the views of this test: the blocks beside them are other tests', under other locks.)
                    super::lean::OWN_IN_TEST.with(|own| *own.borrow_mut() = all.iter().map(|&at| (at / PAGE, at / PAGE + PAGES)).collect());
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        tune(mode, round);
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            let _map = super::title_memory_remapping();
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + threads * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..threads {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::lean::LEAN_IN_TEST.set(lean);
                    super::lean::EXTRA_IN_TEST.set(extra);
                    // (Only the views of this test: the blocks beside them are other tests', under other locks.)
                    super::lean::OWN_IN_TEST.with(|own| *own.borrow_mut() = all.iter().map(|&at| (at / PAGE, at / PAGE + PAGES)).collect());
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for round in 0..500 {
                        tune(mode, round);
                        let page = next(PAGES);
                        let from = page - next(page.min(SPAN) + 1);
                        let to = page + 1 + next((PAGES - page).min(SPAN));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // (A span of many blocks is seldom all clean at once.)
        assert!(SPAN > 3 || by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let _map = super::title_memory_remapping();
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The frame's look at the holes decides that a hole was filled before it has the lock: when it has it the hole
    /// may be a hole again (mapped, told, unmapped and asked about anew meanwhile), and is then left as it is, known
    /// whole. One that is filled is forgotten, as the runtime's telling would.
    #[test]
    fn a_hole_taken_for_filled_is_looked_at_again_under_the_lock() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 4;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let _map = super::title_memory_remapping();
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let end = at + BLOCKS * PAGE;
        let block = at / PAGE + 1;
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end), "the holes are known whole");
        // Taken for filled by a look that was made before the lock: it is a hole.
        assert!(!super::forget_filled(block));
        assert!(!super::forget_filled(block + 1), "no matter which of them");
        assert!(super::published(at, end), "as it was");
        assert!(super::guards_for(block, block + 1, false).held.contains(block));
        // Mapped, and nobody told yet: the look that finds it so forgets it as a hole.
        // SAFETY: the placeholder's block, split off and given a view of the section.
        unsafe {
            let to = at + PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                PAGE as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
        }
        // (Another test's look at the holes may have been first.)
        super::forget_filled(block);
        assert!(!super::guards_for(block, block + 1, false).held.contains(block));
        assert!(!super::published(at, end), "asked about again");
        super::title_memory_remapped(at + PAGE, PAGE);
        assert!(!super::guards_for(block, block + 1, false).absent.contains(block), "told");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block of a placeholder that was noted absent while Windows showed it as free (the address is, for a moment,
    /// when a view is unmapped from the placeholder or mapped into it) is noted as a hole of a placeholder at the next
    /// asking, and known by its bit.
    #[test]
    fn a_placeholder_noted_absent_but_not_held_is_known_whole_at_the_next_asking() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 4;
        // SAFETY: a placeholder of our own, which stays.
        let at = unsafe {
            let _map = super::title_memory_remapping();
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize
        };
        let end = at + BLOCKS * PAGE;
        let block = at / PAGE + 2;
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        {
            // As an asking leaves a block that it met when its address was free: absent, not held, not known.
            let g = super::guards_for(block, block + 1, false);
            assert!(g.held.remove(block) && g.absent.contains(block));
            super::unpublish(block);
        }
        assert!(!super::published(at, end));
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end), "known whole again");
        assert!(super::guards_for(block, block + 1, false).held.contains(block));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The runtime's word wins over the asking's second look at a hole: a block it told as allocated is asked about,
    /// though it still is a placeholder, until it tells otherwise, and is not noted a hole again by the asking that
    /// puts right a block noted absent while its address was free. That one is put right, by the same asking, unless
    /// the runtime told of it too.
    #[test]
    fn a_block_told_as_allocated_stays_asked_about_while_one_noted_while_free_is_put_right() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 4;
        // SAFETY: a placeholder of our own, which stays.
        let at = unsafe {
            let _map = super::title_memory_remapping();
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize
        };
        let end = at + BLOCKS * PAGE;
        let first = at / PAGE;
        // (The block, as an asking that met its address free leaves it.)
        let left_free = |block: usize| {
            let g = super::guards_for(block, block + 1, false);
            assert!(g.held.remove(block) && g.absent.contains(block));
            super::unpublish(block);
        };
        let held = |block: usize| super::guards_for(block, block + 1, false).held.contains(block);
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        // Block 1: told as allocated, there is none. Block 2: left by an asking that met it free. Block 3: both.
        super::title_memory_allocated(at + PAGE, PAGE);
        left_free(first + 2);
        left_free(first + 3);
        super::title_memory_allocated(at + 3 * PAGE, PAGE);
        for _ in 0..3 {
            writes(at, end, true).expect("a view");
            assert!(held(first), "untouched");
            assert!(!held(first + 1), "told: asked about");
            assert!(held(first + 2), "put right");
            assert!(!held(first + 3), "told after it was left: asked about");
            assert!(super::published(at, at + PAGE) && !super::published(at + PAGE, at + 2 * PAGE));
            assert!(super::published(at + 2 * PAGE, at + 3 * PAGE) && !super::published(at + 3 * PAGE, end));
            // (The look at the holes keeps their word as well.)
            super::look_at_holes();
            assert!(!super::published(at + PAGE, at + 2 * PAGE) && !super::published(at + 3 * PAGE, end));
        }
        // Told of a mapping and an unmapping there: forgotten, and noted anew at the next asking, which is put right
        // again if it meets the address free.
        super::title_memory_remapped(at + PAGE, PAGE);
        super::title_memory_remapped(at + 3 * PAGE, PAGE);
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end), "known whole again");
        left_free(first + 1);
        writes(at, end, true).expect("a view");
        assert!(held(first + 1) && held(first + 3));
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let _map = super::title_memory_remapping();
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            // (The frame looks at a part of the known holes each time, whoever maps and asks: `look_at_holes`.)
            let looking = &stop;
            s.spawn(move || {
                while !looking.load(Ordering::Relaxed) {
                    super::look_at_holes();
                    std::thread::yield_now();
                }
            });
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        if !super::published(at, end) {
            // What each block is known as (P: bit of PUBLISHED, B: of BESIDE; the guards' sets: clean, absent, held,
            // protected), and whether another asking publishes it: for the next failure's log, on one line.
            let known = |b: usize| {
                let g = super::guards_for(b, b + 1, false);
                format!(
                    "{}{}{}{}{}{}",
                    if super::PUBLISHED.all(b, b + 1) { 'P' } else { '-' },
                    if super::BESIDE.any(b, b + 1) { 'B' } else { '-' },
                    if g.clean.contains(b) { 'c' } else { '-' },
                    if g.absent.contains(b) { 'a' } else { '-' },
                    if g.held.contains(b) { 'h' } else { '-' },
                    if g.protected.contains(b) { 'p' } else { '-' },
                )
            };
            let state = |from: usize| (0..BLOCKS).map(|i| known(from / PAGE + i)).collect::<Vec<_>>().join(" ");
            let first = state(at);
            writes(at, end, true).expect("a view");
            panic!(
                "all unmapped and asked about, not known whole: {first} ; after another asking ({}): {}",
                super::published(at, end),
                state(at)
            );
        }
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let _map = super::title_memory_remapping();
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::chunks_of;

    /// A run is cut in pieces of the size asked, in order, none lost, and is
    /// one piece when it is not asked or fits.
    #[test]
    fn a_run_is_cut_in_pieces_in_order_and_whole_when_not_asked() {
        assert_eq!(chunks_of(10, 20, 0), [(10, 20)]);
        assert_eq!(chunks_of(10, 20, 4), [(10, 14), (14, 18), (18, 20)]);
        assert_eq!(chunks_of(10, 14, 4), [(10, 14)]);
        assert_eq!(chunks_of(0, 1, 1), [(0, 1)]);
        let all: Vec<usize> = chunks_of(3, 103, 7).into_iter().flat_map(|(a, b)| a..b).collect();
        assert_eq!(all, (3..103).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod ask_pass_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    /// The cells of a page, one in each of the kernel's pages.
    const CELLS: usize = PAGE / KERNEL_PAGE;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Write-watched memory that the "title" writes: every write puts a number that only grows into a cell.
    struct Memory {
        base: usize,
        pages: usize,
        version: u64,
    }

    impl Memory {
        fn new(pages: usize) -> Memory {
            // SAFETY: a fresh write-watched allocation, freed when the model is dropped.
            let base = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_ne!(base, 0);
            Memory {
                base,
                pages,
                version: 0,
            }
        }

        fn write(&mut self, page: usize, cell: usize) {
            self.version += 1;
            // SAFETY: committed memory of ours, inside the allocation.
            unsafe {
                ((self.base + page * PAGE + cell * KERNEL_PAGE) as *mut u64)
                    .write_volatile(self.version)
            };
        }

        fn read(&self, page: usize) -> [u64; CELLS] {
            // SAFETY: committed memory of ours, inside the allocation.
            std::array::from_fn(|cell| unsafe {
                ((self.base + page * PAGE + cell * KERNEL_PAGE) as *const u64).read_volatile()
            })
        }

        /// Pages `[first, last)` of it as the addresses a submission asks about.
        fn bytes(&self, (first, last): (usize, usize)) -> (usize, usize) {
            (self.base + first * PAGE, self.base + last * PAGE)
        }

        fn write_some(&mut self, random: &mut Random, most: usize) {
            for _ in 0..random.below(most) {
                let (page, cell) = (random.below(self.pages), random.below(CELLS));
                self.write(page, cell);
            }
        }
    }

    impl Drop for Memory {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// What a host copy holds of a page: the asking it took the page at, and the bytes.
    type Held = Option<(u64, [u64; CELLS])>;

    /// A refresh of pages `[first, last)` as a copy makes it: the journal's answer (the asking that stands, else the
    /// kernel) read first, then the pages written since the copy took them read from memory.
    fn refresh(memory: &Memory, held: &mut [Held], (first, last): (usize, usize)) {
        let (start, end) = memory.bytes((first, last));
        let (now, written) = asked(start, end)
            .or_else(|| writes(start, end, false))
            .expect("watched");
        for page in first..last {
            let at = memory.base / PAGE + page;
            let write = written.iter().find(|w| w.0 == at).map_or(0, |w| w.1);
            if held[page].as_ref().is_none_or(|(taken, _)| write > *taken) {
                held[page] = Some((now, memory.read(page)));
            }
        }
    }

    /// Random writes between askings, and the kinds of asking that stand for a submission: the old two parts, the
    /// one pass, and a first part asked early (in the middle of title writes) with the rest asked later. Whatever
    /// way a submission asks, after its refreshes every copy of a page in its ranges holds what the title had
    /// written by the time the asking began (a cell never holds less than it did), however many askings and
    /// writes came before and between.
    #[test]
    fn what_is_written_before_an_asking_is_in_the_copies_whichever_way_it_asks() {
        written_before_an_asking(None);
    }

    /// The same, with the runs of the one pass asked on the kept threads (`VICTORY_ASK_SPLIT=2`): the journal and the copies
    /// are what they are when the runs are asked one after the other.
    #[test]
    fn what_is_written_before_an_asking_is_in_the_copies_with_the_runs_asked_on_the_pool() {
        written_before_an_asking(Some(2));
    }

    fn written_before_an_asking(split: Option<u64>) {
        let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _unforce = crate::join1::Forcing(crate::join1::Forcing::SPLIT);
        crate::join1::force_split(split);
        let mut memory = Memory::new(96);
        let mut held: Vec<Held> = vec![None; memory.pages];
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for round in 0..400 {
            memory.write_some(&mut random, 14);
            let mut ranges: Vec<(usize, usize)> = (0..2 + random.below(7))
                .map(|_| {
                    let first = random.below(memory.pages - 1);
                    (first, first + 1 + random.below(6.min(memory.pages - first)))
                })
                .collect();
            ranges.sort_unstable();
            // What the title had written when the asking began.
            let expected: Vec<[u64; CELLS]> =
                (0..memory.pages).map(|page| memory.read(page)).collect();
            let all: Vec<(usize, usize)> = ranges.iter().map(|&r| memory.bytes(r)).collect();
            match round % 3 {
                0 => {
                    ask_once_end();
                    ask_ahead(&all);
                    ask_rest(&all);
                }
                1 => {
                    ask_once_end();
                    ask_into(&all, false, 0);
                }
                _ => {
                    let cut = random.below(all.len() + 1);
                    ask_once_end();
                    ask_into(&all[..cut], false, 0);
                    // The title goes on writing while the rest is not asked yet.
                    memory.write_some(&mut random, 5);
                    ask_more(&all[cut..]);
                }
            }
            // Refreshes in groups, the title writing between them.
            for group in ranges.chunks(3) {
                for &range in group {
                    refresh(&memory, &mut held, range);
                }
                memory.write_some(&mut random, 4);
            }
            ask_once_end();
            for &(first, last) in &ranges {
                for page in first..last {
                    let (_, cells) = held[page].expect("refreshed");
                    for cell in 0..CELLS {
                        assert!(
                            cells[cell] >= expected[page][cell],
                            "round {round} (way {}): page {page} cell {cell} holds {} where {} was written before the asking",
                            round % 3,
                            cells[cell],
                            expected[page][cell]
                        );
                    }
                }
            }
        }
    }

    /// The runs of the one pass hold what they ask about, and what is asked more is held with it.
    #[test]
    fn what_is_asked_more_stands_with_what_was_asked_first() {
        let _asking = crate::watch::ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let memory = Memory::new(64);
        let at = |first: usize, last: usize| memory.bytes((first, last));
        let holds = |ahead: &[(usize, usize)], (start, end): (usize, usize)| {
            ahead
                .iter()
                .any(|&(a, b)| a <= start / PAGE && end.div_ceil(PAGE) <= b)
        };
        ask_once_end();
        ask_into(&[at(0, 4), at(40, 44)], false, 0);
        let first = journal().ahead.clone();
        ask_into(&[at(0, 2), at(20, 22)], true, 0);
        let both = journal().ahead.clone();
        ask_once_end();
        // (Another test may end the asking in between: then there is nothing to say of it.)
        if !first.is_empty() && !both.is_empty() {
            assert!(
                holds(&first, at(0, 4)) && holds(&first, at(40, 44)),
                "{first:?}"
            );
            assert!(
                first.iter().all(|r| both.contains(r)),
                "{first:?} in {both:?}"
            );
            assert!(holds(&both, at(20, 22)), "{both:?}");
        }
    }

    /// The runs cover every piece once, in order, each starting within the gap of what comes before it and none longer than the
    /// most one call may ask.
    #[test]
    fn the_runs_of_an_asking_cover_the_pieces_once() {
        let mut random = Random(0x1234_5678_9abc_def1);
        for round in 0..300 {
            let n = random.below(40);
            let mut at = 0;
            let pieces: Vec<(usize, usize)> = (0..n)
                .map(|_| {
                    at += random.below(40);
                    let len = 1 + random.below(8);
                    (at, at + len)
                })
                .collect();
            let gap = [0, 2, 16][round % 3];
            let runs = runs_of(&pieces, gap);
            let mut next = 0;
            for &(i, k) in &runs {
                assert_eq!(i, next);
                assert!(k > i);
                next = k;
            }
            assert_eq!(next, pieces.len());
        }
    }

    /// Runs asked on the pool give the same answer as the same runs asked one after the other, in the same order.
    #[test]
    fn runs_asked_on_the_pool_answer_as_when_asked_in_turn() {
        let ask = |pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>| {
            let first = pieces[0].0;
            let last = pieces.iter().map(|p| p.1).max().unwrap();
            asked.push((first, last));
            for page in first..last {
                if page % 3 != 1 {
                    written.push((page, (page % 7) as u16));
                }
            }
            // (Some work, so that the threads overlap.)
            std::hint::black_box((0..200u64).sum::<u64>());
        };
        let mut random = Random(0x0bad_cafe_f00d_1234);
        for round in 0..200 {
            let n = random.below(60);
            let mut at = 0;
            let pieces: Vec<(usize, usize)> = (0..n)
                .map(|_| {
                    at += 1 + random.below(30);
                    (at, at + 1 + random.below(5))
                })
                .collect();
            let runs = runs_of(&pieces, [0, 4, 64][round % 3]);
            let (mut want_asked, mut want_written) = (Vec::new(), Vec::new());
            for &(i, k) in &runs {
                ask(&pieces[i..k], &mut want_asked, &mut want_written);
            }
            let (asked, written) = ask_runs_wide(pieces.clone(), runs.clone(), ask);
            assert_eq!((asked, written), (want_asked, want_written), "round {round}, {} runs", runs.len());
        }
    }

    /// A page told by two runs that overlap is told once with both runs' parts; pages already in order are left alone.
    #[test]
    fn a_page_two_runs_both_found_is_told_once() {
        let mut ordered = vec![(1, 1), (2, 2), (5, 4)];
        merge_pages(&mut ordered);
        assert_eq!(ordered, [(1, 1), (2, 2), (5, 4)]);
        let mut overlapping = vec![(1, 1), (2, 2), (3, 4), (2, 4), (3, 1), (5, 2)];
        merge_pages(&mut overlapping);
        assert_eq!(overlapping, [(1, 1), (2, 6), (3, 5), (5, 2)]);
    }

    /// A run that panics on a kept thread does not hang the asking: its slot stays empty and the asking thread asks it again; the
    /// answer is the one of the runs asked in turn.
    #[test]
    fn a_run_that_panics_on_a_kept_thread_is_asked_again_by_the_asking_thread() {
        let me = std::thread::current().id();
        let ask = move |pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>| {
            if std::thread::current().id() != me {
                panic!("a run that went wrong on a kept thread");
            }
            asked.push(pieces[0]);
            written.push((pieces[0].0, 1));
        };
        let pieces: Vec<(usize, usize)> = (0..40).map(|i| (i * 100, i * 100 + 2)).collect();
        let runs = runs_of(&pieces, 0);
        assert_eq!(runs.len(), 40);
        let (asked, written) = ask_runs_wide(pieces.clone(), runs, ask);
        assert_eq!(asked, pieces);
        assert_eq!(written.len(), 40);
        assert!(written.windows(2).all(|w| w[0].0 < w[1].0));
    }

    /// The gap of the variable's text, and the default of none.
    #[test]
    fn the_gap_of_the_asking_goes_by_the_text_of_the_variable() {
        assert_eq!(
            [None, Some("0"), Some("x"), Some("32"), Some(" 16 ")].map(gap_pages),
            [AHEAD_GAP, AHEAD_GAP, AHEAD_GAP, 512, 256]
        );
    }
}

/// `VICTORY_GUARD_AHEAD`: the guards asked on the thread that asks for a submission, over real view memory (a pagefile section
/// mapped by us, guarded by our hand, written through the view by the "title", as the fault handler sees it).
#[cfg(test)]
mod guard_ahead_tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
    };

    /// The cells of a block, one in each of the kernel's pages.
    const CELLS: usize = PAGE / KERNEL_PAGE;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// This thread asks ahead on the guards (or not) until dropped.
    struct Forced;

    impl Forced {
        fn on(on: bool) -> Forced {
            GUARD_AHEAD_IN_TEST.with(|f| f.set(Some(on)));
            Forced
        }
    }

    impl Drop for Forced {
        fn drop(&mut self) {
            GUARD_AHEAD_IN_TEST.with(|f| f.set(None));
        }
    }

    /// View memory the "title" writes: every write puts a number that only grows into a cell, through the view.
    struct View {
        view: MEMORY_MAPPED_VIEW_ADDRESS,
        base: usize,
        pages: usize,
        version: u64,
    }

    impl View {
        fn new(pages: usize) -> View {
            // SAFETY: a pagefile section of `pages` blocks, mapped read-write; the view holds it after the handle is closed.
            let view = unsafe {
                let _map = title_memory_remapping();
                let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, (pages * PAGE) as u32, std::ptr::null());
                assert!(!section.is_null());
                let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, pages * PAGE);
                CloseHandle(section);
                assert!(!view.Value.is_null());
                view
            };
            let base = view.Value as usize;
            // Under the guards, as the first asking of a copy puts it: every block is told written that once.
            assert!(guard(base, base + pages * PAGE).is_some());
            View { view, base, pages, version: 0 }
        }

        fn write(&mut self, page: usize, cell: usize) {
            self.version += 1;
            // SAFETY: inside our view; a write to a read-only block faults into the handler, which opens it.
            unsafe { ((self.base + page * PAGE + cell * KERNEL_PAGE) as *mut u64).write_volatile(self.version) };
        }

        fn read(&self, page: usize) -> [u64; CELLS] {
            // SAFETY: inside our view.
            std::array::from_fn(|cell| unsafe { ((self.base + page * PAGE + cell * KERNEL_PAGE) as *const u64).read_volatile() })
        }

        /// Blocks `[first, last)` of it as the addresses a submission asks about.
        fn bytes(&self, (first, last): (usize, usize)) -> (usize, usize) {
            (self.base + first * PAGE, self.base + last * PAGE)
        }

        fn write_some(&mut self, random: &mut Random, most: usize) {
            for _ in 0..random.below(most) {
                let (page, cell) = (random.below(self.pages), random.below(CELLS));
                self.write(page, cell);
            }
        }
    }

    impl Drop for View {
        fn drop(&mut self) {
            title_memory_unmapping(self.base, self.pages * PAGE);
            // SAFETY: our view.
            unsafe { UnmapViewOfFile(self.view) };
        }
    }

    /// What a host copy holds of a block: the asking it took the block at, and the bytes.
    type Held = Option<(u64, [u64; CELLS])>;

    /// A refresh of blocks `[first, last)` as a copy of guarded memory makes it (`Shadow::update_free`): the answer of `writes`
    /// (the bits if the range is published, else the guards asked live), then the blocks written since the copy took them read
    /// from memory.
    fn refresh(view: &View, held: &mut [Held], (first, last): (usize, usize)) {
        let (start, end) = view.bytes((first, last));
        let (now, written) = writes(start, end, true).expect("guarded");
        for page in first..last {
            let at = view.base / PAGE + page;
            let write = written.iter().find(|w| w.0 == at).map_or(0, |w| w.1);
            if held[page].as_ref().is_none_or(|(taken, _)| write > *taken) {
                held[page] = Some((now, view.read(page)));
            }
        }
    }

    /// Random title writes between askings, a submission's ranges asked as one pass, the lane's refreshes in groups with the title
    /// writing between them: after the refreshes every copy of a block in the ranges holds what the title had written by the time
    /// the asking began (a cell never holds less than it did), whether the guards were asked ahead or by the refreshes. What the
    /// title writes between the asking and a refresh is found by the NEXT asking and read again (the copies live from round to
    /// round, as a copy does): a write lost would show as a cell that is behind a later round's expected value.
    fn written_before_an_asking(on: bool, seed: u64) -> (u64, u64) {
        let _asking = ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _forced = Forced::on(on);
        let (asked_before, hits_before) = (GA[GA_ASKED].load(Ordering::Relaxed), GA[GA_HITS].load(Ordering::Relaxed));
        let mut view = View::new(48);
        let mut held: Vec<Held> = vec![None; view.pages];
        let mut random = Random(seed);
        for round in 0..300 {
            view.write_some(&mut random, 12);
            let mut ranges: Vec<(usize, usize)> = (0..2 + random.below(6))
                .map(|_| {
                    let first = random.below(view.pages - 1);
                    (first, first + 1 + random.below(6.min(view.pages - first)))
                })
                .collect();
            ranges.sort_unstable();
            let expected: Vec<[u64; CELLS]> = (0..view.pages).map(|page| view.read(page)).collect();
            let all: Vec<(usize, usize)> = ranges.iter().map(|&r| view.bytes(r)).collect();
            ask_once_end();
            if round % 2 == 0 {
                ask_into(&all, false, 0);
            } else {
                let cut = random.below(all.len() + 1);
                ask_into(&all[..cut], false, 0);
                // The title goes on writing while the rest is not asked yet.
                view.write_some(&mut random, 5);
                ask_more(&all[cut..]);
            }
            // (No range is held by the asking: the guards' answer is the bits, read at the refresh.)
            for &(first, last) in &ranges {
                let (start, end) = view.bytes((first, last));
                assert!(asked(start, end).is_none(), "round {round}: range {first}..{last} held by the asking, guards ahead {on}");
            }
            for group in ranges.chunks(3) {
                for &range in group {
                    refresh(&view, &mut held, range);
                }
                // (Written after the asking: the next asking's.)
                view.write_some(&mut random, 4);
            }
            ask_once_end();
            for &(first, last) in &ranges {
                for page in first..last {
                    let (_, cells) = held[page].expect("refreshed");
                    for cell in 0..CELLS {
                        assert!(
                            cells[cell] >= expected[page][cell],
                            "round {round} (guards ahead {on}): block {page} cell {cell} holds {} where {} was written before the asking",
                            cells[cell],
                            expected[page][cell]
                        );
                    }
                }
            }
        }
        (GA[GA_ASKED].load(Ordering::Relaxed) - asked_before, GA[GA_HITS].load(Ordering::Relaxed) - hits_before)
    }

    /// Asked by the refreshes, as before.
    #[test]
    fn what_is_written_in_guarded_memory_before_an_asking_is_in_the_copies_with_the_lane_asking() {
        let (asked, hits) = written_before_an_asking(false, 0x1234_5678_9abc_def1);
        assert_eq!((asked, hits), (0, 0), "nothing asked ahead with the switch off");
    }

    /// Asked ahead on the guards, the refreshes answered from the journal.
    #[test]
    fn what_is_written_in_guarded_memory_before_an_asking_is_in_the_copies_with_the_guards_asked_ahead() {
        let (asked, hits) = written_before_an_asking(true, 0x9e37_79b9_7f4a_7c15);
        assert!(asked > 0, "ranges were asked ahead on the guards");
        assert!(hits > 0, "refreshes were answered by the journal");
    }

    /// Every block written once and the range asked ahead: the asking guards them again and publishes them.
    fn published_view(pages: usize) -> View {
        let mut view = View::new(pages);
        for page in 0..pages {
            view.write(page, 0);
        }
        let all = [view.bytes((0, pages))];
        ask_once_end();
        ask_into(&all, false, 0);
        assert!(published(all[0].0, all[0].1), "the asking ahead guarded the blocks again and published them");
        view
    }

    /// The title writing between the asking ahead and the lane's refresh, one block, deterministic: the refresh does not take an
    /// answer from before the write; it asks the guards for the block, finds it written, and the copy holds the write at once
    /// (not at the next asking).
    #[test]
    fn what_the_title_writes_in_guarded_memory_between_an_asking_ahead_and_the_refresh_is_found_by_the_next_asking() {
        let _asking = ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _forced = Forced::on(true);
        let mut view = published_view(4);
        let mut held: Vec<Held> = vec![None; view.pages];
        let range = (0, 4);
        let all = [view.bytes(range)];
        assert!(covered(all[0].0, all[0].1));
        refresh(&view, &mut held, range);
        let first_number = held[2].expect("taken").0;
        // The asking left every block read-only again: this write opens block 2.
        assert!(!writable(view.base + 2 * PAGE), "guarded again after the asking ahead");
        view.write(2, 5);
        let wrote = view.version;
        assert!(writable(view.base + 2 * PAGE), "the write opened its block");
        // The range is no longer published, nor covered: the refresh of this submission asks for the block, live.
        assert!(!published(all[0].0, all[0].1) && !covered(all[0].0, all[0].1));
        refresh(&view, &mut held, range);
        let (number, cells) = held[2].expect("taken");
        assert!(number > first_number, "the refresh asked again: {number} against {first_number}");
        assert!(cells[5] >= wrote, "the copy holds the write the title made between the asking and its refresh");
        // The blocks the title did not touch are still published (the guard of each is up).
        assert!(published(view.base, view.base + 2 * PAGE), "blocks 0 and 1 stay published");
        ask_once_end();
    }

    /// REVIEW74 S1: a block opened after the asking ahead by anything, with or without a store, is asked for live by the refresh,
    /// and the range is not covered for the dirty lane's decision either. REVIEW75: every opener there is, one by one (the two
    /// that only note the memory as gone, which the memory itself does not follow in a test, are looked at without a store).
    #[test]
    fn a_block_opened_after_the_asking_ahead_is_refreshed_live_whoever_opened_it() {
        let _asking = ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _forced = Forced::on(true);
        // (name, opener, whether the block is open for real afterwards: a store follows and the refresh must retake it)
        type Opener = (&'static str, fn(usize), bool);
        let openers: [Opener; 7] = [
            ("a store of the title", |_| {}, true),
            ("the runtime remapping the block", |at| title_memory_remapped(at, PAGE), true),
            ("the block opened for writing (a landing)", opened_for_writing, true),
            ("the kernel writing it (a file read)", |at| drop(kernel_writing(at, PAGE)), true),
            ("the runtime's own view written (DirectStorage)", |at| title_memory_written(at, PAGE, true), false),
            ("the runtime unmapping it", |at| title_memory_unmapping(at, PAGE), false),
            ("the title freeing it", |at| title_memory_freed(at, PAGE), false),
        ];
        for (opener, open, real) in openers {
            let mut view = published_view(4);
            let mut held: Vec<Held> = vec![None; view.pages];
            let range = (0, 4);
            let all = view.bytes(range);
            refresh(&view, &mut held, range);
            let block = view.bytes((1, 2));
            open(block.0);
            if opener != "a store of the title" {
                assert!(!block_published(block.0 / PAGE), "{opener}: the bit of the block is cleared");
            }
            if real {
                if opener != "a store of the title" {
                    assert!(writable(block.0), "{opener}: the block is open");
                }
                // The title writes into the open block (a store, for the first opener, that opens it).
                view.write(1, 3);
            }
            let wrote = view.version;
            assert!(!published(all.0, all.1), "{opener}: the range is not published any longer");
            assert!(!covered(all.0, all.1), "{opener}: the range is not covered, so the dirty lane cannot skip it");
            assert!(!covered(block.0, block.1), "{opener}: nor is the block");
            // Blocks nothing touched keep their guard.
            assert!(published(view.base, view.base + PAGE), "{opener}: block 0 stays published");
            if real {
                let before = held[1].expect("taken").0;
                refresh(&view, &mut held, range);
                let (number, cells) = held[1].expect("taken");
                assert!(number > before && cells[3] >= wrote, "{opener}: the refresh took the block again ({number} against {before})");
            }
            ask_once_end();
        }
    }

    /// The asking ahead guards and publishes the ranges it is given, in chunks, and leaves the others alone; with the switch off it
    /// asks nothing. No range is held by the asking either way.
    #[test]
    fn a_guarded_range_asked_ahead_is_published_and_one_not_asked_is_asked_by_the_lane() {
        let _asking = ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut view = View::new(8);
        for page in 0..8 {
            view.write(page, 0);
        }
        let (named, other) = (view.bytes((0, 3)), view.bytes((5, 8)));
        for on in [false, true] {
            let _forced = Forced::on(on);
            for page in 0..8 {
                view.write(page, 1);
            }
            ask_once_end();
            ask_into(&[named], false, 0);
            assert_eq!(published(named.0, named.1), on, "named range published, guards ahead {on}");
            assert!(!published(other.0, other.1), "a range the asking did not name is not published, guards ahead {on}");
            assert!(asked(named.0, named.1).is_none() && asked(other.0, other.1).is_none(), "nothing is held, guards ahead {on}");
            // The lane's own asking for it still works and finds the writes.
            let (_, written) = writes(other.0, other.1, true).expect("guarded");
            assert!(written.iter().any(|w| w.0 == other.0 / PAGE), "the lane finds the block written");
            ask_once_end();
        }
    }

    /// A range that is not in guarded memory (ours, plain) is left alone by the asking ahead: nothing is told written, nothing held.
    #[test]
    fn a_range_that_is_not_guarded_is_not_taken_for_the_guards() {
        let _asking = ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let plain = vec![0u8; 4096];
        let page = plain.as_ptr() as usize / PAGE;
        let mut pieces = vec![(page, page + 1)];
        assert!(take_guarded(&mut pieces).is_empty());
        assert_eq!(pieces.len(), 1);
    }

    /// A range longer than a chunk is asked a chunk at a time and every chunk's blocks are noted (a view of 300 blocks).
    #[test]
    fn a_range_longer_than_a_chunk_is_asked_in_chunks_and_all_of_it_is_noted() {
        let _asking = ASKING_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _forced = Forced::on(true);
        let pages = GUARD_AHEAD_CHUNK * 2 + 44;
        let mut view = View::new(pages);
        for page in (0..pages).step_by(7) {
            view.write(page, 0);
        }
        let all = view.bytes((0, pages));
        let asked_before = GA[GA_ASKED].load(std::sync::atomic::Ordering::Relaxed);
        ask_once_end();
        ask_into(&[all], false, 0);
        assert_eq!(GA[GA_ASKED].load(std::sync::atomic::Ordering::Relaxed) - asked_before, 1, "one range, asked in three chunks");
        for page in (0..pages).step_by(7) {
            assert!(journal_written(view.base / PAGE + page) > 0, "block {page} is noted");
            assert!(block_published(view.base / PAGE + page), "block {page} is published");
        }
        // (A block nobody ever wrote was never noted, so it is not published: the range is not published whole.)
        assert!(!published(all.0, all.1));
        ask_once_end();
    }
}

//! WATCH2: view memory the title writes every frame, tracked by the kernel's dirty bit instead of by faults.
//!
//! The title's memory that is mapped as views of one pagefile section (the pages of `XMemMapPhysicalPages`) cannot be
//! write-watched by Windows, so a copy of it leaves each 64 KiB block read-only and the title's first write to the block
//! faults (`super::install`): 316-480 faults a frame, most of them waiting for a stripe of the guards, in nearly the same
//! blocks every frame. Private memory (`VirtualAlloc2` with `MEM_WRITE_WATCH`) is tracked with no fault at all, to the 4 KiB
//! page, and Windows takes such memory in place of a placeholder (probe `tools/probes/ww.rs`).
//!
//! The runtime (`victory-hle` xmem) therefore makes private, in place of their views, runs of blocks that the title writes
//! every frame and whose physical pages are shown nowhere else (an alias needs shared memory, which only a section is), and
//! tells us ([`title_memory_private`]): from then on those blocks are asked about as any private memory is, one kernel
//! asking for each run, and the guards never touch them. The runtime puts a run back to views when the title maps one of its
//! pages elsewhere or unmaps part of it ([`title_memory_unprivate`]).
//!
//! Nothing is missed:
//! - a block that changes hands is counted written at the next asking (the new private memory is written whole by the copy
//!   that fills it, and the dirty bits are not reset after it; a block put back to views is made not clean as any remapped
//!   block is), so what the title wrote before the change and was not yet asked about is told;
//! - the change is made with the title's accesses to the range held back (`super::came_back`) and the readers of title
//!   memory in place held off (the runtime's `Remapping`), so no write lands in the old memory after its content was
//!   copied;
//! - a range that holds both kinds is asked about in segments ([`writes_mixed`]): the kernel for a run, the guards for the
//!   rest, and every page either finds is noted in the journal in one asking; if the kernel refuses a run (it is gone) all of
//!   its pages are told written.
//!
//! `VICTORY_WATCH2=<n>`: 0 and unset off (and live in the A/B: off puts every run back to views), 1 on with a block counting as
//! hot after 3 frames in a row of faults, n >= 2 after n.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

use super::{Asking, BLOCK, Blocks, KERNEL_PAGE, PAGE, WHOLE, kernel_written};

/// The blocks that are private memory (a run of them is one allocation).
pub(super) static PRIVATE: Blocks = Blocks::new();

/// The runs, first block to the block past the last.
static RUNS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());

/// Blocks that faulted in enough frames in a row, for the promoter to look at.
pub(super) static CANDIDATES: Blocks = Blocks::new();

/// What the runtime is asked to do, and what it did.
pub trait PrivateBacker: Sync + Send {
    /// Makes private the runs around these blocks (block numbers) that can be; the number of blocks made private.
    fn promote(&self, blocks: &[usize]) -> usize;
    /// Puts every run back to views; the number of runs.
    fn demote_all(&self) -> usize;
}

static BACKER: OnceLock<&'static dyn PrivateBacker> = OnceLock::new();

/// Counters, since the start: runs made, runs given back, blocks in them; kernel askings of runs, pages they found
/// written, askings the kernel refused (all told written); candidates seen; faults on blocks with other views and
/// without; blocks the runtime could not make private (why: alias, small, held, other).
pub(super) static COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

mod count {
    pub(super) const MADE: usize = 0;
    pub(super) const GIVEN: usize = 1;
    pub(super) const ASKS: usize = 2;
    pub(super) const FOUND: usize = 3;
    pub(super) const REFUSED: usize = 4;
    pub(super) const CANDIDATES: usize = 5;
    pub(super) const FAULT_ALIASED: usize = 6;
    pub(super) const FAULT_PLAIN: usize = 7;
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) const ASK_US: usize = 8;
    /// Blocks of the descriptor heaps named to the runtime (`VICTORY_HEAP_PRIVATE`), and those it made private.
    pub(super) const HEAP_ASKED: usize = 9;
    pub(super) const HEAP_MADE: usize = 10;
}

fn tally(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

#[cfg(test)]
thread_local! {
    /// [`level`], for what this thread does.
    pub(super) static LEVEL_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `VICTORY_WATCH2`: 0 off; 1 on, 3 frames in a row; n on, n frames (at most 64). Live in the A/B.
pub(crate) fn level() -> u64 {
    #[cfg(test)]
    {
        LEVEL_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        crate::ab::live_value!("VICTORY_WATCH2", u64, |v| v
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(64))
    }
}

#[cfg(test)]
thread_local! {
    /// [`heap_on`], for what this thread asks.
    pub(super) static HEAP_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_HEAP_PRIVATE` (on by default since integ46f; `=0` turns it off): the placed shader-visible descriptor heaps are named to the runtime when they are made (and
/// again when a run of theirs was put back), without waiting for their blocks to fault in three frames in a row, so that
/// the kernel's dirty bit and not a write fault tells the heap-sync rounds what the title wrote. Live in the A/B.
pub(crate) fn heap_on() -> bool {
    #[cfg(test)]
    {
        HEAP_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        heap_switch()
    }
}

/// The state of `VICTORY_HEAP_PRIVATE` itself (on unless `=0`; live in the A/B: the A phase is off), for [`heap_on`] and for
/// the line that says what is on by default.
pub(crate) fn heap_switch() -> bool {
    crate::ab::live_flag_on!("VICTORY_HEAP_PRIVATE")
}

/// Whether the switch can ever be on: on by default, so unless the environment says `VICTORY_HEAP_PRIVATE=0` (and
/// `VICTORY_WATCH2` does not ask for the runs) or the A/B names it.
fn possible() -> bool {
    possible_with(
        std::env::var_os("VICTORY_WATCH2").as_deref(),
        std::env::var_os("VICTORY_HEAP_PRIVATE").as_deref(),
    ) || ab_names_it()
}

fn possible_with(watch2: Option<&std::ffi::OsStr>, heap_private: Option<&std::ffi::OsStr>) -> bool {
    watch2.is_some_and(|v| v != "0") || crate::ab::on_unless_zero(heap_private)
}

fn ab_names_it() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::ab::bit("VICTORY_WATCH2").is_some()
            || crate::ab::bit("VICTORY_HEAP_PRIVATE").is_some()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// The blocks of the placed shader-visible descriptor heaps: which faults and which askings are the heaps'. Read without a
/// lock by the handler (the census) and by the log.
pub(super) static HEAP_BLOCKS: Blocks = Blocks::new();

/// The most blocks of a heap that are named (256 MiB: a heap of the console's is a few tens of MiB).
const HEAP_MAX_BLOCKS: usize = 4096;

/// A placed shader-visible heap that wants its blocks to be private memory, and when it is looked at next.
struct Wanted {
    first: usize,
    last: usize,
    next: std::time::Instant,
    /// Looks in a row that made nothing (the rest between looks grows with it).
    idle: u32,
}

static WANTED: std::sync::Mutex<Vec<Wanted>> = std::sync::Mutex::new(Vec::new());

/// A placed shader-visible descriptor heap was made over `[start, end)` of title memory.
pub(crate) fn heap_created(start: usize, end: usize) {
    let (first, last) = (
        start / BLOCK,
        end.div_ceil(BLOCK).min(start / BLOCK + HEAP_MAX_BLOCKS),
    );
    if first >= last {
        return;
    }
    for block in first..last {
        HEAP_BLOCKS.insert(block);
    }
    // (Listed whether the switch is on or not: it is live, and the thread reads the list when it looks.)
    WANTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Wanted {
            first,
            last,
            next: std::time::Instant::now(),
            idle: 0,
        });
}

/// The heap over `[start, end)` is gone. (Its blocks stay private if they are: the runtime puts them back when the title
/// maps or unmaps one of their pages, as for any run.)
pub(crate) fn heap_dropped(start: usize, end: usize) {
    let (first, last) = (
        start / BLOCK,
        end.div_ceil(BLOCK).min(start / BLOCK + HEAP_MAX_BLOCKS),
    );
    if first >= last {
        return;
    }
    let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = wanted
        .iter()
        .position(|w| w.first == first && w.last == last)
    {
        wanted.swap_remove(at);
    }
    // (Another heap in the same blocks keeps them in the census.)
    for block in first..last {
        if !wanted.iter().any(|w| (w.first..w.last).contains(&block)) {
            HEAP_BLOCKS.remove(block);
        }
    }
}

/// One look at the heaps that want to be private: the blocks of each that are not are named to the runtime. A heap that was
/// made all private is looked at again in a second (a run is put back when the title maps its pages elsewhere), one
/// the runtime could not make any of (its pages are shown elsewhere, not mapped yet) after longer and longer, up to ten.
/// The number of blocks made private.
pub(super) fn promote_heaps(backer: &dyn PrivateBacker, now: std::time::Instant) -> usize {
    if !heap_on() {
        return 0;
    }
    let due: Vec<(usize, usize)> = WANTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|w| w.next <= now)
        .map(|w| (w.first, w.last))
        .collect();
    let mut made = 0;
    for (first, last) in due {
        let missing: Vec<usize> = (first..last)
            .filter(|&block| !PRIVATE.contains(block))
            .collect();
        let got = if missing.is_empty() {
            0
        } else {
            backer.promote(&missing)
        };
        if !missing.is_empty() {
            tally(count::HEAP_ASKED, missing.len() as u64);
            tally(count::HEAP_MADE, got as u64);
        }
        made += got;
        let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = wanted
            .iter_mut()
            .find(|w| w.first == first && w.last == last)
        {
            w.idle = if got == 0 && !missing.is_empty() {
                w.idle + 1
            } else {
                0
            };
            let rest_ms = if missing.is_empty() {
                1000
            } else if got == 0 {
                (500u64 << w.idle.min(5)).min(10_000)
            } else {
                100
            };
            w.next = now + std::time::Duration::from_millis(rest_ms);
        }
    }
    made
}

/// Whether `block` is one of a placed shader-visible descriptor heap's (a census of the faults).
#[cfg(feature = "diagnostics")]
pub(super) fn is_heap_block(block: usize) -> bool {
    HEAP_BLOCKS.contains(block)
}

/// The heaps, the blocks they are made of, and how many of them are private now.
#[cfg(feature = "diagnostics")]
fn heap_blocks_now() -> (usize, usize, usize) {
    let wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    let (mut heaps, mut blocks, mut private) = (0, 0, 0);
    for w in wanted.iter() {
        heaps += 1;
        blocks += w.last - w.first;
        private += (w.first..w.last).filter(|&b| PRIVATE.contains(b)).count();
    }
    (heaps, blocks, private)
}

/// Frames in a row a block must have faulted in before it is a candidate.
fn streak_wanted() -> u32 {
    match level() {
        0 | 1 => super::HOT_STREAK,
        n => n as u32,
    }
}

/// A write fault opened `block` (its [`super::HOTRUN`] entry is `entry` now): a candidate once it did so in each of the
/// last frames. Called from the handler of a title thread: nothing but a few atomic operations.
pub(super) fn consider(block: usize, entry: u32, frame: u64) {
    if level() == 0 || PRIVATE.contains(block) || BACKER.get().is_none() {
        return;
    }
    let f = frame.wrapping_add(1) as u32 & super::HOT_FRAME_MASK;
    if (entry & 0xFF) >= streak_wanted()
        && (f.wrapping_sub(entry >> 8) & super::HOT_FRAME_MASK) <= 1
        && CANDIDATES.insert(block)
    {
        tally(count::CANDIDATES, 1);
    }
}

/// A write fault of the title opened `block`, which had other views (`aliased`) or not: the census of what faults.
pub(super) fn fault(aliased: bool) {
    tally(
        if aliased {
            count::FAULT_ALIASED
        } else {
            count::FAULT_PLAIN
        },
        1,
    );
}

/// The runtime's way to make runs private and put them back; starts the thread that asks for it.
pub fn set_private_backer(backer: &'static dyn PrivateBacker) {
    if BACKER.set(backer).is_err() || !possible() {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("victory-watch2".into())
        .spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                // (The descriptor heaps first: nothing waits for a run, and the heap-sync rounds read them.)
                let heaps = heap_on();
                if heaps {
                    promote_heaps(backer, std::time::Instant::now());
                }
                if level() == 0 {
                    // (Runs stand while the heaps' switch is on: they are put back with both off.)
                    if !heaps && !RUNS.read().unwrap_or_else(|e| e.into_inner()).is_empty() {
                        backer.demote_all();
                    }
                    let stale: Vec<usize> = CANDIDATES.range(..).collect();
                    stale.into_iter().for_each(|block| {
                        CANDIDATES.remove(block);
                    });
                    continue;
                }
                let blocks: Vec<usize> = CANDIDATES.range(..).take(8192).collect();
                if blocks.is_empty() {
                    continue;
                }
                for &block in &blocks {
                    CANDIDATES.remove(block);
                }
                backer.promote(&blocks);
            }
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "the thread that makes hot view memory private did not start");
    }
}

/// Whether any block of `[first, last)` is private memory.
pub(super) fn any(first: usize, last: usize) -> bool {
    PRIVATE.0.any(first, last)
}

/// Blocks in private runs now.
#[cfg(feature = "diagnostics")]
pub(crate) fn blocks_now() -> usize {
    RUNS.read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(a, b)| b - a)
        .sum()
}

/// The runtime made `[at, at + len)` private memory (a whole run, one allocation, write-watched, filled with what the
/// views showed, the dirty bits as the fill left them) while it holds the change of mapping ([`super::Remapping`]).
pub fn title_memory_private(at: usize, len: usize) {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if first >= last {
        return;
    }
    {
        let g = super::guards_for(first, last, false);
        for block in first..last {
            g.protected.remove(block);
            g.clean.remove(block);
            g.absent.remove(block);
            g.held.remove(block);
            g.aliased.remove(block);
            g.foreign.remove(block);
            super::unpublish(block);
            super::PROTECTED.clear(block);
        }
    }
    RUNS.write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(first, last);
    for block in first..last {
        PRIVATE.insert(block);
    }
    tally(count::MADE, 1);
}

/// The runtime is about to put the private run at `[at, at + len)` back to views (or free it): what the title wrote in it
/// since it was last asked about is told written now, and the blocks are private no more.
pub fn title_memory_unprivate(at: usize, len: usize) {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if first >= last {
        return;
    }
    let _range = Asking::hold(first, last);
    let found = private_written(first, last);
    if !found.is_empty() {
        let mut j = super::journal_mut();
        let now = super::next_asking();
        for &(page, parts) in &found {
            j.note(page, parts, now);
        }
    }
    {
        let mut runs = RUNS.write().unwrap_or_else(|e| e.into_inner());
        let inside: Vec<usize> = runs.range(first..last).map(|(&a, _)| a).collect();
        inside.into_iter().for_each(|a| {
            runs.remove(&a);
        });
    }
    for block in first..last {
        PRIVATE.remove(block);
    }
    tally(count::GIVEN, 1);
}

/// Splits `[first, last)` into segments in order, each a part of one private run (`true`) or no private block (`false`).
pub(super) fn segments(first: usize, last: usize) -> Vec<(bool, usize, usize)> {
    let runs = RUNS.read().unwrap_or_else(|e| e.into_inner());
    let mut inside: Vec<(usize, usize)> = runs
        .range(..last)
        .rev()
        .take_while(|(_, past)| **past > first)
        .map(|(&a, &b)| (a.max(first), b.min(last)))
        .collect();
    inside.reverse();
    let mut out = Vec::with_capacity(2 * inside.len() + 1);
    let mut at = first;
    for (a, b) in inside {
        if at < a {
            out.push((false, at, a));
        }
        out.push((true, a, b));
        at = b;
    }
    if at < last {
        out.push((false, at, last));
    }
    out
}

/// The pages of the private blocks `[first, last)` the kernel says were written since it was last asked, with their parts;
/// every page of them, whole, if the kernel refuses (the memory is gone or is not what it was): told written is never
/// wrong. The caller holds the range.
fn private_written(first: usize, last: usize) -> Vec<(usize, u16)> {
    let mut pages = Vec::new();
    for (private, a, b) in segments(first, last) {
        if !private {
            continue;
        }
        private_run_written(a, b, &mut pages);
    }
    pages
}

/// What [`private_written`] does for one segment of private blocks `[a, b)` it was given by [`segments`]: the pages found
/// are pushed onto `pages`.
fn private_run_written(a: usize, b: usize, pages: &mut Vec<(usize, u16)>) {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    match kernel_written(a, b) {
        Some(found) => {
            tally(count::ASKS, 1);
            tally(count::FOUND, found.iter().map(|f| f.1.count_ones() as u64).sum());
            pages.extend(found);
        }
        None => {
            tally(count::REFUSED, 1);
            pages.extend((a..b).map(|page| (page, WHOLE)));
        }
    }
    #[cfg(feature = "diagnostics")]
    tally(count::ASK_US, started.elapsed().as_micros() as u64);
}

/// [`super::writes_with`] for a range that has private blocks in it, held by the caller: the kernel is asked about each
/// run, the guards about the blocks between, and everything found is noted in the journal in one asking. A range that has
/// blocks neither kind can answer for (`guarded` false and a view; memory that is not the title's) is answered `None` after
/// the pages found are noted, as an asking that found nothing it could use is not allowed to lose them.
pub(super) fn writes_mixed(
    first: usize,
    last: usize,
    guarded: bool,
    list: bool,
) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut pages: Vec<(usize, u16)> = Vec::new();
    let mut guarded_pages: Vec<usize> = Vec::new();
    let mut unwatched = false;
    for (private, a, b) in segments(first, last) {
        if private {
            if crate::lane14::lean() {
                // (`[a, b)` is a segment of one private run: `private_written` would cut it out again, with the lock of the
                // runs, two vectors and a walk of the table, and find itself.)
                private_run_written(a, b, &mut pages);
            } else {
                pages.extend(private_written(a, b));
            }
            continue;
        }
        let refused = guarded && super::light() && super::PROTECTED.any(a, b);
        match if refused { None } else { kernel_written(a, b) } {
            Some(found) => pages.extend(found),
            None if !guarded => unwatched = true,
            None => match super::guard(a * PAGE, b * PAGE) {
                Some(found) => {
                    guarded_pages.extend(&found);
                    pages.extend(found.into_iter().map(|page| (page, WHOLE)));
                }
                None => unwatched = true,
            },
        }
    }
    let of = |j: &super::Journal| -> Vec<(usize, u64)> {
        if list {
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect()
        } else {
            Vec::new()
        }
    };
    let answer = if pages.is_empty() {
        let j = super::journal();
        (super::next_asking(), of(&j))
    } else {
        let mut j = super::journal_mut();
        let now = super::next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        (now, of(&j))
    };
    // (Noted: what the guards made clean of it is known by its bits from now on.)
    if !guarded_pages.is_empty() && super::light() {
        super::publish(&guarded_pages);
    }
    (!unwatched).then_some(answer)
}

/// A line for the log of a diagnostics build, per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn lines(frames: f64) -> Vec<String> {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let blocks = blocks_now();
    let (views, pages, twice, mut by) = crate::inplace::census();
    let faults = (c[count::FAULT_ALIASED] + c[count::FAULT_PLAIN]).max(1) as f64;
    by.truncate(6);
    let _ = frames;
    let (heaps, heap_blocks, heap_private) = heap_blocks_now();
    vec![format!(
        "hot view memory made private (VICTORY_WATCH2={}), since the start: {} runs made, {} given back, {} blocks private now ({} MiB); kernel askings of runs {} ({} 4 KiB pages found written, {} refused and told whole, {:.1} us each); candidates {}; faults of the title on blocks with another view {:.0}%; the views now: {} views, {} physical pages shown, {} shown at more than one address (by number of views: {:?}); \
         descriptor heaps (VICTORY_HEAP_PRIVATE={}): {} placed shader-visible heaps of {} blocks, {} of them private now, {} blocks named to the runtime and {} made",
        level(),
        c[count::MADE],
        c[count::GIVEN],
        blocks,
        blocks * BLOCK >> 20,
        c[count::ASKS],
        c[count::FOUND],
        c[count::REFUSED],
        c[count::ASK_US] as f64 / c[count::ASKS].max(1) as f64,
        c[count::CANDIDATES],
        100.0 * c[count::FAULT_ALIASED] as f64 / faults,
        views,
        pages,
        twice,
        by,
        u8::from(heap_on()),
        heaps,
        heap_blocks,
        heap_private,
        c[count::HEAP_ASKED],
        c[count::HEAP_MADE],
    )]
}

const _: () = assert!(PAGE == BLOCK && KERNEL_PAGE == 4096);

/// Every other thread of the process, suspended until this is dropped: what the runtime needs to put private memory in place
/// of a placeholder and fill it before any thread can touch the empty pages (a thread that arrives between the two, with no
/// fault to hold it, reads zeros and has its writes overwritten by the fill).
///
/// Between [`freeze_others`] and the drop the caller does no allocation and takes no lock (a suspended thread may hold the
/// heap's or ours): raw system calls and copies of bytes already looked up.
pub struct Frozen {
    /// The threads' handles and whether each was suspended (all are closed at the drop).
    threads: Vec<(*mut std::ffi::c_void, bool)>,
}

// SAFETY: handles of threads of this process, used by the thread that made this.
unsafe impl Send for Frozen {}

/// Suspends every other thread of the process. `None` if one that exists could not be (it is let go again).
pub fn freeze_others() -> Option<Frozen> {
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_ACCESS_DENIED, GetLastError, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread,
        THREAD_SUSPEND_RESUME,
    };
    // SAFETY: plain queries of this process.
    let (pid, me) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
    let mut ids: Vec<u32> = Vec::new();
    // Twice: a thread made while the first was read is in the second. (A snapshot of threads fails now and then, with
    // ERROR_BAD_LENGTH, when the threads change while it is made: it is made again.)
    for _ in 0..2 {
        let mut tries = 0;
        loop {
            // SAFETY: a snapshot of the system's threads, closed below; the entry is plain data with its size set.
            let done = unsafe {
                let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                if snapshot == INVALID_HANDLE_VALUE {
                    false
                } else {
                    let mut entry: THREADENTRY32 = std::mem::zeroed();
                    entry.dwSize = size_of::<THREADENTRY32>() as u32;
                    let mut more = Thread32First(snapshot, &mut entry) != 0;
                    while more {
                        if entry.th32OwnerProcessID == pid && entry.th32ThreadID != me {
                            ids.push(entry.th32ThreadID);
                        }
                        more = Thread32Next(snapshot, &mut entry) != 0;
                    }
                    CloseHandle(snapshot);
                    true
                }
            };
            if done {
                break;
            }
            tries += 1;
            if tries >= 20 {
                return None;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    ids.sort_unstable();
    ids.dedup();
    let mut frozen = Frozen {
        threads: Vec::with_capacity(ids.len()),
    };
    for id in ids {
        // SAFETY: a thread of this process, opened to suspend it; one that ended meanwhile is not there.
        let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, id) };
        if handle.is_null() {
            // SAFETY: plain.
            if unsafe { GetLastError() } == ERROR_ACCESS_DENIED {
                return None;
            }
            continue;
        }
        frozen.threads.push((handle, false));
    }
    // From here no allocation and no lock until the drop.
    let mut refused = false;
    for (handle, suspended) in &mut frozen.threads {
        // SAFETY: handles opened above.
        if unsafe { SuspendThread(*handle) } == u32::MAX {
            // SAFETY: plain.
            refused |= unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        } else {
            *suspended = true;
        }
    }
    if refused {
        for (handle, suspended) in &frozen.threads {
            // SAFETY: handles opened above.
            unsafe {
                if *suspended {
                    ResumeThread(*handle);
                }
                CloseHandle(*handle);
            }
        }
        frozen.threads.clear();
        return None;
    }
    Some(frozen)
}

impl Drop for Frozen {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::ResumeThread;
        for (handle, suspended) in &self.threads {
            // SAFETY: handles opened by [`freeze_others`].
            unsafe {
                if *suspended {
                    ResumeThread(*handle);
                }
                CloseHandle(*handle);
            }
        }
    }
}

#[cfg(test)]
mod default_tests {
    use std::ffi::OsStr;

    /// `VICTORY_HEAP_PRIVATE` is on unless its variable is `0` (it won its screen: LEV43-SCR, TITLE4-A1; integ46f).
    #[test]
    fn the_private_heaps_are_on_by_default_and_off_with_zero() {
        assert!(super::possible_with(None, None));
        assert!(super::possible_with(None, Some(OsStr::new("1"))));
        assert!(!super::possible_with(None, Some(OsStr::new("0"))));
        // (`VICTORY_WATCH2` asks for the runs even with the heaps off.)
        assert!(super::possible_with(Some(OsStr::new("1")), Some(OsStr::new("0"))));
        // (The tests run with the variable unset and no A/B list: the switch reads its default.)
        if std::env::var_os("VICTORY_HEAP_PRIVATE").is_none() && std::env::var_os("VICTORY_AB").is_none() {
            assert!(super::heap_switch());
        }
    }
}

mod alias;
mod check1;
mod dirty;
mod dirty3;

use super::Batch;
use crate::shadow::Shadow;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
    VirtualAlloc,
};

pub(super) const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// Title memory for the tests (never given back: copies of it stay in
/// the guards): write-watched, or a view of a section.
pub(super) fn title(len: usize, view: bool) -> usize {
    // SAFETY: plain allocations.
    let at = unsafe {
        if view {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            // As the runtime tells of it.
            crate::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::title_memory_view(at, len, section as usize, 0);
            at
        } else {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
        }
    };
    assert_ne!(at, 0);
    if WHOLE.with(|w| w.get()) {
        // (`VICTORY_REFRESH_WHOLE` for the copies of this memory: the refreshes run on other threads, so the memory is named.)
        crate::refresh4::force_range(at, len);
    }
    at
}

thread_local! {
    /// Whether the title memory this thread's test makes (`title`) has the refreshes of its copies take whole pages
    /// (`VICTORY_REFRESH_WHOLE`).
    pub(super) static WHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `test` with the title memory it makes refreshed by whole pages, whichever way it ends.
pub(super) fn in_whole(test: impl FnOnce()) {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            WHOLE.with(|w| w.set(false));
        }
    }
    let _back = Back;
    WHOLE.with(|w| w.set(true));
    test();
}

/// Title memory of `blocks` pages in a placeholder, one view to a page,
/// and every fourth page not there: as a title that streams has it.
fn with_holes(blocks: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
        VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a placeholder and a section of our own.
    unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            blocks * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(at, 0);
        let len = blocks * PAGE;
        let section =
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
        for block in (0..blocks).filter(|b| b % 4 != 3) {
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
            crate::title_memory_remapped(to, PAGE);
        }
        at
    }
}

pub(super) fn memory(len: usize) -> *mut u8 {
    // SAFETY: a plain allocation.
    unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
}

pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// One submission at a time, as the lane prepares them (the asking is one for the process): the lock of every test that asks
/// (`watch::ASKING_TESTS`).
pub(super) use crate::watch::ASKING_TESTS as ONE;

/// Prepares as a submission does: one asking for all the ranges, the
/// refreshes in several flushes, the asking's end.
pub(super) fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
    crate::watch::ask_once(&asked);
    let front = FRONT.with(|f| f.get());
    let mut batch = Batch::default();
    let mut pass = None;
    if crate::dirtylane::acting() {
        if crate::dirtylane::stage3() {
            // With the lane deciding by copy number (`VICTORY_DIRTY_LANE=3`, on this thread): the front flush of the submission as the
            // pass over its steps makes it; the copies the lane leaves out whole have no span and what is ahead for each is the hull
            // of its refreshes, which the steps below find by the copy's number.
            pass = Some(front_by_pass(&mut batch, ranges, None));
        } else {
            // With the lane driven by the pages written acting (`VICTORY_DIRTY_LANE=2`, on this thread): the front flush of the
            // submission, whose spans a copy's record says clean are left out of it and not refreshed by the steps below, which
            // find them among what is ahead.
            let spans: Vec<_> = ranges.iter().map(|(shadow, at, len)| (shadow.clone(), *at, *at + *len)).collect();
            for (shadow, from, to) in &spans {
                batch.put_ahead(Arc::as_ptr(shadow) as usize, *from, *to);
            }
            batch.front = true;
            batch.front_go(spans, Vec::new(), None, false);
        }
    }
    for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
        if front {
            // (As the lane's: the refreshes in front of the steps, the prune across the kept threads and the lines ahead.)
            let spans = part.iter().map(|(shadow, at, len)| (shadow.clone(), *at, *at + *len)).collect();
            Batch::new(true).front_go(spans, Vec::new(), None, false);
            continue;
        }
        for (shadow, at, len) in part {
            add_step(&mut batch, pass.as_ref(), shadow, *at, *len);
        }
        batch.flush();
    }
    crate::watch::ask_once_end();
}

/// The front flush of a submission whose steps are `ranges` (refreshes of a copy: address, length) and, if `copy`, a title copy of
/// that many bytes to that address, as `Batch::refresh_front_pass` makes it from the pass over the lists (`VICTORY_ONE_PASS`).
/// The pass is given back: the steps that follow ask what is ahead by the copy's number in it ([`add_step`]).
fn front_by_pass(
    batch: &mut Batch,
    ranges: &[(Arc<Shadow>, usize, usize)],
    copy: Option<(usize, usize)>,
) -> super::onepass::Pass {
    let mut steps: Vec<super::Step> = ranges
        .iter()
        .map(|(shadow, at, len)| super::Step::Refresh(shadow.clone(), *at, *len))
        .collect();
    if let Some((dst, len)) = copy {
        steps.push(super::Step::Copy(dst, 0x1000, len));
    }
    let mut pass = super::onepass::Pass::default();
    pass.add(&[steps]);
    batch.refresh_front_pass(&mut pass, &[]);
    pass
}

/// A step that refreshes `[at, at + len)` of `shadow`: by the copy's number in the pass if the front flush was made by one.
fn add_step(batch: &mut Batch, pass: Option<&super::onepass::Pass>, shadow: &Arc<Shadow>, at: usize, len: usize) {
    match pass.and_then(|pass| pass.copies.iter().position(|c| Arc::ptr_eq(c, shadow))) {
        Some(number) => batch.add_at(number, shadow, at, len),
        None => batch.add(shadow, at, len),
    }
}

thread_local! {
    /// Whether this thread's [`submission`]s refresh in front, by `Batch::front_go`, as the lane does, with the prune across
    /// threads from two spans on and the lines of the spans ahead asked for (`VICTORY_REFRESH_PRUNE`, `VICTORY_REFRESH_PREFETCH`).
    static FRONT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// DLANE1: the lane reads the pages a dirty copy's ledger holds from its record (`VICTORY_DIRTY_MASK`) on this thread; undone, also by a
/// panic.
struct MaskOn;

impl MaskOn {
    fn on() -> MaskOn {
        crate::dirtylane::force_mask(Some(true));
        MaskOn
    }
}

impl Drop for MaskOn {
    fn drop(&mut self) {
        crate::dirtylane::force_mask(None);
    }
}

/// Runs `test` with the submissions of this thread refreshing as in [`FRONT`] says, whichever way it ends.
fn in_front(test: impl FnOnce()) {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            FRONT.with(|f| f.set(false));
            crate::refresh3::force(None, false);
        }
    }
    let _back = Back;
    FRONT.with(|f| f.set(true));
    crate::refresh3::force(Some(2), true);
    test();
}

/// Whatever is written where, by the title or by us, and whichever
/// copies (of both kinds of memory, over one another, none on a page
/// line) are refreshed in which ranges: a refreshed range holds what
/// title memory holds.
#[test]
fn refreshed_ranges_hold_title_memory() {
    // SAFETY (all blocks): title memory and copies of the test's own,
    // written by this thread and, in `Batch::flush`, by the threads that
    // refresh, which are done when it returns.
    let mut random = Random(0x1234_5678_9ABC_DEF1);
    const LEN: usize = 24 * PAGE;
    let regions = [title(LEN, false), title(LEN, true)];
    let mut copies = Vec::new();
    for &region in &regions {
        for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
            let data = memory(to - from);
            copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
        }
    }
    let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
    for round in 0..600 {
        for _ in 0..random.below(4) {
            let at = regions[random.below(2)] + random.below(LEN - 64);
            let n = 1 + random.below(60);
            if random.below(3) == 0 {
                // What shaders wrote.
                let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                Shadow::put(at, &was, &now);
                assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                continue;
            }
            for i in 0..n {
                unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
            }
        }
        let mut ranges = Vec::new();
        for (shadow, _) in &copies {
            if random.below(3) == 0 {
                continue;
            }
            let (start, len) = shadow.span();
            let (start, len) = (start as usize, len as usize);
            // Often the range of the time before, as a list's is.
            let from = if random.below(2) == 0 { 0 } else { random.below(len) };
            let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
            ranges.push((shadow.clone(), start + from, n));
        }
        if ranges.is_empty() {
            continue;
        }
        let flushes = 1 + random.below(3);
        submission(&ranges, flushes);
        for (shadow, at, n) in &ranges {
            let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
            let start = shadow.span().0 as usize;
            let same = unsafe {
                std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
            };
            assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
        }
    }
}

/// A submission's refreshes and title copies in a random order (`Batch::flush_over`, `VICTORY_KEPT_PARTIAL_FLUSH`): a
/// title copy does first only the pending refreshes that read a page it writes, and the others stay pending. Each range a
/// refresh was added for holds, at the end, the title memory of the moment the whole flush (every pending refresh at every
/// copy) would have read it; what is left pending after a copy is exactly the copies whose pending range shares no page
/// with it, in the order they were, with a table that says where each is; the end's flush leaves none; and nothing waits
/// for what does not come (the test ends: the flushes join their jobs on the kept threads, `wide_each_by_copy_by`).
#[test]
fn a_title_copy_flushes_only_the_refreshes_of_its_pages() {
    const LEN: usize = 24 * PAGE;
    let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let mut random = Random(0xC0FF_EE00_1234_5678);
    let region = title(LEN, false);
    let mut copies = Vec::new();
    for from in [0, 2 * PAGE + 100, 5 * PAGE, 9 * PAGE + 4000, 13 * PAGE, 15 * PAGE + 17, 17 * PAGE + 9, 20 * PAGE, 22 * PAGE + 7] {
        let len = (PAGE / 2 + random.below(PAGE)).min(LEN - from);
        let data = memory(len);
        copies.push((Shadow::unbacked((region + from) as u64, data, len as u64, false), data));
    }
    let key = |shadow: &Arc<Shadow>| Arc::as_ptr(shadow) as usize;
    let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
    enum Op {
        Add(usize, usize, usize),
        Copy(usize, usize),
    }
    let (mut left_pending, mut copies_done) = (0usize, 0usize);
    for round in 0..rounds {
        // What the title wrote before the submission.
        for _ in 0..random.below(4) {
            let at = region + random.below(LEN - 64);
            for i in 0..1 + random.below(60) {
                unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
            }
        }
        let mut ops = Vec::new();
        for _ in 0..4 + random.below(12) {
            if random.below(3) < 2 {
                let c = random.below(copies.len());
                let (start, len) = copies[c].0.span();
                let (start, len) = (start as usize, len as usize);
                let from = if random.below(2) == 0 { 0 } else { random.below(len) };
                let n = if random.below(2) == 0 { len - from } else { 1 + random.below((len - from).min(3000)) };
                ops.push(Op::Add(c, start + from, n));
            } else {
                let big = random.below(4) == 0;
                let n = 1 + random.below(if big { 20_000 } else { 300 });
                ops.push(Op::Copy(region + random.below(LEN - n), n));
            }
        }
        let asked: Vec<(usize, usize)> = ops
            .iter()
            .filter_map(|op| match op {
                Op::Add(c, at, n) if !copies[*c].0.unwatched() => Some((*at, at + n)),
                _ => None,
            })
            .collect();
        for partial in [false, true] {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            crate::watch::ask_once(&asked);
            let mut batch = Batch::default();
            // The whole flush: what each copy's refresh reads, and when it would have (at the next copy, or the end).
            let mut waiting: Vec<(usize, usize, usize)> = Vec::new();
            let mut want: Vec<(usize, usize, usize, Vec<u8>)> = Vec::new();
            // The partial flush: what is pending, by copy, from the lowest byte to the highest.
            let mut pending: Vec<(usize, usize, usize)> = Vec::new();
            for op in &ops {
                match *op {
                    Op::Add(c, at, n) => {
                        batch.add(&copies[c].0, at, n);
                        // (A copy's pending refreshes are one, from the lowest byte to the highest: what the batch reads.)
                        match waiting.iter_mut().find(|w| w.0 == c) {
                            Some(w) => {
                                let end = (w.1 + w.2).max(at + n);
                                w.1 = w.1.min(at);
                                w.2 = end - w.1;
                            }
                            None => waiting.push((c, at, n)),
                        }
                        match pending.iter_mut().find(|p| p.0 == c) {
                            Some(p) => (p.1, p.2) = (p.1.min(at), p.2.max(at + n)),
                            None => pending.push((c, at, at + n)),
                        }
                    }
                    Op::Copy(dst, n) => {
                        copies_done += 1;
                        for (c, at, n) in waiting.drain(..) {
                            want.push((c, at, n, (0..n).map(|i| byte(at + i)).collect()));
                        }
                        if partial {
                            batch.flush_over(dst, n);
                            batch.forget_ahead(None);
                            batch.textures.clear();
                            pending.retain(|p| !crate::host::waits::pages_overlap(p.1, p.2, dst, dst + n));
                            // (The order they were in.)
                            let now: Vec<(usize, usize, usize)> = batch
                                .refreshes
                                .iter()
                                .map(|(s, a, b)| (copies.iter().position(|c| Arc::ptr_eq(&c.0, s)).unwrap(), *a, *b))
                                .collect();
                            assert_eq!(now, pending, "round {round}: what is left pending after a copy of {dst:#x}+{n:#x}");
                            assert_eq!(batch.index.len(), batch.refreshes.len(), "the table says where each is");
                            for (i, (shadow, ..)) in batch.refreshes.iter().enumerate() {
                                assert_eq!(batch.index.get(&key(shadow)), Some(&i));
                            }
                            left_pending += batch.refreshes.len();
                        } else {
                            batch.title_written_at(dst, n);
                            assert!(batch.refreshes.is_empty(), "the whole flush leaves none");
                        }
                        for i in 0..n {
                            unsafe { ((dst + i) as *mut u8).write_volatile(random.below(256) as u8) };
                        }
                        crate::watch::wrote(dst, n);
                    }
                }
            }
            batch.flush();
            assert!(batch.refreshes.is_empty() && batch.index.is_empty());
            crate::watch::ask_once_end();
            for (c, at, n) in waiting.drain(..) {
                want.push((c, at, n, (0..n).map(|i| byte(at + i)).collect()));
            }
            let want_log = want.clone();
            // Each byte holds what the last refresh that covered it read, in the order of the whole flush.
            let mut expected: Vec<Vec<Option<u8>>> = copies.iter().map(|c| vec![None; c.0.span().1 as usize]).collect();
            for (c, at, n, bytes) in &want {
                let start = copies[*c].0.span().0 as usize;
                for i in 0..*n {
                    expected[*c][at - start + i] = Some(bytes[i]);
                }
            }
            for (c, bytes) in expected.iter().enumerate() {
                let start = copies[c].0.span().0 as usize;
                for (i, want) in bytes.iter().enumerate() {
                    if let Some(want) = want {
                        // SAFETY: the copy's memory, `bytes.len()` long; the refreshes are done.
                        let got = unsafe { copies[c].1.add(i).read_volatile() };
                        if got != *want {
                            let trace: Vec<String> = ops
                                .iter()
                                .map(|op| match *op {
                                    Op::Add(c, at, n) => format!("add {c} {:#x}+{n:#x}", at - region),
                                    Op::Copy(dst, n) => format!("copy {:#x}+{n:#x}", dst - region),
                                })
                                .collect();
                            let seen: Vec<String> = want_log
                                .iter()
                                .filter(|(wc, at, n, _)| *wc == c && (*at..at + n).contains(&(start + i)))
                                .map(|(_, at, n, bytes)| format!("{:#x}+{n:#x} read {}", at - region, bytes[start + i - at]))
                                .collect();
                            panic!(
                                "round {round}, partial {partial}: copy {c} at {:#x} holds {got}, want {want}, title now {}; read by {seen:?}; ops {trace:?}",
                                start + i - region,
                                byte(start + i)
                            );
                        }
                    }
                }
            }
        }
    }
    // (That it was tried: refreshes were left pending.)
    assert!(copies_done > 0 && left_pending > 0, "{copies_done} copies, {left_pending} refreshes left pending");
}

/// What a landing's patch does, in order ([`crate::shadow::patch`]): the copies over the block that were current for it
/// and were seen to take landed pages take the landed pages and are stamped with the note's number, so that their next
/// refresh reads nothing; a copy that was not seen to is left as it was; and a write of the title's after the note is
/// above the stamps and is taken as any other.
#[test]
fn a_landing_patches_the_copies_current_for_its_block_and_leaves_the_others() {
    use crate::land::{BLOCK, Notes, piece};
    assert!(crate::safecopy::on());
    const LEN: usize = 4 * PAGE;
    let region = title(LEN, true);
    let make = |from: usize, len: usize| {
        let data = memory(len);
        (Shadow::unbacked((region + from) as u64, data, len as u64, false), region + from, len, data as usize)
    };
    let copies = [make(0, LEN), make(PAGE / 2, 2 * PAGE + 100), make(0, LEN)];
    copies.iter().for_each(|c| crate::shadow::patch::register(&c.0));
    let ranges: Vec<_> = copies.iter().map(|c| (c.0.clone(), c.1, c.2)).collect();
    submission(&ranges, 1);
    copies[0].0.learn_now();
    copies[1].0.learn_now();
    let block = (region + PAGE) / BLOCK;
    // SAFETY (all blocks): the test's own memory.
    let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let same = |c: &(Arc<Shadow>, usize, usize, usize), from: usize, len: usize| bytes(c.3 + from - c.1, len) == bytes(from, len);
    // The card holds new dwords in the third 4 KiB page of the second block; the landing puts them in beside the guards.
    let mut held = vec![0u8; BLOCK];
    let mut now = held.clone();
    for i in (2 * 1024 + 3..3 * 1024).step_by(4) {
        now[i * 4..i * 4 + 4].copy_from_slice(&(0x1000 + i as u32).to_le_bytes());
    }
    let mut notes = Notes::default();
    unsafe { piece(region + PAGE, now.as_ptr(), held.as_mut_ptr(), &[(0, BLOCK)], true, &mut notes, std::ptr::null()) };
    notes.flush_with(true, 1);
    let (_, written) = crate::watch::writes(region, region + LEN, true).expect("a view");
    let write = written.iter().find(|w| w.0 == block).map_or(0, |w| w.1);
    assert!(write > 0, "the landing was noted ({written:?})");
    assert!(bytes(region + PAGE + 2 * 4096, 4096) == &now[2 * 4096..3 * 4096], "the landing put the bytes in");
    assert!(same(&copies[0], region + PAGE, PAGE), "the copy over all of it holds the block");
    assert!(same(&copies[1], region + PAGE, PAGE), "the copy over the middle holds the block");
    assert!(copies[0].0.stamp_of(block) >= write && copies[1].0.stamp_of(block) >= write, "stamped with the note: {write}");
    assert!(copies[2].0.stamp_of(block) < write, "a copy that was not seen to take landed pages is left for its refresh");
    assert!(!same(&copies[2], region + PAGE, PAGE), "and does not hold the bytes");
    // The title writes a dword after the note: above the stamps, taken as any write.
    // SAFETY: a dword of the view.
    unsafe { ((region + PAGE + 12) as *mut u32).write_volatile(0xFEED) };
    let (_, written) = crate::watch::writes(region, region + LEN, true).expect("a view");
    let after = written.iter().find(|w| w.0 == block).map_or(0, |w| w.1);
    assert!(after > copies[0].0.stamp_of(block), "the title's write is above the stamp ({after} against {})", copies[0].0.stamp_of(block));
    submission(&ranges, 1);
    for (i, c) in copies.iter().enumerate() {
        assert!(same(c, c.1, c.2), "copy {i} holds title memory after one more refresh");
    }
    assert_eq!(bytes(region + PAGE + 12, 4), 0xFEEDu32.to_le_bytes());
}

/// A copy in the card's memory, with the card's side and the sends to it
/// played by the test.
struct Carded {
    shadow: Arc<Shadow>,
    data: usize,
    start: usize,
    len: usize,
    /// The last send, the last send every fetch to come is behind, and
    /// the card's bytes: the queue's order is the order it is locked in.
    card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
    /// Whether a flight that writes it has not landed.
    flying: std::sync::atomic::AtomicBool,
    /// The dword of each eight its shaders write.
    class: usize,
}

impl Carded {
    fn new(start: usize, len: usize, class: usize) -> Carded {
        let data = memory(len);
        Carded {
            shadow: Shadow::unbacked(start as u64, data, len as u64, true),
            data: data as usize,
            start,
            len,
            card: std::sync::Mutex::new((0, 0, vec![0; len])),
            flying: std::sync::atomic::AtomicBool::new(false),
            class,
        }
    }

    /// What changed on the CPU's side goes up.
    fn send(&self) {
        let mut card = self.card.lock().unwrap();
        card.0 += 1;
        let (number, merged) = (card.0, card.1);
        for (a, b) in self.shadow.send_up(number, merged) {
            // SAFETY: the copy's bytes; nothing writes those that are to
            // go up.
            unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
        }
    }
}

/// Everything at once: the title writes its memory on two threads, the
/// submitting thread puts its bytes in under shader writes
/// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
/// the card's memory, one not), sends up what changed and declares what
/// the next flight's shaders write, and what flights wrote is landed
/// meanwhile (`crate::land`, beside the guards). When all of it stands
/// still and the copies are refreshed once more, each of them, and the
/// card's side of those that have one, hold what title memory holds, and
/// title memory what was written last.
///
/// Into the first copy shaders write besides through a view nobody
/// declared, words the title does not write: nothing that goes up ever
/// puts an older value over those.
///
/// (It fails in the first rounds if `landed_beside` notes nothing, or
/// only takes the block out of the guards' clean ones and leaves its bit,
/// or if a fault leaves the bit; in some thousand rounds,
/// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
#[test]
fn landings_title_writes_and_light_refreshes_at_once() {
    at_once(false, false);
}

/// The same with the lane driven by the pages written acting (`VICTORY_DIRTY_LANE=2`) on the submitting thread, in the driven
/// page mode: each submission's refreshes are the front flush of the lane, which leaves out the spans of copies its records say
/// hold nothing new, and nothing else refreshes them; the copies must still hold title memory (and the card's side the
/// card's) at every still moment, and the audit's takes (every fifth flush) find nothing where a record said clean.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_when_the_lane_acts() {
    at_once(false, true);
}

/// The same with the thread that lands also taking the landed pages into the copies shaders never write
/// (`VICTORY_LAND_PATCH=1`, [`crate::shadow::patch`]): three of them over the memory, two more than the other test
/// has, which a refresh takes the pages into as well. Their bytes at the end are title memory's, and the landing
/// threads did patch.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once() {
    at_once(true, false);
}

/// The patching variant with the lane acting.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_when_the_lane_acts() {
    at_once(true, true);
}

/// The same with the lane deciding by copy number (`VICTORY_DIRTY_LANE=3`, with the pass over the steps `VICTORY_ONE_PASS`): each
/// submission's front flush is made from the pass, and a copy whose record says it holds nothing new is left out whole.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_when_the_lane_acts_by_copy_number() {
    at_once_with(false, true, true);
}

/// The patching variant with the lane deciding by copy number.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_when_the_lane_acts_by_copy_number() {
    at_once_with(true, true, true);
}

/// REVLANE: every lever at once on the stress model of this file: the lane deciding by copy number with its audit, the front flush
/// pruned across threads with the lines of the copies asked for ahead, the gate under flights in every round, and shaders writing
/// words nobody declared (what a narrowed declaration leaves out until a look finds it). At every still moment the copies and the
/// card's side hold title memory, and no older value went over the undeclared words.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_whole_lane_bundle() {
    in_front(|| at_once_all(false, true, true, true));
}

/// The patching variant of the bundle.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_with_the_whole_lane_bundle() {
    in_front(|| at_once_all(true, true, true, true));
}

/// DLANE1: the stress model with the lane deciding by copy number and by the pages a dirty copy's ledger holds
/// (`VICTORY_DIRTY_MASK`): a copy the writers keep dirty is left out where its ledger holds no page, and at every still moment the
/// copies and the card's side hold title memory.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_when_the_lane_acts_by_copy_number_with_the_held_pages_mask() {
    let _mask = MaskOn::on();
    at_once_with(false, true, true);
}

/// The same with the lane acting by span (stage 2).
#[test]
fn landings_title_writes_and_light_refreshes_at_once_when_the_lane_acts_with_the_held_pages_mask() {
    let _mask = MaskOn::on();
    at_once(false, true);
}

/// The same with every lever of the bundle on, and the checks of what the levers leave out at the still moments: a span the lane left
/// out of a dirty copy holds title memory exactly, and the journal agrees.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_whole_lane_bundle_and_the_held_pages_mask() {
    let _mask = MaskOn::on();
    in_front(|| at_once_all(false, true, true, true));
}

/// The patching variant of that.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_with_the_whole_lane_bundle_and_the_held_pages_mask() {
    let _mask = MaskOn::on();
    in_front(|| at_once_all(true, true, true, true));
}

/// The first of the two, the refreshes of each submission done in front of its steps, as the lane does them, the prune of the spans
/// across the kept threads (from two spans) with the lines of the copies asked for ahead (`VICTORY_REFRESH_PRUNE`,
/// `VICTORY_REFRESH_PREFETCH`): what the copies hold at the end is what title memory holds, with the writers, the
/// landings and the flights going.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_front_pruned_across_threads() {
    in_front(|| at_once(false, false));
}

/// The second of the two, the same way.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_with_the_front_pruned_across_threads() {
    in_front(|| at_once(true, false));
}

/// The stress tests again with the refreshes taking the whole pages they touch (`VICTORY_REFRESH_WHOLE`): the copies must hold
/// title memory (and the card's side the card's) at every still moment, the undeclared words of the first copy must not be
/// overwritten by an older value, and what landings owed and flights wrote is never written over by a widened refresh.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_whole_pages() {
    in_whole(|| at_once(false, false));
}

/// The patching one, the same way.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_with_whole_pages() {
    in_whole(|| at_once(true, false));
}

/// With the lane acting (the driven page mode: the ledger's pages settle as whole pages are taken), the same way.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_when_the_lane_acts_with_whole_pages() {
    in_whole(|| at_once(false, true));
}

/// The refreshes in front of the steps with the prune across threads and the lines ahead, and whole pages.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_front_pruned_across_threads_and_whole_pages() {
    in_front(|| in_whole(|| at_once(false, false)));
}

/// `VICTORY_RPOOL` (perf/rpool1) on for every thread until dropped, also by a panic: the refreshes run on kept threads.
struct Rpool;

impl Rpool {
    fn on(mask: u64) -> Rpool {
        crate::rpool1::force(Some(mask));
        Rpool
    }
}

impl Drop for Rpool {
    fn drop(&mut self) {
        crate::rpool1::force(None);
    }
}

/// The two cuts of the refresh pool's jobs (the scratch of a refresh, the jobs in chunks, costliest first), each alone and
/// both, on the model of the first test of this file: after every round each range a copy was refreshed in holds title memory
/// byte for byte, as it does without them.
#[test]
fn refreshed_ranges_hold_title_memory_with_the_pool_cuts() {
    for mask in [crate::rpool1::SCRATCH, crate::rpool1::CHUNK, crate::rpool1::SCRATCH | crate::rpool1::CHUNK] {
        let _on = Rpool::on(mask);
        in_front(refreshed_ranges_hold_title_memory);
    }
}

/// The stress model with writers, landings and flights going (the 120 rounds of `at_once`), the front flush pruned across threads
/// and given to the kept threads in chunks, with the scratch of each refresh: the copies hold title memory at every still moment.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_pool_cuts() {
    for mask in [crate::rpool1::SCRATCH, crate::rpool1::CHUNK, crate::rpool1::SCRATCH | crate::rpool1::CHUNK] {
        let _on = Rpool::on(mask);
        in_front(|| at_once(false, false));
    }
}

/// The patching variant of the same.
#[test]
fn landings_title_writes_and_patching_refreshes_at_once_with_the_pool_cuts() {
    for mask in [crate::rpool1::SCRATCH, crate::rpool1::CHUNK, crate::rpool1::SCRATCH | crate::rpool1::CHUNK] {
        let _on = Rpool::on(mask);
        in_front(|| at_once(true, false));
    }
}

/// The whole lane bundle (the lane deciding by copy number, with its audit) with both cuts: what the lane keeps is refreshed
/// by the cuts' path and holds title memory at every still moment.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_whole_lane_bundle_and_the_pool_cuts() {
    let _on = Rpool::on(crate::rpool1::SCRATCH | crate::rpool1::CHUNK);
    in_front(|| at_once_all(false, true, true, true));
}

/// The first of the two, with the refreshes taking whole pages, and both cuts.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_whole_pages_and_the_pool_cuts() {
    let _on = Rpool::on(crate::rpool1::SCRATCH | crate::rpool1::CHUNK);
    in_front(|| in_whole(|| at_once(false, false)));
}

fn at_once(patch: bool, acting: bool) {
    at_once_with(patch, acting, false);
}

/// [`at_once`]; with `stage3` (and `acting`) the lane decides by copy number, through the pass over the steps.
fn at_once_with(patch: bool, acting: bool, stage3: bool) {
    at_once_all(patch, acting, stage3, false);
}

/// The whole bundle of levers that skip work in the refresh path (REVLANE): the lane deciding by copy number (with its audit), the
/// front flush pruned across threads with the lines ahead (the caller's [`in_front`]), the puttings in under flights left alone where
/// the ledger says nobody wrote (every round, not every third), and the narrowed declarations of `VICTORY_WIDE_PIECES` as they
/// look to the refresh: shaders of the first copy write words nobody declared (found late, or never), through a copy that keeps
/// what shaders store (`keep_stores`), and no older value may ever go up over them.
fn at_once_all(patch: bool, acting: bool, stage3: bool, bundle: bool) {
    use super::merge_under_try_first;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    assert!(crate::safecopy::on());
    /// The lane acts on this thread, with an audit every fifth flush; undone at the end, also by a panic.
    struct Acts;
    impl Drop for Acts {
        fn drop(&mut self) {
            crate::dirtylane::force_acting(None);
            crate::refresh1::force_inline(None);
        }
    }
    let _acts = acting.then(|| {
        crate::dirtylane::force_acting(Some(5));
        if stage3 {
            crate::dirtylane::force_stage3();
        }
        crate::refresh1::force_inline(Some(u64::MAX));
        Acts
    });
    let left_out_before = crate::dirtylane::acted_totals().0;
    /// CHECK1: the checks of what the levers leave out are on at the still moments of the bundle (undone, also by a panic).
    struct Looks;
    impl Drop for Looks {
        fn drop(&mut self) {
            crate::shadow::skipcheck::force(None);
        }
    }
    let _looks = Looks;
    let levers = [crate::shadow::skipcheck::Skip::Lane, crate::shadow::skipcheck::Skip::Prune, crate::shadow::skipcheck::Skip::Walk];
    let looked_before = levers.map(crate::shadow::skipcheck::totals);
    const LEN: usize = 24 * PAGE;
    let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    let region = title(LEN, true);
    let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
    let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
    let plains: Vec<(Arc<Shadow>, usize, usize, usize)> = [(700, LEN - 9000), (3 * PAGE + 17, LEN / 2), (PAGE / 2, 6 * PAGE + 3)]
        .into_iter()
        .map(|(from, len)| {
            let (start, len) = (region + from, len);
            let data = memory(len);
            (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
        })
        .collect();
    plains.iter().for_each(|p| crate::shadow::patch::register(&p.0));
    let patched_before = crate::shadow::patch::COUNT[crate::shadow::patch::PATCHED].load(Ordering::Relaxed);
    // What was last written so, by offset.
    let mut undeclared = std::collections::HashMap::new();
    let exact = bundle || std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
    if bundle {
        // (As the heap's window of the game: only the dwords the title changes go up, whole pages never, once a copy was taken.)
        carded[0].shadow.keep_stores();
    }
    let stop = AtomicBool::new(false);
    // Also when an assertion fails on one of the threads.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    // Held shared by who writes title memory, alone while it is looked at.
    let still = std::sync::RwLock::new(());
    let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (stop, still) = (&stop, &still);
            s.spawn(move || {
                let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                let mut value = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    {
                        let _moving = still.read().unwrap();
                        for _ in 0..3 {
                            value += 1;
                            // Of each eight dwords, one a thread.
                            let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                            dword(at).store(value, Ordering::Relaxed);
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
            });
        }
        // Lands flights.
        {
            let (carded, stop) = (&carded, &stop);
            s.spawn(move || {
                let _stop = Stop(stop);
                while let Ok((which, ranges, value)) = flights.recv() {
                    let c = &carded[which];
                    // Fetched: the card's bytes, behind every send so far.
                    let (after, now) = {
                        let card = c.card.lock().unwrap();
                        (card.0, card.2.clone())
                    };
                    // By piece: 64 KiB of title memory.
                    let mut pieces = Vec::new();
                    for &(from, to) in &ranges {
                        let mut at = from;
                        while at < to {
                            let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                            pieces.push((at, next, now.as_ptr() as usize + at));
                            at = next;
                        }
                    }
                    let parts: Vec<_> = pieces.chunks(3).collect();
                    crate::land::each(parts.len(), &|i| {
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; each piece once.
                        unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                        notes.flush_with(true, u8::from(patch));
                    });
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                            // (The next fetch may have brought more.)
                            assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                        }
                    }
                    let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                    c.shadow.copy_back_done(&done);
                    c.card.lock().unwrap().1 = after;
                    c.flying.store(false, Ordering::Release);
                }
            });
        }
        let _stop = Stop(&stop);
        let mut random = Random(0xABCD_EF01_2345_6789);
        let asked_all: Vec<(usize, usize)> = carded.iter().map(|c| (c.start, c.start + c.len)).collect();
        let check = |round: usize, random: &mut Random, quiet: bool| {
            // (Every third round the puttings in stand under an asking and leave alone what the ledger says nobody wrote,
            // `VICTORY_UNDER_GATE`, as a submission's do; the rounds after it and the end hold what it leaves to the proof.)
            let gated = bundle || round % 3 == 2;
            crate::shadow::under_gate_for_test(gated.then_some(true));
            crate::pagedrive::force_mode(gated.then_some(2));
            let standing = gated.then(|| {
                let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                crate::watch::ask_once(&asked_all);
                one
            });
            // (One way and the other in turn: the one that leaves a copy a landing holds for the end, `VICTORY_UNDER_TRY`.)
            if round % 2 == 1 {
                let spans: Vec<_> =
                    carded.iter().filter(|c| c.shadow.writes_pending()).map(|c| (c.shadow.clone(), c.start, c.start + c.len)).collect();
                let mut runs = usize::MAX;
                assert!(merge_under_try_first(spans, &mut runs).is_empty(), "round {round}");
            } else {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                    }
                }
            }
            if standing.is_some() {
                crate::watch::ask_once_end();
            }
            drop(standing);
            crate::shadow::under_gate_for_test(None);
            crate::pagedrive::force_mode(None);
            let mut ranges = Vec::new();
            for (shadow, start, len) in
                carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain(plains.iter().map(|p| (&p.0, p.1, p.2)))
            {
                // All of it, or a part; often the same part.
                let (from, n) = match random.below(3) {
                    _ if quiet => (0, len),
                    0 => (0, len),
                    1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                    _ => {
                        let from = random.below(len / 4) * 4;
                        (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                    }
                };
                ranges.push((shadow.clone(), start + from, n));
            }
            // (The lane that acts needs the ledgers settled by the refreshes: the driven mode.)
            crate::pagedrive::force_mode(acting.then_some(2));
            submission(&ranges, 1 + random.below(3));
            if acting && quiet {
                // (Nothing writes, no flight is in the air: a second submission of the same ranges finds the copies clean and the
                // lane leaves them out; the copies must still hold title memory when the test looks.)
                submission(&ranges, 1);
            }
            crate::pagedrive::force_mode(None);
            carded.iter().for_each(Carded::send);
        };
        let mut value = 1u32;
        if bundle {
            // (Every page of every copy taken once, whole, before a shader writes a word nobody declares: a page never taken goes up
            // whole, which is the copy's first take and not what the bundle is about.)
            check(0, &mut random, true);
        }
        for round in 0..rounds {
            if patch {
                // (What a refresh that took landed pages teaches a copy, as often as the test's rounds need.)
                plains.iter().for_each(|p| p.0.learn_now());
            }
            check(round, &mut random, false);
            if exact {
                let c = &carded[0];
                let mut card = c.card.lock().unwrap();
                for _ in 0..40 {
                    value += 1;
                    let at = random.below(LEN / 32) * 32 + 4 * 6;
                    card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                    undeclared.insert(at, value);
                }
            }
            // The flight of this submission: its shaders' writes.
            for (which, c) in carded.iter().enumerate() {
                if c.flying.swap(true, Ordering::Acquire) {
                    continue;
                }
                value += 1;
                let mut ranges: Vec<(usize, usize)> = Vec::new();
                let first = random.below(6) * PAGE / 2;
                for k in 0..2 {
                    let from = first + k * 9 * PAGE + 4 * random.below(9000);
                    let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                    if from < to {
                        ranges.push((from, to));
                    }
                }
                for &(from, to) in &ranges {
                    c.shadow.writing(c.start + from, to - from);
                }
                {
                    let mut card = c.card.lock().unwrap();
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                            card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                fly.send((which, ranges, value)).unwrap();
            }
            if round % 20 != 19 {
                continue;
            }
            // Still: no flight in the air, no title write.
            let _still = still.write().unwrap();
            while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                std::thread::yield_now();
            }
            // (The bundle's still moments are where the bytes of what the levers left out are looked at: nobody writes, no flight is in
            // the air, so each span a lever leaves out holds title memory exactly, and the journal and the gate's look agree with the
            // ledgers. With the writers going the check's three askings in a row are not a statement about a moment.)
            if bundle {
                crate::shadow::skipcheck::force(Some(true));
            }
            let before = (levers.map(crate::shadow::skipcheck::totals), crate::shadow::skipcheck::gate_totals());
            check(round, &mut random, true);
            if bundle {
                crate::shadow::skipcheck::force(None);
                let after = (levers.map(crate::shadow::skipcheck::totals), crate::shadow::skipcheck::gate_totals());
                for (i, lever) in levers.iter().enumerate() {
                    assert_eq!(after.0[i][2], before.0[i][2], "round {round}: a span {lever:?} left out differs from title memory: {:?} {:?}", before.0[i], after.0[i]);
                    assert_eq!(after.0[i][3], before.0[i][3], "round {round}: a span {lever:?} left out is stale: {:?} {:?}", before.0[i], after.0[i]);
                }
                assert_eq!(after.1[1], before.1[1], "round {round}: the gate left a range alone that the journal says was written: {:?} {:?}", before.1, after.1);
            }
            // SAFETY: the test's own memory, written by nobody now.
            let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
            let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
            for c in &carded {
                let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                let card = c.card.lock().unwrap();
                let mut side = card.2.clone();
                if c.class == carded[0].class {
                    // (They may have been landed meanwhile, by a flight
                    // that declared their range, and may not.)
                    for (&at, &value) in &undeclared {
                        let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                        assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                        side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                    }
                }
                assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
            }
            for (i, plain) in plains.iter().enumerate() {
                assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy {i}");
            }
        }
        drop(fly);
    });
    // The dense index of the lane driven by the pages written (`VICTORY_DIRTY_LANE`, shadow, always on in the tests) never
    // said "nothing is to be taken" where the walk took pages, nor where the journal says a copy is stale.
    // (LANE11: in the old walk, mode 0, nothing drained the queue of notes before the shadow read the record, and the rounds that
    // force the driven mode settle the ledgers: `dirtylane::entry` drains now, and this holds in every mode.)
    {
        let ids: Vec<u64> = carded.iter().map(|c| c.shadow.ledger().id()).chain(plains.iter().map(|p| p.0.ledger().id())).collect();
        let missed = crate::dirtylane::missed_ids();
        assert!(ids.iter().all(|id| !missed.contains(id)), "the dense index disagreed with the walk: {missed:?}");
    }
    if bundle {
        let looked = levers.map(crate::shadow::skipcheck::totals);
        let blocks: Vec<u64> = looked.iter().zip(&looked_before).map(|(a, b)| a[1] - b[1]).collect();
        eprintln!("bundle: blocks looked at in what the levers left out at the still moments: lane {}, prune {}, walk's prune {}", blocks[0], blocks[1], blocks[2]);
        if acting {
            assert!(blocks[0] > 0, "the check never looked at a span the lane left out: the test proves nothing about it");
        }
    }
    if bundle {
        // (Counted by every test of the process that gates; this one gates in each of its rounds.)
        let [spans, ranges] = crate::shadow::under_gated();
        eprintln!("bundle: the gate left alone {spans} spans and {ranges} ranges (all tests since the last look)");
    }
    if acting {
        assert!(
            crate::dirtylane::acted_totals().0 > left_out_before,
            "the lane never left a span out: the test proves nothing"
        );
        assert!(crate::dirtylane::acting(), "the audit never put the lane back to the shadow");
    }
    if patch {
        use crate::shadow::patch::{COUNT, OVER, PATCHED};
        let (over, patched) = (COUNT[OVER].load(Ordering::Relaxed), COUNT[PATCHED].load(Ordering::Relaxed));
        eprintln!("patch: {over} copies over landed blocks, {} patched", patched - patched_before.min(patched));
        assert!(over > 0, "the landing threads never looked for a copy to patch");
        assert!(patched > patched_before, "no landing thread ever took pages into a copy ({over} looked at, {patched} patched in all)");
    }
}

/// A copy in the card's memory with shaders writing all of it, and a title that writes one dword of it between two
/// puttings in of its bytes. A copy whose lock a landing holds is left (`Locks::Try`: `Busy`, not a byte of it
/// touched), and the call that follows, or one that waits, does all that was owed.
#[test]
fn a_copy_that_is_held_is_left_alone_by_a_try_and_done_by_the_next_call() {
    use crate::shadow::{Locks, Merged};
    const LEN: usize = 8 * PAGE;
    let region = title(LEN, true);
    let c = Carded::new(region, LEN, 0);
    c.shadow.update(c.start, c.len);
    c.shadow.writing(c.start, c.len);
    let mut runs = usize::MAX;
    // The first look takes the pages whole.
    assert_eq!(c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, Locks::Wait), Merged::Done);
    let at = 3 * PAGE + 64;
    // SAFETY (both): the test's own memory.
    let word = |from: usize| unsafe { ((from + at) as *const u32).read_volatile() };
    let put = |v: u32| unsafe { ((c.start + at) as *mut u32).write_volatile(v) };
    for round in 1..=6u32 {
        put(0x5000 + round);
        let was = word(c.data);
        assert_ne!(was, 0x5000 + round);
        // A landing holds `merging` (shared, or here alone), or the snapshot's lock is held.
        {
            let _held = c.shadow.hold_merging();
            assert_eq!(c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, Locks::Try), Merged::Busy, "round {round}");
        }
        assert_eq!(word(c.data), was, "round {round}: a busy copy was written");
        {
            let _held = c.shadow.hold_before();
            assert_eq!(c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, Locks::Try), Merged::Busy, "round {round}");
        }
        assert_eq!(word(c.data), was, "round {round}: a busy copy was written");
        // Free: the title's word goes in (by the call that tries, or the one that waits).
        let how = if round % 2 == 0 { Locks::Try } else { Locks::Wait };
        assert_eq!(c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, how), Merged::Done, "round {round}");
        assert_eq!(word(c.data), 0x5000 + round, "round {round}: the title's byte is not in");
        // And nothing is left owed: the same again changes nothing.
        assert_eq!(c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, Locks::Try), Merged::Done);
        assert_eq!(word(c.data), 0x5000 + round);
    }
}

/// `VICTORY_UNDER_GATE`: with it on, a range of a flight's shaders that the title did not write since the copy took it is
/// left alone (the ledger says so: nothing is looked at, no lock of the copy is taken), and one the title wrote is put in as
/// it is without the switch; what the copy holds after each look is the same either way, and so is what each look says.
#[test]
fn the_gate_under_flights_leaves_alone_only_what_the_title_did_not_write() {
    use crate::shadow::{Locks, Merged};
    const LEN: usize = 8 * PAGE;
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // (The driven mode, for this thread, whatever the suite runs in.)
    crate::pagedrive::force_mode(Some(2));
    let driven = crate::watch::light();
    let mut held_by_gate: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for (which, gate) in [false, true].into_iter().enumerate() {
        crate::shadow::under_gate_for_test(Some(gate));
        let region = title(LEN, false);
        let c = Carded::new(region, LEN, 0);
        let asked = [(c.start, c.start + c.len)];
        // As a submission does: asked once, the copy taken whole, then its shaders are given all of it.
        crate::watch::ask_once(&asked);
        c.shadow.update(c.start, c.len);
        c.shadow.writing(c.start, c.len);
        crate::watch::ask_once_end();
        let at = 3 * PAGE + 64;
        // SAFETY (both): the test's own memory.
        let word = |from: usize| unsafe { ((from + at) as *const u32).read_volatile() };
        let put = |v: u32| unsafe { ((c.start + at) as *mut u32).write_volatile(v) };
        let mut runs = usize::MAX;
        // (The first look at fresh memory finds every page written: the kernel zeroed them when the copy read them. One
        // look takes them in, and from then on a round in which the title wrote nothing finds nothing.)
        crate::watch::ask_once(&asked);
        assert_eq!(c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, Locks::Wait), Merged::Done);
        crate::watch::ask_once_end();
        let _ = crate::shadow::under_gated_here();
        let mut last = 0u32;
        for round in 0..8u32 {
            // The title writes a dword in the odd rounds and nothing in the others.
            if round % 2 == 1 {
                last = 0x7000 + round;
                put(last);
            }
            crate::watch::ask_once(&asked);
            let why = c.shadow.under_why(c.start, c.start + c.len);
            if driven && gate && round % 2 == 0 {
                assert_eq!(why, "quiet", "round {round}: nothing was written, the ledger says so");
                assert!(c.shadow.under_quiet(c.start, c.start + c.len), "round {round}");
            }
            if driven && gate && round % 2 == 1 {
                assert!(why.starts_with("a page noted after the whole take"), "round {round}: a dword was written, the ledger says so: {why}");
                assert!(!c.shadow.under_quiet(c.start, c.start + c.len), "round {round}");
            }
            let found = c.shadow.merge_under_writes_with(c.start, c.len, &mut runs, Locks::Wait);
            crate::watch::ask_once_end();
            assert_eq!(found, Merged::Done, "gate {gate}, round {round}");
            assert_eq!(word(c.data), last, "gate {gate}, round {round}: the copy holds the title's last word");
            held_by_gate[which].push(word(c.data));
        }
        // (This thread's own count: `under_gated()` is the process's, moved and taken by other tests and the frame line.)
        let [_, ranges] = crate::shadow::under_gated_here();
        if gate && driven {
            assert!(ranges >= 4, "the rounds in which nothing was written were left alone ({ranges})");
        } else {
            assert_eq!(ranges, 0, "gate {gate}: nothing is left alone");
        }
    }
    crate::shadow::under_gate_for_test(None);
    crate::pagedrive::force_mode(None);
    assert_eq!(held_by_gate[0], held_by_gate[1], "the copy holds the same after each look with the gate and without it");
}

/// With a copy held by a thread of a landing, [`merge_under_try_first`] puts the title's bytes into the others
/// first (the held one is waited for last, when the holder lets go, which it does only after the others are
/// done), and it names no copy that needs the flights settled.
#[test]
fn the_copies_that_are_not_held_go_first_and_the_held_one_last() {
    use super::merge_under_try_first;
    use std::sync::atomic::{AtomicBool, Ordering};
    const LEN: usize = 8 * PAGE;
    let region = title(3 * LEN, true);
    let copies: Vec<Carded> = (0..3).map(|i| Carded::new(region + i * LEN, LEN, i)).collect();
    for c in &copies {
        c.shadow.update(c.start, c.len);
        c.shadow.writing(c.start, c.len);
    }
    let spans = || -> Vec<_> { copies.iter().map(|c| (c.shadow.clone(), c.start, c.start + c.len)).collect() };
    let mut runs = usize::MAX;
    assert!(merge_under_try_first(spans(), &mut runs).is_empty());
    let at = 3 * PAGE + 64;
    // SAFETY (both): the test's own memory.
    let word = |from: usize| unsafe { ((from + at) as *const u32).read_volatile() };
    let put = |c: &Carded, v: u32| unsafe { ((c.start + at) as *mut u32).write_volatile(v) };
    for round in 0..8usize {
        let value = 0x7000 + round as u32;
        // Each round another copy is the held one.
        let held = round % 3;
        for c in &copies {
            put(c, value);
        }
        let (holding, others_first) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                let _held = copies[held].shadow.hold_merging();
                holding.store(true, Ordering::Release);
                // Let go when the others hold the title's word, or after 10 s (then the test fails).
                let began = std::time::Instant::now();
                while began.elapsed() < std::time::Duration::from_secs(10) {
                    if copies.iter().enumerate().filter(|(i, _)| *i != held).all(|(_, c)| word(c.data) == value) {
                        others_first.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            });
            while !holding.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let left = merge_under_try_first(spans(), &mut runs);
            assert!(left.is_empty(), "round {round}");
        });
        assert!(others_first.load(Ordering::Acquire), "round {round}: the held copy was waited for first");
        for c in &copies {
            assert_eq!(word(c.data), value, "round {round}: copy {}", c.class);
        }
    }
}

/// The title's bytes put in under shader writes, for a copy of 174 MB
/// whose shader writes were declared as 40 ranges that overlap, with 12
/// pages written since. Run with `--ignored --nocapture`, and with
/// `VICTORY_LIGHT_REFRESH=0` for the way it was.
#[test]
#[ignore]
fn bytes_under_overlapping_ranges() {
    const BIG: usize = 174 << 20;
    let big = title(BIG, true);
    // SAFETY (both): the test's own memory.
    unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
    let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
    copy.update(big, BIG);
    copy.take_dirty();
    for i in 0..40 {
        copy.writing(big + i * 5920, BIG - i * 5920);
    }
    let mut best = f64::MAX;
    for round in 0..30 {
        for i in 0..12 {
            unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
        }
        let started = std::time::Instant::now();
        let mut runs = usize::MAX;
        assert!(!copy.merge_under_writes(big, BIG, &mut runs));
        best = best.min(started.elapsed().as_secs_f64() * 1e3);
        copy.take_dirty();
    }
    println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
}

/// A range nothing wrote is known to be as it was, at its ends too, and
/// is so no more once something wrote it.
#[test]
fn unchanged_ranges_are_known() {
    for view in [false, true] {
        let region = title(8 * PAGE, view);
        // (A page read for the first time counts as written.)
        // SAFETY: the test's own memory.
        unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
        let data = memory(8 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
        // Ends in the middle of pages.
        let (at, len) = (region + 500, 5 * PAGE);
        let look = |expected: bool, what: &str| {
            // The submission's one asking, which takes two ranges. (Again
            // if a submission of another test ended it.)
            let mut known = false;
            for _ in 0..100 {
                crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                known = copy.nothing_new(at, len);
                if known || !expected {
                    break;
                }
            }
            assert_eq!(known, expected, "view {view}: {what}");
            let copied = copy.update(at, len);
            crate::watch::ask_once_end();
            copied
        };
        assert_eq!(look(false, "never taken"), len);
        assert_eq!(look(true, "taken"), 0);
        assert_eq!(look(true, "taken"), 0);
        // SAFETY: the test's own memory.
        unsafe { ((region + 600) as *mut u8).write_volatile(1) };
        // (The kernel names the 4 KiB, the guards only the block.)
        assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
        assert_eq!(look(true, "taken again"), 0);
        // Outside the range, on its last page.
        // SAFETY: as above.
        unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
        assert_eq!(look(false, "written on its last page"), 500);
        // A longer range was never taken whole.
        assert!(!copy.nothing_new(region, 6 * PAGE));
    }
}

/// Of a copy in the card's memory only the dwords title memory changed go
/// up, and none beside them, not even between two in 64 bytes; a page
/// never taken goes up whole.
#[test]
fn only_what_differs_goes_up() {
    let region = title(4 * PAGE, true);
    let data = memory(4 * PAGE);
    let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
    copy.update(region, 4 * PAGE);
    assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
    // What the relay does: shader writes into title memory, and into the
    // CPU's side.
    crate::watch::landing(region + PAGE + 640, 64);
    // SAFETY: the test's own memory.
    unsafe {
        std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
        std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
    }
    copy.update(region, 4 * PAGE);
    let again = copy.take_dirty();
    // SAFETY: as above.
    unsafe {
        ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
        ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
        ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
        // The value that was there.
        ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
    }
    copy.update(region, 4 * PAGE);
    let written = copy.take_dirty();
    if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
        assert_eq!(again, []);
        assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
    } else {
        assert_eq!(again, [(PAGE, 2 * PAGE)]);
        assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
    }
    // SAFETY: as above.
    assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
}

/// The refreshes of a frame as run record-1 had them: 30 submissions, the
/// first with a copy for each of 4,400 ranges, the others with 60 and a
/// big copy that 55 landed pieces and 9 title writes opened, while a
/// thread lands what shaders wrote. Run with `--ignored --nocapture`,
/// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
#[test]
#[ignore]
fn frame_of_refreshes() {
    let mut random = Random(0x9876_5432_1234_5671);
    const EACH: usize = 224 << 10;
    const BIG: usize = 174 << 20;
    let watched = title(3000 * EACH, false);
    // `VICTORY_BENCH_HOLES=0`: views without holes.
    let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
    let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
    let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
    let big = title(BIG, true);
    // SAFETY: the test's own memory.
    unsafe {
        std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
        for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
            std::ptr::write_bytes(at as *mut u8, 1, PAGE);
        }
        std::ptr::write_bytes(big as *mut u8, 1, BIG);
    }
    let mut small = Vec::new();
    for i in 0..4400 {
        let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
        let data = memory(EACH);
        // The range views read, not all of the copy.
        small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
    }
    let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
    // The same memory, as another copy: what is landed is landed through
    // it, and the refreshes are of the first.
    let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
    let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
    let (mut sum, mut landing) = (0.0, 0.0);
    const FRAMES: usize = 12;
    for frame in 0..FRAMES {
        let mut took = [0f64; 2];
        for i in 0..30 {
            // The title's writes, and the relay's beside the submission.
            for _ in 0..9 {
                let at = views + random.below(1400 * EACH / 8) * 8;
                if there(at) {
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
            }
            for _ in 0..60 {
                let at = watched + random.below(3000 * EACH / 8) * 8;
                // SAFETY: the test's own memory.
                unsafe { (at as *mut u64).write_volatile(frame as u64) };
            }
            let first = random.below(BIG / PAGE - 60);
            let lands = lands.clone();
            let land = std::thread::spawn(move || {
                let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                let started = std::time::Instant::now();
                for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                    let pieces: Vec<_> =
                        pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                    let mut notes = crate::land::Notes::default();
                    // SAFETY: the bytes of `now`; nothing else lands here.
                    unsafe { lands.land_card(&pieces, 0, &mut notes) };
                    notes.flush();
                }
                started.elapsed().as_secs_f64() * 1e3
            });
            let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                small.iter().cloned().chain([heap.clone()]).collect()
            } else {
                (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
            };
            let started = std::time::Instant::now();
            submission(&ranges, 3);
            took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
            let put = land.join().unwrap();
            if frame >= 2 {
                landing += put;
            }
            heap.0.take_dirty();
        }
        if frame >= 2 {
            sum += took[0] + took[1];
            for k in 0..2 {
                best[k] = best[k].min(took[k]);
                asking[k] += took[k];
            }
        }
    }
    println!(
        "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
         others {:.2} (best {:.2}); the landing thread's puts {:.2}",
        crate::watch::light(),
        sum / (FRAMES - 2) as f64,
        asking[0] / (FRAMES - 2) as f64,
        best[0],
        asking[1] / (FRAMES - 2) as f64,
        best[1],
        landing / (FRAMES - 2) as f64,
    );
    #[cfg(feature = "diagnostics")]
    println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
}

/// A copy promoted to the card at run time (`crate::heat`, `shadow/promote.rs`): made new beside the copy in the PC's
/// memory, filled ahead in the ranges that copy's lists bound (`Shadow::fill_ahead`), sent up, and put in its place, while
/// the title goes on writing its memory. Whatever the title wrote before the swap, between the filling and the first list
/// that binds the new copy, and after, the card's bytes of every range such a list binds are title memory's once the
/// list's refresh and the submission's send have run (no stale read); and the old copy, which lists recorded before the swap
/// still hold, goes on holding title memory in the ranges it is refreshed in.
#[test]
fn a_promoted_copy_holds_title_memory_across_the_title_writes() {
    const LEN: usize = 16 * PAGE;
    let mut random = Random(0x0DDB_1A5E_5BAD_5EED);
    let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
    let write_some = |random: &mut Random, region: usize| {
        for _ in 0..1 + random.below(8) {
            let at = region + random.below(LEN - 300);
            for i in 0..1 + random.below(250) {
                // SAFETY: title memory of the test's own.
                unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
            }
        }
    };
    let region = title(LEN, false);
    for round in 0..150 {
        write_some(&mut random, region);
        // The copy in the PC's memory, bound over a few ranges lately (their first 4 KiB pages in different slots of the
        // heat cell, which remembers eight).
        let data = memory(LEN);
        let old = Shadow::unbacked(region as u64, data, LEN as u64, false);
        let mut bound: Vec<(usize, usize)> = Vec::new();
        let mut slots = Vec::new();
        for _ in 0..1 + random.below(5) {
            let at = random.below(LEN - 4096);
            let n = 1 + random.below((LEN - at).min(3 * 4096));
            if slots.contains(&((at >> 12) % 8)) {
                continue;
            }
            slots.push((at >> 12) % 8);
            bound.push((region + at, n));
            old.heat_bind((region + at) as u64, n as u64, true);
        }
        let on_old: Vec<_> = bound.iter().map(|&(a, n)| (old.clone(), a, n)).collect();
        submission(&on_old, 1);
        // The promotion: the new copy is made, filled ahead in the ranges bound, and sent up.
        let new = Carded::new(region, LEN, 0);
        let filled = new.shadow.fill_ahead(&old);
        assert!(filled > 0, "round {round}: nothing filled ahead");
        new.send();
        {
            let card = new.card.lock().unwrap();
            for &(a, n) in &bound {
                let off = a - region;
                let held = &card.2[off..off + n];
                // SAFETY: title memory of the test's own.
                let title = unsafe { std::slice::from_raw_parts(a as *const u8, n) };
                assert_eq!(held, title, "round {round}: {a:#x}+{n:#x} was not on the card ahead");
            }
        }
        // The title goes on: writes inside the ranges filled, outside them, and some at a time the swap is under way.
        write_some(&mut random, region);
        // Lists recorded before the swap are refreshed on the old copy; those recorded after, on the new one, in ranges
        // that are some of the filled ones, some not.
        let mut rebound: Vec<(usize, usize)> = bound.iter().copied().filter(|_| random.below(2) == 0).collect();
        for _ in 0..random.below(4) {
            let at = random.below(LEN - 8);
            rebound.push((region + at, 1 + random.below((LEN - at).min(9 * 4096))));
        }
        if !rebound.is_empty() {
            let on_new: Vec<_> = rebound.iter().map(|&(a, n)| (new.shadow.clone(), a, n)).collect();
            if random.below(2) == 0 {
                submission(&on_old, 1);
            }
            submission(&on_new, 1 + random.below(2));
            new.send();
            let card = new.card.lock().unwrap();
            for &(a, n) in &rebound {
                let off = a - region;
                let held = &card.2[off..off + n];
                // SAFETY: title memory of the test's own.
                let title = unsafe { std::slice::from_raw_parts(a as *const u8, n) };
                assert_eq!(held, title, "round {round}: a bound range {a:#x}+{n:#x} reads stale bytes (first {} against {})", held[0], byte(a));
            }
        }
        // The old copy, refreshed for the lists that still hold it, holds title memory too.
        submission(&on_old, 1);
        for &(a, n) in &bound {
            // SAFETY: the old copy's memory and title memory of the test's own.
            let (old_bytes, title) = unsafe { (std::slice::from_raw_parts(data.add(a - region), n), std::slice::from_raw_parts(a as *const u8, n)) };
            assert_eq!(old_bytes, title, "round {round}: the replaced copy at {a:#x}+{n:#x}");
        }
    }
}

/// A flush of refreshes done by the submitting thread alone (`VICTORY_REFRESH_INLINE`) leaves each copy as the one done by
/// the kept threads does: both hold what title memory holds in every span, whichever flushes ran where.
#[test]
fn a_flush_done_by_one_thread_leaves_what_the_pool_leaves() {
    // (The asking is one for the process: the tests that ask ahead take turns.)
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    const LEN: usize = 12 * PAGE;
    let region = title(LEN, false);
    let shapes = [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 10 * PAGE), (5 * PAGE + 5, 7 * PAGE)];
    // Two sets of copies of the same memory: one refreshed by the pool, one by this thread.
    let sets: Vec<Vec<(Arc<Shadow>, *mut u8, usize, usize)>> = (0..2)
        .map(|_| {
            shapes
                .iter()
                .map(|&(from, to)| {
                    let data = memory(to - from);
                    (Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data, region + from, to - from)
                })
                .collect()
        })
        .collect();
    let mut random = Random(0xFEED_5EED_0BAD_CAFE);
    let inlined_before = crate::refresh1::inlined_total();
    for round in 0..300 {
        for _ in 0..1 + random.below(6) {
            // SAFETY: title memory of the test's own.
            unsafe { ((region + random.below(LEN)) as *mut u8).write_volatile(1 + random.below(250) as u8) };
        }
        // A few spans inside the copies.
        let spans: Vec<(usize, usize, usize)> = (0..3 + random.below(6))
            .map(|_| {
                let copy = random.below(shapes.len());
                let (start, len) = (sets[0][copy].2, sets[0][copy].3);
                let from = start + random.below(len);
                (copy, from, (from + 1 + random.below(3 * PAGE)).min(start + len))
            })
            .collect();
        for (set, limit) in sets.iter().zip([0u64, u64::MAX]) {
            crate::refresh1::force_inline(Some(limit));
            let list = spans.iter().map(|&(copy, from, to)| (set[copy].0.clone(), from, to)).collect();
            Batch::default().front_go(list, Vec::new(), None, false);
            crate::refresh1::force_inline(None);
        }
        for (which, set) in sets.iter().enumerate() {
            for &(copy, from, to) in &spans {
                let (data, start) = (set[copy].1, set[copy].2);
                // SAFETY: the copy's own bytes and title memory, which nobody writes now.
                let (held, title) = unsafe {
                    (std::slice::from_raw_parts(data.add(from - start), to - from), std::slice::from_raw_parts(from as *const u8, to - from))
                };
                assert!(held == title, "round {round}: set {which} (inline {}) does not hold what the title holds at {from:#x}..{to:#x}", which == 1);
            }
        }
    }
    assert!(crate::refresh1::inlined_total() > inlined_before, "no flush was done by one thread");
}

/// The census of the front flush's jobs (perf/front1, `VICTORY_FRONT_CENSUS=2`) on for this thread's flushes until dropped, also by a
/// panic: every job is timed around its own call and counted by kind, on the lane and on the kept threads.
struct Census;

impl Census {
    fn on() -> Census {
        crate::frontcensus::force(Some(2));
        Census
    }
}

impl Drop for Census {
    fn drop(&mut self) {
        crate::frontcensus::force(None);
    }
}

/// The first model of this file with the census on: the hooks around a job leave what the refreshes do as it was, so after every
/// round each range a copy was refreshed in holds title memory byte for byte, and the jobs were counted.
#[test]
fn refreshed_ranges_hold_title_memory_with_the_front_census() {
    let _on = Census::on();
    let before = crate::frontcensus::jobs_so_far();
    in_front(refreshed_ranges_hold_title_memory);
    assert!(crate::frontcensus::jobs_so_far() > before, "no job of the front flush was counted");
}

/// The stress model (writers on two threads, landings, flights, the copies refreshed while the title writes) with the census on: at
/// every still moment the copies hold title memory and the card's side holds the copies' bytes, as without it; the counting is
/// a clock read around a job and some atomic additions, and no thread waits for another because of it.
#[test]
fn landings_title_writes_and_light_refreshes_at_once_with_the_front_census() {
    let _on = Census::on();
    let before = crate::frontcensus::jobs_so_far();
    in_front(|| at_once(false, false));
    assert!(crate::frontcensus::jobs_so_far() > before, "no job of the front flush was counted");
}

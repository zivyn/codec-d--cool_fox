//! WATCH2, the runtime's half: runs of physical pages that the title writes every frame and shows at one address only are
//! made private, write-watched memory in place of their views, so that the GPU side learns what the title wrote from the
//! kernel's dirty bit and not from write faults (`victory_gpu::watch::private` says why and how).
//!
//! A run is made private when the GPU side names hot blocks (`PrivateBacker::promote`): in an 8 MiB unit, the pages around them
//! that are views of a section, each shown at no other address, make a run if there are 4 or more side by side. The views
//! are unmapped, the placeholders joined, private write-watched memory put in place of the placeholder and filled with
//! what the section holds, all with the change of mapping held (a title thread that touches the range waits for it, as it
//! does for any of the runtime's changes) and with no DirectStorage write under way ([`DS`]).
//!
//! It is put back to views before the runtime does anything else that touches it ([`prepare`]): a mapping call that
//! unmaps any of its pages, maps one of its physical pages elsewhere (an alias needs shared memory, which only a section
//! is), or moves a page of it. What the title wrote in it is copied back to the section pages first.
//!
//! The physical pages' bytes are in the private memory while it stands, and the section's are stale: a DirectStorage write
//! goes to the section (it knows pages, not addresses) and is copied into the private memory after it (`sync_after_write`),
//! which dirties the pages as any write does; no other code writes the section's pages (our landing writes through a view
//! of the section only where views are, and these are not).
//!
//! `VICTORY_WATCH2` (read by the GPU side) turns it on; it is refused with `VICTORY_ZEROCOPY` (the section is the GPU's heap)
//! and with `VICTORY_INPLACE` (the GPU pins private memory in place, which a free cannot do).

use super::*;
use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};

/// Pages in a unit a run lies in (8 MiB): each run costs a kernel asking in every asking of a range that holds it (30-70 us
/// on a PC with a hypervisor under it), so a few big runs and not many small ones.
const UNIT: usize = 128;
/// The fewest pages side by side that make a run (a kernel asking of a run costs the same whatever its length; a run
/// costs its views' changes).
const MIN_RUN: usize = 4;
/// How long a unit that was put back to views is left alone.
const BAN: std::time::Duration = std::time::Duration::from_secs(30);

const MEM_COALESCE_PLACEHOLDERS: u32 = 1;

/// A run: its bytes and, for each page, the section page it is the memory of.
struct Run {
    len: usize,
    slices: Vec<Slice>,
}

#[derive(Default)]
struct Privs {
    /// By address.
    runs: BTreeMap<usize, Run>,
    /// (section, page index) to (run address, page in the run).
    pages: HashMap<(usize, usize), (usize, usize)>,
}

static PRIVS: LazyLock<RwLock<Privs>> = LazyLock::new(|| RwLock::new(Privs::default()));

/// Runs standing.
static ALIVE: AtomicUsize = AtomicUsize::new(0);

/// DirectStorage writes into physical pages under way take it shared, from before they look at the pages until their bytes
/// are in the private memory too; a run is made or put back with it held alone. Taken before the change of mapping and the
/// locks of the GPU side, never under them.
static DS: RwLock<()> = RwLock::new(());

static BANNED: LazyLock<Mutex<HashMap<usize, std::time::Instant>>> = LazyLock::new(Mutex::default);

/// What it did, since the start: runs made, runs put back, blocks made private, pages skipped because shown at more than
/// one address, because not mapped, runs too short, units banned, a DirectStorage write under way, a failure of the host;
/// microseconds making runs and putting them back.
/// Why the last making failed (0: none, 1 a DirectStorage write under way, 2 a page not mapped, 3 no window on the section,
/// 4 a thread could not be stopped, 5 the host refused the memory): for the tests and the log.
static WHY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const MADE: usize = 0;
const GIVEN: usize = 1;
const BLOCKS: usize = 2;
const ALIASED: usize = 3;
const UNMAPPED: usize = 4;
const SHORT: usize = 5;
const BANNED_UNITS: usize = 6;
const DS_BUSY: usize = 7;
const FAILED: usize = 8;
const MAKE_US: usize = 9;
const GIVE_US: usize = 10;

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

fn privs() -> std::sync::RwLockReadGuard<'static, Privs> {
    PRIVS.read().unwrap_or_else(|e| e.into_inner())
}

fn privs_mut() -> std::sync::RwLockWriteGuard<'static, Privs> {
    PRIVS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether any run stands.
pub(super) fn any() -> bool {
    ALIVE.load(Ordering::Acquire) != 0
}

/// Whether a run stands on any byte of `[at, at + len)`: memory there that is not a view of ours (an unmapping of it is
/// not "nothing mapped here"). To be asked with [`PHYSICAL`] held, as runs are made and put back under it.
pub(super) fn holds(at: usize, len: usize) -> bool {
    if !any() {
        return false;
    }
    let end = at.saturating_add(len);
    privs().runs.range(..end).next_back().is_some_and(|(start, run)| start + run.len > at)
}

/// Whether the runtime may make runs at all in this process.
fn allowed() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let level = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };
        !section_mb::whole_sections() && level("VICTORY_INPLACE") == 0 && !on_wine()
    });
    *ON
}

fn key(slice: &Slice, i: usize) -> (usize, usize) {
    (Arc::as_ptr(&slice.section) as usize, slice.index + i)
}

/// What the runtime holds for a DirectStorage write into physical pages ([`DS`]).
pub(super) fn ds_read() -> std::sync::RwLockReadGuard<'static, ()> {
    DS.read().unwrap_or_else(|e| e.into_inner())
}

/// A DirectStorage write put bytes `[within, within + len)` of the `n` pages from `slice` into the section: copied into the
/// private memory of those that are private, for the title and the GPU side to see. With [`ds_read`] held since before the
/// pages were looked at.
pub(super) fn sync_after_write(slice: &Slice, n: usize, within: usize, len: usize) {
    if !any() || len == 0 {
        return;
    }
    let p = privs();
    for i in 0..n {
        let (lo, hi) = (within.max(i * PAGE), (within + len).min((i + 1) * PAGE));
        if lo >= hi {
            continue;
        }
        let Some(&(start, at)) = p.pages.get(&key(slice, i)) else {
            continue;
        };
        let Some(from) = slice.section.window(slice.index + i, 1) else {
            continue;
        };
        let inside = lo - i * PAGE;
        // SAFETY: committed bytes of the section's view, and of the run, which stands while `p` is held; the title's
        // other uses of the page race as on the console (a write to these bytes while they are being written).
        unsafe {
            std::ptr::copy_nonoverlapping(
                (from + inside) as *const u8,
                (start + at * PAGE + inside) as *mut u8,
                hi - lo,
            )
        };
    }
}

/// Puts back to views every run that overlaps `ranges` (address, bytes) or holds a physical page of `sources` (a slice and
/// how many pages from it): to be called by a mapping call, with [`PHYSICAL`] held, before it looks at the views. False if a
/// run could not be put back.
pub(super) fn prepare(
    physical: &mut Physical,
    ranges: &[(usize, usize)],
    sources: &[(Slice, usize)],
) -> bool {
    if !any() {
        return true;
    }
    let hit: std::collections::BTreeSet<usize> = {
        let p = privs();
        let mut hit = std::collections::BTreeSet::new();
        for &(at, len) in ranges {
            let end = at.saturating_add(len);
            hit.extend(
                p.runs
                    .range(..end)
                    .rev()
                    .take_while(|(start, run)| *start + run.len > at)
                    .map(|(start, _)| *start),
            );
        }
        for (slice, n) in sources {
            hit.extend(
                (0..*n).filter_map(|i| p.pages.get(&key(slice, i)).map(|&(start, _)| start)),
            );
        }
        hit
    };
    let mut ok = true;
    for start in hit {
        ok &= demote(physical, start, true);
    }
    ok
}

/// Puts the run at `start` back to views. `ban`: its units are left alone for a while.
fn demote(physical: &mut Physical, start: usize, ban: bool) -> bool {
    let began = std::time::Instant::now();
    let _ds = DS.write().unwrap_or_else(|e| e.into_inner());
    let Some((len, slices)) = privs()
        .runs
        .get(&start)
        .map(|run| (run.len, run.slices.clone()))
    else {
        return true;
    };
    let _change = victory_gpu::title_memory_remapping_of(&[(start, len)]);
    // From here no write of the title lands in the memory: a thread that writes faults and waits for the change to be over
    // (`came_back`), so what is copied below is the last of it (a write after the copy and before the free would be lost).
    let mut old = 0;
    // SAFETY: the run is private memory of ours.
    if unsafe { VirtualProtect(start as *const c_void, len, PAGE_READONLY, &mut old) } == 0 {
        tracing::warn!(at = format_args!("{start:#x}"), len, error = %std::io::Error::last_os_error(), "WATCH2: a private run could not be held");
        count(FAILED, 1);
        return false;
    }
    // What the title wrote since the GPU side last asked is told written now; the blocks are private no more.
    victory_gpu::title_memory_unprivate(start, len);
    victory_gpu::title_memory_unmapping(start, len);
    let mut copied = true;
    for (i, slice) in slices.iter().enumerate() {
        let from = (start + i * PAGE) as *const u8;
        match slice.section.window(slice.index, 1) {
            // SAFETY: a page of the run, which stands, and committed bytes of the section's view.
            Some(to) => unsafe { std::ptr::copy_nonoverlapping(from, to as *mut u8, PAGE) },
            None => match View::map(slice, 1) {
                // SAFETY: as above.
                Some(mut view) => view
                    .bytes()
                    .copy_from_slice(unsafe { std::slice::from_raw_parts(from, PAGE) }),
                None => copied = false,
            },
        }
    }
    // SAFETY: the run is private memory of ours, in place of a placeholder, whole.
    let freed = copied
        && unsafe {
            VirtualFree(
                start as *mut c_void,
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        } != 0;
    if !freed {
        tracing::warn!(at = format_args!("{start:#x}"), len, copied, error = %std::io::Error::last_os_error(), "WATCH2: a private run could not be put back to views");
        count(FAILED, 1);
        // It stays what it was: private, writable again, and told so.
        // SAFETY: the run is private memory of ours.
        unsafe { VirtualProtect(start as *const c_void, len, PAGE_READWRITE, &mut old) };
        victory_gpu::title_memory_private(start, len);
        return false;
    }
    {
        let mut p = privs_mut();
        p.runs.remove(&start);
        for slice in slices.iter() {
            p.pages.remove(&key(slice, 0));
        }
    }
    ALIVE.fetch_sub(1, Ordering::AcqRel);
    map_runs(physical, start, &slices);
    if ban {
        let mut banned = BANNED.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        for unit in start / PAGE / UNIT..=(start + len - 1) / PAGE / UNIT {
            banned.insert(unit, now);
        }
    }
    count(GIVEN, 1);
    count(GIVE_US, began.elapsed().as_micros() as u64);
    true
}

/// Maps the pages `slices` at `start` on as views again, a view for each run of consecutive pages of one section.
fn map_runs(physical: &mut Physical, start: usize, slices: &[Slice]) {
    let mut i = 0;
    while i < slices.len() {
        let first = &slices[i];
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|(s, k)| {
                Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
            })
            .count();
        if !map(physical, start + i * PAGE, run * PAGE, first.clone()) {
            tracing::warn!(
                at = format_args!("{:#x}", start + i * PAGE),
                run,
                "WATCH2: pages put back to views could not be mapped"
            );
            count(FAILED, 1);
        }
        i += run;
    }
}

/// Makes private the run of `n` pages from `start` (all views of a section, each shown nowhere else). Whether it did.
fn make(physical: &mut Physical, start: usize, n: usize) -> bool {
    let len = n * PAGE;
    let Ok(_ds) = DS.try_write() else {
        count(DS_BUSY, 1);
        WHY.store(1, Ordering::Relaxed);
        return false;
    };
    let began = std::time::Instant::now();
    let Some(slices) = (0..n)
        .map(|i| physical.slice_at(start + i * PAGE))
        .collect::<Option<Vec<Slice>>>()
    else {
        WHY.store(2, Ordering::Relaxed);
        return false;
    };
    // Where the section's bytes are, looked up before anything changes (nothing is looked up or allocated when threads stand).
    let Some(from) = slices
        .iter()
        .map(|slice| slice.section.window(slice.index, 1))
        .collect::<Option<Vec<usize>>>()
    else {
        WHY.store(3, Ordering::Relaxed);
        return false;
    };
    // The title's accesses to the range wait for the change; readers in place of it are held off.
    let _change = changing(false, physical, || vec![(start, len)]);
    unmap(physical, start, len);
    physical
        .holes
        .retain(|&at, _| !(start..start + len).contains(&at));
    // One placeholder: the views side by side are joined (this fails when the range already is one, which is as well).
    // SAFETY: placeholders of ours, which the views were unmapped into.
    unsafe {
        VirtualFree(
            start as *mut c_void,
            len,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        )
    };
    // Private memory in place of the placeholder is there, writable and empty, at once; a thread that comes to it before the
    // bytes are in (it has no fault to hold it) would read zeros and have its writes overwritten. So no other thread runs
    // from before the memory is put there until it is filled.
    let frozen = victory_gpu::freeze_others();
    let mut got = false;
    if frozen.is_some() {
        // SAFETY: the placeholder is the range, whole; write-watched memory in its place.
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                start as *const c_void,
                len,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        got = at as usize == start;
        if got {
            for (i, &from) in from.iter().enumerate() {
                // SAFETY: a page of the new memory; committed bytes of the section's view (the view of the title that was
                // there is unmapped, the pages hold what it wrote).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        from as *const u8,
                        (start + i * PAGE) as *mut u8,
                        PAGE,
                    )
                };
            }
        }
    }
    let frozen_ok = frozen.is_some();
    drop(frozen);
    if !got {
        WHY.store(if frozen_ok { 5 } else { 4 }, Ordering::Relaxed);
        tracing::warn!(at = format_args!("{start:#x}"), n, frozen = frozen_ok, error = %std::io::Error::last_os_error(), "WATCH2: a run could not be made private");
        count(FAILED, 1);
        map_runs(physical, start, &slices);
        return false;
    }
    {
        let mut p = privs_mut();
        for (i, slice) in slices.iter().enumerate() {
            p.pages.insert(key(slice, 0), (start, i));
        }
        p.runs.insert(start, Run { len, slices });
    }
    ALIVE.fetch_add(1, Ordering::AcqRel);
    // As any remapped memory (what was not yet asked about is told written), then made private; the dirty bits are as the
    // fill left them: the first asking finds the whole run written.
    victory_gpu::title_memory_remapped(start, len);
    victory_gpu::title_memory_private(start, len);
    count(MADE, 1);
    count(BLOCKS, n as u64);
    count(MAKE_US, began.elapsed().as_micros() as u64);
    true
}

struct Backer;

static BACKER: Backer = Backer;

impl victory_gpu::PrivateBacker for Backer {
    fn promote(&self, blocks: &[usize]) -> usize {
        if !allowed() {
            return 0;
        }
        let mut units: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &block in blocks {
            units.entry(block / UNIT).or_default().push(block);
        }
        let mut physical = physical();
        let mut made = 0;
        for (unit, hot) in units {
            if BANNED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&unit)
                .is_some_and(|at| at.elapsed() < BAN)
            {
                count(BANNED_UNITS, 1);
                continue;
            }
            // Which pages of the unit can be: a view of a section, shown at no other address.
            let eligible: Vec<bool> = {
                let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
                (0..UNIT)
                    .map(|i| match physical.slice_at((unit * UNIT + i) * PAGE) {
                        None => {
                            count(UNMAPPED, 1);
                            false
                        }
                        Some(slice) if shown.at(&slice).len() != 1 => {
                            count(ALIASED, 1);
                            false
                        }
                        Some(_) => true,
                    })
                    .collect()
            };
            let mut i = 0;
            while i < UNIT {
                if !eligible[i] {
                    i += 1;
                    continue;
                }
                let run = eligible[i..].iter().take_while(|&&e| e).count();
                let (from, to) = (unit * UNIT + i, unit * UNIT + i + run);
                if hot.iter().any(|b| (from..to).contains(b)) {
                    if run < MIN_RUN {
                        count(SHORT, 1);
                    } else if make(&mut physical, from * PAGE, run) {
                        made += run;
                    }
                }
                i += run;
            }
        }
        if made != 0 {
            let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
            static SAID: AtomicU64 = AtomicU64::new(0);
            let said = SAID.fetch_add(1, Ordering::Relaxed);
            if said < 20 || said.is_multiple_of(50) {
                tracing::info!(
                    "WATCH2: {made} blocks made private now; since the start {} runs made ({} blocks, {:.0} us each), {} put back ({:.0} us each); pages left as views: {} shown elsewhere, {} not mapped, {} runs too short, {} units banned, {} DirectStorage writes under way, {} failures",
                    c[MADE],
                    c[BLOCKS],
                    c[MAKE_US] as f64 / c[MADE].max(1) as f64,
                    c[GIVEN],
                    c[GIVE_US] as f64 / c[GIVEN].max(1) as f64,
                    c[ALIASED],
                    c[UNMAPPED],
                    c[SHORT],
                    c[BANNED_UNITS],
                    c[DS_BUSY],
                    c[FAILED]
                );
            }
        }
        made
    }

    fn demote_all(&self) -> usize {
        let mut physical = physical();
        let starts: Vec<usize> = privs().runs.keys().copied().collect();
        starts
            .into_iter()
            .filter(|&start| demote(&mut physical, start, false))
            .count()
    }
}

/// Registers the runtime's half with the GPU side (once).
pub(super) fn register() {
    victory_gpu::set_private_backer(&BACKER);
}

/// For tests: make the run at `start` private now; put the run at `start` back.
#[cfg(test)]
pub(super) fn make_now(start: usize, n: usize) -> bool {
    // (A DirectStorage write of another test, under way, is waited for: the making is left for later when one is.)
    for _ in 0..2000 {
        let mut physical = physical();
        WHY.store(0, Ordering::Relaxed);
        if make(&mut physical, start, n) {
            return true;
        }
        drop(physical);
        // (1: a DirectStorage write under way; 0 and 4: another test's making reset or set it, or no thread could be stopped
        // this time: both are tried again.)
        if !matches!(WHY.load(Ordering::Relaxed), 0 | 1 | 4) {
            panic!(
                "a run could not be made: why {}",
                WHY.load(Ordering::Relaxed)
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    false
}

#[cfg(test)]
pub(super) fn give_back_now(start: usize) -> bool {
    let mut physical = physical();
    demote(&mut physical, start, false)
}

#[cfg(test)]
pub(super) fn is_private(at: usize) -> bool {
    privs()
        .runs
        .range(..=at)
        .next_back()
        .is_some_and(|(start, run)| at < start + run.len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_gpu::PrivateBacker as _;

    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    fn reserve(n: usize) -> usize {
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            n * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(at, 0);
        at
    }

    fn map_at(at: usize, pages: &[usize]) {
        assert_eq!(
            XMemMapPhysicalPages(at as *mut c_void, pages.len(), pages.as_ptr()),
            at as *mut c_void
        );
    }

    fn unmap_at(at: usize, n: usize) {
        assert_eq!(
            XMemMapPhysicalPages(at as *mut c_void, n, std::ptr::null()),
            at as *mut c_void
        );
    }

    /// The offsets of a page the tests write and read.
    const SPOTS: [usize; 3] = [0, 5 * 4096 + 3, PAGE - 1];

    fn put(at: usize, page: usize, spot: usize, value: u8) {
        // SAFETY: mapped read-write memory of the test.
        unsafe { ((at + page * PAGE + SPOTS[spot]) as *mut u8).write_volatile(value) };
    }

    fn get(at: usize, page: usize, spot: usize) -> u8 {
        // SAFETY: as above.
        unsafe { ((at + page * PAGE + SPOTS[spot]) as *const u8).read_volatile() }
    }

    fn kind_of(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Type
        }
    }

    /// The blocks (of the heap at `heap`, `n` pages) an asking after `since` found written, and the asking.
    fn ask(heap: usize, n: usize, since: u64) -> (u64, Vec<usize>) {
        let (now, written) =
            victory_gpu::title_memory_asked(heap, heap + n * PAGE).expect("watched or guarded");
        (
            now,
            written
                .into_iter()
                .filter(|w| w.1 > since)
                .map(|w| w.0 - heap / PAGE)
                .collect(),
        )
    }

    /// A run made private shows what the views showed, is not a view, and its writes are told by the kernel's page.
    #[test]
    fn a_run_made_private_keeps_the_bytes_and_is_asked_about_by_the_page() {
        let pages = allocate(8);
        let heap = reserve(8);
        map_at(heap, &pages);
        for p in 0..8 {
            for s in 0..3 {
                put(heap, p, s, (p * 3 + s + 1) as u8);
            }
        }
        let (first, _) = ask(heap, 8, 0);
        assert!(make_now(heap, 8));
        assert!(is_private(heap + 3 * PAGE) && any());
        assert_eq!(
            kind_of(heap),
            windows_sys::Win32::System::Memory::MEM_PRIVATE
        );
        for p in 0..8 {
            for s in 0..3 {
                assert_eq!(get(heap, p, s), (p * 3 + s + 1) as u8, "page {p} spot {s}");
            }
        }
        // The first asking finds the run written whole (the fill), the next none.
        let (second, blocks) = ask(heap, 8, first);
        assert_eq!(blocks, (0..8).collect::<Vec<_>>());
        let (third, blocks) = ask(heap, 8, second);
        assert!(blocks.is_empty(), "{blocks:?}");
        put(heap, 5, 1, 200);
        let (_, blocks) = ask(heap, 8, third);
        assert_eq!(blocks, [5]);
        assert_eq!(
            victory_gpu::title_memory_parts(&[(heap / PAGE + 5, third)]),
            [1 << 5]
        );
        assert!(give_back_now(heap));
        assert!(
            !is_private(heap) && kind_of(heap) == windows_sys::Win32::System::Memory::MEM_MAPPED
        );
        assert_eq!(get(heap, 5, 1), 200);
        unmap_at(heap, 8);
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    /// Unmapping one page of a run puts the run back to views, bytes and all; the page maps again with its bytes.
    #[test]
    fn unmapping_a_page_of_a_run_gives_the_run_back_with_its_bytes() {
        let pages = allocate(6);
        let heap = reserve(6);
        map_at(heap, &pages);
        assert!(make_now(heap, 6));
        for p in 0..6 {
            put(heap, p, 0, 40 + p as u8);
            put(heap, p, 2, 90 + p as u8);
        }
        unmap_at(heap + 2 * PAGE, 1);
        assert!(!is_private(heap));
        for p in [0, 1, 3, 4, 5] {
            assert_eq!(
                (get(heap, p, 0), get(heap, p, 2)),
                (40 + p as u8, 90 + p as u8),
                "page {p}"
            );
        }
        map_at(heap + 2 * PAGE, &pages[2..3]);
        assert_eq!((get(heap, 2, 0), get(heap, 2, 2)), (42, 92));
        unmap_at(heap, 6);
        assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
    }

    /// Mapping a physical page of a run at a second address puts the run back first: both addresses show one page.
    #[test]
    fn an_alias_of_a_page_of_a_run_is_shared_memory() {
        let pages = allocate(6);
        let heap = reserve(6);
        let other = reserve(2);
        map_at(heap, &pages);
        assert!(make_now(heap, 6));
        put(heap, 4, 0, 7);
        map_at(other, &pages[4..5]);
        assert!(!is_private(heap + 4 * PAGE));
        assert_eq!(get(other, 0, 0), 7);
        put(other, 0, 1, 9);
        assert_eq!(get(heap, 4, 1), 9);
        put(heap, 4, 2, 11);
        assert_eq!(get(other, 0, 2), 11);
        unmap_at(other, 2);
        unmap_at(heap, 6);
        assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
    }

    /// The GPU side's alias copy of a page of a run (`map_alias`) does the same.
    #[test]
    fn a_page_mapping_copy_of_a_run_puts_it_back() {
        let pages = allocate(5);
        let heap = reserve(5);
        let gpu = reserve(3);
        map_at(heap, &pages);
        assert!(make_now(heap, 5));
        put(heap, 1, 0, 33);
        assert!(map_alias(gpu as u64, (heap + PAGE) as u64, PAGE as u64));
        assert!(!is_private(heap + PAGE));
        assert_eq!(get(gpu, 0, 0), 33);
        put(gpu, 0, 1, 34);
        assert_eq!(get(heap, 1, 1), 34);
        assert!(map_alias(gpu as u64, 0, 3 * PAGE as u64));
        unmap_at(heap, 5);
        assert_eq!(XMemFreePhysicalPages(5, pages.as_ptr()), 1);
    }

    /// DirectStorage writes the section's pages: the private memory gets the bytes too, and the GPU side is told.
    #[test]
    fn a_directstorage_write_into_a_run_reaches_the_private_memory() {
        let pages = allocate(4);
        let heap = reserve(4);
        map_at(heap, &pages);
        assert!(make_now(heap, 4));
        let (first, _) = ask(heap, 4, 0);
        let data: Vec<u8> = (0..PAGE + 100).map(|i| (i % 251) as u8 + 1).collect();
        assert!(write_physical(&pages, PAGE - 50, &data));
        pages_written(&pages, PAGE - 50, data.len());
        // SAFETY: the run's memory.
        let seen =
            unsafe { std::slice::from_raw_parts((heap + PAGE - 50) as *const u8, data.len()) };
        assert!(
            seen == &data[..],
            "the bytes at the run are not what DirectStorage wrote"
        );
        let (second, blocks) = ask(heap, 4, first);
        assert_eq!(blocks, [0, 1, 2]);
        // Through a window too, and bytes beside it that the title wrote stay.
        put(heap, 3, 0, 5);
        {
            let mut window = page_window(&pages, 3 * PAGE + 10, 20).expect("one run");
            window.bytes().fill(0x5a);
        }
        // SAFETY: the run's memory.
        assert!(
            unsafe { std::slice::from_raw_parts((heap + 3 * PAGE + 10) as *const u8, 20) }
                .iter()
                .all(|&b| b == 0x5a)
        );
        assert_eq!(get(heap, 3, 0), 5);
        let (_, blocks) = ask(heap, 4, second);
        assert_eq!(blocks, [3]);
        assert!(give_back_now(heap));
        unmap_at(heap, 4);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// The runtime picks the runs: pages shown at another address and short stretches stay views.
    #[test]
    fn the_runs_made_are_unaliased_stretches_of_a_unit() {
        // A unit of the address space of its own.
        let pages = allocate(UNIT);
        let heap = reserve(2 * UNIT);
        let start = heap.next_multiple_of(UNIT * PAGE);
        assert!(start + UNIT * PAGE <= heap + 2 * UNIT * PAGE);
        // (The reservation is one placeholder: the pages are mapped inside it.)
        map_at(start, &pages);
        let pool = reserve(2);
        // Page 10 of the unit is also at another address.
        map_at(pool, &pages[10..11]);
        let hot: Vec<usize> = [3usize, 20, 29].iter().map(|p| start / PAGE + p).collect();
        // (A DirectStorage write of another test, under way, leaves a run for the next call.)
        let mut made = 0;
        for _ in 0..2000 {
            made += BACKER.promote(&hot);
            if made == UNIT - 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // 0..10 and 11..UNIT are runs; each holds a hot block.
        assert_eq!(made, UNIT - 1, "{made}");
        for p in 0..UNIT {
            assert_eq!(is_private(start + p * PAGE), p != 10, "page {p}");
        }
        assert!(any());
        unmap_at(start, UNIT);
        unmap_at(pool, 2);
        assert!(!is_private(start + 3 * PAGE));
        assert_eq!(XMemFreePhysicalPages(UNIT, pages.as_ptr()), 1);
    }

    /// Sequences of mapping, aliasing, unmapping, DirectStorage writes, runs made and given back, title writes and askings
    /// (the model keeps the bytes of each physical page): every address shows the bytes of its page, no run holds a page that
    /// is shown twice, and a write through an address is told by the next asking, after every change.
    #[test]
    fn no_byte_and_no_write_is_lost_across_alias_unalias_remap_and_runs() {
        const HEAP: usize = 12;
        const PHYS: usize = 12;
        for seed in 1..=6u64 {
            let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = |n: usize| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as usize % n
            };
            let pages = allocate(PHYS);
            let heap = reserve(HEAP);
            let pool = reserve(PHYS);
            // What each address shows (a physical page, or none) and what each physical page holds.
            let mut at_heap: [Option<usize>; HEAP] = [None; HEAP];
            let mut at_pool: [Option<usize>; PHYS] = [None; PHYS];
            let mut model = vec![[0u8; 3]; PHYS];
            let mut last = 0u64;
            let mut written: Vec<usize> = Vec::new();
            for step in 0..260 {
                match next(10) {
                    // Map a physical page at a heap address (unmapping what was there).
                    0 | 1 => {
                        let (a, p) = (next(HEAP), next(PHYS));
                        map_at(heap + a * PAGE, &pages[p..p + 1]);
                        at_heap[a] = Some(p);
                    }
                    // Map one at the pool (an alias of wherever it is shown).
                    2 => {
                        let (a, p) = (next(PHYS), next(PHYS));
                        map_at(pool + a * PAGE, &pages[p..p + 1]);
                        at_pool[a] = Some(p);
                    }
                    3 => {
                        let a = next(HEAP);
                        unmap_at(heap + a * PAGE, 1);
                        at_heap[a] = None;
                    }
                    4 => {
                        let a = next(PHYS);
                        unmap_at(pool + a * PAGE, 1);
                        at_pool[a] = None;
                    }
                    // The title writes through a heap address, or a pool address.
                    5 | 6 => {
                        let (s, v) = (next(3), 1 + next(250) as u8);
                        if next(3) == 0 {
                            if let Some(a) = (0..PHYS)
                                .map(|k| (k + next(PHYS)) % PHYS)
                                .find(|&a| at_pool[a].is_some())
                            {
                                put(pool, a, s, v);
                                model[at_pool[a].unwrap()][s] = v;
                            }
                        } else if let Some(a) = (0..HEAP)
                            .map(|k| (k + next(HEAP)) % HEAP)
                            .find(|&a| at_heap[a].is_some())
                        {
                            put(heap, a, s, v);
                            model[at_heap[a].unwrap()][s] = v;
                            written.push(a);
                        }
                    }
                    // DirectStorage writes a physical page.
                    7 => {
                        let p = next(PHYS);
                        let (s, v) = (next(3), 1 + next(250) as u8);
                        let at = SPOTS[s];
                        assert!(write_physical(&pages[p..p + 1], at, &[v]));
                        pages_written(&pages[p..p + 1], at, 1);
                        model[p][s] = v;
                        written.extend((0..HEAP).filter(|&a| at_heap[a] == Some(p)));
                    }
                    // A run made private where the heap has mapped pages side by side that nothing else shows.
                    8 => {
                        let from = next(HEAP - 3);
                        let n = 3 + next(HEAP - from - 2);
                        let ok = (from..from + n).all(|a| {
                            at_heap[a].is_some_and(|p| {
                                (0..HEAP).filter(|&x| at_heap[x] == Some(p)).count()
                                    + (0..PHYS).filter(|&x| at_pool[x] == Some(p)).count()
                                    == 1
                            })
                        });
                        if ok && !(from..from + n).any(|a| is_private(heap + a * PAGE)) {
                            let _ = make_now(heap + from * PAGE, n);
                        }
                    }
                    _ => {
                        // Every run that stands is put back.
                        let starts: Vec<usize> = privs()
                            .runs
                            .range(heap..heap + HEAP * PAGE)
                            .map(|(&s, _)| s)
                            .collect();
                        for s in starts {
                            assert!(give_back_now(s));
                        }
                    }
                }
                // Every address shows the bytes of its page, and a page in a run is shown nowhere else.
                for (a, p) in at_heap.iter().enumerate() {
                    if let Some(p) = p {
                        for s in 0..3 {
                            assert_eq!(
                                get(heap, a, s),
                                model[*p][s],
                                "seed {seed} step {step}: heap {a} page {p} spot {s}"
                            );
                        }
                    }
                }
                for (a, p) in at_pool.iter().enumerate() {
                    if let Some(p) = p {
                        for s in 0..3 {
                            assert_eq!(
                                get(pool, a, s),
                                model[*p][s],
                                "seed {seed} step {step}: pool {a} page {p} spot {s}"
                            );
                        }
                    }
                }
                for a in 0..HEAP {
                    if is_private(heap + a * PAGE) {
                        let p = at_heap[a].expect("a run is over mapped pages");
                        let shown = (0..HEAP).filter(|&x| at_heap[x] == Some(p)).count()
                            + (0..PHYS).filter(|&x| at_pool[x] == Some(p)).count();
                        assert_eq!(
                            shown, 1,
                            "seed {seed} step {step}: page {p} is in a run and shown {shown} times"
                        );
                    }
                }
                // What the title wrote through the heap since the last asking is told by this one.
                if step % 3 == 0 && !written.is_empty() {
                    let (now, blocks) = ask(heap, HEAP, last);
                    for a in written.drain(..).filter(|&a| at_heap[a].is_some()) {
                        assert!(
                            blocks.contains(&a),
                            "seed {seed} step {step}: a write through heap {a} was not told ({blocks:?} after {last})"
                        );
                    }
                    last = now;
                }
            }
            let starts: Vec<usize> = privs()
                .runs
                .range(heap..heap + HEAP * PAGE)
                .map(|(&s, _)| s)
                .collect();
            for s in starts {
                assert!(give_back_now(s));
            }
            unmap_at(heap, HEAP);
            unmap_at(pool, PHYS);
            assert_eq!(XMemFreePhysicalPages(PHYS, pages.as_ptr()), 1);
        }
    }

    /// Title threads write a run's pages while it is made and given back again and again: every thread's last write to
    /// each of its words is there at the end (the change holds the writers back; none lands in memory that is then freed).
    #[test]
    fn writes_are_not_lost_while_a_run_changes_hands() {
        const N: usize = 6;
        const THREADS: usize = 4;
        let pages = allocate(N);
        let heap = reserve(N);
        map_at(heap, &pages);
        let stop = std::sync::atomic::AtomicBool::new(false);
        // (The writers stop when the test fails, too.)
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let last: Vec<std::sync::atomic::AtomicU32> = (0..THREADS * N)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect();
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (stop, last) = (&stop, &last);
                s.spawn(move || {
                    let mut round = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        round = round.wrapping_add(1);
                        for p in 0..N {
                            // SAFETY: the heap's memory, which is a view or a run, there for a title thread.
                            unsafe {
                                ((heap + p * PAGE + 64 * t) as *mut u32).write_volatile(round)
                            };
                            last[t * N + p].store(round, Ordering::Release);
                            // SAFETY: as above.
                            let back = unsafe {
                                ((heap + p * PAGE + 64 * t) as *const u32).read_volatile()
                            };
                            assert!(
                                back >= round,
                                "thread {t} page {p}: wrote {round}, read {back}"
                            );
                        }
                    }
                });
            }
            let _stop = Stop(&stop);
            for _ in 0..60 {
                assert!(make_now(heap, N));
                std::thread::sleep(std::time::Duration::from_millis(2));
                assert!(give_back_now(heap));
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            stop.store(true, Ordering::Relaxed);
        });
        for t in 0..THREADS {
            for p in 0..N {
                // SAFETY: the heap's memory.
                let there = unsafe { ((heap + p * PAGE + 64 * t) as *const u32).read_volatile() };
                assert_eq!(
                    there,
                    last[t * N + p].load(Ordering::Acquire),
                    "thread {t} page {p}: the last write is not there"
                );
            }
        }
        unmap_at(heap, N);
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }
}

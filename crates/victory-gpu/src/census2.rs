//! RAMCENSUS2 (diagnostics, off by default): who owns the process's private bytes.
//!
//! RAM6 found 2.5 to 3.0 GB of the private number that no log line owns: the NVIDIA driver's write-combined commit, the
//! private groups of 32 MB and 8 MB, 0.8 GB of our own large heap blocks, and the title-memory ledger; DLSS /
//! Streamline had no counter at all. `VICTORY_RAM_CENSUS2=1` starts a thread (`victory-census2`, lowest priority) that
//! once every `VICTORY_RAM_CENSUS2_S` seconds (10) walks the process's own address space with `VirtualQuery`, and:
//!
//! * totals it by type (private / mapped / image) x state (commit / reserve) x protection (read-only, read-write,
//!   execute, write-combined, no-cache, guard, ...), each with its resident part (`QueryWorkingSetEx`, sampled, the
//!   answers cached between walks, bounded by a time budget);
//! * totals the private allocations by the size of the allocation (the 4 MiB windows, the 8 MB and 32 MB groups, the
//!   64 MB groups, everything over 64 MB);
//! * gives each allocation an owner where we can: the title's own memory (console addresses), the process heap's
//!   segments, our own heap blocks of 1 MiB and more (a table kept by the counting allocator, with the call stack that
//!   asked), upload and shared buffers (`sites`), modules (the image ranges, by name: the driver, NGX, Streamline,
//!   DXIL) and mapped files; what is left is "unowned", with its top 20 allocations;
//! * prints one compact line per walk and, for the highest private bytes seen (the peak), a detailed dump once it has
//!   stood 30 s (or at once, when it rose by 1 GB since the last dump).
//!
//! The walk's own cost is in every line. The classification is plain code over region lists (tests below).

#![cfg_attr(not(feature = "diagnostics"), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const MIB: u64 = 1 << 20;
const PAGE: u64 = 4096;
/// Console addresses (the title's memory) lie below this; everything the host allocates lies above.
const HOST: usize = 1 << 40;
/// The size of the process heap's segments (`0xfd0000`, 15.8 MB), as the memory map has them.
const HEAP_SEG: u64 = 0xfd_0000;

// ---------------------------------------------------------------------------------------------------------------
// Regions and allocations
// ---------------------------------------------------------------------------------------------------------------

/// The type of a region (`MEM_PRIVATE`, `MEM_MAPPED`, `MEM_IMAGE`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Ty {
    Private = 0,
    Mapped = 1,
    Image = 2,
}

const TY_NAMES: [&str; 3] = ["private", "mapped", "image"];

/// The state of a region that is not free.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum St {
    Commit = 0,
    Reserve = 1,
}

const ST_NAMES: [&str; 2] = ["commit", "reserve"];

/// Protection classes.
pub(crate) const PROTS: usize = 8;
const PROT_NAMES: [&str; PROTS] = ["noaccess", "ro", "rw", "copy", "exec", "wc", "nc", "guard"];
const P_WC: usize = 5;

/// The class of a `Protect` value: write-combined and no-cache win over the access bits, then guard.
pub(crate) fn prot_of(protect: u32) -> usize {
    if protect & 0x400 != 0 {
        P_WC
    } else if protect & 0x200 != 0 {
        6
    } else if protect & 0x100 != 0 {
        7
    } else {
        match protect & 0xff {
            0 | 0x01 => 0,
            0x02 => 1,
            0x04 => 2,
            0x08 => 3,
            _ => 4,
        }
    }
}

/// Whether the access bits allow a write (read-write, write-copy, and the execute forms of both).
fn writable(protect: u32) -> bool {
    protect & 0xcc != 0
}

/// One region the walk found (not free). `frac` is the part of it in the working set, when known.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    pub alloc: usize,
    pub base: usize,
    pub size: u64,
    pub state: St,
    pub ty: Ty,
    pub protect: u32,
    pub frac: Option<f32>,
}

impl Region {
    fn resident(&self) -> u64 {
        (self.size as f64 * f64::from(self.frac.unwrap_or(1.0)).clamp(0.0, 1.0)) as u64
    }
}

/// The regions of one allocation (one `AllocationBase`), added up.
#[derive(Clone, Debug)]
pub(crate) struct Alloc {
    pub base: usize,
    /// All of it, reserved parts included.
    pub whole: u64,
    pub committed: u64,
    pub resident: u64,
    pub ty: Ty,
    /// Bit `p` is set when a committed region of protection class `p` is in it.
    pub prots: u16,
    /// Committed bytes the access bits allow to write.
    pub writable: u64,
    /// The file it maps (images and mapped files), when it was asked.
    pub name: Option<String>,
}

/// Groups regions in address order into allocations.
pub(crate) fn group(regions: &[Region]) -> Vec<Alloc> {
    let mut out: Vec<Alloc> = Vec::new();
    for r in regions {
        if out.last().is_none_or(|a| a.base != r.alloc) {
            out.push(Alloc {
                base: r.alloc,
                whole: 0,
                committed: 0,
                resident: 0,
                ty: r.ty,
                prots: 0,
                writable: 0,
                name: None,
            });
        }
        let Some(a) = out.last_mut() else { continue };
        a.whole += r.size;
        if r.state == St::Commit {
            a.committed += r.size;
            a.resident += r.resident();
            a.prots |= 1 << prot_of(r.protect);
            if writable(r.protect) {
                a.writable += r.size;
            }
        }
    }
    out
}

/// Size classes of an allocation's whole size.
pub(crate) const SIZES: usize = 7;
const SIZE_NAMES: [&str; SIZES] = [
    "<1M",
    "4M (windows)",
    "8M",
    "32M",
    "64M",
    "1M-64M other",
    ">64M",
];
const S_SMALL: usize = 0;
const S_4M: usize = 1;
const S_8M: usize = 2;
const S_32M: usize = 3;
const S_64M: usize = 4;
const S_OTHER: usize = 5;
const S_BIG: usize = 6;

pub(crate) fn size_class(whole: u64) -> usize {
    if whole < MIB {
        S_SMALL
    } else if whole == 4 * MIB {
        S_4M
    } else if whole.abs_diff(8 * MIB) <= 64 << 10 {
        S_8M
    } else if (28 * MIB..=36 * MIB).contains(&whole) {
        S_32M
    } else if (60 * MIB..=68 * MIB).contains(&whole) {
        S_64M
    } else if whole > 68 * MIB {
        S_BIG
    } else {
        S_OTHER
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Owners
// ---------------------------------------------------------------------------------------------------------------

pub(crate) const OWNERS: usize = 10;
const OWNER_NAMES: [&str; OWNERS] = [
    "title heaps (private, console addresses)",
    "title page views (mapped, console addresses)",
    "title page pool (mapped, 1 GB and more)",
    "process heap segments (ours and the runtime's and the driver's small blocks)",
    "our heap blocks of 1 MiB and more",
    "upload buffers (sites)",
    "shared buffers (sites)",
    "modules (image ranges)",
    "mapped files and sections at host addresses",
    "UNOWNED",
];
const O_TITLE_HEAP: usize = 0;
const O_TITLE_VIEWS: usize = 1;
const O_TITLE_POOL: usize = 2;
const O_HEAP_SEG: usize = 3;
const O_OURS: usize = 4;
const O_UPLOAD: usize = 5;
const O_SHARED: usize = 6;
const O_MODULE: usize = 7;
const O_FILE: usize = 8;
const O_UNOWNED: usize = 9;

/// Bytes of an address range we know the owner of (a large heap block of ours, an upload buffer).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Claim {
    pub start: usize,
    pub len: u64,
    pub owner: usize,
}

/// The bytes claimed by owner inside `[base, base + whole)`: claims that start in it (`claims` sorted by start).
pub(crate) fn claimed(claims: &[Claim], base: usize, whole: u64) -> [u64; OWNERS] {
    let mut out = [0u64; OWNERS];
    let end = base.saturating_add(whole as usize);
    let from = claims.partition_point(|c| c.start < base);
    for c in claims[from..].iter().take_while(|c| c.start < end) {
        out[c.owner.min(OWNERS - 1)] += c.len;
    }
    out
}

/// The module bucket of a file name (images): what prices the driver, NGX, Streamline and the shader compiler.
pub(crate) fn bucket_of(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    let n = n.rsplit(['\\', '/']).next().unwrap_or(&n);
    if n.starts_with("nvwgf2um") {
        "NVIDIA user-mode driver (nvwgf2um*)"
    } else if n.starts_with("nvngx") || n.starts_with("_nvngx") || n.starts_with("nvsdk_ngx") {
        "NGX (nvngx*: DLSS)"
    } else if n.starts_with("sl.") || n.starts_with("sl_") || n.contains("streamline") {
        "Streamline (sl.*)"
    } else if n.starts_with("dxil") || n.starts_with("dxcompiler") {
        "shader compiler (dxil, dxcompiler)"
    } else if n.starts_with("d3d12") || n.starts_with("dxgi") || n.starts_with("d3d11") {
        "Direct3D runtime"
    } else if n.starts_with("victory") {
        "victory exe"
    } else if n.starts_with("nv") {
        "NVIDIA other"
    } else {
        "system and other"
    }
}

/// An amount of bytes in a number of allocations and how much of it is in the working set.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Cell {
    pub n: u32,
    pub bytes: u64,
    pub res: u64,
}

impl Cell {
    fn add(&mut self, bytes: u64, res: u64) {
        self.n += 1;
        self.bytes += bytes;
        self.res += res;
    }
}

/// An unowned allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Top {
    pub base: usize,
    pub whole: u64,
    pub bytes: u64,
    pub res: u64,
    pub ty: Ty,
    pub prots: u16,
    pub class: usize,
}

/// Everything one walk says.
#[derive(Clone, Default, Debug)]
pub(crate) struct Census {
    /// Type x state x protection, by region (`bytes` of committed or reserved address space, `res` of it in memory).
    pub matrix: [[[Cell; PROTS]; 2]; 3],
    /// Private committed allocations by size class, ordinary and write-combined.
    pub sizes: [[Cell; 2]; SIZES],
    pub owners: [Cell; OWNERS],
    pub unowned_sizes: [Cell; SIZES],
    pub unowned_wc: Cell,
    pub top: Vec<Top>,
    /// Images by file name (commit, in memory) and the committed bytes that are writable.
    pub modules: Vec<(String, Cell, u64)>,
    pub buckets: Vec<(&'static str, Cell)>,
    pub files: Vec<(String, Cell)>,
    pub regions: usize,
    pub allocs: usize,
    /// Text lines of what only the live process knows (large blocks of ours, the D3D ledger, sites).
    pub extra: Vec<String>,
}

/// How many of the unowned allocations the dump lists.
const TOP: usize = 20;

/// Totals the walk and gives each allocation an owner. `allocs` is `group(regions)` with the names of the images and
/// mapped files filled in; `claims` is sorted by start.
pub(crate) fn classify(regions: &[Region], allocs: &[Alloc], claims: &[Claim]) -> Census {
    let mut c = Census {
        regions: regions.len(),
        allocs: allocs.len(),
        ..Census::default()
    };
    for r in regions {
        let cell = &mut c.matrix[r.ty as usize][r.state as usize][prot_of(r.protect)];
        cell.add(
            r.size,
            if r.state == St::Commit {
                r.resident()
            } else {
                0
            },
        );
    }
    let mut modules: HashMap<String, (Cell, u64)> = HashMap::new();
    let mut files: HashMap<String, Cell> = HashMap::new();
    let mut buckets: HashMap<&'static str, Cell> = HashMap::new();
    let mut top: Vec<Top> = Vec::new();
    for a in allocs.iter().filter(|a| a.committed > 0) {
        // The part of the allocation's resident bytes that `bytes` of its commit stand for.
        let res_of = |bytes: u64| {
            ((u128::from(a.resident) * u128::from(bytes)) / u128::from(a.committed)) as u64
        };
        let class = size_class(a.whole);
        let wc = a.prots & (1 << P_WC) != 0;
        if a.ty == Ty::Private {
            c.sizes[class][usize::from(wc)].add(a.committed, a.resident);
        }
        match a.ty {
            Ty::Image => {
                let name = a.name.clone().unwrap_or_else(|| "(unnamed image)".into());
                c.owners[O_MODULE].add(a.committed, a.resident);
                buckets
                    .entry(bucket_of(&name))
                    .or_default()
                    .add(a.committed, a.resident);
                let m = modules.entry(name).or_default();
                m.0.add(a.committed, a.resident);
                m.1 += a.writable;
            }
            Ty::Mapped if a.base < HOST => {
                let owner = if a.whole >= 1 << 30 {
                    O_TITLE_POOL
                } else {
                    O_TITLE_VIEWS
                };
                c.owners[owner].add(a.committed, a.resident);
            }
            Ty::Mapped => {
                let name = a
                    .name
                    .clone()
                    .unwrap_or_else(|| "(section with no file)".into());
                c.owners[O_FILE].add(a.committed, a.resident);
                files.entry(name).or_default().add(a.committed, a.resident);
            }
            Ty::Private if a.base < HOST => c.owners[O_TITLE_HEAP].add(a.committed, a.resident),
            Ty::Private if a.whole == HEAP_SEG => c.owners[O_HEAP_SEG].add(a.committed, a.resident),
            Ty::Private => {
                let mut got = claimed(claims, a.base, a.whole);
                let sum: u64 = got.iter().sum();
                if sum > a.committed {
                    // Claims over the commit (a buffer's whole mapping where part is not committed): scale to it.
                    for g in &mut got {
                        *g = (u128::from(*g) * u128::from(a.committed) / u128::from(sum)) as u64;
                    }
                }
                let mut owned = 0;
                for owner in [O_OURS, O_UPLOAD, O_SHARED] {
                    if got[owner] > 0 {
                        c.owners[owner].add(got[owner], res_of(got[owner]));
                        owned += got[owner];
                    }
                }
                let rest = a.committed - owned;
                if rest > 0 {
                    c.owners[O_UNOWNED].add(rest, res_of(rest));
                    c.unowned_sizes[class].add(rest, res_of(rest));
                    if wc {
                        c.unowned_wc.add(rest, res_of(rest));
                    }
                    top.push(Top {
                        base: a.base,
                        whole: a.whole,
                        bytes: rest,
                        res: res_of(rest),
                        ty: a.ty,
                        prots: a.prots,
                        class,
                    });
                }
            }
        }
    }
    top.sort_by(|x, y| y.bytes.cmp(&x.bytes).then(x.base.cmp(&y.base)));
    top.truncate(TOP);
    c.top = top;
    let mut modules: Vec<(String, Cell, u64)> = modules
        .into_iter()
        .map(|(k, (cell, w))| (k, cell, w))
        .collect();
    modules.sort_by(|x, y| y.1.bytes.cmp(&x.1.bytes).then(x.0.cmp(&y.0)));
    c.modules = modules;
    let mut buckets: Vec<(&'static str, Cell)> = buckets.into_iter().collect();
    buckets.sort_by(|x, y| y.1.bytes.cmp(&x.1.bytes).then(x.0.cmp(y.0)));
    c.buckets = buckets;
    let mut files: Vec<(String, Cell)> = files.into_iter().collect();
    files.sort_by(|x, y| y.1.bytes.cmp(&x.1.bytes).then(x.0.cmp(&y.0)));
    c.files = files;
    c
}

// ---------------------------------------------------------------------------------------------------------------
// Sampling of the working set
// ---------------------------------------------------------------------------------------------------------------

/// How many pages of a region of `size` bytes are asked about when one is asked per `step` bytes (at least two, at most
/// 4096, never more than the region has).
pub(crate) fn sample_count(size: u64, step: u64) -> u64 {
    let pages = size / PAGE;
    size.div_ceil(step.max(PAGE)).clamp(2, 4096).min(pages)
}

/// The address of sample `i` of `n` in a region.
pub(crate) fn sample_at(base: usize, size: u64, n: u64, i: u64) -> usize {
    base + ((i * size / n.max(1)) & !(PAGE - 1)) as usize
}

/// The cache key of a region's answer.
pub(crate) type Key = (usize, u64, u32);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cached {
    pub frac: f32,
    pub stamp: u64,
}

/// The order the committed regions are asked about: those with no answer cached first (the biggest first), then the
/// oldest answers. The walk asks from the front until its time is up.
pub(crate) fn ask_order(regions: &[Region], cache: &HashMap<Key, Cached>) -> Vec<usize> {
    let mut fresh: Vec<usize> = Vec::new();
    let mut stale: Vec<(u64, usize)> = Vec::new();
    for (i, r) in regions
        .iter()
        .enumerate()
        .filter(|(_, r)| r.state == St::Commit && r.size >= PAGE)
    {
        match cache.get(&(r.base, r.size, r.protect)) {
            None => fresh.push(i),
            Some(c) => stale.push((c.stamp, i)),
        }
    }
    fresh.sort_by_key(|&i| (std::cmp::Reverse(regions[i].size), i));
    stale.sort_unstable();
    fresh
        .into_iter()
        .chain(stale.into_iter().map(|(_, i)| i))
        .collect()
}

/// The step for the next walk: coarser when this one ran out of time or used most of it, finer when it used little.
pub(crate) fn next_step(step: u64, used_us: u64, budget_us: u64, timed_out: bool) -> u64 {
    const MIN: u64 = 64 << 10;
    const MAX: u64 = 4 << 20;
    if timed_out || used_us * 10 > budget_us * 8 {
        (step * 3 / 2).clamp(MIN, MAX)
    } else if used_us * 4 < budget_us {
        (step * 2 / 3).clamp(MIN, MAX)
    } else {
        step.clamp(MIN, MAX)
    }
}

/// Gives every committed region without an answer the mean fraction of its (type, protection) class, or of all of them.
/// Returns the share of committed bytes that is estimated this way, in percent.
pub(crate) fn fill_unknown(regions: &mut [Region]) -> u32 {
    let mut sums = [[(0f64, 0f64); PROTS]; 3];
    let (mut all_hit, mut all_total) = (0f64, 0f64);
    let (mut unknown, mut total) = (0u64, 0u64);
    for r in regions.iter().filter(|r| r.state == St::Commit) {
        total += r.size;
        match r.frac {
            Some(f) => {
                let s = &mut sums[r.ty as usize][prot_of(r.protect)];
                s.0 += f64::from(f) * r.size as f64;
                s.1 += r.size as f64;
                all_hit += f64::from(f) * r.size as f64;
                all_total += r.size as f64;
            }
            None => unknown += r.size,
        }
    }
    let overall = if all_total > 0.0 {
        all_hit / all_total
    } else {
        1.0
    };
    for r in regions
        .iter_mut()
        .filter(|r| r.state == St::Commit && r.frac.is_none())
    {
        let s = sums[r.ty as usize][prot_of(r.protect)];
        let frac = if s.1 > 0.0 { s.0 / s.1 } else { overall };
        r.frac = Some(frac as f32);
    }
    if total == 0 {
        0
    } else {
        (unknown * 100 / total) as u32
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Schedule and peak
// ---------------------------------------------------------------------------------------------------------------

/// A walk is made earlier than its time when the private bytes passed the highest walked by this much.
const CHASE: u64 = 128 * MIB;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    Tick,
    Chase,
}

/// When to walk.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sched {
    pub every: u64,
    pub chase_gap: u64,
    pub last: Option<u64>,
    pub walked_max: u64,
}

impl Sched {
    pub(crate) fn decide(&self, now: u64, private: u64) -> Option<Why> {
        let since = self.last.map_or(u64::MAX, |l| now.saturating_sub(l));
        if since >= self.every {
            Some(Why::Tick)
        } else if private > self.walked_max.saturating_add(CHASE) && since >= self.chase_gap {
            Some(Why::Chase)
        } else {
            None
        }
    }

    pub(crate) fn walked(&mut self, now: u64, private: u64) {
        self.last = Some(now);
        self.walked_max = self.walked_max.max(private);
    }
}

/// The walk's header.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Header {
    pub t: u64,
    pub private: u64,
    pub ws: u64,
    pub why: Why,
}

/// The cost of one walk, and of all of them.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Cost {
    pub total_us: u64,
    pub walk_us: u64,
    pub ws_us: u64,
    pub samples: u64,
    pub step: u64,
    pub est_pct: u32,
    pub timed_out: bool,
    pub truncated: bool,
    /// CPU time of the thread so far (ms) and its walks.
    pub cpu_ms: u64,
    pub walks: u64,
}

/// Seconds the peak must stand before its dump, and the rise since the last dump that makes a dump at once.
const SETTLE: u64 = 30;
const RISE: u64 = 1024 * MIB;
/// A dump for a rise is made only from this high, at most three times, and 20 s after the last dump.
const RISE_FLOOR: u64 = 8 * 1024 * MIB;
const MAX_RISING: u32 = 3;
const MIN_GAP: u64 = 20;
const MAX_DUMPS: u32 = 8;

/// The highest private bytes of a walk and its census.
#[derive(Default)]
pub(crate) struct Peak {
    pub max: u64,
    pub at: u64,
    pub snap: Option<(Header, Census)>,
    dumped_max: u64,
    dumped_at: Option<u64>,
    dumps: u32,
    rising: u32,
}

impl Peak {
    /// A walk made at `now`: kept when it is the highest.
    pub(crate) fn offer(&mut self, now: u64, header: Header, census: &Census) -> bool {
        if header.private > self.max {
            self.max = header.private;
            self.at = now;
            self.snap = Some((header, census.clone()));
            true
        } else {
            false
        }
    }

    /// Whether the kept census is to be dumped now, and why: it stood `SETTLE` seconds ("settled"), or it is `RISE`
    /// above the last dump and 8 GB or more, 20 s after the last dump ("rising", three times at most).
    pub(crate) fn dump_due(&self, now: u64) -> Option<&'static str> {
        if self.snap.is_none() || self.dumps >= MAX_DUMPS || self.dumped_max == self.max {
            return None;
        }
        if now.saturating_sub(self.at) >= SETTLE {
            return Some("settled");
        }
        let since = self.dumped_at.map_or(u64::MAX, |d| now.saturating_sub(d));
        (self.max >= RISE_FLOOR
            && self.max >= self.dumped_max + RISE
            && since >= MIN_GAP
            && self.rising < MAX_RISING)
            .then_some("rising")
    }

    pub(crate) fn dumped(&mut self, now: u64, why: &str) {
        self.dumped_max = self.max;
        self.dumped_at = Some(now);
        self.dumps += 1;
        self.rising += u32::from(why == "rising");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Our large heap blocks
// ---------------------------------------------------------------------------------------------------------------

/// Blocks of this many bytes and more are kept in the table.
pub(crate) const LARGE_MIN: usize = 1 << 20;
/// Return addresses kept for each.
pub(crate) const FRAMES: usize = 8;
const PROBES: usize = 64;

struct Slot {
    at: AtomicUsize,
    size: AtomicU64,
    frames: [AtomicUsize; FRAMES],
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            at: AtomicUsize::new(0),
            size: AtomicU64::new(0),
            frames: [const { AtomicUsize::new(0) }; FRAMES],
        }
    }
}

/// A block of ours that was kept: where, how big, who asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub at: usize,
    pub size: u64,
    pub frames: [usize; FRAMES],
}

/// A fixed table of the large blocks alive, filled from inside the allocator (no allocation, no lock).
pub(crate) struct Table<const N: usize> {
    slots: [Slot; N],
    dropped: AtomicU64,
    unmatched: AtomicU64,
}

impl<const N: usize> Table<N> {
    pub(crate) const fn new() -> Self {
        Table {
            slots: [const { Slot::new() }; N],
            dropped: AtomicU64::new(0),
            unmatched: AtomicU64::new(0),
        }
    }

    fn start(at: usize) -> usize {
        ((((at >> 12) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) % N
    }

    pub(crate) fn insert(&self, at: usize, size: u64, frames: &[usize; FRAMES]) -> bool {
        let start = Self::start(at);
        for i in 0..PROBES.min(N) {
            let slot = &self.slots[(start + i) % N];
            if slot.at.compare_exchange(0, at, Relaxed, Relaxed).is_ok() {
                for (f, v) in slot.frames.iter().zip(frames) {
                    f.store(*v, Relaxed);
                }
                slot.size.store(size, Relaxed);
                return true;
            }
        }
        self.dropped.fetch_add(1, Relaxed);
        false
    }

    pub(crate) fn remove(&self, at: usize) -> bool {
        let start = Self::start(at);
        for i in 0..PROBES.min(N) {
            let slot = &self.slots[(start + i) % N];
            if slot.at.load(Relaxed) == at {
                slot.size.store(0, Relaxed);
                slot.at.store(0, Relaxed);
                return true;
            }
        }
        self.unmatched.fetch_add(1, Relaxed);
        false
    }

    pub(crate) fn snapshot(&self) -> Vec<Block> {
        self.slots
            .iter()
            .filter_map(|s| {
                let at = s.at.load(Relaxed);
                let size = s.size.load(Relaxed);
                (at != 0 && size != 0).then(|| Block {
                    at,
                    size,
                    frames: std::array::from_fn(|i| s.frames[i].load(Relaxed)),
                })
            })
            .collect()
    }

    /// Insertions the table had no room for, and removals of blocks it never saw.
    pub(crate) fn lost(&self) -> (u64, u64) {
        (self.dropped.load(Relaxed), self.unmatched.load(Relaxed))
    }
}

/// Blocks with the same stack: (frames, how many, bytes), the biggest first.
pub(crate) fn by_stack(blocks: &[Block]) -> Vec<([usize; FRAMES], u64, u64)> {
    let mut map: HashMap<[usize; FRAMES], (u64, u64)> = HashMap::new();
    for b in blocks {
        let e = map.entry(b.frames).or_default();
        e.0 += 1;
        e.1 += b.size;
    }
    let mut v: Vec<([usize; FRAMES], u64, u64)> = map
        .into_iter()
        .map(|(k, (n, bytes))| (k, n, bytes))
        .collect();
    v.sort_by(|x, y| y.2.cmp(&x.2).then(x.0.cmp(&y.0)));
    v
}

#[cfg(feature = "diagnostics")]
static LARGE: Table<2048> = Table::new();
#[cfg(feature = "diagnostics")]
static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The counting allocator made a block of `size` bytes at `at`, or released it (`made` false). Does nothing until the
/// census is on, and for blocks under 1 MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn large(at: *mut u8, size: usize, made: bool) {
    if size < LARGE_MIN || !ENABLED.load(Relaxed) {
        return;
    }
    if made {
        let mut frames = [0usize; FRAMES];
        live::capture(&mut frames);
        LARGE.insert(at as usize, size as u64, &frames);
    } else {
        LARGE.remove(at as usize);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------------------------------------------

fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

fn pair(c: &Cell) -> String {
    format!("{}/{}", mb(c.bytes), mb(c.res))
}

fn sum_cells<'a>(cells: impl Iterator<Item = &'a Cell>) -> Cell {
    cells.fold(Cell::default(), |mut s, c| {
        s.n += c.n;
        s.bytes += c.bytes;
        s.res += c.res;
        s
    })
}

fn prots_text(mask: u16) -> String {
    let names: Vec<&str> = (0..PROTS)
        .filter(|p| mask & (1 << p) != 0)
        .map(|p| PROT_NAMES[p])
        .collect();
    if names.is_empty() {
        "-".into()
    } else {
        names.join("+")
    }
}

/// The one compact line of a walk. MB everywhere; "a/b" is committed / in the working set.
pub(crate) fn line(c: &Census, h: &Header, cost: &Cost) -> String {
    let m = &c.matrix;
    let private = &m[Ty::Private as usize][St::Commit as usize];
    let other = sum_cells([0, 1, 3, 4, 7].iter().map(|&p| &private[p]));
    let mapped = sum_cells(m[Ty::Mapped as usize][St::Commit as usize].iter());
    let image = sum_cells(m[Ty::Image as usize][St::Commit as usize].iter());
    let private_all = sum_cells(private.iter());
    let reserve = |ty: Ty| mb(sum_cells(m[ty as usize][St::Reserve as usize].iter()).bytes);
    let size = |class: usize| sum_cells(c.sizes[class].iter());
    let owner = |o: usize| pair(&c.owners[o]);
    let writable: u64 = c.modules.iter().map(|m| m.2).sum();
    format!(
        "census2 t={}s({}) priv={} ws={} walks={} | private commit {} (rw {} wc {} nc {} other {}) | mapped {} | image {} (writable {}) \
         | reserved: private {} mapped {} image {} | groups n/commit/res: w4M {}/{} g8M {}/{} g32M {}/{} g64M {}/{} big {}/{} | owners: title {} + {} + {} \
         heapseg {} ours>=1M {} upload {} shared {} modules {} files {} UNOWNED {} (wc {}) | cost {} ms (walk {} ws {}; {} regions, {} samples at {}K, \
         {}% estimated{}{}) thread cpu {} ms",
        h.t,
        if h.why == Why::Tick { "tick" } else { "chase" },
        mb(h.private),
        mb(h.ws),
        cost.walks,
        pair(&private_all),
        pair(&private[2]),
        pair(&private[P_WC]),
        pair(&private[6]),
        pair(&other),
        pair(&mapped),
        pair(&image),
        mb(writable),
        reserve(Ty::Private),
        reserve(Ty::Mapped),
        reserve(Ty::Image),
        size(S_4M).n,
        pair(&size(S_4M)),
        size(S_8M).n,
        pair(&size(S_8M)),
        size(S_32M).n,
        pair(&size(S_32M)),
        size(S_64M).n,
        pair(&size(S_64M)),
        size(S_BIG).n,
        pair(&size(S_BIG)),
        owner(O_TITLE_HEAP),
        owner(O_TITLE_VIEWS),
        owner(O_TITLE_POOL),
        owner(O_HEAP_SEG),
        owner(O_OURS),
        owner(O_UPLOAD),
        owner(O_SHARED),
        owner(O_MODULE),
        owner(O_FILE),
        owner(O_UNOWNED),
        pair(&c.unowned_wc),
        cost.total_us / 1000,
        cost.walk_us / 1000,
        cost.ws_us / 1000,
        c.regions,
        cost.samples,
        cost.step >> 10,
        cost.est_pct,
        if cost.timed_out { ", ws time up" } else { "" },
        if cost.truncated {
            ", WALK TRUNCATED"
        } else {
            ""
        },
        cost.cpu_ms,
    )
}

/// The detailed dump of a census (the peak): several lines.
pub(crate) fn dump(c: &Census, h: &Header, why: &str) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!(
        "census2 peak ({why}): walk at t={}s, private {} MB, working set {} MB, {} regions in {} allocations. \
         MB below are committed/in the working set unless said",
        h.t,
        mb(h.private),
        mb(h.ws),
        c.regions,
        c.allocs
    ));
    // Type x state x protection.
    let mut rows: Vec<String> = Vec::new();
    for ty in 0..3 {
        for st in 0..2 {
            for p in 0..PROTS {
                let cell = &c.matrix[ty][st][p];
                if cell.bytes >= MIB {
                    rows.push(if st == 0 {
                        format!(
                            "{} commit {}: {} ({} regions)",
                            TY_NAMES[ty],
                            PROT_NAMES[p],
                            pair(cell),
                            cell.n
                        )
                    } else {
                        format!(
                            "{} {} {}: {} MB ({} regions)",
                            TY_NAMES[ty],
                            ST_NAMES[st],
                            PROT_NAMES[p],
                            mb(cell.bytes),
                            cell.n
                        )
                    });
                }
            }
        }
    }
    out.push(format!(
        "census2 peak type x state x protection: {}",
        rows.join("; ")
    ));
    // Private allocations by size class.
    let sizes: Vec<String> = (0..SIZES)
        .filter(|&s| c.sizes[s][0].n + c.sizes[s][1].n > 0)
        .map(|s| {
            format!(
                "{}: {} allocations {} (write-combined {} in {}); unowned {}",
                SIZE_NAMES[s],
                c.sizes[s][0].n + c.sizes[s][1].n,
                pair(&sum_cells(c.sizes[s].iter())),
                pair(&c.sizes[s][1]),
                c.sizes[s][1].n,
                pair(&c.unowned_sizes[s])
            )
        })
        .collect();
    out.push(format!(
        "census2 peak private commit by the allocation's whole size: {}",
        sizes.join("; ")
    ));
    // Owners.
    let owners: Vec<String> = (0..OWNERS)
        .filter(|&o| c.owners[o].n > 0)
        .map(|o| {
            format!(
                "{}: {} in {}",
                OWNER_NAMES[o],
                pair(&c.owners[o]),
                c.owners[o].n
            )
        })
        .collect();
    out.push(format!("census2 peak owners: {}", owners.join("; ")));
    // Modules.
    let buckets: Vec<String> = c
        .buckets
        .iter()
        .map(|(n, cell)| format!("{n}: {}", pair(cell)))
        .collect();
    out.push(format!(
        "census2 peak images by group: {}",
        buckets.join("; ")
    ));
    let modules: Vec<String> = c
        .modules
        .iter()
        .take(14)
        .map(|(n, cell, w)| format!("{n} {} (writable {})", pair(cell), mb(*w)))
        .collect();
    out.push(format!(
        "census2 peak images, the biggest {} of {}: {}",
        modules.len(),
        c.modules.len(),
        modules.join("; ")
    ));
    let files: Vec<String> = c
        .files
        .iter()
        .take(8)
        .map(|(n, cell)| format!("{n} {} in {}", pair(cell), cell.n))
        .collect();
    out.push(format!(
        "census2 peak mapped files and sections at host addresses: {}",
        files.join("; ")
    ));
    for line in &c.extra {
        out.push(format!("census2 peak {line}"));
    }
    // The unowned allocations.
    for (i, t) in c.top.iter().enumerate() {
        out.push(format!(
            "census2 peak unowned #{}: {:#x} whole {:.2} MB ({}), unowned commit {:.2} MB, in memory {:.2} MB, {} {}",
            i + 1,
            t.base,
            t.whole as f64 / MIB as f64,
            SIZE_NAMES[t.class],
            t.bytes as f64 / MIB as f64,
            t.res as f64 / MIB as f64,
            TY_NAMES[t.ty as usize],
            prots_text(t.prots),
        ));
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// The thread (diagnostics builds)
// ---------------------------------------------------------------------------------------------------------------

#[cfg(feature = "diagnostics")]
pub(crate) use live::ensure_started;

#[cfg(feature = "diagnostics")]
mod live {
    use super::*;
    use std::ffi::c_void;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleExW};
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::{K32GetMappedFileNameW, K32QueryWorkingSetEx};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetThreadTimes, SetThreadPriority,
        THREAD_PRIORITY_LOWEST,
    };

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_FREE: u32 = 0x1_0000;
    const MEM_MAPPED: u32 = 0x4_0000;
    const MEM_IMAGE: u32 = 0x100_0000;

    /// The call stack of the block being made: the frames above the allocator's own, as far as `FRAMES` go.
    pub(super) fn capture(frames: &mut [usize; FRAMES]) {
        let mut raw = [std::ptr::null_mut::<c_void>(); FRAMES];
        // SAFETY: a buffer of that many entries; the hash is not asked for.
        let n = unsafe {
            RtlCaptureStackBackTrace(2, FRAMES as u32, raw.as_mut_ptr(), std::ptr::null_mut())
        } as usize;
        for (f, r) in frames.iter_mut().zip(raw.iter().take(n)) {
            *f = *r as usize;
        }
    }

    fn flag(name: &str) -> bool {
        std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
    }

    fn number(name: &str, default: u64) -> u64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
    }

    /// Starts the thread, once, when `VICTORY_RAM_CENSUS2` is set (asked from the once-a-second sweep: the allocator
    /// keeps its table of large blocks from then on).
    pub(crate) fn ensure_started() {
        static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if STARTED.load(Relaxed) || STARTED.swap(true, Relaxed) {
            return;
        }
        if !flag("VICTORY_RAM_CENSUS2") {
            return;
        }
        ENABLED.store(true, Relaxed);
        let every = number("VICTORY_RAM_CENSUS2_S", 10).max(2);
        let budget = number("VICTORY_RAM_CENSUS2_MS", 250).clamp(20, 5000);
        if std::thread::Builder::new()
            .name("victory-census2".into())
            .spawn(move || run(every, budget))
            .is_err()
        {
            ENABLED.store(false, Relaxed);
        }
    }

    fn thread_cpu_ms() -> u64 {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut c, mut e, mut k, mut u) = (zero, zero, zero, zero);
        // SAFETY: our own thread and four out structures.
        let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } != 0;
        let t =
            |f: FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) / 10_000;
        if ok { t(k) + t(u) } else { 0 }
    }

    /// The last part of a path: the file name.
    fn base_name(path: &str) -> &str {
        path.rsplit('\\').next().unwrap_or(path)
    }

    /// `module+offset` of an address.
    fn resolve(addr: usize) -> String {
        if addr == 0 {
            return "0".into();
        }
        let mut module = std::ptr::null_mut::<c_void>();
        // SAFETY: from-address lookup (4) that leaves the count alone (2); the address is only looked up.
        let ok = unsafe { GetModuleHandleExW(4 | 2, addr as *const u16, &mut module) } != 0;
        if !ok || module.is_null() {
            return format!("{addr:#x}");
        }
        let mut name = [0u16; 260];
        // SAFETY: a buffer of that many characters.
        let n =
            unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
        let text = String::from_utf16_lossy(&name[..n.min(name.len())]);
        format!("{}+{:#x}", base_name(&text), addr - module as usize)
    }

    struct Walker {
        regions: Vec<Region>,
        cache: HashMap<Key, Cached>,
        names: HashMap<usize, (u64, Option<String>)>,
        step: u64,
        stamp: u64,
        asked: Vec<[usize; 2]>,
        owner_of: Vec<u32>,
        hits: Vec<u32>,
        total: Vec<u32>,
    }

    impl Walker {
        fn new() -> Walker {
            Walker {
                regions: Vec::with_capacity(1 << 16),
                cache: HashMap::new(),
                names: HashMap::new(),
                step: 256 << 10,
                stamp: 0,
                asked: Vec::with_capacity(4096),
                owner_of: Vec::with_capacity(4096),
                hits: Vec::new(),
                total: Vec::new(),
            }
        }

        /// Reads every region of the address space. True when the time ran out first.
        fn walk(&mut self, deadline: Instant) -> bool {
            self.regions.clear();
            let mut at = 0usize;
            let mut n = 0u32;
            loop {
                // SAFETY: plain data filled in by the query.
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a valid out pointer of the right size.
                if unsafe { VirtualQuery(at as *const c_void, &mut m, size_of_val(&m)) } == 0 {
                    break;
                }
                let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
                if m.State != MEM_FREE {
                    self.regions.push(Region {
                        alloc: m.AllocationBase as usize,
                        base: m.BaseAddress as usize,
                        size: m.RegionSize as u64,
                        state: if m.State == MEM_COMMIT {
                            St::Commit
                        } else {
                            St::Reserve
                        },
                        ty: match m.Type {
                            MEM_IMAGE => Ty::Image,
                            MEM_MAPPED => Ty::Mapped,
                            _ => Ty::Private,
                        },
                        protect: m.Protect,
                        frac: None,
                    });
                }
                if next <= at {
                    break;
                }
                at = next;
                n += 1;
                if n % 2048 == 0 {
                    if Instant::now() > deadline {
                        return true;
                    }
                    // A query of a big region holds up other threads' memory calls for its length: give way often.
                    std::thread::yield_now();
                }
            }
            false
        }

        fn flush(&mut self) -> bool {
            if self.asked.is_empty() {
                return true;
            }
            // SAFETY: our own process; `asked` holds that many entries of two words each, as the call fills them in.
            let ok = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    self.asked.as_mut_ptr().cast(),
                    (self.asked.len() * 16) as u32,
                )
            } != 0;
            if ok {
                for (a, &i) in self.asked.iter().zip(&self.owner_of) {
                    self.total[i as usize] += 1;
                    // Bit 0 of the answer: the page is in the process's memory.
                    self.hits[i as usize] += u32::from(a[1] & 1 != 0);
                }
            }
            self.asked.clear();
            self.owner_of.clear();
            ok
        }

        /// Asks the working set about pages of the committed regions until the time is up. Returns (samples, timed out).
        fn sample(&mut self, deadline: Instant) -> (u64, bool) {
            let n = self.regions.len();
            self.hits.clear();
            self.hits.resize(n, 0);
            self.total.clear();
            self.total.resize(n, 0);
            let order = ask_order(&self.regions, &self.cache);
            let mut samples = 0u64;
            let mut timed_out = false;
            'regions: for i in order {
                let r = self.regions[i];
                let count = sample_count(r.size, self.step);
                for k in 0..count {
                    self.asked.push([sample_at(r.base, r.size, count, k), 0]);
                    self.owner_of.push(i as u32);
                    samples += 1;
                    if self.asked.len() == 4096 {
                        if !self.flush() || Instant::now() > deadline {
                            timed_out = true;
                            break 'regions;
                        }
                    }
                }
            }
            if !timed_out {
                self.flush();
            } else {
                self.asked.clear();
                self.owner_of.clear();
            }
            self.stamp += 1;
            let stamp = self.stamp;
            for (i, r) in self
                .regions
                .iter_mut()
                .enumerate()
                .filter(|(_, r)| r.state == St::Commit)
            {
                let key = (r.base, r.size, r.protect);
                if self.total[i] > 0 {
                    let frac = self.hits[i] as f32 / self.total[i] as f32;
                    r.frac = Some(frac);
                    self.cache.insert(key, Cached { frac, stamp });
                } else {
                    r.frac = self.cache.get(&key).map(|c| c.frac);
                }
            }
            if self.cache.len() > 200_000 || stamp % 16 == 0 {
                self.cache.retain(|_, c| stamp.saturating_sub(c.stamp) < 32);
            }
            (samples, timed_out)
        }

        /// The file an image or a mapped allocation maps (cached: images do not move).
        fn name_of(&mut self, base: usize, whole: u64) -> Option<String> {
            if let Some((w, name)) = self.names.get(&base) {
                if *w == whole {
                    return name.clone();
                }
            }
            let mut buf = [0u16; 520];
            // SAFETY: our own process, a buffer of that many characters.
            let n = unsafe {
                K32GetMappedFileNameW(
                    GetCurrentProcess(),
                    base as *const c_void,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                )
            } as usize;
            let name = (n > 0)
                .then(|| base_name(&String::from_utf16_lossy(&buf[..n.min(buf.len())])).to_owned());
            if self.names.len() > 8192 {
                self.names.clear();
            }
            self.names.insert(base, (whole, name.clone()));
            name
        }

        /// One census: the walk, the working set, the owners.
        fn census(&mut self, budget: Duration) -> (Census, Cost) {
            let started = Instant::now();
            let truncated = self.walk(started + Duration::from_millis(2000));
            let walk_us = started.elapsed().as_micros() as u64;
            let ws_started = Instant::now();
            let (samples, timed_out) = self.sample(ws_started + budget);
            let ws_us = ws_started.elapsed().as_micros() as u64;
            let est_pct = fill_unknown(&mut self.regions);
            let mut allocs = group(&self.regions);
            for a in allocs.iter_mut().filter(|a| {
                a.committed > 0 && (a.ty == Ty::Image || (a.ty == Ty::Mapped && a.base >= HOST))
            }) {
                a.name = self.name_of(a.base, a.whole);
            }
            let blocks = LARGE.snapshot();
            let sites = crate::sites::ranges();
            let mut claims: Vec<Claim> = Vec::with_capacity(blocks.len() + sites.len());
            claims.extend(blocks.iter().map(|b| Claim {
                start: b.at,
                len: b.size,
                owner: O_OURS,
            }));
            claims.extend(sites.iter().map(|s| Claim {
                start: s.0,
                len: s.1,
                owner: if s.4 == crate::sites::UPLOAD {
                    O_UPLOAD
                } else {
                    O_SHARED
                },
            }));
            claims.sort_by_key(|c| c.start);
            let mut census = classify(&self.regions, &allocs, &claims);
            census.extra = extra(&blocks, &sites);
            let step_used = self.step;
            self.step = next_step(self.step, ws_us, budget.as_micros() as u64, timed_out);
            let cost = Cost {
                total_us: started.elapsed().as_micros() as u64,
                walk_us,
                ws_us,
                samples,
                step: step_used,
                est_pct,
                timed_out,
                truncated,
                cpu_ms: 0,
                walks: 0,
            };
            (census, cost)
        }
    }

    /// What only the live process knows: our own large blocks with the stacks that made them, the D3D ledger, the sites.
    fn extra(blocks: &[Block], sites: &[(usize, u64, &'static str, u32, u8)]) -> Vec<String> {
        let mut out = Vec::new();
        let own = crate::copystat::own_counts();
        let tracked: u64 = blocks.iter().map(|b| b.size).sum();
        let (dropped, unmatched) = LARGE.lost();
        out.push(format!(
            "our heap, counted by the allocator: under 4 KiB {} MB in {} blocks, to 64 KiB {} MB in {}, to 1 MiB {} MB in {}, 1 MiB and more {} MB in {}; \
             the census keeps {} of the large ones, {} MB (the rest were made before it started or the table was full: {} refused, {} unmatched releases)",
            mb(own[0]),
            own[4],
            mb(own[1]),
            own[5],
            mb(own[2]),
            own[6],
            mb(own[3]),
            own[7],
            blocks.len(),
            mb(tracked),
            dropped,
            unmatched
        ));
        for (i, (frames, n, bytes)) in by_stack(blocks).into_iter().take(8).enumerate() {
            let stack: Vec<String> = frames
                .iter()
                .take_while(|&&f| f != 0)
                .take(6)
                .map(|&f| resolve(f))
                .collect();
            out.push(format!(
                "our large blocks by stack #{}: {} blocks {} MB from {}",
                i + 1,
                n,
                mb(bytes),
                stack.join(" < ")
            ));
        }
        let classes = crate::owners::class_alive();
        let text: Vec<String> = classes
            .iter()
            .map(|(n, count, bytes)| format!("{n}: {count} alive {} MB", mb(*bytes)))
            .collect();
        out.push(format!("D3D objects the host made and holds (ledger, bytes as asked, not as the driver commits them): {}", text.join("; ")));
        let mut by_line: HashMap<(&'static str, u32, u8), (u64, u64)> = HashMap::new();
        for s in sites {
            let e = by_line.entry((s.2, s.3, s.4)).or_default();
            e.0 += 1;
            e.1 += s.1;
        }
        let mut lines: Vec<_> = by_line.into_iter().collect();
        lines.sort_by(|a, b| b.1.1.cmp(&a.1.1).then(a.0.cmp(&b.0)));
        let text: Vec<String> = lines
            .iter()
            .take(8)
            .map(|((file, line, kind), (n, bytes))| {
                format!(
                    "{}:{} {} {n} alive {} MB",
                    file.rsplit(['/', '\\']).next().unwrap_or(file),
                    line,
                    if *kind == crate::sites::UPLOAD {
                        "upload"
                    } else {
                        "shared"
                    },
                    mb(*bytes)
                )
            })
            .collect();
        out.push(format!(
            "buffers alive by the line that made them (top 8): {}",
            text.join("; ")
        ));
        out
    }

    fn run(every: u64, budget_ms: u64) {
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
        let started = Instant::now();
        let budget = Duration::from_millis(budget_ms);
        let mut w = Walker::new();
        let mut sched = Sched {
            every,
            chase_gap: 3,
            last: None,
            walked_max: 0,
        };
        let mut peak = Peak::default();
        let mut walks = 0u64;
        tracing::info!(
            "census2 on: a walk every {every} s (and when the private bytes pass the highest walked by {} MB), working-set budget {budget_ms} ms a walk, \
             lowest priority; one line a walk, the peak dump after {SETTLE} s or a rise of {} MB",
            mb(CHASE),
            mb(RISE)
        );
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let now = started.elapsed().as_secs();
            let (ws, private) = crate::copystat::process_memory();
            if let Some(why) = sched.decide(now, private) {
                let (census, mut cost) = w.census(budget);
                walks += 1;
                cost.walks = walks;
                cost.cpu_ms = thread_cpu_ms();
                let h = Header {
                    t: now,
                    private,
                    ws,
                    why,
                };
                sched.walked(now, private);
                tracing::info!("{}", line(&census, &h, &cost));
                peak.offer(now, h, &census);
            }
            if let Some(why) = peak.dump_due(now) {
                if let Some((h, census)) = &peak.snap {
                    for l in dump(census, h, why) {
                        tracing::info!("{l}");
                    }
                }
                peak.dumped(now, why);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const RW: u32 = 0x04;
    const RO: u32 = 0x02;
    const WC: u32 = 0x04 | 0x400;
    const NC: u32 = 0x04 | 0x200;
    const RX: u32 = 0x20;
    const WCOPY: u32 = 0x08;
    const GB: usize = 1 << 30;

    fn region(alloc: usize, base: usize, size: u64, state: St, ty: Ty, protect: u32) -> Region {
        Region {
            alloc,
            base,
            size,
            state,
            ty,
            protect,
            frac: None,
        }
    }

    fn private(base: usize, size: u64, protect: u32) -> Vec<Region> {
        vec![region(base, base, size, St::Commit, Ty::Private, protect)]
    }

    #[test]
    fn protection_classes_put_write_combined_and_no_cache_first() {
        assert_eq!(prot_of(0), 0);
        assert_eq!(prot_of(0x01), 0);
        assert_eq!(prot_of(0x02), 1);
        assert_eq!(prot_of(0x04), 2);
        assert_eq!(prot_of(0x08), 3);
        assert_eq!(prot_of(0x20), 4);
        assert_eq!(prot_of(0x40), 4);
        assert_eq!(prot_of(0x04 | 0x400), P_WC);
        assert_eq!(prot_of(0x02 | 0x200), 6);
        assert_eq!(prot_of(0x04 | 0x100), 7);
        // Write-combined beats no-cache beats guard.
        assert_eq!(prot_of(0x04 | 0x400 | 0x200 | 0x100), P_WC);
        assert_eq!(prot_of(0x04 | 0x200 | 0x100), 6);
    }

    #[test]
    fn regions_of_one_allocation_are_added_with_reserved_parts_in_the_whole() {
        let base = 1 << 41;
        let regions = vec![
            region(base, base, 4 * MIB, St::Commit, Ty::Private, RW),
            region(base, base + (4 << 20), 2 * MIB, St::Reserve, Ty::Private, 0),
            region(base, base + (6 << 20), 2 * MIB, St::Commit, Ty::Private, WC),
            region(
                base + (8 << 20),
                base + (8 << 20),
                64 << 10,
                St::Commit,
                Ty::Private,
                RO,
            ),
        ];
        let a = group(&regions);
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].whole, 8 * MIB);
        assert_eq!(a[0].committed, 6 * MIB);
        assert_eq!(a[0].writable, 6 * MIB);
        assert_eq!(a[0].prots, (1 << 2) | (1 << P_WC));
        assert_eq!(a[1].committed, 64 << 10);
        assert_eq!(a[1].writable, 0);
    }

    #[test]
    fn resident_bytes_follow_the_sampled_fraction() {
        let base = 1 << 41;
        let mut r = region(base, base, 64 * MIB, St::Commit, Ty::Private, WC);
        r.frac = Some(0.25);
        let a = group(&[r]);
        assert_eq!(a[0].committed, 64 * MIB);
        assert_eq!(a[0].resident, 16 * MIB);
    }

    #[test]
    fn the_matrix_counts_type_state_and_protection_by_region() {
        let base = 1 << 41;
        let mut regions = Vec::new();
        regions.extend(private(base, 8 * MIB, RW));
        regions.extend(private(base + (16 << 20), 32 * MIB, WC));
        regions.extend(private(base + (64 << 20), 2 * MIB, NC));
        regions.push(region(
            base + (128 << 20),
            base + (128 << 20),
            5 * MIB,
            St::Reserve,
            Ty::Private,
            0,
        ));
        regions.push(region(
            base + (256 << 20),
            base + (256 << 20),
            3 * MIB,
            St::Commit,
            Ty::Image,
            RX,
        ));
        regions.push(region(
            base + (512 << 20),
            base + (512 << 20),
            7 * MIB,
            St::Commit,
            Ty::Mapped,
            RO,
        ));
        for r in regions.iter_mut() {
            r.frac = Some(0.5);
        }
        let c = classify(&regions, &group(&regions), &[]);
        let m = &c.matrix;
        assert_eq!(
            m[0][0][2],
            Cell {
                n: 1,
                bytes: 8 * MIB,
                res: 4 * MIB
            }
        );
        assert_eq!(
            m[0][0][P_WC],
            Cell {
                n: 1,
                bytes: 32 * MIB,
                res: 16 * MIB
            }
        );
        assert_eq!(m[0][0][6].bytes, 2 * MIB);
        assert_eq!(
            m[0][1][0],
            Cell {
                n: 1,
                bytes: 5 * MIB,
                res: 0
            }
        );
        assert_eq!(m[2][0][4].bytes, 3 * MIB);
        assert_eq!(m[1][0][1].bytes, 7 * MIB);
        assert_eq!(c.regions, 6);
    }

    #[test]
    fn size_classes_name_the_groups() {
        assert_eq!(size_class(512 << 10), S_SMALL);
        assert_eq!(size_class(4 * MIB), S_4M);
        assert_eq!(size_class(4 * MIB + (64 << 10)), S_OTHER);
        assert_eq!(size_class(8 * MIB), S_8M);
        assert_eq!(size_class(32 * MIB), S_32M);
        assert_eq!(size_class(30 * MIB), S_32M);
        assert_eq!(size_class(64 * MIB), S_64M);
        assert_eq!(size_class(HEAP_SEG), S_OTHER);
        assert_eq!(size_class(68 * MIB), S_64M);
        assert_eq!(size_class(69 * MIB), S_BIG);
        assert_eq!(size_class(544 * MIB), S_BIG);
    }

    #[test]
    fn claims_name_the_owner_of_what_starts_inside_an_allocation() {
        let claims = vec![
            Claim {
                start: 0x1000,
                len: 10,
                owner: O_UPLOAD,
            },
            Claim {
                start: 0x2000,
                len: 100,
                owner: O_UPLOAD,
            },
            Claim {
                start: 0x2800,
                len: 50,
                owner: O_OURS,
            },
            Claim {
                start: 0x3000,
                len: 7,
                owner: O_SHARED,
            },
        ];
        let got = claimed(&claims, 0x2000, 0x1000);
        assert_eq!(got[O_UPLOAD], 100);
        assert_eq!(got[O_OURS], 50);
        assert_eq!(got[O_SHARED], 0);
        assert_eq!(claimed(&claims, 0x4000, 0x1000).iter().sum::<u64>(), 0);
    }

    #[test]
    fn what_no_owner_claims_is_unowned_and_listed_by_size() {
        let base = 1 << 41;
        let mut regions = Vec::new();
        // 64 MB write-combined, nothing of ours in it.
        regions.extend(private(base, 64 * MIB, WC));
        // 32 MB write-combined, 20 MB of it an upload buffer of ours.
        regions.extend(private(base + (128 << 20), 32 * MIB, WC));
        // 8 MB private nobody names.
        regions.extend(private(base + (256 << 20), 8 * MIB, RW));
        // A process heap segment.
        regions.extend(private(base + (512 << 20), HEAP_SEG, RW));
        // The title's heap at a console address.
        regions.extend(private(0x1_0000_0000, 256 * MIB, RW));
        for r in regions.iter_mut() {
            r.frac = Some(0.5);
        }
        let claims = vec![Claim {
            start: base + (128 << 20) + 4096,
            len: 20 * MIB,
            owner: O_UPLOAD,
        }];
        let c = classify(&regions, &group(&regions), &claims);
        assert_eq!(c.owners[O_UPLOAD].bytes, 20 * MIB);
        assert_eq!(c.owners[O_UPLOAD].res, 10 * MIB);
        assert_eq!(c.owners[O_HEAP_SEG].bytes, HEAP_SEG);
        assert_eq!(c.owners[O_TITLE_HEAP].bytes, 256 * MIB);
        assert_eq!(c.owners[O_UNOWNED].bytes, (64 + 12 + 8) * MIB);
        assert_eq!(c.unowned_sizes[S_64M].bytes, 64 * MIB);
        assert_eq!(c.unowned_sizes[S_32M].bytes, 12 * MIB);
        assert_eq!(c.unowned_sizes[S_8M].bytes, 8 * MIB);
        assert_eq!(c.unowned_wc.bytes, 76 * MIB);
        assert_eq!(c.unowned_wc.n, 2);
        // The sum of the owners is the committed private bytes.
        let owned: u64 = c.owners.iter().map(|o| o.bytes).sum();
        let all: u64 = regions.iter().map(|r| r.size).sum();
        assert_eq!(owned, all);
        // Write-combined allocations are counted apart from the others.
        assert_eq!(c.sizes[S_64M][1].n, 1);
        assert_eq!(c.sizes[S_8M][0].n, 1);
        assert_eq!(c.top[0].bytes, 64 * MIB);
        assert_eq!(c.top[0].class, S_64M);
    }

    #[test]
    fn claims_over_the_commit_are_scaled_down_to_it() {
        let base = 1 << 41;
        let mut regions = private(base, 4 * MIB, RW);
        regions[0].frac = Some(1.0);
        let claims = vec![Claim {
            start: base + 4096,
            len: 10 * MIB,
            owner: O_OURS,
        }];
        let c = classify(&regions, &group(&regions), &claims);
        assert_eq!(c.owners[O_OURS].bytes, 4 * MIB);
        assert_eq!(c.owners[O_UNOWNED].n, 0);
    }

    #[test]
    fn images_mapped_files_and_the_title_pool_have_their_owners() {
        let base = 1 << 41;
        let mut regions = Vec::new();
        regions.push(region(base, base, 80 * MIB, St::Commit, Ty::Image, RX));
        regions.push(region(
            base + (200 << 20),
            base + (200 << 20),
            3 * MIB,
            St::Commit,
            Ty::Image,
            WCOPY,
        ));
        regions.push(region(
            base + (300 << 20),
            base + (300 << 20),
            512 * MIB,
            St::Commit,
            Ty::Mapped,
            RO,
        ));
        regions.push(region(
            0x2_0000_0000,
            0x2_0000_0000,
            4 * GB as u64,
            St::Commit,
            Ty::Mapped,
            RW,
        ));
        regions.push(region(
            0x4_0000_0000,
            0x4_0000_0000,
            64 * MIB,
            St::Commit,
            Ty::Mapped,
            RW,
        ));
        for r in regions.iter_mut() {
            r.frac = Some(1.0);
        }
        let mut allocs = group(&regions);
        allocs[0].name = Some("nvwgf2umx.dll".into());
        allocs[1].name = Some("sl.interposer.dll".into());
        allocs[2].name = Some("pipelines.bin".into());
        let c = classify(&regions, &allocs, &[]);
        assert_eq!(c.owners[O_MODULE].bytes, 83 * MIB);
        assert_eq!(c.owners[O_FILE].bytes, 512 * MIB);
        assert_eq!(c.owners[O_TITLE_POOL].bytes, 4 * GB as u64);
        assert_eq!(c.owners[O_TITLE_VIEWS].bytes, 64 * MIB);
        assert_eq!(c.modules[0].0, "nvwgf2umx.dll");
        assert_eq!(c.modules[1].2, 3 * MIB);
        assert_eq!(c.buckets[0].0, "NVIDIA user-mode driver (nvwgf2um*)");
        assert_eq!(c.buckets[1].0, "Streamline (sl.*)");
        assert_eq!(c.files[0].0, "pipelines.bin");
    }

    #[test]
    fn modules_fall_in_buckets() {
        assert_eq!(
            bucket_of("nvwgf2umx.dll"),
            "NVIDIA user-mode driver (nvwgf2um*)"
        );
        assert_eq!(
            bucket_of("C:\\Windows\\System32\\DriverStore\\nvngx_dlss.dll"),
            "NGX (nvngx*: DLSS)"
        );
        assert_eq!(bucket_of("nvngx_dlssg.dll"), "NGX (nvngx*: DLSS)");
        assert_eq!(bucket_of("sl.interposer.dll"), "Streamline (sl.*)");
        assert_eq!(bucket_of("sl.dlss_g.dll"), "Streamline (sl.*)");
        assert_eq!(bucket_of("dxil.dll"), "shader compiler (dxil, dxcompiler)");
        assert_eq!(bucket_of("D3D12Core.dll"), "Direct3D runtime");
        assert_eq!(bucket_of("victory-diag.exe"), "victory exe");
        assert_eq!(bucket_of("nvapi64.dll"), "NVIDIA other");
        assert_eq!(bucket_of("kernel32.dll"), "system and other");
    }

    #[test]
    fn only_the_twenty_biggest_unowned_allocations_are_listed_in_order() {
        let base = 1 << 41;
        let mut regions = Vec::new();
        for i in 0..30u64 {
            let at = base + (i as usize) * (1 << 28);
            regions.extend(private(at, (i + 1) * MIB, RW));
        }
        for r in regions.iter_mut() {
            r.frac = Some(1.0);
        }
        let c = classify(&regions, &group(&regions), &[]);
        assert_eq!(c.top.len(), TOP);
        assert_eq!(c.top[0].bytes, 30 * MIB);
        assert_eq!(c.top[19].bytes, 11 * MIB);
        assert!(c.top.windows(2).all(|w| w[0].bytes >= w[1].bytes));
        assert_eq!(c.owners[O_UNOWNED].n, 30);
    }

    #[test]
    fn sample_counts_are_bounded_and_the_samples_lie_inside_the_region() {
        assert_eq!(sample_count(8 * 4096, 256 << 10), 2);
        assert_eq!(sample_count(4096, 256 << 10), 1);
        assert_eq!(sample_count(64 * MIB, 256 << 10), 256);
        assert_eq!(sample_count(8 * GB as u64, 64 << 10), 4096);
        for (size, step) in [
            (64 * MIB, 256u64 << 10),
            (3 * 4096, 4096),
            (GB as u64, 1 << 20),
        ] {
            let n = sample_count(size, step);
            let mut seen = std::collections::BTreeSet::new();
            for i in 0..n {
                let at = sample_at(0x10000, size, n, i);
                assert!(at >= 0x10000 && (at as u64) < 0x10000 + size);
                assert_eq!(at % 4096, 0);
                seen.insert(at);
            }
            assert_eq!(seen.len() as u64, n);
        }
    }

    #[test]
    fn regions_without_an_answer_are_asked_first_then_the_oldest_answers() {
        let base = 1 << 41;
        let mut regions = Vec::new();
        regions.extend(private(base, 8 * MIB, RW));
        regions.extend(private(base + (16 << 20), 32 * MIB, RW));
        regions.extend(private(base + (64 << 20), 4 * MIB, RW));
        regions.push(region(
            base + (128 << 20),
            base + (128 << 20),
            9 * MIB,
            St::Reserve,
            Ty::Private,
            0,
        ));
        let mut cache = HashMap::new();
        cache.insert(
            (base, 8 * MIB, RW),
            Cached {
                frac: 1.0,
                stamp: 9,
            },
        );
        cache.insert(
            (base + (64 << 20), 4 * MIB, RW),
            Cached {
                frac: 0.0,
                stamp: 3,
            },
        );
        // Region 1 has no answer; then the oldest (region 2, stamp 3), then region 0 (stamp 9). Reserved ones never.
        assert_eq!(ask_order(&regions, &cache), vec![1, 2, 0]);
    }

    #[test]
    fn the_step_follows_the_time_used() {
        let budget = 200_000;
        assert_eq!(next_step(256 << 10, 50_000, budget, false), 256 << 10);
        assert!(next_step(256 << 10, 190_000, budget, false) > 256 << 10);
        assert!(next_step(256 << 10, 300_000, budget, true) > 256 << 10);
        assert!(next_step(256 << 10, 10_000, budget, false) < 256 << 10);
        assert_eq!(next_step(64 << 10, 1, budget, false), 64 << 10);
        assert_eq!(next_step(4 << 20, 1_000_000, budget, true), 4 << 20);
    }

    #[test]
    fn unknown_fractions_take_the_mean_of_their_class() {
        let base = 1 << 41;
        let mut regions = Vec::new();
        regions.extend(private(base, 10 * MIB, WC));
        regions.extend(private(base + (64 << 20), 30 * MIB, WC));
        regions.extend(private(base + (128 << 20), 40 * MIB, WC));
        regions.extend(private(base + (256 << 20), 10 * MIB, RW));
        regions[0].frac = Some(1.0);
        regions[1].frac = Some(0.0);
        // Regions 2 (write-combined) and 3 (read-write, no sample of its class) have none.
        let pct = fill_unknown(&mut regions);
        assert_eq!(pct, 55);
        assert_eq!(regions[2].frac, Some(0.25));
        // No private read-write answer anywhere: the mean of all answers (10 of 40 MB).
        assert_eq!(regions[3].frac, Some(0.25));
    }

    #[test]
    fn the_schedule_walks_every_n_seconds_and_early_for_a_rise() {
        let mut s = Sched {
            every: 10,
            chase_gap: 3,
            last: None,
            walked_max: 0,
        };
        assert_eq!(s.decide(1, 5 * GB as u64), Some(Why::Tick));
        s.walked(1, 5 * GB as u64);
        assert_eq!(s.decide(2, 5 * GB as u64), None);
        // A rise of 128 MB or less does not make an early walk; more does, after the gap.
        assert_eq!(s.decide(5, 5 * GB as u64 + CHASE), None);
        assert_eq!(s.decide(5, 5 * GB as u64 + CHASE + 1), Some(Why::Chase));
        assert_eq!(s.decide(3, 6 * GB as u64), None);
        assert_eq!(s.decide(11, 4 * GB as u64), Some(Why::Tick));
        // Falling private bytes never move the highest walked.
        s.walked(11, 4 * GB as u64);
        assert_eq!(s.walked_max, 5 * GB as u64);
    }

    fn header(t: u64, private: u64) -> Header {
        Header {
            t,
            private,
            ws: private,
            why: Why::Tick,
        }
    }

    #[test]
    fn the_peak_is_dumped_once_it_has_stood_and_again_only_for_a_higher_one() {
        let c = Census::default();
        let mut p = Peak::default();
        assert_eq!(p.dump_due(100), None);
        assert!(p.offer(10, header(10, 5 * GB as u64), &c));
        assert!(!p.offer(20, header(20, 4 * GB as u64), &c));
        assert_eq!(p.dump_due(20), None);
        assert_eq!(p.dump_due(39), None);
        assert_eq!(p.dump_due(40), Some("settled"));
        p.dumped(40, "settled");
        assert_eq!(p.dump_due(300), None);
        // A new, slightly higher one stands 30 s again.
        assert!(p.offer(50, header(50, 6 * GB as u64), &c));
        assert_eq!(p.dump_due(60), None);
        assert_eq!(p.dump_due(80), Some("settled"));
    }

    #[test]
    fn a_big_rise_is_dumped_at_once_but_not_more_often_than_every_twenty_seconds() {
        let c = Census::default();
        let mut p = Peak::default();
        // Under 8 GB nothing is dumped for a rise.
        assert!(p.offer(1, header(1, 3 * GB as u64), &c));
        assert_eq!(p.dump_due(2), None);
        assert!(p.offer(10, header(10, 10 * GB as u64), &c));
        assert_eq!(p.dump_due(10), Some("rising"));
        p.dumped(10, "rising");
        // A rise of 1 GB at t=15: too soon after the last dump.
        assert!(p.offer(15, header(15, 11 * GB as u64), &c));
        assert_eq!(p.dump_due(15), None);
        assert_eq!(p.dump_due(30), Some("rising"));
        p.dumped(30, "rising");
        // A rise of less than 1 GB since the last dump waits for the settle time.
        assert!(p.offer(35, header(35, 11 * GB as u64 + 1000), &c));
        assert_eq!(p.dump_due(60), None);
        assert_eq!(p.dump_due(65), Some("settled"));
    }

    #[test]
    fn rising_dumps_stop_at_three_and_all_dumps_at_eight() {
        let c = Census::default();
        let mut p = Peak::default();
        let mut t = 0;
        let mut kinds = Vec::new();
        for i in 0..6u64 {
            t += 25;
            assert!(p.offer(t, header(t, (10 + 2 * i) * GB as u64), &c));
            if let Some(why) = p.dump_due(t) {
                p.dumped(t, why);
                kinds.push(why);
            }
        }
        assert_eq!(kinds, ["rising", "rising", "rising"]);
        // After the peak stood, the settled dump still comes.
        assert_eq!(p.dump_due(t + 30), Some("settled"));
        for i in 0..20u64 {
            let at = 1000 + i * 100;
            p.offer(at, header(at, (40 + i) * GB as u64), &c);
            if let Some(why) = p.dump_due(at + 50) {
                p.dumped(at + 50, why);
            }
        }
        assert_eq!(p.dumps, MAX_DUMPS);
        assert_eq!(p.dump_due(100_000), None);
    }

    #[test]
    fn the_table_keeps_blocks_alive_and_forgets_released_ones() {
        let t: Table<64> = Table::new();
        let frames = [1, 2, 3, 4, 5, 6, 7, 8];
        assert!(t.insert(0x10_0000, 3 << 20, &frames));
        assert!(t.insert(0x20_0000, 5 << 20, &[9; FRAMES]));
        let mut all = t.snapshot();
        all.sort_by_key(|b| b.at);
        assert_eq!(all.len(), 2);
        assert_eq!(
            all[0],
            Block {
                at: 0x10_0000,
                size: 3 << 20,
                frames
            }
        );
        assert!(t.remove(0x10_0000));
        assert!(!t.remove(0x10_0000));
        assert_eq!(t.snapshot().len(), 1);
        assert_eq!(t.lost(), (0, 1));
        // The slot is free again.
        assert!(t.insert(0x10_0000, 1 << 20, &frames));
        assert_eq!(t.snapshot().len(), 2);
    }

    #[test]
    fn a_full_table_refuses_and_counts_instead_of_waiting() {
        let t: Table<4> = Table::new();
        let mut made = 0;
        for i in 0..10usize {
            if t.insert((i + 1) << 20, 1 << 20, &[0; FRAMES]) {
                made += 1;
            }
        }
        assert_eq!(made, 4);
        assert_eq!(t.lost().0, 6);
        assert_eq!(t.snapshot().len(), 4);
    }

    #[test]
    fn blocks_with_one_stack_are_one_group() {
        let a = [1, 2, 3, 0, 0, 0, 0, 0];
        let b = [4, 5, 6, 0, 0, 0, 0, 0];
        let blocks = vec![
            Block {
                at: 1,
                size: 2 * MIB,
                frames: a,
            },
            Block {
                at: 2,
                size: 3 * MIB,
                frames: b,
            },
            Block {
                at: 3,
                size: 2 * MIB,
                frames: a,
            },
            Block {
                at: 4,
                size: MIB,
                frames: a,
            },
        ];
        let g = by_stack(&blocks);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0], (a, 3, 5 * MIB));
        assert_eq!(g[1], (b, 1, 3 * MIB));
    }

    fn sample_census() -> Census {
        let base = 1 << 41;
        let mut regions = Vec::new();
        regions.extend(private(base, 64 * MIB, WC));
        regions.extend(private(base + (128 << 20), 8 * MIB, RW));
        regions.push(region(
            base + (512 << 20),
            base + (512 << 20),
            80 * MIB,
            St::Commit,
            Ty::Image,
            RX,
        ));
        regions.push(region(
            base + (900 << 20),
            base + (900 << 20),
            6 * MIB,
            St::Reserve,
            Ty::Private,
            0,
        ));
        for r in regions.iter_mut() {
            r.frac = Some(0.5);
        }
        let mut allocs = group(&regions);
        allocs[2].name = Some("nvngx_dlss.dll".into());
        let mut c = classify(&regions, &allocs, &[]);
        c.extra.push("our heap: test".into());
        c
    }

    #[test]
    fn the_line_has_the_totals_the_owners_and_the_cost() {
        let c = sample_census();
        let cost = Cost {
            total_us: 120_000,
            walk_us: 20_000,
            ws_us: 100_000,
            samples: 5000,
            step: 256 << 10,
            est_pct: 3,
            cpu_ms: 900,
            walks: 4,
            ..Cost::default()
        };
        let text = line(
            &c,
            &Header {
                t: 130,
                private: 25 * GB as u64,
                ws: 26 * GB as u64,
                why: Why::Chase,
            },
            &cost,
        );
        assert!(
            text.starts_with("census2 t=130s(chase) priv=25600 ws=26624 walks=4 |"),
            "{text}"
        );
        assert!(
            text.contains("private commit 72/36 (rw 8/4 wc 64/32 nc 0/0 other 0/0)"),
            "{text}"
        );
        assert!(text.contains("image 80/40"), "{text}");
        assert!(
            text.contains("reserved: private 6 mapped 0 image 0"),
            "{text}"
        );
        assert!(text.contains("g64M 1/64/32"), "{text}");
        assert!(text.contains("g8M 1/8/4"), "{text}");
        assert!(text.contains("UNOWNED 72/36 (wc 64/32)"), "{text}");
        assert!(text.contains("modules 80/40"), "{text}");
        assert!(text.contains("cost 120 ms (walk 20 ws 100; 4 regions, 5000 samples at 256K, 3% estimated) thread cpu 900 ms"), "{text}");
    }

    #[test]
    fn the_dump_lists_every_part() {
        let c = sample_census();
        let lines = dump(&c, &header(100, 25 * GB as u64), "settled");
        let all = lines.join("\n");
        assert!(
            lines[0].starts_with("census2 peak (settled): walk at t=100s, private 25600 MB"),
            "{all}"
        );
        assert!(all.contains("private commit rw: 8/4 (1 regions)"), "{all}");
        assert!(
            all.contains("private commit wc: 64/32 (1 regions)"),
            "{all}"
        );
        assert!(all.contains("private reserve noaccess: 6 MB"), "{all}");
        assert!(
            all.contains("64M: 1 allocations 64/32 (write-combined 64/32 in 1); unowned 64/32"),
            "{all}"
        );
        assert!(
            all.contains("census2 peak images by group: NGX (nvngx*: DLSS): 80/40"),
            "{all}"
        );
        assert!(all.contains("nvngx_dlss.dll 80/40 (writable 0)"), "{all}");
        assert!(all.contains("census2 peak our heap: test"), "{all}");
        assert!(all.contains("unowned #1: "), "{all}");
        assert!(
            all.contains(
                "whole 64.00 MB (64M), unowned commit 64.00 MB, in memory 32.00 MB, private wc"
            ),
            "{all}"
        );
        assert!(
            all.contains("unowned #2: ") && !all.contains("unowned #3: "),
            "{all}"
        );
    }
}

//! Who made the CPU-visible memory of the card, by the line of code that asked for it (MEMOWN1, diagnostics).
//!
//! RAM3 and COMMIT1 found 9.5 GB of the title's 22 GB private commit in write-combined allocations at rest, 6.3 GB of
//! it with none of the upload buffers of [`crate::sites`] in it, beside 35 x 32 MB and 33 x 8 MB private allocations
//! nobody names. `sites` counts the two helpers that make upload and shared buffers; the rest of what the host asks
//! the driver for was not counted: committed resources of the read-back, custom and upload kinds made anywhere else,
//! heaps, command allocators, descriptor heaps, pipeline libraries and pipelines. Each of these is counted here at the
//! line that made it (`#[track_caller]`: the hook is one line after the call), alive now, the most alive at once, and
//! made so far, with bytes where the call says them. An object is counted out when its last reference goes (a notice
//! it holds says so, as `sites` does), and the releases of big upload buffers are kept with their time, so that the
//! memory map's allocations that hold none of ours can be set against what was let go lately (a driver that keeps
//! what it is given back for a while shows as a number of 64 MB allocations that follows the releases).
//!
//! Command allocators keep the memory of the biggest recording they ever held after a reset: a list's draws between
//! resets are counted ([`ListMarks`]) and the sum of every list's peak is the number to read ("allocator memory is
//! the peak of its history, not of its last use").
//!
//! The module compiles in every build (the ledger is plain code with tests); the hooks do nothing without the
//! `diagnostics` feature.

#![cfg_attr(not(feature = "diagnostics"), allow(dead_code, unused_imports))]

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::panic::Location;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What a site made, by where the memory the driver gives for it lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Class {
    /// `D3D12_HEAP_TYPE_UPLOAD`: write-combined PC memory, resident from its making.
    Upload,
    /// `D3D12_HEAP_TYPE_READBACK`: write-back PC memory the card writes.
    Readback,
    /// A custom heap, write-back, in the PC's memory (`Host::shared_buffer`).
    Shared,
    /// A custom heap, write-combined, in the PC's memory.
    Combined,
    /// `D3D12_HEAP_TYPE_GPU_UPLOAD`: the card's memory the CPU maps (a window of the bus, not the PC's memory).
    CardMapped,
    /// Another custom heap the CPU can reach.
    Custom,
    /// A command allocator (the memory it keeps is the driver's, not told by any call).
    Allocator,
    /// A descriptor heap the shaders read (the driver keeps it write-combined: 32 bytes a slot are assumed).
    ViewHeap,
    /// A descriptor heap for the CPU only.
    CpuHeap,
    /// A pipeline library, with the bytes it was loaded from.
    Library,
    /// A pipeline state.
    Pipeline,
    /// A query heap and the like.
    Other,
}

/// How many classes there are.
pub(crate) const CLASSES: usize = 12;

const NAMES: [&str; CLASSES] = [
    "upload",
    "read-back",
    "shared (write-back)",
    "custom (write-combined)",
    "card memory the CPU maps",
    "custom (other)",
    "command allocator",
    "shader-visible descriptor heap",
    "CPU descriptor heap",
    "pipeline library",
    "pipeline state",
    "other",
];

impl Class {
    fn of(n: u8) -> Class {
        const ALL: [Class; CLASSES] = [
            Class::Upload,
            Class::Readback,
            Class::Shared,
            Class::Combined,
            Class::CardMapped,
            Class::Custom,
            Class::Allocator,
            Class::ViewHeap,
            Class::CpuHeap,
            Class::Library,
            Class::Pipeline,
            Class::Other,
        ];
        ALL[usize::from(n & 0x0f).min(CLASSES - 1)]
    }

    pub(crate) fn name(self) -> &'static str {
        NAMES[self as usize]
    }
}

/// A resource has its own memory; a heap is memory resources are placed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Object = 0,
    Heap = 0x10,
}

fn key(class: Class, shape: Shape) -> u8 {
    class as u8 | shape as u8
}

/// What one line of code made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Site {
    pub(crate) file: &'static str,
    pub(crate) line: u32,
    pub(crate) kind: u8,
    pub(crate) alive: u64,
    pub(crate) alive_bytes: u64,
    pub(crate) peak: u64,
    pub(crate) peak_bytes: u64,
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
}

impl Site {
    pub(crate) fn class(&self) -> Class {
        Class::of(self.kind)
    }

    pub(crate) fn heap(&self) -> bool {
        self.kind & Shape::Heap as u8 != 0
    }
}

/// What a class made, alive now, the most alive at once, and made so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub(crate) alive: u64,
    pub(crate) alive_bytes: u64,
    pub(crate) peak: u64,
    pub(crate) peak_bytes: u64,
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
}

impl Totals {
    fn add(&mut self, bytes: u64) {
        self.alive += 1;
        self.alive_bytes += bytes;
        self.made += 1;
        self.made_bytes += bytes;
        self.peak = self.peak.max(self.alive);
        self.peak_bytes = self.peak_bytes.max(self.alive_bytes);
    }

    fn remove(&mut self, bytes: u64) {
        self.alive = self.alive.saturating_sub(1);
        self.alive_bytes = self.alive_bytes.saturating_sub(bytes);
    }
}

/// An object of a class of 1 MiB or more that went, and when (milliseconds).
#[derive(Clone, Copy, Debug)]
struct Gone {
    at: u64,
    class: u8,
    bytes: u64,
}

/// Releases smaller than this are not kept with their time.
const GONE_MIN: u64 = 1 << 20;
/// Releases kept with their time.
const GONE_KEEP: usize = 16_384;

/// The books: sites, classes, and the big releases.
#[derive(Default)]
pub(crate) struct Ledger {
    index: HashMap<(&'static str, u32, u8), usize>,
    sites: Vec<Site>,
    classes: [Totals; CLASSES],
    gone: VecDeque<Gone>,
}

impl Ledger {
    /// An object of `bytes` was made at `file:line` as `kind`: the site's slot.
    pub(crate) fn made(&mut self, file: &'static str, line: u32, kind: u8, bytes: u64) -> usize {
        let slot = match self.index.get(&(file, line, kind)) {
            Some(&slot) => slot,
            None => {
                self.sites.push(Site { file, line, kind, ..Site::default() });
                self.index.insert((file, line, kind), self.sites.len() - 1);
                self.sites.len() - 1
            }
        };
        let site = &mut self.sites[slot];
        site.alive += 1;
        site.alive_bytes += bytes;
        site.made += 1;
        site.made_bytes += bytes;
        site.peak = site.peak.max(site.alive);
        site.peak_bytes = site.peak_bytes.max(site.alive_bytes);
        self.classes[usize::from(kind & 0x0f).min(CLASSES - 1)].add(bytes);
        slot
    }

    /// The object of `bytes` made at `slot` is gone as of `at` milliseconds.
    pub(crate) fn released(&mut self, slot: usize, bytes: u64, at: u64) {
        let Some(site) = self.sites.get_mut(slot) else { return };
        site.alive = site.alive.saturating_sub(1);
        site.alive_bytes = site.alive_bytes.saturating_sub(bytes);
        let class = site.kind & 0x0f;
        self.classes[usize::from(class).min(CLASSES - 1)].remove(bytes);
        if bytes >= GONE_MIN {
            if self.gone.len() == GONE_KEEP {
                self.gone.pop_front();
            }
            self.gone.push_back(Gone { at, class, bytes });
        }
    }

    pub(crate) fn class(&self, class: Class) -> Totals {
        self.classes[class as usize]
    }

    /// How many objects of `class` of `min` bytes or more went since `from` (milliseconds), and their bytes.
    pub(crate) fn gone_since(&self, class: Class, min: u64, from: u64) -> (u64, u64) {
        self.gone
            .iter()
            .filter(|g| g.class == class as u8 && g.bytes >= min && g.at >= from)
            .fold((0, 0), |(n, b), g| (n + 1, b + g.bytes))
    }

    /// The sites with something alive, the biggest (bytes, then count) first.
    pub(crate) fn alive(&self) -> Vec<Site> {
        let mut sites: Vec<Site> = self.sites.iter().copied().filter(|s| s.alive > 0).collect();
        sites.sort_by_key(|s| std::cmp::Reverse((s.alive_bytes, s.alive)));
        sites
    }
}

static LEDGER: OnceLock<Mutex<Ledger>> = OnceLock::new();

fn ledger() -> std::sync::MutexGuard<'static, Ledger> {
    LEDGER
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// What the heap properties make of a resource or heap the CPU can reach: its class, or `None` for the card's own.
fn class_of(props: &D3D12_HEAP_PROPERTIES) -> Option<Class> {
    match props.Type {
        D3D12_HEAP_TYPE_UPLOAD => Some(Class::Upload),
        D3D12_HEAP_TYPE_READBACK => Some(Class::Readback),
        D3D12_HEAP_TYPE_GPU_UPLOAD => Some(Class::CardMapped),
        D3D12_HEAP_TYPE_CUSTOM => match props.CPUPageProperty {
            D3D12_CPU_PAGE_PROPERTY_WRITE_BACK => Some(Class::Shared),
            D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE => Some(Class::Combined),
            D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE => None,
            _ => Some(Class::Custom),
        },
        _ => None,
    }
}

/// Bytes a descriptor slot is assumed to take in the driver's heap (a million slots took 30.6 MB in RAM1's probe).
const SLOT_BYTES: u64 = 32;

/// A committed resource the CPU can reach was made (a no-op for the card's own, and for reserved resources).
#[track_caller]
pub(crate) fn resource(resource: &ID3D12Resource) {
    resource_at(resource, Location::caller());
}

/// [`resource`], for a helper that makes buffers for its callers: counted at the line of the caller.
pub(crate) fn resource_at(resource: &ID3D12Resource, at: &'static Location<'static>) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    let mut props = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: plain queries on a live resource (the first fails for a reserved one).
    let (made, desc) = unsafe { (resource.GetHeapProperties(Some(&mut props), None), resource.GetDesc()) };
    if made.is_err() {
        return;
    }
    let Some(class) = class_of(&props) else { return };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { desc.Width } else { 0 };
    record(resource, at, class, Shape::Object, bytes);
}

/// A heap the CPU can reach was made (a no-op for the card's own: every `CreateHeap` of the host today is a default heap).
#[allow(dead_code)]
#[track_caller]
pub(crate) fn heap(heap: &ID3D12Heap) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    let at = Location::caller();
    // SAFETY: a plain query on a live heap.
    let desc = unsafe { heap.GetDesc() };
    let Some(class) = class_of(&desc.Properties) else { return };
    record(heap, at, class, Shape::Heap, desc.SizeInBytes);
}

/// A command allocator was made.
#[track_caller]
pub(crate) fn allocator(allocator: &ID3D12CommandAllocator) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    record(allocator, Location::caller(), Class::Allocator, Shape::Object, 0);
}

/// A descriptor heap was made.
#[track_caller]
pub(crate) fn descriptors(heap: &ID3D12DescriptorHeap) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    let at = Location::caller();
    // SAFETY: a plain query on a live heap.
    let desc = unsafe { heap.GetDesc() };
    let visible = desc.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
    let class = if visible { Class::ViewHeap } else { Class::CpuHeap };
    record(heap, at, class, Shape::Object, u64::from(desc.NumDescriptors) * SLOT_BYTES);
}

/// A pipeline library was made from `bytes` bytes.
#[track_caller]
pub(crate) fn library<T: Interface>(library: &T, bytes: u64) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    record(library, Location::caller(), Class::Library, Shape::Object, bytes);
}

/// A pipeline state was made or loaded.
#[track_caller]
pub(crate) fn pipeline(pipeline: &ID3D12PipelineState) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    record(pipeline, Location::caller(), Class::Pipeline, Shape::Object, 0);
}

fn record<T: Interface>(object: &T, at: &'static Location<'static>, class: Class, shape: Shape, bytes: u64) {
    let slot = ledger().made(at.file(), at.line(), key(class, shape), bytes);
    if !watch(object, slot, bytes) {
        // (Not told when it goes: not counted as alive.)
        ledger().released(slot, bytes, 0);
    }
}

/// What an object's last release gives back.
#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    slot: usize,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            ledger().released(gone.slot, gone.bytes, crate::host::now_ms());
        }
        left
    }
}

/// Has the ledger told when `object` goes: whether the notice is held.
fn watch<T: Interface>(object: &T, slot: usize, bytes: u64) -> bool {
    const KEY: GUID = GUID::from_u128(0x3b8f1d64_92ac_4e07_8c15_a7d02e6b9f31);
    let Ok(object) = object.cast::<ID3D12Object>() else {
        return false;
    };
    let notice = Box::into_raw(Box::new(Notice {
        methods: &NOTICE.0,
        references: AtomicU32::new(1),
        slot,
        bytes,
    }));
    // SAFETY: a COM object of ours with one reference, which this drops; the object takes its own. (One that is
    // refused is leaked: its notice would count it out of a book it was taken from.)
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        let held = object.SetPrivateDataInterface(&KEY, &notice).is_ok();
        if !held {
            std::mem::forget(notice);
        }
        held
    }
}

/// A list's draws between resets, and the most it ever recorded (the memory of its allocator is that peak's).
#[derive(Default)]
pub(crate) struct ListMarks {
    drawn: AtomicU32,
    peak: AtomicU32,
}

/// Resets seen, draws recorded in them, and the resets by how many draws they ended (0, 1-9, 10-99, 100-999,
/// 1,000-9,999, 10,000 and more).
static RESETS: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
static GREW: AtomicU64 = AtomicU64::new(0);
static BUCKETS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The sum of the peaks of the lists alive, and the biggest peak of any.
static PEAKS: AtomicU64 = AtomicU64::new(0);
static PEAK_MAX: AtomicU64 = AtomicU64::new(0);

/// By how much a reset that ended `now` draws after a list's peak `before` raises the sum of the peaks: `None` when the
/// allocator already held that much (a smaller use does not give anything back).
fn peak_rise(now: u32, before: u32) -> Option<u32> {
    (now > before).then(|| now - before)
}

fn bucket(draws: u32) -> usize {
    match draws {
        0 => 0,
        1..=9 => 1,
        10..=99 => 2,
        100..=999 => 3,
        1_000..=9_999 => 4,
        _ => 5,
    }
}

impl ListMarks {
    /// A draw, dispatch or indirect execution was recorded.
    pub(crate) fn drew(&self) {
        if cfg!(feature = "diagnostics") {
            // (One thread records a list at a time and the count is read at its reset: a load and a store, not a locked add,
            // for the thousands of draws a frame; a lost count would only blur an estimate.)
            self.drawn.store(self.drawn.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
        }
    }

    /// The list is reset: what it recorded since the last reset counts, and may be a new peak.
    pub(crate) fn reset(&self) {
        if !cfg!(feature = "diagnostics") {
            return;
        }
        let now = self.drawn.swap(0, Ordering::Relaxed);
        let before = self.peak.load(Ordering::Relaxed);
        RESETS.fetch_add(1, Ordering::Relaxed);
        DRAWS.fetch_add(u64::from(now), Ordering::Relaxed);
        BUCKETS[bucket(now)].fetch_add(1, Ordering::Relaxed);
        if let Some(more) = peak_rise(now, before) {
            self.peak.store(now, Ordering::Relaxed);
            GREW.fetch_add(1, Ordering::Relaxed);
            PEAKS.fetch_add(u64::from(more), Ordering::Relaxed);
            PEAK_MAX.fetch_max(u64::from(now), Ordering::Relaxed);
        }
    }

    /// The list is gone: its peak leaves the sum.
    pub(crate) fn gone(&self) {
        if cfg!(feature = "diagnostics") {
            let peak = u64::from(self.peak.load(Ordering::Relaxed));
            let _ = PEAKS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |p| Some(p.saturating_sub(peak)));
        }
    }
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

/// The window lengths the releases are counted over, in seconds.
const WINDOWS: [u64; 5] = [10, 30, 60, 120, 300];

/// For the memory line: what every class has alive, at most at once and made, and the big upload buffers let go lately.
pub(crate) fn line_classes() -> String {
    let book = ledger();
    let now = crate::host::now_ms();
    let classes: Vec<String> = (0..CLASSES as u8)
        .map(Class::of)
        .filter_map(|c| {
            let t = book.class(c);
            (t.made > 0).then(|| {
                format!(
                    "{}: alive {} {:.0} MB (most {} {:.0} MB), made {} {:.0} MB",
                    c.name(),
                    t.alive,
                    mb(t.alive_bytes),
                    t.peak,
                    mb(t.peak_bytes),
                    t.made,
                    mb(t.made_bytes)
                )
            })
        })
        .collect();
    let gone: Vec<String> = WINDOWS
        .iter()
        .map(|&s| {
            let (n, bytes) = book.gone_since(Class::Upload, 32 << 20, now.saturating_sub(s * 1000));
            format!("{s} s {n} ({:.0} MB)", mb(bytes))
        })
        .collect();
    format!(
        "memory, owners of the CPU-visible memory by class (every hook of owners.rs, not only the upload and shared helpers): {}; \
         upload buffers of 32 MB and more let go within the last: {}",
        classes.join("; "),
        gone.join(", ")
    )
}

/// Every class with something alive: its name, the objects alive and their bytes (RAMCENSUS2: the CPU-visible and driver
/// objects the host made, to set beside the address space's regions that hold none of the upload buffers).
pub(crate) fn class_alive() -> Vec<(&'static str, u64, u64)> {
    let book = ledger();
    (0..CLASSES as u8)
        .map(Class::of)
        .filter_map(|c| {
            let t = book.class(c);
            (t.alive > 0).then(|| (c.name(), t.alive, t.alive_bytes))
        })
        .collect()
}

/// For the memory line: the sites with the most alive (by bytes, then count), each with its class, what is alive, the
/// most that was, and what was made.
pub(crate) fn line_sites(top: usize) -> String {
    let sites = ledger().alive();
    let text: Vec<String> = sites
        .iter()
        .take(top)
        .map(|s| {
            format!(
                "{}:{} {}{} alive {} {:.0} MB (most {} {:.0} MB, made {} {:.0} MB)",
                s.file.rsplit(['/', '\\']).next().unwrap_or(s.file),
                s.line,
                s.class().name(),
                if s.heap() { " heap" } else { "" },
                s.alive,
                mb(s.alive_bytes),
                s.peak,
                mb(s.peak_bytes),
                s.made,
                mb(s.made_bytes)
            )
        })
        .collect();
    format!(
        "memory, owners by the line that made them, the {} of {} with something alive that hold the most: {}",
        text.len(),
        sites.len(),
        text.join("; ")
    )
}

/// The driver's command memory per recorded draw, an estimate for the line below: RAM1's probe measured 63 bytes a
/// command, and a draw takes about 8 commands of state around it.
const BYTES_PER_DRAW: u64 = 512;

/// For the memory line: the lists' command allocators. An allocator keeps the memory of the most it ever recorded
/// after a reset, so the sum of the lists' peaks is what they hold, whatever they record now.
pub(crate) fn line_lists() -> String {
    let resets = RESETS.load(Ordering::Relaxed);
    let b: Vec<u64> = BUCKETS.iter().map(|b| b.load(Ordering::Relaxed)).collect();
    let peaks = PEAKS.load(Ordering::Relaxed);
    format!(
        "memory, command allocators of the host lists: {} resets, {} draws recorded in them ({:.1} a reset); resets by the draws \
         they ended: 0 {}, 1-9 {}, 10-99 {}, 100-999 {}, 1000-9999 {}, 10000+ {}; {} resets set a new peak for their list; the \
         peaks of the lists alive add up to {} draws, the biggest {} (about {:.0} MB of command memory kept at {} bytes a draw, \
         an estimate: the driver does not say)",
        resets,
        DRAWS.load(Ordering::Relaxed),
        DRAWS.load(Ordering::Relaxed) as f64 / resets.max(1) as f64,
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        GREW.load(Ordering::Relaxed),
        peaks,
        PEAK_MAX.load(Ordering::Relaxed),
        mb(peaks * BYTES_PER_DRAW),
        BYTES_PER_DRAW,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_counts_in_and_out_with_its_peak() {
        let mut book = Ledger::default();
        let a = book.made("a.rs", 10, key(Class::Upload, Shape::Object), 64 << 20);
        let b = book.made("a.rs", 10, key(Class::Upload, Shape::Object), 64 << 20);
        let other = book.made("a.rs", 20, key(Class::Readback, Shape::Object), 4096);
        assert_eq!(a, b);
        assert_ne!(a, other);
        book.released(a, 64 << 20, 1000);
        let sites = book.alive();
        assert_eq!(sites.len(), 2);
        assert_eq!((sites[0].alive, sites[0].alive_bytes), (1, 64 << 20));
        assert_eq!((sites[0].peak, sites[0].peak_bytes, sites[0].made), (2, 128 << 20, 2));
        let class = book.class(Class::Upload);
        assert_eq!((class.alive, class.peak, class.made), (1, 2, 2));
        assert_eq!(class.peak_bytes, 128 << 20);
        // A release never takes a counter below zero.
        book.released(a, 64 << 20, 1001);
        book.released(a, 64 << 20, 1002);
        assert_eq!(book.class(Class::Upload).alive, 0);
        assert_eq!(book.class(Class::Upload).alive_bytes, 0);
    }

    #[test]
    fn the_same_line_as_an_object_and_as_a_heap_is_two_sites() {
        let mut book = Ledger::default();
        let one = book.made("a.rs", 1, key(Class::Upload, Shape::Object), 10);
        let two = book.made("a.rs", 1, key(Class::Upload, Shape::Heap), 10);
        assert_ne!(one, two);
        let sites = book.alive();
        assert_eq!(sites.iter().filter(|s| s.heap()).count(), 1);
        assert!(sites.iter().all(|s| s.class() == Class::Upload));
        // Both count in the class.
        assert_eq!(book.class(Class::Upload).alive, 2);
    }

    #[test]
    fn big_releases_are_kept_with_their_time_and_small_ones_are_not() {
        let mut book = Ledger::default();
        let site = book.made("a.rs", 1, key(Class::Upload, Shape::Object), 64 << 20);
        let small = book.made("a.rs", 2, key(Class::Upload, Shape::Object), 4096);
        let other = book.made("a.rs", 3, key(Class::Readback, Shape::Object), 64 << 20);
        for t in [1_000, 5_000, 9_000] {
            book.released(site, 64 << 20, t);
        }
        book.released(small, 4096, 9_500);
        book.released(other, 64 << 20, 9_600);
        assert_eq!(book.gone_since(Class::Upload, 32 << 20, 0), (3, 192 << 20));
        assert_eq!(book.gone_since(Class::Upload, 32 << 20, 4_000), (2, 128 << 20));
        assert_eq!(book.gone_since(Class::Upload, 32 << 20, 9_500), (0, 0));
        assert_eq!(book.gone_since(Class::Upload, 128 << 20, 0), (0, 0));
        assert_eq!(book.gone_since(Class::Readback, 1 << 20, 0), (1, 64 << 20));
    }

    #[test]
    fn the_releases_kept_are_bounded() {
        let mut book = Ledger::default();
        let site = book.made("a.rs", 1, key(Class::Upload, Shape::Object), 2 << 20);
        for t in 0..(GONE_KEEP as u64 + 100) {
            book.released(site, 2 << 20, t);
        }
        assert_eq!(book.gone.len(), GONE_KEEP);
        // The oldest went first.
        assert_eq!(book.gone.front().map(|g| g.at), Some(100));
    }

    #[test]
    fn heap_properties_name_the_classes_the_cpu_can_reach() {
        let heap = |kind, cpu| D3D12_HEAP_PROPERTIES { Type: kind, CPUPageProperty: cpu, ..Default::default() };
        let none = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        assert_eq!(class_of(&heap(D3D12_HEAP_TYPE_UPLOAD, none)), Some(Class::Upload));
        assert_eq!(class_of(&heap(D3D12_HEAP_TYPE_READBACK, none)), Some(Class::Readback));
        assert_eq!(class_of(&heap(D3D12_HEAP_TYPE_GPU_UPLOAD, none)), Some(Class::CardMapped));
        assert_eq!(class_of(&heap(D3D12_HEAP_TYPE_DEFAULT, none)), None);
        assert_eq!(
            class_of(&heap(D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK)),
            Some(Class::Shared)
        );
        assert_eq!(
            class_of(&heap(D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE)),
            Some(Class::Combined)
        );
        assert_eq!(class_of(&heap(D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE)), None);
    }

    #[test]
    fn buckets_split_the_draws_a_reset_ended() {
        assert_eq!(
            [0, 1, 9, 10, 99, 100, 999, 1_000, 9_999, 10_000, u32::MAX].map(bucket),
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
        );
    }

    #[test]
    fn a_list_keeps_the_peak_of_its_history() {
        // The peaks add up by what each reset raises them: 500, then a smaller use, then 700.
        let mut peak = 0;
        let mut sum = 0u32;
        for now in [500, 20, 700, 700, 0] {
            if let Some(more) = peak_rise(now, peak) {
                peak = now;
                sum += more;
            }
        }
        assert_eq!((peak, sum), (700, 700));
        assert_eq!(peak_rise(20, 500), None);
        assert_eq!(peak_rise(500, 500), None);
        assert_eq!(peak_rise(501, 500), Some(1));
    }
}

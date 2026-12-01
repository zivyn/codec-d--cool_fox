//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// A switch that is off unless its variable is `1`; with `VICTORY_AB` naming it (diagnostics builds), off and on while
/// the title runs. Read at any instant it says what the phase now is; a call that must not change its mind half way
/// reads it once. The ones read here are decided call by call, under the runtime's own locks, so a flip between two calls
/// leaves nothing half done (`docs/ab-switches.md`).
macro_rules! live_flag {
    ($name:literal) => {{
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            static BIT: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
            match BIT.get_or_init(|| match victory_gpu::ab::bit($name) {
                Some(bit) => Err(bit),
                None => Ok(std::env::var_os($name).is_some_and(|v| v == "1")),
            }) {
                Ok(on) => *on,
                Err(bit) => victory_gpu::ab::on(*bit),
            }
        }
        #[cfg(not(all(windows, feature = "diagnostics")))]
        {
            static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os($name).is_some_and(|v| v == "1"));
            *ON
        }
    }};
}

/// Whether a switch of the cutscene bundle is on (integ51: it won two triples of runs, rule 14): unless its variable is `0`,
/// in the executable; this crate's own tests read it as before it was a default (off unless `1`), so that they do not depend
/// on the title's settings. The same as `victory_gpu::ab::bundle_on`.
fn bundle_on(value: Option<&std::ffi::OsStr>) -> bool {
    if cfg!(test) { value.is_some_and(|v| v == "1") } else { value.is_none_or(|v| v != "0") }
}

/// [`live_flag`] for a switch of the cutscene bundle: on unless its variable is `0` ([`bundle_on`]); with `VICTORY_AB`
/// naming it (diagnostics builds) the A phase is off and the B phase on, as for any flag.
macro_rules! live_flag_bundle {
    ($name:literal) => {{
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            static BIT: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
            match BIT.get_or_init(|| match victory_gpu::ab::bit($name) {
                Some(bit) => Err(bit),
                None => Ok(bundle_on(std::env::var_os($name).as_deref())),
            }) {
                Ok(on) => *on,
                Err(bit) => victory_gpu::ab::on(*bit),
            }
        }
        #[cfg(not(all(windows, feature = "diagnostics")))]
        {
            static ON: LazyLock<bool> = LazyLock::new(|| bundle_on(std::env::var_os($name).as_deref()));
            *ON
        }
    }};
}

/// A switch with a value of type `$ty` that `$parse` (a `fn(Option<&str>) -> $ty`) makes of the text of its variable (`None`
/// when it is not set); with `VICTORY_AB` naming it (diagnostics builds) the value of the unset variable in the phases
/// without its bit and `<switch>=<value>` (`1` if none) in those with it.
macro_rules! live_value {
    ($name:literal, $ty:ty, $parse:expr) => {{
        let parse: fn(Option<&str>) -> $ty = $parse;
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            static CELL: std::sync::OnceLock<Result<$ty, (u32, $ty, $ty)>> = std::sync::OnceLock::new();
            match CELL.get_or_init(|| match victory_gpu::ab::bit($name) {
                Some(bit) => Err((bit, parse(None), parse(Some(victory_gpu::ab::value_b($name).unwrap_or("1"))))),
                None => Ok(parse(std::env::var($name).ok().as_deref())),
            }) {
                Ok(value) => *value,
                Err((bit, off, on)) => {
                    if victory_gpu::ab::on(*bit) {
                        *on
                    } else {
                        *off
                    }
                }
            }
        }
        #[cfg(not(all(windows, feature = "diagnostics")))]
        {
            static CELL: std::sync::OnceLock<$ty> = std::sync::OnceLock::new();
            *CELL.get_or_init(|| parse(std::env::var($name).ok().as_deref()))
        }
    }};
}

/// The number a variable's text is (`None`, or text that is not one: 0).
fn count_of(text: Option<&str>) -> usize {
    text.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0)
}

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// Official `winnt.h` / Xbox GDK GPU page-protection bits in `XMemVirtualAlloc`'s
/// `protect` argument. Any region carrying a read-only GPU protection bit
/// (`READONLY`, `EXECUTE`, `EXECUTE_READ`) and neither writable bit
/// (`READWRITE`, `EXECUTE_READWRITE`) cannot be written by shaders on console
/// hardware. (`PAGE_GRAPHICS_NOACCESS`, 0x800, is intentionally excluded
/// because titles pass `PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS` on empty
/// `MEM_RESERVE_PLACEHOLDER` reservations before replacing sub-ranges.)
/// Credit: mikael-jar, VIctory-NVIDIA #1014.
const PAGE_GRAPHICS_READONLY: u32 = 0x0000_1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x0000_2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x0000_4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x0000_8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x0001_0000;
const PAGE_GRAPHICS_RO_MASK: u32 = PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ;
const PAGE_GRAPHICS_RW_MASK: u32 = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;

/// Tells the GPU side which part of title memory the title asked for with
/// read-only (or writable) GPU page protection, for what shaders are declared
/// to write (`VICTORY_GPU_RO_SKIP`).
fn note_gpu_protection(at: usize, size: usize, asked: u32) {
    if at == 0 || size == 0 {
        return;
    }
    if asked & PAGE_GRAPHICS_RO_MASK != 0 && asked & PAGE_GRAPHICS_RW_MASK == 0 {
        victory_gpu::title_memory_gpu_readonly(at, size);
    } else if asked & PAGE_GRAPHICS_RW_MASK != 0 {
        victory_gpu::title_memory_gpu_writable(at, size);
    }
}
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let _timed = calls::Timed::begin(calls::Kind::VirtualAlloc, size.div_ceil(PAGE));
    // (`VICTORY_UNMAP_LATER`: a range the title asks for at an address may hold a view whose unmapping is handed over.)
    if !base.is_null() {
        later::await_range(base as usize, size);
    }
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one. The GPU
            // page protection of the part is still noted (a constant ring
            // read-only to shaders beside pools they write, in one buffer).
            if !base.is_null() {
                note_gpu_protection(base as usize, size, asked);
            }
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let allocate = |parameter: &mut MEM_EXTENDED_PARAMETER| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    let mut at = allocate(&mut parameter);
    // OOM1 (`VICTORY_COMMIT_RESCUE`): a commit the PC has no room for. The title does not check what a console always gives:
    // what we hold that is optional is let go of and the call is made again, for a bounded time.
    if at.is_null()
        && kind & MEM_COMMIT != 0
        && victory_gpu::rescue::is_commit_refusal(
            std::io::Error::last_os_error().raw_os_error(),
            // (A 32-bit request with no room below 4 GiB: not enough address space, not a PC out of commit; the guards
            // below make way for it.)
            constrained && highest < FOUR_GIB,
        )
        && let Some(again) = victory_gpu::rescue::retry("virtual memory", size, true, || {
            let at = allocate(&mut parameter);
            (!at.is_null()).then_some(at as usize)
        })
    {
        at = again as *mut c_void;
    }
    // A 32-bit request that found no room below 4 GiB: the guards there
    // make way for it.
    if at.is_null() && constrained && highest < FOUR_GIB {
        at = low_guards::retry(size, || allocate(&mut parameter));
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    if !at.is_null() && !placeholder {
        victory_gpu::title_memory_allocated(at as usize, size);
    }
    note_protection(asked, kind, flags, at as usize, size);
    if !at.is_null() {
        // A fresh reservation: clear any stale GPU-read-only note of the address.
        if base.is_null() {
            victory_gpu::title_memory_gpu_writable(at as usize, size);
        }
        note_gpu_protection(at as usize, size, asked);
    }
    at
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // (`VICTORY_UNMAP_LATER`: a region the query reports ends where a view still handed over begins: they are all waited for.)
    later::await_all();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// The layout and the base to release, just below the pointer handed out.
/// A null reservation marks a block from the host heap.
struct AllocHeader {
    layout: Layout,
    reservation: *mut c_void,
}

/// Round the header up so the prefix can also serve as a block alignment.
const HEADER: usize = size_of::<AllocHeader>().next_power_of_two();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    let align = (1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f)).max(HEADER);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

/// `VICTORY_WATCH_LARGE_XMEM=1`: blocks of 1 MiB and more come from a
/// write-watched reservation, so the GPU side asks the kernel which of their
/// pages were written and does not copy them whole (off unless set: not yet
/// measured on this tree).
fn watch_large() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_LARGE_XMEM").is_some_and(|v| v == "1"))
}

/// Reserves a large block so the kernel can report which pages were written.
/// The GPU rounds its write-watch queries out to 64 KiB boundaries.
fn watched_reservation(layout: Layout) -> *mut c_void {
    let large_align = layout.align() > PAGE;
    // The same addresses as the title's other 64-bit memory
    // (`address_range`): not the low 4 GiB, which 32-bit requests rely on,
    // and not above the by-address directory's reach (Exopus's note on
    // VIctory-NVIDIA #1038).
    let (lowest, highest) = address_range(0);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if large_align { layout.align() } else { 0 },
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: the host chooses the address within the bounds; the parameter
    // points to `requirements` for the duration of the call.
    unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null_mut(),
            layout.size().next_multiple_of(PAGE),
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    }
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    let reservation = if layout.size() >= MIB && watch_large() {
        watched_reservation(layout)
    } else {
        std::ptr::null_mut()
    };
    let block = if reservation.is_null() {
        // SAFETY: the layout has a non-zero size.
        unsafe { alloc(layout) }
    } else {
        victory_gpu::title_memory_allocated(reservation as usize, layout.size());
        reservation.cast()
    };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<AllocHeader>()
            .write(AllocHeader { layout, reservation });
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            // Pages a heap of the card's stands on (`VICTORY_ZEROCOPY`) cannot be freed: it is let go of, and the
            // call made again when the lists that held it have run.
            if VirtualFree(address, 0, MEM_RELEASE) == 0 && victory_gpu::title_memory_unpin_wait(address as usize, 0) {
                VirtualFree(address, 0, MEM_RELEASE);
            }
            return;
        }
        let user = address.cast::<u8>();
        let header = user.sub(HEADER).cast::<AllocHeader>().read();
        if header.reservation.is_null() {
            dealloc(user.sub(header.layout.align()), header.layout);
        } else {
            victory_gpu::title_memory_freed(header.reservation as usize, header.layout.size());
            VirtualFree(header.reservation, 0, MEM_RELEASE);
        }
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

// Physical pages from sections of at most
// `VICTORY_SECTION_MB` MiB (off unless set).
mod section_mb;

// Sections backed by a file, which the PC's commit is not charged for (`VICTORY_SECTION_FILE`).
mod section_file;

// Hot runs of views made private, write-watched memory (`VICTORY_WATCH2`).
mod private;

// A change of many pages of mapping done by groups, told by runs
// (`VICTORY_REMAP_BATCH`).
mod remap_batch;

// The host's unmapping of views the title took away, done by a worker after the call (`VICTORY_UNMAP_LATER`).
mod later;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// Made committed whole (`SEC_COMMIT`): its pages need no commit call, and the GPU side can open it as one heap
    /// (`VICTORY_ZEROCOPY`, on Wine always).
    whole: bool,
    /// The file that holds the pages (`VICTORY_SECTION_FILE`), or null: the pages are the file's, and the PC's commit
    /// is charged for none of them, so none is committed by a call.
    file: HANDLE,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `VICTORY_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("VICTORY_SECTION_WINDOW").is_none_or(|v| v != "0"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            if self.charges_commit() && !commit(base + page * PAGE, run * PAGE) {
                return None;
            }
            self.mark_committed(page, run);
            page += run;
        }
        Some(base + index * PAGE)
    }
}

impl Section {
    /// Whether a page of this section needs a commit call: not one made whole (committed at its making), and not one
    /// a file holds (never charged).
    fn charges_commit(&self) -> bool {
        !self.whole && self.file.is_null()
    }

    /// What the census counts this section as ([`victory_gpu::commit`]).
    fn kind(&self) -> usize {
        if !self.file.is_null() {
            victory_gpu::commit::FILE
        } else if self.whole {
            victory_gpu::commit::WHOLE
        } else {
            victory_gpu::commit::RESERVED
        }
    }

    /// Notes `n` pages from `index` on as committed (once each).
    fn mark_committed(&self, index: usize, n: usize) {
        use std::sync::atomic::Ordering;
        let mut new = 0u64;
        for p in index..(index + n).min(self.pages) {
            let bit = 1 << (p % 64);
            if self.committed[p / 64].fetch_or(bit, Ordering::AcqRel) & bit == 0 {
                new += PAGE as u64;
            }
        }
        if new != 0 {
            victory_gpu::commit::section_touched(self.kind(), new);
        }
    }

    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        if self.charges_commit() && !counted(Call::Commit, || commit(base, len)) {
            return false;
        }
        self.mark_committed(pages.start, pages.len());
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        victory_gpu::title_memory_section_gone(self.handle as usize);
        let touched: u64 = self.committed.iter().map(|w| u64::from(w.load(std::sync::atomic::Ordering::Acquire).count_ones())).sum();
        victory_gpu::commit::section_gone(self.kind(), (self.pages * PAGE) as u64, touched * PAGE as u64);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
        if !self.file.is_null() {
            // SAFETY: our handle to the file; it goes with the file (deleted when the last view of it goes).
            unsafe { CloseHandle(self.file) };
        }
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
    /// The single pages unmapped last, by address (a table that forgets: [`Physical::remember`]).
    recent: Vec<Recent>,
}

/// A single page a view showed at `at` until `ms` (of [`calls::now_ms`]): the section's address and the page in it.
#[derive(Clone, Copy, Default)]
struct Recent {
    at: usize,
    section: usize,
    index: usize,
    ms: u32,
}

/// Entries of [`Physical::recent`].
const RECENT: usize = 4096;

impl Physical {
    /// A view of the single page `slice` at `at` is going: noted, to count how often the page comes back to the address
    /// (diagnostics: the line of the memory calls). A direct-mapped table, a few ns.
    fn remember(&mut self, at: usize, slice: &Slice) {
        if self.recent.is_empty() {
            self.recent = vec![Recent::default(); RECENT];
        }
        let entry = Recent { at, section: Arc::as_ptr(&slice.section) as usize, index: slice.index, ms: calls::now_ms() };
        self.recent[(at / PAGE) % RECENT] = entry;
    }

    /// A single page `slice` is mapped at `at`: the milliseconds since it was unmapped from there, if it was and the
    /// table still knows.
    fn recall(&mut self, at: usize, slice: &Slice) -> Option<u32> {
        let entry = self.recent.get_mut((at / PAGE) % RECENT)?;
        let back = entry.at == at && entry.section == Arc::as_ptr(&slice.section) as usize && entry.index == slice.index;
        let ms = entry.ms;
        if back {
            entry.at = 0;
        }
        back.then(|| calls::now_ms().saturating_sub(ms))
    }

    /// Whether a view covers `at`.
    fn covers(&self, at: usize) -> bool {
        self.views.range(..=at).next_back().is_some_and(|(base, (size, _))| at < *base + size)
    }

    /// Whether the page at `at` shows `want`, without taking a hold of the section.
    fn shows(&self, at: usize, want: &Slice) -> bool {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < **base + size)
            .is_some_and(|(base, (_, s))| Arc::ptr_eq(&s.section, &want.section) && s.index + (at - base) / PAGE == want.index)
    }

    /// Whether the page at `at` shows page `index` of `section`: [`Physical::shows`] without a slice to hold (the plan
    /// of an alias map by runs asks it of every page).
    fn shows_index(&self, at: usize, section: &Arc<Section>, index: usize) -> bool {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < **base + size)
            .is_some_and(|(base, (_, s))| Arc::ptr_eq(&s.section, section) && s.index + (at - base) / PAGE == index)
    }

    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), victory_gpu::addrset::AddressSet>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<victory_gpu::lockstat::RwLock<Shown>> =
    LazyLock::new(|| victory_gpu::lockstat::RwLock::with_default(victory_gpu::lockstat::id::SHOWN));

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.remove(base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut out: Vec<(usize, usize)> =
            self.pages.get(&(section, slice.index)).into_iter().flat_map(|at| at.iter()).map(|at| (at, PAGE)).collect();
        for &(base, len, of, index) in &self.long {
            if of == section && (index..index + len / PAGE).contains(&slice.index) {
                out.push((base + (slice.index - index) * PAGE, PAGE));
            }
        }
        out
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<victory_gpu::lockstat::Mutex<Physical>> =
    LazyLock::new(|| victory_gpu::lockstat::Mutex::with_default(victory_gpu::lockstat::id::PHYSICAL));

fn physical() -> MutexGuard<'static, Physical> {
    WAITING.fetch_add(1, Ordering::SeqCst);
    let held = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    WAITING.fetch_sub(1, Ordering::SeqCst);
    held
}

/// Threads that ask for [`PHYSICAL`] and have not got it yet ([`hand_over`]).
static WAITING: AtomicUsize = AtomicUsize::new(0);

/// A thread that let go of [`PHYSICAL`] between two slices of a long call (`VICTORY_ALIAS_SLICE`) gives the threads that
/// wait for it the time to take it, instead of taking it again at once: the mutex is not fair, and the thread that
/// frees it and asks for it again a few nanoseconds later is the one that gets it. Returns when one of them has it, or
/// after a millisecond.
fn hand_over() {
    let waiting = WAITING.load(Ordering::SeqCst);
    if waiting == 0 {
        return;
    }
    #[cfg(test)]
    HANDED.fetch_add(1, Ordering::Relaxed);
    let began = std::time::Instant::now();
    while WAITING.load(Ordering::SeqCst) >= waiting && began.elapsed() < std::time::Duration::from_millis(1) {
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(0) };
        std::hint::spin_loop();
    }
}

/// Times a thread had someone waiting for [`PHYSICAL`] when it let go between slices (for the tests).
#[cfg(test)]
static HANDED: AtomicUsize = AtomicUsize::new(0);

/// A long alias map is between two slices: it has let go of [`PHYSICAL`] and not taken it again (for the tests).
#[cfg(test)]
static BETWEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<victory_gpu::lockstat::RwLock<Pages>> = LazyLock::new(|| {
    victory_gpu::lockstat::RwLock::new(victory_gpu::lockstat::id::PAGES, Pages {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        pages: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    if n.checked_mul(PAGE).filter(|&s| s > 0).is_none() {
        return 0;
    }
    // One section for the whole request unless `VICTORY_SECTION_MB` asks
    // for smaller ones ([`section_mb`]).
    let first = match section_mb::allocate_physical(n, section_mb::section_pages()) {
        Ok(first) => first,
        Err(error) => {
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
    };
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.pages.remove(number)).collect();
    drop(table);
    drop(gone);
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if slice.section.charges_commit() && !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        // (Committed for every view of the section: noted, so that the next ask for them is not made again.)
        slice.section.mark_committed(slice.index, n);
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.pages.contains_key(page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.pages.get(n)).cloned().collect()
    };
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    // (A run made private is not made, or put back, while its pages are written: `private::DS`.)
    let _ds = private::ds_read();
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        private::sync_after_write(slice, *n, within, k);
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
    /// The pages, to be copied into the private memory of those that are one when the window is let go
    /// (`VICTORY_WATCH2`), and the lock that keeps runs from changing meanwhile.
    pages: (Slice, usize),
    _ds: std::sync::RwLockReadGuard<'static, ()>,
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        // (A window's bytes are written through the section: what a private run holds of them is made the same.)
        private::sync_after_write(&self.pages.0, self.pages.1, self.within, self.len);
    }
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let ds = private::ds_read();
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
        pages: (slice.clone(), *n),
        _ds: ds,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `VICTORY_STREAM_NOTICE=0`: not told; what is then done is
/// `VICTORY_PAGE_WRITES`' to say (`victory_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    for (at, bytes) in shown_at(pages, offset, len) {
        if stream_notice() {
            victory_gpu::kernel_will_write(at, bytes);
        } else {
            victory_gpu::title_memory_written(at, bytes, true);
        }
    }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

#[path = "xmem_calls.rs"]
mod calls;

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// Runs `f`, a system call, and counts it while the streaming log is on.
fn counted<T>(call: Call, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let done = f();
    let ns = started.elapsed().as_nanos() as u64;
    calls::host(call, ns);
    if super::dstorage::stream_log::on() {
        MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
        MAPPING[call as usize + 1].fetch_add(ns, Ordering::Relaxed);
    }
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`VICTORY_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_LEAN").is_none_or(|v| v != "0"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`VICTORY_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_PRIORITY").is_none_or(|v| v != "0"));
    if !*ON {
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    let _timed = calls::Timed::begin(if pages.is_some() { calls::Kind::Map } else { calls::Kind::Unmap }, n);
    let mut costed = Costed::begin(Some(n));
    let _called = victory_gpu::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    let asked = std::time::Instant::now();
    let mut physical = physical();
    calls::waited_for_views(asked.elapsed());
    if let Some(costed) = &mut costed {
        costed.waited = costed.started.elapsed().as_nanos() as u64;
    }
    // A call that changes nothing waits for no reader (`VICTORY_MAP_NOOP`).
    if noop_ok() && leaves_alone(&physical, base, n, pages.as_deref()) {
        calls::skipped(n as u64);
        return address;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`). Pages mapped
    // where no view is make no gap (`fresh_maps`).
    // Runs made private that this call touches (the pages it unmaps, or a physical page of one it maps elsewhere) go back
    // to views first (`VICTORY_WATCH2`).
    let slices: Vec<Option<Slice>> = match &pages {
        Some(pages) => {
            let table = page_table();
            pages.iter().map(|page| table.pages.get(page).cloned()).collect()
        }
        None => Vec::new(),
    };
    if private::any() {
        let sources: Vec<(Slice, usize)> = slices.iter().flatten().map(|slice| (slice.clone(), 1)).collect();
        private::prepare(&mut physical, &[(base, n * PAGE)], &sources);
    }
    let fresh = pages.is_some() && fresh_maps() && no_view(&physical, base, n * PAGE);
    let _changing = changing(fresh, &physical, || vec![(base, n * PAGE)]);
    // With no pages to map after it, the host's unmapping may be handed to the worker (`VICTORY_UNMAP_LATER`).
    unmap_as(&mut physical, base, n * PAGE, pages.is_none() && later::wanted());
    let Some(pages) = pages else {
        return address;
    };
    let mut i = 0;
    while i < n {
        let Some(first) = slices[i].clone() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(slice, k)| {
                slice.as_ref().is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    lift_thread();
    if side_by_side() > 1 && n > 1 {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0 % PAGE == 0) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Whether pages mapped where no view of ours is take the lock readers of
/// title memory in place share (`VICTORY_MAP_FRESH=1`: they do not; unset or
/// 0: every change of mapping waits for every reader and holds them off).
///
/// What that lock keeps from the readers is a gap: a page they found mapped
/// that is unmapped and mapped again under them. A page that no view of ours
/// covers is a placeholder; a reader that asks whether a texture is all
/// mapped is told no for it, before, during (the view is only reserved until
/// it is committed) and until the map is done, and reads through the kernel
/// instead. The title's allocator maps a page for each 64 KiB it commits,
/// and the readers (a texture refresh hashes and detiles a texture whole, tens
/// of milliseconds) held the title's thread, and the threads that spin on the
/// page it is committing, behind them.
fn fresh_maps() -> bool {
    #[cfg(test)]
    if FRESH.load(Ordering::Relaxed) == 2 {
        return true;
    }
    live_flag!("VICTORY_MAP_FRESH")
}

/// Tests turn it on for a while (2).
#[cfg(test)]
static FRESH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether no view of ours covers any byte of `[base, base + len)`: what a
/// change of mapping there unmaps is nothing.
fn no_view(physical: &Physical, base: usize, len: usize) -> bool {
    let Some(end) = base.checked_add(len).filter(|&end| end > base) else {
        return true;
    };
    physical.views.range(..=base).next_back().is_none_or(|(at, (size, _))| at + size <= base)
        && physical.views.range(base + 1..end).next().is_none()
}

/// What a change of mapping holds while it works: the readers' lock, or none
/// when the pages are fresh.
///
/// With `VICTORY_MAPPING_STRIPES=1` the lock is the stripes of `ranges` alone (address, length of each page or run the
/// change maps or unmaps) and of the whole of every view it takes away of them: a part of a view is unmapped by
/// unmapping the view and mapping what stays again, and a read of what stays must not meet that gap.
fn changing(fresh: bool, physical: &Physical, ranges: impl FnOnce() -> Vec<(usize, usize)>) -> Option<victory_gpu::Remapping> {
    calls::locked(!fresh);
    if fresh {
        return None;
    }
    let striped = victory_gpu::title_memory_striped();
    // (`VICTORY_LAND_URGENT=1`, with something owed: what shaders wrote over these pages lands before the readers' lock is
    // taken, so that the readers are not held off for it. Counted as the told phase, which is where it was.)
    let land_first = victory_gpu::title_memory_land_first_wanted();
    if !striped && !land_first {
        return Some(calls::timed(calls::Phase::Readers, victory_gpu::title_memory_remapping));
    }
    let ranges = ranges();
    if land_first {
        calls::timed(calls::Phase::Told, || victory_gpu::title_memory_land_first(&ranges));
    }
    if !striped {
        return Some(calls::timed(calls::Phase::Readers, victory_gpu::title_memory_remapping));
    }
    let ranges = with_their_views(physical, ranges);
    Some(calls::timed(calls::Phase::Readers, || victory_gpu::title_memory_remapping_of(&ranges)))
}

/// `ranges` and every view of ours that overlaps one of them, whole.
fn with_their_views(physical: &Physical, mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let asked = ranges.len();
    for i in 0..asked {
        let (base, len) = ranges[i];
        let end = base.saturating_add(len);
        if let Some((at, (size, _))) = physical.views.range(..=base).next_back()
            && at + size > base
        {
            ranges.push((*at, *size));
        }
        if end > base.saturating_add(1) {
            ranges.extend(physical.views.range(base + 1..end).map(|(at, (size, _))| (*at, *size)));
        }
    }
    ranges
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let _timed = calls::Timed::begin(calls::Kind::Alias, len.div_ceil(PAGE));
    let _costed = Costed::begin(None);
    let _busy = Busy::begin();
    let slice = alias_slice();
    if slice != 0 && sliceable(to, from, len) {
        return alias_in_slices(to, from, len, slice);
    }
    let asked = std::time::Instant::now();
    let mut physical = physical();
    calls::waited_for_views(asked.elapsed());
    alias_range(&mut physical, to, from, len)
}

/// The change of mapping of one range of an alias map ([`map_alias`]), with [`PHYSICAL`] held.
fn alias_range(physical: &mut Physical, to: usize, from: usize, len: usize) -> bool {
    if private::any() {
        private::prepare(physical, &[(to, len), (from, if from != 0 { len } else { 0 })], &[]);
    }
    if noop_ok() && alias_leaves_alone(physical, to, from, len) {
        calls::skipped(len.div_ceil(PAGE) as u64);
        return true;
    }
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let _changing = changing(from != 0 && fresh_maps() && no_view(physical, to, len), physical, || vec![(to, len)]);
    // Nothing is mapped after an unmapping (`from` 0): the host's unmapping may be handed to the worker (`VICTORY_UNMAP_LATER`).
    unmap_as(physical, to, len, from == 0 && later::wanted());
    for k in (0..len).step_by(PAGE) {
        if from == 0 {
            break;
        }
        let at = from + k;
        let Some(slice) = physical.slice_at(at) else {
            return false;
        };
        if !map(physical, to + k, PAGE, slice) {
            return false;
        }
    }
    true
}

/// Pages of an alias map done under one hold of [`PHYSICAL`] (`VICTORY_ALIAS_SLICE=1`; 0: the call is done whole, as
/// it was).
///
/// The streaming threads of the title ask for ranges of hundreds and thousands of pages (`CopyPageMappingsBatchX`:
/// the median of the calls over 100 ms is 189 pages, the longest 3,481) and each page costs the host two calls that
/// wait for the process's one address-space lock behind the guards' protection changes: 0.3 to 0.7 ms a page, and
/// when that lock is crowded 2 ms. One call held [`PHYSICAL`] and the readers' lock of its whole range for all of
/// it, 0.5 to 2.5 s, and every single-page map and unmap of the title's other threads waited behind it (158 map calls
/// of 100 ms or more in a run of LEV41-SCR, 26.9 s, 19.4 s of it under another thread's long alias map), while
/// three of four pages it was asked for were unmapped already or showed what they were to show.
///
/// With the switch the range goes in slices: under one hold of [`PHYSICAL`] only the pages of a slice that change are
/// unmapped and mapped (the others are left as they are, as `VICTORY_ALIAS_FAST` does in the grouped path: a page
/// that shows what it is to show, or is unmapped and to be unmapped, needs nothing from the host, nothing told to
/// the GPU side and no wait for the readers), and then the lock is let go and handed to whoever waits for it
/// ([`hand_over`]). In the grouped path (`VICTORY_MAP_THREADS` above 1, or `VICTORY_REMAP_BATCH`) the switch does the
/// same of its groups of 64 pages: pages that show what they are to show are left alone as with `VICTORY_ALIAS_FAST`,
/// and the lock is handed over between groups.
fn alias_slice() -> usize {
    #[cfg(test)]
    {
        let pages = SLICE.load(Ordering::Relaxed);
        if pages != 0 {
            return pages;
        }
    }
    if alias_runs() {
        SLICE_RUN_PAGES
    } else if live_flag!("VICTORY_ALIAS_SLICE") {
        SLICE_PAGES
    } else {
        0
    }
}

/// Whether an alias map maps runs of pages that are one after the other in their section as ONE view, and tells the GPU
/// side of what it unmaps and maps by runs (`VICTORY_ALIAS_RUNS`, on unless `=0` since integ51; it implies the slices of `VICTORY_ALIAS_SLICE`).
///
/// A title thread's alias map did, for each page that changes, an unmap of its view and a map of the page (two host calls
/// that wait for the process's one address-space lock behind the guards' protection changes), a cut of the placeholder
/// before the map when the placeholder was not the page's own (a third), and told the GPU side three times what a view
/// of one page was (`title_memory_unmapping`, `title_memory_remapped`, `title_memory_view`): in the steady dayroom the
/// host calls are 43 % of an alias map and what is told 33 % (the double counted line of TITLE2-C1, 5 s windows), in
/// the load 92 % are host calls. The pages an alias map is asked for are mostly runs: a range of the pool, and a pool
/// is allocated in one piece, so its pages are one after the other in their section.
///
/// With the switch:
/// - the source of a call is read as the runs it is, and the pages of a run that do not show what they are to show
///   (the others are left alone, as with `VICTORY_ALIAS_SLICE`) are mapped as one view of up to [`run_pages`] pages
///   (`MapViewOfFile3` over one placeholder): the placeholders of the pages that were unmapped for it are joined first
///   (`VirtualFree(MEM_COALESCE_PLACEHOLDERS)`), cut from their neighbours at both ends if they are not whole
///   placeholders. A host that refuses the view gets the pages one by one, as before;
/// - the views a call takes away that lie whole inside what it changes are unmapped with one telling to the GPU side
///   for each run of them and one noting of what the title sees, before their host calls;
/// - the ranges of one `CopyPageMappingsBatchX` that follow each other in both address and source are one range;
/// - the readers' lock is taken once for all the runs of a slice.
///
/// No address is ever free: the host calls only turn a view into a placeholder (`MEM_PRESERVE_PLACEHOLDER`), join and cut
/// placeholders and map a view over one (`MEM_REPLACE_PLACEHOLDER`).
fn alias_runs() -> bool {
    #[cfg(test)]
    if RUNS.load(Ordering::Relaxed) == 2 {
        return true;
    }
    live_flag_bundle!("VICTORY_ALIAS_RUNS")
}

/// Tests turn it on for a while (2).
#[cfg(test)]
static RUNS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Pages of a slice of a call by runs (a hold of [`PHYSICAL`] of 32 pages of host calls that are mostly the unmaps of the
/// views that were there): the views of a run are no longer than a slice.
const SLICE_RUN_PAGES: usize = 32;

/// The most pages one view of the runs path has (`VICTORY_ALIAS_RUN_PAGES`, read once, 2 to 64: [`SHORT`], the pages of a
/// view that [`Shown`] notes page by page). A part of a view changed later costs the unmapping of all of it and the
/// mapping of what stays, so a long view costs more when the title changes a page of it: 16 is a megabyte.
fn run_pages() -> usize {
    #[cfg(test)]
    {
        let pages = RUN_PAGES.load(Ordering::Relaxed);
        if pages != 0 {
            return pages;
        }
    }
    static PAGES: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("VICTORY_ALIAS_RUN_PAGES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16).clamp(2, SHORT)
    });
    *PAGES
}

/// Tests set the most pages of a view of the runs path.
#[cfg(test)]
static RUN_PAGES: AtomicUsize = AtomicUsize::new(0);

/// The most pages of one `CopyPageMappingsBatchX` call ([`map_aliases`]) that go by runs (`VICTORY_ALIAS_RUNS_MAX`, a number
/// of pages, 0: no cap, as before; live in the A/B). The pages of the call past the cap are changed page by page, the way
/// the call was done without `VICTORY_ALIAS_RUNS`, in the same slices.
///
/// FENCE3: in the dayroom with the runs on, an alias call is 143 pages in 12.2 ms of every 5 s where it was 129 pages in
/// 8.8 ms without them (85 against 68 us a page), the longest 45 ms against 24, and the windows whose longest call is over
/// 15 ms are the ones whose p95 and p99 are over the rest. The title thread is in the call from its start to its end (the
/// call has no result before every page is done), so the length of a call is what one thread of the title is held for. The
/// cap bounds the part of the call that is done the way that costs more a page here, to what a long call of the way before
/// cost; the runs stay for the calls of up to the cap pages, which are nearly all of them (the median alias call is a few
/// tens of pages).
fn runs_max() -> usize {
    #[cfg(test)]
    {
        let pages = RUNS_MAX.load(Ordering::Relaxed);
        if pages != 0 {
            return pages;
        }
    }
    live_value!("VICTORY_ALIAS_RUNS_MAX", usize, count_of)
}

/// Tests set the most pages of a call that go by runs.
#[cfg(test)]
static RUNS_MAX: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The pages the alias call this thread is in may still map by runs (`usize::MAX`: no cap, or no call by runs).
    static RUNS_LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// The cap on the pages by runs of the alias call this thread is in ([`map_aliases`]); ends with it.
struct RunsBudget;

impl RunsBudget {
    fn begin() -> Self {
        let max = if alias_runs() { runs_max() } else { 0 };
        RUNS_LEFT.set(if max == 0 { usize::MAX } else { max });
        Self
    }
}

impl Drop for RunsBudget {
    fn drop(&mut self) {
        RUNS_LEFT.set(usize::MAX);
    }
}

/// Whether `pages` more pages of this call go by runs: they do while the cap has room for all of them; the first slice that
/// does not fit and every one after it go page by page.
fn runs_allowed(pages: usize) -> bool {
    let left = RUNS_LEFT.get();
    if left == usize::MAX {
        return true;
    }
    if pages <= left {
        RUNS_LEFT.set(left - pages);
        return true;
    }
    RUNS_LEFT.set(0);
    calls::run_capped(pages as u64);
    false
}

/// Pages of a slice (a hold of [`PHYSICAL`] of 16 x 0.1 to 0.7 ms at the usual cost of a page).
const SLICE_PAGES: usize = 16;

/// Tests turn the slices on (their size in pages).
#[cfg(test)]
static SLICE: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// Slices this thread has run, in the tests (they run side by side: a count of the process would not be theirs).
    static SLICES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether a range can go in slices: whole pages, and the pages that are to be shown are not in the range they are
/// shown at (a slice would change what a later slice is to show).
fn sliceable(to: usize, from: usize, len: usize) -> bool {
    len != 0
        && to.is_multiple_of(PAGE)
        && from.is_multiple_of(PAGE)
        && len.is_multiple_of(PAGE)
        && (from == 0 || from + len <= to || to + len <= from)
}

/// [`map_alias`] a slice of `pages` pages at a time.
fn alias_in_slices(to: usize, from: usize, len: usize, pages: usize) -> bool {
    // As `map_aliases` does for a batch: the title's streaming thread runs below normal priority.
    lift_thread();
    let runs = alias_runs();
    let mut done = 0;
    while done < len {
        let n = (pages * PAGE).min(len - done);
        {
            let asked = std::time::Instant::now();
            let mut physical = physical();
            calls::waited_for_views(asked.elapsed());
            #[cfg(test)]
            SLICES.set(SLICES.get() + 1);
            let from = if from != 0 { from + done } else { 0 };
            let ok = if runs && from != 0 && runs_allowed(n / PAGE) {
                alias_runs_of(&mut physical, to + done, from, n)
            } else {
                alias_slice_of(&mut physical, to + done, from, n)
            };
            if !ok {
                return false;
            }
        }
        done += n;
        if done < len {
            #[cfg(test)]
            BETWEEN.store(true, Ordering::SeqCst);
            hand_over();
            #[cfg(test)]
            BETWEEN.store(false, Ordering::SeqCst);
        }
    }
    true
}

/// The pages of `[to, to + len)` that are not as the alias map is to leave them, done in runs of pages one after the
/// other; those that are, left alone ([`shows_already`]). With [`PHYSICAL`] held.
fn alias_slice_of(physical: &mut Physical, to: usize, from: usize, len: usize) -> bool {
    let changes = |physical: &Physical, k: usize| {
        let slice = (from != 0).then(|| physical.slice_at(from + k));
        !shows_already(physical, to + k, slice.as_ref())
    };
    let mut left = 0u64;
    let mut ok = true;
    let mut k = 0;
    while k < len {
        if !changes(&*physical, k) {
            left += 1;
            k += PAGE;
            continue;
        }
        let first = k;
        while k < len && changes(&*physical, k) {
            k += PAGE;
        }
        ok = alias_range(physical, to + first, if from != 0 { from + first } else { 0 }, k - first);
        if !ok {
            break;
        }
    }
    calls::left_alone(left);
    ok
}

/// A stretch of the source of an alias map: `pages` pages one after the other in one section, from `slice`, `at` bytes
/// into the range.
struct Stretch {
    at: usize,
    slice: Slice,
    pages: usize,
}

/// The source `[from, from + len)` of an alias map as the stretches of pages one after the other in one section that it
/// is (views that continue each other are one stretch), and whether all of it is mapped. With [`PHYSICAL`] held.
fn source_runs(physical: &Physical, from: usize, len: usize) -> (Vec<Stretch>, bool) {
    let mut out: Vec<Stretch> = Vec::new();
    let mut k = 0;
    while k < len {
        let at = from + k;
        let Some((base, (size, view))) = physical.views.range(..=at).next_back().filter(|(base, (size, _))| at < **base + size) else {
            return (out, false);
        };
        let pages = ((size - (at - base)) / PAGE).min((len - k) / PAGE);
        let index = view.index + (at - base) / PAGE;
        match out.last_mut() {
            Some(last) if Arc::ptr_eq(&last.slice.section, &view.section) && last.slice.index + last.pages == index => last.pages += pages,
            _ => out.push(Stretch { at: k, slice: Slice { section: view.section.clone(), index }, pages }),
        }
        k += pages * PAGE;
    }
    (out, true)
}

/// Pages that an alias map is to show from `slice` on, at `at`: one view.
struct Run {
    at: usize,
    slice: Slice,
    pages: usize,
}

/// An alias map of `[from, from + len)` over `[to, to + len)` by runs (`VICTORY_ALIAS_RUNS`; whole pages, the two
/// ranges apart, `from` not 0), with [`PHYSICAL`] held. The result is what [`alias_range`] leaves, pages shown by the
/// same pages, in fewer host calls and tellings: the pages that show what they are to show are left alone, and each run
/// of the others that is one after the other in its section is made one view ([`map_run`]) after the views it replaces
/// are taken away ([`unmap_runs`]). A source page that is not mapped ends the call, with the pages from there on unmapped.
fn alias_runs_of(physical: &mut Physical, to: usize, from: usize, len: usize) -> bool {
    if private::any() {
        private::prepare(physical, &[(to, len), (from, len)], &[]);
    }
    let (stretches, complete) = source_runs(physical, from, len);
    let most = run_pages();
    let mut runs: Vec<Run> = Vec::new();
    let mut left = 0u64;
    for stretch in &stretches {
        let (section, first) = (&stretch.slice.section, stretch.slice.index);
        let at = |j: usize| to + stretch.at + j * PAGE;
        let mut j = 0;
        while j < stretch.pages {
            if physical.shows_index(at(j), section, first + j) {
                left += 1;
                j += 1;
                continue;
            }
            let begin = j;
            while j < stretch.pages && j - begin < most && !physical.shows_index(at(j), section, first + j) {
                j += 1;
            }
            runs.push(Run { at: at(begin), slice: Slice { section: section.clone(), index: first + begin }, pages: j - begin });
        }
    }
    // What the call whole did before it failed at a page that is not mapped: the pages from there on are unmapped.
    let gap = (!complete).then(|| {
        let k = stretches.last().map_or(0, |last| last.at + last.pages * PAGE);
        (to + k, len - k)
    });
    calls::left_alone(left);
    if runs.is_empty() && gap.is_none() {
        return true;
    }
    // As in `alias_range`: no read in place meets the gap, unless there is no view where the pages go.
    let fresh = fresh_maps() && gap.is_none() && runs.iter().all(|run| no_view(physical, run.at, run.pages * PAGE));
    let _changing = changing(fresh, physical, || runs.iter().map(|run| (run.at, run.pages * PAGE)).chain(gap).collect());
    for run in &runs {
        unmap_runs(physical, run.at, run.pages * PAGE);
        if !map_run(physical, run.at, run.pages, &run.slice) {
            return false;
        }
    }
    if let Some((at, n)) = gap {
        unmap_runs(physical, at, n);
        return false;
    }
    true
}

/// `pages` pages from `slice` shown at `at` (a placeholder, or a range of them), as one view; if the host does not give
/// one, as the pages one by one.
fn map_run(physical: &mut Physical, at: usize, pages: usize, slice: &Slice) -> bool {
    if pages > 1 {
        if map_joined(physical, at, pages * PAGE, slice) {
            calls::run_mapped(1, pages as u64);
            return true;
        }
        calls::run_refused();
    }
    for j in 0..pages {
        let one = Slice { section: slice.section.clone(), index: slice.index + j };
        if !map(physical, at + j * PAGE, PAGE, one) {
            return false;
        }
        calls::run_mapped(1, 1);
    }
    true
}

/// The ranges of one call (`VICTORY_ALIAS_RUNS`) with those that follow each other in address and in what they show, or
/// that unmap one after the other, as one range: the title's page-mapping copies come as a range for each run of
/// a pool. A merged range is one whose two ranges are apart in source and target ([`sliceable`]), so that doing them
/// in order and doing them together leave the same pages.
fn merge_ranges(ranges: &[(u64, u64, u64)]) -> Vec<(u64, u64, u64)> {
    let mut out: Vec<(u64, u64, u64)> = Vec::with_capacity(ranges.len());
    for &(to, from, len) in ranges {
        if let Some(last) = out.last_mut() {
            let (last_to, last_from, last_len) = *last;
            let follows = last_to.checked_add(last_len) == Some(to)
                && if last_from == 0 { from == 0 } else { from != 0 && last_from.checked_add(last_len) == Some(from) };
            if follows && let Some(both) = last_len.checked_add(len) && sliceable(last_to as usize, last_from as usize, both as usize) {
                last.2 = both;
                continue;
            }
        }
        out.push((to, from, len));
    }
    out
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    let pages_in = ranges.iter().map(|r| (r.2 as usize).div_ceil(PAGE)).sum();
    let _timed = calls::Timed::begin(calls::Kind::Alias, pages_in);
    let _costed = Costed::begin(None);
    // (`VICTORY_ALIAS_RUNS_MAX`: the pages of this call that go by runs.)
    let _budget = RunsBudget::begin();
    lift_thread();
    if side_by_side() <= 1 && !remap_batch::on() {
        if alias_runs() {
            return merge_ranges(ranges).iter().all(|&(to, from, len)| map_alias(to, from, len));
        }
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    // By the page: the address, and the one whose page it is to show.
    let pages: Vec<(usize, Option<usize>)> = ranges
        .iter()
        .flat_map(|&(to, from, len)| {
            (0..len as usize).step_by(PAGE).map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
        })
        .collect();
    if pages.iter().any(|p| p.0 % PAGE != 0 || p.1.is_some_and(|from| from % PAGE != 0)) {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    let mut ok = true;
    let mut at = 0;
    let slices = alias_slice() != 0;
    while at < pages.len() {
        if slices && at != 0 {
            hand_over();
        }
        let _busy = Busy::begin();
        let asked = std::time::Instant::now();
        let mut physical = physical();
        calls::waited_for_views(asked.elapsed());
        let mut ops: Vec<Op> = Vec::new();
        let mut touched = std::collections::HashSet::new();
        let mut left = 0u64;
        for &(to, from) in &pages[at..] {
            // A page the group changes already, or one it would be mapped
            // from: after it.
            if ops.len() == GROUP || touched.contains(&to) || from.is_some_and(|from| touched.contains(&from)) {
                break;
            }
            if private::any() {
                private::prepare(&mut physical, &[(to, PAGE), (from.unwrap_or(0), if from.is_some() { PAGE } else { 0 })], &[]);
            }
            let slice = from.map(|from| physical.slice_at(from));
            ok &= !matches!(slice, Some(None));
            at += 1;
            if (alias_fast() || noop_ok() || slices) && shows_already(&physical, to, slice.as_ref()) {
                left += 1;
                continue;
            }
            touched.insert(to);
            ops.push(Op::new(to, slice.flatten()));
        }
        calls::left_alone(left);
        if ops.is_empty() {
            continue;
        }
        let _changing = changing(fresh_maps() && ops.iter().all(|op| no_view(&physical, op.at, PAGE)), &physical, || {
            ops.iter().map(|op| (op.at, PAGE)).collect()
        });
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Whether the page at `to` is as a mapping to `slice` (`None`: unmapped)
/// would make it: the same physical page already, or nothing there to take
/// away. A source that is not mapped (`Some(None)`) is for the mapping to
/// report, not to skip.
fn shows_already(physical: &Physical, to: usize, slice: Option<&Option<Slice>>) -> bool {
    match slice {
        None => !physical.covers(to) && !private::holds(to, PAGE),
        Some(Some(wanted)) => physical.shows(to, wanted),
        Some(None) => false,
    }
}

/// Whether a change is to be answered as nothing (`VICTORY_MAP_NOOP`). Where the call would unmap, "no view of ours is
/// here" is not "nothing is mapped here": a run WATCH2 made private memory is not a view, and the call must put it back
/// and unmap it (`private::holds`, in [`leaves_alone`], [`alias_leaves_alone`] and [`shows_already`]; runs are made and put
/// back only under [`PHYSICAL`], which every caller holds when it asks, so the answer cannot change during a call).
fn noop_ok() -> bool {
    map_noop()
}

/// Whether `XMemMapPhysicalPages(base, n, pages)` (`None`: unmap) leaves the views as they are.
fn leaves_alone(physical: &Physical, base: usize, n: usize, pages: Option<&[usize]>) -> bool {
    let Some(pages) = pages else {
        return no_view(physical, base, n * PAGE) && !private::holds(base, n * PAGE);
    };
    let table = page_table();
    pages.iter().enumerate().all(|(i, page)| table.pages.get(page).is_some_and(|slice| physical.shows(base + i * PAGE, slice)))
}

/// Whether `map_alias(to, from, len)` leaves the views as they are.
fn alias_leaves_alone(physical: &Physical, to: usize, from: usize, len: usize) -> bool {
    if from == 0 {
        return no_view(physical, to, len) && !private::holds(to, len);
    }
    (0..len).step_by(PAGE).all(|k| physical.slice_at(from + k).is_some_and(|slice| physical.shows(to + k, &slice)))
}

/// Whether the page-by-page changes of mapping skip pages that show what is
/// asked, and do small groups themselves (`VICTORY_ALIAS_FAST=1`; off:
/// every page is unmapped and mapped again, and a group of three or more
/// goes to the threads that map).
///
/// The title's tiled heaps are set to one page of zeros, and parts of them to
/// the pages that stream in, again and again, a thousand calls and 4,000
/// pages a second, 90 us a page (unmap, split, map, each waiting for the
/// process's address-space lock). A page that shows the page it is to show
/// changes nothing for the title or the GPU side; one that is unmapped and
/// is to be unmapped has nothing to do (and keeps its placeholder, which
/// the next mapping would otherwise split anew).
fn alias_fast() -> bool {
    #[cfg(test)]
    if ALIAS.load(Ordering::Relaxed) == 2 {
        return true;
    }
    live_flag!("VICTORY_ALIAS_FAST")
}

/// Whether a call that would change nothing is answered under [`PHYSICAL`] alone (`VICTORY_MAP_NOOP=1`): no lock of
/// the readers of title memory, no host call, nothing told to the GPU side.
///
/// A call changes nothing when it unmaps where no view of ours is (a title that frees what it never mapped, a tiled
/// heap set to nothing again: three of four pages an alias map is asked for in the dayroom, by the count of host calls
/// against pages), or maps pages that the addresses show already. Done in full each of them took the readers' lock
/// for writing, which waits for every read of title memory in place (up to 25 ms) and turns the others away for as
/// long, and the page by page path unmapped and mapped a page that showed what it was to show (two host calls and what
/// is told of each). The views stay as they were: a view of four pages of which the call asks two as they are stays one
/// view where the full call would have cut it in three; no page, byte or address changes.
fn map_noop() -> bool {
    #[cfg(test)]
    if NOOP.load(Ordering::Relaxed) == 2 {
        return true;
    }
    live_flag!("VICTORY_MAP_NOOP")
}

/// Tests turn it on for a while (2).
#[cfg(test)]
static NOOP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests turn it on for a while (2).
#[cfg(test)]
static ALIAS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    let _timed = calls::Timed::begin(calls::Kind::Scatter, wanted.len());
    let mut ok = true;
    let mut at = 0;
    while at < wanted.len() {
        let _busy = Busy::begin();
        let mut costed = Costed::begin(None);
        let mut ops: Vec<Op> = Vec::new();
        let asked = std::time::Instant::now();
        let mut physical = physical();
        calls::waited_for_views(asked.elapsed());
        if let Some(costed) = &mut costed {
            costed.waited = costed.started.elapsed().as_nanos() as u64;
        }
        {
            let table = page_table();
            let mut touched = std::collections::HashSet::new();
            for &(to, page) in &wanted[at..] {
                if ops.len() == GROUP || !touched.insert(to) {
                    break;
                }
                let slice = table.pages.get(&page).cloned();
                if page != 0 && slice.is_none() {
                    tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                    ok = false;
                }
                at += 1;
                // (`VICTORY_MAP_NOOP`: a page that shows what it is to show, or is unmapped and is to be, is left alone.)
                if noop_ok() && shows_already(&physical, to, if page == 0 { None } else { Some(&slice) }) {
                    calls::skipped(1);
                    continue;
                }
                ops.push(Op::new(to, slice));
            }
        }
        if let Some(costed) = &mut costed {
            costed.pages = Some(ops.len());
        }
        if ops.is_empty() {
            continue;
        }
        if private::any() {
            let ranges: Vec<(usize, usize)> = ops.iter().map(|op| (op.at, PAGE)).collect();
            let sources: Vec<(Slice, usize)> = ops.iter().filter_map(|op| op.slice.clone()).map(|slice| (slice, 1)).collect();
            private::prepare(&mut physical, &ranges, &sources);
        }
        let _changing = changing(fresh_maps() && ops.iter().all(|op| no_view(&physical, op.at, PAGE)), &physical, || {
            ops.iter().map(|op| (op.at, PAGE)).collect()
        });
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Pages changed under the locks at once.
const GROUP: usize = 64;

/// How many threads map a group of pages side by side (`VICTORY_MAP_THREADS`;
/// 1 unless set (`victory_gpu::defaults`; 8 when it is set to something else); 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default. The intro's diner was there in time
/// with it (one run, textures-d3), but in the dorm, where each call takes 0.3
/// ms of something that only one at a time gets (until a step of the mission,
/// after which it takes 0.01), 16 threads map no more pages than one, and the
/// groups hold the mapping lock: 260 ms a frame against 125 (textures-d4, -d2).
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    #[cfg(test)]
    if ONE_THREAD.get() {
        return 1;
    }
    // Diagnostics: 1 and 8 by turns.
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = victory_gpu::switched("VICTORY_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

#[cfg(test)]
thread_local! {
    /// Tests: the calls of this thread are done as with `VICTORY_MAP_THREADS=1`, the executable's default (the tests read the
    /// environment only, and an unset variable is 8 there).
    static ONE_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        // This crate's own tests read the environment only (`victory_gpu::defaults`): they were written for the
        // threads of an unset variable, and the page-by-page path some of them look at is taken only by several.
        let asked = if cfg!(test) { std::env::var("VICTORY_MAP_THREADS") } else { victory_gpu::defaults::var("VICTORY_MAP_THREADS") };
        match asked {
            Ok(v) if v.trim() == "auto" => None,
            v => Some(v.ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Busy {
        Busy(std::time::Instant::now())
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        let all = BUSY.1.fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed) + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (VICTORY_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op { at, slice, had: false, own: false }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted(Call::Unmap, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return false;
            }
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show(self.at, PAGE, slice, self.own)
    }
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, mut ops: Vec<Op>) -> bool {
    let began = std::time::Instant::now();
    // With `VICTORY_REMAP_BATCH`: what is noted and told of the pages is
    // kept to be done once for the group (see `remap_batch`).
    let batch = remap_batch::on();
    let (mut forgotten, mut gone): (Vec<(usize, usize, Slice)>, Vec<usize>) = (Vec::new(), Vec::new());
    for op in &mut ops {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    physical.remember(op.at, &slice);
                    if batch {
                        forgotten.push((op.at, size, slice));
                    } else {
                        shown_mut().forget(op.at, size, &slice);
                    }
                }
                if batch {
                    gone.push(op.at);
                } else {
                    victory_gpu::title_memory_unmapping(op.at, PAGE);
                }
                physical.holes.remove(&op.at);
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                unmap(physical, op.at, PAGE);
            }
            None => {}
        }
        if op.had {
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        if op.slice.is_some() && !op.own {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
    }
    if batch {
        if !forgotten.is_empty() {
            let mut shown = shown_mut();
            for (at, size, slice) in &forgotten {
                shown.forget(*at, *size, slice);
            }
        }
        for (at, len) in remap_batch::runs(gone) {
            victory_gpu::title_memory_unmapping(at, len);
        }
    }
    let before = began.elapsed();
    let done = pool::all(ops);
    let hosted = began.elapsed();
    let mut ok = true;
    if batch {
        let mut mapped: Vec<(usize, Slice)> = Vec::new();
        for (op, done) in done {
            match op.slice {
                Some(slice) if done => {
                    calls::mapped_page(physical.recall(op.at, &slice));
                    mapped.push((op.at, slice));
                }
                None if op.had && done => {
                    physical.holes.insert(op.at, PAGE);
                }
                _ => ok &= done,
            }
        }
        if !mapped.is_empty() {
            {
                // As in `map`: noted before the GPU side is told.
                let mut shown = shown_mut();
                for (at, slice) in &mapped {
                    shown.note(*at, PAGE, slice);
                }
            }
            for (at, len) in remap_batch::runs(mapped.iter().map(|m| m.0).collect()) {
                victory_gpu::title_memory_remapped(at, len);
            }
            let views: Vec<(usize, usize, usize, u64)> =
                mapped.iter().map(|(at, slice)| (*at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64)).collect();
            victory_gpu::title_memory_views(&views);
            for (at, slice) in mapped {
                physical.views.insert(at, (PAGE, slice));
            }
        }
    } else {
        for (op, done) in done {
            match op.slice {
                Some(slice) if done => {
                    calls::mapped_page(physical.recall(op.at, &slice));
                    // As in `map`.
                    shown_mut().note(op.at, PAGE, &slice);
                    victory_gpu::title_memory_remapped(op.at, PAGE);
                    victory_gpu::title_memory_view(op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64);
                    physical.views.insert(op.at, (PAGE, slice));
                }
                None if op.had && done => {
                    physical.holes.insert(op.at, PAGE);
                }
                _ => ok &= done,
            }
        }
    }
    let ns = |d: std::time::Duration| d.as_nanos() as u64;
    calls::phases(ns(before), ns(hosted - before), ns(began.elapsed() - hosted));
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static STARTED: std::sync::Once = std::sync::Once::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        STARTED.call_once(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (VICTORY_MAP_THREADS=1: none)");
        });
        pool
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Waking the others takes longer than a few quick calls (and the host
        // does them one at a time whoever calls: `VICTORY_ALIAS_FAST` takes
        // up to 8 so).
        // (Nor when nobody else maps: a batch queued then would be served by no one and kept.)
        let few = if super::alias_fast() { 8 } else { 3 };
        if ops.len() < few || side_by_side() <= 1 {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        }
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        let pool = pool();
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op { at: op.at, slice: op.slice.clone(), had: op.had, own: op.own };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let own = physical.holes.remove(&base) == Some(len) && lean();
    if !show(base, len, &slice, own) {
        return false;
    }
    shown_as(physical, base, len, slice);
    true
}

/// [`map`] of a run of `len` bytes that may be over several placeholders (`VICTORY_ALIAS_RUNS`): they are cut and joined
/// into the one the view goes over. False, with nothing changed but the placeholders, if the host does not do it.
fn map_joined(physical: &mut Physical, base: usize, len: usize, slice: &Slice) -> bool {
    let pages = len / PAGE;
    // The placeholders the unmapping of single pages left: joined as they are, in one call.
    let holes = (0..pages).all(|k| physical.holes.get(&(base + k * PAGE)) == Some(&PAGE));
    let own = physical.holes.get(&base) == Some(&len) && lean();
    if !show_joined(base, len, slice, own, holes) {
        return false;
    }
    // Placeholders that are not any more: the pages of the view.
    for k in 0..pages {
        physical.holes.remove(&(base + k * PAGE));
    }
    shown_as(physical, base, len, slice.clone());
    true
}

/// What is noted and told of a view just mapped at `base` ([`map`]).
fn shown_as(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    if len == PAGE {
        let back = physical.recall(base, &slice);
        calls::mapped_page(back);
    }
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    calls::timed(calls::Phase::Noted, || shown_mut().note(base, len, &slice));
    // New contents, read-write: the GPU side's copies no longer guard it.
    calls::timed(calls::Phase::Told, || victory_gpu::title_memory_remapped(base, len));
    // What the range shows now, for the GPU side's in-place census.
    calls::timed(calls::Phase::Viewed, || {
        victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64)
    });
    physical.views.insert(base, (len, slice));
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder).
fn split(base: usize, len: usize) {
    later::await_range(base, len);
    // SAFETY: acts only on a placeholder.
    counted(Call::Split, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
}

/// Maps the pages from `slice` over the placeholder `[base, base + len)`: the view's address, null if the host refuses.
fn map_over(base: usize, len: usize, slice: &Slice) -> MEMORY_MAPPED_VIEW_ADDRESS {
    later::await_range(base, len);
    // SAFETY: maps the section over a placeholder; acts only on one.
    counted(Call::Map, || unsafe {
        MapViewOfFile3(
            slice.section.handle,
            GetCurrentProcess(),
            base as *const c_void,
            (slice.index * PAGE) as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    })
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already.
fn show(base: usize, len: usize, slice: &Slice, own: bool) -> bool {
    let mut view = if own { map_over(base, len, slice) } else { MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() } };
    if view.Value as usize != base {
        split(base, len);
        view = map_over(base, len, slice);
    }
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    view_committed(view, base, len, slice)
}

/// Commits the pages of the view just mapped at `base` unless all are ([`lean`]); the view goes back to a placeholder if
/// the host refuses.
fn view_committed(view: MEMORY_MAPPED_VIEW_ADDRESS, base: usize, len: usize, slice: &Slice) -> bool {
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// [`show`] of a run over placeholders that may be many (`VICTORY_ALIAS_RUNS`), the cheapest way first: the placeholder of
/// the run if there is one (`own`), the placeholders of the pages unmapped for it joined if that is what they are (`holes`),
/// the run cut out of the one that holds it, and last the pages at its ends cut out and all of them joined. Each step is a
/// host call that changes only placeholders and fails harmlessly when it does not fit. False if the host does not give
/// the view.
fn show_joined(base: usize, len: usize, slice: &Slice, own: bool, holes: bool) -> bool {
    let none = MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() };
    let mut view = if own { map_over(base, len, slice) } else { none };
    if view.Value as usize != base && holes {
        join_placeholders(base, len);
        view = map_over(base, len, slice);
    }
    if view.Value as usize != base {
        split(base, len);
        view = map_over(base, len, slice);
    }
    if view.Value as usize != base {
        // The run starts or ends inside a larger placeholder, or is several: its first and last pages are cut out of what
        // holds them, and what lies between joined.
        split(base, PAGE);
        split(base + len - PAGE, PAGE);
        join_placeholders(base, len);
        view = map_over(base, len, slice);
    }
    if view.Value as usize != base {
        return false;
    }
    view_committed(view, base, len, slice)
}

/// `VirtualFree(MEM_COALESCE_PLACEHOLDERS)`: the placeholders that make up `[base, base + len)` become one. Counted with
/// the splits.
fn join_placeholders(base: usize, len: usize) {
    later::await_range(base, len);
    // SAFETY: acts only on placeholders, and none that holds a view.
    counted(Call::Split, || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | PLACEHOLDERS_JOINED) });
    calls::run_joined();
}

/// `MEM_COALESCE_PLACEHOLDERS`.
const PLACEHOLDERS_JOINED: u32 = 1;

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    let ask = || !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null();
    if ask() {
        return true;
    }
    let error = std::io::Error::last_os_error();
    // OOM1 (`VICTORY_COMMIT_RESCUE`): the PC has no commit left. A console never says no to this and the title does not
    // look: what we hold that is optional is let go of and the call made again, for a bounded time, before it is refused.
    // (Nothing here waits for a lock of ours: see `victory_gpu::rescue`.)
    if victory_gpu::rescue::is_memory_error(error.raw_os_error()) && victory_gpu::rescue::retry("physical pages", len, true, || ask().then_some(())).is_some() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    unmap_as(physical, base, len, false);
}

/// [`unmap`]; `later`: nothing is mapped after it, so the host's unmapping of the views that lie whole inside the range
/// may be handed to the worker ([`later`]); a view that reaches past the range is unmapped and mapped again as always.
fn unmap_as(physical: &mut Physical, base: usize, len: usize, later: bool) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    for at in views_in(physical, base, end) {
        unmap_view_as(physical, at, base, end, later);
    }
}

/// The views that `[base, end)` takes away: the one holding `base`, then those starting inside (views do not overlap;
/// the GPU's page mappings make one view per page).
fn views_in(physical: &Physical, base: usize, end: usize) -> Vec<usize> {
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    first.into_iter().chain(physical.views.range(base + 1..end).map(|(at, _)| *at)).collect()
}

/// The view at `at` goes back to a placeholder, in the unmapping of `[base, end)`: what stays of it outside is mapped again.
fn unmap_view(physical: &mut Physical, at: usize, base: usize, end: usize) {
    unmap_view_as(physical, at, base, end, false);
}

/// [`unmap_view`]; `later`: the host's unmapping of a view whole inside `[base, end)` is handed to the worker.
fn unmap_view_as(physical: &mut Physical, at: usize, base: usize, end: usize, later: bool) {
    let Some((size, slice)) = physical.views.remove(&at) else {
        return;
    };
    calls::timed(calls::Phase::Noted, || shown_mut().forget(at, size, &slice));
    if size == PAGE {
        physical.remember(at, &slice);
    }
    calls::timed(calls::Phase::Told, || {
        if at < base || at + size > end {
            // Parts of it stay, and are mapped again below.
            victory_gpu::title_memory_splitting(at, size);
        }
        victory_gpu::title_memory_unmapping(at, size);
    });
    // The placeholder is the view's own when the host is done, and nothing looks at it before: every host call that wants
    // the address waits for the worker first ([`later::await_range`]).
    let handed = later && at >= base && at + size <= end && self::later::hand(at, size);
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let gone = if handed {
        1
    } else {
        counted(Call::Unmap, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        })
    };
    if gone != 0 && at >= base && at + size <= end {
        physical.holes.insert(at, size);
    }
    if at < base {
        map(physical, at, base - at, slice.clone());
    }
    if at + size > end {
        let index = slice.index + (end - at) / PAGE;
        map(physical, end, at + size - end, Slice { index, ..slice });
    }
}

/// [`unmap`] for an alias map by runs (`VICTORY_ALIAS_RUNS`): the views that lie whole inside `[base, base + len)` are
/// noted gone under one hold of what the title sees and told to the GPU side once for each run of them one after the
/// other, all before their host calls (as `VICTORY_REMAP_BATCH` does for its groups); a view that reaches past the range
/// is done alone, in its place in the order, as [`unmap`] does it.
fn unmap_runs(physical: &mut Physical, base: usize, len: usize) {
    if len == 0 {
        return;
    }
    let end = base + len;
    let mut inner: Vec<(usize, usize, Slice)> = Vec::new();
    for at in views_in(physical, base, end) {
        let Some(&(size, _)) = physical.views.get(&at) else {
            continue;
        };
        if at >= base && at + size <= end {
            if let Some((size, slice)) = physical.views.remove(&at) {
                inner.push((at, size, slice));
            }
            continue;
        }
        unmapped_together(physical, &mut inner);
        unmap_view(physical, at, base, end);
    }
    unmapped_together(physical, &mut inner);
}

/// `spans` (address and bytes, by address) as runs of spans that follow each other.
fn joined_runs(spans: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in spans {
        if let Some(last) = out.last_mut()
            && last.0 + last.1 == at
        {
            last.1 += bytes;
            continue;
        }
        out.push((at, bytes));
    }
    out
}

/// The views `gone` (taken out of [`Physical::views`] already), unmapped: noted, told by runs, then the host's calls.
fn unmapped_together(physical: &mut Physical, gone: &mut Vec<(usize, usize, Slice)>) {
    if gone.is_empty() {
        return;
    }
    calls::timed(calls::Phase::Noted, || {
        let mut shown = shown_mut();
        for (at, size, slice) in gone.iter() {
            shown.forget(*at, *size, slice);
        }
    });
    for (at, size, slice) in gone.iter() {
        if *size == PAGE {
            physical.remember(*at, slice);
        }
    }
    let spans: Vec<(usize, usize)> = joined_runs(gone.iter().map(|(at, size, _)| (*at, *size)));
    calls::timed(calls::Phase::Told, || {
        for (start, bytes) in spans {
            victory_gpu::title_memory_unmapping(start, bytes);
        }
    });
    for (at, size, _) in gone.drain(..) {
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let done = counted(Call::Unmap, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        if done != 0 {
            physical.holes.insert(at, size);
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::pools().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    let _timed = calls::Timed::begin(calls::Kind::VirtualFree, size.div_ceil(PAGE));
    // (`VICTORY_UNMAP_LATER`: a view the title unmapped a moment ago is a placeholder, as it expects, when this returns;
    // with no size, the whole allocation: every view handed over is waited for.)
    later::await_range(address as usize, if size == 0 { 0 } else { size });
    // Splitting and joining placeholders changes nothing they show.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        victory_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    let freed = unsafe { VirtualFree(address, size, kind) };
    // Pages a heap of the card's stands on cannot be freed (`VICTORY_ZEROCOPY`): what is in place there was let go
    // of by the call above; the lists that hold it run and drop it, and then the call is made again.
    // SAFETY: as above.
    if freed == 0 && victory_gpu::title_memory_unpin_wait(address as usize, size) {
        return unsafe { VirtualFree(address, size, kind) };
    }
    freed
}

pub(crate) fn module() -> HleModule {
    private::register();
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    /// `ALIAS` is one switch for the whole process, and tests run on threads side by side: the tests that
    /// set it hold this for as long as they do, and it is put back to 0 when they are through (or fail).
    static ALIAS_TESTS: Mutex<()> = Mutex::new(());

    struct AliasSet<'a>(#[allow(dead_code)] MutexGuard<'a, ()>);

    impl AliasSet<'_> {
        fn take() -> Self {
            Self(ALIAS_TESTS.lock().unwrap_or_else(|e| e.into_inner()))
        }

        fn set(&self, value: u8) {
            ALIAS.store(value, Ordering::Relaxed);
        }

        /// `VICTORY_REMAP_BATCH`: 2 on, 0 as the environment says.
        fn batch(&self, value: u8) {
            remap_batch::BATCH.store(value, Ordering::Relaxed);
        }

        /// `VICTORY_MAP_NOOP`: 2 on, 0 as the environment says.
        fn noop(&self, value: u8) {
            NOOP.store(value, Ordering::Relaxed);
        }

        /// `VICTORY_ALIAS_SLICE`: the pages of a slice, 0 as the environment says.
        fn slice(&self, pages: usize) {
            SLICE.store(pages, Ordering::Relaxed);
        }

        /// `VICTORY_ALIAS_RUNS`: 2 on, 0 as the environment says.
        fn runs(&self, value: u8) {
            RUNS.store(value, Ordering::Relaxed);
        }

        /// `VICTORY_ALIAS_RUN_PAGES`: the most pages of a view of the runs, 0 as the environment says.
        fn run_pages(&self, pages: usize) {
            RUN_PAGES.store(pages, Ordering::Relaxed);
        }

        /// `VICTORY_MAP_THREADS=1` for the calls of this thread.
        fn one_thread(&self, on: bool) {
            ONE_THREAD.set(on);
        }

        /// `VICTORY_ALIAS_RUNS_MAX`: the most pages of a call that go by runs, 0 as the environment says.
        fn runs_max(&self, pages: usize) {
            RUNS_MAX.store(pages, Ordering::Relaxed);
        }

        /// `VICTORY_UNMAP_LATER`: 2 on, 0 as the environment says, for the calls of this thread alone (a view handed to the
        /// worker is not what the tests that run side by side expect of an unmapping).
        fn later(&self, value: u8) {
            later::force(value);
        }
    }

    impl Drop for AliasSet<'_> {
        fn drop(&mut self) {
            ALIAS.store(0, Ordering::Relaxed);
            remap_batch::BATCH.store(0, Ordering::Relaxed);
            NOOP.store(0, Ordering::Relaxed);
            SLICE.store(0, Ordering::Relaxed);
            RUNS.store(0, Ordering::Relaxed);
            RUN_PAGES.store(0, Ordering::Relaxed);
            RUNS_MAX.store(0, Ordering::Relaxed);
            ONE_THREAD.set(false);
            later::force(0);
        }
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    /// The reservation itself, whatever the switch says: inside the bounds of
    /// 64-bit title memory, at the alignment asked, and watched.
    #[test]
    fn a_watched_reservation_is_inside_the_title_bounds_and_reports_writes() {
        use windows_sys::Win32::System::Memory::GetWriteWatch;

        let size = 3 * MIB + 5;
        for align in [HEADER, 64 << 10, 2 * MIB] {
            let layout = Layout::from_size_align(size, align).expect("layout");
            let base = watched_reservation(layout);
            assert!(!base.is_null(), "align {align:#x}");
            let (lowest, highest) = address_range(0);
            assert!(base as usize >= lowest && (base as usize) + size <= highest, "align {align:#x}: {base:p}");
            assert_eq!(base as usize % align, 0, "align {align:#x}");
            // SAFETY: the byte lies in the reservation made above.
            unsafe { base.cast::<u8>().add(MIB + 3).write(1) };
            let (mut found, mut count, mut granularity) = ([0usize; 8], 8, 0);
            // SAFETY: the output has room for `count` addresses.
            let result = unsafe {
                GetWriteWatch(
                    0,
                    base as *const _,
                    size.next_multiple_of(PAGE),
                    found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            };
            assert_eq!(result, 0, "align {align:#x}");
            let granularity = granularity as usize;
            let written = base as usize + MIB + 3;
            assert!(found[..count].contains(&(written / granularity * granularity)), "align {align:#x}");
            // (FLAKE8: the answer of the release says it was released. Asking the host for the state of the address afterwards
            // is a race with the other threads of the process, which reserve address space too and may be given this one at
            // once: it failed in 9 of 40 runs of the module's tests on 16 threads.)
            // SAFETY: our reservation.
            assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0, "align {align:#x}");
        }
    }

    #[test]
    fn large_default_allocations_honour_write_watch_switch() {
        use windows_sys::Win32::System::Memory::{GetWriteWatch, MEM_FREE};

        let size = MIB + 17;
        let watched = std::env::var_os("VICTORY_WATCH_LARGE_XMEM").is_some_and(|v| v == "1");
        for (field, align) in [(0, 16), (16, 64 << 10), (21, 2 * MIB)] {
            let attributes = field << ALIGNMENT_SHIFT;
            let p = XMemAllocDefault(size, attributes);
            assert!(!p.is_null(), "field {field:#x}");
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: a block from `XMemAllocDefault` carries this header.
            let header = unsafe { p.cast::<u8>().sub(HEADER).cast::<AllocHeader>().read() };
            assert!(header.layout.align() >= HEADER);
            assert_eq!(header.layout.size() - header.layout.align(), size);
            assert_eq!(header.reservation.is_null(), !watched);

            // SAFETY: the first and last bytes of the allocation.
            unsafe {
                p.cast::<u8>().write(0xab);
                p.cast::<u8>().add(size - 1).write(0xcd);
            }
            if !watched {
                XMemFreeDefault(p, attributes);
                continue;
            }

            let base = query(p).host.AllocationBase;
            assert_eq!(header.reservation, base);
            assert!(p as usize - HEADER >= base as usize, "field {field:#x}");
            // Ask over the same 64 KiB boundaries as the GPU's write watch.
            let last = p as usize + size - 1;
            let from = (p as usize) & !(PAGE - 1);
            let to = (last + 1).next_multiple_of(PAGE);
            let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
            // SAFETY: the output has room for `count` addresses.
            let result = unsafe {
                GetWriteWatch(
                    0, from as *const _, to - from, found.as_mut_ptr().cast(), &mut count,
                    &mut granularity,
                )
            };
            assert_eq!(result, 0, "field {field:#x}");
            let granularity = granularity as usize;
            assert!(granularity.is_power_of_two());
            for at in [p as usize, last] {
                assert!(found[..count].contains(&(at / granularity * granularity)), "field {field:#x}");
            }

            XMemFreeDefault(p, attributes);
            assert_eq!(query(base).host.State, MEM_FREE, "field {field:#x}");
        }
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A thread that reads the pages next to one the title unmaps and maps again in place (`title_memory_reading`), while
    /// the host's unmapping of the page is handed to the worker (`VICTORY_UNMAP_LATER`), never faults, and what the
    /// title sees of the page is what its last call left whichever thread did the host's work.
    #[test]
    fn a_read_in_place_never_meets_a_view_handed_to_the_worker() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        for k in 0..3 {
            let at = a.wrapping_byte_add(k * PAGE);
            assert_eq!(XMemMapPhysicalPages(at, 1, &pages[k]), at);
            // SAFETY: mapped read-write.
            unsafe { at.cast::<u8>().write(10 + k as u8) };
        }
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the pages 0 and 2 are never unmapped by the churn.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 10);
                    // SAFETY: as above.
                    assert_eq!(unsafe { ((first + 2 * PAGE) as *const u8).read_volatile() }, 12);
                    reads += 1;
                }
                reads
            })
        };
        later::force(2);
        let middle = a.wrapping_byte_add(PAGE);
        for round in 0..1500u32 {
            assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
            if round % 3 == 0 {
                // Mapped again at once, over what may still be a view.
                assert_eq!(XMemMapPhysicalPages(middle, 1, &pages[1]), middle);
                // SAFETY: mapped read-write.
                unsafe { middle.cast::<u8>().write(11) };
                // SAFETY: as above.
                assert_eq!(unsafe { middle.cast::<u8>().read() }, 11);
            }
        }
        later::force(0);
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        later::await_all();
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        later::await_range(first, 3 * PAGE);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A read in place of one page of a view, which names that page alone (`title_memory_reading_of`), never meets the
    /// gap of a change of ANOTHER page of the same view: the runtime unmaps the whole view and maps what stays again,
    /// so the change has to hold the stripes of the whole view, not of its page. The stripes of the lock are on in
    /// the tests; a read of a page of another view meanwhile is not waited for.
    #[test]
    fn a_read_of_one_page_never_meets_the_gap_of_a_change_of_another_page_of_its_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        let last = (a as usize) + 3 * PAGE;
        // SAFETY: mapped read-write.
        unsafe { (last as *mut u8).write_volatile(7) };
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading_of(last, PAGE);
                    // SAFETY: the page is mapped whenever no change of its view is under way, and none is while
                    // `_reading` is held (a fault would end the process).
                    assert_eq!(unsafe { (last as *const u8).read_volatile() }, 7);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..1500 {
            // Page 0 alone: the view of the four goes and the three that stay come back.
            assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
            assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// What a change takes the stripes of: its pages and the whole of each view it takes away of them.
    #[test]
    fn a_change_holds_what_its_views_cover() {
        let mut physical = Physical::default();
        let pages = allocate(4);
        let slice = page_table().pages.get(&pages[0]).cloned().expect("known page");
        physical.views.insert(10 * PAGE, (4 * PAGE, slice.clone()));
        physical.views.insert(20 * PAGE, (PAGE, slice));
        // One page of the first view: the whole of it. A page of nothing: itself. Two pages that reach the second
        // view and the end of the first: both.
        assert_eq!(with_their_views(&physical, vec![(12 * PAGE, PAGE)]), [(12 * PAGE, PAGE), (10 * PAGE, 4 * PAGE)]);
        assert_eq!(with_their_views(&physical, vec![(30 * PAGE, PAGE)]), [(30 * PAGE, PAGE)]);
        let both = with_their_views(&physical, vec![(13 * PAGE, 8 * PAGE)]);
        assert!(both.contains(&(10 * PAGE, 4 * PAGE)) && both.contains(&(20 * PAGE, PAGE)), "{both:?}");
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY (the block): the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a change of mapping holds: with fresh pages, nothing, so a
    /// reader of title memory in place does not hold it up; with a view that
    /// is there, the lock, which waits for every reader.
    #[test]
    fn a_change_of_fresh_pages_takes_no_lock_and_one_of_a_view_waits_for_readers() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;
        let reading = victory_gpu::title_memory_reading();
        assert!(changing(true, &Physical::default(), Vec::new).is_none(), "fresh pages take no lock");
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let waiting = {
            let done = done.clone();
            std::thread::spawn(move || {
                let _held = changing(false, &Physical::default(), Vec::new);
                done.store(true, Ordering::SeqCst);
            })
        };
        std::thread::sleep(Duration::from_millis(300));
        assert!(!done.load(Ordering::SeqCst), "a change of a view went past a reader");
        drop(reading);
        waiting.join().unwrap();
        assert!(done.load(Ordering::SeqCst));
    }

    /// With `VICTORY_MAP_FRESH`, the pages the title commits one at a time
    /// are what they were: committed, zero, read-write, the same page at a
    /// second address, and a page mapped again holds what it held.
    #[test]
    fn fresh_pages_are_what_a_title_sees_them_as() {
        FRESH.store(2, Ordering::Relaxed);
        let pages = allocate(3);
        let reserve = || {
            XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize
        };
        let (a, b) = (reserve(), reserve());
        assert!(a != 0 && b != 0);
        let ptr = |at: usize| at as *mut c_void;
        // One page, two at once, a scatter, and the GPU's alias of one.
        assert_eq!(XMemMapPhysicalPages(ptr(a), 1, pages.as_ptr()), ptr(a));
        assert_eq!(XMemMapPhysicalPages(ptr(a + PAGE), 2, pages[1..].as_ptr()), ptr(a + PAGE));
        let to = [ptr(b), ptr(b + PAGE)];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 2, pages.as_ptr()), 1);
        assert!(map_alias((b + 2 * PAGE) as u64, a as u64, PAGE as u64));
        for page in 0..3 {
            let info = query((a + page * PAGE) as *const c_void);
            assert_eq!((info.host.State, info.host.Protect), (MEM_COMMIT, PAGE_READWRITE));
        }
        // SAFETY: mapped read-write; zero until written.
        unsafe {
            assert!((0..PAGE).step_by(4096).all(|k| ((a + k) as *const u8).read() == 0));
            (a as *mut u8).write(42);
            assert_eq!(((b + 2 * PAGE) as *const u8).read(), 42);
            assert_eq!((b as *const u8).read(), 42);
        }
        // Unmapped and mapped there again: fresh, and what it held.
        assert_eq!(XMemMapPhysicalPages(ptr(a), 1, std::ptr::null()), ptr(a));
        assert_eq!(query(a as *const c_void).host.State, MEM_RESERVE);
        assert_eq!(XMemMapPhysicalPages(ptr(a), 1, pages.as_ptr()), ptr(a));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { (a as *const u8).read() }, 42);
        FRESH.store(0, Ordering::Relaxed);
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(ptr(at), 4, std::ptr::null()), ptr(at));
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn a_range_is_fresh_when_no_view_touches_it() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let base = a as usize;
        // Pages 2 and 3 of 8 are a view of two pages.
        assert_eq!(XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 2, pages.as_ptr()), (base + 2 * PAGE) as *mut c_void);
        let views = physical();
        let fresh = |page: usize, n: usize| no_view(&views, base + page * PAGE, n * PAGE);
        assert!(fresh(0, 2), "before it");
        assert!(!fresh(1, 2), "reaching into its start");
        assert!(!fresh(2, 1) && !fresh(3, 1), "inside it");
        assert!(!fresh(0, 8), "around it");
        assert!(!fresh(3, 2), "reaching out of its end");
        assert!(fresh(4, 4), "after it");
        assert!(fresh(3, 0), "no bytes");
        drop(views);
        assert_eq!(XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 2, std::ptr::null()), (base + 2 * PAGE) as *mut c_void);
        assert!(no_view(&physical(), base, 8 * PAGE));
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn the_calls_line_says_what_a_call_cost() {
        let line = calls::describe(4, 8, 2_000_000, 1_500_000);
        assert!(line.contains("map pages 4 calls, 8 pages, 2 ms (500 us a call, longest 1.5 ms)"), "{line}");
        assert!(!line.contains("unmap pages"), "{line}");
    }

    /// `VICTORY_ALIAS_FAST`: a page that shows what it is to show is left
    /// alone (the two-page view it is in stays one view), an unmapped one
    /// that is to be unmapped keeps its hole, and the rest is what it was.
    #[test]
    fn pages_that_show_what_is_asked_are_left_alone() {
        let alias = AliasSet::take();
        alias.set(2);
        let pages = allocate(3);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (a, b) = (reserve(), reserve());
        let ptr = |at: usize| at as *mut c_void;
        // `a` shows pages 0 and 1 as one view; `b` shows page 0 again.
        assert_eq!(XMemMapPhysicalPages(ptr(a), 2, pages.as_ptr()), ptr(a));
        assert_eq!(XMemMapPhysicalPages(ptr(b), 1, pages.as_ptr()), ptr(b));
        // SAFETY: mapped read-write.
        unsafe { (a as *mut u8).write(7) };
        let view_len = |at: usize| physical().views.get(&at).map(|v| v.0);
        // Asked to show at `a` what `b` shows (page 0): it does; the view stays whole.
        assert!(map_aliases(&[(a as u64, b as u64, PAGE as u64)]));
        assert_eq!(view_len(a), Some(2 * PAGE));
        // Page 1 at `a + PAGE` is not what `b` shows: mapped anew, alone.
        assert!(map_aliases(&[((a + PAGE) as u64, b as u64, PAGE as u64)]));
        assert_eq!(view_len(a), Some(PAGE));
        assert_eq!(view_len(a + PAGE), Some(PAGE));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { ((a + PAGE) as *const u8).read() }, 7);
        // An unmapped page asked to be unmapped keeps the hole it had.
        assert_eq!(XMemMapPhysicalPages(ptr(b), 1, std::ptr::null()), ptr(b));
        assert!(physical().holes.contains_key(&b));
        assert!(map_aliases(&[(b as u64, 0, PAGE as u64)]));
        assert!(physical().holes.contains_key(&b), "left alone");
        // A mapped one asked to be unmapped is unmapped.
        assert!(map_aliases(&[(a as u64, 0, PAGE as u64)]));
        assert_eq!(query(a as *const c_void).host.State, MEM_RESERVE);
        alias.set(0);
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(ptr(at), 8, std::ptr::null()), ptr(at));
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A tiled heap set to one page at 150 addresses (more than a group of
    /// 64 and a group of 8) shows the same bytes at all of them, takes
    /// others, and is unmapped again, with or without the fast path.
    #[test]
    fn one_page_at_many_addresses_and_back() {
        const N: usize = 150;
        let alias = AliasSet::take();
        for (fast, batch) in [(0, 0), (2, 0), (0, 2), (2, 2)] {
            alias.set(fast);
            alias.batch(batch);
            let pages = allocate(3);
            let heap = XMemVirtualAlloc(std::ptr::null_mut(), N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
            let pool = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
            assert!(heap != 0 && pool != 0);
            assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, 3, pages.as_ptr()), pool as *mut c_void);
            for k in 0..3 {
                // SAFETY: mapped read-write.
                unsafe { ((pool + k * PAGE) as *mut u8).write(10 + k as u8) };
            }
            let each = |k: usize| ((heap + k * PAGE) as u64, pool as u64, PAGE as u64);
            let all: Vec<(u64, u64, u64)> = (0..N).map(each).collect();
            assert!(map_aliases(&all));
            // The same call again changes nothing anyone sees.
            assert!(map_aliases(&all));
            for k in (0..N).step_by(7) {
                // SAFETY: mapped read-write.
                assert_eq!(unsafe { ((heap + k * PAGE) as *const u8).read() }, 10, "page {k}");
            }
            // Some of them to the pool's other pages, a run of them unmapped.
            let mixed = [
                ((heap + 3 * PAGE) as u64, (pool + PAGE) as u64, PAGE as u64),
                ((heap + 4 * PAGE) as u64, (pool + 2 * PAGE) as u64, PAGE as u64),
                ((heap + 5 * PAGE) as u64, 0, 20 * PAGE as u64),
            ];
            assert!(map_aliases(&mixed));
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(((heap + 3 * PAGE) as *const u8).read(), 11);
                assert_eq!(((heap + 4 * PAGE) as *const u8).read(), 12);
                assert_eq!(((heap + 2 * PAGE) as *const u8).read(), 10);
                // Writes show through every address of a page.
                ((heap + 30 * PAGE) as *mut u8).write(99);
                assert_eq!(((heap + 100 * PAGE) as *const u8).read(), 99);
                assert_eq!((pool as *const u8).read(), 99);
            }
            for k in [5, 12, 24] {
                let info = query((heap + k * PAGE) as *const c_void);
                assert_eq!(info.host.State, MEM_RESERVE, "page {k} unmapped");
            }
            assert_eq!(query((heap + 25 * PAGE) as *const c_void).host.State, MEM_COMMIT);
            let unmap_all = [(heap as u64, 0, (N * PAGE) as u64)];
            assert!(map_aliases(&unmap_all));
            assert_eq!(query(heap as *const c_void).host.State, MEM_RESERVE);
            assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, 3, std::ptr::null()), pool as *mut c_void);
            assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        }
    }

    /// What a heap shows after a call that changes it every way at once
    /// (a part of a larger view, a single view, a run of one page at many
    /// addresses, an unmapped range, a page of a view unmapped): the state
    /// of each page, the bytes, and the views, with the changes told by
    /// runs (`VICTORY_REMAP_BATCH`) or page by page, and with the skipping
    /// of pages that show what is asked or without.
    fn a_heap_after_a_mixed_call(fast: u8, batch: u8) -> (Vec<(u32, i32)>, Vec<(usize, usize)>, Vec<usize>) {
        const HEAP: usize = 40;
        let alias = AliasSet::take();
        alias.set(fast);
        alias.batch(batch);
        let pages = allocate(6);
        let ptr = |at: usize| at as *mut c_void;
        let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (pool, heap) = (reserve(6), reserve(HEAP));
        assert!(pool != 0 && heap != 0);
        assert_eq!(XMemMapPhysicalPages(ptr(pool), 6, pages.as_ptr()), ptr(pool));
        for k in 0..6 {
            // SAFETY: mapped read-write.
            unsafe { ((pool + k * PAGE) as *mut u8).write(20 + k as u8) };
        }
        // A view of four pages at the start, a single page at 10, one page twice (2 and 12).
        assert_eq!(XMemMapPhysicalPages(ptr(heap), 4, pages.as_ptr()), ptr(heap));
        assert_eq!(XMemMapPhysicalPages(ptr(heap + 10 * PAGE), 1, pages[5..].as_ptr()), ptr(heap + 10 * PAGE));
        let at = |k: usize| (heap + k * PAGE) as u64;
        let from = |k: usize| (pool + k * PAGE) as u64;
        let mut ranges = vec![
            // Pages 2, 3 and 4 of the pool over pages 1 to 3 of the 4-page view.
            (at(1), from(2), 3 * PAGE as u64),
            // A single page replaced.
            (at(10), from(0), PAGE as u64),
            // A page of the 4-page view that is not touched by the first range: unmapped.
            (at(0), 0, PAGE as u64),
        ];
        // One page of the pool at ten addresses one after the other, as a tiled heap set to zeros.
        ranges.extend((12..22).map(|k| (at(k), from(1), PAGE as u64)));
        // Some of those again as they are (what the skipping leaves alone), a range already unmapped, a part of a run unmapped.
        ranges.extend((12..15).map(|k| (at(k), from(1), PAGE as u64)));
        ranges.push((at(30), 0, 5 * PAGE as u64));
        ranges.push((at(16), 0, 2 * PAGE as u64));
        assert!(map_aliases(&ranges));
        // The same call again changes nothing anyone sees.
        assert!(map_aliases(&ranges));
        let state: Vec<(u32, i32)> = (0..HEAP)
            .map(|k| {
                let info = query((heap + k * PAGE) as *const c_void);
                // SAFETY: read only where committed (mapped).
                let byte = if info.host.State == MEM_COMMIT { i32::from(unsafe { ((heap + k * PAGE) as *const u8).read() }) } else { -1 };
                (info.host.State, byte)
            })
            .collect();
        let physical = physical();
        let views: Vec<(usize, usize)> = physical.views.range(heap..heap + HEAP * PAGE).map(|(at, v)| (at - heap, v.0)).collect();
        let held: Vec<usize> = (0..HEAP).filter(|k| physical.holes.contains_key(&(heap + k * PAGE))).collect();
        drop(physical);
        for at in [heap, pool] {
            assert_eq!(XMemMapPhysicalPages(ptr(at), if at == heap { HEAP } else { 6 }, std::ptr::null()), ptr(at));
        }
        assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
        // (The holes the unmapping left are the same either way, unless pages were left alone.)
        (state, views, if fast == 0 { held } else { Vec::new() })
    }

    #[test]
    fn a_change_told_by_runs_leaves_the_heap_as_one_told_page_by_page() {
        let (state, views, _) = a_heap_after_a_mixed_call(0, 0);
        // What the call is to leave.
        let shows = |k: usize| state[k];
        assert_eq!(shows(0).0, MEM_RESERVE, "unmapped");
        assert_eq!(shows(1), (MEM_COMMIT, 22), "page 2 of the pool");
        assert_eq!(shows(3), (MEM_COMMIT, 24));
        assert_eq!(shows(10), (MEM_COMMIT, 20));
        assert_eq!(shows(12), (MEM_COMMIT, 21));
        assert_eq!(shows(21), (MEM_COMMIT, 21));
        assert_eq!(shows(16).0, MEM_RESERVE);
        assert_eq!(shows(17).0, MEM_RESERVE);
        assert_eq!(shows(18), (MEM_COMMIT, 21));
        assert!(views.iter().all(|v| v.1 == PAGE), "{views:?}");
        for (fast, batch) in [(2, 0), (0, 2), (2, 2)] {
            let (state_b, views_b, _) = a_heap_after_a_mixed_call(fast, batch);
            assert_eq!((&state_b, &views_b), (&state, &views), "fast {fast}, batch {batch}");
        }
        // With the holes: the same set with the batch as without it.
        assert_eq!(a_heap_after_a_mixed_call(0, 2).2, a_heap_after_a_mixed_call(0, 0).2);
    }

    /// `VICTORY_MAP_NOOP`: calls that change nothing (pages shown as they are, unmapping where nothing is mapped)
    /// leave the views as they were and wait for no reader of title memory in place; one that changes something still
    /// waits for the readers.
    ///
    /// Runs ALONE IN ITS OWN PROCESS ([`alone`]). It holds a reader of the whole of title memory while calls of its own
    /// threads take [`PHYSICAL`], and the reader lock and [`PHYSICAL`] are process-wide: any other test of the suite that
    /// makes a change of mapping at that time holds [`PHYSICAL`] and waits for this reader, so the calls of this test wait
    /// on [`PHYSICAL`] for a reader that is not dropped until they are through (a 20 s timeout: the flake, and, when the
    /// test thread itself asked for [`PHYSICAL`] while holding the reader, a deadlock with no timeout: the 20 minute hang).
    /// Test isolation only: the product's readers (victory-gpu, which cannot call these functions) are short reads in place and
    /// the title's thread that calls these does not hold a reader.
    #[test]
    fn calls_that_change_nothing_wait_for_no_reader_and_leave_the_views() {
        alone("calls_that_change_nothing_wait_for_no_reader_and_leave_the_views", calls_that_change_nothing_body);
    }

    /// Runs `body` (the test `name` of this module) alone in a process of its own: the test program is started again with
    /// this one test selected, so no other test shares its process-wide state (the reader lock of title memory, [`PHYSICAL`],
    /// the counters), and it is killed if it does not end in two minutes (a test that can block forever).
    fn alone(name: &str, body: fn()) {
        use std::io::Read;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};
        const KEY: &str = "VICTORY_TEST_ALONE";
        if std::env::var_os(KEY).is_some_and(|v| v == name) {
            return body();
        }
        let path = module_path!().split_once("::").map_or(module_path!(), |(_, rest)| rest);
        let mut child = Command::new(std::env::current_exe().expect("the test program's path"))
            .args([format!("{path}::{name}").as_str(), "--exact", "--test-threads=1", "--nocapture"])
            .env(KEY, name)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the test program starts again");
        fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> std::thread::JoinHandle<String> {
            std::thread::spawn(move || {
                let mut bytes = Vec::new();
                if let Some(mut pipe) = pipe {
                    let _ = pipe.read_to_end(&mut bytes);
                }
                String::from_utf8_lossy(&bytes).into_owned()
            })
        }
        let (out, err) = (drain(child.stdout.take()), drain(child.stderr.take()));
        let limit = Instant::now() + Duration::from_secs(120);
        let status = loop {
            match child.try_wait().expect("the test program is waited for") {
                Some(status) => break Some(status),
                None if Instant::now() > limit => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        };
        let (out, err) = (out.join().unwrap_or_default(), err.join().unwrap_or_default());
        let passed = status.is_some_and(|s| s.success()) && out.contains("1 passed");
        let how = if status.is_none() { String::from("killed after 120 s") } else { format!("{status:?}") };
        assert!(passed, "{name} alone: {how}\n{out}\n{err}");
    }

    fn calls_that_change_nothing_body() {
        use std::sync::mpsc;
        use std::time::Duration;
        let set = AliasSet::take();
        set.noop(2);
        let pages = allocate(4);
        for k in 0..4 {
            assert!(write_physical(&pages[k..=k], 0, &[50 + k as u8]));
        }
        let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (a, b) = (reserve(8), reserve(4));
        let ptr = |at: usize| at as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(ptr(a), 4, pages.as_ptr()), ptr(a));
        assert_eq!(XMemMapPhysicalPages(ptr(b), 4, pages.as_ptr()), ptr(b));
        let view_len = |at: usize| physical().views.get(&at).map(|v| v.0);
        assert_eq!((view_len(a), view_len(b)), (Some(4 * PAGE), Some(4 * PAGE)));
        let skipped = calls::skipped_so_far();
        // A reader of everything: a change that does something waits for it, the ones that do nothing do not.
        let reading = victory_gpu::title_memory_reading();
        let (sent, got) = mpsc::channel();
        let numbers = pages.clone();
        let nothing = std::thread::spawn(move || {
            let ptr = |at: usize| at as *mut c_void;
            // Pages 1 and 2 of the view of four, as they are.
            assert_eq!(XMemMapPhysicalPages(ptr(a + PAGE), 2, numbers[1..].as_ptr()), ptr(a + PAGE));
            // Unmapping where nothing is mapped.
            assert_eq!(XMemMapPhysicalPages(ptr(a + 4 * PAGE), 4, std::ptr::null()), ptr(a + 4 * PAGE));
            // What `a` shows, at `b`, which shows it; unmapped where nothing is.
            assert!(map_alias(b as u64, a as u64, 4 * PAGE as u64));
            assert!(map_alias((a + 4 * PAGE) as u64, 0, 4 * PAGE as u64));
            assert!(map_aliases(&[(b as u64, a as u64, 4 * PAGE as u64), ((a + 5 * PAGE) as u64, 0, PAGE as u64)]));
            // Scattered: pages as they are, and a page unmapped that is not mapped.
            let at = [ptr(a), ptr(a + 3 * PAGE), ptr(a + 7 * PAGE)];
            let which = [numbers[0], numbers[3], 0];
            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 3, which.as_ptr()), 1);
            sent.send(()).unwrap();
        });
        assert!(got.recv_timeout(Duration::from_secs(20)).is_ok(), "a change that does nothing waited for a reader");
        nothing.join().unwrap();
        let counted = calls::skipped_so_far() - skipped;
        assert!(counted >= 5, "counted: {counted}");
        // Nothing moved: the views are as they were (a full call would have cut the first into three).
        assert_eq!((view_len(a), view_len(b)), (Some(4 * PAGE), Some(4 * PAGE)));
        assert_eq!(query(ptr(a + 4 * PAGE) as *const c_void).host.State, MEM_RESERVE);
        // One that does something, here page 1 shown at `b` where page 0 is, waits for the reader.
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let changing = {
            let done = done.clone();
            std::thread::spawn(move || {
                assert!(map_alias(b as u64, (a + PAGE) as u64, PAGE as u64));
                done.store(true, Ordering::SeqCst);
            })
        };
        std::thread::sleep(Duration::from_millis(250));
        assert!(!done.load(Ordering::SeqCst), "a change went past a reader");
        drop(reading);
        changing.join().unwrap();
        assert!(done.load(Ordering::SeqCst));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { (b as *const u8).read() }, 51);
        set.noop(0);
        for (at, n) in [(a, 8), (b, 4)] {
            assert_eq!(XMemMapPhysicalPages(ptr(at), n, std::ptr::null()), ptr(at));
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// WATCH2 x MAP1: with `VICTORY_MAP_NOOP` on, an unmapping where no view of ours is, because a run is private memory
    /// there, is a real unmapping at each of the four entry points: the run is put back to views, the page is unmapped and
    /// the rest of the run keeps its bytes. (The no-op rule would take "no view here" for "nothing mapped here".)
    #[test]
    fn an_unmapping_over_a_private_run_is_not_answered_as_nothing() {
        let set = AliasSet::take();
        set.noop(2);
        let ptr = |at: usize| at as *mut c_void;
        for entry in 0..4 {
            let pages = allocate(6);
            let heap = XMemVirtualAlloc(std::ptr::null_mut(), 6 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
            assert_ne!(heap, 0);
            assert_eq!(XMemMapPhysicalPages(ptr(heap), 6, pages.as_ptr()), ptr(heap));
            for p in 0..6 {
                // SAFETY: mapped read-write.
                unsafe { ((heap + p * PAGE + 7) as *mut u8).write_volatile(60 + p as u8) };
            }
            assert!(private::make_now(heap, 6), "entry {entry}: no run could be made");
            assert!(private::is_private(heap + 2 * PAGE));
            let page = heap + 2 * PAGE;
            match entry {
                0 => assert_eq!(XMemMapPhysicalPages(ptr(page), 1, std::ptr::null()), ptr(page)),
                1 => assert!(map_alias(page as u64, 0, PAGE as u64)),
                2 => assert!(map_aliases(&[(page as u64, 0, PAGE as u64)])),
                _ => assert_eq!(XMemMapPhysicalPagesScatter([ptr(page)].as_ptr(), 1, [0usize].as_ptr()), 1),
            }
            assert!(!private::is_private(heap), "entry {entry}: the unmapping was answered as nothing and the run stands");
            assert_eq!(query(ptr(page) as *const c_void).host.State, MEM_RESERVE, "entry {entry}: the page is still mapped");
            for p in [0, 1, 3, 4, 5] {
                // SAFETY: mapped read-write.
                assert_eq!(unsafe { ((heap + p * PAGE + 7) as *const u8).read_volatile() }, 60 + p as u8, "entry {entry} page {p}");
            }
            set.noop(0);
            assert_eq!(XMemMapPhysicalPages(ptr(heap), 6, std::ptr::null()), ptr(heap));
            assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
            set.noop(2);
        }
        set.noop(0);
    }

    /// A small deterministic generator.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    const WORLD_POOL: usize = 6;
    const WORLD_HEAP: usize = 24;

    /// Six physical pages (the first byte of page `k` is `40 + k`) shown in a pool, a heap of 24 pages, and what each of
    /// its addresses shows by our own reckoning, as the title's calls and the GPU's page mappings change it.
    struct World {
        pages: Vec<usize>,
        first: usize,
        pool: usize,
        heap: usize,
        shows: Vec<Option<usize>>,
        /// Addresses no call has touched: still part of the one placeholder the title reserved. A run of several pages is
        /// mapped only over those (as the title does: a view over placeholders of single pages, left by earlier
        /// unmapping, is one the host refuses and the title never asks for).
        virgin: Vec<bool>,
        /// How many times longer the ranges of the alias maps are than the pool of six pages allows.
        wide: usize,
    }

    impl World {
        fn new() -> World {
            World::sized(WORLD_POOL, WORLD_HEAP, 1)
        }

        /// A world of `pool` pages and a heap of `heap` pages, whose alias maps are up to `wide` times as long.
        fn sized(pool_pages: usize, heap_pages: usize, wide: usize) -> World {
            let pages = allocate(pool_pages);
            for k in 0..pool_pages {
                assert!(write_physical(&pages[k..=k], 0, &[40 + k as u8]));
            }
            let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
            let (pool, heap) = (reserve(pool_pages), reserve(heap_pages));
            assert!(pool != 0 && heap != 0);
            assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, pool_pages, pages.as_ptr()), pool as *mut c_void);
            let first = page_table().pages.get(&pages[0]).expect("known page").index;
            World { pages, first, pool, heap, shows: vec![None; heap_pages], virgin: vec![true; heap_pages], wide }
        }

        /// One call, chosen by `rng`, and what it does to `shows`.
        fn step(&mut self, rng: &mut Rng) {
            let (heap, pool) = (self.heap, self.pool);
            let ptr = |at: usize| at as *mut c_void;
            let at = move |k: usize| heap + k * PAGE;
            match rng.below(7) {
                // The title maps a few pages at addresses one after the other: a run of the pool, or any.
                0 | 1 => {
                    let mut n = 1 + rng.below(4);
                    let a = rng.below(self.shows.len() - n + 1);
                    if !self.virgin[a..a + n].iter().all(|&v| v) {
                        n = 1;
                    }
                    let sel: Vec<usize> = if rng.below(2) == 0 {
                        let s = rng.below(self.pages.len() - n + 1);
                        (s..s + n).collect()
                    } else {
                        (0..n).map(|_| rng.below(self.pages.len())).collect()
                    };
                    let numbers: Vec<usize> = sel.iter().map(|&k| self.pages[k]).collect();
                    assert_eq!(XMemMapPhysicalPages(ptr(at(a)), n, numbers.as_ptr()), ptr(at(a)));
                    for (i, &k) in sel.iter().enumerate() {
                        self.shows[a + i] = Some(k);
                    }
                    self.virgin[a..a + n].fill(false);
                }
                // Unmaps some.
                2 => {
                    let n = 1 + rng.below(5);
                    let a = rng.below(self.shows.len() - n + 1);
                    assert_eq!(XMemMapPhysicalPages(ptr(at(a)), n, std::ptr::null()), ptr(at(a)));
                    self.shows[a..a + n].fill(None);
                    self.virgin[a..a + n].fill(false);
                }
                // A scatter: a page at each of a few addresses, 0 to unmap.
                3 => {
                    let n = 1 + rng.below(6);
                    let mut spots: Vec<usize> = Vec::new();
                    while spots.len() < n {
                        let k = rng.below(self.shows.len());
                        if !spots.contains(&k) {
                            spots.push(k);
                        }
                    }
                    let which: Vec<Option<usize>> = (0..n).map(|_| (rng.below(3) != 0).then(|| rng.below(self.pages.len()))).collect();
                    let addresses: Vec<*mut c_void> = spots.iter().map(|&k| ptr(at(k))).collect();
                    let numbers: Vec<usize> = which.iter().map(|w| w.map_or(0, |k| self.pages[k])).collect();
                    assert_eq!(XMemMapPhysicalPagesScatter(addresses.as_ptr(), n, numbers.as_ptr()), 1);
                    for (&k, w) in spots.iter().zip(&which) {
                        self.shows[k] = *w;
                        self.virgin[k] = false;
                    }
                }
                // The GPU's page mappings: what a run of the pool shows, at a run of the heap, or nothing.
                4 | 5 => {
                    let mut ranges: Vec<(u64, u64, u64)> = Vec::new();
                    for _ in 0..1 + rng.below(4) {
                        let m = 1 + rng.below(5 * self.wide);
                        let a = rng.below(self.shows.len() - m + 1);
                        if rng.below(4) == 0 {
                            ranges.push((at(a) as u64, 0, (m * PAGE) as u64));
                            self.shows[a..a + m].fill(None);
                            self.virgin[a..a + m].fill(false);
                        } else {
                            let k = rng.below(self.pages.len() - m + 1);
                            ranges.push((at(a) as u64, (pool + k * PAGE) as u64, (m * PAGE) as u64));
                            for i in 0..m {
                                self.shows[a + i] = Some(k + i);
                            }
                            self.virgin[a..a + m].fill(false);
                        }
                    }
                    assert!(map_aliases(&ranges), "{ranges:x?}");
                }
                // One range alone.
                _ => {
                    let m = 1 + rng.below(4 * self.wide);
                    let a = rng.below(self.shows.len() - m + 1);
                    let k = rng.below(self.pages.len() - m + 1);
                    assert!(map_alias(at(a) as u64, (pool + k * PAGE) as u64, (m * PAGE) as u64));
                    for i in 0..m {
                        self.shows[a + i] = Some(k + i);
                    }
                    self.virgin[a..a + m].fill(false);
                }
            }
        }

        /// What the host, our views and what the title sees say, against `shows`.
        fn check(&self, what: &str) {
            for k in 0..self.shows.len() {
                let at = self.heap + k * PAGE;
                let info = query(at as *const c_void);
                match self.shows[k] {
                    Some(p) => {
                        assert_eq!(info.host.State, MEM_COMMIT, "{what}: page {k} lost");
                        // SAFETY: mapped read-write.
                        let byte = unsafe { (at as *const u8).read() };
                        assert_eq!(byte, 40 + p as u8, "{what}: page {k} shows another page than page {p}");
                    }
                    None => {
                        // (`VICTORY_UNMAP_LATER`: the host's unmapping may be handed to the worker: the address is a
                        // placeholder once it is done, and every call that wants it waits for that.)
                        later::await_range(at, PAGE);
                        assert_eq!(query(at as *const c_void).host.State, MEM_RESERVE, "{what}: page {k} is mapped and should not be");
                    }
                }
            }
            let physical = physical();
            let mut end = self.heap;
            for (&at, (size, slice)) in physical.views.range(self.heap..self.heap + self.shows.len() * PAGE) {
                assert!(at >= end, "{what}: views overlap at {at:#x}");
                assert!(size % PAGE == 0 && at + size <= self.heap + self.shows.len() * PAGE, "{what}: a view out of its heap");
                for j in 0..size / PAGE {
                    let k = (at - self.heap) / PAGE + j;
                    assert_eq!(self.shows[k], Some(slice.index + j - self.first), "{what}: the view at page {k} shows another page");
                }
                end = at + size;
            }
            for k in 0..self.shows.len() {
                assert_eq!(physical.covers(self.heap + k * PAGE), self.shows[k].is_some(), "{what}: page {k} and the views");
            }
            drop(physical);
            for p in 0..self.pages.len() {
                let mut want: Vec<(usize, usize)> = vec![(self.pool + p * PAGE, PAGE)];
                want.extend((0..self.shows.len()).filter(|&k| self.shows[k] == Some(p)).map(|k| (self.heap + k * PAGE, PAGE)));
                want.sort_unstable();
                assert_eq!(pages_shown(&self.pages[p..=p], 0, PAGE), want, "{what}: where page {p} is seen");
            }
        }

        fn end(self) {
            for (at, n) in [(self.heap, self.shows.len()), (self.pool, self.pages.len())] {
                assert_eq!(XMemMapPhysicalPages(at as *mut c_void, n, std::ptr::null()), at as *mut c_void);
            }
            assert_eq!(XMemFreePhysicalPages(self.pages.len(), self.pages.as_ptr()), 1);
        }
    }

    /// Random sequences of the title's calls and the GPU's page mappings leave every address showing the page the
    /// last call that touched it asked for, and no view overlapping another or showing another page than the address
    /// is told to be: with the skipping of calls that change nothing, of pages that show what is asked and the calls
    /// told by runs and the alias maps by runs, in every combination.
    #[test]
    fn random_calls_never_lose_or_overlap_a_mapping() {
        let set = AliasSet::take();
        for bits in 0..64u8 {
            set.noop(if bits & 1 != 0 { 2 } else { 0 });
            set.set(if bits & 2 != 0 { 2 } else { 0 });
            set.batch(if bits & 4 != 0 { 2 } else { 0 });
            set.slice(if bits & 8 != 0 { 2 } else { 0 });
            set.runs(if bits & 16 != 0 { 2 } else { 0 });
            set.later(if bits & 32 != 0 { 2 } else { 0 });
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ u64::from(bits + 1));
            let mut world = World::new();
            for step in 0..250 {
                world.step(&mut rng);
                world.check(&format!("config {bits}, step {step}"));
            }
            world.end();
            later::await_all();
        }
    }

    /// The same from four threads at once, each with a heap of its own and the pages of its own, with all the switches
    /// off and all on: the locks of the runtime (the views, what the title sees, the readers of title memory) meet.
    #[test]
    fn calls_from_many_threads_never_lose_or_overlap_a_mapping() {
        let set = AliasSet::take();
        for bits in [0u8, 7, 8, 15, 16, 17, 31, 32, 33, 63] {
            set.noop(if bits & 1 != 0 { 2 } else { 0 });
            set.set(if bits & 2 != 0 { 2 } else { 0 });
            set.batch(if bits & 4 != 0 { 2 } else { 0 });
            set.slice(if bits & 8 != 0 { 2 } else { 0 });
            set.runs(if bits & 16 != 0 { 2 } else { 0 });
            std::thread::scope(|scope| {
                for t in 0..4u64 {
                    scope.spawn(move || {
                        later::force(if bits & 32 != 0 { 2 } else { 0 });
                        let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ ((t + 1) * 0x1234_5678_9ABC_DEF1) ^ u64::from(bits));
                        let mut world = World::new();
                        for step in 0..150 {
                            world.step(&mut rng);
                            world.check(&format!("thread {t}, config {bits}, step {step}"));
                        }
                        world.end();
                    });
                }
            });
        }
    }

    /// `VICTORY_ALIAS_SLICE`: a range goes in slices of the asked size, only the pages that change are unmapped and
    /// mapped, the others (a page that shows what it is to show, one unmapped that is to be unmapped) keep their
    /// views, and the result is what the call whole would have left.
    #[test]
    fn an_alias_map_in_slices_changes_only_what_differs() {
        let set = AliasSet::take();
        set.slice(2);
        let mut world = World::new();
        let (heap, pool) = (world.heap, world.pool);
        let at = move |k: usize| heap + k * PAGE;
        let before = SLICES.get();
        // Six pages of the pool at six pages of the heap: three slices.
        assert!(map_alias(at(4) as u64, pool as u64, (6 * PAGE) as u64));
        assert_eq!(SLICES.get() - before, 3);
        for i in 0..6 {
            world.shows[4 + i] = Some(i);
        }
        world.virgin[4..10].fill(false);
        world.check("six pages in three slices");
        // The same call again: every page shows what it is to show, so no host call is made and no view is touched.
        let views: Vec<(usize, usize)> = physical().views.range(heap..heap + WORLD_HEAP * PAGE).map(|(a, v)| (*a, v.0)).collect();
        let (unmaps, maps) = (host_calls(Call::Unmap), host_calls(Call::Map));
        assert!(map_alias(at(4) as u64, pool as u64, (6 * PAGE) as u64));
        assert_eq!(physical().views.range(heap..heap + WORLD_HEAP * PAGE).map(|(a, v)| (*a, v.0)).collect::<Vec<_>>(), views);
        assert_eq!((host_calls(Call::Unmap), host_calls(Call::Map)), (unmaps, maps));
        world.check("the same call again");
        // One page of them to another page: the one that changes, and nothing more.
        let (unmaps, maps) = (host_calls(Call::Unmap), host_calls(Call::Map));
        assert!(map_alias(at(6) as u64, (pool + 5 * PAGE) as u64, PAGE as u64));
        world.shows[6] = Some(5);
        assert_eq!((host_calls(Call::Unmap) - unmaps, host_calls(Call::Map) - maps), (1, 1));
        world.check("one page changed");
        // A range whose first and last pages differ and the pages between them show what they are to show.
        assert!(map_alias(at(4) as u64, pool as u64, (6 * PAGE) as u64));
        world.shows[6] = Some(2);
        world.check("one page back");
        // Unmapping: the pages that are mapped go, the one that never was is left as it is.
        assert!(map_alias(at(2) as u64, 0, (6 * PAGE) as u64));
        world.shows[2..8].fill(None);
        world.check("unmapped");
        world.end();
    }

    /// The host calls of one kind made so far (the count the line of the memory calls keeps).
    fn host_calls(call: Call) -> u64 {
        match call {
            Call::Unmap => calls::host_count(0),
            Call::Split => calls::host_count(1),
            Call::Map => calls::host_count(2),
            Call::Commit => calls::host_count(3),
        }
    }

    /// A thread that waits for the lock of the views gets it between the slices of a long alias map, not after the
    /// call: the thread that made the call let go of the lock and handed it over.
    #[test]
    fn a_thread_that_waits_for_the_views_gets_in_between_slices() {
        let set = AliasSet::take();
        set.slice(2);
        let world = World::new();
        let (heap, pool) = (world.heap, world.pool);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let during = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let held = physical();
                    // Did this thread get the lock in the middle of an alias map (a slice run, the call not over)?
                    if BETWEEN.load(Ordering::SeqCst) {
                        during.fetch_add(1, Ordering::Relaxed);
                    }
                    drop(held);
                    std::thread::yield_now();
                }
            });
            for round in 0..400 {
                // Two ranges that differ every time: four pages of the pool, then another run of them.
                let k = round % 2;
                assert!(map_alias((heap + 6 * PAGE) as u64, (pool + k * PAGE) as u64, (4 * PAGE) as u64));
            }
            stop.store(true, Ordering::Relaxed);
        });
        // The thread that waited got the lock while the call was under way, which is not so when the call keeps it
        // for all its slices.
        assert!(during.load(Ordering::Relaxed) > 0, "the waiting thread never got in between two slices of the call");
        assert!(HANDED.load(Ordering::Relaxed) > 0, "the call never found a thread waiting for the lock");
        world.end();
    }

    /// Alias maps of the same pages from four threads at once, in slices, with unmapping among them: what the views
    /// say, what the host maps and where each page is seen agree when they are through, whichever call came last.
    #[test]
    fn overlapping_alias_maps_in_slices_from_many_threads_leave_views_and_host_agreeing() {
        let set = AliasSet::take();
        set.slice(2);
        overlapping_alias_maps_from_many_threads();
    }

    /// The same by runs (`VICTORY_ALIAS_RUNS`), in views of up to three pages, then in slices of two pages: the runs of
    /// four threads over the same heap meet in the views' lock and the readers' lock.
    #[test]
    fn overlapping_alias_maps_by_runs_from_many_threads_leave_views_and_host_agreeing() {
        let set = AliasSet::take();
        set.runs(2);
        set.run_pages(3);
        overlapping_alias_maps_from_many_threads();
        set.slice(2);
        overlapping_alias_maps_from_many_threads();
    }

    fn overlapping_alias_maps_from_many_threads() {
        let world = World::new();
        let (heap, pool) = (world.heap, world.pool);
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                scope.spawn(move || {
                    let mut rng = Rng(0xA5A5_1234_9ABC_DEF1 ^ ((t + 1) * 0x0123_4567_89AB_CDEF));
                    for _ in 0..200 {
                        let m = 1 + rng.below(8);
                        let a = rng.below(WORLD_HEAP - m + 1);
                        let to = (heap + a * PAGE) as u64;
                        if rng.below(4) == 0 {
                            assert!(map_alias(to, 0, (m * PAGE) as u64));
                        } else {
                            let m = m.min(WORLD_POOL);
                            let k = rng.below(WORLD_POOL - m + 1);
                            assert!(map_alias(to, (pool + k * PAGE) as u64, (m * PAGE) as u64));
                        }
                    }
                });
            }
        });
        let first = world.first;
        let mut shown = vec![None; WORLD_HEAP];
        {
            let physical = physical();
            let mut end = heap;
            for (&at, (size, slice)) in physical.views.range(heap..heap + WORLD_HEAP * PAGE) {
                assert!(at >= end, "views overlap at {at:#x}");
                assert!(at + size <= heap + WORLD_HEAP * PAGE, "a view out of its heap");
                for j in 0..size / PAGE {
                    shown[(at - heap) / PAGE + j] = Some(slice.index + j - first);
                }
                end = at + size;
            }
        }
        let mut world = world;
        world.shows = shown;
        world.check("after the threads");
        world.end();
    }

    /// `VICTORY_ALIAS_RUNS`: twelve pages of a pool that are one after the other in their section are one view at the
    /// heap and one host map; the same call again makes no host call; over the placeholders that the unmapping of
    /// twelve single pages left they are joined (one call) and mapped (one call); and a change of one page of the view is
    /// what a change of a page of any longer view is: the view goes and what stays is mapped again.
    #[test]
    fn an_alias_map_by_runs_is_one_view_and_one_host_map() {
        let set = AliasSet::take();
        set.runs(2);
        let pages = allocate(12);
        for (k, page) in pages.iter().enumerate() {
            assert!(write_physical(std::slice::from_ref(page), 0, &[70 + k as u8]));
        }
        let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (pool, heap) = (reserve(12), reserve(64));
        assert!(pool != 0 && heap != 0);
        assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, 12, pages.as_ptr()), pool as *mut c_void);
        let at = |k: usize| heap + k * PAGE;
        let view_len = |at: usize| physical().views.get(&at).map(|v| v.0);
        let bytes = |from: usize, n: usize| -> Vec<u8> {
            // SAFETY: mapped read-write.
            (0..n).map(|k| unsafe { ((from + k * PAGE) as *const u8).read() }).collect()
        };
        let counts = || (host_calls(Call::Unmap), host_calls(Call::Split), host_calls(Call::Map));
        let want: Vec<u8> = (70..82).collect();

        // A heap never mapped: the run is cut out of the placeholder (one call) and mapped (one).
        let before = counts();
        assert!(map_alias(at(4) as u64, pool as u64, (12 * PAGE) as u64));
        let after = counts();
        assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2), (0, 1, 1), "unmaps, splits, maps");
        assert_eq!(view_len(at(4)), Some(12 * PAGE));
        assert_eq!(bytes(at(4), 12), want);

        // The same call again: every page shows what it is to show.
        assert!(map_alias(at(4) as u64, pool as u64, (12 * PAGE) as u64));
        assert_eq!(counts(), after);

        // Twelve single pages at 20.. (twelve views), unmapped (twelve holes), then the run: one join and one map.
        for k in 0..12 {
            assert_eq!(XMemMapPhysicalPages(at(20 + k) as *mut c_void, 1, pages[k..].as_ptr()), at(20 + k) as *mut c_void);
        }
        assert!(map_alias(at(20) as u64, 0, (12 * PAGE) as u64));
        assert!((0..12).all(|k| query(at(20 + k) as *const c_void).host.State == MEM_RESERVE));
        let before = counts();
        assert!(map_alias(at(20) as u64, pool as u64, (12 * PAGE) as u64));
        let after = counts();
        assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2), (0, 1, 1), "unmaps, joins, maps");
        assert_eq!(view_len(at(20)), Some(12 * PAGE));
        assert_eq!(bytes(at(20), 12), want);

        // Twelve views of one page each over the run: twelve unmaps, and the run is one view again.
        for k in 0..12 {
            assert_eq!(XMemMapPhysicalPages(at(4 + k) as *mut c_void, 1, pages[11 - k..].as_ptr()), at(4 + k) as *mut c_void);
        }
        let before = counts();
        assert!(map_alias(at(4) as u64, pool as u64, (12 * PAGE) as u64));
        let after = counts();
        assert_eq!(after.0 - before.0, 12, "the twelve views are unmapped");
        assert_eq!(after.2 - before.2, 1, "and the run is one map");
        assert_eq!(view_len(at(4)), Some(12 * PAGE));
        assert_eq!(bytes(at(4), 12), want);

        // One page of the view to another page: the view goes, what stays of it is two views, the page is one.
        assert!(map_alias(at(9) as u64, pool as u64, PAGE as u64));
        assert_eq!((view_len(at(4)), view_len(at(9)), view_len(at(10))), (Some(5 * PAGE), Some(PAGE), Some(6 * PAGE)));
        let mut want = want;
        want[5] = 70;
        assert_eq!(bytes(at(4), 12), want);

        // Cut to runs of at most four pages: the same twelve are three views.
        set.run_pages(4);
        assert!(map_alias(at(40) as u64, pool as u64, (12 * PAGE) as u64));
        assert_eq!((view_len(at(40)), view_len(at(44)), view_len(at(48))), (Some(4 * PAGE), Some(4 * PAGE), Some(4 * PAGE)));
        assert_eq!(bytes(at(40), 12), (70..82).collect::<Vec<u8>>());
        // A pool that is not one run: two pages of another allocation in the place of the fifth and sixth make a view of
        // four and a view of two at the heap.
        let other = allocate(2);
        assert!(write_physical(&other[..1], 0, &[90]));
        assert!(write_physical(&other[1..], 0, &[91]));
        assert_eq!(XMemMapPhysicalPages((pool + 4 * PAGE) as *mut c_void, 2, other.as_ptr()), (pool + 4 * PAGE) as *mut c_void);
        assert!(map_alias(at(0) as u64, pool as u64, (6 * PAGE) as u64));
        assert_eq!((view_len(at(0)), view_len(at(4))), (Some(4 * PAGE), Some(2 * PAGE)));
        assert_eq!(bytes(at(0), 6), [70, 71, 72, 73, 90, 91]);

        set.runs(0);
        for (a, n) in [(heap, 64), (pool, 12)] {
            assert_eq!(XMemMapPhysicalPages(a as *mut c_void, n, std::ptr::null()), a as *mut c_void);
        }
        assert_eq!(XMemFreePhysicalPages(12, pages.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(2, other.as_ptr()), 1);
    }

    /// `VICTORY_ALIAS_RUNS_MAX`: of one `CopyPageMappingsBatchX` call the first pages that fit the cap go by runs and the
    /// slices past it page by page, with the same pages shown; the cap ends with the call (the next call, and a single
    /// alias map, have all of theirs by runs again).
    #[test]
    fn a_call_past_the_cap_maps_the_rest_page_by_page_and_the_cap_ends_with_the_call() {
        let set = AliasSet::take();
        set.one_thread(true);
        set.runs(2);
        set.run_pages(4);
        set.slice(4);
        let pages = allocate(16);
        for (k, page) in pages.iter().enumerate() {
            assert!(write_physical(std::slice::from_ref(page), 0, &[10 + k as u8]));
        }
        let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (pool, heap) = (reserve(16), reserve(80));
        assert!(pool != 0 && heap != 0);
        assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, 16, pages.as_ptr()), pool as *mut c_void);
        let at = |k: usize| heap + k * PAGE;
        let view_len = |at: usize| physical().views.get(&at).map(|v| v.0);
        let bytes = |from: usize, n: usize| -> Vec<u8> {
            // SAFETY: mapped read-write.
            (0..n).map(|k| unsafe { ((from + k * PAGE) as *const u8).read() }).collect()
        };
        let want: Vec<u8> = (10..26).collect();
        let whole = (16 * PAGE) as u64;

        // No cap: four views of four pages.
        assert!(map_aliases(&[(at(0) as u64, pool as u64, whole)]));
        assert_eq!((0..4).map(|k| view_len(at(4 * k))).collect::<Vec<_>>(), vec![Some(4 * PAGE); 4]);
        assert_eq!(bytes(at(0), 16), want);

        // Eight pages by runs (two slices of four pages), the other eight page by page.
        set.runs_max(8);
        assert!(map_aliases(&[(at(32) as u64, pool as u64, whole)]));
        assert_eq!((view_len(at(32)), view_len(at(36))), (Some(4 * PAGE), Some(4 * PAGE)));
        assert!((40..48).all(|k| view_len(at(k)) == Some(PAGE)), "the pages past the cap are views of one page");
        assert_eq!(bytes(at(32), 16), want);
        assert_eq!(RUNS_LEFT.get(), usize::MAX, "the cap ends with the call");

        // The cap is the call's: the same call as two calls of eight pages each is all by runs.
        assert!(map_aliases(&[(at(48) as u64, pool as u64, (8 * PAGE) as u64)]));
        assert!(map_aliases(&[(at(56) as u64, (pool + 8 * PAGE) as u64, (8 * PAGE) as u64)]));
        assert_eq!((0..4).map(|k| view_len(at(48 + 4 * k))).collect::<Vec<_>>(), vec![Some(4 * PAGE); 4]);
        assert_eq!(bytes(at(48), 16), want);

        // A single alias map outside a call of the batch has no cap.
        assert!(map_alias(at(64) as u64, pool as u64, whole));
        assert_eq!((0..4).map(|k| view_len(at(64 + 4 * k))).collect::<Vec<_>>(), vec![Some(4 * PAGE); 4]);
        assert_eq!(bytes(at(64), 16), want);

        set.runs(0);
        for (a, n) in [(heap, 80), (pool, 16)] {
            assert_eq!(XMemMapPhysicalPages(a as *mut c_void, n, std::ptr::null()), a as *mut c_void);
        }
        assert_eq!(XMemFreePhysicalPages(16, pages.as_ptr()), 1);
    }

    /// Runs of spans that follow each other (what is told to the GPU side of the views an alias map takes away).
    #[test]
    fn views_taken_away_one_after_the_other_are_told_as_one_range() {
        let spans = [(0x10_0000, PAGE), (0x11_0000, 2 * PAGE), (0x14_0000, PAGE), (0x15_0000, PAGE)];
        assert_eq!(joined_runs(spans.into_iter()), [(0x10_0000, 3 * PAGE), (0x14_0000, 2 * PAGE)]);
        assert!(joined_runs(std::iter::empty()).is_empty());
    }

    /// The ranges of one call that follow each other in address and in source are one; those that do not, or whose
    /// merged range would have its source over its target, are not.
    #[test]
    fn ranges_that_follow_each_other_are_merged_only_when_that_changes_nothing() {
        let p = PAGE as u64;
        let (to, from) = (0x40_0000_0000u64, 0x50_0000_0000u64);
        assert_eq!(merge_ranges(&[(to, from, p), (to + p, from + p, 2 * p), (to + 3 * p, from + 3 * p, p)]), [(to, from, 4 * p)]);
        // A gap in the target, a gap in the source, the same page again (a tiled heap set to zeros): apart.
        assert_eq!(merge_ranges(&[(to, from, p), (to + 2 * p, from + p, p)]).len(), 2);
        assert_eq!(merge_ranges(&[(to, from, p), (to + p, from + 2 * p, p)]).len(), 2);
        assert_eq!(merge_ranges(&[(to, from, p), (to + p, from, p)]).len(), 2);
        // Unmappings that follow each other are one; an unmapping after a mapping is not.
        assert_eq!(merge_ranges(&[(to, 0, p), (to + p, 0, p)]), [(to, 0, 2 * p)]);
        assert_eq!(merge_ranges(&[(to, from, p), (to + p, 0, p)]).len(), 2);
        // A source that runs into the target of the merged range: not merged (done in order, each as it is).
        assert_eq!(merge_ranges(&[(from + p, from, p), (from + 2 * p, from + p, p)]).len(), 2);
        // Not whole pages: left as they are.
        assert_eq!(merge_ranges(&[(to, from, 100), (to + 100, from + 100, 100)]).len(), 2);
    }

    /// A read in place of a page of the heap never meets the gap of an alias map by runs that changes all of its pages:
    /// the views of the pages are taken away, the placeholders joined and the run mapped, under the stripes of the readers'
    /// lock of the whole run.
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_an_alias_map_by_runs() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let set = AliasSet::take();
        set.runs(2);
        let pages = allocate(8);
        for (k, page) in pages.iter().enumerate() {
            assert!(write_physical(std::slice::from_ref(page), 0, &[40 + k as u8]));
        }
        let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (pool, heap) = (reserve(8), reserve(4));
        assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, 8, pages.as_ptr()), pool as *mut c_void);
        assert!(map_alias(heap as u64, pool as u64, (4 * PAGE) as u64));
        let last = heap + 3 * PAGE;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading_of(last, PAGE);
                    // SAFETY: the page is mapped whenever no change of its view is under way, and none is while
                    // `_reading` is held (a fault would end the process).
                    let byte = unsafe { (last as *const u8).read_volatile() };
                    assert!(byte == 43 || byte == 47, "{byte}");
                    reads += 1;
                }
                reads
            })
        };
        for round in 0..1500 {
            // All four pages change each time: the other half of the pool.
            let from = pool + (round % 2) * 4 * PAGE;
            assert!(map_alias(heap as u64, from as u64, (4 * PAGE) as u64));
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        set.runs(0);
        for (a, n) in [(heap, 4), (pool, 8)] {
            assert_eq!(XMemMapPhysicalPages(a as *mut c_void, n, std::ptr::null()), a as *mut c_void);
        }
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    /// WATCH2 x `VICTORY_ALIAS_RUNS`: an alias map over pages of a run that was made private memory puts the run back to
    /// views first, and the pages it does not touch keep their bytes.
    #[test]
    fn an_alias_map_by_runs_over_a_private_run_puts_the_run_back() {
        let set = AliasSet::take();
        set.runs(2);
        let pages = allocate(8);
        let reserve = |n: usize| XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (pool, heap) = (reserve(2), reserve(6));
        assert_eq!(XMemMapPhysicalPages(pool as *mut c_void, 2, pages[6..].as_ptr()), pool as *mut c_void);
        assert_eq!(XMemMapPhysicalPages(heap as *mut c_void, 6, pages.as_ptr()), heap as *mut c_void);
        for p in 0..6 {
            // SAFETY: mapped read-write.
            unsafe { ((heap + p * PAGE + 7) as *mut u8).write_volatile(60 + p as u8) };
        }
        for p in 0..2 {
            // SAFETY: mapped read-write.
            unsafe { ((pool + p * PAGE + 7) as *mut u8).write_volatile(80 + p as u8) };
        }
        assert!(private::make_now(heap, 6), "no run could be made");
        assert!(private::is_private(heap + 2 * PAGE));
        assert!(map_alias((heap + 2 * PAGE) as u64, pool as u64, (2 * PAGE) as u64));
        assert!(!private::is_private(heap), "the run stands");
        for (p, want) in [(0, 60), (1, 61), (2, 80), (3, 81), (4, 64), (5, 65)] {
            // SAFETY: mapped read-write.
            assert_eq!(unsafe { ((heap + p * PAGE + 7) as *const u8).read_volatile() }, want, "page {p}");
        }
        set.runs(0);
        for (a, n) in [(heap, 6), (pool, 2)] {
            assert_eq!(XMemMapPhysicalPages(a as *mut c_void, n, std::ptr::null()), a as *mut c_void);
        }
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    /// Long random sequences of the title's calls and the GPU's page mappings (ranges of up to 20 pages of a pool of 40) leave
    /// every address showing what the last call that touched it asked for, with the alias maps by runs and without, in
    /// views of up to four, sixteen and sixty-four pages; and the runs make fewer host maps (the pool is one run).
    #[test]
    fn alias_maps_by_runs_leave_the_mapping_the_old_path_leaves() {
        let set = AliasSet::take();
        let mut maps = [0u64; 2];
        for (arm, (runs, most)) in [(0u8, 0usize), (2, 4), (2, 16), (2, 64)].into_iter().enumerate() {
            set.runs(runs);
            set.run_pages(most);
            let mut rng = Rng(0x2545_F491_4F6C_DD1D);
            let mut world = World::sized(40, 96, 4);
            let before = host_calls(Call::Map);
            for step in 0..400 {
                world.step(&mut rng);
                if step % 8 == 7 {
                    world.check(&format!("arm {arm}, step {step}"));
                }
            }
            world.check(&format!("arm {arm}, the end"));
            let used = host_calls(Call::Map) - before;
            if arm == 0 {
                maps[0] = used;
            } else if arm == 2 {
                maps[1] = used;
            }
            world.end();
        }
        assert!(maps[1] < maps[0], "the runs made {} host maps against {} one page at a time", maps[1], maps[0]);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p victory-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }
}

/// The space below 4 GiB, which the title's 32-bit memory (`XMemVirtualAlloc`
/// with the 32-bit address flag) has to fit in.
const FOUR_GIB: usize = 1 << 32;

/// Guards over the space below 4 GiB. Windows places allocations bottom up,
/// so the host's own memory (the driver's, heaps, the shader and pipeline
/// caches read at startup) filled it first: with a large pipeline cache only
/// 22 MB was left, in pieces, when the title asked for a 185 MB
/// 32-bit placeholder at startup, the request was refused
/// (`ERROR_NOT_ENOUGH_MEMORY`) and the title stopped at an assertion. The
/// debug layer's memory did the same. So the free space below 4 GiB is
/// reserved at startup, past [`low_guards::SLACK`] left for the host, and a
/// 32-bit request that finds no room releases guards and tries again.
pub mod low_guards {
    use std::sync::Mutex;

    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    use super::FOUR_GIB;

    /// Free space left to the host below 4 GiB (the lowest free space).
    pub(crate) const SLACK: usize = 256 << 20;
    /// The allocation granularity of Windows.
    const GRANULE: usize = 64 << 10;

    /// The guards, `(base, bytes)`.
    static GUARDS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn guards() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        GUARDS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The free runs in `[from, to)`, granule-aligned.
    fn free_runs(from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut at = from.max(GRANULE);
        while at < to {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let base = m.BaseAddress as usize;
            let end = (base + m.RegionSize).min(to);
            if m.State == MEM_FREE {
                let (start, end) = (
                    base.max(from).next_multiple_of(GRANULE),
                    end & !(GRANULE - 1),
                );
                if end > start {
                    runs.push((start, end - start));
                }
            }
            at = base + m.RegionSize;
        }
        runs
    }

    /// Reserves `[base, base + bytes)` as a guard; false if something took it.
    fn guard(base: usize, bytes: usize) -> bool {
        // SAFETY: a reservation of free address space; nothing refers to it.
        let at = unsafe { VirtualAlloc(base as *const _, bytes, MEM_RESERVE, PAGE_NOACCESS) };
        at as usize == base
    }

    /// Reserves the free space below 4 GiB but the lowest [`SLACK`]. Call
    /// once, before the host allocates much (the GPU device, the caches).
    pub fn install() {
        let mut guards = guards();
        let mut slack = SLACK;
        for (mut base, mut bytes) in free_runs(0, FOUR_GIB) {
            let left = slack.min(bytes);
            (base, bytes, slack) = (base + left, bytes - left, slack - left);
            if bytes > 0 && guard(base, bytes) {
                guards.push((base, bytes));
            }
        }
        let total: usize = guards.iter().map(|g| g.1).sum();
        tracing::info!(
            guards = guards.len(),
            mb = total >> 20,
            "space below 4 GiB kept for the title"
        );
    }

    /// Try the smallest fitting guards first, then try smaller guards in
    /// descending size order. A replacement guard cannot be retried here.
    pub(crate) fn retry(
        bytes: usize,
        mut allocate: impl FnMut() -> *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};

        // Preserve the allocation error across address queries and reservations.
        // SAFETY: reads this thread's last-error value.
        let mut error = unsafe { GetLastError() };
        let mut guards = guards();
        let mut candidates = guards.clone();
        candidates.sort_unstable_by_key(|&(_, size)| {
            let fits = size >= bytes;
            (!fits, if fits { size } else { usize::MAX - size })
        });
        for (base, size) in candidates {
            // SAFETY: our own reservation, with no allocations inside it.
            if unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) } == 0 {
                continue;
            }
            guards.retain(|&(b, _)| b != base);
            let at = allocate();
            // SAFETY: reads this thread's last-error value.
            error = unsafe { GetLastError() };
            for (start, len) in free_runs(base, base + size) {
                if guard(start, len) {
                    guards.push((start, len));
                }
            }
            if !at.is_null() {
                return at;
            }
        }
        // SAFETY: sets this thread's last-error value.
        unsafe { SetLastError(error) };
        std::ptr::null_mut()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        static TEST: Mutex<()> = Mutex::new(());

        /// A hole of `bytes` that is guarded now: reserved, released and reserved again as the guard. (FLAKE8: the other threads
        /// of the process reserve address space too, and one may be given the hole between the release and the guard, which
        /// failed these tests on 16 threads; the next hole is tried then.)
        fn a_guarded_hole(bytes: usize) -> usize {
            for _ in 0..200 {
                // SAFETY: a fresh reservation, released at once.
                let hole =
                    unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_NOACCESS) };
                assert!(!hole.is_null());
                // SAFETY: ours.
                assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
                if guard(hole as usize, bytes) {
                    return hole as usize;
                }
            }
            panic!("no hole of {bytes} bytes could be guarded in 200 tries");
        }

        #[test]
        fn a_refused_retry_leaves_the_guards_in_place() {
            let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
            // (The retry releases the guard and guards what is free of the hole afterwards: a thread of the process that reserves
            // address space in between takes part of it, and the guard is then smaller. That is the retry's right answer and not
            // what this test is about, so the hole is tried again; FLAKE8, it failed once in 80 runs on 16 threads.)
            for _ in 0..50 {
                let first = a_guarded_hole(4 * GRANULE);
                guards().push((first, 4 * GRANULE));
                let mut attempts = 0;
                let result = retry(4 * GRANULE, || {
                    attempts += 1;
                    std::ptr::null_mut()
                });
                assert!(result.is_null());
                assert_eq!(attempts, 1);
                let kept = guards().contains(&(first, 4 * GRANULE));
                // The guards the retry put back in the hole are let go, kept whole or not.
                let inside: Vec<(usize, usize)> = {
                    let mut all = guards();
                    let (inside, rest): (Vec<(usize, usize)>, Vec<(usize, usize)>) = all
                        .iter()
                        .copied()
                        .partition(|&(base, _)| base >= first && base < first + 4 * GRANULE);
                    *all = rest;
                    inside
                };
                for (base, _) in inside {
                    // SAFETY: a guard the retry put back, ours.
                    assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
                }
                if kept {
                    return;
                }
            }
            panic!("the guard was not put back whole in 50 tries");
        }

        /// A released guard is guarded again around what took part of it.
        #[test]
        fn a_released_guard_is_guarded_again_around_what_took_it() {
            let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
            // (A thread of the process that reserves address space between the release of the guard and the retry's guarding
            // of what is free takes part of the hole, and the answer is then smaller: another hole is tried; FLAKE8, it failed
            // once in 120 runs on 16 threads.)
            for _ in 0..50 {
                // A known hole of four granules, guarded.
                let hole = a_guarded_hole(4 * GRANULE);
                guards().push((hole, 4 * GRANULE));
                let taken = retry(GRANULE, || {
                    // SAFETY: a reservation of the first granule at a known address.
                    unsafe { VirtualAlloc(hole as *const _, GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
                }) as usize;
                let whole = taken == hole && guards().contains(&(hole + GRANULE, 3 * GRANULE));
                // Whatever the retry put back in the hole, and what it took, is let go.
                let inside: Vec<(usize, usize)> = {
                    let mut all = guards();
                    let (inside, rest): (Vec<(usize, usize)>, Vec<(usize, usize)>) = all
                        .iter()
                        .copied()
                        .partition(|&(base, _)| base >= hole && base < hole + 4 * GRANULE);
                    *all = rest;
                    inside
                };
                for (base, _) in inside {
                    // SAFETY: a guard the retry put back, ours.
                    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
                }
                if taken != 0 {
                    // SAFETY: the granule the retry reserved, ours.
                    unsafe { VirtualFree(taken as *mut _, 0, MEM_RELEASE) };
                }
                if whole {
                    return;
                }
            }
            panic!("the guard was not guarded again around the first granule in 50 tries");
        }
    }
}

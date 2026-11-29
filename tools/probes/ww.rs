//! Probe (WATCH2): what Windows allows for write-watched private memory in
//! place of a placeholder, so that physical-page views that nobody aliases
//! can be tracked by the kernel's dirty bit instead of by faults.
//! Built with plain `rustc` in CI (no dependencies); prints one line per
//! question. Nothing here touches the game.
#![allow(clippy::missing_safety_doc)]
use std::ffi::c_void;

type Handle = *mut c_void;
#[link(name = "advapi32")]
unsafe extern "system" {
    fn LookupPrivilegeValueA(system: *const u8, name: *const u8, luid: *mut i64) -> i32;
    fn AdjustTokenPrivileges(
        token: Handle,
        disable_all: i32,
        new: *const [u32; 4],
        len: u32,
        old: *mut c_void,
        ret: *mut u32,
    ) -> i32;
}

unsafe extern "system" {
    fn LoadLibraryA(name: *const u8) -> Handle;
    fn GetProcAddress(module: Handle, name: *const u8) -> *mut c_void;
    fn GetLastError() -> u32;
    fn SetLastError(code: u32);
    fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    fn AllocateUserPhysicalPages(process: Handle, pages: *mut usize, pfns: *mut usize) -> i32;
    fn MapUserPhysicalPages(addr: *mut c_void, pages: usize, pfns: *mut usize) -> i32;
    fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
    fn GetCurrentProcess() -> Handle;
    fn WriteProcessMemory(
        process: Handle,
        base: *mut c_void,
        buf: *const c_void,
        n: usize,
        written: *mut usize,
    ) -> i32;
    fn VirtualProtect(addr: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
    fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
    fn GetWriteWatch(
        flags: u32,
        base: *mut c_void,
        size: usize,
        addrs: *mut *mut c_void,
        count: *mut usize,
        gran: *mut u32,
    ) -> u32;
    fn ResetWriteWatch(base: *mut c_void, size: usize) -> u32;
    fn QueryPerformanceCounter(n: *mut i64) -> i32;
    fn QueryPerformanceFrequency(n: *mut i64) -> i32;
    fn CreateFileMappingW(
        file: Handle,
        attrs: *mut c_void,
        protect: u32,
        hi: u32,
        lo: u32,
        name: *const u16,
    ) -> Handle;
}

type VirtualAlloc2 = unsafe extern "system" fn(
    Handle,
    *mut c_void,
    usize,
    u32,
    u32,
    *mut c_void,
    u32,
) -> *mut c_void;
type MapViewOfFile3 = unsafe extern "system" fn(
    Handle,
    Handle,
    *mut c_void,
    u64,
    usize,
    u32,
    u32,
    *mut c_void,
    u32,
) -> *mut c_void;
type UnmapViewOfFile2 = unsafe extern "system" fn(Handle, *mut c_void, u32) -> i32;
type NtMapViewOfSectionEx = unsafe extern "system" fn(
    Handle,
    Handle,
    *mut *mut c_void,
    *mut i64,
    *mut usize,
    u32,
    u32,
    *mut c_void,
    u32,
) -> i32;
type NtMapViewOfSection = unsafe extern "system" fn(
    Handle,
    Handle,
    *mut *mut c_void,
    usize,
    usize,
    *mut i64,
    *mut usize,
    u32,
    u32,
    u32,
) -> i32;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_WRITE_WATCH: u32 = 0x20_0000;
const MEM_PHYSICAL: u32 = 0x40_0000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
const PAGE_NOACCESS: u32 = 1;
const PAGE_READWRITE: u32 = 4;
const B: usize = 64 << 10;
const INVALID: Handle = usize::MAX as Handle;

fn now() -> i64 {
    let mut n = 0;
    unsafe { QueryPerformanceCounter(&mut n) };
    n
}

fn main() {
    unsafe {
        let k = LoadLibraryA(c"kernelbase.dll".as_ptr().cast());
        let va2: VirtualAlloc2 =
            std::mem::transmute(GetProcAddress(k, c"VirtualAlloc2".as_ptr().cast()));
        let mv3: MapViewOfFile3 =
            std::mem::transmute(GetProcAddress(k, c"MapViewOfFile3".as_ptr().cast()));
        let unmap2: UnmapViewOfFile2 =
            std::mem::transmute(GetProcAddress(k, c"UnmapViewOfFile2".as_ptr().cast()));
        let me = GetCurrentProcess();
        let mut freq = 0;
        QueryPerformanceFrequency(&mut freq);
        let us = |t: i64| t as f64 * 1e6 / freq as f64;

        let whole = |len: usize| -> usize {
            let p = va2(
                me,
                std::ptr::null_mut(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0, "placeholder");
            p
        };
        // A placeholder of n blocks, each its own.
        let placeholder = |n: usize| -> usize {
            let p = whole(n * B);
            for i in 0..n - 1 {
                assert_ne!(
                    VirtualFree(
                        (p + i * B) as *mut c_void,
                        B,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
                    ),
                    0,
                    "split"
                );
            }
            p
        };
        let ww_count = |at: usize, len: usize, reset: bool| -> (u32, usize) {
            let mut found = [std::ptr::null_mut::<c_void>(); 4096];
            let (mut count, mut gran) = (found.len(), 0u32);
            let r = GetWriteWatch(
                u32::from(reset),
                at as *mut c_void,
                len,
                found.as_mut_ptr(),
                &mut count,
                &mut gran,
            );
            if r == 0 {
                (0, count)
            } else {
                (GetLastError(), usize::MAX)
            }
        };
        let replace = |at: usize, len: usize, flags: u32| -> *mut c_void {
            va2(
                me,
                at as *mut c_void,
                len,
                flags | MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };

        // Q1: replace a placeholder with committed write-watched private memory.
        let p = placeholder(8);
        let q1 = replace(p, B, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH);
        let e1 = GetLastError();
        println!(
            "Q1 replace placeholder with RESERVE|COMMIT|WRITE_WATCH: {} (error {})",
            if q1.is_null() { "REFUSED" } else { "ok" },
            if q1.is_null() { e1 } else { 0 }
        );
        let q1b = replace(p + 4 * B, B, MEM_RESERVE | MEM_WRITE_WATCH);
        let e1b = GetLastError();
        println!(
            "Q1b replace placeholder with RESERVE|WRITE_WATCH (no commit): {} (error {})",
            if q1b.is_null() { "REFUSED" } else { "ok" },
            if q1b.is_null() { e1b } else { 0 }
        );
        let q1c = replace(p + 5 * B, B, MEM_RESERVE | MEM_COMMIT);
        println!(
            "Q1c control, no WRITE_WATCH: {}",
            if q1c.is_null() { "REFUSED" } else { "ok" }
        );
        let mut watched = false;
        if !q1.is_null() {
            let b = q1 as *mut u8;
            let (e, n) = ww_count(p, B, true);
            println!("Q2 GetWriteWatch fresh block (reset): error {e} pages {n}");
            *b.add(5 * 4096) = 1;
            *b.add(9 * 4096 + 7) = 2;
            let (e, n) = ww_count(p, B, false);
            println!("Q2 after two writes: error {e} pages {n} (want 2)");
            let (_, n2) = ww_count(p, B, true);
            let (_, n3) = ww_count(p, B, true);
            println!("Q2 reset: {n2} then {n3} (want 2 then 0)");
            watched = e == 0 && n == 2 && n3 == 0;
        }
        println!("WATCH_ON_REPLACED_PLACEHOLDER={watched}");

        if watched {
            // Q3: two adjacent write-watched allocations: one query over both?
            let q = replace(p + B, B, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH);
            if q.is_null() {
                println!("Q3 could not replace block 1 (error {})", GetLastError());
            } else {
                *(q as *mut u8).add(3 * 4096) = 1;
                *(p as *mut u8).add(4096) = 1;
                let (e, n) = ww_count(p, 2 * B, false);
                println!(
                    "Q3 one GetWriteWatch over two adjacent replaced allocations: error {e} pages {n} (want 2)"
                );
                let r = ResetWriteWatch(p as *mut c_void, 2 * B);
                println!("Q3 ResetWriteWatch over both: {r}");
                let (e, n) = ww_count(p, 2 * B, false);
                println!("Q3 after reset: error {e} pages {n}");
            }
            // Q4: back to a placeholder, then a section view in its place.
            let r = VirtualFree(p as *mut c_void, B, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            println!(
                "Q4 VirtualFree(MEM_RELEASE|MEM_PRESERVE_PLACEHOLDER) of a write-watched replaced block: {} (error {})",
                r != 0,
                if r == 0 { GetLastError() } else { 0 }
            );
            let sec = CreateFileMappingW(
                INVALID,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                0,
                (4 * B) as u32,
                std::ptr::null(),
            );
            let v = mv3(
                sec,
                me,
                p as *mut c_void,
                0,
                B,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            println!(
                "Q4 section view over the freed placeholder: {}",
                if v.is_null() { "REFUSED" } else { "ok" }
            );
            if !v.is_null() {
                *(v as *mut u8) = 9;
                println!(
                    "Q4 GetWriteWatch over a view (want refusal): {:?}",
                    ww_count(p, B, false)
                );
                unmap2(me, v, MEM_PRESERVE_PLACEHOLDER);
            }
        }

        // Q5: a big write-watched replaced allocation, carved: can a piece be freed to a placeholder?
        let big = whole(8 * B);
        let g = replace(big, 8 * B, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH);
        println!(
            "Q5 replace a whole 8-block placeholder with write-watched memory: {}",
            if g.is_null() { "REFUSED" } else { "ok" }
        );
        if !g.is_null() {
            let r = VirtualFree(
                (big + 3 * B) as *mut c_void,
                B,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
            println!(
                "Q5 carve one middle block back to a placeholder: {} (error {})",
                r != 0,
                if r == 0 { GetLastError() } else { 0 }
            );
            if r != 0 {
                *((big + 5 * B) as *mut u8) = 1;
                println!(
                    "Q5 write watch after carving: left part {:?} right part {:?}",
                    ww_count(big, 3 * B, false),
                    ww_count(big + 4 * B, 4 * B, false)
                );
            }
        }

        // Q8: can the kernel fill private memory that is PAGE_NOACCESS (so that no thread sees it empty)?
        for (name, protect) in [("PAGE_NOACCESS", 1u32), ("PAGE_READONLY", 2u32)] {
            let p8 = placeholder(1);
            let a8 = va2(
                me,
                p8 as *mut c_void,
                B,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH,
                protect,
                std::ptr::null_mut(),
                0,
            );
            if a8.is_null() {
                println!("Q8 replace with {name}: REFUSED ({})", GetLastError());
                continue;
            }
            let data = vec![0x5au8; B];
            let mut written = 0usize;
            let ok = WriteProcessMemory(me, a8, data.as_ptr().cast(), B, &mut written);
            println!(
                "Q8 WriteProcessMemory into {name} private memory: ok {} written {} error {}",
                ok != 0,
                written,
                if ok == 0 { GetLastError() } else { 0 }
            );
            let mut old = 0u32;
            let pr = VirtualProtect(a8, B, PAGE_READWRITE, &mut old);
            let first = *(a8 as *const u8);
            let last = *(a8 as *const u8).add(B - 1);
            println!(
                "Q8 after VirtualProtect(RW) (was {old}): ok {} first byte {first:#x} last byte {last:#x} (want 0x5a: written through the protection)",
                pr != 0
            );
            let (e, n) = ww_count(p8, B, false);
            println!(
                "Q8 write watch after the kernel's write: error {e} pages {n} (16 if the kernel's write is seen as dirty)"
            );
        }

        // Q6: cost of the migration calls on this machine (per 64 KiB block).
        let p6 = placeholder(2);
        let sec = CreateFileMappingW(
            INVALID,
            std::ptr::null_mut(),
            PAGE_READWRITE,
            0,
            (2 * B) as u32,
            std::ptr::null(),
        );
        let n = 2000;
        let (mut t_priv, mut t_free, mut t_map, mut t_unmap, mut t_copy) =
            (0i64, 0i64, 0i64, 0i64, 0i64);
        let src = vec![7u8; B];
        let mut rounds = 0;
        for _ in 0..n {
            let t = now();
            let a = replace(p6, B, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH);
            t_priv += now() - t;
            if a.is_null() {
                break;
            }
            let t = now();
            std::ptr::copy_nonoverlapping(src.as_ptr(), a as *mut u8, B);
            t_copy += now() - t;
            let t = now();
            VirtualFree(p6 as *mut c_void, B, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            t_free += now() - t;
            let t = now();
            let v = mv3(
                sec,
                me,
                p6 as *mut c_void,
                0,
                B,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            t_map += now() - t;
            let t = now();
            unmap2(me, v, MEM_PRESERVE_PLACEHOLDER);
            t_unmap += now() - t;
            rounds += 1;
        }
        let r = rounds.max(1) as f64;
        println!(
            "Q6 per 64 KiB block over {rounds} rounds, microseconds: private replace {:.1}, 64 KiB copy+fault-in {:.1}, free to placeholder {:.1}, section map {:.1}, section unmap {:.1}",
            us(t_priv) / r,
            us(t_copy) / r,
            us(t_free) / r,
            us(t_map) / r,
            us(t_unmap) / r
        );

        // Q7: GetWriteWatch cost (one 64 KiB block).
        let p7 = placeholder(1);
        let a = replace(p7, B, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH);
        if !a.is_null() {
            let t = now();
            for _ in 0..10000 {
                ww_count(p7, B, true);
            }
            let clean = us(now() - t) / 10000.0;
            let t = now();
            for i in 0..10000 {
                *(a as *mut u8).add((i % 16) * 4096) = 1;
                ww_count(p7, B, true);
            }
            let dirty = us(now() - t) / 10000.0;
            println!(
                "Q7 GetWriteWatch+reset of one block: clean {clean:.2} us, one page dirty (with the write) {dirty:.2} us"
            );
        }

        // Q9 (TITLE5): can any call show a section's page at two addresses and watch writes to it? The aliased hot blocks
        // (a pool page written through the CPU's address and read by the card at a buffer's) cannot be private memory, so
        // they are tracked by faults: this asks whether the system has a write watch for a view in some form.
        {
            let sec = CreateFileMappingW(
                INVALID,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                0,
                (4 * B) as u32,
                std::ptr::null(),
            );
            let watched = |name: &str, at: usize, v: *mut c_void, e: u32| {
                println!(
                    "{name}: {} (error {e})",
                    if v.is_null() { "REFUSED" } else { "ok" }
                );
                if !v.is_null() {
                    *(v as *mut u8) = 1;
                    *(v as *mut u8).add(8192) = 1;
                    println!(
                        "{name}: GetWriteWatch over it, (error, pages) {:?} (want (0, 2))",
                        ww_count(at, B, false)
                    );
                }
            };
            // a: MapViewOfFile3 over a placeholder, MEM_WRITE_WATCH among the allocation type.
            let p9 = placeholder(2);
            let v = mv3(
                sec,
                me,
                p9 as *mut c_void,
                0,
                B,
                MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            let e = GetLastError();
            watched(
                "Q9a MapViewOfFile3 REPLACE_PLACEHOLDER|WRITE_WATCH",
                v as usize,
                v,
                e,
            );
            // b: MapViewOfFile3 anywhere.
            let v = mv3(
                sec,
                me,
                std::ptr::null_mut(),
                B as u64,
                B,
                MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            let e = GetLastError();
            watched("Q9b MapViewOfFile3 RESERVE|WRITE_WATCH", v as usize, v, e);
            // c, d: the system calls under it.
            let nt = LoadLibraryA(c"ntdll.dll".as_ptr().cast());
            let ex = GetProcAddress(nt, c"NtMapViewOfSectionEx".as_ptr().cast());
            if ex.is_null() {
                println!("Q9c NtMapViewOfSectionEx: not found");
            } else {
                let ex: NtMapViewOfSectionEx = std::mem::transmute(ex);
                for (name, kind) in [
                    ("WRITE_WATCH", MEM_WRITE_WATCH),
                    ("RESERVE|WRITE_WATCH", MEM_RESERVE | MEM_WRITE_WATCH),
                ] {
                    let (mut base, mut offset, mut size) =
                        (std::ptr::null_mut::<c_void>(), 2 * B as i64, B);
                    let status = ex(
                        sec,
                        me,
                        &mut base,
                        &mut offset,
                        &mut size,
                        kind,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    );
                    println!("Q9c NtMapViewOfSectionEx {name}: status {status:#x}");
                    if status >= 0 {
                        watched("Q9c", base as usize, base, 0);
                    }
                }
            }
            let old = GetProcAddress(nt, c"NtMapViewOfSection".as_ptr().cast());
            if old.is_null() {
                println!("Q9d NtMapViewOfSection: not found");
            } else {
                let old: NtMapViewOfSection = std::mem::transmute(old);
                let (mut base, mut offset, mut size) =
                    (std::ptr::null_mut::<c_void>(), 3 * B as i64, B);
                let status = old(
                    sec,
                    me,
                    &mut base,
                    0,
                    0,
                    &mut offset,
                    &mut size,
                    2,
                    MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                );
                println!("Q9d NtMapViewOfSection WRITE_WATCH: status {status:#x}");
                if status >= 0 {
                    watched("Q9d", base as usize, base, 0);
                }
            }
            // e: write-watched AWE memory (it needs the privilege to lock pages; says whether the flags go together at all).
            let v = va2(
                me,
                std::ptr::null_mut(),
                B,
                MEM_RESERVE | MEM_WRITE_WATCH | MEM_PHYSICAL,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            println!(
                "Q9e VirtualAlloc2 RESERVE|WRITE_WATCH|PHYSICAL: {} (error {})",
                if v.is_null() { "REFUSED" } else { "ok" },
                GetLastError()
            );
        }

        // Q10 (TITLE5): AWE. Reserve write-watched physical regions, take the privilege to lock pages, allocate physical
        // pages, map the same pages at two addresses: does the write watch of the one see a write through it, do the two
        // show the same bytes, and what does the system allow without the privilege (the user's PC would need the right
        // "Lock pages in memory" granted to the account, then a new logon).
        {
            let mut token: Handle = std::ptr::null_mut();
            let opened = OpenProcessToken(me, 0x28, &mut token);
            let mut luid = 0i64;
            let found = LookupPrivilegeValueA(
                std::ptr::null(),
                c"SeLockMemoryPrivilege".as_ptr().cast(),
                &mut luid,
            );
            let one = [1u32, (luid & 0xFFFF_FFFF) as u32, (luid >> 32) as u32, 2u32];
            SetLastError(0);
            let adjusted = AdjustTokenPrivileges(
                token,
                0,
                &one,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let e = GetLastError();
            println!(
                "Q10a SeLockMemoryPrivilege: token opened {}, found {}, adjusted {}, error {e} (1300 = not held by this account)",
                opened != 0,
                found != 0,
                adjusted != 0
            );
            let mut pages = 16usize;
            let mut pfns = [0usize; 16];
            let got = AllocateUserPhysicalPages(me, &mut pages, pfns.as_mut_ptr());
            println!(
                "Q10b AllocateUserPhysicalPages 16 pages: ok {} (pages {pages}, error {})",
                got != 0,
                GetLastError()
            );
            let len = 16 * 4096;
            let watched = VirtualAlloc(
                std::ptr::null_mut(),
                len,
                MEM_RESERVE | MEM_PHYSICAL | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            );
            let plain = VirtualAlloc(
                std::ptr::null_mut(),
                len,
                MEM_RESERVE | MEM_PHYSICAL,
                PAGE_READWRITE,
            );
            println!(
                "Q10c AWE regions: write-watched {} plain {}",
                !watched.is_null(),
                !plain.is_null()
            );
            if got != 0 && pages == 16 && !watched.is_null() && !plain.is_null() {
                let a = MapUserPhysicalPages(watched, 16, pfns.as_mut_ptr());
                let b = MapUserPhysicalPages(plain, 16, pfns.as_mut_ptr());
                println!(
                    "Q10d the same pages mapped at two addresses: first {} second {} (error {})",
                    a != 0,
                    b != 0,
                    GetLastError()
                );
                if a != 0 && b != 0 {
                    *(watched as *mut u8).add(4096) = 7;
                    *(watched as *mut u8).add(3 * 4096) = 8;
                    println!(
                        "Q10e a write through the watched address is read through the other: {} {}",
                        *(plain as *const u8).add(4096),
                        *(plain as *const u8).add(3 * 4096)
                    );
                    println!(
                        "Q10f GetWriteWatch over the watched AWE region, (error, pages) {:?} (want (0, 2))",
                        ww_count(watched as usize, len, false)
                    );
                    *(plain as *mut u8).add(5 * 4096) = 9;
                    println!(
                        "Q10g after a write through the OTHER address, the watched region says (error, pages) {:?} (2 if only its own writes count, 3 if it sees both)",
                        ww_count(watched as usize, len, false)
                    );
                }
            }
        }
    }
}

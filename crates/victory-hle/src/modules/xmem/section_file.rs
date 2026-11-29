//! Physical pages kept in a file (`VICTORY_SECTION_FILE`, commit1): the PC's commit is charged nothing for them.
//!
//! The title's pages are sections of the page file. Windows charges the commit of such a section where it gets its
//! pages (all at once for `SEC_COMMIT`, page by page for a view of a `SEC_RESERVE` one) and does not give a page back
//! before the whole section goes: a view of a section cannot be decommitted, and resetting or discarding its pages
//! leaves the charge as it is. On the PC that tests this (40 GB of memory, a page file of 16 GB) the 4.4 GB the title's
//! pages come to were a seventh of what the process holds, charged for as long as the process lives, whether the title
//! still maps the pages or freed them long ago.
//!
//! A section made over a file is charged nothing: its pages are the file's, written back there when the system needs
//! the memory (as it would write them to the page file), so the cost of this switch is disk, not commit. The file is a
//! sparse temporary file in the directory the switch names (never the system drive unless it names one there): sparse,
//! so that pages nobody wrote take no room; temporary, so that the system does not hurry to write what the title
//! rewrites every frame; deleted when the section goes. Nothing else changes: the views the title maps, the commit
//! calls (none are made), the guards and the write watch see an ordinary section.
//!
//! `VICTORY_SECTION_FILE=<directory>`: the files are made there. `=1`: in `section-pages` of the cache directory
//! (`VICTORY_CACHE_DIR`), if that is set. Unset or `0`: pagefile-backed sections as before. With `VICTORY_ZEROCOPY` the
//! sections are made whole (the card opens them as one heap, which only a pagefile-backed section can be): the
//! switch gives way.

use super::*;
use std::path::{Path, PathBuf};

/// How a section gets its pages.
#[derive(Clone, Copy, Debug)]
pub(super) enum Backing<'a> {
    /// The page file, committed as the title maps and writes them (`SEC_RESERVE`): the default.
    Reserved,
    /// The page file, all committed at the making (`SEC_COMMIT`): `VICTORY_ZEROCOPY`.
    Whole,
    /// A temporary file in this directory: charged nothing.
    File(&'a Path),
}

/// The directory `VICTORY_SECTION_FILE` and `VICTORY_CACHE_DIR` name for the files, if there is one.
pub(super) fn directory(switch: Option<&str>, cache: Option<&str>) -> Option<PathBuf> {
    let switch = switch?.trim();
    match switch {
        "" | "0" => None,
        "1" => cache
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(|c| Path::new(c).join("section-pages")),
        dir => Some(PathBuf::from(dir)),
    }
}

/// The directory of the files, made and cleaned of what a process that died left (read once).
fn dir() -> Option<&'static Path> {
    static DIR: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
        let switch = victory_gpu::defaults::var("VICTORY_SECTION_FILE").ok();
        let cache = std::env::var("VICTORY_CACHE_DIR").ok();
        if switch.as_deref().is_some_and(|v| v.trim() == "1")
            && cache.as_deref().is_none_or(|c| c.trim().is_empty())
        {
            tracing::warn!(
                "VICTORY_SECTION_FILE=1 needs VICTORY_CACHE_DIR (or a directory as its value): pages stay in the page file"
            );
        }
        let dir = directory(switch.as_deref(), cache.as_deref())?;
        if let Err(error) = std::fs::create_dir_all(&dir) {
            tracing::warn!(dir = %dir.display(), %error, "VICTORY_SECTION_FILE: the directory could not be made: pages stay in the page file");
            return None;
        }
        let gone = clean(&dir);
        tracing::info!(
            dir = %dir.display(),
            gone,
            "physical pages are kept in files there, charged nothing to the PC's commit (VICTORY_SECTION_FILE)"
        );
        Some(dir)
    });
    DIR.as_deref()
}

/// How the sections are made: whole with `VICTORY_ZEROCOPY`, else in files with `VICTORY_SECTION_FILE`, else reserved.
pub(super) fn backing() -> Backing<'static> {
    if section_mb::whole_sections() {
        return Backing::Whole;
    }
    dir().map_or(Backing::Reserved, Backing::File)
}

const PREFIX: &str = "pages-";

/// Deletes the files of earlier processes in `dir` that no process holds (a file held is not deleted: the files are
/// opened without the right to delete them while open). How many went.
fn clean(dir: &Path) -> usize {
    let mine = format!("{PREFIX}{}-", std::process::id());
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.starts_with(PREFIX) && name.ends_with(".tmp") && !name.starts_with(&mine)
        })
        .filter(|e| std::fs::remove_file(e.path()).is_ok())
        .count()
}

/// A section of `bytes` over a new sparse temporary file in `dir`: the section and the file's handle (the file goes
/// when both are closed). `None`: the host would not.
pub(super) fn make(dir: &Path, bytes: usize) -> Option<(HANDLE, HANDLE)> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        CREATE_NEW, CreateFileW, FILE_ATTRIBUTE_TEMPORARY, FILE_FLAG_DELETE_ON_CLOSE,
        FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;
    /// `FSCTL_SET_SPARSE`.
    const SET_SPARSE: u32 = 0x0009_00C4;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let name = format!(
        "{PREFIX}{}-{}.tmp",
        std::process::id(),
        MADE.fetch_add(1, Ordering::Relaxed)
    );
    let path: Vec<u16> = dir
        .join(name)
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    // SAFETY: a NUL-terminated path; the handle is ours. Not shared for deleting: a later process that cleans up
    // after a crash cannot take the file of one alive.
    let file = unsafe {
        CreateFileW(
            path.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            CREATE_NEW,
            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
            std::ptr::null_mut(),
        )
    };
    if file == INVALID_HANDLE_VALUE {
        tracing::warn!(error = %std::io::Error::last_os_error(), "VICTORY_SECTION_FILE: the file could not be made");
        return None;
    }
    let mut returned = 0u32;
    // SAFETY: our handle; no buffers. (Sparse, so that the pages nobody wrote take no room; a file system that cannot
    // is no worse than a full one.)
    unsafe {
        DeviceIoControl(
            file,
            SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    // SAFETY: our file; the mapping makes it `bytes` long.
    let section = unsafe {
        CreateFileMappingW(
            file,
            std::ptr::null(),
            PAGE_READWRITE,
            (bytes as u64 >> 32) as u32,
            bytes as u32,
            std::ptr::null(),
        )
    };
    if section.is_null() {
        tracing::warn!(bytes, error = %std::io::Error::last_os_error(), "VICTORY_SECTION_FILE: the section over the file could not be made");
        // SAFETY: our handle.
        unsafe { CloseHandle(file) };
        return None;
    }
    Some((section, file))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, MEM_RESET};

    #[test]
    fn the_directory_comes_from_the_switch_and_never_from_nowhere() {
        let cache = Some(r"G:\cache");
        assert_eq!(directory(None, cache), None);
        assert_eq!(directory(Some(""), cache), None);
        assert_eq!(directory(Some("0"), cache), None);
        assert_eq!(directory(Some("1"), None), None);
        assert_eq!(directory(Some("1"), Some(" ")), None);
        assert_eq!(
            directory(Some("1"), cache),
            Some(Path::new(r"G:\cache").join("section-pages"))
        );
        assert_eq!(
            directory(Some(r" G:\pages "), cache),
            Some(PathBuf::from(r"G:\pages"))
        );
    }

    /// The commit the PC has charged, in bytes.
    fn committed() -> u64 {
        victory_gpu::commit::system().0
    }

    const MB: u64 = 1 << 20;

    /// A directory of its own for the files of a test.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "victory-section-file-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("a directory for the files");
        dir
    }

    /// Runs `body` (the test `name` of this module) alone in a process of its own, as `xmem::tests::alone` does for
    /// the tests that need the process to themselves: here the PC's commit is measured, and the tests of the suite
    /// that run beside this one allocate.
    fn alone(name: &str, body: fn()) {
        use std::io::Read;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};
        const KEY: &str = "VICTORY_TEST_ALONE_SECTION_FILE";
        if std::env::var_os(KEY).is_some_and(|v| v == name) {
            return body();
        }
        let path = module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, rest)| rest);
        let mut child = Command::new(std::env::current_exe().expect("the test program's path"))
            .args([
                format!("{path}::{name}").as_str(),
                "--exact",
                "--test-threads=1",
                "--nocapture",
            ])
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
        let limit = Instant::now() + Duration::from_secs(300);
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
        let (out, err) = (
            out.join().unwrap_or_default(),
            err.join().unwrap_or_default(),
        );
        let passed = status.is_some_and(|s| s.success()) && out.contains("1 passed");
        let how = if status.is_none() {
            String::from("killed after 300 s")
        } else {
            format!("{status:?}")
        };
        assert!(passed, "{name} alone: {how}\n{out}\n{err}");
    }

    /// The pattern of a page of a title buffer.
    fn fill(page: usize, k: usize) -> u8 {
        (page.wrapping_mul(31) ^ k.wrapping_mul(7) ^ 0x5a) as u8
    }

    /// What a title does with its pool, in small: a section of `total` pages, its pages mapped over a reservation in
    /// runs scattered all through it (a quarter of the pages in all), each written through the view, read back through a
    /// second address of the same pages (the GPU's page mappings) and through a view of our own, unmapped and mapped
    /// again at another address. Returns what the PC's commit rose by when the section was made and when the pages
    /// were mapped and written, in bytes, and the pages touched.
    fn pattern(backing: Backing<'_>, total: usize) -> (u64, u64, usize) {
        let before = committed();
        let first =
            section_mb::allocate_physical_with(total, usize::MAX, backing).expect("a section");
        let pages: Vec<usize> = (0..total).map(|k| first + k * FRAMES).collect();
        let made = committed().saturating_sub(before);
        let kind = {
            let table = page_table();
            table.pages[&pages[0]].section.kind()
        };

        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            total * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        let alias = XMemVirtualAlloc(
            std::ptr::null_mut(),
            total * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null() && !alias.is_null());
        // Runs of 4 pages every 16: a quarter of the pool.
        let runs: Vec<usize> = (0..total / 16).map(|r| r * 16).collect();
        let touched = runs.len() * 4;
        for &run in &runs {
            let to = at.wrapping_byte_add(run * PAGE);
            assert_eq!(
                XMemMapPhysicalPages(to, 4, pages[run..].as_ptr()),
                to,
                "run {run} mapped"
            );
            for k in 0..4 {
                // SAFETY: mapped read-write just now: one byte in the first and last words of each page.
                unsafe {
                    let page = to.cast::<u8>().add(k * PAGE);
                    page.write(fill(run + k, 1));
                    page.add(PAGE - 1).write(fill(run + k, 2));
                }
            }
        }
        let after = committed().saturating_sub(before);
        // The same pages at another address: what was written is there.
        for &run in runs.iter().step_by(37) {
            let to = alias.wrapping_byte_add(run * PAGE);
            assert_eq!(XMemMapPhysicalPages(to, 4, pages[run..].as_ptr()), to);
            for k in 0..4 {
                // SAFETY: mapped read-write just now.
                unsafe {
                    let page = to.cast::<u8>().add(k * PAGE);
                    assert_eq!(
                        (page.read(), page.add(PAGE - 1).read()),
                        (fill(run + k, 1), fill(run + k, 2)),
                        "page {}",
                        run + k
                    );
                }
            }
        }
        // Written beside the title's mapping (DirectStorage's way), then read through the title's view.
        let direct = runs[runs.len() / 2] + 1;
        assert!(write_physical(&pages[direct..direct + 1], 5, &[0xc3, 0x3c]));
        // SAFETY: mapped above.
        unsafe {
            let page = at.cast::<u8>().add(direct * PAGE);
            assert_eq!((page.add(5).read(), page.add(6).read()), (0xc3, 0x3c));
        }
        // Unmapped, nothing is lost: another address shows the same bytes.
        let moved = alias.wrapping_byte_add(runs[3] * PAGE);
        assert_eq!(
            XMemMapPhysicalPages(at.wrapping_byte_add(runs[3] * PAGE), 4, std::ptr::null()),
            at.wrapping_byte_add(runs[3] * PAGE)
        );
        assert_eq!(
            XMemMapPhysicalPages(moved, 4, pages[runs[3]..].as_ptr()),
            moved
        );
        // SAFETY: mapped read-write.
        unsafe { assert_eq!(moved.cast::<u8>().read(), fill(runs[3], 1)) };
        // A page of the section not mapped anywhere, never written: zeros, as the title is promised.
        let untouched = pages[5];
        {
            let slice = page_table().pages[&untouched].clone();
            assert!(
                View::map(&slice, 1)
                    .expect("a view")
                    .bytes()
                    .iter()
                    .all(|&b| b == 0)
            );
        }

        for p in [at, alias] {
            assert_eq!(XMemMapPhysicalPages(p, total, std::ptr::null()), p);
        }
        assert_eq!(XMemFreePhysicalPages(total, pages.as_ptr()), 1);
        // Counted as asked, and gone when the pages went.
        let counted = victory_gpu::commit::charged();
        assert_eq!(
            counted, 0,
            "nothing of this section is charged any more (kind {kind})"
        );
        (made, after, touched)
    }

    /// The commit the three kinds of section charge for the same pattern. In a process of its own (the PC's commit is
    /// system-wide). The reserved section charges what the title touched (the pages its views show) and not its size;
    /// the whole one its size; the one over a file nothing. A request of 2 GiB, a quarter of it touched.
    #[test]
    fn a_section_over_a_file_is_charged_no_commit_and_holds_the_same_bytes() {
        alone(
            "a_section_over_a_file_is_charged_no_commit_and_holds_the_same_bytes",
            || {
                const TOTAL: usize = 32 * 1024; // 2 GiB of 64 KiB pages
                const TOLERANCE: u64 = 300 * MB;
                let size = (TOTAL * PAGE) as u64;
                let dir = scratch("pattern");
                // (The first section of a process makes the tables of the runtime and the GPU side: not counted.)
                pattern(Backing::Reserved, 64);
                let (reserved_made, reserved_touched, pages) = pattern(Backing::Reserved, TOTAL);
                let touched = (pages * PAGE) as u64;
                let (file_made, file_touched, _) = pattern(Backing::File(&dir), TOTAL);
                let (whole_made, ..) = pattern(Backing::Whole, TOTAL);
                eprintln!(
                    "commit charged (MB): reserved made {} touched {}; file made {} touched {}; whole made {}; touched bytes {}",
                    reserved_made / MB,
                    reserved_touched / MB,
                    file_made / MB,
                    file_touched / MB,
                    whole_made / MB,
                    touched / MB
                );
                assert!(
                    reserved_made < TOLERANCE,
                    "a reserved section charges nothing when made"
                );
                assert!(
                    reserved_touched.abs_diff(touched) < TOLERANCE,
                    "it charges what is touched: {} MB against {} MB",
                    reserved_touched / MB,
                    touched / MB
                );
                assert!(
                    file_made < TOLERANCE && file_touched < TOLERANCE,
                    "a section over a file charges nothing: {} MB",
                    file_touched / MB
                );
                assert!(
                    file_touched + touched / 2 < reserved_touched + TOLERANCE,
                    "and less than the reserved one for the same pages"
                );
                assert!(
                    whole_made + TOLERANCE > size,
                    "a whole section charges its size when made: {} MB",
                    whole_made / MB
                );
                let left = std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0);
                assert_eq!(left, 0, "the files went with their sections");
                let _ = std::fs::remove_dir_all(&dir);
            },
        );
    }

    /// What can give commit back, measured: a private block's decommit does; resetting or discarding its pages does
    /// not; and no page of a section can be decommitted through a view of it (a section keeps what it was charged
    /// until it goes). This is why the cuts are file-backed sections and smaller sections, not a reset or a decommit.
    #[test]
    fn only_a_decommit_of_private_memory_gives_commit_back_and_a_section_view_cannot_be_decommitted()
     {
        use windows_sys::Win32::System::Memory::DiscardVirtualMemory;
        alone(
            "only_a_decommit_of_private_memory_gives_commit_back_and_a_section_view_cannot_be_decommitted",
            || {
                const BLOCK: usize = 512 << 20;
                const TOLERANCE: u64 = 200 * MB;
                let before = committed();
                // SAFETY: a fresh block of our own.
                let block = unsafe {
                    VirtualAlloc(
                        std::ptr::null(),
                        BLOCK,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                };
                assert!(!block.is_null());
                // SAFETY: committed read-write.
                unsafe { block.cast::<u8>().write_bytes(1, BLOCK) };
                let charged = committed().saturating_sub(before);
                eprintln!(
                    "commit probe: before {} MB, after {} MB; process private {} MB",
                    before / MB,
                    committed() / MB,
                    victory_gpu::commit::process().0 / MB
                );
                assert!(
                    charged + TOLERANCE > BLOCK as u64,
                    "committed: {} MB",
                    charged / MB
                );
                // SAFETY: our block.
                unsafe {
                    assert!(!VirtualAlloc(block, BLOCK, MEM_RESET, PAGE_READWRITE).is_null());
                    assert_eq!(DiscardVirtualMemory(block, BLOCK), 0);
                }
                let after_reset = committed().saturating_sub(before);
                assert!(
                    after_reset + TOLERANCE > BLOCK as u64,
                    "reset and discarded, still charged: {} MB",
                    after_reset / MB
                );
                // SAFETY: our block.
                assert_ne!(unsafe { VirtualFree(block, BLOCK, MEM_DECOMMIT) }, 0);
                let after_decommit = committed().saturating_sub(before);
                assert!(
                    after_decommit < TOLERANCE,
                    "decommitted, given back: {} MB",
                    after_decommit / MB
                );
                // SAFETY: our block.
                unsafe { VirtualFree(block, 0, MEM_RELEASE) };

                // A reserved section, a view of it committed: the pages cannot be decommitted.
                let pages = section_mb::allocate_physical_with(1024, usize::MAX, Backing::Reserved)
                    .expect("a section");
                let slice = page_table().pages[&pages].clone();
                let before = committed();
                let mut view = View::map(&slice, 512).expect("a view, committed");
                view.bytes().fill(2);
                let charged = committed().saturating_sub(before);
                assert!(
                    charged + TOLERANCE > 32 * MB && charged < 32 * MB + TOLERANCE,
                    "512 pages committed: {} MB",
                    charged / MB
                );
                // SAFETY: a view of ours.
                let refused = unsafe { VirtualFree(view.at.Value, 64 << 10, MEM_DECOMMIT) } == 0;
                let kept = committed().saturating_sub(before);
                assert!(
                    refused && kept + TOLERANCE > 32 * MB,
                    "a section's page stays charged: refused {refused}, {} MB",
                    kept / MB
                );
                drop(view);
                assert_eq!(
                    XMemFreePhysicalPages(
                        1024,
                        (0..1024)
                            .map(|k| pages + k * FRAMES)
                            .collect::<Vec<_>>()
                            .as_ptr()
                    ),
                    1
                );
            },
        );
    }

    /// TEMPORARY probe: what the PC's commit does when a section of the page file is made, mapped and committed.
    #[test]
    fn commit_probe_temporary() {
        alone("commit_probe_temporary", || {
            use windows_sys::Win32::System::Memory::{
                FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
            };
            let mut report = String::new();
            let at = |what: &str, since: u64, report: &mut String| {
                let a = committed().saturating_sub(since) / MB;
                std::thread::sleep(std::time::Duration::from_millis(300));
                let b = committed().saturating_sub(since) / MB;
                report.push_str(&format!(
                    "{what}: {a} MB, after 300 ms {b} MB
"
                ));
            };
            for size_mb in [256usize, 1024, 2048] {
                for kind in [SEC_RESERVE, SEC_COMMIT] {
                    let size = size_mb << 20;
                    let before = committed();
                    // SAFETY: plain sections of our own.
                    let section = unsafe {
                        CreateFileMappingW(
                            INVALID_HANDLE_VALUE,
                            std::ptr::null(),
                            PAGE_READWRITE | kind,
                            (size as u64 >> 32) as u32,
                            size as u32,
                            std::ptr::null(),
                        )
                    };
                    assert!(!section.is_null());
                    let name = if kind == SEC_RESERVE {
                        "reserve"
                    } else {
                        "commit"
                    };
                    at(&format!("{size_mb} MB {name} made"), before, &mut report);
                    // SAFETY: a view of the section, committed in part, unmapped.
                    unsafe {
                        let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, size).Value;
                        at(&format!("{size_mb} MB {name} mapped"), before, &mut report);
                        if kind == SEC_RESERVE {
                            VirtualAlloc(view, size / 4, MEM_COMMIT, PAGE_READWRITE);
                            at(
                                &format!("{size_mb} MB {name} a quarter committed"),
                                before,
                                &mut report,
                            );
                        }
                        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
                        CloseHandle(section);
                    }
                    at(&format!("{size_mb} MB {name} closed"), before, &mut report);
                }
            }
            panic!(
                "PROBE
{report}"
            );
        });
    }
}

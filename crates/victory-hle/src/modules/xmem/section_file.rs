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

    /// The commit the PC has charged, in bytes: the median of five looks, so that a burst of the runner's own does not
    /// move it.
    fn committed() -> u64 {
        let mut looks: Vec<u64> = (0..5)
            .map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(15));
                victory_gpu::commit::system().0
            })
            .collect();
        looks.sort_unstable();
        looks[2]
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

    /// The pattern of a page of a title buffer.
    fn fill(page: usize, k: usize) -> u8 {
        (page.wrapping_mul(31) ^ k.wrapping_mul(7) ^ 0x5a) as u8
    }

    /// What a title does with its pool, in small: a section of `total` pages (a multiple of 16), its pages mapped over a
    /// reservation in runs of four, one in every sixteen (a quarter of the pool), each written through the view, read
    /// back through a second address of the same pages (the GPU's page mappings) and through a view of our own, unmapped
    /// and mapped again at another address, written beside the view (DirectStorage's way) and read through it. When the
    /// pages go the section must close. Returns what `measure` said (the PC's commit, if it is asked for) after the
    /// section was made and after the pages were mapped and written, and the pages touched.
    fn pattern(backing: Backing<'_>, total: usize, measure: fn() -> u64) -> (u64, u64, usize) {
        let before = measure();
        let first =
            section_mb::allocate_physical_with(total, usize::MAX, backing).expect("a section");
        let pages: Vec<usize> = (0..total).map(|k| first + k * FRAMES).collect();
        let made = measure().saturating_sub(before);
        let (weak, kind) = {
            let table = page_table();
            let section = &table.pages[&pages[0]].section;
            (Arc::downgrade(section), section.kind())
        };
        let want = match backing {
            Backing::Reserved => victory_gpu::commit::RESERVED,
            Backing::Whole => victory_gpu::commit::WHOLE,
            Backing::File(_) => victory_gpu::commit::FILE,
        };
        assert_eq!(kind, want, "the section is made as asked");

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
        let after = measure().saturating_sub(before);
        // The same pages at another address: what was written is there.
        for &run in runs.iter().step_by(7) {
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
        // Written beside the title's mapping, then read through the title's view.
        let direct = runs[runs.len() / 2] + 1;
        assert!(write_physical(&pages[direct..direct + 1], 5, &[0xc3, 0x3c]));
        // SAFETY: mapped above.
        unsafe {
            let page = at.cast::<u8>().add(direct * PAGE);
            assert_eq!((page.add(5).read(), page.add(6).read()), (0xc3, 0x3c));
        }
        // Unmapped, nothing is lost: another address shows the same bytes (a run the alias did not map above).
        let one = runs
            .iter()
            .position(|r| r % (7 * 16) != 0 && *r != direct - 1)
            .expect("a run");
        let from = at.wrapping_byte_add(runs[one] * PAGE);
        let moved = alias.wrapping_byte_add(runs[one] * PAGE);
        assert_eq!(XMemMapPhysicalPages(from, 4, std::ptr::null()), from);
        assert_eq!(
            XMemMapPhysicalPages(moved, 4, pages[runs[one]..].as_ptr()),
            moved
        );
        // SAFETY: mapped read-write.
        unsafe { assert_eq!(moved.cast::<u8>().read(), fill(runs[one], 1)) };
        // A page of the section not mapped anywhere, never written: zeros, as the title is promised.
        {
            let slice = page_table().pages[&pages[5]].clone();
            let mut view = View::map(&slice, 1).expect("a view");
            assert!(view.bytes().iter().all(|&b| b == 0));
        }

        for p in [at, alias] {
            assert_eq!(XMemMapPhysicalPages(p, total, std::ptr::null()), p);
        }
        assert_eq!(XMemFreePhysicalPages(total, pages.as_ptr()), 1);
        assert!(
            weak.upgrade().is_none(),
            "the section closed with its last page"
        );
        (made, after, touched)
    }

    /// Reserved, whole and over a file, the same mapping pattern: every byte is where it was put, in each, and the
    /// files go with their sections.
    #[test]
    fn a_section_over_a_file_holds_the_bytes_a_reserved_one_does() {
        let dir = scratch("bytes");
        for backing in [Backing::Reserved, Backing::Whole, Backing::File(&dir)] {
            pattern(backing, 512, || 0);
        }
        let left = std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0);
        assert_eq!(left, 0, "the files went with their sections");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pool made over a file is cleaned of what a process left, and not of a file in use.
    #[test]
    fn the_files_of_a_process_that_is_gone_are_cleaned_and_those_in_use_stay() {
        let dir = scratch("clean");
        let stale = dir.join(format!("{PREFIX}0-9.tmp"));
        std::fs::write(&stale, b"left behind").expect("a stale file");
        let other = dir.join("notes.txt");
        std::fs::write(&other, b"not ours").expect("another file");
        let (section, file) = make(&dir, 4 * PAGE).expect("a section over a file");
        assert_eq!(clean(&dir), 1, "only the stale file went");
        assert!(!stale.exists() && other.exists());
        assert_eq!(std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0), 2);
        // SAFETY: our handles.
        unsafe {
            CloseHandle(section);
            CloseHandle(file);
        }
        assert_eq!(
            std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0),
            1,
            "the file went with its section"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The commit the three kinds of section charge for the same pattern. Run alone and one at a time (the PC's commit
    /// is system-wide: the suite's other tests allocate beside any test that measures it): the job `commit-charge` of
    /// the workflow runs it with `--ignored --nocapture --test-threads=1`. The reserved section charges what is
    /// committed in it and not its size; the whole one its size; the one over a file nothing. A request of 2 GiB, a
    /// quarter of it mapped and written.
    #[test]
    #[ignore = "measures the PC's commit: run alone (job commit-charge)"]
    fn commit_charge_of_a_reserved_a_whole_and_a_file_section_for_one_mapping_pattern() {
        const TOTAL: usize = 32 * 1024; // 2 GiB of 64 KiB pages
        const TOLERANCE: u64 = 300 * MB;
        let size = (TOTAL * PAGE) as u64;
        let dir = scratch("pattern");
        // (The first section of a process makes the tables of the runtime and the GPU side: not counted.)
        pattern(Backing::Reserved, 64, committed);
        let (reserved_made, reserved_after, pages) = pattern(Backing::Reserved, TOTAL, committed);
        let touched = (pages * PAGE) as u64;
        let (file_made, file_after, _) = pattern(Backing::File(&dir), TOTAL, committed);
        let (whole_made, ..) = pattern(Backing::Whole, TOTAL, committed);
        eprintln!(
            "commit charged (MB), 2048 MB of pages, {} MB mapped and written: reserved made {} then {}; file made {} then {}; whole made {}",
            touched / MB,
            reserved_made / MB,
            reserved_after / MB,
            file_made / MB,
            file_after / MB,
            whole_made / MB
        );
        assert_eq!(
            victory_gpu::commit::charged(),
            0,
            "the sections' own count is back to nothing"
        );
        assert!(
            reserved_made < TOLERANCE,
            "a reserved section charges nothing when made: {} MB",
            reserved_made / MB
        );
        assert!(
            reserved_after.abs_diff(touched) < TOLERANCE,
            "it charges what is mapped and written: {} MB against {} MB",
            reserved_after / MB,
            touched / MB
        );
        assert!(
            file_made < TOLERANCE && file_after < TOLERANCE,
            "a section over a file charges nothing: {} MB",
            file_after / MB
        );
        assert!(
            whole_made + TOLERANCE > size,
            "a whole section charges its size when made: {} MB",
            whole_made / MB
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What can give commit back, measured: a private block's decommit does; resetting or discarding its pages does
    /// not; and no page of a section can be decommitted through a view of it (a section keeps what it was charged
    /// until it goes). This is why the cuts are file-backed sections and smaller sections, not a reset or a decommit.
    /// Alone, as the test above.
    #[test]
    #[ignore = "measures the PC's commit: run alone (job commit-charge)"]
    fn commit_charge_is_given_back_by_a_decommit_of_private_memory_and_not_by_a_section_view() {
        use windows_sys::Win32::System::Memory::DiscardVirtualMemory;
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
        eprintln!(
            "commit charged (MB), a private block of 512 MB: committed {}, reset and discarded {}, decommitted {}",
            charged / MB,
            after_reset / MB,
            after_decommit / MB
        );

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
        eprintln!(
            "commit charged (MB), 32 MB of a reserved section committed through a view: {}, a decommit of one page of the view refused {refused}, charged after it {}",
            charged / MB,
            kept / MB
        );
        assert!(
            refused && kept + TOLERANCE > 32 * MB,
            "a section's page stays charged: refused {refused}, {} MB",
            kept / MB
        );
        drop(view);
        drop(slice);
        let all: Vec<usize> = (0..1024).map(|k| pages + k * FRAMES).collect();
        assert_eq!(XMemFreePhysicalPages(1024, all.as_ptr()), 1);
    }
}

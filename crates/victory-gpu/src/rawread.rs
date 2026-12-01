//! Reads and writes of title memory in place that hold no lock of the runtime's mappings (RAWREAD1).
//!
//! A `committed(...)` check followed by a raw read or write is a time-of-check / time-of-use race: the title
//! unmaps and remaps its views at any moment (the access violation of CRASH52 was this, in a reader that did hold
//! the lock, while the title's unmap was handed to a worker). The readers that take the lock
//! (`watch::title_memory_reading_of`) are covered by the unmap finisher; the ones here take none, and an
//! address the title let go of between the check and the read faults in our own code.
//!
//! What they do instead is the copy of [`crate::safecopy`]: one `rep movsb` whose fault our handler turns into a
//! failed copy (the kernel's `ReadProcessMemory` with `VICTORY_SAFE_COPY=0`). The check stays where it decided
//! something (all of a range or none of it), so the cost over the raw read is the copy's own: a few ns.
//!
//! `VICTORY_SAFE_READ=0` goes back to the raw reads (default on). A counter by site (`line`): how many reads were
//! made, how many the check refused (as before), and how many the check let through and the read then found
//! not there, which are the faults the raw read would have taken.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The places that read or write title memory in place without the readers' lock (the diagnostics' only in that
/// build).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
#[repr(usize)]
pub(crate) enum Site {
    /// `CopyMemoryToMemoryX` at submission (`list.rs`), the largest window: the whole copy.
    ListCopy,
    /// `VICTORY_LUX`: the constants of the lux program.
    Lux,
    /// `VICTORY_EXPOSURE_BIAS`: the limits of the exposure value.
    Exposure,
    /// `VICTORY_EXPOSURE_RATE`: the step of the exposure's adaptation.
    ExposureRate,
    /// `VICTORY_EXPOSURE_TRACE`: the traced dwords.
    ExposureTrace,
    /// A read-back landing in the title's memory after a list ran (`host/landing.rs`).
    ReadBack,
    /// The occlusion counts read in place after they landed.
    Occlusion,
    /// The geometry descriptions of the title's structure builder calls (`bvhcalls.rs`, the title's own thread).
    Bvh,
    /// Diagnostics: the constants listed for `VICTORY_CAPTURE_CBV`.
    DiagConstants,
    /// Diagnostics: the words of a view that a census describes.
    DiagView,
    /// Diagnostics: the buffers a dump writes out.
    DiagDump,
}

const NAMES: [&str; 11] = [
    "list copy",
    "lux",
    "exposure",
    "exposure rate",
    "exposure trace",
    "read-back",
    "occlusion",
    "bvh calls",
    "diag constants",
    "diag view",
    "diag dump",
];

/// By site: reads made, asked and turned down by the check, reads that failed after it.
static COUNTS: [[AtomicU64; 3]; NAMES.len()] =
    [const { [const { AtomicU64::new(0) }; 3] }; NAMES.len()];
const READS: usize = 0;
const SKIPPED: usize = 1;
const RACED: usize = 2;

/// Whether reads go through the guarded copy (default); `VICTORY_SAFE_READ=0`: raw, as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SAFE_READ").is_none_or(|v| v != "0"))
}

fn count(site: Site, what: usize) {
    COUNTS[site as usize][what].fetch_add(1, Relaxed);
}

/// What the counters of `site` hold now: reads, skipped by the check, failed after it.
#[cfg(test)]
pub(crate) fn counts(site: Site) -> [u64; 3] {
    COUNTS[site as usize].each_ref().map(|c| c.load(Relaxed))
}

/// [`crate::texture::committed`] for a site: the check that decides whether the read is made at all (all of a
/// range or none of it). A refusal is counted.
pub(crate) fn committed(site: Site, at: usize, len: usize) -> bool {
    let there = crate::texture::committed(at as *const u8, len);
    if !there {
        count(site, SKIPPED);
    }
    there
}

/// Copies `len` bytes from `src` to `dst`, one of them title memory (the other ours), false if a page of either is
/// not there. With the switch off, the raw copy.
fn guarded(site: Site, dst: *mut u8, src: *const u8, len: usize, title_dst: bool) -> bool {
    count(site, READS);
    if len == 0 {
        return true;
    }
    if !title_dst {
        crate::zcwrite::reading(site, src as usize, src as usize + len);
    } else {
        crate::zcwrite::landing_write(site, dst as usize, dst as usize + len);
    }
    if !on() {
        // SAFETY: the raw read of before; the caller's check is all that stands behind it.
        unsafe { std::ptr::copy(src, dst, len) };
        return true;
    }
    let whole = if crate::safecopy::on() {
        // SAFETY: a page of title memory that is not there fails the copy; the other side is ours.
        unsafe { crate::safecopy::copy(dst, src, len) }
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if title_dst {
            // The kernel writes the destination: it must not be guarded.
            crate::watch::writing(dst as usize, len);
        }
        let mut done = 0;
        // SAFETY: the kernel checks both sides.
        unsafe {
            ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0
        }
    };
    if !whole {
        count(site, RACED);
    }
    whole
}

/// Reads the bytes of title memory at `at` into `out`; false if a page of them is not there (`out` then holds
/// some of them).
pub(crate) fn read(site: Site, at: usize, out: &mut [u8]) -> bool {
    guarded(site, out.as_mut_ptr(), at as *const u8, out.len(), false)
}

/// The `n` values of type `T` (plain data: any bytes are one) at `at`, if all of them are there.
pub(crate) fn read_array<T: Copy + Default>(site: Site, at: usize, n: usize) -> Option<Vec<T>> {
    let mut values = vec![T::default(); n];
    // SAFETY: `n` values of plain data, viewed as their bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), n * size_of::<T>())
    };
    read(site, at, bytes).then_some(values)
}

/// The dword at `at`, if it is there.
pub(crate) fn read_u32(site: Site, at: usize) -> Option<u32> {
    let mut word = [0u8; 4];
    read(site, at, &mut word).then(|| u32::from_le_bytes(word))
}

/// Writes `bytes` into title memory at `at`; false if a page of them is not there or not writable (some of them
/// may have been written).
pub(crate) fn write(site: Site, at: usize, bytes: &[u8]) -> bool {
    guarded(site, at as *mut u8, bytes.as_ptr(), bytes.len(), true)
}

/// Copies `len` bytes inside title memory (as `memmove` does), if all of both ranges are there.
pub(crate) fn copy(site: Site, dst: usize, src: usize, len: usize) -> bool {
    if len > 0 && dst.abs_diff(src) < len {
        // A forward copy would write what it has yet to read: by way of a buffer of ours.
        let mut bytes = vec![0u8; len];
        return read(site, src, &mut bytes) && {
            // (One operation: the read counted it.)
            COUNTS[site as usize][READS].fetch_sub(1, Relaxed);
            write(site, dst, &bytes)
        };
    }
    guarded(site, dst as *mut u8, src as *const u8, len, true)
}

/// The line of the counters (by the meter, every few seconds): per site the reads since the last line, over how many
/// seconds, and the totals; nothing while no site has read.
pub(crate) fn line() {
    static LAST: std::sync::Mutex<Option<(std::time::Instant, [[u64; 3]; NAMES.len()])>> =
        std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (since, before) =
        last.get_or_insert_with(|| (std::time::Instant::now(), [[0; 3]; NAMES.len()]));
    let secs = since.elapsed().as_secs_f64().max(0.001);
    let mut text = String::new();
    let mut any = false;
    for (i, name) in NAMES.iter().enumerate() {
        let now = COUNTS[i].each_ref().map(|c| c.load(Relaxed));
        if now == [0; 3] {
            continue;
        }
        any = true;
        let window = [0, 1, 2].map(|k| now[k] - before[i][k]);
        before[i] = now;
        use std::fmt::Write;
        let _ = write!(
            text,
            "; {name}: {:.1} reads a second ({} in all), {} not committed at the check (as before: left alone), {} failed in the read after it (a raw read would have faulted; {} in the last {secs:.0} s)",
            window[READS] as f64 / secs,
            now[READS],
            now[SKIPPED],
            now[RACED],
            window[RACED]
        );
    }
    *since = std::time::Instant::now();
    if any {
        tracing::info!(
            target: "victory_gpu::host",
            "title memory read in place without the mapping lock (VICTORY_SAFE_READ={}: {}){text}",
            u8::from(on()),
            if on() { "through the guarded copy, which fails instead of faulting" } else { "raw, as before" }
        );
    }
}

/// Placeholders for the tests of the sites: pages of address space reserved and not committed, as the title's
/// unmapped views are, or committed ones that can be taken away.
#[cfg(test)]
pub(crate) mod placeholder {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree,
    };

    pub(crate) const PAGE: usize = 4096;

    /// Pages of address space: reserved only (a placeholder, as the title's unmapped views are), or committed.
    pub(crate) struct Region(pub(crate) usize);

    impl Region {
        /// `pages` pages, none of them committed.
        pub(crate) fn reserved(pages: usize) -> Region {
            // SAFETY: plain reservation.
            let at =
                unsafe { VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!at.is_null());
            Region(at as usize)
        }

        /// `pages` pages of readable, writable memory holding `byte`.
        pub(crate) fn committed(pages: usize, byte: u8) -> Region {
            // SAFETY: plain allocation.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            assert!(!at.is_null());
            // SAFETY: the allocation.
            unsafe { std::ptr::write_bytes(at.cast::<u8>(), byte, pages * PAGE) };
            Region(at as usize)
        }

        /// Takes the page `index` away again, as the title's unmap does between a check and a read.
        pub(crate) fn decommit(&self, index: usize) {
            // SAFETY: a page of the allocation.
            assert_ne!(
                unsafe { VirtualFree((self.0 + index * PAGE) as *mut _, PAGE, MEM_DECOMMIT) },
                0
            );
        }

        /// Makes the page `index` of a reserved region memory.
        pub(crate) fn commit(&self, index: usize) {
            // SAFETY: a page of the allocation.
            assert!(
                !unsafe {
                    VirtualAlloc(
                        (self.0 + index * PAGE) as *mut _,
                        PAGE,
                        MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                }
                .is_null()
            );
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::placeholder::{PAGE, Region};
    use super::*;

    /// The tests that count hold this, the counters being the process's.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn every_site_reads_a_placeholder_without_faulting() {
        assert!(on());
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let placeholder = Region::reserved(4);
        for site in [
            Site::ListCopy,
            Site::Lux,
            Site::Exposure,
            Site::ExposureRate,
            Site::ExposureTrace,
            Site::ReadBack,
            Site::Occlusion,
            Site::Bvh,
            Site::DiagConstants,
            Site::DiagView,
            Site::DiagDump,
        ] {
            let before = counts(site);
            let mut out = [0xA5u8; 64];
            assert!(!read(site, placeholder.0 + 100, &mut out), "{site:?}");
            assert!(read_array::<u32>(site, placeholder.0, 3).is_none());
            assert!(read_u32(site, placeholder.0 + PAGE).is_none());
            assert!(!write(site, placeholder.0 + 2 * PAGE, &[1, 2, 3]));
            assert!(!copy(site, placeholder.0, placeholder.0 + 3 * PAGE, 16));
            // And the check says no, which is counted.
            assert!(!committed(site, placeholder.0, 8));
            let after = counts(site);
            assert!(
                after[RACED] >= before[RACED] + 5,
                "{site:?}: {before:?} {after:?}"
            );
            assert!(after[SKIPPED] > before[SKIPPED]);
        }
    }

    #[test]
    fn a_page_taken_away_after_the_check_fails_the_read_and_is_counted() {
        assert!(on());
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let memory = Region::committed(3, 7);
        assert!(committed(Site::DiagDump, memory.0, 3 * PAGE));
        let before = counts(Site::DiagDump);
        // The title unmaps the middle page between the check and the read.
        memory.decommit(1);
        let mut out = vec![0u8; 3 * PAGE];
        assert!(!read(Site::DiagDump, memory.0, &mut out));
        let after = counts(Site::DiagDump);
        assert_eq!(after[READS], before[READS] + 1);
        assert_eq!(after[RACED], before[RACED] + 1);
        // What is there still reads, and writes.
        let mut word = [0u8; 4];
        assert!(read(Site::DiagDump, memory.0 + 2 * PAGE, &mut word));
        assert_eq!(word, [7; 4]);
        assert!(write(Site::DiagDump, memory.0 + 2 * PAGE, &[1, 2, 3, 4]));
        assert_eq!(
            read_u32(Site::DiagDump, memory.0 + 2 * PAGE),
            Some(0x0403_0201)
        );
        memory.commit(1);
        assert!(read(Site::DiagDump, memory.0, &mut out));
    }

    #[test]
    fn copies_inside_title_memory_as_memmove_does() {
        assert!(on());
        let memory = Region::committed(2, 0);
        let pattern: Vec<u8> = (0..PAGE).map(|i| (i * 7 + 3) as u8).collect();
        assert!(write(Site::ListCopy, memory.0, &pattern));
        // Apart.
        assert!(copy(Site::ListCopy, memory.0 + PAGE, memory.0, PAGE));
        assert_eq!(
            read_array::<u8>(Site::ListCopy, memory.0 + PAGE, PAGE).unwrap(),
            pattern
        );
        // Overlapping, both ways.
        assert!(copy(Site::ListCopy, memory.0 + 100, memory.0, 1000));
        let mut want = pattern.clone();
        want.copy_within(0..1000, 100);
        assert_eq!(
            read_array::<u8>(Site::ListCopy, memory.0, 1100).unwrap(),
            want[..1100]
        );
        assert!(copy(Site::ListCopy, memory.0, memory.0 + 50, 800));
        want.copy_within(50..850, 0);
        assert_eq!(
            read_array::<u8>(Site::ListCopy, memory.0, 900).unwrap(),
            want[..900]
        );
        // A copy to a page that is not there fails, and leaves the source alone.
        memory.decommit(1);
        assert!(!copy(Site::ListCopy, memory.0 + PAGE - 8, memory.0, 64));
        assert!(copy(Site::ListCopy, memory.0 + 4, memory.0, 0));
    }

    #[test]
    fn the_line_names_the_sites_that_read() {
        // Counted by the tests above (or not, alone): the line is only text, and must not fail either way.
        line();
        line();
    }
}

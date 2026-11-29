//! What the title's physical-page sections charge to the PC's commit, and the `memory, commit` line (diagnostics)
//! that puts it beside what the PC says it has committed (commit1).
//!
//! Windows counts the commit of a pagefile-backed section where the section gets its pages: all of them when it is
//! made `SEC_COMMIT`, or page by page when a view of a `SEC_RESERVE` section is committed (`VirtualAlloc`), and
//! never gives it back before the section goes: a view of a section cannot be decommitted. A section backed by a
//! file (`VICTORY_SECTION_FILE`) is charged nothing: its pages are the file's. The runtime (`xmem`) tells the sizes
//! here; the census line reads them with the system's own numbers, so that one log says how much of the PC's
//! commit is this process's and how much is not.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A section made `SEC_RESERVE`: charged for the pages committed in it.
pub const RESERVED: usize = 0;
/// A section made `SEC_COMMIT` (`VICTORY_ZEROCOPY`, Wine): charged in full from its making.
pub const WHOLE: usize = 1;
/// A section backed by a file (`VICTORY_SECTION_FILE`): charged nothing.
pub const FILE: usize = 2;

const ZERO: AtomicU64 = AtomicU64::new(0);
/// Bytes of the sections alive, by kind.
static MADE: [AtomicU64; 3] = [ZERO; 3];
/// Bytes of them committed (or, for a file-backed one, shown or written once), by kind.
static TOUCHED: [AtomicU64; 3] = [ZERO; 3];
/// Sections alive, by kind.
static ALIVE: [AtomicU64; 3] = [ZERO; 3];
/// The most the sections have charged at once.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// A section of `bytes` of `kind` was made.
pub fn section_made(kind: usize, bytes: u64) {
    MADE[kind].fetch_add(bytes, Relaxed);
    ALIVE[kind].fetch_add(1, Relaxed);
    note_peak();
}

/// `bytes` more of a section of `kind` were committed (file-backed: touched).
pub fn section_touched(kind: usize, bytes: u64) {
    TOUCHED[kind].fetch_add(bytes, Relaxed);
    note_peak();
}

/// A section of `kind`, `bytes` of it, `touched` of those committed, is closed.
pub fn section_gone(kind: usize, bytes: u64, touched: u64) {
    MADE[kind].fetch_sub(bytes, Relaxed);
    TOUCHED[kind].fetch_sub(touched, Relaxed);
    ALIVE[kind].fetch_sub(1, Relaxed);
}

/// What the sections alive charge to the PC's commit now, in bytes: the sections made whole, in full, and the pages
/// committed of the reserved ones.
pub fn charged() -> u64 {
    MADE[WHOLE].load(Relaxed) + TOUCHED[RESERVED].load(Relaxed)
}

/// The most [`charged`] has been.
pub fn charged_peak() -> u64 {
    PEAK.load(Relaxed)
}

fn note_peak() {
    PEAK.fetch_max(charged(), Relaxed);
}

/// The PC's commit, in bytes: charged, limit, peak (the system's `CommitTotal`, `CommitLimit`, `CommitPeak`).
#[cfg(windows)]
pub fn system() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetPerformanceInfo, PERFORMANCE_INFORMATION,
    };
    let mut info = PERFORMANCE_INFORMATION {
        cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure the call fills in.
    if unsafe { K32GetPerformanceInfo(&mut info, info.cb) } == 0 {
        return (0, 0, 0);
    }
    let page = info.PageSize as u64;
    (
        info.CommitTotal as u64 * page,
        info.CommitLimit as u64 * page,
        info.CommitPeak as u64 * page,
    )
}

/// This process's committed private bytes and their peak.
#[cfg(windows)]
pub fn process() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.PagefileUsage as u64, c.PeakPagefileUsage as u64)
}

/// The line of the census: `shared` is the PC's memory the card holds for this process (the system's count), in bytes.
#[cfg(windows)]
pub fn line(shared: u64) -> String {
    let mb = |v: u64| v as f64 / (1 << 20) as f64;
    let (total, limit, peak) = system();
    let (private, private_peak) = process();
    let kinds = [RESERVED, WHOLE, FILE].map(|k| {
        (
            MADE[k].load(Relaxed),
            TOUCHED[k].load(Relaxed),
            ALIVE[k].load(Relaxed),
        )
    });
    let charged = charged();
    let named = private + charged + shared;
    format!(
        "memory, commit: the PC has {:.0} MB committed of {:.0} MB ({:.0} MB left; most so far {:.0}); this process {:.0} MB private \
         (most {:.0}); title page sections: {} reserved {:.0} MB of which {:.0} MB committed, {} whole {:.0} MB, {} backed by a file \
         {:.0} MB of which {:.0} MB shown or written (charged nothing); the sections charge {:.0} MB (most {:.0}); the card's memory \
         in the PC's, in use by this process {:.0} MB; named: {:.0} MB, so {:.0} MB of the PC's commit is not (other programs, the \
         system, the card's driver beyond that count)",
        mb(total),
        mb(limit),
        mb(limit.saturating_sub(total)),
        mb(peak),
        mb(private),
        mb(private_peak),
        kinds[0].2,
        mb(kinds[0].0),
        mb(kinds[0].1),
        kinds[1].2,
        mb(kinds[1].0),
        kinds[2].2,
        mb(kinds[2].0),
        mb(kinds[2].1),
        mb(charged),
        mb(charged_peak()),
        mb(shared),
        mb(named),
        mb(total.saturating_sub(named)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sections_charge_what_is_committed_of_the_reserved_and_all_of_the_whole() {
        let before = charged();
        section_made(RESERVED, 1 << 30);
        section_made(WHOLE, 1 << 20);
        section_made(FILE, 1 << 30);
        assert_eq!(
            charged(),
            before + (1 << 20),
            "a reserved or file-backed section charges nothing until committed"
        );
        section_touched(RESERVED, 3 << 16);
        section_touched(FILE, 5 << 16);
        assert_eq!(
            charged(),
            before + (1 << 20) + (3 << 16),
            "a file-backed section never charges"
        );
        assert!(charged_peak() >= charged());
        section_gone(RESERVED, 1 << 30, 3 << 16);
        section_gone(WHOLE, 1 << 20, 0);
        section_gone(FILE, 1 << 30, 5 << 16);
        assert_eq!(charged(), before);
    }

    #[cfg(windows)]
    #[test]
    fn the_line_names_the_pcs_commit_and_ours() {
        let line = line(123 << 20);
        for part in [
            "memory, commit: the PC has",
            "this process",
            "title page sections:",
            "123 MB",
        ] {
            assert!(line.contains(part), "{part}: {line}");
        }
        let (total, limit, _) = system();
        assert!(total > 0 && limit >= total);
    }
}

//! A crash of a test binary (a stack overflow in a deep program, a fault in a
//! GPU test) must not leave a Windows Error Reporting dump on C:, where a
//! machine with `LocalDumps` set up writes 31 MB per crashed test exe. The
//! test harness has no start-up hook, so this runs from the CRT's
//! initializers, before `main`: it sets `SEM_NOGPFAULTERRORBOX` and the WER
//! flags `NO_UI` and `NOHEAP` for the process, and changes no machine
//! setting. `VICTORY_WER=1` leaves things as they were, for debugging. CI
//! runs the tests anyway (a runner has no `LocalDumps`).

use windows_sys::Win32::System::Diagnostics::Debug::{
    GetErrorMode, SEM_NOGPFAULTERRORBOX, SetErrorMode,
};
use windows_sys::Win32::System::ErrorReporting::{
    WER_FAULT_REPORTING_FLAG_NOHEAP, WER_FAULT_REPORTING_NO_UI, WerSetFlags,
};

#[used]
#[unsafe(link_section = ".CRT$XCU")]
static KEEP_WER_OUT: extern "C" fn() = {
    extern "C" fn init() {
        if !crate::env_on("VICTORY_WER") {
            // SAFETY: plain calls on process state.
            unsafe {
                SetErrorMode(GetErrorMode() | SEM_NOGPFAULTERRORBOX);
                WerSetFlags(WER_FAULT_REPORTING_FLAG_NOHEAP | WER_FAULT_REPORTING_NO_UI);
            }
        }
    }
    init
};

#[test]
fn the_fault_box_is_off_in_test_binaries() {
    if crate::env_on("VICTORY_WER") {
        return;
    }
    // SAFETY: reads process state.
    let mode = unsafe { GetErrorMode() };
    assert_ne!(mode & SEM_NOGPFAULTERRORBOX, 0, "{mode:#x}");
}

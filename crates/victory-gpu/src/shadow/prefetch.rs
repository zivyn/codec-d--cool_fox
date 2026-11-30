//! What the refresh walk asks of the processor about a copy before it looks at it (`VICTORY_REFRESH_PREFETCH`,
//! [`crate::refresh3`]): the lines of the copy that the gate and the look read, brought in while other spans are looked at.

use super::Shadow;
use std::sync::atomic::Ordering;

/// Where in a copy what the look and the gate read are (the lines of them are asked for; no two on one line twice).
const READ: [usize; 11] = [
    std::mem::offset_of!(Shadow, start),
    std::mem::offset_of!(Shadow, copied),
    std::mem::offset_of!(Shadow, ranged),
    std::mem::offset_of!(Shadow, whole),
    std::mem::offset_of!(Shadow, pending_n),
    std::mem::offset_of!(Shadow, watched),
    std::mem::offset_of!(Shadow, settled),
    std::mem::offset_of!(Shadow, pending),
    std::mem::offset_of!(Shadow, place),
    std::mem::offset_of!(Shadow, ledger),
    std::mem::offset_of!(Shadow, looked),
];

/// Asks for the line at `at` to be brought into the cache (a hint: no fault, no effect on what the program does).
#[inline(always)]
fn line(at: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch of any address is allowed and changes nothing the program can see.
    unsafe {
        core::arch::x86_64::_mm_prefetch(at as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = at;
}

impl Shadow {
    /// Asks for the lines of the copy that [`Shadow::nothing_new_noted`] and [`Shadow::nothing_new`] read (its own, the
    /// reference count's, and not the ledger's: [`Shadow::prefetch_ledger`] once these are there).
    #[inline]
    pub(crate) fn prefetch_gate(&self) {
        let base = self as *const Shadow as usize;
        let skew = base & 63;
        // (The count of the `Arc` holds the copy a few bytes before it; a clone of the copy writes it.)
        line(base.wrapping_sub(16));
        let mut seen = 0u128;
        for off in READ {
            let bucket = (skew + off) / 64;
            if bucket < 128 && seen >> bucket & 1 == 0 {
                seen |= 1 << bucket;
                line(base - skew + bucket * 64);
            }
        }
    }

    /// Asks for the lines of the copy's ledger that the gate and the look read (the count of its pages and the lock of
    /// them), which the copy's own lines name: to be asked for after [`Shadow::prefetch_gate`] of the same copy.
    #[inline]
    pub(crate) fn prefetch_ledger(&self) {
        let at = std::sync::Arc::as_ptr(&self.ledger) as usize;
        line(at);
        line(at + 64);
    }

    /// The frame this copy was last looked at in, noted: with `VICTORY_REFRESH_PREFETCH` not written when it holds it
    /// already (a line that a thread wrote is fetched from its processor by the next that reads it, and every look of
    /// 5,000 a frame wrote it).
    #[inline]
    pub(super) fn note_looked(&self) {
        let frame = crate::frame::current() + 1;
        if crate::refresh3::prefetch_on() && self.looked.load(Ordering::Relaxed) == frame {
            return;
        }
        self.looked.store(frame, Ordering::Relaxed);
    }
}

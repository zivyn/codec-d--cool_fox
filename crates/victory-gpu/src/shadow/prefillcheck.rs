//! The look of `VICTORY_PREFILL_CHECK=1` at what [`crate::prefill`] took early: whole 64 KiB blocks, once.

use super::{PAGE, Shadow};
use std::sync::atomic::{AtomicU64, Ordering};

impl Shadow {
    /// Reads every whole 64 KiB block of `[from, to)` the copy holds (taken: a stamp in `copied`) from title memory, all of
    /// it, and compares it with the copy's bytes. A block that differs and that the title did not write after the asking
    /// the copy holds it by ([`Shadow::written_after`]: a guard still up and the journal at or below the asking) is stale:
    /// a WARN "prefill stale" says the copy, the address and what the records say of the block. Returns (blocks compared,
    /// blocks skipped for not being taken, blocks stale).
    pub(crate) fn look_whole_blocks(&self, from: usize, to: usize) -> [u64; 3] {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        let base = start / PAGE;
        let mut out = [0u64; 3];
        let mut title = vec![0u8; PAGE];
        let mut page = from.div_ceil(PAGE);
        while (page + 1) * PAGE <= to {
            let at = page * PAGE;
            let stamp = self
                .copied
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(page.wrapping_sub(base))
                .copied()
                .unwrap_or(0);
            if stamp == 0 {
                out[1] += 1;
            } else if crate::host::read_into(at as *const u8, &mut title) {
                // SAFETY: the block lies inside the copy's mapping (cut to `[start, end)` above).
                let held = unsafe {
                    std::slice::from_raw_parts(self.data.add(at - start).cast_const(), PAGE)
                };
                out[0] += 1;
                if held != &title[..] && !Self::written_after(at, stamp) {
                    out[2] += 1;
                    let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                    if said <= 64 || said.is_power_of_two() {
                        let differing = title
                            .chunks(4096)
                            .zip(held.chunks(4096))
                            .filter(|(a, b)| a != b)
                            .count();
                        tracing::warn!(
                            said,
                            copy = self.id,
                            copy_start = format_args!("{start:#x}"),
                            copy_bytes = self.len,
                            address = format_args!("{at:#x}"),
                            asking = stamp,
                            differing_pages_of_4k = differing,
                            on_the_card = self.card.is_some(),
                            detail = %self.stale_detail(at),
                            "prefill stale: a block of a host copy taken early differs from title memory and no write of the title's is noted after the asking it was taken under (VICTORY_PREFILL_CHECK=1)"
                        );
                    }
                }
            }
            page += 1;
        }
        out
    }
}

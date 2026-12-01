//! Diagnostics (`VICTORY_PROP_READBACK=1`; off by default): what the card holds of a block a landing gave a twin on the card.
//!
//! `VICTORY_KEEP_CHECK` and `VICTORY_REFRESH_CHECK` look at CPU sides only. A card-side propagation (`crate::shadow::prop`) can be
//! wrong where no CPU side shows it: a `CopyBufferRegion` at the wrong offset (`Given::at`, `Given::src_at`: nonzero for partial
//! overlaps and for views of the same pages), a copy recorded in the wrong order against a send, a resource state the card ignores,
//! a block the pair never reached. This reads back a sample of the pairs of each sync list from the card after the copy landed:
//! right behind it in the same list, `window` bytes of the twin's card side and of the source's, into a buffer the CPU reads when the
//! plan is done ([`Reads::read`]), and compares them with the source's CPU side, which the landing gave the same bytes and which was
//! copied at the moment the list was recorded ([`prepare`]).
//!
//! What a look can say ([`judge`]):
//! - **equal**: the twin's card bytes are the source's CPU bytes;
//! - **the source changed**: the source's CPU side is not what it was when the list was recorded (a refresh or a landing took the
//!   block again): nothing is said;
//! - **the source's card ran ahead**: the source's card bytes are not its CPU bytes (a flight wrote them after the landing, which
//!   the pair takes along: S3(d) of prop2.md), and the twin has what the source's card has: the copy did its job; a look, not a stop;
//! - **MISMATCH**: the twin's card bytes are neither: the copy went to the wrong place, over the wrong bytes, or was undone. The
//!   first differing offset and the bytes of both go in a WARN. Must be 0.
//!
//! The cost is a copy of up to 128 KiB per sampled pair (`MOST` pairs a list) and a buffer of that size: not for runs that are timed.

use super::*;
use crate::shadow::Shadow;
use crate::shadow::prop::Given;
use std::sync::atomic::AtomicU64;

/// Whether the card is read back (`VICTORY_PROP_READBACK=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PROP_READBACK").is_some_and(|v| v == "1"))
}

/// Pairs read back per sync list at most.
const MOST: usize = 8;
/// Bytes read back per pair at most (a block).
const WINDOW: u64 = 64 << 10;

/// What a look at one pair found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Equal,
    SourceChanged,
    SourceAhead,
    /// The offset (in the window) of the first byte of the twin's card side that is not what it should be.
    Mismatch(usize),
}

/// `expect`: the source's CPU bytes when the list was recorded; `source_now`: the same bytes when the plan was done; `source_card`
/// and `twin_card`: what the card held of the source and of the twin right after the copy.
pub(crate) fn judge(expect: &[u8], source_now: &[u8], source_card: &[u8], twin_card: &[u8]) -> Verdict {
    if twin_card == expect {
        return Verdict::Equal;
    }
    if source_now != expect {
        return Verdict::SourceChanged;
    }
    if source_card != expect && twin_card == source_card {
        return Verdict::SourceAhead;
    }
    let at = twin_card.iter().zip(expect).position(|(a, b)| a != b).unwrap_or(0);
    Verdict::Mismatch(at)
}

const LOOKED: usize = 0;
const EQUAL: usize = 1;
const CHANGED: usize = 2;
const AHEAD: usize = 3;
const MISMATCH: usize = 4;
const BYTES: usize = 5;
static COUNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static SEQ: AtomicU64 = AtomicU64::new(0);

/// How many of each since the process began (for tests): looked at, equal, source changed, source ahead, mismatches, bytes.
pub(crate) fn counts() -> [u64; 6] {
    std::array::from_fn(|i| COUNT[i].load(Ordering::Relaxed))
}

/// Counts what a look found.
pub(crate) fn count(verdict: &Verdict, bytes: usize) {
    COUNT[LOOKED].fetch_add(1, Ordering::Relaxed);
    COUNT[BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
    let which = match verdict {
        Verdict::Equal => EQUAL,
        Verdict::SourceChanged => CHANGED,
        Verdict::SourceAhead => AHEAD,
        Verdict::Mismatch(_) => MISMATCH,
    };
    COUNT[which].fetch_add(1, Ordering::Relaxed);
}

/// One pair looked at.
struct Item {
    /// Its index in the drain.
    index: usize,
    src: std::sync::Arc<Shadow>,
    dst: std::sync::Arc<Shadow>,
    /// Offsets of the window in the source and in the twin, and its length.
    src_at: u64,
    at: u64,
    len: u64,
    /// Where the twin's bytes are in the buffer; the source's follow.
    off: u64,
    expect: Vec<u8>,
}

/// The reads of one sync list, until its plan is done.
pub(super) struct Reads {
    buffer: ID3D12Resource,
    mapped: usize,
    items: Vec<Item>,
}

/// Chooses the pairs of `given` to read back and takes the source's CPU bytes now. `None`: switch off, nothing chosen, no buffer.
pub(super) fn prepare(host: &Host, given: &[Given]) -> Option<Reads> {
    if !on() || given.is_empty() {
        return None;
    }
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let stride = given.len().div_ceil(MOST).max(1);
    let mut items: Vec<Item> = Vec::new();
    let mut total = 0u64;
    let mut i = seq as usize % stride;
    while i < given.len() && items.len() < MOST {
        let g = &given[i];
        let len = g.len.min(WINDOW);
        if len > 0 && !std::sync::Arc::ptr_eq(&g.src, &g.dst) {
            // (A different window of a long run each time: 256-byte steps.)
            let room = (g.len - len) / 256 + 1;
            let k = (seq.wrapping_mul(WINDOW / 256 + 1) % room) * 256;
            if let Some(expect) = g.src.cpu_bytes(g.src_at + k, len) {
                items.push(Item {
                    index: i,
                    src: g.src.clone(),
                    dst: g.dst.clone(),
                    src_at: g.src_at + k,
                    at: g.at + k,
                    len,
                    off: total,
                    expect,
                });
                total += 2 * len;
            }
        }
        i += stride;
    }
    if items.is_empty() {
        return None;
    }
    let (buffer, mapped) = host.shared_buffer(total)?;
    Some(Reads { buffer, mapped: mapped as usize, items })
}

impl Reads {
    /// Records the reads of the pair `index` of the drain, if it is one of the chosen: both copies are in the common state (the pass's
    /// barrier brought them back after the copy) and are left in it.
    ///
    /// # Safety
    /// An open list; live buffers (the items hold the copies), the windows lie in them (`prepare`).
    pub(super) unsafe fn record(&self, list: &ID3D12GraphicsCommandList, index: usize) {
        let common = D3D12_RESOURCE_STATE_COMMON;
        for item in self.items.iter().filter(|item| item.index == index) {
            // SAFETY: the caller's.
            unsafe {
                list.ResourceBarrier(&[
                    transition(&item.dst.buffer, common, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(&item.src.buffer, common, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                list.CopyBufferRegion(&self.buffer, item.off, &item.dst.buffer, item.at, item.len);
                list.CopyBufferRegion(&self.buffer, item.off + item.len, &item.src.buffer, item.src_at, item.len);
                list.ResourceBarrier(&[
                    transition(&item.dst.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, common),
                    transition(&item.src.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, common),
                ]);
            }
        }
    }

    /// The plan is done (the card has run the list): compares and counts.
    pub(super) fn read(self) {
        for item in &self.items {
            let n = item.len as usize;
            // SAFETY: the mapping holds both windows of the item (`prepare` sized it); the card has run.
            let (twin, source) = unsafe {
                let base = (self.mapped as *const u8).add(item.off as usize);
                (std::slice::from_raw_parts(base, n), std::slice::from_raw_parts(base.add(n), n))
            };
            let Some(now) = item.src.cpu_bytes(item.src_at, item.len) else {
                continue;
            };
            let verdict = judge(&item.expect, &now, source, twin);
            count(&verdict, n);
            if let Verdict::Mismatch(k) = verdict {
                static SAID: AtomicU64 = AtomicU64::new(0);
                let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                if said <= 64 || said.is_power_of_two() {
                    let head = |x: &[u8]| format!("{:02x?}", &x[k..(k + 16).min(n)]);
                    tracing::warn!(
                        said,
                        twin = item.dst.id(),
                        source = item.src.id(),
                        twin_offset = format_args!("{:#x}", item.at as usize + k),
                        source_offset = format_args!("{:#x}", item.src_at as usize + k),
                        window = n,
                        should_be = %head(&item.expect),
                        twin_card = %head(twin),
                        source_card = %head(source),
                        "PROP_READBACK MISMATCH: the card side of a twin that a landing gave bytes on the card is not the source's bytes right after the copy (VICTORY_PROP_READBACK=1)"
                    );
                }
            }
        }
        line();
    }
}

/// At most every 5 s: what was looked at since the process began.
fn line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        if last.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
            return;
        }
        *last = Some(now);
    }
    let c = counts();
    tracing::info!(
        "PROP_READBACK (VICTORY_PROP_READBACK=1, since the start): {} pairs read back from the card ({:.1} MB), {} equal, {} source changed since the list was recorded (not looked at), {} source card ahead of its CPU side (a flight wrote it again; the twin has what the source's card has), MISMATCH {}",
        c[LOOKED],
        c[BYTES] as f64 / (1 << 20) as f64,
        c[EQUAL],
        c[CHANGED],
        c[AHEAD],
        c[MISMATCH],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_look_tells_a_copy_that_went_wrong_from_the_ones_that_did_not() {
        let expect: Vec<u8> = (0..64u8).collect();
        let mut wrong = expect.clone();
        wrong[17] ^= 0xff;
        // The twin has the source's bytes.
        assert_eq!(judge(&expect, &expect, &expect, &expect), Verdict::Equal);
        // One byte of the twin is another: a mismatch at that offset, whatever the source's card holds.
        assert_eq!(judge(&expect, &expect, &expect, &wrong), Verdict::Mismatch(17));
        assert_eq!(judge(&expect, &expect, &wrong, &wrong.iter().map(|b| b.wrapping_add(1)).collect::<Vec<_>>()), Verdict::Mismatch(0));
        // The same bytes at another offset of the twin (a copy at the wrong offset) are a mismatch; the same bytes in the source's card
        // too are what a flight that wrote the source again looks like (the twin has what the source's card has).
        let shifted: Vec<u8> = expect.iter().cycle().skip(4).take(64).copied().collect();
        assert_eq!(judge(&expect, &expect, &expect, &shifted), Verdict::Mismatch(0));
        assert_eq!(judge(&expect, &expect, &shifted, &shifted), Verdict::SourceAhead);
        // The source's CPU side moved on since the list was recorded: nothing is said, mismatch or not.
        let moved: Vec<u8> = expect.iter().map(|b| b.wrapping_add(7)).collect();
        assert_eq!(judge(&expect, &moved, &expect, &wrong), Verdict::SourceChanged);
        assert_eq!(judge(&expect, &moved, &moved, &moved), Verdict::SourceChanged);
        // A twin that has the expected bytes is right whatever else moved.
        assert_eq!(judge(&expect, &moved, &moved, &expect), Verdict::Equal);
    }

    #[test]
    fn the_counts_follow_the_verdicts() {
        let before = counts();
        for v in [Verdict::Equal, Verdict::Equal, Verdict::SourceChanged, Verdict::SourceAhead, Verdict::Mismatch(3)] {
            count(&v, 100);
        }
        let after = counts();
        let d: Vec<u64> = (0..6).map(|i| after[i] - before[i]).collect();
        // (Other tests of the process may count too: at least these.)
        assert!(d[LOOKED] >= 5 && d[EQUAL] >= 2 && d[CHANGED] >= 1 && d[AHEAD] >= 1 && d[MISMATCH] >= 1 && d[BYTES] >= 500);
    }
}

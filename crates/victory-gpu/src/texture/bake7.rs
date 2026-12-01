//! BAKE7: two cuts of the CPU a decoration bake spends reading title memory at its submission, each behind a switch
//! that is off unless its variable is `1`.
//!
//! - **`VICTORY_BAKE_DIGEST_REUSE=1`: no digest at the first look.** A bake's refresh of a texture picked by index
//!   hashed the bytes it was about to detile, to be able to tell at the next look that they had not changed. The staging
//!   buffer of such a texture is made for one upload and let go of when the pass has recorded it, so no look comes;
//!   the hash only went into the host copy's `holds` (what `texture::unchanged` compares with at a later look at the
//!   slot). With the switch the first refresh of such a staging buffer under a bake reads the bytes once (the detiling's
//!   own read) and takes no digest: the host copy holds no hash of it, and a later look finds the texture "not known to
//!   be the same" and uploads it, as it does for a texture it has never held. Not knowing is always the safe answer: the
//!   cost is an upload that was not needed, never a stale one. A staging buffer that is looked at once more (a draw
//!   reads the texture through a table) hashes and detiles then, as one that was never read.
//! - **`VICTORY_BAKE_TRY_FIRST=1`: try before waiting for title memory to hold still.** A refresh of a bake
//!   (`exact`) takes the readers' lock of title memory and waits for it while the runtime changes a mapping
//!   (0.05-1.1 s of thread time a bake row). With the switch it takes the lock if it can be had at once (the same lock,
//!   the same read in place); if not, it reads through the kernel, which takes no lock and fails on a page that is not
//!   there, and accepts the bytes only if the runtime began no change of mapping while it read
//!   ([`crate::watch::calm_of`]) and all of the texture was there. Anything else (a change under way or begun, a page
//!   missing, a texture with levels read by plan) is refused, and the refresh waits for the lock as before, reading
//!   afresh: the bytes of a refused try are dropped before any of them is hashed or detiled.
//!
//! The counters (`line`) say how often each did what, and the estimate of the thread time saved.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_BAKE_DIGEST_REUSE=1`.
pub(crate) fn digest_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_DIGEST_REUSE").is_some_and(|v| v == "1"))
}

/// `VICTORY_BAKE_TRY_FIRST=1`.
pub(crate) fn try_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_TRY_FIRST").is_some_and(|v| v == "1"))
}

/// Whether the first refresh of a staging buffer leaves its digest out: the switch is on, the refresh is a bake's
/// (`exact`), the buffer was made for one upload of a texture picked by index (`picked`), and nothing was read into it yet.
pub(crate) fn skip_first_digest(on: bool, exact: bool, picked: bool, never_read: bool) -> bool {
    on && exact && picked && never_read
}

/// Digests left out, the bytes they would have read, and staging buffers looked at again after a first look without one
/// (they hash and detile then).
const LAZY: usize = 0;
const LAZY_BYTES: usize = 1;
const LAZY_AGAIN: usize = 2;
/// The digests that were taken in a bake's refresh, the bytes they read and the microseconds they took (the rate that
/// prices the digests left out).
const HASHED: usize = 3;
const HASHED_BYTES: usize = 4;
const HASHED_US: usize = 5;
/// Tries that got the readers' lock at once, tries that read through the kernel and were accepted (and the bytes), and
/// tries refused (a change of mapping under way when the try began, a page not there, a change begun during the read)
/// that then waited for the lock, with the microseconds they waited.
const TRY_LOCK: usize = 6;
const TRY_READ: usize = 7;
const TRY_READ_BYTES: usize = 8;
const REFUSED_BEGIN: usize = 9;
const REFUSED_PAGE: usize = 10;
const REFUSED_DURING: usize = 11;
const WAITED_US: usize = 12;
/// What a refresh waited for the lock in a bake, whether the switch is on or not (the mean of these prices a try that
/// read through the kernel instead of waiting).
const WAIT_N: usize = 13;
const WAIT_US: usize = 14;
const COUNTS: usize = 15;
static C: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn lazy(bytes: usize) {
    C[LAZY].fetch_add(1, Relaxed);
    C[LAZY_BYTES].fetch_add(bytes as u64, Relaxed);
}

pub(crate) fn lazy_again() {
    C[LAZY_AGAIN].fetch_add(1, Relaxed);
}

pub(crate) fn hashed(bytes: usize, us: u64) {
    C[HASHED].fetch_add(1, Relaxed);
    C[HASHED_BYTES].fetch_add(bytes as u64, Relaxed);
    C[HASHED_US].fetch_add(us, Relaxed);
}

pub(crate) fn tried_lock() {
    C[TRY_LOCK].fetch_add(1, Relaxed);
}

pub(crate) fn tried_read(bytes: usize) {
    C[TRY_READ].fetch_add(1, Relaxed);
    C[TRY_READ_BYTES].fetch_add(bytes as u64, Relaxed);
}

/// Why a try was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// A change of mapping was under way (or an unmapping lay in the bytes) when the try began.
    Begin,
    /// A page of the texture could not be read, or the texture is read by plan.
    Page,
    /// The runtime began a change of mapping while the bytes were read.
    During,
}

pub(crate) fn refused(why: Refused) {
    let at = match why {
        Refused::Begin => REFUSED_BEGIN,
        Refused::Page => REFUSED_PAGE,
        Refused::During => REFUSED_DURING,
    };
    C[at].fetch_add(1, Relaxed);
}

/// A refused try waited `us` for the lock (counted with the tries only when the switch is on).
pub(crate) fn refused_waited(us: u64) {
    C[WAITED_US].fetch_add(us, Relaxed);
}

/// A bake's refresh waited `us` for the lock.
pub(crate) fn waited(us: u64) {
    C[WAIT_N].fetch_add(1, Relaxed);
    C[WAIT_US].fetch_add(us, Relaxed);
}

/// The thread time the counters price, in milliseconds: digests left out (their bytes at the rate of the digests that
/// were taken) and tries accepted without the lock (each at the mean wait of the refreshes that waited).
pub(crate) fn saved_ms([lazy_bytes, hashed, hashed_bytes, hashed_us, reads, wait_n, wait_us]: [u64; 7]) -> (f64, f64) {
    let digest = if hashed_bytes == 0 || hashed == 0 { 0.0 } else { lazy_bytes as f64 * hashed_us as f64 / hashed_bytes as f64 / 1e3 };
    let wait = if wait_n == 0 { 0.0 } else { reads as f64 * wait_us as f64 / wait_n as f64 / 1e3 };
    (digest, wait)
}

/// The line of what the two switches did since the last line (the counters go back to 0), for the log of a slow bake.
pub(crate) fn line(frame: u64) {
    if !digest_reuse() && !try_first() {
        return;
    }
    let c: Vec<u64> = C.iter().map(|c| c.swap(0, Relaxed)).collect();
    if c.iter().all(|&n| n == 0) {
        return;
    }
    let (digest_ms, wait_ms) = saved_ms([c[LAZY_BYTES], c[HASHED], c[HASHED_BYTES], c[HASHED_US], c[TRY_READ], c[WAIT_N], c[WAIT_US]]);
    tracing::info!(
        frame,
        digests_reused = c[LAZY],
        bytes_not_re_read = c[LAZY_BYTES],
        lazy_staging_looked_at_again = c[LAZY_AGAIN],
        digests_taken = c[HASHED],
        digest_ms_taken = c[HASHED_US] as f64 / 1e3,
        tries_with_the_lock = c[TRY_LOCK],
        tries_read_through_the_kernel = c[TRY_READ],
        try_bytes = c[TRY_READ_BYTES],
        refused_change_under_way = c[REFUSED_BEGIN],
        refused_page_missing = c[REFUSED_PAGE],
        refused_change_during_the_read = c[REFUSED_DURING],
        refused_then_waited_ms = c[WAITED_US] as f64 / 1e3,
        refreshes_that_waited = c[WAIT_N],
        waited_ms = c[WAIT_US] as f64 / 1e3,
        saved_ms_estimate_digests = digest_ms,
        saved_ms_estimate_waits = wait_ms,
        "bake7: what VICTORY_BAKE_DIGEST_REUSE and VICTORY_BAKE_TRY_FIRST did since the last line (thread time, all threads)"
    );
}

/// Reads with `read` and says whether what it read stands: `calm` (taken before) has not been lost since, and `read`
/// succeeded. The bytes of a read that does not stand are not to be used.
pub(crate) fn read_if_calm(calm: &crate::watch::Calm, read: impl FnOnce() -> bool) -> Result<(), Refused> {
    if !read() {
        return Err(Refused::Page);
    }
    if calm.lasted() { Ok(()) } else { Err(Refused::During) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU8};

    #[test]
    fn only_a_first_look_of_a_picked_texture_in_a_bake_leaves_the_digest_out() {
        assert!(skip_first_digest(true, true, true, true));
        // The switch is off, the refresh is not a bake's, the buffer is one a table reads, or it was read before.
        assert!(!skip_first_digest(false, true, true, true));
        assert!(!skip_first_digest(true, false, true, true));
        assert!(!skip_first_digest(true, true, false, true));
        assert!(!skip_first_digest(true, true, true, false));
    }

    #[test]
    fn the_estimate_prices_what_was_left_out_at_the_rate_of_what_was_taken() {
        // 8 MB hashed in 4 ms: 0.5 ms a megabyte; 16 MB left out: 8 ms. Ten tries accepted, the refreshes that waited
        // took 3 ms each: 30 ms.
        let (digest, wait) = saved_ms([16 << 20, 5, 8 << 20, 4_000, 10, 4, 12_000]);
        assert!((digest - 8.0).abs() < 1e-9, "{digest}");
        assert!((wait - 30.0).abs() < 1e-9, "{wait}");
        // Nothing taken or waited yet: nothing priced.
        assert_eq!(saved_ms([1 << 20, 0, 0, 0, 3, 0, 0]), (0.0, 0.0));
    }

    /// A reader that takes no lock against a runtime that changes a mapping: whatever the reader accepts is the bytes of
    /// one mapping, never a mixture of two. The "title memory" is a block of bytes that the writer, while it holds the change
    /// ([`crate::watch::title_memory_remapping`]), rewrites from one value to the next byte by byte.
    #[test]
    fn a_read_that_took_no_lock_is_accepted_only_if_no_change_began_during_it() {
        const BYTES: usize = 16 << 10;
        let memory: Arc<Vec<AtomicU8>> = Arc::new((0..BYTES).map(|_| AtomicU8::new(0)).collect());
        let stop = Arc::new(AtomicBool::new(false));
        let writer = {
            let (memory, stop) = (memory.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut value = 0u8;
                let mut changes = 0u64;
                while !stop.load(Relaxed) {
                    value = value.wrapping_add(1);
                    {
                        let _change = crate::watch::title_memory_remapping();
                        for byte in memory.iter() {
                            byte.store(value, Relaxed);
                        }
                    }
                    changes += 1;
                    // Calm for a while: the reader needs a moment with no change under way.
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
                changes
            })
        };
        let (mut accepted, mut refused_begin, mut refused_during) = (0u64, 0u64, 0u64);
        let mut read = vec![0u8; BYTES];
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1_500);
        while std::time::Instant::now() < deadline {
            let Some(calm) = crate::watch::calm_of(0x1000, BYTES) else {
                refused_begin += 1;
                continue;
            };
            let got = read_if_calm(&calm, || {
                for (to, from) in read.iter_mut().zip(memory.iter()) {
                    *to = from.load(Relaxed);
                }
                true
            });
            match got {
                Ok(()) => {
                    accepted += 1;
                    assert!(read.iter().all(|&b| b == read[0]), "a torn read was accepted");
                }
                Err(Refused::During) => refused_during += 1,
                Err(why) => panic!("{why:?}"),
            }
        }
        stop.store(true, Relaxed);
        let changes = writer.join().unwrap();
        assert!(changes > 0);
        assert!(accepted > 0, "no read was accepted in {changes} changes ({refused_begin} refused at the start)");
        // (A torn read exists only if the reader overlapped a change; with a writer rewriting 16 KiB byte by byte about
        // every 50 us, many do, and each of them was refused.)
        assert!(refused_during + refused_begin > 0, "the writer never overlapped a read: the test proves nothing");
    }

    /// A page that cannot be read is refused, and so is a read that began in a change.
    #[test]
    fn a_page_missing_and_a_change_under_way_are_refused() {
        let calm = crate::watch::calm_of(0x1000, 4096);
        // (Another test's change may be under way: only when there is a moment, the read is judged.)
        if let Some(calm) = calm {
            assert_eq!(read_if_calm(&calm, || false), Err(Refused::Page));
        }
        let change = crate::watch::title_memory_remapping();
        assert!(crate::watch::calm_of(0x1000, 4096).is_none(), "a change is under way");
        drop(change);
        // One that began after the moment is seen once it is over too.
        let Some(calm) = crate::watch::calm_of(0x1000, 4096) else { return };
        drop(crate::watch::title_memory_remapping());
        assert!(!calm.lasted());
    }
}

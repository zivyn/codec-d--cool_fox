//! `VICTORY_VRAM_TRIM` (VRAM3B): the cuts of the card's own memory that cost the picture and the frame nothing.
//!
//! The G49 gate runs peaked at 7.03 to 7.05 GB of a line of 7.2 (G47 6.4 to 6.6). The census by owner (`tasks/vram3b.md`)
//! put 700 MB of it in two device-local buffers of every host list that clamps an indirect execution (the places of its
//! batches of clamped records, 4,737 buffers of 128 KiB, and its budget words, 1,674 buffers of 64 KiB for 256 bytes),
//! kept for as long as the list lives. This file holds the switches and the one piece of arithmetic that is not in the
//! lists' own code:
//!
//! * `VICTORY_TRIM_PLACES` (live under `VICTORY_AB`): **dense places**. A batch takes the bytes its jobs use, one
//!   [`crate::indirect::batch::SLOT`] each, and the next batch of the recording begins where the jobs of the one before it
//!   end, in the same buffer of the list's own, instead of every batch reserving [`crate::indirect::batch::JOBS`] slots
//!   (16 KiB) whatever it holds. The lists keep the buffers (64 KiB, [`BUFFER_BYTES`]: the least the system gives a
//!   committed buffer) as before, and nothing is shared between lists, so no barrier is added: the passes, the barriers
//!   and the executions are the ones that were, with the places packed (the first batch of a buffer finds it common, the
//!   later ones as the batch before left it, as the second to eighth batch of every buffer already do).
//! * `VICTORY_TRIM_PIN` (live): the compaction of the pool of texture blocks learns which textures cannot be made again
//!   (the host wrote into them, they are aliased, or the title does not fill them) and no longer empties, over and over, the
//!   blocks they sit in ([`crate::pool`]).
//! * `VICTORY_TRIM_BUDGET`: the budget words of the lists that clamp are shared by the lists of a queue type, as
//!   `VICTORY_SCRATCH_SHARE` does for them (`shared_args`), without the batch places. It adds a transition between lists
//!   that the pilot rows must price, so the umbrella does not turn it on.
//!
//! `VICTORY_VRAM_TRIM` turns on the first two (each keeps its own `=0`); since VGROW1 it is on unless `VICTORY_VRAM_TRIM=0`
//! (in this crate's own tests only `=1`). Off, every function here gives what the code did before it.

use std::sync::OnceLock;

use super::shared_args;
use crate::indirect::batch::{JOBS, SLOT};

/// The bytes of a list's own buffer of dense places: 1,024 slots, 64 KiB, the least a committed buffer takes.
pub(crate) const BUFFER_BYTES: u64 = 64 << 10;

/// The bytes a batch may take in a buffer: every job it can hold.
const BATCH_BYTES: u64 = JOBS as u64 * SLOT as u64;

const _: () = assert!(
    BUFFER_BYTES.is_multiple_of(BATCH_BYTES),
    "a buffer holds whole batches of the most jobs"
);

/// Packed buffers made, their bytes, batches put in them and the jobs those batches ended up holding, since the start
/// (the census line `vram census, trim`).
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What a switch of this file says: `=1` on, `=0` off, unset follows `VICTORY_VRAM_TRIM` (`=1`).
fn follows_umbrella(
    own: Option<&std::ffi::OsStr>,
    umbrella: Option<&std::ffi::OsStr>,
) -> Option<bool> {
    match own.map(|v| v.to_string_lossy()).as_deref().map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => umbrella.map(|v| v.to_string_lossy().trim() == "1"),
    }
}

/// What [`umbrella`] says for the text of `VICTORY_VRAM_TRIM` (`None`: not set) in an executable (`tests` false: on unless
/// `=0`, VGROW1) or in this crate's own tests (on only for `=1`, as before it was a default: the tests do not depend on
/// the title's settings).
fn umbrella_for(value: Option<&std::ffi::OsStr>, tests: bool) -> bool {
    let text = value.map(|v| v.to_string_lossy());
    let text = text.as_deref().map(str::trim);
    if tests { text == Some("1") } else { text != Some("0") }
}

/// Whether the umbrella `VICTORY_VRAM_TRIM` is on: since VGROW1 it is, unless `VICTORY_VRAM_TRIM=0` (a long run at the
/// dayroom stood at 7.2 to 7.3 GB of a budget of 7.19, DLSS answered out of VRAM for the rest of the run; the lists'
/// scratch is the one owner that grows with the play and the pinned blocks keep the compaction from giving the slack back).
fn umbrella() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| umbrella_for(std::env::var_os("VICTORY_VRAM_TRIM").as_deref(), cfg!(test)))
}

/// Whether the lists put the places of their batches densely (`VICTORY_TRIM_PLACES`, or `VICTORY_VRAM_TRIM=1`). Read at any
/// instant it says what the phase of `VICTORY_AB` now is; a list reads it once per recording.
pub(crate) fn places() -> bool {
    // (`live_flag!` is on for `=1` or an A/B phase naming the switch; an own `=0` wins over the umbrella.)
    let live = crate::ab::live_flag!("VICTORY_TRIM_PLACES");
    live || (std::env::var_os("VICTORY_TRIM_PLACES").is_none() && umbrella())
}

/// Whether the compaction pins the textures it cannot move (`VICTORY_TRIM_PIN`, or `VICTORY_VRAM_TRIM=1`).
pub(crate) fn pin() -> bool {
    let live = crate::ab::live_flag!("VICTORY_TRIM_PIN");
    live || (std::env::var_os("VICTORY_TRIM_PIN").is_none() && umbrella())
}

/// Whether the budget words of the lists are shared (`VICTORY_TRIM_BUDGET=1`, never by the umbrella), on top of
/// `VICTORY_SCRATCH_SHARE` which shares them with the places.
pub(crate) fn budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        follows_umbrella(std::env::var_os("VICTORY_TRIM_BUDGET").as_deref(), None).unwrap_or(false)
    })
}

/// Whether the budget words come from the shared buffers: either switch.
pub(crate) fn budget_shared() -> bool {
    shared_args::on() || budget()
}

/// Where the next batch of a recording goes in the list's own buffers, packed ([`places`]). The list keeps the buffers
/// from recording to recording; the cursor starts again at the first buffer with each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cursor {
    /// The buffer the last batch was put in (an index into the list's buffers).
    buffer: usize,
    /// The bytes of that buffer that the batches before the last one took, and the last one's start.
    at: u64,
    /// Whether a batch was put in this recording.
    begun: bool,
    /// Whether the batch the last [`Cursor::next`] gave a place to is the first of its buffer in this recording (REVIEW52: not
    /// whether its offset is 0: a batch that got no job takes no bytes, so the one after it is at the same offset in a buffer
    /// its pass has already left as indirect arguments).
    fresh: bool,
}

impl Cursor {
    /// The place of the next batch of the recording: the index of its buffer and its offset in it, given the jobs the
    /// batch before it ended up holding (`closed`, taken from its table: the jobs a batch has are final when the next
    /// is opened, the list's executions after the one that opened it having gone to a batch of their own).
    ///
    /// The batch is put after the jobs of the one before it, if the buffer has room for every job a batch can hold
    /// ([`BATCH_BYTES`]) and in the first bytes of the next buffer if not. A buffer a recording does not reach is left
    /// as it is.
    pub(crate) fn next(&mut self, closed: u32) -> (usize, u64) {
        if self.begun {
            self.at += u64::from(closed.min(JOBS)) * u64::from(SLOT);
            self.fresh = false;
            if self.at + BATCH_BYTES > BUFFER_BYTES {
                self.buffer += 1;
                self.at = 0;
                self.fresh = true;
            }
        } else {
            *self = Cursor {
                buffer: 0,
                at: 0,
                begun: true,
                fresh: true,
            };
            return (self.buffer, self.at);
        }
        (self.buffer, self.at)
    }

    /// The buffers the recording has used so far (they are put back to common when it closes), and the cursor starts
    /// again.
    pub(crate) fn finish(&mut self) -> usize {
        let used = if self.begun { self.buffer + 1 } else { 0 };
        *self = Cursor::default();
        used
    }

    /// Whether the batch just placed is the first of its buffer in this recording: the buffer is then as the recording
    /// before left it (common); else as the pass of a batch before it left it (indirect arguments).
    pub(crate) fn fresh(&self) -> bool {
        self.fresh
    }

    /// Whether a batch was put in this recording.
    pub(crate) fn begun(&self) -> bool {
        self.begun
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_that_batches_nothing_uses_no_buffer() {
        let mut c = Cursor::default();
        assert!(!c.begun());
        assert_eq!(c.finish(), 0);
    }

    #[test]
    fn batches_follow_the_jobs_of_the_batch_before() {
        let mut c = Cursor::default();
        assert_eq!(
            c.next(0),
            (0, 0),
            "the first batch is at the start of the first buffer"
        );
        assert_eq!(
            c.next(3),
            (0, 3 * u64::from(SLOT)),
            "the second after its three jobs"
        );
        assert_eq!(c.next(10), (0, 13 * u64::from(SLOT)));
        assert_eq!(
            c.next(0),
            (0, 13 * u64::from(SLOT)),
            "a batch that got no job takes nothing"
        );
        assert_eq!(c.finish(), 1, "one buffer to put back to common");
        assert!(!c.begun());
        assert_eq!(
            c.next(5),
            (0, 0),
            "the next recording starts again from the first place"
        );
    }

    #[test]
    fn a_batch_that_may_not_fit_goes_to_the_next_buffer() {
        let mut c = Cursor::default();
        assert_eq!(c.next(0), (0, 0));
        // 256 jobs fill a quarter of the buffer: the next three batches fit at 16, 32 and 48 KiB.
        let batch = u64::from(JOBS) * u64::from(SLOT);
        assert_eq!(c.next(JOBS), (0, batch));
        assert_eq!(c.next(JOBS), (0, 2 * batch));
        assert_eq!(c.next(JOBS), (0, 3 * batch));
        // The fourth batch's jobs end the buffer: the fifth begins the second.
        assert_eq!(c.next(JOBS), (1, 0));
        assert_eq!(c.finish(), 2);
        // A batch with few jobs leaves the room: three batches of 100 jobs and one of 156 take 456 slots, under half the buffer.
        let mut c = Cursor::default();
        c.next(0);
        assert_eq!(c.next(100).1, 100 * u64::from(SLOT));
        assert_eq!(c.next(100).1, 200 * u64::from(SLOT));
        assert_eq!(c.next(100).1, 300 * u64::from(SLOT));
        assert_eq!(c.next(156), (0, 456 * u64::from(SLOT)));
        assert_eq!(c.finish(), 1);
    }

    /// REVIEW53: a place that could not be given (no buffer could be made for it) is given back: the cursor put back as it was
    /// gives the same place, and the same state, to the batch that asks again.
    #[test]
    fn a_cursor_put_back_gives_the_place_that_was_refused_again() {
        let mut c = Cursor::default();
        c.next(0);
        let batch = u64::from(JOBS) * u64::from(SLOT);
        for _ in 0..3 {
            c.next(JOBS);
        }
        // The next place is the start of a second buffer, which could not be made.
        let before = c.clone();
        assert_eq!(c.next(JOBS), (1, 0));
        assert!(c.fresh());
        c = before;
        assert_eq!(c.next(JOBS), (1, 0), "the same place");
        assert!(c.fresh(), "a buffer nobody has been through is common");
        assert!(batch * 4 == BUFFER_BYTES);
        // Not begun: the same.
        let mut c = Cursor::default();
        let before = c.clone();
        assert_eq!(c.next(0), (0, 0));
        c = before;
        assert!(!c.begun());
        assert_eq!(c.next(0), (0, 0));
        assert!(c.fresh());
    }

    /// REVIEW52: the state a buffer is found in follows the batches put in it, not the offset: a batch with no job (its
    /// table could not place the record that opened it) takes no bytes, and the batch after it is at the same offset in a
    /// buffer the first one's pass left as indirect arguments.
    #[test]
    fn a_batch_after_one_that_got_no_job_finds_the_buffer_as_its_pass_left_it() {
        let mut c = Cursor::default();
        assert_eq!(c.next(0), (0, 0));
        assert!(c.fresh(), "the first batch of a recording finds the buffer common");
        assert_eq!(c.next(0), (0, 0), "no job: the same place");
        assert!(!c.fresh(), "but the first one's pass has been through the buffer");
        // (The second batch held two jobs, the third one.)
        assert_eq!(c.next(2), (0, 2 * u64::from(SLOT)));
        assert!(!c.fresh());
        assert_eq!(c.next(1), (0, 3 * u64::from(SLOT)));
        assert!(!c.fresh());
        // A new buffer is common again, the next recording begins afresh.
        let batch = u64::from(JOBS) * u64::from(SLOT);
        let mut c = Cursor::default();
        c.next(0);
        for _ in 0..3 {
            c.next(JOBS);
            assert!(!c.fresh());
        }
        assert_eq!(c.next(JOBS), (1, 0));
        assert!(c.fresh());
        assert!(batch * 4 == BUFFER_BYTES);
        c.finish();
        c.next(0);
        assert!(c.fresh());
    }

    #[test]
    fn a_batch_never_reaches_past_its_buffer() {
        // Whatever the jobs of every batch, a batch put at (buffer, at) has room for all the jobs it may hold.
        for jobs in [0u32, 1, 7, 64, 100, 255, 256, 1000] {
            let mut c = Cursor::default();
            let (mut b, mut at) = c.next(0);
            let mut seen = vec![(b, at)];
            for _ in 0..40 {
                (b, at) = c.next(jobs);
                assert!(
                    at + BATCH_BYTES <= BUFFER_BYTES,
                    "jobs {jobs}: ({b}, {at}) has no room for a whole batch"
                );
                seen.push((b, at));
            }
            // The places never go back.
            assert!(
                seen.windows(2)
                    .all(|w| w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 <= w[1].1)),
                "{seen:?}"
            );
        }
    }

    /// VGROW1: in the executable the umbrella is on unless `=0`; in this crate's tests it is on only for `=1`.
    #[test]
    fn the_umbrella_is_on_unless_zero_in_the_executable_and_only_for_one_in_the_tests() {
        use std::ffi::OsStr;
        let text = |t: &'static str| Some(OsStr::new(t));
        assert!(umbrella_for(None, false), "unset: on in the executable");
        assert!(umbrella_for(text("1"), false));
        assert!(umbrella_for(text(" 1 "), false));
        assert!(!umbrella_for(text("0"), false), "=0 turns it off");
        assert!(!umbrella_for(text(" 0"), false));
        assert!(!umbrella_for(None, true), "unset: off in the tests");
        assert!(umbrella_for(text("1"), true));
        assert!(!umbrella_for(text("0"), true));
    }

    #[test]
    fn an_own_switch_wins_over_the_umbrella() {
        let on = Some(std::ffi::OsStr::new("1"));
        let off = Some(std::ffi::OsStr::new("0"));
        assert_eq!(follows_umbrella(None, on), Some(true));
        assert_eq!(follows_umbrella(off, on), Some(false));
        assert_eq!(follows_umbrella(on, off), Some(true));
        assert_eq!(follows_umbrella(None, None), None);
        assert_eq!(follows_umbrella(None, off), Some(false));
    }
}

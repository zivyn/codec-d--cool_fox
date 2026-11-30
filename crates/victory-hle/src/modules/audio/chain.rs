//! Where one XMA voice's contexts meet, and the rings they write.
//!
//! * `VICTORY_XMA_CHAIN` (off; `1` turns it on): a title that plays a voice
//!   through consecutive contexts hands the decoder's overlap from one to the
//!   next through the context's overlap buffer (word 8), which it copies as
//!   bytes. A decoder that starts every context cold decodes the first half
//!   frame without the overlap it is added to, and one that flushes at the
//!   end of its input emits the last half frame without the frame that
//!   completes it: both are wrong samples, at every seam. With the switch on,
//!   a context that has an overlap buffer keeps what its decoder carries
//!   there when its input runs out (in a layout of ours, below), and a
//!   context enabled with one that a context of the same channels and rate
//!   kept a moment ago goes on from it, once. (Idea and the carry itself:
//!   VIctory-NVIDIA's "XMA overlap chaining", written again here with a
//!   freshness check and the rate in the layout.)
//! * `VICTORY_XMA_RING_GUARD=1` (off): a voice whose ring address was freed
//!   by the title and given out again (the heap hands the lowest free device
//!   address first, so the next allocation of that size gets it) is not
//!   written to. The detection and its warning are always on; the guard only
//!   decides whether the block is still written.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use victory_formats::xma;

pub use victory_gpu::defaults::on_unless_off;

/// Whether contexts chain through their overlap buffers (read in `victory_gpu::defaults`, which the start-up line of
/// defaults reads too).
pub fn enabled() -> bool {
    // The tests of the chain run it on (the default is off, and the variable is read once per process).
    cfg!(test) || victory_gpu::defaults::xma_chain()
}

/// Whether a ring that is no longer the block it was enabled on is left alone.
pub fn ring_guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_XMA_RING_GUARD").is_some_and(|v| v == "1"))
}

/// Milliseconds since the first call, wrapping (a carry is read seconds
/// after it was written).
pub fn now_ms() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32
}

/// A carry older than this is another sound's: the title makes the next
/// context of a voice within the playing time of its ring.
pub const MAX_AGE_MS: u32 = 10_000;

/// The overlap buffer's layout: a tag, the channel count, the rate (word 1's
/// two bits), each of two channels' last block length (16 bits), the time it
/// was written (32 bits, `now_ms`), who wrote it (the context's index, 16
/// bits, and the generation of its enabling, 32 bits), the length of the
/// whole layout (16 bits) and a checksum of everything else (32 bits), then
/// half a frame per channel, interleaved, 16-bit. A title that copies the
/// buffer in part (it does not know our layout) leaves a length or a
/// checksum that does not fit, and the carry is ignored.
pub const TAG: [u8; 4] = *b"VXO3";
pub const HEADER: usize = 26;
const SUM_AT: usize = 22;

/// Bytes of the layout for `channels`.
pub fn bytes(channels: usize) -> usize {
    HEADER + xma::FRAME_SAMPLES / 2 * channels * 2
}

/// Which voice kept a carry: the context's index and the generation of its
/// enabling (the process counts every enable), so that a context enabled
/// again is not taken for the next one of a voice that goes on from the
/// carry it kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Owner {
    pub index: u32,
    pub generation: u32,
}

impl Owner {
    /// The owner of a voice enabled now on context `index`.
    pub fn enabled(index: u32) -> Owner {
        static ENABLES: AtomicU32 = AtomicU32::new(0);
        Owner {
            index,
            generation: ENABLES.fetch_add(1, Relaxed).wrapping_add(1),
        }
    }
}

/// FNV-1a over the layout but for its own checksum field.
fn checksum(buf: &[u8]) -> u32 {
    let mut sum = 0x811c_9dc5u32;
    for &b in buf[..SUM_AT].iter().chain(&buf[SUM_AT + 4..]) {
        sum = (sum ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    sum
}

/// Writes `carry` of `owner` to the start of `out` (`bytes(channels)` long).
pub fn write(
    out: &mut [u8],
    carry: &xma::Carry,
    channels: usize,
    rate: u8,
    now: u32,
    owner: Owner,
) {
    let out = &mut out[..bytes(channels)];
    out[..4].copy_from_slice(&TAG);
    out[4] = channels as u8;
    out[5] = rate;
    out[6..8].copy_from_slice(&carry.block_len[0].to_le_bytes());
    out[8..10].copy_from_slice(&carry.block_len[1].to_le_bytes());
    out[10..14].copy_from_slice(&now.to_le_bytes());
    out[14..16].copy_from_slice(&(owner.index as u16).to_le_bytes());
    out[16..20].copy_from_slice(&owner.generation.to_le_bytes());
    out[20..22].copy_from_slice(&(bytes(channels) as u16).to_le_bytes());
    for (pair, s) in out[HEADER..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&carry.samples)
    {
        pair.copy_from_slice(&s.to_le_bytes());
    }
    let sum = checksum(out);
    out[SUM_AT..SUM_AT + 4].copy_from_slice(&sum.to_le_bytes());
}

/// What a context's overlap buffer holds for it.
#[derive(Debug, PartialEq, Eq)]
pub enum Taken {
    /// What to go on from; the tag is cleared, so it is gone on from once.
    Carry(xma::Carry),
    /// No carry of this channel count and rate, or not a fresh one: left as
    /// it is.
    Nothing,
    /// A carry that does not add up (a title copied part of it, or wrote
    /// over it): ignored, and the tag is cleared.
    Damaged,
    /// A carry of the same context (or of a later enabling than this one's):
    /// the voice was restarted, not handed on; ignored, and the tag is
    /// cleared.
    Restarted,
}

/// What the context `who` of `channels` and `rate` goes on from, if another
/// context of the same ones kept it within `MAX_AGE_MS`.
pub fn take(buf: &mut [u8], channels: usize, rate: u8, now: u32, who: Owner) -> Taken {
    if buf.len() < bytes(channels)
        || buf[..4] != TAG
        || usize::from(buf[4]) != channels
        || buf[5] != rate
    {
        return Taken::Nothing;
    }
    let length = usize::from(u16::from_le_bytes([buf[20], buf[21]]));
    let sum = u32::from_le_bytes([
        buf[SUM_AT],
        buf[SUM_AT + 1],
        buf[SUM_AT + 2],
        buf[SUM_AT + 3],
    ]);
    if length != bytes(channels) || sum != checksum(&buf[..length]) {
        buf[..4].fill(0);
        return Taken::Damaged;
    }
    let written = u32::from_le_bytes([buf[10], buf[11], buf[12], buf[13]]);
    if now.wrapping_sub(written) > MAX_AGE_MS {
        return Taken::Nothing;
    }
    let saved = Owner {
        index: u32::from(u16::from_le_bytes([buf[14], buf[15]])),
        generation: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
    };
    // The context that kept it, enabled again, starts a sound of its own on
    // the buffer it left; so does an enabling that is not after the keeping.
    if saved.index == who.index & 0xffff || saved.generation >= who.generation {
        buf[..4].fill(0);
        return Taken::Restarted;
    }
    let carry = xma::Carry {
        block_len: [
            u16::from_le_bytes([buf[6], buf[7]]),
            u16::from_le_bytes([buf[8], buf[9]]),
        ],
        samples: buf[HEADER..bytes(channels)]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| i16::from_le_bytes(*p))
            .collect(),
    };
    buf[..4].fill(0);
    Taken::Carry(carry)
}

/// Takes the tag away: what was kept there is not for another context.
pub fn clear(buf: &mut [u8]) {
    if buf.len() >= 4 && buf[..4] == TAG {
        buf[..4].fill(0);
    }
}

static SAVED: AtomicU64 = AtomicU64::new(0);
static RESUMED: AtomicU64 = AtomicU64::new(0);
static NO_BUFFER: AtomicU64 = AtomicU64::new(0);
static NO_ROOM: AtomicU64 = AtomicU64::new(0);
static NEIGHBOUR: AtomicU64 = AtomicU64::new(0);
static DAMAGED: AtomicU64 = AtomicU64::new(0);
static RESTARTED: AtomicU64 = AtomicU64::new(0);
static RING_STALE: AtomicU64 = AtomicU64::new(0);

pub fn saved() {
    SAVED.fetch_add(1, Relaxed);
}

pub fn resumed() {
    RESUMED.fetch_add(1, Relaxed);
}

/// Why a context that ended did not keep its carry (its tail was flushed as
/// before).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotKept {
    /// Word 8 is 0.
    NoBuffer,
    /// No heap block holds the layout from there.
    NoRoom,
    /// Another enabled context's overlap buffer starts inside the layout: the
    /// title's buffers may be smaller than it, and it would write over the
    /// next.
    Neighbour,
}

pub fn not_kept(why: NotKept) {
    match why {
        NotKept::NoBuffer => &NO_BUFFER,
        NotKept::NoRoom => &NO_ROOM,
        NotKept::Neighbour => &NEIGHBOUR,
    }
    .fetch_add(1, Relaxed);
}

/// A carry that was found and not gone on from (see [`Taken`]).
pub fn ignored(taken: &Taken) {
    match taken {
        Taken::Damaged => DAMAGED.fetch_add(1, Relaxed),
        Taken::Restarted => RESTARTED.fetch_add(1, Relaxed),
        Taken::Carry(_) | Taken::Nothing => 0,
    };
}

static SPACING_SAID: AtomicBool = AtomicBool::new(false);

/// Whether the spacing of the title's overlap buffers was said (once per
/// process).
pub fn spacing_said() -> bool {
    SPACING_SAID.load(Relaxed)
}

pub fn set_spacing_said() {
    SPACING_SAID.store(true, Relaxed);
}

/// Whether this is the first carry refused for a neighbouring buffer.
pub fn first_neighbour() -> bool {
    static SAID: AtomicBool = AtomicBool::new(false);
    !SAID.swap(true, Relaxed)
}

/// What the stats window counted: carries kept, contexts that went on from
/// one, contexts that had no room to keep theirs (and why), carries found and
/// ignored, blocks aimed at a ring that is no longer the one enabled.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub saved: u64,
    pub resumed: u64,
    pub no_buffer: u64,
    pub no_room: u64,
    pub neighbour: u64,
    pub damaged: u64,
    pub restarted: u64,
    pub ring_stale: u64,
}

impl Window {
    /// Contexts that ended without keeping their carry, for any reason.
    pub fn not_kept(&self) -> u64 {
        self.no_buffer + self.no_room + self.neighbour
    }
}

pub fn take_window() -> Window {
    Window {
        saved: SAVED.swap(0, Relaxed),
        resumed: RESUMED.swap(0, Relaxed),
        no_buffer: NO_BUFFER.swap(0, Relaxed),
        no_room: NO_ROOM.swap(0, Relaxed),
        neighbour: NEIGHBOUR.swap(0, Relaxed),
        damaged: DAMAGED.swap(0, Relaxed),
        restarted: RESTARTED.swap(0, Relaxed),
        ring_stale: RING_STALE.swap(0, Relaxed),
    }
}

/// The block of the APU heap a voice's ring was in when it was enabled.
#[derive(Debug, Default)]
pub struct RingWatch {
    index: u32,
    /// The ring's device address (word 7) and the heap block holding it.
    base: u32,
    generation: Option<u64>,
    warned: bool,
    /// The last block aimed at a ring that was not the one enabled.
    pub stale: bool,
}

/// The voices (contexts) whose ring has been said to be stale: once each,
/// over every enabling of the context.
static SAID: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());

impl RingWatch {
    pub fn at(index: u32, base: u32, generation: Option<u64>) -> RingWatch {
        RingWatch {
            index,
            base,
            generation,
            ..RingWatch::default()
        }
    }

    /// Whether a block may go to the ring at `base`, which lies in the heap
    /// block of `generation` now. A ring address the title changed is a new
    /// ring; the same address in another block is the title's memory freed
    /// and given out again for something else.
    pub fn admits(&mut self, base: u32, generation: u64, guard: bool) -> bool {
        if base != self.base || self.generation.is_none() {
            self.base = base;
            self.generation = Some(generation);
            self.stale = false;
            return true;
        }
        if self.generation == Some(generation) {
            self.stale = false;
            return true;
        }
        self.stale = true;
        RING_STALE.fetch_add(1, Relaxed);
        !guard
    }

    /// Whether to say something about this voice's ring at warning level:
    /// once per voice, which is the context and not each enabling of it (a
    /// title that frees its rings routinely would say it for every sound).
    /// Later ones go to the debug log.
    fn first_say(&mut self) -> bool {
        if self.warned {
            return false;
        }
        self.warned = true;
        let first = SAID
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(self.index);
        if !first {
            tracing::debug!(
                index = self.index,
                ring = self.base,
                "XMA voice: its ring is stale again (said before for this context)"
            );
        }
        first
    }

    /// Says once per voice that its ring is not what it was enabled on:
    /// `written` is whether the block still went there. Whether it was said
    /// at warning level.
    pub fn report(&mut self, written: bool) -> bool {
        if !self.first_say() {
            return false;
        }
        tracing::warn!(
            index = self.index,
            ring = self.base,
            written,
            "XMA voice: its ring address now lies in another block of the APU heap than \
             the one it was enabled on (the title freed it and the heap gave it out again); \
             the title's own memory there is not an XMA ring any more \
             (VICTORY_XMA_RING_GUARD=1 stops the writes)"
        );
        true
    }

    /// Says once per voice that its ring is not in the heap at all.
    pub fn report_unmapped(&mut self) -> bool {
        if !self.warned {
            RING_STALE.fetch_add(1, Relaxed);
        }
        if !self.first_say() {
            return false;
        }
        tracing::warn!(
            index = self.index,
            ring = self.base,
            "XMA voice: its ring address is not in the APU heap (freed by the title while \
             the voice is enabled); nothing is written"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(channels: usize) -> xma::Carry {
        xma::Carry {
            block_len: [512, 256],
            samples: (0..xma::FRAME_SAMPLES / 2 * channels)
                .map(|i| ((i as f32 * 0.1).sin() * 9000.0) as i16)
                .collect(),
        }
    }

    /// The voice that keeps a carry, and the one that goes on from it.
    const SAVER: Owner = Owner {
        index: 3,
        generation: 10,
    };
    const NEXT: Owner = Owner {
        index: 4,
        generation: 11,
    };

    #[test]
    fn the_switches_read_their_text() {
        assert!(on_unless_off(None));
        assert!(on_unless_off(Some("1")));
        assert!(!on_unless_off(Some("0")));
        assert!(!on_unless_off(Some(" off ")));
    }

    #[test]
    fn a_carry_goes_through_the_buffer_once() {
        for channels in 1..=2 {
            let carry = tone(channels);
            let mut buffer = vec![0u8; 0x800];
            write(&mut buffer, &carry, channels, 3, 1000, SAVER);
            // Another channel count or rate does not take it, and leaves it.
            assert_eq!(
                take(&mut buffer, 3 - channels, 3, 1100, NEXT),
                Taken::Nothing
            );
            assert_eq!(take(&mut buffer, channels, 2, 1100, NEXT), Taken::Nothing);
            assert_eq!(
                take(&mut buffer, channels, 3, 1100, NEXT),
                Taken::Carry(carry)
            );
            assert_eq!(take(&mut buffer, channels, 3, 1100, NEXT), Taken::Nothing);
        }
    }

    #[test]
    fn a_carry_of_another_sound_is_not_taken() {
        let carry = tone(1);
        let mut buffer = vec![0u8; 0x800];
        write(&mut buffer, &carry, 1, 3, 1000, SAVER);
        assert_eq!(
            take(&mut buffer, 1, 3, 1000 + MAX_AGE_MS + 1, NEXT),
            Taken::Nothing,
            "too old"
        );
        assert_eq!(
            take(&mut buffer, 1, 3, 1000 + MAX_AGE_MS, NEXT),
            Taken::Carry(carry)
        );
        // Time wraps.
        let carry = tone(2);
        write(&mut buffer, &carry, 2, 3, u32::MAX - 5, SAVER);
        assert_eq!(take(&mut buffer, 2, 3, 20, NEXT), Taken::Carry(carry));
        // A buffer that is too short or was never written.
        assert_eq!(take(&mut buffer[..100], 2, 3, 20, NEXT), Taken::Nothing);
        assert_eq!(take(&mut vec![0u8; 0x800], 1, 3, 20, NEXT), Taken::Nothing);
    }

    #[test]
    fn clearing_takes_the_tag_away() {
        let mut buffer = vec![0u8; 0x800];
        write(&mut buffer, &tone(1), 1, 3, 5, SAVER);
        clear(&mut buffer);
        assert_eq!(take(&mut buffer, 1, 3, 5, NEXT), Taken::Nothing);
        clear(&mut buffer[..2]);
    }

    /// A title that copies the overlap buffer by its own size (smaller than
    /// our layout) hands the next context the head of the carry and what it
    /// had there before: ignored, and gone.
    #[test]
    fn a_partial_copy_of_the_carry_is_ignored() {
        for channels in 1..=2 {
            let mut kept = vec![0u8; 0x800];
            write(&mut kept, &tone(channels), channels, 3, 1000, SAVER);
            let whole = bytes(channels);
            // Cut anywhere past the tag; the rest is another sound's carry,
            // or nothing.
            let mut other = vec![0u8; 0x800];
            write(&mut other, &tone(channels), channels, 3, 1000, SAVER);
            other[HEADER + 4..whole].fill(0x55);
            for cut in [HEADER, HEADER + 2, whole / 2, whole - 2] {
                for rest in [vec![0u8; 0x800], other.clone()] {
                    let mut copy = rest;
                    copy[..cut].copy_from_slice(&kept[..cut]);
                    assert_eq!(
                        take(&mut copy, channels, 3, 1100, NEXT),
                        Taken::Damaged,
                        "{channels} channels cut at {cut}"
                    );
                    assert_eq!(copy[..4], [0u8; 4], "the tag is gone");
                    assert_eq!(take(&mut copy, channels, 3, 1100, NEXT), Taken::Nothing);
                }
            }
            // One byte of a sample or of the header changed.
            for at in [10, 14, 16, HEADER, whole - 1] {
                let mut copy = kept.clone();
                copy[at] ^= 0x10;
                let got = take(&mut copy, channels, 3, 1100, NEXT);
                assert!(matches!(got, Taken::Damaged), "byte {at}: {got:?}");
            }
            // The whole of it is taken.
            assert!(matches!(
                take(&mut kept, channels, 3, 1100, NEXT),
                Taken::Carry(_)
            ));
        }
    }

    /// A voice restarted on the same buffer is not the voice that goes on
    /// from the carry the earlier sound kept there.
    #[test]
    fn a_voice_restarted_on_the_buffer_does_not_go_on_from_the_old_tail() {
        let mut buffer = vec![0u8; 0x800];
        // The same context enabled again, later: a restart. The tag is gone.
        write(&mut buffer, &tone(1), 1, 3, 1000, SAVER);
        let again = Owner {
            index: SAVER.index,
            generation: 99,
        };
        assert_eq!(take(&mut buffer, 1, 3, 1100, again), Taken::Restarted);
        assert_eq!(take(&mut buffer, 1, 3, 1100, NEXT), Taken::Nothing);
        // An enabling that is not after the keeping one is not a hand-over.
        write(&mut buffer, &tone(1), 1, 3, 1000, SAVER);
        let before = Owner {
            index: 8,
            generation: SAVER.generation,
        };
        assert_eq!(take(&mut buffer, 1, 3, 1100, before), Taken::Restarted);
        // Another context, enabled after, goes on from it.
        write(&mut buffer, &tone(1), 1, 3, 1000, SAVER);
        assert_eq!(take(&mut buffer, 1, 3, 1100, NEXT), Taken::Carry(tone(1)));
        // Generations count up, whatever the context.
        let (a, b) = (Owner::enabled(7), Owner::enabled(7));
        assert!(b.generation != a.generation);
    }

    #[test]
    fn a_ring_given_out_again_is_found() {
        let mut ring = RingWatch::at(7, 0x20000, Some(4));
        assert!(ring.admits(0x20000, 4, true));
        assert!(!ring.stale);
        // The same address in another block: the guard holds the block back.
        assert!(!ring.admits(0x20000, 9, true));
        assert!(ring.stale);
        // Without the guard it is written, and still known to be stale.
        assert!(ring.admits(0x20000, 9, false));
        assert!(ring.stale);
        // A ring the title moved is a new ring.
        assert!(ring.admits(0x30000, 9, true));
        assert!(!ring.stale);
        assert!(ring.admits(0x30000, 9, true));
        // A voice whose ring was not in the heap at its enabling learns it.
        let mut late = RingWatch::at(9100, 0x40000, None);
        assert!(late.admits(0x40000, 12, true));
        assert!(!late.admits(0x40000, 13, true));
        assert!(late.report(false));
        assert!(!late.report(false));
    }

    /// The warning is once per voice (the context), not per enabling: a title
    /// that frees its rings as it goes would say it for every sound.
    #[test]
    fn the_stale_ring_is_said_once_per_voice() {
        let (a, b) = (9101, 9102);
        for round in 0..3 {
            // Each enabling is a new watch of the same context.
            let mut watch = RingWatch::at(a, 0x20000, Some(1));
            assert_eq!(watch.report(true), round == 0, "enabling {round}");
            assert!(!watch.report(true), "and once within it");
            let mut unmapped = RingWatch::at(a, 0x20000, Some(1));
            assert!(
                !unmapped.report_unmapped(),
                "the same voice, the other kind"
            );
        }
        // Another voice has its own.
        let mut other = RingWatch::at(b, 0x20000, Some(1));
        assert!(other.report_unmapped());
        assert!(!other.report_unmapped());
        assert!(!RingWatch::at(b, 0x20000, Some(2)).report(false));
    }
}

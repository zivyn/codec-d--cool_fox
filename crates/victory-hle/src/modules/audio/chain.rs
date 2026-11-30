//! Where one XMA voice's contexts meet, and the rings they write.
//!
//! * `VICTORY_XMA_CHAIN` (on; `0` turns it off): a title that plays a voice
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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use victory_formats::xma;

/// A switch that is on unless its variable is `0`, `off` or `false`.
pub fn on_unless_off(text: Option<&str>) -> bool {
    !text.is_some_and(|t| matches!(t.trim(), "0" | "off" | "false"))
}

/// Whether contexts chain through their overlap buffers.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_unless_off(std::env::var("VICTORY_XMA_CHAIN").ok().as_deref()))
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
/// was written (32 bits, `now_ms`), then half a frame per channel,
/// interleaved, 16-bit.
pub const TAG: [u8; 4] = *b"VXO2";
pub const HEADER: usize = 14;

/// Bytes of the layout for `channels`.
pub fn bytes(channels: usize) -> usize {
    HEADER + xma::FRAME_SAMPLES / 2 * channels * 2
}

/// Writes `carry` to the start of `out` (`bytes(channels)` long).
pub fn write(out: &mut [u8], carry: &xma::Carry, channels: usize, rate: u8, now: u32) {
    out[..4].copy_from_slice(&TAG);
    out[4] = channels as u8;
    out[5] = rate;
    out[6..8].copy_from_slice(&carry.block_len[0].to_le_bytes());
    out[8..10].copy_from_slice(&carry.block_len[1].to_le_bytes());
    out[10..14].copy_from_slice(&now.to_le_bytes());
    for (pair, s) in out[HEADER..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&carry.samples)
    {
        pair.copy_from_slice(&s.to_le_bytes());
    }
}

/// What a context of `channels` and `rate` goes on from, if a context of the
/// same ones kept it within `MAX_AGE_MS`; the tag is cleared, so it is gone
/// on from once.
pub fn take(buf: &mut [u8], channels: usize, rate: u8, now: u32) -> Option<xma::Carry> {
    if buf.len() < bytes(channels)
        || buf[..4] != TAG
        || usize::from(buf[4]) != channels
        || buf[5] != rate
    {
        return None;
    }
    let written = u32::from_le_bytes([buf[10], buf[11], buf[12], buf[13]]);
    if now.wrapping_sub(written) > MAX_AGE_MS {
        return None;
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
    Some(carry)
}

/// Takes the tag away: what was kept there is not for another context.
pub fn clear(buf: &mut [u8]) {
    if buf.len() >= 4 && buf[..4] == TAG {
        buf[..4].fill(0);
    }
}

static SAVED: AtomicU64 = AtomicU64::new(0);
static RESUMED: AtomicU64 = AtomicU64::new(0);
static NOT_KEPT: AtomicU64 = AtomicU64::new(0);
static RING_STALE: AtomicU64 = AtomicU64::new(0);

pub fn saved() {
    SAVED.fetch_add(1, Relaxed);
}

pub fn resumed() {
    RESUMED.fetch_add(1, Relaxed);
}

/// A context that ended without an overlap buffer to keep its carry in (its
/// tail was flushed as before).
pub fn not_kept() {
    NOT_KEPT.fetch_add(1, Relaxed);
}

/// What the stats window counted: carries kept, contexts that went on from
/// one, contexts that had no room to keep theirs, blocks aimed at a ring
/// that is no longer the one enabled.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub saved: u64,
    pub resumed: u64,
    pub not_kept: u64,
    pub ring_stale: u64,
}

pub fn take_window() -> Window {
    Window {
        saved: SAVED.swap(0, Relaxed),
        resumed: RESUMED.swap(0, Relaxed),
        not_kept: NOT_KEPT.swap(0, Relaxed),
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

    /// Says once per voice that its ring is not what it was enabled on:
    /// `written` is whether the block still went there.
    pub fn report(&mut self, written: bool) {
        if self.warned {
            return;
        }
        self.warned = true;
        tracing::warn!(
            index = self.index,
            ring = self.base,
            written,
            "XMA voice: its ring address now lies in another block of the APU heap than \
             the one it was enabled on (the title freed it and the heap gave it out again); \
             the title's own memory there is not an XMA ring any more \
             (VICTORY_XMA_RING_GUARD=1 stops the writes)"
        );
    }

    /// Says once per voice that its ring is not in the heap at all.
    pub fn report_unmapped(&mut self) {
        if self.warned {
            return;
        }
        self.warned = true;
        RING_STALE.fetch_add(1, Relaxed);
        tracing::warn!(
            index = self.index,
            ring = self.base,
            "XMA voice: its ring address is not in the APU heap (freed by the title while \
             the voice is enabled); nothing is written"
        );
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
            write(&mut buffer, &carry, channels, 3, 1000);
            // Another channel count or rate does not take it, and leaves it.
            assert!(take(&mut buffer, 3 - channels, 3, 1100).is_none());
            assert!(take(&mut buffer, channels, 2, 1100).is_none());
            assert_eq!(take(&mut buffer, channels, 3, 1100), Some(carry));
            assert!(take(&mut buffer, channels, 3, 1100).is_none(), "once");
        }
    }

    #[test]
    fn a_carry_of_another_sound_is_not_taken() {
        let carry = tone(1);
        let mut buffer = vec![0u8; 0x800];
        write(&mut buffer, &carry, 1, 3, 1000);
        assert!(
            take(&mut buffer, 1, 3, 1000 + MAX_AGE_MS + 1).is_none(),
            "too old"
        );
        assert_eq!(take(&mut buffer, 1, 3, 1000 + MAX_AGE_MS), Some(carry));
        // Time wraps.
        let carry = tone(2);
        write(&mut buffer, &carry, 2, 3, u32::MAX - 5);
        assert_eq!(take(&mut buffer, 2, 3, 20), Some(carry));
        // A buffer that is too short or was never written.
        assert!(take(&mut buffer[..100], 2, 3, 20).is_none());
        assert!(take(&mut vec![0u8; 0x800], 1, 3, 20).is_none());
    }

    #[test]
    fn clearing_takes_the_tag_away() {
        let mut buffer = vec![0u8; 0x800];
        write(&mut buffer, &tone(1), 1, 3, 5);
        clear(&mut buffer);
        assert!(take(&mut buffer, 1, 3, 5).is_none());
        clear(&mut buffer[..2]);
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
        let mut late = RingWatch::at(1, 0x40000, None);
        assert!(late.admits(0x40000, 12, true));
        assert!(!late.admits(0x40000, 13, true));
        late.report(false);
        late.report(false);
    }
}

//! The file the audio recorder (`capture`) writes and what it counts of what
//! it wrote: a 44-byte header of a 48 kHz stereo 16-bit PCM wav, the counts of
//! a recording (packets, discontinuities the system flagged, stretches where
//! nothing was played, the loudest sample, samples at full scale) and the
//! limit on its size. Kept apart from the recorder, which needs Windows and
//! the diagnostics build, so that the counts and the limit are tested.

pub const RATE: u32 = 48_000;
pub const FRAME_BYTES: usize = 4;
/// A frame of the float recording (`VICTORY_AUDIO_CAPTURE_FLOAT`): two
/// 32-bit floats.
pub const FLOAT_FRAME_BYTES: usize = 8;

/// The longest recording by default, in seconds (230 MB of wav).
pub const DEFAULT_MAX_SECONDS: u32 = 1200;

/// The header of a wav of `frames` frames; the sizes saturate where a wav's
/// 32-bit sizes would wrap.
pub fn header(frames: u64) -> [u8; 44] {
    let data = u32::try_from(frames * FRAME_BYTES as u64).unwrap_or(u32::MAX - 36);
    let mut h = [0u8; 44];
    let fields: [(&[u8], usize); 11] = [
        (b"RIFF", 0),
        (&(36 + data).to_le_bytes(), 4),
        (b"WAVEfmt ", 8),
        (&16u32.to_le_bytes(), 16),
        (&1u16.to_le_bytes(), 20),
        (&2u16.to_le_bytes(), 22),
        (&RATE.to_le_bytes(), 24),
        (&(RATE * FRAME_BYTES as u32).to_le_bytes(), 28),
        (&(FRAME_BYTES as u16).to_le_bytes(), 32),
        (&16u16.to_le_bytes(), 34),
        (b"data", 36),
    ];
    for (bytes, at) in fields {
        h[at..at + bytes.len()].copy_from_slice(bytes);
    }
    h[40..].copy_from_slice(&data.to_le_bytes());
    h
}

/// The header of a wav of `frames` frames of 48 kHz stereo 32-bit floats
/// (format 3, as the system's own float captures are read).
pub fn header_float(frames: u64) -> [u8; 44] {
    let data = u32::try_from(frames * FLOAT_FRAME_BYTES as u64).unwrap_or(u32::MAX - 36);
    let mut h = [0u8; 44];
    let fields: [(&[u8], usize); 11] = [
        (b"RIFF", 0),
        (&(36 + data).to_le_bytes(), 4),
        (b"WAVEfmt ", 8),
        (&16u32.to_le_bytes(), 16),
        (&3u16.to_le_bytes(), 20),
        (&2u16.to_le_bytes(), 22),
        (&RATE.to_le_bytes(), 24),
        (&(RATE * FLOAT_FRAME_BYTES as u32).to_le_bytes(), 28),
        (&(FLOAT_FRAME_BYTES as u16).to_le_bytes(), 32),
        (&32u16.to_le_bytes(), 34),
        (b"data", 36),
    ];
    for (bytes, at) in fields {
        h[at..at + bytes.len()].copy_from_slice(bytes);
    }
    h[40..].copy_from_slice(&data.to_le_bytes());
    h
}

/// The frames a recording may hold: `VICTORY_AUDIO_CAPTURE_MAX_S` seconds
/// (default [`DEFAULT_MAX_SECONDS`]; 0 or text that is not a number take
/// the default).
pub fn max_frames(text: Option<&str>) -> u64 {
    let seconds = text
        .and_then(|t| t.trim().parse::<u32>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(DEFAULT_MAX_SECONDS);
    u64::from(seconds) * u64::from(RATE)
}

/// Whether `path` is on the drive the system lives on (`system_drive` is
/// `C:`): nothing of the work goes there.
pub fn on_system_drive(path: &str, system_drive: &str) -> bool {
    let drive = system_drive.trim_end_matches(['\\', '/']);
    drive.len() == 2
        && path
            .get(..2)
            .is_some_and(|head| head.eq_ignore_ascii_case(drive))
}

/// What a recording held, counted as it was written.
#[derive(Debug, Default, PartialEq, Eq, Clone)]
pub struct Tally {
    /// Frames written, silence of the gaps included.
    pub frames: u64,
    pub packets: u64,
    /// Packets the system flagged as a discontinuity (the stream lost or
    /// repeated data before it).
    pub discontinuities: u64,
    /// Packets the system flagged as silent.
    pub silent_packets: u64,
    /// Stretches where nothing was played (no packet), written as silence,
    /// and the frames they filled.
    pub gaps: u64,
    pub gap_frames: u64,
    /// The largest absolute sample (0..=32768) and the samples at full scale.
    pub peak: u32,
    pub clipped: u64,
    /// Frames not written because the recording was full.
    pub dropped_frames: u64,
}

impl Tally {
    /// A packet of `bytes` (16-bit samples, interleaved) that is written.
    pub fn packet(&mut self, bytes: &[u8], discontinuity: bool, silent: bool) {
        self.packets += 1;
        self.frames += (bytes.len() / FRAME_BYTES) as u64;
        self.discontinuities += u64::from(discontinuity);
        self.silent_packets += u64::from(silent);
        if silent {
            return;
        }
        for pair in bytes.as_chunks::<2>().0 {
            let magnitude = i16::from_le_bytes(*pair).unsigned_abs();
            self.peak = self.peak.max(u32::from(magnitude));
            self.clipped += u64::from(magnitude >= 32_767);
        }
    }

    /// `frames` of silence written for a stretch with no packet.
    pub fn gap(&mut self, frames: u64) {
        self.gaps += 1;
        self.gap_frames += frames;
        self.frames += frames;
    }

    /// `frames` of a packet that is not written.
    pub fn dropped(&mut self, frames: u64) {
        self.dropped_frames += frames;
    }

    /// A whole packet that is not written (the recording is full): it is
    /// still counted, with the flag the system gave it.
    pub fn skipped(&mut self, frames: u64, discontinuity: bool) {
        self.packets += 1;
        self.discontinuities += u64::from(discontinuity);
        self.dropped(frames);
    }

    /// The lines of the file written beside the wav.
    pub fn text(&self) -> String {
        let seconds = self.frames as f64 / f64::from(RATE);
        format!(
            "seconds={seconds:.2}\npackets={}\ndiscontinuities={}\nsilent_packets={}\ngaps={}\ngap_ms={}\npeak={}\nclipped_samples={}\ndropped_seconds={:.2}\n",
            self.packets,
            self.discontinuities,
            self.silent_packets,
            self.gaps,
            self.gap_frames * 1000 / u64::from(RATE),
            self.peak,
            self.clipped,
            self.dropped_frames as f64 / f64::from(RATE),
        )
    }
}

/// What a float recording held: the same counts as [`Tally`], for floats, and
/// the numbers that are not numbers, which 16 bits cannot hold. The float
/// recording is the system's own mix before any conversion of ours: if it is
/// clean where the 16-bit one is noise, the 16-bit conversion is at fault.
#[derive(Debug, Default, PartialEq, Clone)]
pub struct FloatTally {
    pub frames: u64,
    pub packets: u64,
    pub discontinuities: u64,
    pub silent_packets: u64,
    pub gaps: u64,
    pub gap_frames: u64,
    /// The largest absolute sample.
    pub peak: f32,
    /// Samples at or past full scale (an absolute value of 0.9985 or more).
    pub clipped: u64,
    /// Samples that are not numbers.
    pub non_finite: u64,
    pub dropped_frames: u64,
}

impl FloatTally {
    /// A packet of `bytes` (32-bit floats, interleaved) that is written.
    pub fn packet(&mut self, bytes: &[u8], discontinuity: bool, silent: bool) {
        self.packets += 1;
        self.frames += (bytes.len() / FLOAT_FRAME_BYTES) as u64;
        self.discontinuities += u64::from(discontinuity);
        self.silent_packets += u64::from(silent);
        if silent {
            return;
        }
        for word in bytes.as_chunks::<4>().0 {
            let s = f32::from_le_bytes(*word);
            if !s.is_finite() {
                self.non_finite += 1;
                continue;
            }
            let magnitude = s.abs();
            self.peak = self.peak.max(magnitude);
            self.clipped += u64::from(magnitude >= 0.9985);
        }
    }

    pub fn gap(&mut self, frames: u64) {
        self.gaps += 1;
        self.gap_frames += frames;
        self.frames += frames;
    }

    pub fn dropped(&mut self, frames: u64) {
        self.dropped_frames += frames;
    }

    pub fn skipped(&mut self, frames: u64, discontinuity: bool) {
        self.packets += 1;
        self.discontinuities += u64::from(discontinuity);
        self.dropped(frames);
    }

    /// The lines of the file written beside the float wav.
    pub fn text(&self) -> String {
        let seconds = self.frames as f64 / f64::from(RATE);
        format!(
            "seconds={seconds:.2}\npackets={}\ndiscontinuities={}\nsilent_packets={}\ngaps={}\ngap_ms={}\npeak={:.4}\nclipped_samples={}\nnon_finite_samples={}\ndropped_seconds={:.2}\n",
            self.packets,
            self.discontinuities,
            self.silent_packets,
            self.gaps,
            self.gap_frames * 1000 / u64::from(RATE),
            self.peak,
            self.clipped,
            self.non_finite,
            self.dropped_frames as f64 / f64::from(RATE),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm(samples: &[i16]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[test]
    fn the_header_is_a_48k_stereo_16_bit_wav_of_the_frames_written() {
        let h = header(48_000);
        assert_eq!(&h[..4], b"RIFF");
        assert_eq!(&h[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes([h[22], h[23]]), 2);
        assert_eq!(u32::from_le_bytes(h[24..28].try_into().unwrap()), 48_000);
        assert_eq!(u32::from_le_bytes(h[28..32].try_into().unwrap()), 192_000);
        assert_eq!(u16::from_le_bytes([h[34], h[35]]), 16);
        assert_eq!(u32::from_le_bytes(h[40..44].try_into().unwrap()), 192_000);
        assert_eq!(
            u32::from_le_bytes(h[4..8].try_into().unwrap()),
            36 + 192_000
        );
        // Past what 32 bits hold the sizes stay valid.
        let big = header(u64::MAX / 8);
        assert_eq!(
            u32::from_le_bytes(big[40..44].try_into().unwrap()),
            u32::MAX - 36
        );
    }

    #[test]
    fn the_size_is_bounded_by_seconds() {
        assert_eq!(max_frames(None), 1200 * 48_000);
        assert_eq!(max_frames(Some("60")), 60 * 48_000);
        assert_eq!(max_frames(Some(" 5 ")), 5 * 48_000);
        assert_eq!(max_frames(Some("0")), 1200 * 48_000);
        assert_eq!(max_frames(Some("many")), 1200 * 48_000);
        // The default holds well under the 4 GiB a wav can name.
        assert!(max_frames(None) * FRAME_BYTES as u64 + 44 < u64::from(u32::MAX));
    }

    #[test]
    fn nothing_is_written_to_the_system_drive() {
        assert!(on_system_drive(r"C:\Users\x\a.wav", "C:"));
        assert!(on_system_drive(r"c:/a.wav", "C:"));
        assert!(!on_system_drive(r"G:\victory-work\runs\a.wav", "C:"));
        assert!(!on_system_drive("a.wav", "C:"));
        assert!(!on_system_drive(r"C:\a.wav", ""));
    }

    #[test]
    fn a_recording_counts_what_it_wrote() {
        let mut t = Tally::default();
        // Two frames: one at full scale on the left, a quiet one.
        t.packet(&pcm(&[32_767, -100, 300, -32_768]), false, false);
        t.packet(&pcm(&[0, 0, 0, 0]), true, true);
        t.gap(480);
        t.dropped(10);
        // A packet that comes when the recording is full is counted, not kept.
        t.skipped(480, true);
        assert_eq!(t.frames, 2 + 2 + 480);
        assert_eq!((t.packets, t.discontinuities, t.silent_packets), (3, 2, 1));
        assert_eq!((t.gaps, t.gap_frames), (1, 480));
        assert_eq!((t.peak, t.clipped), (32_768, 2));
        assert_eq!(t.dropped_frames, 490);
        let text = t.text();
        assert!(text.contains("gap_ms=10\n"), "{text}");
        assert!(text.contains("discontinuities=2\n"), "{text}");
        assert!(text.contains("clipped_samples=2\n"), "{text}");
    }

    fn floats(samples: &[f32]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[test]
    fn the_float_header_is_a_48k_stereo_32_bit_float_wav() {
        let h = header_float(48_000);
        assert_eq!(&h[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes([h[20], h[21]]), 3);
        assert_eq!(u16::from_le_bytes([h[22], h[23]]), 2);
        assert_eq!(u32::from_le_bytes(h[28..32].try_into().unwrap()), 384_000);
        assert_eq!(u16::from_le_bytes([h[32], h[33]]), 8);
        assert_eq!(u16::from_le_bytes([h[34], h[35]]), 32);
        assert_eq!(u32::from_le_bytes(h[40..44].try_into().unwrap()), 384_000);
        let big = header_float(u64::MAX / 16);
        assert_eq!(
            u32::from_le_bytes(big[40..44].try_into().unwrap()),
            u32::MAX - 36
        );
    }

    #[test]
    fn a_float_recording_counts_peaks_full_scale_and_numbers_that_are_not() {
        let mut t = FloatTally::default();
        // Two frames: 0.5 and -1.2, then NaN and infinity, then a quiet one.
        t.packet(&floats(&[0.5, -1.2, f32::NAN, f32::INFINITY]), false, false);
        t.packet(&floats(&[0.01, -0.02]), true, false);
        t.packet(&floats(&[0.0, 0.0]), false, true);
        t.gap(480);
        t.skipped(480, true);
        assert_eq!(t.frames, 2 + 1 + 1 + 480);
        assert_eq!((t.packets, t.discontinuities, t.silent_packets), (4, 2, 1));
        assert_eq!((t.clipped, t.non_finite), (1, 2));
        assert!((t.peak - 1.2).abs() < 1e-6);
        assert_eq!(t.dropped_frames, 480);
        let text = t.text();
        assert!(text.contains("non_finite_samples=2\n"), "{text}");
        assert!(text.contains("peak=1.2000\n"), "{text}");
    }
}

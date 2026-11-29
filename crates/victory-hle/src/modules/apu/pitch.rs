//! The pitch of an Opus stream (`VICTORY_OPUS_PITCH=1`): the console's
//! decoder resamples what it decodes by a pitch the title sets per packet
//! (a start pitch at activation, then a target and a ramp). A windowed-sinc
//! resampler (Kaiser, 16 taps each side at pitch 1, wider below the Nyquist
//! rate when the pitch is above 1) that keeps its position and its last
//! input frames between packets, so that packet edges are as smooth as the
//! signal and nothing is added to them.
//!
//! The title does not send a ratio: every Process command of every run read
//! carries a target of 48000.0 and a ramp of 0.0 (the Opus rate, so unity).
//! A value above [`RATE_ABOVE`] is therefore a rate in Hz and its ratio is
//! the value over 48000; a smaller one is the ratio itself. Without this,
//! 48000.0 was clamped to the largest pitch and the stream played four
//! times too fast.
//!
//! Assumed, since nothing documents it: a pitch of `p` plays the sound `p`
//! times as fast (its frequency is multiplied by `p`); the ramp is the most
//! the pitch moves toward the target in one packet, and 0 means at once;
//! the frames asked for in a command (`frame_count`) bound the frames
//! given out. A pitch of 1 from the start costs nothing: the packet is
//! copied as before, until the first one that is not 1 (after which the
//! stream stays on the resampler, so that its delay does not come and go).

use std::sync::OnceLock;

use crate::modules::audio::denormal::{flush, flush_all};

/// Taps each side of the centre at pitch 1.
const HALF: usize = 16;
/// Table steps per input frame.
const RES: usize = 512;
const KAISER_BETA: f64 = 8.0;
pub const MIN_PITCH: f32 = 0.25;
pub const MAX_PITCH: f32 = 4.0;
/// Frames of input kept: enough for the widest kernel on both sides.
const HIST: usize = 2 * HALF * MAX_PITCH as usize + 4;
/// Frames of the widest kernel's reach each side of a centre that the kept frames hold before the next one to give out.
const MARGIN: usize = HALF * MAX_PITCH as usize + 2;
/// Frames of input a packet may leave unrendered (`limit` reached below pitch 1) to be given out with the next one:
/// 100 ms at 48 kHz. More than that is skipped (a seam) so that the stream does not fall further and further behind.
const BACKLOG: usize = 4800;

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..40 {
        term *= (x / 2.0 / k as f64).powi(2);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The windowed sinc at `x` input frames from the centre, in steps of 1/`RES`.
fn table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let norm = bessel_i0(KAISER_BETA);
        (0..=HALF * RES + 1)
            .map(|i| {
                let x = i as f64 / RES as f64;
                let u = x / HALF as f64;
                if u >= 1.0 {
                    return 0.0;
                }
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                (sinc * bessel_i0(KAISER_BETA * (1.0 - u * u).sqrt()) / norm) as f32
            })
            .collect()
    })
}

/// The rate a pitch in Hz is relative to: the Opus output rate.
pub const UNIT_RATE: f32 = 48_000.0;
/// Values above this are rates in Hz, below it ratios (the clamp's top is 4).
pub const RATE_ABOVE: f32 = 64.0;

/// The units a title's pitch is in: 1 for a ratio, [`UNIT_RATE`] for Hz.
pub fn unit_of(value: f32) -> f32 {
    if value.is_finite() && value > RATE_ABOVE {
        UNIT_RATE
    } else {
        1.0
    }
}

/// A pitch as a ratio, from whichever units the title used.
pub fn ratio(value: f32) -> f32 {
    sane(value / unit_of(value))
}

/// Whether a title's target pitch is unity (in either units; 0 and NaN too).
pub fn is_unity(target: f32) -> bool {
    ratio(target) == 1.0
}

fn sane(pitch: f32) -> f32 {
    if pitch.is_finite() && pitch > 0.0 {
        pitch.clamp(MIN_PITCH, MAX_PITCH)
    } else {
        1.0
    }
}

pub struct Pitcher {
    channels: usize,
    /// Where the pitch is (where the last packet ended), as a ratio.
    pub pitch: f32,
    /// The units the title speaks in (1 or [`UNIT_RATE`]), for what is echoed back.
    unit: f32,
    engaged: bool,
    /// The next frame to give out, in input frames from the start of the
    /// next packet (negative: among the kept ones).
    pos: f64,
    /// The last `HIST` frames of input, interleaved, and with them the frames a packet ran out of room for
    /// (`limit`) and could not give out yet, up to `BACKLOG` more.
    hist: Vec<f32>,
}

impl Pitcher {
    pub fn new(channels: usize, start_pitch: f32) -> Self {
        let channels = channels.clamp(1, 8);
        Pitcher {
            channels,
            pitch: ratio(start_pitch),
            unit: unit_of(start_pitch),
            engaged: false,
            pos: 0.0,
            hist: vec![0.0; HIST * channels],
        }
    }

    /// A stream's reset: the signal starts over; the pitch stays.
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0.0;
        self.engaged = false;
    }

    /// The pitch in the units the title uses, for the result of a packet.
    pub fn echoed(&self) -> f32 {
        self.pitch * self.unit
    }

    /// Notes the units of a packet's target (a 0 or NaN says nothing).
    pub fn observe(&mut self, target: f32) {
        if target.is_finite() && target > 0.0 {
            self.unit = unit_of(target);
        }
    }

    /// Where the pitch will be after a packet with this target and ramp
    /// (in the title's units: a ramp in Hz goes with a target in Hz).
    pub fn next_pitch(&self, target: f32, ramp: f32) -> f32 {
        let ramp = ramp / unit_of(target);
        let target = ratio(target);
        if ramp > 0.0 {
            sane(self.pitch + (target - self.pitch).clamp(-ramp, ramp))
        } else {
            target
        }
    }

    /// Whether the packet has to go through [`Pitcher::process`]: the
    /// stream is on the resampler already, or this is its first move off 1.
    pub fn needed(&self, target: f32, ramp: f32) -> bool {
        self.engaged || self.pitch != 1.0 || self.next_pitch(target, ramp) != 1.0
    }

    /// A packet that goes through as it is (pitch 1): the stream's last
    /// frames are kept, so that the first packet to be resampled goes on
    /// from where the last one ended.
    pub fn pass(&mut self, input: &[f32]) {
        let ch = self.channels;
        let keep = HIST * ch;
        // (What a packet left unrendered is not given out: the stream is at pitch 1 as it is.)
        if self.hist.len() > keep {
            self.hist.drain(..self.hist.len() - keep);
        }
        if input.len() >= keep {
            self.hist.copy_from_slice(&input[input.len() - keep..]);
        } else {
            self.hist.rotate_left(input.len());
            let at = keep - input.len();
            self.hist[at..].copy_from_slice(input);
        }
        // What the decoder lets fade for good ends in denormals, a hundred
        // times slower in the resampler's multiplies.
        flush_all(&mut self.hist);
        self.pos = 0.0;
    }

    /// Resamples `input` (interleaved frames of the stream's channels): at
    /// most `limit` frames come out, from the pitch the stream is at to the
    /// one it ramps to over the packet.
    pub fn process(&mut self, input: &[f32], target: f32, ramp: f32, limit: usize) -> Vec<f32> {
        let ch = self.channels;
        let n = input.len() / ch;
        let (p0, p1) = (self.pitch, self.next_pitch(target, ramp));
        self.engaged = true;
        let kept = self.hist.len() / ch;
        let mut work = Vec::with_capacity((kept + n) * ch);
        work.extend_from_slice(&self.hist);
        work.extend(input[..n * ch].iter().map(|&v| flush(v)));
        let len = (kept + n) as isize;
        let table = table();
        // How many frames the packet gives at its mean pitch: the ramp's length.
        let span = (n as f64 / f64::from((p0 + p1) / 2.0)).max(1.0);
        let mut out = Vec::with_capacity(((n as f32 / p0.min(p1)) as usize + 2).min(limit) * ch);
        let mut pos = self.pos;
        let mut acc = [0f32; 8];
        let mut i = 0usize;
        while out.len() / ch < limit {
            let p = p0 + (p1 - p0) * (i as f64 / span).min(1.0) as f32;
            // Above 1 the kernel is stretched, to keep what the new rate cannot hold out.
            let scale = (1.0 / p).min(1.0);
            let reach = (HALF as f32 / scale).ceil() as isize;
            let at = kept as f64 + pos;
            let base = at.floor() as isize;
            if base + reach >= len {
                break;
            }
            if base - reach + 1 < 0 {
                // Past what is kept (only after a jump of pitch): move on to what is.
                pos += (reach - 1 - base) as f64;
                continue;
            }
            let first = base - reach + 1;
            let mut d = (first as f64 - at) as f32;
            let (mut weights, mut sum) = (0usize, 0f32);
            acc[..ch.min(8)].fill(0.0);
            for j in first..=base + reach {
                let x = (d * scale).abs() * RES as f32;
                let k = x as usize;
                if k < HALF * RES {
                    let frac = x - k as f32;
                    let w = table[k] + (table[k + 1] - table[k]) * frac;
                    sum += w;
                    weights += 1;
                    let frame = &work[j as usize * ch..(j as usize + 1) * ch];
                    for (a, &s) in acc.iter_mut().zip(frame) {
                        *a += w * s;
                    }
                }
                d += 1.0;
            }
            // Unity gain at DC whatever the phase.
            let norm = if weights > 0 && sum.abs() > 1e-6 {
                1.0 / sum
            } else {
                0.0
            };
            out.extend(acc[..ch].iter().map(|a| a * norm));
            pos += f64::from(p);
            i += 1;
        }
        // The next packet starts n frames on. What is kept: the last `HIST` frames, and more if the packet ran out of
        // room before it had given out what it was to (below pitch 1 with `limit` reached): from the widest kernel's
        // reach before the next frame to give out, as far back as `BACKLOG` frames allow. Past that the next frame is
        // moved up to what is kept.
        let next = (kept as f64 + pos).max(0.0) as usize;
        let want = (len as usize).saturating_sub(next.saturating_sub(MARGIN)).clamp(HIST, HIST + BACKLOG);
        let keep = want.min(len as usize);
        self.pos = (pos - n as f64).max(-((keep - MARGIN) as f64));
        self.hist.clear();
        self.hist.extend_from_slice(&work[(len as usize - keep) * ch..]);
        self.pitch = p1;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    fn tone(hz: f32, from: usize, frames: usize, channels: usize) -> Vec<f32> {
        (from..from + frames)
            .flat_map(|n| {
                let v = 0.5 * (n as f32 * hz * std::f32::consts::TAU / RATE).sin();
                std::iter::repeat_n(v, channels)
            })
            .collect()
    }

    /// The tone's frequency from its positive-going zero crossings, with
    /// the crossing instants interpolated.
    fn frequency(mono: &[f32]) -> f32 {
        let mut crossings = Vec::new();
        for (n, w) in mono.windows(2).enumerate() {
            if w[0] < 0.0 && w[1] >= 0.0 {
                crossings.push(n as f32 + -w[0] / (w[1] - w[0]));
            }
        }
        let cycles = (crossings.len() - 1) as f32;
        cycles * RATE / (crossings[crossings.len() - 1] - crossings[0])
    }

    fn run(pitcher: &mut Pitcher, hz: f32, packets: usize, target: f32, ramp: f32) -> Vec<f32> {
        let frames = 960;
        let mut out = Vec::new();
        for b in 0..packets {
            let input = tone(hz, b * frames, frames, 1);
            out.extend(pitcher.process(&input, target, ramp, 10_000));
        }
        out
    }

    /// A tone through the resampler comes out at its frequency times the
    /// pitch, above and below 1.
    #[test]
    fn the_frequency_follows_the_pitch() {
        for (pitch, hz) in [
            (1.5f32, 1000.0f32),
            (0.75, 1000.0),
            (2.0, 1500.0),
            (0.5, 3000.0),
        ] {
            let mut p = Pitcher::new(1, pitch);
            let out = run(&mut p, hz, 20, pitch, 0.0);
            let got = frequency(&out[2000..]);
            let want = hz * pitch;
            assert!(
                (got - want).abs() < want * 0.002,
                "pitch {pitch}: {got} Hz, wanted {want}"
            );
        }
    }

    /// Packets of 960 frames: the output has no jump at the packets' edges
    /// beyond those inside them, at a fixed pitch and while it ramps. The
    /// frames given per packet follow the pitch.
    #[test]
    fn packet_edges_are_as_smooth_as_the_signal() {
        for (start, target, ramp) in [
            (1.5f32, 1.5f32, 0.0f32),
            (0.8, 0.8, 0.0),
            (1.0, 1.6, 0.05),
            (1.6, 0.7, 0.1),
        ] {
            let mut p = Pitcher::new(1, start);
            let frames = 960;
            let (mut out, mut edges): (Vec<f32>, Vec<usize>) = (Vec::new(), Vec::new());
            for b in 0..40 {
                let input = tone(700.0, b * frames, frames, 1);
                let got = p.process(&input, target, ramp, 10_000);
                out.extend(&got);
                edges.push(out.len());
            }
            let (mut inside, mut edge) = (0f32, 0f32);
            for (n, w) in out.windows(2).enumerate().skip(2000) {
                let jump = (w[1] - w[0]).abs();
                if edges.contains(&(n + 1)) {
                    edge = edge.max(jump);
                } else {
                    inside = inside.max(jump);
                }
            }
            assert!(
                inside > 0.0 && edge <= inside * 1.1,
                "{start}->{target}: edge {edge}, inside {inside}"
            );
            // About frames / pitch per packet once settled (the last packet's pitch).
            let last = p.pitch;
            let per_packet = (out.len() - edges[edges.len() - 2]) as f32;
            assert!(
                (per_packet - 960.0 / last).abs() < 3.0 + 960.0 * 0.05,
                "{start}->{target}: {per_packet} frames"
            );
        }
    }

    /// Above 1 the sound that the new rate cannot hold is left out, not
    /// folded back: a tone at 16 kHz at pitch 2 (32 kHz, past the Nyquist
    /// rate of 24 kHz) comes out far below the level of one that fits.
    #[test]
    fn nothing_folds_back_above_the_nyquist_rate() {
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let mut fits = Pitcher::new(1, 2.0);
        let ok = run(&mut fits, 8_000.0, 20, 2.0, 0.0);
        let mut over = Pitcher::new(1, 2.0);
        let bad = run(&mut over, 16_000.0, 20, 2.0, 0.0);
        let (ok, bad) = (rms(&ok[2000..]), rms(&bad[2000..]));
        assert!(ok > 0.3, "{ok}");
        assert!(bad < ok * 0.02, "{bad} against {ok}");
    }

    /// Channels stay apart and carry the same filter: a stereo input with a
    /// tone on the left and silence on the right.
    #[test]
    fn channels_are_independent() {
        let mut p = Pitcher::new(2, 1.25);
        let frames = 960;
        let mut left = Vec::new();
        for b in 0..10 {
            let input: Vec<f32> = tone(500.0, b * frames, frames, 1)
                .into_iter()
                .flat_map(|v| [v, 0.0])
                .collect();
            let out = p.process(&input, 1.25, 0.0, 10_000);
            assert!(out.chunks(2).all(|f| f[1] == 0.0));
            left.extend(out.chunks(2).map(|f| f[0]));
        }
        let got = frequency(&left[1000..]);
        assert!((got - 625.0).abs() < 2.0, "{got}");
    }

    /// The output is bounded by `limit`, and a stream that never leaves
    /// pitch 1 does not need the resampler.
    #[test]
    fn the_frames_given_are_bounded_and_pitch_one_is_left_alone() {
        let mut p = Pitcher::new(1, 1.0);
        assert!(!p.needed(1.0, 0.0));
        assert!(!p.needed(1.0, 0.5));
        assert!(p.needed(1.2, 0.0));
        let out = p.process(&tone(500.0, 0, 960, 1), 1.2, 0.0, 100);
        assert_eq!(out.len(), 100);
        // On the resampler it stays, even back at 1.
        assert!(p.needed(1.0, 0.0));
        // A ramp moves the pitch by at most its size a packet.
        let mut q = Pitcher::new(1, 1.0);
        q.process(&tone(500.0, 0, 960, 1), 2.0, 0.25, 10_000);
        assert!((q.pitch - 1.25).abs() < 1e-6);
        // Nonsense is pitch 1.
        assert_eq!(Pitcher::new(1, f32::NAN).pitch, 1.0);
        assert_eq!(Pitcher::new(1, 0.0).pitch, 1.0);
    }

    /// Cost: a second of stereo audio at pitch 1.3 within a tenth of the
    /// budget of 1 ms per 10 ms (a test build allows ten times that).
    #[test]
    fn a_second_of_audio_is_cheap() {
        let mut p = Pitcher::new(2, 1.3);
        let start = std::time::Instant::now();
        for b in 0..50 {
            p.process(&tone(500.0, b * 960, 960, 2), 1.3, 0.0, 10_000);
        }
        let took = start.elapsed();
        eprintln!("opus pitch: {took:?} per second of stereo audio");
        let budget = if cfg!(debug_assertions) { 1000 } else { 100 };
        assert!(took.as_millis() < budget, "{took:?}");
    }

    /// A stream that goes through unchanged at pitch 1 and then moves off it
    /// has no seam where it does: the resampled packets go on from the
    /// last frame that came out as it was.
    #[test]
    fn leaving_pitch_one_leaves_no_seam() {
        let (frames, mut p) = (960, Pitcher::new(1, 1.0));
        let mut out: Vec<f32> = Vec::new();
        let mut edges = Vec::new();
        for b in 0..30 {
            let input = tone(700.0, b * frames, frames, 1);
            if p.needed(1.4, 0.2) && b >= 10 {
                out.extend(p.process(&input, 1.4, 0.2, 10_000));
            } else {
                p.pass(&input);
                out.extend(&input);
            }
            edges.push(out.len());
        }
        let (mut inside, mut edge) = (0f32, 0f32);
        for (n, w) in out.windows(2).enumerate().skip(100) {
            let jump = (w[1] - w[0]).abs();
            if edges.contains(&(n + 1)) {
                edge = edge.max(jump);
            } else {
                inside = inside.max(jump);
            }
        }
        assert!(edge <= inside * 1.1, "edge {edge}, inside {inside}");
    }

    /// A `limit` below what the packet gives (pitch 0.5, as many frames asked for as the packet has) leaves the
    /// rest of the packet for the next one: the frames given are the ones a single run over the whole signal
    /// gives, with no packet's tail skipped, and what is kept stays bounded however long it goes on.
    #[test]
    fn a_limit_below_the_packet_leaves_the_rest_for_the_next_one_and_no_seam() {
        let frames = 960;
        let signal = tone(700.0, 0, 3 * frames, 1);
        let reference = Pitcher::new(1, 0.5).process(&signal, 0.5, 0.0, 6000);
        let mut p = Pitcher::new(1, 0.5);
        let mut out: Vec<f32> = Vec::new();
        for packet in signal.chunks(frames) {
            let got = p.process(packet, 0.5, 0.0, frames);
            assert_eq!(got.len(), frames);
            out.extend(got);
        }
        for (n, (a, b)) in out.iter().zip(&reference).enumerate() {
            assert!((a - b).abs() < 1e-4, "frame {n}: {a} against {b}");
        }
        // The same all the time: the unrendered frames pile up to the most and no further.
        let mut p = Pitcher::new(2, 0.5);
        for b in 0..60 {
            let got = p.process(&tone(500.0, b * frames, frames, 2), 0.5, 0.0, frames);
            assert_eq!(got.len(), frames * 2);
            assert!(got.iter().all(|v| v.is_finite()));
            assert!(p.hist.len() <= (HIST + BACKLOG) * 2, "{} frames kept", p.hist.len() / 2);
        }
    }

    /// The title's unity is 48000.0 (the rate), not 1.0: it must not be
    /// clamped to the top pitch (four times too fast), and other rates are
    /// ratios of it; a ramp in Hz goes with a target in Hz.
    #[test]
    fn a_pitch_in_hz_is_a_ratio_of_the_opus_rate() {
        assert_eq!(ratio(48_000.0), 1.0);
        assert_eq!(ratio(96_000.0), 2.0);
        assert_eq!(ratio(24_000.0), 0.5);
        assert_eq!(ratio(1.5), 1.5);
        assert_eq!(ratio(0.0), 1.0);
        assert_eq!(ratio(f32::NAN), 1.0);
        assert_eq!(ratio(1.0e9), MAX_PITCH);
        assert!(is_unity(48_000.0) && is_unity(1.0) && is_unity(0.0));
        assert!(!is_unity(44_100.0) && !is_unity(1.01));

        // Unity from the start: nothing to do, and the echo is in Hz.
        let mut p = Pitcher::new(1, 48_000.0);
        assert_eq!(p.pitch, 1.0);
        p.observe(48_000.0);
        assert!(!p.needed(48_000.0, 0.0));
        assert_eq!(p.echoed(), 48_000.0);
        let mut q = Pitcher::new(1, 1.0);
        q.observe(1.0);
        assert_eq!(q.echoed(), 1.0);

        // 72000 Hz is 1.5 times as fast; the same as a ratio of 1.5.
        let mut hz = Pitcher::new(1, 48_000.0);
        let out = run(&mut hz, 1000.0, 20, 72_000.0, 0.0);
        let got = frequency(&out[2000..]);
        assert!((got - 1500.0).abs() < 3.0, "{got}");
        assert_eq!(hz.echoed(), 72_000.0);

        // A ramp of 2400 Hz a packet is 0.05: 1.0 -> 1.2 takes four packets.
        let mut ramped = Pitcher::new(1, 48_000.0);
        let mut by_ratio = Pitcher::new(1, 1.0);
        for b in 0..4 {
            let input = tone(700.0, b * 960, 960, 1);
            let a = ramped.process(&input, 57_600.0, 2400.0, 10_000);
            let r = by_ratio.process(&input, 1.2, 0.05, 10_000);
            assert_eq!(a, r);
        }
        assert!((ramped.pitch - 1.2).abs() < 1e-3, "{}", ramped.pitch);
    }

    /// What the decoder lets fade for good (denormal floats) goes through
    /// the resampler as silence: no denormal comes out, and none is kept.
    #[test]
    fn a_fade_that_ends_in_denormals_leaves_none() {
        use crate::modules::audio::denormal::count_denormals;
        let mut p = Pitcher::new(2, 1.0);
        let fade: Vec<f32> = (0..960 * 2).map(|n| 0.5f32.powi(n as i32 / 4)).collect();
        assert!(count_denormals(&fade) > 0);
        let out = p.process(&fade, 1.25, 0.0, 10_000);
        assert!(!out.is_empty());
        assert_eq!(count_denormals(&out), 0);
        assert_eq!(count_denormals(&p.hist), 0);
        // The next packet, all denormals, comes out as zeros.
        let out = p.process(&vec![1e-40f32; 960 * 2], 1.25, 0.0, 10_000);
        assert!(out.iter().all(|&v| v == 0.0));
        // At pitch 1 the packet is only noted, and what is kept is clean too.
        let mut q = Pitcher::new(2, 1.0);
        q.pass(&vec![1e-40f32; 2 * HIST]);
        assert!(q.hist.iter().all(|&v| v == 0.0));
    }
}
